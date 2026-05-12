"""
A-C6 Ablation 2: CLS vs Patches vs Mean-pooled visual tokens
Run: python run_ablation_visual_tokens.py [--device cuda]

Compares three ways to use CLIP's output:
  patches    — [:,1:,:]   → 49 tokens × 768  (current approach)
  cls        — [:,0:1,:]  → 1  token  × 768  (single summary token)
  mean       — mean([:,:],:) → 1 token × 768  (mean over all 50 incl. CLS)

Logs → logs_abl_vistok/   Weights → weights_abl_vistok/
"""
import argparse, os, math, torch
import torch.nn.functional as F
import numpy as np
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
from transformers import CLIPModel, CLIPImageProcessor

from part_a.connector import MLPConnector
from part_a.train import (
    load_models, compute_ppl0, apply_lora,
    make_alpaca_collate, infinite_loader, compute_ppl,
    LM_MODEL_ID, CLIP_MODEL_ID,
)
from part_a.dataset import (
    stratified_indices, AlpacaDataset,
    VQA_TEMPLATES, CLASSES as CIFAR10_CLASSES,
)
from part_a.evaluate import vqa_exact_match, majority_baseline
from part_a.logger import RunLogger

OUT_LOG = "logs_abl_vistok"
OUT_W   = "weights_abl_vistok"
os.makedirs(OUT_LOG, exist_ok=True)
os.makedirs(OUT_W,   exist_ok=True)


# ── Feature extraction (all 50 CLIP tokens saved) ────────────────────────────

def extract_all_clip_tokens(
    clip_model, processor, raw_pil_ds, indices, device,
    cache_path: str,
) -> tuple[torch.Tensor, list[int]]:
    """Returns (features [N,50,768], labels [N]) — includes CLS at index 0."""
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu")
        return d["features"], d["labels"]

    clip_model = clip_model.to(device).eval()
    all_feats, all_labels = [], []
    for start in range(0, len(indices), 64):
        batch_idx = indices[start:start+64]
        pil_imgs  = [raw_pil_ds[i][0] for i in batch_idx]
        lbls      = [raw_pil_ds[i][1] for i in batch_idx]
        inputs    = processor(images=pil_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = clip_model.vision_model(**inputs)
            all_feats.append(out.last_hidden_state.cpu())   # [B, 50, 768]
        all_labels.extend(lbls)
    features = torch.cat(all_feats, dim=0)   # [N, 50, 768]
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save({"features": features, "labels": all_labels}, cache_path)
    return features, all_labels


def apply_mode(feats50: torch.Tensor, mode: str) -> torch.Tensor:
    """feats50: [B, 50, 768] → mode-specific tensor."""
    if mode == "cls":
        return feats50[:, 0:1, :]               # [B, 1, 768]
    elif mode == "patches":
        return feats50[:, 1:, :]                # [B, 49, 768]
    elif mode == "mean":
        return feats50.mean(dim=1, keepdim=True) # [B, 1, 768]
    raise ValueError(mode)


# ── Dynamic embed builders (replaces hardcoded 49 / 50) ──────────────────────

def build_caption_embeds_dyn(connector, lm, tokenizer, batch, device):
    embed    = lm.get_input_embeddings()
    em_dtype = embed.weight.dtype
    feats    = batch["feats"].to(device).float()   # [B, N_vis, 768]
    cap_ids  = batch["cap_ids"].to(device)
    cap_mask = batch["cap_mask"].to(device)
    B, N_vis = feats.shape[0], feats.shape[1]

    visual = connector(feats).to(em_dtype)         # [B, N_vis, 960]
    with torch.no_grad():
        bos_emb = embed(torch.full((B,1), tokenizer.bos_token_id, device=device))
        cap_emb = embed(cap_ids)

    inputs_embeds = torch.cat([bos_emb, visual, cap_emb], dim=1)
    prefix_labels = torch.full((B, 1 + N_vis), -100, dtype=torch.long, device=device)
    cap_labels    = cap_ids.clone(); cap_labels[cap_mask == 0] = -100
    labels        = torch.cat([prefix_labels, cap_labels], dim=1)
    attn_mask     = torch.cat([
        torch.ones(B, 1 + N_vis, dtype=torch.long, device=device), cap_mask
    ], dim=1)
    return inputs_embeds, labels, attn_mask


def build_vqa_embeds_dyn(connector, lm, tokenizer, batch, device):
    embed    = lm.get_input_embeddings()
    em_dtype = embed.weight.dtype
    feats    = batch["feats"].to(device).float()   # [B, N_vis, 768]
    q_ids    = batch["q_ids"].to(device)
    q_mask   = batch["q_mask"].to(device)
    a_ids    = batch["a_ids"].to(device)
    a_mask   = batch["a_mask"].to(device)
    B, N_vis = feats.shape[0], feats.shape[1]

    visual = connector(feats).to(em_dtype)
    with torch.no_grad():
        bos_emb = embed(torch.full((B,1), tokenizer.bos_token_id, device=device))
        eos_emb = embed(torch.full((B,1), tokenizer.eos_token_id, device=device))
        q_emb   = embed(q_ids)
        a_emb   = embed(a_ids)

    inputs_embeds = torch.cat([bos_emb, visual, q_emb, a_emb, eos_emb], dim=1)
    prefix_len    = 1 + N_vis + q_ids.shape[1]
    prefix_labels = torch.full((B, prefix_len), -100, dtype=torch.long, device=device)
    a_labels      = a_ids.clone(); a_labels[a_mask == 0] = -100
    eos_labels    = torch.full((B,1), tokenizer.eos_token_id, dtype=torch.long, device=device)
    labels        = torch.cat([prefix_labels, a_labels, eos_labels], dim=1)
    attn_mask     = torch.ones(B, inputs_embeds.shape[1], dtype=torch.long, device=device)
    return inputs_embeds, labels, attn_mask


# ── Datasets using mode-sliced features ───────────────────────────────────────

class CaptionDatasetMode(Dataset):
    TEMPLATES = [
        "A photo of a {cls}.", "An image of a {cls}.", "A {cls}.",
        "This is a {cls}.", "A picture of a {cls}.", "A photo showing a {cls}.",
    ]
    def __init__(self, feats50, labels, mode):
        self.feats50 = feats50
        self.labels  = labels
        self.mode    = mode
        self.classes = CIFAR10_CLASSES
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        feats = apply_mode(self.feats50[i:i+1], self.mode)[0]  # [N_vis, 768]
        cap   = self.TEMPLATES[i % len(self.TEMPLATES)].format(
            cls=self.classes[self.labels[i]])
        return feats, cap


class VQADatasetMode(Dataset):
    def __init__(self, feats50, labels, mode):
        self.feats50 = feats50
        self.labels  = labels
        self.mode    = mode
        self.classes = CIFAR10_CLASSES
        self.pairs   = [(img, t) for img in range(len(labels))
                        for t in range(len(VQA_TEMPLATES))]
    def __len__(self): return len(self.pairs)
    def __getitem__(self, idx):
        img_i, t_i = self.pairs[idx]
        feats = apply_mode(self.feats50[img_i:img_i+1], self.mode)[0]
        cls   = self.classes[self.labels[img_i]]
        q, ans_fn, skill = VQA_TEMPLATES[t_i]
        return feats, q.format(cls=cls) if "{cls}" in q else q, ans_fn(cls), skill


def make_caption_collate(tokenizer, device):
    def collate(batch):
        feats, caps = zip(*batch)
        feats = torch.stack(feats).to(device)
        enc   = tokenizer(list(caps), return_tensors="pt", padding=True,
                          truncation=True, max_length=32)
        return {"feats": feats,
                "cap_ids":  enc["input_ids"].to(device),
                "cap_mask": enc["attention_mask"].to(device)}
    return collate


def make_vqa_collate(tokenizer, device):
    def collate(batch):
        feats, qs, ans, _ = zip(*batch)
        feats = torch.stack(feats).to(device)
        eq = tokenizer(list(qs),  return_tensors="pt", padding=True, truncation=True, max_length=32)
        ea = tokenizer(list(ans), return_tensors="pt", padding=True, truncation=True, max_length=8)
        return {"feats":  feats,
                "q_ids":  eq["input_ids"].to(device),
                "q_mask": eq["attention_mask"].to(device),
                "a_ids":  ea["input_ids"].to(device),
                "a_mask": ea["attention_mask"].to(device)}
    return collate


# ── Compact Phase 1 + 2 run for one mode ─────────────────────────────────────

def run_mode(mode, clip, processor, lm_base, tokenizer,
             train_feats50, train_labels, test_feats50, test_labels,
             alpaca_ds, device, ppl0, logger):
    import copy
    print(f"\n{'='*60}")
    print(f"  Mode: {mode}")
    print(f"{'='*60}")

    n_vis = apply_mode(train_feats50[:1], mode).shape[1]
    connector = MLPConnector(d_clip=768, d_lm=960).to(device)
    lm        = copy.deepcopy(lm_base)

    cap_ds  = CaptionDatasetMode(train_feats50, train_labels, mode)
    vqa_ds  = VQADatasetMode(train_feats50, train_labels, mode)
    vqa_val = VQADatasetMode(test_feats50, test_labels, mode)

    cap_collate = make_caption_collate(tokenizer, device)
    vqa_collate = make_vqa_collate(tokenizer, device)
    alp_collate = make_alpaca_collate(tokenizer, device)

    # ── Phase 1 — run 2 epochs for mean/cls (harder to converge with 1 token) ─
    n_p1_epochs = 2 if mode in ("cls", "mean") else 1
    lm.eval()
    for p in lm.parameters(): p.requires_grad_(False)
    connector = connector.float()
    connector.train()
    _lm_dtype = next(lm.parameters()).dtype; lm.float()

    loader1 = DataLoader(cap_ds, batch_size=32, shuffle=True,
                         collate_fn=cap_collate, drop_last=True)
    opt1 = Adam(connector.parameters(), lr=3e-4)
    step = 0
    for _ in range(n_p1_epochs):
        for batch in loader1:
            opt1.zero_grad()
            ie, lbl, am = build_caption_embeds_dyn(connector, lm, tokenizer, batch, device)
            loss = lm(inputs_embeds=ie, attention_mask=am, labels=lbl).loss
            if math.isfinite(loss.item()):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(connector.parameters(), 1.0)
                opt1.step()
            step += 1
            if step % 100 == 0: print(f"  [P1/{mode}] step {step} loss={loss.item():.4f}")
    lm.to(_lm_dtype)
    torch.save(connector.state_dict(), f"{OUT_W}/connector_{mode}_p1.pt")

    # ── Phase 2 ──────────────────────────────────────────────────────────────
    # Lower LR for mean/cls (1-token modes are more sensitive to large updates)
    p2_lr = 2e-4 if mode in ("cls", "mean") else 5e-4
    lm = apply_lora(lm); lm.train(); connector.train()
    loader2  = DataLoader(vqa_ds, batch_size=16, shuffle=True,
                          collate_fn=vqa_collate, drop_last=True)
    alploader= DataLoader(alpaca_ds, batch_size=16, shuffle=True,
                          collate_fn=alp_collate, drop_last=True)
    params   = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    opt2     = Adam(params, lr=p2_lr)
    sched    = OneCycleLR(opt2, max_lr=p2_lr, total_steps=len(loader2), pct_start=0.1)
    scaler   = GradScaler("cuda")
    alp_iter = infinite_loader(alploader)

    opt2.zero_grad()
    for i, vqa_batch in enumerate(loader2):
        ie, lbl, am = build_vqa_embeds_dyn(connector, lm, tokenizer, vqa_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_v = lm(inputs_embeds=ie, attention_mask=am, labels=lbl).loss
        vqa_v = loss_v.item()
        scaler.scale(loss_v / 4).backward()

        ab = next(alp_iter)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_l = lm(input_ids=ab["input_ids"], attention_mask=ab["attention_mask"],
                        labels=ab["labels"]).loss
        scaler.scale(0.2 * loss_l / 4).backward()

        if (i + 1) % 4 == 0:
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt2); scaler.update(); sched.step(); opt2.zero_grad()

        if (i+1) % 100 == 0:
            print(f"  [P2/{mode}] step {i+1} VQA={vqa_v:.4f}")

    ppl = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=100)
    R   = ppl / ppl0
    print(f"  [{mode}] PPL={ppl:.3f} R={R:.4f}")
    torch.save({"connector": connector.state_dict(), "lm_lora": lm.state_dict()},
               f"{OUT_W}/connector_{mode}_p2.pt")

    # ── Eval ────────────────────────────────────────────────────────────────
    lm.eval(); connector.eval()
    if hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()
    results = vqa_exact_match(connector, lm, tokenizer, vqa_val, device, n_samples=500)
    acc = results["overall"]
    print(f"  [{mode}] VQA acc = {acc*100:.2f}%  R = {R:.4f}")

    if logger:
        logger.log_phase_summary(f"mode_{mode}",
                                 n_visual_tokens=n_vis,
                                 vqa_acc=round(acc, 6),
                                 R=round(R, 6),
                                 ppl=round(ppl, 4))
    return {"mode": mode, "n_vis": n_vis, "vqa_acc": acc, "R": R, "ppl": ppl}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    logger = RunLogger(log_dir=OUT_LOG)

    print("Loading CLIP + LM...")
    clip, processor, lm, tokenizer = load_models(device)
    clip = clip.to(device)

    raw_train_pil = CIFAR10(root="./data", train=True,  download=True)
    raw_test_pil  = CIFAR10(root="./data", train=False, download=True)
    from part_a.dataset import stratified_indices
    train_idx = stratified_indices(raw_train_pil.targets, n_per_class=1000, seed=42)
    test_idx  = stratified_indices(raw_test_pil.targets,  n_per_class=200,  seed=42)

    print("Extracting all 50 CLIP tokens (incl. CLS)...")
    train_feats50, train_labels = extract_all_clip_tokens(
        clip, processor, raw_train_pil, train_idx, device,
        cache_path="cache/train_clip_all50.pt")
    test_feats50, test_labels = extract_all_clip_tokens(
        clip, processor, raw_test_pil, test_idx, device,
        cache_path="cache/test_clip_all50.pt")

    alpaca_ds = AlpacaDataset(n=1000, seed=42)
    ppl0 = compute_ppl0(lm, tokenizer, alpaca_ds, device)
    logger.log_hyperparams(ppl0=round(ppl0, 4), modes=["patches", "cls", "mean"])

    results = []
    for mode in ["patches", "cls", "mean"]:
        r = run_mode(mode, clip, processor, lm, tokenizer,
                     train_feats50, train_labels,
                     test_feats50,  test_labels,
                     alpaca_ds, device, ppl0, logger)
        results.append(r)

    print("\n=== A-C6 Ablation 2: CLS vs Patches vs Mean-pooled ===")
    print(f"{'Mode':<10} {'N_vis':>6} {'VQA acc (%)':>12} {'R':>8}")
    for r in results:
        print(f"{r['mode']:<10} {r['n_vis']:>6} {r['vqa_acc']*100:>12.2f} {r['R']:>8.4f}")

    logger.log_phase_summary("ablation_summary", results=results)
    logger.save()
    print(f"\nLogs → {OUT_LOG}/  Weights → {OUT_W}/")


if __name__ == "__main__":
    main()
