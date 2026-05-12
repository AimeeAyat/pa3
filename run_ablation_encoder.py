"""
A-C6 Ablation 4: CLIP vs DINOv2 encoder
Run: python run_ablation_encoder.py [--device cuda]

CLIP  clip-vit-base-patch32   d_v=768  49 patches (32×32 patch, 224→7×7 grid)
DINOv2 facebook/dinov2-small  d_v=384  256 patches (14×14 patch, 224→16×16 grid)

Both use patches only (CLS discarded), identical connector architecture
(only input dim differs: 768 vs 384), identical Phase 1+2 training.

Logs → logs_abl_encoder/   Weights → weights_abl_encoder/
"""
import argparse, os, math, copy, torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10
from transformers import CLIPModel, CLIPImageProcessor, AutoModel, AutoImageProcessor

from part_a.connector import MLPConnector
from part_a.train import (
    load_models, compute_ppl0, apply_lora,
    make_alpaca_collate, infinite_loader, compute_ppl,
    LM_MODEL_ID, CLIP_MODEL_ID,
)
from part_a.dataset import stratified_indices, AlpacaDataset, VQA_TEMPLATES, CLASSES as CIFAR10_CLASSES
from part_a.evaluate import vqa_exact_match
from part_a.logger import RunLogger

DINOV2_ID = "facebook/dinov2-small"
OUT_LOG   = "logs_abl_encoder"
OUT_W     = "weights_abl_encoder"
os.makedirs(OUT_LOG, exist_ok=True)
os.makedirs(OUT_W,   exist_ok=True)


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_clip_patches(clip_model, processor, raw_pil_ds, indices, device, cache_path):
    """[N, 49, 768] — same as Part A baseline (patches only, CLS discarded)."""
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu"); return d["features"], d["labels"]
    clip_model = clip_model.to(device).eval()
    all_f, all_l = [], []
    for start in range(0, len(indices), 64):
        batch_idx = indices[start:start+64]
        pil_imgs  = [raw_pil_ds[i][0] for i in batch_idx]
        inputs    = processor(images=pil_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = clip_model.vision_model(**inputs)
            all_f.append(out.last_hidden_state[:, 1:, :].cpu())   # [B, 49, 768]
        all_l.extend([raw_pil_ds[i][1] for i in batch_idx])
    features = torch.cat(all_f, dim=0)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save({"features": features, "labels": all_l}, cache_path)
    return features, all_l


def extract_dino_patches(dino_model, dino_processor, raw_pil_ds, indices, device, cache_path):
    """[N, 256, 384] — DINOv2-small, 14×14 patches (16×16 grid on 224×224), CLS discarded."""
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu"); return d["features"], d["labels"]
    dino_model = dino_model.to(device).eval()
    all_f, all_l = [], []
    for start in range(0, len(indices), 64):
        batch_idx = indices[start:start+64]
        pil_imgs  = [raw_pil_ds[i][0] for i in batch_idx]
        inputs    = dino_processor(images=pil_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = dino_model(**inputs)
            # last_hidden_state: [B, 257, 384] — index 0 is CLS, 1: are patches
            all_f.append(out.last_hidden_state[:, 1:, :].cpu())   # [B, 256, 384]
        all_l.extend([raw_pil_ds[i][1] for i in batch_idx])
    features = torch.cat(all_f, dim=0)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save({"features": features, "labels": all_l}, cache_path)
    return features, all_l


# ── Dynamic embed builders ────────────────────────────────────────────────────

def build_caption_embeds(connector, lm, tokenizer, batch, device):
    embed    = lm.get_input_embeddings(); em_dtype = embed.weight.dtype
    feats    = batch["feats"].to(device).float()   # [B, N_vis, d_v]
    cap_ids  = batch["cap_ids"].to(device)
    cap_mask = batch["cap_mask"].to(device)
    B, N_vis = feats.shape[0], feats.shape[1]
    visual   = connector(feats).to(em_dtype)
    with torch.no_grad():
        bos_emb = embed(torch.full((B,1), tokenizer.bos_token_id, device=device))
        cap_emb = embed(cap_ids)
    ie     = torch.cat([bos_emb, visual, cap_emb], dim=1)
    prefix = torch.full((B, 1+N_vis), -100, dtype=torch.long, device=device)
    clbl   = cap_ids.clone(); clbl[cap_mask==0] = -100
    lbl    = torch.cat([prefix, clbl], dim=1)
    am     = torch.cat([torch.ones(B, 1+N_vis, dtype=torch.long, device=device), cap_mask], dim=1)
    return ie, lbl, am


def build_vqa_embeds(connector, lm, tokenizer, batch, device):
    embed    = lm.get_input_embeddings(); em_dtype = embed.weight.dtype
    feats    = batch["feats"].to(device).float()
    q_ids    = batch["q_ids"].to(device);  q_mask = batch["q_mask"].to(device)
    a_ids    = batch["a_ids"].to(device);  a_mask = batch["a_mask"].to(device)
    B, N_vis = feats.shape[0], feats.shape[1]
    visual   = connector(feats).to(em_dtype)
    with torch.no_grad():
        bos_emb = embed(torch.full((B,1), tokenizer.bos_token_id, device=device))
        eos_emb = embed(torch.full((B,1), tokenizer.eos_token_id, device=device))
        q_emb   = embed(q_ids); a_emb = embed(a_ids)
    ie          = torch.cat([bos_emb, visual, q_emb, a_emb, eos_emb], dim=1)
    prefix_len  = 1 + N_vis + q_ids.shape[1]
    prefix      = torch.full((B, prefix_len), -100, dtype=torch.long, device=device)
    albl        = a_ids.clone(); albl[a_mask==0] = -100
    eos_lbl     = torch.full((B,1), tokenizer.eos_token_id, dtype=torch.long, device=device)
    lbl         = torch.cat([prefix, albl, eos_lbl], dim=1)
    am          = torch.ones(B, ie.shape[1], dtype=torch.long, device=device)
    return ie, lbl, am


# ── Datasets ──────────────────────────────────────────────────────────────────

class CaptionDs(Dataset):
    TMPL = ["A photo of a {cls}.", "An image of a {cls}.", "A {cls}.",
            "This is a {cls}.", "A picture of a {cls}.", "A photo showing a {cls}."]
    def __init__(self, feats, labels):
        self.feats = feats; self.labels = labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        cap = self.TMPL[i % len(self.TMPL)].format(cls=CIFAR10_CLASSES[self.labels[i]])
        return self.feats[i], cap


class VQADs(Dataset):
    def __init__(self, feats, labels):
        self.feats = feats; self.labels = labels
        self.pairs = [(img, t) for img in range(len(labels)) for t in range(len(VQA_TEMPLATES))]
    def __len__(self): return len(self.pairs)
    def __getitem__(self, idx):
        img_i, t_i = self.pairs[idx]
        cls = CIFAR10_CLASSES[self.labels[img_i]]
        q, ans_fn, skill = VQA_TEMPLATES[t_i]
        return self.feats[img_i], q.format(cls=cls) if "{cls}" in q else q, ans_fn(cls), skill


def make_cap_collate(tokenizer, device):
    def collate(batch):
        feats, caps = zip(*batch)
        enc = tokenizer(list(caps), return_tensors="pt", padding=True,
                        truncation=True, max_length=32)
        return {"feats":    torch.stack(feats).to(device),
                "cap_ids":  enc["input_ids"].to(device),
                "cap_mask": enc["attention_mask"].to(device)}
    return collate


def make_vqa_collate(tokenizer, device):
    def collate(batch):
        feats, qs, ans, _ = zip(*batch)
        eq = tokenizer(list(qs),  return_tensors="pt", padding=True, truncation=True, max_length=32)
        ea = tokenizer(list(ans), return_tensors="pt", padding=True, truncation=True, max_length=8)
        return {"feats":  torch.stack(feats).to(device),
                "q_ids":  eq["input_ids"].to(device), "q_mask": eq["attention_mask"].to(device),
                "a_ids":  ea["input_ids"].to(device), "a_mask": ea["attention_mask"].to(device)}
    return collate


# ── Train + eval one encoder ──────────────────────────────────────────────────

def run_encoder(name, d_v, n_vis, train_feats, train_labels,
                test_feats, test_labels, lm_base, tokenizer,
                alpaca_ds, device, ppl0, logger):
    print(f"\n{'='*60}\n  Encoder: {name}  d_v={d_v}  n_vis={n_vis}\n{'='*60}")
    lm        = copy.deepcopy(lm_base)
    connector = MLPConnector(d_clip=d_v, d_lm=960).to(device)

    cap_ds  = CaptionDs(train_feats, train_labels)
    vqa_tr  = VQADs(train_feats, train_labels)
    vqa_val = VQADs(test_feats,  test_labels)

    cap_col = make_cap_collate(tokenizer, device)
    vqa_col = make_vqa_collate(tokenizer, device)
    alp_col = make_alpaca_collate(tokenizer, device)

    # ── Phase 1 ──────────────────────────────────────────────────────────────
    lm.eval()
    for p in lm.parameters(): p.requires_grad_(False)
    connector = connector.float(); connector.train()
    _lm_dtype = next(lm.parameters()).dtype; lm.float()
    loader1 = DataLoader(cap_ds, batch_size=32, shuffle=True, collate_fn=cap_col, drop_last=True)
    opt1 = Adam(connector.parameters(), lr=3e-4)
    for step, batch in enumerate(loader1):
        opt1.zero_grad()
        ie, lbl, am = build_caption_embeds(connector, lm, tokenizer, batch, device)
        loss = lm(inputs_embeds=ie, attention_mask=am, labels=lbl).loss
        if math.isfinite(loss.item()):
            loss.backward(); torch.nn.utils.clip_grad_norm_(connector.parameters(), 1.0); opt1.step()
        if (step+1) % 100 == 0: print(f"  [P1/{name}] step {step+1} loss={loss.item():.4f}")
    lm.to(_lm_dtype)
    torch.save(connector.state_dict(), f"{OUT_W}/connector_{name}_p1.pt")

    # ── Phase 2 ──────────────────────────────────────────────────────────────
    lm = apply_lora(lm); lm.train(); connector.train()
    loader2  = DataLoader(vqa_tr, batch_size=16, shuffle=True, collate_fn=vqa_col, drop_last=True)
    alploader= DataLoader(alpaca_ds, batch_size=16, shuffle=True, collate_fn=alp_col, drop_last=True)
    params   = list(connector.parameters()) + [p for p in lm.parameters() if p.requires_grad]
    opt2     = Adam(params, lr=5e-4)
    sched    = OneCycleLR(opt2, max_lr=5e-4, total_steps=len(loader2), pct_start=0.1)
    scaler   = GradScaler("cuda")
    alp_iter = infinite_loader(alploader)
    opt2.zero_grad()
    for i, vqa_batch in enumerate(loader2):
        ie, lbl, am = build_vqa_embeds(connector, lm, tokenizer, vqa_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_v = lm(inputs_embeds=ie, attention_mask=am, labels=lbl).loss
        scaler.scale(loss_v / 4).backward()
        ab = next(alp_iter)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_l = lm(input_ids=ab["input_ids"], attention_mask=ab["attention_mask"],
                        labels=ab["labels"]).loss
        scaler.scale(0.2 * loss_l / 4).backward()
        if (i+1) % 4 == 0:
            scaler.unscale_(opt2); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt2); scaler.update(); sched.step(); opt2.zero_grad()
        if (i+1) % 100 == 0:
            print(f"  [P2/{name}] step {i+1} VQA={loss_v.item():.4f}")

    ppl = compute_ppl(lm, tokenizer, alpaca_ds, device, n_samples=100)
    R   = ppl / ppl0
    torch.save({"connector": connector.state_dict(), "lm_lora": lm.state_dict()},
               f"{OUT_W}/connector_{name}_p2.pt")

    # ── Eval ─────────────────────────────────────────────────────────────────
    lm.eval(); connector.eval()
    if hasattr(lm, "gradient_checkpointing_disable"): lm.gradient_checkpointing_disable()
    res = vqa_exact_match(connector, lm, tokenizer, vqa_val, device, n_samples=500)
    acc = res["overall"]
    print(f"  [{name}] VQA={acc*100:.2f}%  R={R:.4f}  PPL={ppl:.3f}")

    if logger:
        logger.log_phase_summary(f"encoder_{name}",
                                 d_v=d_v, n_vis=n_vis,
                                 vqa_acc=round(acc, 6), R=round(R, 6),
                                 ppl=round(ppl, 4))
    return {"encoder": name, "d_v": d_v, "n_vis": n_vis, "vqa_acc": acc, "R": R}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args   = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    logger = RunLogger(log_dir=OUT_LOG)

    # Load LM (shared between both encoders)
    print("Loading LM...")
    from part_a.train import load_models
    clip, processor, lm, tokenizer = load_models(device)

    raw_train = CIFAR10(root="./data", train=True,  download=True)
    raw_test  = CIFAR10(root="./data", train=False, download=True)
    train_idx = stratified_indices(raw_train.targets, n_per_class=1000, seed=42)
    test_idx  = stratified_indices(raw_test.targets,  n_per_class=200,  seed=42)

    alpaca_ds = AlpacaDataset(n=1000, seed=42)
    ppl0      = compute_ppl0(lm, tokenizer, alpaca_ds, device)
    logger.log_hyperparams(ppl0=round(ppl0, 4), encoders=["clip", "dinov2"])

    results = []

    # ── CLIP ─────────────────────────────────────────────────────────────────
    print("\nExtracting CLIP patch features...")
    clip = clip.to(device)
    train_clip, train_lbl = extract_clip_patches(
        clip, processor, raw_train, train_idx, device, "cache/train_clip_abl.pt")
    test_clip,  test_lbl  = extract_clip_patches(
        clip, processor, raw_test,  test_idx,  device, "cache/test_clip_abl.pt")
    clip.cpu()

    r = run_encoder("clip", d_v=768, n_vis=49,
                    train_feats=train_clip, train_labels=train_lbl,
                    test_feats=test_clip,   test_labels=test_lbl,
                    lm_base=lm, tokenizer=tokenizer,
                    alpaca_ds=alpaca_ds, device=device, ppl0=ppl0, logger=logger)
    results.append(r)

    # ── DINOv2 ───────────────────────────────────────────────────────────────
    print(f"\nLoading DINOv2 ({DINOV2_ID})...")
    dino_model     = AutoModel.from_pretrained(DINOV2_ID).to(device)
    dino_processor = AutoImageProcessor.from_pretrained(DINOV2_ID)
    for p in dino_model.parameters(): p.requires_grad_(False)

    print("Extracting DINOv2 patch features...")
    train_dino, _ = extract_dino_patches(
        dino_model, dino_processor, raw_train, train_idx, device, "cache/train_dino.pt")
    test_dino,  _ = extract_dino_patches(
        dino_model, dino_processor, raw_test,  test_idx,  device, "cache/test_dino.pt")
    dino_model.cpu()

    r = run_encoder("dinov2", d_v=384, n_vis=256,
                    train_feats=train_dino, train_labels=train_lbl,
                    test_feats=test_dino,   test_labels=test_lbl,
                    lm_base=lm, tokenizer=tokenizer,
                    alpaca_ds=alpaca_ds, device=device, ppl0=ppl0, logger=logger)
    results.append(r)

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n=== A-C6 Ablation 4: CLIP vs DINOv2 ===")
    print(f"{'Encoder':<10} {'d_v':>5} {'N_vis':>6} {'VQA acc (%)':>12} {'R':>8}")
    for r in results:
        print(f"{r['encoder']:<10} {r['d_v']:>5} {r['n_vis']:>6} "
              f"{r['vqa_acc']*100:>12.2f} {r['R']:>8.4f}")

    logger.log_phase_summary("ablation_summary", results=results)
    logger.save()
    print(f"\nLogs → {OUT_LOG}/  Weights → {OUT_W}/")


if __name__ == "__main__":
    main()
