"""
Part A Dataset Pipeline
CIFAR-10 → CLIPImageProcessor → VQA/caption datasets + Alpaca replay
"""
import os
import random
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPModel, AutoTokenizer
from datasets import load_dataset
import numpy as np

# ── CIFAR-10 class metadata ──────────────────────────────────────────────────

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

LIVING = {"bird", "cat", "deer", "dog", "frog", "horse"}
VEHICLES = {"airplane", "automobile", "ship", "truck"}
CAN_FLY = {"airplane", "bird"}
IS_ANIMAL = {"bird", "cat", "deer", "dog", "frog", "horse"}

# Six rotating caption templates per class
CAPTION_TEMPLATES = [
    "A photo of a {cls}.",
    "This image shows a {cls}.",
    "Here is a picture of a {cls}.",    "An image containing a {cls}.",
    "A {cls} is visible in this photo.",
    "The image features a {cls}.",
]

# Five VQA templates (question, answer_fn, skill)
VQA_TEMPLATES = [
    (
        "What object is shown?",
        lambda cls: cls,
        "recognition",
    ),
    (
        "Is there a {cls} in this image?",
        lambda cls: "yes",
        "binary",
    ),
    (
        "Is this a vehicle or a living thing?",
        lambda cls: "vehicle" if cls in VEHICLES else "living thing",
        "abstraction",
    ),
    (
        "Can this fly?",
        lambda cls: "yes" if cls in CAN_FLY else "no",
        "attribute",
    ),
    (
        "Is this an animal?",
        lambda cls: "yes" if cls in IS_ANIMAL else "no",
        "category",
    ),
]


# ── Stratified split helper ──────────────────────────────────────────────────

def stratified_indices(targets, n_per_class: int, seed: int = 42) -> list[int]:
    """Return indices for a stratified subset with n_per_class samples each."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(targets):
        by_class.setdefault(lbl, []).append(idx)
    chosen = []
    for lbl in sorted(by_class):
        pool = by_class[lbl]
        rng.shuffle(pool)
        chosen.extend(pool[:n_per_class])
    return chosen


# ── CLIP feature cache ───────────────────────────────────────────────────────

def build_clip_cache(
    raw_dataset,
    indices: list[int],
    clip_model: CLIPModel,
    processor: CLIPImageProcessor,
    device: torch.device,
    cache_path: str,
) -> tuple[torch.Tensor, list[int]]:
    """
    Extract and cache CLIP patch tokens for given indices.
    Returns (features [N,49,768], labels [N]).
    Uses last_hidden_state[:, 1:, :] — CLS at index 0 is discarded.
    """
    if os.path.exists(cache_path):
        data = torch.load(cache_path, map_location="cpu")
        return data["features"], data["labels"]

    clip_model = clip_model.to(device).eval()
    all_feats, all_labels = [], []

    batch_size = 64
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        pil_imgs = [raw_dataset[i][0] for i in batch_idx]
        lbls = [raw_dataset[i][1] for i in batch_idx]

        # CLIPImageProcessor: resize 32→224, CLIP normalisation (NOT ImageNet)
        inputs = processor(images=pil_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = clip_model.vision_model(**inputs)
            # last_hidden_state: [B, 50, 768]; discard index 0 (CLS)
            patches = out.last_hidden_state[:, 1:, :].cpu()  # [B, 49, 768]

        all_feats.append(patches)
        all_labels.extend(lbls)

    features = torch.cat(all_feats, dim=0)  # [N, 49, 768]
    labels = all_labels
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save({"features": features, "labels": labels}, cache_path)
    return features, labels


# ── Caption dataset (Phase 1) ────────────────────────────────────────────────

class CaptionDataset(Dataset):
    """
    Returns (clip_patches [49,768], caption_str) for Phase 1 connector init.
    Six rotating templates per class → ensures all templates appear.
    """

    def __init__(self, features: torch.Tensor, labels: list[int]):
        self.features = features  # [N, 49, 768]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        cls_name = CLASSES[self.labels[idx]]
        template = CAPTION_TEMPLATES[idx % len(CAPTION_TEMPLATES)]
        caption = template.format(cls=cls_name)
        return self.features[idx], caption


# ── VQA dataset (Phases 2 & 3) ──────────────────────────────────────────────

class VQADataset(Dataset):
    """
    5 templates × N images = 5N pairs.
    Returns (clip_patches [49,768], question_str, answer_str, template_name).
    """

    def __init__(self, features: torch.Tensor, labels: list[int]):
        self.features = features
        self.labels = labels
        # Expand: template_idx cycles 0..4 for each image
        self.pairs: list[tuple[int, int]] = []  # (img_idx, template_idx)
        for img_idx in range(len(labels)):
            for t_idx in range(len(VQA_TEMPLATES)):
                self.pairs.append((img_idx, t_idx))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_idx, t_idx = self.pairs[idx]
        cls_name = CLASSES[self.labels[img_idx]]
        q_template, ans_fn, skill = VQA_TEMPLATES[t_idx]
        question = q_template.replace("{cls}", cls_name)
        answer = ans_fn(cls_name)
        return self.features[img_idx], question, answer, skill


# ── Alpaca replay dataset ────────────────────────────────────────────────────

class AlpacaDataset(Dataset):
    """
    1 000 examples from tatsu-lab/alpaca (text only — NO visual tokens ever).
    Returns concatenated instruction+output string.
    """

    def __init__(self, n: int = 1000, seed: int = 42):
        raw = load_dataset("tatsu-lab/alpaca", split="train")
        rng = random.Random(seed)
        indices = list(range(len(raw)))
        rng.shuffle(indices)
        self.examples = []
        for i in indices[:n]:
            row = raw[i]
            inp = row.get("input", "").strip()
            instruction = row["instruction"].strip()
            output = row["output"].strip()
            if inp:
                text = f"{instruction}\n{inp}\n{output}"
            else:
                text = f"{instruction}\n{output}"
            self.examples.append(text)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ── Collate functions ────────────────────────────────────────────────────────

def make_caption_collate(tokenizer, device):
    """
    Collate for Phase 1: returns raw CLIP features + tokenised caption IDs.
    inputs_embeds is built in the training loop so the connector's gradient flows.
    Sequence (built in train loop): [BOS_emb, connector(feats), caption_embs]
    Labels (built in train loop):   [-100]*(1+49) + caption_token_ids
    """
    def collate(batch):
        feats_list, captions = zip(*batch)
        # feats stay float32 — connector (float32) applied in training loop
        feats = torch.stack(feats_list)                    # [B, 49, 768] float32

        cap_enc = tokenizer(
            list(captions),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        return {
            "feats":    feats,                             # [B, 49, 768] float32
            "cap_ids":  cap_enc["input_ids"],              # [B, L_cap]
            "cap_mask": cap_enc["attention_mask"],         # [B, L_cap]
        }

    return collate


def make_vqa_collate(tokenizer, device):
    """
    Collate for Phase 2/3 VQA batches.
    Returns raw CLIP features + tokenised question/answer IDs.
    inputs_embeds is built in the training loop so connector gradients flow.
    Sequence (built in train loop): [BOS_emb, connector(feats), q_embs, a_embs, EOS_emb]
    Labels (built in train loop):   [-100]*(1+49+len(q)) + answer_ids + [EOS_id]
    """
    def collate(batch):
        feats_list, questions, answers, skills = zip(*batch)
        feats = torch.stack(feats_list)                    # [B, 49, 768] float32

        q_enc = tokenizer(list(questions), return_tensors="pt", padding=True,
                          truncation=True, max_length=32)
        a_enc = tokenizer(list(answers),   return_tensors="pt", padding=True,
                          truncation=True, max_length=16)
        return {
            "feats":   feats,                              # [B, 49, 768] float32
            "q_ids":   q_enc["input_ids"],                 # [B, Lq]
            "q_mask":  q_enc["attention_mask"],            # [B, Lq]
            "a_ids":   a_enc["input_ids"],                 # [B, La]
            "a_mask":  a_enc["attention_mask"],            # [B, La]
        }

    return collate


def make_alpaca_collate(tokenizer, device, max_length=128):
    """
    Text-only collate for Alpaca replay — NO visual tokens ever.
    """
    def collate(batch):
        enc = tokenizer(
            list(batch),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        # For LM loss: labels = input_ids (shift handled inside model)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
    return collate


# ── Infinite loader wrapper ──────────────────────────────────────────────────

def infinite_loader(dataloader: DataLoader):
    """Cycles a DataLoader indefinitely."""
    while True:
        yield from dataloader


# ── Top-level build function ─────────────────────────────────────────────────

def build_datasets(
    clip_model: CLIPModel,
    processor: CLIPImageProcessor,
    device: torch.device,
    cache_dir: str = "cache",
    seed: int = 42,
):
    """
    Build and return all Part A datasets.
    Returns dict with keys: train_feats, train_labels, test_feats, test_labels,
    caption_ds, vqa_train_ds, vqa_val_ds, alpaca_ds.
    """
    raw_train = CIFAR10(root="./data", train=True,  download=True, transform=transforms.ToTensor())
    raw_test  = CIFAR10(root="./data", train=False, download=True, transform=transforms.ToTensor())

    # Use PIL images for CLIPImageProcessor (it handles resize/normalise)
    raw_train_pil = CIFAR10(root="./data", train=True,  download=True)
    raw_test_pil  = CIFAR10(root="./data", train=False, download=True)

    train_idx = stratified_indices(raw_train.targets, n_per_class=1000, seed=seed)
    test_idx  = stratified_indices(raw_test.targets,  n_per_class=200,  seed=seed)

    train_feats, train_labels = build_clip_cache(
        raw_train_pil, train_idx, clip_model, processor, device,
        cache_path=os.path.join(cache_dir, "train_clip.pt"),
    )
    test_feats, test_labels = build_clip_cache(
        raw_test_pil, test_idx, clip_model, processor, device,
        cache_path=os.path.join(cache_dir, "test_clip.pt"),
    )

    caption_ds   = CaptionDataset(train_feats, train_labels)
    vqa_train_ds = VQADataset(train_feats, train_labels)
    vqa_val_ds   = VQADataset(test_feats,  test_labels)
    alpaca_ds    = AlpacaDataset(n=1000, seed=seed)

    # Verify CLIP normalisation is NOT ImageNet
    assert list(processor.image_mean) != [0.485, 0.456, 0.406], (
        "CLIPImageProcessor must use CLIP normalisation, not ImageNet defaults"
    )
    assert len(train_feats) == 10000, f"Train size wrong: {len(train_feats)}"
    assert len(test_feats) == 2000, f"Test size wrong: {len(test_feats)}"
    assert len(vqa_train_ds) == 50000, f"VQA train wrong: {len(vqa_train_ds)}"
    assert len(vqa_val_ds) == 10000, f"VQA val wrong: {len(vqa_val_ds)}"
    return {
        "train_feats": train_feats,
        "train_labels": train_labels,
        "test_feats": test_feats,
        "test_labels": test_labels,
        "caption_ds": caption_ds,
        "vqa_train_ds": vqa_train_ds,
        "vqa_val_ds": vqa_val_ds,
        "alpaca_ds": alpaca_ds,
        
    }
