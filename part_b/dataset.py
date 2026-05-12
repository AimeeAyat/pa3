"""
Part B Dataset
- Procedurally generated 16×16 RGB synthetic images (6 classes)
- VQA dataset (4 templates × 4800 images = 19200 pairs)
- Image-gen dataset (3 cycling prompts per image)
- Alpaca replay (shared with Part A logic)
"""
import os
import random
import math
import colorsys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from part_b.vocab import VIS_OFFSET
from part_a.dataset import AlpacaDataset  # re-exported for part_b consumers

# ── Class definitions ─────────────────────────────────────────────────────────

CLASSES_B = ["spiral", "triangle", "circle", "cross", "checkerboard", "gradient"]

SYMMETRY_AXES = {
    "spiral":       "0",
    "triangle":     "3",
    "circle":       "infinite",
    "cross":        "4",
    "checkerboard": "4",
    "gradient":     "1",
}

GEO_OR_NOT = {c: "geometric" for c in CLASSES_B}  # all geometric in this toy set

VQA_TEMPLATES_B = [
    (
        "What shape is in this image?",
        lambda cls: cls,
        "recognition",
    ),
    (
        "Is there a {cls} in this image?",
        lambda cls: "yes",   # always true (image contains the shape)
        "binary",
    ),
    (
        "Is this shape geometric or non-geometric?",
        lambda cls: GEO_OR_NOT[cls],
        "abstraction",
    ),
    (
        "How many axes of symmetry does this shape have?",
        lambda cls: SYMMETRY_AXES[cls],
        "numerical",
    ),
]

IMAGE_GEN_TEMPLATES = [
    "Generate an image of a {cls}.",
    "Draw a {cls} shape.",
    "Create a picture showing a {cls}.",
]


# ── Augmentation helpers ──────────────────────────────────────────────────────

def _random_color(rng, min_saturation: float = 0.65, min_value: float = 0.55) -> np.ndarray:
    """Random vibrant RGB colour via HSV sampling — breaks per-class fixed palette."""
    h = rng.uniform(0.0, 1.0)
    s = rng.uniform(min_saturation, 1.0)
    v = rng.uniform(min_value, 1.0)
    return np.array(colorsys.hsv_to_rgb(h, s, v), dtype=np.float32)


def _augment_image(img: np.ndarray, rng,
                   max_rot: float = 25.0, max_trans: int = 2,
                   brightness_range: tuple = (0.75, 1.25)) -> np.ndarray:
    """
    Random rotation + translation + brightness jitter on a [H,W,3] float32 image.
    Rotation and translation use PIL bilinear resampling; black fill at borders.
    Keeps images on [0,1] float32.
    """
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))

    # Rotation — PIL rotates CCW; fillcolor keeps border black
    angle = rng.uniform(-max_rot, max_rot)
    pil = pil.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))

    # Translation via affine transform (PIL uses inverse mapping: tx, ty shift source)
    dx = int(rng.integers(-max_trans, max_trans + 1))
    dy = int(rng.integers(-max_trans, max_trans + 1))
    pil = pil.transform(pil.size, Image.AFFINE, (1, 0, dx, 0, 1, dy),
                        resample=Image.BILINEAR)

    out = np.array(pil, dtype=np.float32) / 255.0

    # Brightness jitter
    brightness = rng.uniform(*brightness_range)
    return np.clip(out * brightness, 0.0, 1.0)


# ── Procedural image generators ───────────────────────────────────────────────

def _make_spiral(size=16, rng=None, color=None) -> np.ndarray:
    """Archimedean spiral — random color, random turn count, random start angle."""
    rng = rng or np.random.default_rng()
    color = color if color is not None else _random_color(rng)
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size / 2, size / 2
    turns = rng.uniform(2.5, 5.0)                          # 2.5–5 full turns
    start = rng.uniform(0, 2 * math.pi)                    # random start angle
    n_pts = int(turns * 125)
    for t in np.linspace(0, turns * 2 * math.pi, n_pts):
        r = t / (turns * 2 * math.pi) * (size / 2 - 1)
        x = int(cx + r * math.cos(t + start))
        y = int(cy + r * math.sin(t + start))
        if 0 <= x < size and 0 <= y < size:
            img[y, x] = color
    img += rng.uniform(0, 0.04, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _make_triangle(size=16, rng=None, color=None) -> np.ndarray:
    """Filled triangle — random color, random vertex jitter (stays recognisable)."""
    rng = rng or np.random.default_rng()
    color = color if color is not None else _random_color(rng)
    img = np.zeros((size, size, 3), dtype=np.float32)
    jitter = int(size * 0.15)
    pts = np.array([
        [size // 2 + rng.integers(-jitter, jitter + 1), 1],
        [1 + rng.integers(0, jitter + 1),               size - 2],
        [size - 2 - rng.integers(0, jitter + 1),        size - 2],
    ])
    def _sign(p1, p2, p3):
        return (p1[0]-p3[0])*(p2[1]-p3[1]) - (p2[0]-p3[0])*(p1[1]-p3[1])
    for y in range(size):
        for x in range(size):
            p = (x, y)
            d1, d2, d3 = _sign(p, pts[0], pts[1]), _sign(p, pts[1], pts[2]), _sign(p, pts[2], pts[0])
            if not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0)):
                img[y, x] = color
    img += rng.uniform(0, 0.04, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _make_circle(size=16, rng=None, color=None) -> np.ndarray:
    """Filled or ring circle — random color, random radius, optional ring mode."""
    rng = rng or np.random.default_rng()
    color = color if color is not None else _random_color(rng)
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx = size / 2 + rng.uniform(-1.5, 1.5)
    cy = size / 2 + rng.uniform(-1.5, 1.5)
    r = rng.uniform(size / 2 - 3.0, size / 2 - 1.0)
    ring = rng.random() < 0.35                             # 35% chance of ring
    ring_width = rng.uniform(1.5, 2.5)
    for y in range(size):
        for x in range(size):
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            if ring:
                if (r - ring_width) ** 2 <= d2 <= r ** 2:
                    img[y, x] = color
            else:
                if d2 <= r ** 2:
                    img[y, x] = color
    img += rng.uniform(0, 0.04, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _make_cross(size=16, rng=None, color=None) -> np.ndarray:
    """Filled cross — random color, random arm thickness, random offset."""
    rng = rng or np.random.default_rng()
    color = color if color is not None else _random_color(rng)
    img = np.zeros((size, size, 3), dtype=np.float32)
    arm = rng.integers(max(1, size // 6), max(2, size // 4) + 1)
    cx = size // 2 + rng.integers(-1, 2)
    cy = size // 2 + rng.integers(-1, 2)
    img[max(0, cy-arm):min(size, cy+arm), :] = color
    img[:, max(0, cx-arm):min(size, cx+arm)] = color
    img += rng.uniform(0, 0.04, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _make_checkerboard(size=16, rng=None, color=None) -> np.ndarray:
    """Checkerboard — random cell size (2–4 px), random two-color palette."""
    rng = rng or np.random.default_rng()
    c1 = _random_color(rng, min_saturation=0.0, min_value=0.75)   # light
    c2 = _random_color(rng, min_saturation=0.5, min_value=0.1)    # dark
    img = np.zeros((size, size, 3), dtype=np.float32)
    cell = rng.integers(2, 5)                                      # 2, 3, or 4 px
    for y in range(size):
        for x in range(size):
            img[y, x] = c1 if ((y // cell) + (x // cell)) % 2 == 0 else c2
    img += rng.uniform(0, 0.03, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _make_gradient(size=16, rng=None, color=None) -> np.ndarray:
    """Linear gradient — random direction (H, V, or diagonal), random color pair."""
    rng = rng or np.random.default_rng()
    c_start = _random_color(rng)
    c_end   = _random_color(rng)
    img = np.zeros((size, size, 3), dtype=np.float32)
    direction = rng.integers(0, 3)                                 # 0=H, 1=V, 2=diagonal
    for y in range(size):
        for x in range(size):
            if direction == 0:
                t = x / (size - 1)
            elif direction == 1:
                t = y / (size - 1)
            else:
                t = (x + y) / (2 * (size - 1))
            img[y, x] = (1 - t) * c_start + t * c_end
    img += rng.uniform(0, 0.04, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


_GENERATORS = {
    "spiral":       _make_spiral,
    "triangle":     _make_triangle,
    "circle":       _make_circle,
    "cross":        _make_cross,
    "checkerboard": _make_checkerboard,
    "gradient":     _make_gradient,
}


def generate_dataset(n_per_class: int = 1000, seed: int = 42) -> tuple[np.ndarray, list[int]]:
    """
    Generate n_per_class synthetic 16×16 images for each of 6 classes.

    Augmentations applied per image:
      - Random foreground / palette colours (breaks fixed per-class colour)
      - Shape-specific structural variation (turn count, vertex jitter, radius, etc.)
      - Random rotation ±25°, translation ±2 px (PIL bilinear)
      - Random brightness jitter 0.75–1.25×
      - Random background tint (subtle, low-intensity)

    Returns (images [N,16,16,3] float32, labels [N] int).
    """
    rng_master = np.random.default_rng(seed)
    images, labels = [], []
    for cls_idx, cls_name in enumerate(CLASSES_B):
        gen_fn = _GENERATORS[cls_name]
        for i in range(n_per_class):
            sub_rng = np.random.default_rng(rng_master.integers(0, 2**31))

            # Random foreground colour passed into the generator
            fg_color = _random_color(sub_rng)

            # Generate base image
            img = gen_fn(size=16, rng=sub_rng, color=fg_color)

            # Random background tint — add a faint colour wash to the black bg
            bg_tint = sub_rng.uniform(0, 0.12, (1, 1, 3)).astype(np.float32)
            # Only tint pixels that are near-black (background)
            is_bg = img.max(axis=2, keepdims=True) < 0.15
            img = np.where(is_bg, img + bg_tint, img)

            # Rotation + translation + brightness
            # Checkerboard: limit rotation to ±12° to keep pattern intact
            max_rot = 12.0 if cls_name == "checkerboard" else 25.0
            img = _augment_image(img, sub_rng, max_rot=max_rot, max_trans=2)

            images.append(img)
            labels.append(cls_idx)
    images = np.array(images, dtype=np.float32)   # [N, 16, 16, 3]
    return images, labels


def stratified_split_b(images, labels, train_frac=0.8, seed=42):
    """80/20 stratified split."""
    rng = random.Random(seed)
    by_class = {}
    for i, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(i)
    train_idx, val_idx = [], []
    for cls_indices in by_class.values():
        shuffled = cls_indices[:]
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * train_frac)
        train_idx.extend(shuffled[:cut])
        val_idx.extend(shuffled[cut:])
    return train_idx, val_idx


def visualise_grid(images, labels, n_per_class=5, save_path="plots/synthetic_grid.png"):
    """6×5 grid showing all classes."""
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES_B), n_per_class,
                             figsize=(n_per_class * 1.5, len(CLASSES_B) * 1.5))
    by_class = {}
    for i, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(i)
    for row, cls_name in enumerate(CLASSES_B):
        cls_indices = by_class[row][:n_per_class]
        for col, idx in enumerate(cls_indices):
            axes[row, col].imshow(np.clip(images[idx], 0, 1))
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(cls_name, fontsize=8, rotation=90)
    plt.suptitle("Synthetic Dataset (6 classes × 5 samples)", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Grid saved → {save_path}")


# ── Datasets ──────────────────────────────────────────────────────────────────

class SyntheticVQADataset(Dataset):
    """
    4 VQA templates × N images = 4N pairs.
    Pre-tokenized visual token IDs stored (not re-encoded each step).
    Returns (image_tensor [3,16,16], vq_indices [16], question_str, answer_str, skill_str).
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: list[int],
        vq_indices: torch.Tensor,  # [N, 16] pre-encoded codebook indices
    ):
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2)  # [N,3,16,16]
        self.labels = labels
        self.vq_indices = vq_indices  # [N, 16]
        self.pairs = []
        for img_idx in range(len(labels)):
            for t_idx in range(len(VQA_TEMPLATES_B)):
                self.pairs.append((img_idx, t_idx))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_idx, t_idx = self.pairs[idx]
        cls_name = CLASSES_B[self.labels[img_idx]]
        q_template, ans_fn, skill = VQA_TEMPLATES_B[t_idx]
        question = q_template.replace("{cls}", cls_name)
        answer = ans_fn(cls_name)
        return self.vq_indices[img_idx], question, answer, skill


class SyntheticImageGenDataset(Dataset):
    """
    One prompt per image, 3 cycling templates.
    Returns (vq_indices [16], prompt_str).
    """

    def __init__(self, images: np.ndarray, labels: list[int], vq_indices: torch.Tensor):
        self.labels = labels
        self.vq_indices = vq_indices

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        cls_name = CLASSES_B[self.labels[idx]]
        template = IMAGE_GEN_TEMPLATES[idx % len(IMAGE_GEN_TEMPLATES)]
        prompt = template.format(cls=cls_name)
        return self.vq_indices[idx], prompt


# ── Pre-encoding helper ───────────────────────────────────────────────────────

def encode_all_images(vqvae, images: np.ndarray, device: torch.device,
                      batch_size: int = 64) -> torch.Tensor:
    """
    Run all images through the frozen VQ-VAE encoder to get codebook indices.
    Returns [N, 16] int tensor (4×4 = 16 spatial positions).
    Move vqvae to CPU after to free GPU memory.
    """
    vqvae.eval()
    vqvae = vqvae.to(device)
    all_indices = []

    imgs_tensor = torch.from_numpy(images).permute(0, 3, 1, 2)  # [N,3,16,16]

    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = imgs_tensor[start:start+batch_size].to(device)
            _, _, _, indices = vqvae.encode(batch)  # indices: [B, 16]
            all_indices.append(indices.cpu())

    vqvae.cpu()  # Free GPU memory before LM training
    return torch.cat(all_indices, dim=0)  # [N, 16]


# ── Collate functions ─────────────────────────────────────────────────────────

def make_vqa_collate_b(tokenizer, lm, device, V_TXT=49152):
    """
    VQA collate for Part B (discrete tokens via input_ids + overlay embedding).
    Sequence: [BOS, <image>, v0..v15, </image>, question_tokens, answer_tokens, EOS]
    Labels:   [-100] * prefix_len + answer_ids + [EOS_id]
    """
    IMG_START = V_TXT
    IMG_END   = V_TXT + 1
    VIS_OFF   = V_TXT + 2

    def collate(batch):
        vq_indices, questions, answers, _ = zip(*batch)
        B = len(questions)

        # Build input_ids for each sample
        all_ids, all_labels = [], []
        for b in range(B):
            vis_ids = vq_indices[b] + VIS_OFF  # [16] codebook → token IDs
            q_ids   = tokenizer.encode(questions[b], add_special_tokens=False)
            a_ids   = tokenizer.encode(answers[b],   add_special_tokens=False)
            bos     = tokenizer.bos_token_id
            eos     = tokenizer.eos_token_id

            ids = (
                [bos, IMG_START]
                + vis_ids.tolist()
                + [IMG_END]
                + q_ids
                + a_ids
                + [eos]
            )

            assert all(
                (tid < V_TXT) or (tid == IMG_START) or (tid == IMG_END) or (tid >= VIS_OFFSET)
                for tid in ids
            ), "Invalid token ID in forbidden range"
            
            
            prefix_len = 2 + 16 + 1 + len(q_ids)  # BOS + <img> + vis + </img> + q
            lbls = [-100] * prefix_len + a_ids + [eos]

            all_ids.append(ids)
            all_labels.append(lbls)

        # Pad (left-pad for decoder-only: tokenizer.padding_side="left")
        max_len = max(len(ids) for ids in all_ids)
        pad_id  = tokenizer.pad_token_id or tokenizer.eos_token_id

        padded_ids, padded_masks, padded_labels = [], [], []
        for ids, lbls in zip(all_ids, all_labels):
            pad_len = max_len - len(ids)
            padded_ids.append(    [pad_id] * pad_len + ids)
            padded_masks.append(  [0]      * pad_len + [1] * len(ids))
            padded_labels.append( [-100]   * pad_len + lbls)

        
        return {
            "input_ids":      torch.tensor(padded_ids,    dtype=torch.long, device=device),
            "attention_mask": torch.tensor(padded_masks,  dtype=torch.long, device=device),
            "labels":         torch.tensor(padded_labels, dtype=torch.long, device=device),
        }

    return collate


def make_imggen_collate(tokenizer, device, V_TXT=49152):
    """
    Image-generation collate.
    Sequence: [BOS, prompt_tokens, <image>, v0..v15, </image>, EOS]
    Labels:   [-100] prefix up to + including <image>, then vis_ids + [IMG_END] + [EOS]
    """
    IMG_START = V_TXT
    IMG_END   = V_TXT + 1
    VIS_OFF   = V_TXT + 2

    def collate(batch):
        vq_indices, prompts = zip(*batch)
        B = len(prompts)

        all_ids, all_labels = [], []
        for b in range(B):
            vis_ids = vq_indices[b] + VIS_OFF
            p_ids   = tokenizer.encode(prompts[b], add_special_tokens=False)
            bos     = tokenizer.bos_token_id
            eos     = tokenizer.eos_token_id

            ids = [bos] + p_ids + [IMG_START] + vis_ids.tolist() + [IMG_END] + [eos]
            # Prefix: BOS + prompt + <image>  (gradient only on image tokens + </image> + EOS)
            prefix_len = 1 + len(p_ids) + 1
            lbls = [-100] * prefix_len + vis_ids.tolist() + [IMG_END] + [eos]

            all_ids.append(ids)
            all_labels.append(lbls)

        max_len = max(len(ids) for ids in all_ids)
        pad_id  = tokenizer.pad_token_id or tokenizer.eos_token_id

        padded_ids, padded_masks, padded_labels = [], [], []
        for ids, lbls in zip(all_ids, all_labels):
            pad_len = max_len - len(ids)
            padded_ids.append(    [pad_id] * pad_len + ids)
            padded_masks.append(  [0]      * pad_len + [1] * len(ids))
            padded_labels.append( [-100]   * pad_len + lbls)

        return {
            "input_ids":      torch.tensor(padded_ids,    dtype=torch.long, device=device),
            "attention_mask": torch.tensor(padded_masks,  dtype=torch.long, device=device),
            "labels":         torch.tensor(padded_labels, dtype=torch.long, device=device),
        }

    return collate


def make_alpaca_collate_b(tokenizer, device, max_length=128):
    """Text-only Alpaca collate — identical to Part A, no visual tokens."""
    def collate(batch):
        enc = tokenizer(list(batch), return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
        ids   = enc["input_ids"].to(device)
        mask  = enc["attention_mask"].to(device)
        lbls  = ids.clone()
        lbls[mask == 0] = -100
        return {"input_ids": ids, "attention_mask": mask, "labels": lbls}
    return collate


def infinite_loader_b(dataloader: DataLoader):
    while True:
        yield from dataloader


# ── Top-level build ───────────────────────────────────────────────────────────

def build_datasets_b(vqvae, device, n_per_class=1000, seed=42, cache_dir="cache_b"):
    """
    Build all Part B datasets.
    vqvae must already be trained. Images are pre-encoded.
    Returns dict with all datasets.
    """
    cache_path = os.path.join(cache_dir, "synthetic_data.pt")

    if os.path.exists(cache_path):
        data = torch.load(cache_path, map_location="cpu")
        images    = data["images"].numpy()
        labels    = data["labels"]
        vq_train  = data["vq_train"]
        vq_val    = data["vq_val"]
        train_idx = data["train_idx"]
        val_idx   = data["val_idx"]
    else:
        print("Generating synthetic dataset...")
        images, labels = generate_dataset(n_per_class=n_per_class, seed=seed)
        train_idx, val_idx = stratified_split_b(images, labels, seed=seed)

        print("Pre-encoding images with VQ-VAE...")
        train_imgs = images[train_idx]
        val_imgs   = images[val_idx]
        vq_train   = encode_all_images(vqvae, train_imgs, device)
        vq_val     = encode_all_images(vqvae, val_imgs, device)

        os.makedirs(cache_dir, exist_ok=True)
        torch.save({
            "images": torch.from_numpy(images),
            "labels": labels,
            "vq_train": vq_train,
            "vq_val":   vq_val,
            "train_idx": train_idx,
            "val_idx":   val_idx,
        }, cache_path)

    train_labels = [labels[i] for i in train_idx]
    val_labels   = [labels[i] for i in val_idx]
    train_images = images[train_idx]
    val_images   = images[val_idx]

    assert len(train_images) == int(0.8 * len(images)), "Train split wrong"
    assert len(val_images) == int(0.2 * len(images)), "Val split wrong"
    assert vq_train.shape[1] == 16, "VQ tokens must be 16"


    return {
        "train_images": train_images,
        "val_images":   val_images,
        "train_labels": train_labels,
        "val_labels":   val_labels,
        "vq_train":     vq_train,
        "vq_val":       vq_val,
        "vqa_train_ds": SyntheticVQADataset(train_images, train_labels, vq_train),
        "vqa_val_ds":   SyntheticVQADataset(val_images,   val_labels,   vq_val),
        "imggen_ds":    SyntheticImageGenDataset(train_images, train_labels, vq_train),
    }
