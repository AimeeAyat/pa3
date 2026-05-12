"""
Part C: Per-class VQ-VAE training.

The shared VQ-VAE in Part B has no class-discriminative codebook structure —
the same dominant tokens appear across all 6 classes (verified empirically).

Fix: train one VQ-VAE per class using only that class's images.  Each class
then has its own 256 codebook entries that capture class-specific texture and
colour, making the LM's image-generation token distribution class-separable.

At generation time: generate tokens with the LM (conditioned on class prompt),
decode using the class-specific VQ-VAE for that class.
"""
import os
import numpy as np
import torch

from part_b.vqvae import VQVAE, train_vqvae
from part_b.dataset import CLASSES_B


def train_class_vqvaes(
    images: np.ndarray,           # [N, 16, 16, 3]  all training images
    labels: list[int],            # [N]              class index per image
    device: torch.device,
    n_epochs: int = 80,
    save_dir: str = "weights",
    logger=None,
) -> dict[str, str]:
    """
    Train one VQ-VAE per class and save checkpoints.
    Returns {cls_name: checkpoint_path}.
    """
    labels_arr = np.array(labels)
    ckpt_paths = {}

    for cls_idx, cls_name in enumerate(CLASSES_B):
        mask     = labels_arr == cls_idx
        cls_imgs = images[mask]           # ~800 train images per class (80/20 split)

        print(f"\n=== Class-conditional VQ-VAE: {cls_name} "
              f"({cls_imgs.shape[0]} images) ===")

        # 80/20 split within this class
        n       = len(cls_imgs)
        n_train = int(0.8 * n)
        rng     = np.random.default_rng(42)
        idx     = rng.permutation(n)
        train_idx = idx[:n_train].tolist()
        val_idx   = idx[n_train:].tolist()

        vqvae = VQVAE(K=256, d=64, beta=0.25, use_ema=True)
        save_path = os.path.join(save_dir, f"vqvae_class_{cls_name}.pt")

        hist = train_vqvae(
            vqvae, cls_imgs, train_idx, val_idx, device,
            n_epochs=n_epochs, batch_size=64, lr=3e-4,
            save_path=save_path,
            enforce_checks=False,        # small per-class dataset may not hit thresholds
            log_prefix=f"vqvae_{cls_name}_",
            logger=logger,
        )

        final_perp = hist["perplexity"][-1]
        final_mse  = hist["recon_mse"][-1]
        print(f"  {cls_name}: perp={final_perp:.1f}  MSE={final_mse:.5f}  → {save_path}")

        if logger:
            logger.log_phase_summary(f"vqvae_class_{cls_name}",
                                     final_perp=round(final_perp, 2),
                                     final_mse=round(final_mse, 6))

        ckpt_paths[cls_name] = save_path

    return ckpt_paths


def load_class_vqvaes(
    save_dir: str = "weights",
    device: str = "cpu",
) -> dict[str, VQVAE]:
    """Load all 6 per-class VQ-VAEs into a dict keyed by class name."""
    vqvaes = {}
    for cls_name in CLASSES_B:
        path = os.path.join(save_dir, f"vqvae_class_{cls_name}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Per-class VQ-VAE not found: {path}\n"
                "Run: python run_part_c.py --stage train_vqvae first."
            )
        vq = VQVAE(K=256, d=64, beta=0.25, use_ema=True)
        vq.load_state_dict(torch.load(path, map_location=device))
        vq.eval()
        vqvaes[cls_name] = vq
    return vqvaes


def encode_with_class_vqvaes(
    images: np.ndarray,
    labels: list[int],
    class_vqvaes: dict[str, VQVAE],
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """
    Tokenize each image using its class-specific VQ-VAE.
    Returns [N, 16] int tensor of codebook indices.
    """
    labels_arr  = np.array(labels)
    imgs_tensor = torch.from_numpy(images).permute(0, 3, 1, 2)   # [N,3,16,16]
    all_indices = torch.zeros(len(images), 16, dtype=torch.long)

    for cls_idx, cls_name in enumerate(CLASSES_B):
        mask    = np.where(labels_arr == cls_idx)[0]
        if len(mask) == 0:
            continue

        vqvae = class_vqvaes[cls_name].to(device)
        vqvae.eval()

        for start in range(0, len(mask), batch_size):
            batch_idx = mask[start:start + batch_size]
            batch     = imgs_tensor[batch_idx].to(device)
            with torch.no_grad():
                _, _, _, indices = vqvae.quantiser(vqvae.encoder(batch))
            all_indices[batch_idx] = indices.cpu()

        vqvae.cpu()

    return all_indices   # [N, 16]
