"""
Part B VQ-VAE — from scratch
Architecture: Conv encoder → Vector Quantiser → Conv decoder
Supports both gradient-descent and EMA codebook updates, plus dead-code restart.

Loss (Eq. 2):
  L_VQ = ||x - D(z_q)||²   ← reconstruction
       + ||sg(z_e) - z_q||²  ← codebook  (moves codebook → encoder output)
       + β||z_e - sg(z_q)||² ← commitment (moves encoder → codebook)

Straight-through estimator:
  z_q_st = z_e + (z_q - z_e).detach()
  → forward: value of z_q; backward: gradient of z_e (bypasses argmin)
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


# ── Encoder ───────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """
    16×16×3 → 4×4×64
    Three conv layers with GroupNorm+ReLU.
    First two: stride=2 (16→8→4); third: stride=1 (preserve spatial).
    """
    def __init__(self, out_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # 16×16 → 8×8 (with padding=1 to handle stride-2 evenly)
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            # 8×8 → 4×4
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            # 4×4 → 4×4 (preserve)
            nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # [B, 64, 4, 4]


# ── Decoder ───────────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    """
    4×4×64 → 16×16×3
    Two ConvTranspose2d (upsample 4→8→16) + final Conv + Sigmoid.
    """
    def __init__(self, in_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # 4×4 → 8×8
            nn.ConvTranspose2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # 8×8 → 16×16
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # 16×16 → 16×16×3
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),  # outputs ∈ [0, 1] (images are float32 in [0,1])
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)  # [B, 3, 16, 16]


# ── Vector Quantiser ──────────────────────────────────────────────────────────

class VectorQuantiser(nn.Module):
    """
    Nearest-neighbour codebook lookup with straight-through estimator.
    Supports gradient-descent update (codebook as nn.Parameter)
    or EMA update (codebook as buffer, updated manually after backward).

    Dead-code restart: codes used fewer than `threshold` times in a batch
    are replaced by random encoder outputs from that batch.
    """

    def __init__(
        self,
        K: int   = 256,
        d: int   = 64,
        use_ema: bool = False,
        gamma: float  = 0.99,
        threshold: int = 2,
    ):
        super().__init__()
        self.K, self.d = K, d
        self.use_ema = use_ema
        self.gamma = gamma
        self.threshold = threshold

        # Codebook init: Uniform(-1/K, 1/K) as in assignment spec
        init = torch.zeros(K, d).uniform_(-1.0 / K, 1.0 / K)
        if use_ema:
            # Buffer (not Parameter): EMA updates are manual, never via optimizer
            self.register_buffer("codebook", init.clone())
            self.register_buffer("cluster_size", torch.ones(K))
            self.register_buffer("embed_sum",    init.clone())
        else:
            self.codebook = nn.Parameter(init)

        # Usage tracking (for perplexity computation)
        self.register_buffer("usage_counts", torch.zeros(K))

        # Stored for post-backward EMA step (set in forward, consumed in step_ema)
        self._pending_z   = None
        self._pending_idx = None

    def forward(self, z_e: torch.Tensor):
        """
        z_e: [B, 64, 4, 4]
        Returns:
          z_q    : [B, 64, 4, 4]  — quantised (for loss terms)
          z_q_st : [B, 64, 4, 4]  — straight-through (for decoder)
          z_e    : [B, 64, 4, 4]  — encoder output (for commitment loss)
          indices: [B, 16]        — codebook indices (for tokenisation)
        """
        B, C, H, W = z_e.shape
        # Flatten spatial: [B*16, 64]
        z_flat = z_e.permute(0, 2, 3, 1).reshape(-1, C)

        # Nearest-neighbour lookup: argmin ||z_e - e_k||²
        # Expanded form: ||z_e||² - 2·z_e·e_k^T + ||e_k||²
        z_sq   = (z_flat ** 2).sum(dim=1, keepdim=True)          # [N, 1]
        cb_sq  = (self.codebook ** 2).sum(dim=1, keepdim=True).T # [1, K]
        cross  = z_flat @ self.codebook.T                        # [N, K]
        dist   = z_sq - 2 * cross + cb_sq                        # [N, K]
        indices_flat = dist.argmin(dim=1)                        # [N]

        # Retrieve quantised vectors
        z_q_flat = self.codebook[indices_flat]                   # [N, 64]
        z_q = z_q_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)  # [B, 64, H, W]

        # Straight-through: forward=z_q value, backward=z_e gradient
        z_q_st = z_e + (z_q - z_e).detach()

        indices = indices_flat.reshape(B, H * W)                 # [B, 16]

        # Update usage tracking
        with torch.no_grad():
            self.usage_counts.zero_()
            self.usage_counts.scatter_add_(
                0, indices_flat,
                torch.ones(indices_flat.shape[0], device=z_e.device)
            )

        # EMA update (if enabled) — runs inside forward so indices/z_flat are available
        if self.use_ema and self.training:
            self._ema_update(z_flat, indices_flat)

        return z_q, z_q_st, z_e, indices

    @torch.no_grad()
    def _ema_update(self, z_flat: torch.Tensor, indices_flat: torch.Tensor):
        """
        EMA codebook update:
          N_k ← γ·N_k + (1-γ)·n_k
          m_k ← γ·m_k + (1-γ)·Σ_{i:k*_i=k} z_e^(i)
          e_k ← m_k / N_k
        Codebook MUST NOT be in optimizer when EMA is used.
        """
        K, d = self.K, self.d
        device = z_flat.device

        # Per-code counts and sum in this batch
        n_k = torch.zeros(K, device=device).scatter_add_(
            0, indices_flat, torch.ones(indices_flat.shape[0], device=device)
        )
        s_k = torch.zeros(K, d, device=device).scatter_add_(
            0, indices_flat.unsqueeze(1).expand(-1, d), z_flat
        )

        # Exponential moving average
        self.cluster_size.mul_(self.gamma).add_(n_k, alpha=1.0 - self.gamma)
        self.embed_sum.mul_(self.gamma).add_(s_k, alpha=1.0 - self.gamma)

        # Laplace smoothing to avoid division by zero
        N = self.cluster_size.sum()
        smoothed = (self.cluster_size + 1e-5) / (N + K * 1e-5) * N
        self.codebook.copy_(self.embed_sum / smoothed.unsqueeze(1))

        # Dead-code restart: replace unused codes with random encoder outputs
        dead = self.cluster_size < self.threshold
        if dead.any():
            n_dead = int(dead.sum().item())
            # perm = torch.randperm(z_flat.shape[0], device=device)[:n_dead]
            # self.codebook[dead] = z_flat[perm].clone()
            # # Reset EMA buffers for restarted codes
            # self.cluster_size[dead] = 1.0
            # self.embed_sum[dead] = z_flat[perm].clone()
            # If not enough samples, repeat
            if z_flat.shape[0] < n_dead:
                repeat_factor = (n_dead + z_flat.shape[0] - 1) // z_flat.shape[0]
                z_rep = z_flat.repeat(repeat_factor, 1)
            else:
                z_rep = z_flat

            # 🔴 IMPORTANT: perm must match z_rep size
            perm = torch.randperm(z_rep.shape[0], device=device)

            selected = z_rep[perm[:n_dead]].clone()

            self.codebook[dead] = selected
            self.cluster_size[dead] = 1.0
            self.embed_sum[dead] = selected

    def perplexity(self) -> float:
        """
        Codebook perplexity = exp(-Σ p_k log p_k)
        Max = K (uniform), min = 1 (collapse). Target ≥ 200.
        """
        counts = self.usage_counts
        total = counts.sum()
        if total == 0:
            return 1.0
        p = counts / total
        p = p[p > 0]
        entropy = -(p * p.log()).sum()
        return entropy.exp().item()

    def dead_code_count(self) -> int:
        return int((self.usage_counts < self.threshold).sum().item())


# ── Full VQ-VAE ───────────────────────────────────────────────────────────────

class VQVAE(nn.Module):
    def __init__(self, K=256, d=64, beta=0.25, use_ema=False, gamma=0.99, threshold=2):
        super().__init__()
        self.encoder   = Encoder(out_channels=d)
        self.quantiser = VectorQuantiser(K=K, d=d, use_ema=use_ema,
                                         gamma=gamma, threshold=threshold)
        self.decoder   = Decoder(in_channels=d)
        self.beta      = beta
        self.K         = K

    def encode(self, x: torch.Tensor):
        """Returns (z_q, z_q_st, z_e, indices)."""
        z_e = self.encoder(x)
        return self.quantiser(z_e)

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_q)

    def forward(self, x: torch.Tensor):
        z_e = self.encoder(x)
        z_q, z_q_st, z_e, indices = self.quantiser(z_e)
        x_recon = self.decoder(z_q_st)  # STE path for decoder gradient

        # Loss terms with correct stop-gradient placement:
        loss_recon    = F.mse_loss(x_recon, x)
        loss_codebook = F.mse_loss(z_q,        z_e.detach())  # sg(z_e)
        loss_commit   = F.mse_loss(z_e,        z_q.detach())  # sg(z_q)
        loss_vq       = loss_recon + loss_codebook + self.beta * loss_commit

        return x_recon, loss_vq, loss_recon, loss_codebook, loss_commit, indices

    def perplexity(self) -> float:
        return self.quantiser.perplexity()

    def dead_code_count(self) -> int:
        return self.quantiser.dead_code_count()

    @property
    def codebook(self) -> torch.Tensor:
        return self.quantiser.codebook


# ── Training loop ─────────────────────────────────────────────────────────────

def train_vqvae(
    vqvae: VQVAE,
    images: np.ndarray,           # [N, 16, 16, 3] float32
    train_idx: list[int],
    val_idx: list[int],
    device: torch.device,
    n_epochs: int = 80,
    batch_size: int = 64,
    lr: float = 3e-4,
    save_path: str = "weights/vqvae_best.pt",
    enforce_checks: bool = True,
    log_prefix: str = "",
    logger=None,
) -> dict:
    """
    Train VQ-VAE for n_epochs.
    When use_ema=True: exclude codebook from optimizer.
    Expected: recon MSE ≤ 0.01, perplexity ≥ 200, 0 dead codes after 80 epochs.
    """
    from torch.utils.data import TensorDataset, DataLoader

    imgs_t = torch.from_numpy(images).permute(0, 3, 1, 2)  # [N,3,16,16]
    train_imgs = imgs_t[train_idx]
    val_imgs   = imgs_t[val_idx]

    train_loader = DataLoader(TensorDataset(train_imgs), batch_size=batch_size,
                              shuffle=True, drop_last=True)
    val_loader   = DataLoader(TensorDataset(val_imgs),   batch_size=batch_size,
                              shuffle=False)

    vqvae = vqvae.to(device)

    # When EMA: exclude codebook from optimizer
    if vqvae.quantiser.use_ema:
        params = [p for n, p in vqvae.named_parameters() if "codebook" not in n]
    else:
        params = list(vqvae.parameters())

    optimizer = torch.optim.Adam(params, lr=lr)

    history = {
        "recon_mse": [], "total_loss": [],
        "perplexity": [], "dead_codes": [],
    }
    best_recon = float("inf")

    for epoch in range(n_epochs):
        vqvae.train()
        ep_recon, ep_loss = 0.0, 0.0
        n_batches = 0
        # Accumulate usage across the full epoch for epoch-level perplexity
        epoch_usage = torch.zeros(vqvae.K, device=device)

        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            x_recon, loss_vq, loss_recon, loss_cb, loss_cm, indices = vqvae(batch)
            loss_vq.backward()

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            ep_recon += loss_recon.item()
            ep_loss  += loss_vq.item()
            epoch_usage += vqvae.quantiser.usage_counts
            n_batches += 1

        ep_recon /= n_batches
        ep_loss  /= n_batches

        # Epoch-level perplexity (over all tokens seen this epoch)
        total = epoch_usage.sum()
        p = epoch_usage / total
        p = p[p > 0]
        ep_perp = (-(p * p.log()).sum()).exp().item()
        ep_dead = int((epoch_usage == 0).sum().item())

        history["recon_mse"].append(ep_recon)
        history["total_loss"].append(ep_loss)
        history["perplexity"].append(ep_perp)
        history["dead_codes"].append(ep_dead)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"recon={ep_recon:.5f} | loss={ep_loss:.5f} | "
                  f"perp={ep_perp:.1f} | dead={ep_dead}")
        if logger:
            logger.log_eval(f"{log_prefix}vqvae", step=epoch + 1,
                            recon_mse=round(ep_recon, 6),
                            total_loss=round(ep_loss, 6),
                            perplexity=round(ep_perp, 2),
                            dead_codes=ep_dead)

        if ep_recon < best_recon:
            best_recon = ep_recon
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(vqvae.state_dict(), save_path)

    print(f"\nBest recon MSE: {best_recon:.5f}")
    print(f"Final perplexity: {history['perplexity'][-1]:.1f} (target ≥ 200)")
    print(f"Final dead codes: {history['dead_codes'][-1]} (target: 0)")
    print(f"Checkpoint saved → {save_path}")

    # VERIFY: accumulate usage over full training set before reporting
    vqvae.eval()
    epoch_usage = torch.zeros(vqvae.K, device=device)
    with torch.no_grad():
        for (batch,) in train_loader:
            vqvae(batch.to(device))
            epoch_usage += vqvae.quantiser.usage_counts
    total = epoch_usage.sum()
    p = epoch_usage / total
    p = p[p > 0]
    verify_perp = (-(p * p.log()).sum()).exp().item()
    verify_dead = int((epoch_usage == 0).sum().item())
    print(f"[VERIFY] Codebook usage perplexity = {verify_perp:.1f}")
    print(f"[VERIFY] Dead codes remaining = {verify_dead}")
    vqvae.train()


    if enforce_checks:
        best_mse = min(history["recon_mse"])
        assert best_mse <= 0.015, \
            f"Reconstruction too high (best={best_mse:.5f}); try more epochs"
        assert history["perplexity"][-1] >= 200, "Codebook collapse"
        assert history["dead_codes"][-1] == 0, "Dead codes remain"


    return history


# ── Quantisation gap ──────────────────────────────────────────────────────────

# @torch.no_grad()
# # def compute_quantisation_gap(vqvae: VQVAE, images: np.ndarray, device: torch.device) -> float:
    # """
    # Δ = L_post - L_pre  (expected ≈ 1.8)
    # L_pre  = MSE(D(z_e), x)  — reconstruction using raw encoder output (no quantisation)
    # L_post = MSE(D(z_q), x)  — reconstruction using quantised latent
    # Δ ≥ 0: quantisation always degrades reconstruction relative to using z_e directly.
    # """
    # vqvae.eval().to(device)
    # imgs_t = torch.from_numpy(images[:256]).permute(0, 3, 1, 2).to(device)

    # l_pre_total, l_post_total, n = 0.0, 0.0, 0
    # for start in range(0, len(imgs_t), 64):
    #     batch = imgs_t[start:start+64]
    #     z_e = vqvae.encoder(batch)

    #     # ❗ FORCE true quantisation (no gradient tricks)
    #     with torch.no_grad():
    #         z_q, _, _, _ = vqvae.quantiser(z_e)
    #         z_q = z_q.detach()

    #     # Decode both
    #     x_pre  = vqvae.decoder(z_e.detach())
    #     x_post = vqvae.decoder(z_q.detach())

    #     l_pre_total  += F.mse_loss(x_pre, batch).item()
    #     l_post_total += F.mse_loss(x_post, batch).item()
    #     n += 1

    # return (l_post_total - l_pre_total) / n
@torch.no_grad()
def compute_quantisation_gap(vqvae, images, device):
    """
    Computes the quantisation gap Δ = L_post - L_pre.
    Evaluated as the Sum of Squared Errors (SSE) per image.
    """
    vqvae.eval().to(device)
    if isinstance(images, np.ndarray):
        x = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
    else:
        x = images.to(device)
    
    l_pre_sum = 0.0
    l_post_sum = 0.0
    n_samples = x.shape[0]
    batch_size = 64
    
    for start in range(0, n_samples, batch_size):
        batch = x[start:start+batch_size]
        
        # 1. Continuous Reconstruction (L_pre)
        z_e = vqvae.encoder(batch)
        x_pre = vqvae.decoder(z_e)
        
        # 2. Discrete Reconstruction (L_post)
        z_q, _, _, _ = vqvae.quantiser(z_e)
        x_post = vqvae.decoder(z_q)
        
        # Compute SSE per image (sum over C, H, W)
        sse_pre = F.mse_loss(x_pre, batch, reduction='none').reshape(batch.shape[0], -1).sum(dim=1)
        sse_post = F.mse_loss(x_post, batch, reduction='none').reshape(batch.shape[0], -1).sum(dim=1)
        
        l_pre_sum += sse_pre.sum().item()
        l_post_sum += sse_post.sum().item()
        
    l_pre = l_pre_sum / n_samples
    l_post = l_post_sum / n_samples
    
    gap = l_post - l_pre
    return gap

# ── Codebook analysis ─────────────────────────────────────────────────────────

@torch.no_grad()
def codebook_analysis(vqvae: VQVAE, images: np.ndarray, labels: list[int],
                      device: torch.device, save_dir: str = "plots"):
    """
    1. Usage histogram across all codebook entries
    2. 256×256 cosine similarity heatmap between codebook vectors
    3. Token map visualisation (6 val images, one per class)
    """
    os.makedirs(save_dir, exist_ok=True)
    vqvae.eval().to(device)

    # Run all images through to collect usage counts
    imgs_t = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
    all_indices = []
    for start in range(0, len(imgs_t), 64):
        batch = imgs_t[start:start+64]
        _, _, _, idx = vqvae.encode(batch)
        all_indices.append(idx.cpu())
    all_indices = torch.cat(all_indices, dim=0)  # [N, 16]

    # 1. Usage histogram
    counts = torch.zeros(vqvae.K)
    for idx in all_indices.view(-1):
        counts[idx] += 1
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.bar(range(vqvae.K), counts.numpy())
    ax.set_xlabel("Codebook index")
    ax.set_ylabel("Usage count")
    ax.set_title(f"Codebook Usage Histogram | Perp={vqvae.perplexity():.1f}")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "codebook_usage.png"), dpi=150)
    plt.close()

    # 2. Cosine similarity heatmap
    cb = F.normalize(vqvae.codebook.float(), dim=1)  # [K, 64]
    sim = cb @ cb.T  # [K, K]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim.cpu().numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    plt.colorbar(im, ax=ax)
    ax.set_title("Codebook Cosine Similarity (256×256)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "codebook_similarity.png"), dpi=150)
    plt.close()

    # 3. Token map visualisation: one image per class
    from part_b.dataset import CLASSES_B
    by_class = {}
    for i, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(i)

    fig, axes = plt.subplots(len(CLASSES_B), 3, figsize=(9, len(CLASSES_B) * 2))
    for row, cls_name in enumerate(CLASSES_B):
        idx = by_class[row][0]
        img = imgs_t[idx:idx+1]
        x_recon, _, _, _, _, indices = vqvae(img)

        axes[row, 0].imshow(img[0].permute(1,2,0).cpu().numpy())
        axes[row, 0].set_title(f"Original: {cls_name}", fontsize=7)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(x_recon[0].detach().permute(1,2,0).cpu().numpy())
        axes[row, 1].set_title("Reconstruction", fontsize=7)
        axes[row, 1].axis("off")

        token_map = indices[0].reshape(4, 4).cpu().numpy()
        axes[row, 2].imshow(token_map, cmap="tab20", vmin=0, vmax=vqvae.K-1)
        axes[row, 2].set_title(f"Indices (4×4)\n{token_map.flatten().tolist()}", fontsize=6)
        axes[row, 2].axis("off")

    plt.suptitle("Token Map Visualisation", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "token_maps.png"), dpi=150)
    plt.close()
    print(f"Codebook analysis saved → {save_dir}/")


# ── Training curve plot ───────────────────────────────────────────────────────

def plot_vqvae_history(history: dict, save_dir: str = "plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(history["recon_mse"])
    axes[0].axhline(0.01, color="red", linestyle="--", label="target ≤ 0.01")
    axes[0].set_title("Reconstruction MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["perplexity"])
    axes[1].axhline(200, color="green", linestyle="--", label="target ≥ 200")
    axes[1].set_title("Codebook Perplexity")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(history["dead_codes"])
    axes[2].axhline(0, color="green", linestyle="--", label="target: 0")
    axes[2].set_title("Dead Code Count")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "vqvae_training.png"), dpi=150)
    plt.close()
    print(f"VQ-VAE training curves → {save_dir}/vqvae_training.png")


# ── Verification ──────────────────────────────────────────────────────────────

def verify_vqvae():
    model = VQVAE(K=256, d=64, beta=0.25, use_ema=False)
    x = torch.randn(4, 3, 16, 16)
    x_recon, loss_vq, lr, lc, lcm, idx = model(x)
    assert x_recon.shape == (4, 3, 16, 16), f"Bad recon shape: {x_recon.shape}"
    assert idx.shape == (4, 16), f"Bad index shape: {idx.shape}"
    n = sum(p.numel() for p in model.parameters())
    print(f"VQVAE OK | params={n:,} (expected ≈187K)")
    print(f"  loss_vq={loss_vq.item():.4f} | loss_recon={lr.item():.4f} | "
          f"loss_cb={lc.item():.4f} | loss_commit={lcm.item():.4f}")


if __name__ == "__main__":
    verify_vqvae()
