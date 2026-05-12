"""
Part A MLP Connector
CLIP patch space (768-dim) → LM hidden space (960-dim)

Architecture: Linear(768,960) – GELU – Linear(960,960)
Kaiming init is the PyTorch default for nn.Linear with weight_init='kaiming_uniform_'.
Trainable params: 768*960 + 960 + 960*960 + 960 = 1,659,840  (~1.66 M, ~0.46% of 360M LM)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPConnector(nn.Module):
    def __init__(self, d_clip: int = 768, d_lm: int = 960):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_clip, d_lm),
            nn.GELU(),
            nn.Linear(d_lm, d_lm),
        )
        # Kaiming init already applied by default; no override needed.

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: [B, 49, 768]  CLIP patch tokens (CLS already discarded)
        returns: [B, 49, 960]  visual tokens in LM embedding space
        """
        return self.proj(z)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Norm ratio diagnostic ────────────────────────────────────────────────────

@torch.no_grad()
def compute_rnorm(
    visual_tokens: torch.Tensor,  # [N, 49, 960] or [N*49, 960]
    text_embeds: torch.Tensor,    # [M, 960] or [M, L, 960]
) -> float:
    """
    r_norm = E[||V_i||_2] / E[||T_j||_2]
    Should be in [0.3, 3.0] before Phase 2.
    Outside this range: rescale connector or add L_norm regulariser.
    """
    v = visual_tokens.reshape(-1, visual_tokens.shape[-1]).float()
    t = text_embeds.reshape(-1, text_embeds.shape[-1]).float()
    v_norm = v.norm(dim=-1).mean().item()
    t_norm = t.norm(dim=-1).mean().item()
    return v_norm / (t_norm + 1e-8)


@torch.no_grad()
def rescale_connector_if_needed(
    connector: MLPConnector,
    rnorm: float,
    lo: float = 0.3,
    hi: float = 3.0,
) -> float:

    if lo <= rnorm <= hi:
        return 1.0

    if rnorm < lo:
        scale = lo / (rnorm + 1e-8)
    else:  # rnorm > hi
        scale = hi / (rnorm + 1e-8)

    last_linear: nn.Linear = connector.proj[-1]
    last_linear.weight.data.mul_(scale)
    if last_linear.bias is not None:
        last_linear.bias.data.mul_(scale)

    return scale


# ── Norm alignment loss (optional, Task A-C5) ────────────────────────────────

def norm_alignment_loss(
    visual_tokens: torch.Tensor,  # [B, 49, 960]
    text_embeds: torch.Tensor,    # [B, L, 960]
) -> torch.Tensor:
    """
    L_norm = (E||V_i|| - E||T_j||)^2
    Weight suggested by assignment: 1e-2
    Reduces the modality gap caused by norm mismatch.
    """
    v_norm = visual_tokens.float().norm(dim=-1).mean()
    t_norm = text_embeds.float().norm(dim=-1).mean()
    return (v_norm - t_norm) ** 2


# ── Verification helper ──────────────────────────────────────────────────────

def verify_connector():
    conn = MLPConnector()
    n = conn.count_params()
    # Expected: 768*960 + 960 + 960*960 + 960 = 737280 + 921600 + 1920 = 1660800
    # (slight variation due to bias terms: 768*960+960 + 960*960+960)
    assert 1_600_000 <= n <= 1_700_000, f"Unexpected param count: {n}"
    x = torch.randn(4, 49, 768)
    out = conn(x)
    assert out.shape == (4, 49, 960), f"Unexpected output shape: {out.shape}"
    print(f"MLPConnector OK | params={n:,} ({n/360e6*100:.3f}% of 360M)")


if __name__ == "__main__":
    verify_connector()
