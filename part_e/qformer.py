"""
Part E — QFormer Connector
CLIP patch tokens (49×768) → M learnable-query visual tokens (M×960)

Query collapse prevention — two complementary approaches:

  1. Entropy regularisation  (Problem 1.2e)
       Maximise H(attn_i) across queries/heads.
       Prevents each query from focusing on a single patch.
       Operates on attention weights → can catch collapse early.

  2. Output orthogonality    (SOTA: VICReg / Barlow Twins style)
       Penalise off-diagonal Gram matrix entries of the query output matrix.
       Prevents two queries from producing identical output vectors even when
       their attention patterns differ. Directly addresses representation collapse.

Why two losses?  Entropy alone lets queries attend broadly but still output similar
embeddings (e.g. uniform attention over the same patches).  Orthogonality alone may
be insufficient if the model collapses during early attention training before outputs
diverge.  Together they guard different failure modes.

BLIP-2 (Li et al., ICML 2023) prevents collapse via multi-objective pre-training:
image-text contrastive (ITC) + image-grounded text generation (ITG) + image-text
matching (ITM).  Our penalty approach is a lightweight single-objective approximation.

Architecture note: nheads=15 matches SmolLM2-360M (d_head = 960/15 = 64).

Two root causes of collapse addressed structurally:
  - LayerNorm absorbs out_proj scaling (so rescaling out_proj does nothing to norms).
    Fix: a learnable scalar output_scale after LN gives direct control over token norms.
  - Small random init (0.02) makes all queries near-identical; caption gradient pushes
    them in the same direction uniformly.
    Fix: orthogonal init gives each query a distinct unit-norm direction from step 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── QFormer connector ─────────────────────────────────────────────────────────

class QFormerConnector(nn.Module):
    """
    M learnable query tokens cross-attend to 49 CLIP patch tokens.

    forward(z, return_attn=False) -> [B, M, d_lm]
    forward(z, return_attn=True)  -> ([B, M, d_lm], [B, nheads, M, 49])
    """

    def __init__(
        self,
        M: int = 32,
        d_clip: int = 768,
        d_lm: int = 960,
        nheads: int = 15,
    ):
        super().__init__()
        assert d_lm % nheads == 0, f"d_lm={d_lm} not divisible by nheads={nheads}"
        self.M = M
        self.d_lm = d_lm

        # Orthogonal init: each query starts as a distinct unit-norm vector.
        # Prevents all queries from receiving identical caption gradients from step 1.
        # nn.init.orthogonal_ fills a 2D matrix with orthonormal rows; we reshape back.
        _q = torch.empty(M, d_lm)
        nn.init.orthogonal_(_q)
        self.queries = nn.Parameter(_q.unsqueeze(0))          # [1, M, d_lm], ||q_i||=1

        # Cross-attention: Q from d_lm space, K/V from CLIP d_clip space
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_lm,
            num_heads=nheads,
            kdim=d_clip,
            vdim=d_clip,
            batch_first=True,
            dropout=0.0,
        )
        self.norm = nn.LayerNorm(d_lm)

        # Learnable scalar that multiplies the LN output.
        # LayerNorm normalises token norms to ~sqrt(d_lm)≈31 regardless of input scale,
        # so scaling out_proj (as originally coded) has no effect on r_norm.
        # output_scale directly controls the final token norm:
        #   init 0.1 → output norm ≈ 0.1 × sqrt(960) ≈ 3.1 ≈ typical text embed norm
        self.output_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, z: torch.Tensor, return_attn: bool = False):
        """
        z: [B, 49, 768]  CLIP patch tokens (CLS already discarded)
        returns [B, M, 960]  visual tokens in LM embedding space
        """
        B = z.shape[0]
        q = self.queries.expand(B, -1, -1)                   # [B, M, d_lm]
        out, attn_w = self.cross_attn(
            q, z, z,
            need_weights=True,
            average_attn_weights=False,                       # [B, nheads, M, 49]
        )
        out = self.output_scale * self.norm(out + q)          # scale after LN
        if return_attn:
            return out, attn_w
        return out

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Collapse prevention losses ────────────────────────────────────────────────

def entropy_regularization(attn_weights: torch.Tensor) -> torch.Tensor:
    """
    Maximise Shannon entropy of each query's attention distribution over patches.
    (Problem 1.2e approach.)

    attn_weights: [B, nheads, M, 49]
    Returns scalar ≥ 0; minimising it maximises entropy → spreads attention.
    """
    eps = 1e-9
    H = -(attn_weights * (attn_weights + eps).log()).sum(-1)  # [B, nheads, M]
    return -H.mean()                                          # negative mean entropy


def orthogonality_loss(visual_tokens: torch.Tensor) -> torch.Tensor:
    """
    Force query output vectors to be pairwise decorrelated.
    VICReg / Barlow-Twins style: penalise off-diagonal entries of the
    normalised Gram matrix of the batch-mean query embeddings.

    visual_tokens: [B, M, d_lm]
    Returns mean squared off-diagonal cosine similarity ∈ [0, 1].
    A value < 0.05 indicates well-separated queries.
    """
    q = visual_tokens.float().mean(0)                        # [M, d_lm] batch mean
    q_norm = F.normalize(q, dim=-1)                          # [M, d_lm]
    gram = q_norm @ q_norm.T                                 # [M, M]
    diag = torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
    return gram[~diag].pow(2).mean()


# ── Diagnostics ───────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_rnorm(visual_tokens: torch.Tensor, text_embeds: torch.Tensor) -> float:
    """r_norm = E[||V_i||_2] / E[||T_j||_2].  Target [0.3, 3.0] after Phase 1."""
    v = visual_tokens.reshape(-1, visual_tokens.shape[-1]).float()
    t = text_embeds.reshape(-1, text_embeds.shape[-1]).float()
    return (v.norm(dim=-1).mean() / (t.norm(dim=-1).mean() + 1e-8)).item()


@torch.no_grad()
def compute_collapse_metric(visual_tokens: torch.Tensor) -> float:
    """
    Mean pairwise cosine similarity between query output vectors. Range [-1, 1].
    Lower = more diverse.  Values > 0.5 signal collapse; ideal < 0.3.

    visual_tokens: [B, M, d_lm]
    """
    q = visual_tokens.float().mean(0)                        # [M, d_lm]
    q_norm = F.normalize(q, dim=-1)
    cos = q_norm @ q_norm.T                                  # [M, M]
    M = q_norm.shape[0]
    off_diag = ~torch.eye(M, dtype=torch.bool, device=cos.device)
    return cos[off_diag].mean().item()


def rescale_qformer_if_needed(
    connector: QFormerConnector,
    rnorm: float,
    lo: float = 0.3,
    hi: float = 3.0,
) -> float:
    """
    Bring r_norm into [lo, hi] by adjusting output_scale.
    output_scale linearly controls token norms (unlike out_proj which is absorbed by LN).
    """
    if lo <= rnorm <= hi:
        return 1.0
    scale = lo / (rnorm + 1e-8) if rnorm < lo else hi / (rnorm + 1e-8)
    connector.output_scale.data.mul_(scale)
    return scale


# ── Verification ──────────────────────────────────────────────────────────────

def verify_qformer(M: int = 32) -> None:
    qf = QFormerConnector(M=M)
    n  = qf.count_params()
    x  = torch.randn(4, 49, 768)

    out = qf(x)
    assert out.shape == (4, M, 960), f"Bad output shape: {out.shape}"

    out2, attn = qf(x, return_attn=True)
    assert out2.shape == (4, M, 960)
    assert attn.shape == (4, 15, M, 49), f"Bad attn shape: {attn.shape}"

    # Entropy and orthogonality losses should be differentiable
    loss_e = entropy_regularization(attn)
    loss_o = orthogonality_loss(out2)
    assert loss_e.requires_grad
    assert loss_o.requires_grad

    print(
        f"QFormerConnector OK | M={M} | params={n:,} "
        f"({n / 360e6 * 100:.3f}% of 360M LM)"
    )


if __name__ == "__main__":
    verify_qformer(M=32)
