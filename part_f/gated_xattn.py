"""
Part F — Flamingo-style Gated Cross-Attention Connector
Spec formula (Problem 1.2):  z̃l = zl + tanh(αl) CrossAttn(zl, Z W_V)

Key architectural differences from Parts A (MLP) and E (QFormer):
  • No visual tokens in the LM input sequence — sequence length is unchanged
  • CLIP patches are never concatenated; they are attended to inside the LM
  • The gate α(0)=0 means the model starts as a pure LM (no visual influence)
    and gradually learns to open the gate during training
  • Only the first LM layer is wrapped (spec Problem 1.2g)

What a single-layer version can/cannot learn vs full Flamingo:
  CAN:  inject visual context into layer-0 hidden states; these propagate
        upward through all 32 layers via the residual stream.
  CANNOT: refresh visual grounding at deeper abstraction levels; in full
          Flamingo every k-th layer has its own XAttn, so the visual signal
          is re-injected at multiple representation depths.

Parameter count (single layer):
  norm_q      :   960×2            =      1 920
  Q proj      :   960×960 + 960    =    922 560
  K proj      :   768×960 + 960    =    738 240
  V proj      :   768×960 + 960    =    738 240
  out_proj    :   960×960 + 960    =    922 560
  alpha       :   1                =          1
  ─────────────────────────────────────────────
  Single layer:                     ≈  3 323 521
  Full Flamingo (32 layers):         ≈ 106 352 672  (~29.5% of 360M LM)
"""
import torch
import torch.nn as nn


# ── Gated cross-attention layer ───────────────────────────────────────────────

class GatedCrossAttentionLayer(nn.Module):
    """
    Single Flamingo-style gated cross-attention layer.

    z̃ = z + tanh(α) × CrossAttn(LN(z), clip_patches)

    α initialised to 0 → gate = tanh(0) = 0 → zero visual influence at init.
    The LM therefore starts identically to the original pretrained model.
    """

    def __init__(
        self,
        d_lm:   int = 960,
        d_clip: int = 768,
        nheads: int = 15,     # matches SmolLM2-360M: d_head = 960/15 = 64
    ):
        super().__init__()
        assert d_lm % nheads == 0
        self.norm_q     = nn.LayerNorm(d_lm)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_lm,
            num_heads=nheads,
            kdim=d_clip,
            vdim=d_clip,
            batch_first=True,
            dropout=0.0,
        )
        # Gate: α(0) = 0  →  tanh(α(0)) = 0  (closed gate at init)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        hidden_states: torch.Tensor,   # [B, L, d_lm]
        clip_patches:  torch.Tensor,   # [B, 49, d_clip]
    ) -> torch.Tensor:
        # Always run in fp32 so gradients are fp32 (GradScaler-compatible).
        # This mirrors the MLP/QFormer connector pattern in Parts A and E.
        # Cast output back to the LM's dtype (fp16 in Phases 2/3) before returning
        # so the rest of the LlamaDecoderLayer sees the expected dtype.
        orig_dtype = hidden_states.dtype
        h    = hidden_states.float()
        z    = clip_patches.float()
        gate = torch.tanh(self.alpha)
        q    = self.norm_q(h)
        xout, _ = self.cross_attn(q, z, z)
        return (h + gate * xout).to(orig_dtype)

    def gate_value(self) -> float:
        return torch.tanh(self.alpha).item()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Wrapper that injects gated XAttn before a LlamaDecoderLayer ──────────────

class GatedXAttnWrapper(nn.Module):
    """
    Replaces lm.model.layers[0] with:
        hidden_states = xattn(hidden_states, clip_patches)   ← gated XAttn
        return block(hidden_states, *args, **kwargs)          ← original layer

    CLIP patches are provided via set_clip_feats() before each LM forward call.
    They persist through all autoregressive generation steps automatically.
    For text-only (Alpaca replay) batches call set_clip_feats(None).
    """

    def __init__(self, block: nn.Module, xattn: GatedCrossAttentionLayer):
        super().__init__()
        self.block  = block
        self.xattn  = xattn
        self._z: torch.Tensor | None = None   # CLIP patches [B, 49, 768]

    def set_clip_feats(self, z: torch.Tensor | None) -> None:
        """Call before lm.forward() / lm.generate() for each batch."""
        self._z = z

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if self._z is not None:
            hidden_states = self.xattn(hidden_states, self._z)
        return self.block(hidden_states, *args, **kwargs)


# ── Helpers ───────────────────────────────────────────────────────────────────

def insert_gated_xattn(
    lm: nn.Module,
    d_lm:   int = 960,
    d_clip: int = 768,
    nheads: int = 15,
) -> GatedXAttnWrapper:
    """
    Replace lm.model.layers[0] with a GatedXAttnWrapper.
    Returns the wrapper so callers can call set_clip_feats().
    Must be called BEFORE apply_lora so peft can traverse the modified tree.
    """
    # Move to LM's device but keep fp32 — GradScaler cannot unscale fp16 gradients,
    # so trainable adapter parameters must stay fp32 (same convention as LoRA adapters).
    ref     = next(lm.parameters())
    xattn   = GatedCrossAttentionLayer(d_lm=d_lm, d_clip=d_clip, nheads=nheads)
    xattn   = xattn.to(device=ref.device)          # device only, dtype stays fp32
    wrapper = GatedXAttnWrapper(lm.model.layers[0], xattn)
    lm.model.layers[0] = wrapper
    return wrapper


def get_wrapper(lm: nn.Module) -> GatedXAttnWrapper:
    w = lm.model.layers[0]
    assert isinstance(w, GatedXAttnWrapper), "Call insert_gated_xattn first"
    return w


# ── Verification ──────────────────────────────────────────────────────────────

def verify_gated_xattn() -> None:
    layer = GatedCrossAttentionLayer()

    # Gate must be exactly 0 at init → no visual influence before training
    assert layer.alpha.item() == 0.0, "α must initialise to 0"
    assert layer.gate_value() == 0.0, "tanh(0) must be 0"

    h = torch.randn(2, 10, 960)
    z = torch.randn(2, 49, 768)
    out = layer(h, z)
    assert out.shape == h.shape, f"Bad output shape: {out.shape}"

    # With gate=0, output == input
    assert torch.allclose(out, h, atol=1e-6), "Gate=0 → output must equal input"

    n = layer.count_params()
    print(
        f"GatedCrossAttentionLayer OK | params={n:,} "
        f"({n / 360e6 * 100:.3f}% of 360M)\n"
        f"  Full 32-layer equiv: {n*32:,} ({n*32/360e6*100:.2f}% of 360M)"
    )


if __name__ == "__main__":
    verify_gated_xattn()
