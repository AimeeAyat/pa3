"""
Part B Vocabulary Expansion
Implements overlay embedding strategy + two-phase projector warm-up + embedding transplant.

Token ID layout:
  [0, 49152)   : original text tokens (frozen)
  49152        : <image>  special token
  49153        : </image> special token
  [49154, 49410): K=256 visual tokens (VIS_OFFSET + codebook_idx)

Overlay embedding strategy:
  Keep wte (49152×960) frozen.
  Add nn.Embedding(258, 960) for the 258 new rows.
  Forward hook swaps in overlay rows for token_ids >= V_TXT.
  Avoids 47M extra trainable params from full wte resize.

Ordering constraint (critical):
  resize_token_embeddings(V_TOTAL) → projector warm-up → embedding transplant → get_peft_model()
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


V_TXT       = 49152
IMG_START   = V_TXT        # <image>   token ID
IMG_END     = V_TXT + 1    # </image>  token ID
VIS_OFFSET  = V_TXT + 2    # visual token IDs = VIS_OFFSET + codebook_index
V_TOTAL     = V_TXT + 258  # = 49410


# ── Token ID helpers ──────────────────────────────────────────────────────────

def codebook_idx_to_token_id(k: int) -> int:
    """codebook index → LM token ID"""
    return VIS_OFFSET + k


def token_id_to_codebook_idx(token_id: int) -> int:
    """LM token ID → codebook index"""
    assert token_id >= VIS_OFFSET
    return token_id - VIS_OFFSET


def is_visual_token(token_id: int) -> bool:
    return VIS_OFFSET <= token_id < V_TOTAL


# ── Step 1: Resize vocabulary ─────────────────────────────────────────────────

def expand_vocabulary(lm, tokenizer) -> None:
    """
    Add <image>, </image>, and 256 visual tokens to the LM vocabulary.
    MUST be called BEFORE get_peft_model().
    """
    special_tokens = {"additional_special_tokens": ["<image>", "</image>"]}
    tokenizer.add_special_tokens(special_tokens)

    # resize_token_embeddings handles wte and lm_head simultaneously.
    # mean_resizing=False prevents fp16 covariance NaNs in HuggingFace
    lm.resize_token_embeddings(V_TOTAL, mean_resizing=False)

    # Verify
    assert lm.model.embed_tokens.weight.shape[0] == V_TOTAL, (
        f"Expected vocab {V_TOTAL}, got {lm.model.embed_tokens.weight.shape[0]}"
    )
    print(f"Vocabulary expanded: {V_TXT} → {V_TOTAL} tokens")
    print(f"  <image>={IMG_START}, </image>={IMG_END}, vis=[{VIS_OFFSET}, {V_TOTAL})")


# ── Overlay Embedding (alternative to full wte resize) ───────────────────────

class OverlayEmbedding(nn.Module):
    """
    Keeps the original wte frozen and maintains a small overlay embedding
    for the 258 new tokens (2 special + 256 visual).

    Forward hook on lm.model.embed_tokens replaces embeddings for token_ids >= V_TXT.
    """

    def __init__(self, d_lm: int = 960):
        super().__init__()
        # 258 rows: index 0 = <image>, index 1 = </image>, index 2..257 = visual tokens
        self.embed = nn.Embedding(258, d_lm)
        nn.init.zeros_(self.embed.weight)
        # Start with only special token rows trainable; visual rows trainable after transplant
        self._visual_trainable = False

    def init_special_from_text_mean(self, wte_weight: torch.Tensor) -> None:
        """Init <image> and </image> rows from mean of text embeddings."""
        with torch.no_grad():
            text_mean = wte_weight[:V_TXT].float().mean(dim=0)
            self.embed.weight[0] = text_mean  # <image>
            self.embed.weight[1] = text_mean  # </image>

    def set_visual_trainable(self, trainable: bool = True) -> None:
        self._visual_trainable = trainable
        self.embed.weight.requires_grad_(trainable)
        # Special token rows always trainable
        # (handled by optimizer param group)

    def forward_hook(self, module, input, output):
        """
        Called after embed_tokens forward.
        Replaces rows for token_ids >= V_TXT with overlay values.
        input[0]: token_ids [B, L]
        output:   embeddings [B, L, d]
        """
        token_ids = input[0]
        mask = token_ids >= V_TXT
        if not mask.any():
            return output

        overlay_ids = token_ids[mask] - V_TXT  # [n_visual]
        with torch.amp.autocast('cuda', enabled=False):
            overlay_emb = self.embed(overlay_ids).to(output.dtype)

        # NaN overlay values (e.g. from a bad VQ-VAE codebook or failed projector
        # warmup) would produce NaN hidden states in every downstream position that
        # attends to the visual prefix, making VQA loss NaN on every step.
        overlay_emb = torch.nan_to_num(overlay_emb, nan=0.0, posinf=1.0, neginf=-1.0)

        # Use torch.where instead of in-place indexed assignment: avoids version-counter
        # conflicts under gradient checkpointing that can silently corrupt gradients.
        full_overlay = torch.zeros_like(output)
        full_overlay[mask] = overlay_emb
        output = torch.where(mask.unsqueeze(-1), full_overlay, output)
        return output


def attach_overlay(lm, overlay: OverlayEmbedding) -> None:
    """Register the forward hook on lm.model.embed_tokens and lm_head."""
    lm.model.embed_tokens.register_forward_hook(overlay.forward_hook)
    
    # Intercept lm_head to dynamically compute logits for the new tokens
    # def lm_head_hook(module, args, output):
    #     hidden = args[0]
    #     with torch.amp.autocast('cuda', enabled=False):
    #         vis_logits = F.linear(hidden.float(), overlay.embed.weight.float())
    #     # Clamp to ±30: safe for fp16 log-softmax (avoids exp-overflow in naive softmax
    #     # paths and prevents the in-place clone trick that broke autograd under
    #     # gradient checkpointing with fp16).
    #     vis_logits = torch.clamp(vis_logits, min=-30.0, max=30.0).to(output.dtype)
    #     # torch.cat instead of in-place modification — avoids version-counter
    #     # conflicts that silently produce NaN when gradient checkpointing
    #     # recomputes the forward pass during backward.
    #     return torch.cat([output[..., :V_TXT], vis_logits], dim=-1)
        

    def lm_head_hook(module, args, output):
        hidden = args[0]
        with torch.amp.autocast('cuda', enabled=False):
            vis_logits = F.linear(hidden.float(), overlay.embed.weight.float())
        vis_logits = torch.clamp(vis_logits, min=-30.0, max=30.0).to(output.dtype)
        return torch.cat([output[..., :V_TXT], vis_logits], dim=-1)

    lm.lm_head.register_forward_hook(lm_head_hook)
    print("Overlay embedding hook attached to embed_tokens and lm_head")


# ── Step 2 & 3: Two-Phase Projector Warm-Up + Transplant ────────────────────

class CodebookProjector(nn.Module):
    """Linear projection P: R^64 → R^960 (Kaiming init)."""

    def __init__(self, d_cb: int = 64, d_lm: int = 960):
        super().__init__()
        self.linear = nn.Linear(d_cb, d_lm)
        nn.init.kaiming_uniform_(self.linear.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def projector_warmup(
    projector: CodebookProjector,
    codebook: torch.Tensor,  # [K, 64]
    text_embed_mean: torch.Tensor,  # [960]
    device: torch.device,
    n_epochs: int = 5,
    lr: float = 5e-4,
) -> CodebookProjector:
    """
    Phase 1: Train P to map codebook vectors into LM embedding space.
    Loss: MSE between P(c_k) and mean text embedding.
    This forces P to learn a geometrically sound mapping before transplant.
    """
    print("\n--- Projector Warm-Up ---")
    projector = projector.to(device)
    codebook  = codebook.to(device)
    target    = text_embed_mean.to(device).float()

    optimizer = torch.optim.Adam(projector.parameters(), lr=lr)

    for epoch in range(n_epochs):
        total_loss = 0.0
        # Iterate over all codebook vectors
        for k in range(0, len(codebook), 32):
            batch_cb = codebook[k:k+32].float()  # [32, 64]
            projected = projector(batch_cb)       # [32, 960]
            loss = F.mse_loss(projected, target.unsqueeze(0).expand_as(projected))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 1 == 0:
            print(f"  Warmup epoch {epoch+1}/{n_epochs} | loss={total_loss:.4f}")

    return projector


def embedding_transplant(
    lm,
    projector: CodebookProjector,
    codebook: torch.Tensor,  # [K, 64]
    overlay: OverlayEmbedding,
    device: torch.device,
    K: int = 256,
) -> None:
    """
    Phase 2: Write e_k ← P(c_k) into overlay visual token rows.
    After transplant: mark K visual rows as requires_grad=True.
    Discard projector from optimizer (it is no longer needed).

    Also initialises special token rows from text embedding mean.
    """
    print("\n--- Embedding Transplant ---")
    projector.eval()
    codebook = codebook.to(device).float()

    with torch.no_grad():
        # Init special tokens from text embedding mean
        text_mean = lm.model.embed_tokens.weight[:V_TXT].float().mean(dim=0)
        overlay.embed.weight[0] = text_mean  # <image>
        overlay.embed.weight[1] = text_mean  # </image>

        # Write projected codebook vectors into visual rows (indices 2..257)
        for k in range(K):
            emb = projector(codebook[k:k+1]).squeeze(0)  # [960]
            overlay.embed.weight[k + 2] = emb

    # Make all overlay rows trainable (special + visual)
    overlay.embed.weight.requires_grad_(True)

    # Verify norm ratio after transplant
    with torch.no_grad():
        vis_norms = overlay.embed.weight[2:].float().norm(dim=-1)
        txt_norms = lm.model.embed_tokens.weight[:V_TXT].float().norm(dim=-1)
        rnorm = vis_norms.mean().item() / (txt_norms.mean().item() + 1e-8)
    print(f"Norm ratio after transplant: {rnorm:.4f} (target: [0.3, 3.0])")

    if not (0.3 <= rnorm <= 3.0):
        print(f"  → WARNING: norm ratio {rnorm:.4f} out of range [0.3, 3.0]")
        scale = 1.0 / (rnorm + 1e-8)
        with torch.no_grad():
            overlay.embed.weight[2:] *= scale
        print(f"  → Rescaled visual rows by {scale:.4f}")


# ── Logit masking (inference time) ───────────────────────────────────────────

def mask_logits_for_text(logits: torch.Tensor) -> torch.Tensor:
    """
    VQA inference: block all visual token IDs.
    Sets logits[:, V_TXT:] = -inf so softmax gives zero probability.
    """
    masked = logits.clone()
    masked[..., V_TXT:] = float("-inf")
    return masked


def mask_logits_for_image(logits: torch.Tensor) -> torch.Tensor:
    """
    Allow:
    - visual tokens [VIS_OFFSET, V_TOTAL)
    - IMG_END

    Block everything else.
    Works for [B, L, V] logits.
    """
    masked = logits.clone()

    # Block everything
    masked[:] = float("-inf")

    # Allow visual tokens
    masked[..., VIS_OFFSET:V_TOTAL] = logits[..., VIS_OFFSET:V_TOTAL]

    # Allow </image>
    masked[..., IMG_END] = logits[..., IMG_END]

    return masked


# ── Norm ratio verification ───────────────────────────────────────────────────

@torch.no_grad()
def verify_norm_ratio(overlay: OverlayEmbedding, lm) -> float:
    vis_norms = overlay.embed.weight[2:].float().norm(dim=-1).mean().item()
    txt_norms = lm.model.embed_tokens.weight[:V_TXT].float().norm(dim=-1).mean().item()
    ratio = vis_norms / (txt_norms + 1e-8)
    status = "OK" if 0.2 <= ratio <= 5.0 else "OUT OF RANGE"
    print(f"Norm ratio (visual/text): {ratio:.4f} [{status}]")
    return ratio
