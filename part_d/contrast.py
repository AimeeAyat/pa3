"""
Part D: InfoNCE contrastive loss + VICReg variance regularisation.

InfoNCE (both directions averaged):
  L = -½ [ mean_i log exp(sim(v_i,t_i)/τ) / Σ_j exp(sim(v_i,t_j)/τ)
          + mean_i log exp(sim(t_i,v_i)/τ) / Σ_j exp(sim(t_i,v_j)/τ) ]

VICReg variance term (Bardes et al. 2022) — applied to visual embeddings:
  L_var = mean_d relu(γ - std_d(V))
  Unlike uniformity loss, this has NON-ZERO gradient at total collapse
  (when std=0 the loss=γ and gradient=max), so it can actually break the
  connector collapse caused by Phase 1 caption training.
"""
import torch
import torch.nn.functional as F


def infonce_loss(
    visual_emb: torch.Tensor,   # [B, D]  L2-normalised
    text_emb: torch.Tensor,     # [B, D]  L2-normalised
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric InfoNCE over a batch of matched (visual, text) pairs."""
    B = visual_emb.shape[0]
    sim = visual_emb @ text_emb.T / temperature          # [B, B]
    labels = torch.arange(B, device=visual_emb.device)
    loss_v2t = F.cross_entropy(sim,   labels)
    loss_t2v = F.cross_entropy(sim.T, labels)
    return (loss_v2t + loss_t2v) / 2


def variance_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    VICReg variance term (Bardes et al. 2022).
    Penalises any embedding dimension whose std across the batch is < gamma.
    Critical property: gradient is NON-ZERO even when all embeddings are
    identical (std=0 → loss=gamma → maximum gradient), unlike uniformity
    loss whose gradient vanishes at collapse.
    """
    std = torch.sqrt(z.var(dim=0) + 1e-4)               # [D] per-dimension std
    return F.relu(gamma - std).mean()


# kept for backward compatibility if anything imported it
def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    sq_pdist = torch.pdist(z, p=2).pow(2)
    return sq_pdist.mul(-t).exp().mean().log()


def build_contrastive_embeddings(
    connector,
    lm,
    tokenizer,
    vqa_batch: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Extract normalised visual and text embeddings from a VQA batch.

    Visual: connector(CLIP feats) → mean over 49 patch tokens → L2-norm
            (gradient flows through connector — it is the alignment adapter)
    Text:   LM last hidden state of last real token → L2-norm  (no_grad)
            Using the LM's contextualised hidden state instead of raw token
            embeddings gives a semantically grounded target for the connector.
            no_grad keeps the LM gradient path clean for VQA training.
    """
    feats  = vqa_batch["feats"].to(device).float()      # [B, 49, 768]
    q_ids  = vqa_batch["q_ids"].to(device)
    q_mask = vqa_batch["q_mask"].to(device)

    # Visual: [B, 49, 960] → mean → [B, 960]  (gradient flows here)
    vis_tokens = connector(feats).to(torch.float32)
    vis_mean   = vis_tokens.mean(dim=1)                 # [B, 960]
    vis_norm   = F.normalize(vis_mean, dim=-1)

    # Text: last-token hidden state from LM (no gradient — LM is not the adapter)
    with torch.no_grad():
        with torch.amp.autocast("cuda"):
            lm_out = lm(input_ids=q_ids, attention_mask=q_mask,
                        output_hidden_states=True)
    q_hidden    = lm_out.hidden_states[-1].float()      # [B, Lq, 960]
    last_idx    = q_mask.sum(dim=1) - 1                 # [B]
    last_hidden = q_hidden[torch.arange(q_hidden.size(0), device=device), last_idx]
    text_norm   = F.normalize(last_hidden, dim=-1)      # [B, 960]

    return vis_norm, text_norm
