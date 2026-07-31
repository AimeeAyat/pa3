# PA3: Discrete Vision-Language Models (DVLM)

Research implementation of discrete and continuous vision-language model architectures, focusing on visual token compression and catastrophic forgetting during multi-task fine-tuning.

## What This Is

This repository contains a complete implementation of two approaches to connecting vision encoders (CLIP) with language models (SmolLM2-360M):

1. **Part A: Continuous Connector** — Direct projection of CLIP visual features into LM embedding space via an MLP connector, trained with supervised language replay.
2. **Part B: Discrete VQ-VAE** — Learned discrete visual tokens via Vector Quantized Variational Autoencoders, enabling efficient image reconstruction and generation tasks.
3. **Part C & D: Extensions** — Per-class VQ-VAEs with classifier-free guidance for improved generation, and contrastive alignment for stronger modality pairing.

The project explores trade-offs between model capacity, training stability (catastrophic forgetting), and generation quality across visual question-answering and image generation tasks.

## Stack

- **Language:** Python 3.8+
- **Framework / Runtime:** PyTorch 2.1+, Hugging Face Transformers 4.40+, PEFT (Parameter-Efficient Fine-Tuning)
- **Key Libraries:**
  - `transformers` — CLIP, SmolLM2 language model, LoRA fine-tuning
  - `peft` — LoRA adapters for efficient fine-tuning
  - `datasets` — Alpaca dataset, CIFAR-10 loading
  - `umap-learn`, `matplotlib`, `scikit-learn` — visualization and analysis

## How It's Organized

```
.
├── run_part_*.py              5 main entry points (Part A–F)
├── part_a/
│   ├── connector.py           MLP connector architecture
│   ├── dataset.py             CIFAR-10 + VQA dataset pipelines
│   ├── train.py               Phase 1/2/3 training + ablations
│   ├── evaluate.py            VQA metrics, modality gap, UMAP
│   └── logger.py              Structured logging to JSON
├── part_b/
│   ├── vqvae.py               VQ-VAE architecture + training
│   ├── dataset.py             Synthetic shape dataset
│   ├── train.py               Projector warm-up, vocabulary expansion
│   └── evaluate.py            VQA + image generation metrics
├── part_c/
│   ├── vqvae_class.py         Per-class VQ-VAE variants
│   └── cfg_generation.py      Classifier-free guidance for generation
├── part_d/
│   └── contrastive.py         InfoNCE alignment loss
├── coding_answers.md          Detailed results & analysis
├── requirements.txt
└── plots/, logs/              Generated training curves & artifacts
```

**How it fits together:**

1. **Data Pipeline:** CIFAR-10 images preprocessed via CLIP's image processor (224×224 normalization). Captions and VQA questions generated from templates.
2. **Part A Flow:** CLIP encodes image → 49 spatial patch tokens. Connector (MLP) projects 768-dim CLIP features into 960-dim LM space. LoRA adapter fine-tunes LM on VQA + Alpaca replay.
3. **Part B Flow:** Synthetic dataset (6 classes, 16×16 RGB). VQ-VAE trained end-to-end with EMA codebook updates. Projector aligns codebook entries to LM embeddings. LM generates discrete token sequences, decoded by frozen VQ-VAE.
4. **Training Strategy:** Phase 1 (connector warm-up) → Phase 2 (multi-task SFT + language replay) → Phase 3 (VQA alignment). Forgetting ratio R monitored to detect catastrophic forgetting (target: R < 1.3).

## How to Run It

### Prerequisites

```bash
pip install -r requirements.txt
```

Requires GPU (tested on NVIDIA A100 with 40GB VRAM; ~7GB peak for Part A baseline).

### Part A: Continuous Connector VLM

**Baseline run (all phases):**
```bash
python run_part_a.py --device cuda
```

**With norm loss regulariser (Task A-C5):**
```bash
python run_part_a.py --device cuda --norm_loss
```

**LoRA rank ablation (Figure from Task A-C6):**
```bash
python run_part_a.py --device cuda --ablation rank
```

**Expected output:**
- `weights/connector_phaseA1.pt`, `connector_phaseA3.pt`
- `logs/training_history.json`, `logs/hyperparams.json`, `logs/generations.jsonl`
- `plots/training_curves_phase2.png`, `plots/training_curves_phase3.png`
- **VQA accuracy:** ~95.6% overall; R (forgetting ratio): 0.716 (well below 1.3 threshold)

### Part B: Discrete VQ-VAE

**Full pipeline (VQ-VAE training → projector warm-up → fine-tuning):**
```bash
python run_part_b.py --device cuda
```

**LoRA rank ablation:**
```bash
python run_part_b.py --device cuda --ablation rank
```

**Expected output:**
- `weights/vqvae_best.pt` — VQ-VAE checkpoint
- `logs_b/training_history.json` — VQA accuracy 100%, R: 0.464–0.925 depending on replay weight
- `plots_b/codebook_usage.png` — histogram of token usage across 256 codebook entries
- Generated images (noisy without per-class training): `plots_b/generated*.png`

### Part C: Per-Class VQ-VAEs + Classifier-Free Guidance

```bash
python run_part_c.py --device cuda
```

Trains 6 separate VQ-VAEs (one per class) and applies classifier-free guidance during generation for improved visual fidelity.

### Part D: Contrastive Cross-Modal Alignment

```bash
python run_part_d.py --device cuda
```

Adds InfoNCE contrastive loss to Phase 2 to align visual and text embeddings on the unit sphere (fixes negative `cross_matched` scores from Part A).

## Try Asking

**About ablations:**
- What does the LoRA rank sweep show for forgetting ratio R in Part B?
- How does classifier-free guidance improve image generation quality in Part C?

**About the modality gap:**
- Why does the modality gap increase in Phase 1 (Part A, Task A-C5)?
- What's the difference between `within_visual` and `cross_matched` scores?

**About generation failures:**
- Why do generated images in Part B show "noisy blobs"? (Hint: codebook collapse & class-overlapping regions)
- How does per-class training in Part C fix this?

## Reference

Full numerical results, per-class breakdowns, and error analysis are in **`coding_answers.md`**.

**Key metrics tracked:**

| Component | Metric | Baseline (Part A) |
|-----------|--------|------------------|
| VQA Accuracy | Overall | 95.6% |
| Forgetting Ratio | R | 0.716 |
| Perplexity | PPL (phase 3) | 6.50 |
| Modality Gap | MG | 1.276 |
| Compute | Peak VRAM | 6.97 GB |
| Training Time | Total | 101.24 min |

---

**License:** Internal — Course assignment (DVLM PA3)  
**Author:** [rabiaaslam92](https://github.com/rabiaaslam92)
