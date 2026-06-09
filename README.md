# VulnSentry: Vulnerability Detection via EAST Transformer with Fourier Analysis Networks

Official implementation of VulnSentry — a lightweight yet effective model for detecting software vulnerabilities in source code. VulnSentry employs **EAST (Efficient Attention Skip Tanh)** Transformer blocks, which replace standard softmax attention with **linear attention** (O(N) complexity), LayerNorm with **DynamicTanh**, and the conventional MLP with a **Fourier Analysis Network (FAN)**. An **Adaptive Class-Probability Cross-Entropy (ACPCE)** loss dynamically reweights classes to address severe class imbalance in vulnerability datasets.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # edit .env to configure dataset, encoder, hyperparameters
```

## Usage

```bash
python train.py                          # train from scratch
python eval.py                           # evaluate with classification report & confusion matrix
python eval.py --checkpoint path/to.pt   # evaluate a specific checkpoint
```

## Project Structure

| File | Purpose |
|---|---|
| `config.py` | Loads all hyperparameters from `.env` |
| `model.py` | EAST Transformer, FAN, DynamicTanh, ACPCE Loss, VulnSentry model |
| `data.py` | Dataset loading (BigVul, RealVul, REVEAL, FFmpeg+Qemu), preprocessing, tokenization |
| `utils.py` | Metrics computation, collate function, inference loop |
| `train.py` | Training entry point |
| `eval.py` | Evaluation entry point |

## Key Components

- **Linear Multi-Head Attention** — φ(K)ᵀV formulation, reducing self-attention from O(N²) to O(N)
- **DynamicTanh** — learnable activation normalization (α, γ, β) replacing LayerNorm
- **Fourier Analysis Network (FAN)** — captures high-frequency patterns via explicit Fourier features (cos, sin) alongside nonlinear GELU projections
- **ACPCE Loss** — batch-adaptive inverse-frequency weighting with exponential scaling to handle class imbalance
- **Configurable Encoder** — supports CodeBERT, UnixCoder, CodeSage, and other HuggingFace pretrained models

## Datasets

Compatible with:
- **BigVul** (`trong269/BigVul_Dataset`)
- **RealVul** (`realvul/RealVul`)
- **REVEAL** (`trong269/REVEAL_Dataset`)
- **FFmpeg+Qemu** (`trong269/FFmpeg_Qemu_Dataset`)

Set `DATASET_NAME` in `.env` to switch between them.

## Citation

*Paper forthcoming.*
