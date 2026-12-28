# AMP Generator: Conditional Transformer for Antimicrobial Peptide Design

**Laksh Goel, Arnav Raj, Vijay Balaji**  
Indian Institute of Technology Delhi  
`{cs1230848, cs5221652, cs5231103}@iitd.ac.in`

---

## Overview

De novo antimicrobial peptide (AMP) generation is the task of designing short, novel amino acid sequences that mimic the physicochemical and structural properties of real AMPs while staying distinct from known databases. This repository is our course assignment submission for COL870 at IIT Delhi, trained entirely from scratch on the instructor-provided dataset with no pretrained models.

The ideas and results developed in this assignment—reaching a `0.830` 6-component aggregate and `0.781` 8-component aggregate against our earlier baselines on the official demo grader—served as our starting point and motivated us to participate in the main [AMP Challenge on Kaggle](https://www.kaggle.com/competitions/amp-challenge/overview). Our competition submission repository is available at [github.com/lakshgoel5/amp_challenge](https://github.com/lakshgoel5/amp_challenge).

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/lakshgoel5/amp-generator-COL870.git
cd amp-generator-COL870
```

### 2. Set up the environment
```bash
uv sync
```
*(If dependency installation fails, run `uv sync --fresh`.)*

### 3. Train (optional; reproduces `checkpoint/`)
```bash
uv run train
```
Reads `data/training/training.fasta` and trains `PeptideLM` from scratch. Defaults: `30` epochs, batch size `256`, AdamW learning rate `3e-4`, OneCycleLR schedule, and automatic device selection (`cuda`, `mps`, or `cpu`). The committed checkpoint achieved a validation loss of `1.654`.

### 4. Generate (uses the committed checkpoint)
```bash
uv run generate
```
Samples a pool of `8,000` valid novel peptides and shortlists `1,000` into `generate/library.fasta`. Runs deterministically on CPU in about `7` minutes on a laptop (reruns produce byte-identical output). Optional flags include `--seed` (`20260910`), `--pool-size` (`8000`), `--select-proposals` (`12000`), `--charge-shift` (`1`), `--fkea-bandwidth-scale` (`0.10`), and `--fkea-weight` (`1`).

### Output Files

| File | Command | Description | Count |
|---|---|---|---|
| `checkpoint/lm.pt` | `train` | Trained `PeptideLM` weights, config, and validation loss (`1.654`) | `4,779,526` parameters |
| `checkpoint/cond.json` | `train` | Quantile edges (15 each for charge and moment) plus `[length, charge, moment]` bucket-ID triples for each training peptide (sampled during generation) | `43,911` triples |
| `checkpoint/meta.json` | `train` | Training run metadata (generator name, seed, best loss, early-stop flag) | JSON summary |
| `generate/library.fasta` | `generate` | Final unique, novel antimicrobial peptide library (8–50 residues) | `1,000` sequences |

## How It Works

### Generation Pipeline

![Generation Pipeline](assets/pipeline.png)

*Figure 1: End-to-end generation pipeline from training AMPs to the deterministic 1,000-peptide library.*

1. **Subset Conditioning and Pool Generation** (`generate.py`, `conditioning.py`):  
   Length (43 bins), net charge at pH 7.0 (16 quantile bins), and mean Eisenberg hydrophobic moment (16 quantile bins) are encoded from the training corpus and stored in `checkpoint/cond.json`. At generation time, each candidate draws a real condition triple from a training peptide and shifts its charge bucket up by `+1` to keep the library cationic. `PeptideLM` samples sequences autoregressively on CPU until `8,000` candidates pass filtering.
2. **Hard-Constraint Filtering** (`filtering.py`):  
   Every sampled sequence is checked for valid canonical amino acids, length within `[8, 50]` residues, uniqueness inside the pool, and zero exact overlap with `antibacterial.fasta`.
3. **Self-Embedding FKEA Swap-Search Shortlist** (`select.py`, `fkea_proxy.py`, `surrogate.py`):  
   Each pool sequence and up to `3,000` training reference peptides are embedded by mean-pooling the final hidden states of `PeptideLM` with all condition fields masked (no external pretrained model is used). A fixed-length swap search (`12,000` proposals) then selects `1,000` sequences to maximize the geometric mean of four surrogates:
   - **FBD (AMPs)** via `1 / (1 + FBD)` against reference embeddings,
   - **Authenticity** (fraction of designs farther from their nearest neighbor in training than that neighbor's own nearest training neighbor),
   - **Conformity** (kernel density percentile of `(moment, charge)` relative to 5-fold cross-validated training peptides), and
   - **FKEA Proxy** (Rényi kernel entropy at $\alpha = 2$ over the Gaussian squared-kernel matrix at bandwidth `0.10 × median pairwise squared distance`, updated in $O(1)$ per swap using maintained row sums).
4. **Determinism**:  
   Every random draw goes through a seeded `numpy` generator, sampling runs on CPU regardless of GPU availability, and the swap search executes a fixed number of proposals rather than a wall-clock timeout. Rerunning `uv run generate` produces byte-identical FASTA files.

### Model Architecture (`PeptideLM`)

![PeptideLM Architecture](assets/peptide_lm.png)

*Figure 2: `PeptideLM` decoder-only transformer (6 layers, 8 heads, width 256, 4,779,526 parameters).*

- **Token + Position Embedding:** Maps each amino acid (plus `PAD`, `BOS`, `EOS`) and its position to a 256-dim vector.
- **6 Physicochemical Scales:** Projects fixed per-residue features (Eisenberg and Kyte-Doolittle hydrophobicity, side-chain charge, volume, and Chou-Fasman α-helix / β-sheet propensities) into width 256.
- **Condition Vector:** Sums learned embeddings for length, charge, and hydrophobic moment buckets; each field is independently masked with probability `0.3` during training (OmegAMP-style) so any subset can be specified at inference.
- **Add Gated Condition:** Injects the condition vector into every layer through a learned scalar gate (initialized at `0.10`; final values across layers 1–6 are `0.04, 0.08, 0.11, 0.12, 0.13, 0.09`).
- **Transformer Blocks:** Pre-norm causal self-attention and feed-forward sublayers with residual skip connections (`+`).
- **Output Projection:** Final Layer Norm followed by a linear head tied to the token embeddings, predicting probabilities over the next residue.

### Results and Design History

On the official demo grader (`amp-grader-demo`, ESM-2 `t6_8M` + amPEPpy), the final library achieved `0.852` Diversity, `1.000` Novelty, `0.844` FBD (AMPs), `0.731` Authenticity, `0.672` Conformity, `0.922` FBD margin, `0.830` 6-component aggregate, and `0.781` 8-component aggregate when scored alongside our earlier libraries (Markov-5: `0.761`).

See [RESULTS.md](RESULTS.md) for the full grader breakdown and reproduction command, and [design_decisions/](design_decisions/) for data analysis, ablations, and earlier model explorations (Markov-5, BiGRU VAE with RealNVP prior correction). The earlier Markov-5 submission is tagged `markov5-submitted`.

## Repository Structure

```text
amp-generator-COL870/
├── assets/
│   ├── pipeline.png            # End-to-end generation pipeline diagram (Figure 1)
│   ├── peptide_lm.png          # PeptideLM transformer architecture diagram (Figure 2)
│   └── GRU.png                 # Reference GRU cell diagram
├── checkpoint/
│   ├── lm.pt                   # Committed PeptideLM checkpoint (4,779,526 parameters)
│   └── cond.json               # Quantile edges and 43,911 [length, charge, moment] triples
├── design_decisions/           # Analysis scripts and notes (data, Markov, models, VAE)
├── src/amp_generator/
│   ├── train.py                # Entry point: `uv run train`
│   ├── generate.py             # Entry point: `uv run generate`
│   ├── model.py                # LMConfig, PeptideLM, residue scales, embedding helper
│   ├── lm.py                   # Vocabulary, gated transformer block, batching, CPU sampler
│   ├── conditioning.py         # Bucketization and random condition masking
│   ├── descriptors.py          # Net charge (pH 7.0) and Eisenberg hydrophobic moment
│   ├── filtering.py            # Hard-constraint filter (alphabet, length, overlap)
│   ├── select.py               # Fixed-proposal swap-search shortlist
│   ├── fkea_proxy.py           # O(1)-update Rényi kernel entropy (FKEA) proxy
│   ├── surrogate.py            # Fréchet distance, KDE density, pairwise distances
│   └── fasta.py                # FASTA reader and writer
├── pyproject.toml              # Package metadata, dependencies, CLI scripts
├── uv.lock                     # Locked dependency versions
├── RESULTS.md                  # Official demo grader metrics and caveats
└── LICENSE                     # MIT License
```

## Notes

### LLM
1. Valid peptides are 8 to 50 in length, making 43 valid buckets for length
2. Charge and mement have 16 buckets each. These bucket boundaries are pre computed before tarining.
3. Token embeddings are 256 dimensional, and tied to output heads.
4. 51 positional embeddings are learned by backprop (for position 0 to 50)
5. conditional vector is sum of 3 lookup tables: length, charge and moment, and added to each position in the peptide
6. Decoder only causal self attention
7. What goes inside: Token Embedding + Position Embedding + Condition Vector + Linear(6 residue chemistry scales)
8. Token Embedding + Position Embedding + Condition Vector matters ther most for training.
9. At inference, same triplet of length, charge and moment is passed from BOS to EOS.
10. EOS token is banned(using -inf) for first 8 positions, to make min length 8
11. Charge+1 is done only dueing inference

### Selection
1. No extrenal model used for peptide vector. Average final hidden state of transformer, per peptide, for single 256dim vector per peptide.
2. FBD, Authenticity and FKEA use those 256 dim vectors.
3. During swapping each peptide, all these 3 are upodated in O(1). Done using simple maths.
4. Conformity computed using (hydrophobic_moment, charge) of each peptide.

### Initialization

- **Embeddings & Linear layers:** Sampled from $\mathcal{N}(0, 0.02^2)$ with biases set to `0` (GPT-2 style); output projection weights are tied to the token embedding matrix.
- **Per-layer condition gates:** Set to `0.1` in all 6 blocks so layers start close to unconditioned behavior and learn how much condition signal to inject.
- **LayerNorms:** PyTorch defaults (scale `1.0`, bias `0.0`).
- **6 physicochemical scales:** Fixed constants standardized to zero mean and unit variance across the 20 amino acids (all zeros for `PAD`, `BOS`, `EOS`; not trained).