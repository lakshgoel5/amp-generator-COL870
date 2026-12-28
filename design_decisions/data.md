# Data Analysis
## Overlap Check

### training.fasta vs antibacterial.fasta

| File | Records | Unique sequences |
| --- | ---: | ---: |
| `antibacterial.fasta` | 39,448 | 39,448 |
| `training.fasta` | 43,911 | 43,911 |
| **Overlap** | — | **39,448 (89.84% of training)** |

`antibacterial.fasta` is a strict subset of `training.fasta` — every one of its
39,448 sequences appears in training, none extra. Since assignment forbids emitting any sequence identical to one in `antibacterial.fasta`, 89.84% of the corpus we train on is banned from the output. Only the remaining 4,463 training sequences are legal to emit verbatim.

### training.fasta vs background.fasta

Only 56 sequences (0.13% of training) are shared. The generic background set is essentially clean, though those 56 are real AMPs sitting in it labelled as non-AMP.

**Implication for generation.** 

A memorising model gets ~90% of its samples rejected by the novelty filter, and the survivors are not a random 10% — they are biased toward that longer, defensin-like corner. The filter-and-retry loop would then quietly reshape the library away from the AMP distribution while still reporting a 100% constraint pass, hurting FBD (AMPs) and Conformity. Worth logging the length histogram and C/K/L fractions of *surviving* samples against training, not just the survival rate.

## Length

Those 4,463 are not a random remainder; they sit at a different length:

| Subset | n | Mean | Median | Std | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| training | 43,911 | 19.9 | 19.0 | 9.8 | 8 | 50 |
| antibacterial | 39,448 | 18.7 | 18.0 | 8.9 | 8 | 50 |
| background | 225,126 | 19.2 | 20.0 | 4.8 | 8 | 25 |
| training − antibacterial | 4,463 | 30.6 | 30.0 | 11.3 | 8 | 50 |

**What the lengths tell us.**

- *The emittable leftovers are shifted, not skewed.* Median 30.0 vs 19.0 with min and max unchanged at 8/50 — the whole distribution moved, so this is not a few long outliers.
- *`background.fasta` is length-truncated, not just non-AMP.* It stops at 25 residues while training runs to 50. So FBD (generic) is partly measuring a length gap rather than composition, and scores favourably for a reason that has nothing to do with AMP-specific structure. Treat a large FBD (generic) as weak evidence.
- *Padding at max length 50 wastes ~60% of positions.* Mean length 19.9 means three of every five tokens are `<PAD>`. Length bucketing or packed batches are worth it, but the model must still reach 50 — the 99th percentile is exactly 50, so the tail is real and cannot be truncated away.

## Charge, Hydrophobicity and Amphiphilicity

Run with `biochem_stats.py`. All three properties are computed from the sequence
alone — nothing here is read from a file.

| Subset | n | Charge | sd | GRAVY | sd | Moment | sd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| training | 43,911 | 2.58 | 3.28 | −0.28 | 0.97 | 0.50 | 0.21 |
| antibacterial | 39,448 | 2.63 | 3.28 | −0.29 | 1.01 | 0.50 | 0.22 |
| background | 225,126 | 0.39 | 2.32 | −0.08 | 0.88 | 0.40 | 0.15 |
| training − antibacterial | 4,463 | 2.17 | 3.24 | −0.20 | 0.62 | 0.46 | 0.17 |

### What the three numbers mean

**Charge** is the net electrical charge at pH 7. Some amino acids carry a positive
charge (K, R, H), some negative (D, E), and the two ends of the peptide add a bit
of each. We add them up with the Henderson–Hasselbalch equation.

**GRAVY** (Grand Average of Hydropathy) is *how much* the peptide avoids water.
Every amino acid has a score on the Kyte–Doolittle scale — Ile is +4.5 (greasy),
Arg is −4.5 (water-loving) — and GRAVY is the average over the sequence. Positive
means greasy overall, negative means water-loving.

**Moment** (Eisenberg hydrophobic moment) is *how the greasy residues are
arranged*. Coil the peptide into a helix and see whether the greasy ones all end
up on one side. Two peptides can have the same GRAVY while one has all its greasy
residues on a single face (high moment — it can slide into a membrane) and the
other has them scattered (low moment — it cannot). GRAVY cannot tell these apart,
which is why we compute both.

### Validating the charge function

`antibacterial.fasta` has a `charge=` value in each header, computed by whoever
built the MarLys dataset. Our function reproduces those 39,448 values with a mean
absolute error of **0.049**, so the implementation is sound.

This step matters because the annotations exist *only* for `antibacterial.fasta`.
For the 4,463 unannotated leftovers, and for every peptide our model generates,
there is no value to check against. So we verify the function where ground truth
exists, then trust it where it does not.

### The main finding: positive charge is the AMP signal

AMPs sit at **+2.58** average charge; generic background peptides at **+0.39**.
That is a gap of over two charge units. GRAVY barely separates the two (−0.28 vs
−0.08) and moment separates them only modestly (0.50 vs 0.40).

This matches the biology: AMPs work by sticking to bacterial membranes, which are
negatively charged, so being positive is the mechanism rather than a side effect.

### Why this is useful

1. **We can score ourselves for free.** If a generated library comes out near
   charge +2.5 with sd ~3.3, it is sitting where real AMPs sit. If it drifts
   toward +0.4 we have generated generic protein. Fast feedback without running
   the grader. Note this is *not* a proxy for the Conformity metric — calibration
   showed generic peptides outscore real AMPs on Conformity, so matching the AMP
   charge distribution is about being AMP-like, not about that score.
2. **It is a training diagnostic.** If the VAE posterior collapses, the decoder
   ignores the latent and emits an average-looking sequence. Mean charge sliding
   toward background is a cheap early warning, checkable every epoch.
3. **It is a candidate GFlowNet reward.** `gflow.py` already identifies the
   blocker as the reward R(x), not the sampler, and names charge and hydrophobic
   moment as the place to start. This is that reward, now validated.

**The trap: do not maximise charge.** `KKKKKKKKKKKKKKK` has a huge charge and is
useless — it would fail Diversity, wreck FBD, and in real life be toxic to human
cells. The goal is to *match* the distribution, spread and negative tail included,
not to beat it. Matching one average is necessary, not sufficient.

### A note on the leftovers

The 4,463 emittable sequences are less charged (2.17) and much tighter in GRAVY
(sd 0.62 vs 0.97). Together with being longer, this is further evidence they are a
distinct sub-population — structured, disulfide-bonded peptides rather than the
cationic helices that make up most of the set.

## Metric Calibration: What Is a Good Score?

The local scorer defaults `--reference-amps-fasta` to `--training-fasta`, so
scoring a library drawn from training compares a set against itself and gives
flattering numbers. To get a usable scale, `make_calibration_sets.py` splits
`training.fasta` into three disjoint pieces and we score two pretend libraries:

- **Ceiling** — 1,000 real AMPs as the library. A perfect generator cannot beat
  real data, so this is the best score physically achievable.
- **Floor** — 1,000 `background.fasta` peptides as the library. This is the score
  for "learned protein, not AMP".

Both runs use the same stand-in training set (21,455) and AMP reference (21,456),
so the library is disjoint from both, exactly as on grading day.

| Metric | Direction | Floor (generic) | **Ceiling (real AMPs)** |
| --- | --- | ---: | ---: |
| Diversity (5) | maximize | 0.845 | 0.856 |
| Novelty | maximize | 1.000 | 1.000 |
| FKEA | maximize | 224.6 | 541.8 |
| FBD (generic) | minimize | 0.117 | 2.673 |
| FBD (AMPs) | minimize | 2.927 | **0.169** |
| Activity | maximize | 0.352 | 0.608 |
| Authenticity | maximize | 0.818 | 0.601 |
| Conformity score | maximize | 0.569 | 0.491 |
| FBD margin | maximize | 0.039 | **0.940** |
| **Aggregate** | maximize | 0.398 | **0.676** |

### What this tells us

**A perfect score is not 0 or 1.** FBD (AMPs) bottoms out at **0.169**, not zero,
even though both sides are real AMPs from the same distribution. That residual is
sampling noise from comparing 1,000 sequences against 3,000. So aim at 0.17 — a
model reporting 0.02 is not superhuman, it has memorised the reference.

**FBD margin is the cleanest signal.** 0.940 vs 0.039 — it separates the two
extremes better than anything else, because it is a ratio and cancels the noise
that FBD (AMPs) alone carries. Watch this one first.

**Novelty is free.** It is 1.000 in *both* runs, including the generic one. It only
checks that the library is disjoint from training, so it says nothing about
quality. Do not read a perfect Novelty as progress.

**Diversity barely moves.** 0.845 vs 0.856. Random background peptides are as
"diverse" as real AMPs by this measure, so it cannot distinguish good from bad
here. It is close to a constraint, not a discriminator.

**Two metrics reward the wrong thing.** Generic background peptides beat real AMPs
on Authenticity (0.818 vs 0.601) and on Conformity score (0.569 vs 0.491), and
both are maximize. So a library optimised for either alone drifts *away* from
AMP-likeness. The plausible reason for Conformity is spread: background has
narrower charge (sd 2.32 vs 3.28) and moment (0.15 vs 0.21) distributions, and a
tight library sitting on the reference's mode can outscore one that honestly
reproduces the reference's own variance. Read both only alongside FBD (AMPs).
