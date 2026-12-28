# Models tried
## Dummy Pipeline

Scaffold baseline: sample residues independently from `training.fasta`'s
amino-acid and length frequencies. No sequence order modelled. Baseline only.

### Commands

```bash
uv run train                                  # -> checkpoint/model.json
uv run generate                               # -> generate/library.fasta
```

Then, from `../amp-grader-demo`:

```bash
uv run python scorer/scorer.py \
  --library-fasta ../amp-generator/generate/library.fasta \
  --profile student \
  --training-fasta ../amp-generator/calibration/train_ref.fasta \
  --reference-amps-fasta ../amp-generator/calibration/amp_ref.fasta \
  --reference-generic-fasta data/generic/background.fasta \
  --out ../amp-generator/calibration/reports/dummy.metrics.json

uv run python scripts/aggregate_scores.py \
  --reports-dir ../amp-generator/calibration/reports \
  --out ../amp-generator/calibration/reports/leaderboard.json
```

### Scores, against the floor/ceiling anchors from `data.md`

| Metric | Direction | Floor (generic) | **Dummy** | Ceiling (real AMPs) |
| --- | --- | ---: | ---: | ---: |
| Diversity (5) | maximize | 0.845 | 0.847 | 0.856 |
| Novelty | maximize | 1.000 | 1.000 | 1.000 |
| FKEA | maximize | 224.6 | 171.9 | 541.8 |
| FBD (generic) | minimize* | 0.117 | 0.832 | 2.673 |
| FBD (AMPs) | minimize | 2.927 | **3.068** | 0.169 |
| Activity | maximize | 0.352 | 0.513 | 0.608 |
| Authenticity | maximize | 0.818 | 0.735 | 0.601 |
| Conformity score | maximize | 0.569 | 0.603 | 0.491 |
| FBD margin | maximize | 0.039 | **0.213** | 0.940 |
| Aggregate | maximize | 0.401 | 0.484 | 0.700 |

\* seqme hardcodes FBD as minimize; §1.2 wants a *larger* FBD (generic). See `data.md`.

### What this tells us

- **Composition alone is worse than useless for FBD (AMPs):** 3.068, *worse than
  random UniProt fragments* (2.927). Right residues, wrong order. This is the case
  for a sequence model.
- **It did learn something:** Activity 0.513 (floor 0.352), FBD margin 0.213
  (floor 0.039). Composition is necessary, nowhere near sufficient.
- **Bar for the VAE:** beat FBD (AMPs) 3.068 and margin 0.213. Failing that means
  a broken model, not a weak one.
- **Diversity and Novelty are pinned** (~0.85, 1.000) across all three libraries —
  constraints to satisfy, not objectives to optimise.
- **Aggregate is cohort-relative** (FKEA/Activity normalised against the other
  `*.metrics.json` in `--reports-dir`). Compare raw values, not aggregates.
