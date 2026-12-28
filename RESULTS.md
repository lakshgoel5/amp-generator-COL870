# Results

Evaluated from a fresh clone of `main` using the demo grader at [github.com/lakshgoel5/amp-grader](https://github.com/lakshgoel5/amp-grader) (`ESM-2 t6_8M` + `amPEPpy`) with `--skip-train` (using the committed checkpoint; see **Reproduce** below for the full command).

- All hard sequence constraints passed (1,000 unique valid sequences, 8–50 residues, no overlap with `antibacterial.fasta`).
- Two consecutive `generate` runs were byte-identical (MD5: `3f97ea5632cbc88aa04c9d79c5526b50`).
- Runtime: ~5 minutes for `generate`, ~12 minutes for the full grader run.

## Evaluation Summary

| Metric | Score | Notes |
|---|---|---|
| Diversity (5) | `0.852` | |
| Novelty | `1.000` | |
| FKEA | `0.500` / `0.731` | Standalone (pinned) / scored with 9 earlier libraries |
| FBD (AMPs) | `0.844` | Transformed from raw distance `0.185` |
| Activity | `0.583` | |
| Authenticity | `0.731` | |
| Conformity | `0.672` | |
| FBD margin | `0.922` | |
| **6-component aggregate** | **`0.830`** | FKEA and Activity removed (`Markov-5`: `0.779`) |
| **8-component aggregate** | **`0.745` / `0.781`** | Standalone / scored with 9 earlier libraries (`Markov-5`: `0.761`) |

Compared to our earlier `Markov-5` baseline, the final conditional transformer with FKEA swap-search improved the 8-component aggregate from `0.761` to `0.781` and the 6-component aggregate from `0.779` to `0.830`.

## Metrics

| Metric | What it measures |
|---|---|
| **Diversity (5)** | Variety among the 1,000 generated sequences. |
| **Novelty** | How distinct sequences are from training data. |
| **FKEA** | Kernel-based diversity and realism in embedding space (pinned at `0.500` standalone). |
| **FBD (AMPs)** | Closeness to real AMPs in embedding space (higher is closer). |
| **FBD margin** | Closeness to AMPs relative to generic non-AMP proteins. |
| **Activity** | Predicted antimicrobial probability from `amPEPpy`. |
| **Authenticity** | Realistic sequences that are not near-copies of training data. |
| **Conformity** | Match to real AMP charge and hydrophobic moment distributions. |
| **6-component aggregate** | Geometric mean without FKEA and Activity (stable standalone). |
| **8-component aggregate** | Geometric mean across all eight metrics (varies with cohort). |

## Caveats

- The demo grader uses `training.fasta` as the AMP reference, while official grading uses a hidden held-out set. `FBD (AMPs)` and `Conformity` are therefore optimistic here (for context, `Markov-5`'s raw FBD (AMPs) was `0.205` locally vs. `0.660` against the real reference).
- `FKEA` is normalized across all submissions in a phase, so the real 8-component aggregate will vary with the cohort; the 6-component aggregate is more stable for standalone comparison.

## Reproduce

```bash
git clone https://github.com/lakshgoel5/amp-grader.git && cd amp-grader
uv run python scripts/grade_submission.py all https://github.com/lakshgoel5/amp-generator-COL870.git \
  --branch main --skip-train --report-out reports/main.json
```
