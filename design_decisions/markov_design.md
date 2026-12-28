# Markov Chain

$$P(\text{sequence}) = \prod_i P(x_i \mid x_{i-k} \ldots x_{i-1})$$

Each residue depends on the previous `k`. The dummy baseline is the `k=0` case,
where every residue is independent — which is why it has no notion of order.

## Nodes and transitions

At `k=1` the nodes are the 20 amino acids. At `k>1` a node is a **window of `k`
residues**, not a single one. Training is pure counting: slide a window over every
sequence, tally which residue follows each context, normalise each row.

```
context 'G'    (60,928x)          context 'GLL'  (1,039x)
    -> K  7,371  12.1%                -> S  206  19.8%
    -> L  6,437  10.6%                -> K  199  19.2%
    -> G  5,612   9.2%                -> G  180  17.3%
```

More context sharpens the distribution: `G` puts 12.1% on its top choice, `GLL`
puts 56% on its top three.

Generation is a walk — sample the next residue from the current context's row,
shift the window (`GLL` + `S` → `LLS`), repeat until the end token or the length cap.

## Choosing k

There are `20^k` possible contexts, so counts thin out fast. Over training's
874,997 residues:

| k | possible ctx | seen | coverage |
| ---: | ---: | ---: | ---: |
| 1 | 20 | 20 | 100% |
| 2 | 400 | 400 | 100% |
| 3 | 8,000 | 7,994 | 99.9% |
| 4 | 160,000 | 110,912 | 69.3% |
| 5 | 3,200,000 | 271,756 | 8.5% |

- **possible ctx** — `20^k`, every window that could exist.
- **seen** — how many actually occur in `training.fasta`.

## Design decisions

### 1. Unseen contexts

During a walk you can reach a context that never occurred in training.

- **Back off** (chosen) — retry at order k−1, then k−2, down to order 0. Requires
  storing a table per order, so the checkpoint holds k+1 tables instead of one.
- **Truncate** — end the sequence there. One table, smaller checkpoint, but it
  biases lengths downward and can emit sequences below the 8-residue minimum,
  which then get filtered and wasted.

### 2. Sequence start?

- **BOS padding** (chosen) — prepend `k` start symbols so the first residue is drawn
  from the same transition table, conditioned on "start of peptide".
- **Explicit start distribution** — count each training sequence's opening k-mer and
  sample the first k residues from that.

