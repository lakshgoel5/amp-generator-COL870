# Embeddings
- Simply initialised them using nn.Embeddings
- Added 3 more tokens
    - <BOS> (beginning of sequence)
    - <EOS> (end of sequence)
    - <PAD> (padding)
- Rest 20 Amino acids
- Padded to length 50

## Other ideas for embeddings
- Above one is learned embeddings(from intiger IDs)
- Hand-crafted biochemical features (hydrophobicity, charge, polarity, volume...)

# Backbone Encoder
## BiGRU
![BiGRU](/assets/GRU.png)

### Why?
- Handles variable length natively
- Take final hidden state (concat of both directions) → project to μ, log σ²
- Slightly better for capturing global sequence-level properties like net charge/hydrophobic moment patterns that span the whole sequence

## LSTM
### Why?

## 1D CNN
### Why?
- Conv1D layers over the sequence (residue) dimension, kernel sizes 3–7 to capture local motifs (many AMP functional signatures — amphipathic helices, charge clusters — are local/periodic patterns)
- Good inductive bias for biological sequences: motifs matter more than exact global position

## Transformer
- Probably overkill

# Encoder Head
