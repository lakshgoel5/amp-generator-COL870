"""FASTA IO shared by every generator in this repo."""

from __future__ import annotations

from pathlib import Path


def read_fasta(path: str | Path) -> list[str]:
    """Return the sequences in `path`, upper-cased, in file order."""
    sequences: list[str] = []
    parts: list[str] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if parts:
                sequences.append("".join(parts))
                parts = []
        else:
            parts.append(line.upper())
    if parts:
        sequences.append("".join(parts))
    return sequences


def write_fasta(sequences: list[str], path: str | Path, prefix: str = "seq") -> None:
    """Write `sequences` to `path`, flushing periodically so a killed run leaves a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for i, seq in enumerate(sequences, start=1):
            fh.write(f">{prefix}{i}\n{seq}\n")
            if i % 200 == 0:
                fh.flush()
