"""Shared hard-constraint filter (§1.3): alphabet, length, uniqueness, non-overlap with
antibacterial.fasta. Every generator's output funnels through this before being written."""

from __future__ import annotations

from . import ALPHABET, MAX_LENGTH, MIN_LENGTH


class Filter:
    """Accumulates sequences that satisfy every hard constraint the grader checks."""

    def __init__(self, forbidden: set[str], target: int):
        self.alphabet = set(ALPHABET)
        self.forbidden = forbidden
        self.target = target
        self.kept: list[str] = []
        self.seen: set[str] = set()

    def offer(self, sequences: list[str]) -> None:
        for seq in sequences:
            if len(self.kept) >= self.target:
                return
            if not (MIN_LENGTH <= len(seq) <= MAX_LENGTH):
                continue
            if not set(seq) <= self.alphabet:
                continue
            if seq in self.seen or seq in self.forbidden:
                continue
            self.seen.add(seq)
            self.kept.append(seq)

    @property
    def full(self) -> bool:
        return len(self.kept) >= self.target
