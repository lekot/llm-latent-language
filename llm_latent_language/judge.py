"""Graded phase score for a completion.

A coarse binary "does it contain the word verify" misses subtle shifts. We instead
score a *density*: (positive-lexicon hits - negative-lexicon hits) / words. Continuous,
so it registers small but real nudges that a yes/no flag would call zero.

Bring your own lexicon per axis (see axes.py for the verify example).
"""
from __future__ import annotations


def density_score(text: str, pos_lexicon: list[str], neg_lexicon: list[str]) -> float:
    t = text.lower()
    words = max(len(t.split()), 1)
    pos = sum(t.count(k.lower()) for k in pos_lexicon)
    neg = sum(t.count(k.lower()) for k in neg_lexicon)
    return (pos - neg) / words
