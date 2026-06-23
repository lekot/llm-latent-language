"""Build a signed phase direction from contrast activations, and norm-matched
controls to test specificity.

direction = unit( mean(pos activations) - mean(neg activations) )

We also train a quick logistic probe as an independent cross-check: if the
diff-of-means direction is real, it should align with the probe's separating
hyperplane (cosine well above 0).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


def build_direction(pos_acts, neg_acts, seed: int = 42) -> dict[str, Any]:
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError("pos_acts and neg_acts must be [n, hidden] with equal hidden")

    v = pos.mean(0) - neg.mean(0)
    raw_norm = float(np.linalg.norm(v))
    if raw_norm < 1e-8:
        raise ValueError("direction collapsed to zero norm (phases indistinguishable)")
    direction = v / raw_norm

    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    probe_cosine = None
    if len(np.unique(y)) == 2:
        clf = LogisticRegression(max_iter=1000, random_state=seed).fit(X, y)
        w = clf.coef_[0]
        nw = np.linalg.norm(w)
        if nw > 1e-8:
            probe_cosine = float(np.dot(w, direction) / nw)

    return {
        "direction": direction.astype(np.float32),
        "raw_norm": raw_norm,
        "probe_cosine": probe_cosine,
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
    }


def make_controls(direction, n_random: int = 5, seed: int = 42) -> dict[str, Any]:
    """Norm-matched random unit vectors + one orthogonal-random unit vector."""
    rng = np.random.default_rng(seed)
    v = np.asarray(direction, dtype=np.float64)
    d = v.shape[0]

    random = []
    for _ in range(n_random):
        r = rng.normal(size=d)
        random.append((r / np.linalg.norm(r)).astype(np.float32))

    z = rng.normal(size=d)
    z = z - np.dot(z, v) * v
    nz = np.linalg.norm(z)
    orthogonal = (z / nz).astype(np.float32) if nz > 1e-8 else np.zeros(d, np.float32)

    return {"random": random, "orthogonal": orthogonal}
