"""The three readouts that turn steering into a result:

  causal_test  — is the steering effect specific (vs norm-matched random/orthogonal
                 controls)? Returns a z-score of the signed shift against the random null.
  spell_word   — at the FINAL layer (where the logit lens is exact), which tokens does
                 +alpha promote vs baseline? That ranked cloud IS the latent "word".
  per_layer    — how legible is the concept in token-space at each layer? Watch the
                 thought crystallize from a fuzzy mid-stack gist into a sharp word.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .judge import density_score
from .lens import logit_lens


def causal_test(
    model,
    direction,
    controls,
    eval_prompts,
    layer: int,
    alpha: float,
    pos_lexicon,
    neg_lexicon,
    max_new_tokens: int = 32,
    system: str | None = None,
) -> dict[str, Any]:
    """Signed shift of phase-density under steering vs baseline, compared to controls.

    z = (mean steer shift - mean random shift) / std(random shifts). |z| >~ 2 => specific.
    """
    def score(text):
        return density_score(text, pos_lexicon, neg_lexicon)

    base, steer, rand_means, orth = [], [], [], []
    base_scores = {}
    for i, p in enumerate(eval_prompts):
        b = model.generate(p, max_new_tokens, system=system)["text"]
        base_scores[i] = score(b)

    def shifts(direction_vec):
        s = []
        for i, p in enumerate(eval_prompts):
            out = model.generate(p, max_new_tokens, layer=layer, direction=direction_vec, alpha=alpha, system=system)
            s.append(score(out["text"]) - base_scores[i])
        return np.array(s)

    steer_shift = shifts(direction)
    rand_means = np.array([shifts(r).mean() for r in controls["random"]])
    orth_shift = shifts(controls["orthogonal"])

    null_sd = float(rand_means.std()) + 1e-9
    z = float((steer_shift.mean() - rand_means.mean()) / null_sd)
    return {
        "alpha": alpha,
        "steer_signed_shift": float(steer_shift.mean()),
        "random_signed_shift": float(rand_means.mean()),
        "orth_signed_shift": float(orth_shift.mean()),
        "z_vs_random": z,
        "specific": abs(z) > 2.0,
        "n_prompts": len(eval_prompts),
    }


def _mean_logit_diff(model, prompts, layer, direction, alpha, lm_head, norm_w, layer_index, system):
    """Mean over prompts/positions of logit-lens(steer) - logit-lens(baseline) at `layer_index`."""
    acc = np.zeros(lm_head.shape[0], dtype=np.float64)
    n = 0
    key = layer_index
    for p in prompts:
        b = model.generate(p, layer=layer, alpha=0.0, log_all_layers=True, system=system)["activations"]
        s = model.generate(p, layer=layer, direction=direction, alpha=alpha, log_all_layers=True, system=system)["activations"]
        if b is None or s is None or key not in b or key not in s:
            continue
        T = min(b[key].shape[0], s[key].shape[0])
        for t in range(T):
            acc += logit_lens(s[key][t], lm_head, norm_w) - logit_lens(b[key][t], lm_head, norm_w)
            n += 1
    return acc / max(n, 1), n


def spell_word(model, prompts, layer, direction, alpha, lm_head, norm_w, tokenizer, topk: int = 25, system=None):
    """Tokens the steering promotes (the word) and suppresses (its antonym), final layer."""
    final = model.n_layers - 1
    diff, n = _mean_logit_diff(model, prompts, layer, direction, alpha, lm_head, norm_w, final, system)
    order = np.argsort(diff)
    promoted = [(tokenizer.decode([int(i)]), float(diff[i])) for i in order[::-1][:topk]]
    suppressed = [(tokenizer.decode([int(i)]), float(diff[i])) for i in order[:topk]]
    return {"promoted": promoted, "suppressed": suppressed, "n_positions": n, "layer": final}


def per_layer_curve(model, prompts, layer, direction, alpha, lm_head, norm_w, tokenizer, cluster_token_ids, system=None):
    """For each layer: legibility (mean logit-diff on the concept's token cluster, in std
    units of the whole diff) + the top-3 tokens. Shows the thought crystallizing with depth.
    """
    cluster = np.asarray(sorted(set(int(i) for i in cluster_token_ids)))
    rows = []
    for L in range(model.n_layers):
        diff, n = _mean_logit_diff(model, prompts, layer, direction, alpha, lm_head, norm_w, L, system)
        legibility = float(diff[cluster].mean() / (diff.std() + 1e-9)) if len(cluster) else 0.0
        top = [tokenizer.decode([int(i)]) for i in np.argsort(diff)[::-1][:3]]
        rows.append({"layer": L, "legibility_sigma": legibility, "top": top})
    return rows
