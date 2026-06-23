"""Run the whole pipeline for one axis:

    build direction -> causal test -> spell the word -> per-layer crystallization

    python -m llm_latent_language --axis verify \
        --model Qwen/Qwen2.5-Coder-7B-Instruct --layer 18 --alpha 32

Define your own Axis (axes.py) and register it to fish for any concept.
"""
from __future__ import annotations

import argparse

import numpy as np

from .axes import REGISTRY
from .direction import build_direction, make_controls
from .lens import fetch_unembedding
from .model import SteerableModel
from .analysis import causal_test, spell_word, per_layer_curve


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Find, steer and read an LLM's latent concept.")
    ap.add_argument("--axis", default="verify", help=f"one of {list(REGISTRY)} (or register your own)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--layer", type=int, default=18, help="injection layer (build + steer)")
    ap.add_argument("--alpha", type=float, default=32.0, help="steering strength (sign matters)")
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--system", default=None, help="optional system prompt")
    ap.add_argument("--skip-spell", action="store_true", help="skip the (slower) word spelling")
    ap.add_argument("--skip-per-layer", action="store_true")
    args = ap.parse_args(argv)

    axis = REGISTRY[args.axis]
    print(f"[1/5] loading {args.model} ...", flush=True)
    model = SteerableModel(args.model)
    print(f"      hidden={model.hidden_size} layers={model.n_layers} device={model.device}")

    print(f"[2/5] building '{axis.name}' direction at layer {args.layer} "
          f"({len(axis.pos_prompts)} contrast pairs) ...", flush=True)
    pos = model.capture_acts(axis.pos_prompts, args.layer, system=args.system)
    neg = model.capture_acts(axis.neg_prompts, args.layer, system=args.system)
    d = build_direction(pos, neg)
    direction = d["direction"]
    controls = make_controls(direction, n_random=args.n_random)
    print(f"      probe_cosine={d['probe_cosine']:.3f} raw_norm={d['raw_norm']:.2f}")

    eval_prompts = axis.eval_prompts[: args.n_eval]

    print(f"[3/5] causal test: steer vs {args.n_random} random + orthogonal controls ...", flush=True)
    ct = causal_test(model, direction, controls, eval_prompts, args.layer, args.alpha,
                     axis.pos_lexicon, axis.neg_lexicon, args.max_new_tokens, args.system)
    verdict = "CAUSAL / specific" if ct["specific"] else "within noise"
    print(f"      steer shift={ct['steer_signed_shift']:+.4f}  random={ct['random_signed_shift']:+.4f}  "
          f"orth={ct['orth_signed_shift']:+.4f}")
    print(f"      z vs random null = {ct['z_vs_random']:+.2f}  ->  {verdict}")

    if not args.skip_spell or not args.skip_per_layer:
        print("[4/5] fetching unembedding (lm_head + final norm) from HF ...", flush=True)
        lm_head, norm_w = fetch_unembedding(args.model)

    if not args.skip_spell:
        print(f"[5/5] spelling the '{axis.name}' word (final-layer logit lens) ...", flush=True)
        sw = spell_word(model, eval_prompts, args.layer, direction, args.alpha,
                        lm_head, norm_w, model.tokenizer, system=args.system)
        print(f"      PROMOTED (the word, layer {sw['layer']}):")
        for tokn, val in sw["promoted"][:20]:
            print(f"        {val:+7.3f}  {tokn!r}")
        print("      SUPPRESSED (the antonym):")
        for tokn, val in sw["suppressed"][:10]:
            print(f"        {val:+7.3f}  {tokn!r}")

    if not args.skip_per_layer:
        cluster_ids = []
        for w in axis.cluster_words:
            ids = model.tokenizer.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                cluster_ids.append(ids[0])
        print(f"      per-layer crystallization (cluster of {len(cluster_ids)} tokens):")
        for row in per_layer_curve(model, eval_prompts, args.layer, direction, args.alpha,
                                   lm_head, norm_w, model.tokenizer, cluster_ids, args.system):
            if row["layer"] % 2 == 0 or row["layer"] >= model.n_layers - 3:
                print(f"        L{row['layer']:2d}  legibility={row['legibility_sigma']:+5.2f}sigma  top={row['top']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
