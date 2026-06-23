# llm-latent-language

**Find, steer, and *read* the concepts a language model thinks in — before they become words.**

A small, dependency-light toolkit to (1) build a steering direction for a "phase" of
thinking, (2) prove it causally controls behavior (vs norm-matched controls), and (3) —
the fun part — **decode that direction back into tokens** and watch a thought crystallize
from a fuzzy mid-stack concept into a sharp, *multilingual* word.

This is the code behind the article *«Они умеют думать»* — companion, reproducible.

> We ship the **rod**, not the fish: no datasets, no logged activations, no model weights
> in the repo. You run it; it generates everything on the fly and downloads an open model.

## The headline

Steer `Qwen2.5-Coder-7B` toward its "verify-first" phase, then read what tokens that
direction promotes at the final layer. The latent "word" turns out to be a **language-agnostic
concept** — *assess / prepare / confirm **before** acting* — lighting up across four
languages at once:

```
PROMOTED (the "verify" word):  before  Before  @Before  BeforeEach  prior  early
                               prepare  precede  predecessor  przed  importance  的重要性
SUPPRESSED (its antonym):      modify  修改  更改  改  upgrade  đổi  change
```

(Exact tokens vary with model and params, but the *concept* is stable: a language-agnostic
"establish/prepare **before** acting", lighting up test hooks like `@Before`/`BeforeEach`
and the same idea across English, Chinese, Polish, Vietnamese.)

And it's **causal**: the same direction, injected at layer 18, shifts behavior ~8σ more
than equal-norm random directions. The effect is **scale-emergent** — it's there at 7B,
absent at 0.5B/3B (so don't expect the knob to turn on small models).

## Install

```bash
pip install -r requirements.txt   # torch, transformers, numpy, scikit-learn, safetensors
```

## Quickstart

```bash
python -m llm_latent_language --axis verify \
    --model Qwen/Qwen2.5-Coder-7B-Instruct --layer 18 --alpha 32
```

This runs the whole pipeline and prints:

```
[1/5] loading ...
[2/5] building 'verify' direction at layer 18 (12 contrast pairs) ...
      probe_cosine=0.78 ...
[3/5] causal test: steer vs random + orthogonal controls ...
      z vs random null = +8.4  ->  CAUSAL / specific
[5/5] spelling the 'verify' word (final-layer logit lens) ...
      PROMOTED:  Before / preliminary / 先行 / 初步 / 먼저 / ...
      per-layer crystallization:  L8 legibility +1.9σ (thoroughly)  ->  L27 +5.6σ (preliminary)
```

Needs a GPU for 7B (the knob is dead on smaller models, by the physics of the thing).
The unembedding for the logit lens is range-read straight from HuggingFace (~1GB), so you
don't download the full model twice.

## Fish for your own concept

A concept is an `Axis` — contrast pairs to build the direction, neutral prompts to test on,
and a small lexicon for the graded judge:

```python
from llm_latent_language import SteerableModel, build_direction, make_controls, Axis
from llm_latent_language.axes import REGISTRY

REGISTRY["plan"] = Axis(
    name="plan",
    pos_prompts=["Outline the steps before writing any code for X.", ...],
    neg_prompts=["Just write the code for X.", ...],
    eval_prompts=["Implement a rate limiter.", ...],
    pos_lexicon=["first", "step", "outline", "approach", "plan"],
    neg_lexicon=["```", "def ", "return"],
    cluster_words=["first", "Step", "plan", "outline"],
)
```

Then `python -m llm_latent_language --axis plan --model ... --layer 18`.

## What's inside (the rod, with line and reel)

| module | does |
|---|---|
| `model.py` | load an open LM; collect activations; generate with a steering hook + optional all-layer logging |
| `direction.py` | diff-of-means direction + logistic-probe cross-check; norm-matched random/orthogonal controls |
| `steering.py` | the forward hook: `h += alpha * rms(h) * v` |
| `lens.py` | range-read `lm_head` + final norm from HF; RMSNorm + logit lens |
| `judge.py` | graded phase-density score (continuous, catches subtle shifts) |
| `analysis.py` | `causal_test` (z vs null) · `spell_word` (final-layer) · `per_layer_curve` (crystallization) |
| `axes.py` | the `verify` example axis; bring your own |

## Honest caveats

Research code, not a finished claim. One model family, modest sample sizes, greedy decoding.
The logit lens is exact only at the final layer; mid-stack readings are an approximation.
The point isn't "AI is conscious" — it's that a large model grows a **language-agnostic
layer of meaning**, you can grab it, turn it, and read it.

## License

MIT. See [LICENSE](LICENSE).
