"""llm-latent-language — find, steer, and *read* the concepts an LLM thinks in.

Quickstart:
    from llm_latent_language import SteerableModel, build_direction, make_controls
    from llm_latent_language.axes import VERIFY
    from llm_latent_language.lens import fetch_unembedding
    from llm_latent_language.analysis import causal_test, spell_word, per_layer_curve

Or just run the pipeline:
    python -m llm_latent_language --axis verify --model Qwen/Qwen2.5-Coder-7B-Instruct --layer 18
"""
from .model import SteerableModel
from .direction import build_direction, make_controls
from .axes import Axis, VERIFY, REGISTRY

__all__ = [
    "SteerableModel",
    "build_direction",
    "make_controls",
    "Axis",
    "VERIFY",
    "REGISTRY",
]
__version__ = "0.1.0"
