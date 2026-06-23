"""Activation steering: the forward hook that injects a direction into the
residual stream. This is the whole "volume knob for a thought".

    h := h + alpha * rms(h) * v

`v` is a unit direction (built in direction.py). `alpha` is the strength; sign
matters — +alpha pushes toward the positive phase, -alpha toward the negative.
We scale by the per-token RMS so the same alpha means the same relative nudge at
any layer.
"""
from __future__ import annotations

from typing import Any


def get_decoder_layer(model: Any, idx: int) -> Any:
    """Return the idx-th transformer block across common architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):  # Llama/Qwen/Mistral
        return model.model.layers[idx]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):  # GPT-2
        return model.transformer.h[idx]
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):  # NeoX
        return model.gpt_neox.layers[idx]
    raise ValueError(f"Unknown architecture for layer access: {type(model)}")


def num_layers(model: Any) -> int:
    return int(model.config.num_hidden_layers)


def make_steering_hook(direction, alpha: float):
    """Build a forward hook that adds `alpha * rms * direction` to every position.

    `direction` is a 1-D torch tensor on the model's device/dtype.
    """
    import torch

    def hook(module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        rms = torch.sqrt(torch.mean(h.float() ** 2, dim=-1, keepdim=True)).to(h.dtype)
        h = h + alpha * rms * direction.to(h.dtype)
        return (h,) + tuple(output[1:]) if is_tuple else h

    return hook
