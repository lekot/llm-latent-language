"""Thin wrapper around a HuggingFace causal LM: collect activations to build a
direction, and generate text with a steering hook and optional all-layer logging.

The model weights are downloaded by `transformers` on first use — we ship the rod,
you catch your own fish.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .steering import get_decoder_layer, make_steering_hook, num_layers


class SteerableModel:
    def __init__(self, model_id: str, device: str | None = None, dtype: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if dtype is None:
            torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype, "low_cpu_mem_usage": True}
        if device == "cuda":
            load_kwargs["device_map"] = {"": 0}  # load straight onto the GPU
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        if device != "cuda":
            self.model = self.model.to(device)
        self.model.eval()
        self.n_layers = num_layers(self.model)
        self.hidden_size = int(self.model.config.hidden_size)

    # -- prompt formatting -------------------------------------------------
    def _encode(self, user: str, system: str | None):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = (system + "\n\n" if system else "") + user
        enc = self.tokenizer(text, return_tensors="pt")
        return enc.input_ids.to(self.device), enc.attention_mask.to(self.device)

    # -- collect activations for direction building ------------------------
    def capture_acts(self, prompts: list[str], layer: int, system: str | None = None) -> np.ndarray:
        """Last-prompt-token residual at `layer` for each prompt -> [n, hidden]."""
        import torch

        out = []
        target = get_decoder_layer(self.model, layer)
        grabbed: dict[str, Any] = {}

        def hook(module, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            grabbed["h"] = h[:, -1, :].detach().float().cpu().numpy()[0]

        handle = target.register_forward_hook(hook)
        try:
            with torch.no_grad():
                for p in prompts:
                    ids, mask = self._encode(p, system)
                    self.model(ids, attention_mask=mask)
                    out.append(grabbed["h"].copy())
        finally:
            handle.remove()
        return np.stack(out, axis=0)

    # -- steered generation with optional all-layer logging ----------------
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        layer: int | None = None,
        direction=None,
        alpha: float = 0.0,
        log_all_layers: bool = False,
        system: str | None = None,
    ) -> dict[str, Any]:
        import torch

        ids, mask = self._encode(prompt, system)
        handles = []

        if direction is not None and alpha != 0.0 and layer is not None:
            v = torch.tensor(np.asarray(direction), device=self.device)
            handles.append(get_decoder_layer(self.model, layer).register_forward_hook(make_steering_hook(v, alpha)))

        logs: dict[int, list] = {}
        if log_all_layers:
            logs = {i: [] for i in range(self.n_layers)}

            def make_log(i):
                def lh(module, inp, o):
                    h = o[0] if isinstance(o, tuple) else o
                    logs[i].append(h[:, -1, :].detach().float().cpu().numpy()[0])
                return lh

            for i in range(self.n_layers):
                handles.append(get_decoder_layer(self.model, i).register_forward_hook(make_log(i)))

        try:
            with torch.no_grad():
                gen = self.model.generate(
                    ids,
                    attention_mask=mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
        finally:
            for h in handles:
                h.remove()

        new_tokens = gen[0, ids.shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        acts = None
        if log_all_layers:
            acts = {i: np.stack(logs[i], axis=0) for i in logs if logs[i]}  # [T, hidden] per layer
        return {"text": text, "activations": acts, "n_prompt_tokens": int(ids.shape[1])}
