"""Logit lens utilities — read a hidden direction in vocabulary space.

The neat trick: to project a 7B model's hidden state onto its vocabulary you only
need the unembedding matrix (`lm_head.weight`) and the final RMSNorm gain
(`model.norm.weight`) — not the whole 15GB of weights. We range-read just those two
tensors straight out of the safetensors shards over HTTP. ~1GB instead of 15.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np

_HF = "https://huggingface.co/{repo}/resolve/{rev}/{file}"


def _get(url: str, byte_range: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url)
            if byte_range is not None:
                req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
            return urllib.request.urlopen(req, timeout=180).read()
        except Exception:
            if attempt == tries - 1:
                raise
    raise RuntimeError("unreachable")


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    """safetensors stores BF16 as raw uint16 = the high 16 bits of a float32."""
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _read_tensor(repo: str, rev: str, shard: str, name: str) -> np.ndarray:
    base = _HF.format(repo=repo, rev=rev, file=shard)
    header_len = int.from_bytes(_get(base, (0, 7)), "little")
    header = json.loads(_get(base, (8, 8 + header_len - 1)))
    meta = header[name]
    start, end = meta["data_offsets"]
    body = 8 + header_len
    raw = _get(base, (body + start, body + end - 1))
    dtype = meta["dtype"]
    if dtype == "BF16":
        arr = _bf16_to_f32(raw)
    elif dtype in ("F32", "F16"):
        arr = np.frombuffer(raw, dtype={"F32": np.float32, "F16": np.float16}[dtype]).astype(np.float32)
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    return arr.reshape(meta["shape"])


def fetch_unembedding(repo: str, rev: str = "main") -> tuple[np.ndarray, np.ndarray]:
    """Return (lm_head[vocab, hidden] float32, final_norm[hidden] float32).

    Falls back to tied input embeddings when a model has no separate `lm_head`.
    Downloads only the two needed tensors, not the full model.
    """
    base = _HF.format(repo=repo, rev=rev, file="model.safetensors.index.json")
    try:
        weight_map = json.loads(_get(base))["weight_map"]
    except Exception:
        # single-file model
        weight_map = None

    def locate(name: str) -> str:
        if weight_map is None:
            return "model.safetensors"
        return weight_map[name]

    norm = _read_tensor(repo, rev, locate("model.norm.weight"), "model.norm.weight").astype(np.float32)
    head_name = "lm_head.weight"
    if weight_map is not None and head_name not in weight_map:
        head_name = "model.embed_tokens.weight"  # tied
    lm_head = _read_tensor(repo, rev, locate(head_name), head_name).astype(np.float32)
    return lm_head, norm


def rmsnorm(h: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    h = h.astype(np.float32)
    var = np.mean(h * h, axis=-1, keepdims=True)
    return (h / np.sqrt(var + eps)) * weight


def logit_lens(h: np.ndarray, lm_head: np.ndarray, norm_weight: np.ndarray) -> np.ndarray:
    """Project a hidden state (or batch) onto the vocabulary. Exact at the final layer."""
    return rmsnorm(h, norm_weight) @ lm_head.T
