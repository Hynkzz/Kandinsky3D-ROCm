# Modified for AMD ROCm support in 2027, see README_ROCM.md
"""Select the attention backend for each geometry stage."""

import functools
import math
import os
import warnings
from contextlib import nullcontext
from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode

from ..utils.torch_utils import cuda_workspace


def is_rocm():
    """gfx1200/gfx1201 also report capability (12, 0), so the number alone does not mean SM120."""
    return torch.version.hip is not None


@functools.cache
def has_fused_sdpa(device):
    """Whether PyTorch has an attention kernel for this card that does not build the full matrix.

    On ROCm these kernels exist for the newer chips only, not for RDNA1 and RDNA2 (RX 5000 and 6000).
    KANDINSKY3D_ROCM_ATTENTION=own turns PyTorch's kernels off, for tests on other cards.
    """
    choice = os.environ.get("KANDINSKY3D_ROCM_ATTENTION", "auto").strip().lower()
    if choice not in ("auto", "own", "torch"):
        raise ValueError(f"Unknown KANDINSKY3D_ROCM_ATTENTION: {choice!r}")
    if choice != "auto":
        return choice == "torch"
    if not is_rocm():
        return True
    x = torch.ones(1, 1, 16, 64, device=device, dtype=torch.float16)
    try:
        with warnings.catch_warnings(), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            warnings.simplefilter("ignore")
            return bool((F.scaled_dot_product_attention(x, x, x) == 1).all())
    except RuntimeError:
        return False


def chunked_sdpa(query, key, value, attn_mask=None, scale=None, *, room=None):
    """Exact attention in float32 that computes as many query rows at once as fit in ``room`` bytes."""
    if attn_mask is not None:
        attn_mask = attn_mask.reshape((1,) * (2 - attn_mask.ndim) + attn_mask.shape)
        query = query.expand(torch.broadcast_shapes(query.shape[:-2], attn_mask.shape[:-2]) + query.shape[-2:])
    batch = torch.broadcast_shapes(query.shape[:-2], key.shape[:-2], value.shape[:-2])
    rows, keys = query.shape[-2], key.shape[-2]
    scale = 1 / math.sqrt(query.shape[-1]) if scale is None else scale
    out = query.new_empty((*batch, rows, value.shape[-1]))
    if not out.numel():
        return out
    with torch.autocast(query.device.type, enabled=False):
        if room is None:
            room = cuda_workspace(query.device) if query.is_cuda else 1 << 30
            room = (room - 4 * (key.numel() + value.numel())) // 2
        # Scores and probabilities in float32, for every head.
        step = min(rows, max(16, room // (12 * math.prod(batch) * max(keys, 1))))
        key, value = key.float().transpose(-1, -2), value.float()
        for start in range(0, rows, step):
            part = slice(start, start + step)
            scores = (query[..., part, :].float() * scale) @ key
            if attn_mask is not None:
                mask = attn_mask if attn_mask.shape[-2] == 1 else attn_mask[..., part, :]
                scores = scores.masked_fill_(~mask, -math.inf) if mask.dtype == torch.bool else scores.add_(mask)
            out[..., part, :] = torch.softmax(scores, dim=-1, out=scores) @ value
            del scores
    return out


def own_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """``F.scaled_dot_product_attention`` for cards without a fused PyTorch kernel."""
    if dropout_p or is_causal or enable_gqa or not query.is_cuda:
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    if attn_mask is None and scale is None and is_rocm():
        out = dot2_attention(query, key, value)
        if out is not None:
            return out
    return chunked_sdpa(query, key, value, attn_mask, scale)


def dot2_attention(query, key, value, window=-1):
    """The fp16/bf16 kernel of ``ops/curope/attention_dot2.cuh``, or None for shapes it does not cover."""
    from ..ops.rope import fused_ops

    if query.ndim != 4 or query.dtype not in (torch.float16, torch.bfloat16):
        return None
    aligned = [t if t.stride(-1) == 1 and not any(s % 8 for s in t.stride()[:-1]) and t.data_ptr() % 16 == 0
               else t.contiguous() for t in (query, key, value)]
    return fused_ops().attention_dot2(*aligned, window=window)


class OwnAttention(TorchFunctionMode):
    """Send every ``F.scaled_dot_product_attention`` call, also those of libraries, to :func:`own_sdpa`."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            return own_sdpa(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))


def sdpa_context(device, *, dense=False):
    if device.type == "cuda" and not has_fused_sdpa(device):
        return OwnAttention()
    # Use the same fused fallback on SM120 with Linux and Windows PyTorch wheels.
    if device.type == "cuda" and not is_rocm() and torch.cuda.get_device_capability(device) == (12, 0):
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    if dense:
        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    return nullcontext()


def flash_backend(stage):
    """Choose once at import, after selecting the GPU with CUDA_VISIBLE_DEVICES."""
    pref = os.environ.get(f"KANDINSKY3D_{stage}_FLASH_BACKEND", "auto").strip().lower()
    if pref not in ("auto", "fa2", "fa3", "kandi", "sdpa"):
        raise ValueError(f"Unknown KANDINSKY3D_{stage}_FLASH_BACKEND: {pref!r}")
    if pref == "kandi" and is_rocm():
        raise ValueError("The kandi attention backend uses NVIDIA tensor cores; use sdpa on ROCm")
    if pref != "auto":
        return pref
    if is_rocm():
        return "fa2" if find_spec("flash_attn") is not None else "sdpa"
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability == (12, 0):
            return "kandi"
        if capability == (9, 0) and find_spec("flash_attn_interface") is not None:
            return "fa3"
    return "fa2" if find_spec("flash_attn") is not None else "sdpa"


def windowed_sdpa(qkv, cu_seqlens, window):
    """PyTorch fallback for sparse VAE self-attention with variable window lengths."""
    q, k, v = qkv.unbind(dim=-3)
    ends = cu_seqlens.tolist()
    own = window >= 0 and qkv.is_cuda and is_rocm() and not has_fused_sdpa(qkv.device)
    outputs = []
    for qo, qn in zip(ends, ends[1:]):
        if qo == qn:
            continue
        if own:
            out = dot2_attention(*(t[qo:qn].transpose(0, 1)[None] for t in (q, k, v)), window=window)
            if out is not None:
                outputs.append(out[0].transpose(0, 1))
                continue
        # Bound local attention masks to the keys used by one query chunk.
        chunk = 128 if window >= 0 else qn - qo
        for start in range(qo, qn, chunk):
            end = min(start + chunk, qn)
            lo = max(qo, start - window) if window >= 0 else qo
            hi = min(qn, end + window) if window >= 0 else qn
            mask = None
            if window >= 0:
                offset = torch.arange(lo, hi, device=q.device) - torch.arange(start, end, device=q.device)[:, None]
                mask = offset.abs() <= window
            qs, ks, vs = (t.transpose(0, 1)[None] for t in (q[start:end], k[lo:hi], v[lo:hi]))
            out = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
            outputs.append(out[0].transpose(0, 1))
    if not outputs:
        return v.new_empty((0, v.size(1), v.size(2)))
    return torch.cat(outputs, dim=0)
