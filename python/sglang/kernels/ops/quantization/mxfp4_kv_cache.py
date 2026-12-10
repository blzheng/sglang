"""OCP MXFP4 KV cache rows (``--kv-cache-dtype mxfp4``).

One ``[head_dim=256]`` K or V head is stored in 144 bytes:

* bytes ``[0, 128)``: 256 E2M1 codes, two per byte, even element in the low
  nibble;
* bytes ``[128, 136)``: 8 UE8M0 scales, one per 32-element group
  (``scale = 2 ** (s - 127)``, ``s == 0`` reads as zero);
* bytes ``[136, 144)``: zero padding, so every head starts 16-byte aligned.

This is the layout deepklox's QSA sparse attention reads from a ``uint8``
``[..., 144]`` cache (deepklox PR #1039; vLLM-XPU writes it the same way).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MXFP4_KV_HEAD_DIM = 256
MXFP4_KV_GROUP = 32
MXFP4_KV_DATA_BYTES = MXFP4_KV_HEAD_DIM // 2
MXFP4_KV_ROW_BYTES = 144

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def mxfp4_kv_row_bytes(head_dim: int) -> int:
    if head_dim != MXFP4_KV_HEAD_DIM:
        raise ValueError(
            f"MXFP4 KV cache supports head_dim {MXFP4_KV_HEAD_DIM}, got {head_dim}"
        )
    return MXFP4_KV_ROW_BYTES


@triton.jit
def _quantize_mxfp4_head_and_store(src_ptr, dst_ptr):
    # 8 groups x 16 element pairs.
    g = tl.arange(0, 8)[:, None]
    p = tl.arange(0, 16)[None, :]
    pair = g * 16 + p
    x0 = tl.load(src_ptr + 2 * pair).to(tl.float32)
    x1 = tl.load(src_ptr + 2 * pair + 1).to(tl.float32)
    amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), axis=1)
    is_zero = amax == 0.0
    # Smallest power of two with amax / scale <= 6, from the IEEE bits so it
    # is exact at powers of two.
    ratio = tl.where(is_zero, 1.0, amax / 6.0)
    bits = ratio.to(tl.int32, bitcast=True)
    expo = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    expo = tl.minimum(tl.maximum(expo, -126), 127)
    scale_code = tl.where(is_zero, 0, expo + 127).to(tl.uint8)
    inv_scale = tl.where(
        is_zero, 0.0, ((127 - expo) << 23).to(tl.float32, bitcast=True)
    )
    s0 = x0 * inv_scale[:, None]
    s1 = x1 * inv_scale[:, None]
    a0 = tl.abs(s0)
    a1 = tl.abs(s1)
    # Round to nearest E2M1 magnitude, ties to the even code.
    m0 = (
        (a0 > 0.25).to(tl.int32)
        + (a0 >= 0.75).to(tl.int32)
        + (a0 > 1.25).to(tl.int32)
        + (a0 >= 1.75).to(tl.int32)
        + (a0 > 2.5).to(tl.int32)
        + (a0 >= 3.5).to(tl.int32)
        + (a0 > 5.0).to(tl.int32)
    )
    m1 = (
        (a1 > 0.25).to(tl.int32)
        + (a1 >= 0.75).to(tl.int32)
        + (a1 > 1.25).to(tl.int32)
        + (a1 >= 1.75).to(tl.int32)
        + (a1 > 2.5).to(tl.int32)
        + (a1 >= 3.5).to(tl.int32)
        + (a1 > 5.0).to(tl.int32)
    )
    c0 = tl.where(s0 < 0.0, 8, 0) | m0
    c1 = tl.where(s1 < 0.0, 8, 0) | m1
    tl.store(dst_ptr + pair, (c0 | (c1 << 4)).to(tl.uint8))
    groups = tl.arange(0, 8)
    tl.store(dst_ptr + 128 + groups, scale_code)
    tl.store(dst_ptr + 136 + groups, tl.zeros([8], dtype=tl.uint8))


@triton.jit
def _store_kv_mxfp4_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    loc_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    kc_stride_s,
    kc_stride_h,
    vc_stride_s,
    vc_stride_h,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(loc_ptr + row).to(tl.int64)
    if slot < 0:
        return
    row = row.to(tl.int64)
    _quantize_mxfp4_head_and_store(
        k_ptr + row * k_stride_t + head * k_stride_h,
        k_cache_ptr + slot * kc_stride_s + head * kc_stride_h,
    )
    _quantize_mxfp4_head_and_store(
        v_ptr + row * v_stride_t + head * v_stride_h,
        v_cache_ptr + slot * vc_stride_s + head * vc_stride_h,
    )


def store_kv_mxfp4(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """Quantize K/V rows ``[tokens, kv_heads, 256]`` (or flattened
    ``[tokens, kv_heads * 256]``) to MXFP4 and write them to slots ``loc`` of
    the ``uint8 [slots, kv_heads, 144]`` caches. Negative slots are skipped."""
    num_tokens = loc.shape[0]
    if num_tokens == 0:
        return
    kv_heads = k_cache.shape[1]
    cache_k = cache_k.view(-1, kv_heads, MXFP4_KV_HEAD_DIM)
    cache_v = cache_v.view(-1, kv_heads, MXFP4_KV_HEAD_DIM)
    if not (
        k_cache.dtype == v_cache.dtype == torch.uint8
        and k_cache.shape == v_cache.shape
        and k_cache.ndim == 3
        and k_cache.shape[2] == MXFP4_KV_ROW_BYTES
        and k_cache.stride(2) == 1
        and v_cache.stride(2) == 1
        and cache_k.stride(2) == 1
        and cache_v.stride(2) == 1
        and cache_k.shape[0] >= num_tokens
        and cache_v.shape[0] >= num_tokens
    ):
        raise ValueError(
            "store_kv_mxfp4 expects K/V [tokens, kv_heads, 256] and uint8 caches "
            f"[slots, kv_heads, 144]; got K {tuple(cache_k.shape)}, "
            f"cache {tuple(k_cache.shape)} {k_cache.dtype}"
        )
    if not cache_k.is_cuda and not cache_k.is_xpu:
        if cache_k.is_cpu and cache_k.dtype in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            loc64 = loc.to(torch.int64).contiguous()
            torch.ops.sgl_kernel.store_kv_mxfp4_cpu(cache_k, loc64, k_cache)
            torch.ops.sgl_kernel.store_kv_mxfp4_cpu(cache_v, loc64, v_cache)
            return
        valid = loc >= 0
        slots = loc[valid].long()
        k_cache[slots] = quantize_kv_mxfp4_reference(cache_k[:num_tokens][valid])
        v_cache[slots] = quantize_kv_mxfp4_reference(cache_v[:num_tokens][valid])
        return
    _store_kv_mxfp4_kernel[(num_tokens, kv_heads)](
        cache_k,
        cache_v,
        k_cache,
        v_cache,
        loc,
        cache_k.stride(0),
        cache_k.stride(1),
        cache_v.stride(0),
        cache_v.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        num_warps=4,
    )


def quantize_kv_mxfp4_reference(x: torch.Tensor) -> torch.Tensor:
    """Torch reference of the kernel above: ``[..., 256]`` -> ``uint8 [..., 144]``."""
    if x.shape[-1] != MXFP4_KV_HEAD_DIM:
        raise ValueError(f"expected head_dim {MXFP4_KV_HEAD_DIM}, got {x.shape[-1]}")
    lead = x.shape[:-1]
    groups = x.float().reshape(*lead, 8, MXFP4_KV_GROUP)
    amax = groups.abs().amax(dim=-1)
    is_zero = amax == 0
    ratio = torch.where(is_zero, torch.ones_like(amax), amax / 6.0)
    bits = ratio.view(torch.int32)
    expo = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    expo = expo.clamp(-126, 127)
    scale_code = torch.where(is_zero, torch.zeros_like(expo), expo + 127)
    inv_scale = torch.where(
        is_zero, torch.zeros_like(amax), torch.exp2(-expo.to(torch.float32))
    )
    scaled = groups * inv_scale.unsqueeze(-1)
    mag = scaled.abs()
    thresholds = ((0.25, False), (0.75, True), (1.25, False), (1.75, True))
    thresholds += ((2.5, False), (3.5, True), (5.0, False))
    code = torch.zeros_like(mag, dtype=torch.int32)
    for bound, inclusive in thresholds:
        code += (mag >= bound if inclusive else mag > bound).to(torch.int32)
    code |= (scaled < 0).to(torch.int32) << 3
    code = code.reshape(*lead, MXFP4_KV_HEAD_DIM)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    out = torch.zeros(*lead, MXFP4_KV_ROW_BYTES, dtype=torch.uint8, device=x.device)
    out[..., :MXFP4_KV_DATA_BYTES] = packed
    out[..., MXFP4_KV_DATA_BYTES : MXFP4_KV_DATA_BYTES + 8] = scale_code.to(torch.uint8)
    return out


def dequantize_kv_mxfp4(
    rows: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """``uint8 [..., 144]`` MXFP4 rows -> ``[..., 256]`` values in ``dtype``."""
    if rows.dtype != torch.uint8 or rows.shape[-1] != MXFP4_KV_ROW_BYTES:
        raise ValueError(
            f"expected uint8 [..., {MXFP4_KV_ROW_BYTES}], got {rows.dtype} "
            f"{tuple(rows.shape)}"
        )
    lead = rows.shape[:-1]
    packed = rows[..., :MXFP4_KV_DATA_BYTES].to(torch.int32)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(
        *lead, 8, MXFP4_KV_GROUP
    )
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=rows.device)
    values = table[codes & 7]
    values = torch.where(codes >= 8, -values, values)
    scale_code = rows[..., MXFP4_KV_DATA_BYTES : MXFP4_KV_DATA_BYTES + 8].to(
        torch.int32
    )
    scale = torch.where(
        scale_code == 0,
        torch.zeros_like(scale_code, dtype=torch.float32),
        torch.exp2((scale_code - 127).to(torch.float32)),
    )
    return (values * scale.unsqueeze(-1)).reshape(*lead, MXFP4_KV_HEAD_DIM).to(dtype)
