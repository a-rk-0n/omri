# SPDX-License-Identifier: Apache-2.0
"""
`omri.instruments.kv_packed_int4_mri` — Real Bit-Packed `uint8` `INT4` KV-Cache
Engine, Memory Allocator Decomposition & Clean `Holm(3)` Analyzer
(**OMRI v1.2.1 / Preprint #16: `OMRI-KVCACHE-PACKED-INT4`**).

Zero C++ build dependencies (pure PyTorch + lazy optional `@triton.jit` fused unpack
on CUDA `sm_75+`, pure NumPy core for stats/analysis):
  - Exact `2 x 4-bit` nibble bit-packing into `uint8` storage (`pack_group_int4_uint8`
    & `unpack_group_int4_eager` & optional `unpack_group_int4_triton`).
  - Exact KIVI layout (`per-channel K` along seq dim in `g=32` groups, `per-token V`
    along head_dim in `g=32` groups, native `FP16`/`BF16` `(scale, zero_point)` metadata,
    unquantized rolling residual tail `r_keep = L - 32*floor((L-32)/32)`) AND `Q10`
    (`per-token K, per-token V`).
  - Exact deduplicated physical GPU storage accounting via `untyped_storage().data_ptr()`
    (`persistent_storage_nbytes`), separating persistent bytes, `allocated_bytes.all.current`,
    transient `allocated_bytes.all.peak`, `reserved_bytes.all.current`, and
    `inactive_split_bytes.all.current`.
  - Clean `Holm(3)` (`Bonferroni(3)` alongside, exact `2^G` two-sided sign-flip,
    exact Wilcoxon signed-rank, `10k` BCa CI on `family_id`-sorted vectors, automatic
    `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` if `G < 8`, zero manipulation checks inside Holm).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .._version import __version__
from ..core.stats import holm_bonferroni
from .kv_competent_mri import _exact_two_sided_sign_flip_p
from .kv_confirm_7b_mri import (
    compute_bca_bootstrap_ci95,
    compute_exact_wilcoxon_signed_rank_p,
)
from .kv_fracture_mri import compute_kivi_quantized_prefix_len

_MIN_CONFIRMATORY_G = 8


def compute_packed_int4_analytical_bytes(
    batch_size: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    group_size: int = 32,
    residual_len: int = 32,
    fp_elem_bytes: int = 2,
    axis_k: str = "per_channel",
    axis_v: str = "per_token",
) -> Dict[str, int]:
    """
    Exact analytical persistent byte count for one attention KV layer stored as:
      - `t_quant = g * floor((L - r) / g)` packed `uint8` (`0.5 B/elem`) + `(scale, zero_point)`
        in `fp_elem_bytes` per group of `group_size` elements,
      - `r_keep = L - t_quant` unquantized tail in `fp_elem_bytes`.
    Supports exact alignment check when `head_dim` is not divisible by `group_size` (e.g. `hd=80`).
    """
    if seq_len <= 0 or batch_size <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("Dimensions must be positive")
    t_quant, r_keep = compute_kivi_quantized_prefix_len(seq_len, group_size=group_size, residual_len=residual_len)
    native_bytes = 2 * batch_size * num_kv_heads * seq_len * head_dim * fp_elem_bytes
    if t_quant == 0:
        return {
            "t_quant": 0,
            "r_keep": r_keep,
            "native_bytes": native_bytes,
            "payload_bytes": 0,
            "meta_bytes": 0,
            "residual_bytes": native_bytes,
            "packed_total_bytes": native_bytes,
            "compression_ratio": 1.0,  # type: ignore[dict-item]
        }

    def _side_bytes(axis: str) -> Tuple[int, int]:
        if axis == "per_channel":
            # Group along seq_len (always exact multiple of group_size because t_quant = n_g * g!)
            n_g = t_quant // group_size
            pay = batch_size * num_kv_heads * head_dim * n_g * (group_size // 2)
            meta = batch_size * num_kv_heads * head_dim * n_g * 2 * fp_elem_bytes
        elif axis == "per_token":
            # Group along head_dim (pad last group if head_dim % group_size != 0, e.g. hd=80 -> 3 groups of 32!)
            n_g = (head_dim + group_size - 1) // group_size
            pay = batch_size * num_kv_heads * t_quant * n_g * (group_size // 2)
            meta = batch_size * num_kv_heads * t_quant * n_g * 2 * fp_elem_bytes
        else:
            raise ValueError(f"Unknown axis: {axis!r}")
        return pay, meta

    pk, mk = _side_bytes(axis_k)
    pv, mv = _side_bytes(axis_v)
    res_b = 2 * batch_size * num_kv_heads * r_keep * head_dim * fp_elem_bytes
    tot = pk + mk + pv + mv + res_b
    return {
        "t_quant": t_quant,
        "r_keep": r_keep,
        "native_bytes": native_bytes,
        "payload_bytes": pk + pv,
        "meta_bytes": mk + mv,
        "residual_bytes": res_b,
        "packed_total_bytes": tot,
    }


def _fake_qdq_group_fp(x_grp: Any, orig_dtype: Any) -> Tuple[Any, Any, Any]:
    """
    Computes exact asymmetric 4-bit `(q_int [0..15], scale, x_min)` matching KIVI /
    `kv_fracture_mri.py` verbatim (`y = q * scale + x_min`, zero `zp` clamping bias!).
    """
    import torch

    xf = x_grp.float()
    x_min = xf.amin(dim=-1, keepdim=True)
    x_max = xf.amax(dim=-1, keepdim=True)
    rng = (x_max - x_min).clamp(min=1e-8)
    scale = (rng / 15.0).to(dtype=orig_dtype)
    xmin_q = x_min.to(dtype=orig_dtype)
    q = torch.round((xf - xmin_q.float()) / scale.float().clamp(min=1e-12)).clamp(0.0, 15.0).to(torch.uint8)
    return q, scale.squeeze(-1), xmin_q.squeeze(-1)


def pack_tensor_int4_uint8(x: Any, group_size: int = 32) -> Dict[str, Any]:
    """
    Packs last dimension of tensor `x` (`[..., M]`) into real `uint8` (`2 x 4-bit` nibbles/byte):
    low nibble = even element, high nibble = odd element. Pads trailing elements with `0` if `M % g != 0`.
    Returns `(packed_uint8, scale, zero_point, orig_last_dim, orig_dtype, group_size)`.
    """
    import torch

    if group_size % 2 != 0:
        raise ValueError("group_size must be even")
    orig_dt = x.dtype
    m = int(x.shape[-1])
    pad_n = (group_size - (m % group_size)) % group_size
    if pad_n > 0:
        x = torch.nn.functional.pad(x, (0, pad_n), value=0.0)
    n_g = int(x.shape[-1]) // group_size
    xg = x.reshape(*x.shape[:-1], n_g, group_size)
    q, sc, zp = _fake_qdq_group_fp(xg, orig_dt)
    lo = q[..., 0::2]
    hi = q[..., 1::2]
    packed = (lo | (hi << 4)).contiguous()
    return {
        "packed": packed,
        "scale": sc.contiguous(),
        "zp": zp.contiguous(),
        "orig_last_dim": m,
        "orig_dtype": orig_dt,
        "group_size": group_size,
    }


def unpack_tensor_int4_eager(pack: Mapping[str, Any], out_buf: Optional[Any] = None) -> Any:
    """Pure-PyTorch eager nibble unpack — bitwise reference matching `_fake_qdq_group_fp`."""
    import torch

    pk = pack["packed"]
    sc = pack["scale"]
    zp = pack["zp"]
    m = int(pack["orig_last_dim"])
    dt = pack["orig_dtype"]
    lo = (pk & 0x0F).to(torch.float32)
    hi = ((pk >> 4) & 0x0F).to(torch.float32)
    scf = sc.to(torch.float32).unsqueeze(-1)
    minf = zp.to(torch.float32).unsqueeze(-1)
    y0 = lo * scf + minf
    y1 = hi * scf + minf
    out = torch.stack((y0, y1), dim=-1).reshape(*pk.shape[:-2], -1)[..., :m].to(dtype=dt)
    if out_buf is not None:
        out_buf.copy_(out)
        return out_buf
    return out


_TRITON_KERNEL_CACHE: Dict[str, Any] = {}


def get_triton_unpack_kernel() -> Optional[Any]:
    """Lazily compiles `@triton.jit` fused `uint8 -> fp16/bf16` nibble unpack kernel if Triton is available on CUDA."""
    if "fn" in _TRITON_KERNEL_CACHE:
        return _TRITON_KERNEL_CACHE["fn"]
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _unpack_int4_u8_kernel(
            packed_ptr, scale_ptr, zp_ptr, out_ptr,
            n_pairs, group_pairs: tl.constexpr, BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n_pairs
            pk = tl.load(packed_ptr + offs, mask=mask, other=0).to(tl.int32)
            lo = (pk & 0x0F).to(tl.float32)
            hi = ((pk >> 4) & 0x0F).to(tl.float32)
            gidx = offs // group_pairs
            sc = tl.load(scale_ptr + gidx, mask=mask, other=1.0).to(tl.float32)
            xmin = tl.load(zp_ptr + gidx, mask=mask, other=0.0).to(tl.float32)
            y0 = lo * sc + xmin
            y1 = hi * sc + xmin
            tl.store(out_ptr + 2 * offs, y0.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(out_ptr + 2 * offs + 1, y1.to(out_ptr.dtype.element_ty), mask=mask)

        _TRITON_KERNEL_CACHE["fn"] = _unpack_int4_u8_kernel
        return _unpack_int4_u8_kernel
    except Exception:
        _TRITON_KERNEL_CACHE["fn"] = None
        return None


def unpack_tensor_int4_triton(pack: Mapping[str, Any], out_buf: Optional[Any] = None) -> Any:
    """
    Fused `@triton.jit` nibble unpack when `orig_last_dim` is aligned (zero intermediate `lo`/`hi` allocations).
    Falls back seamlessly to `unpack_tensor_int4_eager` when Triton is absent or on CPU.
    """
    import torch

    pk = pack["packed"]
    kern = get_triton_unpack_kernel()
    m = int(pack["orig_last_dim"])
    g = int(pack["group_size"])
    if kern is None or (not pk.is_cuda) or (m % g != 0):
        return unpack_tensor_int4_eager(pack, out_buf=out_buf)
    dt = pack["orig_dtype"]
    flat_pk = pk.reshape(-1)
    flat_sc = pack["scale"].reshape(-1)
    flat_zp = pack["zp"].reshape(-1)
    n_pairs = int(flat_pk.numel())
    g_pairs = g // 2
    target_shape = (*pk.shape[:-2], m)
    if out_buf is not None and tuple(out_buf.shape) == target_shape and out_buf.is_contiguous():
        dst = out_buf
    else:
        dst = torch.empty(target_shape, dtype=dt, device=pk.device)
    grid = ((n_pairs + 255) // 256,)
    with torch.cuda.device(pk.device):
        kern[grid](flat_pk, flat_sc, flat_zp, dst.reshape(-1), n_pairs, group_pairs=g_pairs, BLOCK=256)
    return dst


def fake_qdq_from_pack_params(x: Any, group_size: int = 32) -> Any:
    """Reference fake-QDQ using the exact same rounding equations as `pack_tensor_int4_uint8` (NO bit-packing)."""
    import torch

    orig_dt = x.dtype
    m = int(x.shape[-1])
    pad_n = (group_size - (m % group_size)) % group_size
    if pad_n > 0:
        x = torch.nn.functional.pad(x, (0, pad_n), value=0.0)
    n_g = int(x.shape[-1]) // group_size
    xg = x.reshape(*x.shape[:-1], n_g, group_size)
    q, sc, xmin = _fake_qdq_group_fp(xg, orig_dt)
    y = (q.float() * sc.float().unsqueeze(-1) + xmin.float().unsqueeze(-1)).reshape(*x.shape[:-1], -1)[..., :m].to(dtype=orig_dt)
    return y


def _pack_kv_axis(t: Any, axis: str, group_size: int) -> Dict[str, Any]:
    """`t`: `[B, H, T, D]`. Returns pack dict preserving exact `axis` semantics."""
    if axis == "per_channel":
        # Transpose to [B, H, D, T] so packing groups along T!
        return {"axis": "per_channel", "data": pack_tensor_int4_uint8(t.transpose(-1, -2).contiguous(), group_size=group_size)}
    if axis == "per_token":
        return {"axis": "per_token", "data": pack_tensor_int4_uint8(t.contiguous(), group_size=group_size)}
    raise ValueError(f"Unknown axis: {axis!r}")


def _unpack_kv_axis(entry: Mapping[str, Any], engine: str = "triton", out_buf: Optional[Any] = None) -> Any:
    fn = unpack_tensor_int4_triton if engine == "triton" else unpack_tensor_int4_eager
    if entry["axis"] == "per_channel":
        raw = fn(entry["data"])
        y = raw.transpose(-1, -2).contiguous()
        if out_buf is not None:
            out_buf.copy_(y)
            return out_buf
        return y
    return fn(entry["data"], out_buf=out_buf)


def deduplicated_storage_nbytes(tensors: Sequence[Any]) -> int:
    """Exact unique underlying storage bytes across all tensors (no double-counting views!)."""
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t is None:
            continue
        st = t.untyped_storage()
        ptr = int(st.data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(st.nbytes())
    return total


class PackedInt4LayerState:
    """Real bit-packed `uint8` storage for one attention layer with rolling unquantized residual tail."""

    def __init__(
        self,
        k_init: Any,
        v_init: Any,
        axis_k: str = "per_channel",
        axis_v: str = "per_token",
        group_size: int = 32,
        residual_len: int = 32,
    ) -> None:
        import torch

        self.axis_k = axis_k
        self.axis_v = axis_v
        self.group_size = int(group_size)
        self.residual_len = int(residual_len)
        self.t_quant = 0
        self.k_packs: List[Dict[str, Any]] = []
        self.v_packs: List[Dict[str, Any]] = []
        self.k_res = k_init.contiguous().clone()
        self.v_res = v_init.contiguous().clone()
        self.seq_len = int(k_init.shape[-2])
        self._flush_ready()

    def _flush_ready(self) -> None:
        import torch

        cur_r = int(self.k_res.shape[-2])
        if cur_r <= self.residual_len:
            return
        n_g = (cur_r - self.residual_len) // self.group_size
        if n_g <= 0:
            return
        tq_add = n_g * self.group_size
        k_q = self.k_res[:, :, :tq_add, :].contiguous()
        v_q = self.v_res[:, :, :tq_add, :].contiguous()
        self.k_packs.append(_pack_kv_axis(k_q, self.axis_k, self.group_size))
        self.v_packs.append(_pack_kv_axis(v_q, self.axis_v, self.group_size))
        self.k_res = self.k_res[:, :, tq_add:, :].contiguous().clone()
        self.v_res = self.v_res[:, :, tq_add:, :].contiguous().clone()
        self.t_quant += tq_add

    def append(self, k_new: Any, v_new: Any) -> None:
        import torch

        self.k_res = torch.cat((self.k_res, k_new), dim=-2)
        self.v_res = torch.cat((self.v_res, v_new), dim=-2)
        self.seq_len += int(k_new.shape[-2])
        self._flush_ready()

    def materialize(self, engine: str = "triton", k_buf: Optional[Any] = None, v_buf: Optional[Any] = None) -> Tuple[Any, Any]:
        """Materializes dense `[B, H, T, D]` for this layer into optional caller-supplied streaming workspace."""
        import torch

        if not self.k_packs:
            if k_buf is not None and v_buf is not None:
                k_out = k_buf[:, :, : self.seq_len, :]
                v_out = v_buf[:, :, : self.seq_len, :]
                k_out.copy_(self.k_res)
                v_out.copy_(self.v_res)
                return k_out, v_out
            return self.k_res, self.v_res
        if k_buf is not None and v_buf is not None and int(k_buf.shape[-2]) >= self.seq_len:
            k_out = k_buf[:, :, : self.seq_len, :]
            v_out = v_buf[:, :, : self.seq_len, :]
            pos = 0
            for kp, vp in zip(self.k_packs, self.v_packs):
                tk = _unpack_kv_axis(kp, engine=engine)
                tv = _unpack_kv_axis(vp, engine=engine)
                seg = int(tk.shape[-2])
                k_out[:, :, pos : pos + seg, :].copy_(tk)
                v_out[:, :, pos : pos + seg, :].copy_(tv)
                pos += seg
            k_out[:, :, pos : self.seq_len, :].copy_(self.k_res)
            v_out[:, :, pos : self.seq_len, :].copy_(self.v_res)
            return k_out, v_out
        ks = [_unpack_kv_axis(kp, engine=engine) for kp in self.k_packs] + [self.k_res]
        vs = [_unpack_kv_axis(vp, engine=engine) for vp in self.v_packs] + [self.v_res]
        return torch.cat(ks, dim=-2), torch.cat(vs, dim=-2)

    def iter_tensors(self) -> List[Any]:
        ts: List[Any] = [self.k_res, self.v_res]
        for p in self.k_packs:
            d = p["data"]
            ts.extend((d["packed"], d["scale"], d["zp"]))
        for p in self.v_packs:
            d = p["data"]
            ts.extend((d["packed"], d["scale"], d["zp"]))
        return ts

    def persistent_nbytes(self) -> int:
        return deduplicated_storage_nbytes(self.iter_tensors())


def verify_packed_int4_roundtrip_boundaries(
    lengths: Sequence[int] = (31, 32, 33, 4095, 4096, 4097),
    head_dim: int = 128,
    group_size: int = 32,
    residual_len: int = 32,
    device: str = "cpu",
    dtype_name: str = "float16",
    check_triton: bool = False,
) -> Dict[str, Any]:
    """Engineering floor check: bit-exact roundtrip parity `packed uint8 == fake-QDQ` at flush boundaries."""
    import torch

    dt = torch.float16 if dtype_name == "float16" else torch.bfloat16
    dev = torch.device(device)
    torch.manual_seed(20261230)
    rows: List[Dict[str, Any]] = []
    all_ok = True
    for L in lengths:
        k = torch.randn((1, 2, L, head_dim), dtype=dt, device=dev)
        v = torch.randn((1, 2, L, head_dim), dtype=dt, device=dev)
        for nm, ak, av in (("KIVI_Q00", "per_channel", "per_token"), ("Q10", "per_token", "per_token")):
            st = PackedInt4LayerState(k, v, axis_k=ak, axis_v=av, group_size=group_size, residual_len=residual_len)
            ku, vu = st.materialize(engine="eager")
            tq, rq = compute_kivi_quantized_prefix_len(L, group_size=group_size, residual_len=residual_len)
            assert st.t_quant == tq and int(st.k_res.shape[-2]) == rq
            if tq > 0:
                kq_ref = (
                    fake_qdq_from_pack_params(k[:, :, :tq, :].transpose(-1, -2).contiguous(), group_size).transpose(-1, -2).contiguous()
                    if ak == "per_channel"
                    else fake_qdq_from_pack_params(k[:, :, :tq, :].contiguous(), group_size)
                )
                vq_ref = fake_qdq_from_pack_params(v[:, :, :tq, :].contiguous(), group_size)
                k_ref = torch.cat((kq_ref, k[:, :, tq:, :]), dim=-2)
                v_ref = torch.cat((vq_ref, v[:, :, tq:, :]), dim=-2)
            else:
                k_ref, v_ref = k, v
            ke = float((ku - k_ref).abs().max().item())
            ve = float((vu - v_ref).abs().max().item())
            tri_ok = True
            if check_triton and dev.type == "cuda" and (head_dim % group_size == 0):
                kt, vt = st.materialize(engine="triton")
                tri_ok = bool(torch.equal(kt.view(torch.uint16), ku.view(torch.uint16)) and torch.equal(vt.view(torch.uint16), vu.view(torch.uint16)))
            ok = (ke == 0.0 and ve == 0.0 and tri_ok)
            all_ok = all_ok and ok
            bud = compute_packed_int4_analytical_bytes(1, 2, L, head_dim, group_size, residual_len, 2, ak, av)
            rows.append({
                "L": int(L), "scheme": nm, "t_quant": tq, "r_keep": rq,
                "k_max_diff": ke, "v_max_diff": ve, "triton_bit_eq": tri_ok,
                "storage_nbytes": st.persistent_nbytes(), "analytical_bytes": bud["packed_total_bytes"],
                "exact_byte_match": bool(st.persistent_nbytes() == bud["packed_total_bytes"]),
            })
    return {"all_passed": all_ok, "rows": rows}


def analyze_packed_int4_holm3(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Clean **non-inflated `Holm(3)`** (`alpha = 0.05`, `Bonferroni(3)` alongside, exact `2^G`
    two-sided magnitude-weighted sign-flip, `family_id`-sorted for deterministic BCa CIs,
    auto-downgrade to `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` if `G < 8`):
      - `H1_streaming_peak_kv_delta_log_ratio`: `ln(peak_KV_delta(packed_stream) / peak_KV_delta(fp16_native))`
      - `H2_quality_packed_kivi_minus_matched_h2o_kl`: `KL(PackedInt4_KIVI) - KL(matched_byte_H2O_FP16)`
      - `H3_decode32_latency_log_ratio_triton_vs_fp16`: `ln(t_decode_32(Triton_stream) / t_decode_32(fp16_native))`
    """
    srows = sorted(rows, key=lambda r: str(r.get("family_id", "")))
    keys = (
        "H1_streaming_peak_kv_delta_log_ratio",
        "H2_quality_packed_kivi_minus_matched_h2o_kl",
        "H3_decode32_latency_log_ratio_triton_vs_fp16",
    )
    vals_map = {k: [float(r[k]) for r in srows] for k in keys}
    g = len(srows)
    is_conf = g >= _MIN_CONFIRMATORY_G
    raw_ps = [_exact_two_sided_sign_flip_p(vals_map[k]) if g else 1.0 for k in keys]
    adj_ps, rejs = holm_bonferroni(raw_ps)
    bonf_ps = [min(1.0, 3.0 * p) for p in raw_ps]

    tests: Dict[str, Any] = {}
    for idx, k in enumerate(keys):
        vs = vals_map[k]
        tot = (1 << g) if (0 < g <= 16) else None
        ws = compute_exact_wilcoxon_signed_rank_p(vs) if vs else {}
        bca = compute_bca_bootstrap_ci95(vs, n_boot=10000, seed=20261230) if vs else {}
        tests[k] = {
            "hypothesis": k,
            "G": g,
            "mean": round(float(np.mean(vs)) if vs else 0.0, 6),
            "median": round(float(np.median(vs)) if vs else 0.0, 6),
            "n_pos": sum(1 for x in vs if x > 0),
            "n_neg": sum(1 for x in vs if x < 0),
            "n_tie": sum(1 for x in vs if x == 0),
            "k_2s": int(round(raw_ps[idx] * tot)) if tot is not None else None,
            "total_flips": tot,
            "raw_p_2s_sign_flip": round(float(raw_ps[idx]), 6),
            "p_holm_3": round(float(adj_ps[idx]), 6),
            "p_bonf_3": round(float(bonf_ps[idx]), 6),
            "reject_holm3": bool(is_conf and rejs[idx]),
            "reject_bonf3": bool(is_conf and bonf_ps[idx] < 0.05),
            "wilcoxon_signed_rank": ws,
            "bca_95_ci": bca,
        }
    return {
        "omri_version": __version__,
        "confirmatory_tier": "CONFIRMATORY_GE8" if is_conf else "DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES",
        "family_ids_sorted": [str(r.get("family_id", "")) for r in srows],
        "holm3_tests": tests,
    }
