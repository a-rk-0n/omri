# SPDX-License-Identifier: Apache-2.0
"""
`ModelSession`: Single-load VRAM lifecycle manager for OMRI v1.0.6 (`B09–B12, B27, B38, B42`).

Key Engineering Guarantees:
  1. Loads `(model, tokenizer, config)` ONCE into GPU VRAM and shares the live instance across
     Layer MRI (Levels 1-5), KV-Cache MRI (Levels KV-0..KV-3), RoPE Repairs, Rate-Distortion,
     Task Kernel, and MLA/MoE Router MRI — zero double-load VRAM fragmentation!
  2. Native `nf4_fp16` (`BitsAndBytesConfig`) end-to-end support across BOTH Layer MRI
     (with pre-quantization FP32 `safetensors` SVD for exact Level-1 weight spectra) and KV MRI.
  3. `sm75` (`Tesla T4`, `cc_major < 8`) automatic `bfloat16 -> float16` hardware guard
     (recorded transparently in `ScanConfig.overrides`).
  4. `trust_remote_code=False` by default (`--trust-remote-code` explicit opt-in only).
  5. Dynamic `sdpa -> eager` context manager for `q_len <= 32` attention-map readout windows,
     plus `try/finally`-scoped `mamba_chunk_size` override.
"""

from __future__ import annotations

import contextlib
import gc
import math
import pathlib
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..config import ScanConfig
from .numerics import compute_three_spectral_ranks, set_deterministic_environment


def resolve_hf_backbone_anatomy(model: Any) -> Dict[str, Any]:
    """Resolves decoder layer list, final norm, lm_head, softcapping, and sliding-window config."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)

    layers = None
    final_norm = None
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "backbone", None),
        getattr(model, "transformer", None),
        getattr(model, "gpt_neox", None),
    ]
    for root in candidates:
        if root is None:
            continue
        for l_attr in ("layers", "h", "blocks"):
            cand_l = getattr(root, l_attr, None)
            if cand_l is not None and hasattr(cand_l, "__len__") and len(cand_l) > 0:
                layers = cand_l
                for n_attr in ("norm", "final_layernorm", "ln_f", "norm_f", "final_norm"):
                    if getattr(root, n_attr, None) is not None:
                        final_norm = getattr(root, n_attr)
                        break
                break
        if layers is not None:
            break

    if layers is None:
        raise RuntimeError(f"Could not locate decoder layers in {type(model).__name__}")

    lm_head = getattr(model, "lm_head", None) or getattr(model, "embed_out", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError(f"Could not locate output lm_head in {type(model).__name__}")

    embed_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    logits_scaling = getattr(text_cfg, "logits_scaling", None)
    hidden_size = int(getattr(text_cfg, "hidden_size", getattr(text_cfg, "d_model", 0)))
    vocab_size = int(getattr(text_cfg, "vocab_size", 0))
    arch_list = getattr(cfg, "architectures", None) or [type(model).__name__]
    sliding_window = getattr(text_cfg, "sliding_window", None)
    layer_types = getattr(text_cfg, "layer_types", None)

    return {
        "arch_name": arch_list[0],
        "layers": layers,
        "n_layers": len(layers),
        "embed": embed_mod,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "softcap": float(softcap) if softcap is not None else None,
        "logits_scaling": float(logits_scaling) if logits_scaling is not None else None,
        "sliding_window_config": sliding_window,
        "layer_types_config": list(layer_types) if layer_types is not None else None,
    }


def locate_sequence_and_channel_submodules(layer_mod: Any) -> Tuple[Any, Any, str, str]:
    """Identifies the sequence-mixing (Attention/SSM/MLA) and channel-mixing (FFN/MoE) submodules."""
    seq_mod, seq_kind = None, "none"
    for attr, kind in (
        ("self_attn", "attention"),
        ("attn", "attention"),
        ("attention", "attention"),
        ("mamba", "ssm_mamba"),
        ("mixer", "ssm_mixer"),
        ("temporal_block", "recurrent"),
        ("linear_attn", "linear_attention"),
    ):
        cand = getattr(layer_mod, attr, None)
        if cand is not None:
            seq_mod = cand
            if hasattr(cand, "kv_a_proj_with_mqa") or hasattr(cand, "kv_b_proj"):
                seq_kind = "mla_attention"
            else:
                seq_kind = kind
            break

    ch_mod, ch_kind = None, "none"
    for attr, kind in (
        ("block_sparse_moe", "sparse_moe"),
        ("mlp", "ffn_mlp"),
        ("feed_forward", "ffn_mlp"),
        ("ffn", "ffn_mlp"),
        ("shared_mlp", "shared_moe_mlp"),
    ):
        cand = getattr(layer_mod, attr, None)
        if cand is not None:
            ch_mod = cand
            if hasattr(cand, "experts") or hasattr(cand, "gate") and not hasattr(cand, "gate_proj"):
                ch_kind = "sparse_moe"
            else:
                ch_kind = kind
            break

    return seq_mod, ch_mod, seq_kind, ch_kind


class ModelSession:
    """Single-load HuggingFace model & tokenizer session with hardware-aware precision guards."""

    def __init__(
        self,
        cfg: ScanConfig,
        loaded_model: Optional[Any] = None,
        loaded_tokenizer: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.model: Any = loaded_model
        self.tokenizer: Any = loaded_tokenizer
        self.owns_model: bool = loaded_model is None
        self.device: Any = None
        self.torch_dtype: Any = None
        self.effective_dtype_str: str = cfg.dtype_str
        self.use_nf4_gpu: bool = cfg.dtype_str == "nf4_fp16"
        self.resolved_revision: str = cfg.revision or "main"
        self.pre_total_params: int = 0
        self.pre_seq_ranks: Dict[int, List[Dict[str, float]]] = {}
        self.pre_ch_ranks: Dict[int, List[Dict[str, float]]] = {}
        self.pre_down_col_norms: Dict[int, Any] = {}
        self.anatomy: Optional[Dict[str, Any]] = None

    def open(self) -> "ModelSession":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_deterministic_environment(self.cfg.seed)
        if self.model is not None and self.tokenizer is not None:
            p0 = next((p for p in self.model.parameters() if not p.is_meta), None)
            self.device = p0.device if p0 is not None else torch.device("cpu")
            self.torch_dtype = p0.dtype if p0 is not None else torch.float32
            self.effective_dtype_str = str(self.torch_dtype).replace("torch.", "")
            self.model.eval()
            self.anatomy = resolve_hf_backbone_anatomy(self.model)
            return self

        has_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda:0" if has_cuda else "cpu")
        req_dt = self.cfg.dtype_str

        if has_cuda:
            cc_major, _ = torch.cuda.get_device_capability(0)
            if req_dt == "bfloat16" and cc_major < 8 and not self.cfg.strict_dtype:
                self.cfg.record_override(
                    "dtype",
                    "bfloat16",
                    "float16",
                    f"GPU sm_{cc_major}x lacks native BF16 tensor cores; auto-selected float16 to avoid 8x emulation slowdown",
                )
                req_dt = "float16"
        else:
            if req_dt in ("float16", "nf4_fp16") and not self.cfg.strict_dtype:
                self.cfg.record_override(
                    "dtype",
                    req_dt,
                    "float32",
                    "CPU execution lacks fast/complete FP16/NF4 kernels; auto-selected float32",
                )
                req_dt = "float32"
                self.use_nf4_gpu = False

        self.effective_dtype_str = req_dt
        dt_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "nf4_fp16": torch.float16,
        }
        self.torch_dtype = dt_map.get(req_dt, torch.float16)

        load_source = self.cfg.model_id
        if self.use_nf4_gpu and has_cuda:
            from huggingface_hub import HfApi, snapshot_download
            from safetensors import safe_open

            try:
                info = HfApi().model_info(self.cfg.model_id, revision=self.cfg.revision)
                if getattr(info, "sha", None):
                    self.resolved_revision = str(info.sha)
            except Exception:
                pass

            allow_pats = ["*.safetensors", "*.json", "tokenizer*", "*.model", "*.txt", "*.tiktoken"]
            if self.cfg.trust_remote_code:
                allow_pats.append("*.py")
            snap_dir = snapshot_download(
                repo_id=self.cfg.model_id,
                revision=self.cfg.revision,
                allow_patterns=allow_pats,
            )
            load_source = snap_dir
            for sf_p in sorted(pathlib.Path(snap_dir).glob("*.safetensors")):
                with safe_open(str(sf_p), framework="pt", device="cpu") as sf:
                    for k_t in sf.keys():
                        shp = sf.get_slice(k_t).get_shape()
                        self.pre_total_params += int(math.prod(shp))
                        if len(shp) == 2 and min(shp) >= 16 and max(shp) <= 32768 and ".layers." in k_t:
                            after_l = k_t.split(".layers.", 1)[1]
                            l_str = after_l.split(".", 1)[0]
                            if not l_str.isdigit():
                                continue
                            li_k = int(l_str)
                            if any(s_tag in k_t for s_tag in (".self_attn.", ".attn.", ".mamba.")):
                                b_s = self.pre_seq_ranks.setdefault(li_k, [])
                                if len(b_s) < 6:
                                    wt = sf.get_tensor(k_t).to(self.device, dtype=torch.float32)
                                    sv = torch.linalg.svdvals(wt).cpu().to(dtype=torch.float64).numpy()
                                    b_s.append(compute_three_spectral_ranks(sv))
                                    del wt
                            elif any(c_tag in k_t for c_tag in (".mlp.", ".block_sparse_moe.")):
                                b_c = self.pre_ch_ranks.setdefault(li_k, [])
                                if len(b_c) < 6:
                                    wt = sf.get_tensor(k_t).to(self.device, dtype=torch.float32)
                                    sv = torch.linalg.svdvals(wt).cpu().to(dtype=torch.float64).numpy()
                                    b_c.append(compute_three_spectral_ranks(sv))
                                    del wt
                                if k_t.endswith(".mlp.down_proj.weight") or k_t.endswith(".mlp.shared_experts.down_proj.weight"):
                                    self.pre_down_col_norms[li_k] = sf.get_tensor(k_t).float().norm(dim=0)
            torch.cuda.empty_cache()

        rev_arg = None if load_source != self.cfg.model_id else self.cfg.revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            load_source,
            revision=rev_arg,
            trust_remote_code=bool(self.cfg.trust_remote_code),
        )

        load_kwargs: Dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "trust_remote_code": bool(self.cfg.trust_remote_code),
        }
        if rev_arg:
            load_kwargs["revision"] = rev_arg

        if has_cuda:
            if self.use_nf4_gpu:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                load_kwargs["device_map"] = {"": 0}
                load_kwargs["dtype"] = torch.float16
            else:
                load_kwargs["device_map"] = {"": 0}
                load_kwargs["dtype"] = self.torch_dtype
        else:
            load_kwargs["dtype"] = self.torch_dtype

        # Prefer `sdpa` for fast/low-VRAM prefill; `eager_attention_window()` switches dynamically for `q_len<=32`!
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                load_source,
                attn_implementation="sdpa",
                **load_kwargs,
            )
        except TypeError:
            # Older transformers expecting `torch_dtype` instead of `dtype`
            dt_v = load_kwargs.pop("dtype", self.torch_dtype)
            load_kwargs["torch_dtype"] = dt_v
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    load_source,
                    attn_implementation="sdpa",
                    **load_kwargs,
                )
            except Exception:
                self.model = AutoModelForCausalLM.from_pretrained(load_source, **load_kwargs)
        except Exception:
            dt_v = load_kwargs.pop("dtype", self.torch_dtype)
            load_kwargs["torch_dtype"] = dt_v
            self.model = AutoModelForCausalLM.from_pretrained(
                load_source,
                attn_implementation="eager",
                **load_kwargs,
            )

        if not has_cuda and getattr(self.model, "hf_device_map", None) is None:
            self.model = self.model.to(self.device)

        self.model.eval()
        commit_hash = getattr(getattr(self.model, "config", None), "_commit_hash", None)
        if commit_hash and self.resolved_revision in ("main", None, ""):
            self.resolved_revision = str(commit_hash)
        self.anatomy = resolve_hf_backbone_anatomy(self.model)
        return self

    def close(self) -> None:
        if self.owns_model and self.model is not None:
            del self.model
            self.model = None
        if self.owns_model and self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self) -> "ModelSession":
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def has_hybrid_mamba_cache(self) -> bool:
        if self.model is None:
            return False
        mod_ref = sys.modules.get(type(self.model).__module__)
        if getattr(mod_ref, "HybridMambaAttentionDynamicCache", None) is not None:
            return True
        lt = getattr(self.model.config, "layer_types", None) or []
        return any("mamba" in str(x).lower() for x in lt)

    @contextlib.contextmanager
    def eager_attention_window(self) -> Iterator[None]:
        """
        Temporarily switches attention modules from `sdpa` / `flash_attention_2` to `eager`
        ONLY during short `q_len <= 32` attention-map readout windows (`B27`), then restores!
        """
        if self.model is None:
            yield
            return
        prev_cfg_impl = getattr(self.model.config, "_attn_implementation", None) or "sdpa"
        saved_mod_impls: List[Tuple[Any, str, Any]] = []
        setter = getattr(self.model, "set_attn_implementation", None)
        switched_via_api = False
        if callable(setter):
            try:
                setter("eager")
                switched_via_api = True
            except Exception:
                switched_via_api = False
        for obj in [self.model.config] + [
             getattr(m, "config", None) for m in self.model.modules() if getattr(m, "config", None) is not None
        ] + list(self.model.modules()):
            for attr_n in ("_attn_implementation", "_attn_implementation_internal"):
                if hasattr(obj, attr_n):
                    cur_v = getattr(obj, attr_n)
                    if cur_v != "eager":
                        saved_mod_impls.append((obj, attr_n, cur_v))
                        try:
                            setattr(obj, attr_n, "eager")
                        except Exception:
                            pass
        try:
            yield
        finally:
            for obj, attr_n, old_val in reversed(saved_mod_impls):
                try:
                    setattr(obj, attr_n, old_val)
                except Exception:
                    pass
            if switched_via_api and prev_cfg_impl:
                try:
                    setter(prev_cfg_impl)
                except Exception:
                    pass

    @contextlib.contextmanager
    def mamba_chunk_override(self, max_chunk: int = 64, record_in_config: bool = True) -> Iterator[Optional[int]]:
        """
        Temporarily caps `mamba_chunk_size` to `max_chunk` in `try/finally` so pure-PyTorch
        `Mamba2.torch_forward` 6D workspaces fit comfortably on `15 GiB T4`, always restoring
        the model's native `mamba_chunk_size` (`256`) on exit (`B12`).
        """
        if self.model is None:
            yield None
            return
        orig_cfg_chunk = getattr(self.model.config, "mamba_chunk_size", None)
        saved_blk_chunks: List[Tuple[Any, int]] = []
        changed = False
        if isinstance(orig_cfg_chunk, int) and orig_cfg_chunk > max_chunk:
            self.model.config.mamba_chunk_size = max_chunk
            changed = True
        if self.anatomy is not None:
            for blk in self.anatomy["layers"]:
                mamba = getattr(blk, "mamba", None)
                if mamba is not None and hasattr(mamba, "chunk_size") and int(mamba.chunk_size) > max_chunk:
                    saved_blk_chunks.append((mamba, int(mamba.chunk_size)))
                    mamba.chunk_size = max_chunk
                    changed = True
        if changed and record_in_config and orig_cfg_chunk is not None:
            already = any(o.get("parameter") == "mamba_chunk_size" for o in self.cfg.overrides)
            if not already:
                self.cfg.record_override(
                    "mamba_chunk_size",
                    int(orig_cfg_chunk),
                    int(max_chunk),
                    "Pure-PyTorch Mamba2 6D workspace cap for 15 GiB T4 VRAM; restored in finally",
                )
        try:
            yield (int(orig_cfg_chunk) if isinstance(orig_cfg_chunk, int) else None)
        finally:
            if isinstance(orig_cfg_chunk, int):
                self.model.config.mamba_chunk_size = orig_cfg_chunk
            for mamba, old_c in saved_blk_chunks:
                mamba.chunk_size = old_c
