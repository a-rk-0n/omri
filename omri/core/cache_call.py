# SPDX-License-Identifier: Apache-2.0
"""
Forward-compatible cache keyword dispatcher for HuggingFace `transformers 4.48 .. 5.40+`.

Detects per model class whether `.forward()` accepts `cache` (new canonical keyword in
`transformers >= 5.40`) or legacy `past_key_values`, avoiding deprecation warnings while
remaining compatible with older `transformers` releases and mock test doubles.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

_CACHE_KW_CACHE: Dict[type, str] = {}


def preferred_cache_kwarg(model: Any) -> str:
    """Returns `'cache'` if `model.forward` explicitly accepts `cache`, else `'past_key_values'`."""
    cls = type(model)
    cached = _CACHE_KW_CACHE.get(cls)
    if cached is not None:
        return cached
    kw = "past_key_values"
    try:
        sig = inspect.signature(model.forward)
        if "cache" in sig.parameters:
            kw = "cache"
    except (TypeError, ValueError):
        kw = "past_key_values"
    _CACHE_KW_CACHE[cls] = kw
    return kw


def call_model_with_cache(
    model: Any,
    input_ids: Any,
    cache_obj: Any = None,
    use_cache: Optional[bool] = True,
    **kwargs: Any,
) -> Any:
    """Invokes `model(input_ids, ..., <cache|past_key_values>=cache_obj)` safely."""
    call_kwargs = dict(kwargs)
    if cache_obj is not None:
        kw = preferred_cache_kwarg(model)
        call_kwargs[kw] = cache_obj
    if use_cache is not None:
        call_kwargs["use_cache"] = use_cache
    return model(input_ids, **call_kwargs)


def clear_cache_kwarg_cache() -> None:
    """Clears memoized model-class dispatch entries (useful in unit tests)."""
    _CACHE_KW_CACHE.clear()
