"""Typed arguments for PyTorch profiler spans (independent of NVTX ranges)."""

from functools import lru_cache
from typing import Optional

AnnotationArgs = dict[str, str | int | bool]


@lru_cache(maxsize=1)
def supports_annotation_args() -> bool:
    import torch

    fast = getattr(getattr(torch._C, "_profiler", None), "_RecordFunctionFast", None)
    if fast is None:
        return False
    try:
        # Probe the constructor without entering a range or recording an event.
        fast("sglang.annotation_probe", keyword_values={"scope": "user_scope"})
    except TypeError:
        return False
    return True


def record_profile_span(name: str, args: Optional[AnnotationArgs] = None):
    """Pass scalar arguments through Kineto's record_shapes/keyword_values path."""
    import torch

    if args and supports_annotation_args():
        return torch._C._profiler._RecordFunctionFast(
            name, keyword_values={**args, "scope": "user_scope"}
        )
    return torch.profiler.record_function(name)
