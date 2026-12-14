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


def validate_annotation_format(
    annotation_format: str, record_shapes: Optional[bool], activities: list[str]
) -> None:
    if annotation_format not in ("legacy", "structured"):
        raise ValueError("annotation_format must be 'legacy' or 'structured'")
    if annotation_format == "structured":
        if not record_shapes or "CPU" not in activities:
            raise ValueError(
                "structured annotations require record_shapes=true and CPU activity"
            )
        if not supports_annotation_args():
            raise ValueError(
                "this PyTorch build does not support structured annotations"
            )


def record_profile_span(name: str, args: Optional[AnnotationArgs] = None):
    """Pass scalar arguments through Kineto's record_shapes/keyword_values path."""
    import torch

    if args and supports_annotation_args():
        return torch._C._profiler._RecordFunctionFast(
            name, keyword_values={**args, "scope": "user_scope"}
        )
    return torch.profiler.record_function(name)
