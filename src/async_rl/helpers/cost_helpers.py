"""Deterministic XLA cost estimation helpers kept separate from AgentAsyncInterface.

XLA exposes three deterministic hardware-aware signals on compiled executables
for future analytical roofline modeling without noisy wall-clock timing:
- Fused kernel count: sequential execution depth (parallel batch work fuses).
- Bytes accessed: memory bandwidth traffic.
- FLOPs: total serial arithmetic work.

By default, estimate_annotation_ticks uses fused kernel count as a fast
parallel-aware heuristic for relative annotation tick costs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import jax


def _compile_executable(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return jax.jit(fn).lower(*args, **kwargs).compile()


def estimate_fused_kernels(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> int:
    """Return the number of fused XLA HLO kernels for a compiled JAX function."""
    hlo_text = _compile_executable(fn, *args, **kwargs).as_text()
    return hlo_text.count("kind=k")


def estimate_bytes_accessed(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> int:
    """Return XLA static bytes accessed for a compiled JAX function."""
    analysis = _compile_executable(fn, *args, **kwargs).cost_analysis()
    if isinstance(analysis, list):
        return int(sum(entry.get("bytes accessed", 0.0) for entry in analysis if isinstance(entry, dict)))
    if isinstance(analysis, dict):
        return int(analysis.get("bytes accessed", 0.0))
    return 0


def estimate_flops(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> int:
    """Return XLA static FLOP count for a compiled JAX function."""
    analysis = _compile_executable(fn, *args, **kwargs).cost_analysis()
    if isinstance(analysis, list):
        return int(sum(entry.get("flops", 0.0) for entry in analysis if isinstance(entry, dict)))
    if isinstance(analysis, dict):
        return int(analysis.get("flops", 0.0))
    return 0


def estimate_annotation_ticks(
    named_calls: dict[str, tuple[Callable[..., Any], tuple[Any, ...]]],
    metric: Literal["kernels", "bytes", "flops"] = "kernels",
    min_ticks: int = 1,
) -> tuple[dict[str, int], dict[str, int]]:
    """Estimate deterministic relative integer ticks for named JAX functions.

    Args:
        named_calls: Mapping from stage name to (fn, example_args).
        metric: XLA metric to price annotations ("kernels", "bytes", or "flops").
        min_ticks: Minimum integer tick count for any stage with non-zero cost.

    Returns:
        Tuple of (relative_ticks, raw_costs) dictionaries keyed by stage name.
    """
    estimators = {
        "kernels": estimate_fused_kernels,
        "bytes": estimate_bytes_accessed,
        "flops": estimate_flops,
    }
    if metric not in estimators:
        raise ValueError(f"Unsupported metric {metric!r}; expected one of {tuple(estimators)}.")
    estimator = estimators[metric]
    raw_costs = {name: estimator(fn, *args) for name, (fn, args) in named_calls.items()}
    positive_costs = [count for count in raw_costs.values() if count > 0]
    unit = min(positive_costs) if positive_costs else 1
    relative_ticks = {
        name: max(min_ticks, int(round(count / unit))) if count > 0 else 0
        for name, count in raw_costs.items()
    }
    return relative_ticks, raw_costs
