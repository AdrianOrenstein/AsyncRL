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


def estimate_ticks(
    agent: Any,
    sample_observation: Any,
    rng: jax.Array,
    metric: Literal["kernels", "bytes", "flops"] = "kernels",
) -> Any:
    """Compile each agent method individually outside jit and store relative integer ticks on agent.timers."""
    import jax.numpy as jnp
    from interfaces import TimedMethod

    if hasattr(agent, "_tick_pricing_calls"):
        named_calls = agent._tick_pricing_calls(sample_observation, rng)
    else:
        next_agent, sample_agent_state = agent.perceive(sample_observation)
        agent_class = type(agent)
        named_calls = {
            "perceive": (agent_class.perceive, (agent, sample_observation)),
            "learn": (agent_class.learn, (next_agent, sample_agent_state, sample_observation, rng)),
            "background_plan": (agent_class.background_plan, (next_agent, rng)),
            "decision_time_plan": (agent_class.decision_time_plan, (next_agent, sample_agent_state, rng)),
            "act": (agent_class.act, (next_agent, sample_agent_state, rng)),
        }
    relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
    if agent.timers:
        updated_timers = {
            name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
            for name, timer in agent.timers.items()
        }
    else:
        updated_timers = {
            name: TimedMethod.init(jnp.int32(0), default_ticks=ticks) for name, ticks in relative_ticks.items()
        }
    return agent.replace(timers=updated_timers)
