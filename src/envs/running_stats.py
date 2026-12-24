"""Running mean and variance estimators (Welford and unbiased EMA) for pure-JAX wrappers."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


def default_float() -> Any:
    """Return JAX's canonical floating-point dtype."""
    return jax.dtypes.canonicalize_dtype(jnp.float64)


@struct.dataclass
class WelfordState:
    """Running Welford mean, variance, sum-of-squares, and sample count."""

    mean: jax.Array
    var: jax.Array
    sum_squared_diff: jax.Array
    count: jax.Array


@struct.dataclass
class EMAState:
    """Running unbiased exponential moving average mean and variance state."""

    mean: jax.Array
    var: jax.Array
    raw_second_moment: jax.Array
    weight_trace: jax.Array
    squared_weight_trace: jax.Array
    count: jax.Array
    alpha: float = struct.field(pytree_node=False)


class WelfordEstimator:
    """Exact online mean and variance estimator via Welford's algorithm."""

    @staticmethod
    def init(shape: tuple[int, ...]) -> WelfordState:
        """Initialize zero mean, unit variance, and zero count for the given shape."""
        dtype = default_float()
        return WelfordState(
            mean=jnp.zeros(shape, dtype=dtype),
            var=jnp.ones(shape, dtype=dtype),
            sum_squared_diff=jnp.zeros(shape, dtype=dtype),
            count=jnp.asarray(0.0, dtype=dtype),
        )

    @staticmethod
    @jax.jit
    def update(stats: WelfordState, sample: jax.Array) -> WelfordState:
        """Update Welford moments with one new sample."""
        return jax.lax.cond(
            stats.count == 0.0,
            lambda _: WelfordEstimator.init_with_sample(sample),
            lambda _: WelfordEstimator.update_from_moments(stats, sample),
            operand=None,
        )

    @staticmethod
    @jax.jit
    def init_with_sample(sample: jax.Array) -> WelfordState:
        """Initialize Welford state from the first observed sample."""
        dtype = default_float()
        sample_f = sample.astype(dtype)
        return WelfordState(
            mean=sample_f,
            var=jnp.ones_like(sample_f, dtype=dtype),
            sum_squared_diff=jnp.zeros_like(sample_f, dtype=dtype),
            count=jnp.asarray(1.0, dtype=dtype),
        )

    @staticmethod
    @jax.jit
    def update_from_moments(stats: WelfordState, sample: jax.Array) -> WelfordState:
        """Fold one sample into an initialized WelfordState."""
        sample_f = sample.astype(default_float())
        new_count = stats.count + 1.0
        new_mean = stats.mean + (sample_f - stats.mean) / new_count
        new_m2 = stats.sum_squared_diff + (sample_f - stats.mean) * (sample_f - new_mean)
        denom = jnp.maximum(new_count - 1.0, 1.0)
        new_var = jnp.where(new_count < 2.0, jnp.ones_like(new_m2), new_m2 / denom)
        return WelfordState(mean=new_mean, var=new_var, sum_squared_diff=new_m2, count=new_count)


class EMAEstimator:
    """Unbiased exponential moving average mean and variance estimator."""

    @staticmethod
    def init(shape: tuple[int, ...], alpha: float) -> EMAState:
        """Initialize EMA state for the given shape and smoothing factor alpha."""
        dtype = default_float()
        return EMAState(
            mean=jnp.zeros(shape, dtype=dtype),
            var=jnp.ones(shape, dtype=dtype),
            raw_second_moment=jnp.zeros(shape, dtype=dtype),
            weight_trace=jnp.zeros(shape, dtype=dtype),
            squared_weight_trace=jnp.zeros(shape, dtype=dtype),
            count=jnp.asarray(0.0, dtype=dtype),
            alpha=alpha,
        )

    @staticmethod
    @jax.jit
    def update(stats: EMAState, sample: jax.Array) -> EMAState:
        """Fold one sample into an EMAState with unbiased variance correction."""
        sample_f = sample.astype(default_float())
        alpha = stats.alpha
        new_count = stats.count + 1.0
        new_weight = stats.weight_trace + alpha * (1.0 - stats.weight_trace)
        new_sq_weight = (1.0 - alpha) ** 2 * stats.squared_weight_trace + alpha**2
        beta = alpha / new_weight

        new_mean = stats.mean + beta * (sample_f - stats.mean)
        new_m2 = stats.raw_second_moment + beta * (sample_f**2 - stats.raw_second_moment)
        correction = (new_weight**2) / jnp.maximum((new_weight**2) - new_sq_weight, 1e-8)
        new_var = jnp.maximum((new_m2 - new_mean**2) * correction, 1e-8)
        new_var = jnp.where(new_count < 2.0, jnp.ones_like(new_var), new_var)
        return EMAState(
            mean=new_mean,
            var=new_var,
            raw_second_moment=new_m2,
            weight_trace=new_weight,
            squared_weight_trace=new_sq_weight,
            count=new_count,
            alpha=alpha,
        )


@struct.dataclass
class RunningStats:
    """Dispatcher selecting Welford or unbiased EMA running moment estimation."""

    estimator_type: str = struct.field(pytree_node=False)
    alpha: float = struct.field(pytree_node=False)

    @classmethod
    def create(cls, estimator_type: str = "welford", alpha: float = 0.01) -> RunningStats:
        """Create a RunningStats estimator for either 'welford' or 'ema'."""
        normalized = estimator_type.lower()
        match normalized:
            case "welford" | "ema":
                return cls(estimator_type=normalized, alpha=alpha)
            case _:
                raise ValueError(f"Unknown estimator_type: {estimator_type!r}.")

    def init(self, shape: tuple[int, ...]) -> WelfordState | EMAState:
        """Allocate initial estimator state for shape."""
        match self.estimator_type:
            case "welford":
                return WelfordEstimator.init(shape)
            case "ema":
                return EMAEstimator.init(shape, alpha=self.alpha)
            case _:
                raise ValueError(f"Unknown estimator_type: {self.estimator_type!r}.")

    @partial(jax.jit, static_argnums=(0,))
    def update(self, state: WelfordState | EMAState, sample: jax.Array) -> WelfordState | EMAState:
        """Update estimator state with one sample."""
        match self.estimator_type:
            case "welford":
                return WelfordEstimator.update(state, sample)
            case "ema":
                return EMAEstimator.update(state, sample)
            case _:
                raise ValueError(f"Unknown estimator_type: {self.estimator_type!r}.")


__all__ = [
    "EMAEstimator",
    "EMAState",
    "RunningStats",
    "WelfordEstimator",
    "WelfordState",
    "default_float",
]
