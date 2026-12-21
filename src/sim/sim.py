"""Timing simulation primitives: TimedMethod, MethodTimerHandle, timed_method, and EnvObservation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

EnvTransition = tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]


class EnvObservation(NamedTuple):
    """Observation bundle delivered from AsyncEnvironment into AgentAsyncInterface."""

    observation: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    obs_ready: jax.Array


@struct.dataclass
class TimedMethod:
    """JAX PyTree tracking one delayed computation with start, step, ticks_left, and cancel."""

    # Last completed value visible to the agent.
    value: Any

    # New value kept hidden while ticks_left is above 0.
    pending: Any

    # Integer ticks left before pending replaces value (0 means idle).
    ticks_left: jax.Array

    # Default tick cost used when start omits t.
    default_ticks: jax.Array

    # True on ticks where step subtracted 1 from a positive ticks_left.
    active: jax.Array

    # True on ticks where cancel dropped an active countdown.
    discarded: jax.Array

    @classmethod
    def init(cls, initial_value: Any, default_ticks: int | jax.Array = 0) -> TimedMethod:
        """Create an idle TimedMethod initialized with initial_value and default_ticks."""
        return cls(
            value=initial_value,
            pending=initial_value,
            ticks_left=jnp.int32(0),
            default_ticks=jnp.int32(default_ticks),
            active=jnp.bool_(False),
            discarded=jnp.bool_(False),
        )

    def clear_tick_flags(self) -> TimedMethod:
        """Clear per-tick timeline flags at the start of a new sim tick."""
        return self.replace(active=jnp.bool_(False), discarded=jnp.bool_(False))

    def start(self, pending_value: Any, t: int | jax.Array | None = None) -> TimedMethod:
        """Store pending_value and set ticks_left to t (or default_ticks when t is None)."""
        ticks = self.default_ticks if t is None else jnp.int32(t)
        ticks = jnp.maximum(jnp.int32(0), ticks)
        instant = ticks == 0
        next_value = jax.lax.cond(instant, lambda _: pending_value, lambda _: self.value, None)
        return self.replace(
            value=next_value,
            pending=pending_value,
            ticks_left=ticks,
            active=jnp.bool_(False),
            discarded=jnp.bool_(False),
        )

    def step(self, ticks: int | jax.Array = 1) -> tuple[TimedMethod, jax.Array]:
        """Subtract ticks when ticks_left is above 0 and reveal pending at 0."""
        was_active = self.ticks_left > 0
        next_ticks = jnp.maximum(jnp.int32(0), self.ticks_left - jnp.int32(ticks))
        finished_now = was_active & (next_ticks == 0)
        next_value = jax.lax.cond(finished_now, lambda _: self.pending, lambda _: self.value, None)
        updated = self.replace(
            value=next_value,
            ticks_left=next_ticks,
            active=was_active,
        )
        return updated, finished_now

    def cancel(self) -> TimedMethod:
        """Reset ticks_left to 0, drop pending, and mark a discard when active."""
        was_active = self.ticks_left > 0
        return self.replace(
            pending=self.value,
            ticks_left=jnp.int32(0),
            active=jnp.bool_(False),
            discarded=was_active,
        )


class MethodTimerHandle:
    """Bound handle giving self.<method> both normal calls and start/step/ticks_left/cancel."""

    def __init__(self, owner: Any, name: str, fn: Callable[..., Any]) -> None:
        """Bind owner, timer key name, and underlying method function."""
        self._owner = owner
        self._name = name
        self._fn = fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke the underlying agent method directly with owner as self."""
        return self._fn(self._owner, *args, **kwargs)

    @property
    def _timer(self) -> TimedMethod:
        return self._owner.timers[self._name]

    @property
    def ticks_left(self) -> jax.Array:
        """Integer ticks left before pending replaces value (0 means idle)."""
        return self._timer.ticks_left

    @property
    def value(self) -> Any:
        """Last completed value visible to the agent."""
        return self._timer.value

    @property
    def pending(self) -> Any:
        """Hidden value waiting for ticks_left to reach 0."""
        return self._timer.pending

    @property
    def active(self) -> jax.Array:
        """True when step subtracted ticks on the current sim tick."""
        return self._timer.active

    @property
    def discarded(self) -> jax.Array:
        """True when cancel dropped an active countdown on the current sim tick."""
        return self._timer.discarded

    @property
    def default_ticks(self) -> jax.Array:
        """Default tick cost configured for this method."""
        return self._timer.default_ticks

    def start(self, pending_value: Any, t: int | jax.Array | None = None) -> Any:
        """Start this method's timer with pending_value and return the updated agent."""
        updated = self._timer.start(pending_value, t=t)
        return self._owner.replace(timers={**self._owner.timers, self._name: updated})

    def step(self, ticks: int | jax.Array = 1) -> tuple[Any, jax.Array]:
        """Step this method's timer by ticks and return (updated_agent, finished_now)."""
        updated, finished = self._timer.step(ticks)
        return self._owner.replace(timers={**self._owner.timers, self._name: updated}), finished

    def cancel(self) -> Any:
        """Cancel this method's timer, record a discard if active, and return the updated agent."""
        updated = self._timer.cancel()
        return self._owner.replace(timers={**self._owner.timers, self._name: updated})


class timed_method:
    """Descriptor exposing normal method calls alongside start, step, ticks_left, and cancel."""

    def __init__(self, fn: Callable[..., Any], name: str | None = None) -> None:
        """Wrap fn so attribute lookup on an instance returns a MethodTimerHandle."""
        self._fn = fn
        self._name = name or fn.__name__
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        """Return fn on class lookup or a bound MethodTimerHandle on instance lookup."""
        if instance is None:
            return self._fn
        return MethodTimerHandle(instance, self._name, self._fn)


def clear_all_tick_flags(timers: dict[str, TimedMethod]) -> dict[str, TimedMethod]:
    """Reset active and discarded timeline flags across every timer at the start of a tick."""
    return {name: timer.clear_tick_flags() for name, timer in timers.items()}


__all__ = [
    "EnvObservation",
    "EnvTransition",
    "MethodTimerHandle",
    "TimedMethod",
    "clear_all_tick_flags",
    "timed_method",
]
