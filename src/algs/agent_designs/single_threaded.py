from __future__ import annotations

from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax import struct
from interfaces import AgentAsyncInterface


@struct.dataclass
class SingleThreaded(AgentAsyncInterface):
    """Single-threaded blocking schedule: perceives and acts first, then blocks on updates while folding missed steps."""

    _defer_update_until_acted: ClassVar[bool] = True
    update_pending: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    def _inference_blocked(self) -> jax.Array:
        return self._inference_active() | (self.timers["learn"].ticks_left > 0)

    def _on_decision_ready(self) -> SingleThreaded:
        promoted = super()._on_decision_ready()
        learn_timer = promoted.timers["learn"]
        arm_update = promoted.update_pending
        next_ticks = jnp.where(arm_update, learn_timer.default_ticks, learn_timer.ticks_left)
        return promoted._set_timer("learn", learn_timer.replace(ticks_left=next_ticks)).replace(
            update_pending=jnp.where(arm_update, jnp.bool_(False), promoted.update_pending)
        )

    def _step_update_span(self, rem: jax.Array) -> tuple[SingleThreaded, jax.Array]:
        use_upd = jnp.minimum(rem, self.timers["learn"].ticks_left)
        updated, _ = self.timers["learn"].step(use_upd)
        return self._set_timer("learn", updated), rem - use_upd

    def step_non_boundary_span(self, span_ticks: jax.Array, rng: jax.Array) -> SingleThreaded:
        """Step blocking SingleThreaded countdowns across span_ticks with new_observation=False."""
        agent, rem = self._step_update_span(span_ticks)
        k_p, k_s = jax.random.split(rng, 2)

        for name, key, on_done in (
            ("perceive", k_p, lambda c, k: c._launch_after_perceive(k)),
            ("decision_time_plan", k_s, lambda c, k: c._launch_after_perceive(k, skip_search=True)),
            ("act", None, lambda c, _k: (c._on_decision_ready(), None)),
        ):
            if name not in agent.timers:
                continue
            use_n = jnp.minimum(rem, agent.timers[name].ticks_left)

            def _advance(target: SingleThreaded, _n: str = name, _use: jax.Array = use_n, _k: Any = key, _cb: Any = on_done):
                updated, done = target.timers[_n].step(_use)
                nxt = target._set_timer(_n, updated)
                return jax.lax.cond(done, lambda item: _cb(item, _k)[0], lambda item: item, nxt)

            agent = jax.lax.cond(use_n > 0, _advance, lambda item: item, agent)
            rem = rem - use_n

        agent, _ = agent._step_update_span(rem)
        return agent

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[SingleThreaded, jax.Array]:
        """Step blocking updates exclusively when active, else step inference."""
        return jax.lax.cond(
            self.timers["learn"].ticks_left > 0,
            lambda carry: (carry[0]._step_update(), carry[1]),
            lambda carry: carry[0]._step_inference(observation, new_observation, carry[1]),
            (self, rng),
        )


@struct.dataclass
class SingleThreadedStaleObs(SingleThreaded):
    """Single-threaded blocking schedule that perceives the most recent observation once idle after an update."""

    _defer_update_until_acted: ClassVar[bool] = False
    has_unseen_obs: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[SingleThreadedStaleObs, jax.Array]:
        """Block during updates, then use the most recent observation to perceive and act when idle."""
        has_unseen = self.has_unseen_obs | (new_observation & self._inference_blocked())

        def _when_not_updating(carry: tuple[SingleThreadedStaleObs, jax.Array]):
            current, key = carry
            idle = ~current._inference_active()
            trigger = new_observation | (idle & has_unseen)
            updated, key = current._step_inference(observation, trigger, key)
            return updated.replace(has_unseen_obs=jnp.where(idle & trigger, jnp.bool_(False), has_unseen)), key

        return jax.lax.cond(
            self.timers["learn"].ticks_left > 0,
            lambda carry: (carry[0]._step_update().replace(has_unseen_obs=has_unseen), carry[1]),
            _when_not_updating,
            (self, rng),
        )


@struct.dataclass
class SingleThreadedNonBlocking(AgentAsyncInterface):
    """Single-threaded non-blocking schedule: pauses updates whenever inference steps."""

    def _inference_cost(self) -> jax.Array:
        total = jnp.int32(0)
        for name in ("perceive", "decision_time_plan", "act"):
            if name in self.timers:
                total = total + self.timers[name].default_ticks
        return total

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[SingleThreadedNonBlocking, jax.Array]:
        """Prioritize inference on fresh observations, pausing the update countdown until inference finishes."""
        inference_cost = self._inference_cost()
        inference_uses_tick = self._inference_blocked() | (new_observation & (inference_cost > 0))

        def _when_inference_free(carry: tuple[SingleThreadedNonBlocking, jax.Array]):
            current, key = carry
            current, key = jax.lax.cond(
                new_observation & (inference_cost == 0),
                lambda inner: inner[0]._step_inference(observation, new_observation, inner[1]),
                lambda inner: inner,
                (current, key),
            )
            return current._step_update(), key

        return jax.lax.cond(
            inference_uses_tick,
            lambda carry: carry[0]._step_inference(observation, new_observation, carry[1]),
            _when_inference_free,
            (self, rng),
        )


@struct.dataclass
class SingleThreadedRescheduled(SingleThreadedNonBlocking):
    """Single-threaded non-blocking schedule: cancels partial updates and reschedules after inference."""

    discard_count: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))
    reschedule_pending: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    deferred_update: Any = struct.field(kw_only=True, default=None)
    max_discards: int = struct.field(pytree_node=False, kw_only=True, default=1)

    @classmethod
    def init(cls, *args: Any, **kwargs: Any) -> tuple[Any, jax.Array]:
        """Initialize deferred_update from the algorithm's initial learn countdown payload."""
        base_agent, rng = super().init(*args, **kwargs)
        return base_agent.replace(deferred_update=base_agent.timers["learn"].value), rng

    def _prioritizing_rescheduled(self) -> jax.Array:
        upd = self.timers["learn"]
        return ((upd.ticks_left > 0) | self.reschedule_pending) & (self.discard_count >= jnp.int32(self.max_discards)) & (~self._inference_active())

    def _inference_blocked(self) -> jax.Array:
        return super()._inference_blocked() | self._prioritizing_rescheduled()

    def _start_deferred(self) -> SingleThreadedRescheduled:
        return jax.lax.cond(
            self.reschedule_pending,
            lambda t: t._set_timer("learn", t.timers["learn"].start(t.deferred_update)).replace(reschedule_pending=jnp.bool_(False)),
            lambda t: t,
            self,
        )

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[SingleThreadedRescheduled, jax.Array]:
        """Cancel partial updates on new_observation up to max_discards, then reschedule to completion."""

        def _finish_rescheduled(carry: tuple[SingleThreadedRescheduled, jax.Array]):
            current, key = carry
            current = current._start_deferred()._step_update()
            finished = current.timers["learn"].ticks_left == 0
            return current.replace(discard_count=jnp.where(finished, jnp.int32(0), current.discard_count)), key

        def _cancel_or_non_blocking(carry: tuple[SingleThreadedRescheduled, jax.Array]):
            current, key = carry
            upd = current.timers["learn"]
            in_progress = (upd.ticks_left > 0) & (upd.ticks_left < upd.default_ticks)
            current = jax.lax.cond(
                new_observation & in_progress,
                lambda t: t._set_timer("learn", t.timers["learn"].cancel()).replace(
                    discard_count=t.discard_count + jnp.int32(1),
                    reschedule_pending=jnp.bool_(True),
                    deferred_update=t.timers["learn"].pending,
                ),
                lambda t: t,
                current,
            )
            inference_uses_tick = current._inference_active() | (new_observation & (current._inference_cost() > 0))
            return jax.lax.cond(
                inference_uses_tick,
                lambda inner: inner[0]._step_inference(observation, new_observation, inner[1]),
                lambda inner: (inner[0]._start_deferred()._step_update(), inner[1]),
                (current, key),
            )

        return jax.lax.cond(self._prioritizing_rescheduled(), _finish_rescheduled, _cancel_or_non_blocking, (self, rng))


@struct.dataclass
class SingleThreadedNonBlockingDrop(SingleThreadedNonBlocking):
    """Single-threaded non-blocking schedule: starts update like blocking and cancels it on the next new_observation."""

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[SingleThreadedNonBlockingDrop, jax.Array]:
        """Start update immediately on rollout completion, then cancel it if a new observation arrives."""
        upd = self.timers["learn"]
        interrupted = new_observation & (upd.ticks_left > 0) & (upd.ticks_left < upd.default_ticks)
        agent = jax.lax.cond(interrupted, lambda t: t._set_timer("learn", t.timers["learn"].cancel()), lambda t: t, self)
        return jax.lax.cond(
            agent.timers["learn"].ticks_left > 0,
            lambda carry: (carry[0]._step_update(), carry[1]),
            lambda carry: carry[0]._step_inference(observation, new_observation, carry[1]),
            (agent, rng),
        )


__all__ = [
    "SingleThreaded",
    "SingleThreadedNonBlocking",
    "SingleThreadedNonBlockingDrop",
    "SingleThreadedRescheduled",
    "SingleThreadedStaleObs",
]
