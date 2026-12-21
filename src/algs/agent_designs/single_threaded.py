"""Single-threaded execution schedules (blocking, stale-obs, non-blocking, drop, and rescheduled)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from interfaces import AgentAsyncInterface
from sim.sim import EnvObservation, clear_all_tick_flags


@struct.dataclass
class SingleThreaded(AgentAsyncInterface):
    """Single-threaded blocking schedule: perceives and acts first, then blocks on updates while folding missed steps."""

    # True when a newly committed update waits for the current perceive/act cycle to finish before blocking.
    update_pending: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress() | (self._update_timer.ticks_left > 0)

    def _promote_decision(self) -> SingleThreaded:
        promoted = super()._promote_decision()

        def _arm_update(target: SingleThreaded) -> SingleThreaded:
            armed = target._update_timer.replace(ticks_left=target._update_timer.default_ticks)
            return target.replace(
                timers={**target.timers, target._update_timer_name: armed},
                update_pending=jnp.bool_(False),
            )

        return jax.lax.cond(promoted.update_pending, _arm_update, lambda unchanged: unchanged, promoted)

    def _defer_just_started_update(self, was_updating: jax.Array) -> SingleThreaded:
        """Pause a newly started blocking update until perceive and act finish sending the next action."""
        started_update = (~was_updating) & (self._update_timer.ticks_left > 0)

        def _pause(target: SingleThreaded) -> SingleThreaded:
            paused = target._update_timer.replace(ticks_left=jnp.int32(0))
            return target.replace(
                timers={**target.timers, target._update_timer_name: paused},
                update_pending=jnp.bool_(True),
            )

        return jax.lax.cond(started_update, _pause, lambda unchanged: unchanged, self)

    def schedule(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SingleThreaded, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Advance one tick: step blocking updates exclusively, or step inference before arming any pending update."""
        was_updating = self._update_timer.ticks_left > 0
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)
        agent = agent._defer_just_started_update(was_updating)

        def _when_blocking(carry: tuple[SingleThreaded, jax.Array]):
            current, key = carry
            return current._step_background_plan(), key

        def _when_not_updating(carry: tuple[SingleThreaded, jax.Array]):
            current, key = carry
            return current._step_inference(observation, key)

        # If the update timer is counting down, step only the update timer and block inference.
        agent, rng = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            _when_blocking,
            _when_not_updating,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedStaleObs(SingleThreaded):
    """Single-threaded blocking schedule that perceives the most recent observation once idle after an update."""

    # True when an observation arrived while blocked and has not yet been perceived.
    has_unseen_obs: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    def schedule(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[
        SingleThreadedStaleObs, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array
    ]:
        """Block during updates, then use the most recent observation to perceive and act when idle."""
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        missed_obs = jnp.bool_(observation.obs_ready) & agent._inference_blocked()
        has_unseen = agent.has_unseen_obs | missed_obs

        def _when_blocking(carry: tuple[SingleThreadedStaleObs, jax.Array]):
            current, key = carry
            return current._step_background_plan().replace(has_unseen_obs=has_unseen), key

        def _when_not_updating(carry: tuple[SingleThreadedStaleObs, jax.Array]):
            current, key = carry
            idle = ~current._inference_in_progress()
            trigger_obs_ready = jnp.bool_(observation.obs_ready) | (idle & has_unseen)
            effective_obs = observation._replace(obs_ready=trigger_obs_ready)
            next_unseen = jnp.where(idle & trigger_obs_ready, jnp.bool_(False), has_unseen)
            updated, key = current._step_inference(effective_obs, key)
            return updated.replace(has_unseen_obs=next_unseen), key

        agent, rng = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            _when_blocking,
            _when_not_updating,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedNonBlocking(AgentAsyncInterface):
    """Single-threaded non-blocking schedule: pauses updates whenever inference steps."""

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress()

    def schedule(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[
        SingleThreadedNonBlocking,
        jax.Array,
        jax.Array,
        dict[str, Any],
        dict[str, tuple[jax.Array, jax.Array]],
        jax.Array,
    ]:
        """Prioritize inference on fresh observations, pausing the update timer until inference finishes."""
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        inference_cost = agent._inference_ticks_total()
        inference_uses_tick = agent._inference_blocked() | (jnp.bool_(observation.obs_ready) & (inference_cost > 0))

        def _when_inference_free(carry: tuple[SingleThreadedNonBlocking, jax.Array]):
            current, key = carry
            # When inference costs 0 ticks, pick the new action without stealing an update tick.
            current, key = jax.lax.cond(
                jnp.bool_(observation.obs_ready) & (inference_cost == 0),
                lambda inner: inner[0]._step_inference(observation, inner[1]),
                lambda inner: inner,
                (current, key),
            )
            current = jax.lax.cond(
                current._update_timer.ticks_left > 0,
                lambda target: target._step_background_plan(),
                lambda target: target,
                current,
            )
            return current, key

        agent, rng = jax.lax.cond(
            inference_uses_tick,
            lambda carry: carry[0]._step_inference(observation, carry[1]),
            _when_inference_free,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedRescheduled(SingleThreadedNonBlocking):
    """Single-threaded non-blocking schedule: cancels partial updates and reschedules after inference."""

    # Number of times the current update has been cancelled before completing.
    discard_count: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))

    # True while a cancelled update waits for perceive and act to finish before rescheduling.
    reschedule_pending: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))

    # Saved update value so the rescheduled update installs the same computed result.
    deferred_update: Any = struct.field(kw_only=True, default=None)

    # Maximum cancels per update before completing the rescheduled update without further preemption.
    max_discards: int = struct.field(pytree_node=False, kw_only=True, default=1)

    def _prioritizing_rescheduled_update(self) -> jax.Array:
        inference_running = self._inference_in_progress()
        has_update = (self._update_timer.ticks_left > 0) | self.reschedule_pending
        return has_update & (self.discard_count >= jnp.int32(self.max_discards)) & (~inference_running)

    def _inference_blocked(self) -> jax.Array:
        return super()._inference_blocked() | self._prioritizing_rescheduled_update()

    def schedule(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[
        SingleThreadedRescheduled,
        jax.Array,
        jax.Array,
        dict[str, Any],
        dict[str, tuple[jax.Array, jax.Array]],
        jax.Array,
    ]:
        """Cancel partial updates on obs_ready up to max_discards, then reschedule to completion."""
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        def _finish_rescheduled(carry: tuple[SingleThreadedRescheduled, jax.Array]):
            current, key = carry
            current = jax.lax.cond(
                current.reschedule_pending,
                lambda target: target._start_update_timer(target.deferred_update).replace(
                    reschedule_pending=jnp.bool_(False)
                ),
                lambda target: target,
                current,
            )
            current = current._step_background_plan()
            finished = current._update_timer.ticks_left == 0
            current = current.replace(discard_count=jnp.where(finished, jnp.int32(0), current.discard_count))
            return current, key

        def _cancel_or_non_blocking(carry: tuple[SingleThreadedRescheduled, jax.Array]):
            current, key = carry
            in_progress = (current._update_timer.ticks_left > 0) & (
                current._update_timer.ticks_left < current._update_timer.default_ticks
            )
            will_cancel = jnp.bool_(observation.obs_ready) & in_progress

            def _do_cancel(target: SingleThreadedRescheduled) -> SingleThreadedRescheduled:
                saved_update = target._update_timer.pending
                return target._cancel_update_timer().replace(
                    discard_count=target.discard_count + jnp.int32(1),
                    reschedule_pending=jnp.bool_(True),
                    deferred_update=saved_update,
                )

            current = jax.lax.cond(will_cancel, _do_cancel, lambda unchanged: unchanged, current)

            inference_cost = current._inference_ticks_total()
            inference_uses_tick = current._inference_in_progress() | (
                jnp.bool_(observation.obs_ready) & (inference_cost > 0)
            )

            def _when_free(inner: tuple[SingleThreadedRescheduled, jax.Array]):
                target, inner_key = inner
                target = jax.lax.cond(
                    target.reschedule_pending,
                    lambda item: item._start_update_timer(item.deferred_update).replace(
                        reschedule_pending=jnp.bool_(False)
                    ),
                    lambda item: item,
                    target,
                )
                target = jax.lax.cond(
                    target._update_timer.ticks_left > 0,
                    lambda item: item._step_background_plan(),
                    lambda item: item,
                    target,
                )
                return target, inner_key

            return jax.lax.cond(
                inference_uses_tick,
                lambda inner: inner[0]._step_inference(observation, inner[1]),
                _when_free,
                (current, key),
            )

        agent, rng = jax.lax.cond(
            agent._prioritizing_rescheduled_update(),
            _finish_rescheduled,
            _cancel_or_non_blocking,
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@struct.dataclass
class SingleThreadedNonBlockingDrop(SingleThreadedNonBlocking):
    """Single-threaded non-blocking schedule: starts update like blocking and cancels it on the next obs_ready."""

    def schedule(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[
        SingleThreadedNonBlockingDrop,
        jax.Array,
        jax.Array,
        dict[str, Any],
        dict[str, tuple[jax.Array, jax.Array]],
        jax.Array,
    ]:
        """Start update immediately on rollout completion, then cancel it if a new observation arrives."""
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent, learn_metrics, plan_metrics, rng = agent._fold_and_commit(observation, rng)

        just_started_update = (agent._update_timer.ticks_left == agent._update_timer.default_ticks) & (
            agent._update_timer.default_ticks > 0
        )
        in_progress_update = (agent._update_timer.ticks_left > 0) & (~just_started_update)
        interrupted_by_obs = jnp.bool_(observation.obs_ready) & in_progress_update

        agent = jax.lax.cond(
            interrupted_by_obs,
            lambda target: target._cancel_update_timer(),
            lambda unchanged: unchanged,
            agent,
        )

        agent, rng = jax.lax.cond(
            agent._update_timer.ticks_left > 0,
            lambda carry: (carry[0]._step_background_plan(), carry[1]),
            lambda carry: carry[0]._step_inference(observation, carry[1]),
            (agent, rng),
        )
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


__all__ = [
    "SingleThreaded",
    "SingleThreadedNonBlocking",
    "SingleThreadedNonBlockingDrop",
    "SingleThreadedRescheduled",
    "SingleThreadedStaleObs",
]
