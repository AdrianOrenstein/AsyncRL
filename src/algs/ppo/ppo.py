"""Asynchronous PPO algorithm hooks composed with generic scenarios from sim.scenarios."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
from algs.ppo.sync_ppo import (
    METRIC_NAMES,
    AgentState,
    agent_step,
    append_transition,
    calculate_gae,
    init_agent_state,
    update_from_buffer,
    update_step,
)
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import struct
from sim.scenarios import (
    MultiThreadedAgent,
    SingleThreadedAgent,
    SingleThreadedNonBlockingAgent,
    SingleThreadedNonBlockingDropAgent,
    SingleThreadedRescheduledAgent,
    SingleThreadedStaleObsAgent,
)
from sim.sim import (
    AgentAsyncInterface,
    EnvObservation,
    EnvTransition,
    SimAgent,
    TimedMethod,
    accumulate_discounted_reward,
    replace_missed_interaction,
    timed_method,
)


@struct.dataclass
class PPOBase(SimAgent):
    """PPO algorithm hooks on SimAgent, independent of any execution scenario."""

    metric_names: ClassVar[tuple[str, ...]] = METRIC_NAMES

    # Underlying PPO parameters, optimizer state, and rollout buffer.
    ppo: AgentState = struct.field(kw_only=True)

    # Advantage estimator and optional per-transition duration flag for Semi-MDP PPO.
    advantage_fn: Callable[..., tuple[jax.Array, jax.Array]] = struct.field(
        pytree_node=False, kw_only=True, default=calculate_gae
    )
    include_duration: bool = struct.field(pytree_node=False, kw_only=True, default=False)
    defer_update: bool = struct.field(pytree_node=False, kw_only=True, default=False)

    @property
    def previous_value_and_log_prob(self) -> tuple[jax.Array, jax.Array]:
        """Value estimate and log-probability stored alongside previous_action."""
        return self.previous_decision[1]

    @classmethod
    def _extra_dummy_items(cls) -> tuple[jax.Array, ...]:
        return ()

    @classmethod
    def _encoded_observation_shape(cls, agent_config: Any, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del agent_config
        return obs_shape

    @classmethod
    def create(
        cls,
        agent_config: Any,
        action_dim: int,
        continuous: bool,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[PPOBase, jax.Array]:
        """Initialize PPOBase (or any scenario subclass) and its perceive, act, and background_plan timers.

        Args:
            agent_config: PPO hyperparameter configuration.
            action_dim: Action space dimension.
            continuous: True for continuous action spaces, False for discrete.
            obs_shape: Raw environment observation shape.
            rng: JAX PRNG key.
            **kwargs: Optional keyword overrides (workload_ticks, agent_discount_factor, on_missed_interaction).

        Returns:
            Tuple of initialized PPO agent instance and updated PRNG key.
        """
        encoded_shape = cls._encoded_observation_shape(agent_config, obs_shape)
        ppo_state, rng = init_agent_state(
            agent_config, action_dim, continuous, encoded_shape, rng, extra_dummy_items=cls._extra_dummy_items()
        )

        zero_agent_state = jnp.zeros(encoded_shape, dtype=jnp.float32)
        zero_action = jnp.zeros((action_dim,), dtype=jnp.float32) if continuous else jnp.zeros((), dtype=jnp.int32)
        zero_value_and_log_prob = (jnp.float32(0.0), jnp.float32(0.0))
        zero_decision = (zero_action, zero_value_and_log_prob)
        initial_weights = (ppo_state.actor_train_state, ppo_state.critic_train_state)

        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.create(zero_agent_state, raw_workload.get("perceive", 0)),
            "act": TimedMethod.create(zero_decision, raw_workload.get("act", 0)),
            "background_plan": TimedMethod.create(initial_weights, raw_workload.get("background_plan", 0)),
        }

        agent = cls(
            ppo=ppo_state,
            timers=timers,
            previous_agent_state=zero_agent_state,
            previous_decision=zero_decision,
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
            **kwargs,
        )
        return agent, rng

    def _action_from_decision(self, decision: Any) -> jax.Array:
        return decision[0]

    def _empty_learn_metrics(self) -> jax.Array:
        return jnp.full((len(METRIC_NAMES),), jnp.nan)

    def _empty_plan_metrics(self) -> jax.Array:
        return jnp.full((len(METRIC_NAMES),), jnp.nan)

    def _encode_observation(self, environment_observation: jax.Array) -> jax.Array:
        return jnp.asarray(environment_observation, dtype=jnp.float32)

    def _encode_next_observation(self, environment_observation: jax.Array) -> jax.Array:
        return self._encode_observation(environment_observation)

    @timed_method
    def perceive(self, observation: EnvObservation) -> tuple[PPOBase, jax.Array]:
        """Construct agent_state from the environment observation."""
        return self, self._encode_observation(observation.observation)

    @timed_method
    def act(
        self,
        agent_state: jax.Array,
        rng: jax.Array,
    ) -> tuple[PPOBase, tuple[jax.Array, tuple[jax.Array, jax.Array]], jax.Array]:
        """Sample an action and (value, log_prob) from the PPO policy."""
        next_ppo, action, rng, value_and_log_prob = agent_step(self.ppo, agent_state, jnp.int32(0), rng)
        return self.replace(ppo=next_ppo), (action, value_and_log_prob), rng

    def _install_background_plan(self) -> PPOBase:
        # Preserve live buffer_state while swapping in the newly trained actor and critic parameters.
        actor_train_state, critic_train_state = self.background_plan.value
        promoted_ppo = self.ppo.replace(
            actor_train_state=actor_train_state,
            critic_train_state=critic_train_state,
        )
        return self.replace(ppo=promoted_ppo)

    def _commit_transition(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[PPOBase, jax.Array, jax.Array, jax.Array]:
        """Append one completed transition to the PPO buffer and start background_plan when full."""
        nan_metrics = self._empty_plan_metrics()
        encoded_next = self._encode_next_observation(observation.observation)
        base_transition = (
            self.previous_agent_state,
            self.previous_action,
            encoded_next,
            self.pending_reward,
            self.pending_terminated,
            self.pending_truncated,
            self.previous_value_and_log_prob,
        )
        transition = (*base_transition, self.pending_duration) if self.include_duration else base_transition
        if self.defer_update:
            buffer_state, rollout_full = append_transition(self.ppo, transition)
            current_weights = (self.ppo.actor_train_state, self.ppo.critic_train_state)
            next_ppo = self.ppo.replace(buffer_state=buffer_state)

            def _start_timer_only(target: PPOBase) -> PPOBase:
                started = target.replace(ppo=next_ppo).background_plan.start(current_weights)
                return started.replace(has_previous=jnp.bool_(False))

            def _append_only(target: PPOBase) -> PPOBase:
                return target.replace(ppo=next_ppo)

            agent = jax.lax.cond(rollout_full, _start_timer_only, _append_only, self)
            return agent, nan_metrics, nan_metrics, rng

        updated_ppo, metrics, rng = update_step(
            self.ppo, transition, jnp.int32(0), rng, gae_fn=self.advantage_fn
        )
        rollout_full = updated_ppo.buffer_state[0] == 0
        updated_weights = (updated_ppo.actor_train_state, updated_ppo.critic_train_state)

        def _on_rollout_full(target: PPOBase) -> PPOBase:
            started = target.background_plan.start(updated_weights)
            # Keep live weights until background_plan finishes when default_ticks > 0.
            delay_weights = started.background_plan.ticks_left > 0
            live_ppo = jax.lax.cond(
                delay_weights,
                lambda _: target.ppo.replace(buffer_state=updated_ppo.buffer_state),
                lambda _: updated_ppo,
                None,
            )
            return started.replace(ppo=live_ppo, has_previous=jnp.bool_(False))

        def _on_append_only(target: PPOBase) -> PPOBase:
            # Preserve any in-flight background_plan weights when appending transitions mid-update.
            return target.replace(ppo=target.ppo.replace(buffer_state=updated_ppo.buffer_state))

        agent = jax.lax.cond(rollout_full, _on_rollout_full, _on_append_only, self)
        plan_metrics = jnp.where(rollout_full, metrics, nan_metrics)
        return agent, nan_metrics, plan_metrics, rng

    def run_deferred_update(self, rng: jax.Array) -> tuple[PPOBase, jax.Array, jax.Array]:
        """Run PPO epochs on the completed rollout buffer and populate background_plan.pending."""
        actor_ts, critic_ts, metrics, rng = update_from_buffer(
            self.ppo, self.ppo.buffer_state, rng, gae_fn=self.advantage_fn
        )
        updated_weights = (actor_ts, critic_ts)
        updated_timer = self.timers["background_plan"].replace(pending=updated_weights)
        agent = self.replace(timers={**self.timers, "background_plan": updated_timer})
        delay_weights = (updated_timer.ticks_left > 0) | getattr(self, "update_pending", jnp.bool_(False))
        installed_ppo = self.ppo.replace(actor_train_state=actor_ts, critic_train_state=critic_ts)
        agent = jax.lax.cond(
            delay_weights,
            lambda item: item,
            lambda item: item.replace(ppo=installed_ppo),
            agent,
        )
        return agent, metrics, rng

    def estimate_ticks(
        self,
        sample_observation: EnvObservation,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> PPOBase:
        """Price perceive, act, and background_plan via XLA and store them as timer defaults.

        Args:
            sample_observation: Example EnvObservation matching training shapes and dtypes.
            rng: JAX PRNG key.
            metric: XLA cost metric used to price stages ("kernels", "bytes", or "flops").

        Returns:
            Updated PPO agent with estimated timer default_ticks and empty stage_ticks.
        """
        _, sample_agent_state = self.perceive(sample_observation)
        base_transition = (
            sample_agent_state,
            self.previous_action,
            sample_agent_state,
            jnp.float32(0.0),
            jnp.bool_(False),
            jnp.bool_(False),
            self.previous_value_and_log_prob,
        )
        sample_transition = (*base_transition, jnp.int32(1)) if self.include_duration else base_transition
        advantage_fn = self.advantage_fn

        def _update_call(ppo_state: AgentState, transition: Any, key: jax.Array) -> Any:
            return update_step(ppo_state, transition, jnp.int32(0), key, gae_fn=advantage_fn)

        named_calls = {
            "perceive": (type(self)._encode_observation, (self, sample_observation.observation)),
            "act": (agent_step, (self.ppo, sample_agent_state, jnp.int32(0), rng)),
            "background_plan": (_update_call, (self.ppo, sample_transition, rng)),
        }
        relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
        updated_timers = {
            name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
            for name, timer in self.timers.items()
        }
        return self.replace(timers=updated_timers, stage_ticks={})


@struct.dataclass
class AsyncPPO(SingleThreadedAgent, PPOBase):
    """Single-threaded blocking PPO combining SingleThreadedAgent with PPOBase."""


@struct.dataclass
class SingleThreadedStaleObsPPO(SingleThreadedStaleObsAgent, PPOBase):
    """Single-threaded blocking PPO that uses the most recent observation once idle after an update."""


@struct.dataclass
class SingleThreadedNonBlockingDropPPO(SingleThreadedNonBlockingDropAgent, PPOBase):
    """Single-threaded non-blocking PPO that starts updates like blocking and cancels on new observations."""


@struct.dataclass
class SingleThreadedNonBlockingPPO(SingleThreadedNonBlockingAgent, PPOBase):
    """Single-threaded non-blocking PPO (pauses background_plan while inference steps)."""


@struct.dataclass
class SingleThreadedRescheduledPPO(SingleThreadedRescheduledAgent, PPOBase):
    """Single-threaded non-blocking PPO (cancels partial background_plan and reschedules after inference)."""

    @classmethod
    def create(
        cls,
        agent_config: Any,
        action_dim: int,
        continuous: bool,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SingleThreadedRescheduledPPO, jax.Array]:
        """Initialize SingleThreadedRescheduledPPO with initial weights in deferred_update."""
        base_agent, rng = super().create(agent_config, action_dim, continuous, obs_shape, rng, **kwargs)
        initial_weights = (base_agent.ppo.actor_train_state, base_agent.ppo.critic_train_state)
        return base_agent.replace(
            discard_count=jnp.int32(0),
            reschedule_pending=jnp.bool_(False),
            deferred_update=initial_weights,
        ), rng


@struct.dataclass
class MultiThreadedPPO(MultiThreadedAgent, PPOBase):
    """Multi-threaded PPO combining MultiThreadedAgent with PPOBase."""


__all__ = [
    "AgentAsyncInterface",
    "AsyncPPO",
    "EnvObservation",
    "EnvTransition",
    "MultiThreadedPPO",
    "PPOBase",
    "SingleThreadedNonBlockingDropPPO",
    "SingleThreadedNonBlockingPPO",
    "SingleThreadedRescheduledPPO",
    "SingleThreadedStaleObsPPO",
    "accumulate_discounted_reward",
    "replace_missed_interaction",
]
