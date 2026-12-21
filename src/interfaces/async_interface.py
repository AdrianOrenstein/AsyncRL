"""Asynchronous agent interface separating execution from scheduling."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
from flax import struct
from sim.sim import EnvObservation, EnvTransition, TimedMethod, timed_method

from interfaces.sync_interface import Agent


@struct.dataclass
class AgentAsyncInterface(Agent):
    """Agent subclass adding scheduling, timed-method hooks, and XLA or wall-clock tick accounting."""

    # Name of the timer carrying learning updates ("background_plan" for batched, "learn" for streaming).
    _update_timer_name: ClassVar[str] = "background_plan"

    # Sequential tick pricing and optional real wall-clock timer (for example, timeit.default_timer).
    stage_ticks: dict[str, int] = struct.field(pytree_node=False, kw_only=True, default_factory=dict)
    timer: Callable[[], float] | None = struct.field(pytree_node=False, kw_only=True, default=None)

    # Per-method timers supporting start, step, ticks_left, cancel, and timeline flags.
    timers: dict[str, TimedMethod] = struct.field(kw_only=True, default_factory=dict)

    # Last completed agent_state and decision stored for committing transitions on the next ready observation.
    previous_agent_state: Any = struct.field(kw_only=True, default=None)
    previous_decision: Any = struct.field(kw_only=True, default=None)
    has_previous: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    busy_action: Any = struct.field(kw_only=True, default=None)

    # Missed-interaction reward, termination flags, and elapsed environment steps.
    pending_reward: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.float32(0.0))
    pending_terminated: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    pending_truncated: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    pending_duration: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))

    # Agent-side configuration hooks for missed-interaction reward accumulation.
    agent_discount_factor: float = struct.field(pytree_node=False, kw_only=True, default=1.0)
    on_missed_interaction: Callable[..., EnvTransition] | None = struct.field(
        pytree_node=False, kw_only=True, default=None
    )

    @property
    def ran_perceive(self) -> jax.Array:
        """True on ticks where perceive stepped."""
        return self.timers["perceive"].active

    @property
    def ran_act(self) -> jax.Array:
        """True on ticks where act stepped."""
        return self.timers["act"].active

    @property
    def ran_search(self) -> jax.Array:
        """True on ticks where decision_time_plan stepped (False when absent)."""
        if "decision_time_plan" not in self.timers:
            return jnp.bool_(False)
        return self.timers["decision_time_plan"].active

    @property
    def ran_update(self) -> jax.Array:
        """True on ticks where the active update timer (background_plan or learn) stepped."""
        return self.timers[self._update_timer_name].active

    @property
    def discarded_update(self) -> jax.Array:
        """True on ticks where the active update timer was cancelled."""
        return self.timers[self._update_timer_name].discarded

    @property
    def _update_timer(self) -> TimedMethod:
        return self.timers[self._update_timer_name]

    def _start_update_timer(self, pending_value: Any, t: int | jax.Array | None = None) -> AgentAsyncInterface:
        updated = self._update_timer.start(pending_value, t=t)
        return self.replace(timers={**self.timers, self._update_timer_name: updated})

    def _cancel_update_timer(self) -> AgentAsyncInterface:
        updated = self._update_timer.cancel()
        return self.replace(timers={**self.timers, self._update_timer_name: updated})

    @property
    def workload_ticks(self) -> dict[str, jax.Array]:
        """Default tick durations configured on each timer."""
        return {name: timer.default_ticks for name, timer in self.timers.items()}

    @property
    def previous_action(self) -> jax.Array:
        """Return busy_action before any decision finishes, else the latest decision action."""
        decision_action = self._action_from_decision(self.previous_decision)
        if self.busy_action is None:
            return decision_action
        return jnp.where(self.has_previous, decision_action, jnp.asarray(self.busy_action, dtype=decision_action.dtype))

    @timed_method
    def perceive(self, observation: Any) -> tuple[AgentAsyncInterface, Any]:
        """Construct agent_state from the environment observation."""
        return self, observation.observation if isinstance(observation, EnvObservation) else observation

    @timed_method
    def decision_time_plan(self, agent_state: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Perform decision-time search or planning using agent_state."""
        return self, agent_state, rng

    @timed_method
    def act(self, agent_state: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Select a decision from agent_state and return (agent, decision, rng)."""
        del agent_state
        return self, self.previous_decision, rng

    @timed_method
    def learn(self, agent_state: Any, observation: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Perform streaming experiential learning from real experience."""
        del agent_state, observation
        return self, self._empty_learn_metrics(), rng

    @timed_method
    def background_plan(self, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Perform batched background planning or updates."""
        return self, self._empty_plan_metrics(), rng

    def stage_active(self, label: str) -> Any:
        """Return whether a stage executes on this step."""
        del label
        return True

    def _timed(
        self,
        timeline: dict[str, tuple[Any, Any]],
        cursor: Any,
        origin: Any,
        label: str,
        stage_fn: Callable[..., Any],
        *args: Any,
    ) -> tuple[Any, Any]:
        """Execute one Common Model stage and record its (start, end) interval in timeline."""
        if self.timer is not None:
            start_time = self.timer() - origin
            result = stage_fn(*args)
            end_time = self.timer() - origin
            timeline[label] = (start_time, end_time)
            return result, end_time

        result = stage_fn(*args)
        stage_duration = jnp.where(self.stage_active(label), jnp.int32(self.stage_ticks.get(label, 0)), jnp.int32(0))
        timeline[label] = (cursor, cursor + stage_duration)
        return result, cursor + stage_duration

    def estimate_ticks(
        self,
        sample_observation: Any,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> AgentAsyncInterface:
        """Compile each Common Model method individually outside jit and cache relative integer ticks."""
        agent, sample_agent_state = self.perceive(sample_observation)
        agent_class = type(self)
        named_calls = {
            "perceive": (agent_class.perceive, (self, sample_observation)),
            "learn": (agent_class.learn, (agent, sample_agent_state, sample_observation, rng)),
            "background_plan": (agent_class.background_plan, (agent, rng)),
            "decision_time_plan": (agent_class.decision_time_plan, (agent, sample_agent_state, rng)),
            "act": (agent_class.act, (agent, sample_agent_state, rng)),
        }
        from async_rl.helpers.cost_helpers import estimate_annotation_ticks

        relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
        return self.replace(stage_ticks=relative_ticks)

    def _action_from_decision(self, decision: Any) -> Any:
        return decision

    def _empty_learn_metrics(self) -> Any:
        return {}

    def _empty_plan_metrics(self) -> Any:
        return {}

    def _inference_ticks_total(self) -> jax.Array:
        total = self.perceive.default_ticks + self.act.default_ticks
        if "decision_time_plan" in self.timers:
            total = total + self.decision_time_plan.default_ticks
        return total

    def _inference_in_progress(self) -> jax.Array:
        in_progress = (self.perceive.ticks_left > 0) | (self.act.ticks_left > 0)
        if "decision_time_plan" in self.timers:
            in_progress = in_progress | (self.decision_time_plan.ticks_left > 0)
        return in_progress

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress()

    def _install_background_plan(self) -> AgentAsyncInterface:
        return self

    def _commit_transition(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
        """Algorithm hook called when obs_ready completes a pending transition."""
        del observation
        return self, self._empty_learn_metrics(), self._empty_plan_metrics(), rng

    def _promote_decision(self) -> AgentAsyncInterface:
        return self.replace(
            previous_agent_state=self.perceive.value,
            previous_decision=self.act.value,
            has_previous=jnp.bool_(True),
        )

    def _fold_and_commit(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
        """Fold missed rewards on obs_ready and call _commit_transition when inference is free."""
        obs_ready = jnp.bool_(observation.obs_ready)
        reward = jnp.float32(observation.reward)
        terminated = jnp.bool_(observation.terminated)
        truncated = jnp.bool_(observation.truncated)
        empty_learn = self._empty_learn_metrics()
        empty_plan = self._empty_plan_metrics()

        def _fold(agent: AgentAsyncInterface) -> AgentAsyncInterface:
            already_done = agent.pending_terminated | agent.pending_truncated
            if agent.on_missed_interaction is None:
                discount = jnp.float32(agent.agent_discount_factor) ** agent.pending_duration.astype(jnp.float32)
                accumulated_reward = agent.pending_reward + discount * reward
            else:
                _, encoded_obs = agent.perceive(observation)
                previous_transition: EnvTransition = (encoded_obs, agent.pending_reward, already_done, {})
                next_transition: EnvTransition = (encoded_obs, reward, terminated | truncated, {})
                _, accumulated_reward, _, _ = agent.on_missed_interaction(
                    previous_transition,
                    next_transition,
                    agent.pending_duration,
                    jnp.float32(agent.agent_discount_factor),
                )
            next_reward = jnp.where(
                agent.pending_duration == 0, reward, jnp.where(already_done, agent.pending_reward, accumulated_reward)
            )
            next_duration = jnp.where(already_done, agent.pending_duration, agent.pending_duration + jnp.int32(1))
            # Freeze terminal flags once an episode ends so auto-reset steps do not corrupt a pending transition.
            next_terminated = jnp.where(already_done, agent.pending_terminated, agent.pending_terminated | terminated)
            next_truncated = jnp.where(already_done, agent.pending_truncated, agent.pending_truncated | truncated)
            return agent.replace(
                pending_reward=next_reward,
                pending_terminated=next_terminated,
                pending_truncated=next_truncated,
                pending_duration=next_duration,
            )

        def _do_commit(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
            agent, key = carry
            agent, learn_metrics, plan_metrics, key = agent._commit_transition(observation, key)
            agent = agent.replace(
                pending_reward=jnp.float32(0.0),
                pending_terminated=jnp.bool_(False),
                pending_truncated=jnp.bool_(False),
                pending_duration=jnp.int32(0),
            )
            return agent, learn_metrics, plan_metrics, key

        def _on_obs_ready(
            carry: tuple[AgentAsyncInterface, jax.Array],
        ) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
            agent, key = carry
            should_fold = agent.has_previous | agent._inference_in_progress()
            agent = jax.lax.cond(should_fold, _fold, lambda unchanged: unchanged, agent)
            should_commit = agent.has_previous & (~agent._inference_blocked())
            return jax.lax.cond(
                should_commit,
                _do_commit,
                lambda unchanged: (unchanged[0], empty_learn, empty_plan, unchanged[1]),
                (agent, key),
            )

        return jax.lax.cond(
            obs_ready,
            _on_obs_ready,
            lambda unchanged: (unchanged[0], empty_learn, empty_plan, unchanged[1]),
            (self, rng),
        )

    def _launch_act(self, rng: jax.Array) -> tuple[AgentAsyncInterface, jax.Array]:
        act_input = self.decision_time_plan.value if "decision_time_plan" in self.timers else self.perceive.value
        agent, decision, rng = self.act(act_input, rng)
        agent = agent.act.start(decision)
        agent = jax.lax.cond(
            agent.act.ticks_left == 0,
            lambda target: target._promote_decision(),
            lambda target: target,
            agent,
        )
        return agent, rng

    def _launch_search_or_act(self, rng: jax.Array) -> tuple[AgentAsyncInterface, jax.Array]:
        if "decision_time_plan" not in self.timers:
            return self._launch_act(rng)
        agent, plan_value, rng = self.decision_time_plan(self.perceive.value, rng)
        agent = agent.decision_time_plan.start(plan_value)
        return jax.lax.cond(
            agent.decision_time_plan.ticks_left == 0,
            lambda inner: inner[0]._launch_act(inner[1]),
            lambda inner: inner,
            (agent, rng),
        )

    def _step_inference(self, observation: EnvObservation, rng: jax.Array) -> tuple[AgentAsyncInterface, jax.Array]:
        """Advance one tick of perceive -> [decision_time_plan] -> act using start, step, and ticks_left."""
        has_search = "decision_time_plan" in self.timers

        def _step_perceive(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            agent, key = carry
            agent, perceive_done = agent.perceive.step(1)
            return jax.lax.cond(
                perceive_done,
                lambda inner: inner[0]._launch_search_or_act(inner[1]),
                lambda inner: inner,
                (agent, key),
            )

        def _step_search(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            agent, key = carry
            agent, search_done = agent.decision_time_plan.step(1)
            return jax.lax.cond(
                search_done,
                lambda inner: inner[0]._launch_act(inner[1]),
                lambda inner: inner,
                (agent, key),
            )

        def _step_act(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            agent, key = carry
            agent, act_done = agent.act.step(1)
            agent = jax.lax.cond(
                act_done,
                lambda target: target._promote_decision(),
                lambda target: target,
                agent,
            )
            return agent, key

        def _start_perceive(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            agent, key = carry
            agent, agent_state = agent.perceive(observation)
            agent = agent.perceive.start(agent_state)

            def _instant_perceive(
                inner: tuple[AgentAsyncInterface, jax.Array],
            ) -> tuple[AgentAsyncInterface, jax.Array]:
                started, inner_key = inner[0]._launch_search_or_act(inner[1])
                if has_search:
                    return jax.lax.cond(
                        started.decision_time_plan.ticks_left > 0,
                        _step_search,
                        lambda after_search: jax.lax.cond(
                            after_search[0].act.ticks_left > 0,
                            _step_act,
                            lambda done_carry: done_carry,
                            after_search,
                        ),
                        (started, inner_key),
                    )
                return jax.lax.cond(
                    started.act.ticks_left > 0,
                    _step_act,
                    lambda done_carry: done_carry,
                    (started, inner_key),
                )

            return jax.lax.cond(
                agent.perceive.ticks_left > 0,
                _step_perceive,
                _instant_perceive,
                (agent, key),
            )

        def _when_idle(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            return jax.lax.cond(jnp.bool_(observation.obs_ready), _start_perceive, lambda unchanged: unchanged, carry)

        def _not_perceiving(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            if has_search:
                return jax.lax.cond(
                    carry[0].decision_time_plan.ticks_left > 0,
                    _step_search,
                    lambda inner: jax.lax.cond(inner[0].act.ticks_left > 0, _step_act, _when_idle, inner),
                    carry,
                )
            return jax.lax.cond(carry[0].act.ticks_left > 0, _step_act, _when_idle, carry)

        return jax.lax.cond(self.perceive.ticks_left > 0, _step_perceive, _not_perceiving, (self, rng))

    def _step_background_plan(self) -> AgentAsyncInterface:
        """Advance the active update timer by one tick and install its result once ticks_left hits 0."""
        updated_timer, update_done = self._update_timer.step(1)
        agent = self.replace(timers={**self.timers, self._update_timer_name: updated_timer})
        return jax.lax.cond(
            update_done,
            lambda target: target._install_background_plan(),
            lambda target: target,
            agent,
        )

    def _finish_sim_tick(
        self,
        learn_metrics: Any,
        plan_metrics: Any,
        rng: jax.Array,
    ) -> tuple[
        AgentAsyncInterface, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array
    ]:
        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        timeline = {name: (jnp.int32(0), timer.active.astype(jnp.int32)) for name, timer in self.timers.items()}
        return self, self.previous_action, jnp.int32(1), metrics, timeline, rng

    def _sequential_step(
        self,
        observation: Any,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, Any, dict[str, Any], dict[str, tuple[Any, Any]], jax.Array]:
        """Execute one sequential timed step and return (agent, action, dt, metrics, timeline, rng)."""
        timeline: dict[str, tuple[Any, Any]] = {}
        origin = self.timer() if self.timer is not None else jnp.int32(0)
        cursor: Any = 0.0 if self.timer is not None else jnp.int32(0)

        (agent, agent_state), cursor = self._timed(timeline, cursor, origin, "perceive", self.perceive, observation)
        (agent, learn_metrics, rng), cursor = agent._timed(
            timeline, cursor, origin, "learn", agent.learn, agent_state, observation, rng
        )
        (agent, plan_metrics, rng), cursor = agent._timed(
            timeline, cursor, origin, "background_plan", agent.background_plan, rng
        )
        (agent, agent_state, rng), cursor = agent._timed(
            timeline, cursor, origin, "decision_time_plan", agent.decision_time_plan, agent_state, rng
        )
        (agent, decision, rng), cursor = agent._timed(timeline, cursor, origin, "act", agent.act, agent_state, rng)

        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        step_ticks = cursor if self.timer is not None else jnp.maximum(jnp.int32(1), cursor)
        return agent, agent._action_from_decision(decision), step_ticks, metrics, timeline, rng

    def schedule(
        self,
        observation: Any,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, Any, dict[str, Any], dict[str, tuple[Any, Any]], jax.Array]:
        """Defines when data is updated, such as the agent's weights or experience replay buffer, and controls when processing starts and ends."""
        return self._sequential_step(observation, rng)

    def step(
        self,
        observation: Any,
        rng: jax.Array,
        use_schedule: bool = True,
    ) -> tuple[AgentAsyncInterface, Any, Any, dict[str, Any], dict[str, tuple[Any, Any]], jax.Array]:
        """Run one scheduled tick when use_schedule is True or one sequential timed step otherwise."""
        if use_schedule:
            return self.schedule(observation, rng)
        return self._sequential_step(observation, rng)


__all__ = ["AgentAsyncInterface"]
