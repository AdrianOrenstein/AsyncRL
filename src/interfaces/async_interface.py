from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
from flax import struct

from interfaces.sync_interface import Agent

EnvTransition = tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]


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
        """Initialize an idle TimedMethod with initial_value and default_ticks."""
        return cls(
            value=initial_value,
            pending=initial_value,
            ticks_left=jnp.int32(0),
            default_ticks=jnp.int32(default_ticks),
            active=jnp.bool_(False),
            discarded=jnp.bool_(False),
        )

    def clear_tick_flags(self) -> TimedMethod:
        """Clear per-tick timeline flags at the start of a new tick."""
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


def clear_all_tick_flags(timers: dict[str, TimedMethod]) -> dict[str, TimedMethod]:
    """Reset active and discarded timeline flags across every timer at the start of a tick."""
    return {name: timer.clear_tick_flags() for name, timer in timers.items()}


def replace_missed_interaction(
    previous_transition: EnvTransition,
    next_transition: EnvTransition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> EnvTransition:
    """Replace the pending observation and reward with the newest environment step."""
    del env_steps, agent_discount_factor
    _, _, previous_done, _ = previous_transition
    observation, reward, done, info = next_transition
    return observation, reward, previous_done | done, info


def accumulate_discounted_reward(
    previous_transition: EnvTransition,
    next_transition: EnvTransition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> EnvTransition:
    """Keep the newest observation while discounting and summing missed rewards."""
    _, previous_reward, previous_done, _ = previous_transition
    observation, reward, done, info = next_transition
    discount = agent_discount_factor ** env_steps.astype(jnp.float32)
    return (
        observation,
        previous_reward + discount * reward,
        previous_done | done,
        info,
    )


@struct.dataclass
class AgentAsyncInterface(Agent):
    """Agent subclass adding scheduling, per-method countdowns, and XLA tick pricing."""

    # Name of the countdown carrying learning updates ("background_plan" for batched, "learn" for streaming).
    _update_timer_name: ClassVar[str] = "background_plan"

    # When True, a newly committed update waits until the active perceive/act decision finishes before blocking.
    _defer_update_until_acted: ClassVar[bool] = False

    # Per-method countdowns supporting start, step, ticks_left, cancel, and timeline flags.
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
    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=False)
    agent_discount_factor: float = struct.field(pytree_node=False, kw_only=True, default=1.0)
    on_missed_interaction: Callable[..., EnvTransition] = struct.field(
        pytree_node=False, kw_only=True, default=accumulate_discounted_reward
    )

    @property
    def _update_timer(self) -> TimedMethod:
        return self.timers[self._update_timer_name]

    @property
    def workload_ticks(self) -> dict[str, jax.Array]:
        """Default tick durations configured on each countdown."""
        return {name: timer.default_ticks for name, timer in self.timers.items()}

    @property
    def previous_action(self) -> jax.Array:
        """Return busy_action before any decision finishes, else the latest decision action."""
        decision_action = self._action_from_decision(self.previous_decision)
        if self.busy_action is None:
            return decision_action
        return jnp.where(self.has_previous, decision_action, jnp.asarray(self.busy_action, dtype=decision_action.dtype))

    def _start_timer(self, name: str, pending_value: Any, t: int | jax.Array | None = None) -> AgentAsyncInterface:
        updated = self.timers[name].start(pending_value, t=t)
        return self.replace(timers={**self.timers, name: updated})

    def _step_timer(self, name: str, ticks: int | jax.Array = 1) -> tuple[AgentAsyncInterface, jax.Array]:
        updated, finished = self.timers[name].step(ticks)
        return self.replace(timers={**self.timers, name: updated}), finished

    def _cancel_timer(self, name: str) -> AgentAsyncInterface:
        updated = self.timers[name].cancel()
        return self.replace(timers={**self.timers, name: updated})

    def _start_update_timer(self, pending_value: Any, t: int | jax.Array | None = None) -> AgentAsyncInterface:
        return self._start_timer(self._update_timer_name, pending_value, t=t)

    def _start_update(self, payload: Any) -> AgentAsyncInterface:
        """Start the update countdown with payload and install immediately when ticks_left is 0."""
        started = self._start_update_timer(payload)
        installed = jax.lax.cond(
            started._update_timer.ticks_left > 0,
            lambda item: item,
            lambda item: item._install_background_plan(),
            started,
        )
        return installed.replace(has_previous=jnp.bool_(False))

    def _cancel_update_timer(self) -> AgentAsyncInterface:
        return self._cancel_timer(self._update_timer_name)

    def perceive(self, observation: Any) -> tuple[AgentAsyncInterface, Any]:
        """Construct agent_state from the environment observation."""
        return self, observation

    def decision_time_plan(self, agent_state: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Perform decision-time search or planning using agent_state."""
        return self, agent_state, rng

    def act(self, agent_state: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Select a decision from agent_state and return (agent, decision, rng)."""
        del agent_state
        return self, self.previous_decision, rng

    def learn(self, agent_state: Any, observation: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Perform streaming experiential learning from real experience."""
        del agent_state, observation
        return self, self._empty_learn_metrics(), rng

    def background_plan(self, rng: jax.Array) -> tuple[AgentAsyncInterface, Any, jax.Array]:
        """Perform batched background planning or updates."""
        return self, self._empty_plan_metrics(), rng

    def _tick_pricing_calls(
        self,
        sample_observation: Any,
        rng: jax.Array,
    ) -> dict[str, tuple[Callable[..., Any], tuple[Any, ...]]]:
        """Return named (fn, args) entries compiled and priced in estimate_ticks."""
        agent, sample_agent_state = self.perceive(sample_observation)
        agent_class = type(self)
        return {
            "perceive": (agent_class.perceive, (self, sample_observation)),
            "learn": (agent_class.learn, (agent, sample_agent_state, sample_observation, rng)),
            "background_plan": (agent_class.background_plan, (agent, rng)),
            "decision_time_plan": (agent_class.decision_time_plan, (agent, sample_agent_state, rng)),
            "act": (agent_class.act, (agent, sample_agent_state, rng)),
        }

    def estimate_ticks(
        self,
        sample_observation: Any,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> AgentAsyncInterface:
        """Compile each Common Model method individually outside jit and cache relative integer ticks."""
        from async_rl.helpers.cost_helpers import estimate_annotation_ticks

        relative_ticks, _ = estimate_annotation_ticks(
            self._tick_pricing_calls(sample_observation, rng),
            metric=metric,
        )
        if self.timers:
            updated_timers = {
                name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
                for name, timer in self.timers.items()
            }
        else:
            updated_timers = {
                name: TimedMethod.init(jnp.int32(0), default_ticks=ticks) for name, ticks in relative_ticks.items()
            }
        return self.replace(timers=updated_timers)

    def _action_from_decision(self, decision: Any) -> Any:
        return decision

    def _empty_learn_metrics(self) -> Any:
        return {}

    def _empty_plan_metrics(self) -> Any:
        return {}

    @classmethod
    def _update_period_from_config(cls, config: Any) -> int:
        del config
        return 1

    def _update_period(self) -> int:
        return 1

    def _schedule_cursor(self) -> jax.Array:
        return jnp.int32(0)

    def _inference_ticks_total(self) -> jax.Array:
        total = jnp.int32(0)
        for name in ("perceive", "decision_time_plan", "act"):
            if name in self.timers:
                total = total + self.timers[name].default_ticks
        return total

    def _inference_in_progress(self) -> jax.Array:
        in_progress = jnp.bool_(False)
        for name in ("perceive", "decision_time_plan", "act"):
            if name in self.timers:
                in_progress = in_progress | (self.timers[name].ticks_left > 0)
        return in_progress

    def _inference_blocked(self) -> jax.Array:
        return self._inference_in_progress()

    def _install_background_plan(self) -> AgentAsyncInterface:
        return self

    def _commit_transition(
        self,
        observation: Any,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
        """Algorithm hook called when new_observation completes a pending transition."""
        del observation
        return self, self._empty_learn_metrics(), self._empty_plan_metrics(), rng

    def _promote_decision(self) -> AgentAsyncInterface:
        return self.replace(
            previous_agent_state=self.timers["perceive"].value,
            previous_decision=self.timers["act"].value,
            has_previous=jnp.bool_(True),
        )

    def _pause_started_update(self, was_updating: jax.Array) -> AgentAsyncInterface:
        del was_updating
        return self

    def _fold_observation(
        self,
        observation: Any,
        reward: Any,
        done: Any,
        info: dict[str, Any],
    ) -> AgentAsyncInterface:
        """Fold missed reward, termination flags, and duration on new_observation without starting updates."""
        new_observation = jnp.bool_(info.get("new_observation", True))
        reward_val = jnp.float32(reward)
        truncated = jnp.bool_(info.get("truncated", False))
        terminated = jnp.bool_(done) & (~truncated)

        def _fold(agent: AgentAsyncInterface) -> AgentAsyncInterface:
            already_done = agent.pending_terminated | agent.pending_truncated
            previous_transition: EnvTransition = (observation, agent.pending_reward, already_done, {})
            next_transition: EnvTransition = (observation, reward_val, terminated | truncated, {})
            _, accumulated_reward, _, _ = agent.on_missed_interaction(
                previous_transition,
                next_transition,
                agent.pending_duration,
                jnp.float32(agent.agent_discount_factor),
            )
            next_reward = jnp.where(
                agent.pending_duration == 0,
                reward_val,
                jnp.where(already_done, agent.pending_reward, accumulated_reward),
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

        should_fold = new_observation & (self.has_previous | self._inference_in_progress())
        return jax.lax.cond(should_fold, _fold, lambda unchanged: unchanged, self)

    def _commit_ready_transition(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
        """Commit the folded transition when new_observation arrives and inference is unblocked."""
        empty_learn = self._empty_learn_metrics()
        empty_plan = self._empty_plan_metrics()
        was_updating = self._update_timer.ticks_left > 0 if self._defer_update_until_acted else jnp.bool_(False)

        def _do_commit(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, Any, Any, jax.Array]:
            agent, key = carry
            agent, learn_metrics, plan_metrics, key = agent._commit_transition(observation, key)
            agent = agent.replace(
                pending_reward=jnp.float32(0.0),
                pending_terminated=jnp.bool_(False),
                pending_truncated=jnp.bool_(False),
                pending_duration=jnp.int32(0),
            )
            if self._defer_update_until_acted:
                agent = agent._pause_started_update(was_updating)
            return agent, learn_metrics, plan_metrics, key

        should_commit = new_observation & self.has_previous & (~self._inference_blocked())
        return jax.lax.cond(
            should_commit,
            _do_commit,
            lambda unchanged: (unchanged[0], empty_learn, empty_plan, unchanged[1]),
            (self, rng),
        )

    def _launch_act(self, rng: jax.Array) -> tuple[AgentAsyncInterface, jax.Array]:
        act_input = (
            self.timers["decision_time_plan"].value
            if "decision_time_plan" in self.timers
            else self.timers["perceive"].value
        )
        agent, decision, rng = self.act(act_input, rng)
        agent = agent._start_timer("act", decision)
        agent = jax.lax.cond(
            agent.timers["act"].ticks_left == 0,
            lambda target: target._promote_decision(),
            lambda target: target,
            agent,
        )
        return agent, rng

    def _launch_search_or_act(self, rng: jax.Array) -> tuple[AgentAsyncInterface, jax.Array]:
        if "decision_time_plan" not in self.timers:
            return self._launch_act(rng)
        agent, plan_value, rng = self.decision_time_plan(self.timers["perceive"].value, rng)
        agent = agent._start_timer("decision_time_plan", plan_value)
        return jax.lax.cond(
            agent.timers["decision_time_plan"].ticks_left == 0,
            lambda inner: inner[0]._launch_act(inner[1]),
            lambda inner: inner,
            (agent, rng),
        )

    def _start_perceive(self, observation: Any, rng: jax.Array) -> tuple[AgentAsyncInterface, jax.Array]:
        agent, agent_state = self.perceive(observation)
        agent = agent._start_timer("perceive", agent_state)
        return jax.lax.cond(
            agent.timers["perceive"].ticks_left == 0,
            lambda inner: inner[0]._launch_search_or_act(inner[1]),
            lambda inner: inner,
            (agent, rng),
        )

    def _step_inference(
        self, observation: Any, new_observation: jax.Array, rng: jax.Array
    ) -> tuple[AgentAsyncInterface, jax.Array]:
        """Step perceive -> [decision_time_plan] -> act by one tick, starting perceive when idle."""
        should_start = new_observation & (~self._inference_in_progress())
        agent, rng = jax.lax.cond(
            should_start,
            lambda inner: inner[0]._start_perceive(observation, inner[1]),
            lambda inner: inner,
            (self, rng),
        )

        def _step_perceive(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            cur, key = carry
            cur, done_flag = cur._step_timer("perceive", 1)
            return jax.lax.cond(
                done_flag,
                lambda inner: inner[0]._launch_search_or_act(inner[1]),
                lambda inner: inner,
                (cur, key),
            )

        def _step_search(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            cur, key = carry
            cur, done_flag = cur._step_timer("decision_time_plan", 1)
            return jax.lax.cond(
                done_flag,
                lambda inner: inner[0]._launch_act(inner[1]),
                lambda inner: inner,
                (cur, key),
            )

        def _step_act(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            cur, key = carry
            cur, done_flag = cur._step_timer("act", 1)
            cur = jax.lax.cond(done_flag, lambda target: target._promote_decision(), lambda target: target, cur)
            return cur, key

        def _step_post_perceive(carry: tuple[AgentAsyncInterface, jax.Array]) -> tuple[AgentAsyncInterface, jax.Array]:
            if "decision_time_plan" in self.timers:
                return jax.lax.cond(
                    carry[0].timers["decision_time_plan"].ticks_left > 0,
                    _step_search,
                    lambda inner: jax.lax.cond(
                        inner[0].timers["act"].ticks_left > 0, _step_act, lambda unchanged: unchanged, inner
                    ),
                    carry,
                )
            return jax.lax.cond(
                carry[0].timers["act"].ticks_left > 0, _step_act, lambda unchanged: unchanged, carry
            )

        return jax.lax.cond(
            agent.timers["perceive"].ticks_left > 0,
            _step_perceive,
            _step_post_perceive,
            (agent, rng),
        )

    def _step_background_plan(self) -> AgentAsyncInterface:
        """Step the active update countdown by one tick and install its result once ticks_left hits 0."""
        agent, update_done = self._step_timer(self._update_timer_name, 1)
        return jax.lax.cond(
            update_done,
            lambda target: target._install_background_plan(),
            lambda target: target,
            agent,
        )

    def _step_update_if_active(self) -> AgentAsyncInterface:
        return jax.lax.cond(
            self._update_timer.ticks_left > 0,
            lambda target: target._step_background_plan(),
            lambda target: target,
            self,
        )

    def _finish_sim_tick(
        self,
        learn_metrics: Any,
        plan_metrics: Any,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, dict[str, Any], jax.Array]:
        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        return self, self.previous_action, metrics, rng

    def schedule(
        self,
        observation: Any,
        new_observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, jax.Array]:
        """Defines when data is updated, such as the agent's weights or experience replay buffer, and controls when processing starts and ends."""
        del observation, new_observation
        return self, rng

    def step(
        self,
        observation: Any,
        reward: Any,
        done: Any,
        info: dict[str, Any],
        rng: jax.Array,
    ) -> tuple[AgentAsyncInterface, Any, dict[str, Any], jax.Array]:
        """Defines what processes run and the data that they use, calling schedule for timing and data updates."""
        new_observation = jnp.bool_(info.get("new_observation", True))
        agent = self.replace(timers=clear_all_tick_flags(self.timers))
        agent = agent._fold_observation(observation, reward, done, info)
        agent, learn_metrics, plan_metrics, rng = agent._commit_ready_transition(observation, new_observation, rng)
        agent, rng = agent.schedule(observation, new_observation, rng)
        return agent._finish_sim_tick(learn_metrics, plan_metrics, rng)


@cache
def compose_agent(
    algorithm_cls: type[AgentAsyncInterface],
    *design_classes: type[AgentAsyncInterface],
) -> type[AgentAsyncInterface]:
    """Compose an algorithm class with schedule and design classes into one cached PyTree class."""
    bases = (*design_classes, algorithm_cls)
    name = "".join(cls.__name__ for cls in bases)
    return struct.dataclass(type(name, bases, {"__module__": algorithm_cls.__module__}))


__all__ = [
    "AgentAsyncInterface",
    "EnvTransition",
    "TimedMethod",
    "accumulate_discounted_reward",
    "clear_all_tick_flags",
    "compose_agent",
    "replace_missed_interaction",
]
