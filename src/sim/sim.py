"""Core simulation primitives: TimedMethod, timed_method, AgentAsyncInterface, and SimAgent."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
from async_rl.async_interface import AsyncAgent
from flax import struct

EnvTransition = tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]


class EnvObservation(NamedTuple):
    """Observation bundle delivered from AsyncEnvironment into Agent.sim and Agent.step."""

    observation: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    obs_ready: jax.Array


def schedule_bit_count(update_period: int) -> int:
    """Return the number of binary bits needed to represent update_period steps.

    Args:
        update_period: Number of transitions collected between updates (at least 1).

    Returns:
        Integer bit count ceil(log2(update_period)), at least 1.
    """
    return max(1, math.ceil(math.log2(max(1, int(update_period)))))


def encode_update_schedule(observation: jax.Array, slot: jax.Array | int, update_period: int) -> jax.Array:
    """Append binary update-counter bits plus a next-step update flag to observation.

    Args:
        observation: Environment observation array.
        slot: Zero-indexed transition counter for the decision about to be made.
        update_period: Number of transitions collected between updates (at least 1).

    Returns:
        Flat float32 array containing observation followed by schedule bits and penultimate flag.
    """
    period = max(1, int(update_period))
    num_bits = schedule_bit_count(period)
    wrapped_slot = jnp.int32(slot) % jnp.int32(period)
    shifts = jnp.arange(num_bits, dtype=jnp.int32)
    bits = ((wrapped_slot >> shifts) & 1).astype(jnp.float32)
    is_penultimate = (wrapped_slot == jnp.int32(period - 1)).astype(jnp.float32)[None]
    return jnp.concatenate([jnp.asarray(observation, dtype=jnp.float32).reshape(-1), bits, is_penultimate])


def replace_missed_interaction(
    previous_transition: EnvTransition,
    next_transition: EnvTransition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> EnvTransition:
    """Replace the pending observation and reward with the newest environment step.

    Args:
        previous_transition: Pending (observation, reward, done, info) tuple.
        next_transition: New (observation, reward, done, info) tuple from the wrapped environment.
        env_steps: Count of environment steps accumulated before next_transition.
        agent_discount_factor: Discount factor used when accumulating rewards from missed environment steps.

    Returns:
        Updated (observation, reward, done, info) tuple holding the newest environment step.
    """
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
    """Keep the newest observation while discounting and summing missed rewards.

    Args:
        previous_transition: Pending (observation, reward, done, info) tuple.
        next_transition: New (observation, reward, done, info) tuple from the wrapped environment.
        env_steps: Count of environment steps accumulated before next_transition.
        agent_discount_factor: Discount factor used when accumulating rewards from missed environment steps.

    Returns:
        Updated (observation, reward, done, info) tuple with discounted reward accumulated.
    """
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
class RunningStats:
    """Welford running mean and variance matching stream-rep-rl/utils/normalization.py."""

    mean: jax.Array
    var: jax.Array
    m2: jax.Array
    count: jax.Array

    @classmethod
    def create(cls, shape: tuple[int, ...] = ()) -> RunningStats:
        """Initialize running statistics with zero mean, unit variance, and count 0."""
        return cls(
            mean=jnp.zeros(shape, dtype=jnp.float32),
            var=jnp.ones(shape, dtype=jnp.float32),
            m2=jnp.zeros(shape, dtype=jnp.float32),
            count=jnp.int32(0),
        )

    def update(self, sample: jax.Array) -> RunningStats:
        """Update running mean and variance with one new sample."""
        x = jnp.asarray(sample, dtype=jnp.float32)
        first = self.count == 0
        base_mean = jnp.where(first, x, self.mean)
        base_m2 = jnp.where(first, jnp.zeros_like(x), self.m2)
        new_count = self.count + jnp.int32(1)
        delta = x - base_mean
        new_mean = base_mean + delta / new_count.astype(jnp.float32)
        new_m2 = base_m2 + delta * (x - new_mean)
        new_var = jnp.where(new_count < 2, jnp.ones_like(x), new_m2 / jnp.maximum(new_count - 1, 1).astype(jnp.float32))
        return RunningStats(mean=new_mean, var=new_var, m2=new_m2, count=new_count)

    def normalize(self, sample: jax.Array, eps: float = 1e-8) -> jax.Array:
        """Normalize sample by subtracting mean and dividing by standard deviation."""
        return (jnp.asarray(sample, dtype=jnp.float32) - self.mean) / jnp.sqrt(self.var + jnp.float32(eps))

    def scale(self, sample: jax.Array, eps: float = 1e-8) -> jax.Array:
        """Scale sample by dividing by standard deviation without shifting the mean."""
        return jnp.asarray(sample, dtype=jnp.float32) / jnp.sqrt(self.var + jnp.float32(eps))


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
    def create(cls, initial_value: Any, default_ticks: int | jax.Array = 0) -> TimedMethod:
        """Create an idle TimedMethod initialized with initial_value and default_ticks.

        Args:
            initial_value: Initial value returned before any computation finishes.
            default_ticks: Default integer tick count applied by start when t is omitted.

        Returns:
            Initialized idle TimedMethod PyTree.
        """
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
        """Store pending_value and set ticks_left to t (or default_ticks when t is None).

        When the tick count is 0, pending_value becomes visible immediately.

        Args:
            pending_value: Computed value held until ticks_left reaches 0.
            t: Optional integer tick count overriding default_ticks.

        Returns:
            Updated TimedMethod PyTree.
        """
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
        """Subtract ticks when ticks_left is above 0 and reveal pending at 0.

        Args:
            ticks: Integer ticks to subtract (defaults to 1).

        Returns:
            Tuple of (updated TimedMethod, finished_now boolean scalar).
        """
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
        """Reset ticks_left to 0, drop pending, and mark a discard when active.

        Returns:
            Updated idle TimedMethod PyTree.
        """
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


@struct.dataclass
class AgentAsyncInterface(AsyncAgent):
    """Agent subclass adding deterministic JAX tick accounting or real wall-clock timing.

    Pass timer=timeit.default_timer for real wall-clock timing, or leave timer=None and
    call estimate_ticks once before jitting for deterministic JAX simulated ticks.
    """

    stage_ticks: dict[str, int] = struct.field(pytree_node=False, kw_only=True, default_factory=dict)
    timer: Callable[[], float] | None = struct.field(pytree_node=False, kw_only=True, default=None)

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
        """Compile each Common Model method individually outside jit and cache relative integer ticks.

        Args:
            sample_observation: Example observation with the same shape and dtype used during training.
            rng: JAX PRNG key.
            metric: XLA cost metric used to price stages ("kernels", "bytes", or "flops").

        Returns:
            Updated AgentAsyncInterface holding the estimated stage_ticks mapping.
        """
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

    def step(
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
        (agent, action, rng), cursor = agent._timed(timeline, cursor, origin, "act", agent.act, agent_state, rng)

        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        step_ticks = cursor if self.timer is not None else jnp.maximum(jnp.int32(1), cursor)
        return agent, action, step_ticks, metrics, timeline, rng


@struct.dataclass
class SimAgent(AgentAsyncInterface):
    """Algorithm-agnostic base class connecting TimedMethod timers to execution scenarios."""

    # Name of the timer carrying learning updates ("background_plan" for batched, "learn" for streaming).
    _update_timer_name: ClassVar[str] = "background_plan"

    # Per-method timers supporting start, step, ticks_left, cancel, and timeline flags.
    timers: dict[str, TimedMethod] = struct.field(kw_only=True)

    # Last completed agent_state and decision stored for committing transitions on the next ready observation.
    previous_agent_state: Any = struct.field(kw_only=True)
    previous_decision: Any = struct.field(kw_only=True)
    has_previous: jax.Array = struct.field(kw_only=True)

    # Missed-interaction reward, termination flags, and elapsed environment steps.
    pending_reward: jax.Array = struct.field(kw_only=True)
    pending_terminated: jax.Array = struct.field(kw_only=True)
    pending_truncated: jax.Array = struct.field(kw_only=True)
    pending_duration: jax.Array = struct.field(kw_only=True)

    # Agent-side configuration hooks for missed-interaction reward accumulation.
    agent_discount_factor: float = struct.field(pytree_node=False, kw_only=True, default=1.0)
    on_missed_interaction: Callable[..., EnvTransition] = struct.field(
        pytree_node=False, kw_only=True, default=accumulate_discounted_reward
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

    def _start_update_timer(self, pending_value: Any, t: int | jax.Array | None = None) -> SimAgent:
        updated = self._update_timer.start(pending_value, t=t)
        return self.replace(timers={**self.timers, self._update_timer_name: updated})

    def _cancel_update_timer(self) -> SimAgent:
        updated = self._update_timer.cancel()
        return self.replace(timers={**self.timers, self._update_timer_name: updated})

    @property
    def workload_ticks(self) -> dict[str, jax.Array]:
        """Default tick durations configured on each timer."""
        return {name: timer.default_ticks for name, timer in self.timers.items()}

    @property
    def previous_action(self) -> jax.Array:
        """Action extracted from previous_decision to send to AsyncEnvironment."""
        return self._action_from_decision(self.previous_decision)

    @timed_method
    def perceive(self, observation: EnvObservation) -> tuple[SimAgent, Any]:
        """Construct agent_state from the environment observation."""
        return self, observation.observation

    @timed_method
    def decision_time_plan(self, agent_state: Any, rng: jax.Array) -> tuple[SimAgent, Any, jax.Array]:
        """Perform decision-time search or planning using agent_state."""
        return self, agent_state, rng

    @timed_method
    def act(self, agent_state: Any, rng: jax.Array) -> tuple[SimAgent, Any, jax.Array]:
        """Select a decision from agent_state and return (agent, decision, rng)."""
        del agent_state
        return self, self.previous_decision, rng

    @timed_method
    def learn(self, agent_state: Any, observation: EnvObservation, rng: jax.Array) -> tuple[SimAgent, Any, jax.Array]:
        """Perform streaming experiential learning from real experience."""
        del agent_state, observation
        return self, self._empty_learn_metrics(), rng

    @timed_method
    def background_plan(self, rng: jax.Array) -> tuple[SimAgent, Any, jax.Array]:
        """Perform batched background planning or updates."""
        return self, self._empty_plan_metrics(), rng

    def _action_from_decision(self, decision: Any) -> jax.Array:
        return decision

    def _empty_learn_metrics(self) -> Any:
        return jnp.float32(jnp.nan)

    def _empty_plan_metrics(self) -> Any:
        return jnp.float32(jnp.nan)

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

    def _install_background_plan(self) -> SimAgent:
        return self

    def _commit_transition(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SimAgent, Any, Any, jax.Array]:
        """Algorithm hook called when obs_ready completes a pending transition."""
        del observation
        return self, self._empty_learn_metrics(), self._empty_plan_metrics(), rng

    def _promote_decision(self) -> SimAgent:
        return self.replace(
            previous_agent_state=self.perceive.value,
            previous_decision=self.act.value,
            has_previous=jnp.bool_(True),
        )

    def _fold_and_commit(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SimAgent, Any, Any, jax.Array]:
        """Fold missed rewards on obs_ready and call _commit_transition when inference is free."""
        obs_ready = jnp.bool_(observation.obs_ready)
        reward = jnp.float32(observation.reward)
        terminated = jnp.bool_(observation.terminated)
        truncated = jnp.bool_(observation.truncated)
        empty_learn = self._empty_learn_metrics()
        empty_plan = self._empty_plan_metrics()

        def _fold(agent: SimAgent) -> SimAgent:
            already_done = agent.pending_terminated | agent.pending_truncated
            _, encoded_obs = agent.perceive(observation)
            previous_transition: EnvTransition = (encoded_obs, agent.pending_reward, already_done, {})
            next_transition: EnvTransition = (encoded_obs, reward, terminated | truncated, {})
            _, accumulated_reward, _, _ = agent.on_missed_interaction(
                previous_transition, next_transition, agent.pending_duration, jnp.float32(agent.agent_discount_factor)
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

        def _do_commit(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, Any, Any, jax.Array]:
            agent, key = carry
            agent, learn_metrics, plan_metrics, key = agent._commit_transition(observation, key)
            agent = agent.replace(
                pending_reward=jnp.float32(0.0),
                pending_terminated=jnp.bool_(False),
                pending_truncated=jnp.bool_(False),
                pending_duration=jnp.int32(0),
            )
            return agent, learn_metrics, plan_metrics, key

        def _on_obs_ready(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, Any, Any, jax.Array]:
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

    def _launch_act(self, rng: jax.Array) -> tuple[SimAgent, jax.Array]:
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

    def _launch_search_or_act(self, rng: jax.Array) -> tuple[SimAgent, jax.Array]:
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

    def _step_inference(self, observation: EnvObservation, rng: jax.Array) -> tuple[SimAgent, jax.Array]:
        """Advance one tick of perceive -> [decision_time_plan] -> act using start, step, and ticks_left."""
        has_search = "decision_time_plan" in self.timers

        def _step_perceive(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
            agent, key = carry
            agent, perceive_done = agent.perceive.step(1)
            return jax.lax.cond(
                perceive_done,
                lambda inner: inner[0]._launch_search_or_act(inner[1]),
                lambda inner: inner,
                (agent, key),
            )

        def _step_search(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
            agent, key = carry
            agent, search_done = agent.decision_time_plan.step(1)
            return jax.lax.cond(
                search_done,
                lambda inner: inner[0]._launch_act(inner[1]),
                lambda inner: inner,
                (agent, key),
            )

        def _step_act(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
            agent, key = carry
            agent, act_done = agent.act.step(1)
            agent = jax.lax.cond(
                act_done,
                lambda target: target._promote_decision(),
                lambda target: target,
                agent,
            )
            return agent, key

        def _start_perceive(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
            agent, key = carry
            agent, agent_state = agent.perceive(observation)
            agent = agent.perceive.start(agent_state)

            def _instant_perceive(inner: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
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

        def _when_idle(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
            return jax.lax.cond(jnp.bool_(observation.obs_ready), _start_perceive, lambda unchanged: unchanged, carry)

        def _not_perceiving(carry: tuple[SimAgent, jax.Array]) -> tuple[SimAgent, jax.Array]:
            if has_search:
                return jax.lax.cond(
                    carry[0].decision_time_plan.ticks_left > 0,
                    _step_search,
                    lambda inner: jax.lax.cond(inner[0].act.ticks_left > 0, _step_act, _when_idle, inner),
                    carry,
                )
            return jax.lax.cond(carry[0].act.ticks_left > 0, _step_act, _when_idle, carry)

        return jax.lax.cond(self.perceive.ticks_left > 0, _step_perceive, _not_perceiving, (self, rng))

    def _step_background_plan(self) -> SimAgent:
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
    ) -> tuple[SimAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        timeline = {
            name: (jnp.int32(0), timer.active.astype(jnp.int32))
            for name, timer in self.timers.items()
        }
        return self, self.previous_action, jnp.int32(1), metrics, timeline, rng

    def sim(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SimAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Override in a scenario subclass to define one tick of execution scheduling."""
        raise NotImplementedError("Combine an algorithm with a scenario from sim.scenarios to define sim().")

    def schedule(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SimAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Defines when data is updated, such as the agent's weights or experience replay buffer, and controls when processing starts and ends."""
        return self.sim(observation, rng)

    def step(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[SimAgent, jax.Array, jax.Array, dict[str, Any], dict[str, tuple[jax.Array, jax.Array]], jax.Array]:
        """Delegate one environment tick to schedule for compatibility with BRG sweeps and tests."""
        return self.schedule(observation, rng)


__all__ = [
    "AgentAsyncInterface",
    "EnvObservation",
    "EnvTransition",
    "MethodTimerHandle",
    "RunningStats",
    "SimAgent",
    "TimedMethod",
    "accumulate_discounted_reward",
    "clear_all_tick_flags",
    "encode_update_schedule",
    "replace_missed_interaction",
    "schedule_bit_count",
    "timed_method",
]
