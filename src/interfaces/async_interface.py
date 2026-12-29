from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax import struct
from interfaces.sync_interface import Agent

EnvTransition = tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]


@struct.dataclass
class TimedMethod:
    """JAX PyTree tracking one delayed computation with start, step, ticks_left, and cancel."""

    value: Any
    pending: Any
    ticks_left: jax.Array
    default_ticks: jax.Array
    active: jax.Array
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
        ticks = jnp.maximum(jnp.int32(0), self.default_ticks if t is None else jnp.int32(t))
        next_value = jax.lax.cond(ticks == 0, lambda _: pending_value, lambda _: self.value, None)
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
        finished = was_active & (next_ticks == 0)
        next_value = jax.lax.cond(finished, lambda _: self.pending, lambda _: self.value, None)
        return self.replace(value=next_value, ticks_left=next_ticks, active=was_active), finished

    def cancel(self) -> TimedMethod:
        """Reset ticks_left to 0, drop pending, and mark a discard when active."""
        return self.replace(
            pending=self.value,
            ticks_left=jnp.int32(0),
            active=jnp.bool_(False),
            discarded=self.ticks_left > 0,
        )


def replace_missed_interaction(
    previous_transition: EnvTransition,
    next_transition: EnvTransition,
    env_steps: jax.Array,
    agent_discount_factor: float | jax.Array,
) -> EnvTransition:
    """Replace the pending observation and reward with the newest environment step."""
    del env_steps, agent_discount_factor
    observation, reward, done, info = next_transition
    return observation, reward, previous_transition[2] | done, info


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
    return observation, previous_reward + discount * reward, previous_done | done, info


@lru_cache(maxsize=64)
def _compose_designs(
    algorithm_cls: type[AgentAsyncInterface],
    designs: tuple[type[AgentAsyncInterface], ...],
) -> type[AgentAsyncInterface]:
    bases = (*designs, algorithm_cls)
    name = "".join(cls.__name__ for cls in bases)
    return struct.dataclass(type(name, bases, {"__module__": algorithm_cls.__module__}))


@struct.dataclass
class AgentAsyncInterface(Agent):
    """Agent subclass adding scheduling and per-method countdowns."""

    _defer_update_until_acted: ClassVar[bool] = False
    use_semi_mdp: ClassVar[bool] = False

    timers: dict[str, TimedMethod] = struct.field(kw_only=True, default_factory=dict)
    previous_agent_state: Any = struct.field(kw_only=True, default=None)
    previous_decision: Any = struct.field(kw_only=True, default=None)
    has_previous: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    busy_action: Any = struct.field(kw_only=True, default=None)

    pending_reward: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.float32(0.0))
    pending_terminated: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    pending_truncated: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.bool_(False))
    pending_duration: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))

    agent_discount_factor: float = struct.field(pytree_node=False, kw_only=True, default=1.0)
    on_missed_interaction: Callable[..., EnvTransition] = struct.field(
        pytree_node=False, kw_only=True, default=accumulate_discounted_reward
    )

    @classmethod
    def init(
        cls,
        agent_config: Any,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng_key: jax.Array,
        continuous: bool = False,
        *,
        designs: tuple[type[AgentAsyncInterface], ...] = (),
        **kwargs: Any,
    ) -> Any:
        """Construct the initial AgentAsyncInterface PyTree, optionally composing designs."""
        if designs:
            return _compose_designs(cls, tuple(designs)).init(
                agent_config, action_dim, obs_shape, rng_key, continuous=continuous, **kwargs
            )
        del agent_config, action_dim, continuous, obs_shape
        return cls(rng_key=rng_key, **kwargs)

    @property
    def previous_action(self) -> jax.Array:
        """Return busy_action before any decision finishes, else the latest decision action."""
        decision = self.previous_decision
        action = decision[0] if isinstance(decision, tuple) else decision
        if self.busy_action is None:
            return action
        if action is None:
            return jnp.asarray(self.busy_action)
        return jnp.where(self.has_previous, action, jnp.asarray(self.busy_action, dtype=action.dtype))

    def _empty_metrics(self) -> Any:
        return jnp.full((len(self.metric_names),), jnp.nan) if self.metric_names else {}

    def _set_timer(self, name: str, timer: TimedMethod) -> AgentAsyncInterface:
        return self.replace(timers={**self.timers, name: timer})

    def _inference_active(self) -> jax.Array:
        active = jnp.bool_(False)
        for name in ("perceive", "decision_time_plan", "act"):
            if name in self.timers:
                active = active | (self.timers[name].ticks_left > 0)
        return active

    def _inference_blocked(self) -> jax.Array:
        return self._inference_active()

    def _step_update(self) -> AgentAsyncInterface:
        updated, _ = self.timers["learn"].step(1)
        return self._set_timer("learn", updated)

    def _on_decision_ready(self) -> AgentAsyncInterface:
        return self.replace(
            previous_agent_state=self.timers["perceive"].value,
            previous_decision=self.timers["act"].value,
            has_previous=jnp.bool_(True),
        )

    def _fold_and_commit(
        self,
        observation: Any,
        reward: Any,
        done: Any,
        info: dict[str, Any],
    ) -> tuple[AgentAsyncInterface, Any, Any]:
        """Accumulate missed rewards on obs_ready and commit once inference is unblocked."""
        obs_ready = jnp.bool_(info.get("obs_ready", True))
        reward_val = jnp.float32(reward)
        truncated = jnp.bool_(info.get("truncated", False))
        terminated = jnp.bool_(done) & (~truncated)
        empty = self._empty_metrics()

        should_fold = obs_ready & (self.has_previous | self._inference_active())
        already_done = self.pending_terminated | self.pending_truncated
        _, accumulated_reward, _, _ = self.on_missed_interaction(
            (observation, self.pending_reward, already_done, {}),
            (observation, reward_val, terminated | truncated, {}),
            self.pending_duration,
            jnp.float32(self.agent_discount_factor),
        )
        folded_reward = jnp.where(
            self.pending_duration == 0,
            reward_val,
            jnp.where(already_done, self.pending_reward, accumulated_reward),
        )
        # Freeze terminal flags once an episode ends so auto-reset steps do not corrupt a pending transition.
        agent = self.replace(
            pending_reward=jnp.where(should_fold, folded_reward, self.pending_reward),
            pending_terminated=jnp.where(
                should_fold & (~already_done), self.pending_terminated | terminated, self.pending_terminated
            ),
            pending_truncated=jnp.where(
                should_fold & (~already_done), self.pending_truncated | truncated, self.pending_truncated
            ),
            pending_duration=jnp.where(
                should_fold & (~already_done), self.pending_duration + jnp.int32(1), self.pending_duration
            ),
        )
        was_updating = (
            agent.timers["learn"].ticks_left > 0
            if self._defer_update_until_acted and "learn" in agent.timers
            else jnp.bool_(False)
        )

        def _do_commit(cur: AgentAsyncInterface) -> tuple[AgentAsyncInterface, Any, Any]:
            learn_observation = info.get("true_next_obs", observation)
            cur, learn_m = cur.learn(cur.previous_agent_state, learn_observation)
            cur, plan_m = cur.background_plan()
            cur = cur.replace(
                pending_reward=jnp.float32(0.0),
                pending_terminated=jnp.bool_(False),
                pending_truncated=jnp.bool_(False),
                pending_duration=jnp.int32(0),
            )
            if self._defer_update_until_acted and "learn" in cur.timers:
                learn_timer = cur.timers["learn"]
                started_now = (~was_updating) & (learn_timer.ticks_left > 0)
                cur = cur._set_timer(
                    "learn",
                    learn_timer.replace(ticks_left=jnp.where(started_now, jnp.int32(0), learn_timer.ticks_left)),
                ).replace(update_pending=jnp.where(started_now, jnp.bool_(True), cur.update_pending))
            return cur, learn_m, plan_m

        return jax.lax.cond(
            obs_ready & agent.has_previous & (~agent._inference_blocked()),
            _do_commit,
            lambda unchanged: (unchanged, empty, {}),
            agent,
        )

    def _launch_after_perceive(self, *, skip_search: bool = False) -> AgentAsyncInterface:
        has_search = "decision_time_plan" in self.timers

        def _launch_act(target: AgentAsyncInterface) -> AgentAsyncInterface:
            act_in = target.timers["decision_time_plan"].value if has_search else target.timers["perceive"].value
            nxt, decision = target.act(act_in)
            nxt = nxt._set_timer("act", nxt.timers["act"].start(decision))
            return jax.lax.cond(nxt.timers["act"].ticks_left == 0, lambda t: t._on_decision_ready(), lambda t: t, nxt)

        if skip_search or not has_search:
            return _launch_act(self)
        nxt, plan_val = self.decision_time_plan(self.timers["perceive"].value)
        nxt = nxt._set_timer("decision_time_plan", nxt.timers["decision_time_plan"].start(plan_val))
        return jax.lax.cond(
            nxt.timers["decision_time_plan"].ticks_left == 0,
            _launch_act,
            lambda inner: inner,
            nxt,
        )

    def _step_inference(
        self, observation: Any, obs_ready: jax.Array
    ) -> AgentAsyncInterface:
        """Step perceive -> [decision_time_plan] -> act by one tick, starting perceive when idle."""

        def _start_perceive(cur: AgentAsyncInterface) -> AgentAsyncInterface:
            cur, agent_state = cur.perceive(observation)
            cur = cur._set_timer("perceive", cur.timers["perceive"].start(agent_state))
            return jax.lax.cond(
                cur.timers["perceive"].ticks_left == 0,
                lambda target: target._launch_after_perceive(),
                lambda target: target,
                cur,
            )

        agent = jax.lax.cond(
            obs_ready & (~self._inference_active()), _start_perceive, lambda inner: inner, self
        )

        def _step_stage(name: str, on_done: Callable[[AgentAsyncInterface], AgentAsyncInterface]):
            def _run(cur: AgentAsyncInterface) -> AgentAsyncInterface:
                updated, finished = cur.timers[name].step(1)
                cur = cur._set_timer(name, updated)
                return jax.lax.cond(finished, on_done, lambda inner: inner, cur)

            return _run

        step_perceive = _step_stage("perceive", lambda c: c._launch_after_perceive())
        step_act = _step_stage("act", lambda c: c._on_decision_ready())
        if "decision_time_plan" in self.timers:
            step_search = _step_stage("decision_time_plan", lambda c: c._launch_after_perceive(skip_search=True))
            post_perceive = lambda current: jax.lax.cond(
                current.timers["decision_time_plan"].ticks_left > 0,
                step_search,
                lambda inner: jax.lax.cond(inner.timers["act"].ticks_left > 0, step_act, lambda u: u, inner),
                current,
            )
        else:
            post_perceive = lambda current: jax.lax.cond(
                current.timers["act"].ticks_left > 0, step_act, lambda u: u, current
            )
        return jax.lax.cond(agent.timers["perceive"].ticks_left > 0, step_perceive, post_perceive, agent)

    def schedule(
        self,
        observation: Any,
        obs_ready: jax.Array,
    ) -> AgentAsyncInterface:
        """Defines when data is updated, such as the agent's weights or experience replay buffer, and controls when processing starts and ends."""
        del observation, obs_ready
        return self

    def step(
        self,
        observation: Any,
        reward: Any,
        done: Any,
        info: dict[str, Any],
    ) -> tuple[AgentAsyncInterface, Any, dict[str, Any]]:
        """Defines what processes run and the data that they use, calling schedule for timing and data updates."""
        obs_ready = jnp.bool_(info.get("obs_ready", True))
        agent = self.replace(timers={name: timer.clear_tick_flags() for name, timer in self.timers.items()})
        agent, learn_m, plan_m = agent._fold_and_commit(observation, reward, done, info)
        agent = agent.schedule(observation, obs_ready)
        return agent, agent.previous_action, {"learn": learn_m, "background_plan": plan_m}


__all__ = [
    "AgentAsyncInterface",
    "EnvTransition",
    "TimedMethod",
    "accumulate_discounted_reward",
    "replace_missed_interaction",
]
