from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class EnvReset[ObsT, StateT]:
    """Initial observation and state returned by Env.reset."""

    observation: ObsT
    state: StateT


@struct.dataclass
class EnvStep[ObsT, StateT]:
    """Transition returned by Env.step with explicit terminated and truncated flags."""

    observation: ObsT
    state: StateT
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    info: dict[str, jax.Array]


class Env[ObsT, StateT, ActT, ParamsT](ABC):
    """Domain-agnostic pure-JAX environment interface shared across Gymnax, Brax, and future domains."""

    observation_shape: tuple[int, ...]
    action_shape: tuple[int, ...] = ()
    num_actions: int | None = None
    action_low: jax.Array | None = None
    action_high: jax.Array | None = None

    @property
    def action_dim(self) -> int:
        """Return discrete action count or continuous action vector length."""
        return self.num_actions if self.num_actions is not None else self.action_shape[0]

    @property
    def has_continuous_action_space(self) -> bool:
        """Return True when the environment expects continuous vector actions."""
        return self.num_actions is None

    @property
    def default_params(self) -> Any:
        """Return default environment parameters when supported, else None."""
        return None

    def sample_action(self, key: jax.Array) -> jax.Array:
        """Sample a valid random action matching the environment's action space."""
        if self.num_actions is not None:
            return jax.random.randint(key, (), 0, self.num_actions, dtype=jnp.int32)
        low = jnp.asarray(-1.0 if self.action_low is None else self.action_low, dtype=jnp.float32)
        high = jnp.asarray(1.0 if self.action_high is None else self.action_high, dtype=jnp.float32)
        return jax.random.uniform(key, self.action_shape, dtype=jnp.float32, minval=low, maxval=high)

    @abstractmethod
    def reset(self, key: jax.Array, params: ParamsT | None = None) -> EnvReset[ObsT, StateT]:
        """Reset the environment to an initial state."""

    @abstractmethod
    def step(
        self,
        key: jax.Array,
        state: StateT,
        action: ActT,
        params: ParamsT | None = None,
    ) -> EnvStep[ObsT, StateT]:
        """Advance the environment by one step."""


class EnvWrapper[ObsT, StateT, ActT, ParamsT](Env[ObsT, StateT, ActT, ParamsT]):
    """Base wrapper forwarding metadata, reset, and step to an inner Env."""

    def __init__(self, env: Env[ObsT, StateT, ActT, ParamsT]) -> None:
        """Store wrapped environment and mirror space metadata."""
        self._env = env
        self.observation_shape = env.observation_shape
        self.action_shape = env.action_shape
        self.num_actions = env.num_actions
        self.action_low = env.action_low
        self.action_high = env.action_high

    @property
    def default_params(self) -> Any:
        """Forward default_params from wrapped environment."""
        return self._env.default_params

    def reset(self, key: jax.Array, params: ParamsT | None = None) -> EnvReset[ObsT, StateT]:
        """Forward reset to wrapped environment."""
        return self._env.reset(key, params)

    def step(self, key: jax.Array, state: StateT, action: ActT, params: ParamsT | None = None) -> EnvStep[ObsT, StateT]:
        """Forward step to wrapped environment."""
        return self._env.step(key, state, action, params)


class AutoResetWrapper[ObsT, StateT, ActT, ParamsT](EnvWrapper[ObsT, StateT, ActT, ParamsT]):
    """Reset the inner environment automatically when terminated or truncated, preserving true_next_obs."""

    def step(self, key: jax.Array, state: StateT, action: ActT, params: ParamsT | None = None) -> EnvStep[ObsT, StateT]:
        """Step inner environment and substitute a fresh reset state when done."""
        step_key, reset_key = jax.random.split(key)
        transition = self._env.step(step_key, state, action, params)
        done = transition.terminated | transition.truncated
        reset_result = self._env.reset(reset_key, params)
        next_obs = jax.tree.map(lambda a, b: jax.lax.select(done, a, b), reset_result.observation, transition.observation)
        next_state = jax.tree.map(lambda a, b: jax.lax.select(done, a, b), reset_result.state, transition.state)
        info = {**transition.info, "true_next_obs": transition.observation, "episode_done": done}
        return EnvStep(next_obs, next_state, transition.reward, transition.terminated, transition.truncated, info)


@struct.dataclass
class CachedAutoResetState[ObsT, InnerStateT]:
    """Environment state with a pre-sampled bank of initial states and observations for fast resets."""

    env_state: InnerStateT
    initial_observations: ObsT
    initial_states: InnerStateT


class CachedAutoResetWrapper[ObsT, StateT, ActT, ParamsT](
    EnvWrapper[ObsT, CachedAutoResetState[ObsT, StateT], ActT, ParamsT]
):
    """Reset from a pre-sampled bank of initial states on done without re-running initialization every step."""

    def __init__(self, env: Env[ObsT, StateT, ActT, ParamsT], bank_size: int = 128) -> None:
        """Initialize wrapper with a reset state bank of size bank_size >= 1."""
        assert bank_size >= 1, f"bank_size must be >= 1, got {bank_size}."
        super().__init__(env)
        self._bank_size = bank_size

    def reset(
        self, key: jax.Array, params: ParamsT | None = None
    ) -> EnvReset[ObsT, CachedAutoResetState[ObsT, StateT]]:
        """Reset inner environment for episode 0 and pre-sample bank_size initial states."""
        first_key, bank_rng = jax.random.split(key)
        reset_result = self._env.reset(first_key, params)
        bank_reset = jax.vmap(lambda k: self._env.reset(k, params))(jax.random.split(bank_rng, self._bank_size))
        state = CachedAutoResetState(reset_result.state, bank_reset.observation, bank_reset.state)
        return EnvReset(observation=reset_result.observation, state=state)

    def step(
        self, key: jax.Array, state: CachedAutoResetState[ObsT, StateT], action: ActT, params: ParamsT | None = None
    ) -> EnvStep[ObsT, CachedAutoResetState[ObsT, StateT]]:
        """Step inner environment and sample a cached initial state from the bank when done."""
        step_key, pick_key = jax.random.split(key)
        transition = self._env.step(step_key, state.env_state, action, params)
        done = transition.terminated | transition.truncated
        bank_idx = jax.random.randint(pick_key, (), 0, self._bank_size, dtype=jnp.int32)
        select_bank = lambda bank_leaf, cur_leaf: jnp.where(done, bank_leaf[bank_idx], cur_leaf)
        next_obs = jax.tree.map(select_bank, state.initial_observations, transition.observation)
        next_inner = jax.tree.map(select_bank, state.initial_states, transition.state)
        info = {**transition.info, "true_next_obs": transition.observation, "episode_done": done}
        next_state = CachedAutoResetState(next_inner, state.initial_observations, state.initial_states)
        return EnvStep(next_obs, next_state, transition.reward, transition.terminated, transition.truncated, info)


__all__ = [
    "AutoResetWrapper",
    "CachedAutoResetState",
    "CachedAutoResetWrapper",
    "Env",
    "EnvReset",
    "EnvStep",
    "EnvWrapper",
]
