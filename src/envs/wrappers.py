"""Pure-JAX environment wrappers ported from jax_reference for logging, clipping, and normalization."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from envs.environment import Env, EnvReset, EnvStep, EnvWrapper
from envs.running_stats import EMAState, RunningStats, WelfordState


@struct.dataclass
class LogEnvState[InnerStateT]:
    """Episode return, length, and step counters carried by LogWrapper."""

    env_state: InnerStateT
    episode_returns: jax.Array
    episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    returned_episode_lengths: jax.Array
    timestep: jax.Array


class LogWrapper[ObsT, StateT, ActT, ParamsT](EnvWrapper[ObsT, LogEnvState[StateT], ActT, ParamsT]):
    """Track unnormalized episode returns and lengths across episode boundaries."""

    def reset(self, key: jax.Array, params: Any = None) -> EnvReset[ObsT, LogEnvState[StateT]]:
        """Reset inner env and zero episode logging accumulators."""
        reset_result = self._env.reset(key, params)
        log_state = LogEnvState(
            env_state=reset_result.state,
            episode_returns=jnp.asarray(0.0, dtype=jnp.float32),
            episode_lengths=jnp.asarray(0, dtype=jnp.int32),
            returned_episode_returns=jnp.asarray(0.0, dtype=jnp.float32),
            returned_episode_lengths=jnp.asarray(0, dtype=jnp.int32),
            timestep=jnp.asarray(0, dtype=jnp.int32),
        )
        return EnvReset(observation=reset_result.observation, state=log_state)

    def step(
        self,
        key: jax.Array,
        state: LogEnvState[StateT],
        action: ActT,
        params: Any = None,
    ) -> EnvStep[ObsT, LogEnvState[StateT]]:
        """Accumulate raw episode returns and publish completed episode stats in info."""
        step_result = self._env.step(key, state.env_state, action, params)
        episode_done = step_result.terminated | step_result.truncated
        new_episode_return = state.episode_returns + jnp.asarray(step_result.reward, dtype=jnp.float32)
        new_episode_length = state.episode_lengths + jnp.int32(1)
        new_log_state = LogEnvState(
            env_state=step_result.state,
            episode_returns=jnp.where(episode_done, jnp.float32(0.0), new_episode_return),
            episode_lengths=jnp.where(episode_done, jnp.int32(0), new_episode_length),
            returned_episode_returns=jnp.where(episode_done, new_episode_return, state.returned_episode_returns),
            returned_episode_lengths=jnp.where(episode_done, new_episode_length, state.returned_episode_lengths),
            timestep=state.timestep + jnp.int32(1),
        )
        info = {
            **step_result.info,
            "returned_episode_returns": new_log_state.returned_episode_returns,
            "returned_episode_lengths": new_log_state.returned_episode_lengths,
            "timestep": new_log_state.timestep,
            "returned_episode": episode_done,
        }
        return EnvStep(
            observation=step_result.observation,
            state=new_log_state,
            reward=step_result.reward,
            terminated=step_result.terminated,
            truncated=step_result.truncated,
            info=info,
        )


@struct.dataclass
class NormalizeObsEnvState[InnerStateT]:
    """Running observation statistics paired with the wrapped environment state."""

    stats: WelfordState | EMAState
    env_state: InnerStateT


class NormalizeObservation[StateT, ActT, ParamsT](EnvWrapper[jax.Array, NormalizeObsEnvState[StateT], ActT, ParamsT]):
    """Standardize observations online using running mean and variance."""

    def __init__(self, env: Env, estimator: str = "welford", ema_alpha: float = 0.01) -> None:
        """Initialize the running statistics tracker for observations."""
        super().__init__(env)
        self._running_stats = RunningStats.create(estimator, alpha=ema_alpha)

    def _normalize(self, observation: jax.Array, stats: WelfordState | EMAState) -> jax.Array:
        return (observation - stats.mean) / jnp.sqrt(stats.var + 1e-8)

    def reset(self, key: jax.Array, params: Any = None) -> EnvReset[jax.Array, NormalizeObsEnvState[StateT]]:
        """Reset inner env and initialize running observation statistics."""
        reset_result = self._env.reset(key, params)
        stats = self._running_stats.update(
            self._running_stats.init(reset_result.observation.shape), reset_result.observation
        )
        return EnvReset(
            observation=self._normalize(reset_result.observation, stats),
            state=NormalizeObsEnvState(stats=stats, env_state=reset_result.state),
        )

    def step(
        self,
        key: jax.Array,
        state: NormalizeObsEnvState[StateT],
        action: ActT,
        params: Any = None,
    ) -> EnvStep[jax.Array, NormalizeObsEnvState[StateT]]:
        """Update running observation statistics and normalize both observation and true_next_obs."""
        step_result = self._env.step(key, state.env_state, action, params)
        stats = self._running_stats.update(state.stats, step_result.observation)
        info = step_result.info
        if "true_next_obs" in info:
            info = {**info, "true_next_obs": self._normalize(info["true_next_obs"], stats)}
        return EnvStep(
            observation=self._normalize(step_result.observation, stats),
            state=NormalizeObsEnvState(stats=stats, env_state=step_result.state),
            reward=step_result.reward,
            terminated=step_result.terminated,
            truncated=step_result.truncated,
            info=info,
        )


@struct.dataclass
class NormalizeRewEnvState[InnerStateT]:
    """Running discounted-return statistics paired with the wrapped environment state."""

    stats: WelfordState | EMAState
    reward_trace: jax.Array
    env_state: InnerStateT


class NormalizeReward[ObsT, StateT, ActT, ParamsT](EnvWrapper[ObsT, NormalizeRewEnvState[StateT], ActT, ParamsT]):
    """Scale rewards by the running standard deviation of discounted returns."""

    def __init__(self, env: Env, gamma: float, estimator: str = "welford", ema_alpha: float = 0.01) -> None:
        """Initialize the discounted-return variance tracker."""
        super().__init__(env)
        self.gamma = gamma
        self._running_stats = RunningStats.create(estimator, alpha=ema_alpha)

    def reset(self, key: jax.Array, params: Any = None) -> EnvReset[ObsT, NormalizeRewEnvState[StateT]]:
        """Reset inner env and zero the discounted return trace."""
        reset_result = self._env.reset(key, params)
        stats = self._running_stats.init(shape=(1,))
        return EnvReset(
            observation=reset_result.observation,
            state=NormalizeRewEnvState(
                stats=stats,
                reward_trace=jnp.zeros((1,), dtype=jnp.float32),
                env_state=reset_result.state,
            ),
        )

    def step(
        self,
        key: jax.Array,
        state: NormalizeRewEnvState[StateT],
        action: ActT,
        params: Any = None,
    ) -> EnvStep[ObsT, NormalizeRewEnvState[StateT]]:
        """Update discounted return variance and divide step reward by its standard deviation."""
        step_result = self._env.step(key, state.env_state, action, params)
        done = step_result.terminated | step_result.truncated
        reward_trace = state.reward_trace * self.gamma * (1.0 - done.astype(jnp.float32)) + step_result.reward
        stats = self._running_stats.update(state.stats, reward_trace)
        scaled_reward = (step_result.reward / jnp.sqrt(stats.var + 1e-8)).reshape(jnp.shape(step_result.reward))
        return EnvStep(
            observation=step_result.observation,
            state=NormalizeRewEnvState(stats=stats, reward_trace=reward_trace, env_state=step_result.state),
            reward=scaled_reward,
            terminated=step_result.terminated,
            truncated=step_result.truncated,
            info=step_result.info,
        )


class ClipAction[ObsT, StateT, ActT, ParamsT](EnvWrapper[ObsT, StateT, ActT, ParamsT]):
    """Clip continuous actions to [low, high] before forwarding to the inner environment."""

    def __init__(self, env: Env, low: jax.Array | float = -1.0, high: jax.Array | float = 1.0) -> None:
        """Store action bounds for clipping."""
        super().__init__(env)
        self.low = low
        self.high = high

    def step(self, key: jax.Array, state: StateT, action: ActT, params: Any = None) -> EnvStep[ObsT, StateT]:
        """Clip action into [low, high] and step the wrapped environment."""
        return self._env.step(key, state, jnp.clip(action, self.low, self.high), params)


@struct.dataclass
class AddTimeState[InnerStateT]:
    """Episode step counter paired with the wrapped environment state."""

    env_state: InnerStateT
    episode_time: jax.Array


class JaxAddTime[StateT, ActT, ParamsT](EnvWrapper[jax.Array, AddTimeState[StateT], ActT, ParamsT]):
    """Append normalized episode time in [-0.5, 0.5] to flat observations."""

    def __init__(self, env: Env, time_limit: int) -> None:
        """Extend observation_shape by one scalar time feature."""
        super().__init__(env)
        self.time_limit = time_limit
        assert len(env.observation_shape) == 1, "JaxAddTime requires 1D observations."
        self.observation_shape = (env.observation_shape[0] + 1,)

    def _append_time(self, observation: jax.Array, episode_time: jax.Array) -> jax.Array:
        normalized_time = (episode_time / self.time_limit) - 0.5
        return jnp.concatenate([observation, jnp.asarray([normalized_time], dtype=observation.dtype)], axis=-1)

    def reset(self, key: jax.Array, params: Any = None) -> EnvReset[jax.Array, AddTimeState[StateT]]:
        """Reset inner env and append initial time feature."""
        reset_result = self._env.reset(key, params)
        episode_time = jnp.asarray(0.0, dtype=jnp.float32)
        return EnvReset(
            observation=self._append_time(reset_result.observation, episode_time),
            state=AddTimeState(env_state=reset_result.state, episode_time=episode_time),
        )

    def step(
        self,
        key: jax.Array,
        state: AddTimeState[StateT],
        action: ActT,
        params: Any = None,
    ) -> EnvStep[jax.Array, AddTimeState[StateT]]:
        """Advance episode time and append it to observation and true_next_obs."""
        step_result = self._env.step(key, state.env_state, action, params)
        done = step_result.terminated | step_result.truncated
        info = step_result.info
        if "true_next_obs" in info:
            info = {**info, "true_next_obs": self._append_time(info["true_next_obs"], state.episode_time)}
        next_time = jnp.where(done, jnp.float32(0.0), state.episode_time + jnp.float32(1.0))
        return EnvStep(
            observation=self._append_time(step_result.observation, next_time),
            state=AddTimeState(env_state=step_result.state, episode_time=next_time),
            reward=step_result.reward,
            terminated=step_result.terminated,
            truncated=step_result.truncated,
            info=info,
        )


__all__ = [
    "AddTimeState",
    "ClipAction",
    "JaxAddTime",
    "LogEnvState",
    "LogWrapper",
    "NormalizeObsEnvState",
    "NormalizeObservation",
    "NormalizeRewEnvState",
    "NormalizeReward",
]
