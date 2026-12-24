"""Unified environment factory assembling domain adapters and standard pure-JAX wrapper stacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from envs.brax_envs import make_brax
from envs.environment import AutoResetWrapper, CachedAutoResetWrapper, Env
from envs.gymnax_envs import make_gymnax
from envs.wrappers import ClipAction, JaxAddTime, LogWrapper, NormalizeObservation, NormalizeReward

EnvDomain = Literal["gymnax", "brax"]


@dataclass(frozen=True)
class EnvConfig:
    """Declarative specification for constructing a wrapped pure-JAX environment."""

    domain: EnvDomain = "gymnax"
    env_name: str = "CartPole-v1"
    backend: str = "mjx"
    episode_length: int = 1000
    action_repeat: int = 1
    cache_reset: bool = False
    clip_action: bool = False
    normalize_obs: bool = False
    normalize_reward: bool = False
    add_time: bool = False


def make_env(env_config: EnvConfig, gamma: float = 0.99) -> Env:
    """Build a wrapped Env for the configured domain (extensible to Atari and other domains)."""
    match env_config.domain:
        case "brax":
            base_env: Env = make_brax(
                env_name=env_config.env_name,
                backend=env_config.backend,
                episode_length=env_config.episode_length,
                action_repeat=env_config.action_repeat,
            )
        case "gymnax":
            base_env = make_gymnax(env_config.env_name)
        case _:
            raise ValueError(f"Unsupported environment domain: {env_config.domain!r}.")

    env: Env = CachedAutoResetWrapper(base_env) if env_config.cache_reset else AutoResetWrapper(base_env)
    env = LogWrapper(env)
    if env_config.clip_action and base_env.has_continuous_action_space:
        env = ClipAction(env, low=base_env.action_low, high=base_env.action_high)
    if env_config.normalize_obs:
        env = NormalizeObservation(env)
    if env_config.normalize_reward:
        env = NormalizeReward(env, gamma=gamma)
    if env_config.add_time:
        env = JaxAddTime(env, time_limit=getattr(base_env, "episode_length", env_config.episode_length))
    return env


__all__ = ["EnvConfig", "EnvDomain", "make_env"]
