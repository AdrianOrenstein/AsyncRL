from __future__ import annotations

import importlib
import importlib.util
import sys

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algs.ppo.ppo_observe_update import ObserveUpdatePPO
from async_rl.async_environment import AsyncEnvironment
from envs.environment import AutoResetWrapper, CachedAutoResetWrapper
from envs.factory import EnvConfig, make_env
from envs.gymnax_envs import make_gymnax
from envs.running_stats import WelfordEstimator
from envs.wrappers import JaxAddTime


def test_unified_env_gymnax_and_brax_on_gpu() -> None:
    """Unified make_env works for Gymnax, MinAtar, and Brax on GPU alongside AsyncEnvironment on Gymnax."""
    assert any(device.platform == "gpu" for device in jax.devices())

    # 1. Gymnax through make_env preserves terminated/truncated split and unnormalized logging.
    cartpole = make_env(EnvConfig(domain="gymnax", env_name="CartPole-v1"), gamma=0.99)
    assert cartpole.observation_shape == (4,)
    assert cartpole.action_dim == 2
    assert cartpole.has_continuous_action_space is False

    reset_res = cartpole.reset(jax.random.key(0))
    assert reset_res.observation.shape == (4,)
    step_res = jax.jit(lambda k, st, act: cartpole.step(k, st, act))(
        jax.random.key(1), reset_res.state, jnp.int32(0)
    )
    assert "true_next_obs" in step_res.info
    assert "returned_episode_returns" in step_res.info

    # 2. Continuous Gymnax and optional Brax through make_env support clipping and normalization on GPU.
    pendulum_env = make_env(
        EnvConfig(
            domain="gymnax",
            env_name="Pendulum-v1",
            clip_action=True,
            normalize_obs=True,
            normalize_reward=True,
        ),
        gamma=0.99,
    )
    assert pendulum_env.has_continuous_action_space is True
    assert pendulum_env.action_dim == 1
    pend_reset = jax.jit(pendulum_env.reset)(jax.random.key(10))
    pend_step = jax.jit(pendulum_env.step)(jax.random.key(11), pend_reset.state, jnp.asarray([5.0], dtype=jnp.float32))
    assert pend_step.observation.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(pend_step.observation)))

    if importlib.util.find_spec("brax") is not None:
        brax_cfg = EnvConfig(
            domain="brax",
            env_name="ant",
            backend="mjx",
            episode_length=100,
            clip_action=True,
            normalize_obs=True,
            normalize_reward=True,
        )
        ant_env = make_env(brax_cfg, gamma=0.99)
        assert ant_env.has_continuous_action_space is True
        assert ant_env.action_dim == 8
        assert ant_env.observation_shape == (27,)
        ant_reset = jax.jit(ant_env.reset)(jax.random.key(2))
        ant_step = jax.jit(ant_env.step)(jax.random.key(3), ant_reset.state, jnp.zeros((8,), dtype=jnp.float32))
        assert ant_step.observation.shape == (27,)
        assert bool(jnp.all(jnp.isfinite(ant_step.observation)))

    # 3. Importing envs and building Gymnax environments succeeds when brax is absent.
    saved_modules = {
        name: sys.modules[name]
        for name in list(sys.modules)
        if name in ("envs", "envs.factory", "envs.brax_envs") or name == "brax" or name.startswith("brax.")
    }
    try:
        for name in ("envs", "envs.factory", "envs.brax_envs"):
            sys.modules.pop(name, None)
        for name in [key for key in sys.modules if key == "brax" or key.startswith("brax.")]:
            sys.modules[name] = None  # type: ignore[assignment]
        sys.modules["brax"] = None  # type: ignore[assignment]
        reloaded_envs = importlib.import_module("envs.factory")
        gymnax_only = reloaded_envs.make_env(reloaded_envs.EnvConfig(domain="gymnax", env_name="CartPole-v1"))
        assert gymnax_only.action_dim == 2
        with pytest.raises(ModuleNotFoundError):
            reloaded_envs.make_env(reloaded_envs.EnvConfig(domain="brax", env_name="ant"))
    finally:
        for name in ("envs", "envs.factory", "envs.brax_envs", "brax"):
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def test_minatar_with_async_environment_and_observe_update_ppo_on_gpu() -> None:
    """ObserveUpdatePPO runs cleanly with AsyncEnvironment on Breakout-MinAtar on GPU."""
    assert any(device.platform == "gpu" for device in jax.devices())
    raw_minatar, minatar_params = gymnax.make("Breakout-MinAtar")
    async_env = AsyncEnvironment(
        raw_minatar,
        env_config=minatar_params,
        rng_key=jax.random.key(0),
        default_action=0,
        ticks_per_step=2,
    )
    obs, async_env = async_env.reset()
    agent = ObserveUpdatePPO.init(
        raw_minatar.num_actions,
        obs,
        jax.random.key(1),
        rollout_steps=8,
        num_mini_batch=2,
        epochs=2,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=4,
    )
    agent, action, _ = agent.step(obs)
    step_agent = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))
    step_env = jax.jit(lambda ev, act: ev.step(act))
    for _ in range(20):
        obs, async_env, reward, done, info = step_env(async_env, action)
        agent, action, _ = step_agent(agent, obs, reward, done, info)
    assert action.shape == ()
    assert bool(jnp.all(jnp.isfinite(obs)))


def test_jax_add_time_cached_reset_bank_and_int_welford_on_gpu() -> None:
    """JaxAddTime stamps post-step time consistently, CachedAutoResetWrapper varies resets, and Welford uses int count.

    Verify JaxAddTime wrapping AutoResetWrapper stamps (1 / time_limit) - 0.5 on observation and true_next_obs.
    Verify CachedAutoResetWrapper(bank_size=16) emits multiple distinct reset states across repeated done steps.
    Verify WelfordEstimator stores an integer sample count across init and update calls.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    base_cartpole = make_gymnax("CartPole-v1")

    # 1. JaxAddTime stamps post-step normalized time onto both observation and info["true_next_obs"].
    time_limit = 500
    timed_env = JaxAddTime(AutoResetWrapper(base_cartpole), time_limit=time_limit)
    timed_reset = timed_env.reset(jax.random.key(0))
    assert bool(jnp.isclose(timed_reset.observation[-1], -0.5))
    timed_step = jax.jit(timed_env.step)(jax.random.key(1), timed_reset.state, jnp.int32(0))
    assert not bool(timed_step.terminated | timed_step.truncated)
    expected_time = (1.0 / time_limit) - 0.5
    assert bool(jnp.isclose(timed_step.observation[-1], expected_time))
    assert bool(jnp.isclose(timed_step.info["true_next_obs"][-1], expected_time))

    # 2. CachedAutoResetWrapper(bank_size=16) produces multiple distinct reset states across episodes.
    cached_env = CachedAutoResetWrapper(base_cartpole, bank_size=16)
    cached_reset = cached_env.reset(jax.random.key(2))

    def _roll_step(state, step_key):
        res = cached_env.step(step_key, state, jnp.int32(0))
        return res.state, (res.terminated | res.truncated, res.observation)

    _, (done_mask, next_obs_seq) = jax.jit(
        lambda st, keys: jax.lax.scan(_roll_step, st, keys)
    )(cached_reset.state, jax.random.split(jax.random.key(3), 240))
    reset_observations = np.asarray(next_obs_seq)[np.asarray(done_mask)]
    assert reset_observations.shape[0] >= 8
    assert np.unique(np.round(reset_observations, decimals=6), axis=0).shape[0] > 1

    # 3. WelfordEstimator stores an integer sample counter across init and updates.
    welford_state = WelfordEstimator.init((4,))
    assert jnp.issubdtype(welford_state.count.dtype, jnp.integer)
    welford_state = WelfordEstimator.update(welford_state, jnp.ones((4,), dtype=jnp.float32))
    welford_state = WelfordEstimator.update(welford_state, jnp.full((4,), 3.0, dtype=jnp.float32))
    assert jnp.issubdtype(welford_state.count.dtype, jnp.integer)
    assert int(welford_state.count) == 2


if __name__ == "__main__":
    test_unified_env_gymnax_and_brax_on_gpu()
    test_minatar_with_async_environment_and_observe_update_ppo_on_gpu()
    test_jax_add_time_cached_reset_bank_and_int_welford_on_gpu()
