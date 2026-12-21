"""GPU tests for AsyncEnvironment in async_environment.py."""

from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp

from async_rl.async_environment import AsyncEnvironment


def test_async_environment_tick_boundaries_and_busy_action() -> None:
    """AsyncEnvironment matches Gymnax at rate 1 and executes busy_action on obs_ready boundaries."""
    assert any(device.platform == "gpu" for device in jax.devices())
    reset_key, step_key = jax.random.split(jax.random.key(0))

    # Discrete and continuous environments match bare Gymnax on sync steps and execute busy_action on None.
    for env_name, busy_action in (("CartPole-v1", 0), ("Pendulum-v1", jnp.zeros((1,), dtype=jnp.float32))):
        raw_env, env_params = gymnax.make(env_name)
        sync_env = AsyncEnvironment(raw_env, busy_action=busy_action, environment_step_per_ticks=1)
        raw_observation, raw_state = raw_env.reset(reset_key, env_params)
        async_observation, async_state = sync_env.reset(reset_key, env_params)
        assert jnp.allclose(raw_observation, async_observation)

        action = raw_env.action_space(env_params).sample(step_key)
        raw_next, _, raw_reward, raw_done, _ = raw_env.step(step_key, raw_state, action, env_params)
        async_next, _, async_reward, async_done, async_info = jax.jit(
            lambda key, environment_state, chosen_action: sync_env.step(key, environment_state, chosen_action, env_params)
        )(step_key, async_state, action)
        assert jnp.allclose(raw_next, async_next)
        assert jnp.allclose(raw_reward, async_reward)
        assert bool(raw_done) == bool(async_done)
        assert bool(async_info["obs_ready"]) is True

        # Multi-tick stepping keeps obs_ready=False until tick 10, then executes busy_action when action is None.
        slow_env = AsyncEnvironment(raw_env, busy_action=busy_action, environment_step_per_ticks=10)
        _, slow_state = slow_env.reset(reset_key, env_params)
        step_busy = jax.jit(lambda key, environment_state: slow_env.step(key, environment_state, None, env_params, dt=1))
        for tick_index in range(1, 11):
            tick_key = jax.random.fold_in(step_key, tick_index)
            obs_tick, slow_state, reward_tick, done_tick, info_tick = step_busy(tick_key, slow_state)
            assert bool(info_tick["obs_ready"]) is (tick_index == 10)
            if tick_index < 10:
                assert jnp.allclose(obs_tick, async_observation)
                assert float(reward_tick) == 0.0
                assert bool(done_tick) is False

        boundary_key = jax.random.fold_in(step_key, 10)
        busy_obs, _, busy_reward, busy_done, _ = raw_env.step(boundary_key, raw_state, busy_action, env_params)
        assert jnp.allclose(obs_tick, busy_obs)
        assert jnp.allclose(reward_tick, busy_reward)
        assert bool(done_tick) == bool(busy_done)


if __name__ == "__main__":
    test_async_environment_tick_boundaries_and_busy_action()
