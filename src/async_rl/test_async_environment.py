"""GPU tests for AsyncEnvironment in async_environment.py."""

from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp

from async_rl.async_environment import AsyncEnvironment


def test_async_environment_tick_rates_and_dt_on_gpu() -> None:
    """AsyncEnvironment handles 1:1 Gymnax parity, dt=0, integer rational tick rates, and multi-step ticks on GPU."""
    assert any(device.platform == "gpu" for device in jax.devices())
    reset_key, step_key = jax.random.split(jax.random.key(0))

    # 1. Default 1:1 tick rates and default dt=1 match bare Gymnax bit-for-bit on discrete and continuous envs.
    for env_name, sample_act in (("CartPole-v1", jnp.int32(0)), ("Pendulum-v1", jnp.zeros((1,), dtype=jnp.float32))):
        raw_env, env_params = gymnax.make(env_name)
        sync_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=1)
        raw_obs, raw_state = raw_env.reset(reset_key, env_params)
        async_obs, async_state = sync_env.reset(reset_key, env_params)
        assert jnp.allclose(raw_obs, async_obs)

        action = raw_env.action_space(env_params).sample(step_key)
        raw_next, _, raw_reward, raw_done, _ = raw_env.step(step_key, raw_state, action, env_params)
        async_next, next_state, async_reward, async_done, async_info = jax.jit(
            lambda key, env_st, act: sync_env.step(key, env_st, act, env_params)
        )(step_key, async_state, action)
        assert jnp.allclose(raw_next, async_next)
        assert jnp.allclose(raw_reward, async_reward)
        assert bool(raw_done) == bool(async_done)
        assert bool(async_info["obs_ready"]) is True
        assert int(async_info["env_steps_elapsed"]) == 1
        assert int(next_state.time) == 1

        # 2. Explicit dt=0 leaves time unchanged and sets obs_ready=False.
        zero_obs, zero_state, zero_rew, zero_done, zero_info = jax.jit(
            lambda key, env_st, act: sync_env.step(key, env_st, act, env_params, dt=0)
        )(step_key, async_state, sample_act)
        assert jnp.allclose(zero_obs, async_obs)
        assert int(zero_state.time) == 0
        assert float(zero_rew) == 0.0
        assert bool(zero_done) is False
        assert bool(zero_info["obs_ready"]) is False
        assert int(zero_info["env_steps_elapsed"]) == 0

        # 3. Faster agent (environment_tick_rate=1, agent_tick_rate=10) sets obs_ready=True only on tick 10.
        slow_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=10)
        _, slow_state = slow_env.reset(reset_key, env_params)
        step_one = jax.jit(lambda key, env_st, act: slow_env.step(key, env_st, act, env_params, dt=1))
        for tick_index in range(1, 11):
            tick_key = jax.random.fold_in(step_key, tick_index)
            obs_tick, slow_state, reward_tick, done_tick, info_tick = step_one(tick_key, slow_state, sample_act)
            assert bool(info_tick["obs_ready"]) is (tick_index == 10)
            if tick_index < 10:
                assert jnp.allclose(obs_tick, async_obs)
                assert float(reward_tick) == 0.0
                assert bool(done_tick) is False

        boundary_key = jax.random.fold_in(step_key, 10)
        expected_obs, _, expected_rew, expected_done, _ = raw_env.step(boundary_key, raw_state, sample_act, env_params)
        assert jnp.allclose(obs_tick, expected_obs)
        assert jnp.allclose(reward_tick, expected_rew)
        assert bool(done_tick) == bool(expected_done)

    # 4. Faster environment (environment_tick_rate=3, agent_tick_rate=1) executes 3 env steps per 1 agent tick.
    raw_env, env_params = gymnax.make("CartPole-v1")
    fast_env = AsyncEnvironment(raw_env, environment_tick_rate=3, agent_tick_rate=1)
    _, fast_state = fast_env.reset(reset_key, env_params)
    _, _, _, _, fast_info = jax.jit(lambda k, s, a: fast_env.step(k, s, a, env_params, dt=1))(
        step_key, fast_state, jnp.int32(0)
    )
    assert bool(fast_info["obs_ready"]) is True
    assert int(fast_info["env_steps_elapsed"]) == 3

    # 5. Exact rational ratio (2/3) steps the environment exactly 2 times every 3 ticks with zero floats.
    rational_env = AsyncEnvironment(raw_env, environment_tick_rate=2, agent_tick_rate=3)
    _, rat_state = rational_env.reset(reset_key, env_params)
    step_rat = jax.jit(lambda k, s, a: rational_env.step(k, s, a, env_params, dt=1))
    elapsed_counts = []
    for tick_index in range(1, 7):
        _, rat_state, _, _, rat_info = step_rat(jax.random.fold_in(step_key, tick_index), rat_state, jnp.int32(0))
        elapsed_counts.append(int(rat_info["env_steps_elapsed"]))
    assert elapsed_counts == [0, 1, 1, 0, 1, 1]


if __name__ == "__main__":
    test_async_environment_tick_rates_and_dt_on_gpu()
