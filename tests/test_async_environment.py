from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp
import pytest
from async_rl.async_environment import AsyncEnvironment


def _assert_tree_equal(actual_tree: object, expected_tree: object) -> None:
    """Assert that every leaf in two JAX PyTrees matches exactly."""
    actual_leaves, actual_treedef = jax.tree.flatten(actual_tree)
    expected_leaves, expected_treedef = jax.tree.flatten(expected_tree)
    assert actual_treedef == expected_treedef
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
        assert jnp.array_equal(jnp.asarray(actual_leaf), jnp.asarray(expected_leaf))


def _assert_rng_keys_equal(actual_rng_key: jax.Array, expected_rng_key: jax.Array) -> None:
    """Assert that two typed JAX PRNG keys carry identical underlying key data."""
    assert jnp.array_equal(jax.random.key_data(actual_rng_key), jax.random.key_data(expected_rng_key))


def test_default_sync_parity_and_validation_on_gpu() -> None:
    """Default AsyncEnvironment matches bare Gymnax synchronously without a separate state object.

    Construct AsyncEnvironment with stored env_config and rng_key for discrete CartPole-v1 and continuous Pendulum-v1.
    Reset and step under jax.jit returning the updated AsyncEnvironment PyTree directly.
    Verify exact parity against bare Gymnax on observation, reward, done, time, obs_ready, and act_ready.
    Verify invalid arguments raise ValueError and non-synchronous defaults without default_action emit UserWarning.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    env_rng_key = jax.random.key(0)
    action_rng_key = jax.random.key(1)
    after_reset_rng_key, raw_reset_rng_key = jax.random.split(env_rng_key)
    _, raw_first_step_rng_key = jax.random.split(after_reset_rng_key)

    # Default synchronous construction matches bare Gymnax on discrete and continuous environments.
    for env_name in ("CartPole-v1", "Pendulum-v1"):
        raw_env, env_config = gymnax.make(env_name)
        sync_env = AsyncEnvironment(raw_env, env_config=env_config, rng_key=env_rng_key)
        raw_observation, raw_state = raw_env.reset(raw_reset_rng_key, env_config)
        async_observation, sync_env = sync_env.reset()
        assert jnp.allclose(raw_observation, async_observation)

        chosen_action = raw_env.action_space(env_config).sample(action_rng_key)
        raw_next_observation, _, raw_reward, raw_done, _ = raw_env.step(
            raw_first_step_rng_key, raw_state, chosen_action, env_config
        )
        async_next_observation, next_env, async_reward, async_done, async_info = jax.jit(
            lambda current_env, step_action: current_env.step(step_action)
        )(sync_env, chosen_action)
        assert jnp.allclose(raw_next_observation, async_next_observation)
        assert jnp.allclose(raw_reward, async_reward)
        assert bool(raw_done) == bool(async_done)
        assert bool(async_info["obs_ready"]) is True
        assert bool(async_info["act_ready"]) is True
        assert "new_observation" not in async_info
        assert int(async_info["time"]) == 1
        assert int(next_env._buffer.time) == 1

    # Invalid constructor, reset, and step arguments raise immediately.
    cartpole, cartpole_config = gymnax.make("CartPole-v1")
    with pytest.raises(ValueError, match="ticks_per_step must be positive"):
        AsyncEnvironment(cartpole, ticks_per_step=0)
    with pytest.raises(ValueError, match="step_duration must not be negative"):
        AsyncEnvironment(cartpole, step_duration=-1)
    with pytest.raises(ValueError, match="step_duration must not exceed ticks_per_step"):
        AsyncEnvironment(cartpole, ticks_per_step=1, step_duration=2)
    with pytest.raises(ValueError, match="default_action"):
        AsyncEnvironment(cartpole, default_action="hold")
    with pytest.warns(UserWarning, match="default_action is None"):
        AsyncEnvironment(cartpole, ticks_per_step=2)

    unseeded_env = AsyncEnvironment(cartpole, env_config=cartpole_config)
    with pytest.raises(ValueError, match="rng_key"):
        unseeded_env.reset()
    with pytest.raises(RuntimeError, match="reset"):
        unseeded_env.step(jnp.int32(0))

    _, seeded_env = unseeded_env.reset(rng_key=env_rng_key)
    with pytest.raises(ValueError, match="dt must be non-negative"):
        seeded_env.step(jnp.int32(0), dt=-1)


def test_default_action_none_allows_single_tick_and_rejects_multi_tick_on_gpu() -> None:
    """AsyncEnvironment with default_action=None allows dt=1 for ticks_per_step > 1 and raises ValueError on dt > 1.

    Wrap CartPole-v1 and Pendulum-v1 with ticks_per_step=10 and default_action=None.
    Advance ten single ticks and verify the wrapped environment steps only on tick ten and matches bare Gymnax.
    Advance three idle ticks and verify the last observation, reward, done flag, and RNG key repeat unchanged.
    Verify calling step with dt > 1 raises ValueError when default_action is None.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    env_rng_key = jax.random.key(0)
    after_reset_rng_key, raw_reset_rng_key = jax.random.split(env_rng_key)
    _, raw_first_step_rng_key = jax.random.split(after_reset_rng_key)

    for env_name, sample_action in (
        ("CartPole-v1", jnp.int32(0)),
        ("Pendulum-v1", jnp.zeros((1,), dtype=jnp.float32)),
    ):
        raw_env, env_config = gymnax.make(env_name)
        with pytest.warns(UserWarning, match="default_action is None"):
            slow_env = AsyncEnvironment(raw_env, env_config=env_config, rng_key=env_rng_key, ticks_per_step=10)
        _, raw_state = raw_env.reset(raw_reset_rng_key, env_config)
        _, slow_env = slow_env.reset()
        step_one = jax.jit(lambda current_env, step_action: current_env.step(step_action))

        # Single-tick stepping triggers the wrapped environment on tick ten and matches bare Gymnax.
        for tick_index in range(1, 11):
            observation_tick, slow_env, reward_tick, done_tick, info_tick = step_one(slow_env, sample_action)
            assert bool(info_tick["obs_ready"]) is (tick_index == 10)
            assert bool(info_tick["act_ready"]) is (tick_index == 9)
            assert "new_observation" not in info_tick

        expected_observation, _, expected_reward, expected_done, _ = raw_env.step(
            raw_first_step_rng_key, raw_state, sample_action, env_config
        )
        assert jnp.allclose(observation_tick, expected_observation)
        assert jnp.allclose(reward_tick, expected_reward)
        assert bool(done_tick) == bool(expected_done)

        # Idle ticks after tick ten repeat the last transition and keep rng_key unchanged.
        rng_key_after_step = slow_env.rng_key
        for tick_index in range(11, 14):
            repeated_observation, slow_env, repeated_reward, repeated_done, repeated_info = step_one(
                slow_env, sample_action
            )
            assert int(slow_env._buffer.time) == tick_index
            assert int(repeated_info["time"]) == tick_index
            assert bool(repeated_info["obs_ready"]) is False
            assert bool(repeated_info["act_ready"]) is False
            assert "new_observation" not in repeated_info
            assert jnp.allclose(repeated_observation, expected_observation)
            assert jnp.allclose(repeated_reward, expected_reward)
            assert bool(repeated_done) == bool(expected_done)
            _assert_rng_keys_equal(slow_env.rng_key, rng_key_after_step)

        # Multi-tick stepping succeeds when no step starts unbuffered and raises when a step starts unbuffered.
        _, slow_env, _, _, multi_tick_info = slow_env.step(sample_action, dt=2)
        assert int(slow_env._buffer.time) == 15
        assert bool(multi_tick_info["obs_ready"]) is False
        with pytest.raises(ValueError, match="default_action must be set"):
            slow_env.step(sample_action, dt=16)


def test_explicit_default_action_on_acrobot_matches_tick_by_tick_on_gpu() -> None:
    """Explicit default_action=1 on Acrobot-v1 applies zero torque on missed steps and action on the final step.

    Wrap Acrobot-v1 with ticks_per_step=3 and default_action=1 (zero torque).
    Execute one boundary step with action 2 (positive torque), then jump nine ticks with action 0 (negative torque).
    Compare against a tick-by-tick reference supplying action 2 on tick three, action 1 on ticks six and nine, and action 0 on tick twelve.
    Verify exact parity in observation, inner environment state, reward, done flag, and RNG key, and verify divergence from repeating action 2.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    acrobot, acrobot_config = gymnax.make("Acrobot-v1")
    env_rng_key = jax.random.key(4)
    ticks_per_step = 3

    chunked_env = AsyncEnvironment(
        acrobot,
        env_config=acrobot_config,
        rng_key=env_rng_key,
        default_action=1,
        ticks_per_step=ticks_per_step,
    )
    with pytest.warns(UserWarning, match="default_action is None"):
        tick_env = AsyncEnvironment(
            acrobot,
            env_config=acrobot_config,
            rng_key=env_rng_key,
            ticks_per_step=ticks_per_step,
        )
    repeat_env = AsyncEnvironment(
        acrobot,
        env_config=acrobot_config,
        rng_key=env_rng_key,
        default_action="repeat_last",
        ticks_per_step=ticks_per_step,
    )

    # Chunked stepping with default_action=1 executes action 2, then missed steps with 1, then final step with 0.
    _, chunked_env = chunked_env.reset()
    _, chunked_env, _, _, _ = chunked_env.step(jnp.int32(2), dt=ticks_per_step)
    chunked_observation, chunked_env, chunked_reward, chunked_done, chunked_info = chunked_env.step(
        jnp.int32(0), dt=3 * ticks_per_step
    )

    # Tick-by-tick reference applies action 2 for step one, zero torque (1) for missed steps two and three, and 0 for step four.
    _, tick_env = tick_env.reset()
    for scheduled_action in (2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0):
        tick_observation, tick_env, tick_reward, tick_done, _ = tick_env.step(jnp.int32(scheduled_action), dt=1)

    assert int(chunked_env._buffer.time) == int(tick_env._buffer.time) == 12
    assert bool(chunked_info["obs_ready"]) is True
    assert "new_observation" not in chunked_info
    assert jnp.allclose(chunked_observation, tick_observation)
    assert jnp.allclose(chunked_reward, tick_reward)
    assert bool(chunked_done) == bool(tick_done)
    _assert_tree_equal(chunked_env._buffer.environment_state, tick_env._buffer.environment_state)
    _assert_rng_keys_equal(chunked_env.rng_key, tick_env.rng_key)

    # Repeating last action (2) on missed steps produces a distinct physical trajectory from zero torque (1).
    _, repeat_env = repeat_env.reset()
    _, repeat_env, _, _, _ = repeat_env.step(jnp.int32(2), dt=ticks_per_step)
    repeat_observation, _, _, _, _ = repeat_env.step(jnp.int32(0), dt=3 * ticks_per_step)
    assert not bool(jnp.allclose(chunked_observation, repeat_observation))


def test_repeat_last_default_action_on_cartpole_matches_tick_by_tick_on_gpu() -> None:
    """default_action='repeat_last' on CartPole-v1 repeats the previous action on missed steps and applies action on the final step."""
    assert any(device.platform == "gpu" for device in jax.devices())
    cartpole, cartpole_config = gymnax.make("CartPole-v1")
    env_rng_key = jax.random.key(7)
    ticks_per_step = 3

    repeat_env = AsyncEnvironment(
        cartpole,
        env_config=cartpole_config,
        rng_key=env_rng_key,
        default_action="repeat_last",
        ticks_per_step=ticks_per_step,
    )
    with pytest.warns(UserWarning, match="default_action is None"):
        tick_env = AsyncEnvironment(
            cartpole,
            env_config=cartpole_config,
            rng_key=env_rng_key,
            ticks_per_step=ticks_per_step,
        )
    constant_zero_env = AsyncEnvironment(
        cartpole,
        env_config=cartpole_config,
        rng_key=env_rng_key,
        default_action=0,
        ticks_per_step=ticks_per_step,
    )

    _, repeat_env = repeat_env.reset()
    _, repeat_env, _, _, _ = repeat_env.step(jnp.int32(1), dt=ticks_per_step)
    assert int(repeat_env._buffer.last_action) == 1
    repeat_observation, repeat_env, repeat_reward, repeat_done, repeat_info = repeat_env.step(
        jnp.int32(0), dt=3 * ticks_per_step
    )

    _, tick_env = tick_env.reset()
    for scheduled_action in (1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0):
        tick_observation, tick_env, tick_reward, tick_done, _ = tick_env.step(jnp.int32(scheduled_action), dt=1)

    assert int(repeat_env._buffer.time) == int(tick_env._buffer.time) == 12
    assert int(repeat_env._buffer.last_action) == 0
    assert bool(repeat_info["obs_ready"]) is True
    assert "new_observation" not in repeat_info
    assert jnp.allclose(repeat_observation, tick_observation)
    assert jnp.allclose(repeat_reward, tick_reward)
    assert bool(repeat_done) == bool(tick_done)
    _assert_tree_equal(repeat_env._buffer.environment_state, tick_env._buffer.environment_state)
    _assert_rng_keys_equal(repeat_env.rng_key, tick_env.rng_key)

    _, zero_env = constant_zero_env.reset()
    _, zero_env, _, _, _ = zero_env.step(jnp.int32(1), dt=ticks_per_step)
    zero_observation, _, _, _, _ = zero_env.step(jnp.int32(0), dt=3 * ticks_per_step)
    assert not bool(jnp.allclose(repeat_observation, zero_observation))


def test_equivalent_step_schedules_rational_ratios_and_vmap_on_gpu() -> None:
    """Equivalent tick schedules, rational (A, E) ratios, and jax.vmap over seeds, delays, and hypers preserve exact parity."""
    assert any(device.platform == "gpu" for device in jax.devices())
    raw_env, env_config = gymnax.make("CartPole-v1")
    initial_rng_key = jax.random.key(0)
    constant_action = jnp.int32(0)
    async_env = AsyncEnvironment(
        raw_env,
        env_config=env_config,
        rng_key=initial_rng_key,
        default_action=0,
        ticks_per_step=3,
    )

    def run_schedule(
        base_env: AsyncEnvironment,
        tick_deltas: tuple[int, ...],
    ) -> tuple[jax.Array, AsyncEnvironment, jax.Array, jax.Array, list[bool]]:
        observation, current_env = base_env.reset()
        reward = jnp.float32(0.0)
        done = jnp.bool_(False)
        observation_flags: list[bool] = []
        for tick_delta in tick_deltas:
            observation, current_env, reward, done, step_info = current_env.step(constant_action, dt=tick_delta)
            observation_flags.append(bool(step_info["obs_ready"]))
        return observation, current_env, reward, done, observation_flags

    # Calling step with dt=0 or on an idle tick leaves the RNG key and observation unchanged.
    initial_observation, initial_env = async_env.reset()
    zero_observation, zero_env, _, _, zero_info = initial_env.step(constant_action, dt=0)
    assert int(zero_env._buffer.time) == int(initial_env._buffer.time)
    assert bool(zero_info["obs_ready"]) is False
    assert "new_observation" not in zero_info
    _assert_rng_keys_equal(zero_env.rng_key, initial_env.rng_key)
    assert jnp.allclose(zero_observation, initial_observation)

    idle_observation, idle_env, _, _, idle_info = initial_env.step(constant_action, dt=1)
    assert int(idle_env._buffer.time) == 1
    assert bool(idle_info["obs_ready"]) is False
    assert "new_observation" not in idle_info
    _assert_rng_keys_equal(idle_env.rng_key, initial_env.rng_key)
    assert jnp.allclose(idle_observation, initial_observation)

    # All schedules summing to six ticks at ticks_per_step=3 match single-tick stepping in RNG key, time, and transition.
    ref_two_obs, ref_two_env, ref_two_reward, ref_two_done, _ = run_schedule(async_env, (1, 1, 1, 1, 1, 1))
    for schedule in ((0, 1, 0, 1, 1, 0, 1, 1, 1, 0), (2, 1, 1, 2), (3, 3), (6,)):
        observation, scheduled_env, reward, done, _ = run_schedule(async_env, schedule)
        assert int(scheduled_env._buffer.time) == int(ref_two_env._buffer.time)
        _assert_rng_keys_equal(scheduled_env.rng_key, ref_two_env.rng_key)
        _assert_tree_equal(scheduled_env._buffer.environment_state, ref_two_env._buffer.environment_state)
        assert jnp.allclose(observation, ref_two_obs)
        assert jnp.allclose(reward, ref_two_reward)
        assert bool(done) == bool(ref_two_done)

    # Rational ratios (3, 2), (4, 1), and (1, 4) match synchronous four-step and two-step references.
    sync_env = AsyncEnvironment(raw_env, env_config=env_config, rng_key=initial_rng_key, default_action=0)
    ref_four_obs, ref_four_env, ref_four_reward, ref_four_done, _ = run_schedule(sync_env, (1, 1, 1, 1))

    ratio_3_2 = AsyncEnvironment(
        raw_env, env_config=env_config, rng_key=initial_rng_key, default_action="repeat_last", ticks_per_step=3
    )
    obs_3_2, env_3_2, rew_3_2, done_3_2, flags_3_2 = run_schedule(ratio_3_2, (2, 2, 2, 2, 2, 2))
    assert flags_3_2 == [False, True, True, False, True, True]
    _assert_rng_keys_equal(env_3_2.rng_key, ref_four_env.rng_key)
    _assert_tree_equal(env_3_2._buffer.environment_state, ref_four_env._buffer.environment_state)
    assert jnp.allclose(obs_3_2, ref_four_obs)
    assert jnp.allclose(rew_3_2, ref_four_reward)
    assert bool(done_3_2) == bool(ref_four_done)

    ratio_1_4 = AsyncEnvironment(
        raw_env, env_config=env_config, rng_key=initial_rng_key, default_action=0, ticks_per_step=1
    )
    obs_1_4, env_1_4, rew_1_4, done_1_4, flags_1_4 = run_schedule(ratio_1_4, (4,))
    assert flags_1_4 == [True]
    _assert_rng_keys_equal(env_1_4.rng_key, ref_four_env.rng_key)
    _assert_tree_equal(env_1_4._buffer.environment_state, ref_four_env._buffer.environment_state)
    assert jnp.allclose(obs_1_4, ref_four_obs)

    # AsyncEnvironment vmaps directly over seeds, ticks_per_step, step_duration, and env_config hypers without a state object.
    @jax.jit
    @jax.vmap
    def run_vmapped(seed_key: jax.Array, rate: jax.Array, duration: jax.Array, gravity: jax.Array) -> jax.Array:
        cfg = env_config.replace(gravity=gravity)
        env = AsyncEnvironment(
            raw_env,
            env_config=cfg,
            rng_key=seed_key,
            default_action=0,
            ticks_per_step=rate,
            step_duration=duration,
        )
        _, env = env.reset()
        final_env, _ = jax.lax.scan(
            lambda cur_env, _: (cur_env.step(jnp.int32(1), dt=1)[1], None),
            env,
            None,
            length=6,
        )
        return final_env._buffer.time

    times = run_vmapped(
        jax.random.split(jax.random.key(3), 4),
        jnp.asarray([1, 2, 3, 6], dtype=jnp.int32),
        jnp.asarray([0, 1, 1, 2], dtype=jnp.int32),
        jnp.asarray([9.8, 9.8, 12.0, 15.0], dtype=jnp.float32),
    )
    assert jnp.array_equal(times, jnp.asarray([6, 6, 6, 6], dtype=jnp.int32))


def test_step_duration_and_done_early_exit_on_gpu() -> None:
    """step_duration delays observations after step start, repeat_last rejects stepping before first action, and done exits early."""
    assert any(device.platform == "gpu" for device in jax.devices())
    acrobot, acrobot_config = gymnax.make("Acrobot-v1")
    cartpole, cartpole_config = gymnax.make("CartPole-v1")
    env_rng_key = jax.random.key(11)

    # 1. Idle-slot timing (ticks_per_step=2, step_duration=1): action at tick 1 drives Step 1..2; action at tick 2 waits for Step 3..4.
    idle_slot_env = AsyncEnvironment(
        acrobot, env_config=acrobot_config, rng_key=env_rng_key, default_action=1, ticks_per_step=2, step_duration=1
    )
    sync_ref_env = AsyncEnvironment(acrobot, env_config=acrobot_config, rng_key=env_rng_key)
    obs0, idle_slot_env = idle_slot_env.reset()
    _, sync_ref_env = sync_ref_env.reset()

    obs_t1, idle_slot_env, _, _, info_t1 = idle_slot_env.step(jnp.int32(2), dt=1)
    assert bool(info_t1["obs_ready"]) is False
    assert bool(info_t1["act_ready"]) is False
    assert "new_observation" not in info_t1
    assert jnp.allclose(obs_t1, obs0)

    obs_t2, idle_slot_env, _, _, info_t2 = idle_slot_env.step(jnp.int32(0), dt=1)
    ref_obs1, sync_ref_env, _, _, _ = sync_ref_env.step(jnp.int32(2), dt=1)
    assert bool(info_t2["obs_ready"]) is True
    assert bool(info_t2["act_ready"]) is True
    assert "new_observation" not in info_t2
    assert jnp.allclose(obs_t2, ref_obs1)

    # 2. Pipeline lag (ticks_per_step=1, step_duration=1): Step 0..1 uses default_action=1, Step 1..2 uses first agent action 2.
    pipe_env = AsyncEnvironment(
        acrobot, env_config=acrobot_config, rng_key=env_rng_key, default_action=1, ticks_per_step=1, step_duration=1
    )
    ref2_env = AsyncEnvironment(acrobot, env_config=acrobot_config, rng_key=env_rng_key)
    _, pipe_env = pipe_env.reset()
    _, ref2_env = ref2_env.reset()
    pipe_obs1, pipe_env, _, _, _ = pipe_env.step(jnp.int32(2), dt=1)
    expected_default_obs, ref2_env, _, _, _ = ref2_env.step(jnp.int32(1), dt=1)
    assert jnp.allclose(pipe_obs1, expected_default_obs)

    pipe_obs2, pipe_env, _, _, _ = pipe_env.step(jnp.int32(0), dt=1)
    expected_delayed_obs, _, _, _, _ = ref2_env.step(jnp.int32(2), dt=1)
    assert jnp.allclose(pipe_obs2, expected_delayed_obs)

    # 3. repeat_last before any agent action raises ValueError.
    unseeded_repeat = AsyncEnvironment(
        cartpole, env_config=cartpole_config, rng_key=env_rng_key, default_action="repeat_last", ticks_per_step=1, step_duration=1
    )
    _, unseeded_repeat = unseeded_repeat.reset()
    with pytest.raises(ValueError, match="repeat_last cannot step before the first agent action arrives"):
        unseeded_repeat.step(jnp.int32(1), dt=1)

    # 4. Early exit on done drops leftover ticks instead of advancing the next episode.
    short_config = cartpole_config.replace(max_steps_in_episode=2)
    short_env = AsyncEnvironment(
        cartpole, env_config=short_config, rng_key=env_rng_key, default_action=0, ticks_per_step=1, step_duration=0
    )
    _, short_env = short_env.reset()
    _, ended_env, _, ended_done, ended_info = short_env.step(jnp.int32(0), dt=5)
    assert bool(ended_done) is True
    assert int(ended_env._buffer.time) == 2
    assert int(ended_info["time"]) == 2

    # 5. step(None) advances ticks without updating last_action or last_action_time and falls back to default_action.
    none_env = AsyncEnvironment(
        acrobot, env_config=acrobot_config, rng_key=env_rng_key, default_action=1, ticks_per_step=2, step_duration=1
    )
    ref_none_env = AsyncEnvironment(acrobot, env_config=acrobot_config, rng_key=env_rng_key)
    _, none_env = none_env.reset()
    _, ref_none_env = ref_none_env.reset()

    _, none_env, _, _, none_info1 = none_env.step(jnp.int32(2), dt=1)
    assert bool(none_info1["act_ready"]) is False
    assert int(none_env._buffer.last_action) == 2
    assert int(none_env._buffer.last_action_time) == 1

    none_obs2, none_env, _, _, none_info2 = none_env.step(None, dt=1)
    expected_none_obs1, ref_none_env, _, _, _ = ref_none_env.step(jnp.int32(2), dt=1)
    assert bool(none_info2["obs_ready"]) is True
    assert bool(none_info2["act_ready"]) is True
    assert int(none_env._buffer.last_action) == 2
    assert int(none_env._buffer.last_action_time) == 1
    assert jnp.allclose(none_obs2, expected_none_obs1)

    _, none_env, _, _, _ = none_env.step(None, dt=1)
    none_obs4, none_env, _, _, none_info4 = none_env.step(None, dt=1)
    expected_none_obs2, _, _, _, _ = ref_none_env.step(jnp.int32(1), dt=1)
    assert bool(none_info4["obs_ready"]) is True
    assert int(none_env._buffer.time) == 4
    assert int(none_env._buffer.last_action) == 2
    assert int(none_env._buffer.last_action_time) == 1
    assert jnp.allclose(none_obs4, expected_none_obs2)


if __name__ == "__main__":
    test_default_sync_parity_and_validation_on_gpu()
    test_default_action_none_allows_single_tick_and_rejects_multi_tick_on_gpu()
    test_explicit_default_action_on_acrobot_matches_tick_by_tick_on_gpu()
    test_repeat_last_default_action_on_cartpole_matches_tick_by_tick_on_gpu()
    test_equivalent_step_schedules_rational_ratios_and_vmap_on_gpu()
    test_step_duration_and_done_early_exit_on_gpu()
