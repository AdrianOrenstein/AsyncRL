"""Unit tests for AsyncInterface and helpers."""

from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp
from async_rl.async_interface import AsyncInterface
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from async_rl.helpers.delayed_comm_interface import DelayedCommAsyncInterface
from async_rl.helpers.missed_interaction import accumulate_discounted_reward, replace_missed_interaction


def test_default_interface_matches_bare_gymnax_across_resets(num_steps: int = 35) -> None:
    """Default AsyncInterface matches bare Gymnax CartPole-v1 across resets and autoresets.

    A bare CartPole-v1 environment and an AsyncInterface with default timing reset from the same key.
    Both step for num_steps across multiple episodes with explicit resets on done, matching every transition.
    A separate rollout without explicit resets verifies internal autoreset resets the inner environment state.
    """
    base_env, base_params = gymnax.make("CartPole-v1")
    short_params = base_params.replace(max_steps_in_episode=10)
    async_env = AsyncInterface(base_env)

    root_key = jax.random.key(0)
    reset_key, rollout_key, autoreset_key = jax.random.split(root_key, 3)

    ref_obs, ref_state = base_env.reset(reset_key, short_params)
    async_obs, async_state = async_env.reset(reset_key, short_params)

    # Reset observations are identical.
    assert jnp.array_equal(async_obs, ref_obs)

    step_keys = jax.random.split(rollout_key, num_steps)
    episodes_completed = 0
    for step_index in range(num_steps):
        step_key, episode_reset_key = jax.random.split(step_keys[step_index])
        action = jnp.int32(0)

        ref_obs, ref_state, ref_reward, ref_done, ref_info = base_env.step(step_key, ref_state, action, short_params)
        async_obs, async_state, async_reward, async_done, info = async_env.step(
            step_key, async_state, action, short_params
        )

        # Observations, rewards, done flags, wrapped info keys, and timing metadata match at every step.
        assert bool(async_done) == bool(ref_done)
        assert jnp.allclose(async_reward, ref_reward, atol=1e-6)
        assert jnp.allclose(info["discount"], ref_info["discount"], atol=1e-6)
        assert int(info["env_steps_elapsed"]) == 1
        assert int(info["wait_ticks"]) == 1
        assert int(async_state.time % async_env.environment_step_per_ticks) == 0

        if bool(ref_done):
            episodes_completed += 1
            ref_obs, ref_state = base_env.reset(episode_reset_key, short_params)
            async_obs, async_state = async_env.reset(episode_reset_key, short_params)
            assert jnp.array_equal(async_obs, ref_obs)
        else:
            assert jnp.allclose(async_obs, ref_obs, atol=1e-6)

    # The rollout crossed multiple episode boundaries.
    assert episodes_completed >= 3

    # Stepping past episode termination without manual reset triggers Gymnax autoreset cleanly.
    auto_reset_init_key, auto_step_key = jax.random.split(autoreset_key)
    _, auto_state = async_env.reset(auto_reset_init_key, short_params)
    auto_keys = jax.random.split(auto_step_key, 12)
    saw_done = False
    for subkey in auto_keys:
        _, auto_state, _, auto_done, _ = async_env.step(subkey, auto_state, jnp.int32(0), short_params)
        if bool(auto_done):
            saw_done = True
            assert int(auto_state.environment_state.time) == 0
            break

    assert saw_done is True


def test_zeroth_action_has_no_delay() -> None:
    """The zeroth action incurs no catchup delay even with positive delay or pre-step tick calls.

    An AsyncInterface is configured with agent_processing_delay_in_ticks=5 and environment_step_per_ticks=2.
    A tick call of 7 ticks is recorded before step zero.
    Step zero skips catchup and advances exactly one environment step, while step one applies catchup delay.
    """
    base_env, _ = gymnax.make("CartPole-v1")
    async_env = AsyncInterface(
        base_env,
        agent_processing_delay_in_ticks=jnp.int32(5),
        environment_step_per_ticks=jnp.int32(2),
    )

    reset_key, step0_key, step1_key = jax.random.split(jax.random.key(1), 3)
    _, interface_state = async_env.reset(reset_key)
    interface_state = async_env.tick(interface_state, "agent_perceive", jnp.int32(7))

    # Step zero ignores accumulated pre-action ticks and waits one environment step.
    _, interface_state, _, _, info0 = async_env.step(step0_key, interface_state, jnp.int32(1))
    assert int(info0["env_steps_elapsed"]) == 1
    assert int(info0["wait_ticks"]) == 2
    assert int(interface_state.time) == 2
    assert int(interface_state.time % async_env.environment_step_per_ticks) == 0

    # Step one applies the configured 5-tick delay, crossing two environment steps (ticks 4 and 6).
    _, interface_state, _, _, info1 = async_env.step(step1_key, interface_state, jnp.int32(0))
    assert int(info1["env_steps_elapsed"]) == 2
    assert int(info1["wait_ticks"]) == 0
    assert int(interface_state.time) == 7
    assert int(interface_state.time % async_env.environment_step_per_ticks) == 1


def test_fast_agent_waits_exact_remaining_ticks() -> None:
    """An agent faster than the environment waits the exact remaining integer ticks.

    An AsyncInterface runs with environment_step_per_ticks=10 and agent_processing_delay_in_ticks=3.
    Step zero waits a full 10-tick environment step, and step one charges 3 ticks then waits exactly 7 ticks.
    """
    base_env, _ = gymnax.make("CartPole-v1")
    async_env = AsyncInterface(
        base_env,
        agent_processing_delay_in_ticks=jnp.int32(3),
        environment_step_per_ticks=jnp.int32(10),
    )

    reset_key, step0_key, step1_key = jax.random.split(jax.random.key(2), 3)
    _, interface_state = async_env.reset(reset_key)

    # Step zero starts the clock on the first environment step.
    _, interface_state, reward0, _, info0 = async_env.step(step0_key, interface_state, jnp.int32(1))
    assert int(info0["env_steps_elapsed"]) == 1
    assert int(info0["wait_ticks"]) == 10
    assert int(interface_state.time) == 10
    assert float(reward0) == 1.0

    # Step one uses 3 agent ticks and waits the remaining 7 ticks to reach tick 20.
    _, interface_state, reward1, _, info1 = async_env.step(step1_key, interface_state, jnp.int32(0))
    assert int(info1["env_steps_elapsed"]) == 1
    assert int(info1["wait_ticks"]) == 7
    assert int(interface_state.time) == 20
    assert int(interface_state.time % async_env.environment_step_per_ticks) == 0
    assert float(reward1) == 1.0


def test_slow_agent_catchup_sticky_actions_and_missed_interaction_hooks(gamma: float = 0.9) -> None:
    """Slow agent catchup repeats the last action and reconciles missed rewards via hooks.

    Two AsyncInterface wrappers run with environment_step_per_ticks=2 and agent_processing_delay_in_ticks=6,
    one using replace_missed_interaction and the other using accumulate_discounted_reward.
    Step zero plays action 0, step one catches up 3 environment steps on sticky action 0 and stores action 1,
    and step two catches up 3 environment steps on sticky action 1.
    Observations match a bare CartPole reference trajectory and rewards match each hook's exact formula.
    """
    base_env, base_params = gymnax.make("CartPole-v1")
    replace_env = AsyncInterface(
        base_env,
        agent_processing_delay_in_ticks=jnp.int32(6),
        environment_step_per_ticks=jnp.int32(2),
        agent_discount_factor=jnp.float32(gamma),
        on_missed_interaction=replace_missed_interaction,
    )
    accum_env = AsyncInterface(
        base_env,
        agent_processing_delay_in_ticks=jnp.int32(6),
        environment_step_per_ticks=jnp.int32(2),
        agent_discount_factor=jnp.float32(gamma),
        on_missed_interaction=accumulate_discounted_reward,
    )

    reset_key, step0_key, step1_key, step2_key, ref_key = jax.random.split(jax.random.key(3), 5)
    ref_keys = jax.random.split(ref_key, 7)

    # Build reference CartPole trajectory: 4 steps of action 0, then 3 steps of action 1.
    _, ref_state = base_env.reset(reset_key, base_params)
    for idx in range(4):
        ref_obs_after_step1, ref_state, _, _, _ = base_env.step(
            ref_keys[idx], ref_state, jnp.int32(0), base_params
        )
    for idx in range(4, 7):
        ref_obs_after_step2, ref_state, _, _, _ = base_env.step(
            ref_keys[idx], ref_state, jnp.int32(1), base_params
        )

    _, replace_state = replace_env.reset(reset_key, base_params)
    _, accum_state = accum_env.reset(reset_key, base_params)

    # Step zero executes 1 environment step on action 0.
    _, replace_state, _, _, _ = replace_env.step(step0_key, replace_state, jnp.int32(0), base_params)
    _, accum_state, _, _, _ = accum_env.step(step0_key, accum_state, jnp.int32(0), base_params)

    # Step one catches up 3 environment steps on sticky action 0 and records action 1.
    obs_rep_1, replace_state, rew_rep_1, _, info_rep_1 = replace_env.step(
        step1_key, replace_state, jnp.int32(1), base_params
    )
    obs_acc_1, accum_state, rew_acc_1, _, info_acc_1 = accum_env.step(
        step1_key, accum_state, jnp.int32(1), base_params
    )

    expected_discounted_reward = 1.0 + gamma + gamma**2
    assert int(info_rep_1["env_steps_elapsed"]) == 3
    assert int(info_rep_1["wait_ticks"]) == 0
    assert int(info_acc_1["env_steps_elapsed"]) == 3
    assert jnp.allclose(info_rep_1["undiscounted_reward"], 3.0, atol=1e-6)
    assert jnp.allclose(info_acc_1["undiscounted_reward"], 3.0, atol=1e-6)
    assert jnp.allclose(obs_rep_1, ref_obs_after_step1, atol=1e-6)
    assert jnp.allclose(obs_acc_1, ref_obs_after_step1, atol=1e-6)
    assert jnp.allclose(rew_rep_1, 1.0, atol=1e-6)
    assert jnp.allclose(rew_acc_1, expected_discounted_reward, atol=1e-5)

    # Step two catches up 3 environment steps on sticky action 1.
    obs_rep_2, _, rew_rep_2, _, info_rep_2 = replace_env.step(step2_key, replace_state, jnp.int32(0), base_params)
    obs_acc_2, _, rew_acc_2, _, _ = accum_env.step(step2_key, accum_state, jnp.int32(0), base_params)

    assert int(info_rep_2["env_steps_elapsed"]) == 3
    assert jnp.allclose(obs_rep_2, ref_obs_after_step2, atol=1e-6)
    assert jnp.allclose(obs_acc_2, ref_obs_after_step2, atol=1e-6)
    assert jnp.allclose(rew_rep_2, 1.0, atol=1e-6)
    assert jnp.allclose(rew_acc_2, expected_discounted_reward, atol=1e-5)


def test_mid_step_obs_staleness_and_done_halts_catchup() -> None:
    """Observation staleness equals time modulo environment_step_per_ticks, and done halts catchup.

    First, an AsyncInterface with environment_step_per_ticks=4 and agent_processing_delay_in_ticks=7
    steps across misaligned boundaries and reports exact remainder staleness.
    Second, a short 3-step CartPole with delay 10 halts catchup at episode termination instead of
    summing rewards after done.
    """
    base_env, base_params = gymnax.make("CartPole-v1")
    stale_env = AsyncInterface(
        base_env,
        agent_processing_delay_in_ticks=jnp.int32(7),
        environment_step_per_ticks=jnp.int32(4),
    )

    k_reset, k_s0, k_s1, k_s2, k_done_reset, k_d0, k_d1 = jax.random.split(jax.random.key(4), 7)
    _, state = stale_env.reset(k_reset)

    # Step 0 finishes at tick 4 (staleness 0); step 1 reaches tick 11 (staleness 3); step 2 reaches tick 18 (staleness 2).
    _, state0, _, _, _ = stale_env.step(k_s0, state, jnp.int32(0))
    _, state1, _, _, info1 = stale_env.step(k_s1, state0, jnp.int32(1))
    _, state2, _, _, info2 = stale_env.step(k_s2, state1, jnp.int32(0))

    assert int(state0.time) == 4
    assert int(state0.time % stale_env.environment_step_per_ticks) == 0
    assert int(state1.time) == 11
    assert int(info1["env_steps_elapsed"]) == 1
    assert int(state1.time % stale_env.environment_step_per_ticks) == 3
    assert int(state2.time) == 18
    assert int(info2["env_steps_elapsed"]) == 2
    assert int(state2.time % stale_env.environment_step_per_ticks) == 2

    # Episode termination halts catchup accumulation at step 3 rather than running all 10 delayed steps.
    short_params = base_params.replace(max_steps_in_episode=3)
    done_env = AsyncInterface(
        base_env,
        agent_processing_delay_in_ticks=jnp.int32(10),
        environment_step_per_ticks=jnp.int32(1),
        agent_discount_factor=jnp.float32(1.0),
        on_missed_interaction=accumulate_discounted_reward,
    )

    _, done_state = done_env.reset(k_done_reset, short_params)
    _, done_state, reward0, done0, _ = done_env.step(k_d0, done_state, jnp.int32(0), short_params)
    _, _, reward1, done1, done_info = done_env.step(k_d1, done_state, jnp.int32(0), short_params)

    assert bool(done0) is False
    assert float(reward0) == 1.0
    assert bool(done1) is True
    assert int(done_info["env_steps_elapsed"]) == 2
    assert jnp.allclose(reward1, 2.0, atol=1e-6)


def test_tick_direct_and_context_manager_compose_with_jit_and_vmap() -> None:
    """Direct tick calls and tick context managers compose with jax.jit and jax.vmap.

    A jitted comparison verifies direct tick calls match context-manager tick blocks identically.
    A vmapped rollout sweeps three processing delays [1, 4, 9] in parallel on GPU.
    """
    base_env, _ = gymnax.make("CartPole-v1")
    async_env = AsyncInterface(base_env, environment_step_per_ticks=jnp.int32(10))

    @jax.jit
    def run_direct(key: jax.Array):
        k_reset, k_s0, k_s1 = jax.random.split(key, 3)
        _, state = async_env.reset(k_reset)
        _, state, _, _, _ = async_env.step(k_s0, state, jnp.int32(0))
        state = async_env.tick(state, "agent_perceive", jnp.int32(2))
        state = async_env.tick(state, "agent_act", jnp.int32(3))
        return async_env.step(k_s1, state, jnp.int32(1))

    @jax.jit
    def run_context(key: jax.Array):
        k_reset, k_s0, k_s1 = jax.random.split(key, 3)
        _, state = async_env.reset(k_reset)
        _, state, _, _, _ = async_env.step(k_s0, state, jnp.int32(0))
        with async_env.tick(state, "agent_perceive", jnp.int32(2)) as state:
            pass
        with async_env.tick(state, "agent_act", jnp.int32(3)) as state:
            pass
        return async_env.step(k_s1, state, jnp.int32(1))

    obs_dir, state_dir, rew_dir, done_dir, info_dir = run_direct(jax.random.key(5))
    obs_ctx, state_ctx, rew_ctx, done_ctx, info_ctx = run_context(jax.random.key(5))

    # Direct tick calls and context-manager blocks produce identical outputs under jax.jit.
    assert jnp.array_equal(obs_dir, obs_ctx)
    assert jnp.array_equal(rew_dir, rew_ctx)
    assert bool(done_dir) == bool(done_ctx)
    assert int(state_dir.time) == int(state_ctx.time) == 20
    assert int(info_dir["wait_ticks"]) == int(info_ctx["wait_ticks"]) == 5

    # Vmapping over varying processing delays produces exact per-delay timing metrics.
    delays = jnp.asarray([1, 4, 9], dtype=jnp.int32)

    def rollout_delay(delay_ticks: jax.Array, key: jax.Array):
        delay_env = AsyncInterface(
            base_env,
            agent_processing_delay_in_ticks=delay_ticks,
            environment_step_per_ticks=jnp.int32(4),
        )
        k_reset, k_s0, k_s1 = jax.random.split(key, 3)
        _, state = delay_env.reset(k_reset)
        _, state, _, _, _ = delay_env.step(k_s0, state, jnp.int32(0))
        _, state, _, _, info = delay_env.step(k_s1, state, jnp.int32(1))
        return info["env_steps_elapsed"], info["wait_ticks"], state.time % delay_env.environment_step_per_ticks

    vmap_keys = jax.random.split(jax.random.key(6), delays.shape[0])
    elapsed, wait_ticks, staleness = jax.jit(jax.vmap(rollout_delay))(delays, vmap_keys)
    assert elapsed.tolist() == [1, 1, 2]
    assert wait_ticks.tolist() == [3, 0, 0]
    assert staleness.tolist() == [0, 0, 1]


def test_delayed_comm_interface_adds_link_delays_under_jit() -> None:
    """DelayedCommAsyncInterface adds action and observation link delays to time and staleness.

    A jitted rollout runs DelayedCommAsyncInterface with environment_step_per_ticks=10,
    agent_processing_delay_in_ticks=2, communication_delay_to_env_in_ticks=3, and
    communication_delay_to_agent_in_ticks=4.
    Step zero and step one report exact wall-clock times, wait ticks, and observation staleness.
    A second configuration whose total loop delay exceeds environment_step_per_ticks reports
    both mid-step staleness and observation link staleness.
    """
    base_env, _ = gymnax.make("CartPole-v1")
    fast_env = DelayedCommAsyncInterface(
        base_env,
        environment_step_per_ticks=jnp.int32(10),
        agent_processing_delay_in_ticks=jnp.int32(2),
        communication_delay_to_env_in_ticks=jnp.int32(3),
        communication_delay_to_agent_in_ticks=jnp.int32(4),
    )

    def two_step_rollout(env: DelayedCommAsyncInterface, key: jax.Array):
        k_reset, k_s0, k_s1 = jax.random.split(key, 3)
        _, state = env.reset(k_reset)
        _, state0, _, _, info0 = env.step(k_s0, state, jnp.int32(0))
        _, state1, _, _, info1 = env.step(k_s1, state0, jnp.int32(1))
        return state0, state1, info0, info1

    state0, state1, info0, info1 = jax.jit(lambda k: two_step_rollout(fast_env, k))(jax.random.key(7))

    # Step 0 reaches tick 10 at the env step plus 4 comm_to_agent ticks (time=14, staleness=4).
    assert int(state0.time) == 14
    assert int(info0["wait_ticks"]) == 10
    assert int(info0["env_steps_elapsed"]) == 1
    assert int((state0.tick_of_last_agent_step % fast_env.environment_step_per_ticks) + (state0.time - state0.tick_of_last_agent_step)) == 4

    # Step 1 adds 4 (prior comm_to_agent) + 3 (comm_to_env) + 2 (agent) = 9 ticks, waits 1 tick to 20, then +4 to 24.
    assert int(state1.time) == 24
    assert int(info1["wait_ticks"]) == 1
    assert int(info1["env_steps_elapsed"]) == 1
    assert int((state1.tick_of_last_agent_step % fast_env.environment_step_per_ticks) + (state1.time - state1.tick_of_last_agent_step)) == 4

    # When link plus agent delays exceed environment_step_per_ticks, staleness combines mid-step and link delay.
    slow_env = DelayedCommAsyncInterface(
        base_env,
        environment_step_per_ticks=jnp.int32(5),
        agent_processing_delay_in_ticks=jnp.int32(3),
        communication_delay_to_env_in_ticks=jnp.int32(2),
        communication_delay_to_agent_in_ticks=jnp.int32(2),
    )
    _, slow_state1, _, slow_info1 = jax.jit(lambda k: two_step_rollout(slow_env, k))(jax.random.key(8))

    # Step 0 ends at tick 7 (env step at 5, comm_to_agent 2); step 1 catches up 7 ticks to tick 12, then +2 to tick 14.
    assert int(slow_info1["env_steps_elapsed"]) == 1
    assert int(slow_info1["wait_ticks"]) == 0
    assert int(slow_state1.time) == 14
    assert int((slow_state1.tick_of_last_agent_step % slow_env.environment_step_per_ticks) + (slow_state1.time - slow_state1.tick_of_last_agent_step)) == 4


def test_xla_cost_analysis_returns_deterministic_flop_ratios() -> None:
    """XLA cost analysis reports deterministic kernel counts by default and exact FLOP ratios.

    First, default metric="kernels" compares a single matmul against a deeper multi-step
    reduction chain and verifies deterministic positive kernel counts and relative ticks.
    Second, explicit metric="flops" compares two matmuls with a 4x output width ratio and
    verifies deterministic FLOP counts with a 1:4 relative tick ratio.
    """
    small_weights = jnp.zeros((4, 8), dtype=jnp.float32)
    large_weights = jnp.zeros((4, 32), dtype=jnp.float32)
    inputs = jnp.zeros((1, 4), dtype=jnp.float32)

    # Default metric="kernels" counts fused XLA kernels deterministically across invocations.
    hidden_weights = jnp.ones((64, 64), dtype=jnp.float32)
    hidden_inputs = jnp.ones((16, 64), dtype=jnp.float32)

    def multi_stage_network(matrix_in: jax.Array, weights: jax.Array) -> jax.Array:
        stage_one = jax.nn.relu(matrix_in @ weights)
        stage_two = jax.nn.softmax(stage_one @ weights, axis=-1)
        stage_three = jnp.tanh(stage_two @ weights)
        return jnp.sum(stage_three * stage_three)

    kernel_calls = {
        "shallow": (lambda matrix_in, weights: matrix_in @ weights, (inputs, small_weights)),
        "deeper": (multi_stage_network, (hidden_inputs, hidden_weights)),
    }
    kernel_ticks_first, raw_kernels_first = estimate_annotation_ticks(kernel_calls)
    kernel_ticks_second, raw_kernels_second = estimate_annotation_ticks(kernel_calls)
    assert raw_kernels_first["deeper"] > raw_kernels_first["shallow"] > 0
    assert kernel_ticks_first["deeper"] > kernel_ticks_first["shallow"] == 1
    assert kernel_ticks_second == kernel_ticks_first
    assert raw_kernels_second == raw_kernels_first

    # Explicit metric="flops" reflects the 4x width ratio identically across invocations.
    flop_calls = {
        "small": (lambda matrix_in, weights: matrix_in @ weights, (inputs, small_weights)),
        "large": (lambda matrix_in, weights: matrix_in @ weights, (inputs, large_weights)),
    }
    rel_ticks_first, raw_flops_first = estimate_annotation_ticks(flop_calls, metric="flops")
    rel_ticks_second, raw_flops_second = estimate_annotation_ticks(flop_calls, metric="flops")
    assert raw_flops_first["large"] > raw_flops_first["small"] > 0
    assert rel_ticks_first == {"small": 1, "large": 4}
    assert rel_ticks_second == rel_ticks_first
    assert raw_flops_second == raw_flops_first


if __name__ == "__main__":
    test_default_interface_matches_bare_gymnax_across_resets()
    test_zeroth_action_has_no_delay()
    test_fast_agent_waits_exact_remaining_ticks()
    test_slow_agent_catchup_sticky_actions_and_missed_interaction_hooks()
    test_mid_step_obs_staleness_and_done_halts_catchup()
    test_tick_direct_and_context_manager_compose_with_jit_and_vmap()
    test_delayed_comm_interface_adds_link_delays_under_jit()
    test_xla_cost_analysis_returns_deterministic_flop_ratios()
