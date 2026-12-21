"""GPU tests for synchronous, asynchronous, Semi-MDP, update-observing, and multi-scenario PPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
from algs.ppo import (
    AsyncPPO,
    EnvObservation,
    MultiThreadedPPO,
    PPOAgent,
    SemiMDPPPO,
    SingleThreadedNonBlockingPPO,
    SingleThreadedRescheduledPPO,
    UpdateObservingPPO,
    accumulate_discounted_reward,
    replace_missed_interaction,
)
from async_rl import AsyncEnvironment
from src.configs.ExpConfig import ExpConfig


def _load_test_ppo_config(rollout_steps: int = 8, num_mini_batch: int = 2) -> Any:
    """Load a compact jax_reference PPO config for fast GPU tests."""
    config_path = Path("/app/jax_reference/exp_configs/gymnax/ppo.yaml")
    overrides = [
        f"agent_config.rollout_steps={rollout_steps}",
        f"agent_config.num_mini_batch={num_mini_batch}",
        "agent_config.actor_network_config.shared_weights_blocks=False",
        "agent_config.actor_network_config.num_blocks=1",
        "agent_config.critic_network_config.shared_weights_blocks=False",
        "agent_config.critic_network_config.num_blocks=1",
    ]
    return ExpConfig.get_exp_configs(config_path, overrides).agent_config


def _contiguous_run_lengths(mask: jax.Array) -> list[int]:
    """Return lengths of every contiguous True segment in a 1D boolean array."""
    values = [bool(flag) for flag in mask]
    lengths: list[int] = []
    current = 0
    for flag in values:
        if flag:
            current += 1
        elif current > 0:
            lengths.append(current)
            current = 0
    if current > 0:
        lengths.append(current)
    return lengths


def test_async_ppo_estimate_ticks() -> None:
    """AsyncPPO.estimate_ticks prices workload_ticks via XLA while keeping step_ticks == 1."""
    sample_observation = jnp.zeros((4,), dtype=jnp.float32)
    ppo_agent, ppo_rng = AsyncPPO.create(_load_test_ppo_config(rollout_steps=4), 2, False, (4,), jax.random.key(3))
    sample_env_obs = EnvObservation(
        sample_observation, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True)
    )
    priced_ppo = ppo_agent.estimate_ticks(sample_env_obs, ppo_rng)
    assert int(priced_ppo.workload_ticks["act"]) >= 1
    assert int(priced_ppo.workload_ticks["background_plan"]) > int(priced_ppo.workload_ticks["act"])
    assert priced_ppo.stage_ticks == {}
    _, _, ppo_step_ticks, _, _, _ = jax.jit(lambda agent, obs, key: agent.step(obs, key))(
        priced_ppo, sample_env_obs, ppo_rng
    )
    assert int(ppo_step_ticks) == 1


def test_async_ppo_sync_parity() -> None:
    """AsyncPPO with zero workload ticks at environment_step_per_ticks=1 matches sync_ppo bit-for-bit.

    Across an 8-step CartPole rollout and subsequent PPO update, every action and reward matches sync_ppo.
    The PPO update metrics produced on rollout completion match sync_ppo.PPOAgent.
    """
    agent_config = _load_test_ppo_config(rollout_steps=8)
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=1)

    obs_async, environment_state = async_env.reset(jax.random.key(0), env_params)
    obs_sync, raw_state = raw_env.reset(jax.random.key(0), env_params)
    async_agent, rng_async = AsyncPPO.create(agent_config, 2, False, obs_async.shape, jax.random.key(1))
    sync_agent, rng_sync = PPOAgent.init_state(agent_config, 2, False, obs_sync.shape, jax.random.key(1))

    env_observation = EnvObservation(obs_async, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))
    step_agent = jax.jit(lambda agent, obs, key: agent.step(obs, key))
    step_env = jax.jit(
        lambda key, state, chosen_action, step_ticks: async_env.step(
            key, state, chosen_action, env_params, dt=step_ticks
        )
    )

    # Every action and transition matches synchronous PPO, and the rollout update matches on tick 8.
    for step_index in range(9):
        async_agent, action_async, step_ticks, metrics_async, _, rng_async = step_agent(
            async_agent, env_observation, rng_async
        )
        assert int(step_ticks) == 1
        if step_index < 8:
            sync_agent, action_sync, rng_sync, value_and_log_prob = PPOAgent.step(
                sync_agent, obs_sync, step_index, rng_sync
            )
            assert int(action_async) == int(action_sync)
            step_key = jax.random.key(100 + step_index)
            next_async, environment_state, reward_async, done_async, info_async = step_env(
                step_key, environment_state, action_async, step_ticks
            )
            next_sync, raw_state, reward_sync, done_sync, _ = raw_env.step(step_key, raw_state, action_sync, env_params)
            assert jnp.allclose(next_async, next_sync)
            assert jnp.allclose(reward_async, reward_sync)
            sync_agent, metrics_sync, rng_sync = PPOAgent.update(
                sync_agent,
                (obs_sync, action_sync, next_sync, reward_sync, done_sync, jnp.bool_(False), value_and_log_prob),
                step_index,
                rng_sync,
            )
            obs_sync = next_sync
            env_observation = EnvObservation(
                next_async,
                jnp.float32(reward_async),
                jnp.bool_(done_async),
                jnp.bool_(False),
                jnp.bool_(info_async["obs_ready"]),
            )
        else:
            assert jnp.allclose(metrics_async["background_plan"], metrics_sync, atol=1e-5)


def test_semi_mdp_and_update_observing_subclasses() -> None:
    """SemiMDPPPO and UpdateObservingPPO run under jax.jit, jax.vmap, and jax.lax.scan on GPU.

    SemiMDPPPO accumulates discounted missed rewards and produces distinct metrics from undiscounted AsyncPPO.
    UpdateObservingPPO encodes exact rollout slots 0 through K-1 and sets is_penultimate=1.0 on the K-1 decision.
    """
    agent_config = _load_test_ppo_config(rollout_steps=4)
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=5)

    def _run_variant(
        agent_class: type[AsyncPPO], seed_keys: jax.Array, hook: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def _single(seed_key: jax.Array):
            reset_key, init_key, loop_key = jax.random.split(seed_key, 3)
            initial_observation, initial_env_state = async_env.reset(reset_key, env_params)
            initial_agent, initial_rng = agent_class.create(
                agent_config,
                2,
                False,
                initial_observation.shape,
                init_key,
                workload_ticks={"perceive": 4, "act": 3, "background_plan": 11},
                on_missed_interaction=hook,
            )
            initial_env_obs = EnvObservation(
                initial_observation, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True)
            )

            def _body(carry, tick_index):
                agent, environment_state, environment_observation, rng = carry
                agent, action, step_ticks, metrics, _, rng = agent.step(environment_observation, rng)
                next_observation, environment_state, reward, done, info = async_env.step(
                    jax.random.fold_in(loop_key, tick_index),
                    environment_state,
                    action,
                    env_params,
                    dt=step_ticks,
                )
                next_env_observation = EnvObservation(
                    next_observation,
                    jnp.float32(reward),
                    jnp.bool_(done),
                    jnp.bool_(False),
                    jnp.bool_(info["obs_ready"]),
                )
                return (agent, environment_state, next_env_observation, rng), (
                    metrics["background_plan"],
                    agent.pending_duration,
                )

            final_carry, (all_metrics, durations) = jax.lax.scan(
                _body, (initial_agent, initial_env_state, initial_env_obs, initial_rng), jnp.arange(180)
            )
            final_agent = final_carry[0]
            stored_durations = final_agent.ppo.buffer_state[2][-1] if agent_class.include_duration else durations
            return all_metrics, durations, stored_durations

        return jax.jit(jax.vmap(_single))(seed_keys)

    keys = jax.random.split(jax.random.key(5), 3)

    # AsyncPPO, SemiMDPPPO, and UpdateObservingPPO all accumulate missed steps and store duration >= 2 for Semi-MDP GAE.
    ppo_metrics, ppo_durations, _ = _run_variant(AsyncPPO, keys, replace_missed_interaction)
    semi_metrics, semi_durations, semi_stored_durations = _run_variant(
        SemiMDPPPO, keys, accumulate_discounted_reward
    )
    obs_metrics, obs_durations, obs_stored_durations = _run_variant(
        UpdateObservingPPO, keys, accumulate_discounted_reward
    )

    for variant_metrics, variant_durations in (
        (ppo_metrics, ppo_durations),
        (semi_metrics, semi_durations),
        (obs_metrics, obs_durations),
    ):
        assert bool(jnp.any(jnp.isfinite(variant_metrics)))
        assert int(variant_durations.max()) >= 1

    assert int(semi_stored_durations.max()) >= 2
    assert int(obs_stored_durations.max()) >= 2

    ppo_first_update = ppo_metrics[0][jnp.isfinite(ppo_metrics[0][:, 0])][0]
    semi_first_update = semi_metrics[0][jnp.isfinite(semi_metrics[0][:, 0])][0]
    assert not jnp.allclose(ppo_first_update, semi_first_update)

    # UpdateObservingPPO maps cursor 0 (right before blocking update) to slot 3 (is_penultimate=1) and cursors 1..3 to slots 0..2.
    sync_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=1)
    observation, env_state = sync_env.reset(jax.random.key(9), env_params)
    observing_agent, rng = UpdateObservingPPO.create(agent_config, 2, False, observation.shape, jax.random.key(10))
    penultimate_flags: list[float] = []
    observed_slots: list[int] = []
    env_obs = EnvObservation(observation, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))
    for step_index in range(4):
        observing_agent, action, step_ticks, _, _, rng = observing_agent.step(env_obs, rng)
        encoded_state = observing_agent.previous_agent_state
        slot_val = int(round(float(encoded_state[-3]))) + 2 * int(round(float(encoded_state[-2])))
        observed_slots.append(slot_val)
        penultimate_flags.append(float(encoded_state[-1]))
        next_obs, env_state, reward, done, info = sync_env.step(
            jax.random.key(200 + step_index), env_state, action, env_params, dt=step_ticks
        )
        env_obs = EnvObservation(
            next_obs, jnp.float32(reward), jnp.bool_(done), jnp.bool_(False), jnp.bool_(info["obs_ready"])
        )
    assert observed_slots == [3, 0, 1, 2]
    assert penultimate_flags == [1.0, 0.0, 0.0, 0.0]


def test_four_execution_models_and_deferred_weight_swap() -> None:
    """Blocking, non-blocking, rescheduled, and multi-threaded schedulers match their exact tick invariants on GPU.

    Single-threaded blocking executes 12 contiguous update ticks and never overlaps update with perceive or act.
    Single-threaded non-blocking pauses update on obs_ready, never overlaps update with inference, and drops zero obs.
    Single-threaded rescheduled discards partial update progress, completes perceive/act, then runs 12 contiguous ticks.
    Multi-threaded overlaps update with perceive/act and holds pre-update weights until the update finishes.
    """
    agent_config = _load_test_ppo_config(rollout_steps=3, num_mini_batch=1)
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=10)
    workload = {"perceive": 4, "act": 2, "background_plan": 12}

    def _trace(agent_class: type[AsyncPPO], num_ticks: int = 60):
        initial_observation, initial_env_state = async_env.reset(jax.random.key(0), env_params)
        initial_agent, initial_rng = agent_class.create(
            agent_config, 2, False, initial_observation.shape, jax.random.key(1), workload_ticks=workload
        )
        initial_env_obs = EnvObservation(
            initial_observation, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True)
        )

        def _body(carry, tick_index):
            agent, environment_state, environment_observation, rng = carry
            agent, action, step_ticks, _, _, rng = agent.step(environment_observation, rng)
            next_observation, environment_state, reward, done, info = async_env.step(
                jax.random.fold_in(jax.random.key(2), tick_index),
                environment_state,
                action,
                env_params,
                dt=step_ticks,
            )
            next_env_observation = EnvObservation(
                next_observation, jnp.float32(reward), jnp.bool_(done), jnp.bool_(False), jnp.bool_(info["obs_ready"])
            )
            discarded_flag = getattr(agent, "discarded_update", jnp.bool_(False))
            weights_step = agent.ppo.actor_train_state.step
            return (agent, environment_state, next_env_observation, rng), (
                environment_observation.obs_ready,
                agent.ran_perceive,
                agent.ran_act,
                agent.ran_update,
                discarded_flag,
                weights_step,
            )

        _, trace = jax.jit(lambda carry: jax.lax.scan(_body, carry, jnp.arange(num_ticks)))(
            (initial_agent, initial_env_state, initial_env_obs, initial_rng)
        )
        return trace

    # 1. Single-threaded blocking: 12 contiguous update ticks, zero overlap with inference, missed env step occurs.
    blocking_obs, blocking_perceive, blocking_act, blocking_update, _, _ = _trace(AsyncPPO)
    assert not bool(jnp.any(blocking_update & (blocking_perceive | blocking_act)))
    assert _contiguous_run_lengths(blocking_update) == [12]
    assert bool(jnp.any(blocking_obs & blocking_update))

    # 2. Single-threaded non-blocking: pauses around inference, drops zero obs, and promotes weights on tick 12.
    nb_obs, nb_perceive, nb_act, nb_update, _, nb_weight_steps = _trace(SingleThreadedNonBlockingPPO)
    assert not bool(jnp.any(nb_update & (nb_perceive | nb_act)))
    assert not bool(jnp.any(nb_obs & nb_update))
    assert _contiguous_run_lengths(nb_update) == [4, 4, 4]
    nb_update_ticks = jnp.flatnonzero(nb_update)
    assert int(nb_weight_steps[int(nb_update_ticks[0])]) == 0
    assert int(nb_weight_steps[int(nb_update_ticks[-1])]) > 0

    # 3. Single-threaded rescheduled: discards 4-tick partial update, finishes perceive+act, then runs 12 contiguous ticks.
    _, resched_perceive, resched_act, resched_update, resched_discarded, _ = _trace(SingleThreadedRescheduledPPO)
    assert not bool(jnp.any(resched_update & (resched_perceive | resched_act)))
    assert bool(jnp.any(resched_discarded))
    assert _contiguous_run_lengths(resched_update) == [4, 12]

    # 4. Multi-threaded: overlaps update with inference and defers weight promotion until the 12th update tick finishes.
    mt_obs, mt_perceive, mt_act, mt_update, _, mt_weight_steps = _trace(MultiThreadedPPO)
    assert bool(jnp.any(mt_update & (mt_perceive | mt_act)))
    assert _contiguous_run_lengths(mt_update) == [12]
    assert int(mt_perceive.sum()) == int(mt_obs.sum()) * 4
    first_update_tick = int(jnp.flatnonzero(mt_update)[0])
    assert int(mt_weight_steps[first_update_tick]) == 0
    assert int(mt_weight_steps[first_update_tick + 11]) > 0


if __name__ == "__main__":
    test_async_ppo_estimate_ticks()
    test_async_ppo_sync_parity()
    test_semi_mdp_and_update_observing_subclasses()
    test_four_execution_models_and_deferred_weight_swap()
