"""Gather 32-seed runtime critic diagnostics across all speed ratios and +-64 decisions around updates."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import tyro
from algs.ppo import PPO, AsyncPPO, AsyncPPOObservingUpdate, SemiMDPPPO
from async_rl import AsyncEnvironment
from gymnax.wrappers.purerl import LogWrapper
from sweep import (
    ALGORITHM_SPECS,
    SweepArgs,
    _make_smdp_grid_bin_runner,
    _step_smdp_env_period,
    build_speed_ratio_schedule,
)

DiagVariant = Literal["sync", "async", "semi_mdp", "async_ppo", "async_ppo_update_observing"]
ALL_DIAG_VARIANTS: tuple[DiagVariant, ...] = (
    "sync",
    "async",
    "semi_mdp",
    "async_ppo",
    "async_ppo_update_observing",
)
CARTPOLE_MAX_EPISODE_STEPS = 500


@dataclass(frozen=True)
class CriticDiagArgs:
    """Command-line settings for 32-seed runtime critic diagnostics on CartPole-v1."""

    # Subset of PPO variants to evaluate.
    variants: tuple[DiagVariant, ...] = ALL_DIAG_VARIANTS

    # Number of independent random seeds per method and speed ratio.
    num_seeds: int = 32

    # Training environment steps before evaluating runtime critic predictions.
    train_env_steps: int = 500_000

    # Number of two-rollout (-64..+64) windows averaged per seed at 2A.
    eval_rollout_windows: int = 32

    # Number of environment-crossing transitions evaluated per seed for realized value error |V(S_t) - G_t|.
    eval_env_steps: int = 4_000

    # Output directory storing BRG value-error runs and 2A rollout TD windows on disk.
    output_dir: Path = Path(__file__).resolve().parent / "results" / "ppo_critic_diagnostics"

    # Skip ratios whose completed BRG runs and 2A rollout windows already exist on disk.
    resume: bool = True


def _sync_ratio_config() -> dict[str, int]:
    return {
        "perceive_ticks": 0,
        "search_ticks": 0,
        "act_ticks": 0,
        "update_ticks": 0,
        "env_step_ticks": 1,
        "ratio_num": 1,
        "ratio_den": 1,
    }


def _make_logged_cartpole() -> tuple[Any, LogWrapper, Any]:
    cartpole, env_params = gymnax.make("CartPole-v1")
    logged_env = LogWrapper(cartpole)
    array_params = jax.tree.map(jnp.asarray, env_params)
    return cartpole, logged_env, array_params


def _coerce_float_returns(async_env: AsyncEnvironment) -> AsyncEnvironment:
    env_state = async_env._buffer.environment_state
    env_state = env_state.replace(
        episode_returns=jnp.float32(env_state.episode_returns),
        returned_episode_returns=jnp.float32(env_state.returned_episode_returns),
    )
    return async_env.replace(_buffer=async_env._buffer.replace(environment_state=env_state))


def _advance_frozen_dt_decision(
    agent: PPO,
    async_env: AsyncEnvironment,
    action: jax.Array,
    step_dt: jax.Array,
) -> tuple[PPO, AsyncEnvironment, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance one blocking PPO or SemiMDPPPO decision while keeping network weights frozen."""
    env_step_ticks = jnp.int32(async_env.ticks_per_step)
    previous_env_step = async_env._buffer.time // env_step_ticks
    obs, next_env, reward, done, info = async_env.step(action, dt=step_dt)
    current_env_step = next_env._buffer.time // env_step_ticks
    crossed_step = jnp.bool_(info["obs_ready"])
    done_real = jnp.bool_(done) & crossed_step
    truncated_real = done_real & (
        jnp.int32(next_env._buffer.last_transition[3]["returned_episode_lengths"]) >= CARTPOLE_MAX_EPISODE_STEPS
    )
    obs_f32 = jnp.asarray(obs, jnp.float32)

    # Record outcome and next action into the rollout buffer without running PPO gradient updates.
    stored_agent = agent._store_transition(obs_f32, jnp.float32(reward), done_real, {"truncated": truncated_real})
    should_update = (stored_agent.cursor % jnp.int32(stored_agent.rollout_steps)) == jnp.int32(0)
    next_agent, next_action = stored_agent._record_decision(obs_f32)
    inference_dt = jnp.maximum(jnp.int32(1), jnp.int32(agent.perceive_ticks) + jnp.int32(agent.act_ticks))
    next_dt = inference_dt + jnp.where(
        should_update & (~done_real), jnp.int32(agent.learn_ticks), jnp.int32(0)
    )
    if isinstance(next_agent, SemiMDPPPO):
        next_agent = next_agent.replace(last_dt=next_dt)
    elapsed_steps = jnp.maximum(jnp.int32(0), current_env_step - previous_env_step)
    return next_agent, next_env, next_action, next_dt, elapsed_steps, done_real, truncated_real, obs_f32


def _step_logged_dt_env(
    async_env: AsyncEnvironment,
    action: jax.Array,
    step_dt: jax.Array,
) -> tuple[AsyncEnvironment, jax.Array, jax.Array, jax.Array, jax.Array]:
    obs, next_env, reward, done, info = async_env.step(action, dt=step_dt)
    crossed_step = jnp.bool_(info["obs_ready"])
    done_real = jnp.bool_(done) & crossed_step
    truncated_real = done_real & (
        jnp.int32(next_env._buffer.last_transition[3]["returned_episode_lengths"]) >= CARTPOLE_MAX_EPISODE_STEPS
    )
    return next_env, jnp.asarray(obs, jnp.float32), jnp.float32(reward), done_real, truncated_real


def _make_pure_dt_chunk_runner(rollout_steps: int, rollouts_per_chunk: int):
    """Collect rollouts as scan outputs without mutating agent.buffer inside the scan carry."""

    def _run_seed_chunk(
        agent: PPO,
        async_env: AsyncEnvironment,
        obs: jax.Array,
        action: jax.Array,
        log_prob: jax.Array,
        step_dt: jax.Array,
        is_semi_mdp: jax.Array,
    ):
        inference_dt = jnp.maximum(jnp.int32(1), jnp.int32(agent.perceive_ticks) + jnp.int32(agent.act_ticks))
        inference_dt_f32 = inference_dt.astype(jnp.float32)

        def _make_transition(cur_obs, cur_act, cur_logp, rw, dn, tr, next_obs, cur_dt):
            duration = jnp.where(is_semi_mdp, cur_dt.astype(jnp.float32) / inference_dt_f32, jnp.float32(1.0))
            return {
                "obs": cur_obs,
                "action": cur_act,
                "log_prob": cur_logp,
                "reward": rw,
                "done": dn,
                "truncated": tr,
                "next_obs": next_obs,
                "duration": duration,
            }

        def _collect_step(carry, _):
            cur_agent, cur_env, cur_obs, cur_act, cur_logp, cur_dt = carry
            next_env, next_obs, rw, dn, tr = _step_logged_dt_env(cur_env, cur_act, cur_dt)
            cur_agent, feat = cur_agent.perceive(next_obs)
            cur_agent, (next_act, next_logp) = cur_agent.act(feat)
            transition = _make_transition(cur_obs, cur_act, cur_logp, rw, dn, tr, next_obs, cur_dt)
            return (cur_agent, next_env, next_obs, next_act, next_logp, inference_dt), transition

        def _one_rollout(carry, _):
            (cur_agent, cur_env, cur_obs, cur_act, cur_logp, cur_dt), prefix_batch = jax.lax.scan(
                _collect_step, carry, None, length=rollout_steps - 1
            )
            next_env, next_obs, rw, dn, tr = _step_logged_dt_env(cur_env, cur_act, cur_dt)
            last_transition = _make_transition(cur_obs, cur_act, cur_logp, rw, dn, tr, next_obs, cur_dt)
            rollout_batch = jax.tree.map(
                lambda prefix, tail: jnp.concatenate((prefix, tail[None, ...]), axis=0),
                prefix_batch,
                last_transition,
            )
            updated_agent, _ = cur_agent.update(rollout_batch)
            updated_agent, feat = updated_agent.perceive(next_obs)
            updated_agent, (next_act, next_logp) = updated_agent.act(feat)
            next_dt = inference_dt + jnp.where(~dn, jnp.int32(updated_agent.learn_ticks), jnp.int32(0))
            return (updated_agent, next_env, next_obs, next_act, next_logp, next_dt), None

        (out_agent, out_env, out_obs, out_act, out_logp, out_dt), _ = jax.lax.scan(
            _one_rollout, (agent, async_env, obs, action, log_prob, step_dt), None, length=rollouts_per_chunk
        )
        return out_agent, out_env, out_obs, out_act, out_logp, out_dt

    return jax.jit(jax.vmap(_run_seed_chunk, in_axes=(0, 0, 0, 0, 0, 0, None), axis_name="_seed"))


def _build_dt_suite_runners(
    agent_cls: type[PPO],
    num_seeds: int,
    train_steps: int,
    eval_env_steps: int,
    eval_rollout_windows: int,
):
    """Compile XLA init, pure-scan rollout training, value-error, and rollout-TD kernels once."""
    cartpole, logged_env, array_params = _make_logged_cartpole()
    sweep_args = SweepArgs(algorithm="ppo", num_seeds=num_seeds, total_env_steps=train_steps)
    ppo_config = ALGORITHM_SPECS["ppo"].build_config(sweep_args)
    rollout_steps = int(ppo_config["rollout_steps"])

    def _init_seed(
        seed_value: jax.Array,
        perceive_ticks: jax.Array,
        act_ticks: jax.Array,
        update_ticks: jax.Array,
        env_step_ticks: jax.Array,
    ):
        env_key, agent_key = jax.random.split(jax.random.key(seed_value))
        async_env = AsyncEnvironment(
            logged_env,
            env_config=array_params,
            rng_key=env_key,
            default_action="repeat_last",
            ticks_per_step=env_step_ticks,
        )
        initial_obs, async_env = async_env.reset()
        async_env = _coerce_float_returns(async_env)
        obs_f32 = jnp.asarray(initial_obs, jnp.float32)
        agent = agent_cls.init(
            cartpole.num_actions,
            obs_f32,
            agent_key,
            perceive_ticks=perceive_ticks,
            act_ticks=act_ticks,
            learn_ticks=update_ticks,
            **ppo_config,
        )
        agent = agent.replace(buffer={})
        agent, feat0 = agent.perceive(obs_f32)
        agent, (first_action, first_log_prob) = agent.act(feat0)
        inference_dt = jnp.maximum(jnp.int32(1), jnp.int32(perceive_ticks) + jnp.int32(act_ticks))
        return agent, async_env, obs_f32, first_action, first_log_prob, inference_dt

    @jax.jit
    def init_row(seed_ids: jax.Array, pt: jax.Array, at: jax.Array, ut: jax.Array, et: jax.Array):
        return jax.vmap(_init_seed, in_axes=(0, None, None, None, None))(seed_ids, pt, at, ut, et)

    run_chunk = _make_pure_dt_chunk_runner(rollout_steps, 64)
    eval_value_error, eval_rollout_td = _build_dt_evaluators(
        cartpole.num_actions, logged_env, array_params, rollout_steps, eval_env_steps, eval_rollout_windows
    )
    return init_row, run_chunk, eval_value_error, eval_rollout_td


def _restore_eval_dt_agent(agent: PPO, action_dim: int, initial_obs: jax.Array) -> PPO:
    prototype = agent._buffer_prototype(agent._format_obs(initial_obs), action_dim=action_dim)
    buffer = jax.tree.map(lambda leaf: jnp.zeros((int(agent.rollout_steps), *leaf.shape), leaf.dtype), prototype)
    return agent.replace(buffer=buffer, cursor=jnp.int32(0))


def _build_dt_evaluators(
    action_dim: int,
    logged_env: LogWrapper,
    array_params: Any,
    rollout_steps: int,
    eval_env_steps: int,
    eval_rollout_windows: int,
):
    total_transitions = eval_env_steps + CARTPOLE_MAX_EPISODE_STEPS
    warmup_cycles = 2
    recorded_cycles = eval_rollout_windows + 2

    @jax.jit
    def eval_value_error(agents: PPO, seed_ids: jax.Array, env_step_ticks: jax.Array):
        def _eval_seed(agent: PPO, seed_value: jax.Array):
            async_env = AsyncEnvironment(
                logged_env,
                env_config=array_params,
                rng_key=jax.random.key(20_000 + seed_value),
                default_action="repeat_last",
                ticks_per_step=env_step_ticks,
            )
            initial_obs, async_env = async_env.reset()
            async_env = _coerce_float_returns(async_env)
            obs0_f32 = jnp.asarray(initial_obs, jnp.float32)
            eval_agent = _restore_eval_dt_agent(agent, action_dim, obs0_f32)
            eval_agent, first_action, first_meta = eval_agent.step(obs0_f32)

            def _scan_crossing(carry, _):
                cur_agent, cur_env, cur_action, cur_dt = carry
                current_obs = jnp.asarray(cur_env._buffer.last_transition[0], jnp.float32)
                value_prediction = cur_agent.value(current_obs)

                # Advance sub-step polls until at least one environment step completes.
                def _poll_body(loop_state):
                    l_agent, l_env, l_action, l_dt, _, _, _, _ = loop_state
                    return _advance_frozen_dt_decision(l_agent, l_env, l_action, l_dt)

                init_loop = _advance_frozen_dt_decision(cur_agent, cur_env, cur_action, cur_dt)
                (
                    next_agent,
                    next_env,
                    next_action,
                    next_dt,
                    elapsed_steps,
                    done_real,
                    truncated_real,
                    next_obs,
                ) = jax.lax.while_loop(lambda state: state[4] == 0, _poll_body, init_loop)
                return (next_agent, next_env, next_action, next_dt), (
                    value_prediction,
                    elapsed_steps,
                    done_real,
                    truncated_real,
                    next_obs,
                )

            _, (value_predictions, elapsed_steps, dones, truncateds, next_observations) = jax.lax.scan(
                _scan_crossing,
                (eval_agent, async_env, first_action, jnp.int32(first_meta["dt"])),
                None,
                length=total_transitions,
            )

            def _backward_return(next_return: jax.Array, transition):
                step_count, done_flag, truncated_flag, next_obs = transition
                step_discount = jnp.float32(agent.gamma) ** step_count.astype(jnp.float32)
                step_return = (1.0 - step_discount) / (1.0 - jnp.float32(agent.gamma))
                bootstrap = jnp.where(
                    done_flag,
                    jnp.where(truncated_flag, agent.value(next_obs), jnp.float32(0.0)),
                    next_return,
                )
                realized = step_return + step_discount * bootstrap
                return realized, realized

            _, realized_returns = jax.lax.scan(
                _backward_return,
                agent.value(next_observations[-1]),
                (elapsed_steps, dones, truncateds, next_observations),
                reverse=True,
            )
            diffs = value_predictions[:eval_env_steps] - realized_returns[:eval_env_steps]
            return jnp.mean(jnp.abs(diffs)), jnp.mean(diffs)

        return jax.vmap(_eval_seed, axis_name="_seed")(agents, seed_ids)

    @jax.jit
    def eval_rollout_td(agents: PPO, seed_ids: jax.Array, env_step_ticks: jax.Array):
        def _eval_seed(agent: PPO, seed_value: jax.Array):
            async_env = AsyncEnvironment(
                logged_env,
                env_config=array_params,
                rng_key=jax.random.key(10_000 + seed_value),
                default_action="repeat_last",
                ticks_per_step=env_step_ticks,
            )
            initial_obs, async_env = async_env.reset()
            async_env = _coerce_float_returns(async_env)
            obs0_f32 = jnp.asarray(initial_obs, jnp.float32)
            eval_agent = _restore_eval_dt_agent(agent, action_dim, obs0_f32)
            eval_agent, first_action, first_meta = eval_agent.step(obs0_f32)
            bound_network = agent.architecture.bind(agent.train_state.params)

            def _one_cycle(carry, _):
                cur_agent, cur_env, cur_action, cur_dt = carry

                def _step_once(step_carry, _):
                    s_agent, s_env, s_action, s_dt = step_carry
                    n_agent, n_env, n_action, n_dt, *_ = _advance_frozen_dt_decision(
                        s_agent, s_env, s_action, s_dt
                    )
                    return (n_agent, n_env, n_action, n_dt), None

                (after_agent, after_env, after_action, after_dt), _ = jax.lax.scan(
                    _step_once, (cur_agent, cur_env, cur_action, cur_dt), None, length=rollout_steps
                )
                buf = after_agent.buffer
                values = bound_network.value_estimate(buf["obs"])
                next_values = bound_network.value_estimate(buf["next_obs"])
                discounts = after_agent._discounts(buf)
                not_terminated = 1.0 - (buf["done"] & (~buf["truncated"])).astype(jnp.float32)
                abs_td = jnp.abs(buf["reward"] + discounts * next_values * not_terminated - values)
                return (after_agent, after_env, after_action, after_dt), abs_td

            carry0 = (eval_agent, async_env, first_action, jnp.int32(first_meta["dt"]))
            warm_carry, _ = jax.lax.scan(_one_cycle, carry0, None, length=warmup_cycles)
            _, cycle_abs_td = jax.lax.scan(_one_cycle, warm_carry, None, length=recorded_cycles)
            windows = jnp.concatenate(
                (cycle_abs_td[:-2], cycle_abs_td[1:-1], cycle_abs_td[2:, :1]),
                axis=-1,
            )
            return jnp.mean(windows, axis=0)

        return jax.vmap(_eval_seed, axis_name="_seed")(agents, seed_ids)

    return eval_value_error, eval_rollout_td


def _train_dt_agents(
    variant: Literal["sync", "async", "semi_mdp"],
    ratio_cfg: dict[str, int],
    num_seeds: int,
    train_steps: int,
    *,
    seed_offset: int = 0,
) -> PPO:
    """Train one speed ratio across num_seeds for callers such as render_ppo_comparison_video."""
    cartpole, _, _ = _make_logged_cartpole()
    agent_cls = SemiMDPPPO if variant == "semi_mdp" else PPO
    init_row, run_chunk, _, _ = _build_dt_suite_runners(agent_cls, num_seeds, train_steps, 100, 2)
    seed_ids = jnp.arange(seed_offset, seed_offset + num_seeds, dtype=jnp.int32)
    et_scalar = jnp.int32(ratio_cfg["env_step_ticks"])
    is_semi_mdp = jnp.bool_(variant == "semi_mdp")
    state = init_row(
        seed_ids,
        jnp.int32(ratio_cfg["perceive_ticks"]),
        jnp.int32(ratio_cfg["act_ticks"]),
        jnp.int32(ratio_cfg["update_ticks"]),
        et_scalar,
    )
    while int(jnp.min(state[1]._buffer.time // et_scalar)) < train_steps:
        state = run_chunk(*state, is_semi_mdp)
    obs_proto = jnp.zeros((4,), dtype=jnp.float32)
    return jax.vmap(lambda ag: _restore_eval_dt_agent(ag, cartpole.num_actions, obs_proto))(state[0])


def _make_frozen_async_eval_agent(
    agent: AsyncPPO, action_dim: int, initial_obs: jax.Array, rng_key: jax.Array
) -> AsyncPPO:
    frozen_params = agent.train_state.params
    fresh_agent = agent.init(
        action_dim,
        initial_obs,
        rng_key,
        rollout_steps=int(agent.rollout_steps),
        epochs=1,
        num_mini_batch=1,
        entropy_coef=agent.entropy_coef,
        perceive_ticks=agent.perceive_ticks,
        act_ticks=agent.act_ticks,
        learn_ticks=agent.learn_ticks,
    )
    return fresh_agent.replace(
        train_state=fresh_agent.train_state.replace(params=frozen_params),
        pending_params=frozen_params,
    )


def _build_async_suite_runners(
    agent_cls: type[AsyncPPO],
    num_seeds: int,
    train_steps: int,
    eval_env_steps: int,
    eval_rollout_windows: int,
):
    """Compile XLA init, multi-tick/single-tick training, value-error, and rollout-TD kernels once."""
    cartpole, logged_env, array_params = _make_logged_cartpole()
    sweep_args = SweepArgs(algorithm="ppo", num_seeds=num_seeds, total_env_steps=train_steps)
    ppo_config = ALGORITHM_SPECS["ppo"].build_config(sweep_args)
    rollout_steps = int(ppo_config["rollout_steps"])
    bin_length = 10_000
    num_bins = max(1, train_steps // bin_length)

    def _init_seed(
        seed_value: jax.Array,
        perceive_ticks: jax.Array,
        act_ticks: jax.Array,
        update_ticks: jax.Array,
        env_step_ticks: jax.Array,
    ):
        env_key, agent_key = jax.random.split(jax.random.key(seed_value))
        async_env = AsyncEnvironment(
            logged_env,
            env_config=array_params,
            rng_key=env_key,
            default_action="repeat_last",
            ticks_per_step=env_step_ticks,
        )
        initial_obs, async_env = async_env.reset()
        obs_f32 = jnp.asarray(initial_obs, jnp.float32)
        agent = agent_cls.init(
            cartpole.num_actions,
            obs_f32,
            agent_key,
            perceive_ticks=perceive_ticks,
            act_ticks=act_ticks,
            learn_ticks=update_ticks,
            **ppo_config,
        )
        return agent, async_env, obs_f32, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False)

    @jax.jit
    def init_row(seed_ids: jax.Array, pt: jax.Array, at: jax.Array, ut: jax.Array, et: jax.Array):
        seeded = jax.vmap(_init_seed, in_axes=(0, None, None, None, None))(seed_ids, pt, at, ut, et)
        return jax.tree.map(lambda leaf: leaf[None, ...], seeded)

    run_bin_multi = _make_smdp_grid_bin_runner(
        num_seeds, len(agent_cls.metric_names), bin_length, CARTPOLE_MAX_EPISODE_STEPS, single_tick=False
    )
    run_bin_single = _make_smdp_grid_bin_runner(
        num_seeds, len(agent_cls.metric_names), bin_length, CARTPOLE_MAX_EPISODE_STEPS, single_tick=True
    )
    target_cycles, eval_value_error, eval_rollout_td = _build_async_evaluators(
        cartpole.num_actions, logged_env, array_params, rollout_steps, eval_env_steps, eval_rollout_windows
    )
    return init_row, run_bin_multi, run_bin_single, num_bins, target_cycles, eval_value_error, eval_rollout_td


def _build_async_evaluators(
    action_dim: int,
    logged_env: LogWrapper,
    array_params: Any,
    rollout_steps: int,
    eval_env_steps: int,
    eval_rollout_windows: int,
):
    total_periods = eval_env_steps + CARTPOLE_MAX_EPISODE_STEPS
    warmup_cycles = 2
    target_cycles = warmup_cycles + eval_rollout_windows + 2
    max_env_periods = (target_cycles + 6) * (rollout_steps + 20)

    @jax.jit
    def eval_value_error(agents: AsyncPPO, seed_ids: jax.Array, env_step_ticks: jax.Array):
        def _eval_seed(agent: AsyncPPO, seed_value: jax.Array):
            async_env = AsyncEnvironment(
                logged_env,
                env_config=array_params,
                rng_key=jax.random.key(20_000 + seed_value),
                default_action="repeat_last",
                ticks_per_step=env_step_ticks,
            )
            initial_obs, async_env = async_env.reset()
            obs_f32 = jnp.asarray(initial_obs, jnp.float32)
            frozen_params = agent.train_state.params
            eval_agent = _make_frozen_async_eval_agent(
                agent, action_dim, obs_f32, jax.random.key(30_000 + seed_value)
            )

            def _step_period(carry, _):
                cur_agent, cur_env, cur_obs, cur_reward, cur_done, cur_truncated = carry
                value_prediction = cur_agent.value(cur_obs)
                next_agent, next_env, next_obs, next_reward, next_done, next_truncated, *_ = _step_smdp_env_period(
                    cur_agent,
                    cur_env,
                    cur_obs,
                    cur_reward,
                    cur_done,
                    cur_truncated,
                    CARTPOLE_MAX_EPISODE_STEPS,
                )
                next_agent = next_agent.replace(
                    train_state=next_agent.train_state.replace(params=frozen_params),
                    pending_params=frozen_params,
                )
                return (next_agent, next_env, next_obs, next_reward, next_done, next_truncated), (
                    value_prediction,
                    next_reward,
                    next_done,
                    next_truncated,
                    next_obs,
                )

            _, (value_predictions, rewards, dones, truncateds, next_observations) = jax.lax.scan(
                _step_period,
                (eval_agent, async_env, obs_f32, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False)),
                None,
                length=total_periods,
            )

            def _backward_return(next_return: jax.Array, transition):
                step_reward, done_flag, truncated_flag, next_obs = transition
                bootstrap = jnp.where(
                    done_flag,
                    jnp.where(truncated_flag, eval_agent.value(next_obs), jnp.float32(0.0)),
                    next_return,
                )
                realized = step_reward + jnp.float32(eval_agent.gamma) * bootstrap
                return realized, realized

            _, realized_returns = jax.lax.scan(
                _backward_return,
                eval_agent.value(next_observations[-1]),
                (rewards, dones, truncateds, next_observations),
                reverse=True,
            )
            diffs = value_predictions[:eval_env_steps] - realized_returns[:eval_env_steps]
            return jnp.mean(jnp.abs(diffs)), jnp.mean(diffs)

        return jax.vmap(_eval_seed, axis_name="_seed")(agents, seed_ids)

    @jax.jit
    def eval_rollout_td(agents: AsyncPPO, seed_ids: jax.Array, env_step_ticks: jax.Array):
        def _eval_seed(agent: AsyncPPO, seed_value: jax.Array):
            async_env = AsyncEnvironment(
                logged_env,
                env_config=array_params,
                rng_key=jax.random.key(10_000 + seed_value),
                default_action="repeat_last",
                ticks_per_step=env_step_ticks,
            )
            initial_obs, async_env = async_env.reset()
            obs_f32 = jnp.asarray(initial_obs, jnp.float32)
            frozen_params = agent.train_state.params
            bound_network = agent.architecture.bind(frozen_params)
            eval_agent = _make_frozen_async_eval_agent(
                agent, action_dim, obs_f32, jax.random.key(30_000 + seed_value)
            )

            def _step_period(carry, _):
                cur_agent, cur_env, cur_obs, cur_reward, cur_done, cur_truncated, cycle_history, cycle_count = carry
                (
                    next_agent,
                    next_env,
                    next_obs,
                    next_reward,
                    next_done,
                    next_truncated,
                    _,
                    _,
                    learn_metrics,
                ) = _step_smdp_env_period(
                    cur_agent,
                    cur_env,
                    cur_obs,
                    cur_reward,
                    cur_done,
                    cur_truncated,
                    CARTPOLE_MAX_EPISODE_STEPS,
                )
                next_agent = next_agent.replace(
                    train_state=next_agent.train_state.replace(params=frozen_params),
                    pending_params=frozen_params,
                )
                updated_now = (~jnp.isnan(learn_metrics[0])) & (cycle_count < target_cycles)

                def _record_cycle(state):
                    history, count = state
                    buf = next_agent.buffer
                    values = bound_network.value_estimate(buf["obs"])
                    next_values = bound_network.value_estimate(buf["next_obs"])
                    discounts = next_agent._discounts(buf)
                    not_terminated = 1.0 - (buf["done"] & (~buf["truncated"])).astype(jnp.float32)
                    abs_td = jnp.abs(buf["reward"] + discounts * next_values * not_terminated - values)
                    return history.at[count].set(abs_td), count + jnp.int32(1)

                cycle_history, cycle_count = jax.lax.cond(
                    updated_now,
                    _record_cycle,
                    lambda state: state,
                    (cycle_history, cycle_count),
                )
                return (
                    next_agent,
                    next_env,
                    next_obs,
                    next_reward,
                    next_done,
                    next_truncated,
                    cycle_history,
                    cycle_count,
                ), None

            empty_history = jnp.zeros((target_cycles, rollout_steps), dtype=jnp.float32)
            (*_rest, cycle_history, cycle_count), _ = jax.lax.scan(
                _step_period,
                (
                    eval_agent,
                    async_env,
                    obs_f32,
                    jnp.float32(0.0),
                    jnp.bool_(False),
                    jnp.bool_(False),
                    empty_history,
                    jnp.int32(0),
                ),
                None,
                length=max_env_periods,
            )
            steady = cycle_history[warmup_cycles:]
            windows = jnp.concatenate((steady[:-2], steady[1:-1], steady[2:, :1]), axis=-1)
            return jnp.mean(windows, axis=0), cycle_count

        return jax.vmap(_eval_seed, axis_name="_seed")(agents, seed_ids)

    return target_cycles, eval_value_error, eval_rollout_td


def _train_async_agents(
    variant: Literal["async_ppo", "async_ppo_update_observing"],
    ratio_cfg: dict[str, int],
    num_seeds: int,
    train_steps: int,
    *,
    seed_offset: int = 0,
) -> AsyncPPO:
    """Train one speed ratio across num_seeds for callers such as render_ppo_comparison_video."""
    agent_cls = AsyncPPO if variant == "async_ppo" else AsyncPPOObservingUpdate
    init_row, run_bin_multi, run_bin_single, num_bins, *_ = _build_async_suite_runners(
        agent_cls, num_seeds, train_steps, 100, 2
    )
    seed_ids = jnp.arange(seed_offset, seed_offset + num_seeds, dtype=jnp.int32)
    agents, envs, obs, rewards, dones, truncateds = init_row(
        seed_ids,
        jnp.int32(ratio_cfg["perceive_ticks"]),
        jnp.int32(ratio_cfg["act_ticks"]),
        jnp.int32(ratio_cfg["update_ticks"]),
        jnp.int32(ratio_cfg["env_step_ticks"]),
    )
    true_obs = obs
    runner = run_bin_single if int(ratio_cfg["env_step_ticks"]) == 1 else run_bin_multi
    for _ in range(num_bins):
        agents, envs, obs, true_obs, rewards, dones, truncateds, _, _, _ = runner(
            agents, envs, obs, true_obs, rewards, dones, truncateds
        )
    return jax.tree.map(lambda leaf: leaf[0], agents)


def _ratio_complete(
    output_dir: Path,
    variant: DiagVariant,
    ratio_index: int,
    ratio_cfg: dict[str, int],
    num_seeds: int,
) -> bool:
    variant_dir = output_dir / variant
    start_id = ratio_index * num_seeds
    for seed_index in range(num_seeds):
        if not (variant_dir / f"config-{start_id + seed_index}" / "metrics.jsonl").exists():
            return False
    needs_td = variant == "sync" or (ratio_cfg["ratio_num"] == 2 and ratio_cfg["ratio_den"] == 1)
    if needs_td:
        td_dir = output_dir / "rollout_td_2a" / variant
        if len(list(td_dir.glob("seed-*.json"))) < num_seeds:
            return False
    return True


def _write_brg_ratio_metrics(
    variant_dir: Path,
    ratio_index: int,
    ratio_cfg: dict[str, int],
    learning_sync_ratio: float,
    train_env_steps: int,
    abs_errors: np.ndarray,
    signed_biases: np.ndarray,
) -> None:
    num_seeds = int(abs_errors.shape[0])
    for seed_index in range(num_seeds):
        config_dir = variant_dir / f"config-{ratio_index * num_seeds + seed_index}"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "ratio_num": ratio_cfg["ratio_num"],
            "ratio_den": ratio_cfg["ratio_den"],
            "seed": seed_index,
            "learning_sync_ratio": learning_sync_ratio,
        }
        metrics_payload = {
            "step": train_env_steps,
            "value_error": float(abs_errors[seed_index]),
            "signed_value_bias": float(signed_biases[seed_index]),
        }
        (config_dir / "config.json").write_text(json.dumps(config_payload))
        (config_dir / "metrics.jsonl").write_text(json.dumps(metrics_payload) + "\n")


def _write_rollout_td_windows(output_dir: Path, variant: DiagVariant, td_windows: np.ndarray) -> None:
    td_dir = output_dir / "rollout_td_2a" / variant
    td_dir.mkdir(parents=True, exist_ok=True)
    for seed_index in range(td_windows.shape[0]):
        payload = {
            "seed": seed_index,
            "variant": variant,
            "online_abs_td": td_windows[seed_index].tolist(),
        }
        (td_dir / f"seed-{seed_index:02d}.json").write_text(json.dumps(payload))


def _run_dt_variant_diagnostics(
    variant: Literal["sync", "async", "semi_mdp"],
    schedule: list[dict[str, int]],
    learning_sync_ratio: float,
    args: CriticDiagArgs,
) -> None:
    agent_cls = SemiMDPPPO if variant == "semi_mdp" else PPO
    target_ratios = [_sync_ratio_config()] if variant == "sync" else schedule
    if args.resume and all(
        _ratio_complete(args.output_dir, variant, idx, cfg, args.num_seeds)
        for idx, cfg in enumerate(target_ratios)
    ):
        print(f"[critic_diag {variant}] already complete", flush=True)
        return

    init_row, run_chunk, eval_value_error, eval_rollout_td = _build_dt_suite_runners(
        agent_cls, args.num_seeds, args.train_env_steps, args.eval_env_steps, args.eval_rollout_windows
    )
    seed_ids = jnp.arange(args.num_seeds, dtype=jnp.int32)
    is_semi_mdp = jnp.bool_(variant == "semi_mdp")
    variant_dir = args.output_dir / variant

    for ratio_index, ratio_cfg in enumerate(target_ratios):
        if args.resume and _ratio_complete(args.output_dir, variant, ratio_index, ratio_cfg, args.num_seeds):
            continue
        t0 = time.perf_counter()
        et_scalar = jnp.int32(ratio_cfg["env_step_ticks"])
        state = init_row(
            seed_ids,
            jnp.int32(ratio_cfg["perceive_ticks"]),
            jnp.int32(ratio_cfg["act_ticks"]),
            jnp.int32(ratio_cfg["update_ticks"]),
            et_scalar,
        )
        while int(jnp.min(state[1]._buffer.time // et_scalar)) < args.train_env_steps:
            state = run_chunk(*state, is_semi_mdp)
        trained_agents = state[0]
        abs_errors, signed_biases = eval_value_error(trained_agents, seed_ids, et_scalar)
        abs_np, bias_np = np.asarray(abs_errors), np.asarray(signed_biases)
        _write_brg_ratio_metrics(
            variant_dir, ratio_index, ratio_cfg, learning_sync_ratio, args.train_env_steps, abs_np, bias_np
        )
        if variant == "sync" or (ratio_cfg["ratio_num"] == 2 and ratio_cfg["ratio_den"] == 1):
            td_windows = np.asarray(eval_rollout_td(trained_agents, seed_ids, et_scalar))
            _write_rollout_td_windows(args.output_dir, variant, td_windows)
        tag = "sync" if variant == "sync" else f"{ratio_cfg['ratio_num']}:{ratio_cfg['ratio_den']}"
        print(
            f"[critic_diag {variant} {tag}] {time.perf_counter() - t0:.1f}s | |V-G|={float(np.mean(abs_np)):.2f}",
            flush=True,
        )


def _run_async_variant_diagnostics(
    variant: Literal["async_ppo", "async_ppo_update_observing"],
    schedule: list[dict[str, int]],
    learning_sync_ratio: float,
    args: CriticDiagArgs,
) -> None:
    if args.resume and all(
        _ratio_complete(args.output_dir, variant, idx, cfg, args.num_seeds)
        for idx, cfg in enumerate(schedule)
    ):
        print(f"[critic_diag {variant}] already complete", flush=True)
        return

    agent_cls = AsyncPPO if variant == "async_ppo" else AsyncPPOObservingUpdate
    (
        init_row,
        run_bin_multi,
        run_bin_single,
        num_bins,
        target_cycles,
        eval_value_error,
        eval_rollout_td,
    ) = _build_async_suite_runners(
        agent_cls, args.num_seeds, args.train_env_steps, args.eval_env_steps, args.eval_rollout_windows
    )
    seed_ids = jnp.arange(args.num_seeds, dtype=jnp.int32)
    variant_dir = args.output_dir / variant

    for ratio_index, ratio_cfg in enumerate(schedule):
        if args.resume and _ratio_complete(args.output_dir, variant, ratio_index, ratio_cfg, args.num_seeds):
            continue
        t0 = time.perf_counter()
        et_scalar = jnp.int32(ratio_cfg["env_step_ticks"])
        agents, envs, obs, rewards, dones, truncateds = init_row(
            seed_ids,
            jnp.int32(ratio_cfg["perceive_ticks"]),
            jnp.int32(ratio_cfg["act_ticks"]),
            jnp.int32(ratio_cfg["update_ticks"]),
            et_scalar,
        )
        true_obs = obs
        runner = run_bin_single if int(ratio_cfg["env_step_ticks"]) == 1 else run_bin_multi
        for _ in range(num_bins):
            agents, envs, obs, true_obs, rewards, dones, truncateds, _, _, _ = runner(
                agents, envs, obs, true_obs, rewards, dones, truncateds
            )
        trained_agents = jax.tree.map(lambda leaf: leaf[0], agents)
        abs_errors, signed_biases = eval_value_error(trained_agents, seed_ids, et_scalar)
        abs_np, bias_np = np.asarray(abs_errors), np.asarray(signed_biases)
        _write_brg_ratio_metrics(
            variant_dir, ratio_index, ratio_cfg, learning_sync_ratio, args.train_env_steps, abs_np, bias_np
        )
        if ratio_cfg["ratio_num"] == 2 and ratio_cfg["ratio_den"] == 1:
            td_windows, counts = eval_rollout_td(trained_agents, seed_ids, et_scalar)
            if int(np.min(counts)) < target_cycles:
                raise RuntimeError(f"Insufficient rollout cycles ({int(np.min(counts))} < {target_cycles})")
            _write_rollout_td_windows(args.output_dir, variant, np.asarray(td_windows))
        tag = f"{ratio_cfg['ratio_num']}:{ratio_cfg['ratio_den']}"
        print(
            f"[critic_diag {variant} {tag}] {time.perf_counter() - t0:.1f}s | |V-G|={float(np.mean(abs_np)):.2f}",
            flush=True,
        )


def main(args: CriticDiagArgs) -> None:
    """Train 32 seeds across all speed ratios and save runtime critic diagnostics to disk."""
    schedule, learning_sync_ratio = build_speed_ratio_schedule((1, 0, 1, 26))
    for variant in args.variants:
        match variant:
            case "sync" | "async" | "semi_mdp":
                _run_dt_variant_diagnostics(variant, schedule, learning_sync_ratio, args)
            case "async_ppo" | "async_ppo_update_observing":
                _run_async_variant_diagnostics(variant, schedule, learning_sync_ratio, args)
            case _:
                raise ValueError(f"Unsupported diagnostic variant: {variant!r}")


if __name__ == "__main__":
    main(tyro.cli(CriticDiagArgs))
