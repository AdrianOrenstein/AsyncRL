"""Shared BRG CartPole-v1 speed-ratio sweep for PPO, TreeQN, TreeAC, and QRC."""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnax
import jax
import jax.numpy as jnp
import tyro
from algs.ppo import AsyncPPO, SemiMDPPPO, UpdateObservingPPO
from algs.qrc import AsyncQRC, QRCConfig, SemiMDPQRC, UpdateObservingQRC
from algs.stream_spr import (
    AsyncQRCSPR,
    AsyncStreamQSPR,
    SemiMDPQRCSPR,
    SemiMDPStreamQSPR,
    StreamSPRConfig,
    UpdateObservingQRCSPR,
    UpdateObservingStreamQSPR,
)
from algs.treeqn import AsyncTreeQN, SemiMDPTreeQN, TreeQNConfig, UpdateObservingTreeQN
from async_rl import AsyncEnvironment
from brg.experiment import Experiment
from brg.experiment._scan import CallbackCheckRateWarning, SlowChunkWarning
from sim.sim import EnvObservation, accumulate_discounted_reward, clear_all_tick_flags
from src.configs.ExpConfig import ExpConfig

warnings.filterwarnings("ignore", category=CallbackCheckRateWarning)
warnings.filterwarnings("ignore", category=SlowChunkWarning)

AlgorithmName = Literal["ppo", "treeqn", "treeac", "qrc", "qrc_spr", "streamq_spr"]
VariantName = Literal["sync", "async", "async_smdp", "async_smdp_update_observing"]

# Exact rational speed ratios from 16A to 16E matching the paper x-axis grid.
DEFAULT_RATIOS: tuple[tuple[int, int], ...] = (
    (16, 1),
    (10, 1),
    (8, 1),
    (6, 1),
    (4, 1),
    (3, 1),
    (2, 1),
    (3, 2),
    (1, 1),
    (1, 2),
    (1, 4),
    (1, 8),
    (1, 16),
)

ALL_VARIANTS: tuple[VariantName, ...] = ("sync", "async", "async_smdp", "async_smdp_update_observing")


@dataclass(frozen=True)
class SweepArgs:
    """Command-line settings for a CartPole-v1 speed-ratio sweep."""

    # Low-level learning algorithm to sweep.
    algorithm: AlgorithmName = "ppo"

    # Subset of variants to execute (defaults to all four: sync, async, async_smdp, async_smdp_update_observing).
    variants: tuple[VariantName, ...] = ALL_VARIANTS

    # Number of independent random seeds per speed ratio.
    num_seeds: int = 32

    # Total environment steps executed per seed and speed ratio.
    total_env_steps: int = 1_000_000

    # Number of logging intervals across total_env_steps.
    num_eval_bins: int = 125

    # PPO rollout length (used when algorithm is "ppo").
    rollout_steps: int = 64

    # Path to the base jax_reference PPO YAML configuration.
    config_path: Path = Path("/app/jax_reference/exp_configs/gymnax/ppo.yaml")

    # Root directory where BRG writes per-algorithm and per-variant config/metrics outputs.
    output_dir: Path = Path(__file__).resolve().parent / "results"

    # Optional index of one cadence group to execute (None runs all cadence groups).
    group_index: int | None = None

    # Optional slice of cadence groups as (start, stop) exclusive bounds for GPU parallelism.
    group_slice: tuple[int, int] | None = None


@dataclass(frozen=True)
class AlgorithmSpec:
    """Declarative binding for one learning algorithm across all four sweep variants."""

    name: AlgorithmName
    display_name: str
    # Base unit ticks: (perceive, decision_time_plan, act, update).
    base_ticks: tuple[int, int, int, int]
    update_timer_name: Literal["background_plan", "learn"]
    # Batch size for deferred BRG on_steps updates (1 means streaming update on every transition).
    batch_period: Callable[[Any], int]
    variant_classes: dict[VariantName, type[Any]]
    build_config: Callable[[SweepArgs], Any]
    create_agent: Callable[
        [type[Any], Any, int, tuple[int, ...], jax.Array, dict[str, int], float, bool], tuple[Any, jax.Array]
    ]
    discount_gamma: Callable[[Any], float]


def build_speed_ratio_schedule(
    base_ticks: tuple[int, int, int, int],
    ratios: tuple[tuple[int, int], ...] = DEFAULT_RATIOS,
) -> tuple[list[dict[str, int]], float]:
    """Scale integer workload and environment-step periods to match each exact speed ratio."""
    perceive, search, act, update = base_ticks
    inference = perceive + search + act
    learning_sync_ratio = (inference + update) / float(inference)
    schedule: list[dict[str, int]] = []
    for num, den in ratios:
        divisor = math.gcd(inference * num, den)
        scale = den // divisor
        env_step_ticks = (inference * num) // divisor
        schedule.append(
            {
                "perceive_ticks": perceive * scale,
                "search_ticks": search * scale,
                "act_ticks": act * scale,
                "update_ticks": update * scale,
                "env_step_ticks": env_step_ticks,
                "ratio_num": num,
                "ratio_den": den,
            }
        )
    return schedule, learning_sync_ratio


def _step_scalar_timers(
    p_left: int,
    s_left: int,
    a_left: int,
    u_left: int,
    has_prev: bool,
    upd_pending: bool,
    pt: int,
    st: int,
    at: int,
    ut: int,
) -> tuple[int, int, int, int, bool, bool]:
    """Advance scalar perceive/search/act countdowns by one tick, arming pending update when act finishes."""
    promoted = False
    if p_left > 0:
        p_left -= 1
        if p_left == 0:
            s_left = st
            if s_left == 0:
                a_left = at
                promoted = a_left == 0
    elif s_left > 0:
        s_left -= 1
        if s_left == 0:
            a_left = at
            promoted = a_left == 0
    elif a_left > 0:
        a_left -= 1
        promoted = a_left == 0
    if promoted:
        has_prev = True
        if upd_pending:
            u_left = ut
            upd_pending = False
    return p_left, s_left, a_left, u_left, has_prev, upd_pending


def _start_scalar_inference(
    pt: int, st: int, at: int, ut: int, s_left: int, a_left: int, u_left: int, has_prev: bool, upd_pending: bool
) -> tuple[int, int, int, int, bool, bool]:
    if pt > 0:
        return pt, s_left, a_left, u_left, has_prev, upd_pending
    if st > 0:
        return 0, st, a_left, u_left, has_prev, upd_pending
    if at > 0:
        return 0, 0, at, u_left, has_prev, upd_pending
    if upd_pending:
        return 0, 0, 0, ut, True, False
    return 0, 0, 0, u_left, True, upd_pending


def compute_update_cadence(ratio_cfg: dict[str, int], rollout_steps: int) -> tuple[int, int]:
    """Compute exact (first_full_step, cycle_period) in 1-indexed env steps for a fixed ratio."""
    pt, st, at = ratio_cfg["perceive_ticks"], ratio_cfg["search_ticks"], ratio_cfg["act_ticks"]
    ut, et = ratio_cfg["update_ticks"], ratio_cfg["env_step_ticks"]
    p_left = s_left = a_left = u_left = buf_cursor = 0
    upd_pending = has_prev = False
    full_steps: list[int] = []

    for env_step in range(1, max(4000, rollout_steps * 80) + 1):
        for tick_idx in range(et):
            if u_left > 0:
                u_left -= 1
                continue
            idle = (p_left == 0) and (s_left == 0) and (a_left == 0)
            if idle and (tick_idx == 0):
                p_left, s_left, a_left, u_left, has_prev, upd_pending = _start_scalar_inference(
                    pt, st, at, ut, s_left, a_left, u_left, has_prev, upd_pending
                )
            p_left, s_left, a_left, u_left, has_prev, upd_pending = _step_scalar_timers(
                p_left, s_left, a_left, u_left, has_prev, upd_pending, pt, st, at, ut
            )

        was_upd = u_left > 0
        blocked = (p_left > 0) or (s_left > 0) or (a_left > 0) or was_upd
        if has_prev and not blocked:
            buf_cursor += 1
            if buf_cursor == rollout_steps:
                buf_cursor = 0
                full_steps.append(env_step)
                has_prev = False
                if ut > 0:
                    upd_pending = True
                if len(full_steps) >= 5:
                    break

    diffs = {full_steps[i + 1] - full_steps[i] for i in range(len(full_steps) - 1)}
    if len(diffs) != 1:
        raise RuntimeError(f"Non-periodic update cadence {diffs} for ratio {ratio_cfg}")
    return full_steps[0], diffs.pop()


def load_ppo_config(args: SweepArgs) -> Any:
    """Load the jax_reference PPO config with learning rates scaled to args.rollout_steps."""
    overrides = [
        f"agent_config.total_steps={args.total_env_steps}",
        f"agent_config.logging_freq={args.total_env_steps}",
        "agent_config.actor_network_config.shared_weights_blocks=False",
        "agent_config.actor_network_config.num_blocks=1",
        "agent_config.critic_network_config.shared_weights_blocks=False",
        "agent_config.critic_network_config.num_blocks=1",
    ]
    base_config = ExpConfig.get_exp_configs(args.config_path, overrides).agent_config
    lr_scale = args.rollout_steps / float(base_config.rollout_steps)
    return base_config.replace(
        rollout_steps=args.rollout_steps,
        actor_lr=base_config.actor_lr * lr_scale,
        critic_lr=base_config.critic_lr * lr_scale,
    )


def _create_ppo(
    cls: type[Any],
    config: Any,
    action_dim: int,
    obs_shape: tuple[int, ...],
    key: jax.Array,
    workload_ticks: dict[str, int],
    reward_gamma: float,
    defer_update: bool,
) -> tuple[Any, jax.Array]:
    return cls.create(
        config,
        action_dim,
        False,
        obs_shape,
        key,
        workload_ticks=workload_ticks,
        agent_discount_factor=reward_gamma,
        on_missed_interaction=accumulate_discounted_reward,
        defer_update=defer_update,
    )


def _create_tree(
    cls: type[Any],
    config: Any,
    action_dim: int,
    obs_shape: tuple[int, ...],
    key: jax.Array,
    workload_ticks: dict[str, int],
    reward_gamma: float,
    defer_update: bool,
) -> tuple[Any, jax.Array]:
    return cls.create(
        config,
        action_dim,
        obs_shape,
        key,
        workload_ticks=workload_ticks,
        agent_discount_factor=reward_gamma,
        on_missed_interaction=accumulate_discounted_reward,
        defer_update=defer_update,
    )


def _create_qrc(
    cls: type[Any],
    config: Any,
    action_dim: int,
    obs_shape: tuple[int, ...],
    key: jax.Array,
    workload_ticks: dict[str, int],
    reward_gamma: float,
    defer_update: bool,
) -> tuple[Any, jax.Array]:
    del defer_update
    return cls.create(
        config,
        action_dim,
        obs_shape,
        key,
        workload_ticks=workload_ticks,
        agent_discount_factor=reward_gamma,
        on_missed_interaction=accumulate_discounted_reward,
    )


ALGORITHM_SPECS: dict[AlgorithmName, AlgorithmSpec] = {
    "ppo": AlgorithmSpec(
        name="ppo",
        display_name="PPO",
        base_ticks=(2, 0, 1, 27),
        update_timer_name="background_plan",
        batch_period=lambda cfg: int(cfg.rollout_steps),
        variant_classes={
            "sync": AsyncPPO,
            "async": AsyncPPO,
            "async_smdp": SemiMDPPPO,
            "async_smdp_update_observing": UpdateObservingPPO,
        },
        build_config=load_ppo_config,
        create_agent=_create_ppo,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "treeqn": AlgorithmSpec(
        name="treeqn",
        display_name="TreeQN",
        base_ticks=(1, 4, 2, 31),
        update_timer_name="background_plan",
        batch_period=lambda cfg: int(cfg.nsteps),
        variant_classes={
            "sync": AsyncTreeQN,
            "async": AsyncTreeQN,
            "async_smdp": SemiMDPTreeQN,
            "async_smdp_update_observing": UpdateObservingTreeQN,
        },
        build_config=lambda args: TreeQNConfig(
            use_actor_critic=False,
            optimizer="rmsprop",
            nsteps=32,
            lr=3e-4,
            lr_decay_updates=max(1, args.total_env_steps // 32),
            target_update_interval=10,
            eps_start=1.0,
            eps_end=0.01,
            eps_decay_steps=100_000,
        ),
        create_agent=_create_tree,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "treeac": AlgorithmSpec(
        name="treeac",
        display_name="TreeAC",
        base_ticks=(2, 6, 1, 48),
        update_timer_name="background_plan",
        batch_period=lambda cfg: int(cfg.nsteps),
        variant_classes={
            "sync": AsyncTreeQN,
            "async": AsyncTreeQN,
            "async_smdp": SemiMDPTreeQN,
            "async_smdp_update_observing": UpdateObservingTreeQN,
        },
        build_config=lambda args: TreeQNConfig(
            use_actor_critic=True,
            optimizer="rmsprop",
            nsteps=32,
            lr=7e-4,
            lr_decay_updates=max(1, args.total_env_steps // 32),
            max_grad_norm=0.5,
            ent_coef=0.0,
            vf_coef=0.5,
            rew_loss_coef=0.1,
            normalize_obs=True,
            scale_reward=True,
        ),
        create_agent=_create_tree,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "qrc": AlgorithmSpec(
        name="qrc",
        display_name="QRC",
        base_ticks=(1, 0, 12, 43),
        update_timer_name="learn",
        batch_period=lambda _cfg: 1,
        variant_classes={
            "sync": AsyncQRC,
            "async": AsyncQRC,
            "async_smdp": SemiMDPQRC,
            "async_smdp_update_observing": UpdateObservingQRC,
        },
        build_config=lambda _args: QRCConfig(
            q_lr=3e-3,
            h_lr_scale=0.1,
            lamda=0.4,
            exploration_steps=50_000,
            end_e=0.01,
            normalize_obs=True,
            scale_reward=True,
        ),
        create_agent=_create_qrc,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "qrc_spr": AlgorithmSpec(
        name="qrc_spr",
        display_name="QRC-SPR",
        base_ticks=(1, 0, 12, 180),
        update_timer_name="learn",
        batch_period=lambda _cfg: 1,
        variant_classes={
            "sync": AsyncQRCSPR,
            "async": AsyncQRCSPR,
            "async_smdp": SemiMDPQRCSPR,
            "async_smdp_update_observing": UpdateObservingQRCSPR,
        },
        build_config=lambda _args: StreamSPRConfig(
            q_lr=3e-3,
            h_lr_scale=0.1,
            lamda=0.4,
            spr_weight=0.5,
            exploration_steps=50_000,
            end_e=0.01,
            normalize_obs=True,
            scale_reward=True,
        ),
        create_agent=_create_qrc,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "streamq_spr": AlgorithmSpec(
        name="streamq_spr",
        display_name="StreamQ-SPR",
        base_ticks=(1, 0, 12, 170),
        update_timer_name="learn",
        batch_period=lambda _cfg: 1,
        variant_classes={
            "sync": AsyncStreamQSPR,
            "async": AsyncStreamQSPR,
            "async_smdp": SemiMDPStreamQSPR,
            "async_smdp_update_observing": UpdateObservingStreamQSPR,
        },
        build_config=lambda _args: StreamSPRConfig(
            q_lr=1.0,
            kappa=2.0,
            lamda=0.8,
            spr_weight=1e-3,
            exploration_steps=50_000,
            end_e=0.01,
            normalize_obs=True,
            scale_reward=True,
        ),
        create_agent=_create_qrc,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
}


def _step_update_span(agent: Any, rem: jax.Array) -> tuple[Any, jax.Array]:
    """Step an active blocking update timer across up to rem non-boundary ticks."""
    use_upd = jnp.minimum(rem, agent._update_timer.ticks_left)

    def _do_upd(target: Any) -> Any:
        updated_timer, upd_done = target._update_timer.step(use_upd)
        nxt = target.replace(timers={**target.timers, target._update_timer_name: updated_timer})
        return jax.lax.cond(upd_done, lambda item: item._install_background_plan(), lambda item: item, nxt)

    agent = jax.lax.cond(use_upd > 0, _do_upd, lambda item: item, agent)
    return agent, rem - use_upd


def _step_non_boundary_span(
    agent: Any,
    span_ticks: jax.Array,
    rng: jax.Array,
) -> Any:
    """Advance SingleThreadedAgent timers across span_ticks with obs_ready=False (zero while_loop)."""
    rem = span_ticks

    # 1. Step any already-active blocking update timer across up to rem ticks.
    agent, rem = _step_update_span(agent, rem)

    # 2. Step perceive timer across up to rem ticks.
    k_p, k_s = jax.random.split(rng, 2)
    use_p = jnp.minimum(rem, agent.perceive.ticks_left)

    def _do_p(inner: tuple[Any, jax.Array]) -> tuple[Any, jax.Array]:
        cur, key = inner
        cur, p_done = cur.perceive.step(use_p)
        return jax.lax.cond(
            p_done,
            lambda item: item[0]._launch_search_or_act(item[1]),
            lambda item: item,
            (cur, key),
        )

    agent, _ = jax.lax.cond(use_p > 0, _do_p, lambda inner: inner, (agent, k_p))
    rem = rem - use_p

    # 3. Step decision_time_plan (Search) timer when present.
    if "decision_time_plan" in agent.timers:
        use_s = jnp.minimum(rem, agent.decision_time_plan.ticks_left)

        def _do_s(inner: tuple[Any, jax.Array]) -> tuple[Any, jax.Array]:
            cur, key = inner
            cur, s_done = cur.decision_time_plan.step(use_s)
            return jax.lax.cond(
                s_done,
                lambda item: item[0]._launch_act(item[1]),
                lambda item: item,
                (cur, key),
            )

        agent, _ = jax.lax.cond(use_s > 0, _do_s, lambda inner: inner, (agent, k_s))
        rem = rem - use_s

    # 4. Step act timer across up to rem ticks (arms update_pending timer inside _promote_decision).
    use_a = jnp.minimum(rem, agent.act.ticks_left)

    def _do_a(target: Any) -> Any:
        cur, a_done = target.act.step(use_a)
        return jax.lax.cond(a_done, lambda item: item._promote_decision(), lambda item: item, cur)

    agent = jax.lax.cond(use_a > 0, _do_a, lambda item: item, agent)
    rem = rem - use_a

    # 5. Step any blocking update newly armed when act finished mid-span.
    agent, _ = _step_update_span(agent, rem)
    return agent


def step_one_env_period(
    agent: Any,
    environment_state: Any,
    environment_observation: EnvObservation,
    async_env: AsyncEnvironment,
    env_params: Any,
    episode_steps: jax.Array,
    update_timer_name: str,
    metric_sums: jax.Array,
    update_count: jax.Array,
    rng: jax.Array,
) -> tuple[Any, Any, EnvObservation, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Execute one full env_step_ticks period and fold/commit the arriving boundary observation."""
    env_period = jnp.int32(async_env.environment_step_per_ticks)
    k_inf, k_env0, k_span, k_env1, k_commit = jax.random.split(rng, 5)

    # Part A: Tick 0 (inference/update step on already-committed boundary observation) + span ticks.
    agent = agent.replace(timers=clear_all_tick_flags(agent.timers))

    def _when_blocking(carry: tuple[Any, jax.Array]) -> tuple[Any, jax.Array]:
        cur, key = carry
        return cur._step_background_plan(), key

    def _when_not_updating(carry: tuple[Any, jax.Array]) -> tuple[Any, jax.Array]:
        cur, key = carry
        return cur._step_inference(environment_observation, key)

    agent, _ = jax.lax.cond(
        agent._update_timer.ticks_left > 0, _when_blocking, _when_not_updating, (agent, k_inf)
    )
    obs0, env_st0, rew0, done0, _ = async_env.step(k_env0, environment_state, agent.previous_action, env_params, dt=1)
    span_ticks = env_period - jnp.int32(1)

    def _run_span(carry: tuple[Any, Any]) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array]:
        ag, es = carry
        ag = _step_non_boundary_span(ag, span_ticks, k_span)
        n_obs, n_es, n_rew, n_done, _ = async_env.step(k_env1, es, ag.previous_action, env_params, dt=span_ticks)
        return ag, n_es, jnp.asarray(n_obs, dtype=jnp.float32), jnp.float32(n_rew), jnp.bool_(n_done)

    def _no_span(carry: tuple[Any, Any]) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array]:
        ag, es = carry
        return ag, es, jnp.asarray(obs0, dtype=jnp.float32), jnp.float32(rew0), jnp.bool_(done0)

    agent, final_es, next_obs, reward, done = jax.lax.cond(
        span_ticks > 0, _run_span, _no_span, (agent, env_st0)
    )

    next_ep_steps = episode_steps + jnp.int32(1)
    truncated = done & (next_ep_steps >= jnp.int32(env_params.max_steps_in_episode))
    terminated = done & (~truncated)
    next_env_obs = EnvObservation(next_obs, reward, terminated, truncated, jnp.bool_(True))

    # Part B: Fold/commit arriving boundary observation and pause any newly started update until act finishes.
    was_updating = agent._update_timer.ticks_left > 0
    agent, learn_m, plan_m, _ = agent._fold_and_commit(next_env_obs, k_commit)
    agent = agent._defer_just_started_update(was_updating)

    upd_m = learn_m if update_timer_name == "learn" else plan_m
    has_upd = ~jnp.isnan(upd_m[0])
    metric_sums = metric_sums + jnp.nan_to_num(upd_m)
    update_count = update_count + has_upd.astype(jnp.float32)

    return agent, final_es, next_env_obs, reward, done, next_ep_steps, metric_sums, update_count


def _workload_ticks_for_spec(spec: AlgorithmSpec, cfg: Any) -> dict[str, int]:
    workload = {
        "perceive": cfg.perceive_ticks,
        "act": cfg.act_ticks,
        spec.update_timer_name: cfg.update_ticks,
    }
    if spec.base_ticks[1] > 0:
        workload["decision_time_plan"] = cfg.search_ticks
    return workload


def _run_brg_group(
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: Any,
    args: SweepArgs,
    learning_sync_ratio: float,
    output_directory: Path,
    vmap_runs: list[dict[str, int]],
    deferred_cadence: tuple[int, int] | None,
) -> Path:
    """Execute one BRG Experiment with jit_loop=True and vmap over vmap_runs."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    action_dim = raw_env.action_space(env_params).n
    obs_shape = raw_env.observation_space(env_params).shape
    agent_class = spec.variant_classes[variant]
    reward_gamma = spec.discount_gamma(agent_config) if variant in ("async_smdp", "async_smdp_update_observing") else 1.0
    logging_frequency = max(1, args.total_env_steps // args.num_eval_bins)
    defer_update = deferred_cadence is not None
    output_directory.mkdir(parents=True, exist_ok=True)

    experiment = Experiment(
        project=f"async-rl-{spec.name}-{variant}",
        config=dict(
            algorithm=spec.name,
            variant=variant,
            learning_sync_ratio=learning_sync_ratio,
            seed=0,
            perceive_ticks=0,
            search_ticks=0,
            act_ticks=0,
            update_ticks=0,
            env_step_ticks=1,
            ratio_num=1,
            ratio_den=1,
            reward_gamma=reward_gamma,
        ),
        vmap=vmap_runs,
        jit_loop=True,
        output_dir=str(output_directory),
        use_wandb=False,
        use_stdout=False,
        use_progress_bar=False,
        ignore_cli=True,
    )

    def construct() -> dict[str, Any]:
        async_env = AsyncEnvironment(
            raw_env, busy_action=0, environment_step_per_ticks=experiment.config.env_step_ticks
        )
        initial_observation, environment_state = async_env.reset(experiment.next_key(), env_params)
        workload_ticks = _workload_ticks_for_spec(spec, experiment.config)
        agent, _ = spec.create_agent(
            agent_class,
            agent_config,
            action_dim,
            obs_shape,
            experiment.next_key(),
            workload_ticks,
            reward_gamma,
            defer_update,
        )
        initial_env_observation = EnvObservation(
            observation=jnp.asarray(initial_observation, dtype=jnp.float32),
            reward=jnp.float32(0.0),
            terminated=jnp.bool_(False),
            truncated=jnp.bool_(False),
            obs_ready=jnp.bool_(True),
        )
        return dict(
            agent=jax.tree.map(jnp.asarray, agent),
            environment_state=jax.tree.map(jnp.asarray, environment_state),
            environment_observation=initial_env_observation,
            episode_return=jnp.float32(0.0),
            episode_steps=jnp.int32(0),
            bin_return_sum=jnp.float32(0.0),
            bin_episodes=jnp.float32(0.0),
            metric_sums=jnp.zeros((len(agent_class.metric_names),), dtype=jnp.float32),
            update_count=jnp.float32(0.0),
        )

    (
        agent,
        environment_state,
        environment_observation,
        episode_return,
        episode_steps,
        bin_return_sum,
        bin_episodes,
        metric_sums,
        update_count,
    ) = experiment.init_state(construct)

    if deferred_cadence is not None:
        first_full, period = deferred_cadence
        if first_full == period:

            @experiment.on_steps(every=period)
            def run_update(*, agent, metric_sums, update_count):
                agent, upd_metrics, _ = agent.run_deferred_update(experiment.next_key())
                return dict(
                    agent=agent,
                    metric_sums=metric_sums + jnp.nan_to_num(upd_metrics),
                    update_count=update_count + jnp.float32(1.0),
                )
        else:

            @experiment.on_steps(
                every=1,
                when=lambda: (experiment.step >= first_full) & ((experiment.step - first_full) % period == 0),
            )
            def run_update(*, agent, metric_sums, update_count):
                agent, upd_metrics, _ = agent.run_deferred_update(experiment.next_key())
                return dict(
                    agent=agent,
                    metric_sums=metric_sums + jnp.nan_to_num(upd_metrics),
                    update_count=update_count + jnp.float32(1.0),
                )

    @experiment.on_steps(every=logging_frequency)
    def report(*, bin_return_sum, bin_episodes, metric_sums, update_count):
        row = dict(zip(agent_class.metric_names, metric_sums / jnp.maximum(update_count, 1.0), strict=True))
        row["undiscounted_return"] = jnp.where(
            bin_episodes > 0, bin_return_sum / jnp.maximum(bin_episodes, 1.0), jnp.nan
        )
        row["episodes"] = bin_episodes
        experiment.log(row)
        return dict(
            bin_return_sum=bin_return_sum * 0.0,
            bin_episodes=bin_episodes * 0.0,
            metric_sums=metric_sums * 0.0,
            update_count=update_count * 0.0,
        )

    for _ in experiment.steps(args.total_env_steps):
        async_env = AsyncEnvironment(
            raw_env, busy_action=0, environment_step_per_ticks=experiment.config.env_step_ticks
        )
        (
            agent,
            environment_state,
            environment_observation,
            reward,
            done,
            episode_steps,
            metric_sums,
            update_count,
        ) = step_one_env_period(
            agent,
            environment_state,
            environment_observation,
            async_env,
            env_params,
            episode_steps,
            spec.update_timer_name,
            metric_sums,
            update_count,
            experiment.next_key(),
        )
        episode_return = episode_return + reward
        bin_return_sum = bin_return_sum + jnp.where(done, episode_return, jnp.float32(0.0))
        bin_episodes = bin_episodes + done.astype(jnp.float32)
        episode_return = jnp.where(done, jnp.float32(0.0), episode_return)
        episode_steps = jnp.where(done, jnp.int32(0), episode_steps)

    return output_directory


def run_algorithm_sweep(args: SweepArgs) -> dict[VariantName, Path]:
    """Run the requested variants for args.algorithm using BRG Experiment."""
    spec = ALGORITHM_SPECS[args.algorithm]
    agent_config = spec.build_config(args)
    ratio_schedule, learning_sync_ratio = build_speed_ratio_schedule(spec.base_ticks)
    batch_period = spec.batch_period(agent_config)
    outputs: dict[VariantName, Path] = {}

    for variant in args.variants:
        t0 = time.perf_counter()
        variant_dir = args.output_dir / spec.name / variant
        if variant == "sync":
            sync_cfg = {
                "perceive_ticks": 0,
                "search_ticks": 0,
                "act_ticks": 0,
                "update_ticks": 0,
                "env_step_ticks": 1,
                "ratio_num": 1,
                "ratio_den": 1,
            }
            cadence = compute_update_cadence(sync_cfg, batch_period) if batch_period > 1 else None
            vmap_runs = [{"seed": seed, **sync_cfg} for seed in range(args.num_seeds)]
            _run_brg_group(spec, variant, agent_config, args, learning_sync_ratio, variant_dir, vmap_runs, cadence)
        elif batch_period > 1:
            # Group ratios sharing an identical (first_full, period) cadence so each BRG vmap is as wide as possible.
            cadence_groups: dict[tuple[int, int], list[dict[str, int]]] = {}
            for ratio_cfg in ratio_schedule:
                cadence = compute_update_cadence(ratio_cfg, batch_period)
                cadence_groups.setdefault(cadence, []).append(ratio_cfg)
            ordered_groups = list(cadence_groups.items())
            for idx, (cadence, group_ratios) in enumerate(ordered_groups):
                if args.group_index is not None and idx != args.group_index:
                    continue
                if args.group_slice is not None and not (args.group_slice[0] <= idx < args.group_slice[1]):
                    continue
                vmap_runs = [
                    {"seed": seed, **ratio_cfg}
                    for ratio_cfg, seed in itertools.product(group_ratios, range(args.num_seeds))
                ]
                _run_brg_group(
                    spec,
                    variant,
                    agent_config,
                    args,
                    learning_sync_ratio,
                    variant_dir / f"group-{idx:02d}",
                    vmap_runs,
                    cadence,
                )
        else:
            # Streaming algorithms (batch_period == 1) update every transition so all 13 ratios vmap together.
            vmap_runs = [
                {"seed": seed, **ratio_cfg}
                for ratio_cfg, seed in itertools.product(ratio_schedule, range(args.num_seeds))
            ]
            _run_brg_group(spec, variant, agent_config, args, learning_sync_ratio, variant_dir, vmap_runs, None)

        outputs[variant] = variant_dir
        print(
            f"[{spec.name}:{variant}] finished {args.total_env_steps} env steps in "
            f"{time.perf_counter() - t0:.1f}s -> {variant_dir}",
            flush=True,
        )
    return outputs


def main(args: SweepArgs | None = None) -> None:
    """CLI entry point for running CartPole-v1 speed-ratio sweeps."""
    parsed_args = tyro.cli(SweepArgs) if args is None else args
    run_algorithm_sweep(parsed_args)


if __name__ == "__main__":
    if os.environ.get("PROFILE"):
        from src.profiling.profiler_tool import profile_run

        profile_run(main, [sys.modules[__name__]])
    else:
        main()
