from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import signal
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import tyro
from algs.agent_designs import ObserveUpdate, SemiMDP, SingleThreaded, accumulate_discounted_reward
from algs.ppo import PPO, ObserveUpdatePPO, SemiMDPPPO
from algs.qrc import QRCBase, QRCConfig
from algs.stream_spr import QRCSPRBase, StreamQSPRBase, StreamSPRConfig
from algs.treeqn import TreeQNBase, TreeQNConfig
from async_rl import AsyncEnvironment
from brg.experiment import Experiment
from brg.experiment._scan import CallbackCheckRateWarning, SlowChunkWarning
from envs import EnvConfig, EnvDomain, make_env
from gymnax.wrappers.purerl import LogWrapper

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
    """Command-line settings for Gymnax or Brax MuJoCo speed-ratio sweeps."""

    # Low-level learning algorithm to sweep.
    algorithm: AlgorithmName = "ppo"

    # Environment domain ("gymnax" or "brax").
    env_domain: EnvDomain = "gymnax"

    # Environment name within env_domain (e.g. "CartPole-v1" or "ant", "halfcheetah", "hopper", "walker2d", "humanoid").
    env_name: str = "CartPole-v1"

    # Brax physics backend when env_domain is "brax" ("spring", "mjx", "generalized", or "positional").
    backend: str = "spring"

    # Episode horizon for Brax environments.
    episode_length: int = 1000

    # Clip continuous actions to env bounds (None defaults to True on brax, False on gymnax).
    clip_action: bool | None = None

    # Standardize observations online (None defaults to True on brax, False on gymnax).
    normalize_obs: bool | None = None

    # Scale rewards by running discounted-return std (None defaults to True on brax, False on gymnax).
    normalize_reward: bool | None = None

    # Subset of variants to execute (defaults to all four: sync, async, async_smdp, async_smdp_update_observing).
    variants: tuple[VariantName, ...] = ALL_VARIANTS

    # Number of independent random seeds per speed ratio.
    num_seeds: int = 32

    # Total environment steps executed per seed and speed ratio.
    total_env_steps: int = 1_000_000

    # Number of logging intervals across total_env_steps.
    num_eval_bins: int = 125

    # PPO rollout length (None defaults to 2048 on brax and 64 on gymnax).
    rollout_steps: int | None = None

    # PPO epochs per rollout update.
    epochs: int = 4

    # PPO minibatch count per epoch (None defaults to 32 on brax and 4 on gymnax).
    num_mini_batch: int | None = None

    # PPO entropy bonus coefficient (None defaults to 0.0 on brax and 0.01 on gymnax).
    entropy_coef: float | None = None

    # Optional override for PPO actor learning rate.
    actor_lr: float | None = None

    # Optional override for PPO critic learning rate.
    critic_lr: float | None = None

    # Root directory where per-algorithm and per-variant config/metrics outputs are written.
    output_dir: Path = Path(__file__).resolve().parent / "results"

    # Skip variants whose completed config.json and metrics.jsonl files already exist on disk.
    resume: bool = True

    # Maximum speed ratios fused in one GPU scan (None auto-sizes to keep each checkpoint leaf under 350 MiB).
    max_ratios_per_chunk: int | None = None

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
    # Batch size for deferred BRG on_steps updates (1 means streaming update on every transition).
    batch_period: Callable[[Any], int]
    base_class: type[Any]
    build_config: Callable[[SweepArgs], Any]
    supports_defer_update: bool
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


def resolve_env_config(args: SweepArgs) -> EnvConfig:
    """Build the EnvConfig for args with domain-appropriate normalization, reset caching, and clipping defaults."""
    is_brax = args.env_domain == "brax"
    return EnvConfig(
        domain=args.env_domain,
        env_name=args.env_name,
        backend=args.backend,
        episode_length=args.episode_length,
        cache_reset=is_brax,
        clip_action=is_brax if args.clip_action is None else args.clip_action,
        normalize_obs=is_brax if args.normalize_obs is None else args.normalize_obs,
        normalize_reward=is_brax if args.normalize_reward is None else args.normalize_reward,
    )


def load_ppo_config(args: SweepArgs) -> dict[str, Any]:
    """Build PPO keyword hyperparameters for CartPole, MinAtar, or Brax MuJoCo."""
    if args.env_domain == "brax":
        rollout_steps = 2048 if args.rollout_steps is None else args.rollout_steps
        num_mini_batch = 32 if args.num_mini_batch is None else args.num_mini_batch
        entropy_coef = 0.0 if args.entropy_coef is None else args.entropy_coef
        default_lr = 3e-4
    else:
        rollout_steps = 64 if args.rollout_steps is None else args.rollout_steps
        num_mini_batch = 4 if args.num_mini_batch is None else args.num_mini_batch
        entropy_coef = 0.01 if args.entropy_coef is None else args.entropy_coef
        default_lr = 3e-4 * (rollout_steps / 128.0)
    return {
        "gamma": 0.99,
        "rollout_steps": rollout_steps,
        "epochs": args.epochs,
        "num_mini_batch": num_mini_batch,
        "entropy_coef": entropy_coef,
        "lr": default_lr if args.actor_lr is None else args.actor_lr,
    }


PPO_VARIANT_CLASSES: dict[VariantName, type[PPO]] = {
    "sync": PPO,
    "async": PPO,
    "async_smdp": SemiMDPPPO,
    "async_smdp_update_observing": ObserveUpdatePPO,
}


VARIANT_DESIGNS: dict[VariantName, tuple[type[Any], ...]] = {
    "sync": (SingleThreaded,),
    "async": (SingleThreaded,),
    "async_smdp": (SemiMDP, SingleThreaded),
    "async_smdp_update_observing": (ObserveUpdate, SemiMDP, SingleThreaded),
}


ALGORITHM_SPECS: dict[AlgorithmName, AlgorithmSpec] = {
    "ppo": AlgorithmSpec(
        name="ppo",
        display_name="PPO",
        base_ticks=(1, 0, 1, 26),
        batch_period=lambda cfg: int(cfg["rollout_steps"]),
        base_class=PPO,
        build_config=load_ppo_config,
        supports_defer_update=False,
        discount_gamma=lambda cfg: float(cfg["gamma"]),
    ),
    "treeqn": AlgorithmSpec(
        name="treeqn",
        display_name="TreeQN",
        base_ticks=(1, 4, 2, 31),
        batch_period=lambda cfg: int(cfg.nsteps),
        base_class=TreeQNBase,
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
        supports_defer_update=True,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "treeac": AlgorithmSpec(
        name="treeac",
        display_name="TreeAC",
        base_ticks=(2, 6, 1, 48),
        batch_period=lambda cfg: int(cfg.nsteps),
        base_class=TreeQNBase,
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
        supports_defer_update=True,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "qrc": AlgorithmSpec(
        name="qrc",
        display_name="QRC",
        base_ticks=(1, 0, 12, 43),
        batch_period=lambda _cfg: 1,
        base_class=QRCBase,
        build_config=lambda _args: QRCConfig(
            q_lr=3e-3,
            h_lr_scale=0.1,
            lamda=0.4,
            exploration_steps=50_000,
            end_e=0.01,
            normalize_obs=True,
            scale_reward=True,
        ),
        supports_defer_update=False,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "qrc_spr": AlgorithmSpec(
        name="qrc_spr",
        display_name="QRC-SPR",
        base_ticks=(1, 0, 12, 180),
        batch_period=lambda _cfg: 1,
        base_class=QRCSPRBase,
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
        supports_defer_update=False,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
    "streamq_spr": AlgorithmSpec(
        name="streamq_spr",
        display_name="StreamQ-SPR",
        base_ticks=(1, 0, 12, 170),
        batch_period=lambda _cfg: 1,
        base_class=StreamQSPRBase,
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
        supports_defer_update=False,
        discount_gamma=lambda cfg: float(cfg.gamma),
    ),
}


def step_one_env_period(
    agent: Any,
    async_env: AsyncEnvironment,
    environment_observation: jax.Array,
    max_steps_in_episode: int,
    episode_steps: jax.Array,
    metric_sums: jax.Array,
    update_count: jax.Array,
) -> tuple[Any, AsyncEnvironment, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Execute one full env_step_ticks period and fold/commit the arriving boundary observation."""
    env_period = jnp.int32(async_env.ticks_per_step)

    # Part A: Tick 0 (schedule step on already-committed boundary observation) + span ticks.
    agent = agent.replace(timers={name: timer.clear_tick_flags() for name, timer in agent.timers.items()})
    agent = agent.schedule(environment_observation, jnp.bool_(True))
    obs0, env0, rew0, done0, info0 = async_env.step(agent.previous_action)
    span_ticks = env_period - jnp.int32(1)

    def _run_span(
        carry: tuple[Any, AsyncEnvironment],
    ) -> tuple[Any, AsyncEnvironment, jax.Array, jax.Array, jax.Array, jax.Array]:
        ag, cur_env = carry
        ag = ag.step_non_boundary_span(span_ticks)
        n_obs, next_env, n_rew, n_done, n_info = cur_env.step(ag.previous_action, dt=span_ticks)
        return (
            ag,
            next_env,
            jnp.asarray(n_obs, dtype=jnp.float32),
            jnp.float32(n_rew),
            jnp.bool_(n_done),
            jnp.bool_(n_info["obs_ready"]),
        )

    def _no_span(
        carry: tuple[Any, AsyncEnvironment],
    ) -> tuple[Any, AsyncEnvironment, jax.Array, jax.Array, jax.Array, jax.Array]:
        ag, cur_env = carry
        return (
            ag,
            cur_env,
            jnp.asarray(obs0, dtype=jnp.float32),
            jnp.float32(rew0),
            jnp.bool_(done0),
            jnp.bool_(info0["obs_ready"]),
        )

    agent, next_async_env, next_obs, reward, done, obs_ready = jax.lax.cond(
        span_ticks > 0, _run_span, _no_span, (agent, env0)
    )

    next_ep_steps = episode_steps + jnp.int32(1)
    truncated = done & (next_ep_steps >= jnp.int32(max_steps_in_episode))
    boundary_info = {"obs_ready": obs_ready, "truncated": truncated}

    # Part B: Fold/commit arriving boundary observation and pause any newly started update until act finishes.
    agent, learn_m, _ = agent._fold_and_commit(next_obs, reward, done, boundary_info)

    has_upd = ~jnp.isnan(learn_m[0])
    metric_sums = metric_sums + jnp.nan_to_num(learn_m)
    update_count = update_count + has_upd.astype(jnp.float32)

    return agent, next_async_env, next_obs, reward, done, next_ep_steps, metric_sums, update_count


def _workload_ticks_for_spec(spec: AlgorithmSpec, cfg: Any) -> dict[str, int]:
    workload = {
        "perceive": cfg.perceive_ticks,
        "act": cfg.act_ticks,
        "learn": cfg.update_ticks,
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
    agent_class = spec.base_class
    designs = VARIANT_DESIGNS[variant]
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
            raw_env,
            env_config=jax.tree.map(jnp.asarray, env_params),
            rng_key=experiment.next_key(),
            default_action="repeat_last",
            ticks_per_step=jnp.int32(experiment.config.env_step_ticks),
            step_duration=jnp.int32(0),
        )
        initial_observation, async_env = async_env.reset()
        workload_ticks = _workload_ticks_for_spec(spec, experiment.config)
        init_kwargs: dict[str, Any] = {
            "designs": designs,
            "workload_ticks": workload_ticks,
            "agent_discount_factor": reward_gamma,
            "on_missed_interaction": accumulate_discounted_reward,
        }
        if spec.supports_defer_update:
            init_kwargs["defer_update"] = defer_update
        agent = agent_class.init(agent_config, action_dim, obs_shape, experiment.next_key(), **init_kwargs)
        return dict(
            agent=jax.tree.map(jnp.asarray, agent),
            async_env=async_env,
            environment_observation=jnp.asarray(initial_observation, dtype=jnp.float32),
            episode_return=jnp.float32(0.0),
            episode_steps=jnp.int32(0),
            bin_return_sum=jnp.float32(0.0),
            bin_episodes=jnp.float32(0.0),
            metric_sums=jnp.zeros((len(agent_class.metric_names),), dtype=jnp.float32),
            update_count=jnp.float32(0.0),
        )

    (
        agent,
        async_env,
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
                agent, upd_metrics = agent.run_deferred_update()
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
                agent, upd_metrics = agent.run_deferred_update()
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
        (
            agent,
            async_env,
            environment_observation,
            reward,
            done,
            episode_steps,
            metric_sums,
            update_count,
        ) = step_one_env_period(
            agent,
            async_env,
            environment_observation,
            int(env_params.max_steps_in_episode),
            episode_steps,
            metric_sums,
            update_count,
        )
        episode_return = episode_return + reward
        bin_return_sum = bin_return_sum + jnp.where(done, episode_return, jnp.float32(0.0))
        bin_episodes = bin_episodes + done.astype(jnp.float32)
        episode_return = jnp.where(done, jnp.float32(0.0), episode_return)
        episode_steps = jnp.where(done, jnp.int32(0), episode_steps)

    return output_directory


def _variant_output_dir(args: SweepArgs, spec: AlgorithmSpec, variant: VariantName) -> Path:
    """Return the BRG-compatible output directory for one algorithm and variant."""
    if args.env_domain == "gymnax" and args.env_name == "CartPole-v1":
        return args.output_dir / spec.name / variant
    return args.output_dir / args.env_domain / args.env_name / spec.name / variant


def _variant_is_complete(variant_dir: Path, expected_runs: int, expected_bins: int) -> bool:
    """Return True when variant_dir already holds expected_runs completed metrics.jsonl files."""
    if not variant_dir.exists():
        return False
    config_files = sorted(variant_dir.glob("config-*/config.json"))
    if len(config_files) < expected_runs:
        return False
    for cfg_file in config_files[:expected_runs]:
        metrics_file = cfg_file.parent / "metrics.jsonl"
        if not metrics_file.exists():
            return False
        with metrics_file.open() as handle:
            line_count = sum(1 for line in handle if line.strip())
        if line_count < expected_bins:
            return False
    return True


def _step_one_env_period_unified(
    agent: Any,
    async_env: AsyncEnvironment,
    environment_observation: jax.Array,
    ep_return: jax.Array,
    ep_steps: jax.Array,
    max_steps_in_episode: int,
    batch_period: int,
) -> tuple[Any, AsyncEnvironment, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance one AsyncEnvironment period and return updated (agent, async_env) plus episode stats."""
    env_period = jnp.int32(async_env.ticks_per_step)

    agent = agent.replace(timers={name: timer.clear_tick_flags() for name, timer in agent.timers.items()})
    agent = agent.schedule(environment_observation, jnp.bool_(True))
    obs0, env0, rew0, done0, info0 = async_env.step(agent.previous_action)
    span_ticks = env_period - jnp.int32(1)

    def _run_span(carry: tuple[Any, AsyncEnvironment]):
        ag, cur_env = carry
        ag = ag.step_non_boundary_span(span_ticks)
        n_obs, next_env, n_rew, n_done, n_info = cur_env.step(ag.previous_action, dt=span_ticks)
        return ag, next_env, jnp.asarray(n_obs, dtype=jnp.float32), jnp.float32(n_rew), jnp.bool_(n_done), n_info

    def _no_span(carry: tuple[Any, AsyncEnvironment]):
        ag, cur_env = carry
        return ag, cur_env, jnp.asarray(obs0, dtype=jnp.float32), jnp.float32(rew0), jnp.bool_(done0), info0

    agent, next_async_env, next_obs, reward, done, n_info = jax.lax.cond(
        span_ticks > 0, _run_span, _no_span, (agent, env0)
    )
    next_ep_steps = ep_steps + jnp.int32(1)
    next_ep_ret = ep_return + reward
    truncated = (
        jnp.bool_(n_info["truncated"])
        if "truncated" in n_info
        else (done & (next_ep_steps >= jnp.int32(max_steps_in_episode)))
    )
    true_next_obs = (
        jnp.asarray(n_info["true_next_obs"], dtype=jnp.float32) if "true_next_obs" in n_info else next_obs
    )
    ep_done = jnp.bool_(n_info["returned_episode"]) if "returned_episode" in n_info else done
    finished_return = (
        jnp.float32(n_info["returned_episode_returns"]) if "returned_episode_returns" in n_info else next_ep_ret
    )
    out_ep_return = jnp.where(done, jnp.float32(0.0), next_ep_ret)
    out_ep_steps = jnp.where(done, jnp.int32(0), next_ep_steps)

    boundary_info = {
        "obs_ready": jnp.bool_(n_info["obs_ready"]),
        "truncated": truncated,
        "true_next_obs": true_next_obs,
    }
    prev_cursor = agent._schedule_cursor() if hasattr(agent, "_schedule_cursor") else jnp.int32(0)
    agent, learn_m, _ = agent._fold_and_commit(next_obs, reward, done, boundary_info)
    next_cursor = agent._schedule_cursor() if hasattr(agent, "_schedule_cursor") else jnp.int32(0)
    rollout_filled = (prev_cursor == jnp.int32(batch_period - 1)) & (next_cursor == jnp.int32(0))
    return (
        agent,
        next_async_env,
        next_obs,
        out_ep_return,
        out_ep_steps,
        ep_done,
        finished_return,
        learn_m,
        rollout_filled,
    )


def _step_smdp_env_period(
    agent: SemiMDPPPO,
    async_env: AsyncEnvironment,
    observation: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    truncated: jax.Array,
    max_steps_in_episode: int,
) -> tuple[
    SemiMDPPPO,
    AsyncEnvironment,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Step one (SemiMDPPPO, AsyncEnvironment) pair across ticks_per_step ticks sending None until act_ready."""
    total_ticks = jnp.int32(async_env.ticks_per_step)
    agent0, action0, meta0 = agent.step(
        observation,
        reward,
        done,
        {"obs_ready": jnp.bool_(True), "truncated": truncated},
    )

    def _single_tick_period(_: None):
        next_obs, next_env, next_rew, next_done, next_info = jax.lax.cond(
            meta0["has_action"],
            lambda cur_env: cur_env.step(action0, dt=1),
            lambda cur_env: cur_env.step(None, dt=1),
            async_env,
        )
        return agent0, next_env, next_obs, next_rew, next_done, next_info, meta0["learn"]

    def _multi_tick_period(_: None):
        _, env1, _, _, _ = async_env.step(None, dt=1)

        def _idle_tick(_: jax.Array, carry: tuple[SemiMDPPPO, jax.Array]) -> tuple[SemiMDPPPO, jax.Array]:
            cur_agent, cur_metrics = carry
            cur_agent, _, step_meta = cur_agent.step(observation, 0.0, False, {"obs_ready": False})
            merged = jnp.where(jnp.isnan(step_meta["learn"][0]), cur_metrics, step_meta["learn"])
            return cur_agent, merged

        mid_agent, mid_metrics = jax.lax.fori_loop(
            jnp.int32(1),
            total_ticks - jnp.int32(1),
            _idle_tick,
            (agent0, meta0["learn"]),
        )
        env_mid = jax.lax.cond(
            total_ticks > jnp.int32(2),
            lambda cur_env: cur_env.step(None, dt=total_ticks - jnp.int32(2))[1],
            lambda cur_env: cur_env,
            env1,
        )
        final_agent, final_action, final_meta = mid_agent.step(observation, 0.0, False, {"obs_ready": False})
        final_metrics = jnp.where(jnp.isnan(final_meta["learn"][0]), mid_metrics, final_meta["learn"])
        next_obs, next_env, next_rew, next_done, next_info = jax.lax.cond(
            final_meta["has_action"],
            lambda cur_env: cur_env.step(final_action, dt=1),
            lambda cur_env: cur_env.step(None, dt=1),
            env_mid,
        )
        return final_agent, next_env, next_obs, next_rew, next_done, next_info, final_metrics

    agent_out, next_env, next_obs, next_rew, next_done, next_info, learn_metrics = jax.lax.cond(
        total_ticks == jnp.int32(1),
        _single_tick_period,
        _multi_tick_period,
        None,
    )
    ep_done = jnp.bool_(next_info["returned_episode"])
    fin_ret = jnp.float32(next_info["returned_episode_returns"])
    ep_len = jnp.int32(next_info["returned_episode_lengths"])
    next_done_b = jnp.bool_(next_done)
    next_trunc = next_done_b & (ep_len >= jnp.int32(max_steps_in_episode))
    return (
        agent_out,
        next_env,
        jnp.asarray(next_obs, dtype=jnp.float32),
        jnp.float32(next_rew),
        next_done_b,
        next_trunc,
        ep_done,
        fin_ret,
        learn_metrics,
    )


def _flush_ppo_dt_metrics(
    output_directory: Path,
    args: SweepArgs,
    spec: AlgorithmSpec,
    variant: VariantName,
    learning_sync_ratio: float,
    ratio_configs: list[dict[str, int]],
    all_mean_ret: np.ndarray,
    all_ep_cnt: np.ndarray,
    all_mean_met: np.ndarray,
    logging_frequency: int,
    elapsed: float,
) -> None:
    """Write all collected logging bins for a dt-summed PPO variant to BRG JSONL files."""
    metric_handles = _open_brg_metric_writers(
        output_directory,
        args,
        spec,
        variant,
        learning_sync_ratio,
        1.0,
        ratio_configs,
        resume_max_step=0,
    )
    wall = time.time()
    try:
        for bin_idx in range(all_mean_ret.shape[2]):
            _write_bin_metrics(
                metric_handles,
                PPO.metric_names,
                all_mean_ret[:, :, bin_idx],
                all_ep_cnt[:, :, bin_idx],
                all_mean_met[:, :, bin_idx, :],
                (bin_idx + 1) * logging_frequency,
                elapsed,
                wall,
            )
    finally:
        for handle in metric_handles:
            handle.close()


def _run_ppo_dt_variant(
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: dict[str, Any],
    args: SweepArgs,
    learning_sync_ratio: float,
    output_directory: Path,
    ratio_configs: list[dict[str, int]],
) -> Path:
    """Run stock-standard Sync or Async PPO by summing dt into env.step(action, dt=dt) without obs_ready checks."""
    raw_env, env_params, _continuous, action_dim, _obs_shape, max_steps_in_episode = _resolve_fused_env(
        args, spec, agent_config
    )
    logged_env = LogWrapper(raw_env) if env_params is not None else raw_env
    logging_frequency = max(1, args.total_env_steps // args.num_eval_bins)
    num_bins = args.total_env_steps // logging_frequency
    num_seeds = args.num_seeds
    num_metrics = len(PPO.metric_names)
    rollout_steps = int(agent_config["rollout_steps"])
    rollouts_per_chunk = max(1, min(64, math.ceil(args.total_env_steps / max(1, rollout_steps))))
    array_env_params = None if env_params is None else jax.tree.map(jnp.asarray, env_params)

    def _init_seed(seed_val: jax.Array, pt: jax.Array, at: jax.Array, ut: jax.Array, et: jax.Array):
        env_key, agent_key = jax.random.split(jax.random.key(seed_val))
        async_env = AsyncEnvironment(
            logged_env,
            env_config=array_env_params,
            rng_key=env_key,
            default_action="repeat_last",
            ticks_per_step=et,
            step_duration=jnp.int32(0),
        )
        obs0, async_env = async_env.reset()
        obs0_f32 = jnp.asarray(obs0, dtype=jnp.float32)
        agent = PPO.init(
            action_dim,
            obs0_f32,
            agent_key,
            perceive_ticks=pt,
            act_ticks=at,
            learn_ticks=ut,
            **agent_config,
        )
        agent, action0, meta0 = agent.step(obs0_f32)
        return (
            jax.tree.map(jnp.asarray, agent),
            jax.tree.map(jnp.asarray, async_env),
            action0,
            jnp.int32(meta0["dt"]),
            jnp.zeros((num_bins,), dtype=jnp.float32),
            jnp.zeros((num_bins,), dtype=jnp.float32),
            jnp.zeros((num_bins, num_metrics), dtype=jnp.float32),
            jnp.zeros((num_bins,), dtype=jnp.float32),
        )

    def _init_group(pt_arr, at_arr, ut_arr, et_arr, seed_ids):
        return jax.vmap(
            lambda pt, at, ut, et: jax.vmap(_init_seed, in_axes=(0, None, None, None, None))(seed_ids, pt, at, ut, et)
        )(pt_arr, at_arr, ut_arr, et_arr)

    init_group_jit = jax.jit(_init_group)

    def _advance_seed_chunk(
        ag: PPO,
        ev: AsyncEnvironment,
        act: jax.Array,
        dt_val: jax.Array,
        ret_sums: jax.Array,
        ep_counts: jax.Array,
        met_sums: jax.Array,
        upd_counts: jax.Array,
        et: jax.Array,
    ):
        inf_dt = jnp.maximum(jnp.int32(1), jnp.int32(ag.perceive_ticks) + jnp.int32(ag.act_ticks))
        upd_dt = inf_dt + jnp.int32(ag.learn_ticks)

        def _env_and_store(c_ag: PPO, c_ev: AsyncEnvironment, c_act: jax.Array, c_dt: jax.Array, r_sum: jax.Array, e_cnt: jax.Array):
            obs, next_ev, reward, done, info = c_ev.step(c_act, dt=c_dt)
            env_steps_now = next_ev._buffer.time // jnp.int32(et)
            in_budget = env_steps_now <= jnp.int32(args.total_env_steps)
            ep_finished = jnp.bool_(done) & jnp.bool_(info["obs_ready"]) & in_budget
            bin_idx = jnp.clip(
                (env_steps_now - jnp.int32(1)) // jnp.int32(logging_frequency),
                0,
                num_bins - 1,
            )
            ep_ret = jnp.float32(info["returned_episode_returns"])
            ep_len = jnp.int32(info["returned_episode_lengths"])
            r_sum = jnp.where(ep_finished, r_sum.at[bin_idx].add(ep_ret), r_sum)
            e_cnt = jnp.where(ep_finished, e_cnt.at[bin_idx].add(jnp.float32(1.0)), e_cnt)
            truncated = jnp.bool_(done) & (ep_len >= jnp.int32(max_steps_in_episode))
            obs_f32 = jnp.asarray(obs, dtype=jnp.float32)
            stored_ag = c_ag._store_transition(obs_f32, reward, done, {"truncated": truncated})
            return stored_ag, next_ev, obs_f32, r_sum, e_cnt, bin_idx, in_budget

        def _collect_step(carry, _):
            c_ag, c_ev, c_act, c_dt, r_sum, e_cnt = carry
            stored_ag, next_ev, obs_f32, r_sum, e_cnt, _, _ = _env_and_store(c_ag, c_ev, c_act, c_dt, r_sum, e_cnt)
            next_ag, next_act = stored_ag._record_decision(obs_f32)
            return (next_ag, next_ev, next_act, inf_dt, r_sum, e_cnt), None

        def _one_rollout(carry, _):
            c_ag, c_ev, c_act, c_dt, r_sum, e_cnt, m_sum, u_cnt = carry
            (c_ag, c_ev, c_act, c_dt, r_sum, e_cnt), _ = jax.lax.scan(
                _collect_step,
                (c_ag, c_ev, c_act, c_dt, r_sum, e_cnt),
                None,
                length=rollout_steps - 1,
            )
            stored_ag, next_ev, obs_f32, r_sum, e_cnt, bin_idx, in_budget = _env_and_store(
                c_ag, c_ev, c_act, c_dt, r_sum, e_cnt
            )
            updated_ag, metrics = stored_ag.update(stored_ag.buffer)
            next_ag, next_act = updated_ag._record_decision(obs_f32)
            m_sum = jnp.where(in_budget, m_sum.at[bin_idx].add(jnp.nan_to_num(metrics)), m_sum)
            u_cnt = jnp.where(in_budget, u_cnt.at[bin_idx].add(jnp.float32(1.0)), u_cnt)
            return (next_ag, next_ev, next_act, upd_dt, r_sum, e_cnt, m_sum, u_cnt), None

        final_carry, _ = jax.lax.scan(
            _one_rollout,
            (ag, ev, act, dt_val, ret_sums, ep_counts, met_sums, upd_counts),
            None,
            length=rollouts_per_chunk,
        )
        return final_carry

    run_group_chunk = jax.jit(
        jax.vmap(
            jax.vmap(_advance_seed_chunk, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None), axis_name="_seed"),
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0),
            axis_name="_ratio",
        )
    )

    seed_ids = jnp.arange(num_seeds, dtype=jnp.int32)
    num_ratios = len(ratio_configs)
    all_mean_ret = np.full((num_ratios, num_seeds, num_bins), np.nan, dtype=np.float32)
    all_ep_cnt = np.zeros((num_ratios, num_seeds, num_bins), dtype=np.float32)
    all_mean_met = np.full((num_ratios, num_seeds, num_bins, num_metrics), np.nan, dtype=np.float32)

    group_size = 4
    t_start = time.perf_counter()
    for start in range(0, num_ratios, group_size):
        sub_cfgs = ratio_configs[start : start + group_size]
        end = start + len(sub_cfgs)
        pt_arr = jnp.asarray([c["perceive_ticks"] for c in sub_cfgs], dtype=jnp.int32)
        at_arr = jnp.asarray([c["act_ticks"] for c in sub_cfgs], dtype=jnp.int32)
        ut_arr = jnp.asarray([c["update_ticks"] for c in sub_cfgs], dtype=jnp.int32)
        et_arr = jnp.asarray([c["env_step_ticks"] for c in sub_cfgs], dtype=jnp.int32)
        ag, ev, act, dt_val, r_sums, e_cnts, m_sums, u_cnts = init_group_jit(
            pt_arr, at_arr, ut_arr, et_arr, seed_ids
        )
        while int(jnp.min(ev._buffer.time // et_arr[:, None])) < args.total_env_steps:
            ag, ev, act, dt_val, r_sums, e_cnts, m_sums, u_cnts = run_group_chunk(
                ag, ev, act, dt_val, r_sums, e_cnts, m_sums, u_cnts, et_arr
            )
        mean_ret = jnp.where(e_cnts > 0, r_sums / jnp.maximum(e_cnts, 1.0), jnp.nan)
        mean_met = jnp.where(u_cnts[..., None] > 0, m_sums / jnp.maximum(u_cnts[..., None], 1.0), jnp.nan)
        all_mean_ret[start:end] = np.asarray(mean_ret)
        all_ep_cnt[start:end] = np.asarray(e_cnts)
        all_mean_met[start:end] = np.asarray(mean_met)
        for offset_idx, ratio_cfg in enumerate(sub_cfgs):
            tail_mean = float(np.nanmean(all_mean_ret[start + offset_idx, :, -min(5, num_bins) :]))
            print(
                f"[{args.env_name}:ppo:{variant}] ratio {ratio_cfg['ratio_num']}:{ratio_cfg['ratio_den']} "
                f"done in {time.perf_counter() - t_start:.1f}s (tail mean return={tail_mean:.1f})",
                flush=True,
            )

    _flush_ppo_dt_metrics(
        output_directory,
        args,
        spec,
        variant,
        learning_sync_ratio,
        ratio_configs,
        all_mean_ret,
        all_ep_cnt,
        all_mean_met,
        logging_frequency,
        time.perf_counter() - t_start,
    )
    return output_directory


def _run_ppo_variant(
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: dict[str, Any],
    args: SweepArgs,
    learning_sync_ratio: float,
    output_directory: Path,
    ratio_configs: list[dict[str, int]],
) -> Path:
    """Run one PPO variant across all ratios x num_seeds."""
    if variant in ("sync", "async"):
        return _run_ppo_dt_variant(
            spec, variant, agent_config, args, learning_sync_ratio, output_directory, ratio_configs
        )

    raw_env, env_params, _continuous, action_dim, _obs_shape, max_steps_in_episode = _resolve_fused_env(
        args, spec, agent_config
    )
    logged_env = LogWrapper(raw_env) if env_params is not None else raw_env
    agent_cls = PPO_VARIANT_CLASSES[variant]
    reward_gamma = float(agent_config["gamma"])
    logging_frequency = max(1, args.total_env_steps // args.num_eval_bins)
    num_bins = args.total_env_steps // logging_frequency
    num_seeds = args.num_seeds
    num_metrics = len(agent_cls.metric_names)
    array_env_params = None if env_params is None else jax.tree.map(jnp.asarray, env_params)
    ratio_arrays = {
        field: jnp.asarray([cfg[field] for cfg in ratio_configs], dtype=jnp.int32)
        for field in ("perceive_ticks", "act_ticks", "update_ticks", "env_step_ticks")
    }
    brg_dir = output_directory / "_brg"
    if not args.resume:
        shutil.rmtree(brg_dir, ignore_errors=True)
    brg_dir.mkdir(parents=True, exist_ok=True)

    experiment = Experiment(
        project=f"async-rl-ppo-{variant}",
        config={
            "algorithm": "ppo",
            "variant": variant,
            "learning_sync_ratio": learning_sync_ratio,
            "reward_gamma": reward_gamma,
            "num_seeds": num_seeds,
            "num_ratios": len(ratio_configs),
        },
        jit_loop=False,
        output_dir=str(brg_dir),
        use_wandb=False,
        use_stdout=False,
        use_progress_bar=False,
        ignore_cli=True,
    )

    def _init_one(seed_val: jax.Array, pt: jax.Array, at: jax.Array, ut: jax.Array, et: jax.Array):
        env_key, agent_key = jax.random.split(jax.random.key(seed_val))
        async_env = AsyncEnvironment(
            logged_env,
            env_config=array_env_params,
            rng_key=env_key,
            default_action="repeat_last",
            ticks_per_step=et,
            step_duration=jnp.int32(0),
        )
        obs0, async_env = async_env.reset()
        obs0_f32 = jnp.asarray(obs0, dtype=jnp.float32)
        agent = agent_cls.init(
            action_dim,
            obs0_f32,
            agent_key,
            perceive_ticks=pt,
            act_ticks=at,
            learn_ticks=ut,
            **agent_config,
        )
        return (
            jax.tree.map(jnp.asarray, agent),
            jax.tree.map(jnp.asarray, async_env),
            obs0_f32,
            jnp.float32(0.0),
            jnp.bool_(False),
            jnp.bool_(False),
        )

    def construct() -> dict[str, Any]:
        seed_ids = jnp.arange(num_seeds, dtype=jnp.int32)
        init_grid = jax.vmap(
            lambda pt, at, ut, et: jax.vmap(_init_one, in_axes=(0, None, None, None, None))(seed_ids, pt, at, ut, et)
        )
        ag, ev, ob, rw, dn, tr = init_grid(
            ratio_arrays["perceive_ticks"],
            ratio_arrays["act_ticks"],
            ratio_arrays["update_ticks"],
            ratio_arrays["env_step_ticks"],
        )
        return dict(
            agents=ag,
            async_envs=ev,
            observations=ob,
            rewards=rw,
            dones=dn,
            truncateds=tr,
        )

    agents, async_envs, observations, rewards, dones, truncateds = experiment.init_state(construct)
    _register_brg_checkpoints(experiment)

    step_seeds = jax.vmap(
        lambda ag, ev, ob, rw, dn, tr: _step_smdp_env_period(
            ag, ev, ob, rw, dn, tr, max_steps_in_episode
        ),
        axis_name="_seed",
    )

    def _scan_one_ratio(ag_r, ev_r, ob_r, rw_r, dn_r, tr_r):
        def _body(carry, _):
            ag, ev, ob, rw, dn, tr, ret_sum, ep_cnt, m_sum, u_cnt = carry
            ag, ev, ob, rw, dn, tr, ep_done, fin_ret, learn_m = step_seeds(ag, ev, ob, rw, dn, tr)
            ret_sum = ret_sum + jnp.where(ep_done, fin_ret, jnp.float32(0.0))
            ep_cnt = ep_cnt + ep_done.astype(jnp.float32)
            updated = ~jnp.isnan(learn_m[..., 0])
            m_sum = m_sum + jnp.nan_to_num(learn_m)
            u_cnt = u_cnt + updated.astype(jnp.float32)
            return (ag, ev, ob, rw, dn, tr, ret_sum, ep_cnt, m_sum, u_cnt), None

        z_1d = jnp.zeros((num_seeds,), dtype=jnp.float32)
        z_2d = jnp.zeros((num_seeds, num_metrics), dtype=jnp.float32)
        (ag_o, ev_o, ob_o, rw_o, dn_o, tr_o, r_sum, e_cnt, m_sum, u_cnt), _ = jax.lax.scan(
            _body,
            (ag_r, ev_r, ob_r, rw_r, dn_r, tr_r, z_1d, z_1d, z_2d, z_1d),
            None,
            length=logging_frequency,
        )
        mean_ret = jnp.where(e_cnt > 0, r_sum / jnp.maximum(e_cnt, 1.0), jnp.nan)
        mean_met = m_sum / jnp.maximum(u_cnt[..., None], 1.0)
        return ag_o, ev_o, ob_o, rw_o, dn_o, tr_o, mean_ret, e_cnt, mean_met

    run_bin = jax.jit(jax.vmap(_scan_one_ratio, axis_name="_ratio"))
    completed_bins = max(0, experiment._ckpt.latest_checkpoint_step - 1)
    metric_handles = _open_brg_metric_writers(
        output_directory,
        args,
        spec,
        variant,
        learning_sync_ratio,
        reward_gamma,
        ratio_configs,
        resume_max_step=completed_bins * logging_frequency,
    )
    t_start = time.perf_counter()
    try:
        for bin_step in experiment.steps(num_bins):
            agents, async_envs, observations, rewards, dones, truncateds, mean_ret, ep_cnt, mean_met = (
                run_bin(agents, async_envs, observations, rewards, dones, truncateds)
            )
            _write_bin_metrics(
                metric_handles,
                agent_cls.metric_names,
                np.asarray(mean_ret),
                np.asarray(ep_cnt),
                np.asarray(mean_met),
                bin_step * logging_frequency,
                time.perf_counter() - t_start,
                time.time(),
            )
    finally:
        for handle in metric_handles:
            handle.close()
    return output_directory


def _truncate_jsonl_after_step(metrics_path: Path, max_step: int) -> None:
    """Keep only JSONL metric rows with step <= max_step so resumed runs never duplicate bins."""
    if not metrics_path.exists():
        return
    kept: list[str] = []
    with metrics_path.open() as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if int(row.get("step", 0)) <= max_step:
                kept.append(text)
    metrics_path.write_text("".join(f"{line}\n" for line in kept))


def _open_brg_metric_writers(
    output_directory: Path,
    args: SweepArgs,
    spec: AlgorithmSpec,
    variant: VariantName,
    learning_sync_ratio: float,
    reward_gamma: float,
    ratio_configs: list[dict[str, int]],
    ratio_targets: list[tuple[VariantName, Path]] | None = None,
    resume_max_step: int = 0,
    run_index_offsets: dict[Path, int] | None = None,
) -> list[Any]:
    """Create BRG-compatible config-{idx} directories, write config.json, and open metrics.jsonl files."""
    targets = [(variant, output_directory)] * len(ratio_configs) if ratio_targets is None else ratio_targets
    per_dir_counters: dict[Path, int] = {} if run_index_offsets is None else dict(run_index_offsets)
    handles = []
    for ratio_cfg, (row_variant, target_dir) in zip(ratio_configs, targets, strict=True):
        target_dir.mkdir(parents=True, exist_ok=True)
        run_index = per_dir_counters.get(target_dir, 0)
        for seed in range(args.num_seeds):
            cfg_dir = target_dir / f"config-{run_index}"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_payload = {
                "env_domain": args.env_domain,
                "env_name": args.env_name,
                "backend": args.backend,
                "algorithm": spec.name,
                "variant": row_variant,
                "learning_sync_ratio": learning_sync_ratio,
                "seed": seed,
                **ratio_cfg,
                "reward_gamma": reward_gamma,
            }
            (cfg_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2))
            metrics_path = cfg_dir / "metrics.jsonl"
            if resume_max_step > 0:
                _truncate_jsonl_after_step(metrics_path, resume_max_step)
                handles.append(metrics_path.open("a"))
            else:
                handles.append(metrics_path.open("w"))
            run_index += 1
        per_dir_counters[target_dir] = run_index
    return handles


def _write_bin_metrics(
    metric_handles: list[Any],
    metric_names: tuple[str, ...],
    ret_np: np.ndarray,
    ep_np: np.ndarray,
    met_np: np.ndarray,
    step_num: int,
    elapsed: float,
    wall: float,
) -> None:
    """Append one logging bin row to every open BRG metrics.jsonl file and flush."""
    num_ratios, num_seeds = ret_np.shape
    flat_idx = 0
    for r_idx in range(num_ratios):
        for s_idx in range(num_seeds):
            ret_val = float(ret_np[r_idx, s_idx])
            row: dict[str, Any] = {
                "step": step_num,
                "elapsed_time": elapsed,
                "wall_time": wall,
            }
            for m_idx, m_name in enumerate(metric_names):
                val = float(met_np[r_idx, s_idx, m_idx])
                row[m_name] = None if math.isnan(val) else val
            row["undiscounted_return"] = None if math.isnan(ret_val) else ret_val
            row["episodes"] = float(ep_np[r_idx, s_idx])
            metric_handles[flat_idx].write(json.dumps(row) + "\n")
            flat_idx += 1
    for handle in metric_handles:
        handle.flush()


def _apply_ready_ratio_updates(
    agents: Any,
    metric_sums: jax.Array,
    update_count: jax.Array,
    ratio_needs_update: jax.Array,
    vmap_deferred_update: Callable[..., Any],
    num_ratios: int,
) -> tuple[Any, jax.Array, jax.Array]:
    """Run deferred updates only for speed ratios whose rollout buffer filled on this step."""

    def _apply_all(upd_carry: tuple[Any, jax.Array, jax.Array]) -> tuple[Any, jax.Array, jax.Array]:
        def _check_ratio(r_idx: int, inner: tuple[Any, jax.Array, jax.Array]) -> tuple[Any, jax.Array, jax.Array]:
            def _update_ratio(target: tuple[Any, jax.Array, jax.Array]) -> tuple[Any, jax.Array, jax.Array]:
                t_ags, t_ms, t_uc = target
                ag_slice = jax.tree.map(lambda leaf: leaf[r_idx], t_ags)
                new_slice, upd_m = vmap_deferred_update(ag_slice)
                t_ags = jax.tree.map(lambda full, upd: full.at[r_idx].set(upd), t_ags, new_slice)
                t_ms = t_ms.at[r_idx].add(jnp.nan_to_num(upd_m))
                t_uc = t_uc.at[r_idx].add(jnp.float32(1.0))
                return t_ags, t_ms, t_uc

            return jax.lax.cond(ratio_needs_update[r_idx], _update_ratio, lambda t: t, inner)

        return jax.lax.fori_loop(0, num_ratios, _check_ratio, upd_carry)

    return jax.lax.cond(jnp.any(ratio_needs_update), _apply_all, lambda c: c, (agents, metric_sums, update_count))


def _init_fused_grid(
    raw_env: Any,
    env_params: Any,
    action_dim: int,
    obs_shape: tuple[int, ...],
    continuous: bool,
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: Any,
    reward_gamma: float,
    use_deferred: bool,
    ratio_arrays: dict[str, jax.Array],
    num_seeds: int,
) -> tuple[Any, AsyncEnvironment, jax.Array, jax.Array, jax.Array]:
    """Initialize all (num_ratios, num_seeds) (agent, AsyncEnvironment) pairs in one vmapped jit call."""
    designs = VARIANT_DESIGNS[variant]
    agent_class = spec.base_class
    array_env_params = None if env_params is None else jax.tree.map(jnp.asarray, env_params)

    def _init_one(seed_val, pt, st, at, ut, et):
        env_rng_key, agent_rng_key = jax.random.split(jax.random.key(seed_val), 2)
        async_env = AsyncEnvironment(
            raw_env,
            env_config=array_env_params,
            rng_key=env_rng_key,
            default_action="repeat_last",
            ticks_per_step=et,
            step_duration=jnp.int32(0),
        )
        initial_obs, async_env = async_env.reset()
        workload = {"perceive": pt, "act": at, "learn": ut}
        if spec.base_ticks[1] > 0:
            workload["decision_time_plan"] = st
        init_kwargs: dict[str, Any] = {
            "designs": designs,
            "workload_ticks": workload,
            "agent_discount_factor": reward_gamma,
            "on_missed_interaction": accumulate_discounted_reward,
        }
        if spec.supports_defer_update:
            init_kwargs["defer_update"] = use_deferred
        agent = agent_class.init(
            agent_config,
            action_dim,
            obs_shape,
            agent_rng_key,
            continuous=continuous,
            **init_kwargs,
        )
        return (
            jax.tree.map(jnp.asarray, agent),
            async_env,
            jnp.asarray(initial_obs, dtype=jnp.float32),
            jnp.float32(0.0),
            jnp.int32(0),
        )

    def _init_ratio(pt, st, at, ut, et, seeds):
        return jax.vmap(_init_one, in_axes=(0, None, None, None, None, None))(seeds, pt, st, at, ut, et)

    seed_array = jnp.arange(num_seeds, dtype=jnp.int32)
    return jax.jit(jax.vmap(_init_ratio, in_axes=(0, 0, 0, 0, 0, None)))(
        ratio_arrays["perceive_ticks"],
        ratio_arrays["search_ticks"],
        ratio_arrays["act_ticks"],
        ratio_arrays["update_ticks"],
        ratio_arrays["env_step_ticks"],
        seed_array,
    )


def _register_brg_checkpoints(
    experiment: Experiment,
    checkpoint_every_minutes: int = 30,
    requeue_exit_code: int = 140,
) -> None:
    """Register periodic, SLURM-signal, and end-of-run BRG checkpoints on experiment."""
    if "SLURM_TMPDIR" in os.environ:
        (Path(os.environ["SLURM_TMPDIR"]) / "python_pid.txt").write_text(str(os.getpid()))

    @experiment.on_signal(signal.SIGTERM)
    @experiment.on_signal(signal.SIGUSR1)
    def checkpoint_and_requeue(_sig: int) -> None:
        experiment.request_checkpoint(exit_after=requeue_exit_code)

    @experiment.on_minutes(every=checkpoint_every_minutes)
    def periodic_checkpoint() -> None:
        experiment.request_checkpoint()

    @experiment.on_end()
    def final_checkpoint() -> None:
        experiment.request_checkpoint()


def _resolve_fused_env(
    args: SweepArgs, spec: AlgorithmSpec, agent_config: Any
) -> tuple[Any, Any, bool, int, tuple[int, ...], int]:
    """Return (raw_env, env_params, continuous, action_dim, obs_shape, max_steps_in_episode) for fused vmap."""
    if args.env_domain == "gymnax":
        raw_env, env_params = gymnax.make(args.env_name)
        action_space = raw_env.action_space(env_params)
        continuous = not hasattr(action_space, "n")
        action_dim = action_space.shape[0] if continuous else int(action_space.n)
        return (
            raw_env,
            env_params,
            continuous,
            action_dim,
            raw_env.observation_space(env_params).shape,
            int(env_params.max_steps_in_episode),
        )
    wrapped = make_env(resolve_env_config(args), gamma=spec.discount_gamma(agent_config))
    return (
        wrapped,
        None,
        wrapped.has_continuous_action_space,
        wrapped.action_dim,
        wrapped.observation_shape,
        args.episode_length,
    )


def _run_fused_variant(
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: Any,
    args: SweepArgs,
    learning_sync_ratio: float,
    output_directory: Path,
    ratio_configs: list[dict[str, int]],
    ratio_targets: list[tuple[VariantName, Path]] | None = None,
    brg_subdir: str = "_brg",
    run_index_offsets: dict[Path, int] | None = None,
) -> Path:
    """Run all ratios x num_seeds fused in one GPU vmap over (agent, AsyncEnvironment) pairs."""
    raw_env, env_params, continuous, action_dim, obs_shape, max_steps_in_episode = _resolve_fused_env(
        args, spec, agent_config
    )

    agent_class = spec.base_class
    reward_gamma = spec.discount_gamma(agent_config) if variant in ("async_smdp", "async_smdp_update_observing") else 1.0
    batch_period = spec.batch_period(agent_config)
    use_deferred = spec.supports_defer_update and (batch_period > 1)
    logging_frequency = max(1, args.total_env_steps // args.num_eval_bins)
    num_bins = args.total_env_steps // logging_frequency
    num_ratios = len(ratio_configs)
    num_seeds = args.num_seeds
    num_metrics = len(agent_class.metric_names)

    ratio_arrays = {
        field: jnp.asarray([cfg[field] for cfg in ratio_configs], dtype=jnp.int32)
        for field in ("perceive_ticks", "search_ticks", "act_ticks", "update_ticks", "env_step_ticks")
    }
    brg_dir = output_directory / brg_subdir
    brg_dir.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(
        project=f"async-rl-{args.env_name}-{spec.name}-{variant}",
        config=dict(
            env_domain=args.env_domain,
            env_name=args.env_name,
            backend=args.backend,
            algorithm=spec.name,
            variant=variant,
            num_seeds=num_seeds,
            num_ratios=num_ratios,
            logging_frequency=logging_frequency,
            learning_sync_ratio=learning_sync_ratio,
        ),
        jit_loop=False,
        output_dir=str(brg_dir),
        use_wandb=False,
        use_stdout=False,
        use_progress_bar=False,
        ignore_cli=True,
    )

    def construct() -> dict[str, Any]:
        init_agents, init_envs, init_observations, init_ep_returns, init_ep_steps = _init_fused_grid(
            raw_env,
            env_params,
            action_dim,
            obs_shape,
            continuous,
            spec,
            variant,
            agent_config,
            reward_gamma,
            use_deferred,
            ratio_arrays,
            num_seeds,
        )
        return dict(
            agents=init_agents,
            async_envs=init_envs,
            observations=init_observations,
            ep_returns=init_ep_returns,
            ep_steps=init_ep_steps,
        )

    agents, async_envs, observations, ep_returns, ep_steps = experiment.init_state(construct)
    _register_brg_checkpoints(experiment)

    vmap_deferred_update = jax.vmap(lambda ag: ag.run_deferred_update())

    def _step_one_run(agent, cur_async_env, obs, ep_ret, ep_st):
        return _step_one_env_period_unified(
            agent, cur_async_env, obs, ep_ret, ep_st, max_steps_in_episode, batch_period
        )

    vmap_step_all = jax.vmap(jax.vmap(_step_one_run))

    @jax.jit
    def _run_bin(agents_in, async_envs_in, obs_in, ep_ret_in, ep_steps_in):
        def _scan_body(carry, _):
            ags, envs, obs, ep_r, ep_s, ret_sum, ep_cnt, m_sums, u_cnts = carry
            ags, envs, obs, ep_r, ep_s, ep_done, fin_ret, learn_m, rollout_filled = vmap_step_all(
                ags, envs, obs, ep_r, ep_s
            )
            ret_sum = ret_sum + jnp.where(ep_done, fin_ret, jnp.float32(0.0))
            ep_cnt = ep_cnt + ep_done.astype(jnp.float32)

            if use_deferred:
                ratio_needs_update = jnp.any(rollout_filled, axis=1)
                ags, m_sums, u_cnts = _apply_ready_ratio_updates(
                    ags, m_sums, u_cnts, ratio_needs_update, vmap_deferred_update, num_ratios
                )
            else:
                has_upd = ~jnp.isnan(learn_m[..., 0])
                m_sums = m_sums + jnp.nan_to_num(learn_m)
                u_cnts = u_cnts + has_upd.astype(jnp.float32)

            return (ags, envs, obs, ep_r, ep_s, ret_sum, ep_cnt, m_sums, u_cnts), None

        init_carry = (
            agents_in,
            async_envs_in,
            obs_in,
            ep_ret_in,
            ep_steps_in,
            jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
            jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
            jnp.zeros((num_ratios, num_seeds, num_metrics), dtype=jnp.float32),
            jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
        )
        (ags_out, envs_out, obs_out, ep_r_out, ep_s_out, ret_sum, ep_cnt, m_sums, u_cnts), _ = jax.lax.scan(
            _scan_body, init_carry, jnp.arange(logging_frequency, dtype=jnp.int32)
        )
        mean_return = jnp.where(ep_cnt > 0, ret_sum / jnp.maximum(ep_cnt, 1.0), jnp.nan)
        mean_metrics = m_sums / jnp.maximum(u_cnts[..., None], 1.0)
        return ags_out, envs_out, obs_out, ep_r_out, ep_s_out, mean_return, ep_cnt, mean_metrics

    # BRG names checkpoints by resume_step = last_completed_step + 1 (0 when no checkpoint exists).
    completed_bins = max(0, experiment._ckpt.latest_checkpoint_step - 1)
    metric_handles = _open_brg_metric_writers(
        output_directory,
        args,
        spec,
        variant,
        learning_sync_ratio,
        reward_gamma,
        ratio_configs,
        ratio_targets=ratio_targets,
        resume_max_step=completed_bins * logging_frequency,
        run_index_offsets=run_index_offsets,
    )
    try:
        for bin_step in experiment.steps(num_bins):
            agents, async_envs, observations, ep_returns, ep_steps, mean_return, ep_cnt, mean_metrics = _run_bin(
                agents, async_envs, observations, ep_returns, ep_steps
            )
            ret_np = np.asarray(mean_return)
            step_num = bin_step * logging_frequency
            _write_bin_metrics(
                metric_handles,
                agent_class.metric_names,
                ret_np,
                np.asarray(ep_cnt),
                np.asarray(mean_metrics),
                step_num,
                float(experiment.elapsed_time),
                float(experiment.wall_time),
            )
            if bin_step % max(1, num_bins // 5) == 0 or bin_step == 1:
                valid_means = [float(np.nanmean(ret_np[r])) for r in range(num_ratios)]
                print(
                    f"[{args.env_name}:{spec.name}:{variant}] bin {bin_step}/{num_bins} "
                    f"({step_num:,} steps, {experiment.elapsed_time:.1f}s) mean_ret_range="
                    f"[{np.nanmin(valid_means):.1f}, {np.nanmax(valid_means):.1f}]",
                    flush=True,
                )
    finally:
        for handle in metric_handles:
            handle.close()

    return output_directory


def _max_ratios_for_checkpoint(args: SweepArgs, agent_config: Any, spec: AlgorithmSpec) -> int:
    """Keep single rollout-buffer checkpoint leaves under 350 MiB so CUDA pinned host transfers succeed."""
    if args.max_ratios_per_chunk is not None:
        return max(1, args.max_ratios_per_chunk)
    env = make_env(resolve_env_config(args), gamma=spec.discount_gamma(agent_config))
    obs_dim = math.prod(env.observation_shape) + 16
    batch_period = max(1, spec.batch_period(agent_config))
    bytes_per_ratio = args.num_seeds * batch_period * obs_dim * 4
    max_leaf_bytes = 350 * 1024 * 1024
    return max(1, max_leaf_bytes // max(1, bytes_per_ratio))


def _run_chunked_fused(
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: Any,
    args: SweepArgs,
    learning_sync_ratio: float,
    output_directory: Path,
    ratio_configs: list[dict[str, int]],
    ratio_targets: list[tuple[VariantName, Path]] | None = None,
) -> Path:
    """Split ratio_configs into checkpoint-safe chunks when large obs/rollout buffers exceed pinned host limits."""
    chunk_size = _max_ratios_for_checkpoint(args, agent_config, spec)
    if len(ratio_configs) <= chunk_size:
        return _run_fused_variant(
            spec, variant, agent_config, args, learning_sync_ratio, output_directory, ratio_configs, ratio_targets
        )
    targets = [(variant, output_directory)] * len(ratio_configs) if ratio_targets is None else ratio_targets
    per_dir_offsets: dict[Path, int] = {}
    for chunk_idx, start in enumerate(range(0, len(ratio_configs), chunk_size)):
        sub_ratios = ratio_configs[start : start + chunk_size]
        sub_targets = targets[start : start + chunk_size]
        _run_fused_variant(
            spec,
            variant,
            agent_config,
            args,
            learning_sync_ratio,
            output_directory,
            sub_ratios,
            ratio_targets=sub_targets,
            brg_subdir=f"_brg_chunk_{chunk_idx}",
            run_index_offsets=dict(per_dir_offsets),
        )
        for _, target_dir in sub_targets:
            per_dir_offsets[target_dir] = per_dir_offsets.get(target_dir, 0) + args.num_seeds
    return output_directory


def _run_fused_sweep(
    spec: AlgorithmSpec,
    agent_config: Any,
    args: SweepArgs,
    ratio_schedule: list[dict[str, int]],
    learning_sync_ratio: float,
    expected_bins: int,
) -> dict[VariantName, Path]:
    """Run all requested variants via fused multi-ratio GPU scans, combining sync and async when both are due."""
    outputs: dict[VariantName, Path] = {}
    sync_cfg = {
        "perceive_ticks": 0,
        "search_ticks": 0,
        "act_ticks": 0,
        "update_ticks": 0,
        "env_step_ticks": 1,
        "ratio_num": 1,
        "ratio_den": 1,
    }
    remaining = list(args.variants)
    if "sync" in remaining and "async" in remaining:
        sync_dir = _variant_output_dir(args, spec, "sync")
        async_dir = _variant_output_dir(args, spec, "async")
        sync_done = args.resume and _variant_is_complete(sync_dir, args.num_seeds, expected_bins)
        async_done = args.resume and _variant_is_complete(async_dir, len(ratio_schedule) * args.num_seeds, expected_bins)
        if not sync_done and not async_done:
            t0 = time.perf_counter()
            combined_targets: list[tuple[VariantName, Path]] = [("sync", sync_dir)] + [
                ("async", async_dir) for _ in ratio_schedule
            ]
            _run_chunked_fused(
                spec,
                "async",
                agent_config,
                args,
                learning_sync_ratio,
                async_dir,
                [sync_cfg, *ratio_schedule],
                ratio_targets=combined_targets,
            )
            print(
                f"[{args.env_name}:{spec.name}:sync+async] finished {args.total_env_steps} env steps in "
                f"{time.perf_counter() - t0:.1f}s -> {sync_dir}, {async_dir}",
                flush=True,
            )
            outputs["sync"] = sync_dir
            outputs["async"] = async_dir
            remaining = [v for v in remaining if v not in ("sync", "async")]

    for variant in remaining:
        t0 = time.perf_counter()
        variant_dir = _variant_output_dir(args, spec, variant)
        variant_ratios = [sync_cfg] if variant == "sync" else ratio_schedule
        expected_runs = len(variant_ratios) * args.num_seeds
        if args.resume and _variant_is_complete(variant_dir, expected_runs, expected_bins):
            print(f"[{args.env_name}:{spec.name}:{variant}] already complete -> {variant_dir}", flush=True)
            outputs[variant] = variant_dir
            continue
        _run_chunked_fused(spec, variant, agent_config, args, learning_sync_ratio, variant_dir, variant_ratios)
        outputs[variant] = variant_dir
        print(
            f"[{args.env_name}:{spec.name}:{variant}] finished {args.total_env_steps} env steps in "
            f"{time.perf_counter() - t0:.1f}s -> {variant_dir}",
            flush=True,
        )
    return outputs


def _run_ppo_sweep(
    spec: AlgorithmSpec,
    agent_config: dict[str, Any],
    args: SweepArgs,
    ratio_schedule: list[dict[str, int]],
    learning_sync_ratio: float,
    expected_bins: int,
) -> dict[VariantName, Path]:
    """Run all requested PPO variants directly using PPO, SemiMDPPPO, and ObserveUpdatePPO."""
    sync_cfg = {
        "perceive_ticks": 0,
        "search_ticks": 0,
        "act_ticks": 0,
        "update_ticks": 0,
        "env_step_ticks": 1,
        "ratio_num": 1,
        "ratio_den": 1,
    }
    ppo_outputs: dict[VariantName, Path] = {}
    for variant in args.variants:
        variant_dir = _variant_output_dir(args, spec, variant)
        variant_ratios = [sync_cfg] if variant == "sync" else ratio_schedule
        if args.resume and _variant_is_complete(variant_dir, len(variant_ratios) * args.num_seeds, expected_bins):
            ppo_outputs[variant] = variant_dir
            continue
        if not args.resume:
            shutil.rmtree(variant_dir, ignore_errors=True)
        _run_ppo_variant(spec, variant, agent_config, args, learning_sync_ratio, variant_dir, variant_ratios)
        ppo_outputs[variant] = variant_dir
    return ppo_outputs


def _ppo_fused_kernel_base_ticks(args: SweepArgs, spec: AlgorithmSpec, agent_config: dict[str, Any]) -> tuple[int, int, int, int]:
    """Derive PPO (perceive, 0, act, update) base ticks directly from XLA fused kernel counts."""
    _raw_env, _env_params, _continuous, action_dim, obs_shape, _max_steps = _resolve_fused_env(
        args, spec, agent_config
    )
    sample_obs = jnp.zeros(obs_shape, dtype=jnp.float32)
    sample_agent = PPO.init(action_dim, sample_obs, jax.random.key(0), **agent_config)
    delays, _ = sample_agent.estimate_delays(sample_obs)
    return (delays["perceive_ticks"], 0, delays["act_ticks"], delays["learn_ticks"])


def run_algorithm_sweep(args: SweepArgs) -> dict[VariantName, Path]:
    """Run the requested variants for args.algorithm on Gymnax or Brax MuJoCo."""
    spec = ALGORITHM_SPECS[args.algorithm]
    agent_config = spec.build_config(args)
    base_ticks = _ppo_fused_kernel_base_ticks(args, spec, agent_config) if args.algorithm == "ppo" else spec.base_ticks
    ratio_schedule, learning_sync_ratio = build_speed_ratio_schedule(base_ticks)
    logging_frequency = max(1, args.total_env_steps // args.num_eval_bins)
    expected_bins = args.total_env_steps // logging_frequency
    if args.algorithm == "ppo":
        return _run_ppo_sweep(spec, agent_config, args, ratio_schedule, learning_sync_ratio, expected_bins)

    if args.group_index is None and args.group_slice is None:
        return _run_fused_sweep(spec, agent_config, args, ratio_schedule, learning_sync_ratio, expected_bins)

    batch_period = spec.batch_period(agent_config)
    outputs: dict[VariantName, Path] = {}
    sync_cfg = {
        "perceive_ticks": 0,
        "search_ticks": 0,
        "act_ticks": 0,
        "update_ticks": 0,
        "env_step_ticks": 1,
        "ratio_num": 1,
        "ratio_den": 1,
    }

    for variant in args.variants:
        t0 = time.perf_counter()
        variant_dir = _variant_output_dir(args, spec, variant)
        if variant == "sync":
            cadence = compute_update_cadence(sync_cfg, batch_period) if batch_period > 1 else None
            vmap_runs = [{"seed": seed, **sync_cfg} for seed in range(args.num_seeds)]
            _run_brg_group(spec, variant, agent_config, args, learning_sync_ratio, variant_dir, vmap_runs, cadence)
        elif batch_period > 1:
            # Group ratios sharing an identical (first_full, period) cadence so each BRG vmap is as wide as possible.
            cadence_groups: dict[tuple[int, int], list[dict[str, int]]] = {}
            for ratio_cfg in ratio_schedule:
                cadence = compute_update_cadence(ratio_cfg, batch_period)
                cadence_groups.setdefault(cadence, []).append(ratio_cfg)
            for idx, (cadence, group_ratios) in enumerate(cadence_groups.items()):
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
            f"[{args.env_name}:{spec.name}:{variant}] finished {args.total_env_steps} env steps in "
            f"{time.perf_counter() - t0:.1f}s -> {variant_dir}",
            flush=True,
        )
    return outputs


def main(args: SweepArgs | None = None) -> None:
    """CLI entry point for running speed-ratio sweeps."""
    parsed_args = tyro.cli(SweepArgs) if args is None else args
    run_algorithm_sweep(parsed_args)


if __name__ == "__main__":
    main()
