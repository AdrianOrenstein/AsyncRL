from __future__ import annotations

import itertools
import json
import math
import os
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
from algs.ppo import NetworkConfig, PPOBase, PPOConfig, default_float
from algs.qrc import QRCBase, QRCConfig
from algs.stream_spr import QRCSPRBase, StreamQSPRBase, StreamSPRConfig
from algs.treeqn import TreeQNBase, TreeQNConfig
from async_rl import AsyncEnvironment, AsyncEnvironmentState
from brg.experiment import Experiment
from brg.experiment._scan import CallbackCheckRateWarning, SlowChunkWarning
from envs import EnvConfig, EnvDomain, make_env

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


def load_ppo_config(args: SweepArgs) -> PPOConfig:
    """Build PPO config for CartPole, Brax MuJoCo (jax_reference MLP), or MinAtar (Young & Tian CNN)."""
    base_config = PPOConfig()
    is_brax = args.env_domain == "brax"
    is_minatar = args.env_domain == "gymnax" and args.env_name.endswith("-MinAtar")
    if is_brax:
        rollout_steps = 2048 if args.rollout_steps is None else args.rollout_steps
        num_mini_batch = 32 if args.num_mini_batch is None else args.num_mini_batch
        entropy_coef = 0.0 if args.entropy_coef is None else args.entropy_coef
        default_actor_lr = base_config.actor_lr
        default_critic_lr = base_config.critic_lr
        actor_net = base_config.actor_network_config
        critic_net = base_config.critic_network_config
        shared_encoder = False
    elif is_minatar:
        env = make_env(resolve_env_config(args), gamma=base_config.gamma)
        # PureJaxRL / CleanRL MinAtar PPO hyperparameters + Young & Tian (2019) MinAtar CNN.
        rollout_steps = 128 if args.rollout_steps is None else args.rollout_steps
        num_mini_batch = 4 if args.num_mini_batch is None else args.num_mini_batch
        entropy_coef = 0.01 if args.entropy_coef is None else args.entropy_coef
        default_actor_lr = 2.5e-4
        default_critic_lr = 2.5e-4
        minatar_net = NetworkConfig(
            hiddens=(128,),
            act_fn="relu",
            conv_image_shape=(env.observation_shape[0], env.observation_shape[1], env.observation_shape[2]),
            conv_features=16,
            conv_kernel_size=(3, 3),
            conv_strides=(1, 1),
        )
        actor_net = minatar_net
        critic_net = minatar_net
        shared_encoder = True
    else:
        rollout_steps = 64 if args.rollout_steps is None else args.rollout_steps
        num_mini_batch = 4 if args.num_mini_batch is None else args.num_mini_batch
        entropy_coef = base_config.entropy_coef if args.entropy_coef is None else args.entropy_coef
        lr_scale = rollout_steps / float(base_config.rollout_steps)
        default_actor_lr = base_config.actor_lr * lr_scale
        default_critic_lr = base_config.critic_lr * lr_scale
        actor_net = base_config.actor_network_config
        critic_net = base_config.critic_network_config
        shared_encoder = False
    return base_config.replace(
        rollout_steps=rollout_steps,
        epochs=args.epochs,
        num_mini_batch=num_mini_batch,
        entropy_coef=entropy_coef,
        shared_encoder=shared_encoder,
        actor_lr=default_actor_lr if args.actor_lr is None else args.actor_lr,
        critic_lr=default_critic_lr if args.critic_lr is None else args.critic_lr,
        actor_network_config=actor_net,
        critic_network_config=critic_net,
    )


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
        base_ticks=(2, 0, 1, 27),
        batch_period=lambda cfg: int(cfg.rollout_steps),
        base_class=PPOBase,
        build_config=load_ppo_config,
        supports_defer_update=True,
        discount_gamma=lambda cfg: float(cfg.gamma),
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
    environment_state: Any,
    environment_observation: jax.Array,
    async_env: AsyncEnvironment,
    env_params: Any,
    episode_steps: jax.Array,
    metric_sums: jax.Array,
    update_count: jax.Array,
    rng: jax.Array,
) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Execute one full env_step_ticks period and fold/commit the arriving boundary observation."""
    env_period = jnp.int32(async_env.agent_tick_rate)
    k_inf, k_env0, k_span, k_env1, k_commit = jax.random.split(rng, 5)

    # Part A: Tick 0 (schedule step on already-committed boundary observation) + span ticks.
    agent = agent.replace(timers={name: timer.clear_tick_flags() for name, timer in agent.timers.items()})
    agent, _ = agent.schedule(environment_observation, jnp.bool_(True), k_inf)
    obs0, env_st0, rew0, done0, _ = async_env.step(k_env0, environment_state, agent.previous_action, env_params)
    span_ticks = env_period - jnp.int32(1)

    def _run_span(carry: tuple[Any, Any]) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array]:
        ag, es = carry
        ag = ag.step_non_boundary_span(span_ticks, k_span)
        n_obs, n_inner, n_rew, n_done, n_info = async_env._env.step(
            k_env1, es.environment_state, ag.previous_action, env_params
        )
        n_es = AsyncEnvironmentState(
            time=es.time + span_ticks,
            environment_state=n_inner,
            last_transition=(n_obs, n_rew, n_done, n_info),
        )
        return ag, n_es, jnp.asarray(n_obs, dtype=jnp.float32), jnp.float32(n_rew), jnp.bool_(n_done)

    def _no_span(carry: tuple[Any, Any]) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array]:
        ag, es = carry
        return ag, es, jnp.asarray(obs0, dtype=jnp.float32), jnp.float32(rew0), jnp.bool_(done0)

    agent, final_es, next_obs, reward, done = jax.lax.cond(
        span_ticks > 0, _run_span, _no_span, (agent, env_st0)
    )

    next_ep_steps = episode_steps + jnp.int32(1)
    truncated = done & (next_ep_steps >= jnp.int32(env_params.max_steps_in_episode))
    boundary_info = {"new_observation": jnp.bool_(True), "truncated": truncated}

    # Part B: Fold/commit arriving boundary observation and pause any newly started update until act finishes.
    agent, learn_m, _, _ = agent._fold_and_commit(next_obs, reward, done, boundary_info, k_commit)

    has_upd = ~jnp.isnan(learn_m[0])
    metric_sums = metric_sums + jnp.nan_to_num(learn_m)
    update_count = update_count + has_upd.astype(jnp.float32)

    return agent, final_es, next_obs, reward, done, next_ep_steps, metric_sums, update_count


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
            raw_env, environment_tick_rate=1, agent_tick_rate=experiment.config.env_step_ticks
        )
        initial_observation, environment_state = async_env.reset(experiment.next_key(), env_params)
        workload_ticks = _workload_ticks_for_spec(spec, experiment.config)
        init_kwargs: dict[str, Any] = {
            "designs": designs,
            "workload_ticks": workload_ticks,
            "agent_discount_factor": reward_gamma,
            "on_missed_interaction": accumulate_discounted_reward,
        }
        if spec.supports_defer_update:
            init_kwargs["defer_update"] = defer_update
        agent, _ = agent_class.init(agent_config, action_dim, obs_shape, experiment.next_key(), **init_kwargs)
        return dict(
            agent=jax.tree.map(jnp.asarray, agent),
            environment_state=jax.tree.map(jnp.asarray, environment_state),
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
            raw_env, environment_tick_rate=1, agent_tick_rate=experiment.config.env_step_ticks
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
    environment_state: Any,
    environment_observation: jax.Array,
    async_env: AsyncEnvironment,
    batch_period: int,
    rng: jax.Array,
) -> tuple[Any, Any, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance one unified Env period with a single inner env step, returning unnormalized episode stats."""
    env_period = jnp.int32(async_env.agent_tick_rate)
    k_inf, k_span, k_env, k_commit = jax.random.split(rng, 4)

    agent = agent.replace(timers={name: timer.clear_tick_flags() for name, timer in agent.timers.items()})
    agent, _ = agent.schedule(environment_observation, jnp.bool_(True), k_inf)
    span_ticks = env_period - jnp.int32(1)
    agent = jax.lax.cond(
        span_ticks > 0,
        lambda ag: ag.step_non_boundary_span(span_ticks, k_span),
        lambda ag: ag,
        agent,
    )

    n_obs, n_inner, n_rew, n_done, n_info = async_env.step_wrapped(
        k_env, environment_state.environment_state, agent.previous_action
    )
    final_es = AsyncEnvironmentState(
        time=environment_state.time + env_period,
        environment_state=n_inner,
        last_transition=(n_obs, n_rew, n_done, n_info),
    )
    next_obs = jnp.asarray(n_obs, dtype=jnp.float32)
    reward = jnp.float32(n_rew)
    done = jnp.bool_(n_done)
    truncated = jnp.bool_(n_info["truncated"])
    true_next_obs = jnp.asarray(n_info["true_next_obs"], dtype=jnp.float32)
    ep_done = jnp.bool_(n_info["returned_episode"])
    ep_return = jnp.float32(n_info["returned_episode_returns"])

    boundary_info = {
        "new_observation": jnp.bool_(True),
        "truncated": truncated,
        "true_next_obs": true_next_obs,
    }
    prev_cursor = agent._schedule_cursor() if hasattr(agent, "_schedule_cursor") else jnp.int32(0)
    agent, learn_m, _, _ = agent._fold_and_commit(next_obs, reward, done, boundary_info, k_commit)
    next_cursor = agent._schedule_cursor() if hasattr(agent, "_schedule_cursor") else jnp.int32(0)
    rollout_filled = (prev_cursor == jnp.int32(batch_period - 1)) & (next_cursor == jnp.int32(0))
    return agent, final_es, next_obs, ep_done, ep_return, learn_m, rollout_filled


def _step_ppo_deferred_light(
    agent_light: PPOBase,
    active_params: Any,
    environment_state: AsyncEnvironmentState,
    environment_observation: jax.Array,
    async_env: AsyncEnvironment,
    batch_period: int,
    rng: jax.Array,
) -> tuple[PPOBase, AsyncEnvironmentState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...]]:
    """Advance one PPO deferred-update env period without copying pending params, Adam opt_state, or rollout buffers."""
    env_period = jnp.int32(async_env.agent_tick_rate)
    k_inf, k_span, k_env, _k_commit = jax.random.split(rng, 4)

    lt_in = agent_light.timers["learn"]
    was_active = lt_in.ticks_left > 0
    was_upd_pending = agent_light.update_pending
    # Setting pending=value lets XLA CSE eliminate TimedMethod.step weight copies inside vmap.
    agent = agent_light._set_timer("learn", lt_in.replace(value=active_params, pending=active_params))
    agent = agent.replace(timers={name: timer.clear_tick_flags() for name, timer in agent.timers.items()})
    agent, _ = agent.schedule(environment_observation, jnp.bool_(True), k_inf)
    span_ticks = env_period - jnp.int32(1)
    agent = jax.lax.cond(
        span_ticks > 0,
        lambda ag: ag.step_non_boundary_span(span_ticks, k_span),
        lambda ag: ag,
        agent,
    )

    n_obs, n_inner, n_rew, n_done, n_info = async_env.step_wrapped(
        k_env, environment_state.environment_state, agent.previous_action
    )
    final_es = AsyncEnvironmentState(
        time=environment_state.time + env_period,
        environment_state=n_inner,
        last_transition=(n_obs, n_rew, n_done, n_info),
    )
    next_obs = jnp.asarray(n_obs, dtype=jnp.float32)
    reward = jnp.float32(n_rew)
    done = jnp.bool_(n_done)
    truncated = jnp.bool_(n_info["truncated"])
    terminated = done & (~truncated)
    true_next_obs = jnp.asarray(n_info["true_next_obs"], dtype=jnp.float32)
    ep_done = jnp.bool_(n_info["returned_episode"])
    ep_return = jnp.float32(n_info["returned_episode_returns"])

    should_fold = agent.has_previous | agent._inference_active()
    already_done = agent.pending_terminated | agent.pending_truncated
    _, acc_rew, _, _ = agent.on_missed_interaction(
        (next_obs, agent.pending_reward, already_done, {}),
        (next_obs, reward, terminated | truncated, {}),
        agent.pending_duration,
        jnp.float32(agent.agent_discount_factor),
    )
    folded_reward = jnp.where(
        agent.pending_duration == 0, reward, jnp.where(already_done, agent.pending_reward, acc_rew)
    )
    agent = agent.replace(
        pending_reward=jnp.where(should_fold, folded_reward, agent.pending_reward),
        pending_terminated=jnp.where(
            should_fold & (~already_done), agent.pending_terminated | terminated, agent.pending_terminated
        ),
        pending_truncated=jnp.where(
            should_fold & (~already_done), agent.pending_truncated | truncated, agent.pending_truncated
        ),
        pending_duration=jnp.where(
            should_fold & (~already_done), agent.pending_duration + jnp.int32(1), agent.pending_duration
        ),
    )

    was_updating = agent.timers["learn"].ticks_left > 0
    should_commit = agent.has_previous & (~agent._inference_blocked())
    loc, full_flag = agent.buffer_state[0], agent.buffer_state[1]
    next_loc = (loc + jnp.int32(1)) % jnp.int32(batch_period)
    next_full = full_flag | (next_loc == 0)
    rollout_full = should_commit & (next_loc == 0)

    encoded_next = agent._encode_next_observation(true_next_obs)
    val_est, log_prob = agent.previous_value_and_log_prob
    base_row = (
        agent.previous_agent_state.astype(default_float()).reshape(-1),
        agent.previous_action,
        agent.pending_reward,
        agent.pending_terminated | agent.pending_truncated,
        agent.pending_terminated,
        encoded_next.astype(default_float()).reshape(-1),
        val_est,
        log_prob,
    )
    transition_row = (*base_row, agent.pending_duration) if agent.use_semi_mdp else base_row

    lt_now = agent.timers["learn"]
    next_ticks = jnp.where(rollout_full, jnp.maximum(jnp.int32(0), lt_now.default_ticks), lt_now.ticks_left)
    started_now = should_commit & (~was_updating) & (next_ticks > 0)
    lt_final = lt_now.replace(
        ticks_left=jnp.where(started_now, jnp.int32(0), next_ticks),
        active=jnp.where(rollout_full, jnp.bool_(False), lt_now.active),
        discarded=jnp.where(rollout_full, jnp.bool_(False), lt_now.discarded),
    )
    agent = agent._set_timer("learn", lt_final).replace(
        buffer_state=(jnp.where(should_commit, next_loc, loc), jnp.where(should_commit, next_full, full_flag), None),
        pending_reward=jnp.where(should_commit, jnp.float32(0.0), agent.pending_reward),
        pending_terminated=jnp.where(should_commit, jnp.bool_(False), agent.pending_terminated),
        pending_truncated=jnp.where(should_commit, jnp.bool_(False), agent.pending_truncated),
        pending_duration=jnp.where(should_commit, jnp.int32(0), agent.pending_duration),
        has_previous=jnp.where(rollout_full, jnp.bool_(False), agent.has_previous),
        update_pending=jnp.where(started_now, jnp.bool_(True), agent.update_pending),
    )
    swapped = (was_active | (was_upd_pending & (~agent.update_pending))) & (lt_final.ticks_left == 0)
    agent_out_light = agent._set_timer("learn", lt_final.replace(value=None, pending=None))
    return agent_out_light, final_es, next_obs, ep_done, ep_return, rollout_full, swapped, loc, transition_row


def _build_ppo_fast_bin_runner(
    env: Any,
    ratio_arrays: dict[str, jax.Array],
    run_keys: jax.Array,
    batch_period: int,
    logging_frequency: int,
    num_ratios: int,
    num_seeds: int,
    num_metrics: int,
    vmap_deferred_update: Callable[..., Any],
) -> Callable[..., Any]:
    """Build a jitted per-bin runner for deferred PPO that keeps params, opt_state, and buffers outside vmap."""

    def _step_one_ppo_light(ag_light, active_p, env_state, obs, et, step_key):
        async_env = AsyncEnvironment(env, environment_tick_rate=1, agent_tick_rate=et)
        return _step_ppo_deferred_light(ag_light, active_p, env_state, obs, async_env, batch_period, step_key)

    vmap_step_ppo_light = jax.vmap(
        lambda ag_s, ap_s, es_s, ob_s, et, key_s: jax.vmap(_step_one_ppo_light, in_axes=(0, 0, 0, 0, None, 0))(
            ag_s, ap_s, es_s, ob_s, et, key_s
        ),
        in_axes=(0, 0, 0, 0, 0, 0),
    )
    r_idx_grid = jnp.arange(num_ratios, dtype=jnp.int32)[:, None]
    s_idx_grid = jnp.arange(num_seeds, dtype=jnp.int32)[None, :]

    def _swap_ready_ratios(act_p, pend_p, ratio_swapped):
        def _check_r(r_idx, cur_ap):
            return jax.lax.cond(
                ratio_swapped[r_idx],
                lambda t_ap: jax.tree.map(lambda a, p: a.at[r_idx].set(p[r_idx]), t_ap, pend_p),
                lambda x: x,
                cur_ap,
            )

        return jax.lax.fori_loop(0, num_ratios, _check_r, act_p)

    def _update_ready_ratios(upd_carry, ratio_needs_update, upd_keys):
        def _check_r(r_idx, inner):
            def _upd_r(target):
                ag_l, ap, pp, ao, co, bs, ms, uc = target
                ag_slice = jax.tree.map(lambda leaf: leaf[r_idx], ag_l)
                ap_slice = jax.tree.map(lambda leaf: leaf[r_idx], ap)
                pp_slice = jax.tree.map(lambda leaf: leaf[r_idx], pp)
                ao_slice = jax.tree.map(lambda leaf: leaf[r_idx], ao)
                co_slice = None if co is None else jax.tree.map(lambda leaf: leaf[r_idx], co)
                bs_slice = jax.tree.map(lambda leaf: leaf[r_idx], bs)
                full_slice = ag_slice._set_timer(
                    "learn", ag_slice.timers["learn"].replace(value=ap_slice, pending=pp_slice)
                ).replace(
                    actor_train_state=ag_slice.actor_train_state.replace(opt_state=ao_slice),
                    critic_train_state=(
                        None
                        if ag_slice.critic_train_state is None
                        else ag_slice.critic_train_state.replace(opt_state=co_slice)
                    ),
                    buffer_state=(ag_slice.buffer_state[0], ag_slice.buffer_state[1], bs_slice),
                )
                new_slice, upd_m, _ = vmap_deferred_update(full_slice, upd_keys[r_idx])
                ap = jax.tree.map(lambda full, upd: full.at[r_idx].set(upd), ap, new_slice.timers["learn"].value)
                pp = jax.tree.map(lambda full, upd: full.at[r_idx].set(upd), pp, new_slice.timers["learn"].pending)
                ao = jax.tree.map(lambda full, upd: full.at[r_idx].set(upd), ao, new_slice.actor_train_state.opt_state)
                co = (
                    None
                    if co is None
                    else jax.tree.map(
                        lambda full, upd: full.at[r_idx].set(upd), co, new_slice.critic_train_state.opt_state
                    )
                )
                ms = ms.at[r_idx].add(jnp.nan_to_num(upd_m))
                uc = uc.at[r_idx].add(jnp.float32(1.0))
                return ag_l, ap, pp, ao, co, bs, ms, uc

            return jax.lax.cond(ratio_needs_update[r_idx], _upd_r, lambda x: x, inner)

        return jax.lax.fori_loop(0, num_ratios, _check_r, upd_carry)

    @jax.jit
    def _run_bin(agents_in, env_states_in, obs_in, bin_start_step):
        active_p0 = agents_in.timers["learn"].value
        pending_p0 = agents_in.timers["learn"].pending
        actor_opt0 = agents_in.actor_train_state.opt_state
        critic_opt0 = None if agents_in.critic_train_state is None else agents_in.critic_train_state.opt_state
        bufs0 = agents_in.buffer_state[2]
        ags_light0 = agents_in._set_timer("learn", agents_in.timers["learn"].replace(value=None, pending=None)).replace(
            actor_train_state=agents_in.actor_train_state.replace(opt_state=None),
            critic_train_state=(
                None if agents_in.critic_train_state is None else agents_in.critic_train_state.replace(opt_state=None)
            ),
            buffer_state=(agents_in.buffer_state[0], agents_in.buffer_state[1], None),
        )

        def _scan_body(carry, local_step):
            ag_l, act_p, pend_p, a_opt, c_opt, bufs, ess, obs, ret_sum, ep_cnt, m_sums, u_cnts = carry
            global_step = bin_start_step + local_step
            step_keys = jax.vmap(jax.vmap(lambda k: jax.random.fold_in(k, global_step)))(run_keys)
            ag_l, ess, obs, ep_done, ep_ret, rollout_filled, swapped, loc, trow = vmap_step_ppo_light(
                ag_l, act_p, ess, obs, ratio_arrays["env_step_ticks"], step_keys
            )
            ret_sum = ret_sum + jnp.where(ep_done, ep_ret, jnp.float32(0.0))
            ep_cnt = ep_cnt + ep_done.astype(jnp.float32)
            bufs = tuple(b.at[r_idx_grid, s_idx_grid, loc].set(val) for b, val in zip(bufs, trow, strict=True))

            ratio_swapped = jnp.any(swapped, axis=1)
            act_p = jax.lax.cond(
                jnp.any(ratio_swapped),
                lambda ap: _swap_ready_ratios(ap, pend_p, ratio_swapped),
                lambda ap: ap,
                act_p,
            )

            ratio_needs_update = jnp.any(rollout_filled, axis=1)
            upd_keys = jax.vmap(jax.vmap(lambda k: jax.random.fold_in(k, global_step + jnp.int32(1_000_000_000))))(
                run_keys
            )
            ag_l, act_p, pend_p, a_opt, c_opt, bufs, m_sums, u_cnts = jax.lax.cond(
                jnp.any(ratio_needs_update),
                lambda c: _update_ready_ratios(c, ratio_needs_update, upd_keys),
                lambda c: c,
                (ag_l, act_p, pend_p, a_opt, c_opt, bufs, m_sums, u_cnts),
            )
            return (ag_l, act_p, pend_p, a_opt, c_opt, bufs, ess, obs, ret_sum, ep_cnt, m_sums, u_cnts), None

        init_carry = (
            ags_light0,
            active_p0,
            pending_p0,
            actor_opt0,
            critic_opt0,
            bufs0,
            env_states_in,
            obs_in,
            jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
            jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
            jnp.zeros((num_ratios, num_seeds, num_metrics), dtype=jnp.float32),
            jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
        )
        (ag_l, act_p, pend_p, a_opt, c_opt, bufs, ess_out, obs_out, ret_sum, ep_cnt, m_sums, u_cnts), _ = jax.lax.scan(
            _scan_body, init_carry, jnp.arange(logging_frequency, dtype=jnp.int32)
        )
        ags_out = ag_l._set_timer("learn", ag_l.timers["learn"].replace(value=act_p, pending=pend_p)).replace(
            actor_train_state=ag_l.actor_train_state.replace(opt_state=a_opt),
            critic_train_state=(
                None if ag_l.critic_train_state is None else ag_l.critic_train_state.replace(opt_state=c_opt)
            ),
            buffer_state=(ag_l.buffer_state[0], ag_l.buffer_state[1], bufs),
        )
        mean_return = jnp.where(ep_cnt > 0, ret_sum / jnp.maximum(ep_cnt, 1.0), jnp.nan)
        mean_metrics = m_sums / jnp.maximum(u_cnts[..., None], 1.0)
        return ags_out, ess_out, obs_out, mean_return, ep_cnt, mean_metrics

    return _run_bin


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
    update_keys: jax.Array,
    vmap_deferred_update: Callable[..., Any],
    num_ratios: int,
) -> tuple[Any, jax.Array, jax.Array]:
    """Run deferred updates only for speed ratios whose rollout buffer filled on this step."""

    def _apply_all(upd_carry: tuple[Any, jax.Array, jax.Array]) -> tuple[Any, jax.Array, jax.Array]:
        def _check_ratio(r_idx: int, inner: tuple[Any, jax.Array, jax.Array]) -> tuple[Any, jax.Array, jax.Array]:
            def _update_ratio(target: tuple[Any, jax.Array, jax.Array]) -> tuple[Any, jax.Array, jax.Array]:
                t_ags, t_ms, t_uc = target
                ag_slice = jax.tree.map(lambda leaf: leaf[r_idx], t_ags)
                new_slice, upd_m, _ = vmap_deferred_update(ag_slice, update_keys[r_idx])
                t_ags = jax.tree.map(lambda full, upd: full.at[r_idx].set(upd), t_ags, new_slice)
                t_ms = t_ms.at[r_idx].add(jnp.nan_to_num(upd_m))
                t_uc = t_uc.at[r_idx].add(jnp.float32(1.0))
                return t_ags, t_ms, t_uc

            return jax.lax.cond(ratio_needs_update[r_idx], _update_ratio, lambda t: t, inner)

        return jax.lax.fori_loop(0, num_ratios, _check_ratio, upd_carry)

    return jax.lax.cond(jnp.any(ratio_needs_update), _apply_all, lambda c: c, (agents, metric_sums, update_count))


def _init_fused_grid(
    env: Any,
    spec: AlgorithmSpec,
    variant: VariantName,
    agent_config: Any,
    reward_gamma: float,
    use_deferred: bool,
    ratio_arrays: dict[str, jax.Array],
    num_seeds: int,
) -> tuple[Any, Any, jax.Array, jax.Array]:
    """Initialize all (num_ratios, num_seeds) agent and environment states in one vmapped jit call."""
    designs = VARIANT_DESIGNS[variant]
    agent_class = spec.base_class

    def _init_one(seed_val, pt, st, at, ut, et):
        k_reset, k_agent, k_step = jax.random.split(jax.random.key(seed_val), 3)
        async_env = AsyncEnvironment(env, environment_tick_rate=1, agent_tick_rate=et)
        initial_obs, env_state = async_env.reset(k_reset)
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
        agent, _ = agent_class.init(
            agent_config,
            env.action_dim,
            env.observation_shape,
            k_agent,
            continuous=env.has_continuous_action_space,
            **init_kwargs,
        )
        return (
            jax.tree.map(jnp.asarray, agent),
            jax.tree.map(jnp.asarray, env_state),
            jnp.asarray(initial_obs, dtype=jnp.float32),
            k_step,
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
    """Run all ratios x num_seeds fused in one GPU vmap inside BRG Experiment with full checkpointing."""
    env = make_env(resolve_env_config(args), gamma=spec.discount_gamma(agent_config))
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
    run_keys_holder: list[jax.Array] = []

    def construct() -> dict[str, Any]:
        init_agents, init_env_states, init_observations, init_run_keys = _init_fused_grid(
            env, spec, variant, agent_config, reward_gamma, use_deferred, ratio_arrays, num_seeds
        )
        run_keys_holder.append(init_run_keys)
        return dict(agents=init_agents, env_states=init_env_states, observations=init_observations)

    agents, env_states, observations = experiment.init_state(construct)
    run_keys = run_keys_holder[0]
    _register_brg_checkpoints(experiment)

    use_ppo_fast_scan = use_deferred and (spec.base_class is PPOBase)
    vmap_deferred_update = jax.vmap(lambda ag, key: ag.run_deferred_update(key))

    if use_ppo_fast_scan:
        _run_bin = _build_ppo_fast_bin_runner(
            env,
            ratio_arrays,
            run_keys,
            batch_period,
            logging_frequency,
            num_ratios,
            num_seeds,
            num_metrics,
            vmap_deferred_update,
        )
    else:
        def _step_one_run(agent, env_state, obs, et, step_key):
            async_env = AsyncEnvironment(env, environment_tick_rate=1, agent_tick_rate=et)
            return _step_one_env_period_unified(agent, env_state, obs, async_env, batch_period, step_key)

        vmap_step_all = jax.vmap(
            lambda ag_s, es_s, ob_s, et, key_s: jax.vmap(_step_one_run, in_axes=(0, 0, 0, None, 0))(
                ag_s, es_s, ob_s, et, key_s
            ),
            in_axes=(0, 0, 0, 0, 0),
        )

        @jax.jit
        def _run_bin(agents_in, env_states_in, obs_in, bin_start_step):
            def _scan_body(carry, local_step):
                ags, ess, obs, ret_sum, ep_cnt, m_sums, u_cnts = carry
                global_step = bin_start_step + local_step
                step_keys = jax.vmap(jax.vmap(lambda k: jax.random.fold_in(k, global_step)))(run_keys)
                ags, ess, obs, ep_done, ep_ret, learn_m, rollout_filled = vmap_step_all(
                    ags, ess, obs, ratio_arrays["env_step_ticks"], step_keys
                )
                ret_sum = ret_sum + jnp.where(ep_done, ep_ret, jnp.float32(0.0))
                ep_cnt = ep_cnt + ep_done.astype(jnp.float32)

                if use_deferred:
                    ratio_needs_update = jnp.any(rollout_filled, axis=1)
                    upd_keys = jax.vmap(jax.vmap(lambda k: jax.random.fold_in(k, global_step + jnp.int32(1_000_000_000))))(
                        run_keys
                    )
                    ags, m_sums, u_cnts = _apply_ready_ratio_updates(
                        ags, m_sums, u_cnts, ratio_needs_update, upd_keys, vmap_deferred_update, num_ratios
                    )
                else:
                    has_upd = ~jnp.isnan(learn_m[..., 0])
                    m_sums = m_sums + jnp.nan_to_num(learn_m)
                    u_cnts = u_cnts + has_upd.astype(jnp.float32)

                return (ags, ess, obs, ret_sum, ep_cnt, m_sums, u_cnts), None

            init_carry = (
                agents_in,
                env_states_in,
                obs_in,
                jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
                jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
                jnp.zeros((num_ratios, num_seeds, num_metrics), dtype=jnp.float32),
                jnp.zeros((num_ratios, num_seeds), dtype=jnp.float32),
            )
            (ags_out, ess_out, obs_out, ret_sum, ep_cnt, m_sums, u_cnts), _ = jax.lax.scan(
                _scan_body, init_carry, jnp.arange(logging_frequency, dtype=jnp.int32)
            )
            mean_return = jnp.where(ep_cnt > 0, ret_sum / jnp.maximum(ep_cnt, 1.0), jnp.nan)
            mean_metrics = m_sums / jnp.maximum(u_cnts[..., None], 1.0)
            return ags_out, ess_out, obs_out, mean_return, ep_cnt, mean_metrics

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
            bin_idx = bin_step - 1
            agents, env_states, observations, mean_return, ep_cnt, mean_metrics = _run_bin(
                agents, env_states, observations, jnp.int32(bin_idx * logging_frequency)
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


def run_algorithm_sweep(args: SweepArgs) -> dict[VariantName, Path]:
    """Run the requested variants for args.algorithm on Gymnax or Brax MuJoCo."""
    spec = ALGORITHM_SPECS[args.algorithm]
    agent_config = spec.build_config(args)
    ratio_schedule, learning_sync_ratio = build_speed_ratio_schedule(spec.base_ticks)
    logging_frequency = max(1, args.total_env_steps // args.num_eval_bins)
    expected_bins = args.total_env_steps // logging_frequency
    if args.env_domain != "gymnax" or args.env_name != "CartPole-v1":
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
