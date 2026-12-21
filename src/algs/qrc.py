"""Synchronous, asynchronous, Semi-MDP, update-observing, and multi-scenario streaming QRC(lambda)."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import flax.linen as nn
import gymnax
import jax
import jax.numpy as jnp
import optax
import tyro
from async_rl import AsyncEnvironment
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import struct
from interfaces import AgentAsyncInterface
from sim.sim import EnvObservation, TimedMethod, timed_method

from algs.agent_designs import (
    MultiThreadedPerceiveAndUpdate,
    ObserveUpdate,
    SemiMDP,
    SingleThreaded,
    SingleThreadedNonBlocking,
    SingleThreadedNonBlockingDrop,
    SingleThreadedRescheduled,
    SingleThreadedStaleObs,
)
from algs.stream_spr import RunningStats, sparse_init

QRC_METRIC_NAMES = ("td_error", "h_prediction")


@dataclass(frozen=True)
class QRCConfig:
    """Hyperparameters for streaming QRC(lambda) on vector environments."""

    hidden_dim: int = 64
    sparsity: float = 0.9
    q_lr: float = 1e-4
    h_lr_scale: float = 0.1
    max_grad_norm: float = 100.0
    gamma: float = 0.99
    lamda: float = 0.8
    reg_coeff: float = 1.0
    gradient_correction: bool = True
    start_e: float = 1.0
    end_e: float = 0.01
    exploration_steps: int = 100_000
    normalize_obs: bool = True
    scale_reward: bool = True
    lr_decay_steps: int = 0


class QRCNetwork(nn.Module):
    """Two-layer sparse-init parameter-free LayerNorm LeakyReLU MLP matching stream-rep-rl."""

    num_actions: int
    hidden_dim: int = 64
    sparsity: float = 0.9

    @nn.compact
    def __call__(self, observation: jax.Array) -> jax.Array:
        """Map one flat observation vector to per-action scalar predictions."""
        init = sparse_init(self.sparsity)
        x = observation.reshape((-1,))
        x = nn.Dense(self.hidden_dim, kernel_init=init, bias_init=nn.initializers.zeros)(x)
        x = nn.LayerNorm(use_bias=False, use_scale=False, epsilon=1e-5, use_fast_variance=False)(x)
        x = nn.leaky_relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=init, bias_init=nn.initializers.zeros)(x)
        x = nn.LayerNorm(use_bias=False, use_scale=False, epsilon=1e-5, use_fast_variance=False)(x)
        x = nn.leaky_relu(x)
        return nn.Dense(self.num_actions, kernel_init=init, bias_init=nn.initializers.zeros)(x)


def qrc_learn_step(
    apply_fn: Any,
    q_params: Any,
    h_params: Any,
    h_trace: jax.Array,
    grad_h_trace: Any,
    grad_q_trace: Any,
    observation: jax.Array,
    action: jax.Array,
    reward: jax.Array,
    next_observation: jax.Array,
    terminated: jax.Array,
    done: jax.Array,
    nongreedy: jax.Array,
    config: QRCConfig,
    duration: jax.Array | int = 1,
    lr_scale: jax.Array | float = 1.0,
) -> tuple[Any, Any, jax.Array, Any, Any, jax.Array]:
    """Perform one online Watkins QRC(lambda) experiential update without replay or target nets."""
    step_gamma = jnp.float32(config.gamma) ** jnp.asarray(duration, dtype=jnp.float32)
    lamda = jnp.float32(config.lamda)
    q_lr = jnp.float32(config.q_lr) * jnp.float32(lr_scale)
    h_lr = q_lr * jnp.float32(config.h_lr_scale)
    reg = jnp.float32(config.reg_coeff)
    done_mask = (~jnp.bool_(terminated)).astype(jnp.float32)

    q_grads = jax.grad(lambda params: apply_fn(params, observation)[action])(q_params)

    def _td(params: Any) -> jax.Array:
        q_taken = apply_fn(params, observation)[action]
        next_q = jnp.max(apply_fn(params, next_observation))
        return jnp.float32(reward) + step_gamma * next_q * done_mask - q_taken

    td_error, td_grad = jax.value_and_grad(_td)(q_params)
    h_t, h_grads = jax.value_and_grad(lambda params: apply_fn(params, observation)[action])(h_params)

    gamma_lamda = step_gamma * lamda
    h_tr_t = gamma_lamda * h_trace + h_t
    gh_tr_t = jax.tree.map(lambda trace, grad: gamma_lamda * trace + grad, grad_h_trace, h_grads)
    gq_tr_t = jax.tree.map(lambda trace, grad: gamma_lamda * trace + grad, grad_q_trace, q_grads)

    q_update = jax.tree.map(lambda grad: -h_tr_t * grad, td_grad)
    if config.gradient_correction:
        q_update = jax.tree.map(
            lambda update, trace, grad: update + td_error * trace - h_t * grad,
            q_update,
            gq_tr_t,
            q_grads,
        )
    q_norm = optax.global_norm(q_update)
    q_scale = jnp.minimum(jnp.float32(1.0), jnp.float32(config.max_grad_norm) / jnp.maximum(q_norm, jnp.float32(1e-8)))
    new_q = jax.tree.map(lambda param, update: param + q_lr * q_scale * update, q_params, q_update)
    h_update = jax.tree.map(
        lambda param, trace, grad: td_error * trace - h_t * grad - reg * param,
        h_params,
        gh_tr_t,
        h_grads,
    )
    h_norm = optax.global_norm(h_update)
    h_scale = jnp.minimum(jnp.float32(1.0), jnp.float32(config.max_grad_norm) / jnp.maximum(h_norm, jnp.float32(1e-8)))
    new_h = jax.tree.map(lambda param, update: param + h_lr * h_scale * update, h_params, h_update)

    keep = ((~jnp.bool_(done)) & (~jnp.bool_(nongreedy))).astype(jnp.float32)
    next_h_trace = h_tr_t * keep
    next_gh_trace = jax.tree.map(lambda trace: trace * keep, gh_tr_t)
    next_gq_trace = jax.tree.map(lambda trace: trace * keep, gq_tr_t)
    metrics = jnp.asarray([td_error, h_t], dtype=jnp.float32)
    return new_q, new_h, next_h_trace, next_gh_trace, next_gq_trace, metrics


@struct.dataclass
class QRCBase(AgentAsyncInterface):
    """Streaming QRC(lambda) hooks on AgentAsyncInterface using the learn timer on every transition."""

    metric_names: ClassVar[tuple[str, ...]] = QRC_METRIC_NAMES
    _update_timer_name: ClassVar[str] = "learn"

    q_params: Any = struct.field(kw_only=True)
    h_params: Any = struct.field(kw_only=True)
    h_trace: jax.Array = struct.field(kw_only=True)
    grad_h_trace: Any = struct.field(kw_only=True)
    grad_q_trace: Any = struct.field(kw_only=True)
    decision_count: jax.Array = struct.field(kw_only=True)
    obs_stats: RunningStats = struct.field(kw_only=True)
    reward_stats: RunningStats = struct.field(kw_only=True)
    reward_trace: jax.Array = struct.field(kw_only=True)

    apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    qrc_config: QRCConfig = struct.field(pytree_node=False, kw_only=True)
    num_actions: int = struct.field(pytree_node=False, kw_only=True)
    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=False)

    @classmethod
    def _encoded_observation_shape(cls, config: QRCConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        return (math.prod(obs_shape),)

    def _normalize_raw_obs(self, environment_observation: jax.Array, stats: RunningStats) -> jax.Array:
        raw = jnp.asarray(environment_observation, dtype=jnp.float32).reshape((-1,))
        return stats.normalize(raw) if self.qrc_config.normalize_obs else raw

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        return self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)

    @classmethod
    def init(
        cls,
        config: QRCConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[QRCBase, jax.Array]:
        """Initialize QRC(lambda) networks, zero eligibility traces, and perceive/act/learn timers."""
        raw_obs_dim = math.prod(obs_shape)
        obs_dim = math.prod(cls._encoded_observation_shape(config, obs_shape))
        network = QRCNetwork(num_actions=action_dim, hidden_dim=config.hidden_dim, sparsity=config.sparsity)
        rng, q_key, h_key = jax.random.split(rng, 3)
        dummy_obs = jnp.zeros((obs_dim,), dtype=jnp.float32)
        q_params = network.init(q_key, dummy_obs)
        h_params = network.init(h_key, dummy_obs)
        h_trace = jnp.float32(0.0)
        grad_h_trace = jax.tree.map(jnp.zeros_like, h_params)
        grad_q_trace = jax.tree.map(jnp.zeros_like, q_params)

        zero_action = jnp.int32(0)
        zero_decision = (zero_action, jnp.bool_(False))
        initial_learn_payload = (q_params, h_params, h_trace, grad_h_trace, grad_q_trace)

        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.init(dummy_obs, raw_workload.get("perceive", 0)),
            "act": TimedMethod.init(zero_decision, raw_workload.get("act", 0)),
            "learn": TimedMethod.init(initial_learn_payload, raw_workload.get("learn", 0)),
        }

        agent = cls(
            q_params=q_params,
            h_params=h_params,
            h_trace=h_trace,
            grad_h_trace=grad_h_trace,
            grad_q_trace=grad_q_trace,
            decision_count=jnp.int32(0),
            obs_stats=RunningStats.init((raw_obs_dim,)),
            reward_stats=RunningStats.init(()),
            reward_trace=jnp.float32(0.0),
            apply_fn=network.apply,
            qrc_config=config,
            num_actions=action_dim,
            timers=timers,
            previous_agent_state=dummy_obs,
            previous_decision=zero_decision,
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
            **kwargs,
        )
        return agent, rng

    def _action_from_decision(self, decision: Any) -> jax.Array:
        return decision[0]

    def _empty_learn_metrics(self) -> jax.Array:
        return jnp.full((len(QRC_METRIC_NAMES),), jnp.nan)

    def _empty_plan_metrics(self) -> jax.Array:
        return jnp.full((len(QRC_METRIC_NAMES),), jnp.nan)

    def _current_epsilon(self) -> jax.Array:
        cfg = self.qrc_config
        frac = jnp.minimum(
            1.0, self.decision_count.astype(jnp.float32) / jnp.float32(max(1, cfg.exploration_steps))
        )
        return jnp.float32(cfg.start_e) + frac * jnp.float32(cfg.end_e - cfg.start_e)

    @timed_method
    def perceive(self, observation: EnvObservation) -> tuple[QRCBase, jax.Array]:
        """Normalize raw observation with current obs_stats and append any schedule features."""
        return self, self._encode_observation(observation.observation)

    @timed_method
    def act(self, agent_state: jax.Array, rng: jax.Array) -> tuple[QRCBase, tuple[jax.Array, jax.Array], jax.Array]:
        """Select an epsilon-greedy action and return ((action, nongreedy), rng)."""
        rng, rand_key, explore_key = jax.random.split(rng, 3)
        q_values = self.apply_fn(self.q_params, agent_state)
        greedy = jnp.argmax(q_values).astype(jnp.int32)
        random_action = jax.random.randint(rand_key, (), 0, self.num_actions, dtype=jnp.int32)
        explore = jax.random.uniform(explore_key, ()) < self._current_epsilon()
        action = jnp.where(explore, random_action, greedy)
        nongreedy = action != greedy
        return self.replace(decision_count=self.decision_count + jnp.int32(1)), (action, nongreedy), rng

    def _install_background_plan(self) -> QRCBase:
        new_q, new_h, new_h_tr, new_gh_tr, new_gq_tr = self.learn.value
        return self.replace(
            q_params=new_q,
            h_params=new_h,
            h_trace=new_h_tr,
            grad_h_trace=new_gh_tr,
            grad_q_trace=new_gq_tr,
        )

    def _commit_transition(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[QRCBase, jax.Array, jax.Array, jax.Array]:
        """Execute one streaming QRC(lambda) update and start the learn timer on every transition."""
        raw_next = jnp.asarray(observation.observation, dtype=jnp.float32).reshape((-1,))
        next_obs_stats = self.obs_stats.update(raw_next) if self.qrc_config.normalize_obs else self.obs_stats
        next_obs = self._encode_observation(observation.observation, stats=next_obs_stats)
        action, nongreedy = self.previous_decision
        done = self.pending_terminated | self.pending_truncated
        step_duration = jnp.maximum(self.pending_duration, jnp.int32(1)) if self.use_semi_mdp else jnp.int32(1)
        next_rew_stats = self.reward_stats
        next_rew_trace = self.reward_trace
        scaled_reward = jnp.float32(self.pending_reward)
        if self.qrc_config.scale_reward:
            next_rew_trace = (
                next_rew_trace * jnp.float32(self.qrc_config.gamma) * (~done).astype(jnp.float32) + scaled_reward
            )
            next_rew_stats = next_rew_stats.update(next_rew_trace)
            scaled_reward = next_rew_stats.scale(scaled_reward)
        lr_scale = (
            jnp.maximum(
                jnp.float32(0.05),
                jnp.float32(1.0)
                - self.decision_count.astype(jnp.float32) / jnp.float32(max(1, self.qrc_config.lr_decay_steps)),
            )
            if self.qrc_config.lr_decay_steps > 0
            else jnp.float32(1.0)
        )
        new_q, new_h, new_h_tr, new_gh_tr, new_gq_tr, metrics = qrc_learn_step(
            self.apply_fn,
            self.q_params,
            self.h_params,
            self.h_trace,
            self.grad_h_trace,
            self.grad_q_trace,
            self.previous_agent_state,
            action,
            scaled_reward,
            next_obs,
            self.pending_terminated,
            done,
            nongreedy,
            self.qrc_config,
            duration=step_duration,
            lr_scale=lr_scale,
        )
        payload = (new_q, new_h, new_h_tr, new_gh_tr, new_gq_tr)

        def _start_new_learn(target: QRCBase) -> QRCBase:
            started = target.replace(
                obs_stats=next_obs_stats, reward_stats=next_rew_stats, reward_trace=next_rew_trace
            ).learn.start(payload)
            delay_weights = started.learn.ticks_left > 0
            installed = jax.lax.cond(
                delay_weights,
                lambda item: item,
                lambda item: item.replace(
                    q_params=new_q,
                    h_params=new_h,
                    h_trace=new_h_tr,
                    grad_h_trace=new_gh_tr,
                    grad_q_trace=new_gq_tr,
                ),
                started,
            )
            return installed.replace(has_previous=jnp.bool_(False))

        agent = jax.lax.cond(
            self.learn.ticks_left > 0,
            lambda unchanged: unchanged,
            _start_new_learn,
            self,
        )
        return agent, metrics, self._empty_plan_metrics(), rng

    def estimate_ticks(
        self,
        sample_observation: EnvObservation,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> QRCBase:
        """Price perceive, act, and streaming learn via XLA and store them as timer defaults."""
        _, sample_obs = self.perceive(sample_observation)
        apply_fn = self.apply_fn
        cfg = self.qrc_config

        def _learn_call(q_p: Any, h_p: Any, h_tr: jax.Array, gh_tr: Any, gq_tr: Any) -> Any:
            return qrc_learn_step(
                apply_fn,
                q_p,
                h_p,
                h_tr,
                gh_tr,
                gq_tr,
                sample_obs,
                jnp.int32(0),
                jnp.float32(0.0),
                sample_obs,
                jnp.bool_(False),
                jnp.bool_(False),
                jnp.bool_(False),
                cfg,
            )

        named_calls = {
            "perceive": (type(self).perceive, (self, sample_observation)),
            "act": (type(self).act, (self, sample_obs, rng)),
            "learn": (_learn_call, (self.q_params, self.h_params, self.h_trace, self.grad_h_trace, self.grad_q_trace)),
        }
        relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
        updated_timers = {
            name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
            for name, timer in self.timers.items()
        }
        return self.replace(timers=updated_timers, stage_ticks={})


@struct.dataclass
class AsyncQRC(SingleThreaded, QRCBase):
    """Single-threaded blocking streaming QRC(lambda)."""


@struct.dataclass
class SingleThreadedStaleObsQRC(SingleThreadedStaleObs, QRCBase):
    """Single-threaded blocking streaming QRC(lambda) using stale observations when idle."""


@struct.dataclass
class SingleThreadedNonBlockingDropQRC(SingleThreadedNonBlockingDrop, QRCBase):
    """Single-threaded non-blocking streaming QRC(lambda) that cancels partial learn on new obs."""


@struct.dataclass
class SingleThreadedNonBlockingQRC(SingleThreadedNonBlocking, QRCBase):
    """Single-threaded non-blocking streaming QRC(lambda) that pauses and resumes learn."""


@struct.dataclass
class SingleThreadedRescheduledQRC(SingleThreadedRescheduled, QRCBase):
    """Single-threaded non-blocking streaming QRC(lambda) that cancels and reschedules learn."""

    @classmethod
    def init(
        cls,
        config: QRCConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SingleThreadedRescheduledQRC, jax.Array]:
        """Initialize SingleThreadedRescheduledQRC with initial parameters in deferred_update."""
        base_agent, rng = super().init(config, action_dim, obs_shape, rng, **kwargs)
        initial_payload = (
            base_agent.q_params,
            base_agent.h_params,
            base_agent.h_trace,
            base_agent.grad_h_trace,
            base_agent.grad_q_trace,
        )
        return base_agent.replace(
            discard_count=jnp.int32(0),
            reschedule_pending=jnp.bool_(False),
            deferred_update=initial_payload,
        ), rng


@struct.dataclass
class MultiThreadedQRC(MultiThreadedPerceiveAndUpdate, QRCBase):
    """Multi-threaded streaming QRC(lambda) overlapping perceive/act with streaming learn."""


@struct.dataclass
class SemiMDPQRC(SemiMDP, AsyncQRC):
    """Asynchronous Semi-MDP QRC(lambda) discounting TD targets and traces by gamma**duration."""


@struct.dataclass
class UpdateObservingQRC(ObserveUpdate, SemiMDPQRC):
    """Semi-MDP QRC(lambda) whose perceive appends streaming update-schedule features."""


@dataclass(frozen=True)
class TrainArgs:
    """Command-line settings for training QRC(lambda) on CartPole-v1 on GPU."""

    total_ticks: int = 200_000
    seed: int = 0
    num_seeds: int = 8
    hidden_dim: int = 64
    q_lr: float = 3e-4
    h_lr_scale: float = 0.1
    lamda: float = 0.8


def train_qrc_cartpole(args: TrainArgs) -> dict[str, float]:
    """Train synchronous AsyncQRC across args.num_seeds on CartPole-v1 on GPU via vmap."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=1)
    action_dim = raw_env.action_space(env_params).n
    obs_shape = raw_env.observation_space(env_params).shape
    config = QRCConfig(
        hidden_dim=args.hidden_dim,
        q_lr=args.q_lr,
        h_lr_scale=args.h_lr_scale,
        lamda=args.lamda,
        exploration_steps=max(1, args.total_ticks // 4),
    )

    def _run_seed(seed_idx: jax.Array) -> tuple[jax.Array, jax.Array]:
        reset_key, agent_key, step_key = jax.random.split(jax.random.key(args.seed + seed_idx), 3)
        init_obs, env_state = async_env.reset(reset_key, env_params)
        agent, rng = AsyncQRC.init(config, action_dim, obs_shape, agent_key)
        env_obs = EnvObservation(
            jnp.asarray(init_obs, dtype=jnp.float32),
            jnp.float32(0.0),
            jnp.bool_(False),
            jnp.bool_(False),
            jnp.bool_(True),
        )

        def _body(carry, tick_idx):
            cur_agent, cur_env_state, cur_obs, ep_ret, ep_steps, cur_rng = carry
            cur_agent, action, dt, _, _, cur_rng = cur_agent.schedule(cur_obs, cur_rng)
            next_obs, cur_env_state, reward, done, info = async_env.step(
                jax.random.fold_in(step_key, tick_idx), cur_env_state, action, env_params, dt=dt
            )
            obs_ready = jnp.bool_(info["obs_ready"])
            done = jnp.bool_(done) & obs_ready
            reward = jnp.where(obs_ready, jnp.float32(reward), jnp.float32(0.0))
            ep_steps = ep_steps + obs_ready.astype(jnp.int32)
            truncated = done & (ep_steps >= jnp.int32(env_params.max_steps_in_episode))
            terminated = done & (~truncated)
            ep_ret = ep_ret + reward
            finished_return = jnp.where(done, ep_ret, jnp.nan)
            ep_ret = jnp.where(done, jnp.float32(0.0), ep_ret)
            ep_steps = jnp.where(done, jnp.int32(0), ep_steps)
            next_env_obs = EnvObservation(
                jnp.asarray(next_obs, dtype=jnp.float32), reward, terminated, truncated, obs_ready
            )
            return (cur_agent, cur_env_state, next_env_obs, ep_ret, ep_steps, cur_rng), finished_return

        _, returns_trace = jax.lax.scan(
            _body,
            (agent, env_state, env_obs, jnp.float32(0.0), jnp.int32(0), rng),
            jnp.arange(args.total_ticks),
        )
        quarter = args.total_ticks // 4
        return jnp.nanmean(returns_trace[:quarter]), jnp.nanmean(returns_trace[-quarter:])

    early_means, final_means = jax.jit(jax.vmap(_run_seed))(jnp.arange(args.num_seeds, dtype=jnp.int32))
    result = {
        "early_return": float(jnp.nanmean(early_means)),
        "final_return": float(jnp.nanmean(final_means)),
        "max_seed_final_return": float(jnp.nanmax(final_means)),
    }
    print(f"QRC CartPole-v1 ({args.num_seeds} seeds, {args.total_ticks} ticks): {result}")
    return result


def main(args: TrainArgs | None = None) -> None:
    """Train QRC(lambda) on CartPole-v1 on GPU."""
    parsed = tyro.cli(TrainArgs) if args is None else args
    train_qrc_cartpole(parsed)


if __name__ == "__main__":
    if os.environ.get("PROFILE"):
        from src.profiling.profiler_tool import profile_run

        profile_run(main, [sys.modules[__name__]])
    else:
        main()


__all__ = [
    "QRC_METRIC_NAMES",
    "AsyncQRC",
    "MultiThreadedQRC",
    "QRCBase",
    "QRCConfig",
    "QRCNetwork",
    "SemiMDPQRC",
    "SingleThreadedNonBlockingDropQRC",
    "SingleThreadedNonBlockingQRC",
    "SingleThreadedRescheduledQRC",
    "SingleThreadedStaleObsQRC",
    "TrainArgs",
    "UpdateObservingQRC",
    "main",
    "qrc_learn_step",
    "train_qrc_cartpole",
]
