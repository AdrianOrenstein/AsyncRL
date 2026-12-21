"""Asynchronous QRC-SPR and StreamQ-SPR composed with SimAgent and SingleThreadedAgent."""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
from algs.stream_spr.sync_stream_spr import (
    SPR_METRIC_NAMES,
    OnlineEncoder,
    PredictorHead,
    ProjectionHead,
    QNetworkSPR,
    SPRState,
    SPRTrajectoryBuffer,
    StreamSPRConfig,
    TransitionHead,
    qrc_spr_learn_step,
    streamq_spr_learn_step,
)
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import struct
from sim.scenarios import SingleThreadedAgent
from sim.sim import EnvObservation, RunningStats, SimAgent, TimedMethod, timed_method


@struct.dataclass
class StreamSPRBase(SimAgent):
    """Shared SimAgent scaffold for streaming SPR methods (QRC-SPR and StreamQ-SPR)."""

    metric_names: ClassVar[tuple[str, ...]] = SPR_METRIC_NAMES
    _update_timer_name: ClassVar[str] = "learn"

    q_params: Any = struct.field(kw_only=True)
    spr_state: SPRState = struct.field(kw_only=True)
    decision_count: jax.Array = struct.field(kw_only=True)
    obs_stats: RunningStats = struct.field(kw_only=True)
    reward_stats: RunningStats = struct.field(kw_only=True)
    reward_trace: jax.Array = struct.field(kw_only=True)

    q_apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    enc_apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    proj_apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    pred_apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    trans_apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    spr_config: StreamSPRConfig = struct.field(pytree_node=False, kw_only=True)
    num_actions: int = struct.field(pytree_node=False, kw_only=True)
    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=False)

    @classmethod
    def _encoded_observation_shape(cls, config: StreamSPRConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        return (math.prod(obs_shape),)

    def _normalize_raw_obs(self, environment_observation: jax.Array, stats: RunningStats) -> jax.Array:
        raw = jnp.asarray(environment_observation, dtype=jnp.float32).reshape((-1,))
        return stats.normalize(raw) if self.spr_config.normalize_obs else raw

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        return self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)

    @classmethod
    def _init_spr_components(
        cls, config: StreamSPRConfig, action_dim: int, obs_dim: int, rng: jax.Array
    ) -> tuple[Any, SPRState, dict[str, Any], jax.Array]:
        q_net = QNetworkSPR(action_dim, config.latent_dim, config.projection_dim, config.sparsity)
        enc_net = OnlineEncoder(config.latent_dim, config.sparsity)
        proj_net = ProjectionHead(config.projection_dim, config.sparsity)
        pred_net = PredictorHead(config.projection_dim, config.sparsity)
        trans_net = TransitionHead(action_dim, config.latent_dim, config.sparsity)

        rng, k_q, k_pr, k_tr = jax.random.split(rng, 4)
        dummy_obs = jnp.zeros((obs_dim,), dtype=jnp.float32)
        dummy_lat = jnp.zeros((config.latent_dim,), dtype=jnp.float32)
        dummy_proj = jnp.zeros((config.projection_dim,), dtype=jnp.float32)

        q_params = q_net.init(k_q, dummy_obs)
        pred_params = pred_net.init(k_pr, dummy_proj)
        trans_params = trans_net.init(k_tr, dummy_lat, jnp.int32(0))

        spr_state = SPRState(
            target_encoder_params={"params": q_params["params"]["online_encoder"]},
            target_proj_params={"params": q_params["params"]["q_projection"]},
            predictor_params=pred_params,
            transition_params=trans_params,
            momentum_online=jax.tree.map(jnp.zeros_like, q_params),
            momentum_pred=jax.tree.map(jnp.zeros_like, pred_params),
            momentum_trans=jax.tree.map(jnp.zeros_like, trans_params),
            traj_buffer=SPRTrajectoryBuffer.create(config.spr_prediction_depth, obs_dim),
        )
        fns = {
            "q_apply_fn": q_net.apply,
            "enc_apply_fn": enc_net.apply,
            "proj_apply_fn": proj_net.apply,
            "pred_apply_fn": pred_net.apply,
            "trans_apply_fn": trans_net.apply,
        }
        return q_params, spr_state, fns, rng

    def _action_from_decision(self, decision: Any) -> jax.Array:
        return decision[0]

    def _empty_learn_metrics(self) -> jax.Array:
        return jnp.full((len(SPR_METRIC_NAMES),), jnp.nan)

    def _empty_plan_metrics(self) -> jax.Array:
        return jnp.full((len(SPR_METRIC_NAMES),), jnp.nan)

    def _current_epsilon(self) -> jax.Array:
        cfg = self.spr_config
        frac = jnp.minimum(1.0, self.decision_count.astype(jnp.float32) / jnp.float32(max(1, cfg.exploration_steps)))
        return jnp.float32(cfg.start_e) + frac * jnp.float32(cfg.end_e - cfg.start_e)

    @timed_method
    def perceive(self, observation: EnvObservation) -> tuple[StreamSPRBase, jax.Array]:
        """Normalize raw observation with current obs_stats and append any schedule features."""
        return self, self._encode_observation(observation.observation)

    def _scale_reward(self, raw_reward: jax.Array, done: jax.Array) -> tuple[jax.Array, RunningStats, jax.Array]:
        rew = jnp.float32(raw_reward)
        if not self.spr_config.scale_reward:
            return rew, self.reward_stats, self.reward_trace
        next_trace = self.reward_trace * jnp.float32(self.spr_config.gamma) * (~done).astype(jnp.float32) + rew
        next_stats = self.reward_stats.update(next_trace)
        return next_stats.scale(rew), next_stats, next_trace

    def _lr_scale(self) -> jax.Array:
        if self.spr_config.lr_decay_steps <= 0:
            return jnp.float32(1.0)
        frac = self.decision_count.astype(jnp.float32) / jnp.float32(max(1, self.spr_config.lr_decay_steps))
        return jnp.maximum(jnp.float32(0.05), jnp.float32(1.0) - frac)

    @timed_method
    def act(self, agent_state: jax.Array, rng: jax.Array) -> tuple[StreamSPRBase, tuple[jax.Array, jax.Array], jax.Array]:
        """Select an epsilon-greedy action and return ((action, nongreedy), rng)."""
        rng, rand_key, explore_key = jax.random.split(rng, 3)
        q_values = self.q_apply_fn(self.q_params, agent_state)
        greedy = jnp.argmax(q_values).astype(jnp.int32)
        random_action = jax.random.randint(rand_key, (), 0, self.num_actions, dtype=jnp.int32)
        explore = jax.random.uniform(explore_key, ()) < self._current_epsilon()
        action = jnp.where(explore, random_action, greedy)
        nongreedy = action != greedy
        return self.replace(decision_count=self.decision_count + jnp.int32(1)), (action, nongreedy), rng

    def estimate_ticks(
        self,
        sample_observation: EnvObservation,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> StreamSPRBase:
        """Price perceive, act, and streaming SPR learn via XLA and store them as timer defaults."""
        _, sample_obs = self.perceive(sample_observation)
        ready_agent = self.replace(
            previous_agent_state=sample_obs,
            has_previous=jnp.bool_(True),
            spr_state=self.spr_state.replace(
                traj_buffer=self.spr_state.traj_buffer.replace(count=jnp.int32(self.spr_config.spr_prediction_depth))
            ),
        )
        named_calls = {
            "perceive": (type(self).perceive, (self, sample_observation)),
            "act": (type(self).act, (self, sample_obs, rng)),
            "learn": (type(self)._commit_transition, (ready_agent, sample_observation, rng)),
        }
        relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
        updated_timers = {
            name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
            for name, timer in self.timers.items()
        }
        return self.replace(timers=updated_timers, stage_ticks={})


@struct.dataclass
class QRCSPRBase(StreamSPRBase):
    """Streaming QRC(lambda) with Self-Predictive Representations (QRC-SPR)."""

    h_params: Any = struct.field(kw_only=True)
    h_trace: jax.Array = struct.field(kw_only=True)
    grad_h_trace: Any = struct.field(kw_only=True)
    grad_q_trace: Any = struct.field(kw_only=True)

    @classmethod
    def create(
        cls,
        config: StreamSPRConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[QRCSPRBase, jax.Array]:
        """Initialize QRC-SPR online/auxiliary/SPR networks, zero traces, and timers."""
        raw_obs_dim = math.prod(obs_shape)
        obs_dim = math.prod(cls._encoded_observation_shape(config, obs_shape))
        q_params, spr_state, fns, rng = cls._init_spr_components(config, action_dim, obs_dim, rng)
        rng, k_h = jax.random.split(rng)
        h_net = QNetworkSPR(action_dim, config.latent_dim, config.projection_dim, config.sparsity)
        dummy_obs = jnp.zeros((obs_dim,), dtype=jnp.float32)
        h_params = h_net.init(k_h, dummy_obs)
        h_trace = jnp.float32(0.0)
        grad_h_trace = jax.tree.map(jnp.zeros_like, h_params)
        grad_q_trace = jax.tree.map(jnp.zeros_like, q_params)

        zero_decision = (jnp.int32(0), jnp.bool_(False))
        initial_payload = (q_params, h_params, h_trace, grad_h_trace, grad_q_trace, spr_state)
        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.create(dummy_obs, raw_workload.get("perceive", 0)),
            "act": TimedMethod.create(zero_decision, raw_workload.get("act", 0)),
            "learn": TimedMethod.create(initial_payload, raw_workload.get("learn", 0)),
        }
        agent = cls(
            q_params=q_params,
            spr_state=spr_state,
            decision_count=jnp.int32(0),
            obs_stats=RunningStats.create((raw_obs_dim,)),
            reward_stats=RunningStats.create(()),
            reward_trace=jnp.float32(0.0),
            h_params=h_params,
            h_trace=h_trace,
            grad_h_trace=grad_h_trace,
            grad_q_trace=grad_q_trace,
            spr_config=config,
            num_actions=action_dim,
            timers=timers,
            previous_agent_state=dummy_obs,
            previous_decision=zero_decision,
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
            **fns,
            **kwargs,
        )
        return agent, rng

    def _install_background_plan(self) -> QRCSPRBase:
        new_q, new_h, new_htr, new_gh, new_gq, new_spr = self.learn.value
        return self.replace(
            q_params=new_q,
            h_params=new_h,
            h_trace=new_htr,
            grad_h_trace=new_gh,
            grad_q_trace=new_gq,
            spr_state=new_spr,
        )

    def _commit_transition(
        self, observation: EnvObservation, rng: jax.Array
    ) -> tuple[QRCSPRBase, jax.Array, jax.Array, jax.Array]:
        cfg = self.spr_config
        raw_next = jnp.asarray(observation.observation, dtype=jnp.float32).reshape((-1,))
        next_obs_stats = self.obs_stats.update(raw_next) if cfg.normalize_obs else self.obs_stats
        next_obs = self._encode_observation(observation.observation, stats=next_obs_stats)
        obs = self.previous_agent_state
        action, nongreedy = self.previous_decision
        done = self.pending_terminated | self.pending_truncated
        duration = jnp.maximum(self.pending_duration, jnp.int32(1)) if self.use_semi_mdp else jnp.int32(1)
        scaled_reward, next_rew_stats, next_rew_trace = self._scale_reward(self.pending_reward, done)

        new_q, new_h, next_h_tr, next_gh, next_gq, next_spr, metrics = qrc_spr_learn_step(
            self.q_apply_fn,
            self.enc_apply_fn,
            self.proj_apply_fn,
            self.pred_apply_fn,
            self.trans_apply_fn,
            self.q_params,
            self.h_params,
            self.h_trace,
            self.grad_h_trace,
            self.grad_q_trace,
            self.spr_state,
            obs,
            action,
            scaled_reward,
            next_obs,
            self.pending_terminated,
            done,
            nongreedy,
            cfg,
            duration=duration,
            lr_scale=self._lr_scale(),
        )
        payload = (new_q, new_h, next_h_tr, next_gh, next_gq, next_spr)

        def _start_learn(target: QRCSPRBase) -> QRCSPRBase:
            started = target.replace(
                obs_stats=next_obs_stats, reward_stats=next_rew_stats, reward_trace=next_rew_trace
            ).learn.start(payload)
            installed = jax.lax.cond(
                started.learn.ticks_left > 0,
                lambda item: item,
                lambda item: item.replace(
                    q_params=new_q,
                    h_params=new_h,
                    h_trace=next_h_tr,
                    grad_h_trace=next_gh,
                    grad_q_trace=next_gq,
                    spr_state=next_spr,
                ),
                started,
            )
            return installed.replace(has_previous=jnp.bool_(False))

        agent = jax.lax.cond(self.learn.ticks_left > 0, lambda unchanged: unchanged, _start_learn, self)
        return agent, metrics, self._empty_plan_metrics(), rng


@struct.dataclass
class StreamQSPRBase(StreamSPRBase):
    """Streaming ObGD Q(lambda) with Self-Predictive Representations (StreamQ-SPR)."""

    z_trace: Any = struct.field(kw_only=True)

    @classmethod
    def create(
        cls,
        config: StreamSPRConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[StreamQSPRBase, jax.Array]:
        """Initialize StreamQ-SPR network, ObGD eligibility trace, SPR heads, and timers."""
        raw_obs_dim = math.prod(obs_shape)
        obs_dim = math.prod(cls._encoded_observation_shape(config, obs_shape))
        q_params, spr_state, fns, rng = cls._init_spr_components(config, action_dim, obs_dim, rng)
        z_trace = jax.tree.map(jnp.zeros_like, q_params)
        dummy_obs = jnp.zeros((obs_dim,), dtype=jnp.float32)
        zero_decision = (jnp.int32(0), jnp.bool_(False))
        initial_payload = (q_params, z_trace, spr_state)

        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.create(dummy_obs, raw_workload.get("perceive", 0)),
            "act": TimedMethod.create(zero_decision, raw_workload.get("act", 0)),
            "learn": TimedMethod.create(initial_payload, raw_workload.get("learn", 0)),
        }
        agent = cls(
            q_params=q_params,
            spr_state=spr_state,
            decision_count=jnp.int32(0),
            obs_stats=RunningStats.create((raw_obs_dim,)),
            reward_stats=RunningStats.create(()),
            reward_trace=jnp.float32(0.0),
            z_trace=z_trace,
            spr_config=config,
            num_actions=action_dim,
            timers=timers,
            previous_agent_state=dummy_obs,
            previous_decision=zero_decision,
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
            **fns,
            **kwargs,
        )
        return agent, rng

    def _install_background_plan(self) -> StreamQSPRBase:
        new_q, new_z, new_spr = self.learn.value
        return self.replace(q_params=new_q, z_trace=new_z, spr_state=new_spr)

    def _commit_transition(
        self, observation: EnvObservation, rng: jax.Array
    ) -> tuple[StreamQSPRBase, jax.Array, jax.Array, jax.Array]:
        cfg = self.spr_config
        raw_next = jnp.asarray(observation.observation, dtype=jnp.float32).reshape((-1,))
        next_obs_stats = self.obs_stats.update(raw_next) if cfg.normalize_obs else self.obs_stats
        next_obs = self._encode_observation(observation.observation, stats=next_obs_stats)
        obs = self.previous_agent_state
        action, nongreedy = self.previous_decision
        done = self.pending_terminated | self.pending_truncated
        duration = jnp.maximum(self.pending_duration, jnp.int32(1)) if self.use_semi_mdp else jnp.int32(1)
        scaled_reward, next_rew_stats, next_rew_trace = self._scale_reward(self.pending_reward, done)

        new_q, next_z, next_spr, metrics = streamq_spr_learn_step(
            self.q_apply_fn,
            self.enc_apply_fn,
            self.proj_apply_fn,
            self.pred_apply_fn,
            self.trans_apply_fn,
            self.q_params,
            self.z_trace,
            self.spr_state,
            obs,
            action,
            scaled_reward,
            next_obs,
            self.pending_terminated,
            done,
            nongreedy,
            cfg,
            duration=duration,
            lr_scale=self._lr_scale(),
        )
        payload = (new_q, next_z, next_spr)

        def _start_learn(target: StreamQSPRBase) -> StreamQSPRBase:
            started = target.replace(
                obs_stats=next_obs_stats, reward_stats=next_rew_stats, reward_trace=next_rew_trace
            ).learn.start(payload)
            installed = jax.lax.cond(
                started.learn.ticks_left > 0,
                lambda item: item,
                lambda item: item.replace(q_params=new_q, z_trace=next_z, spr_state=next_spr),
                started,
            )
            return installed.replace(has_previous=jnp.bool_(False))

        agent = jax.lax.cond(self.learn.ticks_left > 0, lambda unchanged: unchanged, _start_learn, self)
        return agent, metrics, self._empty_plan_metrics(), rng


@struct.dataclass
class AsyncQRCSPR(SingleThreadedAgent, QRCSPRBase):
    """Single-threaded blocking QRC-SPR."""


@struct.dataclass
class AsyncStreamQSPR(SingleThreadedAgent, StreamQSPRBase):
    """Single-threaded blocking StreamQ-SPR."""


__all__ = [
    "AsyncQRCSPR",
    "AsyncStreamQSPR",
    "QRCSPRBase",
    "StreamQSPRBase",
    "StreamSPRBase",
]
