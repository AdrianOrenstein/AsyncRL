from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from interfaces import AgentAsyncInterface, TimedMethod
from interfaces.async_interface import _compose_designs

from algs.stream_spr import RunningStats, scale_reward_step, sparse_init, update_obs_stats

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
    """Streaming QRC(lambda) on AgentAsyncInterface, storing live weights and traces in the learn countdown."""

    metric_names: ClassVar[tuple[str, ...]] = QRC_METRIC_NAMES

    decision_count: jax.Array = struct.field(kw_only=True)
    obs_stats: RunningStats = struct.field(kw_only=True)
    reward_stats: RunningStats = struct.field(kw_only=True)
    reward_trace: jax.Array = struct.field(kw_only=True)

    apply_fn: Any = struct.field(pytree_node=False, kw_only=True)
    qrc_config: QRCConfig = struct.field(pytree_node=False, kw_only=True)
    num_actions: int = struct.field(pytree_node=False, kw_only=True)

    @property
    def q_params(self) -> Any:
        """Live Q-network parameters stored in the learn countdown."""
        return self.timers["learn"].value[0]

    @property
    def h_params(self) -> Any:
        """Live auxiliary h-network parameters stored in the learn countdown."""
        return self.timers["learn"].value[1]

    @property
    def h_trace(self) -> jax.Array:
        """Live h eligibility trace stored in the learn countdown."""
        return self.timers["learn"].value[2]

    @property
    def grad_h_trace(self) -> Any:
        """Live h-gradient eligibility trace stored in the learn countdown."""
        return self.timers["learn"].value[3]

    @property
    def grad_q_trace(self) -> Any:
        """Live q-gradient eligibility trace stored in the learn countdown."""
        return self.timers["learn"].value[4]

    @classmethod
    def _encoded_observation_shape(cls, config: QRCConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        return (math.prod(obs_shape),)

    def _normalize_raw_obs(self, environment_observation: jax.Array, stats: RunningStats) -> jax.Array:
        raw = jnp.asarray(environment_observation, dtype=jnp.float32).reshape((-1,))
        return stats.normalize(raw) if self.qrc_config.normalize_obs else raw

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        return self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)

    def _encode_next_observation(
        self, environment_observation: jax.Array, stats: RunningStats | None = None
    ) -> jax.Array:
        return self._encode_observation(environment_observation, stats=stats)

    @classmethod
    def init(
        cls,
        config: QRCConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        *,
        designs: tuple[type[AgentAsyncInterface], ...] = (),
        **kwargs: Any,
    ) -> tuple[QRCBase, jax.Array]:
        """Initialize QRC(lambda) networks, zero eligibility traces, and perceive/act/learn timers."""
        if designs:
            return _compose_designs(cls, tuple(designs)).init(config, action_dim, obs_shape, rng, **kwargs)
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
            **kwargs,
        )
        return agent, rng

    def _current_epsilon(self) -> jax.Array:
        cfg = self.qrc_config
        frac = jnp.minimum(
            1.0, self.decision_count.astype(jnp.float32) / jnp.float32(max(1, cfg.exploration_steps))
        )
        return jnp.float32(cfg.start_e) + frac * jnp.float32(cfg.end_e - cfg.start_e)

    def perceive(self, observation: jax.Array) -> tuple[QRCBase, jax.Array]:
        """Normalize raw observation with current obs_stats and append any schedule features."""
        return self, self._encode_observation(observation)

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

    def learn(
        self,
        agent_state: jax.Array,
        observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[QRCBase, jax.Array, jax.Array]:
        """Execute one streaming QRC(lambda) update and start the learn countdown."""
        next_obs_stats = update_obs_stats(observation, self.obs_stats, self.qrc_config.normalize_obs)
        next_obs = self._encode_next_observation(observation, stats=next_obs_stats)
        action, nongreedy = self.previous_decision
        done = self.pending_terminated | self.pending_truncated
        step_duration = jnp.maximum(self.pending_duration, jnp.int32(1)) if self.use_semi_mdp else jnp.int32(1)
        scaled_reward, next_rew_stats, next_rew_trace = scale_reward_step(
            self.pending_reward,
            done,
            self.reward_stats,
            self.reward_trace,
            self.qrc_config.gamma,
            self.qrc_config.scale_reward,
        )
        lr_scale = (
            jnp.maximum(
                jnp.float32(0.05),
                jnp.float32(1.0)
                - self.decision_count.astype(jnp.float32) / jnp.float32(max(1, self.qrc_config.lr_decay_steps)),
            )
            if self.qrc_config.lr_decay_steps > 0
            else jnp.float32(1.0)
        )
        q_params, h_params, h_trace, grad_h_trace, grad_q_trace = self.timers["learn"].value
        new_q, new_h, new_h_tr, new_gh_tr, new_gq_tr, metrics = qrc_learn_step(
            self.apply_fn,
            q_params,
            h_params,
            h_trace,
            grad_h_trace,
            grad_q_trace,
            agent_state,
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
            return target.replace(
                obs_stats=next_obs_stats, reward_stats=next_rew_stats, reward_trace=next_rew_trace
            )._set_timer("learn", target.timers["learn"].start(payload)).replace(has_previous=jnp.bool_(False))

        agent = jax.lax.cond(self.timers["learn"].ticks_left > 0, lambda u: u, _start_new_learn, self)
        return agent, metrics, rng

    def _tick_pricing_calls(
        self,
        sample_observation: jax.Array,
        rng: jax.Array,
    ) -> dict[str, tuple[Any, tuple[Any, ...]]]:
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

        return {
            "perceive": (type(self).perceive, (self, sample_observation)),
            "act": (type(self).act, (self, sample_obs, rng)),
            "learn": (_learn_call, (self.q_params, self.h_params, self.h_trace, self.grad_h_trace, self.grad_q_trace)),
        }


__all__ = [
    "QRC_METRIC_NAMES",
    "QRCBase",
    "QRCConfig",
    "QRCNetwork",
    "qrc_learn_step",
]
