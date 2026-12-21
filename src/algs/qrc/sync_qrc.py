"""Synchronous QRC(lambda) config, network, and pure online gradient-TD learning step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from algs.stream_spr.sync_stream_spr import sparse_init

QRC_METRIC_NAMES = ("td_error", "h_prediction")


@dataclass(frozen=True)
class QRCConfig:
    """Hyperparameters for streaming QRC(lambda) on vector environments."""

    # MLP hidden layer width and sparse initialization matching stream-rep-rl.
    hidden_dim: int = 64
    sparsity: float = 0.9

    # Plain SGD step size for q_params, relative scale for h_params, and global grad clip.
    q_lr: float = 1e-4
    h_lr_scale: float = 0.1
    max_grad_norm: float = 100.0

    # Discount factor, eligibility trace decay, and L2 regularization on h_params.
    gamma: float = 0.99
    lamda: float = 0.8
    reg_coeff: float = 1.0

    # Enable TDC gradient correction term on top of GTD2.
    gradient_correction: bool = True

    # Linear epsilon-greedy exploration schedule over environment decisions.
    start_e: float = 1.0
    end_e: float = 0.01
    exploration_steps: int = 100_000

    # stream-rep-rl running observation normalization, reward scaling, and optional LR decay.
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

    # Reference QRC(lambda) (stream-rep-rl/algorithms/qrc.py): rho_t = 1.0 during update, reset traces AFTER update.
    gamma_lamda = step_gamma * lamda
    h_tr_t = gamma_lamda * h_trace + h_t
    gh_tr_t = jax.tree.map(lambda trace, grad: gamma_lamda * trace + grad, grad_h_trace, h_grads)
    gq_tr_t = jax.tree.map(lambda trace, grad: gamma_lamda * trace + grad, grad_q_trace, q_grads)

    # GTD2 update plus optional TDC gradient correction, clipped by max_grad_norm.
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

    # Reset all three eligibility traces on episode end (terminated or truncated) or non-greedy action.
    keep = ((~jnp.bool_(done)) & (~jnp.bool_(nongreedy))).astype(jnp.float32)
    next_h_trace = h_tr_t * keep
    next_gh_trace = jax.tree.map(lambda trace: trace * keep, gh_tr_t)
    next_gq_trace = jax.tree.map(lambda trace: trace * keep, gq_tr_t)
    metrics = jnp.asarray([td_error, h_t], dtype=jnp.float32)
    return new_q, new_h, next_h_trace, next_gh_trace, next_gq_trace, metrics


__all__ = [
    "QRC_METRIC_NAMES",
    "QRCConfig",
    "QRCNetwork",
    "qrc_learn_step",
]
