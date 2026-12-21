"""Synchronous core networks, SPR trajectory buffer, and pure learning steps for QRC-SPR and StreamQ-SPR.

Ported from chandar-lab/stream-rep-rl: Self-Predictive Representations (SPR) with
parameter-free LayerNorm, sparse LeCun initialization, EMA target networks, and
orthogonal gradient projection for both streaming QRC(lambda) and ObGD Q(lambda).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct

SPR_METRIC_NAMES = ("td_error", "spr_loss")


@dataclass(frozen=True)
class StreamSPRConfig:
    """Hyperparameters for streaming QRC-SPR and StreamQ-SPR on vector environments."""

    # Network widths and sparse LeCun initialization level matching stream-rep-rl.
    latent_dim: int = 64
    projection_dim: int = 64
    sparsity: float = 0.9

    # RL learning rate, discount factor, trace decay, grad clip, and ObGD kappa (StreamQ-SPR).
    q_lr: float = 1e-4
    h_lr_scale: float = 0.1
    max_grad_norm: float = 100.0
    gamma: float = 0.99
    lamda: float = 0.8
    reg_coeff: float = 1.0
    gradient_correction: bool = True
    kappa: float = 2.0

    # Linear epsilon-greedy exploration schedule over environment decisions.
    start_e: float = 1.0
    end_e: float = 0.01
    exploration_steps: int = 100_000

    # Self-Predictive Representations (SPR) prediction depth, loss weight, EMA tau, and orthogonal beta.
    spr_prediction_depth: int = 5
    spr_weight: float = 0.5
    spr_tau: float = 0.99
    orth_beta: float = 0.99
    orthogonalize_shared_encoder: bool = True

    # stream-rep-rl normalization and optional linear learning-rate decay.
    normalize_obs: bool = True
    scale_reward: bool = True
    lr_decay_steps: int = 0


def _parameter_free_layer_norm(x: jax.Array) -> jax.Array:
    """Parameter-free LayerNorm matching stream-rep-rl/networks/layer_norm.py."""
    return nn.LayerNorm(use_bias=False, use_scale=False, epsilon=1e-5, use_fast_variance=False)(x)


def sparse_init(sparsity: float = 0.9):
    """LeCun uniform initialization with per-output-unit sparsity mask matching stream-rep-rl."""

    def init(key: jax.Array, shape: tuple[int, ...], dtype: Any = jnp.float32) -> jax.Array:
        fan_in, fan_out = shape[0], shape[1]
        scale = jnp.sqrt(1.0 / max(1, fan_in))
        key, w_key = jax.random.split(key)
        weights = (2.0 * scale * jax.random.uniform(w_key, shape, dtype=dtype)) - scale
        num_zeros = min(fan_in - 1, int(math.ceil(sparsity * fan_in)))
        if num_zeros <= 0:
            return weights

        def _mask_col(col_key: jax.Array) -> jax.Array:
            perm = jax.random.permutation(col_key, fan_in)
            mask = jnp.ones((fan_in,), dtype=dtype)
            return mask.at[perm[:num_zeros]].set(0.0)

        masks = jax.vmap(_mask_col)(jax.random.split(key, fan_out)).T
        return weights * masks

    return init


class OnlineEncoder(nn.Module):
    """Sparse-initialized dense encoder with parameter-free LayerNorm and LeakyReLU."""

    latent_dim: int = 64
    sparsity: float = 0.9

    @nn.compact
    def __call__(self, observation: jax.Array) -> jax.Array:
        """Encode one flat observation into a LayerNorm LeakyReLU latent vector."""
        x = observation.reshape((-1,))
        x = nn.Dense(
            self.latent_dim,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )(x)
        x = _parameter_free_layer_norm(x)
        return nn.leaky_relu(x)


class ProjectionHead(nn.Module):
    """Sparse-initialized projection layer with parameter-free LayerNorm and LeakyReLU."""

    projection_dim: int = 64
    sparsity: float = 0.9

    @nn.compact
    def __call__(self, latent: jax.Array) -> jax.Array:
        """Project a latent vector into the SPR projection space."""
        x = nn.Dense(
            self.projection_dim,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )(latent)
        x = _parameter_free_layer_norm(x)
        return nn.leaky_relu(x)


class QNetworkSPR(nn.Module):
    """Shared encoder + projection + linear Q-head mirroring OctaxQNetworkSPR."""

    num_actions: int
    latent_dim: int = 64
    projection_dim: int = 64
    sparsity: float = 0.9

    def setup(self) -> None:
        """Instantiate shared online encoder, projection head, and Q-value head."""
        self.online_encoder = OnlineEncoder(latent_dim=self.latent_dim, sparsity=self.sparsity)
        self.q_projection = ProjectionHead(projection_dim=self.projection_dim, sparsity=self.sparsity)
        self.q_head = nn.Dense(
            self.num_actions,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )

    def get_online_latent(self, observation: jax.Array) -> jax.Array:
        """Return online encoder latent features for observation."""
        return self.online_encoder(observation)

    def get_online_projection(self, latent: jax.Array) -> jax.Array:
        """Return online projection features for latent."""
        return self.q_projection(latent)

    def __call__(self, observation: jax.Array) -> jax.Array:
        """Compute action values for one observation."""
        latent = self.online_encoder(observation)
        proj = self.q_projection(latent)
        return self.q_head(proj)


class PredictorHead(nn.Module):
    """Online SPR predictor mapping projected latents to target projection space."""

    projection_dim: int = 64
    sparsity: float = 0.9

    @nn.compact
    def __call__(self, projection: jax.Array) -> jax.Array:
        """Map online projection to predicted target projection."""
        x = nn.Dense(
            self.projection_dim,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )(projection)
        x = _parameter_free_layer_norm(x)
        x = nn.leaky_relu(x)
        return nn.Dense(
            self.projection_dim,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )(x)


class TransitionHead(nn.Module):
    """Action-conditioned latent transition model for K-step SPR rollouts."""

    num_actions: int
    latent_dim: int = 64
    sparsity: float = 0.9

    @nn.compact
    def __call__(self, latent: jax.Array, action: jax.Array) -> jax.Array:
        """Predict next latent embedding conditioned on action."""
        action_oh = jax.nn.one_hot(action, self.num_actions, dtype=jnp.float32)
        x = jnp.concatenate([latent, action_oh], axis=-1)
        x = nn.Dense(
            self.latent_dim,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )(x)
        x = _parameter_free_layer_norm(x)
        x = nn.leaky_relu(x)
        x = nn.Dense(
            self.latent_dim,
            kernel_init=sparse_init(self.sparsity),
            bias_init=nn.initializers.zeros,
        )(x)
        x = _parameter_free_layer_norm(x)
        return nn.leaky_relu(x)


def _tree_dot(a: Any, b: Any) -> jax.Array:
    leaves_a = jax.tree.leaves(a)
    leaves_b = jax.tree.leaves(b)
    return sum((jnp.sum(x * y) for x, y in zip(leaves_a, leaves_b, strict=True)), jnp.float32(0.0))


def _tree_l1_norm(a: Any) -> jax.Array:
    return sum((jnp.sum(jnp.abs(x)) for x in jax.tree.leaves(a)), jnp.float32(0.0))


def orthogonal_gradient_projection(grad_t: Any, momentum_t: Any) -> Any:
    """Project grad_t orthogonal to EMA momentum_t to decorrelate streaming SPR updates."""
    coeff = _tree_dot(grad_t, momentum_t) / (_tree_dot(momentum_t, momentum_t) + jnp.float32(1e-8))
    return jax.tree.map(lambda g, m: g - coeff * m, grad_t, momentum_t)


def orthogonal_component_against(update_t: Any, reference_t: Any) -> Any:
    """Project update_t orthogonal to reference_t so SPR updates do not conflict with RL updates."""
    coeff = _tree_dot(update_t, reference_t) / (_tree_dot(reference_t, reference_t) + jnp.float32(1e-8))
    return jax.tree.map(lambda u, r: u - coeff * r, update_t, reference_t)


def update_momentum(momentum_t: Any, grad_t: Any, beta: float) -> Any:
    """Update EMA gradient momentum: c_t = beta * c_{t-1} + (1 - beta) * g_t."""
    return jax.tree.map(lambda m, g: jnp.float32(beta) * m + jnp.float32(1.0 - beta) * g, momentum_t, grad_t)


def ema_update(target_params: Any, online_params: Any, tau: float) -> Any:
    """Exponential moving average update for SPR target encoder and target projection."""
    return jax.tree.map(lambda t, o: jnp.float32(tau) * t + jnp.float32(1.0 - tau) * o, target_params, online_params)


def cosine_similarity_loss(pred: jax.Array, target: jax.Array) -> jax.Array:
    """Negative cosine similarity between online prediction and stop-grad target projection."""
    eps = jnp.float32(1e-8)
    pred_n = pred / (jnp.linalg.norm(pred, axis=-1, keepdims=True) + eps)
    target_n = target / (jnp.linalg.norm(target, axis=-1, keepdims=True) + eps)
    cos_sim = jnp.clip(jnp.sum(pred_n * target_n, axis=-1), -1.0 + eps, 1.0 - eps)
    return -cos_sim


@struct.dataclass
class SPRTrajectoryBuffer:
    """Chronological K-step sliding window of observations and actions for streaming SPR."""

    observations: jax.Array
    actions: jax.Array
    count: jax.Array
    depth: int = struct.field(pytree_node=False)

    @classmethod
    def create(cls, depth: int, obs_dim: int) -> SPRTrajectoryBuffer:
        """Allocate an empty K-step trajectory buffer."""
        return cls(
            observations=jnp.zeros((depth + 1, obs_dim), dtype=jnp.float32),
            actions=jnp.zeros((depth,), dtype=jnp.int32),
            count=jnp.int32(0),
            depth=depth,
        )

    def push(self, obs: jax.Array, action: jax.Array, next_obs: jax.Array, done: jax.Array) -> SPRTrajectoryBuffer:
        """Append (obs, action, next_obs) in chronological order, keeping count==depth when full."""
        k = self.depth

        def _append_unfilled(_: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
            idx = self.count
            obs_arr = jax.lax.cond(
                idx == 0,
                lambda arr: arr.at[0].set(obs).at[1].set(next_obs),
                lambda arr: arr.at[idx + 1].set(next_obs),
                self.observations,
            )
            act_arr = self.actions.at[idx].set(jnp.int32(action))
            return obs_arr, act_arr, idx + jnp.int32(1)

        def _shift_filled(_: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
            obs_arr = jnp.concatenate([self.observations[1:], next_obs[None, :]], axis=0)
            act_arr = jnp.concatenate([self.actions[1:], jnp.int32(action)[None]], axis=0)
            return obs_arr, act_arr, jnp.int32(k)

        obs_arr, act_arr, next_count = jax.lax.cond(self.count < k, _append_unfilled, _shift_filled, None)
        final_count = jnp.where(jnp.bool_(done), jnp.int32(0), next_count)
        return self.replace(observations=obs_arr, actions=act_arr, count=final_count)


@struct.dataclass
class SPRState:
    """Auxiliary SPR networks, EMA target copies, orthogonal gradient momenta, and trajectory window."""

    target_encoder_params: Any
    target_proj_params: Any
    predictor_params: Any
    transition_params: Any
    momentum_online: Any
    momentum_pred: Any
    momentum_trans: Any
    traj_buffer: SPRTrajectoryBuffer


def _spr_step(
    q_params: Any,
    spr_state: SPRState,
    q_apply_fn: Any,
    enc_apply_fn: Any,
    proj_apply_fn: Any,
    pred_apply_fn: Any,
    trans_apply_fn: Any,
    active: jax.Array,
    config: StreamSPRConfig,
) -> tuple[jax.Array, Any, SPRState]:
    """Compute orthogonalized K-step SPR gradients, update auxiliary heads, and refresh EMA targets."""
    traj = spr_state.traj_buffer
    depth = config.spr_prediction_depth

    def _compute(_: Any) -> tuple[jax.Array, Any, Any, Any]:
        # Compute stop-grad EMA targets once in a single batched pass outside value_and_grad.
        z_targets = jax.vmap(lambda obs: enc_apply_fn(spr_state.target_encoder_params, obs))(traj.observations[1:])
        y_targets = jax.lax.stop_gradient(
            jax.vmap(lambda z: proj_apply_fn(spr_state.target_proj_params, z))(z_targets)
        )

        def _spr_loss(online_p: Any, pred_p: Any, trans_p: Any) -> jax.Array:
            z_pred = q_apply_fn(online_p, traj.observations[0], method=QNetworkSPR.get_online_latent)
            total_loss = jnp.float32(0.0)
            for step_k in range(depth):
                z_pred = trans_apply_fn(trans_p, z_pred, traj.actions[step_k])
                y_online = q_apply_fn(online_p, z_pred, method=QNetworkSPR.get_online_projection)
                y_pred = pred_apply_fn(pred_p, y_online)
                total_loss = total_loss + cosine_similarity_loss(y_pred, y_targets[step_k])
            return total_loss / jnp.float32(max(1, depth))

        loss_val, (g_on, g_pr, g_tr) = jax.value_and_grad(_spr_loss, argnums=(0, 1, 2))(
            q_params, spr_state.predictor_params, spr_state.transition_params
        )
        return loss_val, g_on, g_pr, g_tr

    def _skip(_: Any) -> tuple[jax.Array, Any, Any, Any]:
        return (
            jnp.float32(0.0),
            jax.tree.map(jnp.zeros_like, q_params),
            jax.tree.map(jnp.zeros_like, spr_state.predictor_params),
            jax.tree.map(jnp.zeros_like, spr_state.transition_params),
        )

    spr_loss, g_online, g_pred, g_trans = jax.lax.cond(active, _compute, _skip, None)

    g_online = orthogonal_gradient_projection(g_online, spr_state.momentum_online)
    g_pred = orthogonal_gradient_projection(g_pred, spr_state.momentum_pred)
    g_trans = orthogonal_gradient_projection(g_trans, spr_state.momentum_trans)

    mom_online = update_momentum(spr_state.momentum_online, g_online, config.orth_beta)
    mom_pred = update_momentum(spr_state.momentum_pred, g_pred, config.orth_beta)
    mom_trans = update_momentum(spr_state.momentum_trans, g_trans, config.orth_beta)

    step_lr = jnp.float32(config.q_lr * config.spr_weight)
    pred_scale = jnp.minimum(
        jnp.float32(1.0), jnp.float32(config.max_grad_norm) / jnp.maximum(optax.global_norm(g_pred), jnp.float32(1e-8))
    )
    trans_scale = jnp.minimum(
        jnp.float32(1.0), jnp.float32(config.max_grad_norm) / jnp.maximum(optax.global_norm(g_trans), jnp.float32(1e-8))
    )
    next_pred = jax.tree.map(lambda p, g: p - step_lr * pred_scale * g, spr_state.predictor_params, g_pred)
    next_trans = jax.tree.map(lambda p, g: p - step_lr * trans_scale * g, spr_state.transition_params, g_trans)

    next_spr = spr_state.replace(
        predictor_params=next_pred,
        transition_params=next_trans,
        momentum_online=mom_online,
        momentum_pred=mom_pred,
        momentum_trans=mom_trans,
    )
    return spr_loss, g_online, next_spr


def _refresh_spr_targets(q_params: Any, spr_state: SPRState, tau: float) -> SPRState:
    next_target_enc = ema_update(
        spr_state.target_encoder_params, {"params": q_params["params"]["online_encoder"]}, tau
    )
    next_target_proj = ema_update(
        spr_state.target_proj_params, {"params": q_params["params"]["q_projection"]}, tau
    )
    return spr_state.replace(target_encoder_params=next_target_enc, target_proj_params=next_target_proj)


def qrc_spr_learn_step(
    q_apply_fn: Any,
    enc_apply_fn: Any,
    proj_apply_fn: Any,
    pred_apply_fn: Any,
    trans_apply_fn: Any,
    q_params: Any,
    h_params: Any,
    h_trace: jax.Array,
    grad_h_trace: Any,
    grad_q_trace: Any,
    spr_state: SPRState,
    obs: jax.Array,
    action: jax.Array,
    scaled_reward: jax.Array,
    next_obs: jax.Array,
    terminated: jax.Array,
    done: jax.Array,
    nongreedy: jax.Array,
    config: StreamSPRConfig,
    duration: jax.Array | int = 1,
    lr_scale: jax.Array | float = 1.0,
) -> tuple[Any, Any, jax.Array, Any, Any, SPRState, jax.Array]:
    """Perform one online streaming QRC-SPR learning step with orthogonalized SPR gradients."""
    step_gamma = jnp.float32(config.gamma) ** jnp.asarray(duration, dtype=jnp.float32)
    done_mask = (~jnp.bool_(terminated)).astype(jnp.float32)

    q_grads = jax.grad(lambda p: q_apply_fn(p, obs)[action])(q_params)

    def _td(p: Any) -> jax.Array:
        q_taken = q_apply_fn(p, obs)[action]
        next_q = jnp.max(q_apply_fn(p, next_obs))
        return scaled_reward + step_gamma * next_q * done_mask - q_taken

    td_error, td_grad = jax.value_and_grad(_td)(q_params)
    h_t, h_grads = jax.value_and_grad(lambda p: q_apply_fn(p, obs)[action])(h_params)

    # Reference QRC-SPR (stream-rep-rl/algorithms/qrc-spr-orth.py): rho_t = 1.0 during update, reset AFTER update.
    gamma_lamda = step_gamma * jnp.float32(config.lamda)
    h_tr_t = gamma_lamda * h_trace + h_t
    gh_tr_t = jax.tree.map(lambda tr, g: gamma_lamda * tr + g, grad_h_trace, h_grads)
    gq_tr_t = jax.tree.map(lambda tr, g: gamma_lamda * tr + g, grad_q_trace, q_grads)

    q_update = jax.tree.map(lambda g: -h_tr_t * g, td_grad)
    if config.gradient_correction:
        q_update = jax.tree.map(lambda u, tr, g: u + td_error * tr - h_t * g, q_update, gq_tr_t, q_grads)

    # Push transition into K-step SPR buffer and compute orthogonalized SPR gradients.
    pushed_buf = spr_state.traj_buffer.push(obs, action, next_obs, jnp.bool_(False))
    spr_ready = (pushed_buf.count >= config.spr_prediction_depth) & (~done) & (~jnp.bool_(nongreedy))
    spr_loss, spr_grads_online, next_spr = _spr_step(
        q_params,
        spr_state.replace(traj_buffer=pushed_buf),
        q_apply_fn,
        enc_apply_fn,
        proj_apply_fn,
        pred_apply_fn,
        trans_apply_fn,
        spr_ready,
        config,
    )

    # Combine QRC ascent vector with SPR descent gradient, clipped by max_grad_norm.
    q_lr = jnp.float32(config.q_lr) * jnp.float32(lr_scale)
    h_lr = q_lr * jnp.float32(config.h_lr_scale)
    reg = jnp.float32(config.reg_coeff)
    spr_w = jnp.float32(config.spr_weight)
    total_q_upd = jax.tree.map(lambda u, g: u - spr_w * g, q_update, spr_grads_online)
    q_scale = jnp.minimum(
        jnp.float32(1.0),
        jnp.float32(config.max_grad_norm) / jnp.maximum(optax.global_norm(total_q_upd), jnp.float32(1e-8)),
    )
    new_q = jax.tree.map(lambda p, u: p + q_lr * q_scale * u, q_params, total_q_upd)
    h_upd = jax.tree.map(lambda p, tr, g: td_error * tr - h_t * g - reg * p, h_params, gh_tr_t, h_grads)
    h_scale = jnp.minimum(
        jnp.float32(1.0),
        jnp.float32(config.max_grad_norm) / jnp.maximum(optax.global_norm(h_upd), jnp.float32(1e-8)),
    )
    new_h = jax.tree.map(lambda p, u: p + h_lr * h_scale * u, h_params, h_upd)
    next_spr = _refresh_spr_targets(new_q, next_spr, config.spr_tau)
    reset_buf = next_spr.traj_buffer.replace(count=jnp.where(done, jnp.int32(0), next_spr.traj_buffer.count))
    next_spr = next_spr.replace(traj_buffer=reset_buf)

    keep = ((~jnp.bool_(done)) & (~jnp.bool_(nongreedy))).astype(jnp.float32)
    next_h_tr = h_tr_t * keep
    next_gh = jax.tree.map(lambda tr: tr * keep, gh_tr_t)
    next_gq = jax.tree.map(lambda tr: tr * keep, gq_tr_t)
    metrics = jnp.asarray([td_error, spr_loss], dtype=jnp.float32)
    return new_q, new_h, next_h_tr, next_gh, next_gq, next_spr, metrics


def streamq_spr_learn_step(
    q_apply_fn: Any,
    enc_apply_fn: Any,
    proj_apply_fn: Any,
    pred_apply_fn: Any,
    trans_apply_fn: Any,
    q_params: Any,
    z_trace: Any,
    spr_state: SPRState,
    obs: jax.Array,
    action: jax.Array,
    scaled_reward: jax.Array,
    next_obs: jax.Array,
    terminated: jax.Array,
    done: jax.Array,
    nongreedy: jax.Array,
    config: StreamSPRConfig,
    duration: jax.Array | int = 1,
    lr_scale: jax.Array | float = 1.0,
) -> tuple[Any, Any, SPRState, jax.Array]:
    """Perform one online streaming ObGD Q(lambda) + SPR learning step."""
    step_gamma = jnp.float32(config.gamma) ** jnp.asarray(duration, dtype=jnp.float32)
    done_mask = (~jnp.bool_(terminated)).astype(jnp.float32)

    q_taken, q_grads = jax.value_and_grad(lambda p: q_apply_fn(p, obs)[action])(q_params)
    next_q = jnp.max(q_apply_fn(q_params, next_obs))
    td_error = scaled_reward + step_gamma * next_q * done_mask - q_taken

    # Overshooting-bounded Gradient Descent (ObGD) with eligibility traces.
    z_t = jax.tree.map(lambda z, g: step_gamma * jnp.float32(config.lamda) * z + g, z_trace, q_grads)
    delta_bar = jnp.maximum(jnp.abs(td_error), jnp.float32(1.0))
    eff_q_lr = jnp.float32(config.q_lr) * jnp.float32(lr_scale)
    obgd_m = eff_q_lr * jnp.float32(config.kappa) * delta_bar * _tree_l1_norm(z_t)
    step_size = eff_q_lr / jnp.maximum(obgd_m, jnp.float32(1.0))
    rl_updates = jax.tree.map(lambda z: step_size * td_error * z, z_t)
    params_after_rl = jax.tree.map(lambda p, u: p + u, q_params, rl_updates)

    # Compute K-step SPR gradients on updated params and project shared encoder orthogonal to ObGD update.
    pushed_buf = spr_state.traj_buffer.push(obs, action, next_obs, jnp.bool_(False))
    spr_ready = (pushed_buf.count >= config.spr_prediction_depth) & (~done) & (~jnp.bool_(nongreedy))
    spr_loss, spr_grads_online, next_spr = _spr_step(
        params_after_rl,
        spr_state.replace(traj_buffer=pushed_buf),
        q_apply_fn,
        enc_apply_fn,
        proj_apply_fn,
        pred_apply_fn,
        trans_apply_fn,
        spr_ready,
        config,
    )
    spr_update_vec = jax.tree.map(lambda g: -jnp.float32(config.q_lr * config.spr_weight) * g, spr_grads_online)
    if config.orthogonalize_shared_encoder:
        orth_enc = orthogonal_component_against(
            spr_update_vec["params"]["online_encoder"], rl_updates["params"]["online_encoder"]
        )
        spr_update_vec = {"params": {**spr_update_vec["params"], "online_encoder": orth_enc}}

    new_q = jax.tree.map(lambda p, u: p + u, params_after_rl, spr_update_vec)
    next_spr = _refresh_spr_targets(new_q, next_spr, config.spr_tau)
    reset_buf = next_spr.traj_buffer.replace(count=jnp.where(done, jnp.int32(0), next_spr.traj_buffer.count))
    next_spr = next_spr.replace(traj_buffer=reset_buf)

    keep = ((~jnp.bool_(done)) & (~jnp.bool_(nongreedy))).astype(jnp.float32)
    next_z = jax.tree.map(lambda z: z * keep, z_t)
    metrics = jnp.asarray([td_error, spr_loss], dtype=jnp.float32)
    return new_q, next_z, next_spr, metrics


__all__ = [
    "SPR_METRIC_NAMES",
    "OnlineEncoder",
    "PredictorHead",
    "ProjectionHead",
    "QNetworkSPR",
    "SPRState",
    "SPRTrajectoryBuffer",
    "StreamSPRConfig",
    "TransitionHead",
    "cosine_similarity_loss",
    "ema_update",
    "orthogonal_component_against",
    "orthogonal_gradient_projection",
    "qrc_spr_learn_step",
    "sparse_init",
    "streamq_spr_learn_step",
    "update_momentum",
]
