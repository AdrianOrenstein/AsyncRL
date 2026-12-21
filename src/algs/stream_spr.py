"""RunningStats plus synchronous and asynchronous streaming QRC-SPR and StreamQ-SPR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import struct
from interfaces import AgentAsyncInterface
from sim.sim import EnvObservation, TimedMethod, timed_method

from algs.agent_designs import ObserveUpdate, SemiMDP, SingleThreaded

SPR_METRIC_NAMES = ("td_error", "spr_loss")


@struct.dataclass
class RunningStats:
    """Welford running mean and variance matching stream-rep-rl/utils/normalization.py."""

    mean: jax.Array
    var: jax.Array
    m2: jax.Array
    count: jax.Array

    @classmethod
    def init(cls, shape: tuple[int, ...] = ()) -> RunningStats:
        """Initialize running statistics with zero mean, unit variance, and count 0."""
        return cls(
            mean=jnp.zeros(shape, dtype=jnp.float32),
            var=jnp.ones(shape, dtype=jnp.float32),
            m2=jnp.zeros(shape, dtype=jnp.float32),
            count=jnp.int32(0),
        )

    def update(self, sample: jax.Array) -> RunningStats:
        """Update running mean and variance with one new sample."""
        x = jnp.asarray(sample, dtype=jnp.float32)
        first = self.count == 0
        base_mean = jnp.where(first, x, self.mean)
        base_m2 = jnp.where(first, jnp.zeros_like(x), self.m2)
        new_count = self.count + jnp.int32(1)
        delta = x - base_mean
        new_mean = base_mean + delta / new_count.astype(jnp.float32)
        new_m2 = base_m2 + delta * (x - new_mean)
        new_var = jnp.where(new_count < 2, jnp.ones_like(x), new_m2 / jnp.maximum(new_count - 1, 1).astype(jnp.float32))
        return RunningStats(mean=new_mean, var=new_var, m2=new_m2, count=new_count)

    def normalize(self, sample: jax.Array, eps: float = 1e-8) -> jax.Array:
        """Normalize sample by subtracting mean and dividing by standard deviation."""
        return (jnp.asarray(sample, dtype=jnp.float32) - self.mean) / jnp.sqrt(self.var + jnp.float32(eps))

    def scale(self, sample: jax.Array, eps: float = 1e-8) -> jax.Array:
        """Scale sample by dividing by standard deviation without shifting the mean."""
        return jnp.asarray(sample, dtype=jnp.float32) / jnp.sqrt(self.var + jnp.float32(eps))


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
    def init(cls, depth: int, obs_dim: int) -> SPRTrajectoryBuffer:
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

    gamma_lamda = step_gamma * jnp.float32(config.lamda)
    h_tr_t = gamma_lamda * h_trace + h_t
    gh_tr_t = jax.tree.map(lambda tr, g: gamma_lamda * tr + g, grad_h_trace, h_grads)
    gq_tr_t = jax.tree.map(lambda tr, g: gamma_lamda * tr + g, grad_q_trace, q_grads)

    q_update = jax.tree.map(lambda g: -h_tr_t * g, td_grad)
    if config.gradient_correction:
        q_update = jax.tree.map(lambda u, tr, g: u + td_error * tr - h_t * g, q_update, gq_tr_t, q_grads)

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

    z_t = jax.tree.map(lambda z, g: step_gamma * jnp.float32(config.lamda) * z + g, z_trace, q_grads)
    delta_bar = jnp.maximum(jnp.abs(td_error), jnp.float32(1.0))
    eff_q_lr = jnp.float32(config.q_lr) * jnp.float32(lr_scale)
    obgd_m = eff_q_lr * jnp.float32(config.kappa) * delta_bar * _tree_l1_norm(z_t)
    step_size = eff_q_lr / jnp.maximum(obgd_m, jnp.float32(1.0))
    rl_updates = jax.tree.map(lambda z: step_size * td_error * z, z_t)
    params_after_rl = jax.tree.map(lambda p, u: p + u, q_params, rl_updates)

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


@struct.dataclass
class StreamSPRBase(AgentAsyncInterface):
    """Shared async scaffold for streaming SPR methods (QRC-SPR and StreamQ-SPR)."""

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
            traj_buffer=SPRTrajectoryBuffer.init(config.spr_prediction_depth, obs_dim),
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
    def init(
        cls,
        config: StreamSPRConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[QRCSPRBase, jax.Array]:
        """Initialize QRC-SPR online, auxiliary, and SPR networks, zero traces, and timers."""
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
            "perceive": TimedMethod.init(dummy_obs, raw_workload.get("perceive", 0)),
            "act": TimedMethod.init(zero_decision, raw_workload.get("act", 0)),
            "learn": TimedMethod.init(initial_payload, raw_workload.get("learn", 0)),
        }
        agent = cls(
            q_params=q_params,
            spr_state=spr_state,
            decision_count=jnp.int32(0),
            obs_stats=RunningStats.init((raw_obs_dim,)),
            reward_stats=RunningStats.init(()),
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
    def init(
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
            "perceive": TimedMethod.init(dummy_obs, raw_workload.get("perceive", 0)),
            "act": TimedMethod.init(zero_decision, raw_workload.get("act", 0)),
            "learn": TimedMethod.init(initial_payload, raw_workload.get("learn", 0)),
        }
        agent = cls(
            q_params=q_params,
            spr_state=spr_state,
            decision_count=jnp.int32(0),
            obs_stats=RunningStats.init((raw_obs_dim,)),
            reward_stats=RunningStats.init(()),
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
class AsyncQRCSPR(SingleThreaded, QRCSPRBase):
    """Single-threaded blocking QRC-SPR."""


@struct.dataclass
class AsyncStreamQSPR(SingleThreaded, StreamQSPRBase):
    """Single-threaded blocking StreamQ-SPR."""


@struct.dataclass
class SemiMDPQRCSPR(SemiMDP, AsyncQRCSPR):
    """Semi-MDP QRC-SPR discounting TD targets and Watkins traces by gamma**duration."""


@struct.dataclass
class SemiMDPStreamQSPR(SemiMDP, AsyncStreamQSPR):
    """Semi-MDP StreamQ-SPR discounting TD targets and ObGD traces by gamma**duration."""


@struct.dataclass
class UpdateObservingQRCSPR(ObserveUpdate, SemiMDPQRCSPR):
    """Semi-MDP QRC-SPR whose perceive appends streaming update-schedule features."""


@struct.dataclass
class UpdateObservingStreamQSPR(ObserveUpdate, SemiMDPStreamQSPR):
    """Semi-MDP StreamQ-SPR whose perceive appends streaming update-schedule features."""


__all__ = [
    "SPR_METRIC_NAMES",
    "AsyncQRCSPR",
    "AsyncStreamQSPR",
    "OnlineEncoder",
    "PredictorHead",
    "ProjectionHead",
    "QNetworkSPR",
    "QRCSPRBase",
    "RunningStats",
    "SPRState",
    "SPRTrajectoryBuffer",
    "SemiMDPQRCSPR",
    "SemiMDPStreamQSPR",
    "StreamQSPRBase",
    "StreamSPRBase",
    "StreamSPRConfig",
    "TransitionHead",
    "UpdateObservingQRCSPR",
    "UpdateObservingStreamQSPR",
    "cosine_similarity_loss",
    "ema_update",
    "orthogonal_component_against",
    "orthogonal_gradient_projection",
    "qrc_spr_learn_step",
    "sparse_init",
    "streamq_spr_learn_step",
    "update_momentum",
]
