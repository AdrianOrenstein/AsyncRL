from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar, NamedTuple

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from interfaces import (
    AgentAsyncInterface,
    EnvTransition,
    TimedMethod,
    accumulate_discounted_reward,
    replace_missed_interaction,
)
from interfaces.async_interface import _compose_designs

METRIC_NAMES = ("policy_loss", "value_loss", "entropy", "approx_kl")


def default_float() -> Any:
    """Return JAX's canonical float dtype."""
    return jax.dtypes.canonicalize_dtype(jnp.float64)


class SyncAgent(NamedTuple):
    """Synchronous reference agent bundle mirroring init_state, step, update, and metric_names."""

    init_state: Callable[..., Any]
    step: Callable[..., Any]
    update: Callable[..., Any]
    metric_names: tuple[str, ...]


@struct.dataclass
class NetworkConfig:
    """MLP or Young-and-Tian MinAtar CNN configuration for PPO actor and critic networks."""

    hiddens: tuple[int, ...] = (64, 64)
    act_fn: str = "tanh"
    kernel_scale: float = math.sqrt(2.0)
    pre_act_norm: bool = False
    ln_learnable: bool = False
    conv_image_shape: tuple[int, int, int] | None = None
    conv_features: int = 16
    conv_kernel_size: tuple[int, int] = (3, 3)
    conv_strides: tuple[int, int] = (1, 1)


@struct.dataclass
class PPOConfig:
    """Hyperparameters for synchronous and asynchronous PPO."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    rollout_steps: int = 128
    epochs: int = 4
    num_mini_batch: int = 4
    seq_len_in_minibatch: int = 1
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    vf_coef: float = 0.5
    gradient_clipping: bool = True
    max_grad_norm: float = 0.5
    shared_encoder: bool = False
    actor_head_init_scale: float = 0.01
    actor_network_config: NetworkConfig = struct.field(default_factory=NetworkConfig)
    critic_network_config: NetworkConfig = struct.field(default_factory=NetworkConfig)


def _mlp_forward(x: jax.Array, cfg: NetworkConfig) -> jax.Array:
    act = nn.tanh if cfg.act_fn == "tanh" else nn.relu
    kernel_init = orthogonal(cfg.kernel_scale)
    if cfg.conv_image_shape is not None:
        height, width, channels = cfg.conv_image_shape
        image_dim = height * width * channels
        batch_shape = x.shape[:-1]
        image = x[..., :image_dim].reshape((*batch_shape, height, width, channels))
        conv_out = nn.Conv(
            features=cfg.conv_features,
            kernel_size=cfg.conv_kernel_size,
            strides=cfg.conv_strides,
            padding="VALID",
            kernel_init=kernel_init,
            bias_init=nn.initializers.zeros,
        )(image)
        conv_flat = act(conv_out).reshape((*batch_shape, -1))
        extra_features = x[..., image_dim:]
        x = jnp.concatenate([conv_flat, extra_features], axis=-1) if extra_features.shape[-1] > 0 else conv_flat
    for size in cfg.hiddens:
        x = nn.Dense(size, kernel_init=kernel_init, bias_init=nn.initializers.zeros)(x)
        if cfg.pre_act_norm:
            x = nn.LayerNorm(use_scale=cfg.ln_learnable, use_bias=cfg.ln_learnable)(x)
        x = act(x)
    return x


class Actor(nn.Module):
    """Categorical policy (discrete) or diagonal-Gaussian policy (continuous)."""

    action_dim: int
    network_config: NetworkConfig
    kernel_init_last: Callable[..., Any] = orthogonal(0.01)
    cont: bool = False

    @nn.compact
    def __call__(self, x: jax.Array) -> distrax.Distribution:
        """Map observations to an action distribution."""
        features = _mlp_forward(x, self.network_config)
        actor_mean = nn.Dense(self.action_dim, kernel_init=self.kernel_init_last, bias_init=constant(0.0))(features)
        if self.cont:
            actor_logstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            return distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logstd))
        return distrax.Categorical(logits=actor_mean)


class PPOVCritic(nn.Module):
    """Value critic V(s)."""

    network_config: NetworkConfig
    kernel_init_last: Callable[..., Any] = orthogonal(1.0)

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Map observations to scalar state-value estimates."""
        features = _mlp_forward(x, self.network_config)
        critic = nn.Dense(1, kernel_init=self.kernel_init_last, bias_init=constant(0.0))(features)
        return jnp.squeeze(critic, axis=-1)


class SharedActorCritic(nn.Module):
    """Shared-trunk actor-critic network."""

    network_config: NetworkConfig
    action_dim: int
    cont: bool = False
    actor_head_init_scale: float = 0.01

    @nn.compact
    def __call__(self, x: jax.Array) -> tuple[distrax.Distribution, jax.Array]:
        """Map observations to (policy_distribution, state_value)."""
        features = _mlp_forward(x, self.network_config)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(self.actor_head_init_scale), bias_init=constant(0.0)
        )(features)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(features)
        if self.cont:
            actor_logstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            pi: distrax.Distribution = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logstd))
        else:
            pi = distrax.Categorical(logits=actor_mean)
        return pi, jnp.squeeze(value, axis=-1)


class ReplayBuffer:
    """Fixed-capacity circular PyTree rollout buffer."""

    def __init__(self, buffer_size: int, dummy_items: tuple[Any, ...]) -> None:
        """Store buffer capacity and prototype leaf shapes for initialize."""
        self.buffer_size = buffer_size
        self.dummy_items = dummy_items

    @partial(jax.jit, static_argnums=(0,))
    def initialize(self) -> tuple[int, bool, Any]:
        """Allocate zero-filled arrays matching dummy_items along the buffer_size axis."""
        buffers = jax.tree_util.tree_map(
            lambda x: jnp.zeros_like(jnp.repeat(jnp.expand_dims(x, 0), self.buffer_size, axis=0)),
            self.dummy_items,
        )
        return (0, False, buffers)

    @partial(jax.jit, static_argnums=(0,))
    def add(self, state: tuple[Any, Any, Any], *args: Any) -> tuple[Any, Any, Any]:
        """Write one transition tuple at location and wrap location modulo buffer_size."""
        location, full, buffers = state
        buffers = jax.tree_util.tree_map(lambda x, y: x.at[location].set(y), buffers, tuple(args))
        full = jnp.where(location + 1 >= self.buffer_size, True, full)
        location = (location + 1) % self.buffer_size
        return (location, full, buffers)


class Transition(NamedTuple):
    """Single PPO rollout transition stored in the fixed-length rollout buffer."""

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array
    terminated: jax.Array
    next_obs: jax.Array
    value: jax.Array
    log_prob: jax.Array


@struct.dataclass
class AgentState:
    """Synchronous PPO parameters, optimizer state, and rollout buffer."""

    agent_config: Any = struct.field(pytree_node=False)
    actor_train_state: TrainState
    critic_train_state: TrainState
    buffer_state: Any
    buffer: Any = struct.field(pytree_node=False)


def init_agent_state(
    agent_config: Any,
    action_dim: int,
    continuous: bool,
    obs_shape: tuple[int, ...],
    rng: jax.Array,
    extra_dummy_items: tuple[Any, ...] = (),
) -> tuple[AgentState, jax.Array]:
    """Initialize synchronous PPO actor, critic, optimizer, and rollout buffer state."""
    assert agent_config.rollout_steps % (agent_config.seq_len_in_minibatch * agent_config.num_mini_batch) == 0

    actor_net_config = agent_config.actor_network_config
    obs_dim = math.prod(obs_shape)
    init_x = jnp.zeros((1, obs_dim))

    def make_tx(lr: float) -> optax.GradientTransformation:
        if agent_config.gradient_clipping:
            return optax.chain(
                optax.clip_by_global_norm(agent_config.max_grad_norm),
                optax.adam(lr, eps=1e-5),
            )
        return optax.adam(lr, eps=1e-5)

    if getattr(agent_config, "shared_encoder", False):
        network = SharedActorCritic(
            network_config=actor_net_config,
            action_dim=action_dim,
            cont=continuous,
            actor_head_init_scale=getattr(agent_config, "actor_head_init_scale", 0.01),
        )
        rng, net_rng = jax.random.split(rng)
        actor_train_state = TrainState.create(
            apply_fn=network.apply,
            params=network.init(net_rng, init_x),
            tx=make_tx(agent_config.actor_lr),
        )
        critic_train_state = None
    else:
        actor_network = Actor(
            action_dim=action_dim,
            network_config=actor_net_config,
            cont=continuous,
        )
        critic_network = PPOVCritic(network_config=agent_config.critic_network_config)

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        actor_train_state = TrainState.create(
            apply_fn=actor_network.apply,
            params=actor_network.init(actor_rng, init_x),
            tx=make_tx(agent_config.actor_lr),
        )
        critic_train_state = TrainState.create(
            apply_fn=critic_network.apply,
            params=critic_network.init(critic_rng, init_x),
            tx=make_tx(agent_config.critic_lr),
        )

    action_dummy = (
        jnp.zeros((action_dim,), dtype=default_float()) if continuous else jnp.zeros((), dtype=jnp.int32)
    )
    dummy_items = Transition(
        obs=jnp.zeros((obs_dim,), dtype=default_float()),
        action=action_dummy,
        reward=jnp.zeros(()),
        done=jnp.zeros((), dtype=bool),
        terminated=jnp.zeros((), dtype=bool),
        next_obs=jnp.zeros((obs_dim,), dtype=default_float()),
        value=jnp.zeros(()),
        log_prob=jnp.zeros(()),
    )
    buf = ReplayBuffer(
        buffer_size=agent_config.rollout_steps, dummy_items=tuple(dummy_items) + tuple(extra_dummy_items)
    )

    agent_state = AgentState(
        agent_config=agent_config,
        actor_train_state=actor_train_state,
        critic_train_state=critic_train_state,
        buffer_state=buf.initialize(),
        buffer=buf,
    )
    return agent_state, rng


@jax.jit
def agent_step(agent_state: AgentState, obs: jnp.ndarray, t: int, rng: jax.Array):
    """Sample one PPO action alongside value and log-probability."""
    del t
    x = obs.astype(default_float()).reshape(1, -1)
    actor_ts = agent_state.actor_train_state
    if getattr(agent_state.agent_config, "shared_encoder", False):
        pi, value = actor_ts.apply_fn(actor_ts.params, x)
    else:
        pi = actor_ts.apply_fn(actor_ts.params, x)
        value = agent_state.critic_train_state.apply_fn(agent_state.critic_train_state.params, x)
    rng, rng_a = jax.random.split(rng)
    action = pi.sample(seed=rng_a)
    log_prob = pi.log_prob(action)
    return agent_state, action.squeeze(0), rng, (value.squeeze(0), log_prob.squeeze(0))


def critic_loss(critic_params, critic_fn, traj_batch, targets, clip_eps, vf_coef):
    """Compute clipped PPO value loss."""
    value = critic_fn(critic_params, traj_batch.obs)
    value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(-clip_eps, clip_eps)
    value_losses = jnp.square(value - targets)
    value_losses_clipped = jnp.square(value_pred_clipped - targets)
    value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
    return vf_coef * value_loss


def policy_loss(actor_params, actor_fn, traj_batch, gae, clip_eps, ent_coef):
    """Compute clipped PPO policy surrogate loss and entropy bonus."""
    pi = actor_fn(actor_params, traj_batch.obs)
    log_prob = pi.log_prob(traj_batch.action)
    log_ratio = log_prob - traj_batch.log_prob
    ratio = jnp.exp(log_ratio)
    approx_kl = ((ratio - 1) - log_ratio).mean()
    gae = (gae - gae.mean()) / (gae.std() + 1e-8)
    loss_actor1 = ratio * gae
    loss_actor2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * gae

    entropy = pi.entropy().mean()
    loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
    total_loss = loss_actor - ent_coef * entropy

    aux_info = {"approx_kl": approx_kl, "policy_loss": loss_actor, "entropy": entropy}
    return total_loss, aux_info


def actor_critic_loss(params, apply_fn, traj_batch, gae, targets, clip_eps, ent_coef, vf_coef):
    """Compute combined PPO actor-critic loss for shared-encoder networks."""
    pi, value = apply_fn(params, traj_batch.obs)
    total_loss, aux_info = policy_loss(params, lambda _p, _x: pi, traj_batch, gae, clip_eps, ent_coef)
    aux_info["value_loss"] = critic_loss(params, lambda _p, _x: value, traj_batch, targets, clip_eps, vf_coef)
    return total_loss + aux_info["value_loss"], aux_info


def calculate_gae(traj_batch, next_values, gamma, gae_lambda):
    """Compute GAE with truncation-correct bootstrapping."""

    def _get_advantages(gae, transition_and_next_value):
        transition, next_value = transition_and_next_value
        delta = transition.reward + gamma * next_value * (1 - transition.terminated) - transition.value
        gae = delta + gamma * gae_lambda * (1 - transition.done) * gae
        return gae, gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        jnp.zeros(()),
        (traj_batch, next_values),
        reverse=True,
        unroll=16,
    )
    return advantages, advantages + traj_batch.value


def calculate_semi_mdp_gae(
    trajectory_batch: Any,
    next_values: jax.Array,
    discount_factor: float | jax.Array,
    trace_decay: float | jax.Array,
    durations: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute generalized advantage estimates with per-transition discount_factor**duration."""

    def _accumulate_advantage(
        running_advantage: jax.Array,
        step_tuple: tuple[Any, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        transition, next_value, duration = step_tuple
        step_discount = jnp.float32(discount_factor) ** duration.astype(jnp.float32)
        temporal_difference_error = (
            transition.reward + step_discount * next_value * (1 - transition.terminated) - transition.value
        )
        running_advantage = (
            temporal_difference_error + step_discount * trace_decay * (1 - transition.done) * running_advantage
        )
        return running_advantage, running_advantage

    _, advantages = jax.lax.scan(
        _accumulate_advantage,
        jnp.zeros(()),
        (trajectory_batch, next_values, durations),
        reverse=True,
        unroll=16,
    )
    return advantages, advantages + trajectory_batch.value


def create_minibatches(config, batch, rng):
    """Reshape rollout batch into shuffled minibatches at the sequence level."""
    number_sequences = config.rollout_steps // config.seq_len_in_minibatch
    minibatch_size = config.rollout_steps // (config.seq_len_in_minibatch * config.num_mini_batch)
    batch = jax.tree_util.tree_map(
        lambda x: x.reshape((number_sequences, config.seq_len_in_minibatch) + x.shape[1:]), batch
    )
    rng, _rng = jax.random.split(rng)
    permutation = jax.random.permutation(_rng, number_sequences)
    shuffled_batch = jax.tree_util.tree_map(lambda x: jnp.take(x, permutation, axis=0), batch)
    batch = jax.tree_util.tree_map(
        lambda x: x.reshape((config.num_mini_batch, minibatch_size) + x.shape[1:]), shuffled_batch
    )
    return batch, rng


def append_transition(agent_state: AgentState, transition) -> tuple[Any, jax.Array]:
    """Append one transition to the PPO rollout buffer and return (buffer_state, rollout_full)."""
    obs, action, next_obs, reward, terminated, truncated, aux_vars, *extra = transition
    value, log_prob = aux_vars
    buffer_state = agent_state.buffer.add(
        agent_state.buffer_state,
        obs.astype(default_float()).reshape(-1),
        action,
        reward,
        terminated | truncated,
        terminated,
        next_obs.astype(default_float()).reshape(-1),
        value,
        log_prob,
        *extra,
    )
    location, _, _ = buffer_state
    return buffer_state, location == 0


def update_from_buffer(
    agent_state: AgentState, buffer_state: Any, rng: jax.Array, gae_fn=calculate_gae
) -> tuple[TrainState, TrainState, jax.Array, jax.Array]:
    """Run PPO epochs over a full rollout buffer and return (actor_ts, critic_ts, metrics, rng)."""
    config = agent_state.agent_config
    shared = getattr(config, "shared_encoder", False)
    _, _, buffers = buffer_state
    n_fields = len(Transition._fields)
    traj = Transition(*buffers[:n_fields])
    extra_buffers = buffers[n_fields:]

    actor_ts, critic_ts = agent_state.actor_train_state, agent_state.critic_train_state
    if shared:
        _, next_values = actor_ts.apply_fn(actor_ts.params, traj.next_obs)
    else:
        next_values = critic_ts.apply_fn(critic_ts.params, traj.next_obs)
    advantages, targets = gae_fn(traj, next_values, config.gamma, config.gae_lambda, *extra_buffers)

    def _batch_update(update_state, _):
        actor_ts, critic_ts, rng = update_state
        minibatches, rng = create_minibatches(config, (traj, advantages, targets), rng)

        def _update_minibatch(carry, batch_info):
            actor_ts, critic_ts = carry
            traj_mb, adv_mb, targets_mb = batch_info

            if shared:
                (_, aux_info), grads = jax.value_and_grad(actor_critic_loss, has_aux=True)(
                    actor_ts.params,
                    actor_ts.apply_fn,
                    traj_mb,
                    adv_mb,
                    targets_mb,
                    config.clip_eps,
                    config.entropy_coef,
                    config.vf_coef,
                )
                actor_ts = actor_ts.apply_gradients(grads=grads)
                return (actor_ts, critic_ts), aux_info

            (_, aux_info), actor_grads = jax.value_and_grad(policy_loss, has_aux=True)(
                actor_ts.params,
                actor_ts.apply_fn,
                traj_mb,
                adv_mb,
                config.clip_eps,
                config.entropy_coef,
            )
            actor_ts = actor_ts.apply_gradients(grads=actor_grads)

            value_loss, critic_grads = jax.value_and_grad(critic_loss)(
                critic_ts.params,
                critic_ts.apply_fn,
                traj_mb,
                targets_mb,
                config.clip_eps,
                config.vf_coef,
            )
            critic_ts = critic_ts.apply_gradients(grads=critic_grads)

            aux_info["value_loss"] = value_loss
            return (actor_ts, critic_ts), aux_info

        (actor_ts, critic_ts), aux_info = jax.lax.scan(_update_minibatch, (actor_ts, critic_ts), minibatches)
        return (actor_ts, critic_ts, rng), aux_info

    (actor_ts, critic_ts, rng), aux_info = jax.lax.scan(_batch_update, (actor_ts, critic_ts, rng), None, config.epochs)
    metrics = jnp.array(
        [
            aux_info["policy_loss"].mean(),
            aux_info["value_loss"].mean(),
            aux_info["entropy"].mean(),
            aux_info["approx_kl"].mean(),
        ]
    )
    return actor_ts, critic_ts, metrics, rng


def update_step(agent_state: AgentState, transition, t, rng, gae_fn=calculate_gae):
    """Append one transition and run a PPO update whenever the rollout buffer fills."""
    del t
    buffer_state, rollout_full = append_transition(agent_state, transition)

    def _do_update(args):
        actor_ts, critic_ts, rng = args
        state_in = agent_state.replace(actor_train_state=actor_ts, critic_train_state=critic_ts)
        return update_from_buffer(state_in, buffer_state, rng, gae_fn=gae_fn)

    def _no_update(args):
        actor_ts, critic_ts, rng = args
        return actor_ts, critic_ts, jnp.full((len(METRIC_NAMES),), jnp.nan), rng

    actor_ts, critic_ts, metrics, rng = jax.lax.cond(
        rollout_full,
        _do_update,
        _no_update,
        (agent_state.actor_train_state, agent_state.critic_train_state, rng),
    )

    new_agent_state = AgentState(
        agent_config=agent_state.agent_config,
        actor_train_state=actor_ts,
        critic_train_state=critic_ts,
        buffer_state=buffer_state,
        buffer=agent_state.buffer,
    )
    return new_agent_state, metrics, rng


PPOAgent = SyncAgent(init_agent_state, agent_step, jax.jit(update_step, static_argnames=("gae_fn",)), METRIC_NAMES)


@struct.dataclass
class PPOBase(AgentAsyncInterface):
    """PPO algorithm on AgentAsyncInterface, storing live network parameters inside the learn countdown."""

    metric_names: ClassVar[tuple[str, ...]] = METRIC_NAMES

    agent_config: Any = struct.field(pytree_node=False, kw_only=True)
    actor_train_state: TrainState = struct.field(kw_only=True)
    critic_train_state: TrainState | None = struct.field(kw_only=True)
    buffer_state: Any = struct.field(kw_only=True)
    buffer: Any = struct.field(pytree_node=False, kw_only=True)
    defer_update: bool = struct.field(pytree_node=False, kw_only=True, default=False)

    @property
    def ppo(self) -> AgentState:
        """Assemble the live AgentState from the learn countdown parameters, optimizer state, and rollout buffer."""
        actor_params, critic_params, actor_step, critic_step = self.timers["learn"].value
        actor_ts = self.actor_train_state.replace(params=actor_params, step=actor_step)
        critic_ts = (
            None
            if self.critic_train_state is None
            else self.critic_train_state.replace(params=critic_params, step=critic_step)
        )
        return AgentState(self.agent_config, actor_ts, critic_ts, self.buffer_state, self.buffer)

    @property
    def previous_value_and_log_prob(self) -> tuple[jax.Array, jax.Array]:
        """Value estimate and log-probability stored alongside previous_action."""
        return self.previous_decision[1]

    @classmethod
    def _extra_dummy_items(cls) -> tuple[jax.Array, ...]:
        return (jnp.ones((), dtype=jnp.int32),) if cls.use_semi_mdp else ()

    @classmethod
    def _update_period_from_config(cls, config: Any) -> int:
        return int(config.rollout_steps)

    def _update_period(self) -> int:
        return int(self.agent_config.rollout_steps)

    def _schedule_cursor(self) -> jax.Array:
        return self.buffer_state[0]

    def _gae_fn(self) -> Callable[..., tuple[jax.Array, jax.Array]]:
        return calculate_semi_mdp_gae if self.use_semi_mdp else calculate_gae

    @classmethod
    def _encoded_observation_shape(cls, agent_config: Any, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del agent_config
        return obs_shape

    @classmethod
    def init(
        cls,
        agent_config: Any,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        continuous: bool = False,
        *,
        designs: tuple[type[AgentAsyncInterface], ...] = (),
        **kwargs: Any,
    ) -> tuple[PPOBase, jax.Array]:
        """Initialize PPOBase (optionally composing designs) and its perceive, act, and learn timers."""
        if designs:
            return _compose_designs(cls, tuple(designs)).init(
                agent_config, action_dim, obs_shape, rng, continuous=continuous, **kwargs
            )
        encoded_shape = cls._encoded_observation_shape(agent_config, obs_shape)
        ppo_state, rng = init_agent_state(
            agent_config, action_dim, continuous, encoded_shape, rng, extra_dummy_items=cls._extra_dummy_items()
        )

        zero_agent_state = jnp.zeros(encoded_shape, dtype=jnp.float32)
        zero_action = jnp.zeros((action_dim,), dtype=jnp.float32) if continuous else jnp.zeros((), dtype=jnp.int32)
        zero_value_and_log_prob = (jnp.float32(0.0), jnp.float32(0.0))
        zero_decision = (zero_action, zero_value_and_log_prob)
        initial_params = (
            ppo_state.actor_train_state.params,
            None if ppo_state.critic_train_state is None else ppo_state.critic_train_state.params,
            ppo_state.actor_train_state.step,
            None if ppo_state.critic_train_state is None else ppo_state.critic_train_state.step,
        )
        # Keep only optimizer state on the learner train states so timers["learn"] delays params without copying Adam buffers.
        actor_opt_holder = ppo_state.actor_train_state.replace(params=None)
        critic_opt_holder = (
            None if ppo_state.critic_train_state is None else ppo_state.critic_train_state.replace(params=None)
        )

        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.init(zero_agent_state, raw_workload.get("perceive", 0)),
            "act": TimedMethod.init(zero_decision, raw_workload.get("act", 0)),
            "learn": TimedMethod.init(initial_params, raw_workload.get("learn", 0)),
        }

        agent = cls(
            agent_config=ppo_state.agent_config,
            actor_train_state=actor_opt_holder,
            critic_train_state=critic_opt_holder,
            buffer_state=ppo_state.buffer_state,
            buffer=ppo_state.buffer,
            timers=timers,
            previous_agent_state=zero_agent_state,
            previous_decision=zero_decision,
            **kwargs,
        )
        return agent, rng

    def _encode_observation(self, environment_observation: jax.Array) -> jax.Array:
        return jnp.asarray(environment_observation, dtype=jnp.float32)

    def _encode_next_observation(self, environment_observation: jax.Array) -> jax.Array:
        return self._encode_observation(environment_observation)

    def perceive(self, observation: jax.Array) -> tuple[PPOBase, jax.Array]:
        """Construct agent_state from the environment observation."""
        return self, self._encode_observation(observation)

    def act(
        self,
        agent_state: jax.Array,
        rng: jax.Array,
    ) -> tuple[PPOBase, tuple[jax.Array, tuple[jax.Array, jax.Array]], jax.Array]:
        """Sample an action and (value, log_prob) from the PPO policy."""
        _, action, rng, value_and_log_prob = agent_step(self.ppo, agent_state, jnp.int32(0), rng)
        return self, (action, value_and_log_prob), rng

    def learn(
        self,
        agent_state: jax.Array,
        observation: jax.Array,
        rng: jax.Array,
    ) -> tuple[PPOBase, jax.Array, jax.Array]:
        """Append one transition to the rollout buffer and update weights when the buffer fills."""
        encoded_next = self._encode_next_observation(observation)
        base_transition = (
            agent_state,
            self.previous_action,
            encoded_next,
            self.pending_reward,
            self.pending_terminated,
            self.pending_truncated,
            self.previous_value_and_log_prob,
        )
        transition = (*base_transition, self.pending_duration) if self.use_semi_mdp else base_transition
        buffer_state, rollout_full = append_transition(self.ppo, transition)
        updated = self.replace(buffer_state=buffer_state)
        nan_metrics = self._empty_metrics()
        if self.defer_update:
            timer = updated.timers["learn"]
            next_ticks = jnp.where(rollout_full, jnp.maximum(jnp.int32(0), timer.default_ticks), timer.ticks_left)
            next_active = jnp.where(rollout_full, jnp.bool_(False), timer.active)
            next_discarded = jnp.where(rollout_full, jnp.bool_(False), timer.discarded)
            agent = updated._set_timer(
                "learn", timer.replace(ticks_left=next_ticks, active=next_active, discarded=next_discarded)
            ).replace(has_previous=jnp.where(rollout_full, jnp.bool_(False), updated.has_previous))
            return agent, nan_metrics, rng

        def _do_update(carry: tuple[PPOBase, jax.Array]) -> tuple[PPOBase, jax.Array, jax.Array]:
            target, key = carry
            actor_ts, critic_ts, metrics, key = update_from_buffer(
                target.ppo, target.buffer_state, key, gae_fn=target._gae_fn()
            )
            new_params = (
                actor_ts.params,
                None if critic_ts is None else critic_ts.params,
                actor_ts.step,
                None if critic_ts is None else critic_ts.step,
            )
            timer = target.timers["learn"].start(new_params)
            return (
                target._set_timer("learn", timer).replace(
                    actor_train_state=actor_ts.replace(params=None),
                    critic_train_state=None if critic_ts is None else critic_ts.replace(params=None),
                    has_previous=jnp.bool_(False),
                ),
                metrics,
                key,
            )

        return jax.lax.cond(
            rollout_full,
            _do_update,
            lambda unchanged: (unchanged[0], nan_metrics, unchanged[1]),
            (updated, rng),
        )

    def run_deferred_update(self, rng: jax.Array) -> tuple[PPOBase, jax.Array, jax.Array]:
        """Run PPO epochs on the completed rollout buffer and populate learn.pending."""
        actor_ts, critic_ts, metrics, rng = update_from_buffer(
            self.ppo, self.buffer_state, rng, gae_fn=self._gae_fn()
        )
        updated_params = (
            actor_ts.params,
            None if critic_ts is None else critic_ts.params,
            actor_ts.step,
            None if critic_ts is None else critic_ts.step,
        )
        timer = self.timers["learn"]
        delay_weights = (timer.ticks_left > 0) | getattr(self, "update_pending", jnp.bool_(False))
        next_value = jax.lax.cond(delay_weights, lambda _: timer.value, lambda _: updated_params, None)
        return (
            self._set_timer("learn", timer.replace(value=next_value, pending=updated_params)).replace(
                actor_train_state=actor_ts.replace(params=None),
                critic_train_state=None if critic_ts is None else critic_ts.replace(params=None),
            ),
            metrics,
            rng,
        )

    def _tick_pricing_calls(
        self,
        sample_observation: jax.Array,
        rng: jax.Array,
    ) -> dict[str, tuple[Callable[..., Any], tuple[Any, ...]]]:
        _, sample_agent_state = self.perceive(sample_observation)
        base_transition = (
            sample_agent_state,
            self.previous_action,
            sample_agent_state,
            jnp.float32(0.0),
            jnp.bool_(False),
            jnp.bool_(False),
            self.previous_value_and_log_prob,
        )
        sample_transition = (*base_transition, jnp.int32(1)) if self.use_semi_mdp else base_transition
        advantage_fn = self._gae_fn()

        def _update_call(ppo_state: AgentState, transition: Any, key: jax.Array) -> Any:
            return update_step(ppo_state, transition, jnp.int32(0), key, gae_fn=advantage_fn)

        return {
            "perceive": (type(self)._encode_observation, (self, sample_observation)),
            "act": (agent_step, (self.ppo, sample_agent_state, jnp.int32(0), rng)),
            "learn": (_update_call, (self.ppo, sample_transition, rng)),
        }


__all__ = [
    "METRIC_NAMES",
    "AgentAsyncInterface",
    "AgentState",
    "EnvTransition",
    "NetworkConfig",
    "PPOAgent",
    "PPOBase",
    "PPOConfig",
    "ReplayBuffer",
    "Transition",
    "accumulate_discounted_reward",
    "actor_critic_loss",
    "agent_step",
    "append_transition",
    "calculate_gae",
    "calculate_semi_mdp_gae",
    "create_minibatches",
    "critic_loss",
    "init_agent_state",
    "policy_loss",
    "replace_missed_interaction",
    "update_from_buffer",
    "update_step",
]
