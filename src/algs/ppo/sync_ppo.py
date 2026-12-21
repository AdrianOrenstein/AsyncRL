import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState
from src.algorithms.agent import Agent
from src.networks.ppo_networks import (
    Actor,
    PPOVCritic,
    SharedActorCritic,
    SimBaPPOActor,
    SimBaPPOCritic,
)
from src.utils.replay_buffer import ReplayBuffer
from src.utils.running_stats import default_float

METRIC_NAMES = ("policy_loss", "value_loss", "entropy", "approx_kl")


class Transition(NamedTuple):
    """Single PPO rollout transition stored in the fixed-length rollout buffer."""

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array  # terminated or truncated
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
    buffer_state: Any  # (location, full, buffers)
    buffer: Any = struct.field(pytree_node=False)  # ReplayBuffer


def init_agent_state(
    agent_config, action_dim: int, continuous: bool, obs_shape: tuple, rng: jax.Array, extra_dummy_items=()
):
    assert agent_config.rollout_steps % (agent_config.seq_len_in_minibatch * agent_config.num_mini_batch) == 0

    actor_net_config = agent_config.actor_network_config
    # the rollout path flattens obs (agent_step, add), so init must too
    obs_dim = math.prod(obs_shape)
    init_x = jnp.zeros((1, obs_dim))

    def make_tx(lr):
        if agent_config.gradient_clipping:
            return optax.chain(
                optax.clip_by_global_norm(agent_config.max_grad_norm),
                optax.adam(lr, eps=1e-5),
            )
        return optax.adam(lr, eps=1e-5)

    if getattr(agent_config, "shared_encoder", False):
        # one trunk + two heads in a single train state
        simba = getattr(actor_net_config, "net_arch", "mlp") == "simba"
        network = SharedActorCritic(
            network_config=actor_net_config,
            action_dim=action_dim,
            cont=continuous,
            actor_head_init_scale=getattr(agent_config, "actor_head_init_scale", 1.0e-6 if simba else 0.01),
        )
        rng, net_rng = jax.random.split(rng)
        actor_train_state = TrainState.create(
            apply_fn=network.apply,
            params=network.init(net_rng, init_x),
            tx=make_tx(agent_config.actor_lr),
        )
        critic_train_state = None
    else:
        if getattr(actor_net_config, "net_arch", "mlp") == "simba":
            initial_std = getattr(agent_config, "initial_std", 0.5)
            actor_network = SimBaPPOActor(
                network_config=actor_net_config,
                action_dim=action_dim,
                cont=continuous,
                head_init_scale=getattr(agent_config, "actor_head_init_scale", 1.0e-6),
                std_shift=math.log(math.exp(initial_std) - 1),
            )
        else:
            actor_network = Actor(
                action_dim=action_dim,
                network_config=actor_net_config,
                cont=continuous,
            )
        critic_net_config = agent_config.critic_network_config
        if getattr(critic_net_config, "net_arch", "mlp") == "simba":
            critic_network = SimBaPPOCritic(network_config=critic_net_config)
        else:
            critic_network = PPOVCritic(network_config=critic_net_config)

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
    value = critic_fn(critic_params, traj_batch.obs)
    value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(-clip_eps, clip_eps)
    value_losses = jnp.square(value - targets)
    value_losses_clipped = jnp.square(value_pred_clipped - targets)
    value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
    return vf_coef * value_loss


def policy_loss(actor_params, actor_fn, traj_batch, gae, clip_eps, ent_coef):
    pi = actor_fn(actor_params, traj_batch.obs)
    log_prob = pi.log_prob(traj_batch.action)
    log_ratio = log_prob - traj_batch.log_prob
    ratio = jnp.exp(log_ratio)
    approx_kl = ((ratio - 1) - log_ratio).mean()
    gae = (gae - gae.mean()) / (gae.std() + 1e-8)
    loss_actor1 = ratio * gae
    loss_actor2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * gae

    entropy = pi.entropy().mean()

    loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
    loss_actor = loss_actor.mean()

    total_loss = loss_actor - ent_coef * entropy

    aux_info = {"approx_kl": approx_kl, "policy_loss": loss_actor, "entropy": entropy}
    return total_loss, aux_info


def actor_critic_loss(params, apply_fn, traj_batch, gae, targets, clip_eps, ent_coef, vf_coef):
    # for shared encoder between actor and critic
    pi, value = apply_fn(params, traj_batch.obs)
    total_loss, aux_info = policy_loss(params, lambda _p, _x: pi, traj_batch, gae, clip_eps, ent_coef)
    aux_info["value_loss"] = critic_loss(params, lambda _p, _x: value, traj_batch, targets, clip_eps, vf_coef)
    return total_loss + aux_info["value_loss"], aux_info


def calculate_gae(traj_batch, next_values, gamma, gae_lambda):
    """GAE with truncation-correct bootstrapping.

    delta_t = reward_t + gamma * V(true_next_obs_t) * (1 - terminated_t) - value_t
    GAE_t = delta_t + gamma * lambda * (1 - done_t) * GAE_{t+1}

    Termination zeroes the bootstrap; truncation bootstraps from the true next
    observation.
    """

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


def create_minibatches(config, batch, rng):
    """Reshape rollout batch into shuffled minibatches at the sequence level.

    Converts (rollout_steps, ...) to (num_minibatches, minibatch_size, seq_len, ...)
    with seq_len_in_minibatch=1 for plain PPO.
    """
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


PPOAgent = Agent(init_agent_state, agent_step, jax.jit(update_step, static_argnames=("gae_fn",)), METRIC_NAMES)
