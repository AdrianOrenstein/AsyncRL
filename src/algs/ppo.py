"""Synchronous, asynchronous, Semi-MDP, update-observing, and multi-scenario PPO."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import struct
from flax.training.train_state import TrainState
from interfaces import AgentAsyncInterface
from sim.sim import EnvObservation, EnvTransition, TimedMethod, timed_method
from src.algorithms.agent import Agent as JaxRefAgent
from src.networks.ppo_networks import (
    Actor,
    PPOVCritic,
    SharedActorCritic,
    SimBaPPOActor,
    SimBaPPOCritic,
)
from src.utils.replay_buffer import ReplayBuffer
from src.utils.running_stats import default_float

from algs.agent_designs import (
    MultiThreadedPerceiveAndUpdate,
    ObserveUpdate,
    SemiMDP,
    SingleThreaded,
    SingleThreadedNonBlocking,
    SingleThreadedNonBlockingDrop,
    SingleThreadedRescheduled,
    SingleThreadedStaleObs,
    accumulate_discounted_reward,
    replace_missed_interaction,
)

METRIC_NAMES = ("policy_loss", "value_loss", "entropy", "approx_kl")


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


PPOAgent = JaxRefAgent(init_agent_state, agent_step, jax.jit(update_step, static_argnames=("gae_fn",)), METRIC_NAMES)


@struct.dataclass
class PPOBase(AgentAsyncInterface):
    """PPO algorithm hooks on AgentAsyncInterface, independent of any execution schedule."""

    metric_names: ClassVar[tuple[str, ...]] = METRIC_NAMES

    ppo: AgentState = struct.field(kw_only=True)
    advantage_fn: Callable[..., tuple[jax.Array, jax.Array]] = struct.field(
        pytree_node=False, kw_only=True, default=calculate_gae
    )
    include_duration: bool = struct.field(pytree_node=False, kw_only=True, default=False)
    defer_update: bool = struct.field(pytree_node=False, kw_only=True, default=False)

    @property
    def previous_value_and_log_prob(self) -> tuple[jax.Array, jax.Array]:
        """Value estimate and log-probability stored alongside previous_action."""
        return self.previous_decision[1]

    @classmethod
    def _extra_dummy_items(cls) -> tuple[jax.Array, ...]:
        return ()

    @classmethod
    def _encoded_observation_shape(cls, agent_config: Any, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del agent_config
        return obs_shape

    @classmethod
    def init(
        cls,
        agent_config: Any,
        action_dim: int,
        continuous: bool,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[PPOBase, jax.Array]:
        """Initialize PPOBase (or any schedule subclass) and its perceive, act, and background_plan timers."""
        encoded_shape = cls._encoded_observation_shape(agent_config, obs_shape)
        ppo_state, rng = init_agent_state(
            agent_config, action_dim, continuous, encoded_shape, rng, extra_dummy_items=cls._extra_dummy_items()
        )

        zero_agent_state = jnp.zeros(encoded_shape, dtype=jnp.float32)
        zero_action = jnp.zeros((action_dim,), dtype=jnp.float32) if continuous else jnp.zeros((), dtype=jnp.int32)
        zero_value_and_log_prob = (jnp.float32(0.0), jnp.float32(0.0))
        zero_decision = (zero_action, zero_value_and_log_prob)
        initial_weights = (ppo_state.actor_train_state, ppo_state.critic_train_state)

        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.init(zero_agent_state, raw_workload.get("perceive", 0)),
            "act": TimedMethod.init(zero_decision, raw_workload.get("act", 0)),
            "background_plan": TimedMethod.init(initial_weights, raw_workload.get("background_plan", 0)),
        }

        agent = cls(
            ppo=ppo_state,
            timers=timers,
            previous_agent_state=zero_agent_state,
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
        return jnp.full((len(METRIC_NAMES),), jnp.nan)

    def _empty_plan_metrics(self) -> jax.Array:
        return jnp.full((len(METRIC_NAMES),), jnp.nan)

    def _encode_observation(self, environment_observation: jax.Array) -> jax.Array:
        return jnp.asarray(environment_observation, dtype=jnp.float32)

    def _encode_next_observation(self, environment_observation: jax.Array) -> jax.Array:
        return self._encode_observation(environment_observation)

    @timed_method
    def perceive(self, observation: EnvObservation) -> tuple[PPOBase, jax.Array]:
        """Construct agent_state from the environment observation."""
        return self, self._encode_observation(observation.observation)

    @timed_method
    def act(
        self,
        agent_state: jax.Array,
        rng: jax.Array,
    ) -> tuple[PPOBase, tuple[jax.Array, tuple[jax.Array, jax.Array]], jax.Array]:
        """Sample an action and (value, log_prob) from the PPO policy."""
        next_ppo, action, rng, value_and_log_prob = agent_step(self.ppo, agent_state, jnp.int32(0), rng)
        return self.replace(ppo=next_ppo), (action, value_and_log_prob), rng

    def _install_background_plan(self) -> PPOBase:
        actor_train_state, critic_train_state = self.background_plan.value
        promoted_ppo = self.ppo.replace(
            actor_train_state=actor_train_state,
            critic_train_state=critic_train_state,
        )
        return self.replace(ppo=promoted_ppo)

    def _commit_transition(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[PPOBase, jax.Array, jax.Array, jax.Array]:
        """Append one completed transition to the PPO buffer and start background_plan when full."""
        nan_metrics = self._empty_plan_metrics()
        encoded_next = self._encode_next_observation(observation.observation)
        base_transition = (
            self.previous_agent_state,
            self.previous_action,
            encoded_next,
            self.pending_reward,
            self.pending_terminated,
            self.pending_truncated,
            self.previous_value_and_log_prob,
        )
        transition = (*base_transition, self.pending_duration) if self.include_duration else base_transition
        if self.defer_update:
            buffer_state, rollout_full = append_transition(self.ppo, transition)
            current_weights = (self.ppo.actor_train_state, self.ppo.critic_train_state)
            next_ppo = self.ppo.replace(buffer_state=buffer_state)

            def _start_timer_only(target: PPOBase) -> PPOBase:
                started = target.replace(ppo=next_ppo).background_plan.start(current_weights)
                return started.replace(has_previous=jnp.bool_(False))

            def _append_only(target: PPOBase) -> PPOBase:
                return target.replace(ppo=next_ppo)

            agent = jax.lax.cond(rollout_full, _start_timer_only, _append_only, self)
            return agent, nan_metrics, nan_metrics, rng

        updated_ppo, metrics, rng = update_step(
            self.ppo, transition, jnp.int32(0), rng, gae_fn=self.advantage_fn
        )
        rollout_full = updated_ppo.buffer_state[0] == 0
        updated_weights = (updated_ppo.actor_train_state, updated_ppo.critic_train_state)

        def _on_rollout_full(target: PPOBase) -> PPOBase:
            started = target.background_plan.start(updated_weights)
            delay_weights = started.background_plan.ticks_left > 0
            live_ppo = jax.lax.cond(
                delay_weights,
                lambda _: target.ppo.replace(buffer_state=updated_ppo.buffer_state),
                lambda _: updated_ppo,
                None,
            )
            return started.replace(ppo=live_ppo, has_previous=jnp.bool_(False))

        def _on_append_only(target: PPOBase) -> PPOBase:
            return target.replace(ppo=target.ppo.replace(buffer_state=updated_ppo.buffer_state))

        agent = jax.lax.cond(rollout_full, _on_rollout_full, _on_append_only, self)
        plan_metrics = jnp.where(rollout_full, metrics, nan_metrics)
        return agent, nan_metrics, plan_metrics, rng

    def run_deferred_update(self, rng: jax.Array) -> tuple[PPOBase, jax.Array, jax.Array]:
        """Run PPO epochs on the completed rollout buffer and populate background_plan.pending."""
        actor_ts, critic_ts, metrics, rng = update_from_buffer(
            self.ppo, self.ppo.buffer_state, rng, gae_fn=self.advantage_fn
        )
        updated_weights = (actor_ts, critic_ts)
        updated_timer = self.timers["background_plan"].replace(pending=updated_weights)
        agent = self.replace(timers={**self.timers, "background_plan": updated_timer})
        delay_weights = (updated_timer.ticks_left > 0) | getattr(self, "update_pending", jnp.bool_(False))
        installed_ppo = self.ppo.replace(actor_train_state=actor_ts, critic_train_state=critic_ts)
        agent = jax.lax.cond(
            delay_weights,
            lambda item: item,
            lambda item: item.replace(ppo=installed_ppo),
            agent,
        )
        return agent, metrics, rng

    def estimate_ticks(
        self,
        sample_observation: EnvObservation,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> PPOBase:
        """Price perceive, act, and background_plan via XLA and store them as timer defaults."""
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
        sample_transition = (*base_transition, jnp.int32(1)) if self.include_duration else base_transition
        advantage_fn = self.advantage_fn

        def _update_call(ppo_state: AgentState, transition: Any, key: jax.Array) -> Any:
            return update_step(ppo_state, transition, jnp.int32(0), key, gae_fn=advantage_fn)

        named_calls = {
            "perceive": (type(self)._encode_observation, (self, sample_observation.observation)),
            "act": (agent_step, (self.ppo, sample_agent_state, jnp.int32(0), rng)),
            "background_plan": (_update_call, (self.ppo, sample_transition, rng)),
        }
        relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
        updated_timers = {
            name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
            for name, timer in self.timers.items()
        }
        return self.replace(timers=updated_timers, stage_ticks={})


@struct.dataclass
class AsyncPPO(SingleThreaded, PPOBase):
    """Single-threaded blocking PPO combining SingleThreaded with PPOBase."""


@struct.dataclass
class SingleThreadedStaleObsPPO(SingleThreadedStaleObs, PPOBase):
    """Single-threaded blocking PPO that uses the most recent observation once idle after an update."""


@struct.dataclass
class SingleThreadedNonBlockingDropPPO(SingleThreadedNonBlockingDrop, PPOBase):
    """Single-threaded non-blocking PPO that starts updates like blocking and cancels on new observations."""


@struct.dataclass
class SingleThreadedNonBlockingPPO(SingleThreadedNonBlocking, PPOBase):
    """Single-threaded non-blocking PPO (pauses background_plan while inference steps)."""


@struct.dataclass
class SingleThreadedRescheduledPPO(SingleThreadedRescheduled, PPOBase):
    """Single-threaded non-blocking PPO (cancels partial background_plan and reschedules after inference)."""

    @classmethod
    def init(
        cls,
        agent_config: Any,
        action_dim: int,
        continuous: bool,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SingleThreadedRescheduledPPO, jax.Array]:
        """Initialize SingleThreadedRescheduledPPO with initial weights in deferred_update."""
        base_agent, rng = super().init(agent_config, action_dim, continuous, obs_shape, rng, **kwargs)
        initial_weights = (base_agent.ppo.actor_train_state, base_agent.ppo.critic_train_state)
        return base_agent.replace(
            discard_count=jnp.int32(0),
            reschedule_pending=jnp.bool_(False),
            deferred_update=initial_weights,
        ), rng


@struct.dataclass
class MultiThreadedPPO(MultiThreadedPerceiveAndUpdate, PPOBase):
    """Multi-threaded PPO combining MultiThreadedPerceiveAndUpdate with PPOBase."""


@struct.dataclass
class SemiMDPPPO(SemiMDP, AsyncPPO):
    """Asynchronous Semi-MDP PPO storing elapsed environment steps per transition."""

    @staticmethod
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

    advantage_fn: Callable[..., tuple[jax.Array, jax.Array]] = struct.field(
        pytree_node=False, kw_only=True, default=calculate_semi_mdp_gae
    )
    include_duration: bool = struct.field(pytree_node=False, kw_only=True, default=True)

    @classmethod
    def _extra_dummy_items(cls) -> tuple[jax.Array, ...]:
        return (jnp.ones((), dtype=jnp.int32),)


@struct.dataclass
class UpdateObservingPPO(ObserveUpdate, SemiMDPPPO):
    """Semi-MDP PPO whose perceive reads its own rollout buffer slot to observe upcoming updates."""

    @classmethod
    def _update_period_from_config(cls, config: Any) -> int:
        return int(config.rollout_steps)

    def _update_period(self) -> int:
        return int(self.ppo.agent_config.rollout_steps)

    def _schedule_cursor(self) -> jax.Array:
        return self.ppo.buffer_state[0]


__all__ = [
    "METRIC_NAMES",
    "AgentAsyncInterface",
    "AgentState",
    "AsyncPPO",
    "EnvObservation",
    "EnvTransition",
    "MultiThreadedPPO",
    "PPOAgent",
    "PPOBase",
    "SemiMDPPPO",
    "SingleThreadedNonBlockingDropPPO",
    "SingleThreadedNonBlockingPPO",
    "SingleThreadedRescheduledPPO",
    "SingleThreadedStaleObsPPO",
    "Transition",
    "UpdateObservingPPO",
    "accumulate_discounted_reward",
    "actor_critic_loss",
    "agent_step",
    "append_transition",
    "calculate_gae",
    "create_minibatches",
    "critic_loss",
    "init_agent_state",
    "policy_loss",
    "replace_missed_interaction",
    "update_from_buffer",
    "update_step",
]
