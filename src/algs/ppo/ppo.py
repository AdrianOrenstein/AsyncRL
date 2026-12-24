from __future__ import annotations

import contextlib
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import optax
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import linen as nn
from flax import struct
from flax.training.train_state import TrainState
from interfaces.sync_interface import Agent


def _any_across_axes(flag: jax.Array) -> jax.Array:
    """Reduce a boolean predicate across active _seed and _ratio vmap axes when present."""
    for axis_name in ("_seed", "_ratio"):
        with contextlib.suppress(NameError):
            flag = jax.lax.pmax(flag, axis_name)
    return flag


class ActorCritic(nn.Module):
    """Actor-critic network with policy feature encoder, policy head, and value critic."""

    action_dim: int

    def setup(self) -> None:
        """Create the policy feature encoder, policy head, and value network."""
        hidden_init = nn.initializers.orthogonal(jnp.sqrt(2.0))
        self.encoder = nn.Sequential(
            [
                nn.Dense(64, kernel_init=hidden_init),
                nn.tanh,
                nn.Dense(64, kernel_init=hidden_init),
                nn.tanh,
            ]
        )
        self.actor = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01))
        self.critic = nn.Sequential(
            [
                nn.Dense(64, kernel_init=hidden_init),
                nn.tanh,
                nn.Dense(64, kernel_init=hidden_init),
                nn.tanh,
                nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0)),
            ]
        )

    def construct_features(self, obs: jax.Array) -> jax.Array:
        """Encode obs into hidden representation features."""
        return self.encoder(obs)

    def policy(self, features: jax.Array) -> jax.Array:
        """Compute unnormalized action logits from hidden features."""
        return self.actor(features)

    def value_estimate(self, obs: jax.Array) -> jax.Array:
        """Compute scalar state-value estimates from obs."""
        return self.critic(obs).squeeze(-1)

    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return policy logits and scalar state-value estimates for obs."""
        return self.policy(self.construct_features(obs)), self.value_estimate(obs)


@struct.dataclass
class PPO(Agent):
    """Stock-standard Proximal Policy Optimization agent."""

    metric_names: ClassVar[tuple[str, ...]] = ("policy_loss", "value_loss", "entropy", "approx_kl")

    architecture: ActorCritic = struct.field(pytree_node=False)
    train_state: TrainState
    buffer: dict[str, jax.Array] = struct.field(repr=False)
    cursor: jax.Array = struct.field(repr=False)

    gamma: float = struct.field(pytree_node=False, default=0.99)
    gae_lambda: float = struct.field(pytree_node=False, default=0.95)
    rollout_steps: int = struct.field(pytree_node=False, default=64)
    epochs: int = struct.field(pytree_node=False, default=4)
    num_mini_batch: int = struct.field(pytree_node=False, default=4)
    clip_eps: float = struct.field(pytree_node=False, default=0.2)
    entropy_coef: float = struct.field(pytree_node=False, default=0.01)
    vf_coef: float = struct.field(pytree_node=False, default=0.5)

    perceive_ticks: jax.Array = struct.field(default_factory=lambda: jnp.int32(0))
    act_ticks: jax.Array = struct.field(default_factory=lambda: jnp.int32(0))
    learn_ticks: jax.Array = struct.field(default_factory=lambda: jnp.int32(0))

    @classmethod
    def _buffer_prototype(cls, flat_obs: jax.Array) -> dict[str, jax.Array]:
        return {
            "obs": flat_obs,
            "action": jnp.int32(0),
            "log_prob": jnp.float32(0.0),
            "reward": jnp.float32(0.0),
            "done": jnp.bool_(False),
            "truncated": jnp.bool_(False),
            "next_obs": flat_obs,
        }

    @classmethod
    def init(
        cls,
        action_dim: int,
        obs: jax.Array,
        rng_key: jax.Array,
        *,
        lr: float = 3e-4,
        max_grad_norm: float = 0.5,
        rollout_steps: int = 64,
        perceive_ticks: int | jax.Array = 0,
        act_ticks: int | jax.Array = 0,
        learn_ticks: int | jax.Array = 0,
        **hyperparams: Any,
    ) -> PPO:
        """Initialize ActorCritic, Adam optimizer, rollout buffer, and optional stage delays.

        Args:
            action_dim: Number of discrete actions.
            obs: Prototype environment observation array.
            rng_key: JAX PRNG key for network initialization and action sampling.
            lr: Adam learning rate.
            max_grad_norm: Global gradient norm clip threshold applied separately to actor and critic.
            rollout_steps: Number of transitions collected per PPO update.
            perceive_ticks: Ticks spent constructing features per decision.
            act_ticks: Ticks spent sampling an action per decision.
            learn_ticks: Ticks spent updating network parameters when the rollout buffer fills.
            **hyperparams: Optional overrides for PPO scalar hyperparameters.

        Returns:
            Initialized PPO PyTree instance.
        """
        flat_obs = jnp.asarray(obs, dtype=jnp.float32).reshape(-1)
        next_rng_key, init_rng_key = jax.random.split(rng_key)
        architecture = ActorCritic(action_dim=action_dim)
        params = architecture.init(init_rng_key, flat_obs)

        def _branch_tx() -> optax.GradientTransformation:
            return optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(lr, eps=1e-5))

        def _branch_label(path: tuple[Any, ...], _leaf: Any) -> str:
            return "critic" if any(getattr(key, "key", None) == "critic" for key in path) else "actor"

        tx = optax.multi_transform(
            {"actor": _branch_tx(), "critic": _branch_tx()},
            jax.tree_util.tree_map_with_path(_branch_label, params),
        )
        train_state = TrainState.create(apply_fn=architecture.apply, params=params, tx=tx)
        prototype = cls._buffer_prototype(flat_obs)
        buffer = jax.tree.map(lambda leaf: jnp.zeros((rollout_steps, *leaf.shape), leaf.dtype), prototype)
        return cls(
            architecture=architecture,
            train_state=train_state,
            buffer=buffer,
            cursor=jnp.int32(0),
            rollout_steps=rollout_steps,
            perceive_ticks=jnp.int32(perceive_ticks),
            act_ticks=jnp.int32(act_ticks),
            learn_ticks=jnp.int32(learn_ticks),
            rng_key=next_rng_key,
            **hyperparams,
        )

    def estimate_delays(self, obs: jax.Array) -> tuple[dict[str, int], dict[str, int]]:
        """Price perceive, act, and update delays in ticks from compiled XLA fused kernel counts.

        Args:
            obs: Sample environment observation matching the runtime observation shape.

        Returns:
            Tuple of (delay_kwargs, raw_fused_kernel_counts) dictionaries.
        """
        _, sample_state = self.perceive(obs)
        agent_cls = type(self)
        named_calls = {
            "perceive": (agent_cls.perceive, (self, obs)),
            "act": (agent_cls.act, (self, sample_state)),
            "learn": (agent_cls.update, (self, self.buffer)),
        }
        relative_ticks, raw_kernels = estimate_annotation_ticks(named_calls, metric="kernels")
        delay_kwargs = {
            "perceive_ticks": relative_ticks["perceive"],
            "act_ticks": relative_ticks["act"],
            "learn_ticks": relative_ticks["learn"],
        }
        return delay_kwargs, raw_kernels

    def _format_obs(self, obs: jax.Array) -> jax.Array:
        return jnp.asarray(obs, dtype=jnp.float32).reshape(-1)

    def perceive(self, obs: jax.Array) -> tuple[PPO, dict[str, jax.Array]]:
        """Construct hidden representation features from obs."""
        flat_obs = self._format_obs(obs)
        features = self.architecture.bind(self.train_state.params).construct_features(flat_obs)
        return self, {"obs": flat_obs, "hidden_representation": features}

    def act(self, agent_state: dict[str, jax.Array]) -> tuple[PPO, tuple[jax.Array, jax.Array]]:
        """Sample a categorical action and its log-probability from hidden representation features."""
        next_rng_key, act_rng_key = jax.random.split(self.rng_key)
        logits = self.architecture.bind(self.train_state.params).policy(agent_state["hidden_representation"])
        action = jax.random.categorical(act_rng_key, logits)
        return self.replace(rng_key=next_rng_key), (action, jax.nn.log_softmax(logits)[action])

    def _discounts(self, batch: dict[str, jax.Array]) -> jax.Array:
        return jnp.broadcast_to(jnp.float32(self.gamma), batch["reward"].shape)

    def update(self, batch: dict[str, jax.Array]) -> tuple[PPO, jax.Array]:
        """Compute GAE advantages on batch and apply clipped PPO updates across epochs and minibatches."""
        bound = self.architecture.bind(self.train_state.params)
        old_values = bound.value_estimate(batch["obs"])
        next_values = bound.value_estimate(batch["next_obs"])
        discounts = self._discounts(batch)
        truncated = batch.get("truncated", jnp.zeros_like(batch["done"]))

        def _scan_gae(running_gae: jax.Array, transition: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            terminated = transition["done"] & (~transition["truncated"])
            not_terminated = jnp.float32(1.0) - terminated.astype(jnp.float32)
            not_done = jnp.float32(1.0) - transition["done"].astype(jnp.float32)
            td_error = (
                transition["reward"]
                + transition["discount"] * transition["next_value"] * not_terminated
                - transition["value"]
            )
            next_gae = td_error + transition["discount"] * jnp.float32(self.gae_lambda) * not_done * running_gae
            return next_gae, next_gae

        gae_inputs = {
            **batch,
            "truncated": truncated,
            "value": old_values,
            "next_value": next_values,
            "discount": discounts,
        }
        _, advantages = jax.lax.scan(_scan_gae, jnp.float32(0.0), gae_inputs, reverse=True)

        batch_size = int(batch["obs"].shape[0])
        num_mini_batch = min(self.num_mini_batch, batch_size)
        minibatch_size = batch_size // num_mini_batch
        next_rng_key, permutation_rng_key = jax.random.split(self.rng_key)
        epoch_keys = jax.random.split(permutation_rng_key, self.epochs)
        permutations = jax.vmap(lambda key: jax.random.permutation(key, batch_size))(epoch_keys)
        minibatches = jax.tree.map(
            lambda array: array[permutations].reshape((-1, minibatch_size, *array.shape[1:])),
            {**batch, "old_value": old_values, "advantage": advantages, "target": advantages + old_values},
        )

        def _update_minibatch(
            minibatch_train_state: TrainState,
            minibatch: dict[str, jax.Array],
        ) -> tuple[TrainState, jax.Array]:
            raw_advantages = minibatch["advantage"]
            normalized_advantages = (raw_advantages - raw_advantages.mean()) / (
                raw_advantages.std() + jnp.float32(1e-8)
            )

            def loss_fn(params: Any) -> tuple[jax.Array, jax.Array]:
                logits, values = self.architecture.bind(params)(minibatch["obs"])
                all_log_probs = jax.nn.log_softmax(logits)
                log_probs = all_log_probs[jnp.arange(minibatch["obs"].shape[0]), minibatch["action"]]
                log_ratio = log_probs - minibatch["log_prob"]
                ratio = jnp.exp(log_ratio)
                clipped = jnp.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * normalized_advantages
                policy_loss = -jnp.minimum(ratio * normalized_advantages, clipped).mean()
                values_clipped = minibatch["old_value"] + jnp.clip(
                    values - minibatch["old_value"], -self.clip_eps, self.clip_eps
                )
                value_losses = jnp.square(values - minibatch["target"])
                value_losses_clipped = jnp.square(values_clipped - minibatch["target"])
                value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                entropy = -jnp.sum(jnp.exp(all_log_probs) * all_log_probs, axis=-1).mean()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                total_loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy
                return total_loss, jnp.stack((policy_loss, value_loss, entropy, approx_kl))

            (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(minibatch_train_state.params)
            return minibatch_train_state.apply_gradients(grads=grads), metrics

        next_train_state, minibatch_metrics = jax.lax.scan(_update_minibatch, self.train_state, minibatches)
        return self.replace(train_state=next_train_state, rng_key=next_rng_key), minibatch_metrics.mean(axis=0)

    def _record_decision(self, obs: jax.Array) -> tuple[PPO, jax.Array]:
        """Perceive obs, sample an action, and write (obs, action, log_prob) at the current buffer index."""
        agent, agent_state = self.perceive(obs)
        agent, (action, log_prob) = agent.act(agent_state)
        buffer_index = agent.cursor % jnp.int32(agent.rollout_steps)
        decision = {"obs": agent_state["obs"], "action": action, "log_prob": log_prob}
        next_buffer = agent.buffer | {
            name: agent.buffer[name].at[buffer_index].set(value) for name, value in decision.items()
        }
        return agent.replace(buffer=next_buffer), action

    def _store_transition(
        self,
        obs: jax.Array,
        reward: Any,
        done: Any,
        info: dict[str, Any] | None = None,
    ) -> PPO:
        """Write (reward, done, truncated, next_obs) into the current buffer index and increment cursor."""
        previous_index = self.cursor % jnp.int32(self.rollout_steps)
        next_cursor = self.cursor + jnp.int32(1)
        truncated = jnp.bool_(False if info is None else info.get("truncated", False))
        next_obs_raw = obs if (info is None or "true_next_obs" not in info) else info["true_next_obs"]
        agent = self.replace(cursor=next_cursor)
        outcome = {
            "reward": jnp.float32(reward),
            "done": jnp.bool_(done),
            "truncated": truncated,
            "next_obs": agent._format_obs(next_obs_raw),
        }
        next_buffer = agent.buffer | {
            name: agent.buffer[name].at[previous_index].set(value) for name, value in outcome.items()
        }
        return agent.replace(buffer=next_buffer)

    def step(
        self,
        obs: jax.Array,
        reward: Any = None,
        done: Any = False,
        info: dict[str, Any] | None = None,
    ) -> tuple[PPO, jax.Array, dict[str, Any]]:
        """Run one standard PPO step, summing stage delays into dt without checking obs_ready or act_ready.

        Args:
            obs: Latest observation returned by the environment.
            reward: Latest reward returned by the environment (None on initial action selection).
            done: Episode termination or truncation flag.
            info: Optional environment info dictionary.

        Returns:
            Tuple of updated PPO agent, chosen action, and metadata dictionary carrying dt and learn metrics.
        """
        empty_metrics = jnp.full((len(self.metric_names),), jnp.nan, dtype=jnp.float32)
        inference_dt = jnp.maximum(jnp.int32(1), jnp.int32(self.perceive_ticks) + jnp.int32(self.act_ticks))

        if reward is None:
            agent, action = self._record_decision(obs)
            return agent, action, {"dt": inference_dt, "learn": empty_metrics}

        # Commit the completed transition to the rollout buffer and update when the buffer fills.
        agent = self._store_transition(obs, reward, done, info)
        should_update = (agent.cursor % jnp.int32(agent.rollout_steps)) == jnp.int32(0)

        def _apply_update(target: PPO) -> tuple[PPO, jax.Array]:
            updated_target, metrics = target.update(target.buffer)
            selected_agent = jax.tree.map(lambda u, c: jnp.where(should_update, u, c), updated_target, target)
            selected_metrics = jnp.where(should_update, metrics, empty_metrics)
            return selected_agent, selected_metrics

        agent, learn_metrics = jax.lax.cond(
            _any_across_axes(should_update),
            _apply_update,
            lambda collecting: (collecting, empty_metrics),
            agent,
        )

        # Perceive and act for the next decision, adding learn_ticks to dt whenever an update ran.
        agent, action = agent._record_decision(obs)
        dt = inference_dt + jnp.where(should_update, jnp.int32(agent.learn_ticks), jnp.int32(0))
        return agent, action, {"dt": dt, "learn": learn_metrics}
