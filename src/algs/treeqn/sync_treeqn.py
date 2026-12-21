"""Synchronous TreeQN/TreeAC config, Flax modules, rollout buffer, and n-step update helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState

TREEQN_METRIC_NAMES = ("value_loss", "reward_loss", "state_loss")


@dataclass(frozen=True)
class TreeQNConfig:
    """Hyperparameters mirroring TreeQN conf/default.yaml for vector environments."""

    # Depth of differentiable tree planning.
    tree_depth: int = 2

    # Dimension of latent state embeddings.
    embedding_dim: int = 64

    # Action-conditioned transition architecture ("matrix" or "two_layer").
    transition_fun_name: Literal["matrix", "two_layer"] = "two_layer"

    # Activation used inside the transition model ("tanh" or "relu").
    transition_nonlin: Literal["tanh", "relu"] = "tanh"

    # L2-normalize latent embeddings after encoding and each transition (useful for image encoders; False for vector obs).
    normalise_state: bool = False

    # Add incoming latent state to transition output when transition_fun_name is "matrix".
    residual_transition: bool = True

    # Predict per-action rewards along tree edges.
    predict_rewards: bool = True

    # Value aggregation operator in tree_backup ("max", "logsumexp", or "softmax").
    value_aggregation: Literal["max", "logsumexp", "softmax"] = "softmax"

    # Discount factor and TD(lambda) backup mixing parameter.
    gamma: float = 0.99
    td_lambda: float = 0.8

    # Number of transitions collected per n-step update.
    nsteps: int = 8

    # Auxiliary loss weights matching TreeQN Learner.
    rew_loss_coef: float = 1.0
    st_loss_coef: float = 0.0

    # Optimizer and target-network settings.
    optimizer: Literal["rmsprop", "adam"] = "rmsprop"
    lr: float = 1e-3
    lr_decay_updates: int = 0
    rmsprop_decay: float = 0.99
    rmsprop_eps: float = 1e-5
    max_grad_norm: float = 5.0
    target_update_interval: int = 25

    # Linear epsilon-greedy exploration schedule over environment decisions.
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 8_000

    # Optional actor-critic mode (False selects n-step Q-learning as in conf/default.yaml).
    use_actor_critic: bool = False
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    normalize_advantages: bool = False

    # Optional online observation normalization and discounted-return reward scaling.
    normalize_obs: bool = False
    scale_reward: bool = False


def _l2_normalise(values: jax.Array) -> jax.Array:
    """L2-normalize embeddings along the final feature axis with numerical epsilon."""
    norm = jnp.sqrt(jnp.sum(jnp.square(values), axis=-1, keepdims=True) + 1e-8)
    return values / norm


class MLPRewardFn(nn.Module):
    """Action-conditioned reward head mirroring treeqn/models/transitions.py."""

    num_actions: int
    hidden_dim: int = 64

    @nn.compact
    def __call__(self, latent: jax.Array) -> jax.Array:
        """Predict scalar one-step rewards for every action from latent embeddings."""
        hidden = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nn.initializers.zeros,
        )(latent)
        hidden = nn.relu(hidden)
        return nn.Dense(
            self.num_actions,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.zeros,
        )(hidden)


class TreeTransition(nn.Module):
    """Action-conditioned latent transition mirroring build_transition_fn and tree_transitioning."""

    embedding_dim: int
    num_actions: int
    transition_fun_name: Literal["matrix", "two_layer"] = "two_layer"
    transition_nonlin: Literal["tanh", "relu"] = "tanh"
    residual_transition: bool = True
    normalise_state: bool = True

    @nn.compact
    def __call__(self, latent: jax.Array) -> jax.Array:
        """Transition latent states [batch, embedding_dim] -> [batch, num_actions, embedding_dim]."""
        nonlin = nn.tanh if self.transition_nonlin == "tanh" else nn.relu
        if self.transition_fun_name == "matrix":
            weights = self.param(
                "transition_matrix",
                nn.initializers.xavier_normal(),
                (self.embedding_dim, self.embedding_dim, self.num_actions),
            )
            next_latent = nonlin(jnp.einsum("ij,jab->iba", latent, weights))
            if self.residual_transition:
                next_latent = latent[:, None, :] + next_latent
        elif self.transition_fun_name == "two_layer":
            hidden = nonlin(nn.Dense(self.embedding_dim)(latent))
            residual_base = (latent + hidden)[:, None, :]
            weights = self.param(
                "transition_matrix_2",
                nn.initializers.xavier_normal(),
                (self.embedding_dim, self.embedding_dim, self.num_actions),
            )
            delta = nonlin(jnp.einsum("ij,jab->iba", latent, weights))
            next_latent = residual_base + delta
        else:
            raise ValueError(f"Unsupported transition_fun_name: {self.transition_fun_name!r}")

        if self.normalise_state:
            next_latent = _l2_normalise(next_latent)
        return next_latent


class TreeQNPolicy(nn.Module):
    """Flax TreeQN policy preserving embed_obs, tree_planning, tree_backup, and planning."""

    num_actions: int
    config: TreeQNConfig

    def setup(self) -> None:
        """Construct encoder, value head, transition model, and reward predictor."""
        cfg = self.config
        self.enc_fc1 = nn.Dense(
            cfg.embedding_dim,
            kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nn.initializers.zeros,
        )
        self.enc_fc2 = nn.Dense(
            cfg.embedding_dim,
            kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nn.initializers.zeros,
        )
        self.value_fn = nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.zeros,
        )
        if cfg.use_actor_critic:
            self.ac_value_fn = nn.Dense(
                1,
                kernel_init=nn.initializers.orthogonal(1.0),
                bias_init=nn.initializers.zeros,
            )
        self.transition = TreeTransition(
            embedding_dim=cfg.embedding_dim,
            num_actions=self.num_actions,
            transition_fun_name=cfg.transition_fun_name,
            transition_nonlin=cfg.transition_nonlin,
            residual_transition=cfg.residual_transition,
            normalise_state=cfg.normalise_state,
        )
        if cfg.predict_rewards:
            self.tree_reward_fun = MLPRewardFn(num_actions=self.num_actions)

    def embed_obs(self, observation: jax.Array) -> jax.Array:
        """Encode observation [batch, obs_dim] into L2-normalized latent embeddings."""
        flat = observation.reshape((observation.shape[0], -1))
        latent = nn.relu(self.enc_fc1(flat))
        latent = nn.relu(self.enc_fc2(latent))
        if self.config.normalise_state:
            latent = _l2_normalise(latent)
        return latent

    def tree_transitioning(self, latent: jax.Array) -> jax.Array:
        """Expand every latent node across all discrete actions."""
        return self.transition(latent)

    def tree_planning(self, root_latent: jax.Array) -> dict[str, list[jax.Array]]:
        """Unroll the differentiable latent tree for config.tree_depth steps."""
        cfg = self.config
        latent = root_latent
        embeddings: list[jax.Array] = [latent]
        values: list[jax.Array] = [self.value_fn(latent)]
        rewards: list[jax.Array] = []

        for _ in range(cfg.tree_depth):
            if cfg.predict_rewards:
                edge_rewards = self.tree_reward_fun(latent).reshape((-1, 1))
                rewards.append(edge_rewards)
            else:
                rewards.append(jnp.zeros((latent.shape[0] * self.num_actions, 1), dtype=jnp.float32))
            latent = self.tree_transitioning(latent).reshape((-1, cfg.embedding_dim))
            embeddings.append(latent)
            values.append(self.value_fn(latent))

        return {"embeddings": embeddings, "values": values, "rewards": rewards}

    def tree_backup(self, tree_result: dict[str, list[jax.Array]], batch_size: int) -> jax.Array:
        """Compute TD(lambda) backups from leaves to root, returning Q-values [batch, num_actions]."""
        cfg = self.config
        backup_values = tree_result["values"][-1]

        for depth_from_leaf in range(1, cfg.tree_depth + 1):
            one_step_backup = tree_result["rewards"][-depth_from_leaf] + cfg.gamma * backup_values
            if depth_from_leaf < cfg.tree_depth:
                grouped = one_step_backup.reshape((batch_size, -1, self.num_actions))
                if cfg.value_aggregation == "max":
                    aggregated = jnp.max(grouped, axis=2)
                elif cfg.value_aggregation == "logsumexp":
                    aggregated = jax.scipy.special.logsumexp(grouped, axis=2)
                elif cfg.value_aggregation == "softmax":
                    weights = jax.nn.softmax(grouped, axis=2)
                    aggregated = jnp.sum(grouped * weights, axis=2)
                else:
                    raise ValueError(f"Unknown value_aggregation: {cfg.value_aggregation!r}")
                node_values = tree_result["values"][-depth_from_leaf - 1]
                backup_values = (1.0 - cfg.td_lambda) * node_values + cfg.td_lambda * aggregated.reshape((-1, 1))
            else:
                backup_values = one_step_backup

        return backup_values.reshape((batch_size, self.num_actions))

    def planning(self, root_latent: jax.Array) -> tuple[jax.Array, dict[str, list[jax.Array]]]:
        """Run tree_planning followed by tree_backup to produce root Q-values and tree tensors."""
        tree_result = self.tree_planning(root_latent)
        q_values = self.tree_backup(tree_result, root_latent.shape[0])
        return q_values, tree_result

    def __call__(self, observation: jax.Array) -> tuple[jax.Array, jax.Array, dict[str, list[jax.Array]]]:
        """Encode observation, plan to tree_depth, and return (Q, V, tree_result)."""
        latent = self.embed_obs(observation)
        q_values, tree_result = self.planning(latent)
        values = self.ac_value_fn(latent).squeeze(-1) if self.config.use_actor_critic else jnp.max(q_values, axis=-1)
        return q_values, values, tree_result


def discount_with_dones(
    rewards: jax.Array,
    dones: jax.Array,
    bootstrap_value: jax.Array,
    gamma: float,
    durations: jax.Array | None = None,
) -> jax.Array:
    """Compute n-step discounted returns mirroring treeqn/utils/treeqn_utils.py."""
    if durations is None:
        step_gammas = jnp.full_like(rewards, jnp.float32(gamma))
    else:
        step_gammas = jnp.float32(gamma) ** durations.astype(jnp.float32)

    def _scan_back(
        running_return: jax.Array, step_data: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        reward, done, step_gamma = step_data
        running_return = reward + step_gamma * running_return * (1.0 - done.astype(jnp.float32))
        return running_return, running_return

    _, returns = jax.lax.scan(_scan_back, bootstrap_value, (rewards, dones, step_gammas), reverse=True)
    return returns


def build_sequences(
    values: jax.Array,
    dones: jax.Array,
    depth: int,
    offset: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Build [nsteps, depth, ...] sliding target windows masked after episode termination."""
    nsteps = values.shape[0]
    pad_len = depth + offset
    value_pad = [(0, pad_len)] + [(0, 0)] * (values.ndim - 1)
    padded_values = jnp.pad(values, value_pad, constant_values=0)
    padded_dones = jnp.pad(dones.astype(jnp.bool_), (0, pad_len), constant_values=True)
    in_bounds = jnp.pad(jnp.ones((nsteps,), dtype=jnp.bool_), (0, pad_len), constant_values=False)

    def _window(start_idx: jax.Array) -> tuple[jax.Array, jax.Array]:
        indices = start_idx + offset + jnp.arange(depth)
        seq_vals = padded_values[indices]
        seq_valid = in_bounds[indices]
        # Mask entries after any earlier step in the window terminated an episode.
        prior_dones = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), padded_dones[indices[:-1]]])
        alive = ~jnp.cumsum(prior_dones.astype(jnp.int32)).astype(jnp.bool_)
        mask = seq_valid & alive
        return seq_vals, mask

    seq_values, seq_masks = jax.vmap(_window)(jnp.arange(nsteps))
    return seq_values, seq_masks


def get_paths(
    tree_levels: list[jax.Array],
    action_sequences: jax.Array,
    num_actions: int,
) -> list[jax.Array]:
    """Index tree predictions along each taken action sequence of length tree_depth."""
    batch_size = action_sequences.shape[0]
    action_indices = jnp.zeros((batch_size,), dtype=jnp.int32)
    selected: list[jax.Array] = []

    for depth_idx, level_tensor in enumerate(tree_levels):
        action_indices = action_indices * num_actions + action_sequences[:, depth_idx]
        stride = level_tensor.shape[0] // batch_size
        batch_offsets = jnp.arange(batch_size, dtype=jnp.int32) * stride
        selected.append(level_tensor[batch_offsets + action_indices])

    return selected


@struct.dataclass
class TreeQNRolloutBuffer:
    """Fixed-length n-step trajectory buffer stored inside the TreeQN agent PyTree."""

    observations: jax.Array
    next_observations: jax.Array
    actions: jax.Array
    rewards: jax.Array
    terminated: jax.Array
    done: jax.Array
    durations: jax.Array
    cursor: jax.Array

    @classmethod
    def create(cls, nsteps: int, obs_dim: int) -> TreeQNRolloutBuffer:
        """Allocate an empty n-step rollout buffer."""
        return cls(
            observations=jnp.zeros((nsteps, obs_dim), dtype=jnp.float32),
            next_observations=jnp.zeros((nsteps, obs_dim), dtype=jnp.float32),
            actions=jnp.zeros((nsteps,), dtype=jnp.int32),
            rewards=jnp.zeros((nsteps,), dtype=jnp.float32),
            terminated=jnp.zeros((nsteps,), dtype=jnp.bool_),
            done=jnp.zeros((nsteps,), dtype=jnp.bool_),
            durations=jnp.ones((nsteps,), dtype=jnp.int32),
            cursor=jnp.int32(0),
        )

    def append(
        self,
        observation: jax.Array,
        next_observation: jax.Array,
        action: jax.Array,
        reward: jax.Array,
        terminated: jax.Array,
        done: jax.Array,
        duration: jax.Array | int = 1,
    ) -> tuple[TreeQNRolloutBuffer, jax.Array]:
        """Insert one transition and return (updated_buffer, is_full)."""
        idx = self.cursor
        next_cursor = idx + jnp.int32(1)
        is_full = next_cursor == self.observations.shape[0]
        updated = self.replace(
            observations=self.observations.at[idx].set(observation.reshape((-1,))),
            next_observations=self.next_observations.at[idx].set(next_observation.reshape((-1,))),
            actions=self.actions.at[idx].set(jnp.int32(action)),
            rewards=self.rewards.at[idx].set(jnp.float32(reward)),
            terminated=self.terminated.at[idx].set(jnp.bool_(terminated)),
            done=self.done.at[idx].set(jnp.bool_(done)),
            durations=self.durations.at[idx].set(jnp.maximum(jnp.int32(duration), jnp.int32(1))),
            cursor=jnp.where(is_full, jnp.int32(0), next_cursor),
        )
        return updated, is_full


def treeqn_update_step(
    train_state: TrainState,
    target_params: Any,
    buffer: TreeQNRolloutBuffer,
    config: TreeQNConfig,
    num_actions: int,
    use_semi_mdp: bool = False,
) -> tuple[TrainState, Any, jax.Array]:
    """Run one n-step TreeQN gradient update mirroring treeqn/nstep_learn.py."""
    last_next_obs = buffer.next_observations[-1:]
    # Mirror treeqn/nstep_learn.py: actor-critic bootstraps from online params, Q-learning from target_params.
    bootstrap_params = train_state.params if config.use_actor_critic else target_params
    _, last_value_arr, _ = train_state.apply_fn(bootstrap_params, last_next_obs)
    bootstrap_value = jnp.where(buffer.done[-1], jnp.float32(0.0), last_value_arr[0])
    returns = discount_with_dones(
        buffer.rewards,
        buffer.done,
        bootstrap_value,
        config.gamma,
        durations=buffer.durations if use_semi_mdp else None,
    )

    action_seqs, seq_mask = build_sequences(buffer.actions, buffer.done, config.tree_depth, offset=0)
    reward_seqs, _ = build_sequences(buffer.rewards, buffer.done, config.tree_depth, offset=0)
    seq_mask_f = seq_mask.astype(jnp.float32)

    def _loss_fn(params: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        q_values, state_values, tree_result = train_state.apply_fn(params, buffer.observations)
        batch_indices = jnp.arange(buffer.observations.shape[0])

        if config.use_actor_critic:
            advantages = jax.lax.stop_gradient(returns - state_values)
            if config.normalize_advantages:
                advantages = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + jnp.float32(1e-8))
            log_probs = jax.nn.log_softmax(q_values, axis=-1)
            probs = jax.nn.softmax(q_values, axis=-1)
            taken_log_probs = log_probs[batch_indices, buffer.actions]
            pg_loss = -jnp.mean(taken_log_probs * advantages)
            vf_loss = jnp.mean(jnp.square(state_values - returns))
            entropy = -jnp.mean(jnp.sum(probs * log_probs, axis=-1))
            total_loss = pg_loss + config.vf_coef * vf_loss - config.ent_coef * entropy
            value_loss = vf_loss
        else:
            q_taken = q_values[batch_indices, buffer.actions]
            value_loss = jnp.mean(jnp.square(q_taken - returns))
            total_loss = value_loss

        reward_loss = jnp.float32(0.0)
        if config.predict_rewards and config.rew_loss_coef > 0.0:
            taken_rewards = jnp.concatenate(get_paths(tree_result["rewards"], action_seqs, num_actions), axis=1)
            rew_sq = jnp.square(taken_rewards - reward_seqs) * seq_mask_f
            reward_loss = jnp.sum(rew_sq) / jnp.maximum(jnp.sum(seq_mask_f), 1.0)
            total_loss = total_loss + config.rew_loss_coef * reward_loss

        state_loss = jnp.float32(0.0)
        if config.st_loss_coef > 0.0 and config.tree_depth > 0:
            root_embeddings = jax.lax.stop_gradient(tree_result["embeddings"][0])
            target_embeds, st_mask = build_sequences(root_embeddings, buffer.done, config.tree_depth, offset=1)
            taken_embeds = jnp.stack(get_paths(tree_result["embeddings"][1:], action_seqs, num_actions), axis=1)
            st_mask_f = st_mask.astype(jnp.float32)[:, :, None]
            state_loss = jnp.sum(jnp.square(taken_embeds - target_embeds) * st_mask_f) / jnp.maximum(
                jnp.sum(st_mask_f) * root_embeddings.shape[-1], 1.0
            )
            total_loss = total_loss + config.st_loss_coef * state_loss

        return total_loss, (value_loss, reward_loss, state_loss)

    (_, (value_loss, reward_loss, state_loss)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
    updated_train_state = train_state.apply_gradients(grads=grads)

    sync_target = (updated_train_state.step % jnp.int32(config.target_update_interval)) == 0
    next_target_params = jax.lax.cond(
        sync_target,
        lambda _: updated_train_state.params,
        lambda _: target_params,
        None,
    )
    metrics = jnp.asarray([value_loss, reward_loss, state_loss], dtype=jnp.float32)
    return updated_train_state, next_target_params, metrics


__all__ = [
    "TREEQN_METRIC_NAMES",
    "MLPRewardFn",
    "TreeQNConfig",
    "TreeQNPolicy",
    "TreeQNRolloutBuffer",
    "TreeTransition",
    "build_sequences",
    "discount_with_dones",
    "get_paths",
    "treeqn_update_step",
]
