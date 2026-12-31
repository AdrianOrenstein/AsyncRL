"""Discrete PPO-Clip (Schulman et al., 2017), one full rollout per update.

Value clipping and minibatch advantage normalization follow PureJaxRL's
purejaxrl/ppo.py (31756b1). The runner controls when updates occur.
"""

from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .actor_critic import ActorCritic
from .rollout_buffer import RolloutBuffer, RolloutStep


class PPOState(NamedTuple):
    network: ActorCritic
    opt_state: optax.OptState
    num_updates: jax.Array  # Completed PPO phases, not minibatch steps.


class PPOBatch(NamedTuple):
    """One fixed-shape minibatch. Only valid rows contribute to training."""

    steps: RolloutStep
    advantages: jax.Array
    targets: jax.Array
    valid: jax.Array


def ppo_loss(
    network: ActorCritic, batch: PPOBatch, *, clip_eps: float, vf_coef: float, ent_coef: float
) -> jax.Array:
    """Score each choice with the UPDATE mask that was in effect at collection."""
    steps = batch.steps
    log_prob, value, entropy = jax.vmap(network.evaluate)(
        steps.obs, steps.action, steps.can_update
    )

    mean = jnp.mean(batch.advantages, where=batch.valid)
    std = jnp.std(batch.advantages, where=batch.valid)
    advantages = (batch.advantages - mean) / (std + 1e-8)
    ratio = jnp.exp(log_prob - steps.log_prob)
    clipped_ratio = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    policy_loss = -jnp.minimum(ratio * advantages, clipped_ratio * advantages)

    # Clip the change from the rollout value, not the regression target.
    clipped_value = steps.value + jnp.clip(value - steps.value, -clip_eps, clip_eps)
    error = jnp.square(value - batch.targets)
    clipped_error = jnp.square(clipped_value - batch.targets)
    value_loss = 0.5 * jnp.maximum(error, clipped_error)

    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
    return jnp.mean(loss, where=batch.valid)


class UpdatePPO(eqx.Module):
    """Use the same PPO update for fixed and learned schedules.

    blocking: Only environment actions. The runner schedules updates.
    a_plus_1: Choice A requests an update without a new environment action.
    2a:       Choice A + a requests environment action a and an update.
    """

    num_env_actions: int
    variant: Literal["blocking", "a_plus_1", "2a"] = "a_plus_1"
    hidden_dim: int = 64
    update_epochs: int = 4
    num_minibatches: int = 4
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    optimizer: optax.GradientTransformation = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(2.5e-4, eps=1e-5),
    )

    def init(self, obs_dim: int, *, key: jax.Array) -> PPOState:
        if self.update_epochs <= 0 or self.num_minibatches <= 0:
            raise ValueError("update_epochs and num_minibatches must be positive")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be between 0 and 1")
        if self.clip_eps <= 0:
            raise ValueError("clip_eps must be positive")

        network = ActorCritic(
            obs_dim, self.num_env_actions, self.variant, key=key, hidden_dim=self.hidden_dim
        )
        opt_state = self.optimizer.init(eqx.filter(network, eqx.is_inexact_array))
        return PPOState(network, opt_state, jnp.int32(0))

    def act(
        self, state: PPOState, obs: jax.Array, *, can_update: bool, key: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return the choice, its log probability, and the rollout value."""
        return state.network.sample(obs, can_update, key=key)

    @property
    def min_rollout_size(self) -> int:
        """Advantage normalization needs at least two decisions per minibatch."""
        return 2 * self.num_minibatches

    def should_update(self, choice: jax.Array, *, ready: bool) -> jax.Array:
        """The runner checks min_rollout_size and, for blocking, the fixed schedule."""
        if self.variant == "blocking":
            return ready
        return ready & (choice >= self.num_env_actions)

    def _update_minibatch(self, state: PPOState, minibatch: PPOBatch) -> tuple[PPOState, jax.Array]:
        loss, grads = eqx.filter_value_and_grad(ppo_loss)(
            state.network, minibatch,
            clip_eps=self.clip_eps, vf_coef=self.vf_coef, ent_coef=self.ent_coef,
        )
        updates, opt_state = self.optimizer.update(grads, state.opt_state, state.network)
        network = eqx.apply_updates(state.network, updates)
        return state._replace(network=network, opt_state=opt_state), loss

    def update(
        self, state: PPOState, rollout: RolloutBuffer, last_value: jax.Array, *, key: jax.Array
    ) -> tuple[PPOState, RolloutBuffer, jax.Array]:
        """Train on every retained decision once per epoch, then clear the rollout."""
        size = eqx.error_if(rollout.size, rollout.size < self.min_rollout_size, "Rollout too short")
        advantages, targets = rollout.compute_gae(last_value, self.gae_lambda)

        # Deal rows round-robin so minibatch sizes differ by at most one.
        count = self.num_minibatches
        width = (rollout.capacity + count - 1) // count
        slots = jnp.arange(width * count).reshape(width, count).T
        valid = slots < size

        def run_epoch(state, epoch_key):
            shuffled = jax.random.permutation(epoch_key, rollout.capacity)
            keep = jnp.flatnonzero(rollout.valid_mask[shuffled], size=rollout.capacity)
            order = shuffled[keep]
            # Pad with a valid decision, never a stale row. The loss ignores padding.
            indices = order[jnp.where(valid, slots, 0)]
            steps = jax.tree.map(lambda column: column[indices], rollout.data)
            batches = PPOBatch(steps, advantages[indices], targets[indices], valid)
            state, losses = jax.lax.scan(self._update_minibatch, state, batches)
            return state, jnp.average(losses, weights=valid.sum(axis=1))

        epoch_keys = jax.random.split(key, self.update_epochs)
        state, losses = jax.lax.scan(run_epoch, state, epoch_keys)
        state = state._replace(num_updates=state.num_updates + 1)
        return state, rollout.clear(), losses.mean()
