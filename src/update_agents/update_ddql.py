"""Deep Double Q-learning with separate networks (DN-DDQL, arXiv:2507.00275)."""

from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .q_network import QNetwork
from .replay_buffer import ReplayBuffer, Transition


class DDQLState(NamedTuple):
    online_networks: tuple[QNetwork, QNetwork]
    target_networks: tuple[QNetwork, QNetwork]
    opt_state: optax.OptState
    num_updates: jax.Array


def td_loss(
    online: QNetwork,
    target_selector: QNetwork,
    target_evaluator: QNetwork,
    batch: Transition,
) -> jax.Array:
    """One estimator's target selects the action; the other target evaluates it."""
    rows = jnp.arange(batch.action.shape[0])
    chosen_q = jax.vmap(online)(batch.obs)[rows, batch.action]

    next_actions = jnp.argmax(jax.vmap(target_selector)(batch.next_obs), axis=-1)
    next_q = jax.vmap(target_evaluator)(batch.next_obs)[rows, next_actions]
    td_target = batch.reward + batch.discount * next_q
    return jnp.mean((chosen_q - jax.lax.stop_gradient(td_target)) ** 2)


def ddql_loss(
    online_networks: tuple[QNetwork, QNetwork],
    target_networks: tuple[QNetwork, QNetwork],
    batch1: Transition,
    batch2: Transition,
) -> jax.Array:
    """Update both estimators simultaneously using reciprocal targets."""
    online1, online2 = online_networks
    target1, target2 = target_networks
    loss1 = td_loss(online1, target1, target2, batch1)
    loss2 = td_loss(online2, target2, target1, batch2)
    return loss1 + loss2


class UpdateDDQL(eqx.Module):
    """Use the mean of two Q estimates to choose an action.

    blocking: Only environment actions. The runner schedules updates.
    a_plus_1: Choice A requests an update without a new environment action.
    2a:       Choice A + a requests environment action a and an update.
    """

    num_env_actions: int
    variant: Literal["blocking", "a_plus_1", "2a"] = "a_plus_1"
    dueling: bool = False
    hidden_dim: int = 128
    batch_size: int = 64
    target_network_period: int = 125
    optimizer: optax.GradientTransformation = optax.adam(3e-4)

    @property
    def num_choices(self) -> int:
        if self.variant == "blocking":
            return self.num_env_actions
        if self.variant == "a_plus_1":
            return self.num_env_actions + 1
        if self.variant == "2a":
            return 2 * self.num_env_actions
        raise ValueError(f"Unknown DDQL variant: {self.variant}")

    def init(self, obs_dim: int, *, key: jax.Array) -> DDQLState:
        if self.batch_size <= 0 or self.target_network_period <= 0:
            raise ValueError("batch_size and target_network_period must be positive")

        first = QNetwork(
            obs_dim, self.num_choices, key=key, hidden_dim=self.hidden_dim, dueling=self.dueling
        )
        # Start with identical weights. Independent replay samples let them diverge.
        second = jax.tree.map(jnp.copy, first)
        online = (first, second)
        opt_state = self.optimizer.init(eqx.filter(online, eqx.is_inexact_array))
        return DDQLState(online, online, opt_state, jnp.int32(0))

    def act(
        self,
        state: DDQLState,
        obs: jax.Array,
        *,
        epsilon: float,
        can_update: bool,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the epsilon-greedy choice and unmasked mean Q-values."""
        online1, online2 = state.online_networks
        q_values = (online1(obs) + online2(obs)) / 2
        available = jnp.where(can_update, self.num_choices, self.num_env_actions)
        allowed = jnp.arange(self.num_choices) < available
        greedy = jnp.argmax(jnp.where(allowed, q_values, -jnp.inf))

        explore_key, action_key = jax.random.split(key)
        explore = jax.random.uniform(explore_key) < epsilon
        random_action = jax.random.randint(action_key, (), 0, available)
        return jnp.where(explore, random_action, greedy), q_values

    def update(
        self, state: DDQLState, replay: ReplayBuffer, *, key: jax.Array
    ) -> tuple[DDQLState, jax.Array]:
        """One optimizer step trains both networks, each on its own minibatch."""
        key1, key2 = jax.random.split(key)
        batch1 = replay.sample(key1, self.batch_size)
        batch2 = replay.sample(key2, self.batch_size)

        loss, grads = eqx.filter_value_and_grad(ddql_loss)(
            state.online_networks, state.target_networks, batch1, batch2
        )
        updates, opt_state = self.optimizer.update(grads, state.opt_state, state.online_networks)
        online = eqx.apply_updates(state.online_networks, updates)

        num_updates = state.num_updates + 1
        sync = num_updates % self.target_network_period == 0
        targets = jax.lax.cond(sync, lambda: online, lambda: state.target_networks)
        return DDQLState(online, targets, opt_state, num_updates), loss
