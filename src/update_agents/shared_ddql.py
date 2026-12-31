"""Deep Double Q-learning (arXiv:2507.00275, Fig. 1b) for vector observations."""

from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .q_network import dueling_q_values
from .replay_buffer import ReplayBuffer, Transition


class QHead(eqx.Module):
    """Plain DDQL shares one scalar bias across actions within each head."""

    actions: eqx.nn.Linear
    bias: jax.Array | None
    value: eqx.nn.Linear | None

    def __call__(self, features: jax.Array) -> jax.Array:
        scores = self.actions(features)
        if self.value is None:
            return scores + self.bias
        return dueling_q_values(self.value(features), scores)


class SharedQNetwork(eqx.Module):
    hidden1: eqx.nn.Linear
    hidden2: eqx.nn.Linear
    head1: QHead
    head2: QHead

    def __init__(self, obs_dim: int, num_choices: int, hidden_dim: int, dueling: bool, *, key):
        k1, k2, ka, kv = jax.random.split(key, 4)
        self.hidden1 = eqx.nn.Linear(obs_dim, hidden_dim, key=k1)
        self.hidden2 = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)
        actions = eqx.nn.Linear(hidden_dim, num_choices, use_bias=False, key=ka)
        bias = None if dueling else jnp.zeros(())
        value = eqx.nn.Linear(hidden_dim, 1, key=kv) if dueling else None
        self.head1 = QHead(actions, bias, value)
        # Identical initialization, separate parameters after the shared layers.
        self.head2 = jax.tree.map(jnp.copy, self.head1)

    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        features = jax.nn.relu(self.hidden1(obs))
        features = jax.nn.relu(self.hidden2(features))
        return self.head1(features), self.head2(features)


class SharedDDQLState(NamedTuple):
    online_network: SharedQNetwork
    target_network: SharedQNetwork
    opt_state: optax.OptState
    num_updates: jax.Array


def shared_ddql_loss(online: SharedQNetwork, target: SharedQNetwork,
                     batch1: Transition, batch2: Transition) -> jax.Array:
    """Each frozen head selects its own next action. The other head evaluates it."""
    def head_loss(batch, selector, evaluator):
        rows = jnp.arange(batch.action.shape[0])
        predictions = jax.vmap(online)(batch.obs)
        chosen_q = predictions[selector][rows, batch.action]

        next_q = jax.vmap(target)(batch.next_obs)
        next_actions = jnp.argmax(next_q[selector], axis=-1)
        bootstrap = next_q[evaluator][rows, next_actions]
        td_target = batch.reward + batch.discount * bootstrap
        return jnp.mean((chosen_q - jax.lax.stop_gradient(td_target)) ** 2)

    # Both losses contribute to the same hidden-layer gradients.
    return head_loss(batch1, 0, 1) + head_loss(batch2, 1, 0)


class SharedDDQL(eqx.Module):
    """The runner controls replay warmup, epsilon, and elapsed environment ticks.

    By default, use the paper's fixed cadence. In the learned variants, choice
    A is UPDATE (A+1), or A + a requests action a and an update (2A).
    """

    num_env_actions: int
    variant: Literal["blocking", "a_plus_1", "2a"] = "blocking"
    dueling: bool = False
    hidden_dim: int = 128
    batch_size: int = 32  # Per head.
    update_every: int = 8  # Decisions, fixed schedule only.
    target_network_period: int = 7_500  # Joint optimizer steps.
    optimizer: optax.GradientTransformation = optax.adam(6.25e-5, eps=1.5e-4)

    @property
    def num_choices(self) -> int:
        if self.variant == "blocking":
            return self.num_env_actions
        if self.variant == "a_plus_1":
            return self.num_env_actions + 1
        if self.variant == "2a":
            return 2 * self.num_env_actions
        raise ValueError(f"Unknown DDQL variant: {self.variant}")

    def init(self, obs_dim: int, *, key: jax.Array) -> SharedDDQLState:
        if min(self.batch_size, self.update_every, self.target_network_period) <= 0:
            raise ValueError("Batch size and update periods must be positive")
        online = SharedQNetwork(
            obs_dim, self.num_choices, self.hidden_dim, self.dueling, key=key
        )
        opt_state = self.optimizer.init(eqx.filter(online, eqx.is_inexact_array))
        return SharedDDQLState(online, online, opt_state, jnp.int32(0))

    def act(self, state: SharedDDQLState, obs: jax.Array, *, epsilon: float,
            can_update: bool, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Choose epsilon-greedily from the mean of the two online heads."""
        q1, q2 = state.online_network(obs)
        q_values = (q1 + q2) / 2
        available = jnp.where(can_update, self.num_choices, self.num_env_actions)
        allowed = jnp.arange(self.num_choices) < available
        greedy = jnp.argmax(jnp.where(allowed, q_values, -jnp.inf))
        explore_key, action_key = jax.random.split(key)
        explore = jax.random.uniform(explore_key) < epsilon
        random_action = jax.random.randint(action_key, (), 0, available)
        return jnp.where(explore, random_action, greedy), q_values

    def should_update(
        self, decision: jax.Array, choice: jax.Array, *, ready: bool
    ) -> jax.Array:
        """Use a one-based decision count and the runner's replay readiness flag."""
        if self.variant == "blocking":
            return ready & (decision % self.update_every == 0)
        return ready & (choice >= self.num_env_actions)

    def update(self, state: SharedDDQLState, replay: ReplayBuffer, *,
               key: jax.Array) -> tuple[SharedDDQLState, jax.Array]:
        """Take one joint step with independently sampled minibatches."""
        key1, key2 = jax.random.split(key)
        batch1 = replay.sample(key1, self.batch_size)
        batch2 = replay.sample(key2, self.batch_size)
        loss, grads = eqx.filter_value_and_grad(shared_ddql_loss)(
            state.online_network, state.target_network, batch1, batch2
        )
        online = state.online_network
        updates, opt_state = self.optimizer.update(grads, state.opt_state, online)
        online = eqx.apply_updates(online, updates)

        num_updates = state.num_updates + 1
        sync = num_updates % self.target_network_period == 0
        target = jax.lax.cond(sync, lambda: online, lambda: state.target_network)
        return SharedDDQLState(online, target, opt_state, num_updates), loss
