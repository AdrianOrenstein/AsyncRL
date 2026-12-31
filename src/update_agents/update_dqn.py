"""DQN with either a fixed update schedule or a learned UPDATE action."""

from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .q_network import QNetwork
from .replay_buffer import ReplayBuffer, Transition


class DQNState(NamedTuple):
    online_network: QNetwork
    target_network: QNetwork
    opt_state: optax.OptState
    num_updates: jax.Array


def dqn_loss(online_network: QNetwork, target_network: QNetwork, batch: Transition) -> jax.Array:
    """Mean squared TD error. Replay already accounts for elapsed ticks and termination."""
    q_values = jax.vmap(online_network)(batch.obs)
    rows = jnp.arange(batch.action.shape[0])
    chosen_q = q_values[rows, batch.action]

    next_q = jax.vmap(target_network)(batch.next_obs)
    td_target_network = batch.reward + batch.discount * jnp.max(next_q, axis=-1)
    return jnp.mean((jax.lax.stop_gradient(td_target_network) - chosen_q) ** 2)



class UpdateDQN(eqx.Module):
    """The first A choices are environment actions, where A = num_env_actions.

    blocking: Only environment actions. The runner schedules updates.
    a_plus_1: Choice A requests an update without a new environment action.
    2a:       Choice A + a requests environment action a and an update.
    """

    num_env_actions: int
    variant: Literal["blocking", "a_plus_1", "2a"] = "a_plus_1"
    dueling: bool = False
    hidden_dim: int = 128
    batch_size: int = 64
    target_network_period: int = 10_000  # Parameter updates (Mnih et al., 2015, Extended Data Table 1).
    optimizer: optax.GradientTransformation = optax.adam(3e-4)

    @property
    def num_choices(self) -> int:
        if self.variant == "blocking":
            return self.num_env_actions
        if self.variant == "a_plus_1":
            return self.num_env_actions + 1
        if self.variant == "2a":
            return 2 * self.num_env_actions
        raise ValueError(f"Unknown DQN variant: {self.variant}")

    def init(self, obs_dim: int, *, key: jax.Array) -> DQNState:
        if self.batch_size <= 0 or self.target_network_period <= 0:
            raise ValueError("batch_size and target_network_period must be positive")

        online_network = QNetwork(
            obs_dim, self.num_choices, key=key, hidden_dim=self.hidden_dim, dueling=self.dueling
        )
        opt_state = self.optimizer.init(eqx.filter(online_network, eqx.is_inexact_array))
        return DQNState(online_network, online_network, opt_state, jnp.int32(0))

    def act(
        self,
        state: DQNState,
        obs: jax.Array,
        *,
        epsilon: float,
        can_update: bool,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the epsilon-greedy choice and the unmasked Q-values for logging."""
        q_values = state.online_network(obs)
        # During warmup, exclude UPDATE from both greedy and random choices.
        available = jnp.where(can_update, self.num_choices, self.num_env_actions)
        allowed = jnp.arange(self.num_choices) < available
        greedy = jnp.argmax(jnp.where(allowed, q_values, -jnp.inf))

        explore_key, action_key = jax.random.split(key)
        explore = jax.random.uniform(explore_key) < epsilon
        random_action = jax.random.randint(action_key, (), 0, available)
        return jnp.where(explore, random_action, greedy), q_values

    def update(
        self, state: DQNState, replay: ReplayBuffer, *, key: jax.Array
    ) -> tuple[DQNState, jax.Array]:
        """Take one gradient step using replay as it stood when the update began."""
        batch = replay.sample(key, self.batch_size)
        loss, grads = eqx.filter_value_and_grad(dqn_loss)(state.online_network, state.target_network, batch)
        updates, opt_state = self.optimizer.update(grads, state.opt_state, state.online_network)
        online_network = eqx.apply_updates(state.online_network, updates)

        # Count gradient steps, not decisions or elapsed environment ticks.
        num_updates = state.num_updates + 1
        sync_target_network = num_updates % self.target_network_period == 0
        target_network = jax.lax.cond(sync_target_network, lambda: online_network, lambda: state.target_network)
        return DQNState(online_network, target_network, opt_state, num_updates), loss
