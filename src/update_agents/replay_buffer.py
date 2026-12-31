"""Uniform replay for Update-DQN and DDQL."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp


class Transition(NamedTuple):
    """One decision, from the observation at choice time to the next observation.

    action is the agent's choice, including UPDATE, not the fallback action.
    For k elapsed ticks, reward is the discounted sum of the k rewards and
    discount is gamma**k, or zero on true termination. At a time limit,
    keep gamma**k and use the final observation before reset as next_obs.
    """

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    next_obs: jax.Array
    discount: jax.Array


class ReplayBuffer(NamedTuple):
    """A fixed-size ring buffer. Each field of data holds one column."""

    data: Transition
    write_index: jax.Array
    size: jax.Array

    @classmethod
    def empty(cls, capacity: int, obs_dim: int) -> "ReplayBuffer":
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("capacity and obs_dim must be positive")

        data = Transition(
            obs=jnp.zeros((capacity, obs_dim), dtype=jnp.float32),
            action=jnp.zeros(capacity, dtype=jnp.int32),
            reward=jnp.zeros(capacity, dtype=jnp.float32),
            next_obs=jnp.zeros((capacity, obs_dim), dtype=jnp.float32),
            discount=jnp.zeros(capacity, dtype=jnp.float32),
        )
        return cls(data, write_index=jnp.int32(0), size=jnp.int32(0))

    def add(self, transition: Transition) -> "ReplayBuffer":
        """Return a new buffer, overwriting the oldest decision when full."""
        capacity = self.data.action.shape[0]

        def write(column, value):
            return column.at[self.write_index].set(value)

        return ReplayBuffer(
            data=jax.tree.map(write, self.data, transition),
            write_index=(self.write_index + 1) % capacity,
            size=jnp.minimum(self.size + 1, capacity),
        )

    def sample(self, key: jax.Array, batch_size: int) -> Transition:
        """Sample decisions uniformly with replacement, using the same rows in every column."""
        size = eqx.error_if(self.size, self.size == 0, "Cannot sample an empty buffer")
        indices = jax.random.randint(key, (batch_size,), 0, size)
        return jax.tree.map(lambda column: column[indices], self.data)
