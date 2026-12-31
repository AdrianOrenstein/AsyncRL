"""Ordered PPO rollouts and generalized advantage estimation (GAE)."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp


class RolloutStep(NamedTuple):
    """One decision, including the policy outputs and mask used to sample it.

    For k elapsed ticks, reward is the discounted sum of the k rewards.
    done marks either termination or truncation. On termination, set discount
    to zero; otherwise use gamma**k. Only on truncation without termination,
    store the critic's pre-reset estimate in final_state_value. Store zero otherwise.
    """

    obs: jax.Array
    action: jax.Array  # Agent choice, including any UPDATE request.
    log_prob: jax.Array
    value: jax.Array
    can_update: jax.Array
    reward: jax.Array
    discount: jax.Array
    done: jax.Array
    final_state_value: jax.Array


class RolloutBuffer(NamedTuple):
    """One variable-length rollout. When full, replace the oldest decision.

    num_added counts all decisions since clear(), including any evictions.
    The first UPDATE transition is still present while num_added <= capacity.
    """

    data: RolloutStep
    num_added: jax.Array

    @classmethod
    def empty(cls, capacity: int = 8_192, *, obs_dim: int) -> "RolloutBuffer":
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("capacity and obs_dim must be positive")

        data = RolloutStep(
            obs=jnp.zeros((capacity, obs_dim), dtype=jnp.float32),
            action=jnp.zeros(capacity, dtype=jnp.int32),
            log_prob=jnp.zeros(capacity, dtype=jnp.float32),
            value=jnp.zeros(capacity, dtype=jnp.float32),
            can_update=jnp.zeros(capacity, dtype=jnp.bool_),
            reward=jnp.zeros(capacity, dtype=jnp.float32),
            discount=jnp.zeros(capacity, dtype=jnp.float32),
            done=jnp.zeros(capacity, dtype=jnp.bool_),
            final_state_value=jnp.zeros(capacity, dtype=jnp.float32),
        )
        return cls(data, num_added=jnp.int32(0))

    @property
    def capacity(self) -> int:
        return self.data.action.shape[0]

    @property
    def size(self) -> jax.Array:
        return jnp.minimum(self.num_added, self.capacity)

    @property
    def full(self) -> jax.Array:
        return self.num_added >= self.capacity

    @property
    def valid_mask(self) -> jax.Array:
        """Before the first wrap, only the leading size rows are valid."""
        return jnp.arange(self.capacity) < self.size

    def add(self, step: RolloutStep) -> "RolloutBuffer":
        """Write the next free row, or overwrite only the oldest row when full."""
        index = self.num_added % self.capacity

        def write(column, value):
            return column.at[index].set(value)

        return RolloutBuffer(jax.tree.map(write, self.data, step), self.num_added + 1)

    def clear(self) -> "RolloutBuffer":
        """Invalidate all rows and restart at row zero without reallocating."""
        return self._replace(num_added=jnp.int32(0))

    def compute_gae(
        self, last_value: jax.Array, gae_lambda: float
    ) -> tuple[jax.Array, jax.Array]:
        """Compute GAE from newest to oldest, keeping outputs aligned with data.

        last_value bootstraps the newest decision if the episode continues.
        Apply lambda once per decision and gamma once per tick. Exclude rows
        outside valid_mask from minibatches, even though their outputs are zero.
        """
        last_value = jnp.asarray(last_value, dtype=self.data.value.dtype)
        size = eqx.error_if(self.size, self.size == 0, "GAE requires a nonempty rollout")

        def backward(offset, carry):
            next_advantage, next_value, advantages = carry
            index = (self.num_added - 1 - offset) % self.capacity
            step = jax.tree.map(lambda column: column[index], self.data)
            # Both resets stop the trace. Zero discount prevents bootstrapping on termination.
            bootstrap = jnp.where(step.done, step.final_state_value, next_value)
            delta = step.reward + step.discount * bootstrap - step.value
            trace = jnp.where(step.done, 0.0, next_advantage)
            advantage = delta + step.discount * gae_lambda * trace
            return advantage, step.value, advantages.at[index].set(advantage)

        initial = (jnp.zeros_like(last_value), last_value, jnp.zeros_like(self.data.value))
        _, _, advantages = jax.lax.fori_loop(0, size, backward, initial)
        targets = jnp.where(self.valid_mask, advantages + self.data.value, 0.0)
        return jax.lax.stop_gradient((advantages, targets))
