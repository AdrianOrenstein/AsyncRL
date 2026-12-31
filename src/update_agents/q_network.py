"""Q-network for a single vector observation. Use jax.vmap for batches."""

import equinox as eqx
import jax
import jax.numpy as jnp


def dueling_q_values(value: jax.Array, advantages: jax.Array) -> jax.Array:
    """Center advantages so the mean Q-value across actions equals V(s)."""
    return value + (advantages - jnp.mean(advantages, axis=-1, keepdims=True))


class QNetwork(eqx.Module):
    """Predict one Q-value per action, including the UPDATE action.

    The caller supplies a flat observation, including the previous action
    if needed. The network treats environment actions and UPDATE choices alike.
    """

    hidden1: eqx.nn.Linear
    hidden2: eqx.nn.Linear
    action_head: eqx.nn.Linear
    value_head: eqx.nn.Linear | None

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        *,
        key: jax.Array,
        hidden_dim: int = 128,
        dueling: bool = False,
    ):
        key1, key2, action_key, value_key = jax.random.split(key, 4)
        self.hidden1 = eqx.nn.Linear(obs_dim, hidden_dim, key=key1)
        self.hidden2 = eqx.nn.Linear(hidden_dim, hidden_dim, key=key2)
        self.action_head = eqx.nn.Linear(hidden_dim, num_actions, key=action_key)
        self.value_head = eqx.nn.Linear(hidden_dim, 1, key=value_key) if dueling else None

    def __call__(self, obs: jax.Array) -> jax.Array:
        """Map an observation of shape (obs_dim,) to Q-values of shape (num_actions,)."""
        features = jax.nn.relu(self.hidden1(obs))
        features = jax.nn.relu(self.hidden2(features))
        action_scores = self.action_head(features)

        if self.value_head is None:
            return action_scores

        value = self.value_head(features)
        return dueling_q_values(value, action_scores)
