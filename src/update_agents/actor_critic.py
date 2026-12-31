"""Discrete PPO for one flat observation. Use jax.vmap for batches."""

import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp


def _orthogonal_linear(in_dim: int, out_dim: int, gain: float, key: jax.Array) -> eqx.nn.Linear:
    """Initialize a linear layer with orthogonal weights and zero bias."""
    layer_key, weight_key = jax.random.split(key)
    layer = eqx.nn.Linear(in_dim, out_dim, key=layer_key)
    weight = jax.nn.initializers.orthogonal(gain)(weight_key, layer.weight.shape)
    bias = jnp.zeros_like(layer.bias)
    return eqx.tree_at(lambda l: (l.weight, l.bias), layer, (weight, bias))


class _MLP(eqx.Module):
    hidden1: eqx.nn.Linear
    hidden2: eqx.nn.Linear
    output: eqx.nn.Linear

    def __init__(self, obs_dim: int, hidden_dim: int, out_dim: int,
                 output_gain: float, *, key: jax.Array):
        key1, key2, out_key = jax.random.split(key, 3)
        self.hidden1 = _orthogonal_linear(obs_dim, hidden_dim, math.sqrt(2), key1)
        self.hidden2 = _orthogonal_linear(hidden_dim, hidden_dim, math.sqrt(2), key2)
        self.output = _orthogonal_linear(hidden_dim, out_dim, output_gain, out_key)

    def __call__(self, obs: jax.Array) -> jax.Array:
        features = jnp.tanh(self.hidden1(obs))
        features = jnp.tanh(self.hidden2(features))
        return self.output(features)


class ActorCritic(eqx.Module):
    """Separate policy and value networks for blocking, A+1, and 2A PPO.

    The first A choices are environment actions. Any remaining choices request
    an update and are unavailable when no staged minibatch remains.
    """

    actor: _MLP
    critic: _MLP
    num_env_actions: int = eqx.field(static=True)
    variant: Literal["blocking", "a_plus_1", "2a"] = eqx.field(static=True)

    def __init__(
        self,
        obs_dim: int,
        num_env_actions: int,
        variant: Literal["blocking", "a_plus_1", "2a"] = "a_plus_1",
        *,
        key: jax.Array,
        hidden_dim: int = 64,
    ):
        if num_env_actions < 1:
            raise ValueError("PPO needs at least one environment action")

        self.num_env_actions = num_env_actions
        self.variant = variant
        actor_key, critic_key = jax.random.split(key)
        self.actor = _MLP(obs_dim, hidden_dim, self.num_choices, output_gain=0.01, key=actor_key)
        self.critic = _MLP(obs_dim, hidden_dim, 1, output_gain=1.0, key=critic_key)

    @property
    def num_choices(self) -> int:
        if self.variant == "blocking":
            return self.num_env_actions
        if self.variant == "a_plus_1":
            return self.num_env_actions + 1
        if self.variant == "2a":
            return 2 * self.num_env_actions
        raise ValueError(f"Unknown PPO variant: {self.variant}")

    def __call__(self, obs: jax.Array, can_update: bool) -> tuple[jax.Array, jax.Array]:
        """Return log probabilities over available choices and a scalar value."""
        logits = self.actor(obs)
        is_env_action = jnp.arange(logits.size) < self.num_env_actions
        masked_logits = jnp.where(is_env_action | can_update, logits, -jnp.inf)
        return jax.nn.log_softmax(masked_logits), self.critic(obs)[0]

    def sample(self, obs: jax.Array, can_update: bool, *, key: jax.Array):
        """Sample a choice and return its rollout log probability and value."""
        log_probs, value = self(obs, can_update)
        choice = jax.random.categorical(key, log_probs).astype(jnp.int32)
        return choice, log_probs[choice], value

    def evaluate(self, obs: jax.Array, choice: jax.Array, can_update: bool):
        """Score a stored choice using can_update from its rollout decision."""
        log_probs, value = self(obs, can_update)
        # Masked choices contribute zero entropy. Avoid multiplying 0 by -inf.
        safe_log_probs = jnp.where(log_probs == -jnp.inf, 0.0, log_probs)
        entropy = -jnp.sum(jnp.exp(log_probs) * safe_log_probs)
        return log_probs[choice], value, entropy
