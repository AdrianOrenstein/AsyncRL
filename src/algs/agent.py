"""Functional Common Model of an Intelligent Agent base class."""

from __future__ import annotations

from typing import Any, ClassVar

import jax
from flax import struct


@struct.dataclass
class Agent:
    """Flax PyTree base class matching the functional Common Model of an Intelligent Agent.

    An Agent instance is itself the immutable JAX PyTree carrying all agent parameters
    and buffers. Every method is a JAX-compatible no-op by default so subclasses
    override only the processes they implement.
    """

    metric_names: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def create(
        cls,
        agent_config: Any,
        action_dim: int,
        continuous: bool,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
    ) -> tuple[Agent, jax.Array]:
        """Construct the initial Agent PyTree instance and return (agent, rng)."""
        del agent_config, action_dim, continuous, obs_shape
        return cls(), rng

    def perceive(self, observation: Any) -> tuple[Agent, Any]:
        """Construct agent_state from self and observation."""
        return self, observation

    def learn(self, agent_state: Any, observation: Any, rng: jax.Array) -> tuple[Agent, Any, jax.Array]:
        """Perform experiential learning from real experience."""
        del agent_state, observation
        return self, {}, rng

    def background_plan(self, rng: jax.Array) -> tuple[Agent, Any, jax.Array]:
        """Perform batched learning or planning from stored experience."""
        return self, {}, rng

    def decision_time_plan(self, agent_state: Any, rng: jax.Array) -> tuple[Agent, Any, jax.Array]:
        """Perform decision-time planning using agent_state."""
        return self, agent_state, rng

    def act(self, agent_state: Any, rng: jax.Array) -> tuple[Agent, Any, jax.Array]:
        """Select an action using agent_state and return (agent, action, rng)."""
        del agent_state
        return self, None, rng

    def step(
        self,
        observation: Any,
        rng: jax.Array,
    ) -> tuple[Agent, Any, dict[str, Any], jax.Array]:
        """Defines what processes run and the data that they use."""
        agent, agent_state = self.perceive(observation)
        agent, learn_metrics, rng = agent.learn(agent_state, observation, rng)
        agent, plan_metrics, rng = agent.background_plan(rng)
        agent, agent_state, rng = agent.decision_time_plan(agent_state, rng)
        agent, action, rng = agent.act(agent_state, rng)
        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        return agent, action, metrics, rng
