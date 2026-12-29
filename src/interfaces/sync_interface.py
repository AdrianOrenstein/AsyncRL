from __future__ import annotations

from typing import Any, ClassVar

import jax
from flax import struct


@struct.dataclass
class Agent:
    """Common Model of an Intelligent Agent PyTree base class."""

    metric_names: ClassVar[tuple[str, ...]] = ()
    rng_key: jax.Array = struct.field(kw_only=True, default_factory=lambda: jax.random.key(0))

    @classmethod
    def init(
        cls,
        agent_config: Any,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng_key: jax.Array,
        continuous: bool = False,
    ) -> Agent:
        """Construct the initial Agent PyTree instance holding rng_key."""
        del agent_config, action_dim, continuous, obs_shape
        return cls(rng_key=rng_key)

    def perceive(self, observation: Any) -> tuple[Agent, Any]:
        """Construct agent_state from self and observation."""
        return self, observation

    def learn(self, agent_state: Any, observation: Any) -> tuple[Agent, Any]:
        """Perform experiential learning from real experience."""
        del agent_state, observation
        return self, {}

    def background_plan(self) -> tuple[Agent, Any]:
        """Perform model-based background planning using a parameterised model."""
        return self, {}

    def decision_time_plan(self, agent_state: Any) -> tuple[Agent, Any]:
        """Perform decision-time planning using agent_state."""
        return self, agent_state

    def act(self, agent_state: Any) -> tuple[Agent, Any]:
        """Select an action using agent_state and return (agent, action)."""
        del agent_state
        return self, None

    def step(
        self,
        observation: Any,
    ) -> tuple[Agent, Any, dict[str, Any]]:
        """Defines what processes run and the data that they use."""
        agent, agent_state = self.perceive(observation)
        agent, learn_metrics = agent.learn(agent_state, observation)
        agent, plan_metrics = agent.background_plan()
        agent, agent_state = agent.decision_time_plan(agent_state)
        agent, action = agent.act(agent_state)
        metrics = {"learn": learn_metrics, "background_plan": plan_metrics}
        return agent, action, metrics


__all__ = ["Agent"]
