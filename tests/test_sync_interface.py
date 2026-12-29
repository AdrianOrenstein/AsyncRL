from __future__ import annotations

import jax
import jax.numpy as jnp
from interfaces.sync_interface import Agent


def test_agent_step_and_docstring_on_gpu() -> None:
    """Agent runs a pure Common Model step under jax.jit on GPU with separate learn and plan metrics."""
    assert any(device.platform == "gpu" for device in jax.devices())
    assert Agent.step.__doc__ == "Defines what processes run and the data that they use."

    sample_observation = jnp.zeros((4,), dtype=jnp.float32)
    base_agent = Agent.init(None, 2, (4,), jax.random.key(0))
    next_agent, action, metrics = jax.jit(lambda agent, obs: agent.step(obs))(base_agent, sample_observation)
    assert isinstance(next_agent, Agent)
    assert action is None
    assert metrics == {"learn": {}, "background_plan": {}}


if __name__ == "__main__":
    test_agent_step_and_docstring_on_gpu()
