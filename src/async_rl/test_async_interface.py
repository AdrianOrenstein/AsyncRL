"""GPU tests for AsyncAgent in async_interface.py."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
from algs.agent import Agent

from async_rl.async_interface import AsyncAgent


def test_async_agent_schedule_delegates_to_step_on_gpu() -> None:
    """AsyncAgent subclasses Agent and delegates schedule to step under jax.jit on GPU."""
    assert any(device.platform == "gpu" for device in jax.devices())
    sample_observation = jnp.zeros((4,), dtype=jnp.float32)

    agent, rng = AsyncAgent.create(None, 2, False, (4,), jax.random.key(0))
    assert isinstance(agent, Agent)
    assert isinstance(agent, AsyncAgent)

    next_agent, action, metrics, _ = jax.jit(lambda current, obs, key: current.schedule(obs, key))(
        agent, sample_observation, rng
    )
    assert isinstance(next_agent, AsyncAgent)
    assert action is None
    assert metrics == {"learn": {}, "background_plan": {}}


def test_async_interface_stays_separate_from_simulator() -> None:
    """async_interface.py imports zero symbols from the simulator package."""
    source_path = Path(__file__).with_name("async_interface.py")
    tree = ast.parse(source_path.read_text())
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)
    assert all(not (mod == "sim" or mod.startswith("sim.")) for mod in imported_modules)


if __name__ == "__main__":
    test_async_agent_schedule_delegates_to_step_on_gpu()
    test_async_interface_stays_separate_from_simulator()
