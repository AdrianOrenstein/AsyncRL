"""GPU tests for AgentAsyncInterface in async_interface.py."""

from __future__ import annotations

import ast
import timeit
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import struct

from interfaces.async_interface import AgentAsyncInterface
from interfaces.sync_interface import Agent


def test_async_interface_modes_and_schedule_switch_on_gpu() -> None:
    """AgentAsyncInterface supports simulated ticks, wall-clock timing, and use_schedule toggle on GPU."""
    assert any(device.platform == "gpu" for device in jax.devices())
    assert (
        AgentAsyncInterface.schedule.__doc__
        == "Defines when data is updated, such as the agent's weights or experience replay buffer, and controls when processing starts and ends."
    )

    sample_observation = jnp.zeros((4,), dtype=jnp.float32)
    interface_agent, rng = AgentAsyncInterface.init(None, 2, False, (4,), jax.random.key(0))
    assert isinstance(interface_agent, Agent)
    assert isinstance(interface_agent, AgentAsyncInterface)

    priced_agent = interface_agent.estimate_ticks(sample_observation, rng)
    priced_agent, action, ticks, metrics, timeline, rng = jax.jit(lambda agent, obs, key: agent.step(obs, key))(
        priced_agent, sample_observation, rng
    )
    assert action is None
    assert int(ticks) == 1
    assert metrics == {"learn": {}, "background_plan": {}}
    assert set(timeline) == {"perceive", "learn", "background_plan", "decision_time_plan", "act"}

    wall_clock_agent = interface_agent.replace(timer=timeit.default_timer)
    _, _, wall_clock_seconds, _, wall_clock_timeline, _ = wall_clock_agent.step(
        sample_observation, rng, use_schedule=False
    )
    assert isinstance(wall_clock_seconds, float) and wall_clock_seconds >= 0.0
    assert set(wall_clock_timeline) == set(timeline)

    @struct.dataclass
    class _CustomScheduleAgent(AgentAsyncInterface):
        def schedule(self, observation, key):
            del observation
            return self, jnp.int32(7), jnp.int32(3), {"learn": {}, "background_plan": {}}, {}, key

    custom_agent, rng = _CustomScheduleAgent.init(None, 2, False, (4,), jax.random.key(1))
    _, sched_action, sched_ticks, _, _, rng = jax.jit(lambda ag, obs, k: ag.step(obs, k, use_schedule=True))(
        custom_agent, sample_observation, rng
    )
    _, seq_action, seq_ticks, _, _, _ = jax.jit(lambda ag, obs, k: ag.step(obs, k, use_schedule=False))(
        custom_agent, sample_observation, rng
    )
    assert int(sched_action) == 7 and int(sched_ticks) == 3
    assert seq_action is None and int(seq_ticks) == 1

    # AgentAsyncInterface owns busy_action before the first decision completes.
    busy_agent = interface_agent.replace(
        previous_decision=jnp.int32(1), has_previous=jnp.bool_(False), busy_action=jnp.int32(0)
    )
    assert int(busy_agent.previous_action) == 0
    decided_agent = busy_agent.replace(has_previous=jnp.bool_(True))
    assert int(decided_agent.previous_action) == 1


def test_async_interface_and_sim_layer_separation() -> None:
    """async_interface.py imports zero RL algorithms and sim.py imports zero interfaces or algorithms."""

    def _imported_modules(path: Path) -> list[str]:
        tree = ast.parse(path.read_text())
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                modules.append(node.module)
        return modules

    async_interface_imports = _imported_modules(Path(__file__).with_name("async_interface.py"))
    assert all(not (mod == "algs" or mod.startswith("algs.")) for mod in async_interface_imports)

    sim_path = Path(__file__).resolve().parents[1] / "sim" / "sim.py"
    sim_imports = _imported_modules(sim_path)
    for forbidden in ("algs", "interfaces", "async_rl"):
        assert all(not (mod == forbidden or mod.startswith(f"{forbidden}.")) for mod in sim_imports)


if __name__ == "__main__":
    test_async_interface_modes_and_schedule_switch_on_gpu()
    test_async_interface_and_sim_layer_separation()
