"""GPU tests for TimedMethod, timed_method, and custom sim timelines."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gymnax
import jax
import jax.numpy as jnp
from async_rl import AsyncEnvironment
from async_rl.plot_timelines import plot_sim_timeline
from flax import struct

from sim import EnvObservation, TimedMethod, clear_all_tick_flags, timed_method


def test_timed_method_four_piece_api_and_custom_sim_timeline() -> None:
    """TimedMethod supports start, step, ticks_left, cancel, and drives plot_sim_timeline for custom agents."""
    assert any(device.platform == "gpu" for device in jax.devices())

    timer = TimedMethod.init(jnp.int32(0))
    timer = timer.start(jnp.int32(99), t=5)
    assert int(timer.ticks_left) == 5
    assert int(timer.value) == 0

    timer, finished = timer.step(1)
    assert int(timer.ticks_left) == 4
    assert bool(finished) is False
    assert bool(timer.active) is True
    assert int(timer.value) == 0

    cancelled = timer.cancel()
    assert int(cancelled.ticks_left) == 0
    assert bool(cancelled.discarded) is True
    assert int(cancelled.value) == 0

    for _ in range(4):
        timer, finished = timer.step(1)
    assert int(timer.ticks_left) == 0
    assert bool(finished) is True
    assert int(timer.value) == 99

    @struct.dataclass
    class _MinimalBlockingAgent:
        timers: dict[str, TimedMethod]
        last_action: jax.Array

        @timed_method
        def perceive(self, observation: EnvObservation) -> jax.Array:
            return observation.observation

        @timed_method
        def act(self, agent_state: jax.Array) -> jax.Array:
            return (agent_state[0] > 0).astype(jnp.int32)

        def schedule(self, observation: EnvObservation, rng: jax.Array):
            agent = self.replace(timers=clear_all_tick_flags(self.timers))
            idle = (agent.perceive.ticks_left == 0) & (agent.act.ticks_left == 0)
            agent = jax.lax.cond(
                jnp.bool_(observation.obs_ready) & idle,
                lambda current: current.perceive.start(current.perceive(observation), t=3),
                lambda current: current,
                agent,
            )

            def _step_perceive(current: _MinimalBlockingAgent):
                updated, done = current.perceive.step(1)
                return jax.lax.cond(
                    done,
                    lambda target: target.act.start(target.act(target.perceive.value), t=2),
                    lambda target: target,
                    updated,
                )

            def _step_act(current: _MinimalBlockingAgent):
                updated, done = current.act.step(1)
                next_action = jnp.where(done, updated.act.value, updated.last_action)
                return updated.replace(last_action=next_action)

            agent = jax.lax.cond(
                agent.perceive.ticks_left > 0,
                _step_perceive,
                lambda current: jax.lax.cond(current.act.ticks_left > 0, _step_act, lambda x: x, current),
                agent,
            )
            return agent, agent.last_action, jnp.int32(1), {}, {}, rng

    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=10)
    custom_agent = _MinimalBlockingAgent(
        timers={
            "perceive": TimedMethod.init(jnp.zeros((4,), dtype=jnp.float32), default_ticks=3),
            "act": TimedMethod.init(jnp.int32(0), default_ticks=2),
        },
        last_action=jnp.int32(0),
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        preview_path = Path(tmp_dir) / "custom_sim_timeline_test.png"
        saved = plot_sim_timeline(
            custom_agent, async_env, env_params, preview_path, title="Custom blocking", num_ticks=30
        )
        assert saved.exists() and saved.stat().st_size > 1000


if __name__ == "__main__":
    test_timed_method_four_piece_api_and_custom_sim_timeline()
