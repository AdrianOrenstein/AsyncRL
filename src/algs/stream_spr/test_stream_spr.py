"""GPU tests for QRC-SPR, StreamQ-SPR, and RunningStats."""

from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp
from algs.stream_spr import (
    AsyncQRCSPR,
    AsyncStreamQSPR,
    SemiMDPQRCSPR,
    SemiMDPStreamQSPR,
    StreamSPRConfig,
    UpdateObservingQRCSPR,
    UpdateObservingStreamQSPR,
)
from async_rl import AsyncEnvironment
from async_rl.plot_timelines import record_sim_trace
from sim import EnvObservation, RunningStats


def test_stream_spr_and_running_stats() -> None:
    """RunningStats matches exact sample moments and QRC-SPR / StreamQ-SPR run all variants cleanly on GPU."""
    # RunningStats matches exact Welford mean and sample variance.
    stats = RunningStats.create((2,))
    samples = jnp.asarray([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]], dtype=jnp.float32)
    for row in samples:
        stats = stats.update(row)
    assert jnp.allclose(stats.mean, jnp.asarray([3.0, 6.0], dtype=jnp.float32), atol=1e-5)
    assert jnp.allclose(stats.var, jnp.asarray([4.0, 16.0], dtype=jnp.float32), atol=1e-5)

    # Both QRC-SPR and StreamQ-SPR support async, Semi-MDP, update-observing, and XLA estimate_ticks.
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=10)
    obs_shape = raw_env.observation_space(env_params).shape
    cfg = StreamSPRConfig(latent_dim=16, projection_dim=16, spr_prediction_depth=3)
    workload = {"perceive": 2, "act": 2, "learn": 8}
    sample_obs = EnvObservation(
        jnp.ones(obs_shape, dtype=jnp.float32), jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True)
    )

    for base_cls, smdp_cls, uo_cls in (
        (AsyncQRCSPR, SemiMDPQRCSPR, UpdateObservingQRCSPR),
        (AsyncStreamQSPR, SemiMDPStreamQSPR, UpdateObservingStreamQSPR),
    ):
        agent, key = base_cls.create(cfg, 2, obs_shape, jax.random.key(0), workload_ticks=workload)
        trace = record_sim_trace(agent, async_env, env_params, num_ticks=40)
        assert bool(trace["perceive_active"].any())
        assert bool(trace["act_active"].any())
        assert bool(trace["learn_active"].any())
        assert not bool(((trace["perceive_active"] | trace["act_active"]) & trace["learn_active"]).any())

        priced = agent.estimate_ticks(sample_obs, key)
        assert int(priced.timers["learn"].default_ticks) > int(priced.timers["perceive"].default_ticks)

        smdp_agent, _ = smdp_cls.create(cfg, 2, obs_shape, jax.random.key(1))
        assert smdp_agent.use_semi_mdp is True
        assert abs(smdp_agent.agent_discount_factor - cfg.gamma) < 1e-6

        uo_agent, _ = uo_cls.create(cfg, 2, obs_shape, jax.random.key(2))
        encoded = uo_agent._encode_observation(jnp.ones(obs_shape, dtype=jnp.float32))
        assert encoded.shape == (4 + 1 + 1,)
        assert float(encoded[-1]) == 1.0


if __name__ == "__main__":
    test_stream_spr_and_running_stats()
