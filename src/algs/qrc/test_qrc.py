"""GPU tests for QRC(lambda) scenarios, trace resets, Semi-MDP discounting, and update-observing."""

from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp
from algs.qrc import (
    AsyncQRC,
    MultiThreadedQRC,
    QRCConfig,
    SemiMDPQRC,
    SingleThreadedNonBlockingQRC,
    UpdateObservingQRC,
    qrc_learn_step,
)
from async_rl import AsyncEnvironment
from async_rl.plot_timelines import record_sim_trace


def test_qrc_scenarios_and_trace_reset() -> None:
    """QRC executes streaming learn on every transition across scenarios and zeros all traces on termination."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=10)
    obs_shape = raw_env.observation_space(env_params).shape

    qrc_cfg = QRCConfig(hidden_dim=32)
    qrc_workload = {"perceive": 4, "act": 2, "learn": 12}
    for cls, expect_overlap in (
        (AsyncQRC, False),
        (SingleThreadedNonBlockingQRC, False),
        (MultiThreadedQRC, True),
    ):
        agent, _ = cls.create(qrc_cfg, 2, obs_shape, jax.random.key(1), workload_ticks=qrc_workload)
        trace = record_sim_trace(agent, async_env, env_params, num_ticks=40)
        assert bool(trace["perceive_active"].any())
        assert bool(trace["act_active"].any())
        assert bool(trace["learn_active"].any())
        inference_active = trace["perceive_active"] | trace["act_active"]
        assert bool((inference_active & trace["learn_active"]).any()) is expect_overlap

    # Terminal step resets h_trace, grad_h_trace, and grad_q_trace to exact zero.
    qrc_agent, _ = AsyncQRC.create(qrc_cfg, 2, obs_shape, jax.random.key(2))
    obs = jnp.ones((4,), dtype=jnp.float32)
    new_q, new_h, h_tr, gh_tr, gq_tr, _ = qrc_learn_step(
        qrc_agent.apply_fn,
        qrc_agent.q_params,
        qrc_agent.h_params,
        qrc_agent.h_trace,
        qrc_agent.grad_h_trace,
        qrc_agent.grad_q_trace,
        obs,
        jnp.int32(0),
        jnp.float32(1.0),
        obs,
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.bool_(False),
        qrc_cfg,
    )
    assert float(jnp.abs(h_tr)) > 0.0
    _, _, h_tr_done, gh_tr_done, gq_tr_done, _ = qrc_learn_step(
        qrc_agent.apply_fn,
        new_q,
        new_h,
        h_tr,
        gh_tr,
        gq_tr,
        obs,
        jnp.int32(0),
        jnp.float32(1.0),
        obs,
        jnp.bool_(True),
        jnp.bool_(True),
        jnp.bool_(False),
        qrc_cfg,
    )
    assert float(jnp.abs(h_tr_done)) == 0.0
    assert sum(float(jnp.abs(leaf).sum()) for leaf in jax.tree.leaves(gq_tr_done)) == 0.0
    assert sum(float(jnp.abs(leaf).sum()) for leaf in jax.tree.leaves(gh_tr_done)) == 0.0


def test_semi_mdp_and_update_observing_qrc() -> None:
    """QRC Semi-MDP and update-observing (period-one flag always 1) run without special cases."""
    obs_shape = (4,)
    raw_obs = jnp.ones(obs_shape, dtype=jnp.float32)
    qrc_cfg = QRCConfig(hidden_dim=16)
    smdp_qrc, _ = SemiMDPQRC.create(qrc_cfg, 2, obs_shape, jax.random.key(2))
    obs_qrc, _ = UpdateObservingQRC.create(qrc_cfg, 2, obs_shape, jax.random.key(3))
    assert smdp_qrc.use_semi_mdp is True
    assert abs(smdp_qrc.agent_discount_factor - qrc_cfg.gamma) < 1e-6
    encoded_qrc = obs_qrc._encode_observation(raw_obs)
    assert encoded_qrc.shape == (4 + 1 + 1,)
    assert float(encoded_qrc[-1]) == 1.0


if __name__ == "__main__":
    test_qrc_scenarios_and_trace_reset()
    test_semi_mdp_and_update_observing_qrc()
