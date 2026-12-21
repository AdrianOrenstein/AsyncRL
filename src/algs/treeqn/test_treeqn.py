"""GPU tests for TreeQN and TreeAC scenarios, Semi-MDP discounting, and update-observing."""

from __future__ import annotations

import gymnax
import jax
import jax.numpy as jnp
from algs.treeqn import (
    AsyncTreeQN,
    MultiThreadedTreeQN,
    SemiMDPTreeQN,
    SingleThreadedNonBlockingTreeQN,
    TreeQNConfig,
    UpdateObservingTreeQN,
    discount_with_dones,
)
from async_rl import AsyncEnvironment
from async_rl.plot_timelines import record_sim_trace


def test_treeqn_scenarios() -> None:
    """TreeQN executes perceive -> decision_time_plan (Search) -> act -> background_plan across scenarios."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=10)
    obs_shape = raw_env.observation_space(env_params).shape

    tree_cfg = TreeQNConfig(nsteps=3, tree_depth=2, embedding_dim=32)
    tree_workload = {"perceive": 2, "decision_time_plan": 2, "act": 2, "background_plan": 12}
    for cls, expect_overlap in (
        (AsyncTreeQN, False),
        (SingleThreadedNonBlockingTreeQN, False),
        (MultiThreadedTreeQN, True),
    ):
        agent, _ = cls.create(tree_cfg, 2, obs_shape, jax.random.key(0), workload_ticks=tree_workload)
        trace = record_sim_trace(agent, async_env, env_params, num_ticks=60)
        assert bool(trace["perceive_active"].any())
        assert bool(trace["decision_time_plan_active"].any())
        assert bool(trace["act_active"].any())
        assert bool(trace["background_plan_active"].any())
        inference_active = trace["perceive_active"] | trace["decision_time_plan_active"] | trace["act_active"]
        assert bool((inference_active & trace["background_plan_active"]).any()) is expect_overlap


def test_semi_mdp_and_update_observing_treeqn() -> None:
    """Semi-MDP discounting and update-observing work across TreeQN and TreeAC."""
    # Semi-MDP discount_with_dones applies gamma**duration per step.
    rewards = jnp.asarray([1.0, 1.0], dtype=jnp.float32)
    dones = jnp.asarray([False, False], dtype=jnp.bool_)
    durations = jnp.asarray([2, 3], dtype=jnp.int32)
    semi_returns = discount_with_dones(rewards, dones, jnp.float32(10.0), gamma=0.9, durations=durations)
    expected_last = 1.0 + (0.9**3) * 10.0
    expected_first = 1.0 + (0.9**2) * expected_last
    assert jnp.allclose(semi_returns, jnp.asarray([expected_first, expected_last], dtype=jnp.float32), atol=1e-5)

    # TreeQN (Q-learning) and TreeAC (actor-critic) both initialize Semi-MDP and update-observing variants cleanly.
    obs_shape = (4,)
    raw_obs = jnp.ones(obs_shape, dtype=jnp.float32)
    for use_ac in (False, True):
        cfg = TreeQNConfig(tree_depth=2, embedding_dim=16, nsteps=4, use_actor_critic=use_ac)
        smdp_ag, _ = SemiMDPTreeQN.create(cfg, 2, obs_shape, jax.random.key(0))
        obs_ag, _ = UpdateObservingTreeQN.create(cfg, 2, obs_shape, jax.random.key(1))
        assert smdp_ag.use_semi_mdp is True
        assert abs(smdp_ag.agent_discount_factor - cfg.gamma) < 1e-6
        encoded = obs_ag._encode_observation(raw_obs)
        assert encoded.shape == (4 + 2 + 1,)
        assert float(encoded[-1]) == 1.0


if __name__ == "__main__":
    test_treeqn_scenarios()
    test_semi_mdp_and_update_observing_treeqn()
