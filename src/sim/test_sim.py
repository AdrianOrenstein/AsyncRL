"""GPU tests for AgentAsyncInterface, TimedMethod, generic scenarios, and period-stepping parity."""

from __future__ import annotations

import sys
import tempfile
import timeit
from pathlib import Path
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
from algs.agent import Agent
from algs.ppo import SemiMDPPPO
from algs.qrc import AsyncQRC, QRCConfig, SemiMDPQRC
from async_rl import AsyncEnvironment
from async_rl.plot_timelines import plot_sim_timeline, record_sim_trace
from flax import struct
from src.configs.ExpConfig import ExpConfig

from sim import (
    AgentAsyncInterface,
    EnvObservation,
    MultiThreadedAgent,
    SimAgent,
    SingleThreadedAgent,
    SingleThreadedNonBlockingAgent,
    TimedMethod,
    clear_all_tick_flags,
    timed_method,
)


def _load_test_ppo_config(rollout_steps: int = 8, num_mini_batch: int = 2) -> Any:
    """Load a compact jax_reference PPO config for fast GPU tests."""
    config_path = Path("/app/jax_reference/exp_configs/gymnax/ppo.yaml")
    overrides = [
        f"agent_config.rollout_steps={rollout_steps}",
        f"agent_config.num_mini_batch={num_mini_batch}",
        "agent_config.actor_network_config.shared_weights_blocks=False",
        "agent_config.actor_network_config.num_blocks=1",
        "agent_config.critic_network_config.shared_weights_blocks=False",
        "agent_config.critic_network_config.num_blocks=1",
    ]
    return ExpConfig.get_exp_configs(config_path, overrides).agent_config


def test_agent_and_async_interface_modes() -> None:
    """Base Agent runs pure Common Model steps while AgentAsyncInterface supports simulated and wall-clock timing.

    Bare Agent returns None action and separate learn and background_plan metrics with zero NaN masking.
    AgentAsyncInterface prices stages through estimate_ticks for jitted runs and supports timeit.default_timer.
    """
    sample_observation = jnp.zeros((4,), dtype=jnp.float32)

    # Pure Common Model Agent runs under jax.jit with separate learn and background_plan metrics.
    base_agent, rng = Agent.create(None, 2, False, (4,), jax.random.key(1))
    base_agent, action, metrics, rng = jax.jit(lambda agent, obs, key: agent.step(obs, key))(
        base_agent, sample_observation, rng
    )
    assert action is None
    assert metrics == {"learn": {}, "background_plan": {}}

    # AgentAsyncInterface supports both deterministic JAX ticks and real wall-clock timeit.default_timer.
    interface_agent, rng = AgentAsyncInterface.create(None, 2, False, (4,), rng)
    priced_agent = interface_agent.estimate_ticks(sample_observation, rng)
    priced_agent, simulated_action, simulated_ticks, simulated_metrics, simulated_timeline, rng = jax.jit(
        lambda agent, obs, key: agent.step(obs, key)
    )(priced_agent, sample_observation, rng)
    assert simulated_action is None
    assert int(simulated_ticks) == 1
    assert simulated_metrics == {"learn": {}, "background_plan": {}}
    assert set(simulated_timeline) == {"perceive", "learn", "background_plan", "decision_time_plan", "act"}

    wall_clock_agent = interface_agent.replace(timer=timeit.default_timer)
    _, _, wall_clock_seconds, _, wall_clock_timeline, _ = wall_clock_agent.step(sample_observation, rng)
    assert isinstance(wall_clock_seconds, float) and wall_clock_seconds >= 0.0
    assert set(wall_clock_timeline) == set(simulated_timeline)


def test_timed_method_four_piece_api_and_custom_sim_timeline() -> None:
    """TimedMethod supports start, step, ticks_left, cancel, and drives plot_sim_timeline for custom sim agents.

    Starting with t=5 and stepping once yields ticks_left=4 with hidden pending value.
    Calling cancel resets ticks_left to 0 and records discarded=True without mutating value.
    A minimal custom sim() agent using only perceive and act records and plots cleanly via plot_sim_timeline.
    """
    timer = TimedMethod.create(jnp.int32(0))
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

        def sim(self, observation: EnvObservation, rng: jax.Array):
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
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=10)
    custom_agent = _MinimalBlockingAgent(
        timers={
            "perceive": TimedMethod.create(jnp.zeros((4,), dtype=jnp.float32), default_ticks=3),
            "act": TimedMethod.create(jnp.int32(0), default_ticks=2),
        },
        last_action=jnp.int32(0),
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        preview_path = Path(tmp_dir) / "custom_sim_timeline_test.png"
        saved = plot_sim_timeline(custom_agent, async_env, env_params, preview_path, title="Custom blocking", num_ticks=30)
        assert saved.exists() and saved.stat().st_size > 1000


def test_generic_scenarios_without_ppo() -> None:
    """Any non-PPO SimAgent composes directly with blocking, non-blocking, and multi-threaded scenarios."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=10)

    # A non-PPO algorithm hooks into SingleThreadedAgent, SingleThreadedNonBlockingAgent, and MultiThreadedAgent cleanly.
    @struct.dataclass
    class _ToyBatchedAlg(SimAgent):
        step_count: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))

        @timed_method
        def perceive(self, observation: EnvObservation):
            return self, observation.observation

        @timed_method
        def act(self, agent_state: jax.Array, rng: jax.Array):
            return self, (agent_state[0] > 0).astype(jnp.int32), rng

        def _commit_transition(self, observation: EnvObservation, rng: jax.Array):
            del observation
            next_count = self.step_count + jnp.int32(1)
            full = (next_count % jnp.int32(2)) == 0
            agent = jax.lax.cond(
                full,
                lambda target: target.background_plan.start(jnp.int32(1)).replace(has_previous=jnp.bool_(False)),
                lambda target: target,
                self.replace(step_count=next_count),
            )
            return agent, jnp.float32(0.0), jnp.float32(0.0), rng

    @struct.dataclass
    class _ToyBlocking(SingleThreadedAgent, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyNonBlocking(SingleThreadedNonBlockingAgent, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyMultiThreaded(MultiThreadedAgent, _ToyBatchedAlg):
        pass

    for toy_cls, expect_overlap in ((_ToyBlocking, False), (_ToyNonBlocking, False), (_ToyMultiThreaded, True)):
        toy_agent = toy_cls(
            timers={
                "perceive": TimedMethod.create(jnp.zeros((4,), dtype=jnp.float32), default_ticks=4),
                "act": TimedMethod.create(jnp.int32(0), default_ticks=2),
                "background_plan": TimedMethod.create(jnp.int32(0), default_ticks=12),
            },
            previous_agent_state=jnp.zeros((4,), dtype=jnp.float32),
            previous_decision=jnp.int32(0),
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
        )
        toy_trace = record_sim_trace(toy_agent, async_env, env_params, num_ticks=50)
        assert bool(toy_trace["background_plan_active"].any())
        overlapped = bool(
            ((toy_trace["perceive_active"] | toy_trace["act_active"]) & toy_trace["background_plan_active"]).any()
        )
        assert overlapped is expect_overlap


def test_blocking_missed_step_folding_and_fast_period_parity() -> None:
    """Blocking updates and slow inference fold missed env steps, and step_one_env_period matches tick-by-tick sim."""
    experiments_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if experiments_dir not in sys.path:
        sys.path.insert(0, experiments_dir)
    from sweep import step_one_env_period

    raw_env, env_params = gymnax.make("CartPole-v1")
    obs_shape = raw_env.observation_space(env_params).shape

    # 1. Blocking QRC update folds missed env steps so SemiMDPQRC diverges from AsyncQRC.
    qrc_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=4)
    qrc_cfg = QRCConfig(hidden_dim=16)
    qrc_workload = {"perceive": 1, "act": 1, "learn": 12}

    def _run_qrc_ticks(agent_cls: type[AsyncQRC], num_ticks: int = 80):
        obs0, es0 = qrc_env.reset(jax.random.key(0), env_params)
        ag0, rk0 = agent_cls.create(qrc_cfg, 2, obs_shape, jax.random.key(1), workload_ticks=qrc_workload)
        eo0 = EnvObservation(obs0, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))

        def _tick(carry, idx):
            ag, es, eo, rk = carry
            ag, act, dt, metrics, _, rk = ag.sim(eo, rk)
            nobs, es, rew, done, info = qrc_env.step(
                jax.random.fold_in(jax.random.key(2), idx), es, act, env_params, dt=dt
            )
            neo = EnvObservation(nobs, jnp.float32(rew), jnp.bool_(done), jnp.bool_(False), jnp.bool_(info["obs_ready"]))
            return (ag, es, neo, rk), (ag.pending_duration, ~jnp.isnan(metrics["learn"][0]))

        final_carry, (durations, had_upd) = jax.jit(lambda c: jax.lax.scan(_tick, c, jnp.arange(num_ticks)))(
            (ag0, es0, eo0, rk0)
        )
        return final_carry[0], durations, int(had_upd.sum())

    async_qrc, async_durs, tick_qrc_updates = _run_qrc_ticks(AsyncQRC)
    smdp_qrc, smdp_durs, _ = _run_qrc_ticks(SemiMDPQRC)
    assert int(async_durs.max()) >= 2
    assert int(smdp_durs.max()) >= 2
    assert not all(
        bool(jnp.allclose(a, b))
        for a, b in zip(jax.tree.leaves(async_qrc.q_params), jax.tree.leaves(smdp_qrc.q_params), strict=True)
    )

    # 2. Slow inference (2E) folds missed steps while inference is active.
    slow_inf_env = AsyncEnvironment(raw_env, busy_action=0, environment_step_per_ticks=5)
    ppo_cfg = _load_test_ppo_config(rollout_steps=4, num_mini_batch=1)
    obs0, es0 = slow_inf_env.reset(jax.random.key(0), env_params)
    ag0, rk0 = SemiMDPPPO.create(
        ppo_cfg, 2, False, obs_shape, jax.random.key(1), workload_ticks={"perceive": 6, "act": 6, "background_plan": 8}
    )
    eo0 = EnvObservation(obs0, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))

    def _slow_tick(carry, idx):
        ag, es, eo, rk = carry
        ag, act, dt, _, _, rk = ag.sim(eo, rk)
        nobs, es, rew, done, info = slow_inf_env.step(
            jax.random.fold_in(jax.random.key(3), idx), es, act, env_params, dt=dt
        )
        neo = EnvObservation(nobs, jnp.float32(rew), jnp.bool_(done), jnp.bool_(False), jnp.bool_(info["obs_ready"]))
        return (ag, es, neo, rk), ag.pending_duration

    _, slow_durs = jax.jit(lambda c: jax.lax.scan(_slow_tick, c, jnp.arange(90)))((ag0, es0, eo0, rk0))
    assert int(slow_durs.max()) >= 2

    # 3. step_one_env_period matches tick-by-tick sim update count on QRC.
    obs0, es0 = qrc_env.reset(jax.random.key(0), env_params)
    ag0, rk0 = AsyncQRC.create(qrc_cfg, 2, obs_shape, jax.random.key(1), workload_ticks=qrc_workload)
    eo0 = EnvObservation(obs0, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))

    def _fast_period(carry, idx):
        ag, es, eo, ep_steps, m_sum, u_cnt, rk = carry
        rk, step_rk = jax.random.split(rk)
        ag, es, eo, _, done, ep_steps, m_sum, u_cnt = step_one_env_period(
            ag, es, eo, qrc_env, env_params, ep_steps, "learn", m_sum, u_cnt, step_rk
        )
        ep_steps = jnp.where(done, jnp.int32(0), ep_steps)
        return (ag, es, eo, ep_steps, m_sum, u_cnt, rk), None

    (_, _, _, _, _, fast_u_cnt, _), _ = jax.jit(lambda c: jax.lax.scan(_fast_period, c, jnp.arange(20)))(
        (ag0, es0, eo0, jnp.int32(0), jnp.zeros((2,), dtype=jnp.float32), jnp.float32(0.0), rk0)
    )
    assert int(fast_u_cnt) == tick_qrc_updates


if __name__ == "__main__":
    test_agent_and_async_interface_modes()
    test_timed_method_four_piece_api_and_custom_sim_timeline()
    test_generic_scenarios_without_ppo()
    test_blocking_missed_step_folding_and_fast_period_parity()
