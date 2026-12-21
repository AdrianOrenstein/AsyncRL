"""GPU tests for reusable agent designs, blocking missed-step folding, and period-stepping parity."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
from async_rl import AsyncEnvironment
from async_rl.plot_timelines import record_sim_trace
from flax import struct
from interfaces import AgentAsyncInterface
from sim import EnvObservation, TimedMethod, timed_method
from src.configs.ExpConfig import ExpConfig

from algs.agent_designs import (
    MultiThreadedPerceiveAndUpdate,
    ObserveUpdate,
    SemiMDP,
    SingleThreaded,
    SingleThreadedNonBlocking,
    SingleThreadedNonBlockingDrop,
    SingleThreadedRescheduled,
    SingleThreadedStaleObs,
    accumulate_discounted_reward,
    encode_update_schedule,
    replace_missed_interaction,
    schedule_bit_count,
)
from algs.ppo import SemiMDPPPO
from algs.qrc import AsyncQRC, QRCConfig, SemiMDPQRC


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


def test_generic_agent_designs_without_ppo() -> None:
    """Any algorithm composes with all single-threaded, multi-threaded, SemiMDP, and ObserveUpdate designs."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=10)

    @struct.dataclass
    class _ToyBatchedAlg(AgentAsyncInterface):
        step_count: jax.Array = struct.field(kw_only=True, default_factory=lambda: jnp.int32(0))

        def _empty_learn_metrics(self) -> jax.Array:
            return jnp.float32(jnp.nan)

        def _empty_plan_metrics(self) -> jax.Array:
            return jnp.float32(jnp.nan)

        def _encode_observation(self, environment_observation: jax.Array) -> jax.Array:
            return jnp.asarray(environment_observation, dtype=jnp.float32)

        @timed_method
        def perceive(self, observation: EnvObservation):
            return self, self._encode_observation(observation.observation)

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
    class _ToyBlocking(SingleThreaded, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyStaleObs(SingleThreadedStaleObs, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyNonBlocking(SingleThreadedNonBlocking, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyNonBlockingDrop(SingleThreadedNonBlockingDrop, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyRescheduled(SingleThreadedRescheduled, _ToyBatchedAlg):
        pass

    @struct.dataclass
    class _ToyMultiThreaded(MultiThreadedPerceiveAndUpdate, _ToyBatchedAlg):
        pass

    for toy_cls, expect_overlap, extra_kwargs in (
        (_ToyBlocking, False, {}),
        (_ToyStaleObs, False, {}),
        (_ToyNonBlocking, False, {}),
        (_ToyNonBlockingDrop, False, {}),
        (_ToyRescheduled, False, {"deferred_update": jnp.int32(0)}),
        (_ToyMultiThreaded, True, {}),
    ):
        toy_agent = toy_cls(
            timers={
                "perceive": TimedMethod.init(jnp.zeros((4,), dtype=jnp.float32), default_ticks=4),
                "act": TimedMethod.init(jnp.int32(0), default_ticks=2),
                "background_plan": TimedMethod.init(jnp.int32(0), default_ticks=12),
            },
            previous_agent_state=jnp.zeros((4,), dtype=jnp.float32),
            previous_decision=jnp.int32(0),
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
            **extra_kwargs,
        )
        toy_trace = record_sim_trace(toy_agent, async_env, env_params, num_ticks=50)
        assert bool(toy_trace["background_plan_active"].any())
        overlapped = bool(
            ((toy_trace["perceive_active"] | toy_trace["act_active"]) & toy_trace["background_plan_active"]).any()
        )
        assert overlapped is expect_overlap

    # Verify SemiMDP helpers and ObserveUpdate encoding utilities directly.
    prev_tr = (jnp.zeros((2,)), jnp.float32(1.0), jnp.bool_(False), {})
    next_tr = (jnp.ones((2,)), jnp.float32(2.0), jnp.bool_(True), {})
    _, acc_rew, acc_done, _ = accumulate_discounted_reward(prev_tr, next_tr, jnp.int32(2), jnp.float32(0.5))
    _, rep_rew, rep_done, _ = replace_missed_interaction(prev_tr, next_tr, jnp.int32(2), jnp.float32(0.5))
    assert jnp.allclose(acc_rew, jnp.float32(1.5))
    assert bool(acc_done) is True
    assert jnp.allclose(rep_rew, jnp.float32(2.0))
    assert bool(rep_done) is True

    assert schedule_bit_count(4) == 2
    encoded = encode_update_schedule(jnp.asarray([3.0, 4.0]), jnp.int32(3), 4)
    assert encoded.shape == (5,)
    assert jnp.allclose(encoded, jnp.asarray([3.0, 4.0, 1.0, 1.0, 1.0]))
    assert issubclass(SemiMDP, AgentAsyncInterface)
    assert issubclass(ObserveUpdate, AgentAsyncInterface)


def test_blocking_missed_step_folding_and_fast_period_parity() -> None:
    """Blocking updates and slow inference fold missed env steps, and step_one_env_period matches tick-by-tick sim."""
    experiments_dir = str(Path(__file__).resolve().parents[3] / "experiments")
    if experiments_dir not in sys.path:
        sys.path.insert(0, experiments_dir)
    from sweep import step_one_env_period

    raw_env, env_params = gymnax.make("CartPole-v1")
    obs_shape = raw_env.observation_space(env_params).shape

    # 1. Blocking QRC update folds missed env steps so SemiMDPQRC diverges from AsyncQRC.
    qrc_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=4)
    qrc_cfg = QRCConfig(hidden_dim=16)
    qrc_workload = {"perceive": 1, "act": 1, "learn": 12}

    def _run_qrc_ticks(agent_cls: type[AsyncQRC], num_ticks: int = 80):
        obs0, es0 = qrc_env.reset(jax.random.key(0), env_params)
        ag0, rk0 = agent_cls.init(qrc_cfg, 2, obs_shape, jax.random.key(1), workload_ticks=qrc_workload)
        eo0 = EnvObservation(obs0, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))

        def _tick(carry, idx):
            ag, es, eo, rk = carry
            ag, act, dt, metrics, _, rk = ag.schedule(eo, rk)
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
    slow_inf_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=5)
    ppo_cfg = _load_test_ppo_config(rollout_steps=4, num_mini_batch=1)
    obs0, es0 = slow_inf_env.reset(jax.random.key(0), env_params)
    ag0, rk0 = SemiMDPPPO.init(
        ppo_cfg, 2, False, obs_shape, jax.random.key(1), workload_ticks={"perceive": 6, "act": 6, "background_plan": 8}
    )
    eo0 = EnvObservation(obs0, jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))

    def _slow_tick(carry, idx):
        ag, es, eo, rk = carry
        ag, act, dt, _, _, rk = ag.schedule(eo, rk)
        nobs, es, rew, done, info = slow_inf_env.step(
            jax.random.fold_in(jax.random.key(3), idx), es, act, env_params, dt=dt
        )
        neo = EnvObservation(nobs, jnp.float32(rew), jnp.bool_(done), jnp.bool_(False), jnp.bool_(info["obs_ready"]))
        return (ag, es, neo, rk), ag.pending_duration

    _, slow_durs = jax.jit(lambda c: jax.lax.scan(_slow_tick, c, jnp.arange(90)))((ag0, es0, eo0, rk0))
    assert int(slow_durs.max()) >= 2

    # 3. step_one_env_period matches tick-by-tick sim update count on QRC.
    obs0, es0 = qrc_env.reset(jax.random.key(0), env_params)
    ag0, rk0 = AsyncQRC.init(qrc_cfg, 2, obs_shape, jax.random.key(1), workload_ticks=qrc_workload)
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
    test_generic_agent_designs_without_ppo()
    test_blocking_missed_step_folding_and_fast_period_parity()
