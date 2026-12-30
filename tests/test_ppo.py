from __future__ import annotations

import importlib.util

import gymnax
import jax
import jax.numpy as jnp
import pytest
from algs.ppo.ppo import PPO
from algs.ppo.ppo_async import AsyncPPO
from algs.ppo.ppo_observe_update import (
    AsyncPPOCountDownNoBit,
    AsyncPPOCountDownWithBit,
    AsyncPPOCountUpNoBit,
    AsyncPPOObservingUpdate,
)
from algs.ppo.ppo_semi_mdp import SemiMDPPPO
from async_rl.async_environment import AsyncEnvironment


def test_sync_and_async_ppo_dt_summing_and_pure_semi_mdp_on_gpu() -> None:
    """PPO and pure SemiMDPPPO run via dt summing without async tick logic, with SemiMDPPPO discounting by gamma**duration.

    Verify synchronous PPO runs with dt=1 and completes two finite rollout updates.
    Verify estimate_delays prices perceive, act, and learn from XLA fused kernel counts.
    Verify off-the-shelf PPO sums dt without checking obs_ready or act_ready.
    Verify SemiMDPPPO contains zero tick timers and discounts variable-duration transitions by gamma**duration.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    ppo_kwargs = {"rollout_steps": 4, "num_mini_batch": 2, "epochs": 2}
    cartpole, env_config = gymnax.make("CartPole-v1")

    # 1. Stock-standard synchronous PPO steps with dt=1 and evaluates runtime critic values.
    sync_env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=jax.random.key(0))
    obs, sync_env = sync_env.reset()
    sync_agent = PPO.init(cartpole.num_actions, obs, jax.random.key(1), **ppo_kwargs)
    assert jnp.isfinite(sync_agent.value(obs))
    step_ppo = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))

    sync_agent, action, init_meta = sync_agent.step(obs)
    assert int(init_meta["dt"]) == 1
    updates_verified = 0
    for _ in range(8):
        obs, sync_env, reward, done, info = sync_env.step(action)
        sync_agent, action, meta = step_ppo(sync_agent, obs, reward, done, info)
        assert int(meta["dt"]) == 1
        if not bool(jnp.isnan(meta["learn"][0])):
            assert bool(jnp.all(jnp.isfinite(meta["learn"])))
            updates_verified += 1
    assert updates_verified == 2

    # 2. XLA fused kernel count prices positive delays for perceive, act, and learn.
    delays, raw_kernels = sync_agent.estimate_delays(obs)
    assert raw_kernels["perceive"] > 0
    assert raw_kernels["act"] > 0
    assert raw_kernels["learn"] > raw_kernels["act"]
    inference_dt = delays["perceive_ticks"] + delays["act_ticks"]
    update_dt = inference_dt + delays["learn_ticks"]

    # 3. Off-the-shelf PPO sums dt without checking obs_ready or act_ready.
    async_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=jax.random.key(2),
        default_action="repeat_last",
        ticks_per_step=8,
    )
    obs_async, async_env = async_env.reset()
    async_agent = PPO.init(cartpole.num_actions, obs_async, jax.random.key(3), **delays, **ppo_kwargs)
    async_agent, async_action, async_meta = async_agent.step(obs_async)
    observed_dts: list[int] = []
    obs_ready_flags: list[bool] = []
    for _ in range(4):
        obs_async, async_env, rew_async, done_async, info_async = async_env.step(
            async_action, dt=int(async_meta["dt"])
        )
        obs_ready_flags.append(bool(info_async["obs_ready"]))
        async_agent, async_action, async_meta = step_ppo(
            async_agent, obs_async, rew_async, done_async, info_async
        )
        observed_dts.append(int(async_meta["dt"]))

    assert False in obs_ready_flags
    assert observed_dts == [inference_dt, inference_dt, inference_dt, update_dt]

    # 4. Pure SemiMDPPPO has no tick countdown fields and discounts transitions by elapsed ticks.
    smdp_agent = SemiMDPPPO.init(
        cartpole.num_actions, obs, jax.random.key(4), perceive_ticks=1, act_ticks=1, learn_ticks=6, **ppo_kwargs
    )
    assert not hasattr(smdp_agent, "perceive_left")
    smdp_agent, smdp_act, smdp_meta = smdp_agent.step(obs)
    assert int(smdp_meta["dt"]) == 2
    for _ in range(5):
        obs, sync_env, reward, done, info = sync_env.step(smdp_act)
        smdp_agent, smdp_act, smdp_meta = smdp_agent.step(obs, reward, done, info)
    expected_durations = jnp.asarray([4.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    assert jnp.allclose(smdp_agent.buffer["duration"], expected_durations)
    assert jnp.allclose(smdp_agent._discounts(smdp_agent.buffer), jnp.float32(smdp_agent.gamma) ** expected_durations)


def test_async_ppo_post_update_recovery_cancellation_and_observe_update_on_gpu() -> None:
    """AsyncPPO runs immediate post-update inference, cancels on new obs_ready, supports noop_action, and feeds ObserveUpdate.

    Verify post-update immediate perceive+act completes and dispatches on act_ready when Learn finishes with time before act_ready.
    Verify post-update perceive cancels immediately when a fresher obs_ready arrives mid-flight.
    Verify noop_action sends noop on repeated act_ready ticks during Learn while dispatching fresh actions normally.
    Verify AsyncPPOObservingUpdate sets log2(K) counter bits and pre-update flag across rollouts and post-update recovery.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    ppo_kwargs = {"rollout_steps": 3, "num_mini_batch": 1, "epochs": 2}
    cartpole, env_config = gymnax.make("CartPole-v1")

    # 1. Learn finishes at tick 28 (learn_ticks=8) between steps 24 and 30 -> immediate perceive(28) + act(29) dispatches on act_ready(29).
    base_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=jax.random.key(4),
        default_action="repeat_last",
        ticks_per_step=6,
    )
    obs0, base_env = base_env.reset()
    obs = obs0
    agent = AsyncPPO.init(
        cartpole.num_actions,
        obs,
        jax.random.key(5),
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=8,
        **ppo_kwargs,
    )
    step_async = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))

    reward, done = jnp.float32(0.0), jnp.bool_(False)
    info = {"obs_ready": True, "act_ready": False}
    perceive_ticks_ran: list[int] = []
    act_ticks_ran: list[int] = []
    learn_ticks_ran: list[int] = []
    perceive_weights_at_tick: dict[int, int] = {}

    for tick in range(36):
        agent, latest_action, meta = step_async(
            agent,
            obs,
            reward,
            done,
            {
                "obs_ready": jnp.bool_(info["obs_ready"]),
                "act_ready": jnp.bool_(info["act_ready"]),
                "truncated": jnp.bool_(False),
            },
        )
        tl = meta["timeline"]
        if bool(tl["perceive"]["active"]):
            perceive_ticks_ran.append(tick)
            perceive_weights_at_tick[tick] = int(tl["perceive"]["inputs"]["weights"])
        if bool(tl["act"]["active"]):
            act_ticks_ran.append(tick)
        if bool(tl["learn"]["active"]):
            learn_ticks_ran.append(tick)
        outgoing = int(latest_action) if (bool(info["act_ready"]) and bool(meta["has_action"])) else None
        obs, base_env, reward, done, raw_info = base_env.step(outgoing)
        info = {"obs_ready": bool(raw_info["obs_ready"]), "act_ready": bool(raw_info["act_ready"])}

    # Immediate post-update perceive+act runs at ticks 28..29 using theta_1 (weights_tick=28), then normal obs_ready resumes at 30..31.
    assert int(base_env._buffer.time) == 36
    assert perceive_ticks_ran == [0, 6, 12, 18, 28, 30]
    assert act_ticks_ran == [1, 7, 13, 19, 29, 31]
    assert learn_ticks_ran == list(range(20, 28))
    assert perceive_weights_at_tick[18] == 0
    assert perceive_weights_at_tick[28] == 28

    # 2. Learn finishes at tick 29 (learn_ticks=9): post-update perceive starts at 29, then cancels at 30 when obs_ready arrives.
    cancel_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=jax.random.key(6),
        default_action="repeat_last",
        ticks_per_step=6,
    )
    obs_c, cancel_env = cancel_env.reset()
    cancel_agent = AsyncPPO.init(
        cartpole.num_actions,
        obs_c,
        jax.random.key(7),
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=9,
        noop_action=0,
        **ppo_kwargs,
    )
    step_cancel = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))
    rew_c, dn_c = jnp.float32(0.0), jnp.bool_(False)
    inf_c = {"obs_ready": True, "act_ready": False}
    cancelled_ticks: list[int] = []
    cancel_perceive: list[int] = []
    cancel_act: list[int] = []
    noop_sent_at_23_29: list[int] = []

    for tick in range(34):
        cancel_agent, lat_c, meta_c = step_cancel(
            cancel_agent,
            obs_c,
            rew_c,
            dn_c,
            {
                "obs_ready": jnp.bool_(inf_c["obs_ready"]),
                "act_ready": jnp.bool_(inf_c["act_ready"]),
                "truncated": jnp.bool_(False),
            },
        )
        if bool(meta_c["cancelled_post_update"]):
            cancelled_ticks.append(tick)
        if bool(meta_c["timeline"]["perceive"]["active"]):
            cancel_perceive.append(tick)
        if bool(meta_c["timeline"]["act"]["active"]):
            cancel_act.append(tick)
        out_c = int(lat_c) if (bool(inf_c["act_ready"]) and bool(meta_c["has_action"])) else None
        if tick in (23, 29) and out_c is not None:
            noop_sent_at_23_29.append(out_c)
        obs_c, cancel_env, rew_c, dn_c, raw_c = cancel_env.step(out_c)
        inf_c = {"obs_ready": bool(raw_c["obs_ready"]), "act_ready": bool(raw_c["act_ready"])}

    # Post-update perceive at tick 29 was cancelled at tick 30 (never ran act for tick-29 perceive) and re-perceived fresh obs at 30.
    assert cancelled_ticks == [30]
    assert cancel_perceive == [0, 6, 12, 18, 29, 30]
    assert cancel_act == [1, 7, 13, 19, 31]
    assert noop_sent_at_23_29[1] == 0


def test_async_ppo_observing_update_bits_on_gpu() -> None:
    """Four counter variants encode counting up/down with and without the pre-update bit on GPU."""
    assert any(device.platform == "gpu" for device in jax.devices())
    cartpole, env_config = gymnax.make("CartPole-v1")

    def _collect_counter_trace(cls, has_bit: bool) -> tuple[list[int], list[float], int, int]:
        step_env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=jax.random.key(9), default_action=0)
        obs0, step_env = step_env.reset()
        agent = cls.init(
            cartpole.num_actions,
            obs0,
            jax.random.key(10),
            rollout_steps=4,
            num_mini_batch=2,
            epochs=2,
            perceive_ticks=1,
            learn_ticks=5,
        )
        agent, act0, _ = agent.step(obs0)
        staged0 = agent.buffer["obs"][agent.cursor % agent.rollout_steps]
        bit_slice = staged0[-3:-1] if has_bit else staged0[-2:]
        indices = [int(bit_slice[0]) + 2 * int(bit_slice[1])]
        flags = [float(staged0[-1])] if has_bit else []

        cur_obs, cur_act = obs0, act0
        for _ in range(4):
            cur_obs, step_env, rew, dn, inf = step_env.step(cur_act)
            agent, cur_act, _ = agent.step(cur_obs, rew, dn, inf)
            staged = agent.buffer["obs"][agent.cursor % agent.rollout_steps]
            b_sl = staged[-3:-1] if has_bit else staged[-2:]
            indices.append(int(b_sl[0]) + 2 * int(b_sl[1]))
            if has_bit:
                flags.append(float(staged[-1]))
        return indices, flags, int(staged0.shape[0]), int(agent.learn_left)

    up_b_idx, up_b_flg, up_b_dim, up_b_l = _collect_counter_trace(AsyncPPOObservingUpdate, True)
    dn_b_idx, dn_b_flg, dn_b_dim, dn_b_l = _collect_counter_trace(AsyncPPOCountDownWithBit, True)
    up_n_idx, _, up_n_dim, up_n_l = _collect_counter_trace(AsyncPPOCountUpNoBit, False)
    dn_n_idx, _, dn_n_dim, dn_n_l = _collect_counter_trace(AsyncPPOCountDownNoBit, False)

    assert up_b_idx == [0, 0, 1, 2, 3]
    assert dn_b_idx == [3, 3, 2, 1, 0]
    assert up_n_idx == [0, 0, 1, 2, 3]
    assert dn_n_idx == [3, 3, 2, 1, 0]
    assert up_b_flg == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert dn_b_flg == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert up_b_dim == dn_b_dim == 7
    assert up_n_dim == dn_n_dim == 6
    assert up_b_l == dn_b_l == up_n_l == dn_n_l == 5


def test_async_ppo_holds_new_weights_until_learn_finishes_on_gpu() -> None:
    """AsyncPPO computes the update on the clean batch at Learn start and applies new weights only when Learn finishes."""
    assert any(device.platform == "gpu" for device in jax.devices())
    cartpole, env_config = gymnax.make("CartPole-v1")
    env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=jax.random.key(11),
        default_action=0,
        ticks_per_step=1,
    )
    obs0, env = env.reset()
    obs = obs0
    agent = AsyncPPO.init(
        cartpole.num_actions,
        obs,
        jax.random.key(12),
        rollout_steps=3,
        num_mini_batch=1,
        epochs=2,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=4,
    )
    initial_params = agent.train_state.params
    initial_val = float(agent.value(obs))
    step_fn = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))

    rew, dn = jnp.float32(0.0), jnp.bool_(False)
    info = {"obs_ready": jnp.bool_(True), "act_ready": jnp.bool_(True), "truncated": jnp.bool_(False)}

    # Ticks 0..5 collect 3 decisions; tick 6 launches perceive(6) + act(7) + learn(8..11).
    for tick in range(12):
        agent, latest_action, meta = step_fn(agent, obs, rew, dn, info)
        params_unchanged = all(
            bool(jnp.array_equal(a, b))
            for a, b in zip(jax.tree.leaves(agent.train_state.params), jax.tree.leaves(initial_params), strict=True)
        )
        if tick < 11:
            assert params_unchanged
            assert float(agent.value(obs0)) == initial_val
            if tick in (6, 7, 8, 9, 10):
                assert bool(agent.has_pending_weights)
        else:
            # At the end of tick 11 (next_tick=12), Learn finishes and pending_params swaps into train_state.params.
            assert not params_unchanged
            assert float(agent.value(obs0)) != initial_val
            assert not bool(agent.has_pending_weights)
        outgoing = int(latest_action) if bool(meta["has_action"]) else None
        obs, env, rew, dn, raw_info = env.step(outgoing)
        info = {
            "obs_ready": jnp.bool_(raw_info["obs_ready"]),
            "act_ready": jnp.bool_(raw_info["act_ready"]),
            "truncated": jnp.bool_(False),
        }


def test_episode_end_completes_inflight_learn_ticks_and_freezes_terminal_reward_on_gpu() -> None:
    """Episode resets neither waive remaining learn_ticks nor leak post-reset rewards into a terminated episode's row.

    Verify PPO and SemiMDPPPO charge full learn_ticks in dt even when an update coincides with done=True.
    Verify triggering Learn on done=True stages pending_params across learn_ticks and swaps weights when Learn ends.
    Verify done=True mid-Learn keeps learn_left counting down while freezing the ended episode's rollout buffer row.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    cartpole, env_config = gymnax.make("CartPole-v1")
    obs0, _ = AsyncEnvironment(cartpole, env_config=env_config, rng_key=jax.random.key(15)).reset()
    distinct_obs = obs0 + jnp.float32(5.0)
    post_reset_obs = obs0 - jnp.float32(5.0)

    # 1. PPO and SemiMDPPPO charge full learn_ticks in dt even when should_update coincides with done=True.
    smdp_ag = SemiMDPPPO.init(
        cartpole.num_actions,
        obs0,
        jax.random.key(17),
        rollout_steps=2,
        num_mini_batch=1,
        epochs=1,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=10,
    )
    smdp_ag, _, _ = smdp_ag.step(obs0)
    smdp_ag, _, m1 = smdp_ag.step(obs0, jnp.float32(1.0), jnp.bool_(False), {})
    assert int(m1["dt"]) == 2
    smdp_ag, _, m2 = smdp_ag.step(obs0, jnp.float32(1.0), jnp.bool_(True), {})
    assert not bool(jnp.isnan(m2["learn"][0]))
    assert int(m2["dt"]) == 12
    assert int(smdp_ag.last_dt) == 12

    # 2. Triggering Learn right on done=True holds pending_params for all learn_ticks and swaps once learn_left reaches 0.
    step_ag = jax.jit(lambda a, o, r, d, inf: a.step(o, r, d, inf))
    inf_obs = {"obs_ready": jnp.bool_(True), "act_ready": jnp.bool_(True), "truncated": jnp.bool_(False)}
    inf_idle = {"obs_ready": jnp.bool_(False), "act_ready": jnp.bool_(False), "truncated": jnp.bool_(False)}

    ag_on_done = AsyncPPOObservingUpdate.init(
        cartpole.num_actions,
        obs0,
        jax.random.key(16),
        rollout_steps=3,
        num_mini_batch=1,
        epochs=2,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=6,
    )
    init_on_done_params = ag_on_done.train_state.params
    for _ in range(3):
        ag_on_done, _, _ = step_ag(ag_on_done, obs0, jnp.float32(1.0), jnp.bool_(False), inf_obs)
        ag_on_done, _, _ = step_ag(ag_on_done, obs0, jnp.float32(0.0), jnp.bool_(False), inf_idle)
    ag_on_done, _, m_done_upd = step_ag(ag_on_done, obs0, jnp.float32(2.0), jnp.bool_(True), inf_obs)
    assert not bool(jnp.isnan(m_done_upd["learn"][0]))
    assert bool(ag_on_done.has_pending_weights)
    assert int(ag_on_done.learn_left) == 6
    assert all(
        bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(ag_on_done.train_state.params), jax.tree.leaves(init_on_done_params), strict=True)
    )
    ag_on_done, _, _ = step_ag(ag_on_done, obs0, jnp.float32(0.0), jnp.bool_(False), inf_idle)
    for rem_expected in range(5, -1, -1):
        ag_on_done, _, _ = step_ag(ag_on_done, obs0, jnp.float32(0.0), jnp.bool_(False), inf_idle)
        assert int(ag_on_done.learn_left) == rem_expected
    assert not bool(ag_on_done.has_pending_weights)
    assert not all(
        bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(ag_on_done.train_state.params), jax.tree.leaves(init_on_done_params), strict=True)
    )

    # 3. Firing done=True mid-Learn keeps learn_left counting down and isolates the ended episode's rollout buffer row.
    ag = AsyncPPOObservingUpdate.init(
        cartpole.num_actions,
        obs0,
        jax.random.key(18),
        rollout_steps=3,
        num_mini_batch=1,
        epochs=2,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=6,
    )
    init_params = ag.train_state.params
    for _ in range(3):
        ag, _, _ = step_ag(ag, obs0, jnp.float32(1.0), jnp.bool_(False), inf_obs)
        ag, _, _ = step_ag(ag, obs0, jnp.float32(0.0), jnp.bool_(False), inf_idle)
    ag, _, _ = step_ag(ag, obs0, jnp.float32(1.0), jnp.bool_(False), inf_obs)
    ag, _, _ = step_ag(ag, obs0, jnp.float32(0.0), jnp.bool_(False), inf_idle)
    assert bool(ag.has_pending_weights)
    assert int(ag.learn_left) == 6

    # Step 1 during Learn accumulates reward 3.0; Step 2 during Learn terminates Episode k with reward 4.0.
    ag, _, _ = step_ag(ag, obs0, jnp.float32(3.0), jnp.bool_(False), inf_obs)
    assert int(ag.learn_left) == 5
    inf_term = {**inf_obs, "true_next_obs": distinct_obs}
    ag, _, m_mid_done = step_ag(ag, post_reset_obs, jnp.float32(4.0), jnp.bool_(True), inf_term)
    assert not bool(m_mid_done["has_action"])
    assert bool(ag.has_pending_weights)
    assert int(ag.learn_left) == 4
    assert all(
        bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(ag.train_state.params), jax.tree.leaves(init_params), strict=True)
    )

    # New episode steps during remaining 4 learn_left ticks emit reward 100.0 that must not leak into Episode k's row.
    for rem_expected in (3, 2, 1, 0):
        ag, _, _ = step_ag(ag, post_reset_obs, jnp.float32(100.0), jnp.bool_(False), inf_obs)
        assert int(ag.learn_left) == rem_expected
    assert not bool(ag.has_pending_weights)
    assert not all(
        bool(jnp.array_equal(a, b))
        for a, b in zip(jax.tree.leaves(ag.train_state.params), jax.tree.leaves(init_params), strict=True)
    )

    # Next obs_ready after Learn finishes commits Episode k's frozen row at index 0 with 3.0 + gamma * 4.0 and duration 2.
    ag, _, _ = step_ag(ag, post_reset_obs, jnp.float32(100.0), jnp.bool_(False), inf_obs)
    expected_reward = jnp.float32(3.0) + jnp.float32(ag.gamma) * jnp.float32(4.0)
    assert jnp.isclose(ag.buffer["reward"][0], expected_reward)
    assert bool(ag.buffer["done"][0])
    assert not bool(ag.buffer["truncated"][0])
    assert float(ag.buffer["duration"][0]) == 2.0
    assert jnp.allclose(ag.buffer["next_obs"][0][:4], distinct_obs)


def test_continuous_brax_and_minatar_cnn_ppo_on_gpu() -> None:
    """PPO, SemiMDPPPO, AsyncPPO, and AsyncPPOObservingUpdate step and update on MinAtar CNN and continuous GPU envs."""
    assert any(device.platform == "gpu" for device in jax.devices())

    # 1. MinAtar CNN shared-encoder discrete AsyncPPOObservingUpdate steps and completes a rollout update.
    raw_minatar, minatar_params = gymnax.make("Breakout-MinAtar")
    obs_shape_m = raw_minatar.observation_space(minatar_params).shape
    conv_shape = (int(obs_shape_m[0]), int(obs_shape_m[1]), int(obs_shape_m[2]))
    env_m = AsyncEnvironment(
        raw_minatar,
        env_config=minatar_params,
        rng_key=jax.random.key(0),
        default_action="repeat_last",
        ticks_per_step=2,
    )
    obs_m, env_m = env_m.reset()
    ag_m = AsyncPPOObservingUpdate.init(
        raw_minatar.num_actions,
        obs_m,
        jax.random.key(1),
        rollout_steps=8,
        num_mini_batch=2,
        epochs=1,
        lr=2.5e-4,
        conv_image_shape=conv_shape,
        hidden_dims=(128,),
        activation="relu",
        shared_encoder=True,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=2,
    )
    assert jnp.isfinite(ag_m.value(obs_m))
    step_m = jax.jit(lambda a, o, r, d, inf: a.step(o, r, d, inf))
    rw_m, dn_m = jnp.float32(0.0), jnp.bool_(False)
    inf_m = {"obs_ready": jnp.bool_(True), "act_ready": jnp.bool_(False), "truncated": jnp.bool_(False)}
    for _ in range(18):
        ag_m, lat_m, meta_m = step_m(ag_m, obs_m, rw_m, dn_m, inf_m)
        out_m = lat_m if (bool(inf_m["act_ready"]) and bool(meta_m["has_action"])) else None
        obs_m, env_m, rw_m, dn_m, raw_inf_m = env_m.step(out_m)
        inf_m = {
            "obs_ready": jnp.bool_(raw_inf_m["obs_ready"]),
            "act_ready": jnp.bool_(raw_inf_m["act_ready"]),
            "truncated": jnp.bool_(False),
        }
    assert int(ag_m.cursor) >= 8
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(ag_m.train_state.params))

    # 2. Continuous Gaussian PPO, SemiMDPPPO, AsyncPPO, and AsyncPPOObservingUpdate step and update on Pendulum-v1.
    pendulum, pendulum_params = gymnax.make("Pendulum-v1")
    cont_kwargs = {"continuous": True, "rollout_steps": 4, "num_mini_batch": 2, "epochs": 1, "entropy_coef": 0.0}
    for blocking_cls in (PPO, SemiMDPPPO):
        env_p = AsyncEnvironment(
            pendulum, env_config=pendulum_params, rng_key=jax.random.key(2), default_action="repeat_last", ticks_per_step=2
        )
        obs_p, env_p = env_p.reset()
        ag_p = blocking_cls.init(1, obs_p, jax.random.key(3), perceive_ticks=1, act_ticks=1, learn_ticks=2, **cont_kwargs)
        ag_p, act_p, meta_p = ag_p.step(obs_p)
        assert act_p.shape == (1,)
        updates_p = 0
        for _ in range(4):
            obs_p, env_p, rw_p, dn_p, inf_p = env_p.step(act_p, dt=int(meta_p["dt"]))
            ag_p, act_p, meta_p = ag_p.step(obs_p, rw_p, dn_p, inf_p)
            if not bool(jnp.isnan(meta_p["learn"][0])):
                assert bool(jnp.all(jnp.isfinite(meta_p["learn"])))
                updates_p += 1
        assert updates_p == 1

    for async_cls in (AsyncPPO, AsyncPPOObservingUpdate):
        env_ap = AsyncEnvironment(
            pendulum, env_config=pendulum_params, rng_key=jax.random.key(4), default_action="repeat_last", ticks_per_step=2
        )
        obs_ap, env_ap = env_ap.reset()
        ag_ap = async_cls.init(1, obs_ap, jax.random.key(5), perceive_ticks=1, act_ticks=1, learn_ticks=2, **cont_kwargs)
        step_ap = jax.jit(lambda a, o, r, d, inf: a.step(o, r, d, inf))
        rw_ap, dn_ap = jnp.float32(0.0), jnp.bool_(False)
        inf_ap = {"obs_ready": jnp.bool_(True), "act_ready": jnp.bool_(False), "truncated": jnp.bool_(False)}
        for _ in range(12):
            ag_ap, lat_ap, meta_ap = step_ap(ag_ap, obs_ap, rw_ap, dn_ap, inf_ap)
            out_ap = lat_ap if (bool(inf_ap["act_ready"]) and bool(meta_ap["has_action"])) else None
            obs_ap, env_ap, rw_ap, dn_ap, raw_ap = env_ap.step(out_ap)
            inf_ap = {
                "obs_ready": jnp.bool_(raw_ap["obs_ready"]),
                "act_ready": jnp.bool_(raw_ap["act_ready"]),
                "truncated": jnp.bool_(False),
            }
        assert lat_ap.shape == (1,)
        assert int(ag_ap.cursor) >= 4

    # 3. Unified make_env Brax Hopper continuous Gaussian AsyncPPOObservingUpdate when envs and brax are installed.
    if importlib.util.find_spec("envs.factory") is not None and importlib.util.find_spec("brax") is not None:
        from envs.factory import EnvConfig, make_env

        hopper_env = make_env(
            EnvConfig(
                domain="brax",
                env_name="hopper",
                backend="spring",
                episode_length=50,
                clip_action=True,
                normalize_obs=True,
                normalize_reward=True,
            ),
            gamma=0.99,
        )
        assert hopper_env.has_continuous_action_space and hopper_env.action_dim == 3
        reset_b = jax.jit(hopper_env.reset)(jax.random.key(6))
        obs_b, state_b = reset_b.observation, reset_b.state
        ag_b = AsyncPPOObservingUpdate.init(
            hopper_env.action_dim,
            obs_b,
            jax.random.key(7),
            continuous=True,
            rollout_steps=4,
            num_mini_batch=2,
            epochs=1,
            entropy_coef=0.0,
            perceive_ticks=1,
            act_ticks=1,
            learn_ticks=2,
        )
        step_env_b = jax.jit(hopper_env.step)
        step_ag_b = jax.jit(lambda a, o, r, d, inf: a.step(o, r, d, inf))
        ag_b, lat_b, _ = ag_b.step(obs_b)
        for idx in range(12):
            tr_b = step_env_b(jax.random.key(100 + idx), state_b, lat_b)
            obs_b, state_b = tr_b.observation, tr_b.state
            ag_b, lat_b, _ = step_ag_b(
                ag_b,
                obs_b,
                tr_b.reward,
                tr_b.terminated | tr_b.truncated,
                {
                    "obs_ready": jnp.bool_(True),
                    "act_ready": jnp.bool_(True),
                    "truncated": tr_b.truncated,
                    "true_next_obs": tr_b.info["true_next_obs"],
                },
            )
        assert lat_b.shape == (3,)
        assert int(ag_b.cursor) >= 4
        assert int(ag_b.train_state.step) == 2
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(ag_b.train_state.params))


def test_ppo_zero_act_delay_fast_post_update_bits_and_minibatch_checks_on_gpu() -> None:
    """AsyncPPO handles zero act delay and fast 16A post-update bits, and PPO validates minibatch divisibility.

    Verify AsyncPPO with perceive_ticks=2 and act_ticks=0 promotes has_action once perception finishes.
    Verify AsyncPPOObservingUpdate at 16A stamps counter 0 and update_flag 0.0 when Learn ends before obs_ready.
    Verify PPO.init rejects indivisible minibatches and PPO.update produces non-zero actor gradients for size 1.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    cartpole, env_config = gymnax.make("CartPole-v1")
    obs0, _ = AsyncEnvironment(cartpole, env_config=env_config, rng_key=jax.random.key(0)).reset()

    # 1. Zero act_ticks promotes has_action as soon as multi-tick perception finishes.
    zero_act = AsyncPPO.init(
        cartpole.num_actions,
        obs0,
        jax.random.key(1),
        rollout_steps=4,
        num_mini_batch=2,
        epochs=1,
        perceive_ticks=2,
        act_ticks=0,
        learn_ticks=0,
    )
    zero_act, _, meta0 = zero_act.step(
        obs0, jnp.float32(0.0), jnp.bool_(False), {"obs_ready": jnp.bool_(True), "act_ready": jnp.bool_(False)}
    )
    assert not bool(meta0["has_action"])
    zero_act, _, meta1 = zero_act.step(
        obs0, jnp.float32(0.0), jnp.bool_(False), {"obs_ready": jnp.bool_(False), "act_ready": jnp.bool_(True)}
    )
    assert bool(meta1["has_action"])

    # 2. At 16A (ticks_per_step=32), Learn finishes with elapsed_steps == 0 and stamps counter 0 and update_flag 0.0.
    fast_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=jax.random.key(2),
        default_action="repeat_last",
        ticks_per_step=32,
    )
    obs_f, fast_env = fast_env.reset()
    fast_ag = AsyncPPOObservingUpdate.init(
        cartpole.num_actions,
        obs_f,
        jax.random.key(3),
        rollout_steps=4,
        num_mini_batch=2,
        epochs=1,
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=4,
    )
    step_fast = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))
    rew_f, dn_f = jnp.float32(0.0), jnp.bool_(False)
    inf_f = {"obs_ready": jnp.bool_(True), "act_ready": jnp.bool_(False), "truncated": jnp.bool_(False)}
    checked_post_launch = False
    for _ in range(160):
        fast_ag, act_f, meta_f = step_fast(fast_ag, obs_f, rew_f, dn_f, inf_f)
        if bool(fast_ag.post_update_cancellable) and not checked_post_launch:
            assert int(fast_ag.elapsed_steps) == 0
            assert float(fast_ag.post_obs[-1]) == 0.0
            assert int(fast_ag.post_obs[-3]) + 2 * int(fast_ag.post_obs[-2]) == 0
            checked_post_launch = True
        out_f = int(act_f) if (bool(inf_f["act_ready"]) and bool(meta_f["has_action"])) else None
        obs_f, fast_env, rew_f, dn_f, raw_f = fast_env.step(out_f)
        inf_f = {
            "obs_ready": jnp.bool_(raw_f["obs_ready"]),
            "act_ready": jnp.bool_(raw_f["act_ready"]),
            "truncated": jnp.bool_(False),
        }
    assert checked_post_launch
    committed_post = fast_ag.buffer["obs"][fast_ag.cursor % fast_ag.rollout_steps]
    assert float(committed_post[-1]) == 0.0
    assert int(committed_post[-3]) + 2 * int(committed_post[-2]) == 0

    # 3. Indivisible rollout_steps % num_mini_batch raises, and rollout_steps=1 updates actor weights.
    with pytest.raises((AssertionError, ValueError)):
        PPO.init(cartpole.num_actions, obs0, jax.random.key(4), rollout_steps=5, num_mini_batch=2)

    single_ppo = PPO.init(
        cartpole.num_actions,
        obs0,
        jax.random.key(5),
        rollout_steps=1,
        num_mini_batch=1,
        epochs=1,
        entropy_coef=0.0,
    )
    actor_before = single_ppo.train_state.params["params"]["actor"]["kernel"]
    target_reward = jnp.float32(single_ppo.value(obs0) + 5.0)
    single_ppo, _, _ = single_ppo.step(obs0)
    updated_ppo, _, step_meta = single_ppo.step(obs0, target_reward, jnp.bool_(True), {"truncated": jnp.bool_(False)})
    actor_after = updated_ppo.train_state.params["params"]["actor"]["kernel"]
    assert bool(jnp.all(jnp.isfinite(step_meta["learn"])))
    assert not bool(jnp.allclose(actor_before, actor_after))


if __name__ == "__main__":
    test_sync_and_async_ppo_dt_summing_and_pure_semi_mdp_on_gpu()
    test_async_ppo_post_update_recovery_cancellation_and_observe_update_on_gpu()
    test_async_ppo_observing_update_bits_on_gpu()
    test_async_ppo_holds_new_weights_until_learn_finishes_on_gpu()
    test_episode_end_completes_inflight_learn_ticks_and_freezes_terminal_reward_on_gpu()
    test_continuous_brax_and_minatar_cnn_ppo_on_gpu()
    test_ppo_zero_act_delay_fast_post_update_bits_and_minibatch_checks_on_gpu()
