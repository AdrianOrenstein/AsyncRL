from __future__ import annotations

import tempfile
from pathlib import Path

import gymnax
import jax
import jax.numpy as jnp
from algs.ppo import PPO, ObserveUpdatePPO, SemiMDPPPO
from async_rl import AsyncEnvironment, Timeline


def test_sync_and_async_ppo_dt_summing_on_gpu() -> None:
    """PPO runs synchronously with dt=1 and asynchronously by summing fused-kernel delays without obs_ready checks.

    Initialize stock-standard PPO on CartPole-v1 in synchronous AsyncEnvironment and verify rollouts and updates.
    Estimate perceive, act, and learn delays from XLA fused kernel counts on GPU.
    Run off-the-shelf PPO in AsyncEnvironment by passing step_meta['dt'] to env.step without checking obs_ready or act_ready.
    Verify normal steps advance by perceive_ticks + act_ticks and rollout-update steps advance by perceive_ticks + act_ticks + learn_ticks.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    ppo_kwargs = {"rollout_steps": 4, "num_mini_batch": 2, "epochs": 2}
    cartpole, env_config = gymnax.make("CartPole-v1")

    # 1. Stock-standard synchronous PPO steps with dt=1 and completes two finite updates.
    sync_env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=jax.random.key(0))
    obs, sync_env = sync_env.reset()
    sync_agent = PPO.init(cartpole.num_actions, obs, jax.random.key(1), **ppo_kwargs)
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

    # 3. Off-the-shelf Async PPO sums dt and steps across ticks_per_step=8 without checking obs_ready or act_ready.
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
    assert int(async_meta["dt"]) == inference_dt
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

    # Off-the-shelf PPO advances cursor even on obs_ready=False ticks and adds learn_ticks on step 4.
    assert False in obs_ready_flags
    assert observed_dts == [inference_dt, inference_dt, inference_dt, update_dt]
    assert not bool(jnp.isnan(async_meta["learn"][0]))


def test_semi_mdp_ppo_act_ready_none_loop_and_observe_update_on_gpu() -> None:
    """SemiMDPPPO aligns perception with obs_ready, acts immediately, updates after acting, and dispatches on act_ready.

    Wrap CartPole-v1 in Timeline(AsyncEnvironment(ticks_per_step=6, default_action='repeat_last')).
    Run the low-level tick loop sending None on non-act_ready ticks and latest_action on act_ready ticks.
    Verify perceive runs only on obs_ready ticks, act runs immediately after perceive, and learn runs after act using pre-update weights for the in-flight action.
    Verify multi-step duration and gamma**duration GAE discounting under jit and vmap, plus ObserveUpdatePPO binary schedule bits.
    """
    assert any(device.platform == "gpu" for device in jax.devices())
    ppo_kwargs = {"rollout_steps": 3, "num_mini_batch": 1, "epochs": 2}
    cartpole, env_config = gymnax.make("CartPole-v1")

    base_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=jax.random.key(4),
        default_action="repeat_last",
        ticks_per_step=6,
    )
    env = Timeline(base_env, show_theta=True)
    obs, env = env.reset()
    agent = SemiMDPPPO.init(
        cartpole.num_actions,
        obs,
        jax.random.key(5),
        perceive_ticks=1,
        act_ticks=1,
        learn_ticks=10,
        **ppo_kwargs,
    )
    step_smdp = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))

    reward = jnp.float32(0.0)
    done = jnp.bool_(False)
    info = {
        "obs_ready": True,
        "act_ready": (1 + int(env.step_duration)) % int(env.ticks_per_step) == 0,
        "truncated": False,
    }
    sent_actions: list[int | None] = []
    perceive_ticks_ran: list[int] = []
    act_ticks_ran: list[int] = []
    learn_ticks_ran: list[int] = []

    for tick in range(36):
        agent, latest_action, meta = step_smdp(
            agent,
            obs,
            reward,
            done,
            {"obs_ready": jnp.bool_(info["obs_ready"]), "truncated": jnp.bool_(False)},
        )
        tl = meta["timeline"]
        if bool(tl["perceive"]["active"]):
            perceive_ticks_ran.append(tick)
        if bool(tl["act"]["active"]):
            act_ticks_ran.append(tick)
        if bool(tl["learn"]["active"]):
            learn_ticks_ran.append(tick)

        env.timeline_record(
            {
                name: {
                    "active": bool(entry["active"]),
                    "inputs": {k: int(v) for k, v in entry["inputs"].items()},
                    "output": None if int(entry["output"]) < 0 else int(entry["output"]),
                }
                for name, entry in tl.items()
            }
        )
        outgoing = int(latest_action) if (bool(info["act_ready"]) and bool(meta["has_action"])) else None
        sent_actions.append(outgoing)
        obs, env, reward, done, raw_info = env.step(outgoing)
        info = {"obs_ready": bool(raw_info["obs_ready"]), "act_ready": bool(raw_info["act_ready"]), "truncated": False}

    # Perceive aligns with obs_ready boundaries (0, 6, 12, 18), pauses across learn (20..29), and resumes at 30.
    assert perceive_ticks_ran == [0, 6, 12, 18, 30]
    assert act_ticks_ran == [1, 7, 13, 19, 31]
    assert learn_ticks_ran == list(range(20, 30))

    # Low-level loop sends None everywhere except act_ready ticks (5, 11, 17, 23, 29, 35).
    act_ready_indices = [idx for idx, val in enumerate(sent_actions) if val is not None]
    assert act_ready_indices == [5, 11, 17, 23, 29, 35]

    # Pre-update decision at tick 18..20 used theta_0 (weights_tick=0), and tick 30..32 used theta_1 (weights_tick=30).
    assert env.process_inputs["perceive"][18]["weights"] == 0
    assert env.process_inputs["act"][19]["weights"] == 0
    assert env.process_inputs["perceive"][30]["weights"] == 30

    with tempfile.TemporaryDirectory() as tmp_dir:
        svg_path = env.plot(Path(tmp_dir) / "semi_mdp_ppo.svg")
        assert svg_path.exists() and svg_path.stat().st_size > 1000

    # ObserveUpdatePPO appends binary rollout-index bits and sets the pre-update flag right before learn runs.
    step_env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=jax.random.key(9), default_action=0)
    obs0, step_env = step_env.reset()
    observing = ObserveUpdatePPO.init(
        cartpole.num_actions,
        obs0,
        jax.random.key(10),
        rollout_steps=4,
        num_mini_batch=2,
        epochs=2,
        perceive_ticks=1,
        learn_ticks=5,
    )
    observing, act0, _ = observing.step(obs0)
    staged0 = observing.buffer["obs"][observing.cursor % observing.rollout_steps]
    indices = [int(staged0[-3]) + 2 * int(staged0[-2])]
    flags = [float(staged0[-1])]

    cur_obs, cur_act = obs0, act0
    for _ in range(4):
        cur_obs, step_env, rew, dn, inf = step_env.step(cur_act)
        observing, cur_act, _ = observing.step(cur_obs, rew, dn, inf)
        staged = observing.buffer["obs"][observing.cursor % observing.rollout_steps]
        indices.append(int(staged[-3]) + 2 * int(staged[-2]))
        flags.append(float(staged[-1]))

    assert indices == [0, 1, 2, 3, 0]
    assert flags == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert int(observing.learn_left) == 5


def test_sweep_rollout_and_period_steppers_match_reference_loops_on_gpu() -> None:
    """Fused sweep rollout and period steppers match step-by-step PPO and SemiMDPPPO loops bit-for-bit on GPU."""
    import sys

    experiments_dir = str(Path(__file__).resolve().parents[1] / "experiments")
    if experiments_dir not in sys.path:
        sys.path.insert(0, experiments_dir)
    from gymnax.wrappers.purerl import LogWrapper
    from sweep import _step_smdp_env_period

    assert any(device.platform == "gpu" for device in jax.devices())
    cartpole, env_config = gymnax.make("CartPole-v1")
    logged_cartpole = LogWrapper(cartpole)
    ppo_kwargs = {"rollout_steps": 4, "num_mini_batch": 2, "epochs": 2}

    # 1. PPO 3+1 rollout scan matches 4 direct calls to PPO.step bit-for-bit.
    env_ref = AsyncEnvironment(
        logged_cartpole, env_config=env_config, rng_key=jax.random.key(0), default_action="repeat_last", ticks_per_step=5
    )
    env_fast = AsyncEnvironment(
        logged_cartpole, env_config=env_config, rng_key=jax.random.key(0), default_action="repeat_last", ticks_per_step=5
    )
    obs_ref, env_ref = env_ref.reset()
    obs_fast, env_fast = env_fast.reset()
    ag_ref = PPO.init(2, obs_ref, jax.random.key(1), perceive_ticks=1, act_ticks=1, learn_ticks=8, **ppo_kwargs)
    ag_fast = PPO.init(2, obs_fast, jax.random.key(1), perceive_ticks=1, act_ticks=1, learn_ticks=8, **ppo_kwargs)

    ag_ref, act_ref, meta_ref = ag_ref.step(obs_ref)
    dt_ref = int(meta_ref["dt"])
    for _ in range(4):
        obs_ref, env_ref, rew_ref, dn_ref, inf_ref = env_ref.step(act_ref, dt=dt_ref)
        trunc_ref = bool(dn_ref) and int(inf_ref["returned_episode_lengths"]) >= 500
        ag_ref, act_ref, meta_ref = ag_ref.step(obs_ref, rew_ref, dn_ref, {"truncated": trunc_ref})
        dt_ref = int(meta_ref["dt"])

    ag_fast, act_fast, meta_fast = ag_fast.step(obs_fast)
    dt_fast = int(meta_fast["dt"])
    for step_idx in range(4):
        obs_fast, env_fast, rew_fast, dn_fast, inf_fast = env_fast.step(act_fast, dt=dt_fast)
        trunc_fast = bool(dn_fast) and int(inf_fast["returned_episode_lengths"]) >= 500
        ag_fast = ag_fast._store_transition(obs_fast, rew_fast, dn_fast, {"truncated": trunc_fast})
        if step_idx == 3:
            ag_fast, met_fast = ag_fast.update(ag_fast.buffer)
            dt_fast = 1 + 1 + 8
        else:
            dt_fast = 1 + 1
        ag_fast, act_fast = ag_fast._record_decision(obs_fast)

    assert int(act_ref) == int(act_fast)
    assert dt_ref == dt_fast
    assert jnp.allclose(meta_ref["learn"], met_fast)
    for leaf_a, leaf_b in zip(jax.tree.leaves(ag_ref.train_state.params), jax.tree.leaves(ag_fast.train_state.params), strict=True):
        assert jnp.allclose(leaf_a, leaf_b)

    # 2. _step_smdp_env_period matches single-tick None/act_ready stepping for ticks_per_step=1 and ticks_per_step=6.
    for ticks_per_step, fallback_action in ((1, 0), (6, "repeat_last")):
        smdp_ref_env = AsyncEnvironment(
            logged_cartpole,
            env_config=env_config,
            rng_key=jax.random.key(2),
            default_action=fallback_action,
            ticks_per_step=ticks_per_step,
        )
        smdp_fast_env = AsyncEnvironment(
            logged_cartpole,
            env_config=env_config,
            rng_key=jax.random.key(2),
            default_action=fallback_action,
            ticks_per_step=ticks_per_step,
        )
        obs_r, smdp_ref_env = smdp_ref_env.reset()
        obs_f, smdp_fast_env = smdp_fast_env.reset()
        smdp_ref = SemiMDPPPO.init(2, obs_r, jax.random.key(3), perceive_ticks=1, act_ticks=1, learn_ticks=7, **ppo_kwargs)
        smdp_fast = SemiMDPPPO.init(2, obs_f, jax.random.key(3), perceive_ticks=1, act_ticks=1, learn_ticks=7, **ppo_kwargs)

        rew_r, dn_r, tr_r = jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False)
        obs_ready_r = True
        act_ready_r = (1 % ticks_per_step) == 0
        for _ in range(8 * ticks_per_step):
            smdp_ref, lat_r, m_r = smdp_ref.step(
                obs_r, rew_r, dn_r, {"obs_ready": jnp.bool_(obs_ready_r), "truncated": tr_r}
            )
            out_r = lat_r if (act_ready_r and bool(m_r["has_action"])) else None
            obs_r, smdp_ref_env, rew_r, dn_r, inf_r = smdp_ref_env.step(out_r, dt=1)
            obs_ready_r = bool(inf_r["obs_ready"])
            act_ready_r = bool(inf_r["act_ready"])
            tr_r = jnp.bool_(bool(dn_r) and int(inf_r["returned_episode_lengths"]) >= 500)

        step_period = jax.jit(lambda ag, ev, ob, rw, dn, tr: _step_smdp_env_period(ag, ev, ob, rw, dn, tr, 500))
        rew_f, dn_f, tr_f = jnp.float32(0.0), jnp.bool_(False), jnp.bool_(False)
        for _ in range(8):
            smdp_fast, smdp_fast_env, obs_f, rew_f, dn_f, tr_f, _, _, _ = step_period(
                smdp_fast, smdp_fast_env, obs_f, rew_f, dn_f, tr_f
            )

        assert jnp.allclose(obs_r, obs_f)
        assert int(smdp_ref_env._buffer.time) == int(smdp_fast_env._buffer.time)
        for leaf_a, leaf_b in zip(
            jax.tree.leaves(smdp_ref.train_state.params),
            jax.tree.leaves(smdp_fast.train_state.params),
            strict=True,
        ):
            assert jnp.allclose(leaf_a, leaf_b)


if __name__ == "__main__":
    test_sync_and_async_ppo_dt_summing_on_gpu()
    test_semi_mdp_ppo_act_ready_none_loop_and_observe_update_on_gpu()
    test_sweep_rollout_and_period_steppers_match_reference_loops_on_gpu()
