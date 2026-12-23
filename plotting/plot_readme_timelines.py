from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
import tyro
from algs.agent_designs import MultiThreadedPerceiveAndUpdate, SingleThreaded, SingleThreadedNonBlocking
from algs.ppo import PPOBase, PPOConfig
from algs.treeqn import TreeQNBase, TreeQNConfig
from async_rl import AsyncEnvironment, Timeline


@dataclass(frozen=True)
class ReadmePlotArgs:
    """CLI options for generating README timeline SVGs and optional PDF inspection previews."""

    output_dir: Path = Path(__file__).resolve().parents[1] / "imgs"
    """Destination folder for SVG figures embedded in README.md."""
    preview_dir: Path | None = None
    """Optional folder for PDF previews used during visual inspection."""
    width_inches: float = 6.5
    """Target figure width in inches."""


def _save_both(
    timeline: Timeline,
    stem: str,
    args: ReadmePlotArgs,
    **plot_kwargs: Any,
) -> None:
    """Render timeline to SVG in output_dir and optionally to PDF in preview_dir."""
    timeline.plot(args.output_dir / f"{stem}.svg", width_inches=args.width_inches, **plot_kwargs)
    if args.preview_dir is not None:
        timeline.plot(args.preview_dir / f"{stem}.pdf", width_inches=args.width_inches, **plot_kwargs)


def _render_sync_and_dt_figures(args: ReadmePlotArgs) -> None:
    """Render the introductory sync, dt=1 wait, dt=2 just-in-time, and Timeline helper figures."""
    cartpole, env_params = gymnax.make("CartPole-v1")

    # 1. Synchronous alternating Agent Step -> Step loop.
    tl_sync = Timeline(title="Synchronous agent-environment loop", env_step_rate=2, step_duration=1)
    for _ in range(4):
        tl_sync({"agent_step": True}, dt=1, info={"new_observation": False})
        tl_sync({}, dt=1, info={"new_observation": True})
    _save_both(tl_sync, "sync_agent_step", args)

    # 2. Asynchronous dt=1: action finishes early and waits horizontally for Step.
    tl_dt1 = Timeline(title="Processing time dt = 1 tick (action waits for Step)", env_step_rate=3, step_duration=1)
    for _ in range(4):
        tl_dt1({"agent_step": True}, dt=1, info={"new_observation": False})
        tl_dt1({}, dt=1, info={"new_observation": False})
        tl_dt1({}, dt=1, info={"new_observation": True})
    _save_both(tl_dt1, "dt1_action_wait", args)

    # 3. Asynchronous dt=2: action finishes right as Step starts (just in time).
    tl_dt2 = Timeline(
        title="Processing time dt = 2 ticks (action arrives just in time)", env_step_rate=3, step_duration=1
    )
    for _ in range(4):
        tl_dt2({"agent_step": True}, dt=2, info={"new_observation": False})
        tl_dt2({}, dt=1, info={"new_observation": True})
    _save_both(tl_dt2, "dt2_just_in_time", args)

    # 4. Copy the Functional Common Model diagram from the paper assets.
    common_model_src = Path(__file__).resolve().parents[2] / "paper" / "imgs" / "functional_common_model_of_an_agent.svg"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(common_model_src, args.output_dir / "functional_common_model_of_an_agent.svg")

    # 5. Exact README Timeline helper example with relative process ranges and idle time.
    _render_timeline_helper_example(args)


def _render_timeline_helper_example(args: ReadmePlotArgs) -> None:
    """Render the README Timeline helper example using relative process ranges with idle time."""
    cartpole, env_params = gymnax.make("CartPole-v1")
    env_step_ticks = 10
    process_ranges = {
        "perceive": (0, 3),
        "act": (3, 5),
        "learn": (5, 7),
    }
    async_env = AsyncEnvironment(cartpole, environment_tick_rate=1, agent_tick_rate=env_step_ticks)
    rng = jax.random.PRNGKey(0)
    rng, reset_key = jax.random.split(rng)
    _, env_state = async_env.reset(reset_key, env_params)
    tl_helper = Timeline(title="Timeline helper output (mocked process ranges)", step_duration=2)
    for _ in range(4):
        info = {"new_observation": False}
        for _ in range(env_step_ticks):
            rng, step_key = jax.random.split(rng)
            _, env_state, _, _, info = async_env.step(step_key, env_state, jnp.int32(0), env_params)
        tl_helper(process_ranges, dt=env_step_ticks, info=info)
    _save_both(tl_helper, "timeline_helper_example", args)


def _record_agent_timeline(
    agent: Any,
    async_env: AsyncEnvironment,
    env_params: Any,
    num_ticks: int,
    *,
    title: str,
    step_duration: int = 2,
    policy_label: str = "Policy",
    learner_label: str = "Learner",
    update_label: str = "Update",
    show_theta: bool = False,
    defer_swap_when_busy: bool = False,
) -> Timeline:
    """Run an AgentAsyncInterface on GPU tick-by-tick and record its processes into a Timeline."""
    rng = jax.random.PRNGKey(0)
    rng, reset_key = jax.random.split(rng)
    obs, env_state = async_env.reset(reset_key, env_params)
    obs = jnp.asarray(obs, dtype=jnp.float32)
    reward = jnp.float32(0.0)
    done = jnp.bool_(False)
    info: dict[str, Any] = {"new_observation": jnp.bool_(True), "truncated": jnp.bool_(False)}

    step_agent = jax.jit(lambda ag, o, r, d, inf, k: ag.step(o, r, d, inf, k))
    step_env = jax.jit(lambda k, st, act: async_env.step(k, st, act, env_params))

    timeline = Timeline(
        title=title,
        env_step_rate=int(async_env.agent_tick_rate),
        step_duration=step_duration,
        show_theta=show_theta,
        policy_label=policy_label,
        learner_label=learner_label,
        update_label=update_label,
    )

    active_theta = 0
    pending_swap = False
    pending_done_tick = -1
    prev_update_active = False

    for tick in range(num_ticks):
        agent, action, _, rng = step_agent(agent, obs, reward, done, info, rng)
        p_active = bool(agent.timers["perceive"].active)
        s_active = bool(agent.timers["decision_time_plan"].active) if "decision_time_plan" in agent.timers else False
        a_active = bool(agent.timers["act"].active)
        u_active = bool(agent.timers["learn"].active)
        u_discarded = bool(agent.timers["learn"].discarded)

        update_just_finished = prev_update_active and not u_active and not u_discarded
        if show_theta and update_just_finished:
            if defer_swap_when_busy and (p_active or s_active or a_active):
                pending_swap = True
                pending_done_tick = tick
            else:
                timeline.record_weight_update(tick, tick)
                active_theta += 1

        theta_map = {"perceive": active_theta, "search": active_theta, "act": active_theta} if show_theta else None

        rng, step_key = jax.random.split(rng)
        next_obs, env_state, next_reward, next_done, raw_info = step_env(step_key, env_state, action)
        obs = jnp.asarray(next_obs, dtype=jnp.float32)
        reward = jnp.float32(next_reward)
        done = jnp.bool_(next_done)
        info = {"new_observation": jnp.bool_(raw_info["new_observation"]), "truncated": jnp.bool_(False)}
        timeline(
            {"perceive": p_active, "search": s_active, "act": a_active, "update": u_active},
            dt=1,
            info=info,
            discarded=u_discarded,
            theta=theta_map,
        )

        # If a deferred weight update was waiting for in-flight inference to finish, apply it at tick + 1.
        if show_theta and pending_swap and not (p_active or s_active) and a_active:
            next_act_rem = int(agent.timers["act"].ticks_left)
            if next_act_rem == 0:
                timeline.record_weight_update(pending_done_tick, tick + 1)
                active_theta += 1
                pending_swap = False

        prev_update_active = u_active

    return timeline


def _render_agent_design_figures(args: ReadmePlotArgs) -> None:
    """Render single-threaded blocking, non-blocking, dual-process, late-update, and model-based figures."""
    cartpole, env_params = gymnax.make("CartPole-v1")
    ppo_config = PPOConfig(rollout_steps=3, num_mini_batch=1)
    rng = jax.random.PRNGKey(0)
    obs_shape = (4,)
    action_dim = 2
    async_env = AsyncEnvironment(cartpole, environment_tick_rate=1, agent_tick_rate=10)

    # 6. Single-threaded blocking.
    ppo_workload = {"perceive": 4, "act": 2, "learn": 12}
    agent_blocking, rng = PPOBase.init(
        ppo_config, action_dim, obs_shape, rng, designs=(SingleThreaded,), workload_ticks=ppo_workload
    )
    tl_blocking = _record_agent_timeline(
        agent_blocking,
        async_env,
        env_params,
        num_ticks=60,
        title="Single-threaded blocking",
    )
    _save_both(tl_blocking, "single_threaded_blocking", args, display_start_tick=20, update_ticks=12)

    # 7. Single-threaded non-blocking (uses idle time after acting, pauses on observation).
    agent_nb, rng = PPOBase.init(
        ppo_config, action_dim, obs_shape, rng, designs=(SingleThreadedNonBlocking,), workload_ticks=ppo_workload
    )
    tl_nb = _record_agent_timeline(
        agent_nb,
        async_env,
        env_params,
        num_ticks=60,
        title="Single-threaded non-blocking",
    )
    _save_both(tl_nb, "single_threaded_non_blocking", args, display_start_tick=20, update_ticks=12)

    # 8. Dual-process (Policy and Learner — never CPU/GPU).
    agent_mt, rng = PPOBase.init(
        ppo_config, action_dim, obs_shape, rng, designs=(MultiThreadedPerceiveAndUpdate,), workload_ticks=ppo_workload
    )
    tl_mt = _record_agent_timeline(
        agent_mt,
        async_env,
        env_params,
        num_ticks=60,
        title="Dual-process (Policy and Learner)",
        policy_label="Policy",
        learner_label="Learner",
    )
    _save_both(tl_mt, "dual_process", args, display_start_tick=20, update_ticks=12)

    # 9. Dual-process with late weight update producing an off-policy transition.
    agent_late, rng = PPOBase.init(
        ppo_config, action_dim, obs_shape, rng, designs=(MultiThreadedPerceiveAndUpdate,), workload_ticks=ppo_workload
    )
    tl_late = _record_agent_timeline(
        agent_late,
        async_env,
        env_params,
        num_ticks=60,
        title="Dual-process with late update (off-policy transition)",
        policy_label="Policy",
        learner_label="Learner",
        show_theta=True,
        defer_swap_when_busy=True,
    )
    _save_both(tl_late, "late_update_off_policy", args, display_start_tick=20, update_ticks=12, annotation_mode="none")

    # 10. Model-based agent (TreeQN: Perceive -> Search -> Act on Main, Background Plan on Background).
    treeqn_config = TreeQNConfig(nsteps=3, tree_depth=2, embedding_dim=32)
    agent_mb, rng = TreeQNBase.init(
        treeqn_config,
        action_dim,
        obs_shape,
        rng,
        designs=(MultiThreadedPerceiveAndUpdate,),
        workload_ticks={"perceive": 3, "decision_time_plan": 2, "act": 2, "learn": 18},
    )
    tl_mb = _record_agent_timeline(
        agent_mb,
        async_env,
        env_params,
        num_ticks=60,
        title="Model-based agent (Main and Background planning)",
        policy_label="Main",
        learner_label="Background",
        update_label="Background Plan",
        show_theta=True,
        defer_swap_when_busy=False,
    )
    _save_both(tl_mb, "model_based_agent", args, display_start_tick=20, update_ticks=18, annotation_mode="none")


def main(args: ReadmePlotArgs | None = None) -> None:
    """Generate all README timeline figures."""
    parsed = tyro.cli(ReadmePlotArgs) if args is None else args
    _render_sync_and_dt_figures(parsed)
    _render_agent_design_figures(parsed)
    print(f"Saved README figures to {parsed.output_dir}")


if __name__ == "__main__":
    main()
