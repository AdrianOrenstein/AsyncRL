"""Generate execution timeline figures for src/algs/ppo/methods_explanation.md."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tyro
from algs.ppo import PPO, ObserveUpdatePPO, SemiMDPPPO
from async_rl import AsyncEnvironment, Timeline
from async_rl.plot_timelines import (
    _draw_panel,
    _infer_annotation_mode,
    _panel_geometry,
    _PanelData,
    _runs_from_mask,
    _TimelinePalette,
)


@dataclass(frozen=True)
class MethodsPlotArgs:
    """Command-line settings for rendering PPO method-explanation timelines."""

    # Destination directory for vector SVG and PDF timeline figures.
    output_dir: Path = Path(__file__).resolve().parents[1] / "src" / "algs" / "ppo" / "imgs"

    # Optional scratch directory for raster PNG previews used during visual verification.
    preview_dir: Path | None = None

    # Physical figure width in inches matching document include width.
    width_inches: float = 6.5


def _save_timeline(
    timeline: Timeline,
    stem: str,
    args: MethodsPlotArgs,
    **plot_kwargs: Any,
) -> None:
    """Write both SVG and PDF vector outputs plus an optional PNG preview."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timeline.plot(args.output_dir / f"{stem}.svg", width_inches=args.width_inches, **plot_kwargs)
    timeline.plot(args.output_dir / f"{stem}.pdf", width_inches=args.width_inches, **plot_kwargs)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        timeline.plot(args.preview_dir / f"{stem}.png", width_inches=args.width_inches, **plot_kwargs)


def render_sync_ppo_timeline(args: MethodsPlotArgs) -> None:
    """Execute stock-standard PPO synchronously and render its turn-based timeline."""
    cartpole, env_config = gymnax.make("CartPole-v1")
    env_key, agent_key = jax.random.split(jax.random.key(0))
    env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=env_key)
    obs, env = env.reset()

    agent = PPO.init(cartpole.num_actions, obs, agent_key, rollout_steps=2, num_mini_batch=1, epochs=1)
    timeline = Timeline(
        title="Scenario 1: Stock-standard PPO in the synchronised setting",
        env_step_rate=3,
        step_duration=1,
        show_theta=True,
        update_label="Learn",
        bottom_label="Turn-based execution (environment waits while perceive, act, and learn finish)",
    )

    active_theta = 0
    agent, action, _ = agent.step(obs)
    timeline(
        {"perceive": (0, 1), "act": (1, 2)},
        dt=2,
        info={"obs_ready": False},
        theta={"perceive": active_theta, "act": active_theta},
    )

    for _ in range(3):
        obs, env, reward, done, info = env.step(action)
        timeline({}, dt=1, info={"obs_ready": bool(info["obs_ready"])})
        agent, action, meta = agent.step(obs, reward, done, info)
        updated = not bool(jnp.isnan(meta["learn"][0]))
        if updated:
            timeline({"learn": True}, dt=5, info={"obs_ready": False})
            swap_tick = timeline._tick
            timeline.record_weight_update(swap_tick, swap_tick)
            active_theta += 1
            timeline({}, dt=1, info={"obs_ready": False})
        timeline(
            {"perceive": (0, 1), "act": (1, 2)},
            dt=2,
            info={"obs_ready": False},
            theta={"perceive": active_theta, "act": active_theta},
        )

    _save_timeline(timeline, "sync_ppo_timeline", args, update_ticks=5, annotation_mode="none")


def render_fused_kernel_delays_timeline(args: MethodsPlotArgs) -> dict[str, Any]:
    """Price PPO perceive, act, and learn via XLA fused kernel counts and plot their relative scale."""
    cartpole, env_config = gymnax.make("CartPole-v1")
    env_key, agent_key = jax.random.split(jax.random.key(1))
    sample_obs = jnp.zeros((4,), dtype=jnp.float32)

    # Measure both compact single-minibatch PPO (for readable single-rollout timelines) and 4x4 sweep PPO.
    compact_agent = PPO.init(cartpole.num_actions, sample_obs, agent_key, rollout_steps=2, num_mini_batch=1, epochs=1)
    delays, raw_kernels = compact_agent.estimate_delays(sample_obs)
    sweep_agent = PPO.init(cartpole.num_actions, sample_obs, agent_key, rollout_steps=64, num_mini_batch=4, epochs=4)
    sweep_delays, sweep_kernels = sweep_agent.estimate_delays(sample_obs)

    p_ticks = delays["perceive_ticks"]
    a_ticks = delays["act_ticks"]
    l_ticks = delays["learn_ticks"]
    ticks_per_step = p_ticks + a_ticks + 1

    env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=env_key,
        default_action=0,
        ticks_per_step=ticks_per_step,
        step_duration=1,
    )
    obs, env = env.reset()
    agent = PPO.init(
        cartpole.num_actions,
        obs,
        agent_key,
        rollout_steps=1,
        num_mini_batch=1,
        epochs=1,
        **delays,
    )
    timeline = Timeline(
        title=(
            f"XLA fused-kernel delays: Perceive = {p_ticks} tick ({raw_kernels['perceive']} kernels), "
            f"Act = {a_ticks} tick ({raw_kernels['act']} kernels), "
            f"Learn = {l_ticks} ticks ({raw_kernels['learn']} kernels)"
        ),
        env_step_rate=ticks_per_step,
        step_duration=1,
        show_theta=True,
        update_label="Learn",
        bottom_label=f"Ticks (Inference synced: ticks per step = {ticks_per_step}, step duration = 1)",
    )

    # Step 0: Perceive (1 tick) + Act (1 tick) finishes right as Step (2..3) begins.
    agent, action, meta0 = agent.step(obs)
    dt0 = int(meta0["dt"])
    _, env, _, _, info_act = env.step(action, dt=dt0)
    timeline(
        {"perceive": (0, p_ticks), "act": (p_ticks, dt0)},
        dt=dt0,
        info=info_act,
        theta={"perceive": 0, "act": 0},
    )
    obs, env, reward, done, info_obs = env.step(None, dt=1)
    timeline({}, dt=1, info=info_obs)

    # Step 1: Rollout fills -> Learn + Perceive + Act summed into one blocking dt.
    agent, action, meta1 = agent.step(obs, reward, done, info_obs)
    dt1 = int(meta1["dt"])
    for offset in range(dt1):
        in_learn = offset < l_ticks
        in_perceive = l_ticks <= offset < l_ticks + p_ticks
        in_act = l_ticks + p_ticks <= offset < dt1
        if offset == l_ticks:
            timeline.record_weight_update(timeline._tick, timeline._tick)
        step_action = action if offset == dt1 - 1 else None
        obs, env, reward, done, tick_info = env.step(step_action, dt=1)
        timeline(
            {"learn": in_learn, "perceive": in_perceive, "act": in_act},
            dt=1,
            info=tick_info,
            theta={"perceive": 1, "act": 1},
        )
    obs, env, _, _, tail_info = env.step(None, dt=2)
    for offset in range(2):
        timeline({}, dt=1, info=tail_info if offset == 1 else {"obs_ready": False})

    _save_timeline(timeline, "ppo_fused_kernel_delays", args, update_ticks=l_ticks, annotation_mode="none")
    return {
        "delays": delays,
        "raw_kernels": raw_kernels,
        "sweep_delays": sweep_delays,
        "sweep_kernels": sweep_kernels,
    }


def render_async_ppo_dt_blocking_timeline(args: MethodsPlotArgs, delays: dict[str, int]) -> None:
    """Execute off-the-shelf PPO in AsyncEnvironment by summing dt without obs_ready or act_ready checks."""
    cartpole, env_config = gymnax.make("CartPole-v1")
    env_key, agent_key = jax.random.split(jax.random.key(2))
    p_ticks = delays["perceive_ticks"]
    a_ticks = delays["act_ticks"]
    l_ticks = delays["learn_ticks"]
    ticks_per_step = 5

    env_chunked = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=env_key,
        default_action=0,
        ticks_per_step=ticks_per_step,
        step_duration=1,
    )
    env_tick = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=env_key,
        default_action=0,
        ticks_per_step=ticks_per_step,
        step_duration=1,
    )
    obs, env_chunked = env_chunked.reset()
    _, env_tick = env_tick.reset()

    agent = PPO.init(
        cartpole.num_actions,
        obs,
        agent_key,
        rollout_steps=2,
        num_mini_batch=1,
        epochs=1,
        **delays,
    )
    timeline = Timeline(
        title="Scenario 2: Off-the-shelf PPO in AsyncEnvironment (summing dt without obs_ready or act_ready)",
        env_step_rate=ticks_per_step,
        step_duration=1,
        show_theta=True,
        update_label="Learn",
        bottom_label=f"Ticks (ticks per step = {ticks_per_step}, step duration = 1)",
    )

    active_theta = 0
    agent, action, meta = agent.step(obs)
    for _ in range(4):
        dt_total = int(meta["dt"])
        updated = dt_total > (p_ticks + a_ticks)
        learn_span = l_ticks if updated else 0

        obs, env_chunked, reward, done, info_chunked = env_chunked.step(action, dt=dt_total)

        for offset in range(dt_total):
            in_learn = offset < learn_span
            in_perceive = learn_span <= offset < learn_span + p_ticks
            in_act = learn_span + p_ticks <= offset < dt_total
            if updated and offset == learn_span:
                timeline.record_weight_update(timeline._tick, timeline._tick)
                active_theta += 1
            tick_act = action if offset == dt_total - 1 else None
            obs_t, env_tick, _, _, tick_info = env_tick.step(tick_act, dt=1)
            timeline(
                {"learn": in_learn, "perceive": in_perceive, "act": in_act},
                dt=1,
                info=tick_info,
                theta={"perceive": active_theta, "act": active_theta},
            )
        assert jnp.allclose(obs, obs_t)

        agent, action, meta = agent.step(obs, reward, done, info_chunked)

    _save_timeline(timeline, "async_ppo_dt_blocking", args, update_ticks=l_ticks, annotation_mode="none")


def render_semi_mdp_ppo_timeline(args: MethodsPlotArgs, delays: dict[str, int]) -> None:
    """Execute SemiMDPPPO aligning perception with obs_ready, acting immediately, and sending None until act_ready."""
    cartpole, env_config = gymnax.make("CartPole-v1")
    env_key, agent_key = jax.random.split(jax.random.key(2))
    l_ticks = delays["learn_ticks"]
    ticks_per_step = 5

    base_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=env_key,
        default_action=0,
        ticks_per_step=ticks_per_step,
        step_duration=1,
    )
    env = Timeline(
        base_env,
        title="Scenario 3: Semi-MDP PPO (perceive on obs_ready, act immediately, send None until act_ready)",
        step_duration=1,
        show_theta=True,
        update_label="Learn",
        bottom_label=f"Ticks (ticks per step = {ticks_per_step}, step duration = 1)",
    )
    obs, env = env.reset()
    agent = SemiMDPPPO.init(
        cartpole.num_actions,
        obs,
        agent_key,
        rollout_steps=2,
        num_mini_batch=1,
        epochs=1,
        **delays,
    )
    step_smdp = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))

    reward = jnp.float32(0.0)
    done = jnp.bool_(False)
    info = {
        "obs_ready": True,
        "act_ready": (1 + int(base_env.step_duration)) % int(base_env.ticks_per_step) == 0,
    }

    for _ in range(38):
        agent, latest_action, meta = step_smdp(
            agent,
            obs,
            reward,
            done,
            {"obs_ready": jnp.bool_(info["obs_ready"]), "truncated": jnp.bool_(False)},
        )
        tl = meta["timeline"]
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
        obs, env, reward, done, raw_info = env.step(outgoing)
        info = {"obs_ready": bool(raw_info["obs_ready"]), "act_ready": bool(raw_info["act_ready"])}

    _save_timeline(
        env,
        "semi_mdp_ppo_timeline",
        args,
        display_start_tick=10,
        update_ticks=l_ticks,
        annotation_mode="none",
    )


def render_observe_update_ppo_timeline(args: MethodsPlotArgs, delays: dict[str, int]) -> None:
    """Execute ObserveUpdatePPO and annotate each Perceive block with the appended schedule and pre-update bits."""
    cartpole, env_config = gymnax.make("CartPole-v1")
    env_key, agent_key = jax.random.split(jax.random.key(2))
    l_ticks = delays["learn_ticks"]
    ticks_per_step = 5
    display_start_tick = 5

    base_env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=env_key,
        default_action=0,
        ticks_per_step=ticks_per_step,
        step_duration=1,
    )
    env = Timeline(
        base_env,
        title="Scenario 4: Update-observing PPO (appends rollout-index bits and pre-update bit to obs)",
        step_duration=1,
        show_theta=False,
        update_label="Learn",
        bottom_label=f"Ticks (ticks per step = {ticks_per_step}, step duration = 1)",
    )
    obs, env = env.reset()
    agent = ObserveUpdatePPO.init(
        cartpole.num_actions,
        obs,
        agent_key,
        rollout_steps=2,
        num_mini_batch=1,
        epochs=1,
        **delays,
    )
    step_obs_ppo = jax.jit(lambda ag, ob, rw, dn, inf: ag.step(ob, rw, dn, inf))

    reward = jnp.float32(0.0)
    done = jnp.bool_(False)
    info = {
        "obs_ready": True,
        "act_ready": (1 + int(base_env.step_duration)) % int(base_env.ticks_per_step) == 0,
    }
    recorded_bits: list[tuple[int, int, int]] = []

    for tick in range(38):
        agent, latest_action, meta = step_obs_ppo(
            agent,
            obs,
            reward,
            done,
            {"obs_ready": jnp.bool_(info["obs_ready"]), "truncated": jnp.bool_(False)},
        )
        tl = meta["timeline"]
        if bool(tl["perceive"]["active"]):
            buf_idx = int(agent.cursor % agent.rollout_steps)
            augmented_obs = agent.buffer["obs"][buf_idx]
            idx_bit = int(round(float(augmented_obs[-2])))
            upd_bit = int(round(float(augmented_obs[-1])))
            recorded_bits.append((tick, idx_bit, upd_bit))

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
        obs, env, reward, done, raw_info = env.step(outgoing)
        info = {"obs_ready": bool(raw_info["obs_ready"]), "act_ready": bool(raw_info["act_ready"])}

    palette = _TimelinePalette()
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{mathptmx}",
            "font.family": "serif",
            "font.size": 8.4,
            "text.color": palette.ink,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )
    new_observation = np.asarray(env._new_observation, dtype=bool)
    pad = lambda flags: np.asarray([*flags, False], dtype=bool)
    ran_perceive = pad(env._perceive)
    ran_search = pad(env._search)
    ran_act = pad(env._act)
    ran_update = pad(env._update)
    discarded = pad(env._discarded)
    eff_mode = _infer_annotation_mode(_runs_from_mask(ran_update), discarded, False, l_ticks, "none")

    panel = _PanelData(
        title=env.title,
        new_observation=new_observation,
        ran_perceive=ran_perceive,
        ran_search=ran_search,
        ran_act=ran_act,
        ran_update=ran_update,
        discarded=discarded,
        multi_lane=False,
        annotation_mode=eff_mode,
        show_bottom_label=True,
        update_label="Learn",
        show_theta=False,
        bottom_label=env.bottom_label,
    )
    geom = _panel_geometry(False, eff_mode, True, True)
    height = geom["top_limit"]
    figure, axes = plt.subplots(1, 1, figsize=(args.width_inches, height))
    figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    _draw_panel(axes, panel, ticks_per_step, 1, l_ticks, display_start_tick, args.width_inches, palette)
    axes.set_ylim(0.0, height)
    for txt in axes.texts:
        if env.title in txt.get_text():
            txt.set_y(geom["title_y"])

    min_tick = float(display_start_tick - 1)
    max_tick = float(len(new_observation) - 1) + 0.5
    lane_left = max(0.72, 0.088 * len("Agent") + 0.14)
    lane_right = args.width_inches - 0.08
    tick_to_x = lambda tv: lane_left + (tv - min_tick) / (max_tick - min_tick) * (lane_right - lane_left)
    badge_y = geom["policy_y"] + geom["box_height"] + 0.085

    for p_tick, idx_bit, upd_bit in recorded_bits:
        if p_tick < display_start_tick:
            continue
        cx = tick_to_x(float(p_tick) + 0.9)
        is_pre_update = upd_bit == 1
        label = (
            rf"\textbf{{bits=[{idx_bit}, {upd_bit}] (update next)}}"
            if is_pre_update
            else rf"bits=[{idx_bit}, {upd_bit}]"
        )
        axes.text(
            cx,
            badge_y,
            label,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=palette.rust if is_pre_update else palette.ink,
            zorder=7,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".svg", ".pdf"):
        figure.savefig(args.output_dir / f"observe_update_ppo_timeline{suffix}", bbox_inches="tight", pad_inches=0.04)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            args.preview_dir / "observe_update_ppo_timeline.png", dpi=300, bbox_inches="tight", pad_inches=0.04
        )
    plt.close(figure)


def main(args: MethodsPlotArgs | None = None) -> None:
    """Render all five PPO method-explanation timeline figures."""
    parsed = tyro.cli(MethodsPlotArgs) if args is None else args
    render_sync_ppo_timeline(parsed)
    pricing = render_fused_kernel_delays_timeline(parsed)
    print("Compact timeline pricing:", pricing["raw_kernels"], "->", pricing["delays"])
    print("Full 64x4x4 sweep pricing:", pricing["sweep_kernels"], "->", pricing["sweep_delays"])
    render_async_ppo_dt_blocking_timeline(parsed, pricing["delays"])
    render_semi_mdp_ppo_timeline(parsed, pricing["delays"])
    render_observe_update_ppo_timeline(parsed, pricing["delays"])
    print(f"Saved PPO method timelines to {parsed.output_dir}")


if __name__ == "__main__":
    main()
