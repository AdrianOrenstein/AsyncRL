from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnax
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import tyro

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from async_rl.async_environment import AsyncEnvironment


@dataclass(frozen=True)
class TimelinePlotArgs:
    """Command-line settings for recording and plotting code-driven execution timelines."""

    algorithm: Literal["ppo", "treeqn", "qrc"] = "ppo"
    """Algorithm family to record and plot ("ppo", "treeqn", or "qrc")."""
    env_step_rate: int = 10
    """Ticks between consecutive environment steps."""
    step_duration: int = 2
    """Visual width in ticks of each environment Step block."""
    perceive_ticks: int = 4
    """Perceive workload duration in ticks."""
    search_ticks: int = 2
    """Decision-time planning (Search) duration in ticks for TreeQN."""
    act_ticks: int = 2
    """Act workload duration in ticks."""
    update_ticks: int = 12
    """Background update (or streaming learn for QRC) duration in ticks."""
    rollout_steps: int = 3
    """Transitions collected before triggering a batched rollout update (PPO/TreeQN)."""
    num_ticks: int = 61
    """Total wall-clock ticks recorded per execution model."""
    display_start_tick: int = 20
    """First tick shown on the timeline x-axis to trim identical warmup cycles."""
    width_inches: float = 6.5
    """Target figure width in inches matching the paper text width."""
    output_dir: Path = Path(__file__).resolve().parents[2] / "experiments" / "results"
    """Directory storing recorded traces and rendered vector timelines."""
    preview_png: Path | None = None
    """Optional scratchpad PNG preview path for visual inspection."""
    record: bool = False
    """Force re-recording GPU traces even when the trace archive already exists."""
    show_theta: bool = False
    """Toggle debug annotations showing hidden agent parameter version theta on Perceive, Act, and Update."""


# Shared vertical offset ratios placing horizontal wait lines and above-box labels consistently across lanes.
HORIZONTAL_WAIT_OFFSET_RATIO: float = 0.74
LABEL_ABOVE_BOX_OFFSET: float = 0.025


@dataclass(frozen=True)
class _TimelinePalette:
    """Shared paper color palette for execution timeline panels."""

    navy: str = "#234679"
    navy_fill: str = "#E8EEF5"
    purple: str = "#6B3FA0"
    purple_fill: str = "#EFEAF6"
    rust: str = "#A6502B"
    rust_fill: str = "#F6EBE5"
    green: str = "#196951"
    green_fill: str = "#E6F2EE"
    ink: str = "#24323D"
    muted: str = "#7A8793"
    gray_edge: str = "#9AA4AE"
    gray_fill: str = "#F0F2F4"
    grid: str = "#CFD7DF"


@dataclass(frozen=True)
class _PanelData:
    """Recorded boolean traces and layout metadata for one timeline panel."""

    title: str
    new_observation: np.ndarray
    ran_perceive: np.ndarray
    ran_search: np.ndarray
    ran_act: np.ndarray
    ran_update: np.ndarray
    discarded: np.ndarray
    multi_lane: bool
    annotation_mode: str
    show_bottom_label: bool
    update_label: str = "Update"
    original_update_label: str = "Original Update"
    show_theta: bool = False
    perceive_theta: np.ndarray | None = None
    search_theta: np.ndarray | None = None
    act_theta: np.ndarray | None = None
    update_done_ticks: tuple[int, ...] = ()
    weight_swap_ticks: tuple[int, ...] = ()
    agent_step_spans: tuple[tuple[int, int], ...] = ()
    agent_step_label: str = "Agent Step"
    policy_label: str = "Policy"
    learner_label: str = "Learner"


def _load_ppo_config(args: TimelinePlotArgs) -> Any:
    """Build a compact PPO config for timeline recording."""
    from algs.ppo import PPOConfig

    return PPOConfig(rollout_steps=args.rollout_steps, num_mini_batch=1)


def record_sim_trace(
    initial_agent: Any,
    async_env: AsyncEnvironment,
    env_params: Any,
    num_ticks: int = 60,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Record per-tick new_observation and every timer's active/discarded traces from agent.schedule on GPU."""
    reset_key, agent_key, step_key = jax.random.split(jax.random.key(seed), 3)
    initial_observation, initial_environment_state = async_env.reset(reset_key, env_params)
    initial_info = {"new_observation": jnp.bool_(True), "truncated": jnp.bool_(False)}
    timer_names = tuple(initial_agent.timers.keys())

    def _step_tick(carry, tick_index):
        agent, environment_state, obs, rew, done_flag, cur_info, rng = carry
        agent, action, _, rng = agent.step(obs, rew, done_flag, cur_info, rng)
        next_observation, environment_state, reward, done, info = async_env.step(
            jax.random.fold_in(step_key, tick_index),
            environment_state,
            action,
            env_params,
        )
        next_info = {"new_observation": jnp.bool_(info["new_observation"]), "truncated": jnp.bool_(False)}
        active_flags = tuple(agent.timers[name].active for name in timer_names)
        discarded_flags = tuple(agent.timers[name].discarded for name in timer_names)
        return (
            agent,
            environment_state,
            jnp.asarray(next_observation, dtype=jnp.float32),
            jnp.float32(reward),
            jnp.bool_(done),
            next_info,
            rng,
        ), (
            cur_info["new_observation"],
            active_flags,
            discarded_flags,
        )

    _, (new_observation, active_traces, discarded_traces) = jax.jit(
        lambda init_carry: jax.lax.scan(_step_tick, init_carry, jnp.arange(num_ticks))
    )(
        (
            initial_agent,
            initial_environment_state,
            jnp.asarray(initial_observation, dtype=jnp.float32),
            jnp.float32(0.0),
            jnp.bool_(False),
            initial_info,
            agent_key,
        )
    )

    result: dict[str, np.ndarray] = {"new_observation": np.asarray(new_observation, dtype=bool)}
    for name, active_arr, discarded_arr in zip(timer_names, active_traces, discarded_traces, strict=True):
        result[f"{name}_active"] = np.asarray(active_arr, dtype=bool)
        result[f"{name}_discarded"] = np.asarray(discarded_arr, dtype=bool)
    return result


def _output_prefix(algorithm: str) -> str:
    return "" if algorithm == "ppo" else f"{algorithm}_"


def _record_single_model(
    base_class: type[Any],
    schedule_class: type[Any],
    args: TimelinePlotArgs,
    agent_config: Any,
    update_ticks_override: int | None = None,
) -> dict[str, np.ndarray]:
    """Execute one deterministic JAX rollout of base_class on GPU and return per-tick traces."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    async_env = AsyncEnvironment(raw_env, environment_tick_rate=1, agent_tick_rate=args.env_step_rate)
    initial_observation, _ = async_env.reset(jax.random.key(0), env_params)
    update_cost = args.update_ticks if update_ticks_override is None else update_ticks_override

    if args.algorithm in ("ppo", "qrc"):
        workload = {"perceive": args.perceive_ticks, "act": args.act_ticks, "learn": update_cost}
    elif args.algorithm == "treeqn":
        workload = {
            "perceive": args.perceive_ticks,
            "decision_time_plan": args.search_ticks,
            "act": args.act_ticks,
            "learn": update_cost,
        }
    else:
        raise ValueError(f"Unsupported algorithm: {args.algorithm!r}")
    update_key = "learn"

    initial_agent, _ = base_class.init(
        agent_config,
        2,
        initial_observation.shape,
        jax.random.key(1),
        designs=(schedule_class,),
        workload_ticks=workload,
    )

    raw_trace = record_sim_trace(initial_agent, async_env, env_params, num_ticks=args.num_ticks, seed=0)
    zeros = np.zeros(args.num_ticks, dtype=bool)
    return {
        "new_observation": raw_trace["new_observation"],
        "ran_perceive": raw_trace["perceive_active"],
        "ran_search": raw_trace.get("decision_time_plan_active", zeros),
        "ran_act": raw_trace["act_active"],
        "ran_update": raw_trace[f"{update_key}_active"],
        "discarded": raw_trace[f"{update_key}_discarded"],
    }


def _algorithm_models(args: TimelinePlotArgs) -> tuple[Any, dict[str, tuple[type[Any], type[Any], int | None]]]:
    """Return (agent_config, ordered scenario model map) for args.algorithm."""
    from algs.agent_designs import (
        MultiThreadedPerceiveAndUpdate,
        SingleThreaded,
        SingleThreadedNonBlocking,
        SingleThreadedNonBlockingDrop,
        SingleThreadedRescheduled,
        SingleThreadedStaleObs,
    )

    if args.algorithm == "ppo":
        from algs.ppo import PPOBase

        config: Any = _load_ppo_config(args)
        base_cls: type[Any] = PPOBase
    elif args.algorithm == "treeqn":
        from algs.treeqn import TreeQNBase, TreeQNConfig

        config = TreeQNConfig(nsteps=args.rollout_steps, tree_depth=2, embedding_dim=64)
        base_cls = TreeQNBase
    elif args.algorithm == "qrc":
        from algs.qrc import QRCBase, QRCConfig

        config = QRCConfig(hidden_dim=64)
        base_cls = QRCBase
    else:
        raise ValueError(f"Unsupported algorithm: {args.algorithm!r}")

    return config, {
        "blocking": (base_cls, SingleThreaded, None),
        "blocking_stale": (base_cls, SingleThreadedStaleObs, None),
        "blocking_stale_overshoot": (base_cls, SingleThreadedStaleObs, args.update_ticks + 1),
        "non_blocking_drop": (base_cls, SingleThreadedNonBlockingDrop, None),
        "multi_threaded": (base_cls, MultiThreadedPerceiveAndUpdate, None),
        "non_blocking": (base_cls, SingleThreadedNonBlocking, None),
        "rescheduled": (base_cls, SingleThreadedRescheduled, None),
    }


def record_traces(args: TimelinePlotArgs) -> Path:
    """Execute all scenario models on GPU and persist their tick traces to disk.

    Args:
        args: Timeline plot command-line settings.

    Returns:
        Path to the written trace archive.
    """
    agent_config, models = _algorithm_models(args)
    payload: dict[str, Any] = {
        "algorithm": np.asarray(args.algorithm),
        "env_step_rate": np.int32(args.env_step_rate),
        "step_duration": np.int32(args.step_duration),
        "perceive_ticks": np.int32(args.perceive_ticks),
        "search_ticks": np.int32(args.search_ticks),
        "act_ticks": np.int32(args.act_ticks),
        "update_ticks": np.int32(args.update_ticks),
        "rollout_steps": np.int32(args.rollout_steps),
        "num_ticks": np.int32(args.num_ticks),
        "display_start_tick": np.int32(args.display_start_tick),
    }
    for model_name, (base_class, schedule_class, update_override) in models.items():
        trace = _record_single_model(
            base_class, schedule_class, args, agent_config, update_ticks_override=update_override
        )
        for field_name, values in trace.items():
            payload[f"{model_name}_{field_name}"] = values

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.output_dir / f"{_output_prefix(args.algorithm)}execution_traces.npz"
    np.savez(trace_path, **payload)
    return trace_path


def _traces_match_args(trace_path: Path, args: TimelinePlotArgs) -> bool:
    """Return True if an existing trace archive matches all run-defining parameters in args."""
    if not trace_path.exists():
        return False
    with np.load(trace_path) as data:
        required = {
            "env_step_rate": args.env_step_rate,
            "step_duration": args.step_duration,
            "perceive_ticks": args.perceive_ticks,
            "search_ticks": args.search_ticks,
            "act_ticks": args.act_ticks,
            "update_ticks": args.update_ticks,
            "rollout_steps": args.rollout_steps,
            "num_ticks": args.num_ticks,
            "display_start_tick": args.display_start_tick,
        }
        has_models = all(
            f"{name}_ran_search" in data
            for name in (
                "blocking",
                "blocking_stale",
                "blocking_stale_overshoot",
                "non_blocking_drop",
                "multi_threaded",
                "non_blocking",
                "rescheduled",
            )
        )
        return has_models and all(key in data and int(data[key]) == expected for key, expected in required.items())


def _runs_from_mask(mask: np.ndarray) -> list[tuple[int, int]]:
    """Extract contiguous [start, end) tick intervals where mask is True.

    Args:
        mask: 1D boolean NumPy array.

    Returns:
        List of (start_tick, end_tick) half-open integer intervals.
    """
    padded = np.concatenate([[False], mask, [False]])
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def _draw_box(
    axes: plt.Axes,
    left: float,
    bottom: float,
    width: float,
    height: float,
    label: str,
    edge_color: str,
    fill_color: str,
    text_color: str = "#24323D",
    font_size: float = 7.6,
    dashed: bool = False,
) -> None:
    """Draw one rounded timeline stage box with centered text."""
    longest_line = max(len(part) for part in label.split("\n"))
    # Shrink label font proportionally when long labels sit inside narrow boxes.
    est_width = longest_line * (font_size * 0.0076)
    adjusted_font = font_size if est_width <= width * 0.86 else max(5.2, font_size * (width * 0.86) / est_width)
    axes.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle="round,pad=0.0,rounding_size=0.042",
            facecolor=fill_color,
            edgecolor=edge_color,
            linewidth=0.95,
            linestyle=(0, (3.0, 2.0)) if dashed else "-",
            zorder=3,
        )
    )
    axes.text(
        left + width / 2,
        bottom + height / 2,
        label,
        ha="center",
        va="center",
        fontsize=adjusted_font,
        color=text_color,
        linespacing=0.92,
        zorder=4,
    )


def _draw_arrow(
    axes: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    color: str = "#24323D",
    dashed: bool = False,
    alignment: str = "left",
    offset_x: float = 0.032,
) -> None:
    """Draw one directed observation or action arrow between environment and agent lanes."""
    axes.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>,head_length=3.3,head_width=1.8",
            color=color,
            linewidth=0.85,
            linestyle=(0, (2.6, 2.0)) if dashed else "-",
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )
    if label:
        axes.text(
            (start[0] + end[0]) / 2 + offset_x,
            (start[1] + end[1]) / 2,
            label,
            ha=alignment,
            va="center",
            fontsize=7.2,
            color=color,
            zorder=6,
        )


def _panel_geometry(
    multi_lane: bool,
    annotation_mode: str,
    show_bottom_label: bool,
    show_theta: bool = False,
) -> dict[str, float]:
    """Compute vertical lane coordinates and total panel height in inches."""
    box_height = 0.27
    axis_y = 0.36 if show_bottom_label else 0.22
    env_y = axis_y + 0.14
    policy_y = env_y + 0.48
    learner_gap = 0.48 if show_theta else 0.40
    learner_y = policy_y + learner_gap if multi_lane else policy_y
    if annotation_mode == "resumed":
        top_padding = 0.62
    elif annotation_mode in {"rescheduled", "discarded"}:
        top_padding = 0.44
    elif show_theta:
        top_padding = 0.28
    else:
        top_padding = 0.16
    title_y = learner_y + box_height + top_padding
    return {
        "box_height": box_height,
        "axis_y": axis_y,
        "env_y": env_y,
        "policy_y": policy_y,
        "learner_y": learner_y,
        "title_y": title_y,
        "top_limit": title_y + 0.14,
    }


def _draw_lanes(
    axes: plt.Axes,
    panel: _PanelData,
    geometry: dict[str, float],
    boundary_ticks: np.ndarray,
    tick_to_x: Any,
    lane_left: float,
    lane_right: float,
    bottom_label: str | None,
    palette: _TimelinePalette,
) -> None:
    """Draw title, lane tracks, time axis arrow, gridlines, and optional bottom axis label."""
    box_height, axis_y = geometry["box_height"], geometry["axis_y"]
    env_y, policy_y, learner_y = geometry["env_y"], geometry["policy_y"], geometry["learner_y"]

    if panel.title:
        axes.text(
            lane_left,
            geometry["title_y"],
            rf"\textbf{{{panel.title}}}",
            ha="left",
            va="center",
            fontsize=8.8,
            color=palette.ink,
        )
    axes.text(lane_left - 0.08, axis_y, "Time", ha="right", va="center", fontsize=8.0, color=palette.ink)
    axes.text(lane_left - 0.08, env_y + box_height / 2, r"\textbf{Env}", ha="right", va="center", fontsize=8.2, color=palette.ink)

    if panel.multi_lane:
        axes.text(
            lane_left - 0.08,
            policy_y + box_height / 2,
            rf"\textbf{{{panel.policy_label}}}",
            ha="right",
            va="center",
            fontsize=8.2,
            color=palette.ink,
        )
        axes.text(
            lane_left - 0.08,
            learner_y + box_height / 2,
            rf"\textbf{{{panel.learner_label}}}",
            ha="right",
            va="center",
            fontsize=8.2,
            color=palette.ink,
        )
        lane_ys: tuple[float, ...] = (env_y, policy_y, learner_y)
    else:
        axes.text(lane_left - 0.08, policy_y + box_height / 2, r"\textbf{Agent}", ha="right", va="center", fontsize=8.2, color=palette.ink)
        lane_ys = (env_y, policy_y)

    for lane_y in lane_ys:
        axes.plot(
            [lane_left, lane_right],
            [lane_y + box_height / 2, lane_y + box_height / 2],
            color=palette.muted,
            linewidth=0.8,
            linestyle=(0, (3.0, 2.2)),
            zorder=1,
        )

    axes.add_patch(
        FancyArrowPatch(
            (lane_left, axis_y),
            (lane_right, axis_y),
            arrowstyle="-|>,head_length=4.2,head_width=2.1",
            color=palette.ink,
            linewidth=0.9,
            shrinkA=0,
            shrinkB=0,
        )
    )

    for boundary in boundary_ticks:
        boundary_x = tick_to_x(float(boundary))
        axes.plot([boundary_x, boundary_x], [axis_y - 0.035, axis_y + 0.035], color=palette.ink, linewidth=0.85)
        axes.text(boundary_x, axis_y - 0.055, f"{int(boundary)}", ha="center", va="top", fontsize=7.4, color=palette.ink)
        axes.plot(
            [boundary_x, boundary_x],
            [axis_y + 0.04, learner_y + box_height + 0.03],
            color=palette.grid,
            linewidth=0.65,
            linestyle=(0, (2.0, 2.0)),
            zorder=0,
        )

    if bottom_label is not None:
        axes.text((lane_left + lane_right) / 2, 0.03, bottom_label, ha="center", va="bottom", fontsize=8.0, color=palette.ink)


def _draw_top_transition_grammar(
    axes: plt.Axes,
    start_x: float,
    mid_x: float,
    end_x: float,
    top_y: float,
    gap_label: str,
    span_label: str,
    palette: _TimelinePalette,
) -> None:
    """Draw solid gap_label arrow -> dotted span_label arrow + vertical endcap stopper."""
    axes.add_patch(
        FancyArrowPatch(
            (start_x, top_y),
            (mid_x, top_y),
            arrowstyle="-|>,head_length=3.2,head_width=1.8",
            color=palette.green,
            linewidth=0.85,
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )
    axes.text((start_x + mid_x) / 2, top_y + 0.035, gap_label, ha="center", va="bottom", fontsize=7.0, color=palette.green)
    axes.add_patch(
        FancyArrowPatch(
            (mid_x + 0.012, top_y),
            (end_x - 0.012, top_y),
            arrowstyle="-|>,head_length=3.2,head_width=1.8",
            color=palette.green,
            linewidth=0.85,
            linestyle=(0, (1.8, 1.6)),
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )
    axes.plot([end_x, end_x], [top_y - 0.038, top_y + 0.038], color=palette.green, linewidth=0.95, zorder=6)
    axes.text((mid_x + end_x) / 2, top_y + 0.035, span_label, ha="center", va="bottom", fontsize=7.0, color=palette.green)


def _draw_update_annotations(
    axes: plt.Axes,
    update_runs: list[tuple[int, int]],
    update_ticks: int,
    discarded_ticks: np.ndarray,
    tick_to_x: Any,
    lane_top_y: float,
    annotation_mode: str,
    palette: _TimelinePalette,
    original_label: str = "Original Update",
) -> None:
    """Annotate resumed or discarded/rescheduled update runs using the agreed paper grammar."""
    box_y = lane_top_y + 0.06
    box_height = 0.19
    top_y = box_y + box_height / 2

    if annotation_mode == "resumed" and len(update_runs) >= 2:
        first_start = update_runs[0][0]
        original_end = first_start + update_ticks
        arrow_y = lane_top_y + 0.10
        for (_, previous_end), (next_start, next_end) in zip(update_runs[:-1], update_runs[1:], strict=True):
            _draw_top_transition_grammar(
                axes,
                tick_to_x(previous_end) + 0.012,
                tick_to_x(next_start),
                tick_to_x(next_end),
                arrow_y,
                "paused",
                "resumed",
                palette,
            )
        # Draw the full unpaused Original Update dotted outline cleanly above the pause/resume arrows.
        original_box_y = lane_top_y + 0.28
        _draw_box(
            axes,
            tick_to_x(first_start) + 0.008,
            original_box_y,
            tick_to_x(original_end) - tick_to_x(first_start) - 0.016,
            box_height,
            original_label,
            palette.green,
            "white",
            text_color=palette.green,
            font_size=7.0,
            dashed=True,
        )
        # Light vertical tick guide linking the start of Original Update to the first Update chunk.
        guide_x = tick_to_x(first_start) + 0.008
        axes.plot(
            [guide_x, guide_x],
            [lane_top_y + 0.01, original_box_y - 0.01],
            color=palette.green,
            linewidth=0.7,
            linestyle=(0, (1.5, 1.5)),
            zorder=2,
        )
    elif annotation_mode == "discarded":
        discard_positions = {int(pos) for pos in np.flatnonzero(discarded_ticks)}
        for start, end in update_runs:
            if end in discard_positions:
                _draw_box(
                    axes,
                    tick_to_x(start) + 0.008,
                    box_y,
                    tick_to_x(end) - tick_to_x(start) - 0.016,
                    box_height,
                    "discarded",
                    palette.gray_edge,
                    "white",
                    text_color=palette.muted,
                    font_size=6.8,
                    dashed=True,
                )
    elif annotation_mode == "rescheduled" and len(update_runs) >= 2:
        discard_positions = {int(pos) for pos in np.flatnonzero(discarded_ticks)}
        for run_index, (start, end) in enumerate(update_runs[:-1]):
            if end in discard_positions:
                _draw_box(
                    axes,
                    tick_to_x(start) + 0.008,
                    box_y,
                    tick_to_x(end) - tick_to_x(start) - 0.016,
                    box_height,
                    "discarded",
                    palette.gray_edge,
                    "white",
                    text_color=palette.muted,
                    font_size=6.0,
                    dashed=True,
                )
                next_start, next_end = update_runs[run_index + 1]
                _draw_top_transition_grammar(
                    axes,
                    tick_to_x(end) + 0.014,
                    tick_to_x(next_start),
                    tick_to_x(next_end),
                    top_y,
                    "deferred",
                    "rescheduled",
                    palette,
                )


def _configure_matplotlib(palette: _TimelinePalette) -> None:
    """Apply shared LaTeX serif styling for timeline figures."""
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{mathptmx}",
        "font.family": "serif",
        "font.size": 8.4,
        "text.color": palette.ink,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def _infer_annotation_mode(
    update_runs: list[tuple[int, int]],
    discarded: np.ndarray,
    overlaps: bool,
    update_ticks: int | None,
    annotation_mode: str | None = None,
) -> str:
    """Infer update annotation grammar from recorded runs and discard flags."""
    if annotation_mode is not None:
        return annotation_mode
    if np.any(discarded):
        return "rescheduled" if len(update_runs) >= 2 else "discarded"
    if (
        len(update_runs) >= 2
        and not overlaps
        and update_ticks is not None
        and any((end - start) < update_ticks for start, end in update_runs)
    ):
        return "resumed"
    return "none"


def _draw_transfer_arrow(
    axes: plt.Axes,
    emit_tick: float,
    source_y: float,
    target_y: float,
    target_intervals: list[tuple[int, int]],
    box_height: float,
    tick_to_x: Any,
    *,
    color: str,
    label: str = "",
    alignment: str = "right",
    offset_x: float = -0.035,
    missed_color: str | None = None,
    defer_to_tick: float | None = None,
) -> None:
    """Draw one inter-row transfer arrow: optional source hold, vertical drop, and target wait into next interval."""
    going_down = source_y > target_y
    source_edge_y = source_y if going_down else source_y + box_height
    target_edge_y = target_y + box_height + 0.015 if going_down else target_y - 0.015
    target_wait_y = (
        target_y + HORIZONTAL_WAIT_OFFSET_RATIO * box_height
        if going_down
        else target_y + (1.0 - HORIZONTAL_WAIT_OFFSET_RATIO) * box_height
    )
    source_wait_y = (
        source_y + (1.0 - HORIZONTAL_WAIT_OFFSET_RATIO) * box_height
        if going_down
        else source_y + HORIZONTAL_WAIT_OFFSET_RATIO * box_height
    )

    drop_tick = emit_tick
    drop_start_y = source_edge_y
    if defer_to_tick is not None and defer_to_tick > emit_tick:
        # Source holds result until target finishes in-flight processing, then drops vertically.
        axes.plot(
            [tick_to_x(emit_tick), tick_to_x(defer_to_tick)],
            [source_wait_y, source_wait_y],
            color=color,
            linewidth=0.85,
            linestyle=(0, (1.8, 1.6)),
            zorder=8,
        )
        drop_tick = defer_to_tick
        drop_start_y = source_wait_y

    drop_x = tick_to_x(drop_tick)
    in_flight = [interval for interval in target_intervals if interval[0] < drop_tick < interval[1]]
    if in_flight:
        _draw_arrow(
            axes,
            (drop_x, drop_start_y),
            (drop_x, target_edge_y),
            label=label,
            color=color if missed_color is None else missed_color,
            dashed=True,
            alignment=alignment,
            offset_x=offset_x,
        )
        return

    next_intervals = [interval for interval in target_intervals if interval[0] >= drop_tick]
    if not next_intervals:
        if defer_to_tick is not None:
            _draw_arrow(axes, (drop_x, drop_start_y), (drop_x, target_edge_y), label=label, color=color)
        return

    next_start = float(next_intervals[0][0])
    if next_start <= drop_tick:
        # Lands right as target interval begins: single vertical solid arrow to box edge.
        _draw_arrow(
            axes,
            (drop_x, drop_start_y),
            (drop_x, target_edge_y),
            label=label,
            color=color,
            alignment=alignment,
            offset_x=offset_x,
        )
        return

    # Lands during idle space: vertical drop to target wait line, then dotted horizontal arrow into next interval.
    drop_tip_y = target_wait_y + 0.008 if going_down else target_wait_y - 0.008
    _draw_arrow(
        axes,
        (drop_x, drop_start_y),
        (drop_x, drop_tip_y),
        label=label,
        color=color,
        alignment=alignment,
        offset_x=offset_x,
    )
    axes.add_patch(
        FancyArrowPatch(
            (drop_x + 0.010, target_wait_y),
            (tick_to_x(next_start) + 0.008, target_wait_y),
            arrowstyle="-|>,head_length=2.8,head_width=1.6",
            color=color,
            linewidth=0.85,
            linestyle=(0, (1.8, 1.6)),
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )


def _draw_theta_overlay(
    axes: plt.Axes,
    panel: _PanelData,
    display_start_tick: int,
    tick_to_x: Any,
    policy_y: float,
    learner_y: float,
    box_height: float,
    policy_intervals: list[tuple[int, int]],
    palette: _TimelinePalette,
) -> None:
    """Draw parameter version theta labels on Policy boxes and weight-transfer arrows from Learner."""
    num_ticks = len(panel.new_observation)
    for mask, theta_trace in (
        (panel.ran_perceive, panel.perceive_theta),
        (panel.ran_search, panel.search_theta),
        (panel.ran_act, panel.act_theta),
    ):
        if theta_trace is None:
            continue
        for start, end in _runs_from_mask(mask):
            if end <= display_start_tick or start >= num_ticks - 1:
                continue
            version = int(theta_trace[start])
            if version < 0:
                continue
            clipped_end = min(end, num_ticks - 1)
            center_x = 0.5 * (tick_to_x(float(start)) + tick_to_x(float(clipped_end)))
            color = palette.green if version > 0 else palette.rust
            axes.text(
                center_x,
                policy_y + box_height + LABEL_ABOVE_BOX_OFFSET,
                rf"$\theta_{{{version}}}$",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=color,
                zorder=8,
            )

    update_runs = [
        (start, min(end, num_ticks - 1))
        for start, end in _runs_from_mask(panel.ran_update)
        if end > display_start_tick and start < num_ticks - 1
    ]
    label_y = learner_y + box_height + LABEL_ABOVE_BOX_OFFSET
    for idx, (done_t, apply_t) in enumerate(zip(panel.update_done_ticks, panel.weight_swap_ticks, strict=False)):
        old_ver, new_ver = idx, idx + 1
        deferred = apply_t > done_t
        color = palette.rust if deferred else palette.green
        label_x = (
            0.5 * (tick_to_x(float(update_runs[idx][0])) + tick_to_x(float(update_runs[idx][1])))
            if idx < len(update_runs)
            else tick_to_x(float(done_t))
        )
        _draw_transfer_arrow(
            axes,
            float(done_t),
            learner_y,
            policy_y,
            policy_intervals,
            box_height,
            tick_to_x,
            color=color,
            defer_to_tick=float(apply_t),
        )
        axes.text(
            label_x,
            label_y,
            rf"Update $\theta_{{{old_ver}}} \to \theta_{{{new_ver}}}$ applied on tick {apply_t}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=color,
            zorder=9,
        )


def _draw_interval_boxes(
    axes: plt.Axes,
    spans: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    y: float,
    box_height: float,
    label: str,
    edge: str,
    fill: str,
    display_start_tick: int,
    num_ticks: int,
    tick_to_x: Any,
) -> list[tuple[int, int, int]]:
    """Draw visible boxes for spans and return [(index, start, clipped_end)] for downstream arrows."""
    drawn: list[tuple[int, int, int]] = []
    for index, (start, end) in enumerate(spans):
        if end <= display_start_tick or start >= num_ticks - 1:
            continue
        clipped_end = min(end, num_ticks - 1)
        _draw_box(
            axes,
            tick_to_x(start) + 0.008,
            y,
            tick_to_x(clipped_end) - tick_to_x(start) - 0.016,
            box_height,
            label,
            edge,
            fill,
        )
        drawn.append((index, start, clipped_end))
    return drawn


def _draw_env_steps(
    axes: plt.Axes,
    panel: _PanelData,
    visible_boundary_indices: list[tuple[int, int]],
    update_starts: set[int],
    agent_step_starts: set[int],
    step_duration: int,
    tick_to_x: Any,
    env_y: float,
    policy_y: float,
    box_height: float,
    palette: _TimelinePalette,
) -> None:
    """Draw environment Step boxes and vertical observation arrows."""
    for observation_index, boundary in visible_boundary_indices:
        step_left, step_right = tick_to_x(float(boundary - step_duration)), tick_to_x(float(boundary))
        observed = (
            bool(panel.ran_perceive[boundary])
            or (boundary in update_starts)
            or (boundary in agent_step_starts)
        )
        edge, fill, text_color = (
            (palette.rust, palette.rust_fill, palette.ink)
            if observed
            else (palette.gray_edge, palette.gray_fill, palette.muted)
        )
        _draw_box(
            axes,
            step_left + 0.008,
            env_y,
            step_right - step_left - 0.016,
            box_height,
            "Step",
            edge,
            fill,
            text_color=text_color,
            font_size=6.8,
        )
        _draw_arrow(
            axes,
            (step_right, env_y + box_height),
            (step_right, policy_y - 0.015),
            label=f"$S_{{{observation_index}}}$",
            color=palette.ink if observed else palette.muted,
            dashed=not observed,
        )


def _draw_panel(
    axes: plt.Axes,
    panel: _PanelData,
    env_step_rate: int,
    step_duration: int,
    update_ticks: int,
    display_start_tick: int,
    width_inches: float,
    palette: _TimelinePalette,
) -> None:
    """Render one timeline panel directly from recorded per-tick boolean traces."""
    min_tick = float(display_start_tick - step_duration)
    max_tick = float(len(panel.new_observation) - 1) + 0.5
    row_labels = (panel.policy_label, panel.learner_label) if panel.multi_lane else ("Agent",)
    longest_label = max(len(lbl) for lbl in (*row_labels, "Time", "Env"))
    lane_left = max(0.72, 0.088 * longest_label + 0.14)
    lane_right = width_inches - 0.08

    def tick_to_x(tick_value: float) -> float:
        return lane_left + (tick_value - min_tick) / (max_tick - min_tick) * (lane_right - lane_left)

    geometry = _panel_geometry(panel.multi_lane, panel.annotation_mode, panel.show_bottom_label, panel.show_theta)
    top_limit = geometry["top_limit"] if panel.title else geometry["title_y"] - 0.04
    axes.set_xlim(0.0, width_inches)
    axes.set_ylim(0.0, top_limit)
    axes.set_aspect("equal")
    axes.axis("off")

    all_boundaries = np.flatnonzero(panel.new_observation)
    visible_boundary_indices = [
        (obs_idx, int(boundary))
        for obs_idx, boundary in enumerate(all_boundaries)
        if int(boundary) >= display_start_tick
    ]
    boundary_ticks = np.asarray([boundary for _, boundary in visible_boundary_indices], dtype=int)
    env_step_intervals = [(int(b - step_duration), int(b)) for b in boundary_ticks]
    bottom_label = (
        f"Ticks (Environment step rate is {env_step_rate} and step duration is {step_duration})"
        if panel.show_bottom_label
        else None
    )
    _draw_lanes(axes, panel, geometry, boundary_ticks, tick_to_x, lane_left, lane_right, bottom_label, palette)

    box_height = geometry["box_height"]
    env_y, policy_y, learner_y = geometry["env_y"], geometry["policy_y"], geometry["learner_y"]
    num_ticks = len(panel.new_observation)
    update_runs = [
        (start, min(end, num_ticks - 1))
        for start, end in _runs_from_mask(panel.ran_update)
        if end > display_start_tick and start < num_ticks - 1
    ]
    _draw_env_steps(
        axes,
        panel,
        visible_boundary_indices,
        {start for start, _ in update_runs},
        {start for start, _ in panel.agent_step_spans},
        step_duration,
        tick_to_x,
        env_y,
        policy_y,
        box_height,
        palette,
    )

    for mask, label, edge, fill in (
        (panel.ran_perceive, "Perceive", palette.navy, palette.navy_fill),
        (panel.ran_search, "Search", palette.purple, palette.purple_fill),
    ):
        _draw_interval_boxes(
            axes, _runs_from_mask(mask), policy_y, box_height, label, edge, fill, display_start_tick, num_ticks, tick_to_x
        )

    for spans, label in ((panel.agent_step_spans, panel.agent_step_label), (_runs_from_mask(panel.ran_act), "Act")):
        drawn = _draw_interval_boxes(
            axes, spans, policy_y, box_height, label, palette.navy, palette.navy_fill, display_start_tick, num_ticks, tick_to_x
        )
        for action_index, _, end in drawn:
            _draw_transfer_arrow(
                axes,
                float(end),
                policy_y,
                env_y,
                env_step_intervals,
                box_height,
                tick_to_x,
                color=palette.ink,
                label=f"$A_{{{action_index}}}$",
                missed_color=palette.muted,
            )

    discard_positions = {int(pos) for pos in np.flatnonzero(panel.discarded)}
    for start, end in update_runs:
        is_aborted = end in discard_positions
        edge, fill, text_color = (
            (palette.gray_edge, palette.gray_fill, palette.muted)
            if is_aborted
            else (palette.green, palette.green_fill, palette.ink)
        )
        _draw_box(
            axes,
            tick_to_x(start) + 0.008,
            learner_y,
            tick_to_x(end) - tick_to_x(start) - 0.016,
            box_height,
            panel.update_label,
            edge,
            fill,
            text_color=text_color,
        )

    _draw_update_annotations(
        axes,
        update_runs,
        update_ticks,
        panel.discarded,
        tick_to_x,
        learner_y + box_height,
        panel.annotation_mode,
        palette,
        original_label=panel.original_update_label,
    )
    if panel.show_theta:
        policy_active = panel.ran_perceive | panel.ran_search | panel.ran_act
        policy_intervals = _runs_from_mask(policy_active)
        _draw_theta_overlay(
            axes, panel, display_start_tick, tick_to_x, policy_y, learner_y, box_height, policy_intervals, palette
        )


def render_timelines_from_disk(args: TimelinePlotArgs, trace_path: Path) -> tuple[Path, Path]:
    """Load recorded execution traces from disk and render unified vector PDF and SVG timelines.

    Args:
        args: Timeline plot command-line settings.
        trace_path: Path to the saved execution_traces.npz archive.

    Returns:
        Tuple of (pdf_path, svg_path) saved under args.output_dir.
    """
    palette = _TimelinePalette()
    _configure_matplotlib(palette)

    with np.load(trace_path) as data:
        env_step_rate = int(data["env_step_rate"])
        step_duration = int(data["step_duration"])
        update_ticks = int(data["update_ticks"])
        display_start_tick = int(data["display_start_tick"]) if "display_start_tick" in data else args.display_start_tick
        algorithm = str(data["algorithm"]) if "algorithm" in data else args.algorithm
        update_label = "Learn" if algorithm == "qrc" else "Update"
        original_update_label = "Original Learn" if algorithm == "qrc" else "Original Update"
        panel_specs = (
            ("Single-threaded blocking", "blocking", "none", False),
            ("Single-threaded blocking with stale observation", "blocking_stale", "none", False),
            ("Single-threaded blocking with stale observation overshoot", "blocking_stale_overshoot", "none", False),
            ("Single-threaded non-blocking", "non_blocking_drop", "discarded", False),
            ("Multi-threaded", "multi_threaded", "none", False),
            ("Single-threaded non-blocking resume", "non_blocking", "resumed", False),
            ("Single-threaded non-blocking rescheduled", "rescheduled", "rescheduled", True),
        )
        panels = []
        for title, model_name, mode, show_bottom in panel_specs:
            ran_perceive = np.array(data[f"{model_name}_ran_perceive"])
            ran_search = (
                np.array(data[f"{model_name}_ran_search"])
                if f"{model_name}_ran_search" in data
                else np.zeros_like(ran_perceive)
            )
            ran_act = np.array(data[f"{model_name}_ran_act"])
            ran_update = np.array(data[f"{model_name}_ran_update"])
            # Place updates on a second row automatically whenever active ticks overlap inference.
            overlaps = bool(np.any((ran_perceive | ran_search | ran_act) & ran_update))
            new_obs_key = (
                f"{model_name}_new_observation"
                if f"{model_name}_new_observation" in data
                else f"{model_name}_obs_ready"
            )
            panels.append(
                _PanelData(
                    title=title,
                    new_observation=np.array(data[new_obs_key]),
                    ran_perceive=ran_perceive,
                    ran_search=ran_search,
                    ran_act=ran_act,
                    ran_update=ran_update,
                    discarded=np.array(data[f"{model_name}_discarded"]),
                    multi_lane=overlaps,
                    annotation_mode=mode,
                    show_bottom_label=show_bottom,
                    update_label=update_label,
                    original_update_label=original_update_label,
                )
            )

    heights = [
        _panel_geometry(panel.multi_lane, panel.annotation_mode, panel.show_bottom_label)["top_limit"]
        for panel in panels
    ]
    panel_gap = 0.16
    total_height = sum(heights) + panel_gap * (len(heights) - 1)

    figure, axes_list = plt.subplots(
        len(panels),
        1,
        figsize=(args.width_inches, total_height),
        gridspec_kw={"height_ratios": heights, "hspace": panel_gap / (sum(heights) / len(heights))},
    )
    figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    for axes, panel in zip(axes_list, panels, strict=True):
        _draw_panel(axes, panel, env_step_rate, step_duration, update_ticks, display_start_tick, args.width_inches, palette)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _output_prefix(args.algorithm)
    pdf_path = args.output_dir / f"{prefix}execution_timelines.pdf"
    svg_path = args.output_dir / f"{prefix}execution_timelines.svg"
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.04)
    if args.preview_png is not None:
        args.preview_png.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.preview_png, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(figure)
    return pdf_path, svg_path


def plot_sim_timeline(
    agent: Any,
    async_env: AsyncEnvironment,
    env_params: Any,
    output_path: Path,
    title: str = "Custom simulation",
    num_ticks: int = 60,
    step_duration: int = 2,
    width_inches: float = 6.5,
    seed: int = 0,
) -> Path:
    """Record any agent's sim() on GPU and render its single-panel timeline directly to output_path.

    Supports any agent exposing ``agent.sim(observation, rng)`` and ``agent.timers``.
    Rows are assigned automatically from overlapping active ticks.

    Args:
        agent: Initialized agent PyTree with ``timers`` and ``sim``.
        async_env: AsyncEnvironment wrapping a Gymnax environment.
        env_params: Environment parameters passed to ``async_env``.
        output_path: Destination image path (PDF, SVG, or PNG).
        title: Bold panel title.
        num_ticks: Number of simulator ticks to record and plot.
        step_duration: Visual width in ticks of each environment Step block.
        width_inches: Figure width in inches.
        seed: Base PRNG seed for recording.

    Returns:
        Path to the written output_path.
    """
    palette = _TimelinePalette()
    _configure_matplotlib(palette)
    trace = record_sim_trace(agent, async_env, env_params, num_ticks=num_ticks, seed=seed)
    zeros = np.zeros(num_ticks, dtype=bool)
    ran_perceive = trace.get("perceive_active", zeros)
    ran_search = trace.get("decision_time_plan_active", zeros)
    ran_act = trace.get("act_active", zeros)
    update_key = "learn" if "learn_active" in trace else "background_plan"
    ran_update = trace.get(f"{update_key}_active", zeros)
    discarded = trace.get(f"{update_key}_discarded", zeros)
    overlaps = bool(np.any((ran_perceive | ran_search | ran_act) & ran_update))

    update_ticks = (
        int(agent.timers[update_key].default_ticks)
        if update_key in agent.timers
        else int(ran_update.sum())
    )
    annotation_mode = _infer_annotation_mode(_runs_from_mask(ran_update), discarded, overlaps, update_ticks)

    panel = _PanelData(
        title=title,
        new_observation=trace["new_observation"],
        ran_perceive=ran_perceive,
        ran_search=ran_search,
        ran_act=ran_act,
        ran_update=ran_update,
        discarded=discarded,
        multi_lane=overlaps,
        annotation_mode=annotation_mode,
        show_bottom_label=True,
        update_label="Learn" if update_key == "learn" else "Update",
        original_update_label="Original Learn" if update_key == "learn" else "Original Update",
    )
    height = _panel_geometry(overlaps, annotation_mode, True)["top_limit"]
    figure, axes = plt.subplots(1, 1, figsize=(width_inches, height))
    figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    _draw_panel(axes, panel, int(async_env.agent_tick_rate), step_duration, update_ticks, 0, width_inches, palette)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(figure)
    return output_path


def _process_active_at(spec: Any, offset: int) -> bool:
    """Return whether a process entry (bool, (start, end), or range) is active at offset."""
    if isinstance(spec, range):
        return offset in spec
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        return int(spec[0]) <= offset < int(spec[1])
    return bool(spec)


class Timeline:
    """Callable per-tick timeline recorder and vector figure plotter for AsyncEnvironment loops."""

    def __init__(
        self,
        title: str = "",
        env_step_rate: int | None = None,
        step_duration: int = 1,
        show_theta: bool = False,
        policy_label: str = "Policy",
        learner_label: str = "Learner",
        update_label: str | None = None,
        agent_step_label: str = "Agent Step",
    ) -> None:
        """Initialize an empty timeline recorder."""
        self.title = title
        self.env_step_rate = env_step_rate
        self.step_duration = step_duration
        self.show_theta = show_theta
        self.policy_label = policy_label
        self.learner_label = learner_label
        self.update_label = update_label
        self._inferred_update_label = "Update"
        self.agent_step_label = agent_step_label

        self._new_observation: list[bool] = [True]
        self._perceive: list[bool] = []
        self._search: list[bool] = []
        self._act: list[bool] = []
        self._update: list[bool] = []
        self._discarded: list[bool] = []
        self._perceive_theta: list[int] = []
        self._search_theta: list[int] = []
        self._act_theta: list[int] = []
        self._agent_step_spans: list[tuple[int, int]] = []
        self._update_done_ticks: list[int] = []
        self._weight_swap_ticks: list[int] = []
        self._tick: int = 0

    def record_weight_update(self, done_tick: int, swap_tick: int) -> None:
        """Record a completed background update and the tick its weights are applied."""
        self._update_done_ticks.append(int(done_tick))
        self._weight_swap_ticks.append(int(swap_tick))

    def __call__(
        self,
        processes: dict[str, Any],
        *,
        dt: int | Any = 1,
        info: dict[str, Any] | None = None,
        discarded: bool | dict[str, Any] = False,
        theta: dict[str, int] | None = None,
    ) -> None:
        """Record active process booleans or relative (start, end) ranges over dt ticks."""
        span = max(1, int(dt))
        start_tick = self._tick
        end_tick = start_tick + span

        perceive_spec = processes.get("perceive", processes.get("perception", False))
        search_spec = processes.get("search", processes.get("decision_time_plan", processes.get("planning", False)))
        act_spec = processes.get("act", processes.get("acting", False))
        if "learn" in processes and "update" not in processes and "background_plan" not in processes:
            self._inferred_update_label = "Learn"
        update_spec = processes.get("update", processes.get("background_plan", processes.get("learn", False)))
        agent_step_spec = processes.get("agent_step", False)
        discard_on = (
            any(bool(flag) for flag in discarded.values()) if isinstance(discarded, dict) else bool(discarded)
        )

        if isinstance(agent_step_spec, (tuple, list)) and len(agent_step_spec) == 2:
            self._agent_step_spans.append((start_tick + int(agent_step_spec[0]), start_tick + int(agent_step_spec[1])))
        elif isinstance(agent_step_spec, range) and len(agent_step_spec) > 0:
            self._agent_step_spans.append((start_tick + agent_step_spec.start, start_tick + agent_step_spec.stop))
        elif bool(agent_step_spec):
            self._agent_step_spans.append((start_tick, end_tick))

        p_theta = int(theta["perceive"]) if (theta and "perceive" in theta) else -1
        s_theta = int(theta["search"]) if (theta and "search" in theta) else -1
        a_theta = int(theta["act"]) if (theta and "act" in theta) else -1

        for offset in range(span):
            perceive_on = _process_active_at(perceive_spec, offset)
            search_on = _process_active_at(search_spec, offset)
            act_on = _process_active_at(act_spec, offset)
            update_on = _process_active_at(update_spec, offset)
            self._perceive.append(perceive_on)
            self._search.append(search_on)
            self._act.append(act_on)
            self._update.append(update_on)
            self._discarded.append(discard_on and (offset == span - 1))
            self._perceive_theta.append(p_theta if perceive_on else -1)
            self._search_theta.append(s_theta if search_on else -1)
            self._act_theta.append(a_theta if act_on else -1)
            is_boundary = (
                bool(info.get("new_observation", False)) if (info is not None and offset == span - 1) else False
            )
            self._new_observation.append(is_boundary)

        self._tick = end_tick

    def plot(
        self,
        output_path: str | Path,
        *,
        title: str | None = None,
        step_duration: int | None = None,
        display_start_tick: int = 0,
        width_inches: float = 6.5,
        show_bottom_label: bool = True,
        show_theta: bool | None = None,
        update_ticks: int | None = None,
        annotation_mode: str | None = None,
    ) -> Path:
        """Render the recorded ticks to output_path (PDF, SVG, or PNG)."""
        palette = _TimelinePalette()
        plt.rcParams.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{mathptmx}",
            "font.family": "serif",
            "font.size": 8.4,
            "text.color": palette.ink,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        })
        num_ticks = len(self._new_observation)
        new_observation = np.asarray(self._new_observation, dtype=bool)

        def _pad(flags: list[bool]) -> np.ndarray:
            return np.asarray([*flags, False], dtype=bool)

        ran_perceive = _pad(self._perceive)
        ran_search = _pad(self._search)
        ran_act = _pad(self._act)
        ran_update = _pad(self._update)
        discarded = _pad(self._discarded)
        ran_agent_step = np.zeros(num_ticks, dtype=bool)
        for s_t, e_t in self._agent_step_spans:
            ran_agent_step[s_t : min(e_t, num_ticks)] = True

        overlaps = bool(np.any((ran_perceive | ran_search | ran_act | ran_agent_step) & ran_update))
        boundaries = np.flatnonzero(new_observation)
        inferred_rate = (
            int(self.env_step_rate)
            if self.env_step_rate is not None
            else (int(np.min(np.diff(boundaries))) if len(boundaries) >= 2 else max(1, self.step_duration))
        )
        eff_step_duration = (
            min(inferred_rate, self.step_duration) if step_duration is None else min(inferred_rate, step_duration)
        )
        eff_show_theta = self.show_theta if show_theta is None else show_theta

        eff_mode = _infer_annotation_mode(_runs_from_mask(ran_update), discarded, overlaps, update_ticks, annotation_mode)

        panel = _PanelData(
            title=self.title if title is None else title,
            new_observation=new_observation,
            ran_perceive=ran_perceive,
            ran_search=ran_search,
            ran_act=ran_act,
            ran_update=ran_update,
            discarded=discarded,
            multi_lane=overlaps,
            annotation_mode=eff_mode,
            show_bottom_label=show_bottom_label,
            update_label=self._inferred_update_label if self.update_label is None else self.update_label,
            show_theta=eff_show_theta,
            perceive_theta=np.asarray([*self._perceive_theta, -1], dtype=int) if eff_show_theta else None,
            search_theta=np.asarray([*self._search_theta, -1], dtype=int) if eff_show_theta else None,
            act_theta=np.asarray([*self._act_theta, -1], dtype=int) if eff_show_theta else None,
            update_done_ticks=tuple(self._update_done_ticks),
            weight_swap_ticks=tuple(self._weight_swap_ticks),
            agent_step_spans=tuple(self._agent_step_spans),
            agent_step_label=self.agent_step_label,
            policy_label=self.policy_label,
            learner_label=self.learner_label,
        )
        eff_update_ticks = int(ran_update.sum()) if update_ticks is None else int(update_ticks)
        geom = _panel_geometry(overlaps, eff_mode, show_bottom_label, eff_show_theta)
        height = geom["top_limit"] if panel.title else geom["title_y"] - 0.04
        figure, axes = plt.subplots(1, 1, figsize=(width_inches, height))
        figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
        _draw_panel(
            axes,
            panel,
            inferred_rate,
            eff_step_duration,
            eff_update_ticks,
            display_start_tick,
            width_inches,
            palette,
        )
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(dest, bbox_inches="tight", pad_inches=0.04)
        plt.close(figure)
        return dest


def main(args: TimelinePlotArgs | None = None) -> None:
    """Record execution traces if missing or requested, then plot strictly from disk.

    Args:
        args: Optional parsed TimelinePlotArgs (parsed from CLI when None).
    """
    parsed_args = tyro.cli(TimelinePlotArgs) if args is None else args
    trace_path = parsed_args.output_dir / f"{_output_prefix(parsed_args.algorithm)}execution_traces.npz"
    if parsed_args.record or not _traces_match_args(trace_path, parsed_args):
        trace_path = record_traces(parsed_args)
    render_timelines_from_disk(parsed_args, trace_path)


if __name__ == "__main__":
    main()
