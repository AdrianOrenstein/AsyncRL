"""Crosswalk-v0: cross six traffic lanes with a safe median at row 4.

The agent stays in column 5 and moves between the curb (row 8) and goal
(row 0). Reaching the goal starts another crossing in the same episode.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from gymnax.environments import spaces


STAY, UP, DOWN = 0, 1, 2
CURB = 8
AGENT_COL = 5
N_COLS = 12
TRAFFIC_ROWS = jnp.array([1, 2, 3, 5, 6, 7], dtype=jnp.int32)
LANE_DIRS = jnp.array([1, -1, 1, -1, 1, -1], dtype=jnp.int32)
TICKS_PER_CELL = jnp.array([2, 1, 2, 2, 1, 2], dtype=jnp.int32)
MAX_EP_STEPS = 300


class CrosswalkState(NamedTuple):
    row: jax.Array
    best_row: jax.Array  # Lowest row number reached during this crossing.
    car_pos: jax.Array  # Two columns per traffic lane.
    car_timer: jax.Array  # A lane moves when its timer reaches zero.
    time: jax.Array
    hits: jax.Array


def _sample_cars(key: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Randomize traffic phases, keeping each pair of cars half a road apart."""
    position_key, timer_key = jax.random.split(key)
    first = jax.random.randint(position_key, TRAFFIC_ROWS.shape, 0, N_COLS, dtype=jnp.int32)
    second = (first + N_COLS // 2) % N_COLS
    timers = jax.random.randint(timer_key, TRAFFIC_ROWS.shape, 0, TICKS_PER_CELL, dtype=jnp.int32)
    return jnp.stack((first, second), axis=1), timers


def _advance_cars(state: CrosswalkState) -> tuple[jax.Array, jax.Array]:
    moving = state.car_timer == 0
    shift = jnp.where(moving, LANE_DIRS, 0)
    positions = (state.car_pos + shift[:, None]) % N_COLS
    timers = jnp.where(moving, TICKS_PER_CELL - 1, state.car_timer - 1)
    return positions, timers


def _observe(state: CrosswalkState) -> jax.Array:
    """One-hot agent row, lane occupancy in row order, then normalized timers."""
    row = jax.nn.one_hot(state.row, CURB + 1, dtype=jnp.float32)
    columns = jnp.arange(N_COLS)
    occupied = jnp.any(state.car_pos[:, :, None] == columns, axis=1)
    timers = state.car_timer.astype(jnp.float32) / 2.0
    return jnp.concatenate((row, occupied.ravel(), timers))


class CrosswalkEnv:
    """Gymnax-style interface for AsyncEnvironment. The caller resets on done."""

    name = "Crosswalk-v0"
    default_params = None
    num_actions = 3

    def action_space(self, params=None) -> spaces.Discrete:
        return spaces.Discrete(self.num_actions)

    def observation_space(self, params=None) -> spaces.Box:
        obs_dim = CURB + 1 + len(TRAFFIC_ROWS) * (N_COLS + 1)
        return spaces.Box(0.0, 1.0, (obs_dim,), dtype=jnp.float32)

    def reset(self, key: jax.Array, params=None) -> tuple[jax.Array, CrosswalkState]:
        positions, timers = _sample_cars(key)
        state = CrosswalkState(
            row=jnp.int32(CURB), best_row=jnp.int32(CURB),
            car_pos=positions, car_timer=timers, time=jnp.int32(0), hits=jnp.int32(0),
        )
        return _observe(state), state

    def step(self, key: jax.Array, state: CrosswalkState, action: jax.Array, params=None):
        """Advance one tick and check collisions after both agent and cars move."""
        delta = jnp.where(action == UP, -1, jnp.where(action == DOWN, 1, 0))
        row = jnp.clip(state.row + delta.astype(jnp.int32), 0, CURB)
        positions, timers = _advance_cars(state)
        car_in_column = jnp.any(positions == AGENT_COL, axis=1)
        hit = jnp.any((TRAFFIC_ROWS == row) & car_in_column)
        goal = row == 0

        # Reward new progress once per crossing. A collision cancels progress.
        best_row = jnp.minimum(state.best_row, row)
        progress = 0.25 * (state.best_row - best_row).astype(jnp.float32)
        reward = jnp.where(hit, -1.0, progress + jnp.where(goal, 2.0, 0.0))

        # A goal restarts traffic and progress, but not the episode clock.
        positions, timers = jax.lax.cond(goal, lambda: _sample_cars(key), lambda: (positions, timers))
        next_state = CrosswalkState(
            row=jnp.where(goal, CURB, row),
            best_row=jnp.where(goal, CURB, best_row),
            car_pos=positions,
            car_timer=timers,
            time=state.time + 1,
            hits=state.hits + hit.astype(jnp.int32),
        )

        # A collision on the last tick is a termination, so do not bootstrap.
        truncated = (next_state.time >= MAX_EP_STEPS) & ~hit
        info = {"terminated": hit, "truncated": truncated, "goal": goal, "hit": hit}
        return _observe(next_state), next_state, reward, hit | truncated, info
