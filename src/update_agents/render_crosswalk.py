"""Draw one Crosswalk frame from a recorded state, outside the JAX training loop."""

import jax
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .crosswalk import (
    AGENT_COL, CURB, LANE_DIRS, MAX_EP_STEPS, N_COLS, TICKS_PER_CELL,
    TRAFFIC_ROWS, CrosswalkState,
)


# Draw at twice the output resolution for smooth edges.
CELL = 128
WIDTH, HEIGHT = N_COLS * CELL, (CURB + 1) * CELL
AGENT_X = AGENT_COL * CELL + CELL // 2
INK = "#12263A"
PURPLE = "#6038B8"
RED = "#BC2B42"
FONT = ImageFont.load_default(size=32)
ROWS = TRAFFIC_ROWS.tolist()
LANES = tuple(zip(ROWS, LANE_DIRS.tolist(), TICKS_PER_CELL.tolist()))


def _draw_road(draw: ImageDraw.ImageDraw) -> None:
    for row, label in ((0, "GOAL"), (4, "MEDIAN"), (CURB, "CURB")):
        top = row * CELL
        color = "#FFE6A1" if row == 0 else "#C4E9D8"
        draw.rectangle((0, top, WIDTH, top + CELL - 1), fill=color)
        draw.text((36, top + CELL // 2), label, fill=INK, font=FONT, anchor="lm")

    for row, direction, _ in LANES:
        top = row * CELL
        if row - 1 in ROWS:
            for x in range(0, WIDTH, CELL):
                draw.line((x + 16, top, x + 88, top), fill="#8192A3", width=4)

        # Lane arrows and the crossing stripe stay fixed as cars pass over them.
        y = top + CELL // 2
        for col in (1, N_COLS - 2):
            x = col * CELL + CELL // 2
            tail = x - direction * 14
            draw.line([(tail, y - 19), (x + direction * 10, y), (tail, y + 19)],
                      fill="#8498AC", width=7)
        for dy in range(8, CELL, 32):
            draw.rectangle((AGENT_X - 51, top + dy, AGENT_X + 51, top + dy + 14), "#ABBAC6")


def _draw_car(draw: ImageDraw.ImageDraw, x: int, y: int, direction: int, ticks: int) -> None:
    """Orange cars move every tick, blue cars every other tick."""
    paint = "#FF9364" if ticks == 1 else "#55C4EE"
    draw.rounded_rectangle((x - 56, y - 34, x + 56, y + 34), 16, fill=paint, outline=INK, width=4)
    draw.rounded_rectangle((x - 31, y - 27, x + 31, y + 27), 10, fill=INK)
    roof = x - 5 * direction
    draw.rectangle((roof - 14, y - 27, roof + 14, y + 27), fill=paint)
    front, rear = x + 46 * direction, x - 46 * direction
    for dy in (-18, 18):
        draw.line((front, y + dy - 7, front, y + dy + 7), fill="#FFF7CD", width=8)
        draw.line((rear, y + dy - 6, rear, y + dy + 6), fill="#AD2637", width=6)


def _draw_agent(draw: ImageDraw.ImageDraw, row: int, updating: bool, hit: bool) -> None:
    x, y = AGENT_X, row * CELL + CELL // 2
    if updating or hit:
        color = RED if hit else PURPLE
        label = "HIT" if hit else "UPDATING"
        draw.rounded_rectangle((WIDTH - 244, 25, WIDTH - 26, 103), 22, fill=color)
        draw.text((WIDTH - 135, 64), label, font=FONT, anchor="mm", fill="white")
        draw.ellipse((x - 55, y - 55, x + 55, y + 55), fill=color, outline="white", width=5)
    if hit:
        draw.line((x - 20, y - 20, x + 20, y + 20), fill="white", width=10)
        draw.line((x - 20, y + 20, x + 20, y - 20), fill="white", width=10)
    else:
        draw.ellipse((x - 36, y - 36, x + 36, y + 36), fill="#FFD342", outline=INK, width=6)


def render_crosswalk(state: CrosswalkState, *, updating: bool = False) -> np.ndarray:
    """Return a uint8 RGB frame. The runner supplies whether this tick is an UPDATE."""
    state = jax.device_get(state)
    image = Image.new("RGB", (WIDTH, HEIGHT), "#304357")
    draw = ImageDraw.Draw(image)
    _draw_road(draw)
    for (row, direction, ticks), columns in zip(LANES, state.car_pos):
        for col in columns:
            x = int(col) * CELL + CELL // 2
            y = row * CELL + CELL // 2
            _draw_car(draw, x, y, direction, ticks)

    _draw_agent(draw, int(state.row), updating, bool(state.hits))
    clock = f"TICK  {int(state.time):03d} / {MAX_EP_STEPS}"
    draw.text((WIDTH - 36, HEIGHT - CELL // 2), clock, fill=INK, font=FONT, anchor="rm")
    frame = image.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.LANCZOS)
    return np.asarray(frame)
