"""Update-observing Semi-MDP QRC(lambda) appending streaming update-schedule features."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from algs.qrc.semi_mdp_qrc import SemiMDPQRC
from algs.qrc.sync_qrc import QRCConfig
from flax import struct
from sim.sim import RunningStats, encode_update_schedule, schedule_bit_count


@struct.dataclass
class UpdateObservingQRC(SemiMDPQRC):
    """Semi-MDP QRC(lambda) whose perceive appends streaming update-schedule features."""

    @classmethod
    def _encoded_observation_shape(cls, config: QRCConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        extra_dim = schedule_bit_count(1) + 1
        return (math.prod(obs_shape) + extra_dim,)

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        norm_obs = self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)
        return encode_update_schedule(norm_obs, jnp.int32(0), 1)


__all__ = ["UpdateObservingQRC"]
