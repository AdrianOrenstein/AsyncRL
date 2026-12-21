"""Update-observing Semi-MDP QRC-SPR and StreamQ-SPR appending streaming schedule features."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from algs.stream_spr.semi_mdp_stream_spr import SemiMDPQRCSPR, SemiMDPStreamQSPR
from algs.stream_spr.sync_stream_spr import StreamSPRConfig
from flax import struct
from sim.sim import RunningStats, encode_update_schedule, schedule_bit_count


@struct.dataclass
class UpdateObservingQRCSPR(SemiMDPQRCSPR):
    """Semi-MDP QRC-SPR whose perceive appends streaming update-schedule features."""

    @classmethod
    def _encoded_observation_shape(cls, config: StreamSPRConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        return (math.prod(obs_shape) + schedule_bit_count(1) + 1,)

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        norm_obs = self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)
        return encode_update_schedule(norm_obs, jnp.int32(0), 1)


@struct.dataclass
class UpdateObservingStreamQSPR(SemiMDPStreamQSPR):
    """Semi-MDP StreamQ-SPR whose perceive appends streaming update-schedule features."""

    @classmethod
    def _encoded_observation_shape(cls, config: StreamSPRConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        return (math.prod(obs_shape) + schedule_bit_count(1) + 1,)

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        norm_obs = self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)
        return encode_update_schedule(norm_obs, jnp.int32(0), 1)


__all__ = ["UpdateObservingQRCSPR", "UpdateObservingStreamQSPR"]
