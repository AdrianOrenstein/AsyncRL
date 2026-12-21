"""Semi-MDP QRC-SPR and StreamQ-SPR discounting TD targets and traces by gamma**duration."""

from __future__ import annotations

from typing import Any

import jax
from algs.stream_spr.stream_spr import AsyncQRCSPR, AsyncStreamQSPR
from algs.stream_spr.sync_stream_spr import StreamSPRConfig
from flax import struct


@struct.dataclass
class SemiMDPQRCSPR(AsyncQRCSPR):
    """Semi-MDP QRC-SPR discounting TD targets and Watkins traces by gamma**duration."""

    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=True)

    @classmethod
    def create(
        cls, config: StreamSPRConfig, action_dim: int, obs_shape: tuple[int, ...], rng: jax.Array, **kwargs: Any
    ) -> tuple[SemiMDPQRCSPR, jax.Array]:
        """Initialize SemiMDPQRCSPR defaulting agent_discount_factor to config.gamma."""
        kwargs.setdefault("agent_discount_factor", float(config.gamma))
        return super().create(config, action_dim, obs_shape, rng, **kwargs)


@struct.dataclass
class SemiMDPStreamQSPR(AsyncStreamQSPR):
    """Semi-MDP StreamQ-SPR discounting TD targets and ObGD traces by gamma**duration."""

    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=True)

    @classmethod
    def create(
        cls, config: StreamSPRConfig, action_dim: int, obs_shape: tuple[int, ...], rng: jax.Array, **kwargs: Any
    ) -> tuple[SemiMDPStreamQSPR, jax.Array]:
        """Initialize SemiMDPStreamQSPR defaulting agent_discount_factor to config.gamma."""
        kwargs.setdefault("agent_discount_factor", float(config.gamma))
        return super().create(config, action_dim, obs_shape, rng, **kwargs)


__all__ = ["SemiMDPQRCSPR", "SemiMDPStreamQSPR"]
