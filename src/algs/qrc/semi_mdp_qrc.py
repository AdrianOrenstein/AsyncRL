"""Semi-MDP QRC(lambda) discounting TD targets and traces by gamma**duration."""

from __future__ import annotations

from typing import Any

import jax
from algs.qrc.qrc import AsyncQRC
from algs.qrc.sync_qrc import QRCConfig
from flax import struct


@struct.dataclass
class SemiMDPQRC(AsyncQRC):
    """Asynchronous Semi-MDP QRC(lambda) discounting TD targets and traces by gamma**duration."""

    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=True)

    @classmethod
    def create(
        cls,
        config: QRCConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SemiMDPQRC, jax.Array]:
        """Initialize SemiMDPQRC defaulting agent_discount_factor to config.gamma."""
        kwargs.setdefault("agent_discount_factor", float(config.gamma))
        return super().create(config, action_dim, obs_shape, rng, **kwargs)


__all__ = ["SemiMDPQRC"]
