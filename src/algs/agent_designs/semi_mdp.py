from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from flax import struct
from interfaces.async_interface import (
    AgentAsyncInterface,
    EnvTransition,
    accumulate_discounted_reward,
    replace_missed_interaction,
)


@struct.dataclass
class SemiMDP(AgentAsyncInterface):
    """Agent design mixin enabling Semi-MDP gamma**duration discounting and missed-reward accumulation."""

    use_semi_mdp: ClassVar[bool] = True
    on_missed_interaction: Callable[..., EnvTransition] = struct.field(
        pytree_node=False, kw_only=True, default=accumulate_discounted_reward
    )

    @classmethod
    def init(cls, *args: Any, **kwargs: Any) -> Any:
        """Initialize agent defaulting agent_discount_factor to config gamma."""
        config = args[0] if args else kwargs.get("config", kwargs.get("agent_config"))
        if isinstance(config, dict) and "gamma" in config:
            kwargs.setdefault("agent_discount_factor", float(config["gamma"]))
        elif hasattr(config, "gamma"):
            kwargs.setdefault("agent_discount_factor", float(config.gamma))
        return super().init(*args, **kwargs)


__all__ = [
    "SemiMDP",
    "accumulate_discounted_reward",
    "replace_missed_interaction",
]
