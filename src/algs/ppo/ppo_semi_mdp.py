from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from algs.ppo.ppo import PPO, _any_across_axes


@struct.dataclass
class SemiMDPPPO(PPO):
    """Semi-MDP PPO aligning perception with obs_ready, acting immediately, then updating."""

    perceive_left: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    act_left: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    learn_left: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)

    latest_action: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    staged_action: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    has_staged: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    has_action: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)

    accumulated_reward: jax.Array = struct.field(default_factory=lambda: jnp.float32(0.0), repr=False)
    pending_done: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    pending_truncated: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    elapsed_steps: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)

    tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    obs_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    state_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    weights_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)

    @classmethod
    def _buffer_prototype(cls, flat_obs: jax.Array) -> dict[str, jax.Array]:
        return {**super()._buffer_prototype(flat_obs), "duration": jnp.int32(1)}

    def _discounts(self, batch: dict[str, jax.Array]) -> jax.Array:
        """Discount each Semi-MDP transition bootstrap by gamma ** duration."""
        return jnp.float32(self.gamma) ** batch["duration"].astype(jnp.float32)

    def _advance_pipeline_tick(
        self,
        launched: jax.Array,
        learn_metrics: jax.Array,
        next_tick: jax.Array,
    ) -> tuple[SemiMDPPPO, jax.Array, dict[str, Any]]:
        """Advance perceive -> act -> learn countdowns by one tick and promote latest_action once act finishes."""
        updated_now = ~jnp.isnan(learn_metrics[0])
        p_active = self.perceive_left > 0
        a_active = (~p_active) & (self.act_left > 0)
        l_active = (~p_active) & (~a_active) & (self.learn_left > 0)

        next_p = jnp.where(p_active, self.perceive_left - 1, self.perceive_left)
        next_a = jnp.where(a_active, self.act_left - 1, self.act_left)
        next_l = jnp.where(l_active, self.learn_left - 1, self.learn_left)

        zero_p = jnp.int32(self.perceive_ticks) == 0
        zero_a = jnp.int32(self.act_ticks) == 0
        zero_l = jnp.int32(self.learn_ticks) == 0

        ran_perceive = p_active | (launched & zero_p)
        ran_act = a_active | (launched & zero_p & zero_a)
        ran_learn = l_active | (launched & updated_now & zero_p & zero_a & zero_l)

        perceive_finished = (p_active & (next_p == 0)) | (launched & zero_p)
        act_finished = (a_active & (next_a == 0)) | (launched & (next_p == 0) & zero_a)
        learn_finished = (l_active & (next_l == 0)) | (launched & updated_now & (next_p == 0) & (next_a == 0) & zero_l)

        action_ready = self.has_staged & (next_p == 0) & (next_a == 0)
        next_latest_action = jnp.where(action_ready, self.staged_action, self.latest_action)
        next_has_action = self.has_action | action_ready
        next_state_tick = jnp.where(perceive_finished, next_tick, self.state_tick)
        next_weights_tick = jnp.where(learn_finished, next_tick, self.weights_tick)

        timeline = {
            "perceive": {
                "active": ran_perceive,
                "inputs": {"obs": self.obs_tick, "weights": self.weights_tick},
                "output": jnp.where(perceive_finished, next_tick, jnp.int32(-1)),
            },
            "act": {
                "active": ran_act,
                "inputs": {"agent_state": next_state_tick, "weights": self.weights_tick},
                "output": jnp.where(act_finished, next_tick, jnp.int32(-1)),
            },
            "learn": {
                "active": ran_learn,
                "inputs": {"obs": self.obs_tick, "weights": self.weights_tick},
                "output": jnp.where(learn_finished, next_tick, jnp.int32(-1)),
            },
        }
        agent = self.replace(
            perceive_left=next_p,
            act_left=next_a,
            learn_left=next_l,
            latest_action=next_latest_action,
            has_action=next_has_action,
            state_tick=next_state_tick,
            weights_tick=next_weights_tick,
        )
        return agent, next_latest_action, {
            "dt": jnp.int32(1),
            "has_action": next_has_action,
            "timeline": timeline,
            "learn": learn_metrics,
        }

    def step(
        self,
        obs: jax.Array,
        reward: Any = None,
        done: Any = False,
        info: dict[str, Any] | None = None,
    ) -> tuple[SemiMDPPPO, jax.Array, dict[str, Any]]:
        """Advance Semi-MDP PPO by one tick, starting perceive on obs_ready, acting immediately, then updating.

        Args:
            obs: Current environment observation.
            reward: Latest environment reward (None for immediate initial seeding).
            done: Episode termination or truncation flag.
            info: Environment info dictionary carrying obs_ready, act_ready, truncated, or true_next_obs.

        Returns:
            Tuple of updated SemiMDPPPO agent, latest_action, and metadata with has_action, timeline, and learn.
        """
        empty_metrics = jnp.full((len(self.metric_names),), jnp.nan, dtype=jnp.float32)

        # Single-argument call computes an immediate initial action before entering a tick loop.
        if reward is None and info is None:
            agent, action = self._record_decision(obs)
            agent = agent.replace(
                latest_action=action,
                staged_action=action,
                has_staged=jnp.bool_(True),
                has_action=jnp.bool_(True),
            )
            return agent, action, {"dt": jnp.int32(1), "has_action": jnp.bool_(True), "learn": empty_metrics}

        cur_tick = self.tick
        next_tick = cur_tick + jnp.int32(1)

        # Static non-observation ticks only advance active perceive -> act -> learn countdowns.
        if info is not None and info.get("obs_ready") is False:
            return self.replace(tick=next_tick)._advance_pipeline_tick(jnp.bool_(False), empty_metrics, next_tick)

        # Accumulate discounted rewards across environment steps occurring while a decision is active.
        obs_ready = jnp.bool_(True if info is None else info.get("obs_ready", True))
        truncated = jnp.bool_(False if info is None else info.get("truncated", False))
        step_reward = jnp.float32(0.0 if reward is None else reward)
        record_step = obs_ready & self.has_staged
        step_discount = jnp.float32(self.gamma) ** self.elapsed_steps.astype(jnp.float32)
        discounted_sum = self.accumulated_reward + step_discount * step_reward
        next_accumulated = jnp.where(
            self.elapsed_steps == 0,
            step_reward,
            jnp.where(self.pending_done, self.accumulated_reward, discounted_sum),
        )

        idle = (self.perceive_left == 0) & (self.act_left == 0) & (self.learn_left == 0)
        launched = idle & obs_ready
        agent = self.replace(
            tick=next_tick,
            obs_tick=jnp.where(launched, cur_tick, self.obs_tick),
            accumulated_reward=jnp.where(record_step, next_accumulated, self.accumulated_reward),
            pending_done=jnp.where(record_step, self.pending_done | jnp.bool_(done), self.pending_done),
            pending_truncated=jnp.where(
                record_step & (~self.pending_done),
                self.pending_truncated | truncated,
                self.pending_truncated,
            ),
            elapsed_steps=jnp.where(record_step & (~self.pending_done), self.elapsed_steps + 1, self.elapsed_steps),
        )

        def _launch_on_obs_ready(candidate: SemiMDPPPO) -> tuple[SemiMDPPPO, jax.Array]:
            commit_previous = launched & candidate.has_staged
            previous_index = candidate.cursor % jnp.int32(candidate.rollout_steps)
            next_cursor = jnp.where(commit_previous, candidate.cursor + jnp.int32(1), candidate.cursor)
            ready = candidate.replace(cursor=next_cursor)

            true_next_obs = obs if (info is None or "true_next_obs" not in info) else info["true_next_obs"]
            outcome = {
                "reward": ready.accumulated_reward,
                "done": ready.pending_done,
                "truncated": ready.pending_truncated,
                "duration": jnp.maximum(jnp.int32(1), ready.elapsed_steps),
                "next_obs": ready._format_obs(true_next_obs),
            }
            committed_buffer = ready.buffer | {
                name: jnp.where(commit_previous, ready.buffer[name].at[previous_index].set(val), ready.buffer[name])
                for name, val in outcome.items()
            }
            completed_batch = committed_buffer
            ready = ready.replace(buffer=committed_buffer)

            # Perceive and act immediately with the current pre-update weights before running any batch update.
            ready, pre_update_state = ready.perceive(obs)
            ready, (next_action, next_log_prob) = ready.act(pre_update_state)

            should_update = commit_previous & ((next_cursor % jnp.int32(ready.rollout_steps)) == jnp.int32(0))

            def _apply_update(target: SemiMDPPPO) -> tuple[SemiMDPPPO, jax.Array]:
                updated_target, metrics = target.update(completed_batch)
                selected_agent = jax.tree.map(lambda u, c: jnp.where(should_update, u, c), updated_target, target)
                selected_metrics = jnp.where(should_update, metrics, empty_metrics)
                return selected_agent, selected_metrics

            ready, learn_metrics = jax.lax.cond(
                _any_across_axes(should_update),
                _apply_update,
                lambda collecting: (collecting, empty_metrics),
                ready,
            )

            next_index = next_cursor % jnp.int32(ready.rollout_steps)
            decision = {"obs": pre_update_state["obs"], "action": next_action, "log_prob": next_log_prob}
            staged_buffer = ready.buffer | {
                name: ready.buffer[name].at[next_index].set(val) for name, val in decision.items()
            }
            launched_agent = ready.replace(
                buffer=staged_buffer,
                staged_action=next_action,
                has_staged=jnp.bool_(True),
                perceive_left=jnp.int32(ready.perceive_ticks),
                act_left=jnp.int32(ready.act_ticks),
                learn_left=jnp.where(should_update, jnp.int32(ready.learn_ticks), jnp.int32(0)),
                accumulated_reward=jnp.float32(0.0),
                pending_done=jnp.bool_(False),
                pending_truncated=jnp.bool_(False),
                elapsed_steps=jnp.int32(0),
            )
            final_agent = jax.tree.map(lambda l_val, c_val: jnp.where(launched, l_val, c_val), launched_agent, candidate)
            final_metrics = jnp.where(launched, learn_metrics, empty_metrics)
            return final_agent, final_metrics

        agent, learn_metrics = jax.lax.cond(
            _any_across_axes(launched),
            _launch_on_obs_ready,
            lambda busy: (busy, empty_metrics),
            agent,
        )
        return agent._advance_pipeline_tick(launched, learn_metrics, next_tick)
