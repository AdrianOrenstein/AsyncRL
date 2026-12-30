from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from algs.ppo.ppo import _cond_across_axes
from algs.ppo.ppo_semi_mdp import SemiMDPPPO
from flax import struct


@struct.dataclass
class AsyncPPO(SemiMDPPPO):
    """Asynchronous PPO with obs_ready alignment, discounted reward accumulation, and post-update recovery."""

    noop_action: int | None = struct.field(pytree_node=False, default=None)

    perceive_left: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    act_left: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    learn_left: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)

    latest_action: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    staged_action: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    has_staged: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    has_action: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    dispatched_current: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)

    accumulated_reward: jax.Array = struct.field(default_factory=lambda: jnp.float32(0.0), repr=False)
    pending_done: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    pending_truncated: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    elapsed_steps: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    pending_next_obs: jax.Array = struct.field(default_factory=lambda: jnp.zeros((1,), dtype=jnp.float32), repr=False)

    latest_raw_obs: jax.Array = struct.field(default_factory=lambda: jnp.zeros((1,), dtype=jnp.float32), repr=False)
    post_obs: jax.Array = struct.field(default_factory=lambda: jnp.zeros((1,), dtype=jnp.float32), repr=False)
    post_action: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    post_log_prob: jax.Array = struct.field(default_factory=lambda: jnp.float32(0.0), repr=False)
    post_update_ready: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    post_update_cancellable: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)
    pending_params: Any = struct.field(default=None, repr=False)
    has_pending_weights: jax.Array = struct.field(default_factory=lambda: jnp.bool_(False), repr=False)

    tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    obs_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    latest_obs_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    state_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)
    weights_tick: jax.Array = struct.field(default_factory=lambda: jnp.int32(0), repr=False)

    @classmethod
    def init(
        cls,
        action_dim: int,
        obs: jax.Array,
        rng_key: jax.Array,
        *,
        noop_action: int | None = None,
        **kwargs: Any,
    ) -> AsyncPPO:
        """Initialize AsyncPPO with raw and formatted observation buffers for post-update recovery."""
        raw_obs = jnp.asarray(obs, dtype=jnp.float32).reshape(-1)
        base = super().init(action_dim, obs, rng_key, **kwargs)
        formatted_proto = jnp.zeros_like(base.buffer["obs"][0])
        zero_action = jnp.zeros_like(base.buffer["action"][0])
        return base.replace(
            noop_action=noop_action,
            latest_action=zero_action,
            staged_action=zero_action,
            post_action=zero_action,
            latest_raw_obs=raw_obs,
            pending_next_obs=formatted_proto,
            post_obs=formatted_proto,
            pending_params=base.train_state.params,
        )

    @staticmethod
    def _scatter_row(
        buffer: dict[str, jax.Array], index: jax.Array, mask: jax.Array, values: dict[str, jax.Array]
    ) -> dict[str, jax.Array]:
        return buffer | {
            name: buffer[name].at[index].set(jnp.where(mask, val, buffer[name][index])) for name, val in values.items()
        }

    def _select_pending_params(self, mask: jax.Array) -> Any:
        return _cond_across_axes(
            mask,
            lambda _: jax.tree.map(lambda p, c: jnp.where(mask, p, c), self.pending_params, self.train_state.params),
            lambda _: self.train_state.params,
            None,
        )

    def _maybe_launch_post_update(self) -> tuple[AsyncPPO, jax.Array]:
        """Immediately start a cancellable perceive -> act on latest_raw_obs when Learn finishes between steps."""
        should_post = jnp.bool_(self.post_update_ready)
        if not isinstance(should_post, jax.core.Tracer) and not bool(should_post):
            return self, should_post

        def _infer_post(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            preview, p_state = self.replace(cursor=self.cursor + jnp.int32(1)).perceive(self.latest_raw_obs)
            preview, (p_act, p_logp) = preview.act(p_state)
            return preview.rng_key, p_state["obs"], p_act.astype(self.post_action.dtype), jnp.float32(p_logp)

        skip_vals = (self.rng_key, self.post_obs, self.post_action, self.post_log_prob)
        next_rng, p_obs, p_act, p_logp = _cond_across_axes(should_post, _infer_post, lambda _: skip_vals, None)
        return (
            self.replace(
                rng_key=jnp.where(should_post, next_rng, self.rng_key),
                post_obs=jnp.where(should_post, p_obs, self.post_obs),
                post_action=jnp.where(should_post, p_act, self.post_action),
                post_log_prob=jnp.where(should_post, p_logp, self.post_log_prob),
                perceive_left=jnp.where(should_post, jnp.int32(self.perceive_ticks), self.perceive_left),
                act_left=jnp.where(should_post, jnp.int32(self.act_ticks), self.act_left),
                learn_left=jnp.where(should_post, jnp.int32(0), self.learn_left),
                obs_tick=jnp.where(should_post, self.latest_obs_tick, self.obs_tick),
                post_update_ready=self.post_update_ready & (~should_post),
                post_update_cancellable=self.post_update_cancellable | should_post,
            ),
            should_post,
        )

    def _commit_post_update_action(self, should_commit: jax.Array) -> AsyncPPO:
        """Commit the finished post-update decision once it reaches act_ready without a new obs_ready cancelling it."""
        commit_b = jnp.bool_(should_commit)
        if not self.buffer or (not isinstance(commit_b, jax.core.Tracer) and not bool(commit_b)):
            return self

        write_outcome = commit_b & self.has_staged & (self.elapsed_steps > 0)
        prev_index = self.cursor % jnp.int32(self.rollout_steps)
        next_cursor = jnp.where(write_outcome, self.cursor + jnp.int32(1), self.cursor)
        outcome = {
            "reward": self.accumulated_reward,
            "done": self.pending_done,
            "truncated": self.pending_truncated,
            "duration": self.elapsed_steps.astype(jnp.float32),
            "next_obs": jnp.where(self.pending_done, self.pending_next_obs, self.post_obs),
        }
        closed_buf = self._scatter_row(self.buffer, prev_index, write_outcome, outcome)
        decision = {"obs": self.post_obs, "action": self.post_action, "log_prob": self.post_log_prob}
        staged_buf = self._scatter_row(closed_buf, next_cursor % jnp.int32(self.rollout_steps), commit_b, decision)
        return self.replace(
            buffer=staged_buf,
            cursor=next_cursor,
            staged_action=jnp.where(commit_b, self.post_action, self.staged_action),
            latest_action=jnp.where(commit_b, self.post_action, self.latest_action),
            has_staged=self.has_staged | commit_b,
            has_action=self.has_action | commit_b,
            dispatched_current=self.dispatched_current & (~commit_b),
            post_update_cancellable=self.post_update_cancellable & (~commit_b),
            accumulated_reward=jnp.where(write_outcome, jnp.float32(0.0), self.accumulated_reward),
            pending_done=self.pending_done & (~write_outcome),
            pending_truncated=self.pending_truncated & (~write_outcome),
            elapsed_steps=jnp.where(write_outcome, jnp.int32(0), self.elapsed_steps),
        )

    def _countdown_span(self, span: jax.Array) -> AsyncPPO:
        """Advance perceive -> act -> learn countdowns across span >= 0 non-obs_ready, non-act_ready ticks."""
        s = jnp.maximum(jnp.int32(0), jnp.int32(span))
        p0, a0, l0, t0 = self.perceive_left, self.act_left, self.learn_left, self.tick
        p_used = jnp.minimum(p0, s)
        a_used = jnp.minimum(a0, s - p_used)
        l_used = jnp.minimum(l0, s - p_used - a_used)
        p1, a1, l1 = p0 - p_used, a0 - a_used, l0 - l_used

        p_fin = (p0 > 0) & (p1 == 0)
        a_fin = ((a0 > 0) & (a1 == 0)) | (p_fin & (jnp.int32(self.act_ticks) == 0))
        l_fin = (l0 > 0) & (l1 == 0)
        learn_done = l_fin | (self.has_pending_weights & a_fin & (l1 == 0))
        next_params = self._select_pending_params(learn_done & self.has_pending_weights)
        normal_promoted = (~self.post_update_cancellable) & self.has_staged & a_fin
        return self.replace(
            train_state=self.train_state.replace(params=next_params),
            has_pending_weights=self.has_pending_weights & (~learn_done),
            tick=t0 + s,
            perceive_left=p1,
            act_left=a1,
            learn_left=l1,
            latest_action=jnp.where(normal_promoted, self.staged_action, self.latest_action),
            has_action=self.has_action | normal_promoted,
            dispatched_current=jnp.where(normal_promoted, jnp.bool_(False), self.dispatched_current),
            post_update_ready=self.post_update_ready | l_fin,
            state_tick=jnp.where(p_fin, t0 + p0, self.state_tick),
            weights_tick=jnp.where(learn_done, t0 + p0 + a0 + l0, self.weights_tick),
        )

    def advance_idle_ticks(self, num_ticks: int | jax.Array) -> AsyncPPO:
        """Advance num_ticks >= 0 non-obs_ready, non-act_ready ticks in O(1), launching post-update if Learn ends."""
        total = jnp.maximum(jnp.int32(0), jnp.int32(num_ticks))
        rem_work = self.perceive_left + self.act_left + self.learn_left
        will_launch = (total > 0) & (self.post_update_ready | ((self.learn_left > 0) & (rem_work < total)))
        first_span = jnp.where(will_launch, jnp.where(self.post_update_ready, jnp.int32(0), rem_work), total)
        mid = self._countdown_span(first_span)
        rem_after = jnp.maximum(jnp.int32(0), (total - first_span) - jnp.int32(1))
        mid_buffer = mid.buffer

        def _launch_and_finish(cur_mid: AsyncPPO) -> AsyncPPO:
            stepped, _, _ = cur_mid._step_idle_tick(jnp.bool_(False))
            finished = stepped._countdown_span(rem_after)
            return jax.tree.map(lambda post_v, mid_v: jnp.where(will_launch, post_v, mid_v), finished, cur_mid)

        out = _cond_across_axes(will_launch, _launch_and_finish, lambda cur_mid: cur_mid, mid.replace(buffer={}))
        return out.replace(buffer=mid_buffer)

    def _advance_pipeline_tick(
        self,
        launched: jax.Array,
        cancelled: jax.Array,
        act_ready: jax.Array,
        learn_metrics: jax.Array,
        next_tick: jax.Array,
    ) -> tuple[AsyncPPO, jax.Array, dict[str, Any]]:
        """Advance perceive -> act -> learn countdowns by one tick and select the outgoing action."""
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
        act_finished = (a_active & (next_a == 0)) | (perceive_finished & zero_a)
        learn_countdown_done = l_active & (next_l == 0)
        learn_finished = learn_countdown_done | (self.has_pending_weights & act_finished & (next_l == 0))
        next_params = self._select_pending_params(learn_finished & self.has_pending_weights)
        normal_promoted = (~self.post_update_cancellable) & self.has_staged & act_finished

        agent = self.replace(
            train_state=self.train_state.replace(params=next_params),
            has_pending_weights=self.has_pending_weights & (~learn_finished),
            perceive_left=next_p,
            act_left=next_a,
            learn_left=next_l,
            latest_action=jnp.where(normal_promoted, self.staged_action, self.latest_action),
            has_action=self.has_action | normal_promoted,
            dispatched_current=jnp.where(normal_promoted, jnp.bool_(False), self.dispatched_current),
            post_update_ready=self.post_update_ready | learn_countdown_done,
            state_tick=jnp.where(perceive_finished, next_tick, self.state_tick),
            weights_tick=jnp.where(learn_finished, next_tick, self.weights_tick),
        )
        post_commit = agent.post_update_cancellable & (next_p == 0) & (next_a == 0) & act_ready
        agent = agent._commit_post_update_action(post_commit)

        outgoing_action = agent.latest_action
        has_outgoing = agent.has_action
        if self.noop_action is not None:
            use_noop = act_ready & ((~agent.has_action) | agent.dispatched_current)
            outgoing_action = jnp.where(use_noop, jnp.int32(self.noop_action), agent.latest_action)
            has_outgoing = agent.has_action | (act_ready & agent.has_staged)
        can_mark = act_ready & agent.has_action & (~agent.post_update_cancellable)
        agent = agent.replace(dispatched_current=agent.dispatched_current | can_mark)

        def _entry(active: jax.Array, inputs: dict[str, jax.Array], finished: jax.Array) -> dict[str, Any]:
            return {"active": active, "inputs": inputs, "output": jnp.where(finished, next_tick, jnp.int32(-1))}

        obs_weights = {"obs": agent.obs_tick, "weights": agent.weights_tick}
        timeline = {
            "perceive": _entry(ran_perceive, obs_weights, perceive_finished),
            "act": _entry(ran_act, {"agent_state": agent.state_tick, "weights": agent.weights_tick}, act_finished),
            "learn": _entry(ran_learn, obs_weights, learn_finished),
        }
        return agent, outgoing_action, {
            "dt": jnp.int32(1),
            "has_action": has_outgoing,
            "cancelled_post_update": cancelled,
            "timeline": timeline,
            "learn": learn_metrics,
        }

    def _step_idle_tick(self, act_ready: jax.Array) -> tuple[AsyncPPO, jax.Array, dict[str, Any]]:
        """Advance one non-observation tick, launching post-update inference when ready."""
        empty_metrics = jnp.full((len(self.metric_names),), jnp.nan, dtype=jnp.float32)
        next_tick = self.tick + jnp.int32(1)
        agent, launched_post = self.replace(tick=next_tick)._maybe_launch_post_update()
        return agent._advance_pipeline_tick(
            launched_post, jnp.bool_(False), jnp.bool_(act_ready), empty_metrics, next_tick
        )

    def observe_period_start(
        self,
        obs: jax.Array,
        true_next_obs: jax.Array,
        reward: Any,
        done: Any,
        truncated: Any,
        *,
        obs_ready: Any = True,
    ) -> tuple[AsyncPPO, jax.Array, jax.Array, jax.Array]:
        """Accumulate period reward, freeze completed episode outcomes, and commit 1 buffer row when unblocked."""
        obs_ready_b = jnp.bool_(obs_ready)
        done_b = jnp.bool_(done)
        truncated_b = jnp.bool_(truncated)
        ep_reset = obs_ready_b & done_b
        cur_tick = self.tick
        next_tick = cur_tick + jnp.int32(1)
        raw_obs = jnp.asarray(obs, dtype=jnp.float32).reshape(-1)

        step_reward = jnp.float32(0.0 if reward is None else reward)
        record_step = obs_ready_b & self.has_staged
        step_discount = jnp.float32(self.gamma) ** self.elapsed_steps.astype(jnp.float32)
        discounted_sum = self.accumulated_reward + step_discount * step_reward
        next_accumulated = jnp.where(
            self.pending_done,
            self.accumulated_reward,
            jnp.where(self.elapsed_steps == 0, step_reward, discounted_sum),
        )
        freeze_terminal = record_step & (~self.pending_done) & done_b
        terminal_next_obs = self.replace(cursor=self.cursor + jnp.int32(1))._format_obs(true_next_obs)

        # Keep in-flight timers active across auto-resets so episodes ending mid-Learn cannot waive remaining update
        # ticks, while freezing pending_done prevents post-reset rewards from leaking into the ended episode's row.
        cancelled = obs_ready_b & self.post_update_cancellable
        pipeline_idle = (self.perceive_left == 0) & (self.act_left == 0) & (self.learn_left == 0)
        launched_obs = (pipeline_idle | self.post_update_cancellable) & obs_ready_b
        agent = self.replace(
            tick=next_tick,
            latest_raw_obs=jnp.where(obs_ready_b, raw_obs, self.latest_raw_obs),
            latest_obs_tick=jnp.where(obs_ready_b, cur_tick, self.latest_obs_tick),
            obs_tick=jnp.where(launched_obs, cur_tick, self.obs_tick),
            has_action=self.has_action & (~ep_reset),
            dispatched_current=self.dispatched_current & (~ep_reset),
            accumulated_reward=jnp.where(record_step, next_accumulated, self.accumulated_reward),
            pending_done=jnp.where(record_step, self.pending_done | done_b, self.pending_done),
            pending_truncated=jnp.where(
                record_step & (~self.pending_done),
                self.pending_truncated | truncated_b,
                self.pending_truncated,
            ),
            elapsed_steps=jnp.where(
                record_step & (~self.pending_done), self.elapsed_steps + jnp.int32(1), self.elapsed_steps
            ),
            pending_next_obs=jnp.where(freeze_terminal, terminal_next_obs, self.pending_next_obs),
        )

        commit_previous = launched_obs & agent.has_staged
        prev_idx = agent.cursor % jnp.int32(agent.rollout_steps)
        next_cursor = jnp.where(commit_previous, agent.cursor + jnp.int32(1), agent.cursor)
        should_update = commit_previous & ((next_cursor % jnp.int32(agent.rollout_steps)) == jnp.int32(0))
        agent = agent.replace(cursor=next_cursor)
        outcome = {
            "reward": agent.accumulated_reward,
            "done": agent.pending_done,
            "truncated": agent.pending_truncated,
            "duration": jnp.maximum(jnp.int32(1), agent.elapsed_steps).astype(jnp.float32),
            "next_obs": jnp.where(agent.pending_done, agent.pending_next_obs, agent._format_obs(true_next_obs)),
        }
        committed_buffer = self._scatter_row(agent.buffer, prev_idx, commit_previous, outcome)
        return agent.replace(buffer=committed_buffer), launched_obs, should_update, cancelled

    def stage_rollout_update(self, should_update: jax.Array) -> tuple[AsyncPPO, jax.Array]:
        """Run a PPO rollout update when should_update is True and stage new weights until Learn finishes."""
        empty_metrics = jnp.full((len(self.metric_names),), jnp.nan, dtype=jnp.float32)
        should_b = jnp.bool_(should_update)
        skip = (self.train_state, self.rng_key, self.pending_params, self.has_pending_weights, empty_metrics)

        def _run_update(_: None) -> tuple[Any, jax.Array, Any, jax.Array, jax.Array]:
            updated, metrics = self.update(self.buffer)
            staged_ts = jax.tree.map(
                lambda u_s, c_s: jnp.where(should_b, u_s, c_s),
                updated.train_state.replace(params=self.train_state.params),
                self.train_state,
            )
            staged_pending = jax.tree.map(
                lambda u_p, c_p: jnp.where(should_b, u_p, c_p), updated.train_state.params, self.pending_params
            )
            return (
                staged_ts,
                jnp.where(should_b, updated.rng_key, self.rng_key),
                staged_pending,
                self.has_pending_weights | should_b,
                jnp.where(should_b, metrics, empty_metrics),
            )

        next_ts, next_rng, next_pending, next_hp, learn_metrics = _cond_across_axes(
            should_b, _run_update, lambda _: skip, None
        )
        return (
            self.replace(
                train_state=next_ts,
                rng_key=next_rng,
                pending_params=next_pending,
                has_pending_weights=next_hp,
            ),
            learn_metrics,
        )

    def stage_period_decision(
        self, obs: jax.Array, launched_obs: jax.Array, should_update: jax.Array
    ) -> AsyncPPO:
        """Perceive obs, sample an action, write 1 buffer row, and start pipeline countdowns when launched_obs is True."""
        launched_b = jnp.bool_(launched_obs)
        if not isinstance(launched_b, jax.core.Tracer) and not bool(launched_b):
            return self

        def _infer(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            ready, dec_state = self.perceive(obs)
            ready, (next_act, next_lp) = ready.act(dec_state)
            return ready.rng_key, dec_state["obs"], next_act.astype(self.buffer["action"].dtype), jnp.float32(next_lp)

        skip = (self.rng_key, self.buffer["obs"][0], self.buffer["action"][0], self.buffer["log_prob"][0])
        next_rng, dec_obs, next_action, next_log_prob = _cond_across_axes(launched_b, _infer, lambda _: skip, None)
        next_idx = self.cursor % jnp.int32(self.rollout_steps)
        staged_buffer = self._scatter_row(
            self.buffer, next_idx, launched_b, {"obs": dec_obs, "action": next_action, "log_prob": next_log_prob}
        )
        next_learn_left = jnp.where(jnp.bool_(should_update), jnp.int32(self.learn_ticks), jnp.int32(0))
        return self.replace(
            rng_key=jnp.where(launched_b, next_rng, self.rng_key),
            buffer=staged_buffer,
            staged_action=jnp.where(launched_b, next_action, self.staged_action),
            has_staged=self.has_staged | launched_b,
            perceive_left=jnp.where(launched_b, jnp.int32(self.perceive_ticks), self.perceive_left),
            act_left=jnp.where(launched_b, jnp.int32(self.act_ticks), self.act_left),
            learn_left=jnp.where(launched_b, next_learn_left, self.learn_left),
            post_update_ready=self.post_update_ready & (~launched_b),
            post_update_cancellable=self.post_update_cancellable & (~launched_b),
            accumulated_reward=jnp.where(launched_b, jnp.float32(0.0), self.accumulated_reward),
            pending_done=self.pending_done & (~launched_b),
            pending_truncated=self.pending_truncated & (~launched_b),
            elapsed_steps=jnp.where(launched_b, jnp.int32(0), self.elapsed_steps),
        )

    def step(
        self,
        obs: jax.Array,
        reward: Any = None,
        done: Any = False,
        info: dict[str, Any] | None = None,
    ) -> tuple[AsyncPPO, jax.Array, dict[str, Any]]:
        """Advance AsyncPPO by one tick with obs_ready alignment and smart-cancellable post-update recovery."""
        empty_metrics = jnp.full((len(self.metric_names),), jnp.nan, dtype=jnp.float32)
        raw_obs = jnp.asarray(obs, dtype=jnp.float32).reshape(-1)

        if reward is None and info is None:
            agent, action = self._record_decision(obs)
            agent = agent.replace(
                latest_raw_obs=raw_obs,
                latest_action=action,
                staged_action=action,
                has_staged=jnp.bool_(True),
                has_action=jnp.bool_(True),
                dispatched_current=jnp.bool_(False),
            )
            return agent, action, {"dt": jnp.int32(1), "has_action": jnp.bool_(True), "learn": empty_metrics}

        act_ready = jnp.bool_(True if (info is None or "act_ready" not in info) else info["act_ready"])
        if info is not None and info.get("obs_ready") is False:
            return self._step_idle_tick(act_ready)

        obs_ready = jnp.bool_(True if info is None else info.get("obs_ready", True))
        done_b = jnp.bool_(done)
        truncated = jnp.bool_(False if info is None else info.get("truncated", False))
        true_next_obs = obs if (info is None or "true_next_obs" not in info) else info["true_next_obs"]

        agent, launched_obs, should_update, cancelled = self.observe_period_start(
            obs, true_next_obs, reward, done_b, truncated, obs_ready=obs_ready
        )
        agent, learn_metrics = agent.stage_rollout_update(should_update)
        agent = agent.stage_period_decision(obs, launched_obs, should_update)
        agent, launched_post = agent._maybe_launch_post_update()
        return agent._advance_pipeline_tick(
            launched_obs | launched_post, cancelled, act_ready, learn_metrics, agent.tick
        )
