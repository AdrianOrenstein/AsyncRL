from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from algs.ppo.ppo import _cond_across_axes
from algs.ppo.ppo_semi_mdp import SemiMDPPPO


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
            post_obs=formatted_proto,
            pending_params=base.train_state.params,
        )

    def _maybe_launch_post_update(self) -> tuple[AsyncPPO, jax.Array]:
        """Immediately start a cancellable perceive -> act on latest_raw_obs when Learn finishes between steps."""
        should_post = self.post_update_ready

        def _do_launch(candidate: AsyncPPO) -> AsyncPPO:
            advance_cursor = candidate.has_staged & (candidate.elapsed_steps > 0)
            preview_cursor = jnp.where(advance_cursor, candidate.cursor + jnp.int32(1), candidate.cursor)
            preview = candidate.replace(cursor=preview_cursor)
            preview, p_state = preview.perceive(candidate.latest_raw_obs)
            preview, (p_act, p_logp) = preview.act(p_state)
            launched = candidate.replace(
                rng_key=preview.rng_key,
                post_obs=p_state["obs"],
                post_action=p_act,
                post_log_prob=p_logp,
                perceive_left=jnp.int32(candidate.perceive_ticks),
                act_left=jnp.int32(candidate.act_ticks),
                learn_left=jnp.int32(0),
                obs_tick=candidate.latest_obs_tick,
                post_update_ready=jnp.bool_(False),
                post_update_cancellable=jnp.bool_(True),
            )
            return jax.tree.map(lambda l_val, c_val: jnp.where(should_post, l_val, c_val), launched, candidate)

        next_agent = _cond_across_axes(should_post, _do_launch, lambda cur: cur, self)
        return next_agent, should_post

    def _commit_post_update_action(self, should_commit: jax.Array) -> AsyncPPO:
        """Commit the finished post-update decision once it reaches act_ready without a new obs_ready cancelling it."""

        def _do_commit(candidate: AsyncPPO) -> AsyncPPO:
            close_previous = candidate.has_staged & (candidate.elapsed_steps > 0)
            prev_index = candidate.cursor % jnp.int32(candidate.rollout_steps)
            next_cursor = jnp.where(close_previous, candidate.cursor + jnp.int32(1), candidate.cursor)
            outcome = {
                "reward": candidate.accumulated_reward,
                "done": candidate.pending_done,
                "truncated": candidate.pending_truncated,
                "duration": candidate.elapsed_steps.astype(jnp.float32),
                "next_obs": candidate.post_obs,
            }
            closed_buf = candidate.buffer | {
                name: jnp.where(close_previous, candidate.buffer[name].at[prev_index].set(val), candidate.buffer[name])
                for name, val in outcome.items()
            }
            next_index = next_cursor % jnp.int32(candidate.rollout_steps)
            decision = {"obs": candidate.post_obs, "action": candidate.post_action, "log_prob": candidate.post_log_prob}
            staged_buf = closed_buf | {
                name: closed_buf[name].at[next_index].set(val) for name, val in decision.items()
            }
            committed = candidate.replace(
                buffer=staged_buf,
                cursor=next_cursor,
                staged_action=candidate.post_action,
                latest_action=candidate.post_action,
                has_staged=jnp.bool_(True),
                has_action=jnp.bool_(True),
                dispatched_current=jnp.bool_(False),
                post_update_cancellable=jnp.bool_(False),
                accumulated_reward=jnp.where(close_previous, jnp.float32(0.0), candidate.accumulated_reward),
                pending_done=jnp.where(close_previous, jnp.bool_(False), candidate.pending_done),
                pending_truncated=jnp.where(close_previous, jnp.bool_(False), candidate.pending_truncated),
                elapsed_steps=jnp.where(close_previous, jnp.int32(0), candidate.elapsed_steps),
            )
            return jax.tree.map(lambda m_val, c_val: jnp.where(should_commit, m_val, c_val), committed, candidate)

        return _cond_across_axes(should_commit, _do_commit, lambda cur: cur, self)

    def _countdown_span(self, span: jax.Array) -> AsyncPPO:
        """Advance perceive -> act -> learn countdowns across span >= 0 non-obs_ready, non-act_ready ticks."""
        s = jnp.maximum(jnp.int32(0), jnp.int32(span))
        p0, a0, l0 = self.perceive_left, self.act_left, self.learn_left
        t0 = self.tick

        p_used = jnp.minimum(p0, s)
        rem1 = s - p_used
        a_used = jnp.minimum(a0, rem1)
        rem2 = rem1 - a_used
        l_used = jnp.minimum(l0, rem2)

        p1 = p0 - p_used
        a1 = a0 - a_used
        l1 = l0 - l_used

        p_fin = (p0 > 0) & (p1 == 0)
        a_fin = (a0 > 0) & (a1 == 0)
        l_fin = (l0 > 0) & (l1 == 0)
        learn_done = l_fin | (self.has_pending_weights & a_fin & (l1 == 0))
        apply_pending = learn_done & self.has_pending_weights
        next_params = _cond_across_axes(
            apply_pending,
            lambda _: jax.tree.map(
                lambda p_val, c_val: jnp.where(apply_pending, p_val, c_val),
                self.pending_params,
                self.train_state.params,
            ),
            lambda _: self.train_state.params,
            None,
        )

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

        def _launch_and_finish(cur_mid: AsyncPPO) -> AsyncPPO:
            stepped, _, _ = cur_mid.step(
                cur_mid.latest_raw_obs,
                0.0,
                False,
                {"obs_ready": False, "act_ready": jnp.bool_(False)},
            )
            finished = stepped._countdown_span(rem_after)
            return jax.tree.map(lambda post_v, mid_v: jnp.where(will_launch, post_v, mid_v), finished, cur_mid)

        return _cond_across_axes(will_launch, _launch_and_finish, lambda cur_mid: cur_mid, mid)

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
        act_finished = (a_active & (next_a == 0)) | (launched & (next_p == 0) & zero_a)
        learn_countdown_done = l_active & (next_l == 0)
        learn_finished = learn_countdown_done | (self.has_pending_weights & act_finished & (next_l == 0))
        apply_pending = learn_finished & self.has_pending_weights
        next_params = _cond_across_axes(
            apply_pending,
            lambda _: jax.tree.map(
                lambda p_val, c_val: jnp.where(apply_pending, p_val, c_val),
                self.pending_params,
                self.train_state.params,
            ),
            lambda _: self.train_state.params,
            None,
        )

        normal_promoted = (~self.post_update_cancellable) & self.has_staged & act_finished
        next_latest_action = jnp.where(normal_promoted, self.staged_action, self.latest_action)
        next_has_action = self.has_action | normal_promoted
        next_dispatched = jnp.where(normal_promoted, jnp.bool_(False), self.dispatched_current)

        agent = self.replace(
            train_state=self.train_state.replace(params=next_params),
            has_pending_weights=self.has_pending_weights & (~learn_finished),
            perceive_left=next_p,
            act_left=next_a,
            learn_left=next_l,
            latest_action=next_latest_action,
            has_action=next_has_action,
            dispatched_current=next_dispatched,
            post_update_ready=self.post_update_ready | learn_countdown_done,
            state_tick=jnp.where(perceive_finished, next_tick, self.state_tick),
            weights_tick=jnp.where(learn_finished, next_tick, self.weights_tick),
        )

        post_commit = agent.post_update_cancellable & (next_p == 0) & (next_a == 0) & act_ready
        agent = agent._commit_post_update_action(post_commit)

        outgoing_action = agent.latest_action
        if self.noop_action is not None:
            use_noop = act_ready & agent.has_action & agent.dispatched_current
            outgoing_action = jnp.where(use_noop, jnp.int32(self.noop_action), agent.latest_action)

        can_mark_dispatched = act_ready & agent.has_action & (~agent.post_update_cancellable)
        agent = agent.replace(dispatched_current=agent.dispatched_current | can_mark_dispatched)

        timeline = {
            "perceive": {
                "active": ran_perceive,
                "inputs": {"obs": agent.obs_tick, "weights": agent.weights_tick},
                "output": jnp.where(perceive_finished, next_tick, jnp.int32(-1)),
            },
            "act": {
                "active": ran_act,
                "inputs": {"agent_state": agent.state_tick, "weights": agent.weights_tick},
                "output": jnp.where(act_finished, next_tick, jnp.int32(-1)),
            },
            "learn": {
                "active": ran_learn,
                "inputs": {"obs": agent.obs_tick, "weights": agent.weights_tick},
                "output": jnp.where(learn_finished, next_tick, jnp.int32(-1)),
            },
        }
        return agent, outgoing_action, {
            "dt": jnp.int32(1),
            "has_action": agent.has_action,
            "cancelled_post_update": cancelled,
            "timeline": timeline,
            "learn": learn_metrics,
        }

    def _flush_on_episode_reset(self, ep_reset: jax.Array, cur_tick: jax.Array) -> AsyncPPO:
        """Apply any pending update weights and clear leftover busy timers when an episode terminates or truncates."""
        flush_pending = ep_reset & self.has_pending_weights
        flushed_params = _cond_across_axes(
            flush_pending,
            lambda _: jax.tree.map(
                lambda p_val, c_val: jnp.where(flush_pending, p_val, c_val),
                self.pending_params,
                self.train_state.params,
            ),
            lambda _: self.train_state.params,
            None,
        )
        return self.replace(
            train_state=self.train_state.replace(params=flushed_params),
            has_pending_weights=self.has_pending_weights & (~ep_reset),
            weights_tick=jnp.where(flush_pending, cur_tick, self.weights_tick),
            perceive_left=jnp.where(ep_reset, jnp.int32(0), self.perceive_left),
            act_left=jnp.where(ep_reset, jnp.int32(0), self.act_left),
            learn_left=jnp.where(ep_reset, jnp.int32(0), self.learn_left),
            post_update_ready=self.post_update_ready & (~ep_reset),
            post_update_cancellable=self.post_update_cancellable & (~ep_reset),
            has_action=self.has_action & (~ep_reset),
            dispatched_current=self.dispatched_current & (~ep_reset),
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

        cur_tick = self.tick
        next_tick = cur_tick + jnp.int32(1)
        act_ready = jnp.bool_(True if (info is None or "act_ready" not in info) else info["act_ready"])

        # Static non-observation ticks launch post-update inference right after Learn finishes and advance timers.
        if info is not None and info.get("obs_ready") is False:
            agent, launched_post = self.replace(tick=next_tick)._maybe_launch_post_update()
            return agent._advance_pipeline_tick(launched_post, jnp.bool_(False), act_ready, empty_metrics, next_tick)

        obs_ready = jnp.bool_(True if info is None else info.get("obs_ready", True))
        ep_reset = obs_ready & jnp.bool_(done)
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

        cancelled = obs_ready & self.post_update_cancellable
        base_agent = self._flush_on_episode_reset(ep_reset, cur_tick)
        pipeline_idle = (base_agent.perceive_left == 0) & (base_agent.act_left == 0) & (base_agent.learn_left == 0)
        launched_obs = (pipeline_idle | base_agent.post_update_cancellable) & obs_ready
        agent = base_agent.replace(
            tick=next_tick,
            latest_raw_obs=jnp.where(obs_ready, raw_obs, base_agent.latest_raw_obs),
            latest_obs_tick=jnp.where(obs_ready, cur_tick, base_agent.latest_obs_tick),
            obs_tick=jnp.where(launched_obs, cur_tick, base_agent.obs_tick),
            accumulated_reward=jnp.where(record_step, next_accumulated, base_agent.accumulated_reward),
            pending_done=jnp.where(record_step, base_agent.pending_done | jnp.bool_(done), base_agent.pending_done),
            pending_truncated=jnp.where(
                record_step & (~base_agent.pending_done),
                base_agent.pending_truncated | truncated,
                base_agent.pending_truncated,
            ),
            elapsed_steps=jnp.where(
                record_step & (~base_agent.pending_done), base_agent.elapsed_steps + 1, base_agent.elapsed_steps
            ),
        )

        commit_previous = launched_obs & agent.has_staged
        next_cursor_top = jnp.where(commit_previous, agent.cursor + jnp.int32(1), agent.cursor)
        should_update = commit_previous & ((next_cursor_top % jnp.int32(agent.rollout_steps)) == jnp.int32(0))

        def _commit_outcome(candidate: AsyncPPO) -> AsyncPPO:
            previous_index = candidate.cursor % jnp.int32(candidate.rollout_steps)
            ready = candidate.replace(cursor=next_cursor_top)
            true_next_obs = obs if (info is None or "true_next_obs" not in info) else info["true_next_obs"]
            outcome = {
                "reward": ready.accumulated_reward,
                "done": ready.pending_done,
                "truncated": ready.pending_truncated,
                "duration": jnp.maximum(jnp.int32(1), ready.elapsed_steps).astype(jnp.float32),
                "next_obs": ready._format_obs(true_next_obs),
            }
            committed_buffer = ready.buffer | {
                name: jnp.where(commit_previous, ready.buffer[name].at[previous_index].set(val), ready.buffer[name])
                for name, val in outcome.items()
            }
            ready = ready.replace(buffer=committed_buffer)
            return jax.tree.map(lambda l_val, c_val: jnp.where(commit_previous, l_val, c_val), ready, candidate)

        agent = _cond_across_axes(commit_previous, _commit_outcome, lambda cur: cur, agent)

        def _apply_top_update(target: AsyncPPO) -> tuple[AsyncPPO, jax.Array]:
            updated_target, metrics = target.update(target.buffer)
            apply_now = should_update & ep_reset
            active_params = jax.tree.map(
                lambda u_p, c_p: jnp.where(apply_now, u_p, c_p),
                updated_target.train_state.params,
                target.train_state.params,
            )
            staged_target = target.replace(
                train_state=updated_target.train_state.replace(params=active_params),
                rng_key=updated_target.rng_key,
                pending_params=updated_target.train_state.params,
                has_pending_weights=~ep_reset,
                weights_tick=jnp.where(apply_now, cur_tick, target.weights_tick),
            )
            selected_agent = jax.tree.map(lambda u, c: jnp.where(should_update, u, c), staged_target, target)
            selected_metrics = jnp.where(should_update, metrics, empty_metrics)
            return selected_agent, selected_metrics

        agent, learn_metrics = _cond_across_axes(
            should_update,
            _apply_top_update,
            lambda collecting: (collecting, empty_metrics),
            agent,
        )

        def _infer_and_stage(candidate: AsyncPPO) -> AsyncPPO:
            ready, decision_state = candidate.perceive(obs)
            ready, (next_action, next_log_prob) = ready.act(decision_state)
            next_index = ready.cursor % jnp.int32(ready.rollout_steps)
            decision = {"obs": decision_state["obs"], "action": next_action, "log_prob": next_log_prob}
            staged_buffer = ready.buffer | {
                name: ready.buffer[name].at[next_index].set(val) for name, val in decision.items()
            }
            hold_learn = should_update & (~ep_reset)
            launched_agent = ready.replace(
                buffer=staged_buffer,
                staged_action=next_action,
                has_staged=jnp.bool_(True),
                perceive_left=jnp.int32(ready.perceive_ticks),
                act_left=jnp.int32(ready.act_ticks),
                learn_left=jnp.where(hold_learn, jnp.int32(ready.learn_ticks), jnp.int32(0)),
                post_update_ready=jnp.bool_(False),
                post_update_cancellable=jnp.bool_(False),
                accumulated_reward=jnp.float32(0.0),
                pending_done=jnp.bool_(False),
                pending_truncated=jnp.bool_(False),
                elapsed_steps=jnp.int32(0),
            )
            return jax.tree.map(
                lambda l_val, c_val: jnp.where(launched_obs, l_val, c_val), launched_agent, candidate
            )

        agent = _cond_across_axes(launched_obs, _infer_and_stage, lambda busy: busy, agent)
        agent, launched_post = agent._maybe_launch_post_update()
        return agent._advance_pipeline_tick(
            launched_obs | launched_post, cancelled, act_ready, learn_metrics, next_tick
        )
