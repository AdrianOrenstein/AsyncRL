"""Asynchronous TreeQN composed with SimAgent and sim.scenarios.

Maps TreeQN cleanly onto the Common Model:
perceive -> decision_time_plan (Search) -> act -> background_plan (Update).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import gymnax
import jax
import jax.numpy as jnp
import optax
import tyro
from algs.treeqn.sync_treeqn import (
    TREEQN_METRIC_NAMES,
    TreeQNConfig,
    TreeQNPolicy,
    TreeQNRolloutBuffer,
    build_sequences,
    discount_with_dones,
    get_paths,
    treeqn_update_step,
)
from async_rl.helpers.cost_helpers import estimate_annotation_ticks
from flax import struct
from flax.training.train_state import TrainState
from sim.scenarios import (
    MultiThreadedAgent,
    SingleThreadedAgent,
    SingleThreadedNonBlockingAgent,
    SingleThreadedNonBlockingDropAgent,
    SingleThreadedRescheduledAgent,
    SingleThreadedStaleObsAgent,
)
from sim.sim import EnvObservation, RunningStats, SimAgent, TimedMethod, timed_method


@struct.dataclass
class TreeQNBase(SimAgent):
    """TreeQN algorithm hooks on SimAgent: perceive -> decision_time_plan (Search) -> act -> background_plan."""

    metric_names: ClassVar[tuple[str, ...]] = TREEQN_METRIC_NAMES

    # Online network TrainState and periodically synced target parameters.
    train_state: TrainState = struct.field(kw_only=True)
    target_params: Any = struct.field(kw_only=True)

    # Fixed n-step trajectory buffer and raw observation of the previous decision.
    rollout_buffer: TreeQNRolloutBuffer = struct.field(kw_only=True)
    previous_raw_observation: jax.Array = struct.field(kw_only=True)

    # Decision counter driving linear epsilon-greedy decay and optional normalization stats.
    decision_count: jax.Array = struct.field(kw_only=True)
    obs_stats: RunningStats = struct.field(kw_only=True)
    reward_stats: RunningStats = struct.field(kw_only=True)
    reward_trace: jax.Array = struct.field(kw_only=True)

    # Static model settings, Semi-MDP switch, and discrete action count.
    treeqn_config: TreeQNConfig = struct.field(pytree_node=False, kw_only=True)
    num_actions: int = struct.field(pytree_node=False, kw_only=True)
    use_semi_mdp: bool = struct.field(pytree_node=False, kw_only=True, default=False)
    defer_update: bool = struct.field(pytree_node=False, kw_only=True, default=False)

    @classmethod
    def _encoded_observation_shape(cls, config: TreeQNConfig, obs_shape: tuple[int, ...]) -> tuple[int, ...]:
        del config
        return (math.prod(obs_shape),)

    def _normalize_raw_obs(self, environment_observation: jax.Array, stats: RunningStats) -> jax.Array:
        raw = jnp.asarray(environment_observation, dtype=jnp.float32).reshape((-1,))
        return stats.normalize(raw) if self.treeqn_config.normalize_obs else raw

    def _encode_observation(self, environment_observation: jax.Array, stats: RunningStats | None = None) -> jax.Array:
        return self._normalize_raw_obs(environment_observation, self.obs_stats if stats is None else stats)

    def _encode_next_observation(
        self, environment_observation: jax.Array, stats: RunningStats | None = None
    ) -> jax.Array:
        return self._encode_observation(environment_observation, stats=stats)

    @classmethod
    def create(
        cls,
        config: TreeQNConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[TreeQNBase, jax.Array]:
        """Initialize TreeQN parameters, rollout buffer, and perceive/search/act/update timers."""
        raw_obs_dim = math.prod(obs_shape)
        obs_dim = math.prod(cls._encoded_observation_shape(config, obs_shape))
        network = TreeQNPolicy(num_actions=action_dim, config=config)
        rng, init_key = jax.random.split(rng)
        dummy_obs = jnp.zeros((1, obs_dim), dtype=jnp.float32)
        params = network.init(init_key, dummy_obs)

        lr_schedule: Any = (
            optax.linear_schedule(config.lr, config.lr * 0.05, config.lr_decay_updates)
            if config.lr_decay_updates > 0
            else config.lr
        )
        base_opt = (
            optax.adam(learning_rate=lr_schedule)
            if config.optimizer == "adam"
            else optax.rmsprop(learning_rate=lr_schedule, decay=config.rmsprop_decay, eps=config.rmsprop_eps)
        )
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            base_opt,
        )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)
        rollout_buffer = TreeQNRolloutBuffer.create(config.nsteps, obs_dim)

        zero_obs = jnp.zeros((obs_dim,), dtype=jnp.float32)
        zero_latent = jnp.zeros((config.embedding_dim,), dtype=jnp.float32)
        zero_q = jnp.zeros((action_dim,), dtype=jnp.float32)
        zero_action = jnp.int32(0)

        raw_workload = kwargs.pop("workload_ticks", None) or {}
        timers = {
            "perceive": TimedMethod.create(zero_latent, raw_workload.get("perceive", 0)),
            "decision_time_plan": TimedMethod.create(zero_q, raw_workload.get("decision_time_plan", 0)),
            "act": TimedMethod.create(zero_action, raw_workload.get("act", 0)),
            "background_plan": TimedMethod.create(
                (train_state, params), raw_workload.get("background_plan", 0)
            ),
        }

        agent = cls(
            train_state=train_state,
            target_params=params,
            rollout_buffer=rollout_buffer,
            previous_raw_observation=zero_obs,
            decision_count=jnp.int32(0),
            obs_stats=RunningStats.create((raw_obs_dim,)),
            reward_stats=RunningStats.create(()),
            reward_trace=jnp.float32(0.0),
            treeqn_config=config,
            num_actions=action_dim,
            timers=timers,
            previous_agent_state=zero_latent,
            previous_decision=zero_action,
            has_previous=jnp.bool_(False),
            pending_reward=jnp.float32(0.0),
            pending_terminated=jnp.bool_(False),
            pending_truncated=jnp.bool_(False),
            pending_duration=jnp.int32(0),
            **kwargs,
        )
        return agent, rng

    def _empty_learn_metrics(self) -> jax.Array:
        return jnp.full((len(TREEQN_METRIC_NAMES),), jnp.nan)

    def _empty_plan_metrics(self) -> jax.Array:
        return jnp.full((len(TREEQN_METRIC_NAMES),), jnp.nan)

    def _current_epsilon(self) -> jax.Array:
        cfg = self.treeqn_config
        frac = jnp.minimum(1.0, self.decision_count.astype(jnp.float32) / jnp.float32(max(1, cfg.eps_decay_steps)))
        return jnp.float32(cfg.eps_start) + frac * jnp.float32(cfg.eps_end - cfg.eps_start)

    @timed_method
    def perceive(self, observation: EnvObservation) -> tuple[TreeQNBase, jax.Array]:
        """Encode observation into the root latent embedding using TreeQNPolicy.embed_obs."""
        encoded = self._encode_observation(observation.observation)
        latent = self.train_state.apply_fn(
            self.train_state.params, encoded.reshape((1, -1)), method=TreeQNPolicy.embed_obs
        )[0]
        return self.replace(previous_raw_observation=encoded), latent

    @timed_method
    def decision_time_plan(self, agent_state: jax.Array, rng: jax.Array) -> tuple[TreeQNBase, jax.Array, jax.Array]:
        """Expand the latent tree to tree_depth and back up root Q-values."""
        q_values, _ = self.train_state.apply_fn(
            self.train_state.params, agent_state[None, :], method=TreeQNPolicy.planning
        )
        return self, q_values[0], rng

    @timed_method
    def act(self, q_values: jax.Array, rng: jax.Array) -> tuple[TreeQNBase, jax.Array, jax.Array]:
        """Select an action from tree-backed Q-values via epsilon-greedy or softmax."""
        rng, sample_key, explore_key = jax.random.split(rng, 3)
        if self.treeqn_config.use_actor_critic:
            action = jax.random.categorical(sample_key, q_values).astype(jnp.int32)
        else:
            greedy = jnp.argmax(q_values).astype(jnp.int32)
            random_action = jax.random.randint(sample_key, (), 0, self.num_actions, dtype=jnp.int32)
            explore = jax.random.uniform(explore_key, ()) < self._current_epsilon()
            action = jnp.where(explore, random_action, greedy)
        return self.replace(decision_count=self.decision_count + jnp.int32(1)), action, rng

    def _install_background_plan(self) -> TreeQNBase:
        # Install updated online and target parameters once background_plan finishes.
        updated_train_state, updated_target_params = self.background_plan.value
        return self.replace(train_state=updated_train_state, target_params=updated_target_params)

    def _commit_transition(
        self,
        observation: EnvObservation,
        rng: jax.Array,
    ) -> tuple[TreeQNBase, jax.Array, jax.Array, jax.Array]:
        """Append one transition to the n-step buffer and trigger treeqn_update_step when full."""
        nan_metrics = self._empty_plan_metrics()
        raw_next = jnp.asarray(observation.observation, dtype=jnp.float32).reshape((-1,))
        next_obs_stats = self.obs_stats.update(raw_next) if self.treeqn_config.normalize_obs else self.obs_stats
        next_obs = self._encode_next_observation(observation.observation, stats=next_obs_stats)
        done = self.pending_terminated | self.pending_truncated
        next_rew_stats = self.reward_stats
        next_rew_trace = self.reward_trace
        scaled_reward = jnp.float32(self.pending_reward)
        if self.treeqn_config.scale_reward:
            next_rew_trace = (
                next_rew_trace * jnp.float32(self.treeqn_config.gamma) * (~done).astype(jnp.float32) + scaled_reward
            )
            next_rew_stats = next_rew_stats.update(next_rew_trace)
            scaled_reward = next_rew_stats.scale(scaled_reward)
        step_duration = jnp.maximum(self.pending_duration, jnp.int32(1)) if self.use_semi_mdp else jnp.int32(1)
        next_buffer, is_full = self.rollout_buffer.append(
            self.previous_raw_observation,
            next_obs,
            self.previous_action,
            scaled_reward,
            self.pending_terminated,
            done,
            duration=step_duration,
        )
        base_self = self.replace(obs_stats=next_obs_stats, reward_stats=next_rew_stats, reward_trace=next_rew_trace)
        if self.defer_update:
            current_weights = (base_self.train_state, base_self.target_params)

            def _start_timer_only(target: TreeQNBase) -> TreeQNBase:
                started = target.replace(rollout_buffer=next_buffer).background_plan.start(current_weights)
                return started.replace(has_previous=jnp.bool_(False))

            def _append_only(target: TreeQNBase) -> TreeQNBase:
                return target.replace(rollout_buffer=next_buffer)

            agent = jax.lax.cond(is_full, _start_timer_only, _append_only, base_self)
            return agent, nan_metrics, nan_metrics, rng

        def _on_rollout_full(target: TreeQNBase) -> tuple[TreeQNBase, jax.Array]:
            updated_ts, updated_target, metrics = treeqn_update_step(
                target.train_state,
                target.target_params,
                next_buffer,
                target.treeqn_config,
                target.num_actions,
                use_semi_mdp=target.use_semi_mdp,
            )
            started = target.replace(rollout_buffer=next_buffer).background_plan.start((updated_ts, updated_target))
            delay_weights = started.background_plan.ticks_left > 0
            live = jax.lax.cond(
                delay_weights,
                lambda item: item,
                lambda item: item.replace(train_state=updated_ts, target_params=updated_target),
                started,
            )
            return live.replace(has_previous=jnp.bool_(False)), metrics

        def _on_append_only(target: TreeQNBase) -> tuple[TreeQNBase, jax.Array]:
            return target.replace(rollout_buffer=next_buffer), nan_metrics

        agent, plan_metrics = jax.lax.cond(is_full, _on_rollout_full, _on_append_only, base_self)
        return agent, nan_metrics, plan_metrics, rng

    def run_deferred_update(self, rng: jax.Array) -> tuple[TreeQNBase, jax.Array, jax.Array]:
        """Run treeqn_update_step on the completed rollout buffer and populate background_plan.pending."""
        updated_ts, updated_target, metrics = treeqn_update_step(
            self.train_state,
            self.target_params,
            self.rollout_buffer,
            self.treeqn_config,
            self.num_actions,
            use_semi_mdp=self.use_semi_mdp,
        )
        updated_weights = (updated_ts, updated_target)
        updated_timer = self.timers["background_plan"].replace(pending=updated_weights)
        agent = self.replace(timers={**self.timers, "background_plan": updated_timer})
        delay_weights = (updated_timer.ticks_left > 0) | getattr(self, "update_pending", jnp.bool_(False))
        agent = jax.lax.cond(
            delay_weights,
            lambda item: item,
            lambda item: item.replace(train_state=updated_ts, target_params=updated_target),
            agent,
        )
        return agent, metrics, rng

    def estimate_ticks(
        self,
        sample_observation: EnvObservation,
        rng: jax.Array,
        metric: Literal["kernels", "bytes", "flops"] = "kernels",
    ) -> TreeQNBase:
        """Price perceive, decision_time_plan, act, and background_plan via XLA."""
        _, sample_latent = self.perceive(sample_observation)
        _, sample_q, _ = self.decision_time_plan(sample_latent, rng)
        config = self.treeqn_config
        num_actions = self.num_actions

        use_semi_mdp = self.use_semi_mdp

        def _embed(params: Any, obs: jax.Array) -> jax.Array:
            return self.train_state.apply_fn(params, obs, method=TreeQNPolicy.embed_obs)

        def _plan(params: Any, latent: jax.Array) -> Any:
            return self.train_state.apply_fn(params, latent, method=TreeQNPolicy.planning)

        def _update(ts: TrainState, tp: Any, buf: TreeQNRolloutBuffer) -> Any:
            return treeqn_update_step(ts, tp, buf, config, num_actions, use_semi_mdp=use_semi_mdp)

        sample_encoded = self._encode_observation(sample_observation.observation).reshape((1, -1))
        named_calls = {
            "perceive": (_embed, (self.train_state.params, sample_encoded)),
            "decision_time_plan": (_plan, (self.train_state.params, sample_latent[None, :])),
            "act": (type(self).act, (self, sample_q, rng)),
            "background_plan": (_update, (self.train_state, self.target_params, self.rollout_buffer)),
        }
        relative_ticks, _ = estimate_annotation_ticks(named_calls, metric=metric)
        updated_timers = {
            name: timer.replace(default_ticks=jnp.int32(relative_ticks[name]))
            for name, timer in self.timers.items()
        }
        return self.replace(timers=updated_timers, stage_ticks={})


@struct.dataclass
class AsyncTreeQN(SingleThreadedAgent, TreeQNBase):
    """Single-threaded blocking TreeQN."""


@struct.dataclass
class SingleThreadedStaleObsTreeQN(SingleThreadedStaleObsAgent, TreeQNBase):
    """Single-threaded blocking TreeQN using the most recent observation when idle after updates."""


@struct.dataclass
class SingleThreadedNonBlockingDropTreeQN(SingleThreadedNonBlockingDropAgent, TreeQNBase):
    """Single-threaded non-blocking TreeQN that cancels partial updates on new observations."""


@struct.dataclass
class SingleThreadedNonBlockingTreeQN(SingleThreadedNonBlockingAgent, TreeQNBase):
    """Single-threaded non-blocking TreeQN that pauses and resumes updates around inference."""


@struct.dataclass
class SingleThreadedRescheduledTreeQN(SingleThreadedRescheduledAgent, TreeQNBase):
    """Single-threaded non-blocking TreeQN that cancels and reschedules updates."""

    @classmethod
    def create(
        cls,
        config: TreeQNConfig,
        action_dim: int,
        obs_shape: tuple[int, ...],
        rng: jax.Array,
        **kwargs: Any,
    ) -> tuple[SingleThreadedRescheduledTreeQN, jax.Array]:
        """Initialize SingleThreadedRescheduledTreeQN with initial parameters in deferred_update."""
        base_agent, rng = super().create(config, action_dim, obs_shape, rng, **kwargs)
        return base_agent.replace(
            discard_count=jnp.int32(0),
            reschedule_pending=jnp.bool_(False),
            deferred_update=(base_agent.train_state, base_agent.target_params),
        ), rng


@struct.dataclass
class MultiThreadedTreeQN(MultiThreadedAgent, TreeQNBase):
    """Multi-threaded TreeQN overlapping inference (perceive -> search -> act) with background updates."""


@dataclass(frozen=True)
class TrainArgs:
    """Command-line settings for training TreeQN on CartPole-v1 on GPU."""

    num_updates: int = 3_000
    nenv: int = 16
    seed: int = 0
    num_seeds: int = 8
    tree_depth: int = 2
    embedding_dim: int = 64
    nsteps: int = 16
    lr: float = 3e-3
    use_actor_critic: bool = True


def train_treeqn_cartpole(args: TrainArgs) -> dict[str, float]:
    """Train TreeQNPolicy across args.nenv parallel CartPole-v1 envs and args.num_seeds on GPU."""
    raw_env, env_params = gymnax.make("CartPole-v1")
    num_actions = raw_env.action_space(env_params).n
    obs_dim = math.prod(raw_env.observation_space(env_params).shape)
    config = TreeQNConfig(
        tree_depth=args.tree_depth,
        embedding_dim=args.embedding_dim,
        nsteps=args.nsteps,
        lr=args.lr,
        use_actor_critic=args.use_actor_critic,
        eps_decay_steps=max(1, (args.num_updates * args.nenv * args.nsteps) // 4),
        eps_end=0.01,
    )
    network = TreeQNPolicy(num_actions=num_actions, config=config)

    def _run_seed(seed_idx: jax.Array) -> tuple[jax.Array, jax.Array]:
        key = jax.random.key(args.seed + seed_idx)
        key, init_key, reset_key = jax.random.split(key, 3)
        params = network.init(init_key, jnp.zeros((1, obs_dim), dtype=jnp.float32))
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(learning_rate=config.lr),
        )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)
        obs, env_state = jax.vmap(raw_env.reset, in_axes=(0, None))(jax.random.split(reset_key, args.nenv), env_params)

        def _update_iter(carry, update_idx):
            cur_ts, target_p, cur_obs, cur_env_st, ep_ret, cur_key = carry
            eps_frac = jnp.minimum(
                1.0, (update_idx * args.nenv * config.nsteps) / float(max(1, config.eps_decay_steps))
            )
            eps = config.eps_start + eps_frac * (config.eps_end - config.eps_start)

            def _env_step(step_carry, _):
                o, es, er, k = step_carry
                k, act_k, exp_k, env_k = jax.random.split(k, 4)
                q_vals, _, _ = cur_ts.apply_fn(cur_ts.params, o)
                if config.use_actor_critic:
                    actions = jax.random.categorical(act_k, q_vals).astype(jnp.int32)
                else:
                    greedy = jnp.argmax(q_vals, axis=-1).astype(jnp.int32)
                    rand_a = jax.random.randint(act_k, (args.nenv,), 0, num_actions, dtype=jnp.int32)
                    actions = jnp.where(jax.random.uniform(exp_k, (args.nenv,)) < eps, rand_a, greedy)
                next_o, next_es, rew, done, _ = jax.vmap(raw_env.step, in_axes=(0, 0, 0, None))(
                    jax.random.split(env_k, args.nenv), es, actions, env_params
                )
                er = er + rew
                finished = jnp.where(done, er, jnp.nan)
                er = jnp.where(done, jnp.float32(0.0), er)
                return (next_o, next_es, er, k), (o, actions, rew, done, finished)

            (cur_obs, cur_env_st, ep_ret, cur_key), (mb_obs, mb_act, mb_rew, mb_done, mb_fin) = jax.lax.scan(
                _env_step, (cur_obs, cur_env_st, ep_ret, cur_key), None, length=config.nsteps
            )
            bootstrap_p = cur_ts.params if config.use_actor_critic else target_p
            _, last_v, _ = cur_ts.apply_fn(bootstrap_p, cur_obs)
            mb_returns = jax.vmap(
                lambda r, d, v: discount_with_dones(r, d, v, config.gamma), in_axes=(1, 1, 0), out_axes=1
            )(mb_rew, mb_done, last_v)

            flat_obs = mb_obs.swapaxes(0, 1).reshape((-1, obs_dim))
            flat_act = mb_act.swapaxes(0, 1).reshape((-1,))
            flat_ret = mb_returns.swapaxes(0, 1).reshape((-1,))
            act_seqs, seq_mask = jax.vmap(
                lambda a, d: build_sequences(a, d, config.tree_depth, 0), in_axes=(1, 1)
            )(mb_act, mb_done)
            rew_seqs, _ = jax.vmap(
                lambda r, d: build_sequences(r, d, config.tree_depth, 0), in_axes=(1, 1)
            )(mb_rew, mb_done)
            flat_act_seqs = act_seqs.reshape((-1, config.tree_depth))
            flat_rew_seqs = rew_seqs.reshape((-1, config.tree_depth))
            flat_mask = seq_mask.reshape((-1, config.tree_depth)).astype(jnp.float32)

            def _loss(p: Any) -> jax.Array:
                q_vals, v_vals, tree = cur_ts.apply_fn(p, flat_obs)
                idx = jnp.arange(flat_obs.shape[0])
                if config.use_actor_critic:
                    adv = jax.lax.stop_gradient(flat_ret - v_vals)
                    log_p = jax.nn.log_softmax(q_vals, axis=-1)
                    probs = jax.nn.softmax(q_vals, axis=-1)
                    loss = (
                        -jnp.mean(log_p[idx, flat_act] * adv)
                        + config.vf_coef * jnp.mean(jnp.square(v_vals - flat_ret))
                        + config.ent_coef * jnp.mean(jnp.sum(probs * log_p, axis=-1))
                    )
                else:
                    loss = jnp.mean(jnp.square(q_vals[idx, flat_act] - flat_ret))
                if config.predict_rewards and config.rew_loss_coef > 0.0:
                    r_pred = jnp.concatenate(get_paths(tree["rewards"], flat_act_seqs, num_actions), axis=1)
                    loss = loss + config.rew_loss_coef * jnp.sum(
                        jnp.square(r_pred - flat_rew_seqs) * flat_mask
                    ) / jnp.maximum(jnp.sum(flat_mask), 1.0)
                return loss

            grads = jax.grad(_loss)(cur_ts.params)
            cur_ts = cur_ts.apply_gradients(grads=grads)
            sync = (cur_ts.step % jnp.int32(config.target_update_interval)) == 0
            target_p = jax.lax.cond(sync, lambda _: cur_ts.params, lambda _: target_p, None)
            return (cur_ts, target_p, cur_obs, cur_env_st, ep_ret, cur_key), jnp.nanmean(mb_fin)

        _, iter_returns = jax.lax.scan(
            _update_iter,
            (train_state, params, obs, env_state, jnp.zeros((args.nenv,), dtype=jnp.float32), key),
            jnp.arange(args.num_updates),
        )
        quarter = args.num_updates // 4
        return jnp.nanmean(iter_returns[:quarter]), jnp.nanmean(iter_returns[-quarter:])

    early_means, final_means = jax.jit(jax.vmap(_run_seed))(jnp.arange(args.num_seeds, dtype=jnp.int32))
    result = {
        "early_return": float(jnp.nanmean(early_means)),
        "final_return": float(jnp.nanmean(final_means)),
        "max_seed_final_return": float(jnp.nanmax(final_means)),
    }
    print(f"TreeQN CartPole-v1 ({args.num_seeds} seeds, {args.num_updates} updates x {args.nenv} envs): {result}")
    return result


def main(args: TrainArgs | None = None) -> None:
    """Train TreeQN on CartPole-v1 on GPU."""
    parsed = tyro.cli(TrainArgs) if args is None else args
    train_treeqn_cartpole(parsed)


if __name__ == "__main__":
    if os.environ.get("PROFILE"):
        from src.profiling.profiler_tool import profile_run

        profile_run(main, [sys.modules[__name__]])
    else:
        main()


__all__ = [
    "AsyncTreeQN",
    "MultiThreadedTreeQN",
    "SingleThreadedNonBlockingDropTreeQN",
    "SingleThreadedNonBlockingTreeQN",
    "SingleThreadedRescheduledTreeQN",
    "SingleThreadedStaleObsTreeQN",
    "TrainArgs",
    "TreeQNBase",
    "main",
    "train_treeqn_cartpole",
]
