"""Shared training runner for Update-DQN, Update-DDQL, and Shared-DDQL."""

from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp

from .environments import discount_rewards, make_environment
from .replay_buffer import ReplayBuffer, Transition


class DQNRunConfig(NamedTuple):
    env_name: Literal["CartPole-v1", "Crosswalk-v0"] = "CartPole-v1"
    total_ticks: int = 200_000
    update_ticks: int = 4
    gamma: float = 0.99
    replay_capacity: int = 50_000
    warmup_decisions: int = 1_000
    update_every: int = 4  # Fixed cadence for blocking variant (decisions).
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_ticks: int = 50_000
    max_episodes: int = 50_000


class DQNRunResult(NamedTuple):
    agent_state: Any
    episode_returns: jax.Array
    episode_end_ticks: jax.Array
    num_episodes: jax.Array
    num_decisions: jax.Array
    num_updates: jax.Array
    total_ticks: jax.Array


def _encode_obs(raw_obs: jax.Array, prev_action: jax.Array, has_prev: jax.Array,
                num_env_actions: int, append_prev: bool) -> jax.Array:
    obs = raw_obs.astype(jnp.float32)
    if not append_prev:
        return obs
    one_hot = jnp.where(has_prev, jax.nn.one_hot(prev_action, num_env_actions), jnp.zeros(num_env_actions))
    return jnp.concatenate([obs, one_hot], axis=-1)


def _step_env(env, env_action: jax.Array, do_update: jax.Array,
              variant: str, update_ticks: int, gamma: float):
    """Advance AsyncEnvironment directly for one decision."""
    def step_action(e):
        obs, e, r, done, info = e.step(env_action, dt=1)
        return obs, e, r, r, jnp.int32(1), done, info["terminated"]

    def step_update(e):
        if variant == "a_plus_1":
            obs, e, _, done, info = e.step(None, dt=update_ticks)
            return obs, e, discount_rewards(info["rewards"], gamma), info["reward_sum"], info["num_rewards"], done, info["terminated"]
        if variant == "2a":
            _, e, _, _, _ = e.step(env_action, dt=0)
            obs, e, _, done, info = e.step(None, dt=update_ticks)
            return obs, e, discount_rewards(info["rewards"], gamma), info["reward_sum"], info["num_rewards"], done, info["terminated"]
        obs1, e1, r1, done1, info1 = e.step(env_action, dt=1)
        if update_ticks == 0:
            return obs1, e1, r1, r1, jnp.int32(1), done1, info1["terminated"]
        obs, e, _, done, info = jax.lax.cond(
            done1,
            lambda x: x.step(None, dt=0, max_dt=update_ticks),
            lambda x: x.step(None, dt=update_ticks, max_dt=update_ticks),
            e1,
        )
        disc_r = r1 + gamma * discount_rewards(info["rewards"], gamma)
        return obs, e, disc_r, r1 + info["reward_sum"], 1 + info["num_rewards"], done, info["terminated"]

    return jax.lax.cond(do_update, step_update, step_action, env)


def run_dqn(agent: Any, config: DQNRunConfig, *, key: jax.Array) -> DQNRunResult:
    """Train UpdateDQN, UpdateDDQL, or SharedDDQL on CartPole or Crosswalk."""
    if config.update_ticks < (0 if agent.variant == "blocking" else 1):
        raise ValueError("update_ticks must be >= 0 for blocking and >= 1 for learned variants")

    init_key, reset_key, loop_key = jax.random.split(key, 3)
    env = make_environment(config.env_name, variant=agent.variant)
    raw_obs, env = env.reset(reset_key)

    # Append previous action on CartPole so repeat_last is Markovian for A+1.
    append_prev = config.env_name == "CartPole-v1"
    obs_dim = raw_obs.shape[0] + (agent.num_env_actions if append_prev else 0)
    agent_state = agent.init(obs_dim, key=init_key)
    replay = ReplayBuffer.empty(config.replay_capacity, obs_dim)
    min_replay = max(config.warmup_decisions, agent.batch_size)
    update_every = getattr(agent, "update_every", config.update_every)
    needs_prev = agent.variant == "a_plus_1" and env.default_action == "repeat_last"

    init_carry = (
        env, raw_obs, agent_state, replay, loop_key,
        jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.bool_(False),
        jnp.float32(0.0), jnp.int32(0),
        jnp.zeros(config.max_episodes, dtype=jnp.float32),
        jnp.zeros(config.max_episodes, dtype=jnp.int32),
    )

    def body(carry):
        (env, raw_obs, agent_state, replay, key,
         tick, decision, prev_action, has_prev,
         ep_return, num_episodes, ep_returns, ep_end_ticks) = carry

        key, act_key, upd_key, rst_key = jax.random.split(key, 4)
        frac = jnp.minimum(tick / max(1, config.eps_decay_ticks), 1.0)
        eps = config.eps_start + frac * (config.eps_end - config.eps_start)
        ready = replay.size >= min_replay
        can_update = ready & (has_prev if needs_prev else jnp.bool_(True))

        obs = _encode_obs(raw_obs, prev_action, has_prev, agent.num_env_actions, append_prev)
        choice, _ = agent.act(agent_state, obs, epsilon=eps, can_update=can_update, key=act_key)
        env_action = choice % agent.num_env_actions
        if agent.variant == "blocking":
            do_update = ready & (((decision + 1) % update_every) == 0)
        else:
            do_update = ready & (choice >= agent.num_env_actions)

        next_raw_obs, env, disc_r, raw_r, elapsed, done, terminated = _step_env(
            env, env_action, do_update, agent.variant, config.update_ticks, config.gamma
        )
        # Update using replay as it stood when the decision began.
        agent_state, _ = jax.lax.cond(
            do_update,
            lambda s: agent.update(s, replay, key=upd_key),
            lambda s: (s, jnp.float32(0.0)),
            agent_state,
        )

        next_prev = jnp.where(do_update, prev_action, env_action) if agent.variant == "a_plus_1" else env_action
        next_has_prev = (has_prev | ~do_update) if agent.variant == "a_plus_1" else jnp.bool_(True)
        next_obs = _encode_obs(next_raw_obs, next_prev, next_has_prev, agent.num_env_actions, append_prev)
        discount = jnp.where(terminated, jnp.float32(0.0), config.gamma ** elapsed)
        replay = replay.add(Transition(obs, choice, disc_r, next_obs, discount))

        next_tick = tick + elapsed
        ep_return = ep_return + raw_r
        ep_returns = jax.lax.cond(done, lambda a: a.at[num_episodes].set(ep_return, mode="drop"), lambda a: a, ep_returns)
        ep_end_ticks = jax.lax.cond(done, lambda a: a.at[num_episodes].set(next_tick, mode="drop"), lambda a: a, ep_end_ticks)
        num_episodes = num_episodes + done.astype(jnp.int32)

        raw_obs, env = jax.lax.cond(done, lambda e: e.reset(rst_key), lambda e: (next_raw_obs, e), env)
        return (
            env, raw_obs, agent_state, replay, key,
            next_tick, decision + 1,
            jnp.where(done, jnp.int32(0), next_prev),
            jnp.where(done, jnp.bool_(False), next_has_prev),
            jnp.where(done, jnp.float32(0.0), ep_return),
            num_episodes, ep_returns, ep_end_ticks,
        )

    final = jax.lax.while_loop(lambda c: c[5] < config.total_ticks, body, init_carry)
    return DQNRunResult(final[2], final[11], final[12], final[10], final[6], final[2].num_updates, final[5])
