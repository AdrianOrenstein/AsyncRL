"""Training runner for Update-PPO on CartPole and Crosswalk."""

from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp

from .environments import discount_rewards, make_environment
from .rollout_buffer import RolloutBuffer, RolloutStep
from .update_ppo import PPOState, UpdatePPO


class PPORunConfig(NamedTuple):
    env_name: Literal["CartPole-v1", "Crosswalk-v0"] = "CartPole-v1"
    total_ticks: int = 200_000
    update_ticks: int = 16  # Full PPO phase cost in environment ticks.
    gamma: float = 0.99
    rollout_capacity: int = 8_192
    rollout_steps: int = 512  # Fixed rollout length for blocking variant.
    min_rollout_size: int = 16  # Minimum decisions before learned UPDATE is allowed.
    max_episodes: int = 50_000


class PPORunResult(NamedTuple):
    agent_state: PPOState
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
    """Advance AsyncEnvironment directly for one PPO decision."""
    def unpack(obs, e, r_disc, r_raw, elapsed, done, info):
        return obs, e, r_disc, r_raw, elapsed, done, info["terminated"], info["truncated"]

    def step_action(e):
        obs, e, r, done, info = e.step(env_action, dt=1)
        return unpack(obs, e, r, r, jnp.int32(1), done, info)

    def step_update(e):
        if variant == "a_plus_1":
            obs, e, _, done, info = e.step(None, dt=update_ticks)
            return unpack(obs, e, discount_rewards(info["rewards"], gamma), info["reward_sum"], info["num_rewards"], done, info)
        if variant == "2a":
            _, e, _, _, _ = e.step(env_action, dt=0)
            obs, e, _, done, info = e.step(None, dt=update_ticks)
            return unpack(obs, e, discount_rewards(info["rewards"], gamma), info["reward_sum"], info["num_rewards"], done, info)
        obs1, e1, r1, done1, info1 = e.step(env_action, dt=1)
        if update_ticks == 0:
            return unpack(obs1, e1, r1, r1, jnp.int32(1), done1, info1)
        obs, e, _, done, info = jax.lax.cond(
            done1, lambda x: x.step(None, dt=0, max_dt=update_ticks),
            lambda x: x.step(None, dt=update_ticks, max_dt=update_ticks), e1,
        )
        return unpack(obs, e, r1 + gamma * discount_rewards(info["rewards"], gamma), r1 + info["reward_sum"], 1 + info["num_rewards"], done, info)

    return jax.lax.cond(do_update, step_update, step_action, env)


def run_ppo(agent: UpdatePPO, config: PPORunConfig, *, key: jax.Array) -> PPORunResult:
    """Train UpdatePPO (blocking, a_plus_1, or 2a) on CartPole or Crosswalk."""
    if config.update_ticks < (0 if agent.variant == "blocking" else 1):
        raise ValueError("update_ticks must be >= 0 for blocking and >= 1 for learned variants")
    if agent.variant == "blocking" and not (agent.min_rollout_size <= config.rollout_steps <= config.rollout_capacity):
        raise ValueError("rollout_steps must be between agent.min_rollout_size and rollout_capacity")

    init_key, reset_key, loop_key = jax.random.split(key, 3)
    env = make_environment(config.env_name, variant=agent.variant)
    raw_obs, env = env.reset(reset_key)

    append_prev = config.env_name == "CartPole-v1"
    obs_dim = raw_obs.shape[0] + (agent.num_env_actions if append_prev else 0)
    agent_state = agent.init(obs_dim, key=init_key)
    rollout = RolloutBuffer.empty(config.rollout_capacity, obs_dim=obs_dim)
    min_ready = max(config.min_rollout_size, agent.min_rollout_size)
    needs_prev = agent.variant == "a_plus_1" and env.default_action == "repeat_last"

    init_carry = (
        env, raw_obs, agent_state, rollout, loop_key, jnp.int32(0), jnp.int32(0),
        jnp.int32(0), jnp.bool_(False), jnp.float32(0.0), jnp.int32(0),
        jnp.zeros(config.max_episodes, dtype=jnp.float32),
        jnp.zeros(config.max_episodes, dtype=jnp.int32),
    )

    def body(carry):
        (env, raw_obs, agent_state, rollout, key, tick, decision, prev_action,
         has_prev, ep_return, num_episodes, ep_returns, ep_end_ticks) = carry

        key, act_key, upd_key, rst_key = jax.random.split(key, 4)
        ready = rollout.size >= min_ready
        can_update = jnp.bool_(False) if agent.variant == "blocking" else (ready & (has_prev if needs_prev else jnp.bool_(True)))

        obs = _encode_obs(raw_obs, prev_action, has_prev, agent.num_env_actions, append_prev)
        choice, log_prob, value = agent.act(agent_state, obs, can_update=can_update, key=act_key)
        env_action = choice % agent.num_env_actions
        do_update = ((rollout.size + 1) >= config.rollout_steps) if agent.variant == "blocking" else agent.should_update(choice, ready=ready)

        next_raw_obs, env, disc_r, raw_r, elapsed, done, terminated, truncated = _step_env(
            env, env_action, do_update, agent.variant, config.update_ticks, config.gamma
        )
        next_prev = jnp.where(do_update, prev_action, env_action) if agent.variant == "a_plus_1" else env_action
        next_has_prev = (has_prev | ~do_update) if agent.variant == "a_plus_1" else jnp.bool_(True)
        next_obs = _encode_obs(next_raw_obs, next_prev, next_has_prev, agent.num_env_actions, append_prev)

        next_value = agent_state.network.critic(next_obs)[0]
        final_state_value = jnp.where(truncated, next_value, jnp.float32(0.0))
        discount = jnp.where(terminated, jnp.float32(0.0), config.gamma ** elapsed)
        step = RolloutStep(obs, choice, log_prob, value, can_update, disc_r, discount, done, final_state_value)

        if agent.variant == "blocking":
            rollout = rollout.add(step)
        last_val = next_value if agent.variant == "blocking" else value
        agent_state, rollout, _ = jax.lax.cond(
            do_update,
            lambda s_r: agent.update(s_r[0], s_r[1], last_val, key=upd_key),
            lambda s_r: (s_r[0], s_r[1], jnp.float32(0.0)),
            (agent_state, rollout),
        )
        if agent.variant != "blocking":
            # Store the UPDATE transition first in the cleared rollout so GAE credits it.
            rollout = rollout.add(step)

        next_tick = tick + elapsed
        ep_return = ep_return + raw_r
        ep_returns = jax.lax.cond(done, lambda a: a.at[num_episodes].set(ep_return, mode="drop"), lambda a: a, ep_returns)
        ep_end_ticks = jax.lax.cond(done, lambda a: a.at[num_episodes].set(next_tick, mode="drop"), lambda a: a, ep_end_ticks)
        num_episodes = num_episodes + done.astype(jnp.int32)
        raw_obs, env = jax.lax.cond(done, lambda e: e.reset(rst_key), lambda e: (next_raw_obs, e), env)
        return (
            env, raw_obs, agent_state, rollout, key, next_tick, decision + 1,
            jnp.where(done, jnp.int32(0), next_prev), jnp.where(done, jnp.bool_(False), next_has_prev),
            jnp.where(done, jnp.float32(0.0), ep_return), num_episodes, ep_returns, ep_end_ticks,
        )

    final = jax.lax.while_loop(lambda c: c[5] < config.total_ticks, body, init_carry)
    return PPORunResult(final[2], final[11], final[12], final[10], final[6], final[2].num_updates, final[5])
