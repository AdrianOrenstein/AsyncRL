from __future__ import annotations

import warnings
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class AsyncEnvironment:
    """Pure-JAX asynchronous wrapper for Gymnax environments.

    This wrapper pads environment steps with additional transitions that do not step the underlying environment, called `ticks`.
    Ticks are a unit of computation, performed by either the agent or the environment.
    Actions sent during a tick does not advance the underlying environment.
    Observations and rewards do not advance during ticks, as an environment step is the fastest rate that new data comes in.

    Agents should read on `obs_ready` and write an action on `act_ready` and ideally a None action otherwise.

    The environment will split RNG keys when the underlying environment has been stepped.
    """

    env: Any = struct.field(pytree_node=False)
    env_config: Any = None
    rng_key: jax.Array | None = None
    default_action: Any = struct.field(pytree_node=False, default=None)
    ticks_per_step: int | jax.Array = 1
    step_duration: int | jax.Array = 0

    # Internal per-episode buffer populated on reset().
    @struct.dataclass
    class _EpisodeBuffer:
        """Per-episode tick counter, wrapped environment state, last transition, and action history."""

        time: jax.Array
        environment_state: Any
        last_transition: Any
        last_action: Any
        last_action_time: jax.Array
        in_progress_action: Any

    _buffer: _EpisodeBuffer | None = struct.field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate configuration arguments once on initial construction."""
        if self._buffer is not None:
            return

        # Reject invalid ticks_per_step, step_duration, and default_action values.
        if isinstance(self.ticks_per_step, int) and self.ticks_per_step <= 0:
            raise ValueError("ticks_per_step must be positive.")
        if isinstance(self.step_duration, int) and self.step_duration < 0:
            raise ValueError("step_duration must not be negative.")
        if (
            isinstance(self.ticks_per_step, int)
            and isinstance(self.step_duration, int)
            and self.step_duration > self.ticks_per_step
        ):
            raise ValueError("step_duration must not exceed ticks_per_step.")
        if isinstance(self.default_action, str) and self.default_action != "repeat_last":
            raise ValueError(f"Unsupported default_action string {self.default_action!r}; expected 'repeat_last'.")

        # Warn when ticks_per_step or step_duration can miss environment steps without default_action.
        non_sync = (isinstance(self.ticks_per_step, int) and self.ticks_per_step != 1) or (
            isinstance(self.step_duration, int) and self.step_duration != 0
        )
        if self.default_action is None and non_sync:
            warnings.warn(
                "default_action is None when ticks_per_step != 1 or step_duration != 0; set a default_action or 'repeat_last' before missing environment steps.",
                UserWarning,
                stacklevel=3,
            )

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attribute lookups to the wrapped environment."""
        return getattr(object.__getattribute__(self, "env"), name)

    def reset(
        self,
        rng_key: jax.Array | None = None,
    ) -> tuple[jax.Array, AsyncEnvironment]:
        """Reset the wrapped environment and return (observation, env)."""
        resolved_rng_key = self.rng_key if rng_key is None else rng_key
        if resolved_rng_key is None:
            raise ValueError("rng_key must be provided to AsyncEnvironment(...) or reset(...).")

        # Split RNG key and reset the wrapped environment.
        next_rng_key, reset_rng_key = jax.random.split(resolved_rng_key)
        observation, environment_state = self.env.reset(reset_rng_key, self.env_config)

        # Canonicalize action dtype to avoid int64 truncation warnings when x64 is disabled.
        action_space = self.env.action_space(self.env_config)
        action_dtype = jax.dtypes.canonicalize_dtype(action_space.dtype)
        zero_action = jnp.zeros(action_space.shape, dtype=action_dtype)

        # Build an initial transition matching wrapped step outputs for ticks that do not step the wrapped environment.
        obs_spec, _, reward_spec, done_spec, info_spec = jax.eval_shape(
            self.env.step, reset_rng_key, environment_state, zero_action, self.env_config
        )
        initial_transition = (
            jnp.asarray(observation, dtype=obs_spec.dtype),
            jnp.zeros(reward_spec.shape, dtype=reward_spec.dtype),
            jnp.zeros(done_spec.shape, dtype=done_spec.dtype),
            jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype), info_spec),
        )

        episode_buffer = self._EpisodeBuffer(
            time=jnp.int32(0),
            environment_state=environment_state,
            last_transition=initial_transition,
            last_action=zero_action,
            last_action_time=jnp.int32(-1),
            in_progress_action=zero_action,
        )
        return observation, self.replace(rng_key=next_rng_key, _buffer=episode_buffer)

    def step(
        self,
        action: jax.Array | int | float | None = None,
        dt: int | jax.Array = 1,
        *,
        max_dt: int | None = None,
    ) -> tuple[jax.Array, AsyncEnvironment, jax.Array, jax.Array, dict[str, Any]]:
        """Advance up to dt ticks. The scalar reward remains the last observed reward.

        info['num_rewards'] counts completed environment steps, including a
        terminal step. info['reward_sum'] sums their rewards. Idle ticks add
        nothing. info['rewards'] stores them in order, zero-padded to dt slots.

        For dynamic dt under jit or vmap, pass a static max_dt >= dt to size
        the array. Without a bound on traced dt, rewards is None. If too many
        steps complete for the bound, rewards_overflow flags an incomplete
        sequence. The sum and count always cover all completed steps.
        """
        # Validate that reset() ran and dt is valid.
        action_is_none = action is None
        buffer = self._validate_step(dt, action_is_none)

        # Convert tick counts to int32 scalars.
        old_time = buffer.time
        new_time = old_time + jnp.int32(dt)
        ticks_per_step = jnp.int32(self.ticks_per_step)
        step_duration = jnp.int32(self.step_duration)

        # Match action shape and dtype, and resolve default_action.
        chosen_action = (
            buffer.last_action
            if action_is_none
            else jnp.broadcast_to(jnp.asarray(action, dtype=buffer.last_action.dtype), buffer.last_action.shape)
        )
        resolved_default_action = self._resolve_default_action(buffer, chosen_action)

        def _action_for_step(env_step_number: jax.Array) -> jax.Array:
            # Select the action sent on or before env_step_number begins at step_begin_tick.
            step_begin_tick = env_step_number * ticks_per_step - step_duration
            has_recent_action = (
                (buffer.last_action_time >= jnp.int32(0))
                & (buffer.last_action_time > step_begin_tick - ticks_per_step)
                & (buffer.last_action_time <= step_begin_tick)
            )
            prior_or_default = jnp.where(has_recent_action, buffer.last_action, resolved_default_action)
            selected_action = (
                prior_or_default
                if action_is_none
                else jnp.where(step_begin_tick == new_time, chosen_action, prior_or_default)
            )
            return jnp.where(step_begin_tick < old_time, buffer.in_progress_action, selected_action)

        # Step the wrapped environment for each completed step in [first_completed_step, last_completed_step].
        first_completed_step = old_time // ticks_per_step + jnp.int32(1)
        last_completed_step = new_time // ticks_per_step

        # At most one environment step can finish per tick. Keep this history
        # local to the call so an idle tick cannot replay an old reward.
        if max_dt is None and not isinstance(dt, jax.core.Tracer):
            max_dt = int(dt)
        if max_dt is not None:
            if not isinstance(max_dt, int) or max_dt < 0:
                raise ValueError("max_dt must be a nonnegative static integer.")
            if not isinstance(dt, jax.core.Tracer) and int(dt) > max_dt:
                raise ValueError("dt must not exceed max_dt.")
        last_reward = buffer.last_transition[1]
        rewards = None if max_dt is None else jnp.zeros((max_dt, *last_reward.shape), last_reward.dtype)
        reward_sum = jnp.zeros_like(last_reward)

        def _step_while_active(carry):
            env_step_number, _, current_rng_key, current_env_state, _, rewards, reward_sum = carry
            next_rng_key, inner_rng_key = jax.random.split(current_rng_key)
            observation, next_env_state, reward, done, env_info = self.env.step(
                inner_rng_key, current_env_state, _action_for_step(env_step_number), self.env_config
            )
            if max_dt:
                index = env_step_number - first_completed_step
                rewards = rewards.at[index].set(reward, mode="drop")
            return (
                env_step_number + jnp.int32(1),
                jnp.bool_(done),
                next_rng_key,
                next_env_state,
                (observation, reward, done, env_info),
                rewards,
                reward_sum + reward,
            )

        initial = (
            first_completed_step, jnp.bool_(False), self.rng_key, buffer.environment_state,
            buffer.last_transition, rewards, reward_sum,
        )
        result = jax.lax.while_loop(
            lambda carry: (carry[0] <= last_completed_step) & (~carry[1]),
            _step_while_active,
            initial,
        )
        next_step_number, episode_ended, next_rng_key, next_env_state, transition, rewards, reward_sum = result
        num_rewards = next_step_number - first_completed_step

        # Stop advancing time if done, and record the action for any wrapped step now in progress.
        completed_steps = next_step_number - jnp.int32(1)
        final_time = jnp.where(episode_ended, completed_steps * ticks_per_step, new_time)
        in_progress_step = final_time // ticks_per_step + jnp.int32(1)
        in_progress_begin_tick = in_progress_step * ticks_per_step - step_duration
        began_during_dt = (old_time <= in_progress_begin_tick) & (in_progress_begin_tick < final_time)
        in_progress_action = jnp.where(
            began_during_dt,
            _action_for_step(in_progress_step),
            buffer.in_progress_action,
        )

        # Update the episode buffer and compute obs_ready and act_ready.
        observation, reward, done, env_info = transition
        next_buffer = self._EpisodeBuffer(
            time=final_time,
            environment_state=next_env_state,
            last_transition=transition,
            last_action=buffer.last_action if action_is_none else chosen_action,
            last_action_time=buffer.last_action_time if action_is_none else final_time,
            in_progress_action=in_progress_action,
        )
        obs_ready = next_step_number > first_completed_step
        act_ready = ((final_time + jnp.int32(1) + step_duration) % ticks_per_step) == jnp.int32(0)
        return (
            observation,
            self.replace(rng_key=next_rng_key, _buffer=next_buffer),
            reward,
            done,
            {
                **env_info,
                "time": final_time,
                "obs_ready": obs_ready,
                "act_ready": act_ready,
                "rewards": rewards,
                "num_rewards": num_rewards,
                "reward_sum": reward_sum,
                "rewards_overflow": num_rewards > max_dt if max_dt is not None else jnp.bool_(False),
            },
        )

    def _validate_step(self, dt: int | jax.Array, action_is_none: bool) -> _EpisodeBuffer:
        # Require reset() before step() and reject negative dt outside JAX tracing.
        if self._buffer is None:
            raise RuntimeError("AsyncEnvironment.reset() must be called before step().")
        buffer = self._buffer
        if not isinstance(dt, jax.core.Tracer) and int(dt) < 0:
            raise ValueError("dt must be non-negative.")
        if any(isinstance(x, jax.core.Tracer) for x in (buffer.time, dt, self.ticks_per_step, self.step_duration)):
            return buffer

        # Outside JAX tracing, reject missed environment steps when default_action cannot supply an action.
        old_time, step_dt = int(buffer.time), int(dt)
        latest_uncommanded_tick = old_time + step_dt if action_is_none else old_time + step_dt - 1
        ticks_per_step, step_duration = int(self.ticks_per_step), int(self.step_duration)
        first_began_step = max(1, (old_time + step_duration + ticks_per_step - 1) // ticks_per_step)
        last_began_step = (latest_uncommanded_tick + step_duration) // ticks_per_step
        first_begin_tick = first_began_step * ticks_per_step - step_duration
        last_action_time = int(buffer.last_action_time)
        has_action = (
            last_action_time >= 0 and (first_begin_tick - ticks_per_step) < last_action_time <= first_begin_tick
        )
        if last_began_step > first_began_step or (last_began_step == first_began_step and not has_action):
            if self.default_action is None:
                raise ValueError("default_action must be set when an environment step begins before action arrives.")
            if self.default_action == "repeat_last" and last_action_time < 0:
                raise ValueError("repeat_last cannot step before the first agent action arrives.")
        return buffer

    def _resolve_default_action(self, buffer: _EpisodeBuffer, chosen_action: jax.Array) -> jax.Array:
        # Resolve default_action into an action array matching chosen_action.
        match self.default_action:
            case "repeat_last":
                return buffer.last_action
            case None:
                return chosen_action
            case _:
                return jnp.broadcast_to(
                    jnp.asarray(self.default_action, dtype=chosen_action.dtype),
                    chosen_action.shape,
                )
