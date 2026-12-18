# Asynchronous Reinforcement Learning

## Getting Started

```bash
uv sync
uv run pytest
```

### Using the AsyncInterface

```python
import gymnax
import jax
import jax.numpy as jnp
from async_rl import AsyncInterface

cartpole, env_config = gymnax.make("CartPole-v1")
env = AsyncInterface(
    cartpole,
    agent_processing_delay_in_ticks=2,
    environment_step_per_ticks=1,
)

reset_key, step_key = jax.random.split(jax.random.key(0))
obs, interface_state = env.reset(reset_key, env_config)
obs, interface_state, reward, done, info = env.step(step_key, interface_state, jnp.int32(0), env_config)
```

### Vectorising over experiments (delays and seeds)

```python
import gymnax
import jax
import jax.numpy as jnp
from async_rl import AsyncInterface

cartpole, env_config = gymnax.make("CartPole-v1")


def rollout(delay: jax.Array, seed: jax.Array, num_steps: int = 100) -> jax.Array:
    env = AsyncInterface(cartpole, agent_processing_delay_in_ticks=delay)
    reset_key, step_key = jax.random.split(jax.random.key(seed))
    _, interface_state = env.reset(reset_key, env_config)

    def step_once(interface_state, key):
        act_key, env_key = jax.random.split(key)
        action = jax.random.randint(act_key, (), 0, 2, dtype=jnp.int32)
        _, interface_state, _, _, info = env.step(env_key, interface_state, action, env_config)
        return interface_state, info["undiscounted_reward"]

    _, rewards = jax.lax.scan(step_once, interface_state, jax.random.split(step_key, num_steps))
    return rewards.sum()


delays = jnp.array([0, 1, 2, 4, 8], dtype=jnp.int32)
seeds = jnp.arange(32, dtype=jnp.int32)

sweep = jax.jit(jax.vmap(jax.vmap(rollout, in_axes=(None, 0)), in_axes=(0, None)))
total_rewards = sweep(delays, seeds)  # shape: (5, 32)
```
