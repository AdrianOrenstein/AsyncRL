# Asynchronous Reinforcement Learning


## Wrap the environment

```python
from async_rl import AsyncEnvironment

cartpole, env_config = gymnax.make("CartPole-v1")

# Environment is wrapped in AsyncEnvironment
async_env = AsyncEnvironment(
    cartpole,
    environment_tick_rate=1,
    agent_tick_rate=1,
)
obs, env_state = async_env.reset(reset_key, env_params)
```

Then, your usual training loop will work.
```python
obs, env_state = env.reset(reset_key, env_params)
agent, rng = PPO.init(config, action_dim, obs.shape, rng)

for step_index in range(num_steps):
    agent, action, metrics, rng = agent.step(obs, rng)
    obs, env_state, reward, done, info = env.step(step_key, env_state, action, env_params)
```

TODO: show the timeline but where we just see agent step. 

## The simulator can be given the time (in ticks) so that it can simulate these processing delays.

The environment is defined to run at the rate of the agent:
```python
async_env = AsyncEnvironment(
    cartpole,
    environment_tick_rate=1,
    agent_tick_rate=1,
)
```

Now, we can define the time, `dt`, that the simulator should advance as a consequence of the problem setting we create.
In the environment's step function, the optional kwarg `dt` is added to set the magnitude of the advance in ticks (an integer):
```python
for tick in range(num_ticks):
    ... = agent.step(obs, rng)
    ... = async_env.step(..., dt=1) # 1 tick.
```

By default, `dt` is set to zero to preserve the synchronised setting, this setting requires that either the environment waits for the agent, or, equivalently, the agent's computation is instantaneous.
In our example, though, we set `dt` to take one tick:

TODO: show the timeline plot but show the action landing and then the wait for the step. 


If we want to simulate that the agent took longer to process:
```python
for tick in range(num_ticks):
    ... = agent.step(obs, rng); agent_process_and_act_dt = 2 # 2 ticks
    ... = async_env.step(..., dt=agent_process_and_act_dt)
```

TODO: show the timeline plot but now the action lands just in time.

The agent can also step more frequently than the environment, but for this, we need to 
This is what it looks like when the environment steps 3x faster than the agent can observe and select actions.
TODO: show a timeline where agent_tick_rate=1, environment_tick_rate=3, so the environment is producing data 3x faster than the agent can step (process observation and select an action).


This is when the agent is 




To simulate a more complex workload, we can first annotate the workload of our agent, and then pass that into the environment step as so:

### Using the AsyncEnvironment

```python
import gymnax
import jax
import jax.numpy as jnp
from async_rl import AsyncEnvironment

cartpole, env_config = gymnax.make("CartPole-v1")
env = AsyncEnvironment(
    cartpole,
    agent_processing_delay_in_ticks=2,
    environment_step_per_ticks=1,
)

reset_key, step_key = jax.random.split(jax.random.key(0))
obs, interface_state = env.reset(reset_key, env_config)
obs, interface_state, reward, done, info = env.step(step_key, interface_state, jnp.int32(0), env_config)
```

### Simulating a single-threaded agent

Agents are made processes, one responsible for each of the following: perception, acting, learning, and planning.
Using the AsyncAgent base class, you call the respective parts of your algorithm using these methods, and optionally, others if you like.
Write down the execution of the agent under the agent step method.

Simulation requires that the schedule method is implemented, where it runs the simulator at each tick. 

```python
class AsyncAgent(Agent):
    ...

    def perceive(self, observation) -> "hidden_representation":
        return nn.CNN(observation)

    def act(self, hidden_representation) -> "action":
        return nn.MLP(hidden_representation)

    def step(self, observation) -> "action":
        hidden_representation = self.perceive(observation)
        action = self.act(hidden_representation)
        return action
```


### Vectorising over experiments (delays and seeds)

```python
import gymnax
import jax
import jax.numpy as jnp
from async_rl import AsyncEnvironment

cartpole, env_config = gymnax.make("CartPole-v1")


def rollout(delay: jax.Array, seed: jax.Array, num_steps: int = 100) -> jax.Array:
    env = AsyncEnvironment(cartpole, agent_processing_delay_in_ticks=delay)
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
