# Asynchronous Reinforcement Learning

## Quickstart

```python
import gymnax
import jax
from algs import PPO
from async_rl import AsyncEnvironment

agent_rng_key, env_rng_key = jax.random.split(jax.random.key(0))
acrobot, env_config = gymnax.make("Acrobot-v1")
acrobot_noop_action = 1  # apply no torque

env = AsyncEnvironment(
    acrobot,
    env_config=env_config,
    rng_key=env_rng_key,
    default_action=acrobot_noop_action,  # default is None: the action used when the environment steps and the agent dropped communication
    ticks_per_step=1,  # default is 1: ticks between environment steps
    step_duration=1,  # default is 1: ticks the environment spends stepping
)
obs, env_state = env.reset()
agent = PPO.init(config, action_dim, obs.shape, agent_rng_key)

for _ in range(10):
    agent, action, metrics = agent.step(obs)
    obs, env_state, reward, done, info = env.step(env_state, action, dt=2)
```

Some environments do not have a `no-op` action, such as cartpole, which only permits moving the cart left or right.
In this instance, the default action can be set to repeat the last action `default_action='repeat_last'`.
However, algorithms taken off-the-shelf from the synchronous setting are not designed to handle unresponsive dropped communication gracefully.
If `default_action` is `None`, then `dt` must stay at `1`, and passing `dt > 1` raises an exception because the environment has no fallback action for missed steps.

```python
cartpole, env_config = gymnax.make("CartPole-v1")
env = AsyncEnvironment(
    cartpole,
    env_config=env_config,
    rng_key=env_rng_key,
    default_action="repeat_last",  # repeat the last action received from the agent to maintain compatibility
    ticks_per_step=1,
    step_duration=1,
)
```

<img src="imgs/async_env_kwargs.svg" alt="AsyncEnvironment parameters" width="100%">

## Sweeping speed ratios

To study how an algorithm performs under different settings, pair `ticks_per_step=A` on the environment with `dt=E` ticks per agent step in the loop.
This pairing expresses any rational speed ratio `A:E`, evaluating fast agents down to slow agents.

```python
# Sweep ratios of [A, E] using ticks_per_step=A and dt=E
for A, E in [(8, 1), (4, 1), (2, 1), (1, 1), (1, 2), (1, 4), (1, 8)]:
    env = AsyncEnvironment(
        cartpole,
        env_config=env_config,
        rng_key=env_rng_key,
        ticks_per_step=A,
        default_action="repeat_last",
    )
    obs, env_state = env.reset()
    # Each agent step advances the environment by dt=E ticks
    obs, env_state, reward, done, info = env.step(env_state, action, dt=E)
```

For example, sweeping PPO across speed ratios on CartPole shows strong performance when the agent keeps pace with the environment and sharp degradation in performance once the environment outpaces the agent.
In this regime, experiments should wrap the environment with a logger first, then with the AsyncEnvironment wrapper, so that logging returns are accurate to what the environment measures.

<img src="imgs/update_observing_ppo.svg" alt="PPO speed ratio sweep" width="100%">

# Introduction to the Asynchronous Setting

Wrapping an environment with `AsyncEnvironment` will, by default, replicate the results of the synchronous setting.
```python
import gymnax
import jax
from algs import PPO
from async_rl import AsyncEnvironment

# Make rng keys
agent_rng_key, env_rng_key = jax.random.split(jax.random.key(0))
cartpole, env_config = gymnax.make("CartPole-v1")

# Environment is wrapped in AsyncEnvironment
env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=env_rng_key)
obs, env_state = env.reset()

# Our agent
agent = PPO.init(config, action_dim, obs.shape, agent_rng_key)

for time_step in range(10):
    # Observe and act
    agent, action, metrics = agent.step(obs)

    # Environment steps with latest action, returning the result
    obs, env_state, reward, done, info = env.step(env_state, action)
```

The way our agents usually interact with an environment looks like the following.

<img src="imgs/sync_agent_step.svg" alt="Synchronous agent-environment loop" width="100%">

## The agent and environment could take time to process

The agent takes time to process an observation and select an action.
The environment can also take time to process.
Dividing each step into smaller units of time, called *ticks*, isolates the moments where the agent and environment communicate.

```python
env_kwargs = dict(env_config=env_config, rng_key=env_rng_key)
env = AsyncEnvironment(
    cartpole,
    **env_kwargs,
    ticks_per_step=2,
    step_duration=1,
)
obs, env_state = env.reset()
info = {"new_observation": True}

for tick in range(20):
    # Observe and act only when a new observation arrives on the tick
    if info["new_observation"]:
        agent, action, metrics = agent.step(obs)

    # Environment advances by 1 tick
    obs, env_state, reward, done, info = env.step(env_state, action)
```

<img src="imgs/async_agent_step.svg" alt="Asynchronous agent-environment loop" width="100%">

## The agent could update instead of waiting

Ticks can also help us describe ways that algorithms could interleave communication and computation.
In the figure above, the agent waits 1 tick while the environment steps.
Instead of waiting for the environment to respond, the agent could update asynchronously from the environment step.

```python
prev_obs = None

for tick in range(20):
    if info["new_observation"]:
        # Observe and act only when a new observation arrives on the tick
        agent, action, metrics = agent.step(obs)
    elif prev_obs is not None:
        # Update once a full transition exists
        agent, metrics = agent.update(prev_obs, prev_action, reward, obs, done)

    # Environment advances by 1 tick
    next_obs, env_state, reward, done, info = env.step(env_state, action)
    if info["new_observation"]:
        prev_obs, prev_action, obs = obs, action, next_obs
```

<img src="imgs/async_agent_step_update.svg" alt="Asynchronous agent-environment loop non-blocking update" width="100%">

## When the agent slows down

Notice, that the agent only updated when it had a tuple of experience. 
But normally, algorithms in deep RL require many tuples of experience, creating what is called a "batched update", and takes much more time to process.
If the agent's update takes 4 ticks, then the environment continues stepping.
We use the `dt` kwarg in `env.step(..., dt=6)` to set the time the agent takes to compute its action.

```python
dt = 0

for _ in range(10):
    # Observe and act
    agent, action, metrics = agent.step(obs)
    dt += 2

    # Environment advances by dt ticks, then reset dt
    next_obs, env_state, reward, done, info = env.step(env_state, action, dt=dt)
    dt = 0

    # Run a slower update that adds ticks to the next environment step
    agent, metrics = agent.update(obs, action, reward, next_obs, done)
    dt += 4
    obs = next_obs
```

<img src="imgs/async_agent_slow_update.svg" alt="Asynchronous loop with a slower update" width="100%">

As we can see, the environment continued stepping, so what did the environment step with? 
In reinforcement learning, normally we would not like to make assumptions about what an environment will afford an agent, as this undermines the goal of developing general-purpose algorithms. 
However, to show a failure case in all off-the-shelf algorithms, we use `repeat_last` when there is no no-op action, or use the no-op action when available.
It is not immediately clear which is preferable, as when the agent is sometimes slow, repeating actions can cause the agent to move much further than expected.
However, if repeating the action is sensible, we offer this as a convenience:

```python
# Valid: synchronous by default, so agent and environment stay in sync
env = AsyncEnvironment(cartpole)

# Valid for single-tick stepping, but dt > 1 raises ValueError without default_action
env = AsyncEnvironment(cartpole, ticks_per_step=2, step_duration=1)
env.step(env_state, action, dt=2)  # Raises ValueError

# Valid: step with an explicit no-op action (Acrobot-v1 action 1 applies no torque)
env = AsyncEnvironment(acrobot, ticks_per_step=2, step_duration=1, default_action=1)

# Valid: store and replay the last action from the agent
env = AsyncEnvironment(cartpole, ticks_per_step=2, step_duration=1, default_action="repeat_last")
```

To define how the agent behaves during a slow update, we step tick by tick and explicitly schedule each operation.
Wrapping the environment with `Timeline` lets us visualise when each operation runs across ticks.

```python
from async_rl import Timeline

env = Timeline(env)
mode, ticks_left = "agent_step", 1
obs_tick, action_tick, update_tick = 0, None, None

for tick in range(8):
    # Run the active mode, record object creation ticks, and pick the next mode
    match mode:
        case "agent_step":
            agent, action, metrics = agent.step(obs)
            action_tick = tick + 1
            next_mode, ticks_left = "update", 3
        case "update":
            ticks_left -= 1
            if ticks_left == 0:
                agent, metrics = agent.update(prev_obs, action, reward, obs, done)
                update_tick = tick + 1
            next_mode = "agent_step" if ticks_left == 0 else "update"

    # Record active processes and creation ticks, then advance the environment by 1 tick
    env.timeline_record({k: mode == k for k in ["agent_step", "update"]})
    prev_obs = obs
    obs, env_state, reward, done, info = env.step(env_state, action)
    if info["new_observation"]:
        obs_tick = tick + 1
    mode = next_mode

env.plot("imgs/timeline_slow_update.svg")
```

<img src="imgs/timeline_slow_update.svg" alt="Timeline of slow update" width="100%">

Stepping tick by tick also lets us design an algorithm that behaves as if acting and updating run concurrently, rather than blocking on each update.
In the loop below, the agent acts on each new observation while a simulated background update finishes, and `Timeline` records the tick when the new weights take effect.

```python
env = Timeline(env)
update_ticks, weights_tick = 0, 0
buffer = []

for tick in range(8):
    # start processes
    if info["new_observation"]:
        agent, action, metrics = agent.step(obs)
    if len(buffer) == batch_size and update_ticks == 0:
        batch, buffer = buffer, []
        update_ticks = 3

    # record
    env.timeline_record(
        {"agent_step": info["new_observation"], "update": update_ticks > 0},
        weights={"agent_step": weights_tick},
    )

    # consume tick
    if update_ticks == 1:
        agent, metrics = agent.update(batch)
        weights_tick = tick + 1
    update_ticks = max(0, update_ticks - 1)

    # step
    prev_obs = obs
    obs, env_state, reward, done, info = env.step(env_state, action)
    if info["new_observation"]:
        buffer.append((prev_obs, action, reward, obs, done))

env.plot("imgs/timeline_concurrent_update.svg")
```

<img src="imgs/timeline_concurrent_update.svg" alt="Active processes with a concurrent update" width="100%">

TODO: we didn't make the buffer accurate, so we can talk about that next. 