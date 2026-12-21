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


![Synchronous agent-environment loop](imgs/sync_agent_step.svg)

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
    ... = async_env.step(..., dt=1) # 1 tick
```

By default, `dt` is set to one to preserve the synchronised setting.
Setting `dt` to zero means that either the environment waits for the agent, or, equivalently, the agent's computation is instantaneous.
In our example, we set `dt` to take one tick:

![Processing time dt = 1 tick with action wait](imgs/dt1_action_wait.svg)


If we want to simulate that the agent took longer to process:
```python
for tick in range(num_ticks):
    ... = agent.step(obs, rng); agent_process_and_act_dt = 2 # 2 ticks
    ... = async_env.step(..., dt=agent_process_and_act_dt)
```

![Processing time dt = 2 ticks arriving just in time](imgs/dt2_just_in_time.svg)

## Using the timeline helper

The agent consists of processes that take time to execute.

A model-free agent has three main processes: 
1. `perceive`: perceiving the world, converting its inputs into a compact representation.
2. `act`: choosing an action, using the representation to select an action, this executes the policy.
3. `learn`: learning from real experience, collecting a tuple containing an observation, the agent's action selection, the next observation, and the reward.


![Functional Common Model of an Agent](imgs/functional_common_model_of_an_agent.svg)


We include a helper called `timeline` that visualises a workload for you. 
You pass in a dictionary containing whether a process is running or not, as well as other kwargs to visualise more information over the timeline.
```python
env_step_ticks = 10
process_ranges = {
    "perceive": (0, 3),
    "act": (3, 5),
    "learn": (5, 7),
}

async_env = AsyncEnvironment(cartpole, environment_tick_rate=1, agent_tick_rate=env_step_ticks)
obs, env_state = async_env.reset(reset_key, env_params)
timeline = Timeline(step_duration=2)

for step_index in range(num_steps):
    agent, action, metrics, rng = agent.step(obs, rng)
    obs, env_state, reward, done, info = async_env.step(step_key, env_state, action, env_params, dt=env_step_ticks)
    timeline(process_ranges, dt=env_step_ticks, info=info)

timeline.plot("timeline.pdf")
```

![Timeline helper output](imgs/timeline_helper_example.svg)


## Simulating single-threaded and multi-threaded agents

The simulator only defines the resolution of time, via changing the tick rate of the agent and the environment.
Defining the agent's workload, and how that is executed over time (ticks) is up to the user. 

We provide a number of prototypical examples that orchestrate the agent processing asynchronously over time.
While initially this lets the agent interface with the AsynchronousEnvironment, where this setting is simulated, the orchestration code is also needed for the real setting.
We provide a number of examples as `Mixins` on the `AsyncAgentInterface` class. 

It is most common for agents to be defined as a single-threaded blocking workload, where the agent waits until new data arrives:

![Single-threaded blocking timeline](imgs/single_threaded_blocking.svg)

With the `SingleThreadedNonBlocking` mixin, shown below, we invoke the agent's update immediately after acting, using the idle time in the previous diagram:

![Single-threaded non-blocking timeline](imgs/single_threaded_non_blocking.svg)

A common way to deal with delays is to execute the agent across more computational resources, such as a CPU and GPU, so we can simulate the following dual-process workload:

![Dual-process Policy and Learner timeline](imgs/dual_process.svg)

In a multi-process scenario, it is important to develop algorithms that handle issues commonly studied in the asynchronous setting (i.e., studied in distributed systems), and so we show that an update can arrive late:

![Dual-process with late weight update](imgs/late_update_off_policy.svg)

We can also see that a transition is unintentionally generated that is off-policy, which is detected due to separating: functions, data, and scheduling.

`AgentAsyncInterface` adds per-process timing, reusable agent designs, XLA tick pricing, and automatic timeline flags on top of `AsyncEnvironment`.
We provide a number of example methods, like `perceive`, `act`, `learn`, and `planning`.

In the `src/algs/` folder, we provide a number of model-free and model-based methods, and separate their 


```python
from algs.ppo import AsyncPPO

async_env = AsyncEnvironment(cartpole, environment_tick_rate=1, agent_tick_rate=4)
obs, env_state = async_env.reset(reset_key, env_params)
reward, done, info = 0.0, False, {"obs_ready": True}

agent, rng = AsyncPPO.init(config, action_dim, obs.shape, rng)

for tick in range(num_ticks):
    agent, action, dt, metrics, rng = agent.step(obs, reward, done, info, rng)
    obs, env_state, reward, done, info = async_env.step(step_key, env_state, action, env_params, dt=dt)
    timeline(
        {
            "perceive": agent.perceive.active,
            "act": agent.act.active,
            "update": agent.background_plan.active,
        },
        dt=dt,
        info=info,
    )

timeline.plot("timeline.pdf")
```

Model-based agents model interaction with the agent and the environment. 
For example, a model can help to select an actions at decision time (a.k.a., search or decision-time planning).
Additionally, a model can store experiences used for updating the agent, it is common to use a non-parameterised model (a.k.a., experience replay buffers) which only return actual experience, or a parameterised model when generalisation is desired (a.k.a. a generative model). 
It is common to fold the non-parameterised model into the model-free agent's learning step to generalise learning from one tuple of experience to a buffer containing experiences. 
And so, the processes we add to model-based methods are:
1. `(decision-time) planning`: improve the policy's selection over actions at decision time.
2. `(background) planning`: performing policy improvement, e.g., updating the policies parameters. 

![Model-based agent timeline with Main and Background planning](imgs/model_based_agent.svg)
