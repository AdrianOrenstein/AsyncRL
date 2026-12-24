# PPO Methods Across Synchronised and Asynchronous Settings

## Scenario 1: Stock-Standard PPO in the Synchronised Setting

> For the paper I want to run a PPO method in 3 scenarios.
> First, run the stock standard method in a synchronised setting to get some baseline performance.

`PPO` in `src/algs/ppo/ppo.py` implements only the standard rollout buffer, GAE calculation, and clipped minibatch update, while `AsyncEnvironment` defaults to `ticks_per_step=1` and `step_duration=0`.
The environment waits while `perceive`, `act`, and any rollout `update` finish before advancing one step.

```python
env = AsyncEnvironment(cartpole, env_config=env_config, rng_key=env_rng_key)
obs, env = env.reset()
agent = PPO.init(cartpole.num_actions, obs, agent_rng_key)

agent, action, _ = agent.step(obs)
for _ in range(total_steps):
    obs, env, reward, done, info = env.step(action)
    agent, action, step_info = agent.step(obs, reward, done, info)
```

<img src="imgs/sync_ppo_timeline.svg" alt="Scenario 1: Stock-standard PPO in the synchronised setting" width="100%">

### Points to Decide

- **Separate critic versus shared encoder:** `ActorCritic` keeps the value network separate from the policy encoder so `perceive` runs only policy feature extraction and `act` runs only the linear policy head.
  If you want `perceive` to compute shared features for both policy and value estimation, then `value_estimate` should read those shared features instead of raw observations.

## Scenario 2: Pricing Delays from XLA Fused Kernel Counts

> Then, I want to put it into an asynchronous setting.
> I want this to essentially just be running the sync algorithm but in the async setting, so we'll use the fused kernel count to come up with sensible delays for perception, action, and the update.

`PPO.estimate_delays` compiles `perceive`, `act`, and `update` into XLA HLO executables and counts fused kernels on each stage, normalizing by the smallest stage cost into relative integer ticks (`1 : 1 : 26` for the 64-step, 4-epoch, 4-minibatch sweep configuration, and `1 : 1 : 20` for the compact single-minibatch illustration below).

```python
delays, raw_kernels = agent.estimate_delays(obs)
agent = PPO.init(cartpole.num_actions, obs, agent_rng_key, **delays)
```

<img src="imgs/ppo_fused_kernel_delays.svg" alt="XLA fused-kernel delays for PPO perceive, act, and learn" width="100%">

### Points to Decide

- **Fused kernel count versus XLA FLOPs or bytes accessed:** Pricing by fused kernel counts reflects GPU launch structure on small MLPs (`1 : 1 : 26` for 16 minibatch updates per rollout, giving a `14A` learning-synced ratio), whereas pricing by XLA FLOPs increases the relative update delay with rollout batch size.

## Scenario 2 Execution: Single-Threaded Blocking `dt` Without Readiness Checks

> My expectation for this is that the first is going to have an agent step function that looks stock standard and normal.
> My expectation for the async PPO is that we just compute these delays and fake a single-threaded blocking setup.
> So I think to do that all we need to do is just run everything as normal, sum up the dt, pass it down to step.
> Yes we drop data, no it doesn't check for obs ready or act ready flags.

Running the unmodified `PPO.step` loop with `env.step(action, dt=step_info["dt"])` exposes two failure modes in the asynchronous setting.
When the agent runs faster than the environment (`ticks_per_step > dt`), `PPO.step` ignores `obs_ready` and `act_ready`, polling repeated stale transitions into its rollout buffer and overwriting unexecuted actions before the environment steps.
When `update` runs (`dt = perceive_ticks + act_ticks + learn_ticks`) or when the environment outpaces inference, `env.step` advances across multiple environment steps with `default_action` and drops intermediate observations and rewards.

```python
agent, action, step_info = agent.step(obs)
for _ in range(total_steps):
    obs, env, reward, done, info = env.step(action, dt=step_info["dt"])
    agent, action, step_info = agent.step(obs, reward, done, info)
```

<img src="imgs/async_ppo_dt_blocking.svg" alt="Scenario 2: Off-the-shelf PPO summing dt without obs_ready or act_ready" width="100%">

### Points to Decide

- **Post-update observation staleness:** When the rollout buffer fills on observation $S_k$, `PPO.step` runs `update` and immediately runs `perceive` and `act` on that same pre-update $S_k$ inside one summed `dt` call rather than reading a fresh observation after `update` finishes.
- **Startup before the first action on `repeat_last` environments:** When inference takes longer than one environment step (`2E` through `16E`), the first environment step occurs before the agent's initial action arrives.
  Under `jax.jit`, `AsyncEnvironment` applies action `0` until the first action arrives and repeats the latest agent action thereafter.

## Scenario 3: Semi-MDP PPO

> Then Semi-MDP PPO is doing some sensible things.
> Like aligning perception with the obs_ready flag, and acting probably asap, then the update can run.
> The low level loop will send None's and when act_ready sends the most recent action.

`SemiMDPPPO` in `src/algs/ppo/ppo_semi_mdp.py` subclasses `PPO` and adds tick-level scheduling plus Semi-MDP credit assignment.
Perception starts only on `obs_ready`, `act` runs immediately after `perceive` using the pre-update parameters so a fresh action is ready before `learn` blocks, and the low-level loop sends `None` on every tick except `act_ready`, where it sends `latest_action`.
While `SemiMDPPPO` is busy across $\Delta$ environment steps, rewards accumulate as $\sum_{k=0}^{\Delta - 1} \gamma^k r_{t+k+1}$ (stopping if the episode terminates), and GAE discounts bootstrap values and advantage traces by $\gamma^{\Delta}$.

```python
reward, done = 0.0, False
info = {
    "obs_ready": True,
    "act_ready": (1 + env.step_duration) % env.ticks_per_step == 0,
}

for _ in range(total_ticks):
    agent, latest_action, step_info = agent.step(obs, reward, done, info)
    action = latest_action if (info["act_ready"] and step_info["has_action"]) else None
    obs, env, reward, done, info = env.step(action)
```

<img src="imgs/semi_mdp_ppo_timeline.svg" alt="Scenario 3: Semi-MDP PPO aligning perception with obs_ready and sending None until act_ready" width="100%">

### Points to Decide

- **Resuming after `Learn` finishes between environment steps:** `SemiMDPPPO` starts `perceive` strictly on `obs_ready`, so when `Learn` finishes at tick `32` between environment steps, the agent waits for the next `obs_ready` at tick `35` rather than immediately perceiving observation $S_6$ from tick `30`.
- **Action sent on `act_ready` during a long update:** Sending `latest_action` on every `act_ready` repeats the agent's pre-update action across the update, matching `default_action="repeat_last"` on CartPole.
  If you want environments with an explicit no-op `default_action` to execute no-op once the update blocks new perception, then the loop should send `latest_action` only once per completed decision and `None` thereafter.

## Scenario 4: PPO Observing When the Update Will Happen

> Would you be able to setup and run update observing as well please?

`ObserveUpdatePPO` in `src/algs/ppo/ppo_observe_update.py` subclasses `SemiMDPPPO` and overrides only `init` and `_format_obs`.
Before `perceive` encodes each observation, `_format_obs` appends $\lceil \log_2 K \rceil$ binary rollout-index bits plus a single pre-update indicator bit that turns on (`1`) for the decision immediately preceding `Learn`, letting the policy choose an action prepared to repeat across the blocking update.

```python
class ObserveUpdatePPO(SemiMDPPPO):
    def _format_obs(self, obs: jax.Array) -> jax.Array:
        buffer_index = self.cursor % jnp.int32(self.rollout_steps)
        num_bits = max(1, (self.rollout_steps - 1).bit_length())
        index_bits = ((buffer_index >> jnp.arange(num_bits, dtype=jnp.int32)) & 1).astype(jnp.float32)
        update_flag = ((self.cursor > 0) & (buffer_index == 0) & (jnp.int32(self.learn_ticks) > 0)).astype(
            jnp.float32
        )[None]
        return jnp.concatenate((jnp.asarray(obs, dtype=jnp.float32).reshape(-1), index_bits, update_flag))
```

<img src="imgs/observe_update_ppo_timeline.svg" alt="Scenario 4: Update-observing PPO appending rollout-index bits and pre-update flag" width="100%">

### Points to Decide

- **Binary counter bits versus scalar countdown trace:** `ObserveUpdatePPO` and the Figure 6 caption in `paper/main.tex` append $\lceil \log_2 K \rceil$ binary counter bits plus the pre-update bit, whereas the Section 3.5 body text in `paper/main.tex` describes a scalar timer decaying by $1 / K$ per step plus the pre-update bit.

## Speed-Ratio Sweep on CartPole-v1

We evaluated all four methods across rational inference-to-environment speed ratios from `16A` to `16E` on `CartPole-v1` (`32` seeds per ratio, one million environment steps per run, wrapped with `LogWrapper` inside `AsyncEnvironment` so logged returns measure true environment performance).
Off-the-shelf `PPO` degraded in both directions away from `4A`: in the fast-agent regime (`16A` through `6A`), ignoring `obs_ready` and `act_ready` filled the rollout buffer with repeated stale transitions and unexecuted actions, while in the update-delayed and slow-agent regimes (`3A` through `16E`), blocking `dt` calls dropped intermediate observations and rewards.
`SemiMDPPPO` matched the `Sync` baseline from `16A` through `4A` and lifted `3A` return by aligning perception with `obs_ready`, sending `None` until `act_ready`, and discounting accumulated rewards and GAE bootstraps across multi-step durations.
`ObserveUpdatePPO` extended near-synchronous return across `3A` and `2A` and raised `1.5A` return by observing when the blocking update was about to repeat its chosen action.

<img src="imgs/update_observing_ppo.svg" alt="Speed-ratio sweep comparing Sync PPO, PPO, Semi-MDP PPO, and PPO observing when the update will happen on CartPole-v1" width="100%">

### Points to Decide

- **Reward attribution when inference exceeds one environment step (`2E` through `16E`):** When `perceive_ticks + act_ticks` spans multiple environment steps, steps occurring before `act` finishes execute the previous action while `SemiMDPPPO` currently attributes rewards across the decision interval `[obs_ready, next_idle_obs_ready]` to the newly computed action.
  If you want `SemiMDPPPO` to attribute pre-`act` rewards to the previous action that was still held in the environment, then the reward boundary should shift from `obs_ready` to `act` completion.
