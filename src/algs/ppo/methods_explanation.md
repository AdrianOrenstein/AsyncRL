# PPO Methods Across Synchronised and Asynchronous Settings

A PPO implementation was run on the usual synchronised setting.
The implementation is in `src/algs/ppo/ppo.py`, and the `AsyncEnvironment` was set to its defaults of `ticks_per_step=1` and `step_duration=0`.
The algorithm's `Perceive`, `Act`, and `Learn` execute instantly.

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

## When PPO is run on the asynchronous setting.

Before we were able to run PPO on the async setting we needed to come up with some sensible delays caused by its `Perceive`, `Act`, and `Update` functions.
One option would be to measure the wallclock time on some standard hardware device to find the relative delays for each function.
However, XLA's fused kernel count can also be used as a proxy.

<img src="imgs/ppo_kernel_vs_wallclock.svg" alt="XLA fused kernel counts versus GPU wall-clock time across perceive, act, and learn" width="100%">

Using the delay of `Perceive is 1 dt`, `Act is 1 dt`, and `Update as 26 dt`, we run the same PPO algorithm in the async setting using the following as a single-threaded blocking algorithm:
```python
delays, raw_kernels = agent.estimate_delays(obs)
agent = PPO.init(cartpole.num_actions, obs, agent_rng_key, **delays)

agent, action, step_info = agent.step(obs)
for _ in range(total_steps):
    obs, env, reward, done, info = env.step(action, dt=step_info["dt"])
    agent, action, step_info = agent.step(obs, reward, done, info)
```

<img src="imgs/async_ppo_dt_blocking.svg" alt="Scenario 2: Off-the-shelf PPO summing dt without obs_ready or act_ready" width="100%">

**Failure Modes Observed**

We observe a few problems with taking synchronous algorithms to the async setting.

In the async setting, buffers can be out of date, and the environment may only listen to actions on certain intervals. 
For convenience, the agent receives knowledge on when a new observation has been given as `obs_ready` flag set in `info`. 
<!-- Notes: 1) as the environment does not change the feedback this is equivalent to scaling up the reward. So these additional rewards could be disregarded (set to zero) and gamma set to 1 during these transitions. 2) These transitions could be viewed as un-monitored states. 3) we've created an augmented MDP, not changing the optimal policy. 4) cumulants could be used to anticipate when the next `obs_ready` and `act_ready` signal could be indicated. The replay buffer is being filled with -->

An `act_ready` flag indicates when the environment is ready to accept an action.
The environment stores the action received and will replay it is the `repeat action` is sent. 
TODO: We don't want to assume the environment only receives the action playd on `act_ready` as this would be unreasonably punishing. The act_ready can just be used to signal the deadline prior to stepping
<!-- Notes: Transitions between these act_ready steps could be temporally abstracted.  -->

The replay buffer is being filled with transitions that are longer than the agent's usual perception and action frequency.

Data is dropped when the `dt` spans environment steps, not recording transitions that actually happen. 

The agent can act using a stale observation when inference completes before `obs_ready`, sending an old action.
As `PPO.step` is not implemented to use `obs_ready` and `act_ready`, `Perception` and `Action` are triggered using old data instead of waiting for a new observation.

After an update, the previous state and action were computed prior to the update, causing a long transition. 
When a transition fills the rollout buffer on observation $S_k$, `PPO.step` runs `Learn` and then immediately runs `Perceive` and `Act` on that same pre-update $S_k$ inside one summed `dt` call instead of perceiving the post-update environment state.
Appropriate discounting should be performed in `PPO.update` instead of bootstrapping with $\gamma$.

<!-- Note: Semi-MDP methods account for this by discounting according to the dt between consecutive actions selected by the agent. -->

In safety critical settings where the agent needs to observe and act in a timely manner, the `default_action=noop` action may be set to prevent a delayed agent from acting without observing. 
The algorithm could read a `act_ready` flag to time its computation on the right tick, or have a lower-level policy wait for the interval and dispatch the action then.


### Points to Decide

On the first step of an async environment, the agent could be planning and incur an initial delay. 
Outside `jax.jit`, `AsyncEnvironment` raises `ValueError` when `default_action="repeat_last"` steps before any action arrives, whereas under `jax.jit` it currently applies action `0` until the first action arrives.
We need to define better behavior for environments without a default action, so we should just require a default action.
  

## Semi-MDP PPO

Semi-MDPs were introduced to handle environments with continous, variable time between actions taken by the agent.
The number of ticks between agent decisions are recorded so that the return target is adjusted according to an n-step update, where n is the number of ticks. 
We include this baseline to illustrate that there are many more issues presented in the async setting than proper temporal discounting.

The agent stores when observations occur and their "wallclock time" in ticks. 
This is used to discount according to ticks. 
<!-- Note: this doesn't account for the agent's discount factor not aligning with the environment's objective..  -->

```python
@struct.dataclass
class SemiMDPPPO(PPO):
    @classmethod
    def _buffer_prototype(cls, flat_obs: jax.Array) -> dict[str, jax.Array]:
        return {**super()._buffer_prototype(flat_obs), "duration": jnp.float32(1.0)}

    def _discounts(self, batch: dict[str, jax.Array]) -> jax.Array:
        return jnp.float32(self.gamma) ** batch["duration"].astype(jnp.float32)
```

<img src="imgs/semi_mdp_ppo_timeline.svg" alt="Scenario 3: Pure Semi-MDP PPO discounting multi-step transitions without async tick logic" width="100%">

## Scenario 4: Async PPO

`AsyncPPO` in `src/algs/ppo/ppo_async.py` subclasses `SemiMDPPPO` and adds the low-level asynchronous controller.

Data is not discarded, rewards are accumulated and an n-step reward is used to discount. 

After an update, the agent immediately gets the most recent observation and selects an action. 
If a new observation occurs during this timeframe, perception is invoked again to use that information.
Perception and action are only cancelled after the update to prevent a fast environment from cancelling all work done by the agent.

What are the other issues that are addressed? 


<img src="imgs/async_ppo_timeline.svg" alt="Scenario 4: Async PPO with obs_ready alignment, discounted reward accumulation, and smart post-update recovery" width="100%">

## Scenario 5: Async PPO Observing the Update

`AsyncPPOObservingUpdate` in `src/algs/ppo/ppo_observe_update.py` subclasses `AsyncPPO` and appends $\lceil \log_2 K \rceil$ binary rollout-counter bits plus a single pre-update indicator bit (`1` on the decision immediately preceding `Learn`), giving the policy and value network inputs that distinguish normal rollout steps from the pre-update step whose chosen action repeats across `Learn`.

```python
@struct.dataclass
class AsyncPPOObservingUpdate(AsyncPPO):
    def _format_obs(self, obs: jax.Array) -> jax.Array:
        buffer_index = self.cursor % jnp.int32(self.rollout_steps)
        num_bits = max(1, (self.rollout_steps - 1).bit_length())
        index_bits = ((buffer_index >> jnp.arange(num_bits, dtype=jnp.int32)) & 1).astype(jnp.float32)
        update_flag = (
            (self.cursor > 0) & (buffer_index == 0) & (~self.update_done_for_cursor) & (jnp.int32(self.learn_ticks) > 0)
        ).astype(jnp.float32)[None]
        return jnp.concatenate((jnp.asarray(obs, dtype=jnp.float32).reshape(-1), index_bits, update_flag))
```

<img src="imgs/observe_update_ppo_timeline.svg" alt="Scenario 5: Async PPO Observing the Update with binary counter bits and pre-update indicator" width="100%">

The two three-minute side-by-side rollout videos below (`4,500` environment steps at `25` frames per second on `CartPole-v1` at `1.5A` under `1 : 1 : 26`, median seed `1` after one million training steps) show how update observability changes online control around each orange nine-step `Learn` freeze.
In the first comparison against `PPO`, `Async PPO Observing the Update` tilts the pole toward the opposite side right before each orange `Learn` window and selects the counter-pushing action so repeating that single action across `Learn` arcs the pole smoothly through zero degrees without crossing the twelve-degree boundary, whereas `PPO` enters `Learn` blind and falls past twelve degrees.

<video controls width="100%" src="imgs/ppo_vs_observe_update_1_5a.mp4"></video>

In the second comparison against `Semi-MDP PPO`, temporal discounting by elapsed ticks without an asynchronous controller or update features still enters each nine-step `Learn` window blind and repeatedly crosses twelve degrees.

<video controls width="100%" src="imgs/semi_mdp_vs_observe_update_1_5a.mp4"></video>

## Runtime Critic Diagnostics

Evaluating the critic at inference time (`agent.value(obs)`) across `32` trained seeds on `CartPole-v1` (`1 : 1 : 26`) tests whether online temporal-difference error $|\delta_t|$ and realized value error $|V(S_t) - G_t|$ expose each asynchronous failure mode before and after each algorithmic fix.

<img src="imgs/update_attribution_timeline.svg" alt="Unaligned versus aligned multi-step reward attribution across Learn in Async PPO" width="100%">

When the agent runs faster than the environment, `PPO` steps without checking `obs_ready` and records repeated rewards in the rollout buffer.
Because `PPO` computes bootstrap targets from the repeated rewards, `PPO` showed low online temporal-difference error while overestimating true discounted return.
`Semi-MDP PPO` discounts by elapsed ticks between decisions rather than environment steps, so `Semi-MDP PPO` also accumulated large value error at high agent speeds.

`Async PPO` waits for `obs_ready` and accumulates discounted rewards across busy ticks.
Aligning perception with `obs_ready` reduced `Async PPO` value error to the synchronous baseline whenever an update finished within one environment step.

Once an update spans multiple environment steps, `PPO` and `Semi-MDP PPO` drop intermediate transitions during `Learn`.
Both blocking methods produced large value error once updates crossed environment steps.
`Async PPO` attributes all discounted rewards accumulated during `Learn` to the pre-update transition and refreshes stale actions after `Learn` finishes.

Across sixty-four decisions before and after the update at `2A`, `Async PPO` kept online temporal-difference error low on normal steps, yet online temporal-difference error spiked on the update step.
The update-step spike occurs because the value network receives identical observation features on normal steps and on the pre-update step.
Appending the binary rollout counter and pre-update bit in `Async PPO Observing the Update` cut the update-step spike and lowered value error across multi-step update speeds.

<img src="imgs/ppo_runtime_critic_diagnostics.svg" alt="Online temporal-difference error across sixty-four decisions before and after the update at 2A, and value error across speed ratios" width="100%">

## Rollout Counter Feature Comparison

To represent the update schedule in `Async PPO Observing the Update`, we compared counting down toward the update against counting up from zero, each with and without an explicit pre-update bit.
Without the pre-update bit, the first hidden layer must isolate the pre-update step from a combination of binary counter bits, whereas the pre-update bit marks the final step before `Learn` directly.

<img src="imgs/ppo_counter_features_illustration.svg" alt="Countdown versus countup binary rollout-counter features with the explicit pre-update bit" width="100%">

On `CartPole-v1`, adding the pre-update bit raised return for both counting directions once updates spanned multiple environment steps.
Counting down with the pre-update bit achieved higher return than counting up across the multi-step update regime.

<img src="imgs/ppo_counter_feature_comparison.svg" alt="Comparison of counting up versus counting down with and without the pre-update bit across speed ratios" width="100%">

## Speed-Ratio Sweeps and Update-Cost Sensitivity on CartPole-v1

We swept all five PPO methods across inference-to-environment speed ratios from `16A` to `16E` on `CartPole-v1`.
Under the fused-kernel delay ratio `1 : 1 : 26`, both `PPO` and `Semi-MDP PPO` lost return whenever the agent speed differed from the environment speed.
Discounting by elapsed ticks in `Semi-MDP PPO` therefore does not resolve asynchronous delays without an asynchronous controller.

`Async PPO` matched synchronous return across fast-agent speeds down to `Learning Synced`, where the entire update finishes within one environment step.
Once the environment stepped during `Learn`, `Async PPO` lost return while `Async PPO Observing the Update` sustained high return into faster environments.

<img src="imgs/update_observing_ppo.svg" alt="Speed-ratio sweep at 1:1:26 comparing Sync PPO, PPO, Semi-MDP PPO, Async PPO, and Async PPO Observing the Update on CartPole-v1" width="100%">

Reducing the update duration to `1 : 1 : 8` shifted the `Learning Synced` boundary toward faster environments for both asynchronous controllers.
`Async PPO Observing the Update` maintained near-synchronous return through `Inference Synced` and outperformed `Async PPO` once updates crossed environment steps.

<img src="imgs/update_observing_ppo_1_1_8.svg" alt="Speed-ratio sweep at 1:1:8 comparing Sync PPO, PPO, Semi-MDP PPO, Async PPO, and Async PPO Observing the Update on CartPole-v1" width="100%">

Sweeping update duration from zero ticks to twenty-six ticks maps how update cost shapes return across all speed ratios.
Across every update cost, `Async PPO` held synchronous return up to the `Learning Synced` boundary, and `Async PPO Observing the Update` extended high return past `Learning Synced` into the multi-step update regime.

<img src="imgs/ppo_update_cost_sensitivity.svg" alt="Two-dimensional update-cost sensitivity heatmaps across PPO, Semi-MDP PPO, Async PPO, and Async PPO Observing the Update on CartPole-v1" width="100%">
