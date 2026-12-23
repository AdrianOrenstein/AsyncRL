# AsyncEnvironment

## Replicating the synchronised setting

Setting ticks per step to one and step duration to zero reproduces synchronous interaction, where each tick delivers an action and emits the next observation with zero idle ticks.

![Synchronous zero-duration environment step](../../imgs/step_duration_zero_sync.svg)

Setting ticks per step to two and step duration to one gives the agent one tick to deliver an action before the environment steps and leaves one idle tick during the environment step for background updates.

![Environment step duration creating an idle update slot](../../imgs/step_duration_one_idle_slot.svg)

Any combination of ticks per step and step duration that gives the agent enough ticks to act before each environment step starts replicates the synchronised setting.

![Extra agent ticks before each environment step](../../imgs/step_duration_extra_time_sync.svg)

## Exception handling

Setting ticks per step to one and step duration to one starts the first environment step at tick zero with the default action before the first agent action arrives at tick one, introducing a one-step action delay.

![Continuous one-tick environment steps with pipeline delay](../../imgs/step_duration_one_pipeline.svg)
