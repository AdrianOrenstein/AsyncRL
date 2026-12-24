# PPO

Suppose we collect a batch of 32 samples.
The agent update is a lot of work: it performs a batched forward pass, loss calculation, then a gradient calculation, and weight update using a batch of data.
Using PPO as an example, lets define these functions and consider their impact on processing time.

<details>
<summary>Full PPO implementation</summary>

```python
from flax import linen as nn
from flax import struct
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax


class ActorCritic(nn.Module):
    action_dim: int

    def setup(self):
        self.encoder = nn.Sequential([nn.Dense(64), nn.tanh, nn.Dense(64), nn.tanh])
        self.actor = nn.Dense(self.action_dim)
        self.critic = nn.Dense(1)

    def construct_features(self, obs: jax.Array) -> jax.Array:
        return self.encoder(obs)

    def policy(self, features: jax.Array) -> jax.Array:
        return self.actor(features)

    def value_estimate(self, features: jax.Array) -> jax.Array:
        return self.critic(features).squeeze(-1)

    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        features = self.construct_features(obs)
        return self.policy(features), self.value_estimate(features)


@struct.dataclass
class PPO(Agent):
    architecture: ActorCritic = struct.field(pytree_node=False)
    train_state: TrainState

    @classmethod
    def init(cls, action_dim: int, obs: jax.Array, rng_key: jax.Array) -> "PPO":
        next_rng_key, init_rng_key = jax.random.split(rng_key)
        architecture = ActorCritic(action_dim=action_dim)
        train_state = TrainState.create(
            apply_fn=architecture.apply,
            params=architecture.init(init_rng_key, obs),
            tx=optax.adam(3e-4),
        )
        return cls(architecture=architecture, train_state=train_state, rng_key=next_rng_key)

    @jax.jit
    def perceive(self, obs: jax.Array) -> tuple["PPO", dict[str, jax.Array]]:
        agent_state = {"hidden_representation": self.architecture.bind(self.train_state.params).construct_features(obs)}
        return self, agent_state

    @jax.jit
    def act(self, agent_state: dict[str, jax.Array]) -> tuple["PPO", tuple[jax.Array, jax.Array]]:
        next_rng_key, act_rng_key = jax.random.split(self.rng_key)
        logits = self.architecture.bind(self.train_state.params).policy(agent_state["hidden_representation"])
        action = jax.random.categorical(act_rng_key, logits)
        return self.replace(rng_key=next_rng_key), (action, jax.nn.log_softmax(logits)[action])

    @jax.jit
    def update(self, batch, clip_eps: float = 0.2) -> "PPO":
        obs, actions, old_lp, rewards = batch

        def loss_fn(params):
            logits, values = self.architecture.bind(params)(obs)
            log_probs = jax.nn.log_softmax(logits)[jnp.arange(obs.shape[0]), actions]
            ratio = jnp.exp(log_probs - old_lp)
            adv = rewards - jax.lax.stop_gradient(values)
            policy_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
            return policy_loss + 0.25 * jnp.mean((values - rewards) ** 2)

        grads = jax.grad(loss_fn)(self.train_state.params)
        return self.replace(train_state=self.train_state.apply_gradients(grads=grads))

    @jax.jit
    def step(self, obs: jax.Array, batch=None):
        agent, agent_state = self.perceive(obs)
        if batch is not None:
            agent = agent.update(batch)
        return agent.act(agent_state)
```
</details>


Loop:
```python
dt = 0
for _ in range(40):
    # Perceive and act
    agent, agent_state = agent.perceive(obs)
    agent, action = agent.act(agent_state)
    dt += 2

    # Environment steps with the new action, reset dt
    next_obs, env, reward, done, info = env.step(action, dt=dt)
    dt = 0

    # Add transition to buffer
    buffer = add(buffer, buffer_size, obs, action, reward)
    buffer_size += 1
    obs = next_obs

    # Optionally update when the buffer is full
    if buffer_size == 32:
        agent = agent.update(buffer)
        dt += 8
        buffer = jax.tree.map(jnp.zeros_like, buffer)
        buffer_size = 0
```

![PPO batched update timeline](../../../imgs/ppo_batched_update.svg)
