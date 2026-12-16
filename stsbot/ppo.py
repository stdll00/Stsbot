"""Small CPU PPO trainer for vectorized starter-deck battles."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .combat import ACTIONS, Combat


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    updates: int = 128
    envs: int = 128
    horizon: int = 32
    reward: str = "hp"


class Policy(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()

        def network(outputs):
            return nn.Sequential(
                nn.Linear(inputs, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, outputs),
            )

        self.inputs = inputs
        self.actor = network(len(ACTIONS))
        self.critic = network(1)

    def distribution(self, features, legal):
        logits = self.actor(features).masked_fill(~legal, -torch.inf)
        return Categorical(logits=logits)

    def value(self, features):
        return self.critic(features).squeeze(-1)

    def save(self, path: Path, config: TrainConfig):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"inputs": self.inputs, "config": asdict(config), "weights": self.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path: Path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(data["inputs"])
        model.load_state_dict(data["weights"])
        return model.eval()


def advantages(rewards, dones, values, bootstrap, gae_lambda=0.95):
    """Undiscounted (gamma=1) GAE. No value or advantage crosses an autoreset."""
    result = torch.empty_like(rewards)
    running = 0.0
    next_value = bootstrap
    for t in reversed(range(len(rewards))):
        running = rewards[t] - values[t] + (~dones[t]) * (next_value + gae_lambda * running)
        result[t] = running
        next_value = values[t]
    return result


@dataclass
class Batch:
    features: torch.Tensor
    legal: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


@torch.no_grad()
def rollout(env: Combat, model: Policy, config: TrainConfig):
    shape = (config.horizon, config.envs)
    features = torch.empty(*shape, model.inputs)
    legal = torch.empty(*shape, len(ACTIONS), dtype=torch.bool)
    actions = torch.empty(shape, dtype=torch.long)
    log_probs = torch.empty(shape)
    values = torch.empty(shape)
    rewards = torch.empty(shape)
    dones = torch.empty(shape, dtype=torch.bool)
    wins = total_hp = 0

    for t in range(config.horizon):
        features[t] = torch.from_numpy(env.state.features())
        legal[t] = torch.from_numpy(env.state.legal)
        dist = model.distribution(features[t], legal[t])
        actions[t] = dist.sample()
        log_probs[t] = dist.log_prob(actions[t])
        values[t] = model.value(features[t])

        step = env.step(actions[t].numpy())
        rewards[t] = torch.from_numpy(step.reward(hp_weight=float(config.reward == "hp")))
        dones[t] = torch.from_numpy(step.done)
        wins += int(step.won.sum())
        total_hp += int(step.final_hp[step.done].sum())

    bootstrap = model.value(torch.from_numpy(env.state.features()))
    adv = advantages(rewards, dones, values, bootstrap)
    batch = Batch(
        features.flatten(0, 1),
        legal.flatten(0, 1),
        actions.flatten(),
        log_probs.flatten(),
        ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)).flatten(),
        (adv + values).flatten(),
    )
    return batch, int(dones.sum()), wins, total_hp


def update(model: Policy, optimizer, batch: Batch):
    for _ in range(4):
        for idx in torch.randperm(len(batch.actions)).split(512):
            x = batch.features[idx]
            dist = model.distribution(x, batch.legal[idx])
            ratio = (dist.log_prob(batch.actions[idx]) - batch.log_probs[idx]).exp()
            adv = batch.advantages[idx]
            gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            value_loss = (model.value(x) - batch.returns[idx]).square().mean()
            loss = -gain + 0.5 * value_loss - 0.005 * dist.entropy().mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def train(config: TrainConfig) -> Policy:
    torch.manual_seed(config.seed)
    env = Combat(config.envs, config.seed)
    model = Policy(env.state.features().shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print("update,decisions,finished,wins,mean_hp", flush=True)
    for i in range(1, config.updates + 1):
        batch, finished, wins, hp = rollout(env, model, config)
        update(model, optimizer, batch)
        mean_hp = f"{hp / finished:.3f}" if finished else ""
        print(f"{i},{i * len(batch.actions)},{finished},{wins},{mean_hp}", flush=True)
    return model.eval()
