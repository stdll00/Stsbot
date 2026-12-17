"""On-policy CPU PPO with KL regularization towards the frozen imitation policy."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.distributions import Categorical, kl_divergence

from ..ppo import advantages
from .characters import DEFAULT
from .environment import Runs
from .student import Choices, Encoder, Student


def reward(step, schema):
    events = torch.from_numpy(step["events"]).float()

    def event(name):
        return events[:, schema.col("events", name)]

    terminal = torch.from_numpy(step["terminated"]).bool()
    heart = (
        torch.from_numpy(step["ep_stats"][:, schema.col("ep_stats", "heart_killed")]).bool()
        & terminal
    )
    hp = (event("hp_healed") - event("hp_lost")) / 80
    progress = 0.05 * (event("floor_delta") + event("combat_won")) + 0.5 * event("boss_won")
    return hp + progress + 5.0 * heart - (terminal & ~heart).float()


@dataclass
class Rollout:
    x: Choices
    picks: torch.Tensor
    old_logp: torch.Tensor
    advantage: torch.Tensor
    returns: torch.Tensor


@torch.no_grad()
def rollout(games, encode, model, envs, horizon):
    values, rewards, logp = torch.empty(3, horizon, envs)
    dones = torch.empty(horizon, envs, dtype=torch.bool)
    picks = torch.empty(horizon, envs, dtype=torch.long)
    states = []
    floors = []
    hearts = 0
    for t in range(horizon):
        x = encode(games.observe())
        states.append(x)
        logits, values[t] = model(x)
        dist = Categorical(logits=logits)
        picks[t] = dist.sample()
        logp[t] = dist.log_prob(picks[t])
        step = games.step(x.engine_actions(picks[t]))
        rewards[t] = reward(step, games.schema)
        dones[t] = torch.from_numpy(step["terminated"])
        for i in step["terminated"].nonzero()[0]:
            result = games.result(i)
            floors.append(result["floor"])
            hearts += result["heart_killed"]
    _, bootstrap = model(encode(games.observe()))
    adv = advantages(rewards, dones, values, bootstrap, gae_lambda=0.97)
    normalized = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    batch = Rollout(
        Choices.cat(states),
        picks.flatten(),
        logp.flatten(),
        normalized.flatten(),
        (adv + values).flatten(),
    )
    return batch, floors, hearts


def update(batch, model, anchor, optimizer):
    for _ in range(3):
        for idx in torch.randperm(len(batch.picks)).split(512):
            x = batch.x.take(idx)
            logits, value = model(x)
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(batch.picks[idx]) - batch.old_logp[idx]).exp()
            adv = batch.advantage[idx]
            objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            penalty = 0
            if anchor is not None:
                reference = Categorical(logits=anchor(x)[0])
                penalty = 0.04 * kl_divergence(dist, reference)
            loss = (
                -objective
                + 0.5 * (value - batch.returns[idx]).square()
                + penalty
                - 0.003 * dist.entropy()
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def tune(path, output, seed, updates, envs, horizon, character=DEFAULT):
    torch.manual_seed(seed)
    games = Runs(envs, seed, character=character)
    if path is None:
        encode = Encoder(games.schema, character)
        x = encode(games.observe())
        model = Student(x.state.size(1), x.moves.size(2), character)
        anchor = None
    else:
        model = Student.load(path, character).train()
        encode = model.encoder(games.schema)
        anchor = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    print("update,decisions,finished,mean_floor,hearts", flush=True)
    for i in range(1, updates + 1):
        batch, floors, hearts = rollout(games, encode, model, envs, horizon)
        update(batch, model, anchor, optimizer)
        mean = f"{sum(floors) / len(floors):.2f}" if floors else ""
        print(f"{i},{i * envs * horizon},{len(floors)},{mean},{hearts}", flush=True)
    model.save(output)
    return model.eval()
