import torch

from stsbot.combat import Combat
from stsbot.evaluate import evaluate
from stsbot.ppo import Policy, TrainConfig, advantages, rollout, update

torch.set_num_threads(1)


def test_advantages_stop_at_done_and_bootstrap_unfinished_fights():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    dones = torch.tensor([[False, True], [True, False], [False, True]])
    values = torch.tensor([[0.5, 0.3], [0.4, 0.7], [0.1, 0.2]])
    bootstrap = torch.tensor([4.0, 999.0])
    adv = advantages(rewards, dones, values, bootstrap, gae_lambda=1.0)
    torch.testing.assert_close(adv + values, torch.tensor([[3.0, 1.0], [2.0, 5.0], [7.0, 3.0]]))


def test_policy_assigns_zero_probability_to_illegal_actions():
    env = Combat(32, 1)
    features = torch.from_numpy(env.state.features())
    legal = torch.from_numpy(env.state.legal)
    assert (~legal).any()
    model = Policy(features.shape[1])
    dist = model.distribution(features, legal)
    assert (dist.probs[~legal] == 0).all()
    torch.testing.assert_close(dist.probs.sum(dim=1), torch.ones(32))


def test_ppo_updates_weights_and_checkpoint_replays(tmp_path):
    torch.manual_seed(41)
    config = TrainConfig(updates=1, envs=8, horizon=32)
    env = Combat(config.envs, config.seed)
    model = Policy(env.state.features().shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    before = model.actor[0].weight.clone()
    batch, finished, wins, _ = rollout(env, model, config)
    assert finished > 0 and 0 <= wins <= finished
    assert batch.legal.gather(1, batch.actions[:, None]).all()
    update(model, optimizer, batch)
    assert not torch.equal(model.actor[0].weight, before)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    path = tmp_path / "model.pt"
    model.save(path, config)
    restored = Policy.load(path)
    assert evaluate(restored, 32, 567) == evaluate(model, 32, 567)
