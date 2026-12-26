import numpy as np
import pytest
import torch
from sts_env import vocab_names

from scripts.model_versions import MODELS
from stsbot.a20.environment import Runs
from stsbot.a20.ooc import CARDS, RELICS, Distilled, Screens, inputs
from stsbot.a20.student import Student
from stsbot.a20.tactics import SOURCE, VERB


def offers():
    game = Runs(4, 9, character="silent")
    screens = Screens(game.schema)
    obs = game.observe()
    obs["scalars"][:, screens.s["decision_kind"]] = [
        *screens.kinds,
        game.schema.code("decision_kind", "NEOW"),
    ]
    mask = obs["mask"]
    select = np.flatnonzero(VERB == "SELECT_CARD")[:2]
    choose = np.flatnonzero(VERB == "CHOOSE_OPTION")[:3]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    mask[:3] = 0
    mask[0, select] = 1
    mask[0, skip] = 1
    mask[1:3, choose] = 1
    mask[2, skip] = 1
    obs["cards"][0, SOURCE[select], 0] = [9, 16]
    obs["cards"][0, SOURCE[select], 4] = [0, 1]
    obs["options"][1, SOURCE[choose], 1] = [1, 2, 6]
    obs["options"][2, SOURCE[choose], 1] = [7, 12, 16]
    return game, screens, obs


def test_teacher_candidates_align_with_engine_and_ignore_boss_skip():
    _, screens, obs = offers()
    samples = [screens.sample(obs, i) for i in range(3)]
    assert samples[0][2:4] == ([9, 16, 0], [0, 1, 0])
    assert samples[1][2] == [CARDS + RELICS + j for j in range(3)]
    assert samples[2][2] == [CARDS + j for j in (7, 12, 16)]
    assert all("SKIP" not in VERB[sample[1]] for sample in samples[1:])
    obs["mask"][0, np.flatnonzero(VERB == "USE_POTION")[0]] = 1
    obs["options"][1, SOURCE[samples[1][1][0]], 1] = (
        vocab_names()["campfire_option"].index("DigOption") + 1
    )
    assert screens.sample(obs, 0) is None
    assert screens.sample(obs, 1) is None


def test_confidence_gate_and_padding_leave_other_decisions_intact():
    game, screens, obs = offers()
    net = Distilled()
    select = net.bind(lambda o: o["mask"], game.schema)
    original = obs["mask"].copy()
    net.margin.fill_(2)
    assert np.array_equal(select(obs), original)
    net.margin.fill_(0)
    chosen = select(obs)
    assert np.all(chosen[:3].sum(1) == 1)
    assert np.array_equal(chosen[3], original[3])
    assert np.all(chosen <= original)
    assert np.array_equal(original, obs["mask"])
    obs["mask"][0, np.flatnonzero(VERB == "SKIP")] = 0
    data = inputs([screens.sample(obs, i) for i in range(3)])
    assert net(*data)[0, 2].item() == -1e9


@pytest.mark.parametrize("character", ["silent", "defect", "watcher"])
def test_distilled_roundtrip_preserves_base(tmp_path, character):
    model = Student.load(MODELS[character], character)
    assert model.ooc is None
    before = model.state_dict()
    model.ooc = Distilled()
    path = tmp_path / "candidate.npz"
    model.save(path)
    saved = Student.load(path, character)
    assert all(torch.equal(v, saved.state_dict()[k]) for k, v in before.items())
    assert torch.equal(saved.ooc.emb.weight, model.ooc.emb.weight)
    game = Runs(2, 9, character=character)
    x = saved.encoder(game.schema)(game.observe())
    assert torch.isfinite(saved(x)[0]).all()
