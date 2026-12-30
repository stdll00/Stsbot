import numpy as np
import pytest

from scripts.heart_learning import action_transfer as transfer
from scripts.heart_learning import fit


def example(seed, *gaps):
    return {"seed": str(seed), "pairs": [[1, {"gap": gap}] for gap in gaps]}


def test_variants_stay_together_and_ties_get_half_credit(monkeypatch):
    target = [example(0, -1)] * 20 + [example(1, 0)] + [example(i, 1) for i in range(2, 5)]
    seen = []

    def train(rows, *args):
        seen.append({r["seed"] for r in rows})
        return {"gap": 1.0}, {}

    monkeypatch.setattr(fit, "fit_actions", train)
    result = transfer.assess(target, [example(6, 1)], include_target=True)
    assert result["strict"] == 0.6 and result["ties"] == 0.2 and result["accuracy"] == 0.7
    assert all("6" in seeds and len(seeds) == 5 for seeds in seen)
    assert all(sum(str(i) not in group for group in seen) == 1 for i in range(5))
    seen.clear()
    transfer.assess(target, [example(6, 1)], include_target=False)
    assert seen == [{"6"}]
    with pytest.raises(ValueError, match="disjoint"):
        transfer.assess(target, [example(0, 1)], include_target=False)


def test_counterfactuals_use_paired_synthetic_draws_only(monkeypatch):
    visits = []

    class Branch:
        def __init__(self, key=None):
            self.key = key

        def copy(self):
            return Branch(self.key)

        def determinize(self, key):
            self.key = key

        def step(self, action):
            assert self.key is not None
            visits.append((self.key, action))
            self.action = action
            return action == 8

        def observation(self):
            return {"scalars": np.zeros((1, 70)), "action": self.action}

    def components(obs):
        return (np.full((1, len(transfer.UNITS)), obs["action"]),)

    monkeypatch.setattr(transfer, "components", components)
    state = Branch()
    delta = transfer.consequences(state, 1, 3, 1)
    assert delta["next/hp"] == pytest.approx(0.2)
    assert len(visits) == 2 * transfer.WORLDS
    assert len({k for k, _ in visits}) == transfer.WORLDS
    assert [k for k, _ in visits[::2]] == [k for k, _ in visits[1::2]]
    assert transfer.consequences(state, 1, 8, 1) == {}
    assert state.key is None


def test_action_and_simulated_features_can_be_compared_separately():
    rows = [{"seed": "a", "pairs": [(1, {"action": 2}, {"next/hp": 1})]}]
    assert transfer.project(rows, "next")[0]["pairs"] == [[1, {"next/hp": 1}]]
    assert transfer.project(rows, "action")[0]["pairs"] == [[1, {"action": 2}]]
    assert transfer.project(rows, "both")[0]["pairs"] == [[1, {"action": 2, "next/hp": 1}]]
