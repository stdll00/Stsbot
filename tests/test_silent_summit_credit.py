from types import SimpleNamespace

import pytest
import torch

from scripts.silent_credit_eval import ROOT
from scripts.silent_summit import read
from scripts.silent_summit_credit import attribute, fit, score, summarize


def test_change_budget_is_learned_in_order_and_stops_at_the_last_change():
    cases = [
        {"wins": [0, 1, 0], "steps": [[7, 1, "A", "B"], [9, 2, "A", "potion/C"]]},
        {"wins": [0, 1], "steps": [[3, 1, "A", "B"]]},
    ]
    assert fit(cases)["cap"] == 1
    assert score(cases, 1)["gain"] == 2
    assert score(cases, 32)["gain"] == score(cases, None)["gain"] == 1
    assert score(cases, 32)["changes"] == 3
    assert summarize(cases) == {
        "B": {"changes": 2, "gain": 2, "loss": 0},
        "USE_POTION": {"changes": 1, "gain": 0, "loss": 1},
    }
    assert fit([{"wins": [1, 1]}])["cap"] == 0


def test_real_counterfactual_attribution_keeps_reversals():
    before = read(ROOT / "screen/rest_draft-681211-256.jsonl.gz")[80]
    after = read(ROOT.parent / "silent-summit/finisher.jsonl.gz")[80]
    args = SimpleNamespace(seed=2026, batch=3, device="cpu")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cases = attribute(args, [before], [after])
        assert cases[0]["wins"] == [0, 0, 0, 1, 0]
        assert cases[0]["steps"][2] == [909, 9, "Shiv", "Eviscerate"]
        assert cases[0]["steps"][3] == [923, 12, "Blade Dance", "Dagger Spray"]
        wrong = {**before, "actions": [0]}
        with pytest.raises(ValueError, match="first intervention"):
            attribute(args, [wrong], [after])
    finally:
        torch.set_num_threads(threads)
