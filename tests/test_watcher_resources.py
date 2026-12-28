import json

import numpy as np
import pytest

from scripts import verify_watcher_resources as audit
from scripts import watcher_lines as study
from scripts import watcher_resources as search
from scripts.verify_watcher_guided import suffix
from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_fresh import PLAN
from scripts.watcher_guided import jobs as guided_jobs
from scripts.watcher_misses import first_difference
from scripts.watcher_witness import catalog, guided_catalog, include_fresh_search, statuses
from stsbot.a20.rescue import INVINCIBLE
from stsbot.a20.review import V


@pytest.mark.parametrize("fresh", [False, True])
def test_only_unresolved_guided_paths_with_at_most_100_hp_left(fresh):
    root = PLAN.parent if fresh else DATA
    guided = records(root / "guided.jsonl.gz")
    expected = {}
    for key, row in guided.items():
        low = min([row["low"], *(r["improved"] for r in row["rounds"] if "improved" in r)])
        if not row["actions"] and low <= 100:
            expected[key] = low
    rows = records(root / "resources.jsonl.gz")
    assert len(rows) == 10
    assert {k: row["low"] for k, row in rows.items()} == expected
    report = audit.verify(root, fresh)
    assert report == json.loads((root / "resources.json").read_text(encoding="utf8"))
    old = json.loads((root / "guided.json").read_text(encoding="utf8"))["groups"]["all"]
    group = report["groups"]["all"]
    wins = {k for k, r in rows.items() if r["actions"]}
    assert set(report["new"]) == wins
    assert group["open"] == old["open"] - len(wins)
    assert group["death"] == old["death"]
    if fresh:
        from scripts.watcher_fresh_single import lookup

        panel = lookup()
        for stage in ("late", "revisit", "midturn", "guided"):
            panel = include_fresh_search(panel, root, stage)
        assert all(panel[2][k] == "open" for k in rows)
        _, updated, states = include_fresh_search(panel, root, "resources")
        assert len(updated) == group["win"]
    else:
        updated = catalog()
        assert updated.keys() - guided_catalog().keys() == wins
        assert len(updated) == group["wins"]
        states = statuses(updated)
    assert all(states[k] == ("win" if k in wins else "open") for k in rows)
    assert all(updated[k]["resources"] == rows[k]["actions"] for k in wins)
    assert not study.game.env.pool_live


@pytest.fixture(scope="module")
def archive():
    study.setup()
    return {job[1]["seed"]: job for job in search.jobs()}, records(DATA / "resources.jsonl.gz")


def test_earlier_choice_avoids_a_proven_loss_on_the_guided_path(archive):
    key = "7959190593377266078"
    jobs, rows = archive
    job, row = jobs[key], rows[key]
    assert job[-1] == 9
    old = next(j for j in guided_jobs() if j[1]["seed"] == key)
    loss = suffix(old, records(DATA / "guided.jsonl.gz")[key], 23)
    assert loss["suffix"]["status"] == "death"
    assert loss["suffix"]["leaves"] == 14153
    assert first_difference(job[2], row["actions"]) == 1
    assert audit.check(job, row)[0] == 28
    assert study.game.result(0)["hp"] == 1
    assert (len(row["actions"]), row["attempts"][-1][4]) == (30, 6)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.check(job, dict(row, actions=[]))
    with pytest.raises(ValueError, match="forced"):
        audit.check(job, dict(row, status="death"))
    altered = [a.copy() for a in row["attempts"]]
    altered[-1][1] += 1
    with pytest.raises(ValueError, match="schedule"):
        audit.check(job, dict(row, attempts=altered))


def test_turn_end_damage_can_win_before_an_otherwise_lethal_attack(archive):
    jobs, rows = archive
    key = "8560912904925896397"
    job, row = jobs[key], rows[key]
    assert audit.check(job, row)[0] == 75
    assert study.game.result(0)["hp"] == 2
    assert row["actions"][-1] == 0
    ep = study.entrance(job[1])
    for move in row["actions"][:-1]:
        assert not ep.step(move)
    obs = ep.observation()
    sc = obs["scalars"][0]
    assert (sc[4], sc[6], sc[9], sc[67]) == (2, 12, 5, 94)
    assert obs["monsters"][0, 0, 3] == 52
    assert search.capacity(obs)[0] == 80
    assert any(p[1] == V["power"].index("OmegaPower") and p[2] == 100 for p in obs["powers"][0])
    assert ep.step(0) and ep.terminal == "VICTORY"


def test_resource_groups_distinguish_power_and_potion_reserves_from_damage_capacity():
    powers = np.zeros((4, 2, 3), dtype=np.int16)
    powers[:, 0, 1] = V["power"].index("Strength")
    powers[1, 0, 2] = 2
    powers[:, 1, 0] = 1
    powers[:, 1, 1] = INVINCIBLE
    powers[2, 1, 2] = 100
    potions = np.zeros((4, 1, 2), dtype=np.int16)
    potions[3, 0, 1] = 6
    obs = {"powers": powers, "relics": np.zeros((4, 1, 2)), "potions": potions}
    group, reserve, strength, dex, plate = search.resource_keys(obs)
    assert group[0] == group[2]
    assert len(set(group)) == 3
    assert strength.tolist() == [0, 2, 0, 0]
    assert reserve.tolist() == [0, 0, 0, 6]
    assert not dex.any() and not plate.any()
    assert search.capacity(obs).tolist() == [0, 0, 100, 0]
