"""Compare public Silent Heart search against the original actor on training starts only."""

from time import perf_counter

import torch

from scripts.verify_watcher_lines import replay
from stsbot.a20 import heart
from stsbot.a20.review import restore, snapshot
from stsbot.a20.silent_heart import SCREEN, SilentHeart

from . import battles, teacher
from .files import digest
from .fit import encode


def propose(train, history):
    """Review a sparse training set after the second development extension."""
    from .research import inherited, learning_parent

    extensions = [r["round"] for r in history if "extend_dev" in r["proposal"]]
    if len(extensions) < 2 or len(history) < extensions[1] + 4:
        return None
    prior = [r for r in history if r["proposal"].get("silent_expert")]
    used = {seed for r in prior for seed in r["proposal"]["seeds"]}
    fresh = [seed for seed in train if seed not in used]
    if not fresh or (prior and (len(fresh) < 8 or not prior[-1]["discoveries"])):
        return None
    paired = sum(bool(c["wins"] and c["losses"]) for c in train.values())
    if paired >= 8:
        return None
    parent = learning_parent(history)
    base = parent["proposal"]
    return {
        "question": "Can Silent Heart search supply new training wins from the same entrances?",
        "silent_expert": True,
        "parent": parent["round"],
        **inherited(base),
        "seeds": fresh,
        "focus": base["focus"],
        "penalty": base["penalty"],
        "search": base["search"],
        "evidence": {
            "paired_fights": paired,
            "reviewed": len(used),
            "screen_samples": SCREEN,
        },
    }


@torch.inference_mode()
def observe(case):
    """No replay, outcome or training labels are passed to the specialist."""
    player = battles.battles
    game = player.game
    if game.character != "silent":
        raise ValueError("Expected Silent training cases")
    entry, _ = player.entrance(case["source"])
    restore(game, entry)
    encoder = heart.model.encoder(game.schema)
    simulated = 0

    def follow(obs):
        nonlocal simulated
        simulated += len(obs["scalars"])
        x = encoder(obs)
        scores, _ = heart.model(x)
        top = (scores >= scores.max(1, keepdim=True).values - 1e-5).int().argmax(1)
        return x.engine_actions(top)

    started = perf_counter()
    planner = SilentHeart(game, follow)
    moves = []
    checks = changes = 0
    while True:
        obs = snapshot(game)
        prior = int(player.base(obs, int(obs["scalars"][player.s["decision_kind"]])))
        plan = planner.plan(obs, prior)
        action = prior if plan is None else int(plan["pick"])
        if not obs["mask"][action] or game.env.pool_live:
            raise ValueError("Invalid specialist action")
        checks += int(plan is not None)
        changes += int(action != prior)
        moves.append(action)
        if game.step([action])["terminated"][0]:
            break
    return {
        "input": digest(case["source"]),
        "moves": moves,
        "win": bool(game.result(0)["heart_killed"]),
        "calls": len(moves),
        "checks": checks,
        "changes": changes,
        "nodes": planner.nodes,
        "screen": planner.screen,
        "simulated_calls": simulated,
        "seconds": round(perf_counter() - started, 6),
    }


def outcomes(case, expert):
    """Both regressions and newly discovered wins provide a matched contrast."""
    prior = case["reference"]
    if prior["stats"]["win"] == expert["win"] or expert["moves"] in case["wins"].values():
        return {}, []
    if expert["win"]:
        return {"recorded": expert["moves"]}, [prior["moves"]]
    return {"public": prior["moves"]}, [expert["moves"]]


def check_play(case, expert):
    source = case["source"]
    if (
        expert["input"] != digest(source)
        or expert["calls"] != len(expert["moves"])
        or not 0 <= expert["changes"] <= expert["checks"] <= expert["calls"]
        or min(expert["nodes"], expert["simulated_calls"], expert["seconds"]) < 0
        or (expert["screen"] is not None and not 0 <= expert["screen"] <= SCREEN)
    ):
        raise ValueError("Different Silent training entry or invalid cost")
    player = battles.battles
    entry, _ = player.entrance(source)
    win, _ = replay(player.game, entry, expert["moves"], "Silent training specialist")
    if bool(win) is not expert["win"]:
        raise ValueError("Different Silent training outcome")
    return entry


def teach(job):
    case, expert = job
    entry = check_play(case, expert)
    started = perf_counter()
    wins, losses = outcomes(case, expert)
    single = None
    if "recorded" in wins:
        # After one changed action, continue with the same public actor as the loss.
        single = teacher.handoff(battles.battles, entry, losses[0], wins["recorded"], None)
    labels, pairs = teacher.labels(entry, wins, losses)
    row = {
        "seed": case["source"]["seed"],
        "method": "silent specialist",
        "expert": expert,
        "wins": wins,
        "losses": losses,
        "single": single,
        "labels": labels,
        "seconds": round(expert["seconds"] + perf_counter() - started, 6),
    }
    return encode((row, pairs))


def verify(job):
    case, row, reinfer = job
    expert = row["expert"]
    check_play(case, expert)
    if row["method"] != "silent specialist" or (row["wins"], row["losses"]) != outcomes(
        case, expert
    ):
        raise ValueError("Different Silent teaching contrast")
    if reinfer:
        actual = observe(case)
        if any(actual[k] != v for k, v in expert.items() if k != "seconds"):
            raise ValueError("Different Silent specialist inference")
    return row["seed"]
