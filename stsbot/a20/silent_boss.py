"""Opt-in boss trials for the live and historical Silent browser policies."""

from copy import deepcopy


def boss_release(release, acts=(2, 3)):
    """Make a private search configuration. Leave other fights' budgets untouched."""
    if not set(acts) <= {2, 3}:
        raise ValueError("Expected Act 2 or Act 3")
    candidate = deepcopy(release)
    search = candidate["search"]
    if 2 in acts:
        # The assisted release does not normally load or use the City evaluator.
        city = search.get("city") or {"trials": 2, "turns": 2, "minimum": 0.005, "threshold": 0.9}
        search["city"] = dict(city, retry=True)
    if 3 in acts:
        search["singleBoss"] = {"trials": search["trials"], "turns": 1}
    return candidate


def make_boss(game, policy, acts=(2, 3)):
    """Tag actual searches for the experiment after loading the configured policy."""
    schema = game.schema
    floor = schema.col("scalars", "floor")

    def predict(obs):
        answer = policy(obs)
        search = answer.get("search", {})
        if "trials" not in search:
            return answer
        if 2 in acts and obs["scalars"][floor] == 33:
            act = 2
        elif 3 in acts and search.get("singleBoss"):
            act = 3
        else:
            return answer
        return {**answer, "search": {**search, "silent_boss": act}}

    return predict
