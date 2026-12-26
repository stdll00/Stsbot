"""Public card-reward alternatives for matched survival and deck training."""

from collections import Counter

import numpy as np
import torch

from .heart_patterns import evaluate, rank
from .pattern_distance import gaps, progress
from .tactics import CARDS, RELICS, SOURCE, VERB


def completions(hero, parts, size):
    """Count distinct combinations. An isolated component cannot earn a completion."""
    if hero == "silent":
        return {
            "images": parts["image"] >= 12,
            "repeat": parts["poison"] >= 16,
            "discard": parts["discard"] >= 12,
            "covered": parts["cover"] > 0 and (parts["image"] > 0 or parts["poison"] > 0),
        }
    if hero == "watcher":
        return {"cycle": size <= 22 and bool(parts.get("calm")), "guard": bool(parts.get("cycle"))}
    focus = parts["focus"] > 0
    return {
        "focus": focus,
        "capacity": bool(parts["capacity"]),
        "echo": focus and bool(parts["echo"]),
    }


class PatternOffers:
    def __init__(self, schema, hero):
        self.hero = hero
        self.deck = schema.code("loc", "DECK")
        self.reward = schema.code("decision_kind", "CARD_REWARD")
        self.map = schema.code("decision_kind", "MAP")
        self.s = {c.name: c.offset for c in schema["scalars"].columns}

    def inventory(self, obs, i):
        cards = obs["cards"][i]
        counts = Counter()
        for c in cards[cards[:, 1] == self.deck]:
            counts[CARDS[c[0]] + ("+" if c[4] else "")] += int(c[3])
        state = obs["scalars"][i]
        if (
            state[self.s["obs_overflow"]]
            or not counts
            or sum(counts.values()) != state[self.s["deck_size"]]
        ):
            return None
        return counts, [RELICS[r[0]] for r in obs["relics"][i] if r[0]]

    def eligible(self, obs):
        state = obs["scalars"]
        floor = state[:, self.s["floor"]]
        return (state[:, self.s["decision_kind"]] == self.reward) & (floor >= 5) & (floor < 50)

    def reward_options(self, obs, i, prior):
        legal = np.flatnonzero(obs["mask"][i])
        if len(legal) < 2 or prior not in legal:
            return None
        options = {}
        for a in legal:
            if VERB[a] == "SKIP":
                options[int(a)] = ""
            elif VERB[a] == "SELECT_CARD":
                c = obs["cards"][i, SOURCE[a]]
                options[int(a)] = CARDS[c[0]] + ("+" if c[4] else "")
            else:
                return None
        inventory = self.inventory(obs, i)
        if not inventory or "" not in options.values():
            return None
        return *inventory, options

    def proposal(self, obs, i, prior, *, planning=False):
        reward = self.reward_options(obs, i, prior)
        if reward is None:
            return None
        deck, relics, options = reward
        ranked = rank(self.hero, deck, relics, [name for name in options.values() if name])
        if planning:
            before = gaps(self.hero, deck, relics)
            for option in ranked:
                after = deck.copy()
                if option["card"]:
                    after[option["card"]] += 1
                option.update(progress(before, gaps(self.hero, after, relics)))
            ranked.sort(key=lambda r: r["gain"] + r["credit"], reverse=True)
        old = next(r for r in ranked if r["card"] == options[prior])
        best = ranked[0]
        gain = best["gain"] - old["gain"]
        extra = best.get("credit", 0) - old.get("credit", 0)
        if gain + extra <= 0 or not best["card"]:
            return None
        state = obs["scalars"][i]
        parts = evaluate(self.hero, deck, relics)

        def complete(option):
            after = {
                k: parts.get(k, 0) + option["changes"].get(k, 0)
                for k in parts.keys() | option["changes"].keys()
            }
            return sum(
                completions(self.hero, after, sum(deck.values()) + bool(option["card"])).values()
            )

        return {
            **(
                {"plan": best["plan"], "missing": best["missing"], "extra": extra}
                if planning
                else {}
            ),
            "complete": complete(best) > complete(old),
            "action": next(a for a, name in options.items() if name == best["card"]),
            "old": old["card"],
            "new": best["card"],
            "gain": gain,
            "changes": {
                k: best["changes"].get(k, 0) - old["changes"].get(k, 0)
                for k in parts.keys() | best["changes"].keys() | old["changes"].keys()
            },
            "points": sum(parts.values()),
            "size": sum(deck.values()),
            **{k: int(state[self.s[k]]) for k in ("floor", "act", "hp", "max_hp")},
        }


def features(p):
    """Use only differences and context known when the reward screen opens."""
    hp = p["hp"] / p["max_hp"] - 0.5
    size = (p["size"] - 20) / 12
    act = p["act"]
    new = p["new"].removesuffix("+")
    old = p["old"].removesuffix("+")
    x = {
        "bias": 1.0,
        "hp": hp,
        "size": size,
        "points": p["points"] / 20,
        "gain": min(p["gain"], 10) / 5,
        "upgrade": float(p["new"].endswith("+")),
        f"act:{act}": 1.0,
        f"add:{new}": 1.0,
        f"give_up:{old}": 1.0,
        f"act:{act}:{new}": 0.6,
        f"hp:{new}": hp,
        f"size:{new}": size,
    }
    for key, diff in p["changes"].items():
        if diff:
            x[f"delta:{key}"] = diff / 5
    if "missing" in p:
        x[f"plan:{p['plan']}"] = 1.0
        x[f"missing:{p['missing']}"] = 1.0
        x["extra"] = p["extra"] / 3
        x["floor"] = p["floor"] / 50
        x[f"act_gap:{act}:{p['missing']}"] = 1.0
    return x


def accepts(policy, proposal):
    if "reach" in policy and not 16 <= proposal["floor"] < 50:
        return False
    if policy.get("finish_only") and (proposal["floor"] < 16 or not proposal["complete"]):
        return False
    x = features(proposal)

    def predict(key):
        return sum(v * policy[key].get(k, 0.0) for k, v in x.items())

    if "reach" in policy:
        if predict("reach") < policy["min_reach"]:
            return False
        survival = predict("survival")
        maximum = min(10, proposal["gain"] + proposal["extra"])
        credit = max(0, min(maximum, predict("credit")))
        weight = policy["weights"][int(proposal["floor"] >= 33)]
        if proposal["gain"] <= 0 and proposal["floor"] < policy.get("prepare_from", 0):
            weight = policy["early_weight"]
        return survival >= policy["minimum"] and survival + weight * credit > policy["margin"]
    return predict("survival") >= policy["minimum"] and predict("reward") > policy["margin"]


def bind(model, encode, schema):
    """Apply optional card choices after the base guide."""
    offers = PatternOffers(schema, model.character)
    silent = model.pattern_policy.get("silent_engines")
    if silent is not None:
        from .silent_engines import SilentEngines, accept

        engines = SilentEngines(offers, schema)

    @torch.no_grad()
    def choose(obs):
        eligible = offers.eligible(obs)
        if silent is not None:
            eligible |= engines.upgrades(obs)
        if "reach" in model.pattern_policy:
            eligible &= obs["scalars"][:, offers.s["floor"]] >= 16
        idx = np.flatnonzero(eligible & (obs["mask"].sum(1) > 1))
        if not len(idx):
            return encode(obs)
        subset = {k: v[idx] for k, v in obs.items()}
        x = encode(subset)
        device = model.embedding.weight.device
        logits = model(type(x)(*(v.to(device) for v in x)))[0]
        prior = x.engine_actions(logits.argmax(1).cpu())
        mask = None
        for i, action in zip(idx, prior, strict=True):
            p = None
            if obs["scalars"][i, offers.s["decision_kind"]] == offers.reward:
                p = offers.proposal(obs, i, action, planning="reach" in model.pattern_policy)
            if p and accepts(model.pattern_policy, p):
                chosen = p["action"]
            else:
                chosen = action
            if silent is not None:
                s = engines.propose(obs, i, action, chosen)
                if s and accept(silent, s):
                    chosen = s["action"]
            if "hits" in model.pattern_policy:
                from .watcher_hits import accept_hits, propose_hits

                h = propose_hits(offers, obs, i, chosen)
                if h and accept_hits(model.pattern_policy["hits"], h):
                    chosen = h["action"]
            if chosen != action:
                if mask is None:
                    mask = obs["mask"].copy()
                mask[i] = 0
                mask[i, chosen] = 1
        return encode(dict(obs, mask=mask) if mask is not None else obs)

    return choose
