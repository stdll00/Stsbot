"""Replay a full recorded A20H run and export the observations for live scoring."""

import json
from pathlib import Path

from scripts.combat_demo import RECORDS, V, card, describe, features, snapshot
from stsbot.a20 import heart
from stsbot.a20.environment import Runs


def option(schema, row):
    kind = schema.enums["option_kind"][row[0]]
    key, arg, extra, val = map(int, row[1:5])
    if kind == "REWARD":
        kind = V["reward_type"][key]
        key = extra if kind == "RELIC" else val
    if kind in ("BOSS_RELIC", "RELIC", "SHOP_RELIC"):
        name = V["relic"][key]
    elif kind in ("POTION", "SHOP_POTION"):
        name = V["potion"][key]
    elif kind == "NEOW":
        name = V["neow_type"][key]
        return {"kind": kind, "name": name, "cost": V["neow_drawback"][arg]}
    elif kind == "MAP":
        name = schema.enums["room_symbol"][val]
        return {"kind": kind, "name": name, "arg": arg, "node": int(row[10])}
    elif kind == "EVENT":
        name = V["event"][key]
        result = {"kind": kind, "name": name, "arg": arg, "params": row[3:6].tolist()}
        entity = {1: "card", 2: "potion", 3: "relic"}.get(row[6])
        if entity and row[7]:
            result["item"] = V[entity][row[7]] + ("+" if entity == "card" and row[8] else "")
        return result
    elif kind == "MATCH_SLOT":
        name = V["card"][key] + ("+" if extra else "")
    elif kind == "CAMPFIRE":
        name = V["campfire_option"][key]
    else:
        name = ""
    return {"kind": kind, "name": name, "arg": arg}


def run_state(schema, obs):
    s = obs["scalars"]
    return {
        "room": schema.enums["room_symbol"][s[36]],
        "event": V["event"][s[38]],
        "potions": [V["potion"][p[1]] for p in obs["potions"] if p[1]],
        "keys": [key for key, have in zip(("ruby", "emerald", "sapphire"), s[49:52]) if have],
    }


def export_run(out, model, bank_type):
    record = heart.read_records([RECORDS], model, seed=2026)[0]
    assert record["index"] == 12000
    game = Runs(1, record["seed"], [record["game_seed"]])
    schema = game.schema
    bank = bank_type()
    frames = []
    checks = []
    inventories = []
    maps = {}
    resolved = set()
    for i, action in enumerate(record["actions"]):
        obs = snapshot(game)
        s = obs["scalars"]
        kind = schema.enums["decision_kind"][s[0]]
        combat = bool(s[9] and obs["monsters"][:, 0].any())
        group = 0 if combat else int(heart.model.groups[s[0]])
        f = features(obs, bank)
        f.update(run_state(schema, obs))
        if kind == "MAP" and obs["options"][0, 0] == 1 and int(s[2]) not in maps:
            maps[int(s[2])] = obs["map"][:, :2].tolist()
        f.update(
            act=int(s[2]),
            floor=int(s[3]),
            gold=int(s[32]),
            hp=int(s[4]),
            max=int(s[5]),
            kind=kind,
            group=group,
            chosen=action,
        )
        if combat:
            f.update(describe(game, obs))
        else:
            f["purpose"] = schema.enums["select_purpose"][s[20]]
            inv = {
                "deck": {card(x): int(x[3]) for x in obs["cards"] if x[1] == 8},
                "relics": [V["relic"][x[0]] for x in obs["relics"] if x[0]],
            }
            if sum(inv["deck"].values()) != s[33]:
                raise ValueError(f"Bad deck on step {i}")
            if not inventories or inv != inventories[-1]:
                inventories.append(inv)
            for m in f["moves"]:
                if m["verb"] == "CHOOSE_OPTION":
                    m.update(option(schema, obs["options"][m["source"]]))
        f["inventory"] = len(inventories) - 1
        choice = next(m for m in f["moves"] if m["id"] == action)
        # A skipped open offer can still be visible at the subsequent reward exit.
        offers = [card(x) for x in obs["cards"] if x[1] == 9]
        if offers and (
            (kind == "CARD_REWARD" and (
                choice["verb"] in ("SELECT_CARD", "SKIP") or choice.get("kind") == "SINGING_BOWL"
            ))
            or (
                kind == "COMBAT_REWARD"
                and choice["verb"] == "CONFIRM"
                and f["floor"] not in resolved
            )
        ):
            f["offer"] = offers
            f["taken"] = choice["source"] - 10 if choice["verb"] == "SELECT_CARD" else -1
            if f["taken"] >= 0 and offers[f["taken"]] != choice["name"]:
                raise ValueError(f"Offer mismatch on step {i}")
            resolved.add(f["floor"])
        _ids, context, moves = heart.encoder(obs)
        net = heart.model
        weights = (context @ net.left[group].numpy()) @ net.right[group].numpy()
        checks.append((moves @ weights).tolist())
        result = game.step([action])
        events = result["events"][0]
        f["healed"] = int(events[schema.col("events", "hp_healed")])
        if combat:
            f["effect"] = {
                k: int(events[schema.col("events", k)])
                for k in (
                    "dmg_dealt",
                    "hp_lost",
                    "hp_healed",
                    "block_gained",
                    "combat_won",
                    "escaped",
                )
            }
        frames.append(f)
        if i % 200 == 0:
            print("run", i, len(bank.bank), flush=True)
    final = game.result(0)
    if not final["heart_killed"] or final["illegal_actions"] or not result["terminated"][0]:
        raise ValueError(final)
    data = {
        "frames": frames,
        "inventory": inventories,
        "hp": final["hp"],
        "max": frames[-1]["max"] + int(events[schema.col("events", "max_hp_delta")]),
        "win": True,
        "maps": maps,
        "seed": str(record["game_seed"]),
    }
    (out / "run.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    (out / "run.bin").write_bytes(b"".join(bank.bank))
    Path("runs/run-expected.json").write_text(json.dumps(checks))
    print("run", len(frames), len(bank.bank), sum("offer" in f for f in frames), flush=True)
