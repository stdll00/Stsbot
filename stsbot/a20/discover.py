"""Mine card-order preferences on one set of runs, then test on disjoint runs."""

import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np
from sts_env import eval_seed, layout, replay_games, vocab_names

from . import heart
from .characters import PROFILES
from .environment import CONFIG, Runs, config_for
from .student import LAYOUT
from .teacher import prepare

CARD_NAMES = vocab_names()["card"]


@dataclass(frozen=True, order=True)
class Pair:
    act: int
    incoming: bool
    left: str
    right: str


@dataclass
class Choice:
    step: int
    left: int
    right: int
    chose_left: bool


def card_name(card, schema, names):
    name = names[card[schema.col("cards", "card_id")] - 1]
    return name + "+" if card[schema.col("cards", "upgrades")] else name


def opportunities(record, schema, starters):
    """First eligible choice per pair, context and run, conditional on starting with either."""
    actions = np.asarray(record["actions"], dtype=np.int32)
    n = len(actions)
    obs = schema.alloc_rows(n, tables=["mask", "scalars", "cards", "monsters"])
    info = replay_games(
        config_for(record["character"]),
        [record["game_seed"]],
        actions,
        [0, n],
        None,
        obs,
        num_threads=1,
    )
    if info["status"][0] or not info["terminated"][0]:
        raise ValueError("Could not replay the full run")

    initial = set() if starters else set(obs["cards"][0, :, schema.col("cards", "card_id")])
    seen = {}
    for i, a in enumerate(actions):
        if layout.PLAY_BASE <= a < layout.USE_POTION_BASE:
            row = {key: v[i] for key, v in obs.items()}
            for key, choice in pairs(row, int(a), i, schema, initial):
                seen.setdefault(key, choice)
    return seen


def pairs(obs, action, i, schema, initial):
    """Compare only same-turn first cards with one target and visible intent."""
    state = obs["scalars"]
    if (
        not layout.PLAY_BASE <= action < layout.USE_POTION_BASE
        or state[schema.col("scalars", "cards_played_this_turn")]
        or state[schema.col("scalars", "runic_dome")]
        or obs["monsters"][:, schema.col("monsters", "card_targetable")].sum() != 1
    ):
        return
    act = int(state[schema.col("scalars", "act")])
    incoming = bool(
        state[schema.col("scalars", "incoming_max")] > state[schema.col("scalars", "block")]
    )
    id_col = schema.col("cards", "card_id")
    names = CARD_NAMES

    def card(a):
        return obs["cards"][LAYOUT["src_row"][a]]

    if card(action)[id_col] in initial:
        return
    selected = card_name(card(action), schema, names)
    cards = {selected: action}
    for a in (
        np.flatnonzero(obs["mask"][layout.PLAY_BASE : layout.USE_POTION_BASE]) + layout.PLAY_BASE
    ):
        row = card(a)
        if row[id_col] not in initial:
            cards.setdefault(card_name(row, schema, names), int(a))
    for other in cards:
        if other != selected:
            left, right = sorted((selected, other))
            yield (
                Pair(act, incoming, left, right),
                Choice(i, cards[left], cards[right], left == selected),
            )


def group(records, starters=False):
    schema = Runs(1, 0, character=records[0]["character"]).schema
    groups = defaultdict(dict)
    for r in records:
        for key, choice in opportunities(r, schema, starters).items():
            groups[key][r["index"]] = choice
    return groups


def candidates(groups, minimum, limit):
    found = []
    for pair, examples in groups.items():
        n = len(examples)
        left = sum(e.chose_left for e in examples.values())
        support = max(left, n - left)
        if n >= minimum and support / n >= 0.7:
            found.append((n, support, pair, left > n - left))
    return sorted(found, key=lambda r: (-r[0], -r[1], r[2]))[:limit]


def continue_fight(record, step, first, other):
    """Replay the prefix, change one decision, and let the same policy finish the fight."""
    game = Runs(1, record["seed"], [record["game_seed"]], record["character"])
    schema = game.schema
    policy = heart.for_game(game, record.get("strategy", "none"))
    for a in record["actions"][:step]:
        if game.step([a])["terminated"][0]:
            raise ValueError("Game ended before the intervention")
    turn = schema.col("scalars", "turn")
    screen = schema.col("scalars", "decision_kind")
    first_turn = game.observe()["scalars"][0, turn]
    followup = False
    potions = lost = 0
    names = vocab_names()["card"]
    for t in range(step, CONFIG["decision_cap"]):
        obs = {k: v[0] for k, v in game.observe().items()}
        a = first if t == step else policy(obs, int(obs["scalars"][screen]))
        if not obs["mask"][a]:
            raise ValueError("Illegal intervention")
        if obs["scalars"][turn] == first_turn and layout.PLAY_BASE <= a < layout.USE_POTION_BASE:
            row = obs["cards"][LAYOUT["src_row"][a]]
            followup |= card_name(row, schema, names) == other
        out = game.step([a])
        events = out["events"][0]
        lost += int(events[schema.col("events", "hp_lost")])
        potions += int(events[schema.col("events", "potions_used")])
        won = int(events[schema.col("events", "combat_won")])
        done = out["terminated"][0]
        if won or done or events[schema.col("events", "escaped")]:
            hp = (
                game.result(0)["hp"]
                if done
                else int(out["scalars"][0, schema.col("scalars", "hp")])
            )
            return {
                "hp": hp,
                "lost": lost,
                "potions": potions,
                "won": won,
                "followup": int(followup),
            }
    raise RuntimeError("Intervention exceeded the decision limit")


def compare(job):
    rank, record, pair, choice, left = job
    results = {"rank": rank, "index": record["index"], "step": choice.step}
    for label, use_left in (("preferred", left), ("alternative", not left)):
        action, other = (choice.left, pair.right) if use_left else (choice.right, pair.left)
        result = continue_fight(record, choice.step, action, other)
        results.update({f"{label}_{k}": v for k, v in result.items()})
        results[f"{label}_action"] = action
    return results


def paired_stats(rows):
    if not rows:
        return {}

    def diff(name):
        return np.array([r[f"preferred_{name}"] - r[f"alternative_{name}"] for r in rows])

    delta = diff("hp")
    better, worse = int((delta > 0).sum()), int((delta < 0).sum())
    n = better + worse
    # Two-sided exact sign test, excluding ties. Exploratory, no correction for multiple pairs.
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2**n)
    # Each pair contributes at most one observation per run in a condition.
    # Resample paired HP differences so the two branches always stay together.
    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)])
    lower, upper = np.percentile(means, [2.5, 97.5])
    return {
        "better": better,
        "tied": len(rows) - n,
        "worse": worse,
        "mean_hp_delta": round(float(delta.mean()), 3),
        "hp_ci_low": round(float(lower), 3),
        "hp_ci_high": round(float(upper), 3),
        "median_hp_delta": float(np.median(delta)),
        "extra_wins": int(diff("won").sum()),
        "extra_potions": int(diff("potions").sum()),
        "followups": sum(r["preferred_followup"] for r in rows),
        "sign_p": round(p, 5),
    }


def write_table(path, rows):
    with path.open("w", newline="") as f:
        fields = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def discover(paths, output, minimum, limit, starters, model, root, workers):
    records = heart.read_records(paths, model=model)
    if len(records) < 2:
        raise ValueError("Discovery and confirmation need at least two runs")
    char = records[0]["character"]
    base = PROFILES[char].directory(Path("runs/a20"))
    output = output or base / "discovery"
    root = root or base / "teacher"
    split = len(records) // 2
    selected = candidates(group(records[:split], starters), minimum, limit)
    if not selected:
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.md").write_text(
            "条件を満たす初手候補が見つかりませんでした。\n", encoding="utf-8"
        )
        print("No pairs met the requested support")
        return
    validation = group(records[split:], starters)
    by_index = {r["index"]: r for r in records[split:]}
    rows, jobs = [], []
    for rank, (n, support, pair, left) in enumerate(selected, 1):
        examples = validation[pair]
        preferred, alternative = (pair.left, pair.right) if left else (pair.right, pair.left)
        rows.append(
            {
                "rank": rank,
                "act": pair.act,
                "incoming": pair.incoming,
                "preferred": preferred,
                "alternative": alternative,
                "discovery": support,
                "discovery_n": n,
                "confirmation": sum(c.chose_left == left for c in examples.values()),
                "confirmation_n": len(examples),
            }
        )
        jobs.extend((rank, by_index[i], pair, c, left) for i, c in examples.items())
    output.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} candidates, {len(jobs)} held-out decisions", flush=True)
    if model and jobs:
        if heart.is_transfer(model, char):
            prepare(root, char)
        with ProcessPoolExecutor(
            max_workers=workers, initializer=heart._init, initargs=(root, model, char)
        ) as pool:
            trials = list(pool.map(compare, jobs))
        write_table(output / "trials.csv", trials)
        for row in rows:
            row.update(paired_stats([t for t in trials if t["rank"] == row["rank"]]))
    write_table(output / "preferences.csv", rows)
    report = [
        f"## {char} の初手候補",
        "",
        f"前半 {split} ランで抽出し、後半 {len(records) - split} ランで検証。敵が 1 体で両方をプレイでき、どちらかを最初に使ったターンが対象。各条件で 1 ランにつき最初の 1 件を数える。",
        "",
        "被弾予告は、敵の予告ダメージが現在のブロックを上回る場合。HP 差は初手候補を選んだときの戦闘終了 HP から、比較対象を選んだときの値を引いた平均。少数の実験から得た仮説を含む。",
        "",
        "|Act|被弾予告|初手候補|比較対象|前半の選択|後半の選択|HP 差|改善 / 同値 / 悪化|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        gap = f"{r['mean_hp_delta']:+.2f}" if "mean_hp_delta" in r else "未比較"
        counts = f"{r['better']} / {r['tied']} / {r['worse']}" if "better" in r else "—"
        report.append(
            f"|{r['act']}|{'あり' if r['incoming'] else 'なし'}|{r['preferred']}|{r['alternative']}|"
            f"{r['discovery']}/{r['discovery_n']}|{r['confirmation']}/{r['confirmation_n']}|{gap}|{counts}|"
        )
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(output / "report.md")


def probe(job):
    seed, index, char, act, first, other = job
    game_seed = int(eval_seed(seed, index))
    record = {
        "seed": seed,
        "index": index,
        "character": char,
        "game_seed": game_seed,
        "actions": [],
    }
    game = Runs(1, seed, [game_seed], char)
    schema = game.schema
    kinds = schema.col("scalars", "decision_kind")
    found = {}
    for t in range(CONFIG["decision_cap"]):
        obs = {k: v[0] for k, v in game.observe().items()}
        s = obs["scalars"]
        current = s[schema.col("scalars", "act")]
        if current > act:
            break
        action = heart.select(obs, int(s[kinds]))
        if current == act:
            for pair, choice in pairs(obs, action, t, schema, set()):
                if {pair.left, pair.right} == {first, other} and pair.incoming not in found:
                    found[pair.incoming] = (pair, choice, int(s[schema.col("scalars", "floor")]))
        record["actions"].append(action)
        if len(found) == 2 or game.step([action])["terminated"][0]:
            break
    results = []
    for threat, (pair, choice, floor) in found.items():
        row = compare((int(threat), record, pair, choice, pair.left == first))
        row.update(
            seed=seed,
            floor=floor,
            incoming=threat,
            first=first,
            other=other,
            chose_first=choice.chose_left == (pair.left == first),
        )
        results.append(row)
    return results


def confirm(model, root, char, act, first, other, seed, start, episodes, workers, output):
    known = set(CARD_NAMES) | {name + "+" for name in CARD_NAMES}
    if first == other or not {first, other} <= known:
        raise ValueError("Choose two different card IDs, with optional + for upgraded cards")
    if heart.is_transfer(model, char):
        prepare(root, char)
    jobs = [(seed, i, char, act, first, other) for i in range(start, start + episodes)]
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=heart._init, initargs=(root, model, char)
    ) as pool:
        for count, results in enumerate(pool.map(probe, jobs), 1):
            trials.extend(results)
            if count % 25 == 0:
                print(f"{count}/{episodes} runs, {len(trials)} pairs", flush=True)
    if trials:
        write_table(output / "trials.csv", trials)
    summary = []
    for flag in (False, True):
        rows = [r for r in trials if r["incoming"] == flag]
        result = dict(
            character=char,
            act=act,
            incoming=flag,
            first=first,
            other=other,
            seed=seed,
            start=start,
            episodes=episodes,
            selected=sum(r["chose_first"] for r in rows),
            eligible=len(rows),
            **paired_stats(rows),
        )
        summary.append(result)
        print(result, flush=True)
    write_table(output / "confirmation.csv", summary)
