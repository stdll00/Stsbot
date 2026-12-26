# 公開情報で探索を始める条件の比較手順

[判定に戻る](ironclad.md#次の確定攻撃を探索開始の条件に加える)

リポジトリ直下から `uv run --locked python` で実行する。転移版が敗れた最後の戦闘を確定するため、元の終了階を使う。戦闘内では各ターンで最初の `COMBAT_TURN` を順に調べる。発動時点までの行動だけを再生して探索に渡す。同じ開始位置では3条件とも同じ探索をするので、再計算結果を共有する。

`WIN` は通常の戦闘勝利、`VICTORY` は心臓撃破。両者を合計したものが戦闘勝利数。出力の `early` は元の死亡より2ターン以上前、`prior` は直前、`last` は死亡ターン、`none` は発動なし。条件名が2つの行は、順に対応した戦闘勝敗の組を表す。

```python
from collections import Counter
import csv
import gzip
import json
import numpy as np
from stsbot.a20 import review as rv
from stsbot.a20.turn import PatternSearch

base = "experiments/ironclad/losses/"
with open(base + "losses.csv", encoding="utf-8") as f:
    selected = {int(r["index"]): r for r in csv.DictReader(f)
                if r["last_win"] and r["prior_win"] and r["last"] != "Colosseum Nobs"}
assert len(selected) == 711
game = rv.Runs(1, 2026)
plan = rv.TurnSearch(game, width=8, depth=10)
forecast = PatternSearch(game)
s, f = plan.s, forecast.fields
totals = Counter()
with gzip.open(base + "records.jsonl.gz", "rt") as stream:
    for r in map(json.loads, stream):
        if r["index"] not in selected:
            continue
        old = selected[r["index"]]
        obs = rv.heart.trace_ironclad(r, game.schema, ["intents"])
        st, moves = obs["scalars"], obs["intents"]
        idx = np.flatnonzero((st[:, s["floor"]] == r["floor"]) &
                             (st[:, s["decision_kind"]] == plan.combat))
        steps = idx[np.r_[True, np.diff(st[idx, s["turn"]]) != 0]]
        assert len(steps) >= 2
        attacks = forecast.attacks(obs)
        dmg = (attacks * moves[:, :, f["dmg"]] * moves[:, :, f["hits"]]).sum(axis=1)
        now = np.maximum(st[:, s["incoming_max"]] - st[:, s["block"]], 0)
        results = {}
        cache = {}
        for label, rule in [
            ("now", now >= st[:, s["hp"]]),
            ("next", (dmg > 0) & (now + dmg >= st[:, s["hp"]])),
            ("either", now + dmg >= st[:, s["hp"]]),
        ]:
            fired = steps[rule[steps]]
            won = False
            when = "none"
            if len(fired):
                i = int(fired[0])
                when = "early" if i < steps[-2] else "prior" if i == steps[-2] else "last"
                ep = rv.EnvEpisode(rv.CONFIG, r["game_seed"])
                for a in r["actions"][:i]:
                    ep.step(a)
                if i not in cache:
                    cache[i] = rv.branch(game, ep, r, i, label, plan)
                result = cache[i]
                won = result["won"]
                totals[label, result["result"]] += 1
                if when != "early":
                    assert won == bool(int(old[when + "_win"]))
            totals[label, when, won] += 1
            if old["prior_win"] == "1" and old["last_win"] == "0":
                totals[label, "prior-only", when, won] += 1
            results[label] = won
        for a, b in [("now", "next"), ("now", "either"), ("next", "either")]:
            totals[a, b, results[a], results[b]] += 1
print(totals)
```
