# 心臓戦の介入を最初の1手に限る再現手順

[転移版の判定](ironclad.md#危険を検出した最初の一手だけ変える) · [勝敗をそろえた追試](ironclad.md#心臓戦の救済処理を一手だけの探索に替える) · [DAgger版の判定](ironclad.md#一手だけの介入を別の重みでも共用する)

リポジトリ直下で `uv run --locked python` を使う。初回は教師ファイルを取得し、ハッシュを確認する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。対象を絞る場合は `sources` に必要な行だけを残す。

`fights` は心臓戦の数、`trigger` は発動回数、`changed` は探索と元の手が異なった回数。変更したランでは `isolate` でモデルの選択を照合し、`finish` で分岐後の全手を再生する。勝敗が変わった行はファイル名・index・元と変更後の勝敗の順に表示される。

```python
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
from stsbot.a20 import review as rv, teacher
from stsbot.a20.turn import PatternSearch

root = Path("runs/a20/teacher")
teacher.prepare(root)
game = rv.Runs(1, 2026)
plan = rv.TurnSearch(game, width=8, depth=10)
forecast = PatternSearch(game)
s, f = plan.s, forecast.fields

def trial(r, counts):
    obs = rv.heart.trace_ironclad(r, game.schema, ["intents"])
    st, moves = obs["scalars"], obs["intents"]
    idx = np.flatnonzero((st[:, s["floor"]] == 56) &
                         (st[:, s["decision_kind"]] == plan.combat))
    if not len(idx):
        return r["heart_killed"]
    counts["fights"] += 1
    steps = idx[np.r_[True, np.diff(st[idx, s["turn"]]) != 0]]
    dmg = (forecast.attacks(obs) * moves[:, :, f["dmg"]] * moves[:, :, f["hits"]]).sum(axis=1)
    now = np.maximum(st[:, s["incoming_max"]] - st[:, s["block"]], 0)
    fired = steps[(now + dmg)[steps] >= st[steps, s["hp"]]]
    if not len(fired):
        return r["heart_killed"]
    counts["trigger"] += 1
    i = int(fired[0])
    ep = rv.EnvEpisode(rv.CONFIG, r["game_seed"])
    for a in r["actions"][:i]:
        ep.step(a)
    rv.restore(game, ep)
    a = int(plan.plan(np.array([True]))[0])
    if a < 0:
        a = int(np.flatnonzero(obs["mask"][i])[0])
    if a == r["actions"][i]:
        return r["heart_killed"]
    counts["changed"] += 1
    branch = rv.isolate(r, i, a, "single")
    assert branch["original_reproduced"] and branch["result"] != "LIMIT"
    return int(rv.finish(r, branch)["heart_killed"])

sources = [
    ("transfer", "records.jsonl", 100),
    ("transfer", "losses/controls.jsonl.gz", 147),
    ("transfer", "losses/records.jsonl.gz", 147),
    ("dagger", "comparison/dagger100.jsonl.gz", 100),
]
for model, name, size in sources:
    rv.heart._init(root, Path(f"models/a20/{model}.npz"), "ironclad")
    opener = gzip.open if name.endswith(".gz") else open
    with opener(Path("experiments/ironclad") / name, "rt", encoding="utf-8") as stream:
        rows = [r for r in map(json.loads, stream)
                if size == 100 or r["last_encounter"] == "The Heart"]
    assert len(rows) == len({r["index"] for r in rows}) == size
    counts = Counter()
    for r in rows:
        old, new = r["heart_killed"], trial(r, counts)
        counts[old, new] += 1
        if old != new:
            print(name, r["index"], old, new)
    print(name, counts)
```

## 別の心臓戦294件で比べる

`losses/` の2ファイルが対象。勝敗が変わった index について [trial.csv](../../experiments/ironclad/losses/trial.csv) の `original` を反転し、それ以外は元の値を維持する。この列と `rescue` を同じ index で比べると、救済方法間の獲得と喪失を数えられる。

## DAgger版での追試

`sources` の最終行を使う。ゲームシードは最初の100件と同じ。重みを替えると56階に届くランも変わるため、心臓戦の件数と全100開始の成績を分けて確認する。
