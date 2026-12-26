# 心臓戦の介入を最初の1手に限る再現手順

[判定に戻る](ironclad.md#危険を検出した最初の一手だけ変える)

リポジトリ直下で `uv run --locked python` を使う。初回は教師ファイルを取得し、ハッシュを確認する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。

`trigger` は発動回数、`changed` は探索と元の手が異なった回数。変更したランでは `isolate` でモデルの選択を照合し、`finish` で分岐後の全手を再生する。結果が変わった行は条件名・index・判断番号・元と変更後の勝敗の順に表示される。

```python
import json
from collections import Counter
import numpy as np
from stsbot.a20 import review as rv
from stsbot.a20.turn import PatternSearch

from pathlib import Path
from stsbot.a20 import teacher
root = Path("runs/a20/teacher")
teacher.prepare(root)
rv.heart._init(root, Path("models/a20/transfer.npz"), "ironclad")
game = rv.Runs(1, 2026)
plan = rv.TurnSearch(game, width=8, depth=10)
forecast = PatternSearch(game)
s, f = plan.s, forecast.fields
counts = Counter()
with open("experiments/ironclad/records.jsonl", encoding="utf-8") as stream:
    for r in map(json.loads, stream):
        obs = rv.heart.trace_ironclad(r, game.schema, ["intents"])
        st, moves = obs["scalars"], obs["intents"]
        idx = np.flatnonzero((st[:, s["floor"]] == 56) &
                             (st[:, s["decision_kind"]] == plan.combat))
        steps = idx[np.r_[True, np.diff(st[idx, s["turn"]]) != 0]] if len(idx) else idx
        dmg = (forecast.attacks(obs) * moves[:, :, f["dmg"]] * moves[:, :, f["hits"]]).sum(axis=1)
        now = np.maximum(st[:, s["incoming_max"]] - st[:, s["block"]], 0)
        for label, risk in [("single", now + dmg)]:
            fired = steps[risk[steps] >= st[steps, s["hp"]]]
            win = r["heart_killed"]
            if len(fired):
                i = int(fired[0])
                ep = rv.EnvEpisode(rv.CONFIG, r["game_seed"])
                for a in r["actions"][:i]:
                    ep.step(a)
                rv.restore(game, ep)
                a = int(plan.plan(np.array([True]))[0])
                counts["trigger"] += 1
                if a < 0:
                    a = int(np.flatnonzero(obs["mask"][i])[0])
                if a != r["actions"][i]:
                    counts["changed"] += 1
                    trial = rv.isolate(r, i, a, label)
                    assert trial["original_reproduced"] and trial["result"] != "LIMIT"
                    q = rv.finish(r, trial)
                    win = int(q["heart_killed"])
                if win != r["heart_killed"]:
                    print(label, r["index"], i, r["heart_killed"], win)
            counts[label, r["heart_killed"], win] += 1
print(counts)
```

## 別の心臓戦294件で比べる

[294件の判定に戻る](ironclad.md#心臓戦の救済処理を一手だけの探索に替える)

上の例に `import gzip` を追加し、`with open(...)` とその次の `for r in map(...)` の2行だけを以下に置き換える。後続の `obs =` からは字下げをそのまま使う。`trigger` と `changed` のキーもそれぞれ `counts[name, "trigger"]`、`counts[name, "changed"]` にすると元の勝敗別に集計できる。

```python
for name in ("controls", "records"):
    with gzip.open(f"experiments/ironclad/losses/{name}.jsonl.gz", "rt") as stream:
        rows = [r for r in map(json.loads, stream) if r["last_encounter"] == "The Heart"]
    assert len(rows) == 147
    for r in rows:
        # ここから上の例の obs = ... 以降を続ける
        pass
```

勝敗が変わった index について [trial.csv](../../experiments/ironclad/losses/trial.csv) の `original` を反転し、それ以外は元の値を維持する。この列と `rescue` を同じ index で比べると、救済方法間の獲得と喪失を数えられる。

## DAgger版での追試

[重みを替えたときの判定](ironclad.md#一手だけの介入を別の重みでも共用する)には、最初の100件用の例に `import gzip` を追加し、`models/a20/transfer.npz` を `models/a20/dagger.npz` に替える。入力の `with open(...)` 行だけを次に替え、行動を照合する重みと記録の組をそろえる。

```python
with gzip.open("experiments/ironclad/comparison/dagger100.jsonl.gz", "rt", encoding="utf-8") as stream:
    # この中で最初の例の for r in map(json.loads, stream): 以下を実行する
    pass
```
