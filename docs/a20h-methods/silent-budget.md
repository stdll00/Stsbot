# サイレントの心臓戦で探索量を切り分ける手順

[判定に戻る](silent.md#心臓戦の山札数と探索ターンを別々に増やす)

リポジトリ直下で次の例を `uv run --locked python` で実行する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。出力は1条件以上で勝った index と、設定順の勝敗フラグ。最後の行が設定と撃破合計。保存された v1.7 と v1.8 は再推論した全手と照合する。

```python
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scripts import double_final as d
from scripts.model_versions import trial_release

hero = "silent"
source = Path("experiments/browser-v1.8/prior.jsonl.gz")
rows = [r for r in d.read_rows(source) if r["hero"] == hero]
assert len(rows) == len({int(r["seed"]) for r in rows}) == 37
schema = d.Runs(1, 0, character=hero).schema
version = trial_release(d.check_versions(), hero)
budgets = [(2, 1), (4, 1), (2, 2), (4, 2)]
results = []
with TemporaryDirectory() as tmp:
    out = Path(tmp)
    d.bundle_students(out)
    load = runpy.run_path(str(out / "policy.py"))["load_policy"]
    for r in rows:
        seed = int(r["seed"])
        a, b = r["actions"]
        obs = schema.alloc_rows(len(a), tables=["scalars", "mask"])
        replay = d.replay_games(d.config_for(hero), [seed], np.asarray(a, np.int32),
                                [0, len(a)], None, obs, num_threads=1)
        assert not replay["status"][0] and replay["terminated"][0]
        at = np.flatnonzero(obs["scalars"][:, schema.col("scalars", "floor")] == 56)[0]
        line = []
        for trials, turns in budgets:
            version["search"]["final"] = {"first": 56, "trials": trials, "turns": turns}
            stats, moves = d.play(seed, version, out, load, hero, prefix=a[:at], start_floor=56)
            assert not stats["illegal_actions"]
            actions = [m for _, m in moves]
            if (trials, turns) == (2, 1):
                assert actions == a
            if (trials, turns) == (4, 2):
                assert actions == (b or a)
            line.append(int(stats["heart_killed"]))
        results.append(line)
        if any(line):
            print(r["index"], line)
print(budgets, np.sum(results, axis=0))
```
