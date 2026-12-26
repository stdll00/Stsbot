# 心臓戦212件で手順を再比較する方法

[判定と結果に戻る](watcher.md#かんしゃくの前に拒絶の手を出す)

リポジトリ直下に一時ファイル `retry_order.py` として保存し、`uv run --locked python retry_order.py` を実行する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。処理は保存済みのランをネオーから再生し、56階で最初に行動する直前までを共通にして両方の手順を再計算する。

[元の比較処理](../../scripts/check_order.py)に渡す最後の引数は `None` とする。入口の出典は旧版なので、その後の手が v1.16 と同じという制約は置かない。比較処理は違法手を検査する。出力は出典・件数・両版の撃破数・手順変更数と、変更例ごとのシード・最初に異なる判断番号（0始まり）・両版の勝敗・試作の終了HP。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sts_env import replay_games
from scripts import check_order as order

def entrances():
    seen = {int(s) for group in order.GROUPS for s, _ in order.entries(group)}
    schema = order.Runs(1, 0, character="watcher").schema
    for name in ("search-v1.10", "supplies-v1.11", "deck-v1.12", "boss-v1.13"):
        path = Path("experiments") / name / "rows.jsonl.gz"
        for r in order.seed_audit.read_rows(path):
            if r["hero"] != "watcher" or r["floors"][1] < 56:
                continue
            seed = int(r["seed"])
            assert seed not in seen
            seen.add(seed)
            actions = r["actions"][1] or r["actions"][0]
            n = len(actions)
            obs = schema.alloc_rows(n, tables=["scalars", "mask"])
            result = replay_games(order.config_for("watcher"), [seed],
                                  np.asarray(actions, np.int32), [0, n], None,
                                  obs, num_threads=1)
            assert not result["status"][0] and result["terminated"][0] and result["t"][0] == n
            at = np.flatnonzero(obs["scalars"][:, 3] == 56)[0]
            yield name, str(seed), actions[:at], None

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        order.bundle_students(out)
        with ProcessPoolExecutor(2, initializer=order.initialize,
                                 initargs=(out, order.releases("order"))) as pool:
            report = order.summarize(pool.map(order.compare, entrances()))
    for key, r in report.items():
        print(key, r["starts"], r["wins"], len(r["changed"]))
        for diff in r["changed"]:
            print(diff["seed"], diff["at"], diff["wins"], diff["hp"])
```
