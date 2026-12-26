# ディフェクトのボス連戦を4条件で比べる手順

[結果に戻る](defect.md#ボス連戦の後半だけを先読みする)

リポジトリ直下で次の例を `uv run --locked python` で実行する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。`confirm` を切り替えて2回実行する。

[既存の再計算処理](../../scripts/double_final.py)を使い、フロアごとに v1.7 と v1.9 の判断を切り替える。出力は先読みする階、目標（57は撃破フラグ）、達成数、元ファイルの左側からの獲得数と喪失数。**左側は最初の6,144件では v1.7、別の2,048件では v1.9**。比較表には3列目の達成数を使った。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts import double_final as d

hero = "defect"
confirm = False  # True で別の2,048開始
source = "confirm.jsonl.gz" if confirm else "rows.jsonl.gz"
rows = [r for r in d.read_rows(d.ROOT / source) if r["hero"] == hero]
assert len(rows) == len({int(r["seed"]) for r in rows}) == (2048 if confirm else 6144)
if confirm:
    targets = [r for r in rows if r["floors"][0] >= 50]
    assert len(targets) == 46
else:
    targets = [r for r in rows if max(r["floors"]) >= 51]
    assert len(targets) == 33
info = d.check_versions()
base = info["models"][hero]
both = d.double_release(info, hero)

with TemporaryDirectory() as tmp:
    out = Path(tmp)
    d.bundle_students(out)
    d.init(out, {hero: both})
    load = d.load_policy

    def split(meta, name, directory, **kw):
        normal = load(meta, name, directory, **{**kw, "search": base["search"]})
        search = load(meta, name, directory, **kw)
        floor = meta["columns"]["scalars"].index("floor")
        return lambda obs: (search if obs["scalars"][floor] in active else normal)(obs)

    d.load_policy = split
    for active in ((), (50,), (51,), (50, 51)):
        trials = [d.continue_run((r, 50)) for r in targets]
        d.replay(trials, shared_until={hero: 50})
        for row, trial in zip(targets, trials, strict=True):
            if confirm:
                if active == (50, 51):
                    assert row["actions"][0] == (trial["actions"][1] or trial["actions"][0])
                continue
            i = int(50 in active)
            assert (row["floors"][i] >= 51) == (trial["floors"][1] >= 51)
            if active in ((), (50, 51)):
                saved = row["actions"][i] or row["actions"][0]
                assert saved == (trial["actions"][1] or trial["actions"][0])
        for k in (51, 55, 56, 57):
            pairs = [r["hearts"] if k == 57 else [x >= k for x in r["floors"]] for r in trials]
            print(active, k, sum(b for a, b in pairs),
                  sum(a < b for a, b in pairs), sum(a > b for a, b in pairs))
```
