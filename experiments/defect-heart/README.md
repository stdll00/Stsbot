# ディフェクトのA20H評価

Python版の `--strategy defect-act1` で第4幕の最後までプレイした。**ネオーからの心臓撃破はマージ済みのPR #3とPR #5のどちらも0 / 3,072。** 第3幕のボス連戦を突破した回数は4回から12回に増えた。PR #5の12回はすべて盾と矛で敗れた。

## 同じシードでの比較

Apotheosis 1.6.0、A20、最終幕あり。[ブラウザ版v1.7の評価](../browser-v1.7/README.md)と同じ `eval_seed(351622773, i)` の i = 0〜3071 を使用した。全開始数を分母にし、ターン上限と停滞も敗北に含めた。

| 到達点 | [PR #3](merged20.jsonl.gz) | [PR #5](after20.jsonl.gz) | #5のみ | #3のみ | 参考 v1.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第1幕突破 | 2,757 | 2,757 | 0 | 0 | 2,698 |
| 第2幕ボス到達 | 1,580 | 1,532 | 46 | 94 | 1,296 |
| 第3幕進出 | 553 | 641 | 234 | 146 | 474 |
| 第3幕ボス1戦目 | 95 | 140 | 82 | 37 | 75 |
| 第3幕ボス2戦目 | 21 | 37 | 27 | 11 | 15 |
| 盾と矛 | 4 | 12 | 11 | 3 | 5 |
| 心臓戦 | 1 | 0 | 0 | 1 | 2 |
| 心臓撃破 | 0 | 0 | 0 | 0 | 0 |

#3のみと#5のみはPython版の2条件で片方だけが到達した件数。第1幕ボスの戦闘終了までは全シードで行動が一致した。ブラウザ版は別の戦略で、[保存済みの比較表](../browser-v1.7/defect.csv.gz)から `estimate` が50%未満のときだけ `city_floor`、それ以外は `prior_floor` を使った。第1幕突破から心臓戦までの各行は順に17、33、34、50、51、55、56階への到達を示す。Python版の心臓撃破はエンジンの `heart_killed` で判定し、鍵3個、第4幕、最終戦が心臓、勝利判定も照合する。

- 第2幕ボスに着くランが48件減った一方で、第3幕に進むランは88件増えた。ボスに着いた時点のデッキやHPも変わるため、ボス戦の判断だけの効果はこの比較からは分からない。
- 第4幕進出は0.13%から0.39%。新たに到達した11件と到達できなくなった3件の両側正確McNemar検定は p = 0.057（多重比較未調整）。両方で第4幕に進めたのは1件だけ。PR #3で唯一心臓まで進んだインデックス2398は、PR #5では51階のドヌーとデカに敗れた。
- PR #5では第3幕に入った641件のうち501件がボス戦前に敗退し、うち266件はエリート戦だった。緑の鍵を持って第3幕に入ったのは153件。ボス到達時には140件すべてが鍵3個を揃えていた。
- 盾と矛の開戦時HPは12件中6件が17以下、5件が67以上、残る1件は34だった。同じ第4幕の入口から `adaptive`（`paired.npz`）と `ascent`（`specialist.npz`）に切り替えても、両戦略とも12件すべて盾と矛に敗れた。

## 既存のA20評価の続き

同じA20方策の[シード99173](../defect-beyond/after20.jsonl.gz)と[シード618277](../defect-city/before20.jsonl.gz)の各1,024件は、従来は第3幕突破で評価を止めていた。第4幕に進んだ4件だけを保存した行動列から再開した。99173のインデックス385、454と618277の825は盾と矛に敗れた。618277の555はHP61で心臓戦に入り、5ターン目に敗れた。**開発中の評価も含めた異なる5,120シードで心臓戦1回、撃破0回**。上表の比較にはこの2,048件を含めていない。

## 第4幕からの引き継ぎ

[過去に勝った開発用シード](../characters/ascent/README.md)の1件で、第4幕の戦闘能力を確認した。`ascent` のネオー開始から800手を再生し、第4幕の入口で `defect-act1` に切り替えた。PR #3とPR #5はそこから83手すべてが一致した。盾と矛を倒し、HP92で心臓戦に入り、12ターン目に撃破。戦闘後のHPは26だった。[引き継ぎの全行動](ascent-act4.jsonl.gz)は上表の分母にも勝利数にも含めていない。同じシードをPR #5単独で最初からプレイすると29階で敗れた。

## 再現

`--target 4` は心臓撃破時だけ `clear` を真にする。`--target 3` は従来どおり第3幕の突破で評価を終える。PR #3は `--merged` で復元し、PR #5は `5efaed7` の方策を使用した。保存した行動列はネオーから再生し、終局の状態と照合した。

```sh
uv run --locked python -m scripts.defect_act1 play --level 20 --target 4 --seed 351622773 --episodes 3072 --batch 64 --workers 8 --merged --output runs/merged20.jsonl.gz
uv run --locked python -m scripts.defect_act1 play --level 20 --target 4 --seed 351622773 --episodes 3072 --batch 64 --workers 8 --output runs/after20.jsonl.gz
uv run --locked python -m scripts.ascension_replay experiments/defect-heart/merged20.jsonl.gz experiments/defect-heart/after20.jsonl.gz experiments/defect-heart/ascent-act4.jsonl.gz
```

引き継ぎの83手を再推論するには、リポジトリのルートで次のコードを実行する。

```python
import gzip
import json
from pathlib import Path

from scripts.defect_continuation import resume

source = json.loads(Path("experiments/characters/ascent/defect.jsonl").read_text())
with gzip.open("experiments/defect-heart/ascent-act4.jsonl.gz", "rt") as f:
    expected = json.load(f)
prefix = dict(source, actions=source["actions"][:expected["ascent_actions"]])
for merged in (True, False):
    (tail,) = resume([prefix], 20, 4, "defect-act1", merged=merged)
    assert tail["heart_killed"] and prefix["actions"] + tail["actions"] == expected["actions"]
```
