# キャラ別の探索と再学習

ディフェクト、ウォッチャー、サイレントで 320 ランずつ教師データを作り直した。旧版の `tactical.npz` と `expedition` を組み合わせた設定から、新しい `specialist.npz` とキャラ別の戦闘・経路選択を組み合わせた設定へ変更した。

A20H、ネオー開始、シード 2026、インデックス 55000〜55299 で各条件 300 ラン。開発用 54000〜54299 や、重みの選択に使用したシードとは分離した。違法手は 0 件。停滞と上限による終了も集計に含めた。

| キャラ・各ランの比較 | Act 2 到達 | Act 3 到達 | 平均到達階 | 新版の最高階と再生記録 |
| --- | ---: | ---: | ---: | --- |
| [ディフェクト](defect.csv) | 140 → 202 | 4 → 15 | 19.13 → 23.16 | [50 階](defect-trained.jsonl) |
| [ウォッチャー](watcher.csv) | 100 → 149 | 0 → 1 | 16.36 → 18.40 | [38 階](watcher-trained.jsonl) |
| [サイレント](silent.csv) | 53 → 133 | 0 → 1 | 14.83 → 18.09 | [41 階](silent-trained.jsonl) |

Act 2 に新版だけが到達した件数と旧版だけが到達した件数は順に 85 対 23、80 対 31、92 対 12。両側の正確 McNemar 検定でいずれも p < 0.00001。Act 3 はディフェクトで 15 対 4（p = 0.019、未調整）、残りは各 1 対 0。3 キャラ分の多重比較を考慮すると、Act 3 到達率の差についてはさらに評価が必要。**Act 4 到達と心臓撃破は全条件で 0 件。**

## 何が効いたか

下表は同じ 300 シードでの Act 2 到達数。CSV の `condition` に対応する。

| 条件 | 重みと補助 | ディフェクト | ウォッチャー | サイレント |
| --- | --- | ---: | ---: | ---: |
| raw | 旧モデル単体 | 101 | 27 | 15 |
| distilled | 再学習モデル単体 | 156 | 66 | 52 |
| expedition | 旧モデル＋従来の探索と経路選択 | 140 | 100 | 53 |
| specialist | 旧モデル＋キャラ別の補助 | 208 | 152 | 127 |
| distilled+specialist | 再学習モデル＋キャラ別の補助 | 202 | 149 | 133 |

モデル単体の改善は 3 キャラすべてで確認できた。キャラ別の補助を共通にした場合、ディフェクトとウォッチャーの Act 2 到達では旧モデルの方がわずかに多い。ディフェクトの Act 3 到達は同じ補助で 12 → 15 件。各キャラの旧モデル＋新補助で最高到達階の例も [ディフェクト](defect.jsonl)、[ウォッチャー](watcher.jsonl)、[サイレント](silent.jsonl) に残した。

- ディフェクトでは集中力の低下、フロストの継続防御、ダークの蓄積、自己修復、反響化などを評価する。Act 2 は強制エリートを避け、ボス直前に回復を優先する。
- ウォッチャーでは平静からのエナジー獲得、憤怒を残すリスク、スタンス変更時に働くパワー、敵に付与した「拒絶の手」の効果を評価する。ネオーのボスレリック交換、序盤の範囲攻撃や回復を重視する。
- サイレントでは毒、残像、フットワークなどの継続効果を評価する。毒源があるときに触媒を、剣の舞があるときに精度上昇を優先候補に加え、複数の敵への対策が足りなければ全体攻撃を優先する。

## 学習と検証

教師は `tactical.npz` にキャラ別の補助を加えたもの。公開観測を使い、非公開の山札・乱数は探索用に引き直す。各キャラで `train_seed(8047, 0, i)` の最初の 300 ランを模倣学習、最後の 20 ランを行動一致率の検証に使用した。16 エポックの学習後に PPO を 48 回更新した。評価シード 7021 のインデックス 0〜99 で補助を外し、Act 2 到達が多い方を採用した。

| キャラと学習ログ | 教師の Act 2・3 到達（320 ラン） | 模倣のみ・PPO 後の Act 2 到達（100 ラン） | 同梱した重み |
| --- | --- | --- | --- |
| [ディフェクト](defect-training.json) | 220・24 | 55・59 | PPO 後 |
| [ウォッチャー](watcher-training.json) | 144・2 | 24・20 | 模倣のみ |
| [サイレント](silent-training.json) | 131・1 | 24・25 | PPO 後 |

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for c in defect watcher silent; do
    uv run --locked python -m stsbot.a20 search-train --character "$c" --specialist \
        --seed 8047 --episodes 320 --holdout 20 --epochs 16 --updates 48
    uv run --locked python -m stsbot.a20 eval --no-assist --character "$c" --seed 7021 \
        --episodes 100 "runs/a20/$c/specialist/bc.npz" "runs/a20/$c/specialist/ppo.npz"
    uv run --locked python -m stsbot.a20.benchmark --character "$c" --start 55000 --episodes 300
    uv run --locked python -m stsbot.a20 replay "experiments/characters/specialist/$c-trained.jsonl" \
        --model "models/a20/$c/specialist.npz"
done
```

再学習の出力先は `runs/a20/<キャラ>/specialist/`。ベンチマークでは同梱済みの重みを使用する。再生用 JSONL は最高到達階の例で、平均的なランを表すものではない。
