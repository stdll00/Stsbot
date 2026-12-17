# アイアンクラッドの追加学習

[旧モデルと Apotheosis の 1 万ラン比較](https://github.com/stdll00/Stsbot/actions/runs/49939701825)では、評価シード 2026 のインデックス 10000〜19999 で両者の行動列を再生した。[集計](report.md)と[シードごとの結果](paired.csv)を収録した。旧モデルは `models/a20/transfer.npz`、教師は探索なしの pi3c10。

[追加学習](../../../docs/a20-ja.md#生徒が訪れた局面で追加学習する)では 18,028 秒で 1,168 ランを収集した。8 ランの検証用データの 8,954 局面で、教師との行動一致率は開始時 82.06%、最高 84.39%（624 ラン時）、最終 83.69%。[終了時の計測値](training.json)を保存した。心臓撃破率は別に検証する。

- `models/a20/dagger.npz` は検証一致率が最高の時点。撃破率を見る前に比較対象として選択した。
- `models/a20/dagger-final.npz` は最終更新時点。追加学習を続ける際に使える。
- [A20H DAgger](../../../.github/workflows/dagger-a20.yml) を手動実行すると、同じ 1 万シードで新モデルをプレイし、全行動を再生してから、上記の保存済みの両者とシード単位で比較する。成果物は `a20h-dagger-10000`。いずれもネオー開始、アセンション 20、探索補助なし。

## 追加学習後の確認

評価シード 2026、インデックス 0〜99 の 100 ランで両方のモデルを補助なしで比較した。[旧モデル](../records.jsonl)は 95 勝、[DAgger 検証最良モデル](dagger100.jsonl.gz)は 91 勝。後者のみ勝利 3 件、前者のみ勝利 7 件。検証用の行動一致率と心臓撃破率は別に評価する。100 件の比較だけでは強さを確定できないため、既定の重みは `transfer.npz` のままとした。[1 万ランの追加比較](https://github.com/stdll00/Stsbot/actions/runs/50000201227)では、同じインデックス 10000〜19999 で旧モデル 9,241 勝、DAgger 9,254 勝、教師 9,381 勝だった。[補助の有無を含めた比較](../survival/README.md)を参照。

```sh
uv run --locked python -m stsbot.a20 replay experiments/ironclad/comparison/dagger100.jsonl.gz \
    --model models/a20/dagger.npz --episodes 100 --seed 2026
uv run --locked python -m stsbot.a20 heart models/a20/dagger.npz --strategy none --episodes 1
```
