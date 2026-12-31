# LainXt の非戦闘モデルを使った知識蒸留

> **不採用の記録。** このディレクトリには結果だけを残した。学習コード、追加モデル、学習済みの `lainxt.npz` は master に入れていない。下記のコードとコマンドは、元のコミット [09ea2d4](https://github.com/stdll00/Stsbot/tree/09ea2d4bb5f2f0853abcda4d08a8c615a5b24305) を取り出した場合に限り使える。

**既定の重みを維持する。** 3キャラとも学習版で平均到達階と第3幕進出が低下した。サイレントでは第4幕進出が1件増えたが、心臓撃破は全キャラで両版とも0件だった。今回の結果だけでは心臓撃破率の差を判断できない。

## ネオーからの本評価

各キャラで同じ 1,024 シードを使い、従来版 → 学習版の順に示した。評価は `eval_seed(801623, i)` の 0〜1023 番。[シード別の結果](test.csv)と[集計・モデルのハッシュ](summary.json)を参照。

| キャラ | 平均到達階 | 第2幕 | 第3幕 | 第4幕 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: | ---: |
| サイレント | 25.19 → 20.69 | 752 → 474 | 53 → 19 | 0 → 1 | 0 → 0 |
| ディフェクト | 28.00 → 24.44 | 888 → 719 | 119 → 52 | 0 → 0 | 0 → 0 |
| ウォッチャー | 30.83 → 25.33 | 863 → 690 | 314 → 149 | 8 → 5 | 0 → 0 |

## 判断を1種類ずつ切り替えた比較

[別の256シード](valid.csv)での平均到達階。`eval_seed(791623, i)` の 0〜255 番。1種類だけ切り替えた版は探索的な比較で、本評価には含めていない。

| キャラ | 従来版 | カード報酬のみ | 休憩所のみ | ボスレリックのみ | 3種類すべて |
| --- | ---: | ---: | ---: | ---: | ---: |
| サイレント | 25.42 | 23.71 | 22.34 | 25.08 | 21.17 |
| ディフェクト | 28.56 | 27.53 | 25.92 | 27.77 | 25.09 |
| ウォッチャー | 31.60 | 28.42 | 30.79 | 30.20 | 25.88 |

サイレントとディフェクトでは休憩所、ウォッチャーではカード報酬だけを変えた版で、平均到達階の低下が最も大きかった。

## 教師の選択をどれだけ再現できたか

エポック選択用の128ランで、追加モデルと教師の1位が一致した件数を示す。「採用対象」は確率差による判定を通った局面。鍵補助をかける前の比較で、心臓撃破率との関係は未確認。

| キャラ | 学習局面 | 一致 / 全検証局面 | 一致 / 採用対象 | 採用エポック |
| --- | ---: | ---: | ---: | ---: |
| [サイレント](silent.json) | 13323 | 1676 / 1863 | 1353 / 1386 | 11 |
| [ディフェクト](defect.json) | 15676 | 1870 / 2206 | 1425 / 1509 | 12 |
| [ウォッチャー](watcher.json) | 16877 | 2195 / 2432 | 1645 / 1674 | 17 |

休憩と鍛冶の両方が選べて、HP が半分未満だった採用対象での鍛冶の選択は、サイレント 139 / 139 件、ディフェクト 91 / 101 件、ウォッチャー 48 / 62 件。これらは収集した局面に対するモデルの予測で、実際に選択した後の生存率は測っていない。

## 手順と対象範囲

[学習スクリプト](https://github.com/stdll00/Stsbot/blob/09ea2d4bb5f2f0853abcda4d08a8c615a5b24305/scripts/train_lainxt.py)は [LainXt の非戦闘用モデル](https://github.com/LainXt/slay-the-spire/tree/c25978835646cac78e90f2fd0860b827a90444dd/policies) を教師に使う。対象はサイレント、ディフェクト、ウォッチャー。配布元が [人間の A20H 勝利記録から学習](https://github.com/LainXt/slay-the-spire/blob/c25978835646cac78e90f2fd0860b827a90444dd/rl/train_offline_ooc.py) した重みを固定し、Stsbot で発生した選択肢を採点させた。元の人間のランを直接使っていない。

- 起点は `ea8e1a9` の [ブラウザ版用モデル](../../scripts/model_versions.py)。サイレントは `city-route.npz`、他は `keyed.npz` を使用。Python の `keys` 戦術で初代 A20H をネオーからプレイした。ブラウザの追加探索は使っていない。
- 各キャラで `train_seed(781623, 0, i)` の 0〜895 番から学習し、896〜1023 番の教師分布との KL ダイバージェンスが最小のエポックを選んだ。AdamW、学習率 0.004、バッチ 256、35 エポック。既存の重みは固定した。
- [教師用の変換](https://github.com/stdll00/Stsbot/blob/09ea2d4bb5f2f0853abcda4d08a8c615a5b24305/scripts/lainxt_teacher.py)では、公開情報からデッキ、レリック、現在 HP、所持金、鍵などを渡す。元の学習コードに合わせてカードコストは概算し、デッキ内の同じカードはまとめる。候補カードの強化有無は区別する。教師には `heart-expanded.json` のカード評価も渡す。
- [追加した小型モデル](https://github.com/stdll00/Stsbot/blob/09ea2d4bb5f2f0853abcda4d08a8c615a5b24305/stsbot/a20/ooc.py)が選択肢に付けた確率の上位 2 件の差が 0.45 以上のときだけ採用する。カード報酬はスキップを含む。休憩所は休憩・鍛冶・鍵、ボスレリックはレリック同士を比べる。ポーション使用など未対応の選択肢があれば従来の判断を維持する。鍵の取得補助は最後に適用する。
- 教師のファイルは学習時に固定コミットから取得し、SHA-256 を検証して `runs/lainxt` に保存する。外部のファイルは Git 管理外。配布元の利用許諾は未確認。元のブランチには Stsbot で学習した生徒モデルと実験結果を収録し、配布元のコードや重みは含めていない。学習済みの生徒の実行と再生には教師のダウンロードは不要。

## 学習済みモデルを試す

この worktree のルートから実行する。サイレントの例を示す。キャラ名を `defect` または `watcher` に変えても実行できる。

```powershell
$py = "..\Stsbot\.venv\Scripts\python.exe"
$ch = "silent"
$model = "models/a20/$ch/lainxt.npz"
& $py -m stsbot.a20 heart $model --character $ch --strategy keys --seed 801623 --episodes 1 --output "runs/ooc/$ch/example.jsonl"
& $py -m stsbot.a20 replay "runs/ooc/$ch/example.jsonl" --character $ch --model $model
```

## 全キャラの再学習と比較

下記は各キャラの実験用 `lainxt.npz` と実験結果を更新する。元のモデルは変更しない。

```powershell
$py = "..\Stsbot\.venv\Scripts\python.exe"
foreach ($ch in "silent","defect","watcher") {
    $model = "models/a20/$ch/lainxt.npz"
    & $py -m scripts.lainxt_runs $ch collect
    & $py -m scripts.train_lainxt $ch
    & $py -m scripts.lainxt_runs $ch valid --episodes 256
    & $py -m scripts.lainxt_runs $ch valid --episodes 256 --model $model
    & $py -m scripts.lainxt_screen $ch
    & $py -m scripts.lainxt_runs $ch test
    & $py -m scripts.lainxt_runs $ch test --model $model
}
& $py -m scripts.compare_lainxt
```
