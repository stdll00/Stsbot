# 手札と戦い方の異なる候補を残す心臓戦の探索

[前回](bounds.md)に未確定だった495戦を調べ、**新たに37戦で勝ち手順を再生できた**。入口のHP、デッキ、ポーション、山札順、乱数は保存時のまま。実際の非公開情報を使う事後探索なので、勝ち筋がある戦闘数の下限がわかる。プレイ中の方策の勝率はこの数字からは求められない。

| 保存群 | 勝ち手順あり | うち今回の追加 | 全手順で死亡 | 未確定 | 計 |
|---|---:|---:|---:|---:|---:|
| 主群 | 120 | 22 | 1 | 287 | 408 |
| 別群 | 95 | 15 | 2 | 171 | 268 |
| 計 | 215 | 37 | 3 | 458 | 676 |

[集計と新しい勝利シード](frontier.json) ・ [各戦闘の探索量と勝ち手順](frontier.jsonl.gz) ・ [低HPでの追加列挙](short.jsonl.gz)

## 3ターン目に倒れていた戦闘を5ターン目で勝つ

シード `1800265415598321838` は開始HP66。公開情報で後半も探索する `continued` は3ターン目で死亡した。同じ入口から次の手順では29手目で心臓を倒せた。

- 1ターン目は Vigilance+、Omniscience+ から Indignation+ を選択。BlessingOfTheForge を使い、TalkToTheHand+、Wallop+、Prostrate+ と続ける。心臓の残りHPは665。
- 3ターン目には ForeignInfluence+ で Thunderclap を選んで使い、最後に Protect+ と Slimed を使ってターンを終える。次のターンの開始時に自分のHPは4、心臓は366。
- 4ターン目は Tantrum+ を2回、Miracle を2回、Wish+ で BecomeAlmighty+ を選択。5ターン目、残り169の心臓を Tantrum+ で倒した。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.watcher_witness --seed 1800265415598321838 --method frontier
~~~

## 探索の仕組み

[探索処理](../../scripts/watcher_frontier.py)は各手の後に、通常の評価に加えて「攻撃を急ぐ」「HPと防御を重く見る」「継続効果や手札を残す」の各順位を使った。各順位で手札の種類、山札枚数、スタンスから作る近似値の異なる候補を優先した。近似値が同じでも同じ局面とは限らない。1ターン24手、最大20ターンまで探索した。

| 順 | ターン中の幅 | 次ターンに残す数 | 評価に加えた乱数の標準偏差 | 試した戦闘 | 新たな勝利 |
|---|---:|---:|---:|---:|---:|
| 1 | 128 | 85 | 0 | 495 | 24 |
| 2 | 112 | 74 | 21 | 471 | 4 |
| 3 | 144 | 96 | 46 | 467 | 9 |

乱数は探索で候補を残す順にだけ使った。各試行で勝った戦闘はそこで終了するため、後の試行ほど前の試行で解けなかった戦闘だけを扱う。各勝利は入口を復元して実行し、すべての手が合法で最終手が撃破になることを[別の処理で確認した](../../scripts/verify_watcher_frontier.py)。

| 開始HP | 勝ち手順あり | うち今回の追加 | 全手順で死亡 | 未確定 |
|---|---:|---:|---:|---:|
| 1-19 | 23 | 10 | 3 | 167 |
| 20-39 | 43 | 8 | 0 | 131 |
| 40-59 | 58 | 7 | 0 | 70 |
| 60+ | 91 | 12 | 0 | 90 |

## HP4以下の14戦は合法手の列挙を増やしても未確定

別途、前回の5種類の探索がいずれも2ターン目までに途切れた未確定の戦闘から、HP4以下の14戦を取り出した。全合法手をたどる上限を1戦あたり32,768回から262,144回に増やした。合計3,668,704回の状態遷移で、末端までたどった2,441,449通りはすべて死亡だった。14戦とも未探索の枝が残ったため、これで負けが確定した戦闘はない。

## 検証と再現

保存済みの結果を検証する。負けが確定した従来の3戦は[前回の検証](bounds.md)で全合法手を独立に再生できる。

~~~powershell
& $py -m scripts.verify_watcher_frontier
& $py -m pytest -q tests/test_watcher_lines.py
~~~

追加探索を再実行する場合は次の順に実行する。特定の1戦だけ調べる場合は `--seed` にシードを1個だけ渡し、結果の `status` を確認する。`win` は勝利手順あり、`death` は全行動列が死亡、`open` は未確定。

~~~powershell
& $py -m scripts.watcher_frontier --workers 3
$short = (Get-Content -Raw experiments/watcher-lines/frontier.json | ConvertFrom-Json).short.seeds
& $py -m scripts.watcher_exhaust --seed $short --budget 262144 --output runs/watcher-lines/short.jsonl.gz
& $py -m scripts.verify_watcher_frontier --root runs/watcher-lines --output runs/watcher-lines/frontier.json
~~~
