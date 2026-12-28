# ウォッチャーの心臓戦で、残りHP100以下から勝ち切れた7戦

この調査の後、[初手からの全合法手の追加検証](resolution.md)で、この時点では未確定だった24戦が全手順で死亡すると分かった。

[前回の探索](guided.md)で勝敗を確定できなかった戦闘のうち、プレイヤーが生きた状態で心臓のHPを100以下にした手順が残る20戦を調べた。手札と山札順が似ていても、エナジー、筋力、敏捷性、ブロック、ポーションなどの違う候補を残すと、**保存済みで4戦、新規で3戦に勝ち手順が見つかった**。

| 心臓に到達した戦闘 | 再探索 | 新たに勝利 | 勝ち手順あり累計 | 全手順で死亡累計 | 未確定 |
|---|---:|---:|---:|---:|---:|
| [保存済み676戦](README.md) | 10 | 4 | 290（42.9%） | 31 | 355 |
| [新規372戦](../watcher-fresh/README.md) | 10 | 3 | 181（48.7%） | 16 | 175 |

シミュレーターで心臓戦の入口と実際の山札順、乱数を固定し、非公開情報も使って事後に調べた。勝利数はこの条件で勝てる戦闘数の下限。入口までの方策は2群で異なる。通常プレイ用のモデルや判断は変更していない。

## 9ダメージの差を作った2手目

保存済みシード `7959190593377266078` では、前回の最良手順を23手目まで固定すると、残る**14,153通りがすべて死亡**した。分岐数は初手からの全手順の一部に限られる。

1. 第1ターンの2手目で、以前のWeave+に代えてBowlingBash+を使った。3手目にWeave+を使い、その後も順番を選び直した。
2. 第4ターン開始時の心臓のHPは、どちらの手順でも478。今回はEruption+、Wallop+、BowlingBash+、Wallop+と続けた。以前はここでBowlingBash+の代わりにWeave+を使っていた。次のターン開始時には心臓のHPが321から312に減った。
3. 第5ターンはどちらもWheelKick+、Swivel+、Weave+。第6ターン開始時に自分のHPは3、心臓のHPは以前の177に対して今回は168。30手目のTantrum+でちょうど倒し、HP1が残った。

## ターン終了で、敵の攻撃が来る前に勝つ

保存済みシード `8560912904925896397` は、初ターンにAlpha、Betaを使い、OmniscienceでOmegaを選んだ。ターン終了時にダメージを与えるOmegaPowerが100になった。

第5ターンにはHP2でSafety、Eruption、Ragnarok+を使った。次の攻撃予告は94で、ブロックは12。それでも**心臓の残りHP52、与えられるダメージの残り枠80**なので、33手目でターンを終了するとOmegaの効果で先に勝てた。

## 通常の探索にいつ戻せたか

「最初の変更」は、前回の最良手順と新しい勝ち手順が初めて分かれた手。修正回数は、公開情報だけで選ぶ通常の探索 `continued` と勝ち手順が食い違ったときに1手ずつ修正し、勝てるようになるまでに行った回数。各回の修正後は、すぐ通常の探索に戻して最後まで試した。ここで示す修正回数は必要回数の上限になる。

| 群 | シード | 前回の心臓の残りHP | 最初の変更 | 勝ち手順の最終ターン・手数 | 修正回数 | 最後の修正 | 1手だけ変更した通り数 |
|---|---|---:|---:|---|---:|---|---:|
| 保存済み | `7959190593377266078` | 9 | 2手目 | 第6ターン・30手 | 8 | 第2ターン・15手目 | 74 |
| 保存済み | `1159291433924818037` | 32 | 17手目 | 第9ターン・51手 | 18 | 第9ターン・47手目 | 167 |
| 保存済み | `3229870395251916999` | 44 | 2手目 | 第7ターン・54手 | 18 | 第5ターン・43手目 | 90 |
| 保存済み | `8560912904925896397` | 83 | 1手目 | 第5ターン・33手 | 14 | 第2ターン・21手目 | 163 |
| 新規 | `10349480317505579914` | 77 | 3手目 | 第7ターン・61手 | 10 | 第1ターン・16手目 | 225 |
| 新規 | `13070663606711798713` | 78 | 1手目 | 第9ターン・53手 | 12 | 第6ターン・35手目 | 178 |
| 新規 | `16006483126397449358` | 83 | 5手目 | 第10ターン・58手 | 25 | 第9ターン・51手目 | 192 |

新規シード `10349480317505579914` では、初ターンの16手目までに10回修正すれば、その後を通常の探索に任せて勝てた。表の61手は事後探索で見つけた勝ち手順の長さ。途中で通常の探索に戻した場合、そこから別の手順で勝つこともある。

同じ7戦で、通常プレイの負け手順の各判断を別の合法手に1回だけ差し替えて試した。保存済み4戦の[494通り](resources-interventions.jsonl.gz)と、新規3戦で[前に記録した595通り](../watcher-fresh/single.jsonl.gz)は**全1,089通りが死亡した**。この通常の探索で各戦に勝つには、少なくとも2回の修正が必要になる。

## 探索の範囲

- [今回の探索](../../scripts/watcher_resources.py)では、前回の最良手順の第1、第2、第3ターンのいずれかから再開した。目標ターンまでのダメージ不足、前回の手順との類似度、HP、筋力、敏捷性、プレートアーマーの重みや候補数を変え、最大8条件を試した。途中で勝てた戦闘はそこで終了した。
- 1手ごとの候補数は1,056〜1,984。手札や山札順、パワーとレリックの状態などで候補を分け、攻撃と防御、次に使えるエナジーなど、異なる基準で上位の候補を残した。近似的にグループ分けした局面は、同一の局面とは限らない。
- 1ターン最大28手、第20ターンまで。保存済み57回、新規65回で計41,083,054手を探索した。勝てなかった13戦のうち4戦では、心臓の残りHPをさらに減らせた。候補を絞った探索で勝利が見つからない場合は、すべて未確定のままとした。
- 保存した勝ち手順は7戦すべてで入口から合法手をたどり、勝利を確認した。各戦で探索自体もやり直し、手順と探索記録が一致した。

[保存済みの手順](resources.jsonl.gz) ・ [集計](resources.json) ・ [修正記録](handoff-resources.jsonl.gz) ・ [1手変更の集計](resources-diagnosis.json)

[新規の手順](../watcher-fresh/resources.jsonl.gz) ・ [集計](../watcher-fresh/resources.json) ・ [修正記録](../watcher-fresh/handoff-resources.jsonl.gz) ・ [修正回数の集計](../watcher-fresh/handoff-resources.json)

## 再生と検証

リポジトリのルートで実行する。`--method resources` は今回の勝ち手順、`--after 23` は前回の手順を23手目まで固定した場合の判定を表示する。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.watcher_witness --seed 7959190593377266078 --method resources
& $py -m scripts.watcher_witness --seed 8560912904925896397 --method resources
& $py -m scripts.watcher_witness --fresh --seed 10349480317505579914 --method resources
& $py -m scripts.verify_watcher_guided --seed 7959190593377266078 --after 23
& $py -m scripts.verify_watcher_resources
& $py -m scripts.verify_watcher_resources --fresh
& $py -m scripts.verify_watcher_handoff --seed 8560912904925896397
& $py -m scripts.watcher_fresh_handoff --resources --seed 10349480317505579914
& $py -m scripts.verify_watcher_forks --resources
& $py -m pytest -q tests/test_watcher_resources.py tests/test_watcher_guided.py
```

[検証処理](../../scripts/verify_watcher_resources.py)の `--recompute` は選んだ戦闘について探索自体をやり直す。次のコマンドは両群を最初から探索して `runs` 以下に出力する。

```powershell
& $py -m scripts.verify_watcher_resources --fresh --seed 16006483126397449358 --recompute
& $py -m scripts.watcher_resources --workers 2
& $py -m scripts.verify_watcher_resources --root runs/watcher-lines --output runs/watcher-lines/resources.json
& $py -m scripts.watcher_resources --fresh --workers 2
& $py -m scripts.verify_watcher_resources --fresh --root runs/watcher-fresh --output runs/watcher-fresh/resources.json
& $py -m scripts.watcher_handoff --stage resources
& $py -m scripts.watcher_fresh_handoff --run --resources
& $py -m scripts.watcher_interventions --resources --workers 2
```
