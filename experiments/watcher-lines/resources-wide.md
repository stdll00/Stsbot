# 心臓の残りHPが101〜300だったウォッチャーの76戦を再探索

[前回、残りHP100以下を調べた探索](resources.md)の対象を広げた。**保存済みで4戦、新規で3戦、合わせて7戦**に勝ち手順が見つかった。最初の設定だけで3戦に勝てた。初手を変え、第6ターンまでHP1で生き延びて倒せた例もある。

| 心臓に到達した戦闘 | 今回の対象 | 2通り目以降も探索 | 新たに勝利 | 勝ち手順あり累計 | 全手順で死亡累計 | 未確定 |
|---|---:|---:|---:|---:|---:|---:|
| 保存済み676戦 | 47 | 14 | 4 | 294（43.5%） | 44 | 338 |
| 新規372戦 | 29 | 8 | 3 | 184（49.5%） | 27 | 161 |

シミュレーター内で心臓戦に入った時点のデッキ、HP、レリック、ポーション、山札順と乱数を固定した。非公開情報も使った事後探索であり、勝利数はこの条件で勝てる戦闘数の下限。2群では入口までの方策が異なる。通常のモデルやプレイ中の判断は変更していない。

## HP24で心臓に入り、初手にWish+を使う

保存済みシード `8414388304982411419` は、以前の最良手順では初手にDefend_P+を使って心臓の残りHP101まで進んだ。今回の最初の設定で残り18まで減らし、8通り目の設定で勝てた。

- 通常の探索 `continued` は初手でFear Potionを使う。勝ち手順では初手にWish+を使い、BecomeAlmighty+を選んだ。WheelKick+、Ragnarok+と攻撃し、5手目でFear Potionを使った。
- 第6ターンはHP1、心臓の残りHP183で迎えた。Defend_P+でブロックを作り、Tantrum+、WheelKick+で心臓のHPを139、83と削った。28手目のTantrum+で倒せた。
- この手順と通常の探索の判断が分かれるたびに1手修正する実験でも、第2ターンまでに7回修正すれば、その後は通常の探索に任せて勝てた。

新規シード `15217562846418314459` は前の手順で残りHP166だったが、最初の設定で勝ち手順が見つかった。第9ターンに自分のHP1で、心臓の残りHPは193。Wallop+でブロックを得ながら残り143まで削り、Tantrum+で15まで減らした。最後はStrike_P+で勝った。

## 通常の探索に戻せるのはどこか

「何通り目」は探索設定の順番。「修正」は、勝ち手順と `continued` の判断が初めて食い違ったところで勝ち手順の行動を選び、その次から通常の探索に戻す操作を、勝てるまで繰り返した回数。この回数は必要な修正回数の上限になる。通常の探索が途中から別の勝ち方をすることもある。

| 群 | シード | 以前の心臓の残りHP | 何通り目 | 見つけた勝ち手順 | 修正 | 最後の修正 | 1手だけ変えた通り数 |
|---|---|---:|---:|---|---:|---|---:|
| 保存済み | `8414388304982411419` | 101 | 8 | 第6ターン・28手 | 7回 | 第2ターン・12手目 | 88 |
| 保存済み | `3630694138105087357` | 106 | 8 | 第10ターン・79手 | 28回 | 第9ターン・71手目 | 94 |
| 保存済み | `7187038826088653297` | 108 | 3 | 第9ターン・54手 | 17回 | 第8ターン・38手目 | 71 |
| 保存済み | `12131586742442610753` | 127 | 1 | 第8ターン・47手 | 18回 | 第7ターン・44手目 | 68 |
| 新規 | `18402831829664752447` | 107 | 3 | 第10ターン・57手 | 26回 | 第10ターン・55手目 | 155 |
| 新規 | `9814253553661052347` | 154 | 1 | 第11ターン・50手 | 18回 | 第8ターン・34手目 | 92 |
| 新規 | `15217562846418314459` | 166 | 1 | 第9ターン・39手 | 10回 | 第6ターン・28手目 | 47 |

今回の7戦で、通常の負け手順の判断を1か所だけ変えた[保存済みの321通り](resources-wide-interventions.jsonl.gz)と[新規で記録済みの294通り](../watcher-fresh/single.jsonl.gz)を確認した。**計615通りがすべて死亡した**ので、各戦で勝つにはこの通常の探索に対して少なくとも2回の変更が必要になる。

## 探索と判定の範囲

1. [手本となる手順を使った探索](guided.md)の後で、勝ち手順が見つからず、生存中に記録した心臓の最低HPが101〜300の76戦を選んだ。[初手からの全合法手の追加検証](resolution.md)で全敗が確定した戦闘は含まない。
2. [探索処理](../../scripts/watcher_resources.py)は、筋力、敏捷性、エナジー、残りHPや手札などの異なる候補を残す。全戦でまず第1ターンから1回探索した。未勝利で、以前の手順か今回の最初の探索のどちらかで心臓のHPが150以下まで減った22戦に、残り7通りの設定を順に試した。以前の残りHPが150を超えていて、今回初めて基準を満たした戦闘は3戦だった。
3. どの設定も以前の最良手順を共通の手本にした。勝ち手順を見つけたらその戦闘の探索を終えた。計220回で65,342,960手を調べた。勝利した戦闘のほかに、20戦で生存中の心臓の最低HPを更新した。候補を絞った探索で勝ち切れなかった戦闘は未確定のまま残した。
4. [検証処理](../../scripts/verify_watcher_resources.py)で対象、再試行条件、手順が分かれるまでの行動、改善した手順の到達点を確認した。勝利は記録した入口から合法手だけを再生し、打ち切りがなく勝利で終了することを確認した。

[保存済みの手順](resources-wide.jsonl.gz) ・ [集計](resources-wide.json) ・ [修正記録](handoff-resources-wide.jsonl.gz) ・ [1手変更の集計](resources-wide-diagnosis.json)

[新規の手順](../watcher-fresh/resources-wide.jsonl.gz) ・ [集計](../watcher-fresh/resources-wide.json) ・ [修正記録](../watcher-fresh/handoff-resources-wide.jsonl.gz) ・ [修正回数の集計](../watcher-fresh/handoff-resources-wide.json)

## 再生と検証

リポジトリのルートで実行する。シードを指定すると手順を1戦ずつ確認できる。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.watcher_witness --seed 8414388304982411419 --method resources-wide
& $py -m scripts.watcher_witness --fresh --seed 15217562846418314459 --method resources-wide
& $py -m scripts.verify_watcher_resources --wide
& $py -m scripts.verify_watcher_resources --wide --fresh
& $py -m scripts.verify_watcher_handoff --seed 8414388304982411419
& $py -m scripts.watcher_fresh_handoff --resources-wide --seed 15217562846418314459
& $py -m scripts.verify_watcher_forks --resources-wide
& $py -m scripts.verify_watcher_fresh_single --seed 15217562846418314459
& $py -m pytest -q tests/test_watcher_resources.py tests/test_watcher_guided.py
```

`--recompute` は探索をやり直して記録と比較する。下の例では1戦を再計算した後、2群の結果をそれぞれ `runs` 以下に出力する。`--cache` で戦闘ごとに結果を保存し、中断後に同じコマンドを実行すると完了済みの戦闘を検証して再利用する。

```powershell
& $py -m scripts.verify_watcher_resources --wide --fresh --seed 15217562846418314459 --recompute
& $py -m scripts.watcher_resources --wide --workers 1 --cache runs/resource-cache
& $py -m scripts.verify_watcher_resources --wide --root runs/watcher-lines --output runs/watcher-lines/resources-wide.json
& $py -m scripts.watcher_resources --wide --fresh --workers 1 --cache runs/resource-cache
& $py -m scripts.verify_watcher_resources --wide --fresh --root runs/watcher-fresh --output runs/watcher-fresh/resources-wide.json
```
