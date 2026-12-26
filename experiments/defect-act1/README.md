# ディフェクトの第1幕（初版）

[最新の通し評価](relics/README.md)と[ボス別デッキ構築](boss/README.md)も参照。以下は初版の記録。再現時は `play --previous` を使う。

**A0 は 1,020 / 1,024（99.61%）、A20 は 921 / 1,024（89.94%）が第2幕に進出した。** 既存の `keyed.npz` も目標の 95% と 70% を超えている。新しい方策は Python の `defect-act1` で選べる。ブラウザ版と既定の方策は変更していない。

## 第1幕の比較

Apotheosis 1.6.0 で `eval_seed(98004, i)`、i = 0〜1023 を両難度に使用。すべてネオーから開始し、初期デッキによる選別なし。第2幕への遷移を成功とし、死亡や行動上限による終了は失敗。各セルのリンクに全行動列と結果を保存した。

| 難度 | keyed ＋ keys | 新方策のカード補正なし | 新方策 |
| --- | ---: | ---: | ---: |
| A0 | [1,020（99.61%）](base0.jsonl.gz) | 未計測 | [1,020（99.61%）](act0.jsonl.gz) |
| A20 | [900（87.89%）](base20.jsonl.gz) | [918（89.65%）](nocredit.jsonl.gz) | [921（89.94%）](act20.jsonl.gz) |

A0 は既存版の負けを4件改善し、勝ちを4件失った。A20 は78件改善し、57件失った。道中の敗退が39件から20件、ボス戦の敗退が85件から83件に減った。次に優先するのは残る103敗のうち83敗を占める第1幕ボス戦。エリートを避けることで後半のレリックが減る可能性があり、心臓撃破率への効果は未検証。

**カード補正だけを切り替えた A20** では514ランで行動列が変化し、勝ちに転じたのが28件、負けに転じたのが25件だった。差は3件で、学習の上積みを判断するには小さい。開発用の256件（シード98001）は表から除外した。

## どの選択が勝敗を変えたか

[学習記録](credit.jsonl.gz)は A20 の `train_seed(98003, 0, i)`、i = 0〜4095。開始時に指定した階（1 ＋ i を10で割った余り）以降、15階までで最初の任意カード報酬を1ランにつき最大1回使った。対象は4,061局面。各局面までの行動を再生し、同じ状態から全カードとスキップに分岐した。その後は全候補で共通の `keyed` ＋ `keys` を使った。16,293本の結果を再生検証し、1,108局面で勝敗が分かれた。

各行の `actions` は分岐直前までの手順、`prior` は元のモデルの手。各 `branches` の `actions` は介入した手から始まる。例えば index 16 は8階、HP 33、ボスはヘクサゴースト。Genetic Algorithm、BootSequence、Hello World のどれを取っても突破し、スキップだけ14階で敗れた。各局面で試す未来は1通りで、勝率差は複数の局面を集計して得る。

[学習結果](../../models/a20/defect/act1.json)の `pairs` は「取得だけ突破、同じ勝敗、スキップだけ突破」の順。`gain` は両端の件数の差を「全比較数 ＋ 40」で割った値。40件分の同点で少数例の影響を弱める。スキップと未観測カードは0とし、元の選択より0.04を超えて高い候補があるときだけ変える。デッキ構成や強化の有無による違いはまだ分けていない。実戦中にそのシードの未来を参照する処理はない。

| カード | 取得だけ突破 | 同じ勝敗 | スキップだけ突破 | 補正値 |
| --- | ---: | ---: | ---: | ---: |
| Hello World | 22 | 87 | 4 | +0.118 |
| Ball Lightning | 44 | 338 | 12 | +0.074 |
| Meteor Strike | 1 | 35 | 11 | −0.115 |

## 戦闘と経路

- [確定勝利の探索](../../stsbot/a20/defect_act1.py)は同じターンの最大3枚を対象とする。多段攻撃やブロックの処理はエンジンに任せる。途中の手でHPを失う、乱数や非公開の情報を使う、ターンが進む場合は除外し、最後はエンジンの無料撃破判定を要求する。毎手再判定する。2枚以上は敵の合計HPが65以下のときだけ調べ、2枚目の展開を1局面48通りまでに限るため、見落としはあり得る。
- 第1幕では強制エリート数と焚き火数、次の部屋から経路の危険度を比べる。ボス初手では持続型ポーションを早めに使う。
- 第2幕・第3幕ボスでは、公開情報から再抽選した世界で元の手が直ちに死亡につながる場合に、幅6、深さ9の探索を使う。第2幕はトーチヘッドの処理、オートマトン戦のバッファー温存、チャンプの残り半分の削りを評価。第3幕はドヌーの優先撃破、目覚めし者とタイムイーターの筋力増加を評価する。死亡予測は単一サンプルによる推定。

開発時の A0（98006、128ラン、カード補正なし）で第3幕突破は後半の専用探索なし18件、毎手探索11件、被弾予告を使う探索12件。そこで死亡予測時だけの介入に絞った。別の A0（98007、128ラン、カード補正あり）で比較した結果が下表。第3幕突破には鍵不足での通常クリアも含める。

| 後半ボス探索 | 第3幕進出 | 第3幕ボス到達 | 第3幕突破 |
| --- | ---: | ---: | ---: |
| [なし](late-off.jsonl.gz) | 95 | 41 | 15 |
| [死亡予測時](late-on.jsonl.gz) | 97 | 42 | 16 |

index 46 では33階のオートマトン戦で死亡を回避し、第3幕まで突破した。第3幕ボス単独の改善は確認できていない。

## 再現

リポジトリ直下で `uv sync --locked` 後に実行する。学習済みの表を同梱しているので、評価は単独で実行できる。

```sh
uv run python -m scripts.defect_act1 play --previous --level 0 --seed 98004 --episodes 1024 --workers 8 --output runs/act0.gz
uv run python -m scripts.defect_act1 play --previous --level 20 --seed 98004 --episodes 1024 --workers 8 --output runs/act20.gz
uv run python -m scripts.defect_credit runs/act20.gz
uv run python -m scripts.defect_act1 play --previous --level 0 --seed 98007 --episodes 128 --batch 32 --workers 4 --target 3 --output runs/late-on.gz
uv run python -m scripts.defect_credit runs/late-on.gz --target 3
```

比較元は `play --previous` を `baseline` に変更する。カード補正を外す場合は `play --previous --no-credit`、後半のボス探索を外す場合は `play --previous --no-boss-search` を使い、出力先を分ける。学習データの生成と検証・再学習は次の2行で実行できる。

```sh
uv run python -m scripts.defect_act1 collect --level 20 --seed 98003 --episodes 4096 --workers 8 --output runs/credit.gz
uv run python -m scripts.defect_credit runs/credit.gz --output models/a20/defect/act1.json
```

現行版での通しプレイは `uv run python -m stsbot.a20 heart --character defect --strategy defect-act1 --episodes 1 --output runs/defect.jsonl` で実行できる。
