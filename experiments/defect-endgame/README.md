# ディフェクトのA20Hで盾と矛、心臓の戦い方を分ける

**学習用シードで、ネオーから全840手を自分で選び、心臓を撃破した。** [勝利の記録](training-win.jsonl.gz)は戦闘判断の調整に使ったため、評価成績に含めない。設定を固定した後の1,536ランでは、新旧とも第4幕に進んだ6件すべてが盾と矛で敗れた。

[ボスレリック選択の実験](RELICS.md)では、この4組を開発用に転用した。下表の設定固定後の結果は第4幕での戦闘判断だけを変えた時点の記録。

## PR #5との比較

Python版の `defect-act1`、Apotheosis 1.6.0、A20、最終幕あり。同じ `eval_seed(seed, i)` の全開始を対応させ、ターン上限や停滞を敗北に含めた。数字は件数で、矢印の左が既定の[PR #5](https://github.com/stdll00/Stsbot/pull/5)、右が `--endgame`。

| 用途とシード | 開始 | 第1幕突破 | 第3幕ボス1戦目 | 2戦目 | 盾と矛 | 心臓戦 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 開発 351622773 [旧](../defect-heart/after20.jsonl.gz) [新](dev20.jsonl.gz) | 3,072 | 2,757 | 140 | 37 | 12 | 0 → 1 | 0 → 0 |
| 開発 8201199 [旧](before20.jsonl.gz) [新](after20.jsonl.gz) | 2,048 | 1,843 | 74 | 17 | 1 | 0 → 0 | 0 → 0 |
| 設定選択 8201281 [旧](confirm-before20.jsonl.gz) [新](confirm-after20.jsonl.gz) | 3,072 | 2,767 | 110 | 26 | 9 | 2 → 4 | 0 → 0 |
| 設定固定後 8201303 [旧](heldout-before20.jsonl.gz) [新](heldout-after20.jsonl.gz) | 1,536 | 1,378 | 67 | 19 | 6 | 0 → 0 | 0 → 0 |

上3組ではPR #5の行動を第4幕の入口まで共有した。最後の1組は新版でネオーから直接プレイし、旧版を同じ第4幕の入口から再開した。第4幕まで進まなかったランも全件を分母に含めた。全9,728シードと学習用4,608シードの間に重複はない。第4幕に進めた件数が少なく、心臓撃破率の改善を結論づけるには足りない。

## 戦闘判断

- A20の盾と矛、心臓で確定勝利を見つけた手は維持する。他の局面では合法な候補ごとに同じ4通りの仮想の山札を使い、3ターン先まで比較する。山札のサンプルはターン数と固定の定数から作る。実際のランのシードや未来のドローは戦闘判断に入力しない。
- 盾と矛では次の攻撃を生き延び、囲まれている状態を解消し、心臓戦にHPを持ち込める手を高く評価する。心臓戦では次の攻撃周期までに削れるHPを重視し、ポーション消費のペナルティも下げる。
- `scripts.defect_act1 play` で追加指定を省いた場合と `--pre-heart` はPR #5を再現する。`--spire-only` は盾と矛だけ、`--endgame` は盾と矛と心臓に先読みを追加する。
- 以下の実験用オプションは当時の比較条件を再現するため、それぞれ単独で第4幕の先読みも有効にする。`--heart-draft`、`--heart-bloom`、`--heart-elites`、`--fight-cost`、`--heart-relics` の効果は `--endgame` と比べる。

## 何が勝敗を変えたか

`train_seed(8201147, 0, 3166)` の第2幕ボス報酬で、その直前の405手を固定した。PR #5も今回も通常の選択はスキップ。後続のデッキや引き順は選択によって変化する。

| 33階の選択 | PR #5 | 盾と矛だけ変更 | 盾と矛と心臓を変更 |
| --- | --- | --- | --- |
| ハイパービーム | 盾と矛で敗北 | 心臓撃破、残りHP6 | 心臓で敗北 |
| リブート | 連戦2戦目で敗北 | 同左 | 同左 |
| メテオストライク | 心臓で敗北 | 盾と矛で敗北 | 盾と矛で敗北 |
| **スキップ** | 盾と矛で敗北 | 心臓で敗北 | **心臓撃破、残りHP4** |

スキップしたランは盾と矛を抜けてHP39で心臓に入った。心臓戦に先読みを入れると14ターン目に勝った。ハイパービームを指定した場合は逆に勝ちを失った。2つの勝利は同じ親から分かれた別の分岐である。心臓戦の探索方法もこの例を含む訓練データで選んだ。

## カード選択と第3幕の検証

- [学習用4,608ラン](parents.jsonl.gz)のうち953ランが第2幕を突破した。カードかスキップを実際に選べて元の選択とも比較できる848局面を抽出し、同じ局面から[全3,338通り](trials.jsonl.gz)を終局まで実行した。全分岐の合法性と終局をエンジンで再検証した。
- 第4幕に進んだ29シードの[40分岐](spire.jsonl.gz)で盾と矛の判断だけを変更した。心臓到達は7 → 9（新たに5、失ったもの3）。さらに[心臓戦9分岐](heart.jsonl.gz)で心臓戦だけを変更した。3段階の撃破数は0 → 1 → 1。
- 第3幕のボス各戦、第4幕、盾と矛、心臓戦の突入HPと心臓撃破を得点化し、同じ局面内の差をリッジ回帰で学習した。[カード別の比較](credit.json)では、認知偏向を取れる147局面中、スキップと比べて第4幕に新たに進んだものが6件、進めなくなったものが1件だった。
- `--heart-draft` はこの重みを使う。親ごとに分けた5分割交差検証では125局面で選択が変わり、第3幕ボス到達は152 → 153、第4幕進出は18 → 18、心臓到達は4 → 4、撃破は1 → 1。戦闘の調整に使ったシードを含むため、カード選択の比較に限定して読む。
- `--heart-bloom` はマインドブルームで回復を失う選択を第1幕ボスとの戦闘に切り替える。8201281の3,072ランでは第4幕進出が9 → 6、心臓到達が4 → 3に減った。
- `--heart-elites` は上記のイベント変更に加え、第3幕のエリート戦で予告最大ダメージが現在HPとブロックの合計以上なら1ターン先を比較する。2,284戦の14,362ターンで、勝利と残りHP、HP35以上での勝利を予測するモデルを学習した。開発用の計5,120ランで、イベントだけ変更した場合に比べて第3幕ボス到達は202 → 213、心臓到達は4 → 1。3つの実験設定はいずれも既定では無効。

## 第2・3幕の道中でHPを残す実験

`--fight-cost` を付けると、A20の第2・3幕に限って通常戦とエリート戦でも先読みする。確定勝利が見つかった場合はその手を残す。各候補を同じ2通りの仮想の山札でターン終了まで進め、実際に失ったHP、使ったポーション、次ターンから戦闘が終わるまでの予測損失を合算する。先読みには実戦の乱数や未公開の山札順を渡さない。

学習には[親4,608ラン](parents.jsonl.gz)と[第2幕ボス報酬後の3,338通りの続き](trials.jsonl.gz)を使用した。第1〜3幕のボス以外の284,478ターンを抽出し、同じ親の全分岐を同じ区分に置いた。学習3,220、モデル選択686、テスト702シード。テスト44,670ターンで戦闘終了までの正味HP損失の平均絶対誤差は5.25、敗北予測のBrierスコアは0.0297。これは学習用シード内での予測精度で、A20Hの勝率は別途測る。

```sh
uv run --locked python -m scripts.train_defect_fight --device cuda --output runs/fight.npz
uv run --locked python -m scripts.defect_act1 play --level 20 --target 4 --seed 351622773 --episodes 128 --batch 128 --fight-cost --output runs/fights.jsonl.gz
```

推論には[保存済みモデル](../../models/a20/defect/planner/fight.npz)を使う。学習し直す場合は出力ファイルを差し替える。

## 再現手順

学習用の勝利例をネオーから推論し直す。保存済み行動は実行後の照合だけに使う。

```sh
uv run --locked python -m scripts.defect_endgame example
```

新旧の比較と保存した行動の検証。バッチサイズや実行環境の違いで、僅差の候補の選択が変わることがある。

```sh
uv run --locked python -m scripts.defect_act1 play --level 20 --target 4 --seed 8201303 --episodes 1536 --batch 128 --workers 12 --pre-heart --output runs/before.jsonl.gz
uv run --locked python -m scripts.defect_act1 play --level 20 --target 4 --seed 8201303 --episodes 1536 --batch 128 --workers 12 --endgame --output runs/after.jsonl.gz
uv run --locked python -m scripts.ascension_replay experiments/defect-endgame/heldout-before20.jsonl.gz experiments/defect-endgame/heldout-after20.jsonl.gz
```

学習用データを作り直す場合は次の順で実行する。保存済みデータから再学習する場合は、最後のコマンドで `--directory` に `experiments/defect-endgame` を指定する。配布モデルの訓練には `--device cuda` を使った。

```sh
uv run --locked python -m scripts.defect_endgame collect --directory runs/endgame
uv run --locked python -m scripts.defect_endgame branch --directory runs/endgame
uv run --locked python -m scripts.defect_endgame spire --directory runs/endgame
uv run --locked python -m scripts.defect_endgame fit --directory runs/endgame --output runs/defect-model
```
