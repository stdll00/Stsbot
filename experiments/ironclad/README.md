# アイアンクラッドの初手を検証する

## 見つかった傾向

Act 1 で攻撃対象が 1 体、被弾予告がなく、未強化の強打とストライクをどちらも使える局面では、**強打を先に出したほうが平均で 0.75 HP 多く残った**。この結果は、同じ局面から最初の 1 枚だけを指定し、その後を同じ AI に任せて得たもの。必ず 2 枚とも使うとは限らない。

探索に使わなかった 200 シードで、該当する最初の局面を被弾予告の有無ごとに 1 ラン最大 1 件ずつ採用した。正の差は強打先行が有利なことを表す。

|被弾予告|比較数|強打先行で HP 増 / 同 / 減|平均 HP 差|平均差の 95% 区間|両側符号検定の p 値|
|---|---:|---:|---:|---:|---:|
|なし|174|28 / 137 / 9|+0.747|+0.207 〜 +1.362|0.00256|
|あり|188|43 / 105 / 40|+0.245|−0.335 〜 +0.830|0.82640|

どちらの条件でも HP 差の中央値は 0。被弾予告ありでストライク先行が有利という探索時の傾向は再現しなかった。両順序で全戦闘に勝利したため、戦闘勝率や最終的な心臓撃破率の上昇を示すデータは得られていない。ポーション使用数は、被弾予告なしの全比較で強打先行が合計 1 本多く、ありでは合計 1 本少なかった。

この AI がどちらかを最初に使った局面に限定した結果で、あらゆる手札やプレイヤーへの適用は未検証。既存の攻略情報との重複もあり得る。

## データと抽出条件

1. [CI の実測](https://github.com/stdll00/Stsbot/actions/runs/49935134413)で得た [100 ラン](records.jsonl)を使用。シミュレーターは Apotheosis v1.6.0、モデルは [転移学習版](../../models/a20/transfer.npz)。評価シード 2026、インデックス 0〜99。心臓撃破は 95 回。
2. 予告が見え、攻撃対象が 1 体のターンに絞る。2 枚のカードの両方が合法で、どちらかを最初のカードとして使った局面を拾う。被弾予告ありはエンジンの最大予告ダメージが現在のブロックを上回る場合。強化済みはカード ID の末尾に `+` を付けて区別する。
3. Act、被弾予告の有無、カードの組み合わせが同じ局面は各ランで最初の 1 件だけを採用。前半 50 ランで 8 件以上あり、同じカードが先に出る割合が 70% 以上の組み合わせから、対象件数の多い順に最大 16 件を抽出した。
4. 後半 50 ランで選択頻度を確認。両方の初手について、同じゲームシードで直前までの行動列を再現してから、その戦闘が終わるまでプレイした。初期カードを除くと 14 候補、延べ 75 件。初期カード込みでは上位 16 候補、延べ 295 件。候補間で同じターンが重なることがある。
5. 初期カードを含む探索で強打先行の平均 HP 差が被弾予告なしで +1.175、ありで −0.783 となった。方向の違いを確かめるため、強打とストライクの組だけを新しい 200 シード（インデックス 100〜299）で調べた。上の表はこの追加検証の結果。目的の局面を収集するため Act 1 だけを進めた。

平均差の区間は各条件のペアごとの HP 差を復元抽出して平均を 10,000 回求めたパーセンタイル区間（乱数シード 42）。符号検定は同値を除く。p 値は多重比較補正前で、探索時の各候補は仮説として扱う。

|対象|集計|各局面の比較|
|---|---|---|
|初期カードを除く|[acquired.csv](acquired.csv)|[acquired-trials.csv](acquired-trials.csv)|
|初期カードを含む|[all.csv](all.csv)|[all-trials.csv](all-trials.csv)|
|強打とストライクの追加検証|[confirmation.csv](confirmation.csv)|[confirmation-trials.csv](confirmation-trials.csv)|

`step` は 0 始まりの判断番号。`preferred` は探索でよく選ばれた側、追加検証ではコマンドで先に指定した側。`followups` はその側を先に出し、同じターンにもう一方も使った回数。`extra_wins` と `extra_potions` は比較対象との差の合計。HP は戦闘終了時の値で、戦闘後の自動回復を含む。

## 再現する

リポジトリのルートから実行する。`discover` の `--model` を省くと選択頻度だけを集計する。別のカードを比較するには `confirm` にゲーム内のカード ID を 2 つ渡す。サイレントなどの記録も同じ形式で扱える。

```sh
uv run --locked python -m stsbot.a20 replay experiments/ironclad/records.jsonl \
    --model models/a20/transfer.npz --seed 2026 --episodes 100
uv run --locked python -m stsbot.a20 discover experiments/ironclad/records.jsonl \
    --model models/a20/transfer.npz --output runs/acquired
uv run --locked python -m stsbot.a20 discover experiments/ironclad/records.jsonl \
    --model models/a20/transfer.npz --include-starters --output runs/all
uv run --locked python -m stsbot.a20 confirm Bash Strike_R \
    --act 1 --seed 2026 --start 100 --episodes 200
```

`discover` の結果は出力先の `report.md`、`preferences.csv` と `trials.csv`、`confirm` の結果は `runs/a20/confirmation/` に保存される。別の仮説を検証するときは探索に使っていないシードやインデックスを選ぶ。
