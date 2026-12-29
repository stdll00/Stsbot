# サイレント A20H で複数の未来を比較する

**第1幕を突破するランは増えた。心臓撃破率の改善はまだ確認できていない。** 初回の未選別32,768ランでは、戦闘を既存モデルに任せたまま、序盤のカード選択を変えて2勝できた。別の32,768ランでは、経路の変更と心臓戦の先読みで新たな勝ち筋が見つかった一方、元の手順では勝てたランも落とした。

先読みでは複数の仮想の引きを用意し、各候補を同じ条件で試す。実際のゲームには最初の一手だけを採用し、次の判断では、そこまでの実際の観測からやり直す。

## 試し方

```sh
python -m scripts.silent_forecast control --game 2TTPC1D7SUD7M
python -m scripts.silent_forecast combined --game 2TTPC1D7SUD7M
```

1行目は心臓戦で敗れ、2行目は残りHP44で撃破した例。いずれもネオーからプレイする。`--game` はゲーム内のシード表記を受け取る。指定を外すと `eval_seed` の連番でプレイする。

| 指定 | カード補正 | 経路の先読み | 戦闘の先読み |
|---|---|---|---|
| `control` | なし | なし | なし |
| `draft` | あり | なし | なし |
| `route` | なし | あり | なし |
| `combined` | あり | あり | なし |
| `forecast` | あり | あり | エリート・ボス |
| `heart` | あり | あり | 心臓のみ、ターンごとに判断 |
| `beam` | あり | あり | 心臓のみ、毎回深く読む比較用 |

すべての条件で戦闘のベースは `models/a20/silent/engines.npz` と鍵の保護、道中は `wave7` の非戦闘部分。ポーション温存とボス戦の標的補正は使わない。通常はネオーの選択をモデルに任せる。`--swap` ではボスレリック交換を提示されたら選び、何が出ても集計する。既定モデルとブラウザ版の設定は維持した。

## 同じ32,768開始での比較

`eval_seed(918460, i)` の i=0〜32,767 を順番に使った。訓練・開発群とは別のシードで、鍵を揃えられなかったランも途中で敗れたランも分母に含む。各列は到達件数、最後の列はエンジンの `heart_killed` で確認した撃破件数。経路を決めるときも戦闘は元のモデルに任せた。

| ネオー | 方策 | 17階 | 34階 | 50階 | 51階 | 盾と矛 | 心臓 | 撃破 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 通常 | `control` | 11,359 | 1,270 | 621 | 202 | 53 | 21 | 0 |
| 通常 | `draft` | 12,457 | 1,281 | 638 | 199 | 45 | 17 | 2 |
| 通常 | `combined` | 13,557 | 1,411 | 661 | 208 | 50 | 17 | 2 |
| 交換 | `control` | 10,805 | 1,377 | 664 | 235 | 59 | 30 | 2 |
| 交換 | `draft` | 11,596 | 1,323 | 614 | 224 | 58 | 29 | 0 |
| 交換 | `combined` | 12,688 | 1,421 | 627 | 229 | 60 | 32 | 0 |

通常の `control` と `combined` を比べると、17階到達は2,198件、34階到達は141件増えた。心臓到達は4件減り、撃破は2件増えた（全開始の0.0061%、両側正確 McNemar 検定で p=0.5）。交換時の撃破は逆に2件減った。両条件は同じシードを使っているため、各条件の勝ちを足して勝率にはできない。[各階の集計と対応のある比較](evaluation/summary.json)と[全シードの到達段階](evaluation/milestones.csv.gz)を保存した。

### 勝敗を分けたカード報酬

各行は同じシードの `control` と `combined` で実際の行動が最初に分かれた局面。後続の手順や引きも変わるため、カード単体の効果はこの表だけでは決められない。

| ネオー | ゲームシード | 階 | 元の選択 → 学習後 | 元の結果 → 学習後 |
|---|---|---:|---|---|
| 通常 | `2TTPC1D7SUD7M` | 4 | Cloak And Dagger → Dagger Throw | 56階敗退 → 撃破、HP44 |
| 通常 | `4CIXT5UBFXU7Q` | 5 | Escape Plan → Bane | 50階敗退 → 撃破、HP19 |
| 交換 | `3T4NP463GGMV3` | 2 | Cloak And Dagger → Slice | 撃破、HP12 → 51階敗退 |
| 交換 | `3EHS5KMK0QFML` | 4 | 見送り → Underhanded Strike | 撃破、HP2 → 55階敗退 |

### 経路変更の利点と代償

カード補正を固定して `draft` と `combined` を比べる。通常は経路の先読みで34階まで進めるようになったランが202件、進めなくなったランが72件あり、差し引き130件増えた。心臓到達は1件ずつ入れ替わり、撃破した2件は同じだった。27,027か所で経路を比較し、5,015か所で進路を変えた。仮想プレイは全候補を最後まで試すと229,472回、枝刈り後は189,647回だった。

交換時には34階到達が98件、心臓到達が3件増えた。例えば次の2件はいずれも5階から強化エリートの代わりに休憩所を選んだ。実際の行動が初めて変わるのはこの分岐で、経路を変えたのはその1回だけだった。

| ゲームシード | 仮想プレイで次の部屋を通過（エリート、休憩所） | 実際の最終階（元の経路 → 変更後） |
|---|---|---|
| `4GVRDUT8DSKFI` | 1/4、4/4 | 6 → 56 |
| `3L742R0BFF2MS` | 0/4、4/4 | 50 → 7 |

次の部屋の生存を優先すると、その先で必要なレリックや鍵を取り逃すことがある。表の例は結果を見て選んだ。典型的な改善幅は全件の比較から判断する。

## 戦闘も先読みした場合

交換条件の先頭4,096件で [`combined` と `forecast` を比較した](battle/summary.json)。34階到達は197件から237件に増えた一方、50階は94件から90件、心臓到達は5件から2件に減った。撃破はともに0件。経路と戦闘を合わせた仮想プレイの回数は、全候補を最後まで試す場合の859,392回に対して560,803回で、枝刈りで約35%を省いた。計算時間の短縮率はこれとは異なる。

### 戦闘のどこで探索が役に立つか

道中の影響を除くため、`combined` で盾と矛まで到達した通常50件、交換60件の全件を使い、55階からだけ `forecast` の戦闘判断を有効にした。通常の心臓到達は17件から19件、撃破は2件のまま。交換時は心臓に届くようになった3件と届かなくなった3件があり、合計は32件、撃破は0件のままだった。[110件のゲームシードと各方式の成績](heart/diagnostics.csv)で、55階から戦闘を変えた結果を `from55`、先読みで全候補が敗れた局面数を `winless` に記録した。

心臓戦で先読みした164局面のうち144局面で、試した手がどれも勝てなかった。そこで、`combined` で心臓に到達した同じ49戦を使い、[心臓戦用の探索](../heart-learning/README.md)をサイレントで試した。重みは共通の初期値 `PRIOR` を使い、ウォッチャー用の学習結果は使っていない。

- 全ターンで深く読む `beam` は通常の17戦で1勝を拾い、元の1勝を失った。交換の32戦ではどちらも0勝。
- 心臓戦の初手で一度だけ既存モデルを仮想の4通りで試し、全敗なら深く読むと、元の2勝は維持できた。先ほど拾えた1戦は仮想の4回中3回勝てると判定され、実際には敗れた。CSV の `entry_only_kill` はこの判定で `combined` か `beam` の手順を選んだ場合の結果。心臓戦まで届いていない場合は空欄にした。
- **`heart`** は毎ターン最初の選択で同じ判定をやり直す。既存モデルが1回でも勝てばそのターンを任せ、全敗のときだけ各手で複数ターン先を読む。生存や敵の残りHPで途中の局面にも差をつけられる。仮想の引きは3通り、各引きで最大12候補を次に残す。開幕は第4ターンまで、その後は2ターン先まで進め、実際には最初の一手だけ採用する。

この49戦は方式の検討に使った。[`heart` の検討結果](heart/summary.json)では通常が2勝、交換が0勝で、両方とも `combined` と勝ったシードは同じだった。233ターンのうち199ターンで深く読んだ。どの比較でも各方策が実際に選んだ手順だけを採点した。

次は `beam` が勝ちを拾った例と失った例。[2件の行動列](heart/beam-examples.jsonl.gz)はネオーからの再推論でも心臓戦の手順が一致した。

```sh
python -m scripts.silent_forecast beam --game 36EI5C9M2AH1S
python -m scripts.silent_forecast beam --game 4CIXT5UBFXU7Q
```

## 別の32,768ランでの再検証

心臓戦で深く読む条件を決めた後、`eval_seed(918477, i)` の i=0〜32,767 を通常のネオー選択で比較した。`heart` は `combined` の心臓戦までの行動をそのまま使い、心臓に到達した18件すべてで戦闘をやり直した。どの条件も分母は32,768件。[再検証の集計](validation/summary.json)、[全ランの到達段階](validation/milestones.csv.gz)、[心臓戦18件の比較](validation/hearts.jsonl.gz)、[撃破ランの全手順](validation/wins.jsonl.gz)を保存した。

| 方策 | 17階 | 34階 | 50階 | 51階 | 盾と矛 | 心臓 | 撃破 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `control` | 11,500 | 1,443 | 699 | 221 | 57 | 24 | 2 |
| `combined` | 13,780 | 1,508 | 701 | 187 | 48 | 18 | 2 |
| `heart` | 13,780 | 1,508 | 701 | 187 | 48 | 18 | 2 |

`combined` は `control` より17階到達が2,280件増えた。34階到達は703件増え、638件失った（差し引き65件増、p=0.0805）。50階への到達数はほぼ同じだが、第3幕の最初のボスを越えて51階に進んだ件数は34件減った。両条件では50階まで進めたランの顔ぶれも異なる。次に戦闘を調べるなら、50階の同じ開始状態で手順を比較したい。

各条件の撃破率は0.0061%。`control` → `combined`、`combined` → `heart` のどちらでも1勝を拾い、別の1勝を失った（ともに p=1）。`heart` は101ターン中77ターンで深く読んだ。撃破した全件で、ネオーから再推論した行動列と記録が一致した。

### 心臓戦で勝敗が入れ替わった2件

どちらも結果を見てから選んだ例。実際のゲームでは、各候補を仮想の引きで比較した時点で次の一手を決める。

- **`4RW3ZZQK0ZKQN`**　カード補正だけの `draft` は51階で敗退。`combined` は5階で次の強化エリートを抜けられた仮想プレイが2/4、休憩所が4/4だったため、休憩所に進んだ。実際には心臓まで届いて敗れた。`heart` は同じ手札から第1ターンに Backflip の代わりに Footwork+ を使い、残りHP7で撃破した。
- **`53D4PT2C0T74L`**　`combined` は残りHP33で撃破。`heart` は6ターンとも既存モデルが仮想プレイで全敗し、深く読んだ。第1ターンに Adrenaline の代わりに Wraith Form+ を使い、実際には敗れた。4通りの引きで全敗した場合にも、既存モデルが勝てる可能性は残る。

```sh
python -m scripts.silent_forecast draft --game 4RW3ZZQK0ZKQN
python -m scripts.silent_forecast combined --game 4RW3ZZQK0ZKQN
python -m scripts.silent_forecast heart --game 4RW3ZZQK0ZKQN
```

## 学習と枝刈り

- **カード報酬**　訓練用512ランで、1〜4階、5〜9階、10〜15階の各区間から最初の通常報酬を最大1回使った。1,280局面で各候補と見送りを3通りの共通条件で終局まで試した。計15,396回。カードごとに見送りとの差を平均し、少数の観測しかない推定値はゼロに近づけた。学習用スコアには到達階や各幕の進行も含む。第1幕で[ストライクを除く攻撃手段](../../stsbot/a20/silent_draft.py)が3枚未満のとき、重要なカードを手放さず、差が2点を超える場合だけ元の判断を変更する。
- **経路**　第1・2幕で元の方策がエリートを選び、別の部屋にも行ける場面で、次の部屋を抜けられるか調べる。基本は4通り。エリートを避けるとレリックも失うので、生存回数で2回以上の差を求める。残りを全部勝っても差が届かない候補の計算を止める。
- **`forecast` の戦闘**　エリート・ボスの各ターンに最大1度、元の手を含めて最大3手。対象、強化、コストなどが同じカードの重複を省く。最初の2通りで生存、残りHP、消費ポーションのどれにも利点がない手を省く。これは計算を減らす近似で、未観測の引きで逆転する場合がある。生存回数を優先し、同数ならポーション1個をHP6相当として平均3HP以上の差を求める。全候補が全敗なら元の手を維持する。Red Skull や Meat on the Bone の所持時、ヘクサゴースト戦前など、低HPが有利になる条件ではHPによる優劣を付けない。

実際の行動列を現在の判断まで再生し、コピーに `determinize` を適用する。候補ごとに同じサンプルから開始し、仮想プレイ中には再探索しない。試行用の乱数は階、ターン、そこまでの手数、試行番号などから作る。実際のゲームシードを使うのは本番の初期化や再生時で、先読みする未来はそのシードから選ばない。

観測に欠落がある場合は先読みを見送る。ルーニックドーム所持時は経路と `forecast` の戦闘比較を省く。`heart` と `beam` の心臓戦では敵の隠れた行動も再抽選する `pool_roots` を使い、再抽選ができなければ元の判断に戻す。

`--trials` で経路、`forecast` の各手、`heart` のターン冒頭の試行数を2〜16に変更できる。評価では既定の4を使用した。カード学習と心臓戦で深く読むときの引きはそれぞれ3通りに固定した。

## 開発時に確認した勝ち筋

訓練用の別の4,096開始（`train_seed(918428, i, 0)`）で、交換ありの `combined` は2勝した。いずれも経路の先読みは元の進路を選んだ。先読みの効果を判定するには全開始での比較が必要になる。

| ゲームシード | 交換で受け取ったもの | カード補正 | 撃破時のHP |
|---|---|---|---:|
| `11AIGW32ASH6J` | パンドラの箱 | 変更なし | 11 |
| `2BF7QJBTIQ56Y` | コーヒードリッパー | 1階で Caltrops → Dagger Throw、2階で Cloak And Dagger → Slice | 29 |

両方とも保存した手順を再生し、さらにネオーから単独で再推論して行動列まで一致した。この2件は調整に使ったため本評価から除いた。

## 再現手順

[学習値](draft.json)を保存データから検算する。

```sh
python -m scripts.silent_horizon_fit check
```

元の訓練ラン、仮想プレイ、学習値を順番に生成し直す場合は次を実行する。4分割は独立して処理できる。

```sh
python -m scripts.silent_forecast control --train --seed 918314 --games 512 --output runs/learn/parents.jsonl.gz
for i in 0 1 2 3; do
  python -m scripts.silent_horizon_fit collect --data runs/learn --part "$i"
done
python -m scripts.silent_horizon_fit fit --data runs/learn
```

### 短い評価

比較する条件には同じ `--seed`、`--start`、`--games` を指定する。検証は全ランの実際の行動列を再生し、合法性、終了時のHP、鍵、最終階、心臓撃破を照合する。仮想プレイについては保存された結果から枝刈りと選択を再計算する。

```sh
python -m scripts.silent_forecast control --seed 918460 --games 64 --output runs/example/control.gz
python -m scripts.silent_forecast combined --seed 918460 --games 64 --output runs/example/combined.gz
python -m scripts.verify_silent_forecast --seed 918460 --games 64 --arm runs/example/control.gz --arm runs/example/combined.gz --output runs/example
```

### 大規模な評価と中断再開

`--output-dir` を指定すると2,048ランごと（`forecast` は1,024ランごと）に保存する。中断したら同じコマンドを実行する。番号、シード、方策、交換の指定、試行数、行動数の合わない区間は再利用しない。コード、モデル、バッチ幅を変えるときは新しいディレクトリを使う。検証では `--arm` ごとに1条件分のディレクトリか、開始順のファイルを渡す。

以下はリポジトリ直下での Bash の例。初めに戦闘を固定した6条件を生成する。

```sh
out=runs/silent-forecast
for p in control draft combined; do
  python -m scripts.silent_forecast "$p" --seed 918460 --games 32768 --output-dir "$out/$p"
  python -m scripts.silent_forecast "$p" --seed 918460 --games 32768 --swap --output-dir "$out/$p-swap"
done
python -m scripts.verify_silent_forecast --seed 918460 --games 32768 \
  --arm "$out/control" --arm "$out/draft" --arm "$out/combined" \
  --arm "$out/control-swap" --arm "$out/draft-swap" --arm "$out/combined-swap" \
  --output "$out/evaluation"
```

戦闘の先読みは、交換条件の最初の2ファイルと同じ4,096ランで比較する。

```sh
python -m scripts.silent_forecast forecast --swap --seed 918460 --games 4096 --output-dir "$out/forecast-swap"
python -m scripts.verify_silent_forecast --seed 918460 --games 4096 \
  --arm "$out/combined-swap/00000.jsonl.gz" "$out/combined-swap/02048.jsonl.gz" \
  --arm "$out/forecast-swap" --output "$out/battle"
```

心臓戦だけを変える場合は `--probe-heart` を使う。`combined` の記録を検証し、心臓に届いた全件について56階の直前までの行動を再利用する。心臓戦では実際の最初の手札から `heart` でプレイし直し、心臓に届かなかったランも総数に残す。検討用の49戦と別シードでの再検証を分ける。

```sh
python -m scripts.verify_silent_forecast --seed 918460 --games 32768 --probe-heart \
  --arm "$out/combined" --arm "$out/combined-swap" --output "$out/heart"
for p in control combined; do
  python -m scripts.silent_forecast "$p" --seed 918477 --games 32768 --output-dir "$out/fresh/$p"
done
python -m scripts.verify_silent_forecast --seed 918477 --games 32768 --probe-heart \
  --arm "$out/fresh/control" --arm "$out/fresh/combined" --output "$out/validation"
```

### 保存した記録

各ディレクトリに次のファイルを置いた。

- `summary.json` は到達数、撃破数、探索量、同じシードでの増減と両側正確 McNemar 検定の結果。複数比較の補正はしていない。
- `milestones.csv.gz` は1行が1シードで、列ごとに到達した最後の集計段階を示す。17階未満は `0`、心臓戦で敗れた場合は `56`、撃破した場合は `heart_killed`。各シードの増減を再集計できる。
- `wins.jsonl.gz` は各方策の撃破ランの全行動列。`--wins` で行動を再生し、さらにネオーから1件ずつ再推論して照合できる。推論環境やバッチ幅が変わると、同点に近いカードの選択順が変わる場合がある。
- `--probe-heart` を使った場合の `hearts.jsonl.gz` は、各心臓戦で両方の方策が実際に選んだ手順を対にして保存する。`heart_search` の `wins` はそのターンに既存モデルが仮想の引きで勝てた数で、実際の撃破は `heart_killed` に記録する。

```sh
python -m scripts.verify_silent_forecast --wins experiments/silent-forecast/evaluation/wins.jsonl.gz
python -m scripts.verify_silent_forecast --wins experiments/silent-forecast/validation/wins.jsonl.gz
```
