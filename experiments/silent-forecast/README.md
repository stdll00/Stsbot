# サイレント A20H で複数の未来を比較する

同じ選択肢を複数の引きで試し、実際のゲームでは最初の一手だけを採用する。例えば、進む予定のエリート戦で4回のうち3回倒れ、隣の道では1回しか倒れなければ、隣の道を選ぶ。次の判断ではそこまでの実際の観測からやり直す。

## 試し方

```sh
python -m scripts.silent_forecast combined --swap --game 2BF7QJBTIQ56Y
python -m scripts.silent_forecast forecast --game 11AIGW32ASH6J
```

開発中に選んだ例。先頭のコマンドは戦闘を固定し、ネオーからプレイする。`--game` はゲーム内のシード表記を受け取る。指定を外すと `eval_seed` の連番でプレイする。

| 指定 | カード補正 | 経路の先読み | 戦闘の先読み |
|---|---|---|---|
| `control` | なし | なし | なし |
| `draft` | あり | なし | なし |
| `route` | なし | あり | なし |
| `combined` | あり | あり | なし |
| `forecast` | あり | あり | あり |

すべての条件で戦闘のベースは `models/a20/silent/engines.npz` と鍵の保護、道中は `wave7` の非戦闘部分。ポーション温存とボス戦の標的補正は使わない。`--swap` でネオーのボスレリック交換を選ぶ。何が出るかは選ぶ時点ではわからず、その後の結果を問わず集計する。既定モデルとブラウザ版の設定は維持した。

## 学習と枝刈り

- **カード報酬**　訓練用512開始で、1〜4階、5〜9階、10〜15階の各区間から最初の通常報酬を最大1回使った。1,280局面で各候補と見送りを3通りの共通条件で終局まで試した。計15,396回。カードごとに見送りとの差を平均し、少数の観測しかない推定値はゼロに近づけた。到達階や各幕の進行を含む学習用スコアであり、撃破率の予測値ではない。攻撃手段が3枚未満の第1幕で、重要なカードを手放さず、差が2点を超える場合だけ元の判断を変更する。
- **経路**　第1・2幕で元の方策がエリートを選び、別の部屋にも行ける場面で、次の部屋を抜けられるか調べる。基本は4通り。エリートを避けるとレリックも失うので、生存回数で2回以上の差を求める。残りを全部勝っても差が届かない候補の計算を止める。
- **戦闘**　エリート・ボスの各ターンに最大1度、元の手を含めて最大3手。対象、強化、コストなどが同じカードの重複を省く。最初の2通りで生存、残りHP、消費ポーションのどれにも利点がない手を省く。これは計算を減らす近似で、未観測の引きで逆転する場合がある。生存回数を優先し、同数ならポーション1個をHP6相当として平均3HP以上の差を求める。所持レリックやヘクサゴースト戦前など、低HPが有利になる条件ではHPによる優劣を付けない。

仮想プレイでは実際の行動列を現在の判断まで再生し、コピーに `determinize` を適用する。実行時のサンプルは階、ターン、そこまでの手数、試行番号から作る。実際のゲームシードはサンプルの選択に使わない。各候補を同じサンプルから開始し、仮想プレイ中の再探索を禁止する。観測の欠落やルーニックドームがあるときは経路・戦闘の先読みを見送る。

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

評価の短い例。比較する条件には同じ `--seed`、`--start`、`--games` を指定する。大規模な比較では各条件を分割できる。`--arm` の後ろに開始順にファイルを並べる。検証時は全ランを再生し、途中の到達と実際の心臓撃破を別々に集計する。

```sh
python -m scripts.silent_forecast control --seed 918460 --games 64 --output runs/example/control.gz
python -m scripts.silent_forecast combined --seed 918460 --games 64 --output runs/example/combined.gz
python -m scripts.verify_silent_forecast --seed 918460 --games 64 --arm runs/example/control.gz --arm runs/example/combined.gz --output runs/example
```
