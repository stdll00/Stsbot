# Stsbot

初代 Slay the Spire の単独戦闘を学習する Python Bot。アイアンクラッドの初期デッキ、アセンション 0、HP 80 で、Cultist または Jaw Worm と戦う。[Apotheosis v1.6.0](https://github.com/StS-Apotheosis/Apotheosis/releases/tag/v1.6.0) の戦闘シミュレーターを使い、PyTorch で方策をゼロから学習する。ゲーム本体、事前学習済みモデル、GPU は不要。

現段階の対象はこの 2 種類の敵との 1 対 1 の戦闘。カード獲得、複数の敵、階層移動、Steam 版の操作は未実装。[先行研究と設計の背景](docs/research-ja.md)も参照。

## まず 1 戦を見る

[uv](https://docs.astral.sh/uv/) を使い、リポジトリのルートで実行する。動作確認環境は Linux x86_64、Python 3.12、CPU。初回は PyTorch などをダウンロードする。標準のキャッシュ先が書き込み禁止のクラウドでは、先に `export UV_CACHE_DIR=/workspace/scratch/sts-uv-cache` を実行する。

```sh
uv sync --locked
uv run --locked python -m stsbot train --reward hp --output runs/hp.pt
uv run --locked python -m stsbot play runs/hp.pt --seed 2026 --start 0
```

`play` では、敵の予告ダメージ、現在のブロック、手札、選択した行動を判断ごとに表示する。`hand=[3, 1, 1]` はストライク 3 枚、防御 1 枚、強打 1 枚。最後の `hp` は戦闘後の回復を含む。`--start` で評価セット内の別の戦闘を指定できる。

## 今のターンで倒せるときの補正

`play` は標準で PPO と簡単なルールを組み合わせる。敵の HP とブロック、手札、残りエナジーから、ストライクの連打、強打、強打後のストライクで倒せるかを毎手確認する。強打後の弱体はすでに弱体中なら二重に計算しない。倒し切れなければ PPO の選択を使う。推論時だけの補正なので、以前のモデルでも再学習は不要。

```sh
# 同じ 1 戦を補正あり・なしで再生。補正が入ると元の行動も表示される
uv run --locked python -m stsbot play runs/hp.pt --seed 3331 --start 6
uv run --locked python -m stsbot play runs/hp.pt --seed 3331 --start 6 --ppo-only
```

HP 報酬で学習した 3 モデル（学習シード 42、43、44）を同じ 10,000 戦ずつで比較した（評価シード 8723）。PPO 単体と補正ありの両方が全勝し、平均終了 HP は 78.28 から 78.69 に増えた。モデルと対戦条件をそろえた 30,000 組中、改善 2,395 組、悪化 0 組。対象は冒頭の 2 種類の敵に限る。

## 学習と評価

```sh
# 勝利だけを報酬にして比較用モデルを作る
uv run --locked python -m stsbot train --reward win --output runs/win.pt

# 同じ対戦条件でランダム、ルールベース、各モデルの PPO 単体と補正あり（+hybrid）を評価する
uv run --locked python -m stsbot eval runs/hp.pt runs/win.pt --episodes 1000 --csv runs/eval.csv

# 短い動作確認とテスト
uv run --locked python -m stsbot train --updates 2 --envs 8 --horizon 32 --output runs/smoke.pt
uv run --locked pytest -q
```

- `train` は進捗を CSV 形式で標準出力に書く。`decisions` は累計判断数、`finished`、`wins`、`mean_hp` はその更新中に終了した戦闘の集計。既定の学習量は 128 並列 × 32 手 × 128 更新で 524,288 手。出力先の既存ファイルは上書きされる。学習済み重みと設定を保存し、`runs/` は Git の対象外。
- `eval` のモデル指定を省くと比較用の 2 方式だけを実行する。ランダムは重複カードを別々に数えて合法手から一様に選ぶ。ルールベースは一撃で倒せる攻撃を優先し、未防御のダメージが 5 以上なら防御し、弱体を付与してから攻撃する。
- 学習中は行動を確率的に選ぶ。評価中の PPO は合法手のうち最も確率の高い行動を選ぶ。評価の乱数シードはエンジンの `eval_seeds` で生成し、学習用と分離する。`eval` の CSV にある `seed` と `index` が `play` の `--seed` と `--start` に対応する。

## 100 戦の勝率を比較する

リポジトリのルートで `bash scripts/benchmark.sh` を実行すると、学習シード 42 で HP 報酬のモデルを作り、同じ 100 戦（評価シード 2026、インデックス 0〜99）を各方式でプレイする。勝率は各方式の勝利数を 100 で割った値。敵別の行ではその敵との対戦数を分母にする。

`runs/ci/` に学習済みモデル（`hp.pt`）、学習ログ（`train.csv`）、各対戦の結果（`fights.csv`）、集計（`results.txt`）が出力される。普段の学習で使う `runs/hp.pt` は変更しない。

## HP を報酬に含める効果

以下は補正を無効にしたときの測定値。評価シードの基準値は 2026、インデックスは 0〜9,999。各方式で同じ 10,000 戦（Cultist 4,915 戦、Jaw Worm 5,085 戦）を評価した。PPO は学習シード 42、43、44 の 3 モデルの平均。死亡時の HP は 0 として集計した。

| 方式 | 勝率 | 平均終了 HP / 80 | 平均判断数 |
| --- | ---: | ---: | ---: |
| ランダム | 81.12% | 38.17 | 17.88 |
| ルールベース | 100% | 77.79 | 11.66 |
| PPO・勝利のみ | 100% | 76.41 | 12.00 |
| PPO・勝利と HP 増減 | 100% | **78.22** | **9.97** |

勝率が同じ条件でも、HP を報酬に加えると平均で 1.81 HP 多く残った。学習シード順の平均終了 HP は勝利のみで 74.78、77.43、77.02、HP 込みで 78.29、78.26、78.11。この結果が他の敵や連戦にも当てはまるかは未検証。

<details>
<summary>表を再現するコマンド（Bash）</summary>

```bash
mkdir -p runs/experiments
for seed in 42 43 44; do
  for reward in hp win; do
    path="runs/experiments/$reward-$seed"
    uv run --locked python -m stsbot train --seed "$seed" --reward "$reward" --output "$path.pt" > "$path.csv"
  done
done
uv run --locked python -m stsbot eval runs/experiments/{hp,win}-{42,43,44}.pt \
  --episodes 10000 --seed 2026 --csv runs/experiments/eval.csv
```

</details>

## 仕組み

- [戦闘環境](stsbot/combat.py) では HP、ブロック、エネルギー、手札と山札のカード別枚数、敵の予告・状態効果などを読み取る。シードや山札の順序はモデルに渡さない。エンジンの合法手を「ターン終了・ストライク・防御・強打」にまとめ、選べない行動の確率を 0 にする。
- [PPO](stsbot/ppo.py) は方策と価値をそれぞれ隠れ層が 2 層のニューラルネットで学習する。`hp` の各手の報酬は `3 × 戦闘勝利 + (回復 HP − 損失 HP) / 80`、`win` は勝利の項のみ。割引率 1、GAE の λ は 0.95。勝利加点は勝利時の 1 回だけ。単独戦闘では階が変わらないため、階層報酬は使わない。
- [評価処理](stsbot/evaluate.py) は並列スロットごとに指定された最初の戦闘だけを集計する。戦闘終了時の HP は `ep_stats`、HP 増減は `events` を使う。自動リセット後の HP が報酬に混ざるのを防ぎ、エンジンエラーや途中打ち切りは実験を停止して知らせる。
