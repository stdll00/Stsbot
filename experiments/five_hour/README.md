# RTX 4070 での追加学習

## 最終結果

モデル単体の平均到達階は 3 キャラとも上がった。ウォッチャーは先読みなしで大きく伸び、ディフェクトは先読み付きで Act 3 到達が増えた。サイレントは Act 2 までの進行が改善した一方、Act 3 到達には改善が見られなかった。この 3 キャラの心臓撃破は全条件で 0 回。アイアンクラッドは 1,000 組で前回版 925 勝、今回版 924 勝、公開教師 923 勝だった。

以下はすべて 1,000 組あたりの前回版 → 今回版。平均到達階の差の括弧内は、同じゲームシードの組を単位としたブートストラップ 95% 区間。NumPy の `default_rng(43983)` で 1,000 組を復元抽出し、10,000 回の平均差の 2.5、97.5 パーセンタイルを使った。多重比較の補正はしていない。

| キャラと行動選択 | 平均到達階 | 平均差と 95% 区間 | Act 2 | Act 3 | 50 階以上 | Act 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ディフェクト単体](defect-none.csv) | 21.314 → 25.293 | +3.98（3.36〜4.59） | 615 → 815 | 17 → 36 | 0 → 6 | 0 → 0 |
| [ディフェクト先読み](defect-adaptive.csv) | 25.601 → 27.114 | +1.51（1.04〜2.00） | 768 → 806 | 75 → 112 | 11 → 22 | 2 → 5 |
| [ウォッチャー単体](watcher-none.csv) | 15.889 → 25.108 | +9.22（8.58〜9.86） | 312 → 721 | 4 → 95 | 0 → 12 | 0 → 0 |
| [ウォッチャー先読み](watcher-adaptive.csv) | 21.291 → 21.850 | +0.56（0.09〜1.04） | 590 → 622 | 46 → 42 | 2 → 4 | 0 → 1 |
| [サイレント単体](silent-none.csv) | 16.985 → 21.480 | +4.50（3.97〜5.02） | 354 → 629 | 3 → 3 | 0 → 1 | 0 → 0 |
| [サイレント先読み](silent-adaptive.csv) | 21.133 → 21.669 | +0.54（0.12〜0.93） | 569 → 617 | 24 → 20 | 2 → 2 | 0 → 0 |

今回の重みは各キャラの `models/a20/<キャラ名>/refined.npz`。前回版には `individual.npz` を用い、ディフェクトの先読みのみ `forecast.npz` を用いた。採用した行動方針はディフェクトが `five-hour` の 26 周目、ウォッチャーが `five-keys` の 31 周目、サイレントが `five-keys` の 33 周目。3 キャラとも今回再学習した予測器が選ばれた。終盤の 3 本目も同じ手順で評価したが、最終選択には残らなかった。比較した全ランで違法手は 0 件。

Act 3 到達が今回版だけだった組と前回版だけだった組は、ウォッチャー単体で 92 対 1、ディフェクトの先読みで 68 対 31。サイレントの先読みでは 10 対 14、ウォッチャーの先読みでは 22 対 26 で、両者は平均到達階が改善しても Act 3 到達数は減っている。

## 学習方法

キャラごとに重み、対戦データ、最適化器を分離した。既存の重みとモデル指定を省略した場合の挙動は維持した。A20H でネオーから開始し、初期デッキを選別せず、上限による終了も敗戦に含めた。

2026 年 12 月 18 日 9 時 35 分 10 秒から 14 時 35 分 15 秒までの 5 時間 5 秒に、RTX 4070 で以下の PPO 学習を実行した。終了したランのみを集計し、手数には終了前のランも含めた。アイアンクラッド、戦闘コスト予測の訓練用ラン、評価ラン、短い試運転と並列数の計測はこの集計から除外した。学習中の探索を含むプレイで 3 キャラの心臓撃破は 0 件だった。

| キャラ | 手数 | 終了ラン数 |
| --- | ---: | ---: |
| ディフェクト | 106,422,272 | 375,417 |
| ウォッチャー | 103,964,672 | 411,915 |
| サイレント | 100,646,912 | 360,662 |
| 計 | 311,033,856 | 1,147,994 |

[学習ログと重みの SHA-256](training.json)と[GPU の測定記録](gpu.csv)を収録。開始約 5 分後から約 30 秒ごとに 590 回計測した GPU 全体の使用率は平均 25.2%、温度は最高 58℃だった。

### ディフェクト、ウォッチャー、サイレント

前回の `individual.npz` を固定し、元の行動スコアに加える補正と、局面の価値を予測するネットワークを PPO で学習した。手札、所持レリック、デッキ、敵、パワー、イベントなど、その時点で公開されている情報を使う。パディングした候補は選択できない。行動が一つに決まる局面では価値だけを学習し、同じスロットで次のランが始まっても報酬は混ぜない。

1 台の GPU 上で次の 2 条件を並行して走らせ、各プロセス内で 3 分ごとにキャラを交代した。どちらも 512 環境で新たにプレイし、1 回の収集につき 4 エポック更新した。対戦と特徴量の作成は CPU、推論と重みの更新は CUDA で行った。

| ディレクトリ | 報酬の特徴 | 収集する手数 / 環境 | 開始シード |
| --- | --- | ---: | ---: |
| five-hour | HP の増減、到達階、戦闘、ボスと心臓の撃破 | 48 | 733091 |
| five-keys | 鍵を取り逃した場合のペナルティ、レリック入手とカード強化の報酬も追加 | 64 | 748253 |
| five-extra | 中間評価で選んだ重みから、five-keys と同じ報酬で追加学習 | 48 | 929310 |

### 並列化の計測

[各 60 秒の実測](parallel.json)。2 本の本学習中に別シードの短い学習を加え、1 秒弱ごとに GPU 全体を測定した。処理速度は区間中に更新を終えた手数の合計を 60 で割ったもの。手数は 512 環境の合計で、同じ手を 4 エポック使っても 1 回と数えた。

| 学習プロセス数 | 合計手数 / 秒 | 元の 2 本の手数 / 秒 | GPU 使用率の平均 | 最大 VRAM 使用量 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 24,849 | 24,849 | 31.7% | 7,087 MiB |
| 3 | 36,181 | 23,893 | 38.3% | 8,638 MiB |
| 4 | 39,595 | 19,115 | 43.6% | 10,466 MiB |

3 本目の 1 更新は平均 2.004 秒。対戦の収集が 1.209 秒で、このうち CPU の特徴量計算が 0.686 秒、エンジンが 0.262 秒。残りの収集時間には推論、メモリ転送、同期待ちなどが含まれる。収集後の PPO 更新は約 0.795 秒だった。別々のモデルを学習する場合、3 本並列は合計手数が 2 本時より約 46% 増えた。4 本並列は合計がさらに約 9% 増えたが、元の 2 本の処理速度が 2 本時の約 77% に下がった。キャラ、局面、CPU 負荷、更新の区切りによる変動を含む短時間の測定。特定の 1 モデルの学習が 46% 速くなる意味ではない。

この結果から最後の約 32 分は 3 本で進めた。追加分は 26 周目までの第 2 開発セットの結果で選んだ各キャラの重みを読み込み、最適化器を新規に作って学習率を通常の 30% に設定した。14:35 ごろの終了予定はそのままにした。短い速度測定用の重みは最終候補から除外した。

学習時には先読みを使わない。`none` はモデルだけでプレイする。`adaptive` では従来のキャラ別ルールと、非公開の山札順や乱数を引き直した盤面での先読みを使う。先読みがモデルの行動を上書きすることがある。

先読み用の戦闘コスト予測器も別に学習した。前半の重みで各 2,520 ランを新規に収集し、先頭 2,280 ランで訓練、残る 240 ランで 24 エポックから選択した。目標値はターン開始時から戦闘終了までの HP 純減に使用ポーション 1 本あたり 5 を加えたもの。敗戦時の終了 HP は −20 とした。

| キャラ | 学習ターン数 | 従来の平均絶対誤差 | 再学習後の平均絶対誤差 |
| --- | ---: | ---: | ---: |
| ディフェクト | 123,698 | 7.77 | 6.84 |
| ウォッチャー | 95,548 | 8.13 | 7.23 |
| サイレント | 112,211 | 7.14 | 6.11 |

### 検証と選択

- [開発用シード 80381 の各 200 ラン](development.csv)で保存した 213 個の重みを単体で評価した。評価点は各ランの到達階に Act 3 到達で 10、Act 4 到達でさらに 20、心臓撃破でさらに 50 を加算した平均。心臓撃破がまれなため、途中の進行も重視した。
- 最初の 2 条件は 1〜13 周、14〜20 周、21〜26 周、27 周以降の 4 区間に分け、3 本目は全 4 周を 1 区間とした。各区間で最高得点の重みを選び、キャラごとに 9 候補を残した。[別の開発用シード 80384 の各 320 ラン](validation.jsonl)で、モデル単体、従来の予測器を使う先読み、再学習した予測器を使う先読みを評価した。単体と先読みの評価点の平均が最も高い組み合わせを採用した。
- 最終比較はシード 80383 のインデックス 0〜999。各キャラで前回版と今回版のゲームシードが一致することを確認した。単体は 100 並列、先読みは 40 並列。最終比較の結果は選択スコアに含めていない。

### アイアンクラッド

固定したエンコーダーから戦闘、報酬、その他の 3 系統のスコアを計算する部分を再学習した。新しい 112 ランのうち 96 ラン、97,510 局面を使い、射影ランクを 224 から 252 に拡大した。別の 16 ラン、16,832 局面で教師と選択が一致した回数は、旧 `transfer.npz` が 14,141、前回の `grouped.npz` が 16,819、今回が 16,832 だった。

前回版と今回版には同じ `survival` 補助を適用した。両者が同じ手を選び続ける間はエンコーダーと対戦を共有し、1 回でも異なる候補を選んだ場合は前回版を最初から独立に実行した。公開教師の成績は[既存の記録](../ironclad/survival/paired.csv)から同じシードを照合した。教師には同じ生存補助がなく、過去の補助機能の開発にも使った区間なので、純粋なモデル間の未知シードでの優劣は判断できない。

評価シード 2026 の 12000〜12999 で心臓撃破は [前回版 925 回、今回版 924 回、公開教師 923 回](ironclad.csv)。前回版と今回版で行動列が変わったのは 338 ラン、勝敗が異なったのは 12754 の 1 ラン。教師と今回版で勝敗が異なったのは 12328 の 1 ラン。どちらも 1,000 組中の差が 1 勝だけで、優位性を示すには不十分だった。前回版を引き続き推奨する。[前回版](ironclad-previous.jsonl.gz)と[今回版](ironclad-candidate.jsonl.gz)の全 2,000 ランを再生して確認した。

## 同梱の重みで再評価する

リポジトリのルートから PowerShell で実行する。推論には CPU 版の PyTorch も使える。アイアンクラッドを再プレイする場合は、固定した公開エンコーダーのファイルも必要になる。

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = (Get-Location).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
foreach ($c in "defect","watcher","silent") {
    $dir = "models/a20/$c"
    $prior = if ($c -eq "defect") { "forecast" } else { "individual" }
    & $python -m stsbot.a20 eval "$dir/individual.npz" "$dir/refined.npz" --character $c --strategy none --seed 80383 --episodes 1000 --batch-size 100 --csv "runs/check/$c-none.csv"
    & $python -m stsbot.a20 eval "$dir/$prior.npz" "$dir/refined.npz" --character $c --strategy adaptive --seed 80383 --episodes 1000 --batch-size 40 --csv "runs/check/$c-adaptive.csv"
}
& $python -m stsbot.a20 replay experiments/five_hour/ironclad-previous.jsonl.gz --model models/a20/grouped.npz --seed 2026 --start 12000 --episodes 1000
& $python -m stsbot.a20 replay experiments/five_hour/ironclad-candidate.jsonl.gz --model models/a20/grouped252.npz --seed 2026 --start 12000 --episodes 1000
```

## 追加学習を実行する

[前回の CUDA 版 PyTorch の導入手順](../individual/README.md)を参照。今回の環境は Windows、PyTorch 2.11.0+cu128、self-sts-engine 1.6.0。出力先には空いている名前を使う。各 PowerShell で上の変数 4 つを設定する。下の学習コマンド 2 本は別々の端末で、2 本目を約 100 秒遅らせて開始した。Windows の自動スリープ抑止は学習プロセスの実行中のみ有効。電源プランの設定は変えない。

```powershell
& $python -u -m stsbot.a20.long_train --output runs/five-hour --seconds 18000 --interval 180
& $python -u -m stsbot.a20.long_train --output runs/five-keys --seconds 17903 --interval 180 --seed 748253 --objective heart --horizon 64 --characters silent defect watcher
```

下の処理は別の端末で行う。`select_policy.py` は `--wait` を付けると学習中から評価し、両方の `complete.json` を検出して残りの重みを評価すると終了する。経過時間を基準に切り替えるため、同じ機材でも各区間の更新回数や得られる重みは変わりうる。

```powershell
& $python -u -m stsbot.a20.grouped_train --output runs/five-hour/ironclad --seed 733094 --episodes 112 --holdout 16 --rank 252 --workers 4
& $python -u experiments/five_hour/compare_ironclad.py runs/five-hour/ironclad/grouped.npz --output runs/five-hour/ironclad/eval
& $python -u experiments/five_hour/select_policy.py runs/five-hour runs/five-keys --output runs/five-hour/comparison.csv
& $python -u experiments/five_hour/refit.py runs/five-hour/defect/step-007.npz runs/five-hour/watcher/step-005.npz runs/five-hour/silent/step-009.npz --output runs/five-hour/refit
```

続いて期間別に候補を選ぶ。各区間の終了までの重みが揃っていれば、後続の学習を止めずに実行できる。`finalize.py` が保存する `selected.json` は開発用シードだけで決定される。テストは決定後に行い、重みの SHA-256 が同じなら保存済みの結果を再利用する。

```powershell
$root = "runs/five-hour"
& $python experiments/five_hour/validate.py $root 1 13
& $python experiments/five_hour/validate.py $root 14 20
& $python experiments/five_hour/validate.py $root 21 26
$logs = @("$root/validation-01-13.jsonl","$root/validation-14-20.jsonl","$root/validation-21-26.jsonl")
& $python experiments/five_hour/finalize.py $root @logs --output "$root/cache2"
```

3 本目は本学習の残り時間に合わせて `--seconds` を指定した。初期化に使ったのは `cache2` に保存した各キャラの重み。最終区間の `0` は、各プロセスの最終保存時点までを意味する。

```powershell
$extra = "runs/five-extra"
& $python -u -m stsbot.a20.long_train --output $extra --seconds 1894 --interval 160 --seed 929310 --initial "$root/cache2" --memory-fraction 0.20 --objective heart
& $python experiments/five_hour/select_policy.py $extra --output "$extra/comparison.csv"
& $python experiments/five_hour/validate.py $root 27 0
& $python experiments/five_hour/validate.py $root 1 0 --extra $extra
& $python experiments/five_hour/finalize.py $root @logs "$root/validation-27-end.jsonl" "$extra/validation-01-end.jsonl" --output "$root/final"
```

次回、各キャラを同時に 1 本ずつ学習する場合は、`--characters defect` のように 1 キャラを指定した `long_train` を別々の端末で起動し、出力先とシードを分ける。キャラ間で重みは共有しない。VRAM 使用量は対戦の状態でも変動する。`--memory-fraction` は各プロセスの PyTorch アロケーターに対する上限で、CUDA 自体や画面表示の使用量は対象外。
