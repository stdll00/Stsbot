# RTX 4070 での A20H キャラ別学習

4キャラを独立に学習した。学習済みモデルの推論はCPUで動作する。公開教師を上回る心臓撃破率は今回の評価では確認できず、モデルを省略したときの挙動は従来どおりにした。

全ランをネオーから開始し、初期デッキの選別なしで評価した。停滞とターン上限は敗戦に含む。違法手は0件。学習には `train_seed`、通しプレイの評価には `eval_seed` を使った。[学習曲線と重みのSHA-256](training.json)も保存した。

## アイアンクラッド

評価シード2026のインデックス10000〜10099。旧版と教師の数値は[既存の1万組の記録](../ironclad/survival/paired.csv)の先頭100組から、ゲームシードの一致を確認して取得した。既存の生存補助の開発でも使われた範囲を含む。[今回の比較表](ironclad.csv)と[全行動の記録](ironclad.jsonl.gz)を参照。

| モデル | 推論時の補助 | 心臓撃破 |
| --- | --- | ---: |
| transfer.npz | なし | 89/100 |
| transfer.npz | survival | 90/100 |
| grouped.npz | survival | 94/100 |
| Apotheosis pi3c10 | なし | 94/100 |

新版は平均55.45階、Act 4到達94回。全100件をシミュレーターで再生して検証した。旧既定版との比較で新版のみの勝利は6回、旧版のみの勝利は2回。両側の正確McNemar検定で p = 0.289。教師とは全シードの勝敗が一致した。教師と新版では推論時の補助の有無が異なるため、モデル単体の優劣は判断できない。

[学習コード](../../stsbot/a20/grouped_train.py)では、従来の `transfer.npz` と生存補助による20ランのうち16ラン、15,654局面を学習に使用。教師の固定エンコーダーで盤面を表現し、教師の方策行列から各局面の採点ベクトルを生成した。戦闘中、報酬、その他の3系統で、正則化を加えた低ランク回帰をGPU上で解いた。教師の方策行列を読むのは学習時のみ。推論は固定エンコーダーと学習した3系統の重みで行う。[Apotheosis のライセンス](../../models/a20/Apotheosis-LICENSE.txt)を同梱した。

残り4ランの4,040局面で、同じエンコーダー出力に教師の採点を適用した際の選択との一致は、旧版3,450件、ランク192で4,036件、採用したランク224で4,039件。勝率とは別の指標である。

## ディフェクト、ウォッチャー、サイレント

各キャラの `paired.npz` と `adaptive` で集めた384ランのうち、352ランで学習し、32ランを学習停止時点の選択に使った。キャラ間で重みや対戦データを混ぜていない。

- **forecast.npz** は元の行動方策を固定し、ターン開始時から戦闘終了までのコストを予測するネットワークを追加した。コストはHPの純減にポーション1本あたり5を加え、敗戦時は終了HPを−20として計算した。24エポックのうち検証時の平均絶対誤差が最小の重みを採用した。
- **individual.npz** は同じ予測器に加え、行動方策も追加学習した。従来のカード・ポーション別の重みに、Act 1で終了したランは1倍、Act 2は1.5倍、Act 3以降は3.5倍を掛けた。複数の合法手がある局面での検証一致率を2・8エポック目で比べ、3キャラとも8エポック目を採用した。

先読みは公開情報から複製し、非公開の山札順と乱数を引き直した盤面で行う。次の戦闘ターンに進んだ候補のみ、元の点数にコスト予測を混ぜる。勝利、死亡、途中の枝刈りは従来の採点を維持した。混合比は開発シード97611の各160ランで0.5と0.85を試し、ディフェクトで0.85、他の2キャラで0.5とした。被弾の重みの変更やAct 2以降に限る案も試したが、下表では元の被弾設定を維持し、全Actで使った。

### 先読みあり

[全1,200組](adaptive.csv)はシード97612、各キャラのインデックス0〜399、40並列、すべて `adaptive`。表は旧版、予測追加、予測と方策の両方を学習した版の順。両方を学習した版は同じ評価セットを使った追加比較。

| キャラ | 平均到達階 | Act 2到達 | Act 3到達 | 50階以上 |
| --- | ---: | ---: | ---: | ---: |
| ディフェクト | 24.81 → 25.00 → 25.02 | 285 → 292 → 293 | 28 → 31 → 28 | 7 → 3 → 4 |
| ウォッチャー | 19.39 → 20.94 → 21.05 | 197 → 225 → 229 | 8 → 14 → 14 | 1 → 2 → 1 |
| サイレント | 19.81 → 20.42 → 20.36 | 202 → 213 → 215 | 5 → 11 → 12 | 0 → 1 → 0 |

全設定でAct 4到達と心臓撃破は0回。ウォッチャーの旧版と両方を学習した版では、Act 2到達が新版のみ63回、旧版のみ31回（両側の正確McNemar検定で p = 0.00126）。Act 3到達は新版のみ8回、旧版のみ2回（p = 0.109）。いずれも多重比較の補正前の値。ディフェクトは50階到達が減っており、終盤の改善は確認できない。

### 先読みなし

[全1,200組](standalone.csv)はシード97613、インデックス0〜399、100並列。`--strategy none` では予測器も使わない。旧版 `paired.npz` と追加学習した `individual.npz` を比較した。全キャラともAct 4到達と心臓撃破は0回。

| キャラ | 平均到達階 | Act 2到達 | Act 3到達 |
| --- | ---: | ---: | ---: |
| ディフェクト | 20.28 → 21.34 | 231 → 235 | 5 → 12 |
| ウォッチャー | 15.04 → 15.87 | 119 → 134 | 0 → 0 |
| サイレント | 15.98 → 16.57 | 131 → 139 | 0 → 2 |

## 再現手順

Windows、Python 3.12、PyTorch 2.11.0+cu128、self-sts-engine 1.6.0、RTX 4070で実行した。リポジトリのルートでPowerShellを使う。既存のGPU環境を使う場合は最初の2行を省く。通常の `uv sync --locked` はCPU版のPyTorchを入れるため、GPU版を使う間は仮想環境のPythonを直接呼ぶ。

```powershell
uv sync --locked --no-install-package torch
uv pip install "torch==2.11.0+cu128" --index https://download.pytorch.org/whl/cu128
$python = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
& $python -m stsbot.a20.grouped_train
foreach ($char in "defect","watcher","silent") {
    & $python -m stsbot.a20.forecast_train --character $char
}
```

両コマンドとも保存先は `runs/solo/<キャラ名>/`。収集済みの同じ学習データを使うには `--reuse` を追加する。CUDAがない環境での小規模な確認には `--device cpu` が使える。

同梱のモデルを再評価する場合は次を実行する。新しく学習したモデルを試す場合はファイルの参照先を `runs/solo/` 以下に替える。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m stsbot.a20 heart models/a20/grouped.npz --strategy survival --seed 2026 --start 10000 --episodes 100 --workers 9 --output runs/solo/ironclad/new.jsonl
& $python -m stsbot.a20 replay experiments/individual/ironclad.jsonl.gz --model models/a20/grouped.npz --seed 2026 --start 10000 --episodes 100
foreach ($char in "defect","watcher","silent") {
    $dir = "models/a20/$char"
    & $python -m stsbot.a20 eval "$dir/paired.npz" "$dir/forecast.npz" "$dir/individual.npz" --character $char --strategy adaptive --seed 97612 --episodes 400 --batch-size 40 --csv "runs/solo/$char/adaptive.csv"
    & $python -m stsbot.a20 eval "$dir/paired.npz" "$dir/individual.npz" --character $char --strategy none --seed 97613 --episodes 400 --csv "runs/solo/$char/standalone.csv"
}
```

Windowsでは従来のウォッチャーとディフェクトの勝利例で、同じカードが複数枚あるときに選択位置だけが保存記録と異なる場合があった。変更前のコードでも再現した。再現テストは異なる行動番号を検出すると、同じ操作・対象、位置以外のカード情報とモデルの点数の一致を要求し、全手の観測データとハッシュ、終了結果を比較する。
