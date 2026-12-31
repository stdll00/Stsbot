# Apotheosis 公開モデルによるサイレント A20H

**未使用の1,024開始で939回、心臓を撃破した（91.7%、95% Wilson区間 89.8〜93.2%）。** 先読みや補助を使わず、公開モデルの判断だけでネオーから最後までプレイした。本家の公表値91.0%（40万ラン）は、この区間に入る。

これは [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) が v2.0.0 で公開した `silent_sbc3` の成績で、このリポジトリで学習したモデルの成績ではない。既定の方策とブラウザ版は変えていない。

## 結果

`eval_seed(973101, i)` の i=0〜1023。シード、件数、判定方法は実行前に決めた。途中で敗れたランもすべて分母に含む。ターン数や手数の上限で終わったランはなく、敗戦85件はすべて死亡だった。

| 到達点 | 到達数 / 1,024 |
|---|---:|
| 17階 | 984 |
| 33階 | 971 |
| 34階 | 966 |
| 50階 | 961 |
| 51階 | 958 |
| 55階（盾と矛） | 954 |
| 56階（心臓） | 954 |
| 心臓撃破 | **939** |

敗戦85件のうち40件は16階までに起きた。うち20件は16階のボス戦。心臓戦での敗戦は15件。17階以降で心臓に届かなかったのは30件だった。

従来の最良の方策は[32,768開始で0〜2勝](../silent-forecast/README.md)。シードとエンジンの版が違うので対応のある比較ではないが、差は桁違いに大きい。

[全開始の結果](runs.csv)、[全行動](runs.jsonl.gz)、[集計](summary.json)を保存した。

## 確認したこと

- 全1,024ランの行動をエンジンで再生し、合法性、終局、階、HP、手数、撃破の有無が一致した。
- 推論の行列計算をGPUでまとめて行った。別の8ラン（16,673手）を公開コードのCPU版でもプレイし、全手が一致した。本番の敗戦48件と勝利48件からも8,739手を抜き出してCPUで計算し直し、不一致は0件。
- その8ランでは、エンジンのカード設定を公開時の `masked:implemented` から `exact` に替えても全手が同じだった。
- モデルには公開情報の観測だけを渡している。実際の山札順やシードは渡していない。

実機のゲームでは試していない。シミュレーター上の成績である。

## 再現する

エンジン2.0.0は、既存の実験が使う1.6.0と観測の形式が違う。`pyproject.toml` は1.6.0のまま残し、別の環境に入れる。モデルとコードはコミット `ee9b705d245a5c037a0f22a81c981343b9220806` のもので、スクリプトが SHA-256 を照合する。

```sh
python -m venv runs/silent-upstream/.venv
runs/silent-upstream/.venv/Scripts/python -m pip install numpy==2.3.5
runs/silent-upstream/.venv/Scripts/python -m pip install --no-deps \
    https://github.com/StS-Apotheosis/Apotheosis/releases/download/v2.0.0/self_sts_engine-2.0.0-cp311-abi3-win_amd64.whl
```

エンジンの SHA-256 は `456af3584cd8596e22053ae443b63d14593b5ab6801656659dafdb730f463762`。次のファイルを、本家と同じ階層で `runs/silent-upstream/teacher/` に置く。

- `python/sts_bridge/net.py`
- `models/silent_sbc3/agent.json`
- `models/silent_sbc3/agent.npz`

```sh
# CPU。1ランに約200秒（8並列を2組同時に動かしたときの実測）
runs/silent-upstream/.venv/Scripts/python -m scripts.silent_upstream play runs/silent-upstream/new.jsonl

# GPU。PyTorch は既存の環境のものを使い、エンジンだけ2.0.0に差し替える
PYTHONPATH=runs/silent-upstream/.venv/Lib/site-packages \
    .venv/Scripts/python -m scripts.silent_upstream play runs/silent-upstream/new.jsonl --workers 10 --slots 12 --gpu

runs/silent-upstream/.venv/Scripts/python -m scripts.silent_upstream verify experiments/silent-upstream/runs.jsonl.gz
```

RTX 4070 と i7-13700 で、1,024ラン（2,005,041手）に38分19秒かかった。同じ出力先で実行し直すと、終わったランを飛ばして続ける。

## 次に試すこと

1. このモデルを教師にして自作モデルを学習する。→ [実施済み](../silent-transfer/README.md)。同じ1,024開始で938勝。
2. 本家の軽い先読みを加える。公表値は96.6%（1,024ラン中989勝）で、このリポジトリでは未検証。

モデルとコードのライセンスは MIT（© Apotheosis の作者）。重みとコードはこのリポジトリに含めていない。
