# ブラウザ版 v1.1 の比較

[戦績とモデルの更新履歴](https://stdll00.github.io/Stsbot/#versions) の3キャラを student から paired に更新。アイアンクラッドは引き続き grouped v1.0 を使う。

各キャラで同じ1,000シードを新旧両方でプレイした。初代 A20H、ネオー開始、鍵補助・先読みなし。表のリンクから各シードの到達階、幕、終了理由を確認できる。

| キャラ | 平均到達階 v1.0 → v1.1 | 第2幕進出 | 第3幕進出 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: |
| [サイレント](silent.csv) | 9.71 → 16.46 | 1 → 338 | 0 → 2 | 0 → 0 |
| [ディフェクト](defect.csv) | 10.41 → 20.74 | 4 → 596 | 0 → 17 | 0 → 0 |
| [ウォッチャー](watcher.csv) | 8.58 → 14.79 | 2 → 282 | 0 → 1 | 0 → 0 |

## 評価手順

最初に評価シード 52836174 の先頭100ランで student、paired、specialist、tactical を比較し、3キャラとも平均到達階が最も高い paired を選んだ。表は選定後に別の評価シード 519832017 で測定した結果。新旧合計6,000ランで違法手は0件。v1.1 のサイレントで4件、ディフェクトで22件のターン上限・停滞があり、いずれも敗北として含めた。

測定環境は PC の PyTorch、CPU、100ラン単位。ブラウザは同じ重みと[特徴量](../../stsbot/a20/features.py)を使い NumPy で1局面ずつ計算する。浮動小数点演算の差で行動が変わる場合がある。PC での比較と各ブラウザに保存する戦績は別集計。

```powershell
foreach ($hero in 'silent','defect','watcher') {
    python -m stsbot.a20 eval models/a20/$hero/student.npz models/a20/$hero/paired.npz --character $hero --no-assist --episodes 1000 --seed 519832017 --csv runs/$hero-v11.csv
}
```

[バージョンの更新手順](../../docs/model-versions-ja.md)
