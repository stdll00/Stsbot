# 宝箱・店・経路の選択を加えた評価

同じ `tactical.npz` と戦闘探索を使用し、`search` と `expedition` を比較した。シード 2026 のインデックス 54000〜54299 で各 300 ラン。合計 1,800 ランで違法手は 0。ディフェクト、ウォッチャー、サイレントの全員が 1 回ずつ Act 3 に到達した。全員とも Act 4 到達と心臓撃破は 0 回。

| キャラと比較記録 | Act 2 到達 | 追加後のみ到達 | 追加前のみ到達 | 両側 p 値 | 平均階 | 追加後の最高階と再生記録 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ディフェクト](defect.csv) | 128 → 143 | 49 | 34 | 0.124 | 17.03 → 19.34 | [42 階](defect.jsonl) |
| [ウォッチャー](watcher.csv) | 57 → 88 | 51 | 20 | 0.000303 | 14.38 → 16.05 | [46 階](watcher.jsonl) |
| [サイレント](silent.csv) | 43 → 69 | 39 | 13 | 0.000410 | 13.57 → 14.89 | [39 階](silent.jsonl) |

Act 2 到達の差を正確 McNemar 検定で評価した。ウォッチャーとサイレントは 3 キャラ分の多重比較を考慮しても差がある。ディフェクトの到達率の改善はこの件数では確定できない。ターン上限や停滞による終了を含めた。Act 3 の件数は少なく、安定して突破できる段階には達していない。

従来は宝箱でレリックも青の鍵も取らずに進むことがあった。新しい設定では報酬を取得し、青の鍵は Act 3 で優先する。ボスレリック、店の購入・削除、休憩所やカード選択にはキャラに応じた優先順位を使う。Act 2 以降のマップでは休憩所やイベントを優先し、強制戦闘を減らす。これらを同時に変更したため、どの処理が何勝分に相当するかは測っていない。

方針の開発にはシード 7021 と過去のログを使用した。最初の 100 ランで緑の鍵への到達可能性を表す列が真偽値でないと分かったため、判定を直して再計測し、200 ランを追加した。表には修正後の数値を記載した。各 JSONL は最高到達階の例で、再推論と行動列の再生の両方を確認した。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for c in defect watcher silent; do
    for mode in search expedition; do
        uv run --locked python -m stsbot.a20 eval "models/a20/$c/tactical.npz" \
            --character "$c" --strategy "$mode" --seed 2026 --start 54000 --episodes 300 \
            --csv "runs/characters/$c/$mode.csv"
    done
    uv run --locked python -m stsbot.a20 replay "experiments/characters/expedition/$c.jsonl" \
        --model "models/a20/$c/tactical.npz" --character "$c"
done
```
