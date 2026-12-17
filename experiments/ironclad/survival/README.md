# アイアンクラッドの生存補助

転移学習モデルに鍵の取得と致死手の回避を組み合わせた `survival` を `heart` の既定にした。A20H、評価シード 2026、インデックス 10000〜19999 の同じ 1 万ランで、心臓撃破は **9,261 → 9,272 件**。教師との差は 109 件残っている。[シード単位の比較](paired.csv)を収録した。

| 設定 | 列名 | 心臓撃破 | 撃破率 |
| --- | --- | ---: | ---: |
| 転移学習モデル単体 | transfer | 9,241 | 92.41% |
| 転移学習＋鍵の取得 | keys | 9,261 | 92.61% |
| 転移学習＋生存補助（鍵を含む） | survival | 9,272 | 92.72% |
| DAgger 単体 | dagger | 9,254 | 92.54% |
| DAgger＋鍵の取得 | dagger_keys | 9,269 | 92.69% |
| Apotheosis pi3c10 | teacher | 9,381 | 93.81% |

[5 時間の追加学習後の比較](dagger.md)では、補助なしの DAgger と転移学習モデルで勝敗が分かれたのは 461 対 448（両側の正確 McNemar 検定で p = 0.691）。既定の重みは `transfer.npz` を維持した。DAgger の鍵の取得補助では [21 件の選択が変化](dagger-keys.jsonl.gz)し、15 件を救えた。DAgger と生存補助の組み合わせは未計測。

## 公開情報から手を変える条件

[前の実験](../losses/README.md)では次のターンに残る HP を増やしても最終勝率は伸びなかった。今回は防御を一律に追加する処理を外し、次の条件で介入した。鍵の取得は従来通り有効。

| 最初に介入した理由 | 行動が変わったラン | 新たに心臓撃破 |
| --- | ---: | ---: |
| lethal　選んだ手で直後に敗北 | 78 | 4 |
| stall　同一ターンの停滞 | 4 | 4 |
| limit　30 ターンの上限が近い | 18 | 1 |
| skull　Knowing Skull からの退出費用 | 1 | 1 |
| regret　後悔による致死リスク | 1 | 1 |

- 公開の予告が致死量、残り HP がわずか、同じターンに多くのカードを使用、といった場面では、非公開の乱数と山札順を 3 通りに引き直す。元の手で 3 通りとも直後に同じ敗因で終了する場合、別の手を探索する。プレイ後に自動でターン終了する場合も含む。ルーニックドーム所持時にはこの戦闘補助を使わない。
- 停滞終了が予測され、防御が足りていればターンを終える。第 27 ターン以降は上限を意識してターン内の手順を探索する。退出に必要な HP と、心臓のダメージ上限到達後の「後悔」の危険は公開されている数値から判定する。
- 11144 では第 9 ターンの終了をやめ、強打＋を使った。ネオーから再推論しても同じ 1,280 手で HP 13 を残して心臓を倒した。12365 では瀉血を使わずに終了して HP 9、18627 では激怒＋を怒り＋に変えて HP 7 で撃破した。

## 検証範囲

[元の比較](https://github.com/stdll00/Stsbot/actions/runs/49939701825)に鍵の取得を補助した行動記録を合成し、全件をエンジンで再生して介入条件を調べた。最初の違いまでは記録済みの行動を使い、その局面で旧 AI が元の行動を選ぶことを確認した後、最後まで新しい補助で再推論した。[変更された 102 ラン](survival.jsonl.gz)は行動列を別途再生して検証した。11 件が勝ちに変わり、元の勝ちを失った例は 0 件。うち何件かはルールの開発時に参照しているため、新しいシードでの改善幅は未確定。実際の山札や乱数を候補選びに使っていない。

```sh
uv run --locked python -m stsbot.a20 heart --start 11144
uv run --locked python -m stsbot.a20 replay experiments/ironclad/survival/survival.jsonl.gz \
    --model models/a20/transfer.npz
uv run --locked python -m stsbot.a20 replay experiments/ironclad/survival/dagger-keys.jsonl.gz \
    --model models/a20/dagger.npz
# 元の比較の行動記録を使って 1 万件の介入箇所を再計算
gh run download 49939701825 -n a20h-paired-10000 -D runs/a20/original
uv run --locked python -m stsbot.a20.survival_audit runs/a20/original/student-*.jsonl
# DAgger の検証
gh run download 50000201227 -n a20h-dagger-10000 -D runs/a20/dagger-eval
uv run --locked python -m stsbot.a20.key_audit runs/a20/dagger-eval/part-*.jsonl \
    --model models/a20/dagger.npz --output runs/a20/dagger-keys
```

CI 成果物が保存期限を過ぎた場合は、同じシードとモデルで比較を再実行する。CPU や演算ライブラリによって再推論の結果が変わる可能性がある。
