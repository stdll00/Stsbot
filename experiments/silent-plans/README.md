# サイレント A0　大技の前にどの手を変えるか

**実戦で最も再現性のあった変更は[第4幕の矛と盾の先読み](spear/README.md)。** 54階に到達した別の96戦で心臓に届いたのは59戦から77戦に増えた（22戦改善・4戦悪化、p=0.000534）。心臓撃破は3戦から5戦で、差はまだ判断できない。これは第4幕での比較に限られる。第3幕までの実験と合算できない。

第3幕までの比較には[前回のデッキ編集案](../silent-summit/README.md) `rest_draft_craft` を用いた。ネオーから鍵を集める。A0の第3幕突破と、さらに心臓を倒せたかを別々に数える。各条件は単独で試し、公開版 v1.17 のモデル重みとブラウザの既定値は維持した。

## 同じシードでの通し評価

| シード群 | 開始数 | 対照の第3幕突破 | ボス別の報酬 | 大技に備える戦闘判断 | 致死量の予告時に戦闘判断 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [681236](compare-681236.json) | 1,024 | 240 | 244（+7 / −3） | 238（+5 / −7） | — |
| [681261](compare-681261.json) | 512 | 133 | 137（+4 / −0） | 134（+3 / −2） | — |
| [681237](threat/compare-681237.json) | 1,024 | 254 | — | — | 253（+3 / −4） |
| [681262](threat/compare-681262.json) | 512 | 126 | 123（+2 / −5） | 後述の追加検証 | 124（+1 / −3） |

括弧内は対照から新たに突破した戦数と逆に失った戦数。— は未実施。681235 は学習専用にし、681236・681237 は前回実験の保存済み対照、681261・681262 は今回抽選した別群。いずれも `eval_seed(群の番号, i)` の i=0 から順に使用。敗退・ターン上限を含む全開始が分母。各群でネオーから終局まで合法手、終局、変更記録を再生確認した。p 値は対応のある両側正確 McNemar 検定。候補を複数比較しており、合計は探索的な集計。

- 報酬を変えた3群の合計では、第3幕突破が499 → 504 / 2,048（13戦改善・8戦悪化、p=0.383）。最初の2群で4戦ずつ増えたが、第3群で3戦減った。心臓到達は340 → 335、撃破は16 → 17だった。
- 大技に備える案は最初の2群で373 → 372 / 1,536（8戦改善・9戦悪化、p=1）。心臓撃破は12戦のまま。早めに介入する条件には一貫した効果がなかった。
- 致死量の予告に絞った2群では380 → 377 / 1,536（4戦改善・7戦悪化、p=0.549）。心臓撃破は13戦のまま。

第3幕突破には鍵が揃わず第3幕の勝利で終わったランも含む。予告時の比較は大技の比較とはシード群が異なるため、2手法の勝率を直接比較できない。

第3幕突破率は、256戦以上で95% Wilson下限が50%を超えるという[昇格基準](../../scripts/silent_credit_eval.py)に達しなかった。A0のまま検証を続ける。

## ボス別の報酬

表示された今の幕のボスを使い、チャンプとタイムイーターでは多段攻撃への対策、オートマトンでは単発攻撃を受ける手段を確認する。たとえば死霊化や触媒を持っていてルーニックピラミッドがなければ用意周到を、オートマトンに対してフットワークがあればブラーを優先する。初めて得るカードが対象。[実装](../../stsbot/a20/silent_plan_draft.py)はスキップも許し、主要な強カードの選択を維持する。

[同一局面の分岐](reward/branches.jsonl.gz)では、681235のうち最初に選択が変わった48ランで、その最初の報酬から全候補とスキップを比較した。各報酬に共通の3通りの仮想状態を用意し、分岐の直後から全候補で元のデッキ編集案に戻して終局までプレイした。合計597通り。以下の144件は48局面を3回ずつ試した結果で、独立した144ランではない。

| [判断別の結果](reward/summary.json) | 次のボスを突破 | 第3幕突破 | 心臓撃破 |
| --- | ---: | ---: | ---: |
| 元の選択 | 75 | 30 | 5 |
| ボス対策 | 81 | 32 | 4 |
| スキップ | 74 | 32 | 6 |

## 戦闘での行動別の学習

[前回の調査](https://github.com/stdll00/Stsbot/pull/6#issuecomment-8117289480)で参考にした[サイレントのボス攻略](https://roguelike.shogilounge.com/entry/slay-the-spire-silent-boss-strategy-guide)、[チャンプ](https://wikiwiki.jp/slaythespire/チャンプ)、[タイムイーター](https://wikiwiki.jp/slaythespire/タイムイーター)をもとに、先読みする局面を絞った。

- チャンプでは毒を1回解決するとHPが最大値の68%以下になる場面から、半分を切った後の「処刑」に備える。68%は準備時間を取るための実験値。
- オートマトンでは6ターン周期のビームに対し4、5、6ターン目を対象にする。
- タイムイーターではカウントが8以上になったときに、攻め続ける手とターン終了を比較する。
- それより早く金切り声、死霊化、不快感、触媒、バースト、ブラーの保持選択があれば対象にする。チャンプとオートマトンではこれらを使おうとした場合も対象。

各ボス戦の対象局面のうち最初の1回だけ、ポーション・ターン終了を含む全合法手を試す。各手で共通の3通りの仮想状態を用い、公開情報に整合するように山札順などを再抽選し、元の戦闘方策で勝敗がつくまでプレイする。実際の山札順、将来の行動や勝敗は候補の選択に使わない。元の手が同率首位なら維持し、上回る手同士が同率なら操作IDの小さい方を採る。

次に、学習用ランで仮想勝数が元の手より多かった場合に限り、実際の同じ局面でその1手を変えて終局まで試す。元の判断より何勝多いときに変更すれば実際にボスでの純増が最大になるか、ボス別に1・2・3勝差と変更なしから学習する。同点なら変更を減らす。第2幕の判断は第2幕ボスの突破で学習し、その後の第3幕突破の変化も記録する。

| [学習用の結果](policy.json) | 対象局面 | 仮想戦闘 | 1勝差以上で介入した場合のボス勝利増 / 減 | 選んだ条件 |
| --- | ---: | ---: | ---: | --- |
| チャンプ | 273 | 4,530 | 5 / 3 | 1勝差以上 |
| オートマトン | 321 | 9,678 | 12 / 16 | 変更なし |
| タイムイーター | 157 | 2,235 | 4 / 4 | 2勝差以上 |

[学習ログ](decisions-681235.jsonl.gz)は第2幕と第3幕をそれぞれ対照から分岐した。別群では学習済み条件を固定し、第2幕で変更した結果を引き継いで第3幕に進む。[681236](decisions-681236.jsonl.gz)と[681261](decisions-681261.jsonl.gz)の各局面の `moves` と `names` が合法手とカード名、`won` が各手での仮想勝敗、`prior` と `action` が元の手と採用した手、`delta` がそのボスの突破の差、`clear_delta` が第3幕突破の差。2つのボスで変更した場合は、この順に変更した寄与を足すとランごとの第3幕突破の差に一致する。1手の寄与はその後をどうプレイするかにも依存する。

### 勝敗が入れ替わった例

681261 の index 24（`2S3VGY4Z3BAFU`）はチャンプの2ターン目に金切り声を使うと仮想3戦で1勝、手を止めると3勝。単発実行でも33階敗退から心臓到達まで進んだ。逆に index 244 では金切り声を防御に替えて54階到達から33階敗退に変わった。いずれも結果を見て選んだ事例。

### 致死量の攻撃まで先読みを待つ実験

最初の2群で上積みを確認できなかったため、第2・第3幕の6ボスを対象に、予告最大ダメージが現在HPとブロックの合計以上になる最初の場面まで待つ案を追加した。ルーニックドーム所持時は除外。学習方法は同じ。[別に学習した条件](threat/policy.json)を固定した。

学習用の940局面で24,390通りを試した。実戦をやり直した結果、オートマトンとタイムイーターは仮想1勝差、コレクターは3勝差で変更を採用し、残り3ボスでは元の手を維持した。検証用の2群を合わせて第2幕ボス突破は943 → 945だったが、第3幕突破にはつながらなかった。

### 仮想勝数が同点のときの追加検証

大技に備える案で、最初の2群の計120回の変更中、元の判断より良い手が複数あって同率首位だったのは55回。そのうち操作IDの順でターン終了が選ばれた20回では、対象ボスの勝利が6戦減り、増えた勝ちはなかった。そこで閾値は変えず、首位が一手に決まった場合だけ介入する案を追加した。同じ効果の手が複数ある場合も元の判断を優先する。

[681262の512戦](unique/compare-681262.json)を同じ条件で比較すると、元の方策は126戦、通常の大技対策は124戦（+1 / −3）、[首位が一手のときだけ変更](unique/policy.json)は126戦（+1 / −1）が第3幕を突破した。操作の変更は41回から23回に減り、前者が落とした2勝を取り戻した。対照への上積みはなかった。心臓撃破は全条件4戦。681262は大技対策の同点処理を調べる前に別の実験にも使ったため、追加検証として扱う。

## 再現方法

リポジトリ直下で実行する。実験ではCPUとPyTorchの1スレッドを使った。単発実行とバッチ実行で同点付近の判断が異なる場合がある。下記のディレクトリを変えれば同梱のログを残して再実行できる。

```sh
out=experiments/silent-plans
src=experiments/silent-summit
python -m scripts.silent_plan_rewards
python -m scripts.silent_spear
python -m scripts.silent_ascent rest_planned_craft --evaluate --games 1024 --seed 681236 --output "$out" --device cpu
for s in 681261 681262; do
  python -m scripts.silent_ascent rest_draft_craft rest_planned_craft --evaluate --games 512 --seed "$s" --output "$out" --device cpu
done
python -m scripts.silent_plans fit --seed 681235
python -m scripts.silent_plans test --seed 681236
python -m scripts.silent_plans test --seed 681261 --games 512 --source "$out"
python -m scripts.silent_plans test --seed 681262 --games 512 --source "$out"
python -m scripts.silent_plans test --unique --seed 681262 --games 512 --source "$out"
python -m scripts.silent_plans fit --threat --seed 681235
python -m scripts.silent_plans test --threat --seed 681237
python -m scripts.silent_plans test --threat --seed 681262 --games 512 --source "$out"
```

### 保存済みの手順を再生して検証

```sh
out=experiments/silent-plans
src=experiments/silent-summit
python -m scripts.silent_summit_report "$src/fast-rest_draft_craft-a0-681236-1024.jsonl.gz" "$out/fast-rest_planned_craft-a0-681236-1024.jsonl.gz" "$out/plans-681236.jsonl.gz" --seed 681236 --verify
python -m scripts.silent_summit_report "$out/fast-rest_draft_craft-a0-681261-512.jsonl.gz" "$out/fast-rest_planned_craft-a0-681261-512.jsonl.gz" "$out/plans-681261.jsonl.gz" --seed 681261 --verify
python -m scripts.silent_summit_report "$out/fast-rest_draft_craft-a0-681262-512.jsonl.gz" "$out/plans-681262.jsonl.gz" "$out/unique/unique-plans-681262.jsonl.gz" --seed 681262 --verify
python -m scripts.silent_summit_report "$src/fast-rest_draft_craft-a0-681237-1024.jsonl.gz" "$out/threat/plans-681237.jsonl.gz" --seed 681237 --verify
python -m scripts.silent_summit_report "$out/fast-rest_draft_craft-a0-681262-512.jsonl.gz" "$out/fast-rest_planned_craft-a0-681262-512.jsonl.gz" "$out/threat/plans-681262.jsonl.gz" --seed 681262 --verify
```

### 単発プレイ

```sh
python -m scripts.silent_ascent rest_draft_craft --game 2S3VGY4Z3BAFU --device cpu
python -m scripts.silent_ascent rest_draft_craft --game 2S3VGY4Z3BAFU --boss-plan experiments/silent-plans/policy.json --device cpu
python -m scripts.silent_ascent_eval rest_draft_craft_spear --game 2S3VGY4Z3BAFU
```

最後のコマンドはブラウザ版の探索を使う別の比較。対照は公開版で、候補は休憩所・報酬・デッキ編集・第2幕探索と矛と盾の探索を使う。矛と盾だけの差は `scripts.silent_spear` で検証できる。
