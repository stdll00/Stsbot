# サイレント A20H で未来のカード報酬を見て選ぶ

現在のカードを取った場合と見送った場合を、次の報酬とその先の戦闘まで実際にプレイして比べる。次のカードも仮のデッキに加えて使う。本番で確定するのは今の一手だけ。新しい報酬が出たら、その時点のデッキ、HP、ポーション、進路でもう一度比べる。

まず[比較画面](index.html)を保存してブラウザで開くと、心臓を倒したランと公開情報だけで進んだランを見比べられる。

## 心臓撃破に至った選択を見る

条件を切り替えると、2方式が初めて別の判断をした27階に戻る。各候補の下に、その候補を取った先で**提示された全カード**と、仮想プレイで選んだもの（✓）が並ぶ。下部で実際に出た報酬と照合できる。

シード `2YQN4WG9KC3WH`（`eval_seed(918526, 4044)`）では、検証用の `card_rng` が**HP13を残して心臓を撃破**した。通常の `combined` と公開情報だけの `rewards` はどちらも51階で敗れた。戦闘は3方式とも同じ既存モデルに任せた。勝った手順を与えず、ネオーから単独で再計算して全1,021手と先読み記録が一致した。

| 階 | 元の提案 | 先読み後 | その後の報酬 |
|---:|---|---|---|
| 27 | Backflip | 見送り | 29階で予測どおり Catalyst を取得。Backflip は4回中2回、見送りは4回とも第2幕を通過した |
| 41 | 見送り | Outmaneuver | 42階で Backflip、44階で Blur を予測し、実際に両方を取得した |
| 45 | Terror+ | 見送り | 47階の提示3枚は一致。仮想プレイでは Backflip を選んだ |
| 47 | Backflip | Deadly Poison | 48階で Flying Knee、Dagger Spray、Backflip+ が出ると予測し、実際に Backflip+ を取得した |

この表の予測は選んだ分岐の最初の未来。45階の予測では47階で Backflip を取る予定だったが、本番では47階に着いてから4通りの未来を作り直した。Backflip と Deadly Poison は両方とも4回通過し、後者のほうがHPとポーションの合計評価が高かった。

### 勝敗を変えたのはどの手か

勝ったランの4か所で、各報酬の直前まで同じ手順を使い、そこだけ別のカードまたは見送りを指定した。以降は同じ `card_rng` に任せて終局まで進めた。勝ったランと同じ手を選んだ4本は、残りの全行動も元の記録と一致した。

**27階では、3枚のどれを取っても51階で敗れ、見送りだけが心臓を倒した。** 勝った経路の41・45・47階では、各4候補の全てで心臓を倒せた。47階の Deadly Poison は先読みが働いた例だが、この局面で勝利に必須とは言えない。[16通りの終局結果](endings.csv)は、このシードで一手だけ変えた事後検証。これらの終局結果を選択時の探索には渡していない。

```sh
python -m scripts.silent_reward_endings experiments/silent-rewards/wins.jsonl.gz
```

### 27階の見送りと29階の Catalyst を組み合わせる

27階でどの候補を選んでも、次の29階では同じ3枚が出た。そこで両方の選択を指定し、それ以外は同じ方策で終局までプレイした。上の一手比較で既に得た4本を使い、残り12本を追加した。表は終了階を示す。

| 27階の選択 ＼ 29階の選択 | Choke | Catalyst | Masterful Stab | 見送り |
|---|---:|---:|---:|---:|
| Masterful Stab | 50 | 51 | 50 | 50 |
| Backflip | 33 | 51 | 33 | 56 |
| All Out Attack | 51 | 51 | 50 | 51 |
| 見送り | 56 | **心臓撃破** | 50 | 50 |

このシードでこの方策を使うと、**27階の見送りと29階の Catalyst を組み合わせた場合だけ勝てた**。56階は心臓戦での敗北。[全16通りの行動記録](pairs.jsonl.gz)には2か所の手順番号、選んだカード、ネオーからの全行動、終局結果が入っている。テストで両方の報酬画面と全13,313手を再生している。

## 2階の選択を比べる

シード `4C7138UG1SDA9` では、全方式が1階で Blade Dance を取り、同じ33手を経て2階に着いた。元の提案は Bouncing Flask。ほかに Quick Slash、Masterful Stab、見送りが選べた。

| 条件 | 2階で選んだもの | 選んだ分岐の最初の予測（4階） | 本番の終了階 |
|---|---|---|---:|
| 仮想の未来 | Bouncing Flask | Blade Dance、Dodge and Roll、Poisoned Stab | 16 |
| カード乱数だけ固定 | Masterful Stab | Blade Dance、Poisoned Stab、Infinite Blades | 33 |
| 実シード全体 | Quick Slash | Blade Dance、Poisoned Stab、Infinite Blades | 33 |

実際の4階は3方式とも Blade Dance、Poisoned Stab、Infinite Blades で、Poisoned Stab を取った。カード乱数を固定した比較では、Masterful Stab が4回とも8階の区切りを通過し、Bouncing Flask は3回通過した。公開情報だけの比較も通過数は同じだったが、追加の2回で Masterful Stab の残り資源が劣り、元の提案を維持した。実シード全体では4候補がどれも通過し、Quick Slash で元の提案よりHPが5多く残った。

これは挙動を説明するために開発用256ランから選んだ例（`eval_seed(918460, 2)`）。3方式の[全行動と仮想プレイの記録](example.jsonl.gz)を保存した。後の報酬でも判断は分かれるので、最終階の差すべてを2階の選択の効果とはみなせない。

## 自分のシードを試す

リポジトリのルートで実行する。`--game` にはゲーム表記のシードを渡す。`--html` を省くと仮想プレイの内容を JSON で出力する。

```sh
python -m scripts.silent_reward_report --game 2YQN4WG9KC3WH --mode card_rng --html runs/cards.html
python -m scripts.silent_reward_report --input experiments/silent-rewards/example.jsonl.gz --index 4044 --html runs/winner.html
python -m scripts.silent_reward_report --input experiments/silent-rewards/example.jsonl.gz --index 2 --html runs/example.html
```

### Astra が選ぶ前に見る

[サイレントの対話モード](../silent-copilot/README.md)で新規セッションに `--review-rewards` を指定すると、通常の確認に加え、先読みできる全ての報酬で停止する。既に停止中のA20Hセッションでも、対象の報酬画面なら `--session` を使える。

```sh
python -m scripts.silent_copilot runs/review.json --new 20 --seed 918460 --index 2 --review-rewards
```

最初はネオーで止まる。出力された `at` を下の `TOKEN` に入れて進める。この例では次に1階で止まる。2行目はカード画面を読み取り、現在の提案を基準に各候補を試す。セッションへの書き込みは行わない。

```sh
python -m scripts.silent_copilot runs/review.json --reply TOKEN ok "ネオーは元の提案を採用"
python -m scripts.silent_reward_report --session runs/review.json --mode card_rng --html runs/next.html
```

`runs/next.html` を開く。出力の `runs[0].at` が現在の確認番号、`runs[0].suggestion` が先読みで選んだ操作番号。別の候補を選ぶときは画面の操作番号を使う。下の `TOKEN`、`ID` と理由を今の判断に合わせて置き換える。`ok` は対話モードの元の提案を採用する操作。確認番号は毎回変わる。

```sh
python -m scripts.silent_copilot runs/review.json --reply TOKEN ID "次の報酬とそこまでの戦闘を比較して選択"
```

## どの未来を使うか

| モード | カード乱数 | その他の未公開情報 | 1候補あたりの未来 |
|---|---|---|---:|
| `combined` | 先読みなし | 報酬では先読みなし | 0 |
| `rewards` | 引き直す | 引き直す | 2〜4 |
| `card_rng` | 実シードを維持 | 引き直す | 2〜4 |
| `blind_cards` | 引き直す | 実シードを維持 | 1 |
| `seeded_rewards` | 実シードを維持 | 実シードを維持 | 1 |

通常の情報だけで先読みする場合は `rewards`（表示コマンドの既定）を使う。**下3行は未公開情報を使う検証専用の設定**。`card_rng` はカードの提示に使われる `cardRng` だけを、引き直した世界に戻す。`blind_cards` は逆に、その乱数だけを引き直す追加の対照条件。戦闘のシャッフルや敵の行動まで固定する `seeded_rewards` との差で、他の乱数が既知のときのカード乱数の寄与を調べる。進路、レリック、ショップ、乱数を消費する順序が違えば、カード乱数が同じでも提示は変わる。実シードを丸ごと使っても、本番の経路変更や後の再判断で予測から外れることがある。

### 探索と枝刈り

- 対象は1〜49階でカードと見送りの両方が合法な報酬。今の候補ごとに、6階先以降で最初のマップに戻るか終局するまでプレイする。区切りまでに次の報酬がない場合も数える。心臓までの勝率を直接推定するものではない。
- 全候補を同じ仮想状態から始める。引き直しの乱数は `train_seed(918525, floor, 16 * step + j)`。`step` は実行済みの手数、`j` は0始まりの未来の番号。仮想プレイ中は次の報酬で探索を入れ子にしない。戦闘は既存の `models/a20/silent/engines.npz` と鍵の保護、道中は従来の `wave7` の非戦闘部分と [学習済みのカード補正](../silent-forecast/README.md)を使う。本番での経路の先読みは全条件で共通。
- 既定は `--trials 4`。複数の未来を使う場合、最初の2回で全候補を比べる。変更するだけの差があったときだけ、元の提案と最有力の1候補に残りの試行を使う。追加分でも元の提案を上回り、全試行を合わせて変更条件を満たした場合に限り変更する。枝刈りされた未試行分を敗北に数えない。最初に落とした候補が後で逆転する可能性はある。
- まず区切りまでの通過数を優先する。通過数が同じで1回以上通過したら、残りHPとポーション1本あたり6点の合計が試行数×5点以上改善した場合に変更する。失敗は残り資源を0とする。現在 Meat on the Bone または Red Skull を持つ場合と第1幕の Hexaghost 戦前はHP差を使わない。両方とも全滅なら平均で1階以上先まで進んだ場合に変更する。
- `blind_cards` と `seeded_rewards` の報酬は各候補1回で比べる。`--trials` は本番の経路比較にも使われる。シミュレーターの内部情報を実際のゲーム画面から取得する機能は含まない。

## 未選別の4,096シードで比較

**実シードのカード乱数だけを使った `card_rng` が1勝（0.024%）。勝率の改善は確認できず、既定モデルを維持した。** 全ての方式を同じ4,096開始で評価し、途中で敗れたランや鍵を揃えられなかったランも含めた。カード選択を再計算する実験で、モデルの重みを更新する処理は含まない。

| 条件 | 17階 | 第3幕到達（34階） | 50階 | 51階 | 盾と矛（55階） | 心臓到達 | 心臓撃破 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 既存の `combined` | 1,697 | 176 | 88 | 31 | 6 | 0 | 0 |
| 仮想の未来 `rewards` | 1,696 | 159 | 72 | 14 | 3 | 0 | 0 |
| カード乱数だけ固定 `card_rng` | 1,751 | 163 | 59 | 17 | 7 | 3 | 1 |
| カード乱数だけ引き直す `blind_cards` | 2,418 | 366 | 203 | 54 | 3 | 0 | 0 |
| 実シード全体 `seeded_rewards` | 2,906 | 698 | 447 | 152 | 26 | 5 | 0 |

- 既存方式から `card_rng` に変えると、50階に新たに届いたのは28件、届かなくなったのは57件。心臓撃破は新たに1件、失った勝ちは0件（対応ありの両側正確 McNemar 検定で p=1）。まれな撃破に対して標本が少ない。
- 他の未公開情報を引き直したままカード乱数を固定すると、`rewards` の159件から `card_rng` の163件へ、第3幕到達は4件増えた。新たな到達94件、失った到達90件。
- 他の未公開情報を実シードに固定した比較では、`blind_cards` の366件から `seeded_rewards` の698件へ、第3幕到達は332件増えた。心臓撃破は両方0件。実シード全体の成績には戦闘の乱数なども影響する。

[全開始の到達段階](milestones.csv.gz)・[集計と条件間の比較](summary.json)・[心臓を倒した全手順](wins.jsonl.gz)。各比較は探索的で、多重比較の補正は行っていない。

### 次の報酬はどこまで当たったか

本番で選んだ分岐の**最初の未来**と、その後6階以内に実際に現れた次の先読み対象の報酬を照合した。カード名、提示順、強化状態の一致を数え、階も一致した場合を別に集計した。予測中に先に死亡して報酬が出なかった場合も不一致に含めた。選んだカードの一致は条件にしていない。

| 条件 | 報酬の判断 | 提案を変更 | 仮想プレイ | 実際に次の報酬あり | 提示カード一致 | 階も一致 |
|---|---:|---:|---:|---:|---:|---:|
| `rewards` | 33,833 | 4,388 | 319,254 | 29,443 | 388（1.3%） | 387（1.3%） |
| `card_rng` | 34,191 | 4,554 | 322,920 | 29,792 | 23,736（79.7%） | 21,401（71.8%） |
| `blind_cards` | 41,927 | 14,641 | 167,822 | 37,403 | 549（1.5%） | 549（1.5%） |
| `seeded_rewards` | 48,742 | 12,894 | 195,132 | 44,067 | 43,770（99.3%） | 43,641（99.0%） |

`card_rng` は全候補を4回ずつ試す場合の547,832回から、枝刈りで約41%の試行を省いた。`rewards` は未知の報酬を複数想定し、今の選択が幅広い展開で有効か試す方式。1回目の予測が現実と一致しなくても、別の未来に備える判断には使える。

## 過去に勝ったシードでの確認

過去に `combined` が通常のネオー選択で心臓を倒した[第1群](../silent-forecast/evaluation/wins.jsonl.gz)の2本、[第2群](../silent-forecast/validation/wins.jsonl.gz)の2本、[第3群](../silent-double/fresh/wins.jsonl.gz)の1本を使った。5本中、`card_rng` が勝ちを残したのは `2TTPC1D7SUD7M` の1本。ほかの3方式は全て0本だった。[以前の手順と最初に分かれた選択と終局](previous-wins.csv)を保存した。例えば `4CH2E84F2CJMF` では `card_rng` が6階で Noxious Fumes を見送り、51階で敗れた。先の数階でHPを温存できても、終盤に必要なカードを手放すリスクがある。これらの開始は勝敗で選別しており、本比較の分母には加えない。

## 全ランを再現する

個別の開始を選別せず、各方式で同じ `eval_seed(918526, i)` の `i=0〜4095` を使う。`--output-dir` は完了したファイル単位で再開できる。異なる設定やソースの記録は別のディレクトリに置く。

```sh
python -m scripts.silent_forecast combined --seed 918526 --games 4096 --output-dir runs/compare/combined
python -m scripts.silent_forecast rewards --seed 918526 --games 4096 --output-dir runs/compare/rewards
python -m scripts.silent_forecast card_rng --seed 918526 --games 4096 --output-dir runs/compare/card_rng
python -m scripts.silent_forecast blind_cards --seed 918526 --games 4096 --output-dir runs/compare/blind_cards
python -m scripts.silent_forecast seeded_rewards --seed 918526 --games 4096 --output-dir runs/compare/seeded_rewards
python -m scripts.verify_silent_forecast --seed 918526 --games 4096 --arm runs/compare/combined --arm runs/compare/rewards --arm runs/compare/card_rng --arm runs/compare/blind_cards --arm runs/compare/seeded_rewards --output runs/compare/report
python -m scripts.verify_silent_forecast --wins experiments/silent-rewards/wins.jsonl.gz
```

検証では実際の手を開始から終局まで再生し、報酬画面との対応、候補、枝刈り後の試行数、記録した結果から再計算した選択、実行した手、終局結果を照合する。全ての仮想プレイを再推論する処理は含まない。保存した実例は別途ネオーから再推論し、全行動と予測記録を照合した。
