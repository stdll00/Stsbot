# A20H の教師データ収集と学習

各キャラでネオーから始め、3 色の鍵をそろえて Act 4 の心臓撃破を目指す。シミュレーターは `self-sts-engine==1.6.0`。アイアンクラッドの教師は [Apotheosis の公開モデル pi3c10](https://github.com/StS-Apotheosis/Apotheosis/tree/df4348f0e94eaafabfbe32b413aed5c700b8daee/models/pi3c10)。教師のプレイから学習するモデルは、特徴抽出を引き継ぐ転移学習版と、全体をゼロから学習する小型版の 2 系統がある。

## キャラを切り替える

[キャラ設定](../stsbot/a20/characters.py)がエンジンのキャラ識別子、教師モデル、保存先をまとめる。4 キャラのすべてで `tune --from-scratch`、`eval`、`heart`、`replay`、`discover`、`confirm` が使える。A0 の単戦用コマンドはアイアンクラッドの初期デッキ専用。

- `ironclad` は従来の `runs/a20/` と `models/a20/` を使用する。キャラ情報のない旧ファイルもアイアンクラッドとして扱う。
- `silent`、`defect`、`watcher` は各ディレクトリの下にキャラ名のサブディレクトリを作る。小型モデルの入力には、それぞれ毒・手札破棄など、集中・オーブ各スロット、スタンス・マントラを加える。
- `heart` と `confirm` は既定で同梱モデルを使う。再学習したモデルを試す場合、`heart` にはパスを直接、`confirm` には `--model` で渡す。小型版の `eval` では既定で 2 枚先読みも使う。`heart` の既定はアイアンクラッドが `survival`、他の 3 キャラは `adaptive`。全キャラで `--strategy none` にすると補助を無効にできる。小型モデルでは `--strategy basic`、`--strategy rules`、`--strategy search` で補助を追加できる。
- `replay` と `discover` は記録内のキャラを自動判別する。異なるキャラ、モデル、補助設定が混ざった記録は集計しない。`discover` で初手を変更した後も、記録と同じ補助を使う。

```sh
# 旧モデル student.npz と同じ量でゼロから学習する例
uv run --locked python -m stsbot.a20 tune --character defect --from-scratch \
    --updates 64 --envs 64 --horizon 32 --seed 107
uv run --locked python -m stsbot.a20 eval runs/a20/defect/student.npz --character defect --episodes 100
uv run --locked python -m stsbot.a20 heart runs/a20/defect/student.npz --character defect --strategy none
```

短期 PPO の動作確認では、評価シード 2026 の最初の 100 ランで平均到達階がサイレント 10.09、ディフェクト 10.27、ウォッチャー 8.22 だった。この旧モデルの最初の 100 ランでは 3 キャラとも Act 1 を突破できなかった。エンジンの未実装状態やエラーは成績に含めず、処理を停止する。

Apotheosis の公開教師を登録しているのは現在アイアンクラッドのみ。対応する教師を増やすには、互換性のある公開モデルを `PROFILES` に設定し、[ダウンロード処理](../stsbot/a20/teacher.py)の `MODEL_HASHES` に設定・重みの SHA-256 を登録する。現在の読み込み処理は固定したリビジョンの Apotheosis 形式に対応している。別形式の教師には入力変換と推論の実装が必要。教師の対象キャラを検証し、一致しない場合は収集・転移学習を中止する。

## 2 つの戦略を比較して追加学習する

`defect`、`watcher`、`silent` の `heart` の既定は各キャラの `paired.npz` と `adaptive`。過去の勝利例の再現用に、`heart --strategy ascent` と `heart --strategy specialist` はモデルの指定を省略すると `specialist.npz` を使う。3 キャラとも外部モデルのダウンロードは不要。

```sh
uv run --locked python -m stsbot.a20.paired_train --character defect \
    --seed 8047 --refine-seed 24017 --episodes 320 --holdout 20 --epochs 8
uv run --locked python -m stsbot.a20 eval runs/a20/defect/paired/refine/epoch-8.npz \
    --character defect --strategy adaptive --seed 2031 --episodes 300
```

1. 同じ学習シードの `specialist` と `ascent` の行動を比較し、心臓撃破、到達 Act、到達階の順に優れた方の 1 ラン全体を教師にする。同点なら `specialist` を採用する。検証用の 20 組は末尾に分離する。
2. 選んだ記録を再生し、前回の心臓戦で使ったカードと関連する選択や、Act 2 以降の行動を重く評価して `specialist.npz` を追加学習する。評価用のシードは学習時に拒否する。
3. `--refine-seed` を指定すると、別の学習シードで第 1 段階の最終モデルに `adaptive` を組み合わせて新しい教師データを作る。このプレイをさらに模倣し、重みを `runs/a20/<キャラ>/paired/refine/` に保存する。
4. 各段階の 2 エポック目と最終エポックの重みを保存する。既存の教師データを再利用する場合は同じ設定に `--reuse` を付ける。モデルや戦略の実装を変更した場合は再収集する。[モデルの選択と検証](../experiments/characters/adaptive/README.md)も参照。

同梱の `paired.npz` は [5213e36](https://github.com/stdll00/Stsbot/commit/5213e36) の戦略で学習した。その後、`adaptive` でターン終了の検出、敵のバリケードと怒り、長期戦のオーブ、心臓戦でのバッファーとマルチキャストの評価を変更した。さらに [Act 2 のボス戦と開花の印を持つときの判断](../experiments/characters/city/README.md)を調整した。現行版で `--refine-seed` を指定して再学習すると、第 2 段階の教師の行動と学習結果が変わり得る。[ディフェクトの心臓撃破の再現手順](../experiments/characters/adaptive/README.md#再現)には同梱の重みを使用する。

## 先読みを教師にする

比較用の `specialist.npz`、`tactical.npz`、`student.npz` はそのまま残している。

`--specialist` を付けると、同梱の `tactical.npz` にキャラ別の補助を組み合わせたプレイを教師にする。各キャラの 320 ランのうち最後の 20 ランを検証に使った。出力は `runs/a20/<キャラ>/specialist/` に保存する。従来の教師と記録を取り違えると `--reuse` は失敗する。[今回のモデルの選択方法と検証結果](../experiments/characters/specialist/README.md)を参照。

```sh
uv run --locked python -m stsbot.a20 search-train --character defect --specialist \
    --seed 8047 --episodes 320 --holdout 20 --epochs 16 --updates 48
```

### 従来モデルを再学習する

```sh
# キャラごとに独立した保存先を使う
uv run --locked python -m stsbot.a20 search-train --character defect
# 保存済みの探索データから学習をやり直す場合
uv run --locked python -m stsbot.a20 search-train --character defect --reuse
# 同じ補助を適用して模倣学習と PPO の結果を比較する
uv run --locked python -m stsbot.a20 eval runs/a20/defect/search/bc.npz runs/a20/defect/search/ppo.npz \
    --character defect --seed 7021 --episodes 100
```

1. [教師データ生成](../stsbot/a20/apprentice.py)では `train_seed(6719, 0, i)` の 512 ランを 64 本ずつ実行し、行動列を `runs/a20/<キャラ>/search/games.jsonl` に保存する。戦闘中は[ターン内のビームサーチ](../stsbot/a20/turn.py)で全合法手からポーション破棄を除いた候補を展開する。各段階で高評価の最大 4 通りを残し、最大 7 回の選択、ターン終了、戦闘終了のいずれかまで調べる。ターン終了や勝利などの結果を確認できた候補の初手を使い、次の判断時に再探索する。
2. 盤面のコピーにはエンジンの `pool_roots` を使い、非公開の山札順や乱数を再抽選する。候補同士は 1 つの仮想の未来を共有する。実際の山札順に対する確定撃破を保証するものではない。探索不能な局面では元の方策と補助を使う。戦闘外は元の方策に[報酬、休憩、強化、経路の判断](../stsbot/a20/tactics.py)を加える。教師のカード優先順位は仮説で、学習後のカード選択はモデルが行う。
3. 序盤の戦闘では与ダメージ 1 に対して HP 損失 1 を 1.8 の減点とし、6 ターン目以降は 1.15 に緩める。勝利、敵の撃破、状態変化、ポーション使用も評価する。[追加の入力](../stsbot/a20/features.py)はディフェクトのオーブとデュアルキャストの効果、ウォッチャーの憤怒移行と解除手段、サイレントの敵別の毒・脱力・アーティファクトや手札破棄とドローの組み合わせなど。
4. 記録を再生し、合法手と結果を検査する。評価シードと重複は拒否する。前半 480 ランで 16 エポックの模倣学習を行い、残り 32 ランで行動一致率を測る。初期化シードは 880。得られた `bc.npz` を基準に、シード 901、64 環境 × 32 手 × 64 更新の PPO で `ppo.npz` を学習する。条件は `--episodes`、`--holdout`、`--epochs`、`--updates` で変更できる。`--seed` は教師データの生成に使う。
5. 生成先は `runs/a20/<キャラ>/search/`。同梱のモデルは上書きしない。データを再利用する際は同じキャラ、シードとラン数を指定する。探索方法を変えた場合は新たに収集する。

### 評価時の補助

| `eval` の指定 | 動作 |
| --- | --- |
| `--no-assist` | モデル単体。`heart --strategy none` と同じ方針 |
| `--strategy basic` | 1〜2 枚で戦闘を終えられる手を優先 |
| `--strategy rules` | basic に加えて、立ち去る前にカード報酬を開く。ウォッチャーとサイレントでは通常敵の予告最大ダメージが HP とブロックの合計未満なら、ポーション以外のプレイかターン終了を優先 |
| `--strategy search` | rules に加えて、1〜2 枚での撃破が確認できない戦闘でターン内の再探索を使用。ポーションを含む探索結果を優先 |
| `--strategy expedition` | ディフェクト、ウォッチャー、サイレントで search に宝箱、ボスレリック、店、経路などの選択を追加 |
| `--strategy specialist` | キャラ別にオーブ、スタンス、毒やパワーを評価し、デッキと経路の選択も調整 |
| `--strategy adaptive` | 通常の初期デッキでの攻略用。序盤の HP とイベント選択を重視し、Act 2 以降は `ascent` を基にポーション、取り巻き、アーティファクト、回復可否を評価。3 キャラの `heart` の既定 |
| `--strategy ascent` | 3 キャラでネオーのボスレリック交換を選び、デッキと終盤の戦闘を調整。[心臓撃破の再現と未使用シードでの検証](../experiments/characters/ascent/README.md) |
| `--strategy deep` | ディフェクトとウォッチャーの戦闘で、候補の手を複数の仮の山札で戦闘の終わりまで進めて比べる。戦闘以外は変えない。重みは `keyed.npz` を使う。1ランにCPU 1コアで平均40〜50秒かかる。[比較結果](../experiments/deep-battles/README.md) |
| `--strategy auto`（`eval` の既定） | tactical・specialist・paired の重みは rules、従来の student は basic |

比較結果と各シードの再現方法は[実験記録](../experiments/characters/README.md)を参照。

## アイアンクラッドの補助

`heart` では同じ重みで次の補助を切り替えられる。[敗戦を再生した結果と実行手順](../experiments/ironclad/losses/README.md)も参照。

| `--strategy` | 行動 |
| --- | --- |
| `none` | モデル単体。旧モデル・DAgger・教師の比較に使用 |
| `survival`（既定） | keys に加え、致死手、停滞、ターン上限、後悔や Knowing Skull の危険を判定する。[1 万件の比較](../experiments/ironclad/survival/README.md) |
| `keys` | Act 3 で鍵を取り逃す選択を除外し、残る合法手からモデルが選び直す |
| `defend` | keys に、心臓戦で余った防御を使うかの検証と「後悔」による致死リスクの回避を追加 |
| `rescue`（実験用） | keys と防御補助に加え、Act 4 で致死量の攻撃を受けるターンの探索、停滞やイベント死の回避を使用。防御補助は全戦闘で有効 |

## 転移学習版で心臓を目指す

```sh
uv sync --locked
uv run --locked python -m stsbot.a20 replay models/a20/heart.jsonl
uv run --locked python -m stsbot.a20 heart --episodes 1 --seed 2026 --start 0
uv run --locked python -m stsbot.a20 replay runs/a20/heart.jsonl --model models/a20/transfer.npz
```

[特徴抽出](../stsbot/a20/backbone.py)には固定した公開モデルの入力処理、埋め込み、Transformer 8 層を使う。初回に教師の配布ファイルを取得し SHA-256 を検証する。元の方策、価値推定器、追加の価値推定用 Transformer の重みは読み込まない。推論時にも共有の特徴抽出器が必要。

[新しい方策](../stsbot/a20/transfer.py)は、盤面と各合法手をそれぞれ 256 次元の特徴量で受け取る。各局面で候補間の平均を引いて教師のスコア差を学習する。16 種の判断ごとの採点係数をリッジ回帰で学び、データが少ない種類は共通係数に近づける。さらに盤面に応じた補正を 48 次元の中間層を通じて 16 エポック学習する。小型版の PPO と 2 枚先読みはこのモデルでは使用しない。

```sh
# 同じ教師データがあれば collect は再利用する
uv run --locked python -m stsbot.a20 collect
uv run --locked python -m stsbot.a20 transfer --seed 777 --episodes 52 --holdout 4 --epochs 16
uv run --locked python -m stsbot.a20 heart runs/a20/transfer.npz --strategy none --episodes 100 --workers 4
uv run --locked python -m stsbot.a20 replay runs/a20/heart.jsonl --episodes 100 --seed 2026 \
    --model runs/a20/transfer.npz --csv runs/a20/heart.csv
```

合法手が複数ある判断のうち 48 ランの 49,451 手で学び、別の 4 ランの 3,762 手で一致率 82.59% を記録した。学習用の一時ファイルには空き容量が約 500 MB 必要。

[評価と再生](../stsbot/a20/heart.py)では、心臓撃破フラグに加え、Act 4、鍵 3 個、最終戦の相手、勝利判定も確認する。CI は評価シード 2026 のインデックス 0〜99 を 25 ランずつ分担し、全件を行動列から再生する。モデルの SHA-256、評価シード、インデックスの範囲と重複、記録と再生の結果を検査する。再生は行動列の検証に使い、推論は行わない。CPU や数値演算の違いで再推論時の選択が変わる可能性がある。

## 小型版の評価だけ行う

```sh
uv sync --locked
bash scripts/benchmark-a20.sh

# 学習済みモデルで、先読み補正をオフにした場合も比較する
uv run --locked python -m stsbot.a20 eval models/a20/imitation.npz models/a20/student.npz \
    --no-assist --csv runs/a20/no-assist.csv

# 100 ランの中からインデックス 12 の 1 ランだけを評価する
uv run --locked python -m stsbot.a20 eval models/a20/student.npz --start 12 --episodes 1
```

[同梱のモデル](../models/a20)はどちらも自作の 32,906 パラメーターのネットワーク。NPZ には次元と重みの数値配列を保存し、読み込み時の pickle は無効にしている。教師のダウンロードや再学習は不要。

## 小型版を教師の収集から再現する

`bash scripts/train-a20.sh` で以下を順に実行できる。学習ログと新しいモデルは `runs/a20/` に出力する。同梱のモデルは変更しない。

```sh
uv run --locked python -m stsbot.a20 collect --seed 731 --episodes 52 --workers 3
uv run --locked python -m stsbot.a20 imitate --seed 42 --episodes 52 --holdout 4 --epochs 24
uv run --locked python -m stsbot.a20 tune --seed 107 --envs 128 --horizon 32 --updates 192
uv run --locked python -m stsbot.a20 eval runs/a20/imitation.npz runs/a20/student.npz \
    --seed 2026 --episodes 100 --csv runs/a20/evaluation.csv
```

### 1. 教師にプレイさせる

[収集処理](../stsbot/a20/teacher.py) は GitHub の固定コミットから推論コード、重み、設定、[MIT ライセンス](https://github.com/StS-Apotheosis/Apotheosis/blob/df4348f0e94eaafabfbe32b413aed5c700b8daee/LICENSE)、[権利表記](https://github.com/StS-Apotheosis/Apotheosis/blob/df4348f0e94eaafabfbe32b413aed5c700b8daee/NOTICE.md)を取得する。すべての SHA-256 を確認してから推論コードを読み込む。取得先は `runs/a20/teacher/`。

教師は探索なしで毎手 `greedy_action` を選ぶ。各ランのシード、選択した手、全候補のスコア、最終結果を `runs/a20/data/` に保存する。失敗したランも含める。同じ設定で再実行すると、保存済みのランを再利用する。収集するシードを変えるときは `collect` と `imitate` の両方に新しい保存先を `--data` で指定する。

今回の収集では教師が 52 ラン中 50 回心臓を撃破し、58,143 手を記録した。これは教師データ収集時の成績で、自作モデルを評価する 100 ランとはシードが異なる。

### 2. 自作モデルで教師の判断を学ぶ

[模倣学習](../stsbot/a20/imitate.py) ではシードと行動列から各手の直前の状態を再現する。合法手や終端が一致しないデータ、重複シード、評価用シードは拒否する。先頭 48 ランの 54,007 手で学習し、末尾 4 ランの 4,136 手を検証に使う。ランの途中で分割しない。

教師のスコアを温度 1.5 で確率化した分布を 65%、選んだ手に確率 1 を置く分布を 35% 混ぜて交差エントロピーを最小化する。序盤の判断と使用頻度の低いポーションを学びやすくするため、Act 1 は 2 倍、ポーションを使った手は 4 倍に重み付けする。24 エポック後の行動一致率は検証全体で 57.06%、選択肢が複数ある場面で 52.79%。同じ効果のカードでも手札位置が違うと別の手として数える。

[自作モデル](../stsbot/a20/student.py)は合法手ごとにカード、攻撃対象、ポーション、イベントの選択肢や経路を特徴量にし、共通のネットワークで採点する。HP、ブロック、予告ダメージ、鍵の取得状況と各候補の特徴量の平均を合わせて判断する。シード、山札の隠れた順番、教師のスコアは推論入力に含めない。

### 3. PPO で自分のプレイから学ぶ

[追加学習](../stsbot/a20/tune.py)では行動を確率的に選び、128 並列 × 32 手 × 192 更新で計 786,432 手を経験させる。模倣直後のモデルを固定して、行動分布が急に変わりすぎないよう KL ダイバージェンスに係数 0.04 を掛けて損失に加える。割引率は 1、GAE の λ は 0.97。

1 手の報酬は以下の合計。HP と階層はその手の増減だけを使い、自動リセット後の状態を含めない。

| 項目 | 報酬 |
| --- | ---: |
| 回復 HP − 損失 HP | 1 HP あたり 1/80 |
| 階層の増分 | 1 階あたり +0.05 |
| 戦闘勝利 | +0.05 |
| ボス勝利 | 追加で +0.5 |
| 心臓撃破で終了 | +5 |
| それ以外で終了 | −1 |

### 4. 先読みと評価

[先読み](../stsbot/a20/search.py)は評価時だけ有効。まずエンジンが HP や所持資源を変えずに戦闘を終えられると判定した 1 枚を優先する。候補がなければ、対象を指定する攻撃から同じターンの次の 1 枚で終えられるかを調べる。探索には未知の山札や乱数を引き直した複製を使う。1 枚目で HP を失う分岐、ドロー順や乱数などの非公開状態に変化や読み出しが記録された分岐は除く。候補が複数あれば自作モデルのスコアで選ぶ。すべてのコンボを網羅する探索ではない。

[評価](../stsbot/a20/evaluate.py)では学習と別の `eval_seeds` を使い、各シードの最初のランだけを集計する。勝率の分子は `ep_stats.heart_killed` の合計。Act 3 までのクリア、停滞、上限到達はすべて未撃破に含める。通常は戦闘 30 ターン、ラン全体 3,000 手が上限。[詳細設定](../stsbot/a20/environment.py)を収集、学習、評価で共有する。エンジンエラーや予期しない打ち切りは評価を失敗させる。

評価シード 2026 の 100 ランで、追加学習後の平均到達階は先読みなしで 16.95 階、ありで 17.05 階。両条件とも Act 2 到達は 30 回、心臓撃破は 0 回。シミュレーター上の 1 組の学習結果で、異なる学習シードや Steam 版での再現性は未検証。

## 教師と同じシードで比較する

`A20H vs Apotheosis` は評価シード 2026 のインデックス 10000〜19999 を 40 ジョブに分け、各ジョブで両方の AI を 250 ランずつ動かす。教師は固定した公開モデルの `Net.greedy`、自作 AI は `models/a20/transfer.npz` を使う。各ランをエンジンで再生し、モデルの SHA-256、シード、件数と重複を検証する。途中で失敗した場合は全件の結果を公表しない。GitHub Actions で失敗したジョブを再実行できる。

`paired.csv` の `student` と `teacher` は心臓撃破が 1、敗北が 0。差は自作 AI の勝率から教師の勝率を引いた値。両者の勝敗が分かれた組を使い、両側 5% 水準で正確 McNemar 検定を行う。勝敗が分かれた組が 30 以上なら、シードごとの撃破フラグの差から正規近似の 95% 信頼区間も示す。検定で有意差が出なくても、勝率の一致が証明されたわけではない。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m stsbot.a20.compare play --episodes 10000
uv run --locked python -m stsbot.a20.compare report --episodes 10000
```

## 生徒が訪れた局面で追加学習する

アイアンクラッドの転移学習モデルでランを進め、選択肢が複数ある各局面で教師に全合法手を採点させる。生徒が選んだ手で次に進む。DAgger の手法で直近 32 ランまでのデータを集め、固定した特徴抽出器に続く方策の補正部分を追加学習する。学習には `train_seed(8501, 0, i)`、検証には `train_seed(8501, 1, i)` を使い、比較用の評価シードを使わない。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m stsbot.a20.dagger --seconds 18000 --workers 4 --output runs/a20/dagger-5h
```

出力先は新しいディレクトリを指定する。時間には検証用の 8 ランを含める。制限時間に達したら進行中のバッチを学習して終了する。各更新で最新モデルを `latest.npz` に保存する。初期モデルを含めて検証用の局面で教師との行動一致率が最も高かったモデルは `best.npz` に保存し、完了時に `final.json` に集計する。この一致率は心臓撃破率とは別の指標。追加学習後の撃破率は、新たな評価シードで検証する必要がある。
