# A20H の教師データ収集と学習

アイアンクラッドでネオーから始め、3 色の鍵をそろえて Act 4 の心臓撃破を目指す。シミュレーターは `self-sts-engine==1.6.0`。教師は [Apotheosis の公開モデル pi3c10](https://github.com/StS-Apotheosis/Apotheosis/tree/df4348f0e94eaafabfbe32b413aed5c700b8daee/models/pi3c10)。自作モデルには教師のプレイを学習させる。重みはランダムに初期化する。

## 評価だけ行う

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

## 教師の収集から再現する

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
