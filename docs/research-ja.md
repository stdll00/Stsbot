# 初代 Slay the Spire の機械学習 Bot 調査

**最初の実験では、アイアンクラッドのアセンション 0（A0）で、戦闘に勝ちながら HP をどれだけ残せるかを測る。** 次に、戦闘担当のモデルを固定し、ルート・カード報酬・休憩の選択が Act 1 突破率を改善するか調べる。以下では外部資料の結果と、今回クラウドで計測した値を区別する。

## 1. HP と階層をどう使うか

[Kevin Li, *Training a Superhuman Slay the Spire AI*（技術レポート草稿）](https://sts-apotheosis.github.io/report-001.pdf) の §4.2 式 (1) と §4.3.1 式 (5) に、戦闘とランの報酬を分けた例がある。

| 学習対象 | 各判断で加える報酬 | 適用範囲 |
| --- | --- | --- |
| 戦闘の事前学習 | `(回復HP − 失ったHP) / 80 + 3 × 戦闘勝利` | 80 はアイアンクラッドの基準 HP。勝利の項は勝った瞬間だけ |
| ラン全体の戦略 | `(0.3 / 17) × 進んだ階数 + 5 × ラン勝利` | 同レポートの目標は A20 の心臓撃破。Act 1 突破にこの値をそのまま使った実験ではない |

例えば、1 戦で 12 HP 失い、勝利時に 6 HP 回復した場合、割引なしの戦闘報酬の合計は **2.925**。同じ戦闘でターンを増やしても、HP の純増減が同じなら合計は変わらない。レポートの後段では、ポーションなどを温存した価値も戦闘の終了時に考慮する（式 (6)）。

[Apotheosis の公開コード](https://github.com/StS-Apotheosis/Apotheosis/blob/df4348f0e94eaafabfbe32b413aed5c700b8daee/python/sts_train/rewards.py#L490-L538) は草稿より細かい。`CombatReward` は敵へのダメージに最大 0.3 を先払いし、勝利時にはその分を引いて精算する。敵が回復・分裂しても加点が際限なく増えない。`ActReward` と `RunReward` には、敗北時に階層分の加点を取り消す [floor_refund オプション](https://github.com/StS-Apotheosis/Apotheosis/blob/df4348f0e94eaafabfbe32b413aed5c700b8daee/python/sts_train/rewards.py#L34-L58) もある。割引率 1、0 階開始なら、敗北まで長く生きるだけで得られる階層報酬を相殺できる。

### 入力・報酬・評価を分ける

| 用途 | HP | 階層 |
| --- | --- | --- |
| 行動を選ぶための入力 | 現在 HP、最大 HP、残り割合 | 現在の Act、階、マップ上の候補 |
| 学習に返す報酬 | 戦闘中の純増減。自傷と回復も含める | 移動時の差分のみ。現在階を毎手加算すると長引かせるほど有利になる |
| 実力の評価 | 戦闘勝率と終了 HP を併記。死亡を 0 とした平均も残す | 最終到達階の平均・中央値、Act 別突破率、最終勝率 |

**到達とクリアは別のイベント。** ボスの階に到達して死亡しても、その階には到達している。ボス撃破は `boss_won`、Act 終了は対象モードの `victory` や `ep_stats.win` で判定する。フルランでは Act 3 勝利と心臓撃破を分ける。HP を全場面で強く評価すると、焚き火で強化する機会や HP を払う有益なイベントを避ける恐れがある。

## 2. 既存のゲームロジック

| 候補 | 調査した内容 | 制約と用途 |
| --- | --- | --- |
| [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) | [Rust のルール実装](https://github.com/StS-Apotheosis/Apotheosis/tree/df4348f0e94eaafabfbe32b413aed5c700b8daee/crates/sts-engine/src) と [Python の VecEnv](https://github.com/StS-Apotheosis/Apotheosis/blob/df4348f0e94eaafabfbe32b413aed5c700b8daee/engine/python/sts_env/vec_env.py)。単戦、Act、ラン、合法手マスク、並列実行をサポート | **第一候補**。下記で単戦と Act を実行。公開 Bot はアイアンクラッド向け。推論用モデルや報酬関数は公開されているが、[訓練コード一式は未収録](https://github.com/StS-Apotheosis/Apotheosis#repository-layout)。[MIT と権利範囲](https://github.com/StS-Apotheosis/Apotheosis/blob/main/NOTICE.md) |
| [gamerpuppy/sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed) | C++17。[戦闘](https://github.com/gamerpuppy/sts_lightspeed/blob/master/src/combat/BattleContext.cpp) と [ラン進行](https://github.com/gamerpuppy/sts_lightspeed/blob/master/src/game/GameContext.cpp) を実装。アイアンクラッド、無色カード、全 Act を README に記載 | MIT。探索ベースの比較に有用。内部乱数を知った探索があるため、プレイヤーに見える情報だけを使う実験とは分ける |
| [MilesOram/STS](https://github.com/MilesOram/STS) | C++ と Python、基本難易度のアイアンクラッド。[開発記事](https://github.com/MilesOram/STS/blob/main/WriteUp/In-Depth%20Write-Up.md) では戦闘 DQN、戦闘ごとの予想 HP 損失、最終到達階の予測を組み合わせる | 調査時点でライセンスを確認できず、設計の参考に限定 |
| [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) と [spirecomm](https://github.com/ForgottenArbiter/spirecomm) | 初代 PC 版を起動し、標準入出力で JSON の観測とコマンドを交換する。ModTheSpire と BaseMod が必要 | いずれも MIT。実機評価用。手元のゲーム本体が必要。[日本語の導入記事](https://qiita.com/miya_gamedev/items/d6360e62295eb31c08d7) は別フォークのサンプル AI を使っている |

## 3. クラウドでの動作確認

[Apotheosis v1.6.0 の Linux x86_64 版](https://github.com/StS-Apotheosis/Apotheosis/releases/tag/v1.6.0) の SHA-256 を GitHub の配布情報と照合。Python 3.12.14、NumPy 2.3.5、CPU 1 スレッド、ゲーム本体や学習済みモデルなしで実行した。毎回、環境が提示する合法手から一様に 1 つ選んだ。強化学習前の比較基準である。

| アイアンクラッド A0 | 試行数 | 勝利 | 死亡 | 補足 |
| --- | ---: | ---: | ---: | --- |
| 初期デッキ、HP 80、Cultist または Jaw Worm | 1,000 | 823 | 177 | 勝利時の平均終了 HP 46.96、死亡込み 38.65 |
| Neow から Act 1 終了まで | 200 | 0 | 200 | 最終到達階の平均 5.315、中央値 5、最高 16 |

各条件を 2 回実行し、シード別の結果・階・HP 損失・回復・戦闘勝利数・判断回数が一致した。打ち切りと不正手は 0 件。Act ではマップ、イベント、カード報酬、ショップ、焚き火の判断も観測した。簡単な単戦の勝率だけでは連戦で HP を維持できるか判断できない。初代実機との一致、学習後の強さ、全 Act の動作は未検証。

**再現条件**　`sts_env.VecEnv` は 1 環境、初期 seed 1234、`illegal="raise"`。戦闘は `episode="combat", ascension=0` でシード 0〜999。Act は `episode="act", ascension=0, neow_fraction=1.0, neow_ascension=0, final_act=False` で 0〜199。各条件の開始時に `np.random.default_rng(4321)` を作り、各手で `rng.choice(np.flatnonzero(mask))` を実行。今後の最終評価には別の未使用シードを確保する。

**実装上の注意**　[自動リセットの仕様](https://github.com/StS-Apotheosis/Apotheosis/blob/df4348f0e94eaafabfbe32b413aed5c700b8daee/engine/python/sts_env/rollout.py#L1-L10) により、終端直後の観測はすでに次の試合に属する。報酬には `events.hp_healed - events.hp_lost` と `events.floor_delta` を使い、最終値は `ep_stats` から読む。死亡後に次の試合の HP 80 を回復として数えない。時間切れと自然終了も分ける。

## 4. 次に比較する実験

1. **戦闘**　同じ初期条件で、ランダム、ルールベース、合法手マスク付き PPO を比較。手札、エネルギー、ブロック、敵の意図、状態効果を入力にし、シードや未知の山札順は渡さない。戦闘勝利だけの報酬と HP 差分も入れた報酬で、同じ判断回数だけ学習させる。
2. **Act 1**　戦闘方策を固定し、戦略側は突破報酬のみ、階層差分を追加、さらに敗北時の階層加点を相殺、の 3 条件を比較する。主指標は未使用シードでの Act 1 突破率。複数の学習シードで試し、到達階や平均 HP だけで採用を決めない。
3. **実機**　同じ初期条件と操作を実機で照合し、最初に違いが出た観測・合法手を調べる。補助情報を使う探索と、実機で得られる情報だけを使う方策の結果を分ける。

### 比較実験を設計する際に参考になる資料

- [SpireRL の報酬比較記事](https://github.com/temper-zhong/SpireRL/blob/526cad08ba6ab00c08c52bbc82a921f4b11a46f8/docs/research.md) と [報酬関数](https://github.com/temper-zhong/SpireRL/blob/526cad08ba6ab00c08c52bbc82a921f4b11a46f8/spirerl/rewards.py)。著者報告では A0 ディフェクトの Act 2 到達が 10,000 回中 2,393 対 1,602、Act 3 到達が 4 対 6。複数の係数を同時に変えており、HP 項だけの効果は特定できない。
- [Jialeiv/sts-rl-agent](https://github.com/Jialeiv/sts-rl-agent)。A0 アイアンクラッドで戦闘を探索に任せ、戦闘外だけを REINFORCE で学習した例。評価は固定 50 シード。戦闘を固定して比較する参考になる。
- [Fox Row のラン履歴分析](https://foxrow.com/slay-the-spire-statistical-analysis)。階ごとの勝率と Act 境界の関係を解説。到達階が同じでも難易度や心臓への挑戦有無で意味が変わる。履歴集計は戦略の参考になり、戦闘の模倣学習には各手の観測・合法手・選択を別途記録する必要がある。
