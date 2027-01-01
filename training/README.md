# ネットワーク全体の学習(A20H、ネオーから心臓まで)

カード選択、道順、戦闘をひとつのネットワークで学習する PPO。[Apotheosis v2.0.0](https://github.com/StS-Apotheosis/Apotheosis/releases/tag/v2.0.0) のエンジン、入力表現、公開モデルを使う。キャラクターは `--character` で選ぶ(既定はディフェクト)。

本体の `stsbot` はエンジン 1.6.0 に固定しているため、仮想環境を分ける。`stsbot` の動作には影響しない。

## 何を比べるか

| 名前 | ネットワーク | 出発点 |
|---|---|---|
| `mlp` | 小さい構造(785万) | ゼロから |
| `t128` | Transformer(320万) | ゼロから |
| `t256` | Transformer(1,325万) | サイレントの公開モデル |

同じ時間、同じ対局数の両方で比べる。評価は補助も先読みも付けず、ネットワークが一番良いと思う手だけで行う。

## 準備(Windows、PowerShell)

リポジトリの直下で実行する。

```powershell
uv venv --python 3.12 training\.venv
uv pip install --python training\.venv\Scripts\python.exe numpy==2.3.5 https://github.com/StS-Apotheosis/Apotheosis/releases/download/v2.0.0/self_sts_engine-2.0.0-cp311-abi3-win_amd64.whl
uv pip install --python training\.venv\Scripts\python.exe torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
git clone --depth 1 --branch v2.0.0 https://github.com/StS-Apotheosis/Apotheosis ..\Apotheosis
```

新しい PowerShell を開くたびに、次の3行を実行する。

```powershell
$env:APOTHEOSIS = (Resolve-Path ..\Apotheosis)
$env:PYTHONPATH = (Resolve-Path training)
$py = (Resolve-Path training\.venv\Scripts\python.exe)
```

## 1. 速さを測る(約5分)

```powershell
& $py -m a20train.bench --device cuda --micro 512
```

毎秒の手数、GPU メモリ、2億手にかかる時間が構造ごとに出る。メモリ不足なら `--micro 256` にする。結果は変わらず、遅くなるだけ。

学習は、長さの近い盤面をまとめて GPU に渡す(`--fast`、既定)。勾配は丸めの差を除いて同じで、GPU への呼び出しが減る。以前の方法と比べるときは `--compare` を付ける。

```powershell
& $py -m a20train.bench --archs t256 --init silent_sbc3 --device cuda --micro 512 --compare
```

ウォッチャーの実際の盤面4,096手では、GPU へ送る演算が約4割、余白を含むトークンが約2割減った(CPU で数えた値)。GPU での速さは、上のコマンドで測るまで分からない。メモリに余裕があれば `--micro 1024` でさらに呼び出しが減る。他の学習が動いているときは測らない。

PyTorch が予約する GPU メモリは、カードの8割までにしてある(`common.GPU_SHARE`)。上限がないと、使い終えた分を抱え込んで12GBを超え、Windows がメインメモリへ移すため、エラーも出ないまま約10分の1の速さになる。`a20train.train` と `a20train.clone` は、同じ PC で別の学習が GPU を使っていれば、終わるまで待つ。

## 2. 練習開始点を作る(約1分)

通しのランの4分の1を、記録済みのランのボス戦入口から始める。評価に使うランは除いてある。

```powershell
$g = "experiments\defect-endgame"
$h = "experiments\defect-heart"
$x = "experiments"
& $py -m a20train.snapshots $g\heart.jsonl.gz $g\spire.jsonl.gz $g\relic-wins.jsonl.gz $g\training-win.jsonl.gz $h\ascent-act4.jsonl.gz $g\after20.jsonl.gz $g\before20.jsonl.gz $g\dev20.jsonl.gz $g\parents.jsonl.gz $h\after20.jsonl.gz $x\defect-beyond\after20.jsonl.gz $x\defect-beyond\before20.jsonl.gz $x\defect-city\shop20.jsonl.gz $x\defect-deck\scale20.jsonl.gz $x\defect-deck\base20.jsonl.gz --output runs\full\starts.json.gz
```

16階と33階が各500、50階328、51階80、55階16、56階4と表示されればよい。56階が1以下だと、心臓戦の練習はほとんど勝てない。

練習の開始点は2種類ある。ここで作った記録と、学習中のランが自力で着いたボス戦の入口(新しい順に500)。半分ずつ使う(`--own-share`)。以前は自力の入口が記録を押し出していた。同じネットワークでも、33階の勝率は記録の入口で約20%、自力で着いた入口で約6%。1,366万手の学習では、33階の練習が500戦1勝まで落ち、第3幕へ進むランも減った。今は記録を残し、勝ったり負けたりする入口ほど多く選ぶ。古い学習を `--starts` 付きで再開すると、押し出された記録も戻る。

決まったデッキでの練習も足せる。`--decks` にエンジンのシナリオ(JSON Lines)を渡すと、練習の半分をその状態から始める。`act` が4の行は、第4幕の入口の休憩所(`room` は `rest`、`floor` は53)から始まる。人間の勝者のデッキで作ったファイルは、出典の扱いを決めていないためリポジトリには入れていない。

## 3. 学習する

```powershell
& $py -m a20train.train --arch t256 --init silent_sbc3 --starts runs\full\starts.json.gz --micro 512 --resume --output runs\full\silent
& $py -m a20train.train --arch t128 --starts runs\full\starts.json.gz --resume --output runs\full\zero
& $py -m a20train.train --arch mlp --starts runs\full\starts.json.gz --resume --output runs\full\small
```

- 1つずつ動かす。止めたいときは Ctrl+C を1回。今の更新を終えて保存し、止まる。電源が落ちても10分ごとの保存が残る。同じコマンドで続きから始まる。進行中のランも復元する。
- `--hours 12` を付けると、12時間で保存して終わる。
- 途中経過は `log.jsonl` に残り、1,000万手ごとに256ランの評価が出る。
- `log.jsonl` の `practice` は、階ごとの最近500戦の勝率。ランが終わってから数えるので、始めの数回の更新では勝ちが少なく出る。`33` が0.05を下回り続けたら、練習が役に立っていない。
- `steps` は、1回の更新で重みを動かした回数。集めた手を2周使うと約16回(`rows` ÷ `--batch` × 2)。いつも数回で `stopped` になるなら、`--lr` が大きすぎる。
- 1. で使った `--micro` をここでも使う。

別の場所で学習した途中のモデルから始めるときは、`--init` にその `.pt` を渡す。構造とキャラクターが同じことを確かめ、値の予測も含めて引き継ぐ。

## 4. 評価して比べる

```powershell
& $py -m a20train.evaluate runs\full\silent\last.pt --output runs\full\silent-88001.jsonl
& $py -m a20train.compare training\baselines\stsbot-endgame-88001.jsonl runs\full\silent-88001.jsonl
```

シード88001は選ぶための1,024ラン。選び終えたら一度だけ、未使用のシードで確かめる。

```powershell
& $py -m a20train.evaluate runs\full\silent\last.pt --seed 88002 --runs 3072 --final --output runs\full\final.jsonl
```

ボス戦だけの試験は `a20train.fights`。同じ入口から1回ずつ戦わせ、ボスごとの勝ち数を比べる。

```powershell
& $py -m a20train.fights play training\exam-defect.json.gz --policy runs\full\silent\last.pt --output runs\full\silent-exam.jsonl
```

## 多数の CPU で1つのネットワークを学習する

`a20train.team` は、共有フォルダを使って重みを平均する。各自が自分のランで学習し、決まった時刻に重みの変化を書き、0番が平均して次の重みを配る。途中の離脱や参加は自由。AMX を持つ CPU では4コア1台で、`t256` が毎秒約100手、`t128` が約160手だった。

```
python -m a20train.team 共有フォルダ --arch t256 --init silent_sbc3
python -m a20train.train --team 共有フォルダ --member 0 --arch t256 --init silent_sbc3 --starts starts.json.gz --resume --output runs/member0
```

## 先読みの対戦を手本にして始める

ゼロからの学習の代わりに、`stsbot` の深い先読みが打った手をまねるところから始められる。公開モデルが知らないウォッチャー向け。先読みは1手ごとに何十回も戦闘を進めるので遅いが、手本にすれば、ネットワークは先読みなしで近い手を選べるようになる。

手本は[深い先読み](https://github.com/stdll00/stsbot/pull/42)の記録をそのまま使う。評価用のシードと混ざらないよう、専用のシードで作る。

```
python -m scripts.deep_battles play --character watcher --side deep --seed 770033 --episodes 6144 --workers 4 --output runs/teacher/deep.jsonl
python -m a20train.clone runs/teacher --pattern "*.jsonl" --arch t128 --character watcher --output runs/full/clone.pt
```

記録された手と、そのランが最後に得た報酬の合計の両方を学ぶ。記録は学習の前にエンジンで再生して、盤面を作り直す。1手でも合わなければ止まる。4%のランは学習に使わず、過学習を確かめるために残す。

書き出したファイルは `a20train.evaluate` でそのまま評価できる。`--init` に渡すか、`--team` の共有フォルダに `global.pt` として置くと、そこから自分のランでの学習が始まる。

手本作りから評価までを、付きっきりにならずに進めるには `a20train.teach` を使う。リポジトリの直下で動かす。手本は `stsbot` 本体の環境で作るので、先に `uv sync --locked` を実行する。

```
python -m a20train.teach start runs/teacher
python -m a20train.teach status runs/teacher
python -m a20train.teach stop runs/teacher
```

- 裏で低い優先度で動き、始めたウィンドウを閉じても続く。再起動で止まったら、同じ `start` で続きから進む。
- 既定はディフェクト6,144ラン、8並列。1コアで1ラン約41秒(Xeon 2.10GHz)。メモリは手本作りに約4.5GB。学習は1回に512手ずつで、GPU メモリは3. の `--micro 512` と同じくらい。
- 1,024ランたまった時点で、小さく学習して512ランで評価する。第3幕へ進むのが10%未満なら `progress.log` に警告を残す。手本作りは続ける。
- 最後に600万手を学習し、シード88001の1,024ランで今の方策と比べる。結果は `result.log`。そこで終わり、対戦学習は始めない。

学習が伸びないときは、動かしたまま次で様子を見られる。練習の開始点の内訳、経過、GPU の計算が CPU と合うか、固定のボス戦の試験を出す。

```
python -m a20train.diagnose runs/full/silent
```

学習したネットワークに深い先読みを付けて、通しのランを対戦させるには `a20train.deep` を使う。ウォッチャーでは、この組み合わせが今のところ一番強い([結果](../experiments/watcher-network/README.md))。1ランあたりCPU 1コアで約1分半。ウォッチャーでは50階から先だけ先読みを4倍深くする(`--late same` で元の深さ)。途中で止めても、同じコマンドで続きから進む。出力はそのまま次の手本になる(`a20train.clone` に `--pattern "*.jsonl"` を付ける)。対局の打ち切りは `stsbot` の規則(1戦30ターンなど)で、`a20train.evaluate` より厳しい。ネットワークだけの成績を同じ規則で比べるときは `--no-search` を付ける。

```
python -m a20train.deep models/a20/watcher/network.pt --character watcher --seed 770050 --runs 64 --output runs/full/deep.jsonl
```

手本を学んだネットワークを自分で対戦させて伸ばすところは、`a20train.grow` が付きっきりにならずに進める。ウォッチャー専用で、`models/a20/watcher/network.pt` から始める。

```
python -m a20train.grow start runs/grow --after runs/teacher
python -m a20train.grow status runs/grow
python -m a20train.grow stop runs/grow
```

- 2,000万手ごとにシード88001の1,024ランで評価し、一番良かった重みから離れすぎないように学ぶ。2回続けて伸びなければそこで終わる。最大2億手。
- 元より良くなったら、最後に両方へ深い先読みを付け、未使用の同じ2,048開始で比べる。`progress.log` の最後の行が `DONE:` なら完了。
- `--after` を付けると、そのフォルダの `a20train.teach` が終わるまで待つ。GPU の学習を2つ同時に動かさないため。
- 再起動で止まったら、同じ `start` で続きから進む。やり直しになる学習は5分ぶんまで。

自分で `a20train.train` を動かすときは、次の設定を付ける。付けずに続けると、500万手で元より大きく弱くなった。

```
python -m a20train.train --arch t128 --character watcher --init runs/full/clone.pt --anchor runs/full/clone.pt --sharpen 3.3 --scale-acts --lr 2e-5 --value-lr 3e-4 --entropy 0.002 --resume --output runs/full/watcher
```

| 設定 | 働き |
|---|---|
| `--sharpen` | 対局中の手の散らばりを抑える。手本を学んだだけでは迷いが大きく、そのまま対局すると第3幕進出が3分の1に落ちる |
| `--anchor` | 出発点の打ち方から離れすぎないように引き戻す。最初の更新では評価だけを慣らす |
| `--scale-acts` | 手の良し悪しの尺度を幕ごとにそろえる。後半の戦闘は報酬が大きく、前半の学習がその雑音に埋もれるため |
| `--lr`、`--value-lr` | 打ち方は小さく、評価は大きく動かす |

## 報酬

| 内容 | 値 |
|---|---:|
| 1階進む | 0.02 |
| 第1幕、第2幕のボス | 0.1、0.3 |
| 第3幕のボス2体 | 各0.5 |
| 盾と矛 | 1.0 |
| 鍵1本 | 0.05 |
| 心臓 | 3.0 |

ほかに残り HP の割合の0.3倍を「状態の良さ」として加減する。合計は最後に打ち消し合うので、HP を貯めること自体は得にならない。

## 確かめたこと、まだのこと

- 確認済み(Linux の CPU、PyTorch 2.16.0 と 2.11.0): 学習、保存、再開、評価、分担学習。公開モデルを読み込むと、公開元の実装と同じ評価値になる。`stsbot` のディフェクトの記録ランは同じ操作でそのまま再生できる。
- 確認済み(Windows、RTX 4070、`--micro 512`): 学習、保存、途中の評価。`t256` は計測で毎秒2,127手、本番の学習で約1,100〜1,350手。GPU メモリは3.5GB。
- **未確認:** `--micro 1024` での速さ、記録の開始点を残した学習が長い目で強くなるか。

テストは `& $py -m pytest training\tests`(`pytest` は別に入れる)。
