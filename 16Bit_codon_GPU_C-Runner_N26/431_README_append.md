
---

## 431 — qmrv の pop を「1 周回に最大 2 フレーム・直線」にし、-g 経路を BLOCK 64 × MAX_BLOCKS 1120 で起動する（2026-11-27 作成、未実行）

430 で採用則を満たした組（p2＋64×1120：N=21 0.8327、N=22 0.8199）を、本番の `-g` 経路に載せて N=21〜23 で確かめる。

### 変更点

| ファイル | 変更 |
|---|---|
| `431_kernel_maxd16.cu` | 430 比 コード 1 行：`QMRV_POPLOOP` の既定を 1 → 2。既定ビルドの qmrv は 430 の p2 と同じ SASS（`6bbf0c52`、663 命令、112 B、48 レジスタ）になることをハードゲート。dfs・キューのカーネルは不変 |
| `431Py_kernel_maxd16_final.py` | **suzuki の 430Py 最終稿（11/27 受領、説明を先頭の docstring にまとめた版）を土台**に、実行行 4 行：VERSION_TAG、REV_TAG、表の行（`./431_kernel_maxd16`、環境に `NQ_BLOCK=64` を追加）、`A10G_FINAL_DEFAULT_MAX_BLOCKS` 1280 → 1120。431 の説明は 3 つ目の docstring（空だった枠）に入れた |
| `431_validate.sh` | 429 のハーネスを 64×1120・p2 用に直したもの＋脇のセル |

- `A10G_FINAL_DEFAULT_BLOCK` は 32 のまま（Codon 側の経路を変えないため）。C ランナーのブロックは表の `NQ_BLOCK=64` で渡る。そのため dispatch.log の `[crunner-config] block=32 stride=35840` は .py 側の値で、実際の起動は `[gpu-config] BLOCK=64 MAX_BLOCKS=1120 stride=71680`。
- スレッド数は 71,680（28 ワープ／SM）。results.bin の stride も 71,680 になる。
- **キュー・現行探索（フレーム 160〜192 B）を 64×1120 で走らせない。** 戻すときは表の `NQ_BLOCK=64` を外し、MAX_BLOCKS を 960 に。
- .py の注記の置き場所が `#` 行から docstring に変わったので、ハーネスの注記ゲートは「`## 431 ` で始まる行がある」に変えた。

### 確認済み（Claude 側）

- 431 の既定ビルド（CPU）は、キュー探索とレコード別に一致（N=21・22・23 のサンプル各約 1,000 件、N=25 の 16 件）。コード領域は 430 と 1 行違いで、430 の p2 変種（N=17 の全 1,952,839 件で一致済み）と同じプリプロセス結果。
- .py の実行行は 430Py 最終稿と 4 行違い（コメント行を除く）。**Codon でのビルドは Claude 側ではしていない**（ハーネスの CB で実機ビルド）。
- ハーネスは GPU ツールを模擬した通し稼働で、採用・不採用の両方の道と脇のセルを確認。

### 事前登録（11/27、GPU を動かす前に固定）

| | 予測 | 反証 |
|---|---|---|
| G21 | 430 の C21（45,019.293 ms）の ±3% 以内、results.bin sha `aaee8e89` | |
| G22 | 430 の M22（374,836.781 ms）の ±3% 以内、results.bin sha `756cffdf` | |
| G23 | 429 の G23（3,994,061.75 ms）の 0.79〜0.85 倍（約 53〜57 分） | 0.90 以上 |
| 脇 | p2 の 64×960・64×1280、p3 の 64×1120 は、どれも G21 の 0.97〜1.05 倍 | 0.97 未満なら次の候補 |

### 採用則

ハード全通過、かつ G21・G22・G23 がそれぞれ 429 の値より速い → **431 が本番**。N=21〜23 の本番値はこの走行の値になる。届かなければ 429 のまま。

### 実行手順（NQ_CRunner、本番ディレクトリ＝入力と `rev386_validation_helpers.py` がある場所。約 1 時間 15 分）

```bash
# 431_kernel_maxd16.cu / 431Py_kernel_maxd16_final.py / 431_validate.sh を置く
# （差分ゲート用に 430_kernel_maxd16.cu と 430Py_kernel_maxd16_final.py（最終稿）も同じ場所にあると良い）
STATIC_ONLY=1 bash 431_validate.sh
screen -S nq431
bash 431_validate.sh 2>&1 | tee 431_validate_stdout.log
# デタッチは Ctrl+A → D（Ctrl+Z は使わない）
```

- 送ってほしいもの：`431_validate_stdout.log` と `431_validate_<日時>.tar.gz`。
- `NMAX=22` で約 15 分、`SIDE=0` で脇のセルを省略。
- 採用後に N=24 を走らせる場合：`NMIN=24 NMAX=24 SKIP_BUILD=1 TIMEOUT_DURATION=16h bash 431_validate.sh`（見込み約 8 時間 20 分、未測定）。

### 納品物

`431_kernel_maxd16.cu`、`431Py_kernel_maxd16_final.py`、`431_validate.sh`、`431_README_append.md`（本書）、`430_results_README_append.md`（430 の結果）。
