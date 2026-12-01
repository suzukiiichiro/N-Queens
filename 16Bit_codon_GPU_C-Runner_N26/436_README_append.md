
---

## 436 — 行スロットの並び順（中央から、c8）を `-g` 経路の既定にする（2026-12-01 作成、実機未実行）

### 変更点

| ファイル | 変更 |
|---|---|
| `436_kernel_maxd16.cu` | `QMRV_ORDER` の既定を 0 → 1（コード 1 行。`QMRV_ORDER_C` は 8 のまま）。既定ビルドの qmrv は 435 の c8 と同じ SASS（`7acf5954`、697 命令、112 B、48 レジスタ）、`-DQMRV_ORDER=0` は 431 と同じ SASS（`6bbf0c52`、663 命令）であることをハードゲート |
| `436Py_kernel_maxd16_final.py` | 実行行 3 行（VERSION_TAG、REV_TAG、表のバイナリ名）と docstring（435 の結果、436 の説明）。土台は 435Py（434Py 最終稿から作ったもの） |
| `436_validate.sh` | 431・434 のハーネスの形（`-g 21 23`） |

N=23（16 行）の標本では中央 9 のほうが周回で 0.35% 少ない（0.9071 対 0.9106）。GPU で 2 つの N を測ったのは c8 なので、436 は c8 にする。N ごとに中央を変えるかどうかは、N=24・25 の標本を数えてから決める。

### ゲート

- S0 静的／S1 ptxas／S2〜S8 SASS／S9 既定ビルドの qmrv＝435 の c8／S10 `-DQMRV_ORDER=0` の qmrv＝431／RS rowscan／Y2 CPU（ハード）
- G：`-g 21 23`。N ごとに、qmrv・pop 2 フレーム・order=1 c=8、64×1120、claims、オラクル一致、results.bin sha が 431 と同じ（`aaee8e89`／`756cffdf`／`b56eeda5`）、431 より速い（ハード）

### 事前登録（12/1、GPU を動かす前に固定）

- G21 は 435 の c8（40,212.430 ms）の ±3% 以内
- G22 は 435 の c8（343,274.469 ms）の ±3% 以内
- G23 ÷ 431 の G23（3,267,238.000 ms）は 0.88〜0.94（周回数の比 0.9106 → 約 49 分 35 秒）

### 採用則

ハード全通過（G21・G22・G23 がそれぞれ 431 の値より速いことを含む）→ **436 が本番**、N=21〜23 の本番値を更新。届かなければ 434 のまま。

### 確認済み（Claude 側）と未確認

- 確認済み：既定ビルドの CPU ハーネスが N=17 の全レコードで 434 とレコード別に一致。.py と .cu の差分。ハーネスの通し稼働（GPU ツールと Codon は模擬）。
- 未確認：nvcc でのビルド結果が 435 の c8 と同じ SASS になること（S9 が確かめる）、`-g` 経路での時間、N=23 の時間。

### 実行手順（NQ_CRunner、本番ディレクトリ。約 1 時間 5 分）

```bash
# 436_kernel_maxd16.cu / 436Py_kernel_maxd16_final.py / 436_validate.sh を置く
# （差分ゲート用に 435_kernel_maxd16.cu と 435Py_kernel_maxd16_final.py が見つかる場所にあると良い）
screen -S nq436
bash 436_validate.sh 2>&1 | tee 436_validate_stdout.log
# デタッチは Ctrl+A → D
```

- 送ってほしいもの：`436_validate_stdout.log` と `436_validate_<日時>.tar.gz`。
- N=22 までで止める場合（約 10 分）：`NMAX=22 bash 436_validate.sh`。

### 納品物

`436_kernel_maxd16.cu`、`436Py_kernel_maxd16_final.py`、`436_validate.sh`、`436_README_append.md`（本書）、`435_results_README_append.md`（435 の結果の記録）、`436_README_head_20261201.md`（README 冒頭の差し替え）。
