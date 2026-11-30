
---

## 434 — `-g` が N=25 の入力（並べ替え済みファイル）をそのまま使えるようにする（2026-11-30 作成、未実行）

カーネルと起動の形は 431 と同じ。変えるのは .py の入力の探し方だけ。

### 変更点

| ファイル | 変更 |
|---|---|
| `434Py_kernel_maxd16_final.py` | `ensure_crunner_input_bin` が、並べ替え済みファイル（`….sched394f.bin`）を**最初に**探し、有効ならそれをそのまま返す。絞り込み済みファイルは要らない。ファイル名の式は `_crunner_filtered_fname` に出した。実行行は 433Py 比 4 行減／12 行増（タグ 2 行と表のバイナリ名を含む）。土台は suzuki の 432Py 最終稿から作った 433Py |
| `434_kernel_maxd16.cu` | 433 と同じコード（注記のみ追加、コード差 0/0）。既定ビルドの qmrv は 431 と同じ SASS（`6bbf0c52`、663 命令）であることをハードゲート。432・433 の切り替えは既定 0 のまま残る |
| `434_validate.sh` | 431 のハーネス＋D25 |

### ゲート

- S0 静的／S1 ptxas／S2〜S9 SASS／RS rowscan／Y2 CPU（ハード）
- G：`-g 21 22`（約 7 分）。オラクル一致、results.bin sha が 431 と同じ、kernel_ms が 431 の ±2% 以内（ハード）
- **D25**：`-g 25 25` を起動し、dispatch.log が `…d17only_417.bin.sched394f.bin` を指していること、C ランナーのログに `[gpu-config] BLOCK=64 MAX_BLOCKS=1120` が出ることを確認して止める。止めたあと GPU が空であることも確認（ハード）。測定ではない。N=25 の並べ替え済みファイルがそのディレクトリに無ければスキップ（INFO）。

### 確認済み（Claude 側）と未確認

- ハーネスは GPU ツールを模擬した通し稼働で、G と D25（起動→確認→停止→後始末）の道を確認。
- .py の実行行の差分は確認済み。**Codon でのビルドと、実際の `-g 25 25` の動きは Claude 側では確認できない**（ハーネスの CB と D25 が実機で確認する）。

### 採用則

ハード全通過 → **434 が本番**。カーネルは変わらないので、本番値は 431 のものを引き継ぐ（N=21 44,939.039／N=22 374,752.969／N=23 3,267,238.000／N=24 29,796,346 ms）。

### 実行手順（NQ_CRunner、本番ディレクトリ。約 15 分）

```bash
# 434_kernel_maxd16.cu / 434Py_kernel_maxd16_final.py / 434_validate.sh を置く
# （差分ゲート用に 433_kernel_maxd16.cu と 433Py_kernel_maxd16_final.py が見つかる場所にあると良い）
screen -S nq434
bash 434_validate.sh 2>&1 | tee 434_validate_stdout.log
# デタッチは Ctrl+A → D（Ctrl+Z は使わない）
```

- 送ってほしいもの：`434_validate_stdout.log` と `434_validate_<日時>.tar.gz`。
- 週末に全体を走らせるとき（434 採用後）：
  ```bash
  env -u NQ_LOGIC -u NQ_BLOCK -u NQ_MAX_BLOCKS -u NQ_CARVEOUT -u NQ_LAYOUT -u NQ_REC_OUT -u NQ_HELPER_CTX -u NQ_HELPER_MB \
    script -qfec "./434Py_kernel_maxd16_final -g 5 25" 434_g5_25_stdout.log
  ```
  N=25 は約 82 時間の見込み（未測定）。

### 納品物

`434_kernel_maxd16.cu`、`434Py_kernel_maxd16_final.py`、`434_validate.sh`、`434_README_append.md`（本書）、`431_g5_25_results_README_append.md`（週末の走行の記録）、`434_README_head_20261130.md`（README 冒頭の差し替え）。
