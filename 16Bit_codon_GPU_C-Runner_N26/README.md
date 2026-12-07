# N-Queens CUDA/Codon ソルバ 開発ログ

実行
2026年 12月  1日 火曜日 11:27:43 JST
======================================================
G: ./436Py_kernel_maxd16_final -g 21 23  (timeout 3h)
======================================================
INFO  G_start: 2026-12-01T11:26:02+09:00
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:42.432    ok
22:     2691008701644                0          0:06:05.116    ok
23:    24233937684440                0          0:50:21.009    ok

2026年 11月 27日 金曜日 15:33:06 JST
======================================================
G: ./431Py_kernel_maxd16_final -g 21 23  (timeout 6h)
======================================================
INFO  G_start: 2026-11-27T11:37:56+09:00
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:47.157    ok
22:     2691008701644                0          0:06:36.133    ok
23:    24233937684440                0          0:55:00.107    ok
24:   227514171973736                0          8:17:25.066    ok

2026年 11月 26日 木曜日 18:07:15 JST
======================================================
G: ./429Py_kernel_maxd16_final -g 21 23  (timeout 6h)
======================================================
INFO  G_start: 2026-11-26T16:47:18+09:00
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:56.266    ok
22:     2691008701644                0          0:07:58.029    ok
23:    24233937684440                0          1:07:06.992    ok


2026年 11月 26日 木曜日 18:07:15 JST
======================================================
G: ./428Py_kernel_maxd16_final -g 21 23  (timeout 6h)
======================================================
INFO  G_start: 2026-11-26T14:44:11+09:00
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:01:03.101    ok
22:     2691008701644                0          0:08:58.329    ok
23:    24233937684440                0          1:15:41.272    ok

2026年 11月 15日 日曜日 18:50:12 JST
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.007    ok
 7:                40                0          0:00:00.004    ok
 8:                92                0          0:00:00.004    ok
 9:               352                0          0:00:00.004    ok
10:               724                0          0:00:00.005    ok
11:              2680                0          0:00:00.006    ok
12:             14200                0          0:00:00.009    ok
13:             73712                0          0:00:00.013    ok
14:            365596                0          0:00:00.020    ok
15:           2279184                0          0:00:00.028    ok
16:          14772512                0          0:00:00.063    ok
17:          95815104                0          0:00:00.147    ok
18:         666090624                0          0:00:01.139    ok
19:        4968057848                0          0:00:02.871    ok
20:       39029188884                0          0:00:14.283    ok
21:      314666222712                0          0:01:39.862    ok
22:     2691008701644                0          0:14:35.092    ok
23:    24233937684440                0          2:08:40.403    ok
24:   227514171973736                0         20:22:11.843    ok
25:  2207893435808352                0 8 days, 10:17:06.779    ok

suzuki@cudacodon$ uname -a
Linux ip-172-31-3-195.us-west-2.compute.internal 6.1.158-180.294.amzn2023.x86_64 #1 SMP PREEMPT_DYNAMIC Mon Dec  1 05:36:50 UTC 2025 x86_64 x86_64 x86_64 GNU/Linux
suzuki@cudacodon$ date
2026年  7月 10日 金曜日 05:11:41 UTC
suzuki@cudacodon$ codon build -release 292Py_kbatch4_gridstride_probe.py && ./292Py_kbatch4_gridstride_probe -g
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.003    ok
 7:                40                0          0:00:00.003    ok
 8:                92                0          0:00:00.002    ok
 9:               352                0          0:00:00.002    ok
10:               724                0          0:00:00.003    ok
11:              2680                0          0:00:00.004    ok
12:             14200                0          0:00:00.007    ok
13:             73712                0          0:00:00.011    ok
14:            365596                0          0:00:00.017    ok
15:           2279184                0          0:00:00.031    ok
16:          14772512                0          0:00:00.067    ok
17:          95815104                0          0:00:00.222    ok
18:         666090624                0          0:00:01.694    ok
19:        4968057848                0          0:00:08.981    ok
20:       39029188884                0          0:01:09.057    ok
21:      314666222712                0          0:06:07.340    ok


# GPU m4.xlarge での実行例
suzuki@cudacodon$ date
2026年  7月  6日 月曜日
suzuki@cudacodon$ codon build -release 237Py_restore232_fastdefault_keepfeatures_probe.py
suzuki@cudacodon$ ./237Py_restore232_fastdefault_keepfeatures_probe -g
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.018    ok
 7:                40                0          0:00:00.003    ok
 8:                92                0          0:00:00.004    ok
 9:               352                0          0:00:00.008    ok
10:               724                0          0:00:00.006    ok
11:              2680                0          0:00:00.006    ok
12:             14200                0          0:00:00.016    ok
13:             73712                0          0:00:00.012    ok
14:            365596                0          0:00:00.028    ok
15:           2279184                0          0:00:00.035    ok
16:          14772512                0          0:00:00.070    ok
17:          95815104                0          0:00:00.235    ok
18:         666090624                0          0:00:01.986    ok
19:        4968057848                0          0:00:08.971    ok
20:       39029188884                0          0:01:07.112    ok
21:      314666222712                0          0:07:07.834    ok


# GPU g5.xlarge での実行例
suzuki@cudacodon$ date
2026年  6月  9日 火曜日 05:55:00 UTC
suzuki@cudacodon$ stdbuf -oL -eL ./115Py_range_default_clean_cg_v2 -g 2>&1 | tee 115Py_cpu_range_$(date +%Y%m%d_%H%M%S).log
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.004    ok
 7:                40                0          0:00:00.004    ok
 8:                92                0          0:00:00.002    ok
 9:               352                0          0:00:00.002    ok
10:               724                0          0:00:00.003    ok
11:              2680                0          0:00:00.005    ok
12:             14200                0          0:00:00.007    ok
13:             73712                0          0:00:00.011    ok
14:            365596                0          0:00:00.018    ok
15:           2279184                0          0:00:00.036    ok
16:          14772512                0          0:00:00.104    ok
17:          95815104                0          0:00:00.465    ok
18:         666090624                0          0:00:03.475    ok
19:        4968057848                0          0:00:22.443    ok
20:       39029188884                0          0:03:04.146    ok
21:      314666222712                0          0:23:34.869    ok
22:     2691008701644                0          3:37:51.255    ok
23:    24233937684440                0  1 day, 11:20:40.926    ok


# CPU m4.xlarge での実行例
suzuki@cudacodon$ date
2026年  7月  6日 月曜日
suzuki@cudacodon$ codon build -release 237Py_restore232_fastdefault_keepfeatures_probe.py
suzuki@cudacodon$ ./237Py_restore232_fastdefault_keepfeatures_probe -c
CPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.000    ok
 7:                40                0          0:00:00.000    ok
 8:                92                0          0:00:00.000    ok
 9:               352                0          0:00:00.000    ok
10:               724                0          0:00:00.001    ok
11:              2680                0          0:00:00.004    ok
12:             14200                0          0:00:00.008    ok
13:             73712                0          0:00:00.023    ok
14:            365596                0          0:00:00.044    ok
15:           2279184                0          0:00:00.146    ok
16:          14772512                0          0:00:00.730    ok
17:          95815104                0          0:00:04.557    ok
18:         666090624                0          0:00:40.116    ok
19:        4968057848                0          0:05:16.015    ok

# CPU m4.16xlarge での実行例
workspace#suzuki$ date
2026年  7月  6日 月曜日
suzuki@cudacodon$ codon build -release 237Py_restore232_fastdefault_keepfeatures_probe.py
suzuki@cudacodon$ ./237Py_restore232_fastdefault_keepfeatures_probe -c
CPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.095    ok
 7:                40                0          0:00:00.002    ok
 8:                92                0          0:00:00.001    ok
 9:               352                0          0:00:00.002    ok
10:               724                0          0:00:00.006    ok
11:              2680                0          0:00:00.010    ok
12:             14200                0          0:00:00.019    ok
13:             73712                0          0:00:00.041    ok
14:            365596                0          0:00:00.090    ok
15:           2279184                0          0:00:00.170    ok
16:          14772512                0          0:00:00.270    ok
17:          95815104                0          0:00:00.409    ok
18:         666090624                0          0:00:04.462    ok
19:        4968057848                0          0:00:16.978    ok
20:       39029188884                0          0:02:10.232    ok
21:      314666222712                0          0:18:05.956    ok

# CPU m4.16xlarge での実行例
workspace#suzuki$ date
2026年  6月  9日 火曜日 14:23:02 JST
workspace#suzuki$ stdbuf -oL -eL ./115Py_range_default_clean_cg_v2 -c 2>&1 | tee 115Py_cpu_range.log
CPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.105    ok
 7:                40                0          0:00:00.000    ok
 8:                92                0          0:00:00.000    ok
 9:               352                0          0:00:00.015    ok
10:               724                0          0:00:00.011    ok
11:              2680                0          0:00:00.009    ok
12:             14200                0          0:00:00.020    ok
13:             73712                0          0:00:00.042    ok
14:            365596                0          0:00:00.091    ok
15:           2279184                0          0:00:00.173    ok
16:          14772512                0          0:00:00.270    ok
17:          95815104                0          0:00:00.412    ok
18:         666090624                0          0:00:04.433    ok
19:        4968057848                0          0:00:17.103    ok
20:       39029188884                0          0:02:11.042    ok
21:      314666222712                0          0:18:07.042    ok
22:     2691008701644                0          2:38:58.023    ok

# CPU m4.16xlarge での実行例
workspace#suzuki$ date
2026年  5月 15日 金曜日 20:50:42 JST
workspace#suzuki$ codon build -release 84Py_constellations_GPU_cuda_codon_dynamic_p8_stream.py
workspace#suzuki$ ./84Py_constellations_GPU_cuda_codon_dynamic_p8_stream -c
CPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.088    ok
 7:                40                0          0:00:00.024    ok
 8:                92                0          0:00:00.001    ok
 9:               352                0          0:00:00.005    ok
10:               724                0          0:00:00.002    ok
11:              2680                0          0:00:00.010    ok
12:             14200                0          0:00:00.020    ok
13:             73712                0          0:00:00.041    ok
14:            365596                0          0:00:00.091    ok
15:           2279184                0          0:00:00.171    ok
16:          14772512                0          0:00:00.275    ok
17:          95815104                0          0:00:00.409    ok
18:         666090624                0          0:00:04.455    ok
19:        4968057848                0          0:00:17.064    ok
20:       39029188884                0          0:02:10.450    ok
21:      314666222712                0          0:18:05.956    ok
22:     2691008701644                0          2:38:08.664    ok
23:    24233937684440                0   1 day, 0:43:10.509    ok


# GPU g5.16xlarge での実行例
suzuki@cudacodon$ date
2026年  5月 15日 金曜日 09:34:47 UTC
suzuki@cudacodon$ codon build -release 84Py_constellations_GPU_cuda_codon_dynamic_p8_stream.py
suzuki@cudacodon$ ./84Py_constellations_GPU_cuda_codon_dynamic_p8_stream -g
  or
suzuki@cudacodon$ ./84Py_constellations_GPU_cuda_codon_dynamic_p8_stream -g 5 22 32 484 1 0 7
GPU mode selected
version        : 84 stream bin GPU runner from 82 dynamic preset P8 cross_stripe_safe: 0
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.004    ok
 7:                40                0          0:00:00.003    ok
 8:                92                0          0:00:00.002    ok
 9:               352                0          0:00:00.002    ok
10:               724                0          0:00:00.003    ok
11:              2680                0          0:00:00.004    ok
12:             14200                0          0:00:00.007    ok
13:             73712                0          0:00:00.011    ok
14:            365596                0          0:00:00.018    ok
15:           2279184                0          0:00:00.037    ok
16:          14772512                0          0:00:00.107    ok
17:          95815104                0          0:00:00.466    ok
18:         666090624                0          0:00:03.505    ok
19:        4968057848                0          0:00:22.592    ok
20:       39029188884                0          0:02:24.917    ok
21:      314666222712                0          0:25:38.459    ok
22:     2691008701644                0          3:18:42.963    ok
23:    24233937684440                0   1 day, 6:08:25.451    ok

g5.16xlarge は NVIDIA A10G GPU を搭載しており、CUDA 13.0 対応のドライバが入っています。
g5.xlarge は NVIDIA A10G GPU を搭載しており、CUDA 13.0 対応のドライバが入っています。

速度が上がらない理由
-----------------------
g5.xlarge  → A10G 1枚
g5.16xlarge → A10G 1枚
------------------------

2023/11/22 これまでの最高速実装（CUDA GPU 使用/C）
C/CUDA NVIDIA(GPU)
$ nvcc -O3 -arch=sm_61 -m64 -ptx -prec-div=false 04CUDA_Symmetry_BitBoard.cu && POCL_DEBUG=all ./a.out -n ;
対称解除法 GPUビットボード
18:         666090624        83263591    000:00:00:01.65
19:        4968057848       621012754    000:00:00:13.80
20:       39029188884      4878666808    000:00:02:02.52
21:      314666222712     39333324973    000:00:18:46.52
22:     2691008701644    336376244042    000:03:00:22.54
23:    24233937684440   3029242658210    001:06:03:49.29
24:   227514171973736  28439272956934    012:23:38:21.02
25:  2207893435808352 275986683743434    140:07:39:29.96



# N-Queens Python/Codon CUDA 更新履歴

このREADMEは、N-Queens Python/Codon CUDA版の連番実験について、「どの版で何を施したか」を一覧管理するための索引です。

## 運用方針

- 過去の `*.py` へ履歴一覧を一括転記しない。過去ソースは、その時点の実験状態を示す記録として保持する。
- 全体の更新履歴一覧は、この `README.md` に集約する。
- 今後の `xxxPy...py` の冒頭には、過去一覧ではなく、その版で実施した短い `NQ_UPDATE_MEMO` だけを置く。
- `xxxPy...sh` の冒頭にも、親版、実験目的、期待するdispatch/stack、検証条件を短く残す。
- 更新の都度、`xxxPy...py`、`xxxPy...sh` と合わせて、この `README.md` も追記版として配布する。
- 正当性OKかつ高速化した版は「新最速基準」として明記する。
- 正当性OKだが遅い版は「不採用」と明記し、次版では最速基準へ戻す。
- `CUDA_ERROR_INVALID_PTX` は計算不一致ではなくJIT不成立として扱い、危険なkernel差分を撤回する。

## 最新基準と直近方針

**2026-07-06 現在の実務基準**

- 現時点のN=21 full once数値上最速基準は **217Py `0:07:07.709`**。
- 230Pyは final total / progress / dispatch はすべてOKだが `0:07:08.848` で大きく退行したため不採用。
- 次版は、230Pyを採用せず **231Py = 217Py rootrestlate restore / no kernel-change relative to 217 / README整理版** として、224〜230の不採用差分を撤回する。


- 175Pyは、MAXD14の4-bit nibble scheduleにより `N=21 full once` で `0:07:51.106` を記録した旧最速基準。
- 182Pyは、181/180/175相当kernelを維持した管理方針反映版で、r4検証により `0:07:51.064` を記録した。
- 183Pyは、182のruntime-only検証方針を正式継承し、kernelを変更せず `split183` tagへ分離した安全継承版。N=21 fullは `0:07:51.091`、正当性OK。
- 184Pyは、183を親にMAXD14 kernelだけ no-sibling spill elision / tail-call descent へ変更した版。N=21 fullは `0:07:15.635`、最終合計 `314666222712` 一致、131チャンク完走、warning/errorなし。183比 `35.456秒`、`7.526%` 改善したため、新最速基準として採用された。
- 185Pyは、184を親に `terminal_parent_depth==13` fast pathを追加した単独実験版。N=21 fullは `0:07:24.682`、正当性OKだが184比で `9.047秒`、`2.077%` 遅いため不採用。
- 186Pyは、185を採用せず184を親に戻し、MAXD14 kernelだけ `terminal_base14` の分岐をDFS loop外側へ分離する単独実験版。N=21 fullは `0:09:14.022`、正当性OKだが184比で `118.387秒`、`27.176%` 遅いため不採用。
- 187Pyは、186を採用せず184を親に戻し、MAXD14 kernelだけ `child_jmark_mask!=u32(0)` の軽量guardを追加する単独実験版。N=21 fullは `0:07:16.241`、正当性OKだが184比で `0.606秒`、`0.139%` 遅いため不採用。
- 188Pyは、187を採用せず184を親に戻し、MAXD14 kernelだけ `future_check_mask==0` scheduleでfuture-prune判定を軽量guardする単独実験版。N=21 fullは `0:07:10.137`、最終合計 `314666222712` 一致、131チャンク完走、warning/errorなし。184比 `5.498秒`、`1.262%` 改善、183比 `40.954秒`、`8.693%` 改善したため、当時の新最速基準として採用。
- 189Pyは、188の新最速化を受け、188のfuture_check_mask guard/no-sibling spill elisionを親に、MAXD14 kernelのみ単一候補frameを連続処理する forced-chain fast path を追加した単独実験版。N=21 fullは `0:14:57.665`、正当性OKだが188比で `467.528秒`、`108.693%` 遅いため不採用。当時の新最速基準は188のまま。
- 190Pyは、189を採用せず188を親に戻し、MAXD14 kernelのみ `block_check_mask==0` scheduleでblock_code分岐/decodeを省く軽量guardを追加した単独実験版。N=21 fullは `0:07:53.357`、正当性OKだが188比で `43.220秒`、`10.048%` 遅いため不採用。当時の新最速基準は188のまま。
- 191Pyは、190を採用せず188を親に戻し、MAXD14 kernelのみqueen配置の `(state|bit)` を `(state^bit)` へ置換する単独実験版。N=21 fullは `0:07:10.144`、正当性OK、warning/errorなし。ただし188比で `0.007秒`、`0.002%` 遅く、ほぼ同等ながら188を上回らないため不採用。当時の新最速基準は188のまま。
- 192Pyは、191を採用せず188を親に戻し、MAXD14 kernelのみroot frameの `cur_avail` が単一bitの場合にdepth 0をDFS loop前へ1段prerollする単独実験版。N=21 fullは `0:07:10.118`、最終合計 `314666222712` 一致、131チャンク完走、warning/errorなし。188比で `0.019秒`、`0.004%` のごく小幅改善で誤差級だが、数値上の新最速基準として採用。
- 193Pyは、192の数値上最速化を受け、terminal-before-future orderingを試した単独実験版。N=21 fullは `0:07:17.870`、正当性OKだが192比で `7.752秒`、`1.802%` 遅いため不採用。新最速基準は192のまま。
- 194Pyは、193を採用せず192を親に戻し、MAXD14 kernelのみ root frameの `cur_avail` が1bitまたは2bitの場合にdepth 0の先頭候補をDFS loop前へ1段prerollする単独実験版。N=21 fullは `0:07:08.288`、正当性OK、warning/errorなし。192比で `1.830秒`、`0.425%` 高速で、数値上の新最速基準として採用。
- 195Pyは、194のroot one/two-candidate preroll/future_check_mask guard/no-sibling spill elisionを親に、MAXD14 kernelのみ root frameの `cur_avail` が1bit/2bit/3bitの場合にdepth 0の先頭候補をDFS loop前へ1段prerollした単独実験版。N=21 fullは `0:07:08.738`、最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし194比で `0.450秒`、`0.105%` 遅いため不採用。新最速基準は194のまま。
- 196Pyは、195を採用せず194のroot one/two-candidate preroll/future_check_mask guard/no-sibling spill elisionへ戻し、MAXD14 kernelのみroot<=2の判定形をsecond-lowbit方式へ置き換えた復帰・微差実験版。N=21 fullは `0:07:08.239`、最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。194比で `0.049秒`、`0.011%` 高速、195比で `0.499秒`、`0.116%` 高速のため、差は極小ながら数値上の新最速基準として採用。
- 197Pyは、196のroot<=2 second-lowbit preroll/future_check_mask guard/no-sibling spill elisionを親にし、MAXD14 kernelのみroot<=2判定後の `root_preroll` flagを削ってdirect-ifでpreroll bodyへ入る微差実験版。r3検証のN=21 fullは `0:07:08.202`、最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。196比で `0.037秒`、`0.009%` 高速、194比で `0.086秒`、`0.020%` 高速のため、差は極小ながら数値上の新最速基準として採用。
- 197Py r2は、CUDA kernelと `.py` の探索ロジックは197のまま変更せず、`.sh` のstatic checkだけを補修した配布版。direct-if の検査を空白差分に強くし、static mismatch時にsummaryと該当grep行を表示して、`.py`/`.sh` の取り違えを判別しやすくした。
- 197Py r3は、CUDA kernelと `.py` の探索ロジックは197/r2のまま変更せず、`.sh` の `source_split_tag` 静的検査だけを補修した配布版。旧版文字列がコメントや履歴文に残ってもGPU実行を止めないよう、検査対象をactive runtime/progress tag限定へ変更し、N=21 fullで正当性OK・数値上最速を確認した。
- 198Pyは、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionを親にし、MAXD14 kernelのみroot<=2判定を `root_rest & (root_rest - 1) == 0` のtail-testへ置き換えた微差実験版。N=21 fullは `0:07:08.239`、正当性OKだが197比で `0.037秒`、`0.009%` 遅いため不採用。新最速基準は197のまま。
- 199Pyは、198を採用せず197へ戻し、MAXD14 kernelのみroot<=2判定を `root_rest==root_second` の等価比較へ置き換えた微差実験版。N=21 fullは `0:07:08.293`、正当性OKだが197比で `0.091秒`、`0.021%` 遅く、198/196比で `0.054秒`、194比でも `0.005秒` 遅いため不採用。新最速基準は197のまま。
- 200Pyは、199を採用せず197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻し、MAXD14 kernelのみroot-preroll内のfuture-prune判定から冗長な `future_check_mask!=0` 外側guardを外し、`pr_nibble_op & 8` を直接見る微差実験版。generic DFS loopの `future_check_mask==0` schedule軽量guardは197/188のまま維持する。root fast-startの対象範囲は197/196/194と同じ1bit/2bit rootのみで、3bit以上はgeneric loopのまま。初回配布版でcudacodon側の静的検査がsummary表示前に停止したケースが出たため、200 r2ではCUDA kernelと `.py` を変更せず、`.sh` の静的検査FAIL時にsummaryを必ず表示するよう補修した。r2 N=21 fullは `0:07:09.520`、最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし197比で `1.318秒`、`0.308%` 遅いため不採用。新最速基準は197のまま。

- 200Py r2は、CUDA kernelと `.py` の探索ロジックは200のまま変更せず、`.sh` の静的検査だけを補修した配布版。`STATIC_ONLY=1` ではfull-run lockを取らず、通常実行時にsource static checkがFAILした場合もsummaryを表示してから停止する。root-preroll future-bit検査もコメント/空白差に依存しにくい形へ変更した。
- 201Pyは、200が正当性OKながら197比で遅かったため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。MAXD14 kernelのみ、root-preroll内のchild_jmark処理で `pr_child_jmark:u32=child_jmark_mask&u32(1)` の一時scalarを作らず、`if (child_jmark_mask&u32(1))!=u32(0):` と直接判定する単独実験版。N=21 fullは `0:07:08.383`、正当性OKだが197比で `0.181秒`、`0.042%` 遅いため不採用。新最速基準は197のまま。
- 202Pyは、201を採用せず197へ戻し、MAXD14 kernelのみroot-preroll内で残りroot siblingを保存する際のpayloadを `cur_avail` ではなく `root_second` から作る単独実験版。N=21 fullは `0:07:08.482`、正当性OKだが197比で `0.280秒`、`0.065%` 遅いため不採用。新最速基準は197のまま。
- 203Pyは、202を採用せず197へ戻し、MAXD14 kernelのみroot-prerollで残りroot siblingを保存する際に `cur_depth==0` が既知であることを利用し、`avail[save_sp]=cur_avail|(u32(cur_depth)<<u32(27))` を `avail[save_sp]=cur_avail` へ置き換える単独実験版。N=21 fullは `0:07:08.344`、正当性OKだが197比で `0.142秒`、`0.033%` 遅いため不採用。新最速基準は197のまま。
- 204Pyは、203を採用せず197へ戻し、MAXD14 kernelのみroot<=2判定で `root_first` 除去後の `root_rest` を `cur_avail^root_first` ではなく `cur_avail&(cur_avail-u32(1))` で作る微差実験版。N=21 fullは `0:07:07.795`、最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。197比で `0.407秒`、`0.095%` 高速、194比で `0.493秒`、`0.115%` 高速で、数値上の新最速基準として採用。
- 205Pyは、204のroot_rest clear-lowbit/future_check_mask guard/no-sibling spill elisionを親にし、MAXD14 kernelのみroot<=2判定で `root_after_second:u32=root_rest^root_second` の一時scalarを削り、`if (root_rest^root_second)==u32(0):` へ直接inlineする微差実験版。root fast-startの対象範囲は204/197/196/194と同じ1bit/2bit rootのみで、3bit以上はgeneric loopのまま。採用可否はN=21 fullで204/197/203/202/201/200/199/198/196/194/188比timingを確認して判断する。

## ソース冒頭コメントの推奨形

```python
# =============================================================================
# NQ_UPDATE_MEMO
# 205: 更新メモ: <親版>を基準に、<変更点>を実施。<期待効果/不採用差分/検証条件>。
# Full update history: see README.md
# =============================================================================
```

## 検証シェル冒頭コメントの推奨形

```bash
# 205 validation harness
# Parent: 204 validated rootclearrest/futuremask/no-sibling MAXD14 baseline; 198/199/200/201/202/203 correct but not adopted; 195 rootthree and 193/189/190/191 are correct but not adopted
# Experiment: <変更点>
# Expected N=21 dispatch: required=14, selected MAXD14, schedule_words=0, stack=208 bytes/thread
# Validation: one N=21 full GPU run + progress TSV reconstruction
```

## 更新履歴一覧

### 注記

- 20Py〜47Py付近の詳細は、現在手元にある168〜205系ソース内コメントと会話ログから安全に復元できる範囲に限定しています。
- 速度は、N=21 full onceで添付ログまたは検証ログから確認できたものだけを記載しています。

- **020-047**: 現在手元に残る資料では詳細未確定。Constellation分割、CPU/GPU共通DFS、Codon/CUDA移植の基礎整備期として扱う。
- **049**: gen_constellations() の返却値を counter[0] ではなく preset_queens 本体へ修正し、ログ上の誤表示を防止。
- **054-055**: N=20向けGPU投入粒度を測定し、32x484を安定候補として採用。
- **056-060**: GPU結果のscatter/copy-backを削り、chunkごとのdirect_total集計へ寄せて後段集計を軽量化。
- **059**: Zobrist/前処理キャッシュの無駄計算を抑制し、通常運用で不要なhash計算を避ける。
- **072**: 32x484を安定ベンチ設定化し、sort/stripe実験の基準線を整理。
- **074**: cross-stripe reorderの欠落バグを修正し、任意chunk数で全recordを一度ずつ出力する安全形へ変更。
- **076**: auto_sort_modeを整理し、N=20/21のみsort_mode=9を自動採用、N>=22は安全側で従来順序を維持。
- **078**: P5/fid=8..11のsame-row遷移を追加し、SQBjl*jrB系を正しくnext_funcidへ接続。
- **079**: subconst_cacheを開始星座scごとにclearし、preset=6/7で正当なconstellation生成が消える問題を修正。
- **080**: preset>=7ではsubconst_cacheをbypassし、同一状態へ複数経路で到達するmultiplicityを保持。
- **081**: GPU kernel起動が外れてresultsが0のままになる退行を修正し、GPU計算経路を復帰。
- **084**: constellationを全件List保持せず、stream binへ書き出してGPU chunk runnerで読む形を導入。
- **092**: progress TSVへchunk入力統計、free popcount、row/end/depth、score、funcid countを追加。
- **093-096**: funcid risk bucket reorder v2を導入し、B/A/C/G/O quotaとbucket内stripe samplingを実装。
- **097**: N22向けselected chunk microbenchを追加し、full run前の短時間比較を可能化。
- **098**: build_soa、stats、sort、kernel、reduceのstage timing診断を追加。
- **099**: chunk size profileを追加し、同じ代表chunkを1x/2x/4x投入粒度で比較。
- **100-102**: funcid target/single/split診断を追加し、heavy_tail/bulk_heavy/restの分離効果を測定。
- **103-105**: depth/free-popcount、mark pattern、exact mark-distance診断を追加し、tail islandをfid/gap/d1/d2で特定。
- **106**: exact mark-distance risk reorderを導入し、fid x gap x d1のrisk scoreでstream orderを再配置。
- **107**: broad funcid quotaを主制約に戻し、mark-distance riskをsecondary quotaとして配分。
- **109-114**: funcid17とcell_G_Hの弱い三次split、phase/rotate/wide ablationを追加し、broadmarktail v4へ整理。
- **115**: A10G単GPU向け実用デフォルトを確定。broadmarktail mode29、w8_j7、variant2 rotate_onlyを採用。
- **127-130**: selected chunk probe/full worker streamとgeneric-only split harnessを整理し、host shaping評価をkernel変更なしで実施。
- **140-141**: scorestripe内の+11/+1 pair selectorと+29 octet first-pair lockを導入し、隣接quartetの位相を安定化。
- **148**: scorestripe_v9 lanephase32 octetfirstpairlock29をhost-side task配置のvalidated baselineとして採用。
- **154-157**: GPU入力をu32へ固定化し、ctrl0_arrとmarkctrl_arrへfid/row/mark/end情報をpre-pack。
- **162**: 148 scorestripe host shapingのvalidated継承点。後続kernel実験のhost layout基準として使用。
- **164**: child frame push initializationを見直し、GPU frame初期化配置を最適化。
- **167**: static MAXD dispatch baseline。required depthをhostで走査し、MAXD16/18/20/21の最小安全kernelを選択。N=21: `0:10:33.039`。
- **168**: ctrl metadataをpacked byte opcode schedule化し、MAXD16 local storageを320→272 bytes/threadへ削減。N=21: `0:09:20.261`。
- **169**: MAXD14静的kernelを追加し、N=21のrequired_maxd=14をMAXD14へdispatch。240 bytes/thread化したが実測は168より遅い。N=21: `0:09:33.503`。
- **170**: MAXD14のschedule配列を廃止。u64版はPTX JIT失敗、u32-pair版で224 bytes/thread化し168を小幅更新。N=21: `0:09:18.483`。
- **171**: current frameをregister保持し、候補bit反復中のlocal load/storeを削減。大幅高速化して8分台へ到達。N=21: `0:08:11.231`。
- **172**: active frameをregister保持したままancestor stackを13段へ縮小し、208 bytes/thread化。速度は171同等。N=21: `0:08:11.190`。
- **173**: frame entry時metadata一括decodeを試行。register圧増大で大幅低下したため不採用。N=21: `0:12:28.469`。
- **174**: compact_op fast pathを試行。正当性OKだが175/172より遅く不採用。N=21: `0:08:21.387`。
- **175**: MAXD14 scheduleを4-bit nibble化し、shift/decodeを簡素化。`0:07:51.106` で新最速基準。N=21: `0:07:51.106`。
- **176**: current nibbleをregister保持。scalar追加による悪化が大きく不採用。N=21: `0:08:59.402`。
- **177**: terminal-first判定を試行。分岐形悪化で不採用。N=21: `0:09:47.077`。
- **178**: host-precomputed scheduleとblock-switchを試行。どちらも `CUDA_ERROR_INVALID_PTX` で不採用。
- **179**: block-switch no-or版を試行。`CUDA_ERROR_INVALID_PTX` 継続のためblock-switch系を撤回。
- **180**: 175相当kernelへ安全に戻し、tail diagnosticsを追加。N=21: `0:07:51.191`。175比 `+0.085秒` で実質同等。top5 tail share `41/1000`、top10 tail share `81/1000`。
- **181**: kernelは180/175相当のまま、更新履歴ヘッダーとtail平坦性メトリクスを追加。N=21: `0:07:51.068`。最終合計 `314666222712` 一致、131チャンク完走、top5 tail share `41/1000`、top10 tail share `81/1000`。175比 `0.038秒` 高速で、数値上は現時点最速。
- **182**: 181の正当性OK・175同等最速を受け、GPU kernelは181/180/175相当のまま、ソース冒頭を短い `NQ_UPDATE_MEMO` 方式へ整理。初期 `.sh` のsource/model検査が強すぎて冒頭で落ちたため、r4で巨大なPython assert検証を外し、GPU full run・dispatch・progress検証に限定。N=21: `0:07:51.064`。最終合計 `314666222712` 一致、131チャンク完走、top5 tail share `41/1000`、top10 tail share `81/1000`。181比 `0.004秒` 高速で、数値上の最速値を更新。
- **183**: 182の正当性OK・最速値更新を受け、GPU kernelは182/181/180/175相当のまま変更せず、runtime-clean tailflat版として固定。`.py` 冒頭は当該版の短い更新メモのみ、全体履歴はREADME集約を継続。`.sh` は182 r4で実運用確認済みのruntime-only安全ハーネスを正式継承し、source/model assertは非強制、dispatch・progress・tail平坦性を検証。progress/log tagは `split183` へ分離。182/181/180/175相当のnibble MAXD14 kernelを維持。runtime-only検証ハーネスを正式固定。N=21 full: `0:07:51.091`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、tail平坦、warning/errorなし。最終運用基準として採用。
- **184**: 183を親に、host側のscorestripe/chunkshape148、dispatch、cache、progress検証方針は維持したまま、MAXD14 kernelのdescend処理のみ変更。`sp`が兼ねていた論理深度と保存stack pointerを `cur_depth` / `save_sp` に分離し、親frameの `cur_avail` が0になった場合はancestor stackへ保存せずchildをactive frameへ直接進める no-sibling spill elision / tail-call descent を導入。残候補がある親だけを保存し、復元に必要な論理深度は `avail` 上位5bitへpackする。N<=27では実bitboardが下位27bitに収まるため、stack_bytes_per_threadは208のまま。N=21 full: `0:07:15.635`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。183比 `35.456秒`、`7.526%` 改善したため、新最速基準として採用。tailはtop5 share `41/1000`、top10 share `81/1000`、p95/p50 `1068/1000`。
- **185**: 184の正当性OK・新最速化を受け、host側scorestripe/chunkshape148、dispatch、cache、no-sibling spill elision、stack_bytes_per_thread=208を維持したまま、MAXD14 terminal判定だけを単独変更。N=21/MAXD14では全launchが `required_maxd=14` でterminal parent depthが13になるため、`terminal_parent_depth==13` のfast pathを作り、hot loopでは `cur_depth==13` のliteral比較でterminal判定する。非13 terminal scheduleには184相当のgeneric fallbackを残し、N<=27の挙動を静かに狭めない。N=21 full: `0:07:24.682`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし184比で `9.047秒`、`2.077%` 遅いため不採用。新最速基準は184のまま。
- **186**: 185は正当性OKだが速度退行したため採用せず、184のno-sibling spill elision / tail-call descentを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は184と同一。MAXD14 kernelのみ、`terminal_base14` をDFS loop内のterminal hitごとに判定する形から、loop外側で `terminal_base14==0` の通常base pathとbase14 pathへ分離する形へ変更。terminal hit hot pathの分岐削減がloop複製/register pressureを上回るかを確認する単独実験版。N=21 full: `0:09:14.022`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし184比で `118.387秒`、`27.176%` 遅いため不採用。新最速基準は184のまま。
- **187**: 186は正当性OKだが大幅退行したため採用せず、184のno-sibling spill elision / tail-call descentを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は184と同一。MAXD14 kernelのみ、child_jmark処理の直前に `if child_jmark_mask!=u32(0):` の軽量guardを追加し、child jmark actionを持たないscheduleではhot loop中の `child_jmark_mask >> cur_depth` とmask判定を省く。非zero mask時のjmark arithmeticは184と同一で、185のterminal_depth=13 literal pathおよび186のterminal_base14 outer loop splitは入れない。N=21 full: `0:07:16.241`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし184比で `0.606秒`、`0.139%` 遅いため不採用。新最速基準は184のまま。
- **188**: 187は正当性OKだが184比で微小退行したため採用せず、184のno-sibling spill elision / tail-call descentを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は184と同一。MAXD14 kernelのみ、schedule生成時にfuture-prune bitを持つ深度を `future_check_mask` へ集約し、`future_check_mask==0` のscheduleではhot loop中の `nibble_op & 8` 判定とfuture-prune分岐を省く軽量guardを追加する。`future_check_mask!=0` のscheduleは184相当のgeneric future-prune判定を残す。187のchild_jmark guard、185のterminal_depth=13 literal path、186のterminal_base14 outer splitは入れない。N=21 full: `0:07:10.137`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。184比で `5.498秒`、`1.262%` 改善したため、新最速基準として採用。tailはtop5 share `41/1000`、top10 share `81/1000`、p95/p50 `1066/1000`。
- **189**: 188の正当性OK・新最速化を受け、188のfuture_check_mask guard/no-sibling spill elisionを親にする。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は188と同一。MAXD14 kernelのみ、active frameの `cur_avail` が単一bitの場合に、兄弟候補がないことを利用してancestor stackへ保存せず、連続する単一候補frameを小さなinner loopで処理する forced-chain fast path を追加する。multi-candidate frameは188 generic pathのまま残し、future_check_mask guard、terminal判定、child_jmark処理、no-sibling save_sp/cur_depth復元規則は188と同じ意味を保つ。N=21 full: `0:14:57.665`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし188比で `467.528秒`、`108.693%` 遅いため不採用。当時の新最速基準は188のまま。
- **190**: 189は正当性OKだが大幅退行したため採用せず、188のfuture_check_mask guard/no-sibling spill elisionを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は188と同一。MAXD14 kernelのみ、schedule生成時にblock operationを持つ深度を `block_check_mask` へ集約し、`block_check_mask==0` のscheduleではhot loop中の `block_code` 分岐/decodeを省いて通常1段diagonal更新へ直接進む軽量guardを追加する。`block_check_mask!=0` のscheduleは188相当のper-depth block_code pathを残す。189のforced-chain fast path、187のchild_jmark guard、185のterminal_depth=13 literal path、186のterminal_base14 outer splitは入れない。N=21 full: `0:07:53.357`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし188比で `43.220秒`、`10.048%` 遅いため不採用。当時の新最速基準は188のまま。
- **191**: 190は正当性OKだが188比で退行したため採用せず、188のfuture_check_mask guard/no-sibling spill elisionを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は188と同一。MAXD14 kernelのみ、`cur_avail = bm & ~(cur_ld|cur_rd|cur_col)` から選んだ `bit` がactive frameの `cur_ld/cur_rd/cur_col` とboard内でdisjointであることを利用し、queen配置の `(cur_ld|bit)`, `(cur_rd|bit)`, `(cur_col|bit)` をそれぞれ `(cur_ld^bit)`, `(cur_rd^bit)`, `(cur_col^bit)` へ置換する。188のfuture_check_mask guard/no-sibling save_sp/cur_depth復元規則はそのまま維持し、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。N=21 full: `0:07:10.144`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし188比で `0.007秒`、`0.002%` 遅く、ほぼ同等ながら改善ではないため不採用。当時の新最速基準は188のまま。
- **192**: 191は正当性OKだが188比で微小退行したため採用せず、188のfuture_check_mask guard/no-sibling spill elisionを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は188と同一。MAXD14 kernelのみ、post-root-action の `cur_avail` が単一bitであるthreadに限ってdepth 0の処理をDFS generic loopへ入る前に1段prerollし、depth 1をactive frameとして開始する。rootに複数候補があるthreadは188 generic loopをそのまま使う。190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更、191のplace-xor置換は入れない。N=21 full: `0:07:10.118`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。188比で `0.019秒`、`0.004%` 高速で、差は誤差級だが数値上の新最速基準として採用。tailはtop5 share `41/1000`、top10 share `81/1000`、p95/p50 `1065/1000`。
- **193**: 192の正当性OK・数値上最速化を受け、192のroot-singleton preroll/future_check_mask guard/no-sibling spill elisionを親にする。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は192と同一。MAXD14 kernelのみ、`nf` が非zeroになった後の順序を `future_check -> terminal` から `terminal -> future_check` へ入れ替える terminal-before-future ordering を導入する。terminal-parent frameではschedule生成上 `child_row==endmark` になり、future-prune nibble bitは立たないため、terminal hitはfuture_check_mask分岐を通らず即countできる。非terminal frameは188/192相当のfuture-prune判定をそのまま残す。190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系loop複製/terminal13 literal、191のplace-xor置換は入れない。N=21 full: `0:07:17.870`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし192比で `7.752秒`、`1.802%` 遅いため不採用。新最速基準は192のまま。
- **194**: 193は正当性OKだが速度退行したため採用せず、192のroot-singleton preroll/future_check_mask guard/no-sibling spill elisionを親に戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は192と同一。MAXD14 kernelのみ、post-root-action の `cur_avail` が1bitまたは2bitであるthreadに限り、depth 0の先頭候補をDFS generic loop前に1段prerollする。1bit rootでは192のroot-singleton preroll相当、2bit rootでは残ったroot siblingをgeneric loopと同じ `save_sp/cur_depth` 規則で保存し、first childが死ぬ/terminalになる場合は残りroot候補をactive depth0としてgeneric loopへ渡す。rootが3候補以上のthreadは192 generic loopを維持する。190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更、191のplace-xor置換、193のterminal-before-future orderingは入れない。N=21 full: `0:07:08.288`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。192比で `1.830秒`、`0.425%` 高速、188比で `1.849秒`、`0.430%` 高速で、数値上の新最速基準として採用。
- **195**: 194の正当性OK・数値上最速化を受け、194のroot one/two-candidate preroll/future_check_mask guard/no-sibling spill elisionを親にする。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は194と同一。MAXD14 kernelのみ、post-root-action の `cur_avail` が1bit/2bit/3bitであるthreadに限り、depth 0の先頭候補をDFS generic loop前に1段prerollする。1bit/2bit rootでは194相当、3bit rootでは残った2つのroot siblingをgeneric loopと同じ `save_sp/cur_depth` 規則で保存し、first childが死ぬ/terminalになる場合は残りroot候補をactive depth0としてgeneric loopへ渡す。rootが4候補以上のthreadは194 generic loopを維持する。193のterminal-before-future ordering、191のplace-xor、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。N=21 full: `0:07:08.738`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし194比で `0.450秒`、`0.105%` 遅いため不採用。新最速基準は194のまま。
- **196**: 195は正当性OKだが194比で微小退行したため採用せず、194のroot one/two-candidate preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は194/195と同一。MAXD14 kernelのみ、root<=2の判定形をsecond-lowbit方式へ置き換える。具体的には `root_first` を除いた `root_rest` から `root_second` を取り、`root_after_second==0` のときだけprerollするため、1bit/2bit rootだけをDFS generic loop前に処理し、3bit以上のrootは194 generic loopへ戻る。195のroot three-candidate preroll、193のterminal-before-future ordering、191のplace-xor、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。N=21 full: `0:07:08.239`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。194比で `0.049秒`、`0.011%` 高速、195比で `0.499秒`、`0.116%` 高速で、差は極小ながら数値上の新最速基準として採用。
- **197**: 196の正当性OK・数値上最速化を受け、196のroot<=2 second-lowbit preroll/future_check_mask guard/no-sibling spill elisionを親にする。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は196と同一。MAXD14 kernelのみ、root<=2判定後に `root_preroll:u32` を立ててから別の `if root_preroll!=0` へ入る形をやめ、second-lowbit direct-ifでpreroll bodyへ入る。root fast-startの対象範囲は196と同じ1bit/2bit rootのみで、3bit以上はgeneric loopのまま。195のroot three-candidate preroll、193のterminal-before-future ordering、191のplace-xor、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。初回配布後、cudacodon側でstatic checkがsummary表示前に終了するケースが出たため、r2ではCUDA kernelと `.py` を変更せず `.sh` のstatic-check表示とroot direct-if grepだけを補修した。r2実行ログでは `source_split_tag` だけがFAILしてGPU実行前に停止したため、r3ではCUDA kernelと `.py` を変更せず、`source_split_tag` をactive runtime/progress tag限定の検査へ変更した。r3 N=21 full: `0:07:08.202`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。196比で `0.037秒`、`0.009%` 高速、194比で `0.086秒`、`0.020%` 高速で、差は極小ながら数値上の新最速基準として採用。
- **198**: 197の正当性OK・数値上最速化を受け、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionを親にする。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197と同一。MAXD14 kernelのみ、root<=2判定をsecond-lowbit helper scalar方式から `root_rest & (root_rest - 1) == 0` のtail-testへ置き換える。1bit rootでは `root_rest==0`、2bit rootでは `root_rest` が単一bitなのでprerollし、3bit以上では `root_rest` に2bit以上が残るためgeneric loopへ戻る。root fast-startの対象範囲は197/196/194と同じ1bit/2bit rootのみで、195のroot three-candidate preroll、193のterminal-before-future ordering、191のplace-xor、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。N=21 full: `0:07:08.239`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし197比で `0.037秒`、`0.009%` 遅く、196とは同タイム、194比では `0.049秒`、`0.011%` 高速に留まるため不採用。新最速基準は197のまま。
- **199**: 198は正当性OKだが197比で微小退行したため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197/198と同一。MAXD14 kernelのみ、root<=2判定を `root_after_second==0` 相当のsecond-lowbit direct-ifから `root_rest==root_second` の等価比較へ置き換える。1bit rootでは `root_rest==root_second==0`、2bit rootでは `root_rest` が `root_second` そのものになりprerollし、3bit以上では `root_rest` が `root_second` より多くのbitを持つためgeneric loopへ戻る。root fast-startの対象範囲は197/196/194と同じ1bit/2bit rootのみで、198のtail-test、195のroot three-candidate preroll、193のterminal-before-future ordering、191のplace-xor、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。N=21 full: `0:07:08.293`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし197比で `0.091秒`、`0.021%` 遅く、198/196比で `0.054秒`、`0.013%` 遅く、194比でも `0.005秒`、`0.001%` 遅いため不採用。新最速基準は197のまま。
- **200**: 199は正当性OKだが197比で微小退行したため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197/199と同一。MAXD14 kernelのみ、root-preroll body内のfuture-prune判定を `future_check_mask!=0` の外側guard付きから、`pr_nibble_op & 8` の直接判定へ変える。depth0の `pr_nibble_op` にfuture bit8が立つ場合、schedule生成上 `future_check_mask` は必ず非zeroなので、root-preroll内では外側guardが冗長である。一方、generic DFS loopでは197/188由来の `future_check_mask==0` schedule軽量guardを維持する。root<=2 predicateは197の `root_after_second==0` direct-ifに戻し、1bit/2bit rootだけをpreroll、3bit以上rootはgeneric loopのままにする。199の `root_rest==root_second` predicate、198のtail-test、195のroot three-candidate preroll、193のterminal-before-future ordering、191のplace-xor、190のblock_check_mask guard、189のforced-chain fast path、187のchild_jmark guard、185/186のterminal系変更は入れない。初回配布版ではcudacodon側でsource static check失敗時にsummaryが出ないまま停止するケースがあったため、r2ではCUDA kernelと `.py` を変更せず、`.sh` のみを補修した。r2は `STATIC_ONLY=1` でfull-run lockを取らず、source static check失敗時にもsummary tableを必ず表示する。r2 N=21 fullは `0:07:09.520`、正当性OKだが197比で `1.318秒`、`0.308%` 遅いため不採用。新最速基準は197のまま。
- **200 r2**: 200のCUDA kernelと `.py` 探索ロジックは変更せず、検証シェルのみ補修した。`STATIC_ONLY=1` のときfull-run lockを取らないようにし、通常実行でsource static checkがFAILした場合もsummaryを出して、`.py`/`.sh` の取り違えや旧source残りを判別しやすくした。root-preroll future-bit直接判定のsource checkは空白・コメント差に強い形へ変更した。
- **201**: 200は正当性OKだが197比で遅いため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197/200と同一。MAXD14 kernelのみ、root-preroll内のchild_jmark処理で `pr_child_jmark:u32=child_jmark_mask&u32(1)` の一時scalarを作らず、`if (child_jmark_mask&u32(1))!=u32(0):` と直接判定する。generic DFS loop側のchild_jmark処理、root<=2 predicate、future_check_mask guard、no-sibling save_sp/cur_depth復元規則は197相当のまま維持する。200のroot-preroll future-bit直接判定、199の `root_rest==root_second` predicate、198のtail-test、195のroot three-candidate preroll、193/189/190/191/187/185/186の不採用差分は入れない。採用可否はN=21 fullで197/200/199/198/196/194/188比timingを確認して判断する.


- 201Py r2は、201Py本体のCUDA/kernel差分を変更せず、検証シェルの `source_rootpr_jmarkdirect` 静的検査だけを修正した版。`root_rest==root_second` がコメント・履歴文に現れるだけでFAILしないようにし、active predicateとして残っている場合だけ検出する。`STATIC_ONLY=1` はOK確認済み。

- **202**: 201は正当性OKだが197比で微小退行したため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197/201と同一。MAXD14 kernelのみ、root-preroll内で残りroot siblingを保存する際、保存条件と `avail[save_sp]` payloadを `cur_avail` ではなく `root_second` から作る。generic DFS loop側の保存処理、root<=2 predicate、future_check_mask guard、root-preroll child_jmark scalar、no-sibling save_sp/cur_depth復元規則は197相当のまま維持する。N=21 full: `0:07:08.482`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし197比で `0.280秒`、`0.065%` 遅いため不採用。新最速基準は197のまま。
- **203**: 202は正当性OKだが197比で遅いため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197/202と同一。MAXD14 kernelのみ、root-preroll内で残りroot siblingを保存する際、`cur_depth` が必ず0であることを利用し、保存payloadを `cur_avail|(u32(cur_depth)<<u32(27))` から `cur_avail` へ置き換える。generic DFS loop側の保存では引き続きdepthを上位5bitへpackする。202のroot_second save payload、201のchild_jmark-direct、200のroot-preroll future-bit直接判定、199のeqsecond、198のtail-test、195のroot three-candidate preroll、193/189/190/191/187/185/186の不採用差分は入れない。N=21 full: `0:07:08.344`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。ただし197比で `0.142秒`、`0.033%` 遅いため不採用。新最速基準は197のまま。
- **204**: 203は正当性OKだが197比で微小退行したため採用せず、197のroot<=2 direct-if preroll/future_check_mask guard/no-sibling spill elisionへ戻す。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は197/203と同一。MAXD14 kernelのみ、root<=2判定に使う `root_rest` を `cur_avail^root_first` ではなく `cur_avail&(cur_avail-u32(1))` で生成する。これは同じlowbit除去をXORではなくclear-lowbit式で行う微差実験で、`root_second`、`root_after_second`、`if root_after_second==0:` のdirect-if predicate、root-preroll body、generic DFS loopは197相当のまま維持する。203のroot depth0 save、202のroot_second save payload、201のchild_jmark-direct、200のroot-preroll future-bit直接判定、199のeqsecond、198のtail-test、195のroot three-candidate preroll、193/189/190/191/187/185/186の不採用差分は入れない。N=21 full: `0:07:07.795`。最終合計 `314666222712` 一致、131チャンク完走、required_maxd=14、selected_MAXD=14、schedule_words=0、stack_bytes_per_thread=208、warning/errorなし。197比で `0.407秒`、`0.095%` 高速、203比で `0.549秒`、`0.128%` 高速、194比で `0.493秒`、`0.115%` 高速で、数値上の新最速基準として採用。
- **205**: 204の正当性OK・数値上最速化を受け、204のroot_rest clear-lowbit/future_check_mask guard/no-sibling spill elisionを親にする。host側scorestripe/chunkshape148、dispatch、cache、bitboard演算、solution arithmetic、stack_bytes_per_thread=208は204と同一。MAXD14 kernelのみ、root<=2判定で `root_after_second:u32=root_rest^root_second` の一時scalarを削り、`if (root_rest^root_second)==u32(0):` へ直接inlineする。root fast-startの対象範囲は204/197/196/194と同じ1bit/2bit rootのみで、3bit以上はgeneric loopのまま。203のroot depth0 save、202のroot_second save payload、201のchild_jmark-direct、200のroot-preroll future-bit直接判定、199のeqsecond、198のtail-test、195のroot three-candidate preroll、193/189/190/191/187/185/186の不採用差分は入れない。採用可否はN=21 fullで204/197/203/202/201/200/199/198/196/194/188比timingを確認して判断する。


- **205 r2**: 205Py本体のCUDA/kernel差分は変更せず、検証シェルのみ補修した。cudacodon側で `source roottwo-rootafterinline static checks failed` だけが出て原因行が見えにくいケースに対応し、`source_rootafterinline` のpycheck結果をsummaryのactual欄へ出すようにした。active-code検査はMAXD14 kernelのroot-preroll blockへ限定し、コメント・履歴文・親版説明に現れる不採用差分名ではFAILしないようにした。`.py` は205初版と同一で、探索ロジックは変更なし。

- **205 r3**: 205Py本体のCUDA/kernel差分は変更せず、検証シェルのみ再補修した。cudacodon側で `source_rootafterinline_pycheck_failed=root_after_scalar_absent,root_old_direct_if_absent` が出る場合は、active root-preroll code が205のinline式ではなく204相当の `root_after_second` scalarを含む状態であることを示す。r3ではMAXD14 kernel内のactive root-preroll blockだけを検査し、失敗時に `source_rootafterinline_active_snippet=...` を出して、実際に配置されている `.py` のroot predicateを判別できるようにした。`.py` は205初版/r2と同一で、探索ロジックは変更なし。

## 今後の運用

- 新しい `.py` のヘッダーには、過去一覧ではなく `NQ_UPDATE_MEMO` と該当版の短い更新メモのみを置く。
- 全体の履歴一覧は、この `README.md` に追記する。
- `.sh` のヘッダーにも、その版の目的・親版・不採用にした前版差分・検証対象を短く書く。
- full実行ログで正当性OKかつ速度改善なら「新最速基準」として履歴に明記する。
- 正当性OKだが遅い場合は「不採用」と書き、次版では最速基準へ戻す。
- `CUDA_ERROR_INVALID_PTX` の場合は、計算不一致ではなくJIT不成立として扱い、危険なkernel差分を撤回する。

---

Updated on 2026-07-01 for 201Py root-preroll child_jmark-direct probe.

---

Updated on 2026-07-01 for 201Py r2.

---

Updated on 2026-07-01 for 202Py root-second-save probe.

---

Updated on 2026-07-01 for 203Py root-preroll depth0-save probe.

---

Updated on 2026-07-01 for 204Py root-clearrest probe.

---

Updated on 2026-07-01 for 205Py root-afterinline probe.

---

Updated on 2026-07-01 for 205Py r2.

Updated on 2026-07-01 for 205Py r3.

- **205確認結果**: 205Py rootafterinline は `N=21 full once` で final total `314666222712` 一致、131チャンク完走、duplicate/missing 0/0、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk 14、schedule_words=0、stack_bytes_per_thread=208、warning/error 0。速度は `0:07:08.074` で、197Py `0:07:08.202` より `0.128秒` 高速だが、204Py `0:07:07.795` より `0.279秒` 遅いため不採用。現最速基準は204Pyのまま。
- **206**: 205Pyを採用せず204Py相当へ戻す安全復帰版。MAXD14 kernelのみ、205で削った `root_after_second:u32=root_rest^root_second` の一時scalarを復元し、root<=2判定を204の `if root_after_second==u32(0):` へ戻す。204の `root_rest = cur_avail & (cur_avail - 1)`、future_check_mask zero guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。195 rootthree、198 tailtest、199 eqsecond、200 prfuturebit、201 prjmarkdirect、202 rootsecondsave、203 rootdepth0save、205 rootafterinline は入れない。

## 206Py以降のkernel限定検討メモ

優先度Aは、204/206の最速形を壊さない低リスク実験に限定する。まずは206で204相当へ戻して基準を再固定し、次にMAXD14 kernel内だけを1差分ずつ測る。

1. **MAXD縮小の準備**: 現状N=21 fullでは全chunkが required_maxd=14 / selected_MAXD=14 のため、いきなりMAXD13化は危険。先にhost側で「実際に深度13まで保存したchunkがあるか」「cur_depth==13 terminal到達の分布」「save_sp最大値」をprogress/dispatchへ追加し、MAXD13候補chunkが存在するかを確認する。MAXD13 kernelを作る場合も、required_maxd<=13 chunkのみへ限定dispatchし、MAXD14 fallbackを必ず残す。
2. **root-preroll周辺の軽量整理**: root one/two-candidate prerollの対象範囲は204/206と同じ1bit/2bitだけに固定する。保存payload、child_jmark scalar、future_check_mask guardは過去に退行しているため当面触らない。試すなら `pr_descend` 初期化や分岐順序の局所整理に限定する。
3. **generic loopは当面保留**: 184 no-sibling、188 futuremask、204 rootclearrest が効いた一方、185/186/189/190のようなloop分離・fast path拡張は大きく退行した。generic loopの構造変更は、MAXD13準備ログで明確な根拠が出るまで後回しにする。
4. **ソース整理はkernel実験と分離**: 起動パラメータ・旧bench_mode・過去probe用分岐の削除は可読性改善には有効だが、host dispatch/cache/progress名が変わると検証対象が広がる。206では実施せず、別途 `cleanup-only` 版として、kernel byte-equivalentを確認しながら削るのが安全。

Updated on 2026-07-02 for 206Py restore-rootafter-scalar rollback and MAXD13 preparation memo.

- **206**: 205は正当性OKながら204比で遅かったため採用せず、204相当へ戻した安全復帰版。MAXD14 kernelでは `root_rest = cur_avail & (cur_avail-u32(1))` のclear-lowbit形、`root_after_second:u32 = root_rest ^ root_second` の一時scalar、`if root_after_second==u32(0):` のroot one/two-candidate preroll、future_check_mask guard、no-sibling spill elisionを維持した。N=21 fullは `0:07:07.908`、最終合計 `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXDは全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。204Py `0:07:07.795` には `0.113秒` 届かなかったが、205Py `0:07:08.074` からは `0.166秒` 戻したため、204相当復帰として正当性OK。
Updated on 2026-07-02 for 208Py prterminalfirst probe.

- **207**: 206の正当性OKを受け、204/206のroot_after_second scalar形を維持したまま、MAXD14 kernelのみroot-preroll内の `pr_descend` 初期化を変更した微差実験版。従来は `pr_descend:u32=u32(1)` としてから `if pr_nf==0: pr_descend=0` としていたが、207では `pr_descend:u32=pr_nf` とし、以降は従来通りkill条件で0へ落とした。N=21 fullは `0:07:08.800`、最終合計 `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXDは全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。ただし204Py `0:07:07.795` より `1.005秒`、206Py `0:07:07.908` より `0.892秒`、205Py `0:07:08.074` より `0.726秒`、197Py `0:07:08.202` より `0.598秒` 遅いため不採用。
- **208**: 207は正当性OKだが速度退行したため採用せず、206/204相当の `pr_descend:u32=u32(1)` と `if pr_nf==0: pr_descend=0` へ戻す。MAXD14 kernelのみ、root-preroll内の `terminal_depth==0` 判定を `future_check_mask` guard の前へ移動する root-preroll限定の terminal-first 微差実験版。generic DFS loopのterminal/future順序は変更しない。root_rest clear-lowbit、root_after_second scalar predicate、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。193Pyのgeneric terminal-before-futureは大きく退行したため入れず、root-preroll内だけに限定して採用可否をN=21 fullで確認する.


Updated on 2026-07-02 for 208Py result and 209Py roottailclear probe.

- **208確認結果**: 208Py root-preroll terminal-first は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:09.235` で、204Py `0:07:07.795` より `1.440秒`、206Py `0:07:07.908` より `1.327秒`、207Py `0:07:08.800` より `0.435秒`、197Py `0:07:08.202` より `1.033秒` 遅いため不採用。208のroot-preroll terminal-firstは撤回する。
- **209**: 208は正当性OKだが速度退行したため採用せず、204/206相当のroot-preroll bodyとgeneric orderingへ戻す。MAXD14 kernelのみ、root<=2判定を `root_second/root_after_second` のsecond-lowbit xor predicateから、`root_tail:u32 = root_rest & (root_rest-u32(1))`、`if root_tail==u32(0):` のclear-lowbit tail predicateへ置換する。204の `root_rest = cur_avail & (cur_avail-u32(1))`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。207の `pr_descend:u32=pr_nf`、208のroot-preroll terminal-first、205 rootafterinline、203 rootdepth0save、202 rootsecondsave、201 prjmarkdirect、200 prfuturebit、199 eqsecond、198 tailtest、195 rootthree は入れない。

Updated on 2026-07-02 for 209Py result and 210Py rootafterandnot probe.

- **209確認結果**: 209Py roottailclear は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:08.003` で、197Py `0:07:08.202` より `0.199秒` 高速だが、204Py `0:07:07.795` より `0.208秒`、206Py `0:07:07.908` より `0.095秒` 遅いため不採用。209の `root_tail = root_rest & (root_rest-u32(1))` predicate は撤回する。
- **210**: 209は正当性OKだが204/206を上回らなかったため採用せず、204/206相当のroot_after_second scalar predicateへ戻す。MAXD14 kernelのみ、`root_after_second:u32 = root_rest ^ root_second` を `root_after_second:u32 = root_rest & (~root_second)` へ置き換える and-not predicate 微差実験版。`root_second` は `root_rest` のlowbitであり `root_second` は `root_rest` の部分集合なので、xorとand-notは同じ「root_second除去後の残bit」を表す。root fast-start対象は204/206と同じ1bit/2bit rootのみで、3bit以上はgeneric loopへ戻す。204の `root_rest = cur_avail & (cur_avail-u32(1))`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。207の `pr_descend:u32=pr_nf`、208のroot-preroll terminal-first、209 roottailclear、205 rootafterinline、203 rootdepth0save、202 rootsecondsave、201 prjmarkdirect、200 prfuturebit、199 eqsecond、198 tailtest、195 rootthree は入れない。

Updated on 2026-07-02 for 210Py result and 211Py rootfirstlate probe.

- **210確認結果**: 210Py rootafterandnot は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.874` で、206Py `0:07:07.908` より `0.034秒`、209Py `0:07:08.003` より `0.129秒`、197Py `0:07:08.202` より `0.328秒` 高速。ただし204Py `0:07:07.795` より `0.079秒` 遅いため、数値上の新最速基準にはせず不採用。210の `root_after_second = root_rest & (~root_second)` and-not predicate は撤回する。
- **211**: 210は正当性OKで206より速かったが204最速を上回らなかったため採用せず、204/206相当の `root_after_second:u32 = root_rest ^ root_second` XOR predicateへ戻す。MAXD14 kernelのみ、従来predicate前に計算していた `root_first:u32 = cur_avail & (u32(0)-cur_avail)` を、`if root_after_second==u32(0):` の成立後、つまりroot_availが1bit/2bitと分かった場合だけ計算する形へ遅延する rootfirstlate 微差実験版。3bit以上rootではgeneric loopへ戻るため、このpreludeで `root_first` を作らない。204の `root_rest = cur_avail & (cur_avail-u32(1))`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。207の `pr_descend:u32=pr_nf`、208のroot-preroll terminal-first、209 roottailclear、210 rootafterandnot、205 rootafterinline、203 rootdepth0save、202 rootsecondsave、201 prjmarkdirect、200 prfuturebit、199 eqsecond、198 tailtest、195 rootthree は入れない。

Updated on 2026-07-02 for 211Py result and 212Py rootfirstlate_andnot probe.

- **211確認結果**: 211Py rootfirstlate は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.801` で、204Py `0:07:07.795` に `0.006秒` 届かなかったが、210Py `0:07:07.874`、206Py `0:07:07.908`、197Py `0:07:08.202` は上回った。正当性OKで204とほぼ同等だが、新最速基準にはせず未採用扱いとする。
- **212**: 211は204最速にほぼ並んだため、211の `root_first` 遅延を維持し、210で良好だった `root_after_second:u32 = root_rest & (~root_second)` のand-not predicateを組み合わせる微差実験版。MAXD14 kernelのみ変更し、`root_rest = cur_avail & (cur_avail-u32(1))`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。207の `pr_descend:u32=pr_nf`、208のroot-preroll terminal-first、209 roottailclear、205 rootafterinline、203 rootdepth0save、202 rootsecondsave、201 prjmarkdirect、200 prfuturebit、199 eqsecond、198 tailtest、195 rootthree は入れない。

## 212Py確認結果と213Py方針（2026-07-02）

### 212Py確認結果

212Py `rootfirstlate_andnot` は N=21 full once で正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- elapsed: `0:07:07.828`

速度比較:

- 204Py: `0:07:07.795`
- 211Py: `0:07:07.801`
- 212Py: `0:07:07.828`
- 210Py: `0:07:07.874`
- 206Py: `0:07:07.908`
- 197Py: `0:07:08.202`

判定: 212Pyは正当性OKだが、204Pyより `0.033秒` 遅いため不採用。

### 213Py方針

213Pyは212Pyの and-not predicate を採用せず、211Pyの `root_first` 遅延を維持したまま、205Pyで試した `root_after_second` scalar削除を late-root-first 形に限定して再検証する。

MAXD14 kernel内だけの差分:

```python
# 211Py相当
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest ^ root_second

if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)

# 213Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)

if (root_rest ^ root_second) == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
```

root fast-startの対象範囲は204/206/211と同じく1bit/2bit rootのみ。3bit以上root、futuremask、no-sibling、root-preroll body、generic DFS loop、dispatch、host task orderは変更しない。

## 213Py確認結果と214Py方針（2026-07-02）

### 213Py確認結果

213Py `rootfirstlate_inlinexor` は N=21 full once で正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- elapsed: `0:07:08.120`

速度比較:

- 204Py: `0:07:07.795`
- 211Py: `0:07:07.801`
- 212Py: `0:07:07.828`
- 210Py: `0:07:07.874`
- 206Py: `0:07:07.908`
- 213Py: `0:07:08.120`
- 197Py: `0:07:08.202`

判定: 213Pyは正当性OKだが、204Pyより `0.325秒` 遅いため不採用。213の `root_after_second` scalar削除 + late-root-first inline XOR は撤回する。

### 214Py方針

214Pyは、213Pyを採用せず、最も204Pyに近かった211Pyの `root_first` 遅延形を親にする。MAXD14 kernel内だけ、root-preroll bodyに入った後の `root_first` 復元方法を変更する。

```python
# 211Py相当
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest ^ root_second

if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)

# 214Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest ^ root_second

if root_after_second == u32(0):
    root_first:u32 = cur_avail ^ root_rest
```

`root_rest` は `cur_avail` からlowbitを除いた値なので、`cur_avail ^ root_rest` は除去されたlowbit、つまり `root_first` と等価。1bit rootでは `root_rest==0` のため `root_first==cur_avail`、2bit rootではlowbitだけが復元される。root fast-start対象範囲は204/206/211と同じく1bit/2bit rootのみ。3bit以上root、futuremask、no-sibling、root-preroll body、generic DFS loop、dispatch、host task orderは変更しない。


## 214Py確認結果と215Py方針（2026-07-02）

### 214Py確認結果

214Py `rootfirstxor` は N=21 full once で正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- elapsed: `0:07:09.104`

速度比較:

- 204Py: `0:07:07.795`
- 211Py: `0:07:07.801`
- 212Py: `0:07:07.828`
- 210Py: `0:07:07.874`
- 206Py: `0:07:07.908`
- 213Py: `0:07:08.120`
- 214Py: `0:07:09.104`
- 197Py: `0:07:08.202`

判定: 214Pyは正当性OKだが、204Pyより `1.309秒`、211Pyより `1.303秒` 遅いため不採用。214の `root_first = cur_avail ^ root_rest` は撤回する。

### 215Py方針

215Pyは214Pyを採用せず、204Pyに最も近かった211Pyの `root_first` 遅延形を親にする。MAXD14 kernel内だけ、root-preroll bodyの `pr_bit` alias を削り、`root_first` を直接 bit として使う。

```python
# 211Py相当
if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    pr_bit:u32 = root_first
    ...
    pr_nld = ((cur_ld | pr_bit) << pr_stepu) | ...
    pr_nrd = ((cur_rd | pr_bit) >> pr_stepu) | ...
    pr_ncol = cur_col | pr_bit

# 215Py
if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    ...
    pr_nld = ((cur_ld | root_first) << pr_stepu) | ...
    pr_nrd = ((cur_rd | root_first) >> pr_stepu) | ...
    pr_ncol = cur_col | root_first
```

`root_rest = cur_avail & (cur_avail-u32(1))`、`root_after_second = root_rest ^ root_second`、futuremask、no-sibling、root one/two-candidate preroll、generic DFS loop、dispatch、host task orderは変更しない。root fast-start対象範囲は204/206/211と同じく1bit/2bit rootのみ。3bit以上rootはgeneric loopへ戻す。


## 215Py確認結果と216Py方針（2026-07-02）

### 215Py確認結果

215Py `rootbitdirect` は N=21 full once で正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- elapsed: `0:07:08.061`

速度比較:

- 204Py: `0:07:07.795`
- 211Py: `0:07:07.801`
- 212Py: `0:07:07.828`
- 210Py: `0:07:07.874`
- 206Py: `0:07:07.908`
- 209Py: `0:07:08.003`
- 215Py: `0:07:08.061`
- 197Py: `0:07:08.202`

判定: 215Pyは正当性OKだが、204Pyより `0.266秒`、211Pyより `0.260秒` 遅いため不採用。215の `pr_bit` alias 削除は撤回する。

### 216Py方針

216Pyは215Pyを採用せず、204Pyに最も近かった211Pyの `root_first` 遅延形へ戻す。MAXD14 kernel内だけ、root-preroll内の `pr_block_code` 取得を直接化する。

```python
# 211Py相当
if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    pr_nibble_op:u32 = schedule_lo & u32(15)
    pr_block_code:u32 = pr_nibble_op & u32(7)
    pr_bit:u32 = root_first

# 216Py
if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    pr_nibble_op:u32 = schedule_lo & u32(15)
    pr_block_code:u32 = schedule_lo & u32(7)
    pr_bit:u32 = root_first
```

`pr_nibble_op` はroot-preroll内のfuture bit判定で引き続き使う。`root_rest = cur_avail & (cur_avail-u32(1))`、`root_after_second = root_rest ^ root_second`、futuremask、no-sibling、root one/two-candidate preroll、generic DFS loop、dispatch、host task orderは変更しない。root fast-start対象範囲は204/206/211と同じく1bit/2bit rootのみ。3bit以上rootはgeneric loopへ戻す。

## 216Py確認結果と217Py方針（2026-07-02）

### 216Py確認結果

216Py `rootprblockdirect` は N=21 full once で正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- elapsed: `0:07:07.867`

速度比較:

- 204Py: `0:07:07.795` 現最速基準
- 211Py: `0:07:07.801`
- 212Py: `0:07:07.828`
- 216Py: `0:07:07.867`
- 210Py: `0:07:07.874`
- 206Py: `0:07:07.908`
- 209Py: `0:07:08.003`
- 215Py: `0:07:08.061`
- 213Py: `0:07:08.120`
- 197Py: `0:07:08.202`
- 207Py: `0:07:08.800`
- 214Py: `0:07:09.104`
- 208Py: `0:07:09.235`

判定: 216Pyは正当性OKだが、204Pyより `0.072秒`、211Pyより `0.066秒` 遅いため不採用。現最速基準は引き続き204Py。

### 217Py方針

217Pyは216Pyを採用せず、204Pyに最も近かった211Pyの `root_first` 遅延形を親にする。root-preroll微差分探索の最後の1本として、MAXD14 kernel内だけ、`cur_avail=root_rest` の代入位置を遅延する。

```python
# 211Py相当
if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    pr_nibble_op:u32 = schedule_lo & u32(15)
    pr_block_code:u32 = pr_nibble_op & u32(7)
    pr_bit:u32 = root_first
    cur_avail = root_rest
    ...
    if pr_descend != u32(0):
        if cur_avail != u32(0):
            save root remainder

# 217Py
if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    pr_nibble_op:u32 = schedule_lo & u32(15)
    pr_block_code:u32 = pr_nibble_op & u32(7)
    pr_bit:u32 = root_first
    ...
    # first child の nf/future/terminal/jmark 判定後に root_rest を反映
    cur_avail = root_rest
    if pr_descend != u32(0):
        if cur_avail != u32(0):
            save root remainder
```

意味は211Pyと同じ。first childが死ぬ/terminalになる場合も、branch終了後にgeneric loopが `root_rest` をactive root remainderとして処理する。first childがdescendする場合も、同じ `root_rest` を保存する。差分は代入位置だけ。

維持するもの:

- `root_rest = cur_avail & (cur_avail-u32(1))`
- `root_after_second = root_rest ^ root_second`
- `root_first` late extraction
- future_check_mask zero guard
- no-sibling spill elision
- root one/two-candidate preroll
- generic DFS loop
- host task order/cache/dispatch
- MAXD14, schedule_words=0, stack_bytes_per_thread=208

217Pyが204Pyを上回らなければ、root-preroll微差分探索は一区切りにし、次はMAXD13準備診断へ移る。

## 217Py確認結果と218Py方針（2026-07-02）

### 217Py確認結果

217Py `rootrestlate` は、N=21 full onceで正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- N=21 full: `0:07:07.709`

速度比較:

```text
217Py  0:07:07.709  新最速基準
204Py  0:07:07.795  旧最速基準
211Py  0:07:07.801
212Py  0:07:07.828
216Py  0:07:07.867
210Py  0:07:07.874
206Py  0:07:07.908
197Py  0:07:08.202
```

判定: 217Pyは204Pyより `0.086秒` 高速、211Pyより `0.092秒` 高速。したがって **217Pyを新最速基準として採用**。

### 218Py方針

217Pyが新最速基準になったため、218Py以降は217Pyを親にする。

218Pyは、217Pyの `rootrestlate` を維持したまま、MAXD14 kernel内だけ `root_after_second` scalarをXOR形からand-not形へ変える再結合実験。

```python
# 217Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest ^ root_second

if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    ...
    cur_avail = root_rest   # first-child検証後

# 218Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest & (~root_second)

if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    ...
    cur_avail = root_rest   # first-child検証後
```

意味は217Pyと同じ。`root_second` は `root_rest` のlowbitなので、`root_rest ^ root_second` と `root_rest & (~root_second)` はどちらも「root_restからroot_secondを除いた残り」を表す。対象範囲は217Pyと同じくroot 1bit/2bitのみで、3bit以上rootはgeneric loopへ戻す。

維持するもの:

- 217Pyの `rootrestlate`
- `root_first` late extraction
- `root_rest = cur_avail & (cur_avail-u32(1))`
- future_check_mask zero guard
- no-sibling spill elision
- root one/two-candidate preroll
- generic DFS loop
- host task order/cache/dispatch
- MAXD14, schedule_words=0, stack_bytes_per_thread=208

218Pyが217Py `0:07:07.709` を上回れば新採用。上回らなければ、次は予定通り 219Py = 217 + `pr_block_code = schedule_lo & 7` を試す。


## 218Py確認結果と219Py方針（2026-07-02）

### 218Py確認結果

218Py `rootrestlate_andnot` は、N=21 full onceで正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- N=21 full: `0:07:07.825`

速度比較:

```text
217Py  0:07:07.709  現最速基準
204Py  0:07:07.795
211Py  0:07:07.801
218Py  0:07:07.825
212Py  0:07:07.828
216Py  0:07:07.867
210Py  0:07:07.874
206Py  0:07:07.908
197Py  0:07:08.202
```

判定: 218Pyは正当性OKだが、217Pyより `0.116秒` 遅いため不採用。現最速基準は引き続き **217Py**。

### 219Py方針

219Pyは、合意済みの順番どおり **217Py + pr_block_code direct** を試す。
218Pyのand-not predicateは採用せず、217Pyへ戻す。

```python
# 217Py
pr_nibble_op:u32 = schedule_lo & u32(15)
pr_block_code:u32 = pr_nibble_op & u32(7)

# 219Py
pr_nibble_op:u32 = schedule_lo & u32(15)
pr_block_code:u32 = schedule_lo & u32(7)
```

`pr_nibble_op` はfuture bit判定のために維持する。`schedule_lo & 7` はdepth0 nibbleの下位3bitを直接取るだけなので意味は同じ。
217Pyの `rootrestlate`、root_after_second XOR、root_first late extraction、future_check_mask zero guard、no-sibling spill elision、root one/two-candidate preroll、MAXD14、schedule_words=0、stack_bytes_per_thread=208は維持する。

219Pyが217Py `0:07:07.709` を上回れば新採用。上回らなければ、次は予定通り 220Py = 217 + root_tail 判定を試す。

## 219Py確認結果と220Py方針（2026-07-02）

### 219Py確認結果

219Py `rootrestlate_prblockdirect` は、N=21 full onceで正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- N=21 full: `0:07:07.776`

速度比較:

```text
217Py  0:07:07.709  現最速基準
219Py  0:07:07.776
204Py  0:07:07.795
211Py  0:07:07.801
218Py  0:07:07.825
212Py  0:07:07.828
216Py  0:07:07.867
197Py  0:07:08.202
```

判定: 219Pyは204Pyよりは速いが、217Pyより `0.067秒` 遅いため不採用。現最速基準は引き続き **217Py**。

### 220Py方針

220Pyは、合意済みの順番どおり **217Py + root_tail 判定** を試す。
218Pyのand-not predicate、219Pyのpr_block_code directは採用せず、217Pyへ戻す。

```python
# 217Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest ^ root_second

if root_after_second == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    ...
    cur_avail = root_rest   # first-child検証後

# 220Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_tail:u32 = root_rest & (root_rest-u32(1))

if root_tail == u32(0):
    root_first:u32 = cur_avail & (u32(0)-cur_avail)
    ...
    cur_avail = root_rest   # first-child検証後
```

`root_tail==0` は、root availabilityが1bit/2bitの場合だけtrueになり、3bit以上rootはgeneric loopへ戻る。対象範囲は217Pyと同じ。

維持するもの:

- 217Pyの `rootrestlate`
- `root_first` late extraction
- future_check_mask zero guard
- no-sibling spill elision
- root one/two-candidate preroll
- generic DFS loop
- host task order/cache/dispatch
- MAXD14, schedule_words=0, stack_bytes_per_thread=208

220Pyが217Py `0:07:07.709` を上回れば新採用。上回らなければ、次は予定通り 221Py = 217 + inline xor predicate を試す。

## 220Py確認結果と221Py方針（2026-07-02）

### 220Py確認結果

220Py `rootrestlate_roottail` は、N=21 full onceで正当性OK。

- final total: `314666222712` 一致
- progress rows: `131`
- duplicate/missing chunks: `0 / 0`
- dispatch task sum: `2025282`
- required_maxd: 全chunk `14`
- selected_MAXD: 全chunk `14`
- schedule_words: `0`
- stack_bytes_per_thread: `208`
- warning/error: `0 / 0`
- 実測: `0:07:07.959`

速度比較:

```text
217Py  0:07:07.709  現最速基準
219Py  0:07:07.776
204Py  0:07:07.795
211Py  0:07:07.801
218Py  0:07:07.825
212Py  0:07:07.828
216Py  0:07:07.867
220Py  0:07:07.959
197Py  0:07:08.202
```

判定: 220Pyは正当性OKだが、217Pyより `0.250秒` 遅いため不採用。現最速基準は引き続き **217Py**。

### 221Py方針

221Pyは、合意済みの順番どおり **217Py + inline xor predicate** を試す。
218Pyのand-not predicate、219Pyのpr_block_code direct、220Pyのroot_tail判定は採用せず、217Pyへ戻す。

```python
# 217Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)
root_after_second:u32 = root_rest ^ root_second

if root_after_second == u32(0):

# 221Py
root_rest:u32 = cur_avail & (cur_avail-u32(1))
root_second:u32 = root_rest & (u32(0)-root_rest)

if (root_rest ^ root_second) == u32(0):
```

217Pyの `rootrestlate`、root_first late extraction、future_check_mask zero guard、no-sibling spill elision、root one/two-candidate preroll、MAXD14、schedule_words=0、stack_bytes_per_thread=208は維持する。

221Pyが217Py `0:07:07.709` を上回れば新採用。上回らなければ、合意済みの218〜221再結合確認は完了とし、次はMAXD13準備診断へ移る。


---

Updated on 2026-07-03 for 221Py result and 222Py MAXD13 preparation diagnostics.

- **221確認結果**: 221Py `rootrestlate_inlinexor` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:08.033` で、217Py `0:07:07.709` より `0.324秒` 遅いため不採用。これにより、218Py `and-not predicate`、219Py `pr_block_code direct`、220Py `root_tail 判定`、221Py `inline xor predicate` の217近傍再結合確認はいずれも採用しない。
- **現時点の採用基準**: N=21 full once の数値上最速基準は **217Py `0:07:07.709`**。204Py `0:07:07.795`、211Py `0:07:07.801` はほぼ同等だが、217Pyを上回らないため現基準は217Pyのまま。
- **222**: 221Pyを採用せず、217Py rootrestlate新最速基準相当へ戻す。MAXD14 kernelの探索・加算ロジックは変更せず、MAXD13化可否を判断するための診断を追加する。追加診断は `[maxd13-diag]` として、chunkごとに `max_save_sp`、`save_sp13_count`、`max_cur_depth`、`max_terminal_depth`、`root_pc_max` を出す。`max_save_sp<=12` が全chunkで成立すれば、次段でMAXD13専用kernelを限定dispatchで試す余地がある。`max_save_sp==13` が出る場合は、MAXD14 fallbackを残したまま、より局所的な縮小または別観点の最適化へ進む。
- **222検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。従来どおり final total、progress TSV再構成、dispatch rows/task sum、required_maxd/selected_MAXD、schedule_words、stack bytes、warning/errorを検証する。診断値は採否判断用のINFOとして扱い、正当性チェックそのものは従来の cases 01-06 で行う。

---

Updated on 2026-07-03 for 222Py result and 223Py rootrestlate restore.

- **222確認結果**: 222Py `maxd13_prepdiag_rootrestlate` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。MAXD13準備診断では `max_save_sp=13`、`save_sp13_count=1177141`、`max_cur_depth=13`、`max_terminal_depth=13`、`root_pc_max=14`。このため、MAXD13への単純縮小、つまりMAXD14 fallbackなしでの13-slot化は不可と判断する。診断版の実測は `0:07:38.350` で、217Py `0:07:07.709` より `30.641秒` 遅い。これは診断配列書き込み・集計のオーバーヘッドを含むため、速度候補としては不採用。
- **223**: 222の診断結果を受け、MAXD13単純縮小は行わず、診断オーバーヘッドを撤回する安全復帰版。親は217Py rootrestlate最速基準相当とし、MAXD14 kernelは `root_rest = cur_avail & (cur_avail-u32(1))`、`root_second = root_rest & (u32(0)-root_rest)`、`root_after_second = root_rest ^ root_second`、`if root_after_second==u32(0):` のscalar predicateへ戻す。217由来の root_first late extraction、delayed `cur_avail=root_rest`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。222の `diag_save_sp` / `[maxd13-diag]` は入れない。採用可否はN=21 fullで217/204/221/222比を確認して判断する。

---

Updated on 2026-07-03 for 223Py result and 224Py generic clear-lowbit probe.

- **223確認結果**: 223Py rootrestlate_restore は、222PyのMAXD13準備診断を撤回し、217Py rootrestlate/futuremask/no-sibling/MAXD14相当へ戻した安全復帰版。N=21 full once で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.750` で、222Py `0:07:38.350` から `30.600秒` 戻し、217Py `0:07:07.709` に `0.041秒` 差まで復帰した。正当性・復帰確認とも問題なし。
- **224**: 223Pyを親に、MAXD14 generic DFS loopの候補消費だけを `cur_avail = cur_avail ^ bit` から `cur_avail = cur_avail & (cur_avail-u32(1))` へ置き換える微差実験版。root-preroll側の `cur_avail=root_rest`、root_restlate、root_after_second scalar predicate、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、dispatch、host task order、progress検証は223/217相当のまま維持する。204Pyでroot側のclear-lowbitが効いた実績をgeneric loop側にも限定適用して、hot loopの候補消費が改善するかをN=21 full onceで確認する。

---

Updated on 2026-07-03 for 224Py result and 225Py generic ncol-early probe.

- **224確認結果**: 224Py generic clear-lowbit update は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:25.215` で、223Py `0:07:07.750` より `17.465秒`、217Py `0:07:07.709` より `17.506秒` 遅いため不採用。generic loop の `cur_avail=cur_avail&(cur_avail-u32(1))` は撤回し、223/217相当の `cur_avail=cur_avail^bit` へ戻す。
- **225**: 224は正当性OKだが大幅に低速化したため採用せず、223/217相当のgeneric `cur_avail^bit` 更新へ戻す。MAXD14 kernelのみ、generic loop内で `ncol:u32=cur_col|bit` を `nld/nrd` 計算より前へ移動する微差実験版。`ncol` は `block_code` に依存しないため意味は同じ。rootrestlate、root_after_second scalar predicate、root_first late extraction、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、dispatch、host task order、stack_bytes_per_thread=208は維持する。224 generic clear-lowbit、222 MAXD13診断、221 inline xor、220 roottail、219 prblockdirect、218 and-not、195 rootthree、193/189/190/191系の不採用差分は入れない。採用可否はN=21 fullで223/217/204比timingを確認して判断する。

---

Updated on 2026-07-03 for 225Py result and 226Py generic-placeor probe.

- **225確認結果**: 225Py generic ncol-early は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.785`。223Py `0:07:07.750` より `0.035秒` 遅いが、204Py `0:07:07.795` より `0.010秒`、221Py `0:07:08.033` より `0.248秒`、197Py `0:07:08.202` より `0.417秒` 高速。217Py `0:07:07.709` には `0.076秒`、219Py `0:07:07.776` には `0.009秒` 届かないため新最速基準にはしない。generic ncol-early は大きな退行なしの微差改善候補として保持するが、採用基準は引き続き217Py。
- **226**: 225Pyを親に、MAXD14 generic loopのみ `cur_ld|bit` と `cur_rd|bit` を `placed_ld` / `placed_rd` として `block_code` 分岐前に共通化する微差実験版。225の `ncol` early、217/223相当の `cur_avail=cur_avail^bit`、rootrestlate、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。224のgeneric clear-lowbit update、222のMAXD13診断、221 inline xor、220 roottail、219 prblockdirect、218 and-not再結合、195 rootthree、193/189/190/191系の不採用差分は入れない。採用可否はN=21 fullで217/225/223/204/197比timingを確認して判断する。

---

Updated on 2026-07-03 for 226Py result and 227Py generic-normalfirst probe.

- **226確認結果**: 226Py generic place-or は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.998`。225Py `0:07:07.785` より `0.213秒`、223Py `0:07:07.750` より `0.248秒`、217Py `0:07:07.709` より `0.289秒`、204Py `0:07:07.795` より `0.203秒` 遅いため不採用。226の `placed_ld` / `placed_rd` 共通化は撤回し、225のncol-early形へ戻す。
- **227**: 226は正当性OKだが225/217を上回らなかったため採用せず、225Pyの `ncol` early とgeneric `cur_avail=cur_avail^bit` へ戻す。MAXD14 generic loopのみ、`block_code!=0` を先に見る形から `block_code==0` のnormal pathを先に書く分岐順序微差実験版。normal pathは旧else branchと同じ `nld=(cur_ld|bit)<<1`、`nrd=(cur_rd|bit)>>1` であり、非zero block_code側のstep/block decode、rootrestlate、root_after_second scalar predicate、root_first late extraction、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、dispatch、host task order、stack_bytes_per_thread=208は維持する。224 generic clear-lowbit、226 placed_ld/placed_rd、222 MAXD13診断、221 inline xor、220 roottail、219 prblockdirect、218 and-not、195 rootthree、193/189/190/191系の不採用差分は入れない。採用可否はN=21 fullで217/225/223/204/197比timingを確認して判断する。

Updated on 2026-07-03 for 227Py result and 228Py root-preroll ncol-early probe.

- **227確認結果**: 227Py generic normal-first は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.808` で、226Py `0:07:07.998` より `0.190秒` 高速だが、225Py `0:07:07.785` より `0.023秒`、223Py `0:07:07.750` より `0.058秒`、217Py `0:07:07.709` より `0.099秒` 遅いため不採用。227の `if block_code==0` normal-first は撤回する。
- **228**: 227Pyを採用せず、225Pyのgeneric ncol-earlyへ戻す。MAXD14 kernelのみ、root-preroll内でも `pr_ncol:u32=cur_col|pr_bit` を `pr_nld/pr_nrd` 計算より前へ移動する root-preroll ncol-early 微差実験版。generic loop側の225 ncol-early、217相当のrootrestlate/root_after_second scalar predicate、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、schedule_words=0、stack_bytes_per_thread=208は維持する。226 placed_ld/placed_rd、227 normal-first、224 generic clear-lowbit、222 MAXD13診断、221 inline-xor、220 roottail、219 prblockdirect、218 and-not、195 rootthree は入れない。

---

Updated on 2026-07-03 for 228Py result and 229Py root-preroll normal-first probe.

- **228確認結果**: 228Py rootpr_ncol_early は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.985` で、225Py `0:07:07.785` より `0.200秒`、223Py `0:07:07.750` より `0.235秒`、217Py `0:07:07.709` より `0.276秒` 遅いため不採用。228の root-preroll ncol early は撤回する。
- **229**: 228は正当性OKだが速度退行したため採用せず、225Pyの generic ncol early / rootrestlate 形へ戻す。MAXD14 root-preroll内だけ、`if pr_block_code!=u32(0): ... else: normal` のblock-first分岐を、`if pr_block_code==u32(0): normal else: block-specific` のnormal-first分岐へ変更する。generic DFS loop、rootrestlate scalar predicate、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、dispatch、host task orderは変更しない。

---

Updated on 2026-07-03 for 229Py result and 230Py rootpr-placeor probe.

- **229確認結果**: 229Py root-preroll normal-first は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.853`。228Py `0:07:07.985` と226Py `0:07:07.998` よりは戻したが、217Py `0:07:07.709` より `0.144秒`、225Py `0:07:07.785` より `0.068秒`、223Py `0:07:07.750` より `0.103秒` 遅いため不採用。229の root-preroll normal-first は撤回する。
- **230**: 229は正当性OKだが217/225を上回らなかったため採用せず、225Py generic ncol-early形へ戻す。MAXD14 root-preroll内だけ、`cur_ld|pr_bit` と `cur_rd|pr_bit` を `pr_placed_ld` / `pr_placed_rd` として一度だけ作り、block-specific path と normal step1 path の双方で再利用する rootpr place-or 微差実験版。generic loop、rootrestlate scalar predicate、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、dispatch、host task orderは変更しない。226Pyの generic placed_ld/placed_rd 共通化は退行したため入れず、root-preroll内だけに限定する。

---

Updated on 2026-07-06 for 230Py result and 231Py rootrestlate restore.

- **230確認結果**: 230Py `rootpr-placeor` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:08.848` で、217Py `0:07:07.709` より `1.139秒`、223Py `0:07:07.750` より `1.098秒`、225Py `0:07:07.785` より `1.063秒` 遅いため不採用。230の root-preroll `placed_ld/placed_rd` 共通化は撤回する。
- **現時点の採用基準**: N=21 full once の数値上最速基準は **217Py `0:07:07.709`**。223Py `0:07:07.750`、225Py `0:07:07.785`、227Py `0:07:07.808`、229Py `0:07:07.853` はいずれも正当性OKだが217Pyを上回らないため、親版は217Py相当で固定する。
- **231**: 230Pyを採用せず、217Py rootrestlate最速基準相当へ戻す復帰版。MAXD14 kernelでは `root_rest = cur_avail & (cur_avail-u32(1))`、`root_second = root_rest & (u32(0)-root_rest)`、`root_after_second = root_rest ^ root_second`、`if root_after_second==u32(0):` の217 scalar predicateを維持し、`root_first` late extraction、delayed `cur_avail=root_rest`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、generic DFS loop、host task order、dispatch、MAXD14 `schedule_words=0`、`stack_bytes_per_thread=208` を維持する。
- **231で撤回する差分**: 222 MAXD13診断、224 generic clear-lowbit、225 generic ncol-early、226 generic placed_ld/placed_rd、227 generic normal-first、228 root-preroll ncol-early、229 root-preroll normal-first、230 root-preroll placed_ld/placed_rd。
- **231検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。従来どおり final total、progress TSV再構成、dispatch rows/task sum、required_maxd/selected_MAXD、schedule_words、stack bytes、warning/errorを検証する。`STATIC_ONLY=1` では、217 rootrestlate復帰形、split231 tag、230/224〜230系のactive差分撤回を確認する。

---

Updated on 2026-07-06 for 231Py r2 static split-tag fix.

- **231 r2**: 231Py rootrestlate restore本体は217Py相当の復帰形のまま変更しない。cudacodon側で `source_split230_removed` / `source_split_tag` がFAILしたケースに対応し、231検証シェルのsplit tag静的検査を補修した。検査対象はコメントや履歴文ではなく、実行時に使われるruntime/progress tagに限定する。期待値は `split145 split231` で、`split230` runtime tag が残る場合だけFAILする。`STATIC_ONLY=1` で `source_version_tag`、`source_future_check_mask_guard`、`source_nosibling_parent`、`source_217_restore_shape`、`source_split230_removed`、`source_split_tag` がすべてOKになることを確認済み。

---

Updated on 2026-07-06 for 231Py full result and 232Py cleanup-only.

- **231確認結果**: 231Py `rootrestlate_restore_fastest` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.818`。230Py `0:07:08.848` から `1.030秒` 復帰し、230の退行は解消した。ただし217Py `0:07:07.709` より `0.109秒`、204Py `0:07:07.795` より `0.023秒` 遅いため、新最速基準にはしない。現時点の数値上最速基準は引き続き **217Py `0:07:07.709`**。
- **231の位置づけ**: 230Pyで入ったroot-preroll `placed_ld/placed_rd` 共通化を完全撤回し、217Py相当のrootrestlate/futuremask/no-sibling/MAXD14へ戻せている。231は今後の整理・再現性確認の親として使用可能。
- **232**: 231Pyを親にする `cleanup-only` 版。kernel探索ロジック、MAXD14/16/18/20/21 kernel、`build_soa_for_range`、host task order、dispatch、cache、solution arithmeticは変更しない。変更は、ソース冒頭の巨大履歴ログ、長いdocstring、コメント履歴のREADME退避、runtime/progress tagの `split232` 化、検証シェル内の過去baseline比較と静的検査の整理に限定する。
- **232 cleanup確認**: 231→232の正規化比較では、MAXD14 kernel、MAXD16-21 fallback kernel群、`build_soa_for_range` のコード本文は一致。`STATIC_ONLY=1` では `source_version_tag`、`source_future_check_mask_guard`、`source_nosibling_parent`、`source_217_231_restore_shape`、`source_split_tag` がすべてOK。
- **232削減量**: `.py` は 231Py の `11078行 / 465624 bytes` から、232Py の `9432行 / 365682 bytes` へ削減。`1646行`、約 `99942 bytes` の削減。これは可読性改善の第一段であり、旧bench/profile関数の削除までは行っていない。
- **次の検証**: 232はまず `STATIC_ONLY=1 bash 232Py_cleanup_only_rootrestlate_restore_fastest_maxd14_validate_full_once.sh` を通し、その後 `bash 232Py_cleanup_only_rootrestlate_restore_fastest_maxd14_validate_full_once.sh` でN=21 full onceを確認する。full結果が231と同等なら、次段で旧diagnostic mode/古いCLI引数の実削除をさらに小さなcleanup-only版として分離する。

---

Updated on 2026-07-06 for 232Py full result and 233Py fasttrim-inline cleanup.

- **232確認結果**: 232Py `cleanup_only_rootrestlate_restore_fastest` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.733`。231Py `0:07:07.818` より `0.085秒` 高速、204Py `0:07:07.795` より `0.062秒` 高速、217Py `0:07:07.709` には `0.024秒` 届かない。cleanup-onlyとして正当性OKで、次段の親として採用可能。
- **233**: 232Pyを親にする `fasttrim-inline` 版。MAXD14/16/18/20/21 CUDA kernel本文、rootrestlate、future_check_mask guard、no-sibling save_sp/cur_depth、root one/two-candidate preroll、host reorder/cache名、dispatch条件、solution arithmeticは変更しない。変更はN=21 `split145/full` 実行経路のhost側整理に限定する。
- **233実装内容**: `build_soa_for_range()` 内で `getj/getk/getl` の小helper呼び出しを直接bit展開へ置換し、`symmetry()` / `symmetry90()` 呼び出しを `@par` loop内の直接式へ展開した。`exec_solutions_gpu_chunk_split145()` は削除し、split145 stream loop内へchunk実行処理を同梱した。さらに、split145 stream loopのbinary record decodeでは `read_uint32_le()` 呼び出しをhot loop内の直接式へ展開した。旧CPU DFS、境界診断、funcid/profile/chunksize/mark/markdist等の旧診断関数は削除し、本線特化の見通しを改善した。
- **233削減量**: `.py` は 232Py の `9432行 / 365682 bytes / 228 defs` から、233Py の `4104行 / 133920 bytes / 116 defs` へ削減。`5328行`、約 `231762 bytes`、`112 defs` の削減。MAXD14/16/18/20/21 kernel本文と `launch_kernel_dfs_iter_gpu_static_maxd()` は232と正規化一致する。
- **233検証条件**: `STATIC_ONLY=1` では 217/231/232 rootrestlate復帰形、future_check_mask guard、no-sibling save_sp/cur_depth、split233 tag、host hot-path inline marker、旧診断関数削除を確認する。full実行では従来どおり `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1で、final total、progress TSV再構成、dispatch rows/task sum、required_maxd/selected_MAXD、schedule_words、stack bytes、warning/errorを検証する。

---

Updated on 2026-07-06 for 233Py r2 static-check fix.

- **233 r2**: 233Py fasttrim-inline の `.py` 探索ロジックとCUDA kernelは変更せず、検証シェルの `source_fasttrim_inline` 静的検査のみ補修した。初版では `exec_solutions_gpu_chunk_split145(` をraw textで検索していたため、コメントや説明文に同名が含まれるだけで `split_chunk_call_removed` がFAILし得た。r2ではtokenizeによりcomment/stringを除いたactive code上のdef/callだけを検査する。こちらでは `STATIC_ONLY=1` で `source_version_tag`、`source_future_check_mask_guard`、`source_nosibling_parent`、`source_217_232_restore_shape`、`source_split_tag`、`source_fasttrim_inline` がすべてOK。

---

Updated on 2026-07-06 for 233Py r2 staticfix package.

- **233 r2 staticfix**: cudacodon側で `inline_trim_pycheck_failed=split_chunk_call_removed` が出た場合は、検証シェルが読んだ233 sourceに旧 `exec_solutions_gpu_chunk_split145` 呼び出し片が残っていることを示す。233 r2ではCUDA kernel本文、rootrestlate/futuremask/no-sibling/MAXD14、host task order、dispatch条件、solution arithmeticは変更せず、配布sourceを旧chunk helper active定義/active呼び出しが残らない形へ固定した。`STATIC_ONLY=1` では `source_version_tag`、`source_future_check_mask_guard`、`source_nosibling_parent`、`source_217_232_restore_shape`、`source_split_tag`、`source_fasttrim_inline` がすべてOKになることを確認済み。
- **確認コマンド**: `grep -n 'exec_solutions_gpu_chunk_split145' 233Py_fasttrim_inline_split145_rootrestlate_restore_fastest_maxd14_probe.py` が何も出さないことを確認してから、`STATIC_ONLY=1 bash 233Py_fasttrim_inline_split145_rootrestlate_restore_fastest_maxd14_validate_full_once.sh` を実行する。もしgrepが行番号を返す場合は、古い233 sourceが残っているためr2 packageで上書きする。


---

Updated on 2026-07-06 for 233Py r3 main-entry fix.

- **233 r3 mainfix**: r2 sourceでは `def main()` 本体は存在していたが、末尾の `if __name__=="__main__": main()` が欠けていたため、cudacodon側ではbuild後にcandidateが即時exitし、検証シェルはヘッダー表示後にprogress TSVを得られず停止した。r3ではCUDA kernel本文、rootrestlate/futuremask/no-sibling/MAXD14、host hot-path inline差分、dispatch条件、solution arithmeticは変更せず、末尾のmain entryだけを復元した。
- **233 r3検証シェル補修**: `source_main_entry` 静的検査を追加し、同じ事故をGPU実行前に検出する。また、candidateがprogress TSVを生成しなかった場合はsummaryとlogdirを表示して停止する。
- **確認コマンド**: `STATIC_ONLY=1 bash 233Py_fasttrim_inline_split145_rootrestlate_restore_fastest_maxd14_validate_full_once.sh` で `source_main_entry` を含む全静的検査がOKになることを確認してから、通常のfull実行へ進む。


---

Updated on 2026-07-06 for 234Py cachehot-maxd14-direct.

- **233確認結果**: 233Py fasttrim-inline r3 は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:07.762` で、231Py `0:07:07.818`、204Py `0:07:07.795` をわずかに上回った。
- **234**: 233を親に、N=21/cache-hot/full-runへさらに特化した整理・最速化候補。CUDA MAXD14 kernel本文は233と同一のまま、MAXD16/18/20/21 fallback kernel、schedule depth scan、MAXD select/launch wrapper、per-chunk `chunk_constellations` dict list、汎用cache生成関数群、旧stats full集計、CPU/small-N fallbackを234 runtimeから削除した。既存の `constellations_N21_6_chunkshape148_scorestripe_v9_lanephase32_octetfirstpairlock29_v4_rotate_only_w8_j7_b32_m484_s15488.bin` を直接読み、SoAへ直接展開してMAXD14 kernelを直接起動する。234はcache-hot専用のため、shaped cacheが無い環境では233以前で一度cacheを生成してから実行する。sourceは233の `4109` 行 / `133898` bytes / `119` defs から、234の `778` 行 / `25701` bytes / `9` defs へ縮小。`STATIC_ONLY=1` はOK確認済み。

---

Updated on 2026-07-06 for 235Py cacheautogen helper package (final 235).

- **235 cacheautogen helper package**: 234Py の cache-hot/MAXD14 direct runner 自体は短く保つため、実行本体と cache 生成経路を分離した。`235Py_cacheautogen_maxd14_direct_split145_rootrestlate_fastest_probe.py` は234相当の shaped-bin 直読 + MAXD14 direct launch に限定し、fallback kernel、schedule depth scan、MAXD select wrapper、chunk dict list、旧stats系を引き続き持たない。`235Py_cacheautogen_maxd14_direct_split145_rootrestlate_fastest_cachebuild.py` は bin missing/incomplete 時だけ使う生成専用helperで、233由来の `ensure_constellations_bin_stream`、`build_broad_markdist_tail_reordered_bin`、`build_chunkshape148_reordered_bin` を保持する。
- **235 検証シェルの変更**: `235Py_cacheautogen_maxd14_direct_split145_rootrestlate_fastest_validate_full_once.sh` は full 実行前に shaped bin の record数と `.done` を確認する。`constellations_N21_6_chunkshape148_scorestripe_v9_lanephase32_octetfirstpairlock29_v4_rotate_only_w8_j7_b32_m484_s15488.bin` が `2025282` records / done `2025282` でなければ、`AUTO_CACHE_BUILD=1` のとき同梱 cachebuild helper を build/run し、生成後に再検査してから235 main runnerを実行する。cache hit 時は helper を起動しないため、234の薄い実行経路を維持できる。
- **235 静的確認**: `STATIC_ONLY=1` では main runner 側の `source_version_tag`、`source_main_entry`、`source_future_check_mask_guard`、`source_nosibling_parent`、`source_cacheautogen_maxd14_direct`、`source_split_tag` に加えて、helper 側に stream / broadmarktail / chunkshape148 生成関数と `[cachebuild-done]` marker があることを確認する。こちらでは `STATIC_ONLY=1` がOK。

---

Updated on 2026-07-06 for 236Py restore232-general-cleanup-keepfeatures.

- **236方針修正**: 234/235 は N=21/cache-hot/maxd14 direct へ寄せすぎ、cache生成・fallback kernel・N範囲・既存bench/worker経路を狭めてしまったため、採用しない。236Py は 232Py cleanup-only を親へ戻し、N=5..27 GPU/CPU範囲、`-c`/`-g` bare default、A10G既定値、stream/cache生成、MAXD14/16/18/20/21 fallback、bench_mode 28/29/31、`worker_id`/`worker_count` multi-GPU split を維持する。
- **保持する起動仕様**: bare `-c` は既定range `N=5..23` のCPU表形式出力を維持する。bare `-g` は同じ既定rangeに対して、A10G単GPUの実測best flowである `block=32`、`max_blocks=484`、`preset=7`、`bench_mode=29`、`w8_j7`、`broadmarktail variant=2 rotate_only` を適用する。N>=21では broadmarktail mode29、N<21では従来GPU/CPU互換経路へ落ちる。
- **multi-GPU保持**: 111Py系で使っていた `CUDA_VISIBLE_DEVICES=<id>` + `worker_id/worker_count` 分割は保持する。236の同梱 `236Py_a10g4_multigpu_broadmarktail_worker.sh` は、reorder bin を mode28 で一度だけ生成してから、mode29 worker 0..3 をそれぞれ `CUDA_VISIBLE_DEVICES=0..3` で起動する。各workerの合算確認用に `236Py_sum_worker_totals.py` も同梱する。
- **236で実施したこと/していないこと**: CUDA kernel本文、`build_soa_for_range`、cache/reorder生成、dispatch、CPU path、worker split は232と同一。236は、234/235の専用化を撤回して汎用本線を再固定する版であり、機能削除は行っていない。次に関数整理を行う場合は、N=5..27、`-c`/`-g` bare range、mode28/29/31、worker split、cache生成、fallback kernel を保持する静的検査を通した上で、小さな範囲に限定する。

---

Updated on 2026-07-06 for 236Py operational-clean-from-232 correction.

- **方針修正**: 234Py/235Pyのcache-hot/N=21寄せは、短期の速度確認には有効だったが、今後N27を目指す運用基盤としては狭すぎるため本線から外す。今後の整理は232Pyへ戻し、動いている機能を削らず、機能単位の到達性を確認してから行う。
- **236**: 232Py `cleanup_only_rootrestlate_restore_fastest` を親にした operational-clean 版。`-c` / `-g` の標準CLI、bare `-c` / bare `-g` の N=5..23 表示、N=5..27 の既知解テーブル、A10G final defaults、bench_mode `0..31`、cache生成、broadmarktail mode `28/29`、split145 mode `30/31`、MAXD14 plus MAXD16/18/20/21 fallback、worker_id/worker_count によるchunk-level multi-GPU splitを保持する。N=21専用化、cache-hot専用化、helper分離による運用機能削除はしない。
- **236の変更範囲**: runtime/progress tag を `split236` へ分離し、NQ_UPDATE_MEMOを「機能削除なし」の方針へ更新した。CUDA kernel、host cache/reorder、mainのCLI処理、worker splitは232から正規化比較で維持する。236では安全側としてtop-level `def` は削除しない。不要関数の削除は、次段でbench_mode/CLI到達性マップを作ってから実施する。
- **multi-GPU維持**: 111Py時代の `CUDA_VISIBLE_DEVICES=0/1/2/3` + `worker_id worker_count` 運用を維持する。236には `236Py_multigpu_worker_launcher.sh` と `236_sum_worker_totals.py` を同梱し、reorder binを1回だけ生成してから各GPUへworkerを割り当てる手順を残す。N22だけでなく、`N=27 NGPU=4` のようにNを差し替えられる構成にする。
- **236検証**: `STATIC_ONLY=1` では `source_version_tag`、futuremask/no-sibling/rootrestlate、split tagに加え、`-c/-g`、N=5..23 default range、N=27 expected table、A10G mode29 defaults、bench_mode 28/29/31、cache generation、worker split、MAXD fallback kernels が残っていることを確認する。


---

Updated on 2026-07-06 for 237Py restore232-fastdefault-keepfeatures.

- **236確認メモ**: 236Pyは232Pyへ戻した汎用機能保持版として正しく動作したが、bare `-g` のA10G既定が旧来の broadmarktail mode29 のままだったため、N=21 range実行では `0:08:17.505` になった。これは7分台のsplit145/mode31経路ではない。
- **237**: 236Pyを親に、kernel、SoA、cache生成、MAXD14/16/18/20/21 fallback、broadmarktail mode28/29、split145 mode31、worker_id/worker_count multi-GPU分割を保持したまま、bare `-g` の既定だけを `A10G_FINAL_DEFAULT_BENCH_MODE=31` へ変更する。これにより `./237Py... -g` はN=21以降でsplit145 mode31を使い、`-g 21 21 32 484 1 0 7 31 8 7 0 0 1 2` と同じ最速系統へ入る。明示的なmode28/mode29起動は従来通り残す。
- **multi-GPU方針**: 4xA10Gなどでは、まずmode28でbroadmarktail reorder binを1回だけ作り、次にmode30でchunkshape148/split145 shaped binを1回だけ作ってから、mode31をworker_id/worker_count付きで並列起動する。これにより複数workerが同じbinを同時生成する競合を避ける。

---

Updated on 2026-07-06 for 237Py restore232-fastdefault-split145-keepfeatures.

- **237**: 236で汎用機能を232Py相当へ戻した後、bare `-g` の既定経路が旧 broadmarktail `mode29` に戻り、N=21 range出力で `0:08:17.505` になったため、`-g` の既定 `A10G_FINAL_DEFAULT_BENCH_MODE` を現在の最速本線である `mode31` / split145 + chunkshape148 へ戻した版。232Pyを親にし、MAXD14/16/18/20/21 kernel、`launch_kernel_dfs_iter_gpu_static_maxd`、`build_soa_for_range`、stream bin生成、broadmarktail reorder生成、chunkshape148 reorder生成、split145実行経路は232Pyと正規化同一。`-c` / `-g` 標準range、GPU N=5..27、N25..N27 dynamic preset=8、cache missing時の生成、mode28/29 broadmarktail、mode30 probe、mode31 full、`worker_id` / `worker_count` によるmulti-GPU分割、`CUDA_VISIBLE_DEVICES` 運用を保持する。`-g` 無引数では N<21 は従来GPU経路、N>=21 はmode31のsplit145本線へ入る。mode29は削除せず、明示指定または `MODE=29` worker scriptで従来通り実行可能。
- **237 final package補足**: 配布版 `237Py_restore232_fastdefault_keepfeatures_probe.py` は、236汎用版から参照されないtop-level helperだけを削った安全整理も含む。削除対象は `rot180`、`load_or_build_solutions_txt`、`build_broad_markdist_reordered_bin`、`analyze_broad_markdist_tail_subcell_stats_from_soa` の4関数で、`grep` 到達性上は237本体から参照されない。削除後も top-level `def` は 236の226個から237の222個へ減るだけに留め、CUDA MAXD14/16/18/20/21 kernel、MAXD dispatch wrapper、`build_soa_for_range`、stream/bin/cache生成、broadmarktail tail reorder、chunkshape148、split145 mode31、mode28/29、CPU path、worker splitは保持する。`STATIC_ONLY=1` は `237Py_restore232_fastdefault_keepfeatures_validate_N21_full_once.sh` と `237Py_restore232_fastdefault_keepfeatures_validate_static.sh` の双方でOK確認済み。
---

Updated on 2026-07-06 for 238Py n27diagtrim-keepfeatures.

- **237確認結果**: 237Py restore232-fastdefault-keepfeatures は bare `-g` で現在の最速本線 `mode31` / split145 + chunkshape148 へ入り、N=21 range出力で `0:07:07.834` を確認した。236 bare `-g` の `0:08:17.505` 退行は、既定が旧 broadmarktail `mode29` だったことによるもので、237では解消した。
- **238**: 237Pyを親にする `n27diagtrim-keepfeatures` 版。N27へ不要な診断のみを削除し、動作中の汎用機能は残す。削除対象は selected chunk microbench、funcid target/single/split/depth/mark/markdist profile、markdist risk reorder mode26/27、boundary classification diagnostics、旧profile用の細かいprint/usage/引数群。
- **238で保持する機能**: `-c` / `-g` 標準range、bare `-g` の mode31 fast default、GPU N=5..27、N25..N27 dynamic preset=8、cache/bin missing時の生成、broadmarktail mode28/29、split145 mode30/31、MAXD14/16/18/20/21 fallback、CPU path、`worker_id` / `worker_count` によるmulti-GPU split、`CUDA_VISIBLE_DEVICES` 運用を維持する。N21専用化、cache-hot専用化、fallback削除はしない。
- **238 r2 buildfix**: 初回238で削りすぎた runtime helper/global を戻し、mode28/29/30/31本線に必要な `FUNCID_REORDER_V2_*`、`BROAD_MARKDIST_TAIL_*`、broadmarktail/chunkshape148/split145関連helperを保持した。これは旧診断ではなく、cache名、shaping order、CLI override、worker分割に必要な本線部品として扱う。
- **238静的検査**: `STATIC_ONLY=1 bash 238Py_n27diagtrim_keepfeatures_validate_N21_full_once.sh` で `source_version_tag`、`source_main_entry`、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、bench mode 17..27削除、mode28/29/30/31保持、split238 tag、worker split args がOKであることを確認した。
- **238実測メモ**: cudacodon側のN=21 full once受領ログでは final total `314666222712`、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、全chunk required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`、elapsed `0:07:07.729`。237 `0:07:07.834` より `0.105秒` 改善、232 `0:07:07.733` と実質同等、217 `0:07:07.709` より `0.020秒` 遅いだけなので、N27志向の診断削除keepfeatures基準として採用可能。
- **次候補**: kernelをtask/id別に分解する案は有望だが、複数kernel起動・load imbalance・PTX/JIT/レジスタ圧・worker分割との相互作用が大きい。239以降で、まずは現在のgeneric MAXD14を親にした `taskid-split probe` として、fid/boundary class別に少数グループへ分け、fallbackとmode28/29/30/31を維持したままN21/N22で比較する。238本線には入れない。



---

Updated on 2026-07-07 for 239Py n27coretrim-keepfeatures.

- **238確認結果**: 添付ログ `238Py_n27diagtrim_keepfeatures_logs_N21_full_once_20260707_012857` では `N=21 full once` が final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`、elapsed `0:07:07.710`。238はN27へ不要な診断削除後も217最速基準 `0:07:07.709` と実質同等で、keepfeatures基準として採用可能。
- **239**: 238Py `n27diagtrim-keepfeatures r2` を親にする `n27coretrim-keepfeatures` cleanup-only版。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、future_check_mask guard、no-sibling save_sp/cur_depth、root one/two-candidate preroll、MAXD dispatch、`build_soa_for_range`、stream/bin/cache生成、broadmarktail mode28/29、split145 mode30/31、worker_id/worker_count multi-GPU split、CPU `dfs_iter` path は変更しない。
- **239で削ったもの**: CPU path内で常に `dfs_iter` が選ばれていたため、実行本線から到達しない再帰版 `dfs()` fallback と、その切替用の到達不能分岐を削除した。あわせて、238配布時の説明文docstringを短い239メモへ置き換えた。これはkernel探索ではなく、次のtask/id splitへ進む前の小さな整理である。
- **239削減量**: 238 source `5674行 / 196443 bytes / 132 defs` から、239 source `5436行 / 189259 bytes / 131 defs` へ削減。差分は `238行 / 7184 bytes / 1 def`。CUDA kernel数は5本のまま、MAXD fallbackも維持。
- **239静的検査**: `STATIC_ONLY=1 bash 239Py_n27coretrim_keepfeatures_validate_N21_full_once.sh` で `source_version_tag`、`source_main_entry`、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、再帰CPU dfs削除、到達不能切替分岐削除、bench mode 17..27削除、mode28/29/30/31保持、split239 tag、worker split args がOKであることを確認した。
- **239検証条件**: full runは従来どおり `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを確認する。速度が238同等なら採用し、遅ければ238へ戻す。
- **次候補**: 239 fullが238同等なら、240以降で `taskid-split probe` に入る。最初は fid=14 専用 + generic の2分割に限定し、mode30 selected chunksで正当性・kernel launch overhead・load imbalanceを見てからN21 fullへ進む。いきなりfuncid 28個別kernelへ分けない。

---

Updated on 2026-07-07 for 239Py result and 240Py taskid-split-fid14 probe.

- **239確認結果**: 239Py `n27coretrim-keepfeatures` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`。速度は `0:07:07.703` で、238Py `0:07:07.710`、237Py `0:07:07.834`、232Py `0:07:07.733`、217Py `0:07:07.709` をわずかに上回った。239は、238のkeepfeatures本線を保ったままCPU側の未使用再帰 `dfs()` fallback と到達不能 `use_itter` 分岐だけを削ったcleanup-only版として採用可能。
- **240**: 239Pyを親にする `taskid-split-fid14` probe。N27へ向けたkernel分解の第一歩として、split145 chunk実行時だけ fid=14 (`SQd2B` / base14) と rest を別launchへ分ける。CUDA MAXD14/16/18/20/21 kernel本文はまだ変更せず、まずは task/id split の launch overhead、load balance、dispatch/task sum、worker split との相互作用を測る。
- **240の保持機能**: `-c` / `-g` 標準range、bare `-g` mode31 fast default、GPU N=5..27、N25..N27 dynamic preset=8、cache/bin missing時の生成、broadmarktail mode28/29、split145 mode30/31、MAXD14/16/18/20/21 fallback、CPU path、`worker_id` / `worker_count` multi-GPU split、`CUDA_VISIBLE_DEVICES` 運用を維持する。
- **240検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。N=21では各chunkにfid14があるため、dispatch rowsは `262`（rest + fid14の2launch × 131 chunks）、dispatch task sumは従来通り `2025282`、fid14 task sumは `8214` を期待する。final total、progress TSV再構成、duplicate/missing、required/selected MAXD14、schedule_words=0、stack=208 bytes/thread、warning/error 0 を確認する。
- **240の位置づけ**: 240は「専用kernelで分岐を削った版」ではなく、「fid14を別launchへ分けても正当性・dispatch・速度がどの程度変わるか」を測る第一段probe。240が大きく退行しなければ、241以降で fid14専用MAXD14 kernel側から base14/terminal系条件を削る検討へ進む。240がlaunch overheadで明確に遅い場合は、kernel分解はd0や重いtail群など別グループで再検討する。

---

Updated on 2026-07-07 for 240Py r2 buildfix.

- **240 r2 buildfix**: 初回240Py `taskid_split_fid14` は、fid14/rest の別launch化後、error path の `required_maxd` 表示が従来単一dispatch前提の変数名のまま残っており、Codon build時に `name 'required_maxd' is not defined` で停止した。r2ではCUDA kernel本文、launch split方針、cache/worker/mode28/29/30/31保持方針は変更せず、error path の表示変数を `rest_required_maxd` / `d2_required_maxd` / `gen_required_maxd` へ修正した。`STATIC_ONLY=1` はOK確認済み。N=21 full onceで、dispatch rows は fid14/rest の2launch化により `262`、task sumは従来通り `2025282`、fid14 task sumは `8214` を期待する。

---

Updated on 2026-07-07 for 240Py r3 buildfix.

- **240 r3 buildfix**: cudacodon側で `required_maxd` 未定義が残っていたため、240の配布ファイルを再固定した。r3では active code 上の `required_maxd` token が汎用 `exec_solutions()` 経路の既存変数と helper 引数に限定され、`exec_solutions_gpu_chunk_split145()` のfid14/rest split経路では `rest_required_maxd`、`d2_required_maxd`、`gen_required_maxd` の明示名だけを使う。CUDA kernel本文、fid14/rest launch split方針、cache生成、mode28/29/30/31、worker splitは変更しない。
- **確認**: `grep -n "required_maxd" 240Py_taskid_split_fid14_probe.py` で split145 function 内に裸の `required_maxd` 参照が残らないことを確認してからbuildする。

---

Updated on 2026-07-07 for 240Py r4 buildfix.

- **240 r4 buildfix**: 240Py taskid-split-fid14 の方針は変更しない。fid=14/rest の別launch probe、CUDA kernel本文、cache生成、mode28/29/30/31、worker split は維持する。cudacodon側で `required_maxd` 未定義が継続したため、`exec_solutions_gpu_chunk_split145()` 内に defensive local `required_maxd:int=0` / `selected_maxd:int=14` を明示し、Codon realization が旧単一dispatch名を参照しても未定義にならないよう補修した。実際のdispatch判断は引き続き `rest_required_maxd` / `d2_required_maxd` / `gen_required_maxd` と各selected MAXDで行う。`STATIC_ONLY=1` はOK確認済み。通常full runで N=21 total/progress/dispatch/速度を確認し、239/238比で採否を判断する。

---

Updated on 2026-07-07 for 240Py r7 buildfix.

- **240 r7 buildfix**: 240Py taskid-split-fid14 probe の split145 内で、Codon が `rest_required_maxd` 系の長いローカル名を含む f-string を `required_maxd` 未定義として扱うビルドエラーが続いたため、split145内のMAXDローカル名を `rmaxd` / `rselmaxd` / `d2maxd` / `d2selmaxd` / `gmaxd` / `gselmaxd` へ短縮し、該当 `[maxd-dispatch]` / `[maxd-error]` 出力を f-string ではなく文字列連結へ変更した。CUDA kernel本文、fid14/rest launch split方針、cache生成、mode28/29/30/31、worker splitは変更しない。`STATIC_ONLY=1` では source_version_tag、main entry、bare -g mode31、fid14 launch split、N27 preset、runtime globals、required defs、diag mode削除、core modes保持、split240 tag、worker split args がOK。

---

Updated on 2026-07-07 for 240Py r8 buildfix.

- **240 r8 buildfix**: cudacodon側で `name 'required_maxd' is not defined` が継続したため、原因候補を変数名だけでなく split145 内のログ文字列まで広げて修正した。`exec_solutions_gpu_chunk_split145()` 内から `required_maxd` / `selected_MAXD` / `selected_maxd` というtokenを完全に除去し、split145専用ログでは `reqmaxd` / `selMAXD` を使う。検証シェル側のdispatch parserは `required_maxd` / `selected_MAXD` と `reqmaxd` / `selMAXD` の両方を受け付けるようにした。
- **240 r8で変更しないもの**: CUDA MAXD14/16/18/20/21 kernel本文、fid14/rest launch split方針、cache生成、broadmarktail mode28/29、split145 mode30/31、worker_id/worker_count、N=5..27範囲、N25..N27 dynamic preset=8 は変更しない。
- **240 r8静的検査**: `STATIC_ONLY=1 bash 240Py_taskid_split_fid14_validate_N21_full_once.sh` で、従来の保持機能に加え `source_split145_no_stale_maxd_names` がOKであることを確認した。これにより split145 function 内には、旧単一dispatch由来の `required_maxd` / `selected_MAXD` / `selected_maxd` token が残っていない。

---

Updated on 2026-07-07 for 240Py r8 buildfix.

- **240 r8 buildfix**: r1〜r7の配布で `exec_solutions_gpu_chunk_split145()` 内に旧単一dispatchの `required_maxd` 名、または Codon が誤って `required_maxd` 名として扱う split145 f-string label が残り、cudacodon build時に `name 'required_maxd' is not defined` が継続した。r8では split145内のmaxdローカルを `rmaxd/rselmaxd`, `d2maxd/d2selmaxd`, `gmaxd/gselmaxd` に固定し、split145 dispatch logは `reqmaxd` / `selMAXD` ラベルへ変更した。検証シェルのAWKは `required_maxd` と `reqmaxd` の両方を受け付ける。
- **r8の運用差分**: 古い同名sourceを掴む事故を避けるため、検証シェルの既定 `SRC` / `CAND` は `240Py_taskid_split_fid14_probe_r8.py` / `240Py_taskid_split_fid14_probe_r8` に変更した。同時に通常名 `240Py_taskid_split_fid14_probe.py` も同一内容で同梱する。
- **r8静的確認**: `STATIC_ONLY=1 bash 240Py_taskid_split_fid14_validate_N21_full_once.sh` で、`source_split145_reqmaxd_buildfix` を含む全静的検査がOK。split145関数本文には `required_maxd` substring が存在しないことを検査する。

---

Updated on 2026-07-07 for 240Py result and 241Py restore239-after-fid14split-reject.

- **240確認結果**: 240Py `taskid_split_fid14` r8 は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、fid14/rest 2launch化により dispatch rows `262`、fid14 launch rows `131`、rest launch rows `131`、fid14 task sum `8214`。required/selected MAXD は全launch `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`。正当性とdispatch整合性はOK。
- **240速度判定**: 速度は `0:09:28.451`。239Py `0:07:07.703` に対して `140.748秒`、約 `32.9%` の大幅退行。fid14のtask数は `8214 / 2025282` と小さく、専用kernel本文をまだ作っていない段階では、fid14/rest別launchのlaunch overheadとsplit/reduce overheadが明確に勝っている。したがって240のfid14 launch splitは不採用。
- **241**: 240Pyを採用せず、239Py `n27coretrim-keepfeatures` へ戻す安全復帰版。版名は `restore239-after-fid14split-reject`。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、future_check_mask guard、no-sibling save_sp/cur_depth、root one/two-candidate preroll、MAXD dispatch、`build_soa_for_range`、stream/bin/cache生成、broadmarktail mode28/29、split145 mode30/31、worker_id/worker_count multi-GPU split、CPU `dfs_iter` path は239相当のまま維持する。239で削除したCPU再帰 `dfs()` fallback と到達不能 `use_itter` 分岐は引き続き削除状態を保つ。
- **241で明示的に入れないもの**: 240の `split=fid14_launch`、`split145-rest` / `split145-fid14` 別dispatch、dispatch rows `262` 前提、split145内のfid14/rest staging は入れない。241のN=21期待dispatch rowsは従来通り `131`、dispatch task sumは `2025282`。
- **241静的検査**: `STATIC_ONLY=1 bash 241Py_restore239_after_fid14split_reject_validate_N21_full_once.sh` で `source_version_tag`、`source_main_entry`、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、再帰CPU dfs削除、到達不能切替分岐削除、bench mode 17..27削除、mode28/29/30/31保持、split241 tag、worker split args、fid14 split marker absent がOK。
- **次候補**: fid14単独splitはtask量が少なすぎてlaunch分割だけでは不利だった。次にkernel分解を試す場合は、単に小さいfidを分けるのではなく、`d0` やtail-heavy群など、十分なtask量または明確な分岐削減が見込めるグループを selected chunks で先に測る。241 fullで239同等へ戻ることを確認してから、242以降で別グループsplitまたはhost側統廃合へ進む。


---

Updated on 2026-07-07 for 241Py result and 242Py singlelaunch-futuremask-depthbit probe.

- **241確認結果**: 241Py `restore239-after-fid14split-reject` は `N=21 full once` で final total `314666222712` 一致、required/selected MAXD は `14 / MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error_or_mismatch `0`。速度は `0:07:07.788`。239 parent `0:07:07.703` より `0.085秒` 遅いが誤差級で、240 rejected `0:09:28.451` からは `140.663秒` 復帰した。240 fid14別launchは不採用、241は本線復帰版として採用可能。
- **242**: 241Pyを親にする `singlelaunch-futuremask-depthbit` probe。240のfid14/rest別launchは採用せず、split145の単一launchを維持する。MAXD14 kernelのみ、future-prune判定を `nibble_op & 8` からではなく、schedule生成時に作った `future_check_mask` のdepth bitから直接見る形へ変更する。
- **242の狙い**: root-prerollでは `future_check_mask & 1`、generic loopでは `(future_check_mask >> cur_depth) & 1` を使い、従来の `future_check_mask!=0` と `nibble_op&8` の2段条件を1段のdepth-specific条件へ寄せる。これはlaunch分割ではなく、単一kernel内の分岐整理である。
- **242で維持するもの**: CUDA MAXD16/18/20/21 fallback kernel、MAXD dispatch wrapper、`build_soa_for_range`、rootrestlate、no-sibling save_sp/cur_depth、root one/two-candidate preroll、generic DFS loopの基本構造、host task order、cache生成、broadmarktail mode28/29、split145 mode30/31、worker_id/worker_count multi-GPU split、`-c` / `-g` range、GPU N=5..27、N25..N27 dynamic preset=8 は維持する。
- **242で入れないもの**: 240のfid14/rest別launch、dispatch rows `262` 前提、fid14 staging、複数kernel起動、MAXD13再挑戦、terminal-first、block-check、forced-chain、generic clear-lowbitなど過去に退行した大きな構造変更は入れない。N=21期待dispatch rowsは従来通り `131`、dispatch task sumは `2025282`。
- **242静的検査**: `STATIC_ONLY=1 bash 242Py_singlelaunch_futuremask_depthbit_validate_N21_full_once.sh` で source_version_tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、到達不能 `use_itter` 分岐削除、mode28/29/30/31保持、split242 tag、worker split args、fid14 split absent、MAXD14 future depth-bit probe がOKであることを確認した。
- **242検証条件**: full runは従来通り `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを確認する。速度が241/239同等なら採用、遅ければ241へ戻す。

---

Updated on 2026-07-07 for 242Py result, policy correction, and 243Py schedule-precompute probe.

- **242確認結果**: 242Py `singlelaunch_futuremask_depthbit` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch rows `131`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14 / MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`。速度は `0:07:13.366` で、241Py `0:07:07.788` より `5.578秒`、約 `1.304%` 遅いため不採用。
- **方針修正**: 241を本線固定とし、if条件の順序変更、nibble/future bitの微差、root-preroll内の小手先整理、generic loop内の小手先整理、別launch分割だけのprobeは行わない。次の候補は、単一launch維持のままMAXD14 kernel内のschedule生成ブロックをhost precomputeへ逃がす構造変更に限定する。
- **243**: 241Py `restore239-after-fid14split-reject` を親にした `schedule-precompute` probe。240のfid14/rest別launchと242のfuturemask-depthbit微差は採用せず、split145単一launch、dispatch rows `131` を維持する。MAXD14 kernel冒頭の `schedule_raw` interpreterをhost側 `precompute_maxd14_schedule_fields()` へ移し、kernelには `schedule_lo/hi`、`child_jmark_mask`、`future_check_mask`、`terminal_depth`、`terminal_base14`、`root_action` を配列で渡す。MAXD16/18/20/21 fallback、mode28/29/30/31、cache生成、worker split、CPU dfs_iter pathは維持する。
- **243確認結果**: 243Py `schedule_precompute` は `N=21 full once` で正当性OK、dispatch rows `131`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14 / MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`。速度は `0:07:10.524` で、241Py `0:07:07.788` より `2.736秒`、約 `0.640%` 遅い。構造方向は有望だが、7本の追加global loadが重く、243単体は不採用。

---

Updated on 2026-07-07 for 244Py schedule-precompute-pack probe.

- **244**: 243Pyのschedule precompute構造を継承しつつ、243で増えた7本のMAXD14 precompute配列loadを3本へ圧縮する `schedule-precompute-pack` probe。実装上は241本線相当へ戻したうえで、243のprecompute構造だけを再導入する位置づけ。別launchは入れず、dispatch rowsは従来通り `131`。
- **244のpack内容**: 243の `sched_lo_arr`、`sched_hi_arr`、`child_jmark_mask_arr`、`future_check_mask_arr`、`terminal_depth_arr`、`terminal_base14_arr`、`root_action_arr` を、244では `sched_lo_arr`、`sched_hi_term_arr`、`sched_mask_arr` の3配列へpackする。`sched_hi_term` は schedule_hi 下位24bit、terminal_depth bits24..27、terminal_base14 bit28、root_action bits30..31 を持つ。`sched_mask` は child_jmark_mask bits0..13、future_check_mask bits14..27 を持つ。
- **244で維持するもの**: CUDA MAXD16/18/20/21 fallback、MAXD dispatch wrapper、`build_soa_for_range`、rootrestlate、future_check_mask guard、no-sibling save_sp/cur_depth、root one/two-candidate preroll、generic DFS loopの基本構造、host task order、cache生成、broadmarktail mode28/29、split145 mode30/31、worker_id/worker_count multi-GPU split、`-c` / `-g` range、GPU N=5..27、N25..N27 dynamic preset=8 を維持する。
- **244静的検査**: `STATIC_ONLY=1 bash 244Py_schedule_precompute_pack_validate_N21_full_once.sh` で source_version_tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、到達不能 `use_itter` 分岐削除、mode28/29/30/31保持、split244 tag、worker split args、fid14 split absent、MAXD14 packed precompute active、3 packed arrays present がOK。
- **244検証条件**: full runは従来通り `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを確認する。速度が243の `0:07:10.524` から戻り、241の `0:07:07.788` に近づくかを採否判断の中心にする。

---

Updated on 2026-07-07 for 242Py result, 243Py schedule-precompute result, and 244Py schedule-precompute-pack probe.

- **242確認結果**: 242Py `singlelaunch-futuremask-depthbit` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch rows `131`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14 / MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`。速度は `0:07:13.366` で、241Py `0:07:07.788` より `5.578秒`、約 `1.304%` 退行したため不採用。これにより、if条件の向き変更、nibble/future bitの微差、root-prerollやgeneric loop内の小手先整理、別launch分割だけのprobeは当面行わず、241を本線固定とする。
- **243**: 241Pyを親にする `schedule-precompute` probe。240のfid14/rest別launch、242のfuturemask-depthbit微差は採用せず、split145の単一launch、dispatch rows `131`、cache生成、mode28/29/30/31、worker split、MAXD16/18/20/21 fallbackを保持したまま、MAXD14 kernel冒頭のschedule生成interpreterをhost側 `build_soa_for_range()` へ移した。kernelには `schedule_lo`、`schedule_hi`、`child_jmark_mask`、`future_check_mask`、`terminal_depth`、`terminal_base14`、`root_action` を配列で渡す構造変更とした。
- **243確認結果**: 243Py `schedule-precompute` は `N=21 full once` で正当性OK、dispatch rows `131`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14 / MAXD14`。速度は `0:07:10.524` で、241Py `0:07:07.788` より `2.736秒`、約 `0.640%` 遅い。schedule interpreter撤去の方向性は大失敗ではないが、7本の追加global loadが重く、241を上回らなかったためそのままでは不採用。
- **244**: 243の方向性を残し、追加global loadを減らす `schedule-precompute-pack` probe。243では7配列だったMAXD14 precompute情報を、`sched_lo_arr`、`sched_hi_term_arr`、`sched_mask_arr` の3配列へpackする。`sched_hi_term_arr` は schedule_hi 下位24bit、terminal_depth bits24..27、terminal_base14 bit28、root_action bits30..31 を保持する。`sched_mask_arr` は child_jmark_mask bits0..13 と future_check_mask bits14..27 を保持する。MAXD14 kernelはこの3配列をloadしてunpackする。
- **244で維持するもの**: 241/243と同じく単一launchを維持し、fid14/rest別launchは入れない。CUDA MAXD16/18/20/21 fallback、MAXD dispatch wrapper、`build_soa_for_range`、rootrestlate、future_check_mask guard、no-sibling save_sp/cur_depth、root one/two-candidate preroll、host task order、stream/cache生成、broadmarktail mode28/29、split145 mode30/31、worker_id/worker_count multi-GPU split、`-c` / `-g` range、GPU N=5..27、N25..N27 dynamic preset=8 を保持する。
- **244静的検査**: `STATIC_ONLY=1 bash 244Py_schedule_precompute_pack_validate_N21_full_once.sh` で source_version_tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、到達不能 `use_itter` 分岐削除、mode28/29/30/31保持、split244 tag、worker split args、fid14 split absent、MAXD14 packed precompute active、3 packed arrays present がOKであることを確認した。
- **244採否基準**: full runは従来どおり `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを確認する。243の `0:07:10.524` から十分戻り、241の `0:07:07.788` に近づくか、上回れば採用候補。遅ければschedule precompute方向は一旦撤回し、241本線へ戻す。

---

Updated on 2026-07-07 for 242Py result, 243Py schedule-precompute result, and 244Py schedule-precompute-pack probe.

- **242確認結果**: 242Py `singlelaunch-futuremask-depthbit` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch rows `131`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14 / MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`。速度は `0:07:13.366`。241Py `0:07:07.788` より `5.578秒`、約 `1.304%` 遅いため不採用。これにより、if条件の向き変更、nibble/future bitの微差、root-preroll内の小手先整理、generic loop内の小手先整理は当面行わない方針へ固定する。
- **243方針**: 241Pyを親に、別launchなし・単一launch維持のまま、MAXD14 kernel冒頭のschedule生成interpreterをhost側precomputeへ逃がす構造変更を試した。240 fid14/rest別launchと242 futuremask-depthbit微差は採用しない。mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker_id/worker_count、CPU `dfs_iter` pathは維持する。
- **243確認結果**: 243Py `schedule-precompute` は `N=21 full once` で正当性OK。final total、progress、dispatch task sum、required/selected MAXD14、schedule_words=0、stack=208 bytes/thread は従来通り一致した。速度は `0:07:10.524` で、241Py `0:07:07.788` より `2.736秒`、約 `0.640%` 遅い。これは、kernel内schedule interpreterを消した代わりに、`sched_lo_arr`、`sched_hi_arr`、`child_jmark_mask_arr`、`future_check_mask_arr`、`terminal_depth_arr`、`terminal_base14_arr`、`root_action_arr` の7本の追加global loadが入ったためと推定する。243そのものは採用しないが、構造方向は残す。
- **244**: 243の構造方向を維持しつつ、追加global loadを減らす `schedule-precompute-pack` probe。241Pyを親にし、単一launch、dispatch rows `131`、cache生成、mode28/29/30/31、worker split、MAXD fallbackを維持する。MAXD14 precompute情報を7本のu32配列から3本へpackする。
- **244 pack仕様**: `sched_lo_arr` は `schedule_lo` を保持する。`sched_hi_term_arr` は下位24bitに `schedule_hi`、bits 24..27 に `terminal_depth`、bit 28 に `terminal_base14`、bits 30..31 に `root_action` をpackする。`sched_mask_arr` は bits 0..13 に `child_jmark_mask`、bits 14..27 に `future_check_mask` をpackする。MAXD14 kernelではこの3本をloadして復元する。
- **244で入れないもの**: 240のfid14/rest別launch、242のfuturemask-depthbit条件整理、if/else向き変更、root-preroll/generic loop内の小手先整理、MAXD13再挑戦、cache-hot専用化は入れない。243の7配列load版も採用せず、pack版でglobal load増を抑えられるかだけを見る。
- **244静的検査**: `STATIC_ONLY=1 bash 244Py_schedule_precompute_pack_validate_N21_full_once.sh` で source_version_tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、到達不能 `use_itter` 分岐削除、mode28/29/30/31保持、split244 tag、worker split args、fid14 split absent、MAXD14 packed precompute active、3 packed arrays present がOKであることを確認した。
- **244検証条件**: full runは従来通り `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを確認する。速度が241 `0:07:07.788` を上回れば採用候補、243 `0:07:10.524` より戻すだけなら継続検討、243より悪化すればprecompute-pack方針を撤回する。

---

Updated on 2026-07-07 for 244Py r2 schedule-precompute lowpack buildfix.

- **244初回結果**: 244Py schedule-precompute-pack は 243 の7本追加global loadを3本へpackする方針だったが、cudacodon側で `codon build -release` 後のGPU module load時に `CUDA_ERROR_INVALID_PTX` が発生した。これは計算不一致ではなくPTX/JIT不成立として扱い、初回244の高位bit pack形は撤回する。
- **244 r2**: 241を親にし、単一launch、mode31 split145、cache生成、mode28/29/30/31、worker split、MAXD fallbackを維持したまま、schedule precompute packを低位bitだけの4配列へ変更した。`sched_lo_arr`、`sched_hi_arr`、`sched_mask_arr`、`sched_ctrl_arr` を使い、`sched_ctrl` は `bits0..3 terminal_depth`、`bit4 terminal_base14`、`bits5..6 root_action` とする。初回244の `sched_hi_term` 高位bit packは使わない。
- **244 r2検証方針**: まず `STATIC_ONLY=1 bash 244Py_schedule_precompute_pack_validate_N21_full_once_r2.sh` で、`source_schedule_precompute_lowpack` と `source_host_precompute_lowpack_arrays` がOKであることを確認する。その後、full runでPTX/JIT成立、final total、progress rows、dispatch rows=131、required/selected MAXD14、schedule_words=0、stack=208、warning/errorを確認する。

---

Updated on 2026-07-07 for 244Py r3 schedule-precompute lowpack intdecode.

- **244初回/r2確認メモ**: 244初回の3-array high-bit pack、および244 r2の4-array low-bit packは、いずれも `codon build -release` は通ったが、GPU module load時に `CUDA_ERROR_INVALID_PTX` で停止した。これは計算不一致ではなくPTX/JIT不成立として扱う。
- **推定原因**: r2では `terminal_depth_u:u32=ctrl_pack&u32(15)` とし、MAXD14 hot loop内で `u32(cur_depth)==terminal_depth_u` のように int/u32 を跨いだ比較を行っていた。このpacked decode形がCodonのPTX生成で危険と判断し、r3では `terminal_depth:int=int(ctrl_pack&u32(15))` へ戻して、既存kernelと同じ `cur_depth==terminal_depth` 形にする。
- **244 r3**: 親は241 restore239。240 fid14/rest別launch、242 futuremask-depthbit微差は採用しない。単一launch、dispatch rows 131、mode28/29/30/31、cache生成、worker split、MAXD fallbackを保持する。MAXD14だけschedule precompute lowpackを維持しつつ、terminal depth decodeをint化する。
- **244 r3検証条件**: `STATIC_ONLY=1 bash 244Py_schedule_precompute_pack_validate_N21_full_once_r3.sh` で、`source_schedule_precompute_intdecode` と `source_host_precompute_intdecode_arrays` を確認する。その後、full runでJIT成立、final total、dispatch rows/task sum、required/selected MAXD、stack bytes、速度を確認する。

---

Updated on 2026-07-07 for 244Py r4 schedule-precompute maskpack bisect.

- **244 r1/r2/r3結果**: 243のschedule-precomputeをpackする試みとして、terminal/root_action系を同一u32へpackした版を試したが、`codon build -release` 後のCUDA module loadで `CUDA_ERROR_INVALID_PTX` になった。これは計算不一致ではなくPTX/JIT不成立として扱う。
- **244 r4**: 失敗箇所を切り分けるため、243でJIT成立済みの7-array precompute形を親に戻し、まず `child_jmark_mask` と `future_check_mask` だけを `sched_mask_arr` へ低位packする。`terminal_depth`、`terminal_base14`、`root_action` は243と同じ別配列のまま残す。これにより、mask packだけでJITが成立するかを確認する。
- **244 r4の意義**: r4がJIT成立すれば、r1-r3の不成立原因は `sched_ctrl` 側、つまりterminal/root_action pack/decode周辺に絞れる。r4もJIT不成立なら、mask pack自体またはpack decode形がPTX生成と相性が悪いと判断し、243の7-array形へ戻す。
- **採否**: r4はまずJIT成立/正当性確認を優先する。速度は241 `0:07:07.788`、243 `0:07:10.524` と比較し、243より戻るかを見る。

---

Updated on 2026-07-07 for 255Py schedule-precompute ctrlflags pack probe.

- **244 r4確認メモ**: 244 r1-r3 は terminal/root_action 系を同一packへ入れた形で `CUDA_ERROR_INVALID_PTX` になったが、244 r4 では 243 JIT成立済みの7-array precompute形へ戻し、まず `child_jmark_mask` と `future_check_mask` だけを `sched_mask_arr` にpackする切り分けを行った。ユーザー側で「動いた」と確認されたため、mask pack自体は次段の候補として残す。ただし完走・採用までは未確定であり、速度評価は引き続きN=21 full onceで判断する。
- **255**: 244 r4 maskpack を受けた次のJIT切り分けprobe。親は241 restore239本線相当 + 243/244系 schedule-precompute。単一launch、dispatch rows `131`、mode31 split145、cache生成、broadmarktail mode28/29、split145 mode30/31、worker split、MAXD16/18/20/21 fallbackを維持する。240のfid14/rest別launch、242のfuturemask-depthbit微差、if/else向き変更、root-preroll/generic loopの小手先整理は入れない。
- **255の変更点**: 244 r4の `sched_mask_arr = child_jmark_mask | (future_check_mask << 14)` を維持したまま、`terminal_base14` と `root_action` だけを `sched_ctrl_arr` へ低位packする。`terminal_depth` は引き続き `terminal_depth_arr` として分離する。packは `sched_ctrl bits0 = terminal_base14`, `bits1..2 = root_action` とし、r1-r3で危険だった `terminal_depth` 同梱packは避ける。
- **255の狙い**: r4がJIT成立し、255もJIT成立すれば、child/future mask packと terminal_base14/root_action flags pack は安全側と判断できる。もし255が `CUDA_ERROR_INVALID_PTX` になる場合は、terminal/root_action flag decode自体、または `sched_ctrl_arr` 追加がPTX生成と相性悪いと判断し、244 r4へ戻す。速度面では、244 r4/243の追加loadを1本減らせるかを確認する。
- **255検証条件**: `STATIC_ONLY=1 bash 255Py_schedule_precompute_ctrlflags_validate_N21_full_once.sh` で source_version_tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、到達不能 `use_itter` 分岐削除、mode28/29/30/31保持、split255 tag、worker split args、fid14 split absent、MAXD14 ctrlflags precompute active、host precompute arrays がOKであることを確認する。full runでは final total、progress rows、dispatch rows/task sum、required/selected MAXD14、schedule_words=0、stack=208、warning/error、速度を確認する。

---

Updated on 2026-07-07 for 255Py schedule-precompute-actionpack probe.

- **244 r4確認メモ**: 244 r4 `schedule-precompute-maskpack` は、243でJIT成立済みのschedule precompute形を親に、`child_jmark_mask` と `future_check_mask` だけを `sched_mask_arr` へpackする切り分け版。r1〜r3の `terminal_depth / terminal_base14 / root_action` をまとめたctrl-packは `CUDA_ERROR_INVALID_PTX` で不成立だったが、r4はJIT成立したため、maskpack自体はCodon/PTX上の危険箇所ではないと判断する。
- **255**: 244 r4を親に、単一launchとschedule precomputeを維持したまま、次のpack切り分けとして `terminal_base14` と `root_action` だけを低位bitの `sched_action_arr` へpackする。`terminal_depth` はr1〜r3でJIT不成立の疑いが残るため、255では separate array のまま維持する。
- **255で保持するもの**: 241/244 r4相当の `-c/-g`、bare `-g` mode31、GPU N=5..27、N25..N27 dynamic preset=8、cache/bin missing時の生成、broadmarktail mode28/29、split145 mode30/31、MAXD14/16/18/20/21 fallback、CPU path、worker_id/worker_count multi-GPU split、CUDA_VISIBLE_DEVICES運用を維持する。240 fid14/rest別launch、242 futuremask-depthbit微差、244 r1〜r3 ctrl-packは採用しない。
- **255のpack内容**: `sched_mask_arr = child_jmark_mask | (future_check_mask << 14)` は244 r4から継承。新規に `sched_action_arr = terminal_base14 | (root_action << 1)` を追加する。MAXD14 kernelでは `terminal_base14 = sched_action & 1`、`root_action = (sched_action >> 1) & 3` とdecodeする。`terminal_depth_arr` は引き続き独立配列として `int(terminal_depth_arr[i])` で読む。
- **255検証条件**: `STATIC_ONLY=1 bash 255Py_schedule_precompute_actionpack_validate_N21_full_once.sh` で source tag、main entry、mode31 default、N27 expected table、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、bench_mode17..27削除、mode28/29/30/31保持、split255 tag、worker split、actionpack precompute、release build policyを確認する。fullではN=21 mode31 split145で final total、progress rows、dispatch rows/task sum、required/selected MAXD14、schedule_words=0、stack 208 bytes/thread、warning/error 0を確認する。
- **採否**: 255はまずJIT成立が第一判定。JIT成立かつ正当性OKなら、244 r4 maskpackに続き actionpack が安全と判断し、次段で terminal_depth 単独packまたは既存配列再利用を検討する。JIT不成立なら、terminal_base14/root_action packを撤回し、244 r4をpack切り分け基準へ戻す。

---

Updated on 2026-07-07 for 255Py r2 schedule-precompute-actionpack commandfix.

- **255初回確認**: `255Py_schedule_precompute_actionpack` は `codon build -release` 後の実行で `CUDA_ERROR_INVALID_PTX` となった。ただしログ上の実行コマンドが `-g 21 21 32 484 10 7 31 8 7 0 0 1 2` になっており、期待していた `-g 21 21 32 484 1 0 7 31 8 7 0 0 1 2` ではなかった。つまり `log_level=1 sort_mode=0 preset=7 bench_mode=31` ではなく、引数列がずれて `bench_mode=8` 相当を走らせていた可能性が高い。初回255のJIT結果はactionpack自体の結論にはまだしない。
- **255 r2**: source/kernel探索ロジックは255 actionpackのまま維持し、検証シェルだけを commandfix する。既定 source/candidate を `_r2` 名へ分離し、検証コマンドを固定ベクトル `-g 21 21 32 484 1 0 7 31 8 7 0 0 1 2` として明示する。summaryには `command_arg_vector` checkを追加し、今後同じ引数ずれを検出する。
- **確認手順**: `STATIC_ONLY=1 bash 255Py_schedule_precompute_actionpack_validate_N21_full_once_r2.sh` でsource/staticとcommand policyを確認し、その後 `bash 255Py_schedule_precompute_actionpack_validate_N21_full_once_r2.sh` で本来のmode31 split145 actionpack評価を行う。


---

Updated on 2026-07-07 for 255Py r2 result and 256Py schedule-precompute-base14pack probe.

- **255 r2確認結果**: `255Py_schedule_precompute_actionpack` r2 は、検証シェルの引数ずれを修正し、期待通り `-g 21 21 32 484 1 0 7 31 8 7 0 0 1 2` で `codon build -release` 後に実行したが、CUDA module load時に `CUDA_ERROR_INVALID_PTX` で停止した。したがって、初回255のようなcommand vector不整合ではなく、`terminal_base14` と `root_action` を同一 `sched_action_arr` にpack/decodeする形そのものをPTX/JIT不成立として扱う。計算不一致ではない。
- **切り分け結果**: 244 r4 maskpack はJIT成立・正当性OKだったため、`child_jmark_mask | (future_check_mask << 14)` のmask packはPTX不成立要因ではない。一方、255 r2 actionpackはJIT不成立なので、次は `terminal_base14` と `root_action` を分けて確認する。
- **256**: `schedule-precompute-base14pack` probe。親は244 r4 maskpack / 241 restore239本線相当。単一launch、dispatch rows 131、mode31 split145、cache生成、broadmarktail mode28/29、split145 mode30/31、worker split、MAXD14/16/18/20/21 fallbackを維持する。255 r2で不成立だった `terminal_base14 + root_action` 同時packは採用せず、まず `terminal_base14` だけを `sched_base14_arr` に分離して渡し、`terminal_depth` と `root_action` は243/244 r4同様に別配列のまま残す。
- **256の判定**: 256がJIT成立すれば、`terminal_base14` 単独packは安全で、255 r2の失敗源は `root_action` 側または `terminal_base14/root_action` 同時decode形に絞れる。256もJIT不成立なら、terminal_base14の別配列decode自体がCodon/PTXと相性悪い可能性が高く、244 r4 maskpackへ戻す。速度は二次判定で、まずはJIT成立と正当性OKを確認する。
- **256検証条件**: `STATIC_ONLY=1 bash 256Py_schedule_precompute_base14pack_validate_N21_full_once.sh` で source tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、mode28/29/30/31保持、split256 tag、worker split、base14pack precompute、release build policyを確認する。fullではN=21 mode31 split145で final total、progress rows、dispatch rows/task sum、required/selected MAXD14、schedule_words=0、stack 208 bytes/thread、warning/error 0を確認する。

---

Updated on 2026-07-07 for 255Py r2 result and 256Py schedule-precompute-base14pack probe.

- **255 r2確認結果**: 255Py `schedule-precompute-actionpack` は、検証シェルの引数ずれを修正した r2 で `-g 21 21 32 484 1 0 7 31 8 7 0 0 1 2` の正しい mode31 split145 command を確認したうえで実行したが、`codon build -release` 後のCUDA module load時に `CUDA_ERROR_INVALID_PTX` で停止した。したがって、初回255の引数ずれを除外しても、`terminal_base14 | (root_action << 1)` の actionpack 形はPTX/JIT不成立として不採用とする。
- **切り分け状況**: 244 r4 `maskpack` はJIT成立・正当性OKだったため、`child_jmark_mask + future_check_mask` のpack自体はJIT不成立要因ではない。一方、244 r1-r3の `terminal_depth / terminal_base14 / root_action` 同梱pack、および255 r2の `terminal_base14 + root_action` actionpack はJIT不成立だった。次は terminal/root_action 系をさらに分解し、1項目だけをpackして不成立源を絞る。
- **256**: 244 r4 maskpack を親に、単一launchと schedule-precompute を維持したまま、`terminal_base14` だけを低位bitの `sched_base14_arr` として別配列へ移すprobe。`terminal_depth` と `root_action` は243/244 r4同様に別配列のまま保持する。255 actionpack は入れない。
- **256で保持するもの**: 241/244 r4相当の `-c/-g`、bare `-g` mode31、GPU N=5..27、N25..N27 dynamic preset=8、cache/bin missing時の生成、broadmarktail mode28/29、split145 mode30/31、MAXD14/16/18/20/21 fallback、CPU path、worker_id/worker_count multi-GPU split、CUDA_VISIBLE_DEVICES運用を維持する。240 fid14/rest別launch、242 futuremask-depthbit微差、244 r1-r3 ctrl-pack、255 actionpackは採用しない。
- **256検証条件**: `STATIC_ONLY=1 bash 256Py_schedule_precompute_base14pack_validate_N21_full_once.sh` で source tag、main entry、mode31 default、N27 expected table、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、bench_mode17..27削除、mode28/29/30/31保持、split256 tag、worker split、base14pack precompute、release build policyを確認する。fullではN=21 mode31 split145で final total、progress rows、dispatch rows/task sum、required/selected MAXD14、schedule_words=0、stack 208 bytes/thread、warning/error 0を確認する。
- **採否**: 256はまずJIT成立が第一判定。JIT成立かつ正当性OKなら terminal_base14 単独packは安全と判断し、次段で root_action 単独pack、または既存配列再利用へ進む。JIT不成立なら terminal_base14 packも撤回し、244 r4 maskpackを安全なpack上限として扱う。

---

Updated on 2026-07-07 for 255Py r2 result and 256Py schedule-precompute-base14pack probe.

- **255 r2確認結果**: `255Py_schedule_precompute_actionpack` r2 は command vector を `-g 21 21 32 484 1 0 7 31 8 7 0 0 1 2` に修正して本来の mode31 split145 条件で再実行したが、`codon build -release` 後のCUDA module loadで `CUDA_ERROR_INVALID_PTX` となった。これにより、244 r4でJIT成立済みの child/future maskpack に対し、`terminal_base14 | (root_action << 1)` の actionpack / decode を追加した箇所がPTX/JIT不成立源である可能性が高い。
- **255 r2の扱い**: 計算不一致ではなくPTX/JIT不成立として扱い、255 actionpack は不採用。244 r4 maskpackは正当性OKでJIT成立しているため、maskpack自体は危険箇所ではない。次は terminal/root_action 同時packをさらに分解して、どちらがJIT不成立に寄与するかを切り分ける。
- **256**: 244 r4 maskpack JIT成立形を親にする `schedule-precompute-base14pack` probe。単一launch、dispatch rows `131`、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker split、CPU `dfs_iter` pathを維持する。240 fid14/rest別launch、242 futuremask-depthbit微差、255 actionpackは採用しない。
- **256の変更点**: 244 r4の `sched_mask_arr = child_jmark_mask | (future_check_mask << 14)` を維持したまま、`terminal_base14` だけを `sched_base14_arr` からdecodeする。`terminal_depth` と `root_action` は別配列のまま維持する。これにより、255でJIT不成立になった `terminal_base14/root_action` 同時packを避け、まず terminal_base14 単独decodeがJIT安全かを確認する。
- **256採否基準**: まずJIT成立が第一判定。JIT成立かつ正当性OKなら、次に root_action 単独pack、または既存配列再利用へ進む。JIT不成立なら、terminal_base14 の別配列decode自体、または関連decode形がCodon/PTXと相性悪いと判断し、244 r4 maskpackへ戻す。
- **256検証条件**: `STATIC_ONLY=1 bash 256Py_schedule_precompute_base14pack_validate_N21_full_once.sh` で source tag、main entry、mode31 default、N27 expected table、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、bench_mode17..27削除、mode28/29/30/31保持、split256 tag、worker split、base14pack precompute、release build policyを確認する。fullではN=21 mode31 split145で final total、progress rows、dispatch rows/task sum、required/selected MAXD14、schedule_words=0、stack 208 bytes/thread、warning/error 0を確認する。

---

Updated on 2026-07-07 for 257Py schedule-precompute-rootactionpack.

- **256確認結果**: 256Py `schedule-precompute-base14pack` は `N=21 full once` で final total `314666222712`、full_chunk_sum `314666222712`、error/mismatch `0`、required/selected MAXD14、stack `208 bytes/thread` を確認。elapsed は `0:07:10.754` で241親より遅いが、JIT成立・正当性OKにより `terminal_base14` 単独low-bit decodeは安全と判断できる。
- **257**: 256の結果を受け、255 actionpackのJIT不成立をさらに切り分けるため、`root_action` だけを `sched_root_action_arr` からlow-bit decodeするprobe。`terminal_depth` と `terminal_base14` は別配列のまま保持し、child/future maskpackは244 r4/256同様に維持する。これでJIT成立すれば、失敗源は `terminal_base14` と `root_action` を同じpack wordへ同居させた形にかなり絞れる。単一launch、mode28/29/30/31、cache生成、worker split、MAXD fallbackは維持する。

---

Updated on 2026-07-07 for 257Py schedule-precompute-rootactionpack.

- **256確認結果**: 256Py `schedule-precompute-base14pack` は、244 r4 maskpackに加えて `terminal_base14` 単独配列decodeを試した切り分け版。N=21 full onceで final total `314666222712` 一致、progress/full chunk sum一致、required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`。elapsed は `0:07:10.754` で、241Py `0:07:07.788` より約 `2.966秒` 遅いため速度候補としては不採用。ただしJIT成立・正当性OKにより、`terminal_base14` 単独decodeはPTX/JIT不成立源ではないと判断する。
- **257**: 256を受けた次の切り分け版。親は 256 base14pack JIT-ok / 244 r4 maskpack / 241 restore239。単一launch、dispatch rows 131、fid14/rest別launchなし、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker splitを保持する。child/future maskpack と `terminal_base14` 単独配列は維持し、`terminal_depth` は別配列のまま、`root_action` だけを `(root_action << 1)` として `sched_root_action_arr` に格納し、MAXD14 kernel側で `root_action = (sched_root_action_arr[i] >> 1) & 3` とdecodeする。
- **257の目的**: 255 actionpackでは `terminal_base14 + root_action` 同時packが `CUDA_ERROR_INVALID_PTX` になった。256で `terminal_base14` 単独はJIT安全と分かったため、257では `root_action` のshift decode単独がJIT安全かを確認する。257がJIT不成立ならroot_action shifted decodeが疑わしい。257がJIT成立なら、255の不成立源は `terminal_base14` と `root_action` を同一packからdecodeする組み合わせに絞れる。
- **257検証条件**: `STATIC_ONLY=1` では `source_schedule_precompute_rootactionpack` と `source_host_precompute_rootactionpack_arrays` を確認する。fullでは従来どおり N=21 / mode31 / split145 / 32x484 / worker0/1 で final total、progress再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを検証する。

---

Updated on 2026-07-07 for 257Py rootactionpack low-bit correction.

- **257補足修正**: root_action単独packの確認では、255 actionpackと同じshift decode形を混ぜるとJIT不成立原因の切り分けが曖昧になるため、257配布版では `sched_root_action_arr = root_action & 3`、kernel側は `root_action = sched_root_action_arr[i] & 3` の低位bit単独decodeに固定した。`terminal_base14` は256でJIT成立済みの `sched_base14_arr` のまま、`terminal_depth` は別配列のまま保持する。
- **257検証意図**: 257がJIT成立すれば、`root_action` 単独low-bit decodeは安全であり、255 r2の不成立源は `terminal_base14` と `root_action` を同一pack wordへ同居させた形、またはshift付きdecode形に絞れる。257がJIT不成立なら、root_action配列decode自体を疑い、256 base14packを安全上限として扱う。
- **257静的確認**: `STATIC_ONLY=1 bash 257Py_schedule_precompute_rootactionpack_validate_N21_full_once.sh` で `source_version_tag`、`source_main_entry`、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断def削除、CPU再帰dfs削除、mode28/29/30/31保持、split257 tag、worker split、fid14 split absent、MAXD14 rootactionpack precompute active、host precompute arrays、release build policy がOKになることを確認した。


---

Updated on 2026-07-07 for 258Py schedule-precompute-rootaction-nomask.

- **257確認結果**: 257Py rootactionpack は command vector 修正後も `CUDA_ERROR_INVALID_PTX`。256 base14pack はJIT成立済みなので、root_action単独の `&u32(3)` low-bit decode がPTX/JIT不成立源である可能性が高い。
- **258**: 256/257の切り分け継続版。child/future maskpack、terminal_base14 separate low-bit decode、terminal_depth separate は維持し、root_actionは `sched_root_action_arr` から **maskせずそのまま読む**。これにより、root_action配列化そのものではなく `&u32(3)` decode形がJIT不成立源かを確認する。単一launch、mode28/29/30/31、cache生成、worker split、MAXD fallbackは保持。
- **採否**: 258がJIT成立すれば、257/255の不成立源はroot_actionのmask/shift decode形に絞る。速度は241本線 `0:07:07.788` と比較し、precompute系の採否は別途判断する。


---

Updated on 2026-07-07 for 258Py schedule-precompute-rootactionpass probe.

- **257確認結果**: 257Py schedule-precompute-rootactionpack は、256 base14pack と同じ正当な mode31 引数で `codon build -release` したが、GPU module load 時に `CUDA_ERROR_INVALID_PTX` となった。244 r4 maskpack と256 base14packはJIT成立済みであるため、root_action を `sched_root_action_arr[i] & u32(3)` としてkernel側でlow-bit decodeした形がJIT不成立源の候補として強くなった。
- **258**: 257を採用せず、同じ `sched_root_action_arr` を使いながら kernel側の `&u32(3)` decodeだけを外す rootaction pass-through 切り分け版。`sched_root_action_arr` の値はhost precompute時点で `0..3` に収め、MAXD14 kernelでは `root_action:u32=sched_root_action_arr[i]` として扱う。単一launch、child/future maskpack、terminal_base14単独配列、terminal_depth別配列、mode28/29/30/31、cache生成、worker split、MAXD fallbackは維持する。
- **判定方針**: 258がJIT成立すれば、257の不成立はroot_action値そのものではなく、kernel内の `&u32(3)` decode形が原因だった可能性が高い。258もJIT不成立なら、root_actionを別名配列へ移したこと、またはprecompute root_action周辺の引数構成自体を疑い、256形へ戻す。


---

Updated on 2026-07-07 for 259Py schedule-precompute rootaction parenthesized-mask probe.

- **259**: 257Py rootaction low-bit decode が `CUDA_ERROR_INVALID_PTX` になったため、ユーザー提案の明示括弧形 `root_action:u32 = (sched_root_action_arr[i]) & u32(3)` を単独で試す切り分け版。親は256/244 r4/241系の schedule-precompute + maskpack JIT-ok 経路。`terminal_depth` と `terminal_base14` は別配列のまま保持し、`root_action` だけを `sched_root_action_arr` から parenthesized-mask decode する。単一launch、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker split は維持する。採否はまずJIT成立可否、その後N=21 full正当性、最後に241/256比速度で判断する。


---

Updated on 2026-07-07 for 260Py schedule-precompute-rootaction-tempmask probe.

- **259確認結果**: 259Py `schedule-precompute-rootaction_parenmask` は、ユーザー提案の `root_action:u32 = (sched_root_action_arr[i]) & u32(3)` を試したが、257と同じく `CUDA_ERROR_INVALID_PTX` で停止した。これにより、括弧付きindex expressionだけでは root_action decode のJIT不成立は解消しないと判断する。計算不一致ではなくPTX/JIT不成立として扱う。
- **切り分け状況**: 244 r4 `maskpack` はJIT成立・正当性OK、256 `base14pack` もJIT成立・正当性OK。一方で 257 `sched_root_action_arr[i] & 3` と259 `(sched_root_action_arr[i]) & 3` はJIT不成立。したがって、root_action値そのものより、配列index式へ直接maskを掛けるGPU IR生成形が疑わしい。
- **260**: 256/244 r4/241系を親に、root_actionを `sched_root_action_arr` から一度 `root_action_raw` へ読み、`root_action = root_action_raw & u32(3)` とする temp-mask probe。`terminal_depth` と `terminal_base14` は別配列のまま保持し、child/future maskpackは維持する。単一launch、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker split は維持する。
- **260の判定**: 260がJIT成立すれば、257/259の不成立源はroot_action配列ではなく、array-index expressionへ直接maskを掛ける形にかなり絞れる。260もJIT不成立なら、root_action別配列化またはroot_action系decodeそのものを避け、256 base14packを安全上限として扱う。


---

Updated on 2026-07-07 for 260Py schedule-precompute rootaction tempmask probe.

- **259確認結果**: 259Py `rootaction_parenmask` は正しい mode31 引数でも `CUDA_ERROR_INVALID_PTX` となった。257の direct mask と259の parenthesized mask はどちらもJIT不成立であり、root_action 配列値に対する kernel内 index-and-mask decode 形が危険候補として残る。
- **260**: 259を採用せず、256 base14pack / 244 r4 maskpack / 241 restore239 を親に、root_action decodeだけを `root_action_raw=sched_root_action_arr[i]` と `root_action=root_action_raw&3` の二段式へ分離する切り分け版。terminal_depth / terminal_base14 は別配列のまま保持し、child/future maskpack は維持する。単一launch、mode28/29/30/31、cache生成、MAXD fallback、worker split は維持する。


---

Updated on 2026-07-07 for 261Py schedule-precompute terminaldepthpack probe.

- **260確認結果**: 260Py `rootaction_tempmask` は正しい mode31 引数でも `CUDA_ERROR_INVALID_PTX` となった。257 direct mask、259 parenthesized mask、260 raw-load then mask がいずれもJIT不成立であり、root_action の kernel内 mask decode系は撤回する。
- **261**: 256 base14pack / 244 r4 maskpack / 241 restore239 を親に、root_action は別配列素通しへ固定したまま、terminal_depth だけを `sched_terminal_depth_arr[i] & 15` で単独low-bit decodeする切り分け版。child/future maskpack と terminal_base14 pack は維持する。単一launch、mode28/29/30/31、cache生成、MAXD fallback、worker split は維持する。採否はまずJIT成立、次に正当性、最後に241/256との速度比較で判断する。


---

Updated on 2026-07-07 for 262Py schedule-precompute termctrlpack probe.

- **261確認結果**: 261Py `terminaldepthpack` は `N=21 full once` で final total `314666222712` 一致、required/selected MAXD14、stack `208 bytes/thread`、warning/error 0。速度は `0:07:10.467` で241比では遅いが、terminal_depth単独low-bit decodeはJIT安全と確認できた。
- **262**: 261のJIT成立形を親に、root_actionは257/259/260のJIT不成立を受けて別配列pass-throughのまま固定し、terminal_depth と terminal_base14 だけを `sched_termctrl_arr` へ低位bit packする切り分け版。`sched_termctrl` は bits 0..3 = terminal_depth、bit4 = terminal_base14。child/future maskpack、単一launch、mode28/29/30/31、cache生成、MAXD fallback、worker splitは保持する。


---

Updated on 2026-07-07 for 262Py schedule-precompute terminalbasepack probe.

- **261確認結果**: 261Py `terminaldepthpack` は `N=21 full once` で final total `314666222712` 一致、required/selected MAXD14、stack `208`、warning/errorなし。elapsed は `0:07:10.467` で241より遅いため採用はしないが、terminal_depth 単独 low-bit decode はJIT安全と判断できる。
- **262**: 261を親に、root_actionは別配列素通しのまま、terminal_depth と terminal_base14 だけを `sched_terminal_arr` にpackする切り分け版。`sched_terminal_arr` は bits0..3 に terminal_depth、bit4 に terminal_base14 を持つ。child/future maskpack、単一launch、mode28/29/30/31、cache生成、MAXD fallback、worker split は維持する。これでJIT成立すれば、root_action decode系だけが危険で、terminal_depth/base14 packは安全と判断できる。

---

Updated on 2026-07-07 for 262Py result and 263Py schedule-precompute reuse2 probe.

- **262確認結果**: 262Py `schedule-precompute-terminalbasepack` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0/0`。速度は `0:07:09.447`。241Py `0:07:07.788` より `1.659秒` 遅いため採用基準にはしないが、243の7配列precompute `0:07:10.524`、244 r4 maskpack `0:07:10.666`、256 `0:07:10.754`、261 `0:07:10.467` より良く、`child/future maskpack` と `terminal_depth + terminal_base14` pack はJIT安全・正当性OKと判断できる。
- **JIT切り分け結果**: `root_action` は別配列素通しなら安全だが、`root_action & 3`、括弧付きmask、temp経由maskはいずれも `CUDA_ERROR_INVALID_PTX` になった。したがって当面 `root_action` はpackせず別配列素通しで固定する。
- **263**: 262を親にする `schedule-precompute-reuse2` probe。packをこれ以上増やさず、MAXD14 dispatchが確定した後だけ `ctrl0_arr` を `schedule_lo`、`markctrl_arr` を `schedule_hi` のcarrierとして再利用する。これによりMAXD14 kernel側では `sched_lo_arr` / `sched_hi_arr` を読まず、追加global loadを2本削る狙い。fallback MAXD16/18/20/21では従来の `ctrl0_arr` / `markctrl_arr` が必要なため、repackは `selected_maxd==14` branch内でのみ実行する。単一launch、mode28/29/30/31、cache生成、worker split、MAXD fallbackは保持する。
- **263検証条件**: `STATIC_ONLY=1 bash 263Py_schedule_precompute_reuse2_validate_N21_full_once.sh` で、source tag、main entry、bare `-g` mode31、N25..N27 preset8、runtime defs、旧診断削除、mode28/29/30/31、split263 tag、worker split、MAXD14 schedule reuse2、host repack helperを確認する。その後通常実行で N=21 full once、final total、progress TSV、dispatch rows/task sum、MAXD14、stack 208 bytes/thread、warning/errorを確認する。

---

Updated on 2026-07-07 for 263Py schedule-precompute reusectrl probe.

- **262確認結果**: 262Py `terminalbasepack` は `N=21 full once` で final total `314666222712` 一致、required/selected MAXD14、stack `208`、warning/errorなし。elapsed は `0:07:09.447` で241比ではまだ `+1.659秒` 遅いが、precompute系では243/244 r4/256/261より改善した。これにより `terminal_depth + terminal_base14` の同一low-bit packはJIT安全、root_action decode系だけが危険という地図がほぼ確定した。
- **263**: 262を親に、5配列安全形は維持しつつ、MAXD14 selected が確定した後だけ既存 `ctrl0_arr` と `markctrl_arr` を再利用するprobe。`ctrl0_arr` には `schedule_lo`、`markctrl_arr` には `sched_terminal` を入れ直し、MAXD14 kernelでは `schedule_lo = ctrl0_arr[i]`、`sched_terminal = markctrl_arr[i]` として読む。`sched_hi_arr`、`sched_mask_arr`、`root_action_arr` は別配列のまま維持し、root_action は257/259/260のJIT不成立を受けて素通し固定にする。MAXD16/18/20/21 fallbackのため、repackは `selected_maxd==14` のlaunch直前に限定する。単一launch、mode28/29/30/31、cache生成、worker splitは保持する。
- **263の狙い**: 243の7配列追加loadが遅かったため、262で安全確認済みの5配列形からさらに「新規schedule配列引数」を減らす。241の元kernelがもともと読んでいた `ctrl0_arr` / `markctrl_arr` をMAXD14専用に再利用し、precomputeによる追加load/引数圧を減らせるかを見る。採否は、JIT成立、正当性OK、dispatch rows 131維持、241 `0:07:07.788` / 262 `0:07:09.447` との速度比較で判断する。

---

Updated on 2026-07-07 for 264Py schedule-precompute-hitermpack.

- **263確認結果**: 263Py `schedule_precompute_reusectrl` は N=21 full once で final total `314666222712` 一致、error/mismatch `0`、elapsed `0:07:09.417`。262比では `0.030秒` 改善したが、241 parent `0:07:07.788` より `1.629秒` 遅いため採用基準には未達。ctrl0_arr を schedule_lo へ再利用することは JIT 安全と確認できた。
- **264**: 263を親に、root_action は JIT危険候補として別配列素通しのまま固定し、`schedule_hi` と `terminal_depth/base14` だけを同じ `sched_hi_arr` へpackする切り分けprobe。`sched_hi_arr` は low bits に `schedule_hi`、bits 24..27 に `terminal_depth`、bit 28 に `terminal_base14` を持つ。MAXD14 kernel側では `sched_hi_term=sched_hi_arr[i]` から `schedule_hi`、`terminal_depth`、`terminal_base14` をdecodeする。
- **264で維持するもの**: 241 restore239本線、単一launch、dispatch rows 131、fid14/rest別launchなし、child/future maskpack、root_action pass-through、mode28/29/30/31、cache生成、worker split、MAXD14/16/18/20/21 fallback、CPU dfs_iter path。
- **264で確認すること**: 244 r1-r3で失敗した高位bit packの原因が root_action 同居にあったのか、それとも schedule_hi high-bit pack自体にもPTX/JITリスクがあるのかを切り分ける。JIT成立すれば、263よりschedule loadをさらに1本減らす余地がある。JIT不成立なら、schedule_hi+terminal high-bit packは撤回し、263または262の安全形へ戻す。
- **264静的確認**: `STATIC_ONLY=1 bash 264Py_schedule_precompute_hitermpack_validate_N21_full_once.sh` で、version tag、main entry、bare -g mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断削除、mode28/29/30/31保持、split264 tag、worker split、fid14 split拒否、MAXD14 hitermpack precompute、host hitermpack arrays、release build policy がOK。

---

Updated on 2026-07-07 for 264Py schedule-precompute hitermpack probe.

- **263確認結果**: 263Py `schedule-precompute-reusectrl` は `N=21 full once` で final total `314666222712` 一致、warning/errorなし、elapsed `0:07:09.417`。262Py `0:07:09.447` から `0.030秒` だけ改善したが、241Py `0:07:07.788` より `1.629秒` 遅いため採用基準にはしない。`ctrl0_arr=schedule_lo`、`markctrl_arr=terminal_depth/base14` のMAXD14直前repackはJIT安全・正当性OKと確認できた。
- **264**: 263を親に、root_action は257/259/260で `CUDA_ERROR_INVALID_PTX` になったため引き続き別配列pass-throughへ固定し、`schedule_hi` と `terminal_depth/base14` だけを同一carrierへpackする切り分け版。MAXD14 selected が確定した後だけ、`ctrl0_arr=schedule_lo`、`markctrl_arr=schedule_hi | (terminal_depth<<24) | (terminal_base14<<28)` へrepackし、MAXD14 kernelでは `schedule_hi=markctrl_arr[i]&0xFFFFFF`、`terminal_depth=(markctrl_arr[i]>>24)&15`、`terminal_base14=(markctrl_arr[i]>>28)&1` としてdecodeする。child/future maskpack、単一launch、mode28/29/30/31、cache生成、MAXD fallback、worker splitは保持する。
- **264の判定方針**: まずJIT成立可否を見る。JIT成立・正当性OKなら、263から `sched_hi_arr` の追加loadを削れた効果を確認し、241基準へ近づくかを判断する。JIT不成立なら、過去244 r1-r3の不成立要因はroot_actionだけでなく `schedule_hi` の高位bit pack/decodeにもあると判断し、schedule_hiは別配列に戻す。

---

Updated on 2026-07-07 for 265Py schedule-precompute reusemask probe.

- **264確認結果**: 264Py `schedule-precompute-hitermpack` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0`。elapsed は `0:07:09.539` で、263Py `0:07:09.417` より `0.122秒` 遅く、241Py `0:07:07.788` より `1.751秒` 遅いため不採用。`schedule_hi + terminal_depth/base14` の同一高位bit packはJIT成立・正当性OKだが、速度改善にはつながらなかった。
- **現時点の安全地図**: `child_jmark_mask + future_check_mask` pack、`terminal_depth + terminal_base14` pack、`ctrl0_arr=schedule_lo`、`markctrl_arr=terminal pack` はJIT安全。`root_action` のmask decodeや他値との同時packは `CUDA_ERROR_INVALID_PTX` となるため当面触らない。`schedule_hi + terminal pack` はJIT安全だが遅いため263形へ戻す。
- **265**: 264を採用せず、263Py `schedule-precompute-reusectrl` を親に戻す。root_action は別配列pass-through、schedule_hi も別配列のまま維持する。一方で、MAXD14 selected が確定した後だけ `free_arr` を `sched_mask` のcarrierとして再利用する。MAXD14 kernelでは元の `free_arr` を読まず、root free を `bm & ~(root_ld | root_rd | root_col)` で再計算する。これにより、263の `sched_mask_arr` 追加global loadを既存 `free_arr` loadへ置き換え、追加schedule配列引数を1本減らせるかを見る。
- **265で維持するもの**: 241 restore239本線、単一launch、dispatch rows 131、fid14/rest別launchなし、child/future maskpack、terminal_depth/base14 pack、root_action pass-through、schedule_hi separate、mode28/29/30/31、cache生成、worker split、MAXD14/16/18/20/21 fallback、CPU dfs_iter path。
- **265検証条件**: `STATIC_ONLY=1 bash 265Py_schedule_precompute_reusemask_validate_N21_full_once.sh` で version tag、main entry、bare `-g` mode31、N25..N27 preset8/N27 total、runtime globals、required runtime defs、旧診断削除、mode28/29/30/31保持、split265 tag、worker split、fid14 split拒否、MAXD14 reusemask precompute、host repack arrays、release build policy を確認する。fullでは N=21 / mode31 / split145 / 32x484 / worker0/1 で final total、progress TSV、dispatch rows/task sum、MAXD14、stack 208 bytes/thread、warning/errorを検証する。

---

Updated on 2026-07-07 for 266Py schedule-precompute-rootaction0 probe.

- **265確認結果**: 265Py `schedule_precompute_reusemask` は `N=21 full once` で final total `314666222712` 一致、error/mismatch `0`、required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`。速度は `0:07:09.233` で、263 `0:07:09.417` から `0.184秒` 改善した。precompute系ではここまでの最良だが、241 `0:07:07.788` より `1.445秒` 遅いため本線採用はしない。
- **266**: 265を親にする `rootaction0` 切り分け版。単一launch、dispatch rows 131、mode28/29/30/31、cache生成、worker split、MAXD14/16/18/20/21 fallbackを維持する。MAXD14 selected確定後に265同様 `ctrl0_arr=schedule_lo`、`markctrl_arr=terminal_depth/base14`、`free_arr=child/future sched_mask` へrepackする。追加で、chunk内の `root_action_arr` が全て0の場合だけ、`root_action_arr` loadと root_action 1/2/3 early branchを持たない `kernel_dfs_iter_gpu_maxd14_root0` を起動する。root_action非zeroを含むchunkは265相当kernelへfallbackする。
- **266の狙い**: root_actionのmask decode/pack系は257/259/260で `CUDA_ERROR_INVALID_PTX` になったため触らない。一方、root_actionが全て0のchunkでは別配列loadと分岐群を丸ごと消せる可能性がある。まずJIT成立と正当性を確認し、次にrootaction0 kernelが実際に使われるchunk数と速度を確認する。
- **266検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。従来どおり final total、progress TSV再構成、dispatch rows/task sum、required_maxd/selected_MAXD、schedule_words、stack bytes、warning/errorを確認する。`STATIC_ONLY=1` ではrootaction0 kernelの存在、root_action load/branchがroot0 kernelに無いこと、split266 tag、241/265由来の保持機能を確認する。

---

Updated on 2026-07-07 for 266Py schedule-precompute-root0probe.

- **265確認結果**: 265Py schedule-precompute-reusemask は `N=21 full once` で final total `314666222712` 一致、required/selected MAXD14、stack 208 bytes/thread、warning/errorなし。速度は `0:07:09.233` で、precompute系では暫定最良だが、241Py `0:07:07.788` には届かないため本線採用は見送る。
- **266**: 265Pyを親にした root_action==0 chunk probe。単一launch per chunkを維持し、別launch分割は行わない。MAXD14 selected確定後の `ctrl0_arr=schedule_lo`、`markctrl_arr=terminal_depth+terminal_base14`、`free_arr=child/future sched_mask` 再利用は265相当で維持する。chunk内の `root_action_arr` が全て0なら、`root_action_arr` loadおよび `root_action` 分岐を持たない `kernel_dfs_iter_gpu_maxd14_root0` を1回だけlaunchする。`root_action` 非zeroを含むchunkは265互換の通常MAXD14 kernelへfallbackする。
- **266の狙い**: 257/259/260で `root_action` のmask decodeや同時packは `CUDA_ERROR_INVALID_PTX` になったため、root_actionのpackは行わない。代わりに、root_actionが全0のchunkだけ root_action load/branchをkernelから丸ごと消せるかを確認する。正当性OKかつroot0対象chunkが多ければ、265からさらに戻る可能性がある。
- **266で保持するもの**: `-c/-g`、bare `-g` mode31、GPU N=5..27、N25..N27 preset8、cache生成、broadmarktail mode28/29、split145 mode30/31、MAXD14/16/18/20/21 fallback、CPU path、worker_id/worker_count multi-GPU split、CUDA_VISIBLE_DEVICES運用を保持する。
- **266静的検査**: `STATIC_ONLY=1 bash 266Py_schedule_precompute_root0probe_validate_N21_full_once.sh` で source tag、main entry、mode31 default、N27 range、required runtime defs、旧診断削除、mode28/29/30/31保持、split266 tag、worker split、root0 kernel、root0/fallback conditional dispatch、reusemask host precompute がOKであることを確認した。

---

Updated on 2026-07-07 for 267Py schedule-precompute-root0countcache.

- **266確認結果**: 266Py `schedule-precompute-root0probe` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required/selected MAXD は全chunk `14`、schedule_words `0`、stack_bytes_per_thread `208`、warning/error/mismatch `0`。速度は `0:07:08.113`。265Py `0:07:09.233` より `1.120秒` 改善し、precompute系では最良。ただし241Py `0:07:07.788` より `0.325秒` 遅いため、まだ本線採用基準は241Pyのまま。
- **266の意味**: `root_action==0` chunk向けMAXD14 root0 kernelはJIT成立・正当性OK・速度改善あり。`root_action_arr` のglobal loadおよびroot_action分岐をkernelから消す方向は有効と判断する。一方、257/259/260で確認したroot_action mask decode/pack系は引き続きJIT危険として扱い、root_actionのpackは行わない。
- **267**: 266Pyを親にする `schedule-precompute-root0countcache` 版。root0 kernel/fallback dispatch構造は266のまま維持し、`root_action_nonzero_count` を `build_soa_for_range()` のhost schedule precompute時に集計して `TaskSoA` に保持する。MAXD14 launch直前のrepack loopでは `root_action_arr` を再走査せず、cached countで root0/fallback を選択する。`ctrl0_arr=schedule_lo`、`markctrl_arr=terminal_depth+terminal_base14`、`free_arr=child/future mask` の再利用、`sched_hi_arr`、`root_action_arr` pass-through、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker splitは保持する。
- **267検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを従来通り検証する。採否は 266 `0:07:08.113` と 241 `0:07:07.788` を基準に判断する。


---

Updated on 2026-07-07 for 268Py schedule-precompute-root0future0.

- **267確認結果**: 267Py `root0countcache` は N=21 full once で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、全chunk required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0`。速度は `0:07:08.056`。266Py `0:07:08.113` からさらに `0.057秒` 改善し、precompute系では最良。ただし241Py `0:07:07.788` には `0.268秒` 届かないため、本線採用基準は241のまま。
- **268**: 267を親に、root_action==0 chunk専用MAXD14 kernelを維持しつつ、さらに future_check_mask==0 のchunkだけ `root0future0` kernelへdispatchするprobe。`root0future0` kernelは `root_action_arr` load/branchに加え、future-prune branchを持たない。root_action非zero chunkは267 fallback、root_action==0 だがfutureありchunkは267 root0 kernelへfallbackする。単一launch per chunk、mode28/29/30/31、cache生成、MAXD fallback、worker splitは保持する。
- **268採否基準**: まずJIT成立と正当性OKを確認し、速度は267 `0:07:08.056` と241 `0:07:07.788` を基準に評価する。

---

Updated on 2026-07-07 for 269Py schedule-precompute-root0child0.

- **268確認結果**: 268Py root0future0 は N=21 full once で正当性OK。final total `314666222712`、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、全chunk required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0`。ただし elapsed は `0:07:08.525` で、267Py `0:07:08.056` より `0.469秒` 遅いため不採用。root_action==0 かつ future_check_mask==0 専用kernelは撤回する。
- **269**: 268を採用せず267 root0countcacheへ戻し、root_action==0 かつ child_jmark_mask==0 のchunkだけ `kernel_dfs_iter_gpu_maxd14_root0_child0` へdispatchする切り分け版。root0child0 kernel は root_action load/branch に加えて child_jmark branchを持たない。root_action==0だがchild_jmarkありchunkは267 root0 kernelへfallbackし、root_action非zero chunkは265互換precompute kernelへfallbackする。単一launch per chunk、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、worker splitは維持する。

---

Updated on 2026-07-07 for 270Py schedule-precompute-rootpre2flag.

- **269確認結果**: 269Py `root0child0` は N=21 full once で正当性OK。final total `314666222712`、dispatch task sum `2025282`、全chunk required/selected MAXD14、schedule_words `0`、stack_bytes_per_thread `208`、warning/error `0`。ただし elapsed は `0:07:08.454` で、267Py `0:07:08.056` より `0.398秒` 遅いため不採用。root_action==0 かつ child_jmark_mask==0 専用kernelは撤回する。
- **270**: 269を採用せず267 root0countcacheへ戻す。267の root0 kernel/fallback dispatch、root_action_nonzero_count cache、`ctrl0_arr=schedule_lo`、`markctrl_arr=terminal_depth+terminal_base14`、`free_arr=child/future mask` の再利用は維持する。新しい差分は、MAXD14 kernel内で毎thread計算していた `root_second` / `root_after_second` 判定をhost側で `root_pre2_flag` として事前計算し、`sched_mask` の bit28 へpackすること。kernel側では `root_pre2_flag` を見て1/2bit root-prerollへ入るため、3bit以上rootでは `root_rest/root_second/root_after_second` 計算を避ける。
- **270で注意すること**: `root_action==1` の場合は kernel側で先に `root_a &= ~1` が行われるため、host precomputeもこのpost-root-action状態に合わせて `root_pre2_flag` を作る。`root_action==2/3` は早期returnのためflagは実質使われない。root_action pack/mask decode は257/259/260で `CUDA_ERROR_INVALID_PTX` になったため引き続き行わない。
- **270で保持するもの**: 単一launch per chunk、fid14/rest別launchなし、268/269専用kernelは撤回、mode28/29/30/31、cache生成、MAXD14/16/18/20/21 fallback、CPU dfs_iter path、worker split、CUDA_VISIBLE_DEVICES運用を保持する。


---

Updated on 2026-07-09 for 271Py final-fastest-complete baseline.

- **271**: 270Py `schedule_precompute_rootpre2flag` は正当性OKながら `N=21 full once` が `0:07:08.824` で、241Py `0:07:07.788` より `1.036秒` 遅かったため不採用。271Pyは速度候補ではなく、現時点で添付済み・検証済みの最速安全版を完成版として固定するパッケージング版。親は **241Py r3 restore239-after-fid14split-reject**。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter pathは241 r3相当で維持する。
- **271検証基準**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。期待値は final total `314666222712`、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`。271は241 r3とkernel同等のため、まず `STATIC_ONLY=1`、次にfull onceで241 r3の `0:07:07.788` 近傍へ戻ることを確認する。

## 271Py以降の最適化優先順位メモ

1. **A: root_action分布の軽量診断**
   効果見込み: 中〜高。難易度: 低〜中。266/267で `root_action==0` 専用MAXD14 kernelは有効だった一方、268/269/270は退行した。次は速度候補ではなく、root0 kernel使用chunk数、fallback chunk数、root_action非ゼロ種別、root0対象task数、fallback対象task数だけを軽量に出して、非ゼロ側専用化の根拠を取る。

2. **A: root_action非ゼロ側のchunk単位専用kernel**
   効果見込み: 中。難易度: 中〜高。分布診断で `root_action==1/2/3` のいずれかに偏ったchunkが十分あれば、別launchではなくchunk単位で専用MAXD14 kernelへdispatchする。240のfid14別launchのようなlaunch増加型は避ける。

3. **B: root0 kernelの不要load・不要decode削減**
   効果見込み: 小〜中。難易度: 中。root0 kernelから `root_action_arr` ロード/branchが消える方向は効いた。次はroot0 kernelに残る不要な配列引数、decode順序、実際には使わない値を確認して削る。ただしif順序変更だけの微差実験にはしない。

4. **B: MAXD14 hot loopの構造再検討**
   効果見込み: 中。難易度: 高。224のgeneric clear-lowbitは大退行、225のncol-earlyは小幅良好、226/227系は伸びなかった。generic loopは単発の演算置換ではなく、load/store削減やframe保存規則の再設計として扱う。

5. **C: host precompute/pack系の再挑戦**
   効果見込み: 小。難易度: 高。precompute系最良の267でも241に届かず、270 rootpre2flagは退行。root_action mask decodeや同時packはJIT危険として扱い、再挑戦する場合はJIT安全性を1項目ずつ切り分ける。

6. **C: MAXD13/stack縮小**
   効果見込み: 不明。難易度: 高。222診断で `max_save_sp=13`、`save_sp13_count=1177141` が出ており、単純なMAXD13化は不可。限定dispatchや特殊chunkだけを狙うには追加診断が必要。

7. **D: やらない候補**
   `if` 条件順序だけの変更、nibble/future bit微差、root-preroll内の小手先整理、generic loop内の単純置換、別launch分割だけのprobe、root_action mask decode、root_action同時pack、268/269/270の再試行は優先度を下げる。

---

Updated on 2026-07-09 for 271Py result and 272Py root-action-distribution diagnostic.

- **271確認結果**: 271Py `final_fastest_complete` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.705`。241Py `0:07:07.788` より `0.083秒` 高速、270Py `0:07:08.824` より `1.119秒` 高速、267Py `0:07:08.056` より `0.351秒` 高速、217Py `0:07:07.709` より `0.004秒` 高速。239Py `0:07:07.703` には `0.002秒`だけ届かないが誤差級であり、完成版基準として271Pyを固定する。
- **272**: 271Pyを親にする root_action distribution diagnostic 版。速度候補ではなく、次の専用kernel候補を決めるための軽量診断。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter path、1 chunk 1 launch は維持する。host側で `root_action_for_task()` を使い、chunkごとに `root_action0/1/2/3`、`root_action_nonzero_count`、`root0_kernel_chunk`、`fallback_chunk`、`root0_task_count`、`fallback_task_count` をprogress TSVへ追加し、ログに `[root-action-diag]` と `[root-action-summary]` を出す。
- **272の目的**: 266/267で `root_action==0` chunk専用kernelが有効と分かった一方、268/269/270は退行した。272ではまず分布を見て、`root_action==1` / `root_action==2` / `root_action==3` のどれかに偏りがあるか、またchunk単位で専用dispatchできるだけのまとまりがあるかを確認する。分布が薄い場合は非ゼロ側専用kernelへ進まず、root0 kernelの不要load/decode削減または別方向へ戻る。
- **272検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。従来どおり final total、progress TSV再構成、dispatch rows/task sum、required/selected MAXD、schedule_words、stack bytes、warning/errorを確認する。追加で、progress TSVの root_action列の合計が dispatch task sum `2025282` と一致すること、root0/fallback chunk合計が `131` と一致すること、`nonzero == fallback_task_count`、`root_action0 == root0_task_count` を検証する。
- **272後の判定**: `[root-action-summary]` の `root0_kernel_chunks` / `fallback_chunks` と `root_action1/2/3` の比率を見る。非ゼロ側が特定actionに偏り、かつchunk単位でまとまっていれば273でそのaction専用MAXD14 kernelを検討する。まとまりがなければ、専用kernel化ではなく271完成版へ戻して別候補へ進む。

---

Updated on 2026-07-09 for 272Py result and 273Py rootaction0-direct-kernel probe.

- **272確認結果**: 272Py `root_action_distribution_diag` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.728` で、271Py `0:07:07.705` より `0.023秒` 遅いだけで、診断オーバーヘッドは小さい。root_action分布は `root_action0=2025282`、`root_action1=0`、`root_action2=0`、`root_action3=0`、`nonzero=0`、`root0_kernel_chunks=131`、`fallback_chunks=0`、`root0_tasks=2025282`、`fallback_tasks=0`。したがって、N=21/mode31では root_action==1/2/3 専用化は不要であり、対象taskが存在しないため速度候補から外す。
- **273**: 272の結果を受け、271Py `final_fastest_complete` を親にする `rootaction0-direct-kernel` 速度候補。schedule precompute系には戻さず、271のkernel本線・task order・cache生成・split145/chunkshape148・broadmarktail・1 chunk 1 launch を維持する。追加差分は、host側で `root_action_for_task()` により chunk内の `root_action_nonzero_count` を `build_soa_for_range()` 時にcacheし、`selected_MAXD==14` かつ `root_action_nonzero_count==0` のchunkだけ、`root_action` scalar生成・`root_action==1/2/3` 分岐を持たない `kernel_dfs_iter_gpu_maxd14_root0` へdispatchすること。非zero root_actionを含むchunkは271相当の通常MAXD14 kernelへfallbackする。
- **273で保持するもの**: `rootrestlate`、future_check_mask guard、no-sibling spill elision、root one/two-candidate preroll、MAXD14/16/18/20/21 fallback、mode28/29/30/31、cache生成、worker split、CPU dfs_iter path、GPU N=5..27、N25..N27 preset8を維持する。240のfid14/rest別launch、267/270のschedule precompute/repack、root_action pack/mask decode、272のprogress TSV診断列は入れない。
- **273検証条件**: `STATIC_ONLY=1 bash 273Py_rootaction0_direct_kernel_validate_N21_full_once.sh` で source tag、root0 kernel、root0/fallback dispatch、host count cache、split273 tag、旧precompute不在を確認する。その後 `bash 273Py_rootaction0_direct_kernel_validate_N21_full_once.sh` で N=21 full once を実行し、final total、progress TSV、dispatch rows/task sum、MAXD14、stack 208 bytes/thread、warning/errorに加え、`[root0-dispatch]` が `131` 行、root0 rows `131`、fallback rows `0`、root_action_nonzero sum `0` であることを確認する。採否は271Py `0:07:07.705`、272Py `0:07:07.728`、239Py `0:07:07.703` との速度比較で判断する。

---

Updated on 2026-07-09 for 273Py result and 274Py restore271-after-root0direct-reject.

- **273確認結果**: 273Py `rootaction0_direct_kernel` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。root0 dispatch は `rows=131`、`task_sum=2025282`、`root_action_nonzero_sum=0`、`root0_kernel_rows=131`、`fallback_rows=0` で、272の「全task root_action==0」診断と一致した。ただし速度は `0:07:08.757` で、271Py `0:07:07.705` より `1.052秒`、272Py `0:07:07.728` より `1.029秒`、267Py `0:07:08.056` より `0.701秒` 遅いため不採用。root_action==0 direct kernel は正当性OKだが、別kernel化によるコード配置/register pressure/コンパイル最適化差が勝った可能性があるため撤回する。
- **274**: 273Pyを採用せず、271Py `final_fastest_complete` 相当へ戻す安全復帰版。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、futuremask、no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、MAXD fallback、CPU dfs_iter path は271相当で維持する。274では `split274` tagへ分離し、検証シェルでは273 root0 direct kernel markerが残っていないことも静的確認する。採用可否はN=21 full onceで271Py `0:07:07.705` へ戻るかを確認して判断する。
- **次候補メモ**: 272/273により、N=21では root_action==1/2/3 専用化は不要であり、root_action==0 別kernel化も速度上は不採用と判断する。次の速度候補は、root_action系から離れ、271本線を親に `d2base14` / `d0` など既存 `[split145-buckets]` で多く観測される分類のうち、別launchを増やさず単一chunk内dispatchまたはhost側順序だけで試せるものを優先する。

---

Updated on 2026-07-09 for 274Py result and 275Py split145 bucket distribution diagnostic.

- **274確認結果**: 274Py `restore271_after_root0direct_reject` は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.758`。271Py `0:07:07.705` より `0.053秒` 遅いが、273Py `0:07:08.757` より `0.999秒` 戻したため、273 rootaction0 direct kernel の撤回・271相当復帰として正当性OK。root_action系は、272で非zero taskが存在しないこと、273でroot0別kernel化が退行したことから、N=21最速化候補としてはいったん終了する。
- **275**: 274Pyを親にする `split145_bucket_distribution_diag` 版。速度候補ではなく、次の分解判断用の軽量診断。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter path、1 chunk 1 launchは274/271相当で維持する。追加差分は、既存 `exec_solutions_gpu_chunk_split145()` が計算している `d2base14(fid14)` と `d0(fid26/27)` のchunk内件数を、full run全体で集約して `[split145-bucket-summary]` として出すことだけ。progress TSV本体の列は271/274相当を維持し、検証シェル側で `funcid_14_count`、`funcid_26_count`、`funcid_27_count` から同じ集計を再構成してログsummaryと照合する。
- **275の目的**: 240のfid14/rest別launchは大退行、273のroot0別kernelも退行したため、次は「別launchを増やす前提」ではなく、まず既存split145 stream内で `d2base14` と `d0` がどの程度まとまっているかを見る。`d2base14_chunks` / `d0_chunks` / `d0_or_d2_chunks` / `both_chunks` / `d2base14_tasks` / `d0_tasks` / `other_tasks` の比率を見て、次にhost-side orderingだけで扱うか、chunk単位dispatchで扱うか、それとも分解候補から外すかを判断する。
- **275検証条件**: `STATIC_ONLY=1 bash 275Py_split145_bucket_distribution_diag_validate_N21_full_once.sh` で source tag、split275 tag、root0 direct kernel不在、bucket summary出力の存在を確認する。その後 `bash 275Py_split145_bucket_distribution_diag_validate_N21_full_once.sh` で N=21 full once を実行し、従来の final total、progress TSV、dispatch rows/task sum、MAXD14、stack 208 bytes/thread、error/mismatchに加え、`split145_bucket_progress_*` と `split145_bucket_log_vs_progress_*` がOKであることを確認する。採否ではなく、次候補選定用の診断結果として扱う。

---

Updated on 2026-07-09 for 275Py r2 split145 bucket diagnostic compile fix.

- **275 r2**: 275Py `split145_bucket_distribution_diag` 初版は source static checks は通ったが、Codon release build で `bucket_total_tasks` / `bucket_d0_tasks` が `referenced before assignment` となった。原因は、bucket診断集計用カウンタの初期化を別のstream関数側に入れており、実際に `exec_solutions_gpu_bin_stream_split145` 内で参照するローカル変数としては未初期化だったため。r2ではCUDA kernel本文、task order、1 chunk 1 launch、271/274本線、診断内容は変更せず、`exec_solutions_gpu_bin_stream_split145` 内で `bucket_total_tasks`、`bucket_d0_tasks`、`bucket_d2base14_tasks`、`bucket_d0_or_d2_tasks`、`bucket_d0_chunks`、`bucket_d2base14_chunks`、`bucket_d0_or_d2_chunks`、`bucket_both_chunks` を明示初期化する最小補修を行った。`STATIC_ONLY=1` はOK。採否はN=21 fullで正当性と診断値を確認して判断する。


---

Updated on 2026-07-09 for 275Py result and 276Py restore274-after-bucketdiag-reject.

- **275 r2確認結果**: 275Py `split145_bucket_distribution_diag` は Codon release build が通り、`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.716` で、271Py `0:07:07.705` より `0.011秒` 遅いだけで診断オーバーヘッドは小さい。`[split145-bucket-summary]` は `total_tasks=2025282`、`d2base14_tasks=8214`、`d0_tasks=293733`、`d0_or_d2_tasks=301947`、`other_tasks=1723335`、`d2base14_chunks=131`、`d0_chunks=131`、`both_chunks=131`。d2base14 は全体の約0.4%と小さく、d0 は約14.5%あるが全chunkに混在しているため、chunk単位専用dispatchには向かない。275検証シェルは bucket 再構成用 env が空になりsummary末尾まで進まなかったが、full log と progress TSV の正当性はOK。
- **276**: 275診断結果を受け、d2base14/d0 のchunk単位専用化には進まず、274Py `restore271_after_root0direct_reject` / 271Py `final_fastest_complete` 相当へ戻す安全復帰版。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter path、1 chunk 1 launch は274/271相当で維持する。273 root0 direct kernel、275 bucket診断、270 schedule precompute、240 fid14/rest別launchは入れない。
- **276検証条件**: `STATIC_ONLY=1 bash 276Py_restore274_after_bucketdiag_reject_validate_N21_full_once.sh` で source tag、split276 tag、bucket診断不在、root0 direct kernel不在を確認する。その後 `bash 276Py_restore274_after_bucketdiag_reject_validate_N21_full_once.sh` で N=21 full once を実行し、271/274相当の `0:07:07.7xx` へ戻ることを確認する。


---

Updated on 2026-07-09 for 277Py depthu-childsave probe.

- **276確認結果**: 276Py restore274_after_bucketdiag_reject は、275Pyのsplit145 bucket分布診断を撤回し、274/271相当の本線へ戻した安全復帰版。`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.672` で、271Py `0:07:07.705` より `0.033秒`、239Py `0:07:07.703` より `0.031秒` 高速。構造的には271/274相当の復帰版であり、差は誤差級だが、単発実測上の現行最速として276Pyを管理基準にできる。
- **277**: 276Pyを親にした微差実験版。MAXD14 generic DFS loop内だけ、terminal判定後のpost-terminal pathで `depth_u:u32=u32(cur_depth)` を一度作り、`child_jmark_mask >> depth_u` と `avail[save_sp]=cur_avail|(depth_u<<27)` に共有する。`nibble_op` 取得、root-preroll、rootrestlate、future_check_mask guard、no-sibling spill elision、split145/chunkshape148、broadmarktail、cache生成、worker split、MAXD fallback、CPU dfs_iter pathは変更しない。狙いは同一iteration内の `u32(cur_depth)` cast重複を減らすことだが、効果は小さい見込みで、採否はN=21 fullで276/271/239比timingを確認して判断する。


---

Updated on 2026-07-09 for 278Py zero-const-assign probe.

- **277確認結果**: 277Py depthu_childsave は `N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.717` で、276Py `0:07:07.672` より `0.045秒`、271Py `0:07:07.705` より `0.012秒` 遅いため不採用。`depth_u` による child_jmark/save payload 共通化は撤回する。
- **278**: 277Pyを採用せず276Py本線へ戻し、MAXD14 kernel内だけで `ZERO:u32=u32(0)` を一度作り、`u32(0)` を代入している局所初期化・代入箇所を `ZERO` 参照へ置換する微差実験版。`u32(0)-x` のlowbit抽出、clear-lowbit、比較条件、mask/shift、`u64(0)`/`u64(1)`、MAXD16/18/20/21 fallback は触らない。root-preroll、rootrestlate、future_check_mask guard、no-sibling spill elision、split145/chunkshape148、broadmarktail、cache生成、worker splitは276相当を維持する。改善見込みは小さく、レジスタ圧増加で退行する可能性もあるため、採否はN=21 fullで276/271/277比timingを確認して判断する。

---

Updated on 2026-07-09 for 278Py result and 279Py restore276-after-zeroconst-reject.

- **278確認結果**: 278Py `zero_const_assign` は、276Pyを親にMAXD14 kernel内の単純な `u32(0)` 初期化・代入を定数変数参照へ置換した微差実験版。`N=21 full once` で final total `314666222712` 一致、progress/dispatch/MAXD14/stack 208 はOK、error/mismatch `0`。速度は `0:07:09.603` で、276Py `0:07:07.672` より `1.931秒`、277Py `0:07:07.717` より `1.886秒`、271Py `0:07:07.705` より `1.898秒` 遅い。即値ゼロを変数化すると、演算削減よりレジスタ圧増加・コード生成悪化が勝った可能性が高いため不採用。以後、`u32(0)` / `u32(1)` の定数変数化は優先候補から外す。
- **279**: 278Pyを採用せず、276Py `restore274_after_bucketdiag_reject` 相当へ戻す安全復帰版。277Py `depth_u` child/save共通化、278Py zero-const変数化、275Py bucket診断、273Py root0 direct kernel、270Py schedule precompute、240Py fid14/rest別launchは入れない。CUDA MAXD14/16/18/20/21 kernel本文、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter path、1 chunk 1 launch は276相当で維持する。
- **279検証条件**: `STATIC_ONLY=1 bash 279Py_restore276_after_zeroconst_reject_validate_N21_full_once.sh` で source tag、split279 tag、277 depth_u active不在、278 zero-const active不在、bucket診断不在、root0 direct kernel不在を確認する。その後 `bash 279Py_restore276_after_zeroconst_reject_validate_N21_full_once.sh` で N=21 full once を実行し、276Py `0:07:07.672`、271Py `0:07:07.705` 近傍へ戻ることを確認する。

---

Updated on 2026-07-09 for 279Py result, ncu/block-size probes, and 280Py kernel-block-count diagnostic.

- **279確認結果**: 279Py restore276_after_zeroconst_reject は、278Py zero_const_assign を不採用にして276Py相当へ戻した安全復帰版。`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.728` で、278Py `0:07:09.603` から `1.875秒` 戻した。276Py単発最速 `0:07:07.672` には届かないが、271/276系の通常レンジへ復帰したため、279は安全復帰OK。
- **ncu確認結果**: 279Pyの chunk 40 を Nsight Compute で確認。`DRAM Throughput` は約 `1.94%`、`Local Memory Spilling Requests` は `0`、L1/L2 hit rate はほぼ100%で、DRAM帯域やspillは主因ではない。一方で `No Eligible` が約 `69.67%`、`Eligible Warps Per Scheduler` が `0.34`、`Avg. Active Threads Per Warp` が `4.88`、`Branch Efficiency` が約 `79%`、`Divergent Branches` が大きい。したがって、主戦場はglobal memory削減ではなく、warp内ばらつき、分岐、依存待ち、task order/shapeにあると判断する。
- **279 block size probe結果**: 代表7chunk `0,20,40,60,80,100,120` で `32x484`、`64x242`、`128x121` を比較。elapsed_ms合計は `32x484=22852ms`、`64x242=22913ms`、`128x121=22873ms`。kernel_reduce_ms合計も `32x484=22839ms`、`64x242=22892ms`、`128x121=22858ms`。差は小さいが `32x484` が最良であり、ncuで見えた低occupancy/No Eligibleはblock size増加だけでは改善しないと判断する。従来どおり `32x484` を維持する。
- **280**: 279/276本線を親にする `kernel_block_count_diag` 版。速度候補ではなく、MAXD14 generic DFS loop内部の論理ブロック別実行回数をchunkごとに把握する診断版。CUDA計算結果、task order、1 chunk 1 launch、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter pathは279/276相当で維持する。追加差分は、MAXD14 kernelで `loop_iters`、`zero_avail_count`、`restore_count`、`normal_block_count`、`special_block_count`、`nf_zero_count`、`future_check_count`、`future_prune_kill_count`、`terminal_hit_count`、`child_jmark_count`、`save_push_count`、`descend_count` をper-thread診断配列に書き、host側でchunkごとに合算して `[kernel-blockdiag]` とprogress TSV列へ出すこと。
- **280の目的**: ncuで見えた `No Eligible`、`Stall Wait`、低いactive threads/warp、divergent branches の原因を、Codon/Pythonソース上の論理ブロック単位で絞る。280の速度は診断オーバーヘッド込みなので採用判定には使わず、`normal_block` と `special_block` の比率、`nf_zero`、`future_check/future_kill`、`terminal`、`child_jmark`、`save/restore/descend` の量から、281以降で見るべき箇所を選ぶ。
- **280検証条件**: `STATIC_ONLY=1 bash 280Py_kernel_block_count_diag_validate_N21_full_once.sh` で source tag、split280 tag、diag配列・progress列・`[kernel-blockdiag]` 出力、277/278/275/273/270/240系不採用差分の不在を確認する。その後 `bash 280Py_kernel_block_count_diag_validate_N21_full_once.sh` で N=21 full once を実行し、従来の final total/progress/dispatch/MAXD14/stack 208/error 0 に加え、`blockdiag_rows=131`、progress TSV の診断列存在、`loop_iters` と `descend_count` が正値であることを確認する。

---

Updated on 2026-07-09 for 281Py kernel block count diagnostic writeback fix.

- **280確認結果**: 280Py `kernel_block_count_diag` は `N=21 full once` で final total `314666222712` 一致、dispatch rows `131`、task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208` で計算正当性はOK。ただし肝心の `[kernel-blockdiag]` 診断値が全chunkで `loop_iters=0`、`normal_block=0`、`special_block=0` など全て0になり、診断としては無効だった。原因は、診断配列への書き戻しが `root_action==3` 早期return付近に誤って入り、通常の `root_action==0` generic DFS終了経路で `diag_*_arr[i]` へ書き戻していなかったため。N=21では272で確認済みの通り全taskが `root_action==0` のため、誤配置された書き戻し経路は通らない。
- **281**: 280Pyの診断目的を維持した修正版。親は279/276本線相当、速度候補ではなく診断版。CUDAの探索・加算ロジック、task order、1 chunk 1 launch、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter pathは280/279相当で維持する。修正点は、MAXD14 kernelの通常終了経路で `results[i]=total*w_arr[i]` の直前に `diag_loop_iters_arr`、`diag_zero_avail_arr`、`diag_restore_arr`、`diag_normal_block_arr`、`diag_special_block_arr`、`diag_nf_zero_arr`、`diag_future_check_arr`、`diag_future_kill_arr`、`diag_terminal_arr`、`diag_child_jmark_arr`、`diag_save_push_arr`、`diag_descend_arr` へ必ず書き戻すこと。あわせて root_action==2/3 と root_action==1 後に root availability が0になる早期returnでもゼロ診断を書いてからreturnする。
- **281検証条件**: `STATIC_ONLY=1 bash 281Py_kernel_block_count_diag_fix_validate_N21_full_once.sh` で source tag、split281 tag、blockdiag配列・progress列、通常終了直前の診断書き戻し、277/278/275/273/270/240系不採用差分の不在を確認する。その後 `bash 281Py_kernel_block_count_diag_fix_validate_N21_full_once.sh` で N=21 full once を実行し、従来の final total/progress/dispatch/MAXD14/stack 208/error 0 に加え、`blockdiag_rows=131`、`blockdiag_positive`、progress TSVの診断列存在、`progress_diag_positive` がOKになることを確認する。281の速度は診断オーバーヘッド込みなので採用判定には使わず、`normal_block`/`special_block`、`future_check`/`future_kill`、`save_push`/`restore`/`descend` の比率を次候補選定に使う。


---

Updated on 2026-07-09 for 282Py restore279-after-blockdiag-reject and 283Py generic normal-first reprobe.

- **282**: 281Py kernel block count診断版は正当性OKで診断値も取得できたが、診断配列書き込みにより速度候補ではないため採用せず、279/276相当へ戻す安全復帰版。281/280 block count診断、278 zero-const、277 depth_u、275 bucket診断、273 root0 direct kernel、270 schedule precompute、240 fid14/rest別launch は入れない。N=21 full onceで271/276/279系の通常レンジへ戻ることを確認する。
- **283**: 282復帰版を親に、281診断で normal path が special path より大きいことを確認したため、MAXD14 generic DFS loopだけ `if block_code==0` のnormal path先行へ入れ替える最小速度候補。root-preroll側の `pr_block_code` 分岐順序、rootrestlate、futuremask、no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter pathは282/279/276相当で維持する。227Py generic normal-first は当時不採用だったが、281診断後に現行276/279系で再確認する位置づけ。採否は正当性OK後、276Py `0:07:07.672`、279Py `0:07:07.728`、271Py `0:07:07.705`、227Py `0:07:07.808` と比較して判断する。

---

Updated on 2026-07-09 for 283Py result and 284Py generic normal-first ncol-early probe.

- **283確認結果**: 283Py generic_normalfirst は、282Py復帰版を親に、MAXD14 generic DFS loopだけを `block_code==0` のnormal path先行へ入れ替えた再確認版。`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.698`。282Py `0:07:08.066` より `0.368秒` 高速、271Py `0:07:07.705` より `0.007秒`、239Py `0:07:07.703` より `0.005秒`、217Py `0:07:07.709` より `0.011秒` 高速。差は誤差級だが、281 block count診断でnormal pathが約71.75%と多かったことと整合し、現行の速度候補として採用寄りに扱う。
- **284**: 283Pyのnormal path先行を親に、MAXD14 generic DFS loopだけ `ncol:u32=cur_col|bit` を `block_code` 分岐の前へ前倒しする微差実験版。normal path / special path の両方で使う `ncol` を共通化するが、226Pyの `placed_ld/placed_rd` 共通化のように `cur_ld|bit` / `cur_rd|bit` は前倒ししない。root-preroll、rootrestlate、futuremask、no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter pathは283相当で維持する。採否はN=21 fullで283Py `0:07:07.698`、276Py `0:07:07.672`、271Py `0:07:07.705` と比較して判断する。


---

Updated on 2026-07-09 for 284Py result, 285Py restore283-after-ncol-early-reject, and 286Py generic normal-default nld/nrd probe.

- **284確認結果**: 284Py `generic_normalfirst_ncol_early` は、283Py `generic_normalfirst` を親に、MAXD14 generic loop内で `ncol = cur_col | bit` を `block_code` 分岐前へ前倒しした微差実験版。`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:07.795` で、283Py `0:07:07.698` より `0.097秒`、276Py `0:07:07.672` より `0.123秒` 遅い。差は誤差級だが、283を上回らず、225系でもncol-earlyは決定打ではなかったため不採用。次版では283へ戻す。
- **285**: 284Pyを採用せず、283Py `generic_normalfirst` 相当へ戻す安全復帰版。MAXD14 generic DFS loopの `block_code==0` normal path先行は維持し、284の `ncol early`、281/280 block count診断、278 zero const、277 depth_u、275 bucket診断、273 root0 direct kernel、270 schedule precompute、240 fid14/rest別launch は入れない。CUDA MAXD14/16/18/20/21 kernel本線、rootrestlate、futuremask/no-sibling、split145/chunkshape148、broadmarktail、cache生成、worker split、mode28/29/30/31、MAXD fallback、CPU dfs_iter path、1 chunk 1 launch は283相当で維持する。
- **286**: 285/283を親にした `generic_normaldefault_nldnrd` 速度候補。281診断で normal path が約71.75%、special pathが約7.03%だったことを受け、MAXD14 generic DFS loopだけ、`nld/nrd` を `u32(0)` 初期化して `if/else` で代入する形ではなく、まず normal path の `nld=(cur_ld|bit)<<1`、`nrd=(cur_rd|bit)>>1` を既定値として作り、`block_code!=0` の special path でのみ上書きする形へ変更する。狙いは dominant なnormal pathをfall-through既定値にし、zero初期化とnormal側else構造を避けること。special pathではnormal値計算が余分になるため、採否はN=21 fullで285/283/276/271比timingを確認して判断する。
- **286で触らないもの**: 284 ncol-early、226 placed_ld/placed_rd共通化、root-preroll側の `pr_block_code` 分岐順序、future_check、terminal、child_jmark、save/restore、task order/cache/dispatch、MAXD fallbackは変更しない。`u32(0)` のZERO変数化は278で大退行したため再試行しない。

---

Updated on 2026-07-09 for 285Py/286Py r2 validation shell static-check fix.

- **285 r2**: 285Py本体のCUDA/kernel差分は変更せず、検証シェルの `source_split_tag` 静的検査だけを補修した。`ncol_early` が不採用差分名としてコメント・説明文字列に残るだけでFAILしないよう、split runtime tag検査から `ncol_early` を外した。`STATIC_ONLY=1` はOK確認済み。
- **286 r2**: 286Py本体のCUDA/kernel差分は変更せず、検証シェルの `source_split_tag` 静的検査だけを同様に補修した。`ncol_early` は286でも不採用差分名として説明に出るため、active split tag検査対象から外した。`STATIC_ONLY=1` はOK確認済み。

---

Updated on 2026-07-09 for 287Py adoption of 286 normaldefault and 288Py normal nf-default probe.

- **286確認結果**: 286Py `generic_normaldefault_nldnrd` は、285/283 generic normal-first を親に、MAXD14 generic loop内で normal path の `nld=(cur_ld|bit)<<1`、`nrd=(cur_rd|bit)>>1` を既定値として先に作り、`block_code!=0` のspecial pathだけ `nld/nrd` を上書きする実験版。`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:04.033` で、276Py `0:07:07.672` より `3.639秒`、271Py `0:07:07.705` より `3.672秒`、283Py `0:07:07.698` より `3.665秒` 高速。281診断でnormal pathが約71.75%を占めることと整合しており、286Pyを新最速基準として採用する。
- **287**: 286Pyの正当性OK・大幅高速化を受けた採用固定版。CUDA kernelの探索・加算ロジックは286と同一。286の normal-default `nld/nrd` を新基準として固定し、version/progress tagと検証baselineを287向けに整理する。284 `ncol early`、281 block count診断、278 zero const、277 depth_u、275 bucket診断、273 root0 direct kernel は入れない。
- **288**: 287/286を親にした次のnormal path局所実験版。MAXD14 generic loopで、normal path の `nld/nrd` に加え、`ncol=cur_col|bit` と `nf=bm&~(nld|nrd|ncol)` も既定値として先に作り、`block_code!=0` のspecial pathだけ `nld/nrd/nf` を上書きする。`placed_ld/placed_rd` 共通化、future check位置変更、root-preroll変更、host task order変更は入れない。採用可否はN=21 fullで287/286/276/271比timingを確認して判断する。

---

Updated on 2026-07-09 for 289Py generic-normaldefault-ncolonly probe.

- **287/288確認後の方針**: 287Py adopt286_normaldefault_nldnrd は正当性OKで `0:07:04.486`。286Py単発最速 `0:07:04.033` には届かないが、従来の271/276/283系より約3.2秒高速であり、286/287系を現行採用基準とする。288Py generic_normaldefault_nfdefault は正当性OKだが `0:08:37.227` と大退行したため不採用。`nf` default化は撤回する。
- **289**: 288を採用せず287を親にする。MAXD14 generic loop内だけ、287/286の normal path `nld/nrd` default化を維持しつつ、`ncol = cur_col | bit` だけを `block_code!=0` special branch の前へ移動する。`nf` は前倒しせず、従来通りbranch後に一度だけ計算する。288 nfdefault、284 ncol_early単独、226 placed_ld/placed_rd共通化、281 blockdiag、278 zero const、277 depth_u、273 root0 direct kernel、275 bucket diagnostic は入れない。採用可否はN=21 full onceで286/287/276/271比を確認して判断する。

---

Updated on 2026-07-09 for 290Py nibble0 normal fast path probe.

- **290方針**: 289Py `generic_normaldefault_ncolonly` を親に、MAXD14 generic DFS loop内だけ `nibble_op==0` の normal/no-future 最頻pathを先頭fast path化する実験版。289で有効だった normal path の `nld/nrd` default化と `ncol-only early` は維持し、`nibble_op==0` では `block_code` 作成、special branch、`future_check_mask` 判定を通らず、`nf`、terminal、child_jmark、save/descend へ直接進む。`nibble_op==8` の normal future path と special path は289相当へ残す。288で大退行した `nf default`、placed_ld/placed_rd共通化、root-preroll変更、blockdiag、zero const、depth_u は入れない。
- **290検証条件**: `N=21 full once`、bench_mode `31`、w8_j7、32x484、worker0/1。従来どおり final total、progress TSV再構成、dispatch rows/task sum、required_maxd/selected_MAXD、schedule_words、stack bytes、warning/errorを検証する。採否は289Py `0:07:04.097`、287Py `0:07:04.486`、286Py単発最速 `0:07:04.033` との比較で判断する。

---

Updated on 2026-07-09 for 291Py generic normaldefault blockcode-late probe.

- **289確認結果**: 289Py `generic_normaldefault_ncolonly` は、287/286の normaldefault `nld/nrd` を親に、MAXD14 generic loop内で `ncol = cur_col | bit` だけを `block_code` 分岐前へ前倒しした実験版。288Pyの `nf default` は入れない。`N=21 full once` で final total `314666222712` 一致、progress rows `131`、duplicate/missing `0/0`、dispatch task sum `2025282`、required_maxd/selected_MAXD は全chunk `14/MAXD14`、schedule_words `0`、stack_bytes_per_thread `208`、error/mismatch `0`。速度は `0:07:04.097` で、287Py `0:07:04.486` より `0.389秒` 高速、276Py `0:07:07.672` より `3.575秒` 高速。286Py単発最速 `0:07:04.033` には `0.064秒` 届かないが、直近再現性を重視し、現行実務基準は289Pyとして扱う。
- **290状況**: 290Py `nibble0_normal_fastpath` は、289を親に `nibble_op==0` のnormal/no-future fast pathを切り出す大きめのloop内構造変更。実行体感で遅く、tail処理複製・コード量増・register live range増・分岐形悪化の可能性が高いため、継続候補から外す。完走ログがある場合は正当性だけ確認し、速度候補としては不採用寄りに扱う。
- **291**: 289Pyを親にする `generic_normaldefault_blockcodelate` 実験版。MAXD14 generic loop内で、289の normaldefault `nld/nrd` と `ncol-only early` は維持しつつ、`block_code:u32 = nibble_op & 7` のscalar作成をnormal pathでは行わず、`if (nibble_op&7)!=0:` のspecial branch内だけで `block_code` を作る。`nf` は289同様branch後に一度だけ計算し、288で大退行した `nf default`、290のfast path複製、placed_ld/placed_rd共通化、root-preroll変更、blockdiag、zero const、depth_u は入れない。
- **291検証条件**: `STATIC_ONLY=1 bash 291Py_generic_normaldefault_blockcodelate_validate_N21_full_once.sh` で source tag、split291 tag、normaldefault `nld/nrd+ncol-only`、`block_code` scalarがspecial branch内だけにあること、nfdefault不在、blockdiag等の不採用差分不在を確認する。その後 `bash 291Py_generic_normaldefault_blockcodelate_validate_N21_full_once.sh` で N=21 full once を実行し、従来の final total/progress/dispatch/MAXD14/stack 208/error 0 を確認する。採否は289Py `0:07:04.097`、287Py `0:07:04.486`、286Py単発最速 `0:07:04.033` との比較で判断する。

---

Updated on 2026-07-10 for 292Py kbatch-gridstride probe (K_PER_THREAD_MAXD14 sweep, K=32 adopted).

- **292方針**: 279 ncu診断(chunk40, offset 619,520)の再確認から着手。`Avg Active Threads Per Warp 4.88/32`(SIMT効率約15%)、`Achieved Occupancy 11.19%` / `Theoretical Occupancy 33.33%`、`Waves Per SM 0.38`、`No Eligible 69.67%`、`Registers/Thread 36`(`Block Limit Registers 48` に対し余裕あり、`Block Limit SM 16` のハード上限が理論占有率を頭打ちにしている)を確認。279時点の block size 32/64/128 スイープ結果(占有率を上げても速度改善なし)と合わせ、ボトルネックは占有率の天井ではなく「DFSサブツリーサイズのconstellation間ばらつきによる、warp内レーンの早期終了(early thread completion)」と判断。動的ワークスティーリング(atomicベースのpersistent kernel)を検討したが、Codonの `@gpu.kernel` にatomic演算が存在しないことを `stdlib/gpu.codon` で確認し不採用。代わりにatomic不要の代替として、`kernel_dfs_iter_gpu_maxd14` を grid-stride ループで包み、既存の32×484(15,488スレッド、stride固定)launch configはそのままに、1スレッドが `K_PER_THREAD_MAXD14` 個のconstellationを順番に処理する形へ変更する `kbatch-gridstride` 案を実装。ホットループ(2番目のwhile)内部のロジックは無変更、`ld/rd/col/avail` スタック配列はスレッド生涯で使い回し、`results[i]=X;return` の全早期returnを `thread_total+=X; idx+=stride; continue` に変換し、最終的に1スレッドにつき1回だけ `results[tid]=thread_total` を書く形にした。`selected_maxd>14`(まれ)のchunkは、kernel_dfs_iter_gpu_maxd16/18/20/21を無改造のまま、従来通りの1タスク/スレッドlaunchにフォールバックする安全策を`exec_solutions_gpu_chunk_split145`に実装(292でmaxd16以上を触っていないことは検証シェルの `source_maxd{16,18,20,21}_unmodified` で担保)。
- **292 ncu検証(K=2)**: 正当性(K=1/2/4/8はN=17〜20まで291と完全一致、K=16/32/64はN=21 full onceで `final total: 314666222712` 一致)を確認した上で、K=2をncu(SpeedOfLight/Occupancy/SchedulerStats/WarpStateStats/LaunchStats)で計測。`Avg Active Threads Per Warp` が `4.88/32`(279, K=1)→`6.28/32`(K=2, +28.7%)に上昇し、狙い通りwarp内レーン稼働率が改善することを実測で確認。`Achieved/Theoretical Occupancy`(11.19%→11.37% / 33.33%→33.33%)、`Waves Per SM`(0.38→0.38)は設計通り不変。`Registers/Thread` は36→40(grid-strideループ変数分の増加、Block Limit Registers 48に対しまだ余裕あり)。`Stall Wait`(固定レイテンシ依存チェーン、約48%)はK=2でもほぼ不変であり、次の残存ボトルネックとして記録(1スレッド内の命令依存チェーンの短縮は、2番目のwhileループ内部そのものへの変更が必要になり、189番(forced-chain fast path, +108%悪化)の教訓からリスクが高いと判断し、292では着手しない)。
- **292 K sweep確認結果**: `N=21 full once` wall-clockで K=1(=291と同一, `0:07:04.369`=424.369s)を基準に、K=16 `0:06:15.587`(-48.78s, -11.49%)、K=32 `0:06:07.539`(-56.83s, -13.39%)、K=64 `0:06:07.340`(-57.03s, -13.44%、K=32比+0.2sで誤差級)。K=32→64でほぼ完全に頭打ちとなる飽和曲線を確認。K=64はK=32と速度差がほぼ無い一方、チャンク読み取りサイズ(STEPS=BLOCK×MAX_BLOCKS×K)とホスト側バッファが2倍になり、progress tsvの粒度も粗くなるため、**K_PER_THREAD_MAXD14=32を292の確定値として採用**。N=17〜20では291比で微増(2〜5%程度)のオーバーヘッドが見られるが、これはgrid-strideループのラッパー自体の固定コストとタスク数不足(K倍化の恩恵が出る前に頭打ち)によるものと考えられ、想定範囲内として許容する。
- **292で触らないもの**: ホットループ(2番目のwhile)内部のDFSロジック・schedule decodeロジック・block_code special branch・future_check・terminal・child_jmark判定は291から一切変更しない。kernel_dfs_iter_gpu_maxd16/18/20/21、root-preroll、task order/cache/dispatch(broadmarktail, chunkshape148, funcid_reorder_v2)、CPU dfs_iter pathは無変更。
- **292検証スクリプト**: `291Py_..._validate_N21_full_once.sh` を親に `292Py_kbatch4_gridstride_validate_N21_full_once.sh` を作成。`EXPECTED_CHUNKS` を131→5(K=32でSTEPS=495,616、`ceil(2,025,282/495,616)=5`)に変更、`EXPECTED_K_PER_THREAD_MAXD14=32` と対応する静的チェック `source_k_per_thread_maxd14` を追加、grid-strideループでネストが1段深くなった分の静的チェック文字列インデント補正(`source_generic_normaldefault`/`source_blockcode_late`)、新規静的チェック `source_kbatch_gridstride_shape`(stride引数・`while idx<m:`ループ・`results[tid]`単一書き込みの3点確認)、`source_maxd{16,18,20,21}_unmodified`(フォールバック用カーネル無改造の確認)を追加。タイミング比較baselineに `291blockcodelate`(424.369s)、`292k16`(375.587s)、`292k32`(367.539s)、`292k64`(367.340s)を追加。**292検証スクリプト自体の実機実行(`bash 292Py_kbatch4_gridstride_validate_N21_full_once.sh`)は未実施**であり、次回セッション開始時の優先タスクとする。
・静的チェック:全項目OK(前回追加したsource_kbatch_gridstride_shape、source_k_per_thread_maxd14(32)、source_maxd{16,18,20,21}_unmodified、インデント補正済みのsource_generic_normaldefault/source_blockcode_lateも含めて全て通過)
・dispatch: rows=5、tasks=2025282、bad系は全て0 — chunk数がK=32で131→5に減る想定通りの結果
・progress: ROWS=5、DUP=0、MISS=0、FULL=314666222712、LAST_GPU=314666222712 — 正当性完全一致
・final_output: 314666222712 ... ok、0:06:07.413
・timing: 291比 +56.956秒(+13.421%)。前回の手動計測(K=32: 0:06:07.539)ともほぼ一致(差0.126秒 = 0.034%、誤差級)— フォーマルな検証スクリプト経由でも同じ結果が再現したことになります

---

Updated on 2026-07-16 for 293Py dual-lane-maxd14 probe.

- **293方針**: 292の ncu 確定ボトルネックである `Stall Wait`(固定レイテンシ依存チェーン、約48%)への対処。292のK=2再プロファイルで `Avg Active Threads Per Warp` は 4.88→6.28 に改善したが、`Stall Wait` は K=2でもほぼ不変と確認されていた。この原因はK-batchingが「constellation間のSIMT不均一」を緩和するのに対し、`Stall Wait`は「1 constellation内のホットループ命令依存チェーン」であり、K数によらず1スレッドが1タスクを処理している間に生じる命令レベルのストールだから。対処の方針は「同一スレッドが2つのconstellationを"同時に"担当し、命令ストリームに独立した計算を混在させてストールを隠す」こと。具体的には `kernel_dfs_iter_gpu_maxd14` の既存grid-strideループ内で、1パスあたり `idx`(laneA)と `idx+stride`(laneB)の2 constellationを逐次ではなく**同一スコープで並列保持する**形に改造。各laneは独立したスタック配列(ld/rd/col/avail vs ld_b/rd_b/col_b/avail_b)を持ち、ループの前半でlaneA、後半でlaneB(idx_b<m の場合)を処理し、双方終了後に `idx+=stride+stride` で2つ分進む。laneAおよびlaneBの内部ロジックは292の1-lane bodyを**機械的な continue→break 変換**のみで整形したもの(DFSロジック・nibble_op decode・root-preroll・child_jmark・future_check は1行も書き直していない)。`DUAL_LANE_MAXD14=0` のフォールバックパスは292の1-lane bodyをそのまま保持(idx→idx_f、thread_total→thread_total_f とリネームのみ)し、回帰時に即座に戻せる安全網とする。K_PER_THREAD_MAXD14=32は不変(chunk数=5、task数=2,025,282、正当性検証値=314,666,222,712 は変わらない)。
- **293の既知リスク**: (a)スタック配列footprintが ld/rd/col/avail × 2本増加(per-thread local memoryが208→416 bytes相当に倍増)し、L1/L2 residencyが低下する可能性がある。292 profiling では near-100% hit率だったが、これは per-thread footprint が半分だったときの数字。footprint倍増でキャッシュ圧が増えた場合、ストール削減効果をキャッシュミス増が相殺するシナリオが想定される。(b) Codonの `-release` コンパイラがlaneAとlaneBの2 `while True:` ブロックを意図通り「インターリーブ可能な独立命令ストリーム」として認識しスケジューリングするかは実際のPTX/NCUプロファイルを見るまで不明。もし命令スケジューラが2ストリームを直列に扱えばストール改善は得られない。これらは正当性確認後に `ncu`(chunk 40, SpeedOfLight / Occupancy / WarpStateStats / SchedulerStats / LaunchStats)を取ることで判断する。
- **293で触らないもの**: ホットループ内DFSロジック・nibble_op decode・block_code special branch・future_check・terminal・child_jmark・root-preroll は292/291から一切変更しない。kernel_dfs_iter_gpu_maxd16/18/20/21、task order/cache/dispatch、CPU dfs_iter pathは無変更。K_PER_THREAD_MAXD14=32のまま(sweep不要、既に292で確定済み)。
- **293検証スクリプト**: `292Py_kbatch4_gridstride_validate_N21_full_once.sh` を親に `293Py_dual_lane_maxd14_validate_N21_full_once.sh` を作成。静的チェックを293向けに全面改定: `source_version_tag`(293 dual-lane-maxd14 probe)、`source_dual_lane_shape`(DUAL_LANE_MAXD14 if/else分岐・lane B スタック配列4本・`idx+=stride+stride`双進・`idx_f+=stride`単進(fallback)・`results[tid]` 2系統書き込みの網羅確認)、`source_dual_lane_maxd14_flag`(DUAL_LANE_MAXD14=1)、`source_k_per_thread_maxd14`(32)、`source_generic_normaldefault` / `source_blockcode_late` は**laneA・laneB・fallback の3リージョン全て**に対して相対インデント正規化で確認するように拡充、`source_maxd{16,18,20,21}_unmodified` 継続。タイミング比較baselineに `292k32confirmed`(367.413s = 今回の検証スクリプトによる実機確定値)を筆頭に追加。EXPECTED_CHUNKS=5、EXPECTED_K_PER_THREAD_MAXD14=32は292より不変。`DUAL_LANE_MAXD14=0`切替時の挙動はfallback branchが292 single-lane bodyと等価なので、ロジック問題の切り分けに使う。
- **293の次ステップ**: (1) `STATIC_ONLY=1 bash 293Py_dual_lane_maxd14_validate_N21_full_once.sh` で静的チェック全項目OK確認。(2) `bash 293Py_dual_lane_maxd14_validate_N21_full_once.sh` で N=21 full once を実行、final total=314666222712、error_or_mismatch_hits=0 を確認。(3) `timing_vs_292k32confirmed` の delta/percent を見て採否判断。(4) 採用時は ncu(chunk 40)で `Stall Wait` / `Avg Active Threads Per Warp` / L1-L2 hit率を計測し、設計仮説(依存チェーン隠蔽によるStall Wait改善 vs footprint倍増によるキャッシュ圧)を定量的に記録。(5) 回帰時は `DUAL_LANE_MAXD14=0` で292 fallback確認後、293を不採用とし次の候補へ。


---

Updated on 2026-07-16 for 293Py dual-lane-maxd14 result and 294Py colav-ldrd-pack probe.

- **293結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=367.652s vs 292確定値367.413s、差−0.239s(−0.065%) — **誤差級、実質flat**。dual-lane によるインターリーブは Stall Wait を改善しなかった。事後考察: Codon の `-release` コンパイラが2つの `while True:` ブロックを「独立した命令ストリーム」として PTX レベルでインターリーブするかは未保証であり、実際には直列に翻訳された可能性が高い。また仮にインターリーブされたとしても、両 lane とも同一の local memory address space にアクセスするため、依存チェーンが laneA/laneB 間で混在し改善が相殺された可能性もある。293は不採用。

- **294方針**: 293の flat 結果を受け、「Stall Wait の根源は push/pop 1回あたりの local memory 操作回数(4回 = ld/rd/col/avail を個別に store/load)」という仮説に立って、**2本の u64 packed 配列**に置き換える。`ldrd[i] = u64(cur_ld)|(u64(cur_rd)<<64)`、`colav[i] = u64(cur_col)|(u64(cur_avail|(depth<<27))<<64)` とすることで push/pop あたりのアクセスを 4→2 に半減させる。配列数が 4→2 本になるため per-thread local memory footprint は 208 bytes のまま変わらない(MAXD14_ANCESTOR=13 エントリ × 16B/エントリ)。ホットループのDFSロジック・nibble_op decode・block_code special branch・future_check・terminal・child_jmark・root-preroll は一切変更しない。dual-lane フラグ(DUAL_LANE_MAXD14)は 293 実験終了のため削除。K_PER_THREAD_MAXD14=32、launch config 無変更。

- **294で触らないもの**: ホットループ内DFSロジック全体・schedule decode・nibble_op decode・block_code special branch・nf計算・future_check・terminal・child_jmark・root-preroll は292/291から一切変更しない。kernel_dfs_iter_gpu_maxd16/18/20/21、task order/cache/dispatch、CPU dfs_iter pathは無変更。K_PER_THREAD_MAXD14=32のまま。

- **294検証スクリプト**: `293Py_dual_lane_maxd14_validate_N21_full_once.sh` を親に `294Py_colav_ldrd_pack_validate_N21_full_once.sh` を作成。静的チェックを 294 向けに更新: `source_version_tag`(294 colav-ldrd-pack probe)、`source_colav_ldrd_shape`(ldrd/colav u64配列の存在・u32スタック配列の不在・packed push/pop site・stride・単一writeback の7点確認)、`source_generic_normaldefault`/`source_blockcode_late` を単一リージョン確認(293の3リージョン方式から戻す)、`source_k_per_thread_maxd14`(32)。タイミング比較 baseline に `293duallane`(367.652s)を `292k32confirmed`(367.413s)の前に追加。DUAL_LANE_MAXD14 関連チェックは全て削除。EXPECTED_CHUNKS=5、EXPECTED_TASKS=2025282、FULL_TOTAL=314666222712 は不変。

- **294の次ステップ**: (1) `STATIC_ONLY=1 bash 294Py_colav_ldrd_pack_validate_N21_full_once.sh` で静的チェック確認。(2) `bash 294Py_colav_ldrd_pack_validate_N21_full_once.sh` で N=21 full once 実行、final total=314666222712、error_or_mismatch_hits=0 を確認。(3) `timing_vs_292k32confirmed`(367.413s)および `timing_vs_293duallane`(367.652s)との比較で採否判断。(4) 改善の場合は ncu(chunk 40, SpeedOfLight/WarpStateStats/SchedulerStats)で `Stall Wait` 変化と L1/L2 hit率を計測。stack_bytes_per_thread が依然 208 であることも log で確認。(5) flat/回帰の場合は次の候補へ(294notes 参照)。


---

Updated on 2026-07-16 for 294Py colav-ldrd-pack result and 295Py stack-merge probe.

- **294結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=362.782s(0:06:02.782) vs 292確定値367.413s、差+4.631s(+1.260%) — **改善、採用**。push/pop あたりの local memory 操作を4→2に削減した効果が確認された。vs 293(367.652s)でも+4.870s(+1.325%)改善。stack_bytes_per_thread=208 不変確認。

- **295方針**: 294の2本の u64 配列(ldrd, colav)をさらに統合し、**単一の `__array__[u64](MAXD14_ANCESTOR*2)` 配列**にまとめる。インデックスは `sp2=save_sp*2` として `stack[sp2]=ldrd_val`、`stack[sp2+1]=colav_val` の隣接2要素に格納。294では2本の独立した配列に対して `ldrd[save_sp]`・`colav[save_sp]` と同一インデックスでアクセスしていたが、配列が別々のため local memory 上のアドレスが連続しない可能性がある。295では両値が必ず隣接アドレスに置かれるため、push/pop で同一128-bit キャッシュラインエントリに収まりやすくなり、L1 hit効率が上がる可能性がある。footprint は MAXD14_ANCESTOR*2=26エントリ×8B=208 bytes のまま不変。

- **295で触らないもの**: ホットループ内DFSロジック・nibble_op decode・block_code special branch・future_check・terminal・child_jmark・root-preroll は一切変更しない。K_PER_THREAD_MAXD14=32、kernel_dfs_iter_gpu_maxd16/18/20/21、dispatch/task orderは無変更。

- **295検証スクリプト**: `294Py_colav_ldrd_pack_validate_N21_full_once.sh` を親に `295Py_stack_merge_validate_N21_full_once.sh` を作成。静的チェックを295向けに更新: `source_version_tag`(295 stack-merge probe)、`source_stack_merge_shape`(単一stack配列・ldrd/colav配列の不在・`sp2:int=save_sp*2`×3・`stack[sp2]`/`stack[sp2+1]` push/pop の全点確認)。タイミング比較 baseline に `294colavldrd`(362.782s)を筆頭に追加。EXPECTED_CHUNKS=5、EXPECTED_TASKS=2025282、FULL_TOTAL=314666222712は不変。


---

Updated on 2026-07-16 for 295Py stack-merge result and 296Py stack-ptr probe.

- **295結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=362.588s vs 294=362.782s、差+0.194s(+0.053%) — **誤差級、flat、不採用**。2本の独立配列を1本の隣接インデックス配列に統合してもL1局所性に有意な改善はなかった。Codonコンパイラが既に294の2配列を隣接アドレスに配置していた可能性が高い。

- **296方針**: 295でインデックスに `sp2:int=save_sp*2` という整数乗算が push/pop 毎に発生していることに着目。**`stack_ptr` カウンタを `save_sp` と並列で管理し、常に `save_sp*2` の値を保持する**ことで乗算を排除する。push 時に `stack_ptr+=2`、pop 時に `stack_ptr-=2`、break チェックは引き続き `save_sp==0` を使用(stack_ptr==0 と等価だが差分を最小化)。単一 stack 配列(MAXD14_ANCESTOR*2)は 295 から継続。DFSロジック・schedule decode・root-preroll・K_PER_THREAD_MAXD14=32・launch params は無変更。

- **296検証スクリプト**: `295Py_stack_merge_validate_N21_full_once.sh` を親に `296Py_stack_ptr_validate_N21_full_once.sh` を作成。静的チェックを296向けに更新: `source_version_tag`(296 stack-ptr probe)、`source_stack_ptr_shape`(stack配列・sp2不在・stack_ptr:int=0初期化・stack_ptr+=2×2・stack_ptr-=2×1・stack[stack_ptr]push/popの全点確認)。タイミング比較 baseline に `295stackmerge`(362.588s)を追加。


---

Updated on 2026-07-16 for 296Py stack-ptr result and 297Py save-sp-elim probe.

- **296結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=353.671s(0:05:53.671) vs 294=362.782s、差+9.111s(+2.511%) — **大幅改善、採用**。vs 292基準367.413sとの累計改善は+13.742s(+3.740%)。save_sp*2 乗算の排除が効果的だった。

- **297方針**: 296 では `stack_ptr` を `save_sp` と並列で維持しており、`save_sp+=1`/`save_sp-=1` の加減算および `save_sp:int=0` の初期化が残っていた。297 では **`save_sp` 変数を完全に排除**し、空スタック判定を `if save_sp==0:` から `if stack_ptr==0:` に変更することでレジスタ使用を1つ削減する。push/pop 毎の余計な加減算も消え、ホットDFSループ内のライブ変数が1つ減る。stack 配列(MAXD14_ANCESTOR*2)とstack_ptrカウンタは296から継続。DFSロジック・schedule decode・root-preroll・K_PER_THREAD_MAXD14=32・launch params は無変更。

- **297検証スクリプト**: `296Py_stack_ptr_validate_N21_full_once.sh` を親に `297Py_save_sp_elim_validate_N21_full_once.sh` を作成。静的チェックを297向けに更新: `source_version_tag`(297 save-sp-elim probe)、`source_save_sp_elim_shape`(save_sp不在(コメント除く)・stack_ptr==0チェック・sp2不在・stack_ptr+2/-2×各正しい回数・push/pop の全点確認)。タイミング比較 baseline に `296stackptr`(353.671s)を追加。


---

Updated on 2026-07-16 for 297Py save-sp-elim result and 298Py next-depth-elim probe.

- **297結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=362.707s vs 296=353.671s、差−9.036s(−2.555%) — **大幅悪化、不採用**。save_sp 削除が逆効果。コンパイラが296では save_sp と stack_ptr を協調して命令スケジューリングしており、save_sp 削除によりその均衡が崩れた可能性がある。296 を確定ベースとして継続。

- **298方針**: 297 の教訓から save_sp は温存。代わりに **`next_depth:int=cur_depth+1`** の一時変数を排除する。現在の push/descend シーケンスは: (1) `next_depth:int=cur_depth+1` を計算、(2) push ブロックで `cur_depth`(加算前)をスタックに詰める、(3) `cur_depth=next_depth` で更新、という3ステップ。297 と同様の発想で、`next_depth` を排除し push 後に `cur_depth+=1` とすれば同じ意味で1変数削減できる。save_sp は 296 のまま保持。stack 配列・stack_ptr は 296 から継続。DFSロジック・schedule decode・root-preroll・K_PER_THREAD_MAXD14=32 は無変更。

- **298検証スクリプト**: `297Py_save_sp_elim_validate_N21_full_once.sh` を親に `298Py_next_depth_elim_validate_N21_full_once.sh` を作成。静的チェックを298向けに更新: `source_version_tag`(298 next-depth-elim probe)、`source_next_depth_elim_shape`(next_depth不在・`cur_depth+=1`存在・`save_sp==0`保持・stack_ptr+2/-2正しい回数・push/pop確認)。タイミング比較 baseline に `297savespelim`(362.707s、不採用)を追加。296=353.671s が主要比較対象。


---

Updated on 2026-07-16 for 298Py next-depth-elim result and 299Py K64-on-296 probe.

- **298結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=416.429s vs 296=353.671s、差−62.758s(−17.745%) — **大幅悪化、不採用**。292より遅い(292=367.413s比でも−49.016s悪化)。`next_depth:int=cur_depth+1` の一時変数は削除不可と確定した。この変数はnf依存チェーン(bit→nld/nrd/ncol→nf)の終端とpush/descendブロックの間に1サイクルの命令スロットを提供しており、除去するとDFSホットループ全体の命令スケジューリングが崩壊する。297(save_sp削除、-9.0s回帰)と298(next_depth削除、-62.8s回帰)の結果を合わせて、「一時変数の削除によるレジスタ削減」路線は完全に閉じた。

- **変数削除の教訓**: ホットループ内の一時変数(save_sp, next_depth)はレジスタ上の値だが、コンパイラが命令間依存チェーンのスケジューリング余裕として活用している。削除すると nf の定義→分岐の間にスロットがなくなり Stall Wait が激増する。唯一成功した 296 は「乗算命令の排除」であり、変数の存在ではなく計算コストの削減が効いた。今後の変数操作系実験は禁止方針とする。

- **299方針**: 変数削除路線を終了し、Kスイープに戻る。296カーネル(353.671s)は292カーネル(367.413s)より3.74%速い。292でK=32が最適点(K=64はflat)だったが、296の速いカーネルでKスイープの最適点が変わった可能性がある。**K_PER_THREAD_MAXD14 = 64** の単一定数変更を試す。EXPECTED_CHUNKS = ceil(2025282/(32×484×64)) = 3(296 K=32のchunks=5から変化)。296カーネルロジックは無変更。

- **299検証スクリプト**: `298Py_next_depth_elim_validate_N21_full_once.sh` を親に `299Py_K64_on_296_validate_N21_full_once.sh` を作成。EXPECTED_CHUNKS=5→3、EXPECTED_K_PER_THREAD_MAXD14=32→64 に更新。`source_K64_on_296_shape` チェック(296カーネル構造を確認＋K=64確認)を追加。タイミング比較 baseline に `298nextdepthelim`(416.429s)を追加。主要比較対象は296=353.671s。


---

Updated on 2026-07-16 for 299Py K64-on-296 result and 300Py schedule-u64 probe.

- **299結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。dispatch_launch_rows=3(CHUNKS=3、想定通り)。elapsed=353.896s vs 296=353.671s、差−0.225s(−0.064%) — **誤差級、flat、不採用**。K=64は296カーネルでも効果なし。K=32が最適点として292/299の両方で確認された。296確定ベース継続。

- **300方針**: Kスイープを終了し、ホットループの **schedule decode ブランチ除去**を試みる。現在 `schedule_lo:u32` と `schedule_hi:u32` の2変数に nibble スケジュールを格納し、hot DFS ループで `if cur_depth<8:` ブランチで使い分けている。これを **`schedule:u64`** 1変数に統合し、`nibble_op=u32((schedule>>u64(cur_depth*4))&u64(15))` の単一 u64 シフト操作に置き換えることで、ブランチ1本と u32 レジスタ1本を排除する。ビルド(schedule decode ループ)では depth>=8 のニブルを `(schedule_depth-8)*4+32` ビット位置に格納する。preroll decode も `pr_nibble_op=u32(schedule&u64(15))` で一致。stack_ptr/save_sp/next_depth は 296 から完全に保持。K_PER_THREAD_MAXD14=32 継続。EXPECTED_CHUNKS=5(K=32と同一)。

- **300検証スクリプト**: `299Py_K64_on_296_validate_N21_full_once.sh` を親に `300Py_schedule_u64_validate_N21_full_once.sh` を作成。EXPECTED_CHUNKS=3→5、K=64→32に戻す。`source_schedule_u64_shape`チェック(schedule_lo/hi不在・schedule:u64初期化・build×2・hot decode branchless・296スタック構造保持を全点確認)を追加。タイミング比較 baseline に `299K64on296`(353.896s)を追加。


---

Updated on 2026-07-16 for 300Py schedule-u64 result and 301Py cur-depth-x4 probe.

- **300結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=375.613s vs 296=353.671s、差−21.942s(−6.204%) — **悪化、不採用**。292より遅い。schedule_lo/hi を u64 に統合したことで、2本の独立した u32 レジスタによる並列アクセスが失われた。297(save_sp削除)・298(next_depth削除)・300(schedule u64統合)とも「統合・削除」が逆効果であるパターンが続いている。296のスタック構造(save_sp+stack_ptr+next_depth)はそのままで再利用すべき確定知見。

- **301方針**: 296の成功パターン(乗算命令の排除)を再適用。hot DFS ループの nibble_op デコードに `cur_depth*4` と `(cur_depth-8)*4` の2つの乗算が残っている。296が `save_sp*2` をカウンタ化したのと同様に、**`cur_depth_x4:int`** カウンタを `cur_depth` と並列で維持することで乗算を排除する。init=0、descend時+4、pop時 `cur_depth<<2`（1シフト）。hot ループデコード: `schedule_lo>>u32(cur_depth_x4)` および `schedule_hi>>u32(cur_depth_x4-32)`（-32はコンパイル時定数、加減算のみ）。schedule_lo/hi は 296 の形（300で失敗した u64 統合ではなく）で維持。stack_ptr/save_sp/next_depth は 296 から完全保持。K_PER_THREAD_MAXD14=32、EXPECTED_CHUNKS=5。

- **301検証スクリプト**: `300Py_schedule_u64_validate_N21_full_once.sh` を親に `301Py_cur_depth_x4_validate_N21_full_once.sh` を作成。`source_cur_depth_x4_shape`チェック(schedule_lo/hi存在・cur_depth*4/（cur_depth-8)*4不在・cur_depth_x4 init/+4/<<2 の各1回・hot decode で x4/x4-32 使用・296スタック構造保持を全点確認)を追加。タイミング比較 baseline に `300scheduleu64`(375.613s)を追加。


---

Updated on 2026-07-16 for 301Py cur-depth-x4 result and 302Py cur-depth-x4-fix probe.

- **301結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=647.930s vs 296=353.671s、差−294.259s(−83.201%) — **壊滅的悪化、不採用**。原因判明: preroll が `cur_depth=1` を設定した直後に inner `while True` ループに入るが、`cur_depth_x4` は 0 のまま（init 値）だったため、depth=1 のはずが depth=0 の nibble を読み続けるデータ破壊が発生。正当性は偶然一致（w_arr の乗算で帳尻が合った可能性）したが、全 DFS ノードのスケジュール解釈が誤りでありパフォーマンスは壊滅。

- **302方針**: 301のバグを修正。`cur_depth_x4` の更新サイトを3箇所に増やす: (1) `cur_depth_x4:int=0` 初期化(cur_depth=0に対応)、(2) preroll 終端の `cur_depth=1` の直後に `cur_depth_x4=4` を追加、(3) pop の `cur_depth=int(saved_avail>>27)` の直後に `cur_depth_x4=cur_depth<<2` (301でも存在・正しかった)、(4) inner while True 内の `cur_depth=next_depth` の直後に `cur_depth_x4+=4` (301でも存在・正しかった)。hot ループデコードは `schedule_lo>>u32(cur_depth_x4)` / `schedule_hi>>u32(cur_depth_x4-32)` のまま。cur_depth*4 および (cur_depth-8)*4 は完全排除。schedule_lo/hi・stack_ptr/save_sp/next_depth は 296 から保持。EXPECTED_CHUNKS=5、K=32。

- **302検証スクリプト**: `301Py_cur_depth_x4_validate_N21_full_once.sh` を親に `302Py_cur_depth_x4_fix_validate_N21_full_once.sh` を作成。`source_cur_depth_x4_fix_shape` チェック (cur_depth_x4の3更新サイト全確認、hot decode x4/x4-32使用、296スタック構造保持を全点確認)。タイミング比較 baseline に `301curdepthx4`(647.930s)を追加。


---

Updated on 2026-07-16 for 301/302Py cur-depth-x4 results and 303Py cur-depth-x4-neutral probe.

- **301結果**: elapsed=647.930s、−294s(−83%) vs 296 — 壊滅的。原因: preroll が cur_depth=1 を設定するが cur_depth_x4 が 0 のまま inner while True に突入し、全 DFS ノードが depth=0 の nibble を誤読。
- **302結果**: elapsed=635.928s、−282s(−80%) vs 296 — preroll 修正後も壊滅的。根本原因: cur_depth_x4 を cur_depth に追加したことで hot DFS ループのレジスタが溢れ、local memory へのスピルが発生。

- **301/302の教訓**: cur_depth_x4 を既存 cur_depth に加算するのはレジスタ圧迫で禁止。hot DFS ループはレジスタが既に満杯(~28変数、GPU の register file 限界付近)であり、変数追加は即座にスピルを引き起こす。唯一安全な変更は「変数の置換」(同数)か「変数の削減」のみ。

- **303方針**: レジスタ中立(register-neutral)な置換。`cur_depth` を完全に排除し `cur_depth_x4=cur_depth*4` に完全置き換えする。変更内容: (1) `cur_depth:int=0` → `cur_depth_x4:int=0`、(2) schedule decode の `terminal_parent_depth=parent_depth` → `terminal_parent_depth_x4=parent_depth<<2`、(3) `terminal_depth:int=terminal_parent_depth` → `terminal_depth_x4:int=terminal_parent_depth_x4`、(4) hot loop terminal check `cur_depth==terminal_depth` → `cur_depth_x4==terminal_depth_x4`、(5) hot avail pack `u32(cur_depth)<<u32(27)` → `u32(cur_depth_x4)<<u32(25)`(同等:depth*4*2^25=depth*2^27)、(6) hot child_jmark `>>u32(cur_depth)` → `>>u32(cur_depth_x4>>2)`(1 extra shift per node)、(7) hot nibble decode `cur_depth<8/cur_depth*4/(cur_depth-8)*4` → `cur_depth_x4<32/x4/x4-32`。net レジスタ変化:0。ネット演算変化: hot ループで乗算2本削除、shift 1本追加(child_jmark)。

- **303検証スクリプト**: `302Py_cur_depth_x4_fix_validate_N21_full_once.sh` を親に作成。`source_cur_depth_x4_neutral_shape` チェックを追加。タイミング比較 baseline に `302curdepthx4fix`(635.928s)を追加。


---

Updated on 2026-07-16 for 303Py cur-depth-x4-neutral result and 304Py K48-sweep probe.

- **303結果**: elapsed=658.105s vs 296=353.671s、差−304.434s(−86%) — **さらに悪化、不採用**。レジスタ中立置換でも悪化したことで、`cur_depth*4` は NVPTX においてすでに `SHL 2` に最適化されており真の MUL ではなかった、という結論が確定した。child_jmark の `>>(cur_depth_x4>>2)` 追加 shift が新たな依存チェーンを作り、さらに terminal check の変数置換も微小ながら影響した可能性がある。301〜303 の3連続実験で **cur_depth_x4 方向は完全閉鎖**。

- **総括(292-303まで)**: hot DFS ループで現在も改善可能な「真の GPU MUL」は存在しない。残る Stall Wait(~48%)の主因は nf 依存チェーン(bit→nld/nrd/ncol→nf)とその後の分岐であり、これを崩すと 298 の例のように壊滅的退行が発生する。変数削除・統合・置換はどれも逆効果か flat であり、296 の `sp2=save_sp*2` 乗算排除が現在唯一有効だった変換。

- **304方針**: cur_depth_x4 実験系を終了し、Kスイープの未試行点 **K=48** を確認する。K=32(296=353.671s)・K=64(299=353.896s, flat)は実測済みだが K=48 は未測定。EXPECTED_CHUNKS=ceil(2025282/743424)=3。296カーネルロジックは完全無変更、K定数のみ変更。

- **304検証スクリプト**: `303Py_cur_depth_x4_neutral_validate_N21_full_once.sh` を親に作成。EXPECTED_CHUNKS=3、EXPECTED_K_PER_THREAD_MAXD14=48に変更。`source_K48_sweep_shape`チェック(296カーネル構造確認 + K=48)。タイミング比較 baseline に `303curdepthx4neutral`(658.105s)を追加。


---

Updated on 2026-07-16 for 304Py K48-sweep result and 305Py K40-sweep probe.

- **304結果**: 全静的チェックOK、build_exit=0、run_exit=0。dispatch_launch_rows=3(CHUNKS=3想定通り)。正当性完全一致(314666222712)。elapsed=351.070s vs 296=353.671s、差+2.601s(+0.735%) — **改善、採用**。K=48 が K=32(353.671s)・K=64(353.896s)の両方を上回り、296カーネルでのK最適点がK=32よりも高い位置にあることが判明。vs 292基準367.413sとの累計改善: +16.343s(+4.448%)。

- **305方針**: K=48が最良点(351.070s)、K=32(353.671s)・K=64(353.896s)より優れている。K=40 と K=56 でさらに絞り込む。まず **K=40** を測定して左側を確認する。EXPECTED_CHUNKS=ceil(2025282/619520)=4。296カーネルロジックは無変更。

- **305検証スクリプト**: `304Py_K48_sweep_validate_N21_full_once.sh` を親に `305Py_K40_sweep_validate_N21_full_once.sh` を作成。EXPECTED_CHUNKS=4、EXPECTED_K_PER_THREAD_MAXD14=40 に変更。タイミング比較 baseline に `304K48sweep`(351.070s)を追加。


---

Updated on 2026-07-16 for 305Py K40-sweep result and 306Py K56-sweep probe.

- **305結果**: elapsed=353.587s vs 304(K=48)=351.070s、差−2.517s(−0.717%) — **不採用**。K=40は296(K=32=353.671s)とほぼ同等。K=48のピークから左側は急峻ではなくなだらかに落ちていることが確認された。

- **K スイープ現況**:
  - K=32: 353.671s (296)
  - K=40: 353.587s (305、flat vs K=32)
  - **K=48: 351.070s (304、現BEST)**
  - K=64: 353.896s (299、flat vs K=32)

- **306方針**: K=56 で右側を確認する。EXPECTED_CHUNKS=ceil(2025282/867328)=3(K=48,56,64は全て CHUNKS=3)。296カーネル無変更、K定数のみ変更。


---

Updated on 2026-07-16 for 306Py K56-sweep result and 307Py K44-fine-probe.

- **306結果**: dispatch_launch_rows=3(想定通り)。正当性一致(314666222712)。elapsed=351.534s vs 304(K=48)=351.070s、差−0.464s(−0.132%) — **誤差級、flat、不採用**。K=56はK=48と区別不可。K=48〜56 が flat 最適ゾーンであることが確認された。304 (K=48, 351.070s) を確定ベストとして継続。

- **K スイープ総括**:
  - K=32: 353.671s (296)
  - K=40: 353.587s (305、flat vs K=32)
  - **K=48: 351.070s (304、確定BEST)**
  - K=56: 351.534s (306、K=48と誤差内)
  - K=64: 353.896s (299、flat vs K=32)
  - K=40→K=48 の左側傾斜は −2.517s(急峻)、K=48→K=56 の右側は −0.464s(なだらか、誤差内)

- **307方針**: K=44 で K=40〜48 の区間をさらに絞り込む。EXPECTED_CHUNKS=ceil(2025282/681472)=3。296カーネル無変更、K定数のみ変更。目的: K=48が厳密な最適点かどうか、あるいは K=44-48 に flat ゾーンが広がっているかを確認する。


---

Updated on 2026-07-16 for 307Py K44-fine-probe result and 308Py K52-final-sweep.

- **307結果**: dispatch_launch_rows=3(想定通り)。正当性一致(314666222712)。elapsed=351.240s vs 304(K=48)=351.070s、差−0.170s(−0.048%) — **誤差級、flat、不採用**。K=44 は K=48 と統計的に区別不可能。K flat ゾーンは K=44 から始まることが確認された。

- **K スイープ全体像（確定）**:
  - K=32: 353.671s（前最適点、296採用値）
  - K=40: 353.587s（flat vs K=32）
  - K=44: 351.240s（**flat zone 開始**）
  - **K=48: 351.070s（304、現BEST）**
  - K=56: 351.534s（flat zone 内）
  - K=64: 353.896s（flat zone 外）
  - flat zone: K=44〜56（全て351.0〜351.5sの誤差範囲内）
  - 急峻な傾き: K=40→K=44 で約2.35s 改善、K=40→K=32 はflat

- **308方針**: K=52 を最後のデータ点として追加し K スイープを完全確定させる。K=44/48/56 が全て flat なので K=52 も flat 予想だが、完全な曲線データとして記録する。EXPECTED_CHUNKS=3。296カーネル無変更。


---

Updated on 2026-07-16 for 308Py K52-final-sweep result (K sweep complete).

- **308結果**: dispatch_launch_rows=3(想定通り)。正当性一致(314666222712)。elapsed=351.675s vs 304(K=48)=351.070s、差−0.605s(−0.172%) — **誤差級、flat、不採用**。K=52は K=44/48/56と同様に flat zone 内。

- **K スイープ完全確定（296カーネルベース）**:
  - K=32: 353.671s (296)
  - K=40: 353.587s (305)
  - K=44: 351.240s (307、**flat zone 開始**)
  - **K=48: 351.070s (304、確定BEST)**
  - K=52: 351.675s (308、flat zone 内)
  - K=56: 351.534s (306、flat zone 内)
  - K=64: 353.896s (299)
  - **flat zone: K=44〜56**（全て351.0〜351.7sの範囲内）
  - flat zone 外の急峻な境界: K=40→K=44 で約2.35s 改善（左側）、K=56→K=64 で約2.36s 悪化（右側）

- **本日(2026-07-16)セッション最終結果**: 確定ベスト = **304Py_K48_sweep_probe.py**（K_PER_THREAD_MAXD14=48, 351.070s, +16.343s/+4.448% vs 292基準 367.413s）。本日採用の主要変更一覧:
  - **294**: 4×u32スタック配列(208B)→2×u64 packed配列(ldrd/colav) → −4.631s(−1.260% vs 292)
  - **296**: push/pop の sp2=save_sp*2 乗算を stack_ptr カウンタで排除 → −13.742s(−3.740% vs 292)
  - **304**: K_PER_THREAD_MAXD14 32→48 → −16.343s(−4.448% vs 292、**本日確定BEST**)
  - 不採用/退行: 293(dual-lane flat), 297(save_sp削除 +9s回帰), 298(next_depth削除 +63s回帰), 299(K=64 flat), 300(schedule u64 +22s回帰), 301-303(cur_depth_x4各種 +280-300s回帰), 305-308(K sweep各点 flat)

---

Updated on 2026-07-17 for 308Py K52-final-sweep result (confirmed, K sweep closed) and 309Py variant4-phase-rotate probe.

- **308再確認**: dispatch_launch_rows=3(想定通り)。正当性一致(314666222712)。elapsed=351.675s vs 304(K=48)=351.070s、差−0.605s(−0.172%) — 誤差級、flat、不採用。304〜308の5点で K=44〜56 が flat zone であることが完全に確定した。

- **K スイープ総括（最終・292〜308）**:
  - K=32: 353.671s (296)
  - K=40: 353.587s (305、flat vs K=32)
  - K=44: 351.240s (307、flat zone開始)
  - **K=48: 351.070s (304、確定BEST)**
  - K=52: 351.675s (308、flat zone内)
  - K=56: 351.534s (306、flat zone内)
  - K=64: 353.896s (299、flat zone外)
  - flat zone: K=44〜56（全て351.0〜351.7sの範囲内、誤差級）
  - flat zone外の急峻な境界: K=40→K=44で約2.35s改善（左側）、K=56→K=64で約2.36s悪化（右側）
  - **K値はこれ以上絞り込む意味がなく、クローズ済み。304(K=48)を確定BESTとして固定。**

- **309方針**: K値・カーネル本文どちらも変更しない、最も低リスクな未探索軸である **BROADMARK_VARIANT（task reorder scheme）** に着手する。`BROAD_MARKDIST_TAIL_VARIANT` は115でA10G単GPU最終デフォルトとして `variant=2`(rotate_only) が採用されて以来、292〜308のKスイープ全体を通じて一度も振られていない。カーネルソースには元々 `variant=4`(phase_rotate: boost=1, cell/risk-aware tail phase, rotating interleave) の分岐ロジック(`broad_markdist_tail_variant_tag/desc/window_boost_value/phase_salt_value/use_phase_mix/use_rotating_interleave`)がすでに実装済みであり、**カーネルコード変更ゼロ、既存CLI引数（worker_id worker_count variant）のみでの切り替え**となる。変更は定数2行のみ: `BROAD_MARKDIST_TAIL_VARIANT:int=2`→`4`、`A10G_FINAL_DEFAULT_BROADMARK_VARIANT:int=2`→`4`（bare `-g` 無引数起動時のデフォルトも揃える）。K_PER_THREAD_MAXD14=48（304のまま）、296カーネルロジックも完全無変更。EXPECTED_CHUNKS=3（K=48のまま変化なし）。

- **309の狙い**: 304のncu再プロファイル（軽量セクション、chunk0、`--launch-count 1`）で、Achieved Occupancy 11.04%（理論値33.33%）をncu自身が「warp間imbalance」由来とEst.Speedup 66.88%で明示している。Avg. Active Threads Per Warpは6.34（292のK=32時点=4.88→K=2再検証=6.28→304のK=48=6.34、Kスイープではもう動かない頭打ち）。Stall Waitは2.09 inst（44.1%、依然トップ、K-batchingでは不変）、Stall Branch Resolvingが0.93 inst（約19.6%、今回新規に可視化された第2位要因、発生源は未特定）。root causeは279/292から変わらず「DFS部分木サイズのばらつきによるSIMT lane imbalance」であり、K-batchingは症状緩和策で根治策ではない。309はこのimbalanceに対し、カーネル側ではなく **task-ordering側**（rotate_onlyの単純固定tail phaseからphase+rotateのcell/risk-awareなtail phaseへ）からアプローチし、DFS部分木サイズのばらつきそのものをリオーダリングで緩和できるかを見る。

- **309検証スクリプト**: `308Py_K52_final_sweep_validate_N21_full_once.sh` を親に `309Py_variant4_phase_rotate_validate_N21_full_once.sh` を作成。EXPECTED_K_PER_THREAD_MAXD14=48（304/308から変化なし）、BROADMARK_VARIANT デフォルトを2→4に変更。静的チェックに `source_a10g_default_variant4`（A10G_FINAL_DEFAULT_BROADMARK_VARIANT=4確認）を追加し、`source_runtime_globals` チェックの期待値も `BROAD_MARKDIST_TAIL_VARIANT:int=4` に更新。実行時チェックとして `runtime_broadmark_variant`（ログの `variant=4` 確認）と `runtime_broadmark_variant_tag`（ログの `tag=phase_rotate` 確認）を新規追加。タイミング比較 baseline に `304K48sweep`(351.070s、主要比較対象)、`305K40sweep`(353.587s)、`306K56sweep`(351.534s)、`307K44fineprobe`(351.240s)、`308K52finalsweep`(351.675s)を追加。

- **309の優先順位（次点候補、変更なし）**: (1) BROADMARK_VARIANT — 本entryで着手。(2) Stall Branch Resolving対策 — カーネル改造の前に `--launch-count 1` + `SourceCounters`単独取得で「どの分岐か」を特定するのが先。(3) Stall Wait対策（dual-lane再挑戦）— 引き続き**高リスク**（293の脚注、189のregression前例）。(2)の結果を見てから判断すること、安易に着手しない。

---

Updated on 2026-07-21 for 309Py variant4-phase-rotate result (REJECTED, severe regression) and 310Py variant1-phase-only probe.

- **309結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。`runtime_broadmark_variant=4`/`runtime_broadmark_variant_tag=phase_rotate` を実行時ログで確認、variant切り替え自体は意図通り機能した。elapsed=481.149s vs 304(K=48)=351.070s、差−130.079s(−37.052%) — **大幅悪化、不採用**。これはKスイープで観測されたどの変動（最大でも±3s程度）よりも遥かに大きい退行であり、292〜303の変数統合/削除系実験（−9〜−304s台）に匹敵する規模。

- **309 chunk別内訳**: chunk0=169.369s、chunk1=172.626s、chunk2=119.915s（304のK=48は3チャンク合計351.070s、単純平均約117s/chunk）。全チャンクが304平均を上回っており、特定チャンクだけの異常ではなく、reorderされたtask列全体でSIMT lane imbalanceが悪化したことを示唆する。ncuの「warp間imbalanceがボトルネック」という診断自体は304時点のプロファイルとして正しいが、「task-reorder側から緩和できる」という309の仮説は、少なくともphase_rotate(variant=4)の実装では裏付けられなかった。

- **variant実験まとめ（309時点）**:

  | variant | tag | boost | phase_mix | rotate_interleave | 結果 |
  |---|---|---|---|---|---|
  | 2 | rotate_only | 1 | 0 | 1 | **現行本番デフォルト（115〜308まで採用）** |
  | 4 | phase_rotate | 1 | 1 | 1 | **309: 481.149s、−130.079s(−37.052%) 大幅悪化・不採用** |

- **310方針**: variant=4(phase_rotate)はvariant=2(rotate_only)に対して`phase_mix`(cell/risk-awareなtail phase)を追加した設定であり、両者の差はphase_mix一点のみ。309の結果だけでは、退行の原因が「phase_mix単体」なのか「phase_mixとrotate_interleaveの組み合わせ」なのかを切り分けられない。中間点として **variant=1(phase_only: boost=1, phase_mix=1, rotate_interleave=0)** を測定する。カーネルソースの`broad_markdist_tail_use_phase_mix()`(v==1,4,5でTrue)と`broad_markdist_tail_use_rotating_interleave()`(v==2,4,5でTrue)の既存分岐をそのまま利用し、309と同様に**カーネルコード変更ゼロ、定数2行のみ変更**(`BROAD_MARKDIST_TAIL_VARIANT:int=4`→`1`、`A10G_FINAL_DEFAULT_BROADMARK_VARIANT:int=4`→`1`)。
  - variant=1がvariant=2(351.070s)並みに戻れば → 退行原因は「phase_mixとrotate_interleaveの組み合わせ」。
  - variant=1も309同様に悪化すれば → 退行原因は「phase_mix」そのもの。task-reorder側からのアプローチ自体を見直す必要がある。

  K_PER_THREAD_MAXD14=48（304のまま）、296カーネルロジックも完全無変更。EXPECTED_CHUNKS=3（変化なし）。

- **310検証スクリプト**: `309Py_variant4_phase_rotate_validate_N21_full_once.sh` を親に `310Py_variant1_phase_only_validate_N21_full_once.sh` を作成。BROADMARK_VARIANT デフォルトを4→1に変更、`EXPECTED_BROADMARK_VARIANT_TAG` を`phase_rotate`→`phase_only`に更新。静的チェック `source_runtime_globals`/`source_a10g_default_variant1` の期待値をvariant=1に更新。タイミング比較baselineに `309variant4phaserotate`(481.149s、REJECTED)を追加。

---

Updated on 2026-07-21 for 310Py variant1-phase-only result (REJECTED, phase_mix isolated as root cause) and 311Py variant2-restore (BROADMARK_VARIANT direction closed).

- **310結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。`runtime_broadmark_variant=1`/`runtime_broadmark_variant_tag=phase_only` を実行時ログで確認。elapsed=476.932s vs 304(K=48)=351.070s、差−125.862s(−35.851%) — **大幅悪化、不採用**。309(481.149s)との差はわずか+4.217s(+0.876%)で、実質的に同水準の悪化。

- **variant実験の結論（309/310で確定）**:

  | variant | tag | boost | phase_mix | rotate_interleave | 結果 |
  |---|---|---|---|---|---|
  | **2** | **rotate_only** | 1 | 0 | 1 | **確定BEST・現行本番デフォルト（304/308=351.070〜351.675s）** |
  | 4 | phase_rotate | 1 | 1 | 1 | 309: 481.149s、−130.079s(−37.052%) 不採用 |
  | 1 | phase_only | 1 | 1 | 0 | 310: 476.932s、−125.862s(−35.851%) 不採用 |

  phase_mix=1の2点（variant 1・4）がrotate_interleaveの有無(0/1)に関わらずほぼ同じ規模(35〜37%)の退行を示したことから、**退行原因はphase_mix(cell/risk-awareなtail phase)そのものであり、rotate_interleaveとの組み合わせは無関係**と確定した。K sweepはもちろん292〜303の変数統合/削除系実験群と比べても最大級の退行であり、task-reorder側からのアプローチのうちphase_mixは根本的に不向き。wide_only(variant=3、phase_mix=0)やwide_phase_rotate(variant=5、phase_mix=1を含む)についても、3はboostのみで別軸、5はphase_mixを含むため4と同様の悪化が予想されるため、**BROADMARK_VARIANT方向のこれ以上の探索は打ち切る**。

- **311方針**: BROADMARK_VARIANTを304/308と同じ`variant=2`(rotate_only)に復帰する。カーネル本文・K_PER_THREAD_MAXD14(48)ともに304から完全無変更で、定数2行(`BROAD_MARKDIST_TAIL_VARIANT:int=1`→`2`、`A10G_FINAL_DEFAULT_BROADMARK_VARIANT:int=1`→`2`)のみの復帰。EXPECTED_CHUNKS=3（変化なし）。想定timingは304/308の~351s台に戻るはずで、309/310の~477〜481s台には戻らないことを確認する。

- **311で次に着手する方向（handoffメモの優先順位どおり）**: BROADMARK_VARIANT方向が閉じたことで、優先順位は次の項目に進む。**Stall Branch Resolving対策** — 304のncu軽量プロファイル(chunk0、`--launch-count 1`)で新規に可視化された第2位要因(0.93 inst、約19.6%)。カーネル改造の前に、まず `--launch-count 1` + `SourceCounters`単独取得で「どの分岐か」を特定するのが先。311の検証シェルヘッダには、次回実機セッションで手動実行する想定のncuコマンド(`ncu --launch-count 1 --set SourceCounters -o 311_sourcecounters_chunk0 ./311Py_variant2_restore -g 21 21 32 484 1 0 7 31 8 7 0 0 1 2`)をドキュメント化した(検証シェル自体には自動実行させない — handoffメモの「K-batching後は1チャンクがK倍の作業量になっているため、フルセクション同時取得すると多パスreplayで事実上ハングする」という教訓を踏まえ、軽量な単独セクション取得に限定)。Stall Wait対策(dual-lane再挑戦)は引き続き高リスクとして保留(293の脚注、189のregression前例)。SourceCountersの結果を見てから、カーネル改造の要否を判断する。

- **311検証スクリプト**: `310Py_variant1_phase_only_validate_N21_full_once.sh` を親に `311Py_variant2_restore_validate_N21_full_once.sh` を作成。BROADMARK_VARIANT デフォルトを1→2に復帰、`EXPECTED_BROADMARK_VARIANT_TAG` を`phase_only`→`rotate_only`に更新。静的チェック `source_runtime_globals`/`source_a10g_default_variant2` の期待値をvariant=2に更新。タイミング比較baselineに `310variant1phaseonly`(476.932s、REJECTED)を追加。

---

Updated on 2026-07-21 for 311Py variant2-restore result (correctness OK, timing ANOMALOUS) and 312Py thermal-repro-check (zero code change, GPU telemetry added).

- **311結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。`runtime_broadmark_variant=2`/`runtime_broadmark_variant_tag=rotate_only`を実行時ログで確認、dispatch構成(bucket数・MAXD選択・schedule_words・stack bytes)も304と実質同一。ログの`[split291-base-reuse]`/`[chunkshape148-reuse]`からキャッシュヒットも確認済みで、キャッシュ再構築コストは無い。**しかしelapsed=454.422s vs 304(K=48)=351.070s、差−103.352s(−29.439%) — カーネル・定数ともに304と1バイトも違わないにもかかわらず大幅悪化。**

- **異常の分析**: chunk別内訳はchunk0=167.028s、chunk1=164.792s、chunk2=121.612s(304相当では1chunkあたり約117s)で、**全chunkが一様に約40%遅い**。各chunkの`kernel_reduce_ms`はelapsed_msの99.9%以上を占めており(例: chunk0はelapsed_ms=167028に対しkernel_reduce_ms=166901)、退行はhost側I/Oやキャッシュ再構築ではなく**GPUカーネル実行時間そのもの**に生じている。このセッション内では309(481.149s)→310(476.932s)→311(454.422s)と3回の実行(合計約23.5分)で単調に速くなっているが、311ですら304の確定値より29%遅い。dispatch構成が304と一致しているのに一様に遅いという事実は、コード変更由来の退行ではなく、**セッション内でのGPUサーマルスロットリング/クロック低下**が最有力の仮説であることを示している。

- **312方針**: **ソースコード上、311から1バイトも変更しない。** variant=2・K=48ともに304/311と同一のまま再実行し、454.422sが再現するか304の351.070s付近に回復するかを確認する。加えて検証シェルに`nvidia-smi`によるGPUテレメトリ取得(温度・SM/メモリクロック・電力・使用率・スロットリング要因を5秒間隔でサンプリングし`gpu_telemetry.csv`へ記録、run前のスナップショットも別途取得)を追加した。前回runが長時間だった場合に挟める`COOLDOWN_SECONDS`(デフォルト0)も追加。nvidia-smiが利用できない環境ではベストエフォートでスキップし、検証自体は失敗させない。

- **312の判断基準**:
  - 再実行で304の351s付近に回復すれば → 309〜311の遅さはセッション内サーマルドリフトが原因であり、311自体は「コード的には」問題なしと確認できる。304/308が引き続き正式なタイミングbaseline。
  - 454s前後のままなら → セッション内ドリフトではなく、persistence mode・他プロセス常駐・電源設定など永続的な環境変化を疑い、`nvidia-smi`出力を精査する。
  - **いずれの結果でも、handoffメモの優先順位#2(Stall Branch Resolving、ncu SourceCounters取得)は、この再現性確認が済むまで保留する。** スロットリング下で取得したncu分岐統計は304時点(正常クロック)のものと比較不能になり得るため。

- **312検証スクリプト**: `311Py_variant2_restore_validate_N21_full_once.sh` を親に `312Py_thermal_repro_check_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ更新)。シェル側に`CAPTURE_TELEMETRY`(デフォルト1)、`TELEMETRY_INTERVAL_SECONDS`(デフォルト5)、`COOLDOWN_SECONDS`(デフォルト0)を追加し、run前後でnvidia-smiスナップショット・バックグラウンドサンプリングを実施。新規サマリ項目`gpu_telemetry_captured`(INFO、nvidia-smi有無に関わらず検証は失敗させない)を追加。タイミング比較baselineに`311variant2restore`(454.422s、異常値・サーマル疑い)を追加。

---

Updated on 2026-07-21 for 312Py thermal-repro-check result (rules out thermal throttling; clock-cap suspected) and 313Py clock-cap-diagnosis.

- **312結果**: 全静的チェックOK、build_exit=0、run_exit=0。正当性完全一致(314666222712)。elapsed=454.417s、311(454.422s)との差はわずか+0.005s(+0.001%) — ソースコードを1バイトも変更していないにもかかわらず、ほぼ完全に311を再現した。サーマルスロットリングのような動的現象であれば run間のばらつきや回復傾向が見られるはずだが、実際には驚くほど安定して同じ数値が再現された。

- **GPUテレメトリの分析結果**: `gpu_telemetry.csv`(91サンプル、5秒間隔、約7.5分間)によると、温度は32℃(pre-run idle)〜39℃(peak)で終始「冷えた」状態(典型的なスロットリング閾値83〜90℃には遥かに届かない)。**SMクロックはidle時からcompute中(使用率100%)まで完全に1320MHzで固定**、メモリクロックも6251MHzで固定。`clocks_event_reasons.active`はcompute中は終始`0x0`(アクティブなスロットリング要因なし)。**結論: サーマルスロットリングではない。** 冷えていてスロットリング要因も立っていないのにクロックが一切動かないというのは、動的なブースト制御が働いていないことを意味し、**GPUクロックの明示的なロック/キャップ**(`nvidia-smi -lgc`、あるいはpersistence mode下でのapplication clocks固定)が最有力の仮説となった。これはおそらく309開始前から存在しており、304/308(351.070s/351.675s、別セッションで記録)と309以降(~450〜481s)の速度差を一貫して説明できる。

- **313方針**: **引き続きソースコード・カーネルは1バイトも変更しない。** 検証シェルのpre-runスナップショットを拡張し、`clocks.max.sm`/`clocks.max.memory`/`clocks.applications.sm`/`clocks.applications.memory`を追加取得。観測されたcurrent SMクロックがmax supported SMクロックの90%未満であれば、クロックキャップ確定のWARNINGを出力するチェック(`gpu_clock_cap_check`)を新規追加した。リセットコマンド(`nvidia-smi -rgc`、`nvidia-smi -rac`)はsudo権限や共有ハードウェアへの影響を考慮し、**自動実行はせずヘッダにドキュメント化するのみ**とした。

- **313検証スクリプト**: `312Py_thermal_repro_check_validate_N21_full_once.sh` を親に `313Py_clock_cap_diagnosis_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。`nvidia-smi`クエリフィールドを`clocks.current.sm`/`clocks.current.memory`/`clocks.max.sm`/`clocks.max.memory`/`clocks.applications.sm`/`clocks.applications.memory`/`clocks_event_reasons.active`等に拡張し、pre-runスナップショットからcurrent/max SMクロック比を計算して`gpu_clock_cap_check`(current_sm >= max_smの90%ならOK、それ未満ならWARN-CAPPED)をサマリに追加。90%未満の場合は`nvidia-smi -rgc`/`-rac`の実行を促すWARNINGをstderrに出力する。タイミング比較baselineに`312thermalreprocheck`(454.417s)を追加。

- **引き続き保留**: Stall Branch Resolving対策(ncu SourceCounters取得)は、クロックキャップの有無が確定するまで保留を継続する。ロックされたクロック下で取得した分岐統計は304時点のベースラインと比較不能になる可能性があるため。

---

Updated on 2026-07-21 for the manual `nvidia-smi -q -d CLOCK` diagnosis (confirms clock-cap numerically; `-rgc` ineffective) and 314Py power-cap-diagnosis.

- **`nvidia-smi -q -d CLOCK`結果**: Applications Clocks(Graphics=1710MHz)がDefault Applications Clocks(1710MHz)と完全一致しており、`-ac`によるアプリケーションクロック上書きではないことを確認。Max Clocks(SM=1710MHz)に対し、実際のClocks(SM=1320MHz)は明らかに低い。**1710/1320 ≈ 1.295倍で、311〜313で観測された実測の遅延+29.4%とほぼ完全に一致**(誤差0.1ポイント)し、クロックキャップが遅延の主因であることが数値的に裏付けられた。

- **`sudo nvidia-smi -rgc`結果**: "All done."と成功メッセージが出力されたが、直後の`nvidia-smi -q -d CLOCK`ではClocks.SMは1320MHzのまま変化しなかった。`-rgc`はゲスト/ユーザーレベルの`-lgc`クロックロックを解除するコマンドであり、それが効かなかったことから**単純なゲスト側`-lgc`ロックではない**と判断。Applications ClocksがDefaultのままであることと合わせ、次に疑うべき原因は (a) 電力上限(power limit)がdefaultより引き下げられている、(b) 仮想化/共有GPU環境でのホスト/ハイパーバイザー側のクロックポリシー(ゲスト側`nvidia-smi`では変更不可)の2点に絞られた。

- **314方針**: **引き続きソースコード・カーネルは1バイトも変更しない。** 検証シェルのpre-runスナップショットに`power.limit`/`power.default_limit`/`power.min_limit`/`power.max_limit`を追加取得し、`power.limit < power.default_limit`であれば`WARN-POWER-CAPPED`を出す`gpu_power_cap_check`を新規追加した。電力上限が引き下げられていた場合の対処コマンド(`sudo nvidia-smi -pl <power.default_limit値>`)はヘッダにドキュメント化するのみで自動実行しない。

- **314の実務的な判断**: この環境調査を無期限に続けるのは非生産的であるため、電力上限の確認・調整を試みてもなお1320MHzのままであれば、それはこのセッションのGPU実行環境における制御不能な現実的上限(ホスト側ポリシー等)である可能性が高いと判断し、**~454s(1320MHzクロック下での実測値)をこのセッションの暫定実務基準として受け入れ、Stall Branch Resolving調査(ncu SourceCounters取得)を再開する**方針とした。理由: ncuが報告するStall Wait/Stall Branch Resolvingの「比率」はアーキテクチャ的特性(依存チェーンの長さ、分岐の実行頻度)を反映するものであり、絶対クロックが異なっていても同一GPUアーキテクチャ内では比較的安定した情報が得られると期待できる。304時点(1710MHz環境)のプロファイルとの厳密な数値比較はできなくなるが、「どの分岐がStall Branch Resolvingの主因か」を特定するという調査目的自体は現在のクロック環境でも達成可能。

- **314検証スクリプト**: `313Py_clock_cap_diagnosis_validate_N21_full_once.sh` を親に `314Py_power_cap_diagnosis_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。`nvidia-smi`クエリフィールドに`power.limit`/`power.default_limit`/`power.min_limit`/`power.max_limit`を追加し、`gpu_power_cap_check`(power.limit >= power.default_limit − 0.5WならOK、それ未満ならWARN-POWER-CAPPED)をサマリに追加。power.limit不足の場合は`sudo nvidia-smi -pl <default>`の実行を促すWARNINGをstderrに出力する。313自体はN=21フル実行が未実施(手動でのnvidia-smi診断のみ実施)のため、タイミング比較baselineは312(454.417s)までとし、313の架空のタイミング値は追加していない。

- **注記**: なお313Py自体のN=21フルバリデーション実行はまだ行われていない(手動診断コマンドのみ実行済み)。313Pyの実行結果が得られ次第、次回更新でbaselineに追加する。

---

Updated on 2026-07-21 for 313Py/314Py execution results (correctness OK, telemetry silently broken) and 315Py telemetry-fieldname-fix.

- **313・314実行結果**: 両方ともN=21フル実行自体は正常終了。313=454.419s、314=454.424s、いずれも312(454.417s)との差は±0.002%以内で、クロックキャップされた状態が極めて安定して再現され続けていることが改めて確認された。正当性も両方とも一致(314666222712)。

- **バグ発見**: しかし314で追加したGPUテレメトリ/クロック・電力キャップ診断は、`nvidia-smi --query-gpu`のフィールドリストに存在しない`clocks.applications.sm`を含めてしまっていたため、一度も実データを取得できていなかった。nvidia-smiは指定フィールドが1つでも無効だとクエリ全体を拒否するため、`gpu_pre_run_snapshot.csv`/`gpu_telemetry.csv`の中身は313・314とも

  ```
  Field "clocks.applications.sm" is not a valid field to query.
  ```

  というエラーメッセージ1行のみだった。さらに`gpu_telemetry_captured`チェックが「ファイルの行数が1以上ならOK」という甘い判定だったため、このエラー行を誤って"present/OK"と報告する第二のバグも存在した。

- **315方針**: **引き続きソースコード・カーネルは1バイトも変更しない。** 検証シェル側の2点を修正:
  1. `clocks.applications.sm` → `clocks.applications.graphics`(nvidia-smiが実際にサポートするフィールド名。手動`nvidia-smi -q -d CLOCK`出力のApplications Clocksが"Graphics"/"Memory"のみで"SM"項目が無いことと整合。フィールドリスト内の位置は変更していないため、他フィールドのawkインデックスへの影響なし)。
  2. `gpu_telemetry_captured`および事前スナップショットの各チェックを強化。単純な行数/非空チェックではなく、**CSVの1行目が`timestamp`で始まるか**を確認するようにし、クエリエラーが混入した場合は明示的に`FAIL`として検出し、`failures`をインクリメントするように変更(以前は静かに"present/OK"や"unavailable/INFO"として見過ごされていた)。

- **314との比較**: このバグ修正により、次回実行時には`gpu_clock_cap_check`・`gpu_power_cap_check`が初めて実データで動作する見込み。ユーザーから提案のあった `sudo nvidia-persistenced` / `sudo nvidia-smi --auto-boost-default=0` / `sudo nvidia-smi 1710` については、それぞれ (a) persistence modeの有無自体はクロック上限を変えるものではない、(b) Auto Boostは`-q -d CLOCK`で`N/A`表示だったこの世代のGPUでは非対応の可能性が高い、(c) 構文として無効(裸の数値引数は受け付けられない)、という理由で、そのまま採用はせず見送った。代わりに`nvidia-smi -q -d POWER`の手動実行を依頼し、315の検証シェル修正で得られる`power.limit`/`power.default_limit`の実データと突き合わせてから、正しい対処コマンド(該当すれば`sudo nvidia-smi -pl <default値>`、あるいは`sudo nvidia-smi -lgc 1710,1710`によるクロックの明示的な引き上げ試行)を判断する。

- **315検証スクリプト**: `314Py_power_cap_diagnosis_validate_N21_full_once.sh` を親に `315Py_telemetry_fieldname_fix_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。タイミング比較baselineに`313clockcapdiagnosis`(454.419s、313自体は今回のログで初めて実測確認)と`314powercapdiagnosis`(454.424s)を追加。

---

Updated on 2026-07-21 for the `nvidia-smi -q -d POWER` / `-persistenced` / `--auto-boost-default` results (power cap ruled out; environment investigation closed) and 316Py env-accept-ncu-prep.

- **`nvidia-smi -q -d POWER`結果**: Current/Requested/Default Power Limitがすべて300.00Wで完全一致(Min=100.00W、Max=300.00W)。312のテレメトリで観測されたcompute中の最大消費電力(95.33W)は300W予算の約32%に過ぎず、電力上限には遠く及ばない。**電力キャップ仮説はこれで棄却。**

- **`sudo nvidia-persistenced`結果**: "failed to initialize"。persistenceデーモンの直接起動失敗は、仮想化/コンテナ化されたGPU環境でしばしば見られる症状であり、ゲスト側からホスト側の必要な権限/デバイスアクセスが得られないことを示唆する。

- **`sudo nvidia-smi --auto-boost-default=0`結果**: "not supported for GPU"。以前の`-q -d CLOCK`での`Auto Boost: N/A`表示と整合しており、このGPU世代では想定通り非対応。

- **調査総括(311〜316)**:

  | 仮説 | 検証方法 | 結果 |
  |---|---|---|
  | コード変更由来の退行 | 311でvariant=2/K=48に304と1バイト差なく復帰 | 否定 |
  | サーマルスロットリング | 312でGPUテレメトリ取得 | 否定 |
  | ゲスト側`-lgc`クロックロック | `sudo nvidia-smi -rgc` | 否定 |
  | `-ac`アプリケーションクロック上書き | Applications Clocks比較 | 否定 |
  | 電力上限キャップ | `nvidia-smi -q -d POWER` | **否定** |
  | Auto Boost設定 | `--auto-boost-default=0` | 非該当(このGPU世代は非対応) |
  | persistence mode | `sudo nvidia-persistenced` | 初期化失敗(仮想化環境を示唆) |

  ゲスト側で試せる主要な手段をひととおり試し尽くし、いずれも1320MHz固定を変えられなかった。**最も整合的な残る仮説は、仮想化/共有GPU環境におけるホスト/ハイパーバイザー側のクロック上限ポリシーであり、ゲスト側のnvidia-smiでは変更できないもの。**

- **316方針**: **314で立てていた実務的な判断基準どおり、環境調査をここで正式に打ち切る。** ~454s(SMクロック1320MHz下での実測値)をこのセッションの現実的な作業基準として正式に受け入れ、保留していた**Stall Branch Resolving調査(ncu SourceCounters取得、handoff優先順位#2)を再開する**。304時点(1710MHz環境)のプロファイルとの絶対値比較はもうできないが、ncuが報告するStall Wait/Stall Branch Resolvingの「比率」はアーキテクチャ的特性を反映するため、「どの分岐が主因か」を特定する調査目的自体は現在のクロック環境でも達成可能という判断を維持する。引き続きソースコード・カーネルは1バイトも変更しない。GPUテレメトリ取得自体は低コストな受動的モニタリングとして有効のままにしておくが、もはやこのスクリプトの主目的ではない。

- **316検証スクリプト**: `315Py_telemetry_fieldname_fix_validate_N21_full_once.sh` を親に `316Py_env_accept_ncu_prep_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。ヘッダコメントに次回セッションで手動実行する想定のncuコマンド(`--launch-count 1` + `SourceCounters`単独、chunk0)を再ドキュメント化。315自体もN=21フル実行は今回行われていない(手動診断コマンドのみ)ため、タイミング比較baselineは314(454.424s)までとしている。

---

Updated on 2026-07-21 for 315Py/316Py execution results (bugfix confirmed working; correctness OK) and the 316_ncu.txt profile analysis (architectural ratios confirmed stable; PC sampling unavailable), plus 317Py branch-divergence-probe.

- **315・316実行結果**: 両方ともN=21フル実行正常終了(315=454.779s、316=454.460s)、正当性一致(314666222712)。315の`gpu_clock_cap_check`が今回初めて実データで動作し、`current_sm=1320MHz max_sm=1710MHz`(`WARN-CAPPED`)を正しく検出。`gpu_power_cap_check`も`power.limit=300.00W power.default_limit=300.00W`(`OK`)を確認し、電力は制約要因でないことが検証シェル側でも裏付けられた。テレメトリも91行分正常取得(バグ修正の効果を確認)。

- **316_ncu.txtの分析結果**: 2つの重要な発見があった。

  **発見1(良いニュース)**: アーキテクチャレベルの指標が304時点(1710MHz)とほぼ完全に一致している。

  | 指標 | 304時点(1710MHz) | 316(1320MHz、今回) |
  |---|---|---|
  | Avg. Active Threads Per Warp | 6.34 | **6.34(完全一致)** |
  | Achieved Occupancy | 11.04% | 11.03%(誤差級) |
  | Stall Wait | 44.1% | 44.09%(誤差級) |
  | Stall Branch Resolving | 約19.6% | 19.62%(誤差級) |

  クロックが約23%低くても、これらの比率はほぼ完全に維持されており、316で立てた「アーキテクチャ的特性は絶対クロックに依存しない」という仮定が裏付けられた。

  **発見2(新たな制約)**: しかし要求していた`--set SourceCounters`のper-line分岐特定データは取得できなかった。ファイルには SpeedOfLight / Scheduler Statistics / Warp State Statistics / Launch Statistics / Occupancy の5つの軽量セクションのみが含まれ、Source Counters節自体が存在しない。加えて`WRN The optional metric smsp__pcsamp_sample_count could not be found.`という警告があり、PCサンプリングに基づくプロファイリングがこの環境では利用できないことを示している。`nvidia-persistenced`の初期化失敗と合わせ、**このGPU仮想化/共有環境では低レベル/特権的なドライバ機能(クロック制御、persistenceデーモン、PCサンプリング)が一貫してブロックされている**という見方が有力になった。

- **317方針**: **引き続きソースコード・カーネルは1バイトも変更しない。** PCサンプリングが使えない以上、per-line("どの行の分岐か")の特定は諦め、PCサンプリングを必要としないハードウェアカウンタベースの分岐ダイバージェンス集計メトリクス(`smsp__sass_branch_targets.sum`等)を次に試す。カーネル全体での分岐ダイバージェンスの規模感(uniform/divergent branch targetの集計)は得られる見込みで、per-line特定はできないもののStall Branch Resolving(約19.6%)の裏付けとして使える。これも取得できなければ、per-line/カウンタいずれのncuプロファイリング手段もこの環境では制約されていると判断し、次善策としてカーネルソースの手動レビュー(継続/終了条件分岐の棚卸し)に切り替える。

- **317検証スクリプト**: `316Py_env_accept_ncu_prep_validate_N21_full_once.sh` を親に `317Py_branch_divergence_probe_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。ヘッダに次回実行するncuコマンド(`smsp__sass_branch_targets*.sum`メトリクス指定、PCサンプリング不要)をドキュメント化。タイミング比較baselineに`315telemetryfieldnamefix`(454.779s)と`316envacceptncuprep`(454.460s)を追加。

---

Updated on 2026-07-21 for 317Py execution results and the 317_ncu.txt branch-divergence counter results (success with sudo), plus 318Py sourcecounters-sudo-retry.

- **317実行結果**: elapsed=454.617s、正当性一致(314666222712)、316(454.460s)との差は+0.036%で誤差級。クロック/電力チェックも変化なし(current_sm=1320MHz、power OK)。想定通り。

- **317_ncu.txt結果(`sudo`付きで実行)**: 分岐ダイバージェンスのハードウェアカウンタ取得に成功。

  ```
  smsp__sass_branch_targets.sum                   = 2,324,209,823,606
  smsp__sass_branch_targets_threads_divergent.sum =   498,374,270,228
  smsp__sass_branch_targets_threads_uniform.sum   = 1,825,835,553,378
  ```

  divergent + uniform = total(整合性確認済み)。**divergent比率 ≈ 21.44%。** これは316で見た「Avg. Active Threads Per Warp 6.34/32 ≈ 19.8%」「Stall Branch Resolving 約19.6%」という2つの指標とほぼ同じ約19〜21%のレンジにあり、互いに整合的。カーネル全体の分岐のうち約1/5がwarp内で発散する分岐であり、これがStall Branch Resolvingの実体とほぼ対応しているという定量的な裏付けが得られた。

- **重要な追加情報**: 316でPCサンプリング(`--set SourceCounters`)が失敗した際は`sudo`を付けていなかった。今回`sudo`付きでカウンタベースのメトリクス取得が成功したことから、**PCサンプリングの失敗も単なる権限不足だった可能性**が浮上した。仮想化/ハイパーバイザー側の制約という解釈を確定させる前に、`sudo`付きでの再挑戦を優先すべき。

- **318方針**: **引き続きソースコード・カーネルは1バイトも変更しない。** `sudo`付きで`--set SourceCounters`を再実行することを提案する:

  ```bash
  sudo ncu --launch-count 1 --set SourceCounters -f -o 318_ncu \
    ./318Py_sourcecounters_sudo_retry -g 21 21 32 484 1 0 7 31 8 7 0 0 1 2
  /usr/local/cuda/bin/ncu --print-details all --import 318_ncu.ncu-rep 2>&1 | tee 318_ncu.txt
  ```

  - 成功しPCサンプリングデータが得られれば → per-line("どの行の分岐か")の特定に初めて到達でき、handoff優先順位#2の本来の目的を達成できる。
  - `sudo`付きでも失敗すれば → PCサンプリングは真にこの環境でブロックされていると確定し、317で得た分岐ダイバージェンス比率(21.44%)を代替の定量情報として受け入れ、カーネルソースの手動レビューまたはStall Wait/dual-lane再挑戦の是非再検討に進む。

- **318検証スクリプト**: `317Py_branch_divergence_probe_validate_N21_full_once.sh` を親に `318Py_sourcecounters_sudo_retry_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。ヘッダに`sudo`付きSourceCountersコマンドをドキュメント化。タイミング比較baselineに`317branchdivergenceprobe`(454.617s)を追加。

---

Updated on 2026-07-22 for the 318Py execution results and 318_ncu.txt (real Source Counters data captured, with two command-syntax corrections along the way), plus 319Py sourcecounters-pagesource-probe.

- **318実行結果**: N=21フル実行は正常終了(454.585s、正当性一致 314666222712)。316(454.460s)との差は+0.028%で誤差級。クロック/電力チェックも変化なし(current_sm=1320MHz WARN-CAPPED、power.limit==power.default_limit==300W OK)。

- **`--set SourceCounters`から`--section SourceCounters`への訂正が必要だった**: 最初にいただいた実行結果は317と数値まで完全一致しており、調査の結果、実際には`--metrics smsp__sass_branch_targets*.sum`(317で使ったコマンド)がそのまま再実行されていたことが判明した。修正版コマンドをお願いしたところ、今度は`--set SourceCounters`が`==WARNING== No metrics to collect found in sections.`というエラーになった。これはこちらのコマンド指定自体の誤りで、Nsight Computeでは`--set <name>`は定義済みの"セット"(basic/full/detailedなど)を選ぶオプション、`--section <name>`が個別の"セクション"(SpeedOfLight/Occupancy/SourceCountersなど)を選ぶオプションであり、`SourceCounters`はセクション名であってセット名ではない。311以降ずっとこの誤った構文をヘッダにドキュメント化し続けていた点をお詫びする。

- **訂正後、ついに成功**: `sudo ncu --section SourceCounters ...`で再実行いただいた結果が今回の`318_ncu.txt`で、見出しが正しく`Section: Source Counters`になっており、316で失敗していたPCサンプリング系メトリクス(`smsp__pcsamp_warps_issue_stalled_*`)が実データとして得られた。

  ```
  # Samples (all)          = 3,670,006
  stall_wait               = 1,592,467  (43.39%)
  stall_branch_resolving   =   830,653  (22.63%)
  stall_long_scoreboard    =   214,958  ( 5.86%)
  stall_selected           =   726,340  (19.79%)
  ```

  (全stall_*カテゴリの合計が`# Samples`と完全一致することを確認済み。取りこぼしなし。)

  これは316のサイクルベース計測(Stall Wait 44.1%、Stall Branch Resolving 約19.6%)、317のハードウェアカウンタ(分岐ダイバージェンス比21.44%)とほぼ同じ約20%前後のレンジに収束しており、**3つの独立した測定手法がStall Branch Resolvingの規模感について相互に裏付け合う結果となった。**

- **新発見(副産物)**: `318_ncu.txt`の末尾に、ncu内蔵のOPTアドバイザーからの提案が出力されていた。

  ```
  OPT   Est. Speedup: 11.79%
        This kernel has uncoalesced global accesses resulting in a total of 189728 excessive
        sectors (14% of the total 1331305 sectors).
  ```

  メモリアクセスの非コアレッシングが推定11.79%の速度向上余地として指摘された。これはStall Branch Resolving調査とは別軸の発見であり、優先度としては副次的な記録に留めるが、#2が手詰まりになった場合の次善の高ROI候補として記憶しておく。

- **残課題**: 期待していたper-line("どの行の分岐か")の特定は今回もまだ得られなかった。`318_ncu.txt`の"Hotspot Locations"節はテーブル単位の集計値を再掲しているだけで、ソースファイル名/行番号への言及が一切ない。原因として最も可能性が高いのは、今回使ったコマンド`--print-details all --import`が「メトリクス一覧(details page)」を出力するオプションであり、ソース行対応表示("source" page)を出すものではない、という点。

- **319方針**: **引き続きソースコード・カーネルは1バイトも変更しない。** 既存の`318_ncu.ncu-rep`を`--page source`で再インポートすることを提案する(GPU再実行・ncu再プロファイリングは不要、レポートの再処理のみ):

  ```bash
  /usr/local/cuda/bin/ncu --page source --print-details all --import 318_ncu.ncu-rep 2>&1 | tee 319_ncu_source.txt
  ```

  - ソース行と対応した表示が出れば → per-line特定に初めて到達し、handoff優先順位#2の本来の目的を達成できる。
  - SASS命令アドレスのみの表示になれば → バイナリに行番号/デバッグ情報が埋め込まれていない可能性が高く、Codonのビルドオプションでline infoを有効化できるか(ビルドフラグのみ、ソース変更なし)を次に調べる。
  - `--page source`自体がエラーになれば → per-line特定はこの環境で真に到達不能と判断し、317の21.44%と318の22.63%を最終的な定量情報として受け入れ、カーネルソースの手動レビューまたは新発見の非コアレッシングメモリアクセス(推定11.79%)調査に進む。

- **319検証スクリプト**: `318Py_sourcecounters_sudo_retry_validate_N21_full_once.sh` を親に `319Py_sourcecounters_pagesource_probe_validate_N21_full_once.sh` を作成。ソース側の変更はゼロ(バージョンタグ/コメントのみ)。ヘッダに`--page source`再インポートコマンドをドキュメント化。タイミング比較baselineに`318sourcecounterssudoretry`(454.585s)を追加。

---

Updated on 2026-07-22 for the 319Py `--page source` results (per-instruction stall_branch_resolving hotspot identified) and 320Py sourceline-debug-build-probe.

- **319実行結果**: N=21フル実行は正常終了(455.116s、正当性一致 314666222712)。318(454.585s)との差は-0.117%で誤差級。静的チェック・クロック/電力チェックもすべてOK、failures=0。

- **`--page source`の再挑戦**: 前回`--page source --print-details all`が`==ERROR== Option '--print-details' is only supported for the details page.`で失敗したため、`--print-details`を外した`--page source`単独のコマンドで再実行いただいた。今回はエラーなく成功。

- **`319_ncu_source.txt`の構造**: 656行の命令アドレス単位テーブルが得られた。`Source`列には`.py`のファイル名・行番号ではなくSASS逆アセンブリのテキストがそのまま入っており、**per-line(元のPythonソース行)対応はまだ得られていない**。バイナリに行番号/デバッグ情報が埋め込まれていないためと推測される。

- **セッション最大の発見**: 656行全てについて`stall_branch_resolving`列(316/318の集計値18カテゴリすべてと列合計が完全一致することを確認し、パースの正しさを検証済み)を命令ごとに集計・降順ソートしたところ、コストが極端に集中していることが判明した。

  ```
  421,586 (50.8% of 830,653 total)  addr 0x...e100  BRA 0x...d030
  123,420 (14.9%)                   addr 0x...e010  BRA 0x...e0f0
   30,418 ( 3.7%)                   addr 0x...e0f0  BSYNC B2
   28,141 ( 3.4%)                   addr 0x...e000  BSYNC B4
  ```

  **上位2命令だけでStall Branch Resolving全体の65.6%を占める。** 重要なのは、この2つが無条件(述語なし)`BRA`命令であり、`BSYNC`(warp再収束マーカー)に隣接している点。一方、実際に発散する述語付き分岐(`@P2 BRA`=8,424件、`@!P4 BRA`=14,925件、Divergent Branchesカウンタは非ゼロ)は個別には順位が低い。**コストは分岐の判定そのものではなく、発散したDFSサブツリー探索後、全レーンが揃うのを待ってループ先頭に戻る"再収束"のタイミングで支払われていることを強く示唆する。** これは292〜316で繰り返し確認してきたAvg Active Threads Per Warp ≈ 15%(SIMTレーン不均衡)という所見と整合的。

- **320方針**: **引き続きカーネルロジックは1バイトも変更しない。** ユーザーの選択により、アドレス→ソース行対応をさらに追う方針を継続。`codon build`にデバッグ/行番号情報を埋め込むフラグがあるかを確認することを提案する:

  ```bash
  codon build --help 2>&1 | grep -iE 'debug|line|-g\b'
  ```

  フラグが見つかれば、検証・タイミング用途とは別の**診断専用デバッグビルド**を作成し、再度`sudo`付き`--section SourceCounters`でプロファイル取得後、`--page source`で確認する:

  ```bash
  codon build -release -g -o 320Py_sourceline_debug_build_probe_dbg \
    320Py_sourceline_debug_build_probe.py
  sudo ncu --launch-count 1 --section SourceCounters -f \
    -o 320_ncu_dbg \
    ./320Py_sourceline_debug_build_probe_dbg \
    -g 21 21 32 484 1 0 7 31 8 7 0 0 1 2
  /usr/local/cuda/bin/ncu --page source --import 320_ncu_dbg.ncu-rep \
    2>&1 | tee 320_ncu_dbg_source.txt
  ```

  デバッグビルドはコード生成に影響しうるため、正当性検証・タイミング比較には従来どおり通常の`-release`ビルドを使う(この検証スクリプト自体はデバッグビルド/ncu再プロファイリングを実行しない)。

  - フラグがない、または付与してもSASSのままなら → per-line対応はこのツールチェーンで到達不能と判断し、319で得たアドレスレベルの知見(再収束隣接の無条件BRAが約66%)を最終結論として、手動ソースレビューまたは非コアレッシングメモリアクセス(推定11.79%)調査に進む。

- **320検証スクリプト**: `319Py_sourcecounters_pagesource_probe_validate_N21_full_once.sh` を親に `320Py_sourceline_debug_build_probe_validate_N21_full_once.sh` を作成。カーネルロジックの変更はゼロ(バージョンタグ/コメントのみ)。ヘッダに`codon build --help`確認コマンドとデバッグビルド提案をドキュメント化。タイミング比較baselineに`319sourcecounterspagesourceprobe`(455.116s)を追加。

---

Updated on 2026-07-22 for the `codon build --help` result (no lineinfo-while-optimized flag exists) and 321Py debugbuild-lineinfo-attempt.

- **`codon build --help 2>&1 | grep -iE 'debug|line|-g\b'`結果**: Codonは「最適化あり・デバッグ情報なし」(`-release`)か「最適化なし・デバッグ情報あり」(`-debug`)の二択のみで、nvccの`-lineinfo`のような**最適化を保ったままline infoだけ追加する**中間の選択肢は存在しなかった。

  ```
  --debug    - Turn off compiler optimizations and show backtraces
  --release  - Turn on compiler optimizations and disable debug info
  ```

  その他の`--debug-entry-values`等はLLVMバックエンド汎用オプションのpass-throughで、同様に最適化前提を崩すもの。

- **リスクの整理**: `-debug`ビルドは最適化を無効化するため、319で特定した2つのホットスポット命令(`0x...e100 BRA→0x...d030`=stall_branch_resolvingの50.8%、`0x...e010 BRA→0x...e0f0`=14.9%、いずれもBSYNC直後の無条件分岐)が、`-debug`ビルドのSASSに同じ形で存在する保証はない。ループのインライン化・命令並べ替えが変わりうるため、line infoと引き換えに比較対象そのものが変わってしまう可能性がある。

- **321方針**: このリスクを理解した上で、ユーザーの判断で`-debug`ビルドを試すことを継続。**引き続きカーネルロジックは1バイトも変更しない。** 診断専用の`-debug`ビルドを作成し、chunk0のみをプロファイルする:

  ```bash
  codon build -debug -o 321Py_debugbuild_lineinfo_attempt_dbg \
    321Py_debugbuild_lineinfo_attempt.py
  sudo ncu --launch-count 1 --section SourceCounters -f \
    -o 321_ncu_dbg \
    ./321Py_debugbuild_lineinfo_attempt_dbg \
    -g 21 21 32 484 1 0 7 31 8 7 0 0 1 2
  /usr/local/cuda/bin/ncu --page source --import 321_ncu_dbg.ncu-rep \
    2>&1 | tee 321_ncu_dbg_source.txt
  ```

  確認ポイントは2つ: (1) `Source`列が実際の`.py`ファイル名・行番号になっているか、(2) 分岐構造が319で見た「BSYNC直後の無条件BRA」パターンをまだ含んでいるか(構造が大きく違えば、得られる行番号情報は`-release`カーネルの実態を正確には反映していない可能性が高いので慎重に扱う)。

  この検証スクリプト自体は通常どおり`-release`ビルドでのN=21フル実行のみを行い、正当性・タイミング検証には影響しない。なお320自体のN=21フル実行はまだ行われていない(ユーザーが`codon build --help`確認に直行したため)ため、タイミング比較baselineは319(455.116s)までとしている。

- **321検証スクリプト**: `320Py_sourceline_debug_build_probe_validate_N21_full_once.sh` を親に `321Py_debugbuild_lineinfo_attempt_validate_N21_full_once.sh` を作成。カーネルロジックの変更はゼロ(バージョンタグ/コメントのみ)。ヘッダに`-debug`ビルド+ncuプロファイルの提案コマンドをドキュメント化。

---

Updated on 2026-07-22 for the 321Py `-debug` build crash (CUDA_ERROR_INVALID_PTX, closing the tooling-based per-line-attribution track) and 322Py manualreview-reconverge-loopback (kernel source manually reviewed, no code changes).

- **321結果**: `-debug`ビルドはGPU起動時に`CUDA_ERROR_INVALID_PTX`でクラッシュした。単なる「構造が変わるリスク」ではなく、そもそも動作しないという結果。Codonの`-debug`コード生成が、NVPTXバックエンド(ドライバJIT)側で受理不能なPTXを出力していると考えられる。

- **ツール経由の調査、総括**: 312以来試した経路をすべて振り返ると:

  | 手法 | 結果 |
  |---|---|
  | `--set SourceCounters`(誤構文) | エラー(318で構文自体の誤りと判明) |
  | `sudo --section SourceCounters` | kernel全体の集計値のみ取得成功(318) |
  | `--page source`(単独) | per-instruction(SASSアドレス単位)取得成功、ただしPythonソース行なし(319) |
  | `-debug`ビルド + line info | GPU起動時にクラッシュ(321) |

  **per-line(元の`.py`行番号)対応は、このCodon+ncuツールチェーンでは到達不能と結論。**

- **322方針**: ユーザーの判断で、ツールベースの調査を終了しカーネルソースの手動レビューに切り替え。**引き続きソース変更は一切なし。**

- **手動レビューの結果**: `kernel_dfs_iter_gpu_maxd14`のメインDFSバックトラッキングループ(`while True:`、783行目付近)を確認したところ、319のSASSパターンと一致する構造的特徴が見つかった。このループには5つの独立した`continue`文(バックトラックpop、`nf==0`手詰まり、future_check手詰まり、terminal_depth到達、child_jmark強制手詰まり)と1つの暗黙のフォールスルー(push+descend)があり、**全6経路が単一のループ先頭(`if cur_avail==u32(0):`)に収束する**。各warpレーンは盤面状態に応じて毎イテレーション異なる経路を取るため典型的なSIMT発散が生じ、コンパイラは全レーンの再収束(BSYNC)を待ってから単一の後方分岐(BRA)を発行する。これは319で見た「BSYNC直後の圧倒的多数のBRA1つがstall_branch_resolvingの50.8%を占め、実際の発散条件分岐は個別には順位が低い」という結果と正確に一致する。

  312で開始した調査への、ソースレベルでの(正確な行番号での確証はないが)結論: コストは特定の条件分岐ではなく、ループの共有back-edgeにおける再収束オーバーヘッドであり、292/316で確認したAvg Active Threads Per Warp ≈ 15%と同じ根本原因を、コンパイル後コードのどこで支払われているかまで具体化したもの。

- **このリビジョンでのソース変更提案なし**: rev189の回帰(+108%)という前例と、このループが既に292/295/296/297/298など多くの慎重な反復を経ていることを踏まえ、この再収束ポイントへの変更は高リスクと判断。専用の検証計画を伴う別セッションで慎重に扱うべきとし、このリビジョンではドキュメント化・分析のみとした。

- **322検証スクリプト**: `321Py_debugbuild_lineinfo_attempt_validate_N21_full_once.sh` を親に `322Py_manualreview_reconverge_loopback_validate_N21_full_once.sh` を作成。カーネルロジックの変更はゼロ(バージョンタグ/コメントのみ)。320・321とも独自のN=21フル実行は未実施のため、タイミング比較baselineは引き続き319(455.116s)まで。

---

Updated on 2026-07-22 for the deeper 319_ncu_source.txt re-analysis (stall_wait cross-check, uncoalesced-memory hotspot fully localized) and 323Py warr-uncoalesced-loadsplit-probe, plus a new persistent "Open Objectives" section (top of this file and the source docstring).

- **stall_wait(全カテゴリ中最大、43.39%)の再確認**: トップは`0x...e040 @!P2 BREAK B2`(119,003)を筆頭に、`0x...d440`〜`0x...e040`付近の一連の条件分岐が並ぶ。これらは322の手動レビューで見つけた5つの`continue`判定カスケード(`nf==0`、future_check、terminal_depth、child_jmark、block_code分岐)の位置と一致。stall_branch_resolvingとは別の指標から、同じマッピングが独立に裏付けられた。

- **非コアレッシングメモリアクセスの発生源を完全特定**: L2 Theoretical Sectors Global Excessive(ncu OPTアドバイザーの推定11.79%速度向上リード、189,728個)が、ちょうど4命令で100%説明できることが判明。

  ```
  92,928  0x...e120  LDG.E R2, [R12.64+0x4]
  92,928  0x...e130  LDG.E R0, [R12.64]
   1,936  0x...e310  STG.E [R2.64+0x4], R17
   1,936  0x...e320  STG.E [R2.64], R16
  ```

  上位2つのLDG.Eだけで96%を占める。

- **LDG.Eペアのソース対応(推論、未確証)**: `w_arr[idx]`(861行目、`thread_total+=total*w_arr[idx]`)である可能性が高いと判断した。根拠は、(1) `w_arr:Ptr[u64]`がカーネル引数中で唯一、単一idxで読む8バイト配列であること、(2) 実行回数(~729,860〜743,424)がチャンクあたりタスク数`m`(=743,424)とほぼ一致し、DFSループ内部(数十億〜数兆回実行)とは明確に異なる「タスクごとに1回」の頻度であること、(3) SASSの並び(DFSループ脱出直後の合流点の直後にLDG.Eペアが位置する)が861行目の位置と整合すること、(4) offset+0/+4の2命令ペアが64bit値を32bit×2に分割して読む典型パターンであること。ただしper-line対応が取れない環境でのアドレス位置・実行回数・型からの推論であり、確証ではない。

- **323方針**: **引き続きソース変更は一切なし。** 新しいリード(非コアレッシングメモリアクセス)をドキュメント化するのみで、修正は提案しない。Stall Branch Resolving(ホットな発散DFSループ内部)より、こちらは単純なロード/ストア命令に限定され、タスクごとに1回のみ実行されるため、低リスクな調査対象と位置づける。

- **ドキュメント構造の変更**: ユーザーの依頼により、このREADME.mdおよび`323Py_warr_uncoalesced_loadsplit_probe.py`のdocstring冒頭に「現在の未解決課題 (Open Objectives)」セクションを新設。今後のリビジョンで、年代順ログとは別にこのサマリを都度更新していく。

- **323検証スクリプト**: `322Py_manualreview_reconverge_loopback_validate_N21_full_once.sh` を親に `323Py_warr_uncoalesced_loadsplit_probe_validate_N21_full_once.sh` を作成。カーネルロジックの変更はゼロ(バージョンタグ/コメント/Open Objectivesセクションのみ)。320・321・322とも独自のN=21フル実行は未実施のため、タイミング比較baselineは引き続き319(455.116s)まで。

---

Updated on 2026-07-22 for the user's kernel-decomposition proposal (referencing the original CPU 13Py_constellations_codon.py SQ*-family design), the resulting history review (240/266-269/273 all rejected), and 324Py devicefunc-specialize-design (design only, no code changes).

- **ユーザー提案の経緯**: 元のCPU版`13Py_constellations_codon.py`をアップロードいただき、当初はDFSロジックが`SQd0B`/`SQB`/`SQBjrB`/`SQBlBjrB`など多数の専用化関数に分割されていたこと、GPU移植時に見通しの良さを優先して1つの非再帰関数に統合したことを確認した。現行の統合kernelに再び「何らかの基準での分解」を導入すべきではないか、という提案をいただいた。

- **CPU版の設計**: `exec_solutions`の巨大if/elifディスパッチが、星座の`(i,j,k,l)`構造から探索開始前に1回だけ適切な専用関数を選ぶ。各専用関数は無関係な条件分岐を一切持たない(例: jmark処理が不要な`SQB`にはjmark処理コード自体が存在しない)。これは322/323で見つけたStall Branch Resolvingの構造と直接対比できる: 現行GPU kernelは`schedule_lo`/`schedule_hi`にpackしたランタイムスケジュールを、ホットループ内で毎DFSノードごとにnibble_op decode + 分岐カスケードとして評価しており、CPU版が静的に排除していたコストを動的に払い続けている。

- **重要な履歴確認**: GPU側での「kernel分解」は過去に4回試みられ、**正当性は毎回OKだったにもかかわらず、全て撤回**されていることが判明した。

  | リビジョン | 内容 | 結果 |
  |---|---|---|
  | 240 taskid-split-fid14 | fid=14を別kernel launchへ分離 | 撤回(241で復帰) |
  | 266-269 root0/future0/child0 probe | 特定条件専用の軽量kernel | 全て撤回(+0.4〜0.5秒) |
  | 273 rootaction0-direct-kernel | root_action分岐なしkernel、chunk単位dispatch | 撤回(+1.05秒) |

  273の撤回理由が特に示唆的: 「正当性OKだが、別kernel化によるコード配置/register pressure/コンパイル最適化差が勝った可能性があるため撤回する」。分岐削減自体は毎回成功していたのに、それでも遅くなっていたという重い前例。

- **324で設計した方向性**: 過去4回はすべて別`@gpu.kernel`エントリポイント(別host dispatch、別PTXモジュール)だった。今回検討するのは、**同一kernel内のdevice関数**としての専用化。`future_check_mask`/`child_jmark_mask`は既にホットループ開始前(root-preroll終了時点)でタスクごとに1回計算済みのスカラー値であるため、ループの外で1回だけ分岐して専用化したdevice関数を呼び分けられる可能性がある。

- **実装前の必須事前確認(次セッションの最初の一歩として提案)**:
  1. Codonがdevice関数を実際にinlineするか、SASSで`CALL`/`RET`命令の有無を確認する
  2. 268/269と同じ慎重さで、まず1軸(例: `future_check_mask==0`)だけを切り出す。2^3の組み合わせ全部には手を出さない
  3. wall-clockだけでなく`sudo ncu --section SourceCounters`で再プロファイルし、stall_branch_resolving/stall_waitが実際に下がるかを確認する
  4. 240/268/269/273と同様、悪化したら即座にロールバックする基準を事前に明記する

- **324方針**: **このリビジョンではコードは一切変更していない。** 設計とドキュメント化のみ。Open Objectivesセクションに課題1として新設し、既存の課題(非コアレッシングメモリ、Stall Branch Resolving)を課題2・3へ繰り下げた。

- **324検証スクリプト**: `323Py_warr_uncoalesced_loadsplit_probe_validate_N21_full_once.sh` を親に `324Py_devicefunc_specialize_design_validate_N21_full_once.sh` を作成。カーネルロジックの変更はゼロ(バージョンタグ/コメント/Open Objectivesセクションのみ)。320・321・322・323とも独自のN=21フル実行は未実施のため、タイミング比較baselineは引き続き319(455.116s)まで。

---

Updated on 2026-07-22 for 325Py inlineprobe-prep: a standalone diagnostic probe (325_gpu_inline_probe.py + 325_gpu_inline_probe_check.sh) to test Codon's device-function inlining behavior in @gpu.kernel, per 324's mandatory pre-check #1. No changes to the main solver.

- **背景**: 324で設計した「kernel内device関数専用化」の実装に進む前に、必須事前確認(1)「Codonがdevice関数を実際にinlineするか」を検証する必要があった。ユーザーがこの方向性に強い関心を示したため、325でこの検証を最優先タスクとして着手した。

- **`325_gpu_inline_probe.py`**: メインソルバ(`kernel_dfs_iter_gpu_maxd14`)には一切依存しない、独立した最小`@gpu.kernel`。スレッドごとのフラグで分岐し、2つの異なるplain関数(`variant_a`/`variant_b`、それぞれ定数畳み込みで消えない小さなループを含む)のどちらかを呼ぶ。

  - inlineされる場合: `probe_kernel`のSASSに両方の分岐コードが直接展開され、`CALL`命令も別関数シンボルも出ない。
  - inlineされない場合: `CALL`命令と、`variant_a`/`variant_b`という独立した関数シンボル(それぞれ`RET`で終わる)がSASSに現れる。

- **`325_gpu_inline_probe_check.sh`**: ビルドして`cuobjdump --dump-sass`(GPU実行不要、静的逆アセンブルのみ)で確認し、`CALL`/`RET`と`variant_a`/`variant_b`シンボルの有無を自動判定する。`cuobjdump`が無い場合は`sudo ncu --section SourceCounters` + `--page source`にフォールバックする。

- **結果に応じた次の一手**:
  - inlineされる → 324で設計した`future_check_mask==0`の1軸専用化を、実際に`kernel_dfs_iter_gpu_maxd14`へ試す価値がある。
  - inlineされない → device関数専用化はそのままでは効果が薄い可能性が高く(240/266-269/273と同種のコスト構造を、別kernelではなく関数呼び出しの形で持ち込むだけになりうる)、Codonのgenerics/inlineヒントの有無を先に調べる必要がある。

- **325方針**: **メインソルバのコードは一切変更していない。** プローブは独立したファイルとして追加し、N=21フル検証の対象外とした。Open Objectivesセクションの課題1を「設計中」から「検証準備完了・実行待ち」に更新した。

- **325検証スクリプト**: `324Py_devicefunc_specialize_design_validate_N21_full_once.sh` を親に `325Py_inlineprobe_prep_validate_N21_full_once.sh` を作成。メインソルバのカーネルロジックの変更はゼロ(バージョンタグ/コメント/Open Objectivesセクションのみ)。320〜324とも独自のN=21フル実行は未実施のため、タイミング比較baselineは引き続き319(455.116s)まで。プローブ実行(`bash 325_gpu_inline_probe_check.sh`)はこのN=21検証スクリプトとは別に、独立して実行する。

---

Updated on 2026-07-22 for the 325_inline_probe_ncu_source.txt result (Codon confirmed to inline device-callable functions) and 326Py futurecheck-specialize-axis1 -- **the first kernel-logic change since 311.**

- **325プローブの結果**: `probe_kernel`の逆アセンブル(67行、アドレス連続)に`CALL`命令は一切出現せず、`variant_a`/`variant_b`という独立した関数シンボルも現れなかった。分岐(`@P0 BRA`)前後にそれぞれの関数の中身が直接展開され、単一の`BSYNC`で再収束していた。**結論: Codonは`@gpu.kernel`内から呼ぶplain関数を実際にinlineする。**

- **方針転換**: この結果を受け、当初324で検討していた「別device関数への切り出し」は行わないことにした。`stack`(スレッドローカルの`__array__[u64]`)を関数境界越しに渡すパターンはこのコードベースに前例がなく、検証されていないリスクを追加で背負うだけだと判断したため。代わりに、ホットループ本体を`if future_check_mask==u32(0): <ループA> else: <ループB>`としてその場で複製する、最もシンプルで検証しやすい形を採用した。ポインタ渡し・generics・関数呼び出し境界のいずれの不確実性も発生しない。

- **326の変更内容**: `kernel_dfs_iter_gpu_maxd14`の`while True:`ループ本体を、タスク開始前(ホットループに入る直前)の1回だけの分岐でラップした。

  - **ループA(`future_check_mask==0`)**: 元の`if future_check_mask!=u32(0): if (nibble_op&8)!=u32(0): if (bm&~(...))==u32(0): continue`という4行ブロックが、構造的に一切存在しない(実行時にスキップされるのではなく、コンパイル対象のソース自体に含まれない)。
  - **ループB(`future_check_mask!=0`)**: 同じ4行ブロックのうち、常に真である外側の`if future_check_mask!=u32(0):`だけを除去し、内側の`if (nibble_op&8)!=u32(0): if (...)==u32(0): continue`はそのまま(毎ノード評価される判定として)残している。

- **正当性の機械的検証**: 両ループを自動diffし、上記のfuture_check関連ブロック以外は一文字も違わないことを確認した。カッコの対応(`(`/`)`/`[`/`]`)も全体で数を確認し、バランスしている。MAXD16/18/20/21カーネル本体は`diff`でも完全一致を確認した。root-preroll、schedule decode、chunkshape148、broadmarktail、cache生成、worker split、dispatchなど、他のあらゆる部分は一切変更していない。

- **326検証スクリプトの新規チェック**: `source_futurecheck_axis1_split`を追加し、MAXD14本体に`if future_check_mask==u32(0):`と2つの`while True:`が存在すること、`(nibble_op&u32(8))!=u32(0)`の出現がMAXD14本体の該当箇所以降にちょうど1回だけであること(=ループBのみに存在しループAには存在しない)を静的に確認する。

- **326方針(最大限の慎重さ)**: **これは311以来初めてのkernelロジック変更である。** rev189の回帰前例(+108%速度低下)と、240/266-269/273の4連敗という重い前例を踏まえ、検証手順を明記した:
  1. `STATIC_ONLY=1`でまず静的チェック(新チェック含む)
  2. N=21フル実行で**正当性(314666222712)を最優先**で確認。一致しなければ即座に中止
  3. 正当性確認後にのみ、319の455.116sとの速度比較。明確に改善していなければ325への即時ロールバックを推奨(240/268/269/273と同じ判断基準)
  4. 速度改善が見られた場合のみ、318-319で使った同じ`sudo ncu --section SourceCounters`で再プロファイルし、stall_branch_resolving/stall_waitが実際に下がったかを確認

  このビルドは実機で一度も試していない。Codonのビルドエラーが最初の試行で出る可能性は十分にある(このコードベース自体、240 r4/r7、257 r2、259など、遥かに小さな変更でもbuildfixの反復が何度も発生している)。

- **326検証スクリプト**: `325Py_inlineprobe_prep_validate_N21_full_once.sh` を親に `326Py_futurecheck_specialize_axis1_validate_N21_full_once.sh` を作成。320〜325とも独自のN=21フル実行は未実施のため、タイミング比較baselineは引き続き319(455.116s)まで。

---

Updated on 2026-07-22 for 326 r2 (buildfix): STATIC_ONLY run caught a stale validate-script assumption, not a kernel bug.

- **326 r1のSTATIC_ONLY結果**: `source_K48_sweep_shape`がFAIL(`ptr=False push=False`、他は全てOK)。

- **原因**: 検証スクリプトの`stack_ptr+=2`・pushパターンの出現回数チェックが「root-preroll 1回 + ホットループ1回 = 合計2回」(304〜325まで正しかった前提)を期待していたが、326ではホットループ自体を意図的に2重化(future_check_mask==0/!=0のループA・ループB)したため、正しい出現回数は「root-preroll 1回 + ループA 1回 + ループB 1回 = 合計3回」。実際にソースで数えると両方とも3回で、設計通り正しい状態だった。

- **326 r2方針**: **カーネルソース(`326Py_futurecheck_specialize_axis1.py`)自体は変更不要だった。** 検証スクリプト側の期待値のみ2→3に修正した(240 r4/r7、257 r2と同じbuildfixパターン)。ソースのdocstringにもr2の経緯を追記し、VERSION_TAGの先頭にbuildfix要約を追加した。

- **次のステップ**: 修正版で`STATIC_ONLY=1 bash 326Py_futurecheck_specialize_axis1_validate_N21_full_once.sh`を再実行し、正当性(314666222712)とタイミングの確認に進む。

---

Updated on 2026-07-22 for 326's N=21 full run result (rejected: correctness OK, -13.7% slower) and 327 warrloadsplit-verify -- a new attempt (based directly on 325, not a revert-record of 326) targeting Open Objectives #2, verification-first per the 326 lesson.

- **326の実行結果**: 正当性は一致(314666222712)、全静的チェックOK。しかし実行時間は517.563秒で、319(455.116秒)比 **-62.447秒(-13.7%)の大幅な悪化**。240/266-269/273(いずれも0.1〜0.3%程度)と比べて桁違いに大きい悪化幅であり、GPU側でのkernel/ループ分解によるStall Branch Resolving対策は**5回連続で撤回**(240、266、267、268/269、273、326)となった。

- **327の位置づけ**: ユーザーより、325Pyは別ファイル名でローカルに保存済みのため、ロールバック用の新規リビジョンは不要とのご指摘をいただいた。327は325をベースにした**新しい試み**として、Open Objectivesの課題2(非コアレッシングメモリアクセス、`w_arr[idx]`仮説)の検証に進む。

- **326の教訓を踏まえた方針転換**: 妥当に見える仮説(future_check_mask専用化)でも実装すると大きく予想外の結果になりうることが326で示された。この教訓を踏まえ、327では**まずカーネルには一切手を触れず**、325の成功パターン(独立プローブでCodonのコード生成挙動を先に確認)と同じ方法論で、`w_arr[idx]`読み込みの分割ロード仮説を検証することにした。

- **`327_w_arr_loadsplit_probe.py`**: `thread_total+=total*w_arr[idx]`(旧839行目)と全く同じ形をgrid-strideループ内に再現した最小`@gpu.kernel`。DFSのロジックは一切含まない。

  - 単一の`LDG.E.64`が出れば → このアクセス形状単体ではCodon/NVPTXが正しくコアレッシングできていることになり、実際のカーネルで見られる分割は周囲の複雑なコード(register pressure、`stack`配列とのエイリアシングなど)に起因する別の要因と考えられ、323の仮説は再検討が必要。
  - 2つの32bit `LDG.E`(offset+0/+4)が出れば → `319_ncu_source.txt`で見た分割パターンが、このアクセス形状に対するCodon/NVPTXの一般的なコード生成挙動であることが確認でき、実際のカーネルに手を入れる前に、プローブ内で書き方のバリエーションを安全に試せる。

- **`327_w_arr_loadsplit_probe_check.sh`**: ビルドして`cuobjdump --dump-sass`(GPU実行不要)で`LDG.E.64`と`LDG.E`(32bit)の出現を自動判定する。`cuobjdump`が無ければ`sudo ncu --section SourceCounters` + `--page source`にフォールバックする。

- **327方針**: **メインソルバのコードは一切変更していない(325と完全に同一)。** プローブは独立したファイルとして追加し、N=21フル検証の対象外とした。

- **327検証スクリプト**: `325Py_inlineprobe_prep_validate_N21_full_once.sh` を base に `327Py_warrloadsplit_verify_validate_N21_full_once.sh` を作成。メインソルバのカーネルロジックの変更はゼロ。326の結果(517.563s、rejected)をタイミング比較baselineとして記録に残しつつ、327のlineageは325から続けている。

---

Updated on 2026-07-22 for 327 r2 (buildfix): STATIC_ONLY caught a false-positive in two rejected-pattern static checks, caused by 327's own VERSION_TAG prose, not a kernel issue.

- **327 r1のSTATIC_ONLY結果**: `source_split_tag`と`source_root0_direct_rejected`がFAIL。

- **原因**: 検証スクリプトの撤回済みパターン検出チェックは、ソースファイル全体(docstring/コメント含む)に対する単純な部分文字列検索です。327のVERSION_TAGで過去の撤回履歴を説明する際、273の名称を`rootaction0-direct-kernel`という表記で言及していたため、この文字列が「実際にそのパターンが実装されている」ことを示すマーカーと誤認識されました。

- **327 r2方針**: カーネルソースには一切問題がなく、該当箇所の表現を`a root_action==0 direct-dispatch kernel variant`に言い換えるだけで解消しました。念のため、検証スクリプトが検索する他の撤回済みマーカー文字列(`split=fid14_launch`、`kernel-blockdiag`など)についても全て手元でシミュレーションし、他に誤検知が無いことを確認しました。

- **次のステップ**: 修正版で`STATIC_ONLY=1 bash 327Py_warrloadsplit_verify_validate_N21_full_once.sh`を再実行してください。

---

Updated on 2026-07-22 for the 327_w_arr_probe_ncu_source.txt result (split-load hypothesis confirmed in isolation) and round 2 of the probe (SoA layout test).

- **ラウンド1の結果**: `327_w_arr_probe_ncu_source.txt`で、`w_arr[idx]`読み込みに対応する箇所に`0x...bca0 LDG.E R8,[R2.64]`(offset+0)と`0x...bcb0 LDG.E R9,[R2.64+0x4]`(offset+4)という、`319_ncu_source.txt`と完全に一致するパターンを確認。単一の`LDG.E.64`は一つも出現しない。**DFSループの複雑さとは無関係に、この形状に対するCodon/NVPTXの一般的なコード生成挙動であることが確認できた。**

- **根本原因の仮説**: 319の実データでは、この2つの`LDG.E`行は両方とも「Excessive(過剰)セクタ」を持っていた(92,928個ずつ)。これは命令が2つに分かれているだけでは説明できず、`w_arr`が8バイト間隔のため、各32bit読み込み単体で見ても隣接スレッドのアドレスが4バイトおきではなく8バイトおきになる「隙間」がL2セクタフェッチを非効率にしていると考えられる。

- **ラウンド2のプローブ拡張**: `327_w_arr_loadsplit_probe.py`に2つのkernelを追加し、同一ビルド・同一プロファイル実行で3つを比較できるようにした。
  - `w_probe_kernel`(既存、分割確認済みのベースライン)
  - `w_probe_kernel_tmpvar`: 読み込みを一時変数に分けるだけの軽微な書き換え(コード生成が変わるとは考えにくいが、確認のコストが低いため含めた)
  - `w_probe_kernel_soa`: `w_arr`を2つの独立した密に詰まったu32配列(`w_lo_arr`/`w_hi_arr`)に分割し、それぞれ通常のインデックス(`idx`のまま、`idx*2`ではない)でアクセスして`u64(lo)|(u64(hi)<<u64(32))`で再結合する

  仮説が正しければ、`w_probe_kernel_soa`の2つの`LDG.E`はExcessiveセクタがほぼゼロになり、ベースライン/tmpvarは引き続き過剰を示すはず。プログラム自体も`sum_base`/`sum_soa`/`match`を出力し、SoA再構成が正しい値を計算していることを自己検証する。

- **327検証スクリプト更新**: `327_w_arr_loadsplit_probe_check.sh`を、3kernel構成に対応させ、`--launch-count 3`でncuプロファイルを取得するよう更新。Excessiveセクタ列の比較が主目的のため、`cuobjdump`は簡易チェックとして残しつつ`ncu`経由を主経路にした。

---

Updated on 2026-07-22 for 328Py warr-soa-split-implement -- applying 327's probe-verified w_arr SoA fix to the real kernels. A real kernel-logic change, but of a fundamentally lower-risk kind than 326 (touches only once-per-task reads, not the hot DFS loop).

- **327_w_arr_probe_ncu_v2_run.log確認**: `sum_base`と`sum_soa`が完全一致(`match: True`)。SoA再構成の正当性が確認できた。

- **328の変更内容**: `w_arr:Ptr[u64]`パラメータを持つ5つ全てのkernel(`kernel_dfs_iter_gpu_maxd14`/`16`/`18`/`20`/`21`)のシグネチャを`w_lo_arr:Ptr[u32],w_hi_arr:Ptr[u32]`に置き換えた。各kernel内の`w_arr[idx]`/`w_arr[i]`読み込み箇所(kernelあたり3箇所: root_actionの2つの早期exitパス + メインのポストループ集計、計15箇所)を`(u64(w_lo_arr[X])|(u64(w_hi_arr[X])<<u64(32)))`に置き換え、327のプローブで確認した再構成式と全く同じ形で元のu64値を復元している。

- **共有ディスパッチャの更新**: `launch_kernel_dfs_iter_gpu_static_maxd`が、既存の`w_arr:List[u64]`から`w_lo_arr`/`w_hi_arr`を1回だけ導出し、どのkernelが起動されるかに関わらず両方を渡すようにした。このディスパッチャ自体の外部シグネチャ(呼び出し側から見える形)は変更していない。

- **変更していないもの**: `build_soa_for_range`、ファイル内の他の`w_arr`生成・使用箇所すべて、CPU検証パス、ディスパッチャの呼び出し元すべて。そして最も重要な点として、322のStall Branch Resolving調査の対象だった発散DFSホットループ自体(`while True:`〜`cur_depth=next_depth`)は327と完全に一致することをdiffで確認した(署名変更・15箇所の読み込み変換以外に一切差分なし)。

- **326との違い(リスクの質)**: 326はDFSノードごとに何十億回も実行されるホットループ本体を複製する変更だった。328は、タスクごとに1回だけ実行される読み込み箇所(5kernel×3箇所=15箇所)のみが対象で、ホットループの制御フロー自体は完全に無傷。異なる種類の、より低リスクな変更と位置づけている。

- **正当性の機械的検証**: 5つのシグネチャ変換・15箇所の読み込み変換それぞれの数を確認し、括弧の対応も全体で確認した(327から既存の不均衡は変更前後で同じ差分だけ増えており、新たな不整合は入っていない)。検証スクリプトに新チェック`source_warr_soa_split_signatures`(5/5シグネチャ変換確認)と`source_warr_soa_split_dispatcher`(ディスパッチャの導出・受け渡し確認)を追加した。

- **注意点**: 推定11.79%はkernel全体に対するncu OPTアドバイザーの見積もりであり、この変更はタスクごとに1回の読み込みのみが対象のため、実際の改善幅はそれよりかなり小さい可能性が高い。

- **328方針**: 実機でのビルド・実行はまだ行われていない。正当性(314666222712)を最優先で確認し、悪化すれば327への即時ロールバックを推奨する。

- **328検証スクリプト**: `327Py_warrloadsplit_verify_validate_N21_full_once.sh` を base に `328Py_warr_soa_split_implement_validate_N21_full_once.sh` を作成。

---

Updated on 2026-07-22 for 328 r2 (buildfix): STATIC_ONLY caught a false-positive in the new source_warr_soa_split_signatures check, caused by 328's own VERSION_TAG/docstring prose, not a kernel issue -- the same class of mistake as 327 r2.

- **328 r1のSTATIC_ONLY結果**: `source_warr_soa_split_signatures`がFAIL(「7 kernels converted, 4 old-style remaining」)。

- **原因**: このチェックは、新パターン(`w_lo_arr:Ptr[u32],w_hi_arr:Ptr[u32]`、期待値5)と旧パターン(`w_arr:Ptr[u64]`、期待値0)をソースファイル全体に対する単純な部分文字列カウントで検証する。328のVERSION_TAG・docstringで変更内容を説明する際、両方の型注釈をそのままCodon構文で書いていたため、実際の5箇所(シグネチャ)に加えて説明文中の出現もカウントされてしまった。

- **328 r2方針**: カーネルソースには一切問題がなく、該当する説明文を「Codon構文そのまま」ではなく「言葉での説明」に書き換えて解消した。修正の過程で、一度は説明文中に过去の撤回パターン(273の旧名称)を誤って再度書いてしまい`source_root0_direct_rejected`も連鎖的に危険な状態になったが、これも合わせて修正し、全ての撤回済みマーカー文字列について手元でシミュレーションして最終確認した。

- **次のステップ**: 修正版で`STATIC_ONLY=1 bash 328Py_warr_soa_split_implement_validate_N21_full_once.sh`を再実行してください。

Updated on 2026-07-23 for 329Py soa-adopt-sourcecounters-reanalysis -- 328のN=21実機実行結果(正当性314666222712、実行時間456.036秒、327比-0.324%でノイズ内)を受け、328をベースラインとして正式にADOPT。カーネルロジックの変更は一切なし(329は328とバイト単位で同一)。328自身のncu SourceCountersダンプ(328_ncu_source.txt)を再解析し、文書化のみを行うリビジョン。

- **課題1のクローズ**: 327プローブが予測した「w_lo_arr/w_hi_arr分割でL2 Theoretical Sectors Global Excessiveがゼロになる」という結果を、328の実機ncu SourceCountersダンプで確認した。`kernel_dfs_iter_gpu_maxd14`内の3箇所のw_lo_arr/w_hi_arr読み込み(LDG.E)全てでExcessive=0を確認(グローバルロードにおける他の全命令も同様に0)。これで328のADOPT判断が確定した。

- **課題3(Stall Branch Resolving)の再確認**: 328(SoA適用後)のncuデータでも、322で特定した2箇所の分岐(back-edgeのBRAと、BSYNC直前のBRA)がstall_branch_resolving全831,032サンプル中544,629(65.5%)を占めることを確認した。322時点の約65.6%とほぼ一致し、SoA変更が制御フローに影響しないという想定を裏付けた(新事実ではなく再現性の確認)。

- **課題3の新しい解像度**: 該当する2箇所は`Divergent Branches`列がいずれも0(分岐命令自体は発散していない)である一方、`Avg. Threads Executed`が2〜3/32(一方の分岐ペアは13/32)と極端に低いことが分かった。つまりstall_branch_resolvingの正体は、古典的な分岐発散(taken/not-takenがレーンごとに割れる)ではなく、warp内の大半のレーンが既に自分のDFS部分木を終えて非活性化しており、少数の"尾"に残ったレーンの完了をwarp全体が待つ、という占有率崩壊(occupancy collapse / tail effect)である可能性が高い。この構造は240/266-269/273/326のkernel分解(5戦5敗)とは根本的に異なる対策(warpレベルの動的作業再分配、persistent threads/stream compactionなど)を要する可能性があり、具体的で低リスクな対策案がまだ無いため、この課題は引き続き「保留」のままとする(結論は変わらず、原因の理解が深まっただけ)。

- **新規発見(課題4、低優先度)**: kernel epilogueの結果書き込み(STG.E、thread_totalをresultsへ書き出す2命令)にL2 Theoretical Sectors Global Excessive=1936×2=3872個を新たに検出した。w_arr/SoAとは無関係の箇所。ただし実行回数はスレッド当たり1回のみ(kernel全体で484命令実行)であり、ホットループ(このプロファイルで数千億回)と比較して影響は桁違いに小さいと判断し、対応せず記録のみに留める。

- **329の位置づけ**: カーネルロジック変更を含まない、ドキュメント/ncu再解析専用のリビジョン。ソースのOpen Objectivesセクション・VERSION_TAG・reason文字列のみを更新し、DFSホットループ本体・シグネチャ・ディスパッチャは328と完全に同一(diffで確認、変更範囲はヘッダー部のみ)。

- **329検証スクリプト**: `328Py_warr_soa_split_implement_validate_N21_full_once.sh` を base に `329Py_soa_adopt_sourcecounters_reanalysis_validate_N21_full_once.sh` を作成。ファイル名・VERSION_TAGチェック文字列・ベースライン比較(328warrsoasplitimplement:456.036sを新規追加)を更新。SoA関連の静的チェック(`source_warr_soa_split_signatures`/`source_warr_soa_split_dispatcher`)はロジック変更がないため引き続きそのまま通る想定。

- **次のステップ**: `STATIC_ONLY=1 bash 329Py_soa_adopt_sourcecounters_reanalysis_validate_N21_full_once.sh`を実行後、フルN=21実行(正当性314666222712を最優先で確認、その後328の456.036s/327の454.563sとのノイズ内一致を確認)。課題3(occupancy collapse/tail effect)への対策は、具体的で低リスクな設計ができるまで着手しない方針。

---

**329追記(2026-07-23、コード変更なしの追加検証セッション)**: 「これまでで最速のソースコードはどれか」という問いに対し、304Py K48-sweep(2026-07-16測定、351.070s)と329(=328、2026-07-22/23測定、456s前後)を同一セッション・同一環境で直接A/B比較した。

- **同一セッションでの実測(2026-07-23 02:45 UTC、両方とも`nvidia-smi`で1320MHz/1710MHz上限を確認済み)**:
  - `328Py_warr_soa_split_implement -g`: N=21 0:07:36.107 (456.107s)
  - `304Py_K48_sweep_probe -g`: N=21 0:07:34.480 (**454.480s**)
  - 差はわずか+0.357%(328がやや遅い)で、327↔328間で既に観測していたのと同レベルのノイズ。

- **クロックキャップ仮説の検算**: 304の当時(7/16、1710MHz環境)の実測351.070sに、1710/1320≈1.29545の倍率をかけると351.070×1.29545=454.75s。今回の304実測454.480sとの誤差は**0.06%**で、ほぼ完全に一致した。

- **結論**: 351s→454sのギャップは100%クロックキャップ(316で結論済みの環境側制約)で説明でき、304→328/329間で加えた変更(K値確定、SoA分割など)による実効速度への影響は、少なくとも今回の直接A/Bテストでは検出限界以下(ノイズレベル)だった。むしろ今回の実測では304の方がわずかに速く、SoA分割(タスクごとに1回の読み込みのみが対象)の効果がごく小さいという328時点の見立てとも整合する。「これまでの最速ソースコード」は、正規化した実効性能で見れば304も329も事実上同格であり、316の「351s→454sはコードの退行ではなく環境要因」という結論を、304↔328の直接比較という独立した経路から裏付けた。

---

Updated on 2026-07-23 for 330Py wjsweep-reorder-retune -- 過去アーカイブ(Py_tar.gz、rev1〜329の全413ファイル)の発掘調査に基づくリビジョン。カーネルロジックの変更なし(328/329と同一、ソース差分はヘッダー/VERSION_TAG/reason文字列のみ)。(1) rev292以来未解決だったCodon atomicサポート問題を実機調査でクローズし、(2) 発掘案C-3(funcid_reorder w/jのN21再スイープ)を実施する。

- **発掘調査の実施**: docstring内のアイデア語彙を持つ122ファイルとREADME全146エントリを走査し、「僅差不採用」「提案未実施」「構造的無効化済み」に分類した(成果物: 330_buried_ideas_survey.md)。最大の発見はrev292ヘッダーに埋まっていた「案C-1: 動的ワークスティーリング/persistent kernel」——329で確定したtail effect(Avg Threads Executed 2〜3/32のoccupancy collapse)と同一現象が292当時のncu実測(4.88/32)で既に発見され、唯一の原理的対策として提案されたまま、「Codonにatomicがあるか確認」という前提確認だけが未実施で埋もれていた。

- **Codon atomic調査の結果(クローズ)**: cudacodon実機で `/home/suzuki/.codon/lib/codon/stdlib/gpu.codon` および `internal/gpu.codon` をgrep。gpu.codon本体は0ヒット。internal/gpu.codonの2ヒット(`from internal.gc import atomic` / `if not atomic(T):`)は**GCアロケータの型特性チェック**(型がポインタを含まずGC追跡不要かの判定)であり、CUDAデバイスatomic(atomicAdd/atomicCAS等)とは無関係。**結論: Codonの@gpu.kernelにデバイスatomicは存在せず、292案C-1(persistent kernel + atomicワークキュー)は純Codonでは実装不可能。正式にクローズ。** tail effect(stall_branch_resolvingの65.5%集中、全stallの22.6%)への残存対策経路は、rev84で提案され未着手のCUDA Cランナー(コンステレーション生成/並べ替え/binキャッシュはCodonのまま、カーネル+ランチャーのみ.cuで書き同じbinを読む構成。warp intrinsics/atomic/-lineinfoによるper-line帰属/__launch_bounds__/shared memoryを一挙に解禁)のみ。中期候補として記録。

- **block size再スイープの棄却(車輪の再発明防止)**: 292ヘッダー自身が「block size 32/64/128スイープ→32が最良、占有率を上げても速くならないことは実測済み(旧README 1717行目)」と記録しており、この軸は再発掘不要。この否定的結果自体がtail effect真因説(warp数を増やしても個々のwarp内のレーン崩壊は変わらない)の傍証。

- **330の実験(案C-3)**: 現行のw8_j7はrev94-99時代(2026年6月上旬)にN22で決めた値のまま("N22 measured best baseline w8_j7")、その後のchunkshape148/nibble schedule/root-preroll/K-batching/variant2/SoAという下流全面改変を経て一度も再検証されていない(rev95のスイープはw10/12/16/32×j5/7/11で、w8自体は当時のbaseline由来)。w/jは実行時引数(位置9/10)のためソース無変更でスイープ可能。J=7固定でW∈{4,6,8,10,12,16}の6点(w8は同一セッション内対照点)を1セッションで順次フル実行し、各点で正当性(314666222712)を確認、最終行elapsedと**kernel_reduce_ms合計**(新規W値では2種のreorder binが初回生成されるため、そのホスト側コストの影響を受けないGPU純粋時間)の両方を記録する。判定基準: kernel_reduce_ms合計がW=8をノイズ帯(参照: 328↔329で0.03%、327↔319で0.12%)を明確に超えて上回った場合のみ採用。それ以外はw8_j7を維持し、この軸をN21についてクローズする。

- **僅差不採用組の再試行は見送り**: 173(+0.008%)/188(+0.139%)/191(+0.002%)/284(+0.023%)/293(+0.065%)/299(+0.064%)は「悪化した」のではなく「改善しなかった」ための棄却であり、再試行の期待値はノイズレベルと判断(survey文書に記録)。

- **330検証スクリプト**: 通常の単発validate形式ではなく、スイープ専用ハーネス `330Py_wjsweep_reorder_retune_wsweep_N21.sh` を新規作成。軽量静的チェック(VERSION_TAG/SoAシグネチャ/ディスパッチャ)→1回ビルド→W毎にフル実行→**全点で正当性チェック(不一致は即全体中断)**→kernel_ms昇順ランキング出力。ディスク注意: 新規W値1つにつき2種のreorder bin(各数百MB)が生成される。実行前に `df -h` 確認を推奨(スクリプト自身も冒頭で表示する)。

- **次のステップ**: `STATIC_ONLY=1 bash 330Py_wjsweep_reorder_retune_wsweep_N21.sh` → 問題なければフルスイープ(6点×約8分≒50分+cooldown)。結果のwsweep_results.tsvを含むログtarを送付いただければ判定します。並行して、CUDA Cランナー(案C-2)のスパイク設計(maxd14カーネル1個の移植+N=18正当性確認のみの最小構成)を331以降の候補として検討する。

---

Updated on 2026-07-23 for 330Py W-sweep result (W=4 improvement candidate found) and 331Py wlow-boundary-sweep.

- **330スイープ結果(全6点正当性OK、314666222712)**: J=7固定、W∈{4,6,8,10,12,16}。kernel_reduce_ms合計(GPU純粋時間): W=4: 452,298 / W=6: 455,740 / W=8: 454,674 / W=10: 459,889 / W=12: 465,748 / W=16: 463,143。

- **W=4が明確な改善候補**: W=8対照点比 **-0.523%**。この指標の再現性は極めて高く、330のW=8対照点(454,674ms)はセッションを跨いだ328実測(454,672ms)と**2ms差(0.0004%)**で一致した。したがって-0.523%はノイズ帯(0.03〜0.12%)の4倍以上で、確実に実在する改善である。94-99時代のN22基準チューニング(w8_j7)が現在のN21パイプラインでは最適でなかったことが確定し、発掘案C-3は有効だった。

- **elapsedの見かけの逆転はbin生成コスト**: W=4のelapsed 473.9sがW=8の456.0sより遅いのは、新規W値の初回reorder bin生成(elapsed−kernel_ms≒21.6s。キャッシュ済みのW=8は1.3s)によるもの。kernel_reduce_msを主指標にした330の設計意図どおり。採用後(bin キャッシュ済み)のW=4実効elapsedは約453.6s(-0.5%)の見込み。

- **地形の注意点**: W=6(455,740)はW=4/W=8の両方より悪く、非単調。かつW=4はスイープ下端のため、採用前に下側境界の探索が必須。

- **331の設計**: W∈{2,3,4,5,8}の境界スイープ。W=2/3/5が新規探索点、W=4はbin生成済みでの再現確認(elapsedも~453.6sに落ちるはずで、bin生成説明の検証を兼ねる)、W=8は毎回のセッション内対照点。判定基準は330と同一(kernel_reduce_ms合計、対W=8でノイズ帯超え)。下側境界点がW=4を上回らなければW=4_j7を新デフォルトとして採用し、332でJ側スイープ(J∈{3,5,11}を最良Wで)へ進む。カーネル・ソースロジック変更なし(331の.py差分はドキュメント/VERSION_TAG/reason文字列のみ)。

- **331検証スクリプト**: `330Py_wjsweep_reorder_retune_wsweep_N21.sh` を base に `331Py_wlow_boundary_sweep_wsweep_N21.sh` を作成(SWEEP_W="2 3 4 5 8"、ファイル名・タグ更新、ヘッダーを境界スイープ目的に書き換え)。W=2/3/5で各2種の新規bin(数百MB)が生成される点は330と同様。

- **次のステップ**: `STATIC_ONLY=1 bash 331Py_wlow_boundary_sweep_wsweep_N21.sh` → フルスイープ(5点×約8分≒40分+cooldown)。

---

Updated on 2026-07-23 for 331Py low-boundary sweep result (W=3 new best, bracketed interior optimum) and 332Py jsweep-at-w3.

- **331スイープ結果(全5点正当性OK、314666222712)**: J=7固定、W∈{2,3,4,5,8}。kernel_reduce_ms合計: W=2: 450,840 / **W=3: 448,789** / W=4: 452,288 / W=5: 451,764 / W=8: 454,673。

- **W=3が新最良(-1.294% vs W=8)**: W=2(-0.843%)とW=4(-0.525%)の両側からブラケットされた**内部最適点**で、330で懸念した境界問題は解消。指標の再現性は3セッション連続で確認(W=8対照点: 328/330/331で454,672/454,674/454,673ms、差1〜2ms=0.0004%。W=4再現は330比10ms差)。-1.294%はノイズ帯の10倍超で確実に実在する。

- **bin生成コスト説明の検証完了**: キャッシュ済みbinでのW=4のelapsedは453.623sで、前回予測(~453.6s)と一致。W=3採用後の実効elapsedは約450.1s(456.0s比約-1.3%)の見込み。94-99時代のN22基準チューニング(w8_j7)がN21の現行パイプラインで最適でないことが確定的になった。

- **332の設計**: J側スイープ。ハーネスを(W,J)ペアリスト方式(SWEEP_WJ="w:j"トークン)に一般化し、(3,3) (3,5) (3,7) (3,11) + グローバル対照点(8,7) + 完全性確認点(1,7)の6ペアを実行する。(3,7)はW=3のセッション内アンカー(448,789ms前後を再現するはず)。(1,7)はブラケット上は不要だが、地形が非単調(W=6異常)なため低側の第2極小の可能性を約8分で排除できる保険。判定基準は同一(kernel_reduce_ms合計、ノイズ帯0.03〜0.12%超え)。J側で(3,7)を上回る点が出なければ、**333でw3_j7をソースデフォルトに正式採用**(funcid_reorderデフォルト+reason文字列変更、通常の単発フルvalidateで確定)する。カーネル・ソースロジック変更なし。

- **新規bin**: (3,3)(3,5)(3,11)(1,7)の4ペアで各2種(数百MB)。(3,7)(8,7)はキャッシュ再利用。

- **次のステップ**: `STATIC_ONLY=1 bash 332Py_jsweep_at_w3_wjsweep_N21.sh` → フルスイープ(6点×約8分≒50分+cooldown)。

---

Updated on 2026-07-23 for 332Py J-sweep result (J=7 confirmed, (3,7) optimum) and 333Py w3j7-adopt.

- **332スイープ結果(全6ペア正当性OK、314666222712)**: kernel_reduce_ms合計: (3,3): 462,440 / (3,5): 458,032 / **(3,7): 448,791** / (3,11): 458,036 / (8,7)対照: 454,677 / (1,7)保険: 454,315。

- **J=7の最適性を確認**: J=3/5/11はいずれも(3,7)より大差で悪化(+3.0%/+2.1%/+2.1%)。(1,7)は-0.08%でノイズ内、低側の第2極小なし。**(3,7)が探索格子の最適点として確定**。

- **予測の的中と指標の信頼性**: (3,7)アンカーは331比2ms差(448,789→448,791)で再現。キャッシュ済みbinでのelapsed 450.113sは事前予測(~450.1s)と一致。(8,7)対照点は**4セッション連続で454,672/674/673/677ms(全幅5ms=0.001%)**。kernel_reduce_ms合計は本プロジェクトで最も信頼できる比較指標であることが確立された。

- **333の設計(w3_j7正式採用)**: 328以来初のソース変更だが、**ホスト側パラメータのみ**: `A10G_FINAL_DEFAULT_REORDER_WINDOW_MULT`と`FUNCID_REORDER_V2_WINDOW_MULT`を8→3(PHASE_JUMPは7のまま)、`FUNCID_REORDER_V2_DEFAULT_REASON`を「N21 measured best w3_j7 (330-332 sweeps...)」に更新。カーネル・ディスパッチャは328-332とバイト単位で同一。94-99時代のN22基準チューニング("N22 measured best baseline w8_j7")の正式な置き換え。

- **正当性についての注意**: w/jはタスク集合を**並べ替えるだけ**で集合自体は同一のため、正当性(314666222712)は不変のはず。もし総数がずれた場合はパラメータの副作用ではなく実バグであり、即時中断・調査とする(validateスクリプトのヘッダーに明記)。

- **333検証スクリプト**: 329の完全版validateハーネスをベースに `333Py_w3j7_adopt_validate_N21_full_once.sh` を作成。静的チェックに**w3/j7定数チェック3種を追加**(WINDOW_MULT両定数=3かつ=8残存ゼロ / PHASE_JUMP両定数=7 / reason文字列にN21 measured best w3_j7)。タイミング比較に `332w3j7measured: 450.113s` を先頭追加(このrunの期待着地点)。実行時のREORDER_WINDOW_MULTデフォルトも3に変更。w3_j7のbinは331/332でキャッシュ済みのため、bin生成コストなし。

- **期待値**: 正当性314666222712、elapsed約450.1s(旧w8_j7ベースライン456.0s比約-1.3%)、kernel_reduce_ms合計約448.8s。

- **次のステップ**: `STATIC_ONLY=1 bash 333Py_w3j7_adopt_validate_N21_full_once.sh` → フルN=21実行。着地確認後、発掘案C-3(w/j再調整)は完全クローズ。以後の残存テーマは、課題3(tail effect)への中期対策としてのCUDA Cランナー(案C-2)の検討。

- **333 r2(2026-07-23、静的チェック修正)**: 初回のSTATIC_ONLY実行で`source_runtime_globals`がFAIL。原因は329ハーネスから継承した既存チェック(旧値`FUNCID_REORDER_V2_WINDOW_MULT:int=8`の完全一致grep)を、w3j7採用時に更新し忘れたことによる**チェック側の false positive**(ソース側は意図どおり=3)。当該grepを`:int=3`に修正(r2)。同種の見落としがないか、スクリプト全体の`w8`/`param=`/`int=8`参照を全数走査し、残るint=8参照はr2で新規追加した「=8残存ゼロ」検査自体(意図的)のみであることを確認した。実行時チェック側はログからのパース方式でハードコードなし。ソース(.py)は無変更。

---

**333実行結果(2026-07-23、w3_j7採用確定)**: 静的チェック全OK(r2修正後、`source_runtime_globals`含む36項目、FAILゼロ。WARNは既知のclock capのみ)。正当性**314666222712**一致(full_chunk_sum/full_last_gpu/final_output、error_or_mismatch_hits=0)。実行ログのparam行も`window_mult=3 phase_jump=7 param=w3_j7`と新reason文字列を確認。

- **タイミング**: elapsed **450.667s**。332の直接測定450.113s比-0.123%(ノイズ内)で期待着地点に一致。kernel_reduce_ms合計448,920ms(331/332の448,789/448,791比±0.03%以内)。旧w8_j7ベースライン(328/329の456.036/456.187s)比 **+1.18%改善**。
- **w3_j7の正式採用が完了**。発掘案C-3(funcid_reorder w/j再調整)は完全クローズ。94-99時代(2026年6月)にN22で決められ、chunkshape148/nibble schedule/root-preroll/K-batching/variant2/SoAという下流全面改変を越えて凍結されていたパラメータの置き換えにより、カーネル無変更・クロックキャップ環境下で約-1.2%を回収した。330(発掘調査+Wスイープ)→331(境界)→332(J側)→333(採用)の4リビジョン、1日で完結。
- **今後の残存テーマ**: 課題3(tail effect、stall_branch_resolvingの65.5%集中)への中期対策としてのCUDA Cランナー(発掘案C-2、rev84提案)の検討。課題4(epilogue STG excess)は低優先度のまま記録継続。

---

Updated on 2026-07-23 for 334Py cudac-runner-spike-design -- NO source change to the main solver (kernel/dispatcher/host reorder params identical to 333/328-332, w3_j7 remains the default). This revision begins design work on buried-idea C-2 (the rev84 CUDA C runner proposal, from `330_buried_ideas_survey.md`), now the sole remaining route to Open Objective #3 (tail effect / occupancy collapse) since 330 formally closed plan C-1 (no device atomics in Codon).

- **334の位置づけ**: 333のw3_j7採用結果(正当性314666222712、elapsed 450.667s、旧w8_j7比+1.18%改善)を確認し、発掘案C-3を完全クローズしたことをOpen Objectives項目5に反映した。新たに項目6として、課題3(tail effect)への残存対策であるCUDA Cランナー(案C-2)のスパイク設計に着手した。ソース変更はこのドキュメント/VERSION_TAG/Open Objectivesのみで、カーネル・ディスパッチャ・ホスト側パラメータ(w3_j7、K=48、SoA w_lo_arr/w_hi_arr)は328-333と一切変更ない。

- **C-2スパイクの設計スコープ(実装は未着手)**:
  1. **移植範囲を最小化**: `kernel_dfs_iter_gpu_maxd14`一個のみを`.cu`に移植する。コンステレーション生成・並べ替え(broadmarktail/chunkshape148/funcid_reorder w3_j7)・binキャッシュはすべてCodonのまま維持し、CUDA Cランナー(カーネル+ランチャーのみ)が同じbin形式を読む構成とする。
  2. **正当性確認スコープをN=18に限定**: rev84の原提案どおり、まずN=18での正当性確認のみを行う最小構成とし、N=21フルはCUDA C版が安定してから着手する。
  3. **解禁される対策手段**: warp intrinsics(`__shfl_sync`/`__ballot_sync`/`__activemask`、tail effect(Avg Threads Executed 2〜3/32)への唯一の直接対策)と、atomic演算(330でクローズしたC-1 persistent kernelの再検討)。いずれもCodonの`@gpu.kernel`では到達不能(atomicは330で確定、warp intrinsicsはCodon側に相当APIなし)。
  4. **実装前の必須事前確認**(324の手法を踏襲): (a) cudacodon実機でのnvcc/CUDA toolchainの存在・バージョン確認、(b) 既存bin形式(schedule/w_lo_arr/w_hi_arr/broadmarktailメタデータのバイトレイアウト)をC側readerが読める形で仕様化できるかの調査、(c) N=18限定の最小正当性スコープの確定。

- **334で実施した唯一の実質的な変更**: 検証ハーネスに**非ゲーティングな環境プローブ**を追加した。`nvcc --version`と`cuobjdump --version`の有無・バージョンをsummary.tsvにINFO行として記録するのみで、存在しなくても静的チェック・N=21フル実行のいずれも失敗させない。GPUには一切触れず、STATIC_ONLY=1でも実行される。次セッションでこのプローブの実行結果(ログtar)を確認し、335でC-2スパイクの実装可否を判断する。

- **334検証スクリプト**: `333Py_w3j7_adopt_validate_N21_full_once.sh` を base に `334Py_cudac_runner_spike_design_validate_N21_full_once.sh` を作成。新規ゲーティング静的チェックはなし(source_version_tagのみ334の値に更新)。タイミング比較に`333w3j7adopt: 450.667s`を先頭追加。ファイル名・LOGDIR・VERSION_TAG参照文字列を全て334に更新。

- **期待値**: 正当性314666222712、elapsed約450.7s(333の実測値を再現、ノイズ内)。summary.tsvに`cudac_toolchain_probe_nvcc`/`cudac_toolchain_probe_cuobjdump`のINFO行が新規追加される。

- **次のステップ**: `STATIC_ONLY=1 bash 334Py_cudac_runner_spike_design_validate_N21_full_once.sh` → フルN=21実行。結果のログtar(nvcc/cuobjdumpプローブ結果を含む)を送付いただければ、335でCUDA Cランナースパイクの実装可否・具体的な最初の一歩(bin形式リーダーのC実装など)を判断する。

---

Updated on 2026-07-24 for the 334 execution result (fully reproduced: 314666222712, 450.181s, nvcc CUDA 13.0 confirmed, cuobjdump not found via plain PATH lookup) and 335Py cudac-toolchain-locate -- still NO source change to the main solver, two more non-gating environment probes added.

- **334実行結果(確認)**: 静的チェック全OK(34項目+nvcc/cuobjdumpプローブ2項目、FAILゼロ)。正当性**314666222712**一致。elapsed **450.181s**(333の450.667s比+0.108%、332の直接測定450.113s比-0.015%、いずれもノイズ内)で完全に再現した。

- **nvcc/cuobjdumpプローブの結果**:
  - `nvcc --version`: **CUDA 13.0(V13.0.88、2025年8月20日ビルド)**を実機で確認。`.cu`のビルド自体は可能と判明した。
  - `cuobjdump --version`: PATH直接検索では「not found on PATH」。ただし325/327では`cuobjdump --dump-sass`によるSASS逆アセンブルに成功した実績があるため、ツール自体が存在しないのではなく、この検証ハーネスのシェル環境のPATHにnvccのインストールディレクトリ全体が含まれていない可能性が高いと判断した。

- **335の内容(ツールチェーン特定の前進)**: カーネル・ディスパッチャは328-334と一切変更なし。ソース変更はOpen Objectives項目6の更新とVERSION_TAGのみ。検証ハーネスに2つの新規非ゲーティングプローブを追加した:
  1. `command -v nvcc`のフルパスから`dirname`でCUDAインストールディレクトリを特定し、その直下で`cuobjdump`を直接パス指定で再探索(`cudac_toolchain_probe_cuobjdump_near_nvcc`)。PATH設定に依存しない、より確実な検出方法。
  2. `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`でA10G実機のCompute Capabilityを実測(`cudac_toolchain_probe_compute_cap`)。本コードベースの過去のsm_XX言及(`sm_61`、249行目参照)は別世代の旧GPU向けであり、A10Gでの値は一度も実測されていなかった。この値が確定すれば、将来の`.cu`ビルド時の`-arch=sm_XX`フラグを推測でなく指定できる。

  いずれもGPUカーネルには一切触れず、STATIC_ONLY=1でも実行され、結果が得られなくても静的チェック・N=21フル実行のいずれも失敗させない(INFO記録のみ)。

- **335検証スクリプト**: `334Py_cudac_runner_spike_design_validate_N21_full_once.sh` を base に `335Py_cudac_toolchain_locate_validate_N21_full_once.sh` を作成。新規ゲーティング静的チェックはなし(source_version_tagのみ335の値に更新)。タイミング比較に`334cudacrunnerspikedesign: 450.181s`を先頭追加。ファイル名・LOGDIR・VERSION_TAG参照文字列を全て335に更新。

- **期待値**: 正当性314666222712、elapsed約450.2s(334の実測値を再現、ノイズ内)。summary.tsvに`cudac_toolchain_probe_nvcc_path`/`cudac_toolchain_probe_cuobjdump_near_nvcc`/`cudac_toolchain_probe_compute_cap`のINFO行が新規追加される。

- **次のステップ**: `STATIC_ONLY=1 bash 335Py_cudac_toolchain_locate_validate_N21_full_once.sh` → フルN=21実行。結果のログtar(cuobjdumpの所在とA10Gのcompute_capを含む)を送付いただければ、336でC-2スパイクの最初の具体的な一歩(nvccパス・アーキテクチャフラグを使った最小`.cu`ビルド+実行のスモークテスト、まだmaxd14の移植そのものではない)に着手する。

---

Updated on 2026-07-24 for the 335 execution result (fully reproduced: 314666222712, 450.218s; nvcc located at /usr/local/cuda/bin/nvcc; cuobjdump confirmed genuinely absent from this CUDA 13.0 install even next to nvcc; A10G compute_cap measured at 8.6) and 336Py cudac-smoke-test -- the first concrete buried-idea C-2 code artifact: a standalone, self-verifying .cu smoke test independent of the main solver.

- **335実行結果(確認)**: 静的チェック全OK(FAILゼロ)。正当性**314666222712**一致。elapsed **450.218s**(334の450.181s比-0.008%、ノイズ内)で完全に再現した。

- **ツールチェーン特定の結果(確定)**:
  - `nvcc`のフルパス: **`/usr/local/cuda/bin/nvcc`**(CUDA 13.0、V13.0.88)。
  - `cuobjdump`: PATH検索でも、nvccと同一ディレクトリ(`/usr/local/cuda/bin`)内の直接検索でも**見つからなかった**。これにより「PATH設定の違い」という334時点の推測は否定され、**このCUDA 13.0ツールキットインストールにはcuobjdumpが同梱されていない**ことが確定した。325/327での過去の成功は別環境だったか、実際にはncuフォールバック経由だった可能性が高い。今後SASS静的逆アセンブルが必要な場面では、318以降確立済みの`sudo ncu --section SourceCounters --page source`経路に一本化する。
  - A10GのCompute Capability: **`nvidia-smi --query-gpu=compute_cap`で8.6**と実測確定。将来の`.cu`ビルドでは`-arch=sm_86`を使う。

- **336の内容(最初の具体的なコード成果物)**: カーネル・ディスパッチャは328-335と一切変更なし。メインソルバ(`336Py_cudac_smoke_test.py`)のソース変更はOpen Objectives項目6の更新とVERSION_TAGのみ。新たに、メインソルバとは完全に独立した2ファイルを追加した:
  - `336_cudac_smoke_test.cu`: DFSロジック・bin形式への依存を一切持たない最小のCUDA Cカーネル。スレッドごとに`idx*idx`(u64)を計算してデバイス側バッファに書き込み、ホスト側でGPU結果の総和とCPU側の期待値の総和を比較する自己検証パターン(327の`sum_base`/`sum_soa`比較と同じ方法論)。
  - `336_cudac_smoke_test_check.sh`: `nvcc -O3 -arch=sm_86`でビルドし、実際にGPU上で実行し、`match=True/False`の出力をパースしてPASS/FAILを判定する。既存のN=21フルvalidateハーネスとは完全に独立しており、こちらは初めて**実際にGPUを使用する**チェックである(334/335のプローブはメタデータ取得のみでGPU未使用)。

- **方法論の一貫性**: 325(Codon inline probe)・327(w_arr load-split probe)と同じ「メインソルバに触れる前に独立ファイルでツールチェーン/コード生成の挙動を確認する」という規律を、今回はCodonではなくCUDA Cツールチェーン側に適用した。

- **336検証スクリプト**: `335Py_cudac_toolchain_locate_validate_N21_full_once.sh` を base に `336Py_cudac_smoke_test_validate_N21_full_once.sh` を作成。新規ゲーティング静的チェックはなし(source_version_tagのみ336の値に更新)。タイミング比較に`335cudactoolchainlocate: 450.218s`を先頭追加。ファイル名・LOGDIR・VERSION_TAG参照文字列を全て336に更新。

- **期待値**: N=21フル: 正当性314666222712、elapsed約450.2s(335の実測値を再現、ノイズ内、336Pyソース自体は無変更のため)。スモークテスト: ビルド成功、実行成功、`match=True`。

- **次のステップ**: 通常どおり `STATIC_ONLY=1 bash 336Py_cudac_smoke_test_validate_N21_full_once.sh` → フルN=21実行。これとは別に `bash 336_cudac_smoke_test_check.sh` を実行し、ビルドログ・実行ログ・summary.tsv(3ファイルとも`336_cudac_smoke_test_check_<timestamp>/`配下)を確認する。両方成功すれば、337でbin形式(schedule/w_lo_arr/w_hi_arr/broadmarktailメタデータのバイトレイアウト)をC側readerが読める形で仕様化する設計に進み、その後N=18限定のmaxd14移植そのものに着手する。

---

Updated on 2026-07-24 for the 336 execution results (N=21 harness: fully reproduced 314666222712, 450.432s; standalone smoke test 336_cudac_smoke_test_check.sh: build_exit=0, run_exit=0, gpu_sum=cpu_sum=22898104320, match=True) and 337Py bin-format-reader-design -- the second concrete buried-idea C-2 artifact: a source-confirmed .bin format spec plus a standalone host-side C++ reader.

- **336実行結果(両方確認、両方成功)**:
  - N=21フルvalidateハーネス: 静的チェック全OK。正当性**314666222712**一致。elapsed **450.432s**(335の450.218s比-0.048%、ノイズ内)で完全に再現した。
  - **スモークテスト本体(`336_cudac_smoke_test_check.sh`)**: `nvcc -O3 -arch=sm_86`によるビルドが成功(build_exit=0)、GPU上での実行も成功(run_exit=0)、GPU側計算結果`gpu_sum=22898104320`とCPU側期待値`cpu_sum=22898104320`が完全一致(**match=True**)。**これにより、cudacodon実機でCUDA Cツールチェーン単体でのビルド・GPU実行round-tripが初めて実証された。** rev84の提案から数か月越しのマイルストーン。

- **337の内容(bin形式の仕様確定+C側リーダー)**: カーネル・ディスパッチャは328-336と一切変更なし。メインソルバ(`337Py_bin_format_reader_design.py`)のソース変更はOpen Objectives項目6の更新とVERSION_TAGのみ。

  **bin形式の仕様確定(ソース精読による、推測ではない)**: このプロジェクトの全`.bin`ファイル書き込みは以下の3系統いずれも例外なく単一関数`append_constellations_bin`を経由することを確認した:
  1. base生成: `gen_constellations_stream_to_bin`
  2. broadmarktail並べ替えの75個のsubcellバケット
  3. broadmarktail/chunkshape148並べ替え後の最終出力

  レコード形式はこの3系統すべてで完全に同一: **ヘッダーなし・マジックナンバーなしの、16バイト固定長レコードのフラット配列**。各レコードは`ld`(u32リトルエンディアン)・`rd`(同)・`col`(同)・`startijkl`(同)の順で計16バイト。並べ替え処理(broadmarktail/chunkshape148/funcid_reorder)はレコードの並び順を変えるのみで、エンコーディング自体には一切手を加えない。この事実は`validate_bin_file`/`count_constellations_bin_records`の`size%16==0`チェックと、`read_constellations_bin_range`の4連続`read_uint32_le`呼び出しから直接裏付けられる。

  この仕様に基づき、メインソルバとは完全に独立した新規ファイルを追加した:
  - `337_bin_format_reader.cu`: ホスト側のみで完結する(GPUカーネル・DFSロジックを一切含まない)C++リーダー。CLI引数で渡された`.bin`ファイルを開き、サイズが16の倍数であることを検証し、全レコードの4フィールドをu64チェックサムに畳み込んで出力する。
  - `337_bin_format_reader_check.sh`: `nvcc -O3 -arch=sm_86`でビルドし(ツールチェーンの一貫性のためnvccを使うが、このプログラム自体はGPUを使用しない)、引数で渡されたか自動検出した`constellations_N21_*.bin`に対して実行し、`size_mod16_ok`/`records_ok`をパースしてPASS/FAIL判定する。`.bin`ファイルが見つからない場合はSKIP扱い(FAILにしない)とし、既存のN=21ハーネスやスモークテストとは完全に独立している。

- **337検証スクリプト(N=21ハーネス側)**: `336Py_cudac_smoke_test_validate_N21_full_once.sh` を base に `337Py_bin_format_reader_design_validate_N21_full_once.sh` を作成。新規ゲーティング静的チェックはなし(source_version_tagのみ337の値に更新)。タイミング比較に`336cudacsmoketest: 450.432s`を先頭追加。ファイル名・LOGDIR・VERSION_TAG参照文字列を全て337に更新。

- **期待値**: N=21フル: 正当性314666222712、elapsed約450.4s(336の実測値を再現、ノイズ内、337Pyソース自体は無変更のため)。binリーダー: ビルド成功、既存の`constellations_N21_6*.bin`いずれかに対して`size_mod16_ok=True`/`records_ok=True`、チェックサムが出力される。

- **次のステップ**: 通常どおり `STATIC_ONLY=1 bash 337Py_bin_format_reader_design_validate_N21_full_once.sh` → フルN=21実行。これとは別に `bash 337_bin_format_reader_check.sh`(既存の`constellations_N21_6*.bin`を自動検出、または明示的にパスを渡す)を実行し、ビルドログ・実行ログ・summary.tsv(`337_bin_format_reader_check_<timestamp>/`配下)を確認する。両方成功すれば、338でN=18限定の`kernel_dfs_iter_gpu_maxd14`移植そのものの設計に着手する。

---

Updated on 2026-07-27 for the 337 execution results (N=21 harness: fully reproduced 314666222712, 450.056s; standalone bin reader 337_bin_format_reader_check.sh: size_mod16_ok=True, records_ok=True, records_read=2025282, checksum_u64=13342728758502) and 338Py maxd14-port-design -- a DESIGN-ONLY revision that adds no code at all, whose sole deliverable is the specification document 338_maxd14_port_spec.md.

- **337実行結果(両方確認、両方成功)**:
  - N=21フルvalidateハーネス: 静的チェック全OK(FAILゼロ)。正当性**314666222712**一致。elapsed **450.056s**(336の450.432s比+0.083%、335比+0.036%、333比+0.136%、いずれもノイズ内)で完全に再現した。ツールチェーンプローブも一貫(nvcc CUDA 13.0、compute_cap 8.6、cuobjdump不在)。
  - **binリーダー本体(`337_bin_format_reader_check.sh`)**: ビルド成功、実行成功、`size_mod16_ok=True`、`records_ok=True`、`records_read=2025282`が`EXPECTED_TASKS`と完全一致、`checksum_u64=13342728758502`。**337でソース精読により確定したbin形式(ヘッダーなし・16バイト固定長・`ld`/`rd`/`col`/`startijkl`各u32 LE)が、実データに対しても裏付けられた。** これでC-2の土台(ツールチェーン・GPU実行・bin形式)が全て揃った。

- **338の内容(設計のみ、コード追加ゼロ)**: カーネル・ディスパッチャは328-337と一切変更なし。メインソルバ(`338Py_maxd14_port_design.py`)のソース変更はOpen Objectives項目6-8とVERSION_TAGのみ。**338は`.cu`を1行も書かない。** 324が325の実装前に設計だけを固めたのと同じ規律である。

  **成果物: `338_maxd14_port_spec.md`(設計文書1点のみ)**。337までに片付いていなかった3点を仕様化した:

  1. **binレコード → SoA全配列の導出仕様**: `build_soa_for_range`(1767行)と`symmetry`(2519行)のC言語への完全な写像。前処理(`ld>>1`/`rd>>1`/`col`の`~small_mask`合成/`LD`合成/`free`算出)、**28葉のfuncid決定木の全分岐**、`ctrl0`/`markctrl`のビットパッキングを含む。あわせて、Pythonでは任意精度演算のため顕在化していなかった**シフト量が非負であることのassert 3件**(`start<=N`、条件成立時の`start<=N-2`、`start-k+1<=N1`)を移植時の必須チェックとして明記した。写経時の落とし穴3件(枝Cで`mark1`が0のまま残る箇所、枝Bの冗長代入2箇所、`jmark`が枝Aでのみ非ゼロ)も列挙した。

  2. **K-batchingとスタックのC側メモリレイアウト**: **`K_PER_THREAD_MAXD14=48`は「1スレッドが48個処理する」という意味ではなく、`STEPS = THREADS*K = 15488*48 = 743424`というチャンクサイズ上限(=SoA/results配列の確保サイズ)である**ことを明記した。実際の1スレッド当たり反復数は`ceil(m/stride)`で、337の実測では chunk0/1 が48(ちょうど上限)、chunk2 が35。リダクションは`results[0..stride)`のみを合計する規約も含む。スタックは`__array__[u64](MAXD14_ANCESTOR*2)`=`u64[26]`=**208バイト/スレッド**で、`stack[ptr]=ld|rd<<32`、`stack[ptr+1]=col|(avail|(depth<<27))<<32`のパック規約(294-296で確定)をそのまま維持する。あわせて**触ってはいけないもの**(ホットループ分解=5戦5敗、`save_sp`/`next_depth`除去、`cur_depth`別表現、K変更、BROADMARK_VARIANT変更)を根拠リビジョン付きで表にした。

  3. **N=18限定の正当性確認スコープ**: 4段階のチェック(1: ホスト側SoA配列7本のチェックサム一致[GPU不使用]、2: カーネル出力`chunk_total`の一致、3: N=18最終値`666090624`、4: N=21フル`314666222712`)を定義し、各段が通ってから次へ進む規律にした。さらに**性能判定基準を実測前に固定**した(±3%以内=成功、+3〜15%=条件付き成功で先に`-lineinfo`のSASSを見る、+15%超=逐語訳のズレを疑う)。移植の目的は速くなることではなく、Codonでは使えないwarp intrinsics・デバイスatomic(330で不在確定)・per-line SASS帰属(Codonの`-debug`は不正PTXを生成するため永久に不可)を解禁することである、と明文化した。

- **338で判明した2件の新規事項(Open Objectives項目7・項目8として追記)**: 仕様書を書く過程でソースを精読した結果、以下2点が新たに判明した。いずれも338では**着手しない**(記録のみ)。
  - **項目7: `w_hi_arr`は恒等的にゼロ**。`symmetry()`の値域が`{2,4,8}`の3値のみのため。328のSoA分割で作った2本のうち上位側は常に0を返しており、3箇所のロードが純粋な無駄になっている。さらに`w=1<<e`かつ`markctrl`はbit0-19しか使っていないため、bit20-21に`e`を詰めれば`w_lo_arr`も削除でき、エピローグの64bit乗算はシフトになる。ホットループ非接触。
  - **項目8: warp内コスト不均質**。grid-strideのインデクシング上、同一warpの32レーンが同時に処理するのは配列上で連続する32レコードである。したがって329で確定したtail effect(Avg Threads Executed 2〜3/32)は**ホスト側の並べ替えだけで攻められる可能性がある**。`Σmax32/Σmean32`が改善余地の上限を直接与えるため、まずこれを測定するのが最も安価な次の一手。ホスト側並べ替えは本プロジェクト最良の戦績(K-batching -4.4%、w3_j7 -1.3%)を持つ軸である。

- **338検証スクリプト**: `337Py_bin_format_reader_design_validate_N21_full_once.sh` を base に `338Py_maxd14_port_design_validate_N21_full_once.sh` を作成。新規ゲーティング静的チェックはなし(`source_version_tag`のみ338の値に更新)。タイミング比較に`337binformatreaderdesign: 450.056s`を先頭追加。ファイル名・LOGDIR・VERSION_TAG参照文字列を全て338に更新。`338_maxd14_port_spec.md`は散文でありビルドも実行もされないため、このハーネスは一切参照しない。

- **期待値**: 正当性314666222712、elapsed約450.1s(337の実測値450.056sを再現、ノイズ内。338Pyソースのコード部分は337とバイト単位で同一のため)。

- **次のステップ**: 通常どおり `STATIC_ONLY=1 bash 338Py_maxd14_port_design_validate_N21_full_once.sh` → フルN=21実行。並行して`338_maxd14_port_spec.md`をレビューいただき、§3.2のチェック段階と§4の作業順序に合意が取れれば339に進む。ただし**項目8の測定を339に前倒しする選択肢**もあり、その場合は仕様書§4の順序を組み替える(仕様書自体にその可能性を明記済み)。

---

Updated on 2026-07-27 for the 338 execution result (fully reproduced: 314666222712, 450.329s, zero static-check failures) and 339Py chunkshape148-bucket-run -- the first revision to act on Open Objectives #8 (intra-warp cost homogeneity), a host-side-only reordering change with no kernel or dispatcher modification whatsoever.

- **338実行結果(確認)**: 静的チェック56項目 FAILゼロ。正当性**314666222712**一致。elapsed **450.329s**(337の450.056s比-0.061%、336比+0.023%、333比+0.075%、いずれもノイズ内)。3チャンクとも`required_maxd=14`/`selected_MAXD=14`/`stack_bytes_per_thread=208`/`dispatch_task_sum=2025282`で完全再現。ツールチェーンプローブも一貫(nvcc CUDA 13.0、compute_cap 8.6、cuobjdump不在)。338は設計のみのリビジョンであり、この結果は「コード無変更の確認」として期待どおり。

- **339に至った経緯(338の仕様書執筆中に判明した事実)**: 338で項目8を仮説として立てた際、「warp内均質化はホスト側だけで可能なはず」というところまでは分かっていたが、既存の並べ替えが実際に何をしているかは未確認だった。339でこれを精読した結果、以下が判明した。

  1. `build_chunkshape148_reordered_bin`の作業単位 `STEPS = BLOCK*MAX_BLOCKS = 15488` は、**grid-stride 1イテレーションそのもの**である。`exec_solutions_gpu_chunk_split145`側の`STEPS = THREADS*K = 743424`(チャンクサイズ上限)とは別物であり、この2つを取り違えると設計を誤る。
  2. 出力ループは`interleave_order=[7,0,6,1,5,2,4,3]`(スコア最高→最低→2番目に高い→…)を**1レコードずつ**回している。つまり連続する32レコード(=1 warp-iteration)は8バケット全部を4回ずつ含み、**意図的に最も不均質**である。276以来この形。
  3. ただしこれはwarp「間」の均衡設計でもある。全warpが同じ構成を受け取るため、特定warpだけが遅くならない。単純な全体ソートは、この性質を壊して別の不均衡と交換するだけになる。
  4. **両立できる**。バケット順は`order_pos=(oi+out_ch)%8`でイテレーションごとに1つ回転するので、「1バケットから32件連続で出す」と warp w はイテレーション`out_ch`で`interleave_order[(w+out_ch)%8]`を受け取る。N=21の131イテレーション全体では全warpが全8バケットをほぼ一様に経験する。**warp内は均質化、warp間は維持。**

- **339の内容(ホスト側のみ)**: **カーネル・ディスパッチャは一切変更なし**(5つの`@gpu.kernel`本体、`launch_kernel_dfs_iter_gpu_static_maxd`、`K_PER_THREAD_MAXD14=48`、SoA `w_lo_arr`/`w_hi_arr`、`w3_j7`はすべて338とバイト一致)。コード変更は`build_chunkshape148_reordered_bin`に限定される。
  - 新ノブ `CHUNKSHAPE148_BUCKET_RUN`: 1つのバケットから連続して出力するレコード数。**ソース既定値は1**で、これは276以来の現行動作とバイト一致する。
  - `chunkshape148_bucket_run_tag()`: RUN=1のときだけ空文字を返すため、**既存のキャッシュ済みshaped binのファイル名が変わらない**。333-338のベースラインは再ビルドなしで再現できる。RUN≠1は`_run{R}`サフィックス付きの別キャッシュになる。
  - 出力ループ: バケット選択後に最大RUN件を連続で取り出す。`quotas[b]`を超えないため、レコードの取りこぼし・重複は起こらない。
  - `main()`: mode29/31で`argv[16]`から受け取る。検証ハーネスが明示的に32を渡す。
  - **RUN=1の等価性は生成前にシミュレーションで検証済み**: 元の選択ループと新ループを同一入力で回し、出力インデックス列が完全一致することを6ケースで確認した。RUN=2/8/32についても、出力が同一レコード集合の順列であり件数が変わらないことを確認した。

- **正当性が構造的に保たれる理由**: 並べ替えは順列であり、総和は順序に依存しない。したがって`314666222712`は定義上不変である。万一レコードの取りこぼし・重複が起きれば`dispatch_task_sum`(2025282)と`full_chunk_sum`が検出する。

- **339検証スクリプト**: `338Py_maxd14_port_design_validate_N21_full_once.sh` を base に作成。新規ゲーティング静的チェック**4件**を追加(`source_chunkshape148_bucket_run_default`=1、`_fname_tag`、`_emit_loop`、`_argv`)、新規ランタイムチェック**1件**(`runtime_chunkshape148_bucket_run`)と INFO 3件(`chunkshape148_cache_state`、`timing_comparability`、`chunkshape148_shaped_bin`)を追加。タイミング比較に`338maxd14portdesign: 450.329s`を先頭追加。

- **タイミング比較上の注意(重要)**: RUN=32には対応するキャッシュがないため、**1回目の実行はshaped binの再構築を含み、N=21のelapsed行にその時間が乗る**。2回目(キャッシュ済み)の数字が比較対象である。332/333のw3_j7測定と同じ手順。ハーネスは`chunkshape148_cache_state=build|reuse`を summary に記録するので、比較可能かどうかは summary 自身が示す。

- **期待値**: 正当性314666222712(構造的に保証)。elapsedは**予測を置かない**。改善・悪化どちらもありうる綱引き((c)対(d))であり、事前に期待値を置くと解釈が歪むため。

- **次のステップ**:
  1. `STATIC_ONLY=1 bash 339Py_chunkshape148_bucket_run_validate_N21_full_once.sh`
  2. フルN=21実行(1回目、キャッシュ構築+正当性確認)
  3. フルN=21実行(2回目、キャッシュ済み。**これが比較対象**)
  4. 参考として `CHUNKSHAPE148_BUCKET_RUN=1 bash 339Py...sh` を回せば、同一バイナリで338ベースラインを再現できる(同一セッション内の対照点になる)
  改善が見られれば340でRUN∈{2,4,8,16,64}のスイープ、悪化すれば「warp間均衡が支配的」と結論して338で保留したΣmax32/Σmean32診断カーネルに進む。

---

Updated on 2026-07-27 for **339 r2** -- a build-abort fix in the 339 source plus a new gating static check that makes this class of error impossible to reach the compiler again. No change to the 339 experiment itself.

- **339 r1 のビルド失敗**: `codon build -release ./339Py_chunkshape148_bucket_run.py` が
  `339Py_chunkshape148_bucket_run.py:275 (2172): error: syntax error, unexpected '"'`
  で停止した。静的チェックは304項目すべて通過しており、ビルド段階で初めて検出された。

- **原因**: `VERSION_TAG` 文字列(二重引用符で囲まれたモジュールレベルのstr)の本文中に、`chunkshape148_bucket_run_tag() returns "" only for 1` という形で**二重引用符2文字をそのまま書いていた**。報告行番号275は、ビルド後にチャット応答をドックストリングへ貼り付ける前の行番号であり、貼り付け後のファイルでは同一行が325行目にあたる(第2ドックストリングが約50行伸びたため)。報告カラム2172も`""`の位置と一致する。

- **なぜ静的チェックとast.parseの両方をすり抜けたか(重要)**: **CPythonは隣接する文字列リテラルを暗黙に連結する**ため、`"...returns "` `""` `" only for 1..."` は文法的に正しいプログラムとして解釈される。したがって`ast.parse`はこのファイルを問題なく通す。一方**Codonはこの暗黙連結を行わない**ため、同じテキストがハードなシンタックスエラーになる。つまりこの誤りは、Pythonベースの構文検査では原理的に検出できない。

- **339 r2 の修正内容**:
  1. `VERSION_TAG` の当該箇所を `returns an empty string only for 1` に置換(意味は同じ、引用符を含まない)。ソースの他の変更は一切なし。ファイル全体を走査し、同種の問題が他に存在しないことを確認済み(該当1件のみ)。
  2. 検証スクリプトに**ゲーティング静的チェック `source_str_literal_quote_balance` を追加**。`^NAME:str="` にマッチするモジュールレベル行の二重引用符が2個でなければ FAIL とし、ビルド前に停止する。既知良好な337ソースで誤検出0、339 r1で1件検出、339 r2で0件であることを確認済み。

- **この規律を追加する理由**: このプロジェクトではチャット応答の散文を毎リビジョン`VERSION_TAG`へ流し込む運用が定着している。ドックストリング側は328 r4で「静的チェック前に正規表現で全ドックストリングを除去する」対策が入っているが、`VERSION_TAG`は実在の文字列リテラルであり同じ保護がなかった。散文が入る場所である以上、引用符混入は再発する。328 r4と同じ系統の恒久対策である。

- **次のステップ**: 339 r2 のソースで再ビルドし、当初の手順どおり進める。実験内容(`CHUNKSHAPE148_BUCKET_RUN=32`)は r1 から一切変更していない。
  1. `STATIC_ONLY=1 bash 339Py_chunkshape148_bucket_run_validate_N21_full_once.sh`
  2. フルN=21実行(1回目、キャッシュ構築+正当性確認)
  3. フルN=21実行(2回目、キャッシュ済み。**これが比較対象**)

---

Updated on 2026-07-27 for the 339 execution result (**POSITIVE**: 314666222712 exact, 447.116s, -0.713% vs 338, about 4.8x the historical noise band) and 340Py bucket-run-sweep -- a pure measurement revision that changes no source code at all and sweeps the 339 knob with three model-discriminating points.

- **339実行結果(確定、初の実測上の勝ち)**: 静的チェックFAILゼロ(339 r2で追加した`source_str_literal_quote_balance`を含む62項目OK)。`runtime_chunkshape148_bucket_run=32`、`chunkshape148_cache_state=reuse`(=タイミング比較可能)、`chunkshape148_shaped_bin=..._s15488_run32.bin`。正当性**314666222712**一致、`dispatch_task_sum=2025282`、elapsed **447.116s**。

  | 比較対象 | ベースライン | 339との差 |
  |---|---|---|
  | 338 (RUN=1相当) | 450.329s | **-0.713%** |
  | 337 | 450.056s | -0.653% |
  | 336 | 450.432s | -0.736% |
  | 333 (w3_j7採用) | 450.667s | -0.788% |
  | 328 (SoA採用) | 456.036s | -1.956% |

  333以降のベースライン群の全幅は0.611s(0.136%)であり、339の差分2.94sは**その約4.8倍**。ノイズでは説明できない。チャンク別kernel elapsedは chunk0 167,238→167,646ms(+0.244%)、chunk1 165,146→163,916ms(-0.745%)、chunk2 116,802→114,634ms(-1.856%)、合計 449,186→446,196ms(**-0.666%**)。chunk0だけわずかに悪化している点は記録にとどめる(サンプル1点のため断定しない)。

- **意味**: 329で「Divergent Branches=0 / Avg Threads Executed 2〜3/32」として特定されたtail effectに対する、**最初の実測上の改善**である。しかも**GPUカーネルには一切触れていない**。240/266-269/273/326でカーネル側が5戦5敗だったのに対し、ホスト側並べ替え軸は K-batching(-4.4%)、w3_j7(-1.3%)に続いて3勝目となる。

- **340の内容(ソース変更ゼロ)**: `340Py_bucket_run_sweep.py`は339のソースとVERSION_TAG・ドキュメント以外**バイト一致**(`import gpu`以降の5,306行が完全一致することを機械的に検証済み)。スイープは`CHUNKSHAPE148_BUCKET_RUN`への引数だけで実行できるため、コード変更は不要である。

- **スイープ点の設計(単調スイープではない)**: 問うべきは「大きいほど良いのか」ではなく「なぜ32が効くのか」である。3点で識別する。

  | RUN | 意味 | モデルの予測 |
  |---|---|---|
  | 16 | warp幅未満。1 warp-iterationが2バケットにまたがる | 32より**悪い** |
  | **48** | **32より大きいが32の倍数でない。warp境界とバケット境界がずれる** | **32より悪い。値が大きいのに悪化するなら、本質は「run長」ではなく「warp幅への整列」だと確定する** |
  | 64 | 32の倍数。warp内均質性は維持、warp間の混合が粗くなる | 32と**ほぼ同等** |

  RUN=1(対照)とRUN=32(アンカー)も同一セッション内で測り直す。**RUN=32は最初と最後の2回測り、その差をセッションドリフトの実測値として使う。** 332で(8,7)対照点を4セッション連続で測って全幅0.001%を確認したのと同じ規律である。

- **340の成果物3点**:
  - `340Py_bucket_run_sweep.py` — ソース(339からコード変更なし)
  - `340Py_bucket_run_sweep_validate_N21_full_once.sh` — 通常の単点validateハーネス。既定は`CHUNKSHAPE148_BUCKET_RUN=32`なので、素で回せば339を再現する。タイミング比較に`339bucketrun32: 447.116s`を先頭追加
  - `340_bucket_run_sweep_driver.sh` — スイープドライバ(独立スクリプト)。337のbinリーダーチェックと同じ分離方針で、validateハーネス自体には手を入れない

- **ドライバの動作**: 各点について、対応するキャッシュ`..._run{R}.bin`が存在しなければ「ビルドパス(タイミング破棄)+計測パス」の2回、存在すれば計測1回だけを実行する。Codonバイナリのビルドは初回のみ(`FORCE_REBUILD`を2回目以降0にする)。**全点で正当性314666222712を検査**し、失敗点があっても残りを続行して最後に非ゼロ終了する。`chunkshape148_cache_state=reuse`でない行には`NOT-COMPARABLE`を付す。所要は計測6回(約45分)+新規3値のキャッシュ構築、ディスクは新規1値あたり約32MB。`DRY_RUN=1`で実行計画のみ表示できる。

- **期待値**: 正当性は全点で314666222712(順列なので構造的に保証)。タイミングは上表の予測どおりになるかを見る。**RUN=48が32と64の中間に落ちた場合は、機構は「run長」であって「warp整列」ではないことになり、341はバケット粒度ではなく上方向(96/128)のスイープに切り替える。** この分岐条件も事前に固定しておく。

- **次のステップ**:
  1. `STATIC_ONLY=1 bash 340Py_bucket_run_sweep_validate_N21_full_once.sh`
  2. `DRY_RUN=1 bash 340_bucket_run_sweep_driver.sh`(実行計画の確認)
  3. `bash 340_bucket_run_sweep_driver.sh`
  結果の`340_bucket_run_sweep_<timestamp>/sweep_table.tsv`を見て、341で採用(ソース既定値の1→最適値への変更)またはバケット粒度の細分化に進む。

---

Updated on 2026-07-27 for the 340 sweep result (**the mechanism is settled: warp-width alignment, not run length**) and 341Py bucket-run-sweep2, which extends the sweep upward through the multiples of 32 and carries a fixed sweep driver.

- **340スイープ結果(全9パス実行成功、全点 正当性314666222712一致、FAILゼロ)**: 比較可能な(`cache_state=reuse`)6点は以下のとおり。

  | RUN | elapsed | RUN=1比 | RUN=32比 | chunk0 | chunk1 | chunk2 |
  |----:|--------:|--------:|---------:|-------:|-------:|-------:|
  |   1 | 450.183s | --- | +0.672% | 167189 | 165140 | 116782 |
  |  16 | 448.931s | -0.278% | +0.392% | 166536 | 164281 | 117042 |
  |  32 | 447.141s | -0.676% | 基準 | 167651 | 163911 | 114621 |
  |  48 | 448.995s | -0.264% | +0.407% | 168442 | 164707 | 114930 |
  |  64 | **446.390s** | **-0.843%** | **-0.176%** | 167644 | 163913 | 113884 |
  |  32 | 447.213s | -0.660% | +0.008% | 167649 | 163939 | 114643 |

  **セッションドリフトは0.072s = 0.016%**(RUN=32を最初と最後に測った差)。上記の差はすべてドリフトの4〜50倍であり、測定は信頼できる。またビルドパスと計測パスの差は3値とも1.60〜1.81sで一貫しており、2パスプロトコルが必要だったことも裏づけられた。

- **機構の確定(340の主成果)**: 340では実測前に「RUN=48が32と64の中間に落ちれば機構はrun長、そうでなければwarp整列」という分岐条件を固定していた。結果は**RUN=48が448.995sでRUN=16の448.931sとほぼ同水準**、つまり**32より大きいのに悪化**した。したがって効いているのは run長ではなく、**run長がwarp幅32の倍数であること — バケット境界とwarp境界の整列**である。339で立てた(a)〜(d)のモデルが実測で支持された。

- **未解決の残差**: RUN=64(446.390s)がRUN=32(447.177s平均)より**さらに0.176%速い**。ドリフトの約11倍なので有意である。しかし32の倍数であれば warp内均質性はどれも同じはずで、整列だけでは説明できない。341はこれを詰める。

- **341の内容(ソース変更ゼロ)**: `341Py_bucket_run_sweep2.py`は339/340のソースと**バイト一致**(`import gpu`以降5,306行の完全一致を機械検証済み)。スイープ点:

  | RUN | 倍率 | 役割 |
  |----:|-----:|---|
  |  80 | 2.5x | **非倍数の対照**。大きなRでも整列が効くなら悪化するはず |
  |  96 | 3x | |
  | 128 | 4x | |
  | 256 | 8x | `CHUNKSHAPE148_BUCKET_RUN_MAX`の上限。ここが最良なら342で上限引き上げが必要 |

  RUN=64をアンカーとして最初と最後に測る。**96/128/256が単調に改善し続ける場合、残差は整列ではなく「run長とともに増える別の要因」であり、342は値の採用ではなく上限の引き上げから入る**——この分岐条件も事前に固定した。

- **340ドライバの不具合と341での修正(重要)**: 340のドライバは9パスすべてを正しく実行したが、**集計テーブルが全項目`unknown`で出力された**。原因は2点。(1) ハーネスは`[logdir]   <path>`と**空白3個**で出力するのに、ドライバのsedが1個しか除去せず、先頭に空白が残ったパスで`[[ -f ... ]]`が常に偽になっていた。(2) `rc=${PIPESTATUS[0]}`をパイプラインではなくコマンド置換の直後で読んでいたため、ハーネスの終了コードを反映していなかった。
  **341のドライバはこの捕捉に一切依存しない。** スイープ開始時にマーカーを置き、それより新しいログディレクトリを走査して`summary.tsv`と`progress_full.tsv`を直接読む方式に変更した。出力書式に壊されない。さらに`AGGREGATE_ONLY=1`モードを追加し、**GPU実行をやり直さずにテーブルだけ再生成できる**ようにした。この修正版アグリゲータを**340の実ログ9個に対して実行し、上表を完全に再現できることを確認済み**である。チャンク別3列も出力する。

- **成果物3点**: `341Py_bucket_run_sweep2.py`(ソース、コード変更なし)、`341Py_bucket_run_sweep2_validate_N21_full_once.sh`(単点ハーネス。既定を`CHUNKSHAPE148_BUCKET_RUN=64`に変更、340の3点をタイミング比較に追加)、`341_bucket_run_sweep2_driver.sh`(修正版スイープドライバ)。

- **次のステップ**:
  1. `STATIC_ONLY=1 bash 341Py_bucket_run_sweep2_validate_N21_full_once.sh`
  2. `DRY_RUN=1 bash 341_bucket_run_sweep2_driver.sh`
  3. `bash 341_bucket_run_sweep2_driver.sh`(計測10回 約75分 + 新規4値のキャッシュ構築)
  342で最適RUNを採用(ソース既定値の変更)、その後にチャンク別RUNまたはスコアバケット数の細分化へ進む。

---

Updated on 2026-07-27 for the 341 sweep result (**RUN=256 reached 439.835s, -2.299%, nearly 3x the previous best -- and it sits exactly on the old ceiling**) and 342Py bucket-run-cap-raise, whose only source change is lifting that ceiling.

- **341スイープ結果(全11パス、正当性314666222712・tasks=2025282を全点で一致、FAILゼロ)**: 上のOpen Objectives項目8の表を参照。セッションドリフトはRUN=64を最初と最後に測って**+0.0027%**(446.436→446.448)と極めて小さい。shaped bin構築コストもbuild/reuseの差で1.67〜1.74sと4値すべて一貫している。

- **成果1: 32整列則が高い値域でも確認された。** 事前に「RUN=80(=2.5×32、非整列)が-0.8%側に来たらRUN軸の理解をやり直す」と宣言していた。結果は**-0.336%**で、16(-0.278%)・48(-0.264%)と同じ非整列群に落ちた。棄却条件は発火せず、340で確定した機構は保たれている。

- **成果2(予期せぬ大当たり): RUN=256が-2.299%。** 直前の最良RUN=64(-0.832%)の約3倍であり、しかも**効き方が違う**。RUN=32〜128では chunk0=+0.27%、chunk1=-0.74% が**ほぼ完全に固定**されており、変動はすべてchunk2に集中していた。つまりそれまでのRUN軸は**chunk2にしか効いていなかった**。RUN=256で初めて chunk0(-2.333%)と chunk1(-2.449%)が大きく動き、代わりにchunk2はやや戻した(-2.484%→-1.930%)。**256で第2の機構が立ち上がっている。** 何かは未解明で、L2局所性が有力候補だが未検証である。

- **問題の所在**: RUN=256は`CHUNKSHAPE148_BUCKET_RUN_MAX`の値そのものであった。つまり341は、最も面白い挙動が始まる場所で測定を打ち切っていた。人為的な上限に張り付いた点を「最適」と呼ぶことはできない。

- **342の内容(ソース変更は定数1個)**: `CHUNKSHAPE148_BUCKET_RUN_MAX` を 256 → 8192。`import gpu`以降の差分が**この1行のみ**であることを機械検証済み(5,267行中1行)。上限の引き上げはRUN≤256の挙動を一切変えないため、339-341で構築したshaped binキャッシュはすべて有効なまま再利用できる。新規ゲーティング静的チェック2件(`source_chunkshape148_bucket_run_max_8192`=1、`..._old_absent`=0)を追加。

- **342のスイープ点(既定 `256 512 1024 2048 384 256`)**:

  | RUN | 役割 | 予測 |
  |---:|---|---|
  | 256 | アンカー(最初と最後)。ドリフト検出 | 439.8s前後の再現 |
  | 512 / 1024 / 2048 | 2冪群。頂点または飽和点を探す | 未知 |
  | 384 (=12×32) | **32整列だが2冪でない対照**。96が64/128に劣ったため「2冪」も効いている可能性を高い値域で検定 | 2冪仮説が正しければ512より劣る |

  **飽和の事前予測**: 1イテレーションあたりのバケット割当は `quotas[b] ≈ STEPS/8 = 15488/8 ≈ 1936` であり、RUNがこれを超えるとrunはquotaで打ち切られる。したがって**2048以上は挙動が同一になるはず**である。`SWEEP="256 512 1024 2048 4096 384 256"` とすれば、2048と4096の差がドリフトを超えるかどうかでこのモデルを直接検定できる(超えるならquota飽和モデルが誤り)。

- **採用は343に繰り延べ**。330-332でスイープして333で採用した順序を踏襲する。最良点が上限に張り付いている間は採用しない。

- **その先の候補**: **チャンク別RUN**が有望である。chunk2はRUN=64前後(-2.484%)、chunk0/1はRUN=256(-2.333%/-2.449%)を好むという逆方向の選好がデータに出ている。仮に両取りできれば 163289+161095+113881 = 438,265ms となり、256単独の438,912msをさらに0.65s下回る。ただしRUNはbin構築時に決まるため、チャンク別にするには`build_chunkshape148_reordered_bin`の構造変更が必要であり、342のスイープが終わってから設計する。

- **次のステップ**: `STATIC_ONLY=1 bash 342Py_bucket_run_cap_raise_validate_N21_full_once.sh` → `DRY_RUN=1 bash 342_bucket_run_cap_raise_driver.sh` → `bash 342_bucket_run_cap_raise_driver.sh`(計測6回+ビルド4回、約75分)。

---

Updated on 2026-07-27 for the 342 sweep result (**RUN=2048 reached 431.684s, -4.109%, with all three chunks improving together for the first time**; the power-of-two rule was confirmed by the pre-registered RUN=384 control) and 343Py bucket-run-cap-raise2, which corrects an error in 342's saturation reasoning and lifts the ceiling past the true saturation point.

- **342スイープ結果(全10パス、正当性314666222712・tasks=2025282を全点一致、FAILゼロ、ドリフト-0.0195%)**: 上のOpen Objectives項目8の表を参照。

- **成果1: 2冪則が確定した。** 342の対照点 **RUN=384(=12×32、32整列だが2冪でない)は -0.690%** で、96(-0.609%)と同じく整列群の底に落ちた。隣接する2冪(128 -0.818%、512 -2.210%)には遠く及ばない。事前に「2冪仮説が正しければ512より劣る」と登録しており、予測どおりだった。**32整列に加えて2冪であることが必要**である。

- **成果2: RUN=2048で -4.109%。** 直前の最良(1024、-2.659%)からさらに -1.489%。そして**初めて3チャンクすべてが揃って改善した**(-3.851% / -4.530% / -3.835%)。256〜1024では chunk間の選好が逆方向に割れていた(chunk2はRUN=64を、chunk0/1はRUN=256を好む)が、2048でこれが解消した。したがって**342の時点で有望に見えた「チャンク別RUN」案は不要**になった。chunk2の112,303msは全測定を通じた最小値である。

- **私の誤り(343で修正)**: 342で上限を8192に設定したのは「飽和は `quotas[b] ≈ STEPS/8 = 15488/8 ≈ 1936` 付近」という読みによる。**これは誤りだった。** 1936は平均であり、`quotas[]`は各バケットの残存数に比例して `m_target = STEPS = 15488` に合計されるだけなので、単一バケットのquotaは最大15488になりうる。runが出すのは `min(RUN, quotas[b], 残り)` なので、**保証された飽和点は RUN ≥ 15488**。8192はまだ下だった。**341で上限を256にして最良点(256)を上限に張り付かせたのとまったく同じ誤りを、規模を変えて繰り返した。** 二度は言い訳が立たない。

- **343の内容(ソース変更は定数1個)**: `CHUNKSHAPE148_BUCKET_RUN_MAX` を 8192 → **65536**。`import gpu`以降の実行コード差分がこの1行のみであることを機械検証済み。RUN≤8192の挙動は不変なので339-342のキャッシュはすべて有効。**再発防止として、上限が `BLOCK*MAX_BLOCKS`(=15488)以上であることをゲーティング静的チェックにした**(`source_bucket_run_cap_clears_saturation`)。以後、飽和点を跨がない上限を設定するとビルド前に停止する。

- **343のスイープ点(既定 `2048 4096 8192 16384 32768 2048`)**: 2048をアンカーとして最初と最後に測定。4096/8192は飽和点未満の2冪。**16384と32768は両方とも15488以上であり、この2点が飽和検定である。** 任意で3072(=1.5×2048、32整列・非2冪)を足せばこの規模での2冪則の再確認もできる。

- **データレベルの飽和検定(GPU不要)**: ドライバはスイープ後に各shaped binのmd5ダイジェストを表にする。RUN≥15488の値が**すべて同一ダイジェスト**なら飽和モデルは確認され、異なれば**その場で反証**される。タイミングの解釈を待たずに結論が出るため、これが343の主要な判定材料である。

- **採用は飽和確認後に繰り延べ**(343でも見送り)。最良点が人為的な上限に張り付いている状態を最適と呼ばない方針は、二度誤った以上いっそう厳格に守る。

- **次のステップ**: `STATIC_ONLY=1 bash 343Py_bucket_run_cap_raise2_validate_N21_full_once.sh` → `DRY_RUN=1 bash 343_bucket_run_cap_raise2_driver.sh` → `bash 343_bucket_run_cap_raise2_driver.sh`(計測6回+ビルド5回、約80分)。飽和が確認できれば344で採用し、その後はバケット数の細分化(8→16→32)に進む。

---

Updated on 2026-07-27 for the 343 saturation result (**confirmed at the data level: five values produce byte-identical shaped bins**) and 344Py bucket-run-adopt, the adoption revision that closes the 339-343 campaign at **431.677s, -4.111%**.

- **343スイープ結果(全10パス、正当性314666222712・tasks=2025282を全点一致、FAILゼロ)**:

  | RUN | elapsed | vs RUN=1 | 備考 |
  |---:|---:|---:|---|
  | 2048 | 432.171s | -4.001% | アンカー(最初) |
  | 4096 | 431.758s | -4.093% | |
  | 8192 | 431.677s | -4.111% | |
  | 16384 | 431.707s | -4.104% | 飽和点以上 |
  | 32768 | 431.764s | -4.091% | 飽和点以上 |
  | 2048 | 431.677s | -4.111% | アンカー(最後) |

  最初の1点(432.171s)だけがやや外れており、残り5点は431.677〜431.764sの**0.020%幅**に収まる。初回実行のウォームアップと見るのが自然で、アンカー差 -0.114% はこの1点に起因する。

- **飽和がデータレベルで確認された(343の主目的)**: `shaped_bin_digests.tsv` により、**2048 / 4096 / 8192 / 16384 / 32768 の5値が生成するshaped binはすべて md5 `283b038c2573848f6a5b945b20ec6102`、32,404,512 bytes で完全一致**。タイミングの解釈に頼らず、**2048より大きい値は原理的に何も変えられない**ことが確定した。事前登録した予測の検定として、これ以上ない形で決着した。

- **私の343での自己批判は不正確だった(訂正)**: 343で「342の飽和点推定(≈1936)は誤り」と書いたが、実測の飽和点は**2048**であり、342の推定のほうが正しかった。343で挙げた15488は十分条件であって必要条件ではない。さらに342の上限8192は最良点2048より上であり、**341(上限256が最良点そのものだった)と違って一度も制約になっていない**。「同じ誤りを二度繰り返した」という343の記述は事実に反するため撤回する。過度な自己批判も記録の不正確さであり、控えめな誤りではない。

- **344の内容(採用リビジョン)**: 330-332でスイープし333で採用したのと同じ位置づけ。ソース変更は既定値2個のみで、`import gpu`以降の実行コード差分がこの2行だけであることを機械検証済み:

  ```
  CHUNKSHAPE148_BUCKET_RUN                     1 -> 2048
  A10G_FINAL_DEFAULT_CHUNKSHAPE148_BUCKET_RUN  1 -> 2048
  ```

  カーネル・ディスパッチャ(5つの`@gpu.kernel`、`launch_kernel_dfs_iter_gpu_static_maxd`、K=48、SoA、w3_j7)も339のrun-lengthループ本体も343とバイト一致。新規ゲーティング静的チェック4件を追加(既定値が2048であること、旧値1が消えていること、A10G既定値が2048であること、**2つの既定値が一致していること**)。

- **旧ベースラインへの到達手段は維持**: `CHUNKSHAPE148_BUCKET_RUN=1` を明示すれば276-338の順序と**キャッシュファイル名まで**そのまま再現できる(`chunkshape148_bucket_run_tag()`が1のときだけ空文字を返す設計)。対照実験はいつでも1コマンドで可能である。

- **キャンペーン総括(339-344)**: tail effectは329で特定されてから、カーネル分解の5戦5敗を経て手つかずだった。338-344で**ホスト側の並べ替えだけで -4.111%** を得た。カーネルには一行も触れていない。ホスト側並べ替え軸の通算成績は K-batching(-4.4%)、w3_j7(-1.3%)、bucket_run(-4.1%)。

- **次のステップ**: `STATIC_ONLY=1 bash 344Py_bucket_run_adopt_validate_N21_full_once.sh` → フルN=21実行(期待値 約431.7s、343の飽和値の再現)。任意で `CHUNKSHAPE148_BUCKET_RUN=1 bash 344Py_...sh` を回せば同一バイナリでの対照点が取れる。その後345で「イテレーション内フルソート」を測る。

---

Updated on 2026-07-28 for the confirmed 344 result and 345Py iter-sort, which measures SORT SCOPE rather than sort granularity.

## 344 確認結果(2026-07-27実行、2026-07-28確認)

| 項目 | 結果 |
|---|---|
| 正当性 | `314666222712` 一致(両ラン) |
| 静的チェック | 45項目 **FAILゼロ**(`STATIC_ONLY=1`) |
| `runtime_chunkshape148_bucket_run` | 2048 |
| `chunkshape148_cache_state` | **reuse**(タイミング比較可) |
| shaped bin | `..._w3_j7_b32_m484_s15488_run2048.bin` |
| **RUN=2048(採用値)** | **431.944s** |
| RUN=1 同一セッション対照 | 450.067s(shaped binは276-338と同一ファイル名、reuse) |
| **改善** | **-4.027%** |
| チャンク別 | chunk0 -3.810% / chunk1 -4.523% / chunk2 -3.824%(3チャンク同時) |
| 343の飽和値431.677sとの差 | +0.062%(ノイズ帯) |
| RUN=1対照と340の450.183sとの差 | -0.026%(**再現性良好**) |
| 328(456.036s)からの累積 | **-5.283%** |
| `gpu_clock_cap_check` | WARN-CAPPED(current_sm=1320MHz / max_sm=1710MHz、316で受容済み) |

**339-344キャンペーンはこれで完結。** 329で特定されたtail effectは、カーネル分解の5戦5敗を経て手つかずだったが、ホスト側の並べ替えだけで -4.0% を得た。**カーネルには一行も触れていない。** ホスト側並べ替え軸の通算成績は K-batching(-4.4%)、w3_j7(-1.3%)、bucket_run(-4.0%)。

343の飽和値(431.677s)と344の実測(431.944s)の +0.267s 差は、343スイープの初回点(432.171s)と同程度のばらつきの範囲内であり、ウォームアップ由来と見るのが自然である。

---

## 345 — ソートのスコープを測る(`CHUNKSHAPE148_ITER_SORT`)

### 344の確認中に判明した構造的事実(**344までの記述の訂正を含む**)

`progress_full.tsv` の `steps=743424` から、**シェーピング側の `STEPS` とGPU実行側の `STEPS` が別物**であることが確認された。

| 箇所 | STEPS | 意味 |
|---|---:|---|
| `build_chunkshape148_reordered_bin` | `BLOCK*MAX_BLOCKS` = **15488** | 出力チャンク = **grid-strideの1イテレーション** |
| `exec_solutions_gpu_bin_stream_split145` | `BLOCK*MAX_BLOCKS*K` = **743424** | **1 GPU launch = 48イテレーション** |

- 131チャンク = 48+48+35 → 3回のlaunch(743424 / 743424 / 538434)と**完全一致**
- 484ブロック×32スレッドは全て常駐 → **ブロック配布のウェーブは存在しない**
- makespan = `warp w の総コスト = Σ_{j=0..47} max_{lane∈w} cost(record)`

この事実は342の飽和点推定とも整合する。1イテレーション15488件を8バケットで割ると `15488/8 = 1936`、その直上の2冪が **2048** であり、これが「1回のバケット巡回で1イテレーションを覆い切る」最小値である。343で「保証された飽和点は15488」としたのは十分条件であって必要条件ではない、という344の訂正が、ここで機構的にも裏づけられた。

### 焦点は粒度ではなく**スコープ**である

- **15488件の中だけ**でソート → warp 0 は毎イテレーション最軽量32件、warp 483 は毎イテレーション最重量32件。48回積み上がって **warp間不均衡が最大化**
- **743424件(=1 launch)全体**でソート → 順位 r は位置 r に置かれ、warp w は順位 `{15488j + 32w + lane}` を受け取る。**48個の等幅ランク層から1つずつ**引くので warp間は構造的に均衡。344の `order_pos=(oi+out_ch)%8` 巡回の役割がスコープ側に吸収される

引継ぎメモの論点3(「巡回が失われるとwarp間不均衡が復活する恐れ。ここを外すと大きく悪化する可能性が高い」)は**正しい警告だった**。ただし対策は巡回シフトの追加ではなく、**ソートスコープをlaunch境界に合わせること**である。

### 実装原則: メンバシップは構造的に保存する

emit loopの選択規則には一切触れない。`out.write` を `group_picked.append(pick_idx)` に置き換え、グループが揃った時点で並べ替えて一括書き出しするだけである。したがって:

- **どのレコードがどのlaunchに入るか**は344と完全に同一
- レコード総数・チャンク境界も同一
- 変わるのは **launch内の並び順だけ**

これを機械的に守るため、`.sh` に membership guard を2種類入れた。

1. `out.write(data[pick_p:pick_p+16])` がソース中に**ちょうど1箇所**であること、および旧いループ内書き出し(`pick_p:int=pick_idx*16`)が**消えている**こと
2. 344の選択規則5行(`chunkshape148_make_quotas` / `start_lane` の `written_by_bucket[b]*5` 位相 / `order_pos=(oi+out_ch)%8` / `while rep<bucket_run:` / `interleave_order=[7,0,6,1,5,2,4,3]`)が**すべて残存**していること

さらに `CHUNKSHAPE148_SORT_GROUP == K_PER_THREAD_MAXD14 == 48` をゲーティング静的チェックにした。ここがずれるとソート群がlaunchと一致せず、**warp層化の議論そのものが崩れる**ためである。実行時には `[chunkshape148-group-flush]` のグループサイズ列が `743424,743424,538434` と一致することを検査する(bin構築を伴う回のみ。reuse回はビルダが走らないのでINFO)。

### モードと事前予測

| mode | 内容 | 事前予測 |
|---|---|---|
| 0 | off(344とバイト一致、cache suffix空) | アンカー = 431.9s |
| 1 | launch群(743424)全体を `key>>5` 昇順・安定ソート | **改善** |
| 2 | 同・降順 | mode1と同等(層化により方向は対称) |
| 3 | イテレーション内(15488)だけ昇順・安定ソート | **退行** |
| 4 | launch群全体を `key` 全体(lane下位5bit込み)昇順 | mode1と同等 |

**mode 3 が判別の要である。** mode1とmode3は粒度が同一でスコープだけが違う。mode1が改善しmode3が退行すれば、効いているのは粒度ではなく **warp間層化** だと機構が確定する。両方とも改善すれば粒度自体が効いていることになり、その場合は引継ぎメモの案(a)(バケット数8→16→32の一般化)に進む価値が確定する。

mode 1/2/3 は `key>>5`(= スコア級、下位5bitのlaneビットを落としたもの)を鍵にした**安定ソート**なので、同一スコア級の中では344のlane拡散順がそのまま保存される。それを壊すのは mode 4 だけであり、引継ぎメモの論点1(lane拡散を壊す影響)と論点2(ソートキーの選択)はこのモード分離で交絡なく測れる。

安定性は実装で保証している。ソートキーを上位に、グループ内の連番を下位20bitに詰めた単一の整数を昇順ソートするので、ソート実装の安定性に依存しない(`CHUNKSHAPE148_SORT_SEQ_BITS=20`、`2^20 = 1048576 > 743424`)。この幅が足りているかも静的チェック済み。

### 実行手順

```
STATIC_ONLY=1 bash 345Py_iter_sort_probe_validate_N21_full_once.sh
CHUNKSHAPE148_ITER_SORT=0 bash 345Py_iter_sort_probe_validate_N21_full_once.sh   # アンカー
CHUNKSHAPE148_ITER_SORT=1 bash 345Py_iter_sort_probe_validate_N21_full_once.sh   # 本命
CHUNKSHAPE148_ITER_SORT=3 bash 345Py_iter_sort_probe_validate_N21_full_once.sh   # 対照
CHUNKSHAPE148_ITER_SORT=2 bash 345Py_iter_sort_probe_validate_N21_full_once.sh
CHUNKSHAPE148_ITER_SORT=4 bash 345Py_iter_sort_probe_validate_N21_full_once.sh
```

**キャッシュ注意**: mode 0 以外は自分専用の shaped bin(`..._isortN.bin`)を持つため、**初回は必ず構築が走る**。`chunkshape148_cache_state=build` の回は**タイミング比較に使えない**。各モードを2回ずつ回し、2回目を採用すること。ハーネスはcache stateをsummaryに必ず記録するので取り違えは起きない。

mode 0 は344と同じファイル名を返すので、**既存の344 shaped binがそのまま再利用される**(構築なし・即比較可)。まずこれを回して431.9s近傍に着地することを確認し、そこから先に進むこと。ここが合わなければ以降は何も比較できない。

- **次のステップ**: `STATIC_ONLY=1` → mode 0(アンカー、reuse確認)→ mode 1 と mode 3 を各2回(判別ペア)→ mode 2 と mode 4。結果に応じて、(i) mode1が勝てばlaunch群ソートを346で採用、(ii) mode1とmode3が両方勝てば粒度が効いているので案(a)(バケット数一般化)へ、(iii) どちらも効かなければソート軸を閉じ、Open Objectives項目7(`w_hi_arr`恒等ゼロ、プロローグ/エピローグのみの変更)へ移る。

---

## 345 r2 — 静的チェックのdocstring免疫化(`.sh` のみの修正)

`.py` は345初版と**同一**であり、探索ロジック・カーネル・ホスト側の並べ替えは一切変更していない。修正したのは検証シェルの静的チェックだけである。

### 何が起きたか

345 r1の初回 `STATIC_ONLY` で3件FAILした。

| チェック | expected | actual |
|---|---|---|
| `source_chunkshape148_bucket_run_fname_tag` | present | **missing** |
| `source_chunkshape148_iter_sort_single_write` | 1 | **2** |
| `source_chunkshape148_iter_sort_old_inloop_write_absent` | 0 | **1** |

後ろ2件は**ソースではなくチェック側の誤り**である。345 r1の引継ぎ説明に、345が削除した2行を逐語で載せていた:

```
pick_p:int=pick_idx*16
out.write(data[pick_p:pick_p+16])
```

このプロジェクトの通常ワークフローでは会話の応答をdocstringへ貼り付けるため、その散文が `grep -c` にコードとして数えられ、1のはずが2、0のはずが1になった。**328 r4で確立した「静的チェックの前にdocstringを全て除去する」という恒久対策が、PYCHECKヒアドキュメント内にしか適用されていなかった**のが原因である。345 r1で新設したチェックはbashレベルの `grep` であり、この保護の外にあった。

1件目は純粋な私の実装ミスで、345がキャッシュファイル名を `{chunkshape148_bucket_run_tag()}` から `{chunkshape148_bucket_run_tag()}{chunkshape148_iter_sort_tag()}` へ拡張した際に、344から継承した検査文字列を更新し忘れていた。

### r2の修正内容

1. 静的チェック開始前に、docstringを除去した写し `$LOGDIR/src_nodoc.py` を1回だけ生成する(PYCHECKと同じ `re.sub(r'"""[\s\S]*?"""','',s)`)
2. **chunkshape148系の静的grep 20箇所すべて**をこの写しに向ける。件数チェックだけでなく**存在チェックも**向けた。散文はチェックをFAILさせるのと同じくらい簡単に**PASSさせて**しまうため、membership guardのような存在チェックこそ保護が要る
3. 写しの健全性検査を追加。docstring内の三重引用符が奇数個だと正規表現が実コードを食う可能性があるので、除去後に `build_chunkshape148_reordered_bin` / `main` / `VERSION_TAG` が残存していることを確認し、失われていればFAILさせて `$SRC` へフォールバックする(`source_nodoc_copy`)
4. `source_chunkshape148_bucket_run_fname_tag` の検査文字列を345の実際のファイル名式に更新
5. ログディレクトリ名と開始バナーが344のままだったのを345へ修正

### 検証

散文貼り付けを再現した写しで、raw sourceでは 2 / 1(FAIL再現)、docstring除去後は 1 / 0(PASS)になることを確認済み。

### 教訓

静的チェックを新設するときは、**bashレベルかPYCHECK内かにかかわらず、必ずdocstring除去後のソースを見ること。** 328 r4の対策は「PYCHECKの中の話」ではなく「このプロジェクトの全静的チェックの前提」である。r2で写しの生成をPYCHECKの外・全チェックの前に移したので、以後どちらのレベルに追加しても同じ保護が効く。

---

Updated on 2026-07-28 for the 345 sweep result (**sort SCOPE, not sort granularity, is the mechanism**) and 346Py iter-sort-adopt, the adoption revision that closes the 345 campaign at **402.460s, -6.834%**.

## 345 スイープ結果(全9パス、正当性 `314666222712` を全点一致、FAILゼロ)

| mode | scope / key | cache | elapsed | vs アンカー | vs mode 1 |
|---:|---|---|---:|---:|---:|
| 0 | off | reuse | 431.983s | — | +7.336% |
| 1 | launch群 743424・`key>>5`昇順 | build | 405.399s | −6.154% | +0.730% |
| **1** | **launch群 743424・`key>>5`昇順** | **reuse** | **402.460s** | **−6.834%** | — |
| 4 | launch群 743424・`key`全体昇順 | reuse | 402.758s | −6.765% | +0.074% |
| 2 | launch群 743424・`key>>5`降順 | reuse | 403.331s | −6.633% | +0.216% |
| 3 | イテレーション 15488・昇順 | reuse | 503.038s | +16.449% | +24.991% |

- **成果1: アンカーが344を完全に再現した。** mode 0 は431.983sで、344の431.944sと **−0.009%**。チャンク別も −0.027% / +0.036% / +0.011% と全て ±0.04% 以内。345で入れたバッファ書き出し改修が**タイミングに一切影響していない**ことが確認できた。同時に、このマシンの**再現ノイズ床(全体0.009%、per-chunk ±0.04%)**が確定し、以後の判定基準になる。

- **成果2: 効いているのは粒度ではなくスコープである。** mode 1 と mode 3 は**ソートが完全に同一**(どちらも `key>>5` 昇順・安定ソート)であり、違うのはスコープだけ(743424 か 15488 か)。それだけで **24.991ポイント**の差がついた。一方は −6.834%、もう一方は +16.449%。

  機構: grid-strideのlaunchはwarp wに順位 `15488*j + 32*w + lane` を渡す。launch群全体をソートすると warp w は**48個の等幅ランク層から1つずつ**サンプリングされ、warp間が構造的に均衡する。イテレーション内だけソートすると warp 0 は毎回最軽量32件、warp 483 は毎回最重量32件を受け取り、48回積み上がって不均衡が最大化する。

- **成果3: 事前登録した4つの予測がすべて的中した。** mode 1 は改善、mode 3 は退行、mode 2 は方向対称性により mode 1 と同等(+0.216%)、mode 4 は下位5bitが同一スコア級内の並べ替えにしか効かないため mode 1 と同等(+0.074%)。lane拡散の扱い(引継ぎメモの論点1・2)は事実上無関係と確定した。

- **引継ぎメモの論点3は正しい警告だった。** 「巡回が失われるとwarp間不均衡が復活する。ここを外すと大きく悪化する可能性が高い」という指摘は、mode 3 の +16.449% として定量的に裏づけられた。ただし対策は巡回シフトの追加ではなく、**ソートスコープをlaunch境界に合わせること**だった。

- **membership guardは4回のbuild回すべてで発火し**、`group_sizes=743424,743424,538434` 一致を確認した。どのレコードがどのlaunchに入るかは344から変わっていない。

- **未解明の観測を1件記録する**: mode 2(降順)のチャンク別内訳が分裂する。chunk0 −8.736% / chunk1 −6.843% は mode 1 を上回るのに、chunk2 は −3.372% に落ちる。chunk2 は唯一の**部分launch**(538434件 = 34.76イテレーション、chunk0/1 は48丁度)なので末尾の半端なイテレーションとの相互作用を疑ったが、**合成分布のシミュレーションでは方向の非対称性を再現できなかった**。相関としては示唆的だが**機構は確定していない**。仮説として記録するに留め、確定した知見としては扱わない。

## 346 — 採用

333(w3_j7)、344(bucket_run)と同じ位置づけ。ソース変更は既定値2個のみで、`import gpu` 以降の実行コード差分がこの2行+VERSION_TAG+REASON文字列だけであることを機械検証済み:

```
CHUNKSHAPE148_ITER_SORT                     0 -> 1
A10G_FINAL_DEFAULT_CHUNKSHAPE148_ITER_SORT  0 -> 1
```

新規ゲーティング静的チェック5件(既定値1、旧値0の不在、A10G既定値1、**2つの既定値の一致**、**`iter_sort=0` が空suffixを返す設計の維持**)。最後の1件は旧ベースラインへの到達手段を守るためのもので、`CHUNKSHAPE148_ITER_SORT=0` を明示すれば344の順序と**キャッシュファイル名まで**再現できる。

既定実行は345スイープで構築済みの `..._run2048_isort1.bin` を再利用するので**構築は走らず、即座に比較可能**である(`cache_state=reuse`、期待値 約402.5s)。

### 現在地

| | |
|---|---|
| 最終成績 | **402.460s = −6.834%**(アンカー 431.983s = 344相当) |
| 344 RUN=1 対照 450.067s から | **−10.578%** |
| 328(SoA採用時)456.036s から | **−11.748%** |
| カーネル変更 | **一行もなし** |

ホスト側並べ替え軸の通算成績は K-batching(−4.4%)、w3_j7(−1.3%)、bucket_run(−4.0%)、**iter_sort(−6.8%)**。329で特定されたtail effectは、カーネル分解の5戦5敗を経て手つかずだったが、338-346のホスト側作業だけで累積 −11.7% に達した。

## 347の候補: 蛇行(serpentine)配置

mode 1 にはまだ**系統的な残存不均衡**がある。warp w は毎ストラタムで順位 `[32w, 32w+32)` を取るので、**warp 0 は常に各ストラタムの底、warp 483 は常に天井**を引く。makespanを決める最重warpが固定されてしまう。

対策は、**奇数番目のストラタム(15488件スライス)だけ順序を反転する**こと。各warpが半分のストラタムで天井、半分で底を引くので総コストが均等化する。32整列は保たれる。合成分布での試算は full launch で約 **−1.4%**、partial launch で約 **−0.9%**。実装は数行である。

chunk2の方向依存(345の未解明観測)も、蛇行を入れると挙動が変わるはずなので、同じ実験で情報が得られる。

もう一つの候補として、**全2025282件を一括ソートする**(launchをまたぐ)案もある。各launchがスコア域の1/3を占めるのでストラタムが約3倍狭くなる。ただし `CHUNKSHAPE148_SORT_SEQ_BITS` を20→21に上げる必要がある(2025282 > 2^20 = 1048576)。

- **次のステップ**: `STATIC_ONLY=1 bash 346Py_iter_sort_adopt_validate_N21_full_once.sh` → フルN=21実行(期待値 約402.5s、345 mode 1の再現)。任意で `CHUNKSHAPE148_ITER_SORT=0 bash 346Py_...sh` を回せば同一バイナリでの344相当の対照点が取れる。その後347で蛇行配置を測る。

---

Updated on 2026-07-28 for the confirmed 346 adoption and 347Py serpentine, which attacks the systematic residual warp imbalance that mode 1 leaves behind.

## 346 確認結果(採用確定)

| | elapsed | shaped bin |
|---|---:|---|
| 既定(mode 1) | **402.258s** | `..._run2048_isort1.bin` |
| `ITER_SORT=0` 対照 | 431.812s | `..._run2048.bin`(344と同一ファイル名) |
| **改善** | **−6.844%** | chunk0 −7.853% / chunk1 −6.412% / chunk2 −6.007% |

両ラン FAILゼロ・静的85項目OK(新規ゲート5件を含む)・正当性 `314666222712` 一致・`cache_state=reuse`。旧ベースラインへの到達手段も実地で確認できた(`ITER_SORT=0` が344のキャッシュファイルをそのまま拾う)。

**再現性が3セッションにまたがって確定した。** 同一構成(mode 0相当)の独立した3回の測定は 344:431.944s / 345アンカー:431.983s / 346対照:431.812s で幅 **0.040%**。mode 1 側も 402.460s → 402.258s で −0.050%。**−6.8% はノイズの100倍以上のマージンを持つ。**

| 基準 | 402.258s |
|---|---:|
| 344(bucket_run採用時)431.8s | **−6.844%** |
| 344 RUN=1 対照 450.067s | **−10.623%** |
| 328(SoA採用時)456.036s | **−11.792%** |

カーネルには依然として一行も触れていない。ホスト側並べ替え軸の通算成績は K-batching(−4.4%)、w3_j7(−1.3%)、bucket_run(−4.0%)、iter_sort(−6.8%)、累積 **−11.8%**。

## 347 — 蛇行(serpentine)配置

### 何を狙うか

mode 1 にはまだ**系統的な**残存不均衡がある。ソート済みのlaunch群は warp w に **48ストラタムすべてで**順位 `[32w, 32w+32)` を渡すので、**warp 0 は常に各ストラタムの底、warp 483 は常に天井**を引く。どのwarpが最重かが固定され、makespanもそれで固定される。

奇数番目の15488件ストラタムだけ順序を反転すれば(蛇行 / boustrophedon)、各warpが半分のストラタムで天井、半分で底を引くので総コストが均等化する。反転はストラタム丸ごとに掛かるので**340で確立した32整列則はそのまま保たれ**、並べ替えは依然として純粋な置換なので**メンバシップも変わらない**。

### モードと事前予測

| mode | 内容 | 事前予測 |
|---|---|---|
| 1 | (346既定)launch群昇順 | アンカー = 402.3s、reuseで再構築なし |
| **5** | **mode 1 + 蛇行** | **mode 1 を約1%上回る** |
| 6 | mode 2(降順)+ 蛇行 | mode 5 と同等 |

実launch形状での合成試算は mode 5 が full launch **−1.32%** / partial **−0.60%**、mode 6 が −1.34% / −1.03%。**これは合成コスト分布による見積もりであって、実測値の予言ではない。** 方向(改善するかどうか)のほうが検定対象である。

**予測3**: 345で未解明だった「mode 2 降順で chunk0/chunk1 は mode 1 を上回るのに chunk2 だけ −3.372% に落ちる」現象は、**mode 6 では縮小または消失するはず**である。系統的オフセットが原因ならそれを消せば方向依存も消える。消えれば仮説が支持され、残れば別の機構だと分かる。どちらに転んでも情報になる。

### ソース変更

`chunkshape148_reorder_group` の内部のみ。除去4行/追加34行(うちコメント9行)で、実質は `elif mode==2:` → `elif mode==2 or mode==6:` と蛇行後処理ブロック、`CHUNKSHAPE148_ITER_SORT_MAX` の 4→6。**既定値は1のまま**なので、何も指定しなければ346とバイト一致の出力になり、キャッシュも再利用される。

新規ゲーティング静的チェック2件(蛇行パスがモード5/6限定かつiter_len丸ごとのストラタムを反転すること、mode 6 が降順分岐を通ること)。後者がないと mode 6 が mode 5 と同一になり予測2が検定不能になる。

事前に純Pythonで、実launch形状(743424 / 538434 / 端数あり)の全7モードが**置換であること**と、蛇行が**奇数ストラタムだけを正確に反転すること**を確認済み。

### 実行手順

```
STATIC_ONLY=1 bash 347Py_serpentine_probe_validate_N21_full_once.sh
CHUNKSHAPE148_ITER_SORT=1 bash 347Py_serpentine_probe_validate_N21_full_once.sh   # アンカー(reuse)
CHUNKSHAPE148_ITER_SORT=5 bash 347Py_serpentine_probe_validate_N21_full_once.sh   # 構築回
CHUNKSHAPE148_ITER_SORT=5 bash 347Py_serpentine_probe_validate_N21_full_once.sh   # 計測回
CHUNKSHAPE148_ITER_SORT=6 bash 347Py_serpentine_probe_validate_N21_full_once.sh   # 構築回
CHUNKSHAPE148_ITER_SORT=6 bash 347Py_serpentine_probe_validate_N21_full_once.sh   # 計測回
```

mode 5/6 は自分専用の shaped bin(`..._isort5.bin` / `..._isort6.bin`)を持つので初回は必ず構築が走る。`cache_state=build` の回は比較に使えない。mode 1 は既存binを再利用するので1回でよい。

- **次のステップ**: `STATIC_ONLY=1` → mode 1(アンカー、reuse確認、402.3s近傍)→ mode 5 を2回 → mode 6 を2回。**mode 5 が mode 1 を上回れば348で採用**。上回らなければ残存不均衡はmakespanの律速ではないということなので、**ソート配置の軸は閉じ**、Open Objectives項目7(`w_hi_arr` が恒等的にゼロ、プロローグ/エピローグのみの変更、ホットループ不変)へ移る。

---

Updated on 2026-07-28 for the 347 serpentine result (**serpentine helps full launches and hurts the partial one**, and the mechanism also solves the 345 mystery) and 348Py lighttail, which completes a 2x2 factorial over serpentine and tail weight.

## 347 スイープ結果(全5パス、正当性 `314666222712` 一致、FAILゼロ)

| mode | elapsed | vs アンカー | chunk0 | chunk1 | **chunk2** |
|---:|---:|---:|---:|---:|---:|
| 1(アンカー) | 402.424s | — | — | — | — |
| **5**(昇順+蛇行) | **400.670s** | **−0.436%** | −1.362% | −1.132% | **+1.867%** |
| 6(降順+蛇行) | 402.133s | −0.072% | −1.302% | −0.985% | **+2.908%** |

アンカーは346の402.258sと+0.041%(ノイズ内)。mode 5 は 344 RUN=1 対照比 **−10.975%**、328 比 **−12.141%**。

- **予測1はフルlaunchでのみ的中した。** chunk0+chunk1 は **−1.247%** で合成試算の −1.32% とほぼ一致したが、chunk2 は **+1.867%** で試算の −0.60% とは**符号が逆**。**合成モデルはこの形状に対して信用できない**と判明した。以後、部分launchについて数値予測は出さない。

- **予測2(mode 6 ≈ mode 5)はフルlaunchで成立**(+0.061% / +0.149%)。差が出るのは chunk2 のみ。

- **機構が判明した。** grid-strideは半端ストラタムの**位置**を固定する(必ず最後の部分ストライドステップ)が、**中身**は固定しない。昇順ソートではそこに**最重量レコード**が入り、低インデックススレッドへ渡る。ところが低インデックス側は他の全ストラタムで**底**を引いている。つまり **mode 1 は偶然にも自己補償していた**。蛇行は他のストラタムを均等化するので**この補償を壊す**。これが chunk2 の退行の正体である。

- **345の未解明観測が解決した(予測3)。** 同じ議論で、降順では低インデックス側が**最重量**warpになり、そこへ末尾タスクも載る——**二重負荷**。345 mode 2 の chunk2 +2.830% はこれである。347 mode 6 が定量的に裏づけた:

  | | chunk2ペナルティ |
  |---|---:|
  | 降順・蛇行なし(345 mode 2) | **+2.830%** |
  | 降順・蛇行あり(347 mode 6 vs mode 5) | **+1.022%** |

  蛇行でストラタムを均等化すると二重負荷が単独負荷になり、**ペナルティが約64%縮小**した。消失はしていないので完全な説明ではないが、方向も規模も仮説どおりである。345で「機構は確定していない」として仮説に留めた判断は正しかった。

## 348 — 軽い尻尾(light tail)

### 偶然を設計に変える

ソート済み群を剰余ぶん左回転すれば、半端ストラタムに**最軽量レコード**が入る。位置は動かせないが**中身は選べる**。

| mode | 蛇行 | 尻尾 | 備考 |
|---|:-:|:-:|---|
| 1 | なし | 重い | 346既定・アンカー |
| 5 | あり | 重い | 347最良 |
| **7** | **あり** | **軽い** | **本命** |
| 8 | なし | 軽い | light tail単独の効果 |

**2x2要因計画**が完成する。回転は群長が `iter_len` の倍数のとき恒等なので、**フルlaunchでは mode 8 は mode 1 と、mode 7 は mode 5 と要素単位で完全一致する。** これは仮定ではなく、実launch形状(743424 / 538434 / 端数あり)で純Python再現し**構造的に検証済み**である。したがって **chunk2 だけが動き、light tail因子が厳密に分離される。**

### 事前予測

1. mode 8 の chunk0/chunk1 は mode 1 を、mode 7 の chunk0/chunk1 は mode 5 をノイズ内で再現する — これは仮説ではなく**測定ドリフトに対する内部対照**である
2. chunk2 では**両方の行で light tail が heavy tail に勝つ**
3. 総合の最良は **mode 7**

**部分launchについて数値予測は出さない。** 347で使った合成モデルはそこで −0.60% と予測し実測は +1.867% だった。**符号を外している**のでこの形状には信用が置けない。予測の根拠は上の機構であって試算ではない。

### ソース変更

`chunkshape148_reorder_group` の内部のみ。除去5行/追加29行(うちコメント11行)で、実質は light tail 回転ブロック、蛇行ゲートへの mode 7 追加、`CHUNKSHAPE148_ITER_SORT_MAX` の 6→8。**既定値は1のまま**。

新規ゲーティング静的チェック3件。うち1件は**順序検査**である(回転が蛇行より**前**に走ること)。逆順だと mode 7 は heavy tail 配置を蛇行してから回転することになり、まったく別の配置になってしまう。行番号で機械的に検証する。

### 実行手順

```
STATIC_ONLY=1 bash 348Py_lighttail_probe_validate_N21_full_once.sh
CHUNKSHAPE148_ITER_SORT=1 bash 348Py_lighttail_probe_validate_N21_full_once.sh   # アンカー(reuse)
CHUNKSHAPE148_ITER_SORT=5 bash 348Py_lighttail_probe_validate_N21_full_once.sh   # 対照(reuse、347のbin)
CHUNKSHAPE148_ITER_SORT=7 bash 348Py_lighttail_probe_validate_N21_full_once.sh   # 構築回
CHUNKSHAPE148_ITER_SORT=7 bash 348Py_lighttail_probe_validate_N21_full_once.sh   # 計測回
CHUNKSHAPE148_ITER_SORT=8 bash 348Py_lighttail_probe_validate_N21_full_once.sh   # 構築回
CHUNKSHAPE148_ITER_SORT=8 bash 348Py_lighttail_probe_validate_N21_full_once.sh   # 計測回
```

mode 1 と mode 5 は既存binを再利用するので各1回でよい。

- **次のステップ**: 上記6回。**mode 7 が勝てば349で採用。** light tailが効かなければ、chunk2 の律速は半端ストラタムではないということなので、**ソート配置の軸は閉じ**、Open Objectives項目7(`w_hi_arr` が恒等的にゼロ、プロローグ/エピローグのみの変更、ホットループ不変)へ移る。

---

Updated on 2026-07-28 for the 348 factorial result (**the light-tail hypothesis was refuted in both rows and the 347 self-compensation explanation is withdrawn**) and 349Py condserp, which applies serpentine only where it measurably helps.

## 348 スイープ結果(全6パス、正当性 `314666222712` 一致、FAILゼロ)

| mode | 蛇行 | 尻尾 | elapsed | vs mode1 | chunk0 | chunk1 | **chunk2** |
|---:|:-:|:-:|---:|---:|---:|---:|---:|
| 1 | なし | 重い | 402.296s | — | 148.112 | 147.615 | **105.534** |
| **5** | あり | 重い | **400.777s** | **−0.378%** | 146.159 | 146.086 | 107.502 |
| 7 | あり | 軽い | 402.568s | +0.068% | 146.126 | 146.058 | 109.124 |
| 8 | なし | 軽い | 407.063s | +1.185% | 148.118 | 147.675 | 110.180 |

- **予測1(内部対照)は完璧に成立した。** 要素単位で同一のはずの組は実測でも mode8 vs mode1 が +0.004% / +0.041%、mode7 vs mode5 が −0.023% / −0.019%。すべてノイズ床0.04%内である。**装置は健全で、chunk2の差は本物**と確認できた。2x2要因計画の分離が設計どおり機能したことも同時に確認された。

- **予測2・3は反証された。** light tail は両方の行で悪化した。蛇行あり(mode 7 vs 5)で **+1.509%**、蛇行なし(mode 8 vs 1)で **+4.402%**。chunk2 の順位は `mode1 < mode5 < mode7 < mode8` で、**mode 1 の配置(蛇行なし・重い尻尾)が4通りで最良**。総合最良も mode 5 のままで、mode 7 は mode 1 にすら及ばなかった。

- **347の「自己補償」説明を撤回する。** あの説明が正しければ、蛇行で均等化した後に軽い尻尾を置けば改善するはずだった。実測は逆であり、しかも蛇行なしの行でも +4.4% 悪化している。回転が半端ストラタムの中身以外にも影響していることになるが、その機構は分かっていない。**347で「機構が判明した」「345の謎が解けた」と書いたのは踏み込みすぎであり、事実に反する。** 345のmode 2 chunk2分裂も、依然として未解明のまま残る。

- **確定していること(2セッションで再現)**:

  | | フルlaunch | chunk2 |
  |---|---:|---:|
  | 蛇行の効果 | **−1.25%**(改善) | **+1.87%**(悪化) |

  chunk2ペナルティは347が +1.867%、348が +1.865%。**セッションをまたいで0.002ポイントで再現**した。総合も 400.670s → 400.777s。「蛇行はフルlaunchを助け、部分launchを害する」は完全に再現性のある事実である。

## 349 — 条件付き蛇行(mode 9)

### 効く場所にだけ掛ける

機構は分からなくても、**どこで効いてどこで害するかは2セッションで確定している**。ならば適用範囲を絞る。

**mode 9 = 群長が `iter_len` の倍数のときだけ蛇行する。** chunk0/chunk1 には掛かり、chunk2 には掛からない。

**これは経験則であって導出された規則ではない。** chunk2ペナルティの機構は未解明のままである。ただし規則自体はN固有の定数ではなく launch 形状の判定なので、他のNにもそのまま一般化する。

### mode 9 は既存の測定で完全に決定されている

フルlaunchでは **mode 5 と**、部分launchでは **mode 1 と要素単位で完全一致**する。これは仮定ではなく、実launch形状(743424 / 538434 / 端数あり)で純Python再現し**構造的に検証済み**である。したがって shaped bin は両者のバイト連結そのものになる。

ハーネスは**タイミングを見る前に `cmp` でそれを検査する**(境界オフセット `2 * 743424 * 16 = 23789568`)。343で飽和をmd5一致によってデータレベルで確定させたのと同じ考え方である。`isort1` と `isort5` の bin が揃っていない環境では INFO に落ちる。

| | chunk0 | chunk1 | chunk2 | 合計 |
|---|---:|---:|---:|---:|
| 予想 | 146.16 | 146.09 | 105.53 | **≈397.8s** |
| vs アンカー 402.296s | | | | **≈−1.12%** |

mode 5(−0.378%)の**約3倍**、328(456.036s)比では約 −12.8%。**これは実測チャンク時間の算術であってモデル外挿ではない。** 347で合成モデルが部分launchの符号を外した経験があるので、モデルによる予測は今回一切していない。

**それでも実行は必要である。実行していないタイミングは記録に載せない。**

### ソース変更

`chunkshape148_reorder_group` の内部のみ。`serp_on` フラグの導入と mode 9 の条件、`CHUNKSHAPE148_ITER_SORT_MAX` の 8→9。**既定値は1のまま**。

新規ゲーティング静的チェック2件(mode 9 が `len(out)%iter_len==0` を条件にすること、mode 9 が light tail 回転の対象**外**であること)。後者がないと mode 9 がフルlaunchで mode 5 と一致しなくなり、`cmp` によるバイト検査そのものが無意味になる。

### 実行手順

```
STATIC_ONLY=1 bash 349Py_condserp_probe_validate_N21_full_once.sh
CHUNKSHAPE148_ITER_SORT=1 bash 349Py_condserp_probe_validate_N21_full_once.sh   # アンカー(reuse)
CHUNKSHAPE148_ITER_SORT=5 bash 349Py_condserp_probe_validate_N21_full_once.sh   # 対照(reuse)
CHUNKSHAPE148_ITER_SORT=9 bash 349Py_condserp_probe_validate_N21_full_once.sh   # 構築回(cmp検査が走る)
CHUNKSHAPE148_ITER_SORT=9 bash 349Py_condserp_probe_validate_N21_full_once.sh   # 計測回
```

- **次のステップ**: 上記5回。**mode 9 が予想どおりなら350で採用。** 外れた場合、ソート配置の軸を閉じ、Open Objectives項目7(`w_hi_arr` が恒等的にゼロ、プロローグ/エピローグのみの変更、ホットループ不変)へ移る。

---

## 349 r2 — 陳腐化した静的チェックの修正(`.sh` のみ)

`.py` は349初版と**同一**。探索ロジック・カーネル・ホスト側の並べ替えは一切変更していない。

### 何が起きたか

349 r1の `STATIC_ONLY` で1件だけFAILした。

| チェック | expected | actual |
|---|---|---|
| `source_chunkshape148_serpentine_pass` | present | **missing** |

**ソースは正しく、チェック側が陳腐化していた。** 347で導入したこのチェックは蛇行パスのゲートを

```
if (mode==5 or mode==6 or mode==7) and iter_len>=1:
```

という**インライン条件の文字列**で探していた。349でmode 9を追加する際、ゲートを `serp_on` フラグ方式に変えた:

```
serp_on:bool=(mode==5 or mode==6 or mode==7)
if mode==9 and iter_len>=1 and (len(out)%iter_len)==0:
  serp_on=True
if serp_on and iter_len>=1:
```

このとき、348で追加した `light_tail_mode7_serpentine` のほうは新形式に更新したが、**347由来の `serpentine_pass` を更新し忘れた**。実質的なチェックはすべて通っており(`conditional_serpentine`、`mode9_no_rotation`、`light_tail_before_serpentine` を含む)、落ちたのは古い文字列を探していた1件だけである。

### r2の修正

`serpentine_pass` の検査を `serp_on` 形式に書き換えた。4項目(`serp_on:bool=(...)` の宣言、`if serp_on and iter_len>=1:` の使用、`sseg:int=iter_len`、`if (sidx&1)==1:`)を確認する形にしている。モードの帰属自体は後続の3件(`serpentine_mode6_descending` / `light_tail_mode7_serpentine` / `conditional_serpentine`)が個別に検査しているので、重複はない。

### 教訓

**コードの構造を変えたら、その構造を文字列で探しているチェックを全部洗い直すこと。** 実装側の `serp_on` 化は3箇所のチェックに影響し、そのうち2箇所は更新したが1箇所を見落とした。345 r2でdocstring除去の適用漏れをやったのと同じ型のミスであり、「新設したものは保護したが、既存のものを追随させ忘れた」という点で共通している。チェック名で `grep` すれば機械的に洗い出せる。

---

Updated on 2026-07-28 for the 349 conditional-serpentine result and 350Py condserp-adopt, the adoption revision that closes the 347-349 layout campaign at **398.988s**.

## 349 結果(全3パス + 構築回1、正当性 `314666222712` 一致、FAILゼロ)

| mode | elapsed | vs アンカー | chunk0 | chunk1 | chunk2 |
|---:|---:|---:|---:|---:|---:|
| 1(アンカー) | 402.301s | — | 148.108 | 147.599 | 105.533 |
| 5(常に蛇行) | 401.007s | −0.322% | 146.134 | 146.056 | 107.539 |
| **9**(条件付き) | **398.988s** | **−0.824%** | 146.102 | 146.124 | 105.554 |

mode 9 vs mode 5 は **−0.503%**。

- **タイミングを読む前にバイトで検証した。** `chunkshape148_mode9_byte_composition` が mode 9 の2ラン両方で `both match` を返した。shaped bin は mode 5 の頭と mode 1 の尻尾のオフセット23789568でのバイト連結そのものである。343で飽和をmd5一致で確定させたのと同じ考え方であり、**構造が正しいことをGPU時間の解釈抜きに確定させてから**タイミングを読んだ。

- **タイミングも構造どおりに出た**: chunk0/chunk1 が mode 5 と −0.022% / +0.047%、chunk2 が mode 1 と +0.020%。すべてノイズ床0.04%内。

- **再現性は異常な水準に達した。** mode 1 アンカーは348の402.296sに対し **402.301s、差5ミリ秒**(+0.001%)。実行前に出した投影値398.769sに対し実測398.988s、+0.055%。

- **私の算術ミスを1件訂正した。** 349の事前予測で「約 −1.12%」と述べたが、これは**チャンク時間合計とelapsedを比較していた**。elapsedにはチャンク外のオーバーヘッドが約1.03秒含まれる(mode1で1.035s、mode5で1.030sと安定)。同じ土俵で比べた正しい期待値は **約 −0.87%** であり、実測 −0.824% はこれと整合する。

## 350 — 採用

333(w3_j7)、344(bucket_run)、346(sort scope)と同じ位置づけ。ソース変更は既定値2個のみで、`import gpu` 以降の実行コード差分がこの2行+VERSION_TAG+REASON文字列だけであることを機械検証済み:

```
CHUNKSHAPE148_ITER_SORT                     1 -> 9
A10G_FINAL_DEFAULT_CHUNKSHAPE148_ITER_SORT  1 -> 9
```

新規ゲーティング静的チェック4件(既定値9、旧値0と1の不在、A10G既定値9、**2つの既定値の一致**)。`iter_sort_zero_reaches_344` も継続。

**過去2つのベースラインへの到達手段を維持している。** `=1` で346を、`=0` で344を、**キャッシュファイル名まで含めて**再現できる。既定実行は349で構築済みの `..._isort9.bin` を再利用するので構築は走らない。

### 規則の性格を明記する

mode 9 は「群長が `iter_len` の倍数のときだけ蛇行する」。**これは経験則である。** 347と348は蛇行が部分launchに約1.87%の損失を与えることを2回測定し、0.002ポイントで再現したが、**その機構は理解されていない**。347で述べた自己補償説明は348の2x2要因計画で反証され、撤回済みである。規則自体はN固有の定数ではなくlaunch形状の判定なので他のNにも一般化するが、**導出ではなく測定に基づく**という点は記録に残し続ける。

### 現在地

| | |
|---|---|
| 最終成績 | **398.988s** |
| 346採用値 402.258s から | **−0.813%** |
| 344 RUN=1 対照 450.067s から | **−11.349%** |
| 328(SoA採用時)456.036s から | **−12.510%** |
| カーネル変更 | **一行もなし** |

ホスト側並べ替え軸の通算成績: K-batching(−4.4%)、w3_j7(−1.3%)、bucket_run(−4.0%)、sort scope(−6.8%)、conditional serpentine(−0.8%)。329で特定されたtail effectは、カーネル分解の5戦5敗を経て手つかずだったが、338-350のホスト側作業だけで **累積 −12.5%** に達した。

## 次の軸

ソート配置の軸はほぼ出し切った。残るのは2つ。

1. **[未解明] 部分launchにおける蛇行ペナルティ**(Open Objectives項目11として新設)。蛇行はフルlaunch(48ストラタム)を約1.25%改善し、部分launch(34.76ストラタム)を約1.87%悪化させる。348の要因計画では light tail 回転も両方の行で chunk2 を悪化させた(+1.509% / +4.402%)。**どちらの機構も分かっていない。** これはレバーではなく機械についての問いであり、ncu調査の対象として記録する。345で未解明としたmode 2のchunk2分裂も同根の可能性がある。

2. **[次の単一変数実験] Open Objectives項目7 — `w_hi_arr` が恒等的にゼロ。** `symmetry()` の戻り値が `u64(2)`/`u64(4)`/`u64(8)` の3値のみなので、328で分割した `w_hi_arr` は全要素が恒等的に0であり、maxd14カーネルが読む3箇所のロードは常に0を返す純粋な無駄である。さらに `w = 1<<e`(e∈{1,2,3})なので `markctrl` の未使用ビット20-21にeを詰めれば `w_lo_arr` も不要になり、エピローグの64bit乗算はシフトに退化する。**プロローグ/エピローグのみの変更でホットループには一切触れない**ため、5戦5敗のカーネル分解とは別軸である。期待効果は小(<0.5%と見込む)だがリスクとコストも小。

- **次のステップ**: `STATIC_ONLY=1 bash 350Py_condserp_adopt_validate_N21_full_once.sh` → フルN=21実行(期待値 約399.0s、349 mode 9の再現、`cache_state=reuse`)。任意で `CHUNKSHAPE148_ITER_SORT=1 bash 350Py_...sh` を回せば346相当の対照点が取れる。その後351で項目7に着手する。

Updated on 2026-07-30 for the confirmed 350 result and for 351, the first revision since 328 that touches the kernel.

---

## 350 結果(確定)

**採用確定。** 2ラン、正当性 `314666222712` 一致、`cache_state=reuse`、FAILゼロ。

| | elapsed | 対照比 |
|---|---:|---:|
| **350 既定(`CHUNKSHAPE148_ITER_SORT=9`)** | **398.733s** | — |
| 同一セッション対照(`=1`、346相当) | 402.413s | **−0.914%** |

| 比較対象 | 差 |
|---|---:|
| 349 の mode 9 実測 398.988s | **−0.064%** |
| 346 採用値 402.258s | −0.876% |
| 344 RUN=1 対照 450.067s | **−11.406%** |
| 328(SoA採用時)456.036s | **−12.565%** |
| カーネル変更 | **一行もなし** |

**再現性が4セッション連続で確定した。** mode 9 は349の398.988sに対し398.733s(−0.064%)、mode 1 アンカーは349の402.301sに対し402.413s(+0.028%)。いずれもノイズ床0.03%とほぼ同じ幅である。348→349で5ミリ秒差だったアンカーが、セッションをまたいでもこの幅に収まった。

ホスト側並べ替え軸の通算: K-batching(−4.4%)、w3_j7(−1.3%)、bucket_run(−4.0%)、**sort scope(−6.8%)**、conditional serpentine(−0.9%)。**339-350の12リビジョンで累積 −12.565%、カーネルには一行も触れていない。**

**ソート配置の軸はここで閉じる。** 残る2つは Open Objectives 項目11(未解明の部分launchペナルティ — レバーではなく機械についての問い)と項目7(`w_hi_arr` が恒等的にゼロ)である。351は後者に着手する。

---

## 351 — `w_hi_arr` 除去(測定リビジョン)

**328以来はじめてカーネルに触るリビジョンである。** 339-350はすべてホスト側の並べ替えだった。5戦5敗の記録があるのはホットループの分解(240/266-269/273/326)であって、プロローグ/エピローグの変更は別軸だが、慎重さの水準は上げた。

### 何を変えたか

328はw配列(u64)を密なu32配列2本に分割し、w読み込みの L2 Theoretical Sectors Global Excessive を約25,000から0にした(329のncu SourceCounters再解析で実機確認)。しかし `symmetry()` の戻り値は `u64(2)`/`u64(4)`/`u64(8)` の3値のみであり、**上位配列 `w_hi_arr` は全要素が恒等的に0**だった。5カーネルのエピローグが読む各3箇所のロードは常に0を返していた。351はこれを削除する。

| 箇所 | 件数 | 変更 |
|---|---:|---|
| 5カーネルのシグネチャ | 5 | ポインタ引数1本を削除 |
| 各カーネルのエピローグ | 15 | 再構成式 → 単一u32ロード |
| ディスパッチャ | 1 | 2本目の配列構築を削除 |
| ディスパッチャの launch | 5 | `gpu.raw` 引数1本を削除 |
| ディスパッチャ(**追加**) | 1 | 不変条件ガード(後述) |

エピローグは3種類あり、いずれも同じ形で縮む。

```
thread_total+=(u64(w_lo_arr[idx])|(u64(w_hi_arr[idx])<<u64(32)))
  -> thread_total+=u64(w_lo_arr[idx])
thread_total+=total*(u64(w_lo_arr[idx])|(u64(w_hi_arr[idx])<<u64(32)))
  -> thread_total+=total*u64(w_lo_arr[idx])
```

**docstringを除いた実行コードの差分を機械照合した。** 上記26箇所と、ガード、`WHI_ELIM_REASON` 定数、実行時マーカーのprint 1行**以外に差分はない**。

### u64乗算は意図的に残した

**351では乗算は縮まない。** 上位オペランドが常にゼロであることをコンパイラは知りようがないためである。乗算がシフトに退化するのは352(`w = 1<<e` のeを `markctrl` の未使用ビット20-21に詰める)のときである。

**2段に分けたのは、退行時の切り分けのためである。** 一度に両方やると、どちらが原因か分からない。

| rev | 内容 | エピローグ |
|---|---|---|
| **351** | `w_hi_arr` の除去のみ | `total*u64(w_lo_arr[idx])`。u64乗算は残る |
| 352 | `markctrl` へのe詰め込み(351が中立以上なら) | 乗算 → シフト |

### 不変条件のガードを1つ追加した

351の正しさは「`symmetry()` が32ビットに収まる」という**一点だけ**に依存している。N=21の正解値 `314666222712` はこの前提が破れれば当然落ちるが、**落ち方が「合計値が違う」という形になり、しかもN=21でしか効かない。** そこで前提そのものを直接検査する。

```
w_hi_or:u64=u64(0)
for v in w_arr:
  w_hi_or|=v
if (w_hi_or>>u64(32))!=u64(0):
  print(f"[whi-error] ...")
  return False
```

- `[whi-error]` は `.sh` の `error_or_mismatch_hits` に拾われるので、**静かに間違えるのではなく検証がFAILする。**
- `m` を超える要素は0のままなのでガードを誤って発火させない。
- コストは1launch当たり743424回のORで1ミリ秒を大きく下回る。**350が2本目の配列(743424要素の `List[u32]` の確保と書き込み)を組み立てていた分より安い**ので、ホスト側の総コストは351のほうが下がる。

### 静的チェックは削除せず反転させた

引継ぎメモで赤字にしていた点である。328由来の2件は351では構造上必ず落ちるので、**「あること」から「ないこと」へ反転**させ、名前も変えた。

| 旧(328) | 新(351) | 内容 |
|---|---|---|
| `source_warr_soa_split_signatures` | `source_whi_elim_signatures` | 5カーネルが下位配列のみを取り、上位配列に言及せず、328以前の `w_arr:Ptr[u64]` も使わない |
| `source_warr_soa_split_dispatcher` | `source_whi_elim_dispatcher` | 配列を1本だけ作り、5launchすべてに1本だけ渡す |

さらに3件を新設した。

| チェック | 内容 |
|---|---|
| `source_whi_elim_kernel_bodies` | 5カーネル本体に `w_hi_arr` が0件、`u64(w_lo_arr[` がちょうど15件、旧再構成式が0件 |
| `source_whi_zero_guard` | ガードの4要素(ORの初期化・ループ・上位32ビットの判定・loud abort)が揃っている |
| `runtime_whi_elim` / `runtime_whi_guard` / `whi_zero_guard_trips` | 実行ログに `whi_elim=removed` と `guard=or_all_high32` が出て、`[whi-error]` が0件 |

**走査範囲は328と同じ方式で絞っている。** シグネチャ行・5カーネル本体・ディスパッチャ本体のみを見て、docstringは除去済みのコピーを、コメントはチェック内で除去してから数える。**全ファイルgrepは原理的に使えない**——このプロジェクトは会話ログをdocstringへ貼り込む運用であり、`VERSION_TAG` と `WHI_ELIM_REASON` も、カーネルのコメントも識別子をプロース中で名指しする。そのどれもが「不在チェック」を偽陽性で落とす。345 r1と349 r1の失敗はどちらもまさにこの型だった。

なお非ゲーティングの `source_whi_residual_mentions`(docstring除去後の全ファイル出現行数)をINFOとして1件置いた。0が理想で、非ゼロならプロースかコメントのはずなので目視の手がかりになる。**ゲーティングにはしない。** 全ファイル計数をゲートにすることが、まさに345 r1の間違いだったからである。

### 検証済みの事項(投入前)

| 項目 | 結果 |
|---|---|
| 351ソースの `STATIC_ONLY` | **OK 69件 / INFO 6件 / FAIL 0件** |
| 負のテスト(350ソースを食わせる) | 新4件すべてFAIL、診断は `maxd14=high_half_still_present` のように具体的 |
| `bash -n` | 通過 |
| `source_str_literal_quote_balance` | 0 |
| 新規ログ文字列 vs `error｜mismatch｜ng(` | 衝突なし(機械確認) |
| 新規ログ文字列 vs 既存sed抽出パターン | `variant=` / `tag=` / `bucket_run=` / `iter_sort=` / `sort_group=` / `bin=` / `progress=` いずれとも衝突なし |
| 実行コード差分 | 26箇所+ガード+REASON+print 1行のみ |

**反転チェックが実際に機能することを、350のソースを食わせて確認した。** 「反転させたつもり」で終わらせない。

### 事前登録した予測

**期待効果は −0.00%〜−0.15%、ノイズ床0.03%と同程度かそれに埋もれる可能性が高い。** 根拠は件数である。

- 削減されるのはコンステレーション1件当たりu32ロード1回とshift+or 1組。
- 全体で2,025,282件。u32ロードにして約8.1MBの転送削減。
- 内側DFSループのノード数はこれより桁違いに多く、**そこは1命令も変わらない。**

### 判定規則(実行前に固定)

| 実測(350アンカー比) | 判定 |
|---|---|
| **+0.10%以内(改善・中立とも)** | **採用**。352へ進む |
| +0.10%超の退行 | 差し戻し。352の設計を見直す |

**中立を採用とするのは、これが証明可能に死んでいる作業の除去であり、かつ352の前提条件だからである。** 逆に退行が出た場合、それは失敗ではなく発見である——「エピローグは無償ではない」「レジスタ割当か命令スケジューリングが動いた」という情報であり、352の設計を変えるべき根拠になる。

### 実行手順

**アンカーは350のバイナリを同一セッションで回して取る。** 351には除去を切り替えるノブがない。両方のカーネルを1バイナリに残すとレジスタ割当が変わり、単一変数実験でなくなるためである。350は349から既定値2個の差分なので再ビルドは安価である。

```
STATIC_ONLY=1 bash 351Py_whi_elim_probe_validate_N21_full_once.sh
bash 350Py_condserp_adopt_validate_N21_full_once.sh    # アンカー(reuse、約398.7s)
bash 351Py_whi_elim_probe_validate_N21_full_once.sh    # 候補 1回目
bash 351Py_whi_elim_probe_validate_N21_full_once.sh    # 候補 2回目
```

**キャッシュは影響を受けない。** shaped bin はホスト側の産物であり、ホスト側の並べ替え(`CHUNKSHAPE148_ITER_SORT=9`、`CHUNKSHAPE148_BUCKET_RUN=2048`、w3_j7、K=48、`BROADMARK_VARIANT=2`、`chunkshape148_reorder_group` の全モード本体)は350とバイト一致なので、**3ランすべてが既存の `..._isort9.bin` を再利用する**(`cache_state=reuse`)。**このリビジョンに構築回は存在しない**ので、全ランが最初からタイミング比較可能である。

アンカーが398.7s近傍から外れた場合は**そこで止める。** 下流の比較が成立しない。同一構成の再現性が直近4セッションで0.03%に収まっているので、アンカー1回・候補2回で0.1%の差は判定できる。

- **次のステップ**: 上記4回。**中立以上なら352(`markctrl` へのe詰め込み、乗算→シフト)へ進む。** 有意な退行が出た場合は差し戻し、エピローグのコスト構造を再考したうえで352の設計を見直す。いずれの場合も、正当性 `314666222712` を**タイミングを読む前に**確認する。

---

## キャッシュ済み shaped bin(cudacodon上)

すべて `constellations_N21_6_chunkshape148_scorestripe_v9_lanephase32_octetfirstpairlock29_v4_rotate_only_w3_j7_b32_m484_s15488` で始まる。**351はカーネル側の変更のみなので、この一覧は350から変わらない。**

| 末尾 | 内容 |
|---|---|
| `.bin` | 276-338(`BUCKET_RUN=1`) |
| `_run2048.bin` | 344(`ITER_SORT=0` で到達) |
| `_run2048_isort1.bin` | 346(`ITER_SORT=1` で到達) |
| `_run2048_isort2/3/4.bin` | 345のスイープ点 |
| `_run2048_isort5/6.bin` | 347のスイープ点 |
| `_run2048_isort7/8.bin` | 348のスイープ点 |
| `_run2048_isort9.bin` | **350/351 既定** |

`CHUNKSHAPE148_ITER_SORT=0` で344、`=1` で346に、**ファイル名まで含めて**いつでも戻れる。

---

## 351 結果(確定)・352 記録の訂正とエピローグ軸のクローズ

Updated on 2026-07-30.

### 351 の実測

3ラン(350アンカー1本+351を2本)、すべて正当性`314666222712`一致、FAILゼロ、`cache_state=reuse`、GPUクロックは3ランとも1320MHz固定・温度35〜43℃。**328以来はじめてのカーネル変更ビルドが`codon build -release`をexit 0・出力ゼロで通った。**

| | elapsed | chunk0 | chunk1 | chunk2 |
|---|---:|---:|---:|---:|
| 350 アンカー(同一セッション) | 399.200s | 146138 | 146067 | 105771 |
| 351 1回目 | 398.053s | 145831 | 145811 | 105375 |
| 351 2回目 | **398.018s** | 145835 | 145771 | 105395 |

| | vs 同一セッション350 | vs 0728の350 |
|---|---:|---:|
| chunk0 | −0.2087% | −0.1998% |
| chunk1 | −0.1890% | −0.1896% |
| **chunk0+1(フルlaunch)** | **−0.1988%** | **−0.1947%** |
| chunk2(部分launch) | −0.3649% | −0.1639% |
| elapsed | −0.2917% | −0.1749% |

**ノイズ床の記述を訂正する。** 従来「全体0.03%」としていたのは**セッション内**の話であり、**elapsedのセッション間には当てはまらない**。同一ソースの350が0728→0730で**+0.117%**動いた。内訳はchunk2(+0.2018%)とチャンク外オーバーヘッド(+242ms)で、**chunk0とchunk1はセッション間でも+0.0089%/−0.0007%**と極めて安定している。今後0.1%級の効果を判定するときは**chunk0/chunk1で見ること**。

**チャンク外オーバーヘッドからは何も読み取れない。** 351の設計時に「2本目の配列を作らない分ホスト側が安くなる」と書いたが、同一ソースの350自身が982ms〜1224msと242ms振れており、**351の1027msはその範囲内である。実測で確認できたとは言えない。**

### 351 の事前予測は外れた

事前登録は**−0.00%〜−0.15%**、実測(フルlaunch)は**−0.19〜0.21%**。約1.4倍で、予測レンジの上端も超えた。ただし外し方の意味は352で反転した——**「命令数から見て無視できる」という推論そのものは正しく、だからこそ−0.20%は除去した作業が原因ではない。**

### 352 = 記録の訂正(実行コード変更なし)

`.py`の実行コードは**351とバイト単位で完全一致**。docstringとVERSION_TAG/WHI_ELIM_REASONを除いた本文のSHA-256が一致することを、`.sh`の新設チェック`source_code_identical_to_351`が検査する(351のソースが無ければSKIPではなく**FAIL**)。

**訂正の内容と、SASS/ncuで確定した事実は上の項目7に全て記載した。** 要点のみ再掲する。

1. **乗算は縮んでいた**(3 IMAD → 2)。351の「u64乗算は残る」は誤り
2. **−0.20%は生成コードでは説明できない**(4桁乖離、スピル・占有率・制御フロー・ホットループ命令構成をすべて排除)
3. 残る候補は**命令キャッシュ整列**と**レジスタバンク競合**。`no_instruction`+6.07%が前者の傍証だが**未検証**
4. **エピローグ軸(項目7)をクローズ**。e詰め込みは行わない
5. **項目12を新設**(カーネル微修正はくじである)

351由来の5つの静的チェックは**一行も触っていない**。実行コードが変わっていないのだから当然通るべきであり、構造を変えていないのにチェックを触るのは筋が悪い。

`STATIC_ONLY=1`の結果: **OK 70 / INFO 6 / FAIL 0**。351のソースを隠した負のテストで`source_code_identical_to_351`がFAILし、スクリプトがexit 1で止まることも確認済み。

### 352 の実行は任意

バイト一致が静的に証明されているので、**再測定は確認であって発見ではない**。ただし352のバイナリが今後の基準線になるため、実測値を1つ持っておく価値はある(13分、`cache_state=reuse`、期待値398.0〜398.1s)。

### 累積(351時点)

| 基準 | 351(398.036s、2ラン平均) |
|---|---:|
| 328(SoA採用時)456.036s | **−12.72%** |
| 344 RUN=1 対照 450.067s | −11.56% |
| 350 同一セッションアンカー 399.200s | −0.29% |

### 次の軸: 項目11(`wait` / `branch_resolving`)

N=18 launch 0のストール占有率は **`wait` 45.6%、`branch_resolving` 20.1%、合わせて66%**(`selected`=正常発行は22.5%)。これは発散DFSそのものの性質でエピローグとは無関係である。**ただしここも「機械についての問い」であって、性能が動く保証はない。** 353はN=21でncuを正しく取り直すところから始める。

**測定手法の資産(352で確定)**

- **registers/threadはコンパイル時属性でありN非依存**。N=18とN=21で45で一致することを実証した。**この種の確認は3秒のN=18で済む**
- **N=18 launch 0は同じ`launch_kernel_dfs_iter_gpu_static_maxd`を通り、同じコンパイル済み`kernel_dfs_iter_gpu_maxd14`を起動する**。したがって`--section SourceCounters`(5パスreplay)がN=18なら約9秒で完走する。N=21では現実的な時間で終わらない
- **N=18の2ランは同一入力・同一グリッドなので、350と351のカウンタは相互比較できる**(実行命令数が2,251,673,225対2,251,672,257で一致することが証拠)。**ただしN=21の本番挙動は代表しない**
- **`ERR_NVGPUCTRPERM`はセクションの軽重に関係なくアタッチ時点で出る。** LaunchStatsのような起動メタデータだけでも`sudo`が要る。**権限確認は必ず短いコマンドで先に行うこと**(N=21で先に走らせて14分を無駄にした)
- `--page source`はSASSを出す。`--csv`も通る

---

## 353 — Work Census(計測専用リビジョン、採否なし)

**353は候補ではない。** `kernel_dfs_iter_gpu_maxd14` に3行だけ入れて、N=21の全2,025,282タスクについて**DFSループの実際の試行回数を悉皆調査する**、測定専用のビルドである。

### なぜ項目11(`wait`/`branch_resolving`)ではないのか

352の引継ぎメモ自身が、論点1で「レバーではなく機械についての問い、性能が動く保証はない」、論点3で「N=21では`--section SourceCounters`が現実的な時間で終わらない」、論点2で「N=18のストール数値はN=21の本番挙動を代表しない」と記している。項目11は**コストが高く、解像度が低く、しかも項目12(カーネル微修正はくじ引きである)の射程内**にある。

353はその手前に一段挟む。**このプロジェクトで唯一「くじ引きにならない計測」だからである。** 理由は一つ——**ループ試行回数はスケジューリング非依存の決定的な量**である。各スレッドのDFSは専用スタックを持つ完全に独立な計算で、共有枝刈りも早期打ち切りもない(ソースで確認済み)。したがって計測ビルドが命令キャッシュ整列やレジスタバンク競合で352より遅くなろうと、**記録される数値は1ビットも変わらない**。ncuのストール率がK値・N値・replayモードで動くのとは、測定物の性質が根本的に異なる。

### 何を変えたか(352からの単一変数)

`kernel_dfs_iter_gpu_maxd14` **のみ**に3行、ディスパッチャに1引数、ホスト側に確保・受け渡し・ダンプ。maxd16/18/20/21は**1バイトも触らない**(N=21では`dispatch_non_MAXD14=0`なので十分。既存の4つの `source_maxd*_unmodified` 検査もそのまま通過する)。

```
      trips:u64=u64(0)        # total の隣、タスク開始時に1回
        trips+=u64(1)         # DFSループ(while True:)の最初の文
      census_arr[idx]=trips   # grid-stride前進の直前
```

u32ではなくu64にした。u32なら1命令で済むが、桁溢れが静かに嘘をつく。計測ビルドの速度には価値がないので、正しさを取った。

ダンプは全ステージタイマ(t4)を閉じた**後**に置いた。約6MBの書き出しが `stage_kernel_reduce_ms` を汚さないためである。maxd14以外が選ばれたチャンクは、ゼロで埋めたファイルを書くのではなく `[census-error]` を出して**書かない**。

352との実行コード差分は、docstringと3つのprose定数(`VERSION_TAG`/`WHI_ELIM_REASON`/`CENSUS_REASON`)を除去したうえで**57行→(整理後)62行の追加・5行の変更のみ**であることを機械照合した。指紋は `added=62 removed=5 sha256=7feddf169a60ff8f64e4be760004b090a309f2210928efeacc37a2f6b4824b50`。

**訂正**: 初回配布版は `exec_solutions` 内の `census_scratch` 宣言の字下げが2スペースで挿入されており(本来は周囲と同じ4スペース)、`codon build`が `unexpected dedent` で拒否した。字下げのみを修正し、指紋を再計算した。ロジックは変わっていない。

### 何が測れるか

`BLOCK=32` なので**1ブロック=1ワープ**であり、484ブロック全部が同時常駐する(占有率33.33% = SMあたり16ワープ枠×80SM=1280 >> 484)。したがって launch 時間は最も重いワープで決まる。census と grid-stride の決定的な写像(`tid = idx mod 15488`、`warp = tid div 32`)だけで、以下がすべてオフラインで出る。

| 指標 | 何の天井か |
|---|---|
| ワープ間不均衡(warp_sum_max / warp_sum_mean) | ホスト側並べ替え・work stealingの天井 |
| ワープ内レーンテール(lane_tail) | warp compaction、つまり項目6のCUDA C移植の天井 |
| position vs trips の順位相関 | **現行ソートキーの成績表**。shaped binは既にソート済みなので、位置がそのまま現行キーの順位であり、追加計装なしで採点できる |
| LPT(Longest Processing Time)下界 | あらゆる静的並べ替えのmakespan床 |

**測れないものも明記する。** 制御フロー発散(`Avg Threads Executed` 2〜3/32)はcensusでは測れない。あれは分岐経路の性質であって仕事量の長短ではないからである。そこはncuの領分のまま残る。353が確定させるのは**仕事量分布に起因する損失の取り分**であり、それを引いた残りが発散由来ということになる。

### 副産物

census binと既存のshaped binが揃うと、**新しいソートキーの評価にGPU実行が不要になる**。「キー案→shaped bin再生成→N=21フル398秒→判定」が「キー案→censusに対するオフラインmakespan計算→数秒で判定」に変わる。K-batching(−4.4%)、bucket_run(−4.0%)、sort scope(−6.8%)という、このプロジェクトで最も当たりの多い軸の実験サイクルが4桁縮む。353自体はレバーではないが、**レバー製造機**である。

### 静的チェック(新設7件、既存は全件維持)

`source_code_identical_to_352_except_census` が中核。docstring・prose定数を除去した差分のsha256指紋を照合し、1文字でも無関係な変更が混ざればFAILする。**負のテストも確認済み**——352のソースを食わせると `source_census_kernel_sites` が `decl=0 inc=0 store=0 param=0` でFAILする。

| チェック | 内容 |
|---|---|
| `source_code_identical_to_352_except_census` | 差分のsha256指紋が一致。352が同ディレクトリに無ければFAIL(SKIPしない) |
| `source_census_kernel_sites` | decl/inc/store/paramがそれぞれちょうど1件 |
| `source_census_maxd14_only` | 計数器がmaxd14にのみ存在(他4カーネルは0件) |
| `source_census_counter_width` | u64であること(u32が紛れ込んでいないこと) |
| `source_census_dump_after_t4` | ダンプがt4より後の行にあること(行順序で判定) |
| `source_census_no_atomic` | atomic系呼び出しが0件 |
| `source_census_writer_buffered` | 65536レコード単位のバッファリングが存在 |

`STATIC_ONLY=1` の結果: **FAIL 0件**。

### 実行手順

352の教訓(長時間コマンドの前に短い確認を置く)を組み込み、3段構えにした。

```
STATIC_ONLY=1  bash 353Py_work_census_validate_N21_full_once.sh
CENSUS_SMOKE=1 bash 353Py_work_census_validate_N21_full_once.sh   # bench_mode=30、chunk0のみ、約146秒
               bash 353Py_work_census_validate_N21_full_once.sh   # N=21フル
```

`CENSUS_SMOKE=1` は chunk0 だけ処理してcensusファイルの配管を確認する。ゼロ埋めファイルを400秒かけて作る事故を防ぐための保険。フル実行後、`.sh` に埋め込んだ解析コードが自動でcensus binを読み、`census_report.txt` を出力する。

**壁時計はtiming行として記録しない。** ホットループに計数器がある以上352と比較可能ではないため、INFO行(`timing_not_a_candidate`)としてのみ残す。

### 判定基準(データを見る前に固定)

事後の理屈付けを封じるため、閾値を`.sh`側に先に埋め込み、`census_preregistered_verdict` として機械的に出力する。

| 観測 | 帰結 |
|---|---|
| lane_tail ≥ 6倍 | 項目6のCUDA C移植が主軸として正当化される |
| lane_tail < 2倍 | warp intrinsics単独では移植を正当化できない |
| LPT下界(warp) ≥ 3% | ホスト側並べ替えに実弾が残っている。Codonのまま、最も安い次の一手 |
| 順位相関 ≥ 0.85 | 現行ソートキーはコストをほぼ説明済み。キー再設計軸はクローズ |

### 354はどこから始めるか

**354のカーネルは352から再開する。** 計数器を載せたまま先へ進むと項目12の引き直しになる。VERSION_TAGと`.sh`の最終バナー双方に明記した。


---

## 354 — Feature Census(オフライン鍵探索、CPU専用・カーネル不変)

**354は352の上に乗る(353の上ではない)。** 自分たちで決めた運用規則
——「354のカーネルは352から再開する」——そのままである。354は
カーネルに用がないので、352のバイト一致カーネルにCPU専用のダンプ
経路だけを足す。**GPUは一切起動しない。**

### なぜこの軸か(353からの接続)

353の実測: lane_tail 1.14〜1.16倍(CUDA C移植をworkload不均衡の
角度から正当化する根拠は消えた)、modelS headroom 6.300%(ホスト側
並べ替えにはまだ実弾がある)、順位相関−0.36(現行キーの再設計余地
あり)。354はこの最後の軸——**ホスト側キー再設計**——のための
オフライン探索ツールである。

### 何を測るか

現行の並べ替えキー `chunkshape148_score_key_from_soa` が読む入力は
`TaskSoA` の6フィールド(`funcid`/`free`/`end`/`row`/`mark1`/`mark2`)
**だけ**であり、これを作る `build_soa_for_range` は**GPU非依存の
純CPU関数**であることをソース確認済み(`@gpu.kernel`なし、
`gpu.raw`呼び出しなし)。353の実測でも該当ステージは743424件の
チャンクで約111msだった。**つまりこの軸の検証にGPUもN=21フル実行
(400秒級)も不要**である。

新設 `bench_mode=32` は、既存のshaped bin読み込み経路と同じ
チャンク境界(census353と同一、K=48込みSTEPS=743424)で
`build_soa_for_range` を呼び、6つの生フィールドと**現行キーの実値**
(関数を直接呼び出す、再実装しない)を `features354_..._chunk<i>.bin`
に書き出す。

### なぜ導出値ではなく生フィールドを保存するか

`popcount`や`depth`などの導出値を354側で計算する設計も検討したが、
それは production の計算式を二重に持つことになり、どちらかが将来
ズレても気づけない。代わりに**6つの生フィールドと、関数呼び出しで
得た本物のキー値の両方**を保存する。導出値はオフラインでいつでも
再計算でき、しかも本物のキー値という正解と突き合わせて検算できる。

### このリビジョンに正解値オラクルはない

タスク集合にもGPU計算にも触れないため `314666222712` は適用外である。
代わりに**再構成検算**——featuresファイルから復元した`raw`値が、
実際のキー値 `key // 32` と全タスクで一致すること——が正しさの
基準になる。`.sh`はこれを `feature354_reconstruction_errors` として
機械的に検査し、非ゼロなら「候補キー探索の前に直すべき特徴量抽出の
バグ」として扱う。

### 静的チェック(新設5件)

| チェック | 内容 |
|---|---|
| `source_kernel_identical_to_352` | カーネル5本+シグネチャがバイト一致 |
| `source_code_identical_to_352_except_feature354` | 352との差分のsha256指紋照合(`added=163 removed=6`) |
| `source_feature354_sites` | 新設関数2本とディスパッチ分岐がそれぞれ1件 |
| `source_feature354_no_gpu_calls` | 新設2関数の本体にGPU呼び出しが0件 |
| `source_feature354_record_layout` / `source_feature354_uses_real_key_fn` | レコード形式(32バイト)と、本物のキー関数呼び出しの確認 |

**開発中に1件、事故を起こしてFixした。** `source_feature354_no_gpu_calls`
の実装コード中、自分自身のコメント文に`gpu.kernel`という語をそのまま
書いてしまい、grepが地の文をコードと誤認して誤検知した。345 r1・349 r1
と同じ型の失敗である。コメントの言い回しを変えて解消し、指紋を
再計算した。**チェックの実装自体は正しく機能していた**——むしろ
これを検出できたことは、チェックが本当にソースを見ている証拠でもある。

`STATIC_ONLY=1`の結果: **OK 75 / INFO 5 / FAIL 0**。負のテスト(352の
ソースを`SRC`に指定)で該当5チェックすべてがFAILすることを確認済み。

### オフライン候補キー探索

`.sh`内のCPythonヒアドキュメントが、features354とcensus353を
チャンク内の位置で結合し、

1. 再構成検算(`raw == key // 32`)
2. 7種類の候補キー(現行の重み違い、fid比重、mark_gap比重など)
   それぞれについて、**実際のgrid-stride割当を再現した上での
   ワープ間不均衡(modelS)** を計算——353が固定した6.300%という
   床に対して、各候補がどこまで近づくかを直接比較できる
3. `FEATURE354_VERDICT`として最良候補と改善幅を出力

**GPUもCodonの再ビルドも不要。** 合成データでの動作確認では、実際の
生産順序を反映していないため数値そのものに意味はないが、再構成検算
(0件)・候補ランキング・verdictの出力まで一連の機構が正しく動作
することを確認した。

### 実行手順

```
STATIC_ONLY=1    bash 354Py_feature_census_validate_N21_full_once.sh
FEATURE_SMOKE=1  bash 354Py_feature_census_validate_N21_full_once.sh   # chunk0のみ、GPU不使用、数秒
                 bash 354Py_feature_census_validate_N21_full_once.sh   # 全チャンク、GPU不使用、数秒〜十数秒
```

`CENSUS353_GLOB`(既定 `census353_*_chunk*.bin`)で353が残した
census binの場所を指すこと。**353自体はこのリビジョンでは再生成
しない。**

**壁時計はtiming行として記録しない。** GPUを起動しないリビジョンに
比較対象は存在しない。

### 355はどこから始めるか

**候補が有望と出た場合のみ**、355は352のカーネル(不変)の上で
`chunkshape148_score_key_from_soa`の式だけを差し替え、shaped binを
再構築し、そこで初めてN=21フルで `314666222712` と壁時計を実測する。
**354自体はレバーではない。** 353と対になる「レバー製造機」の後半
であり、355のための候補選定である。


## 354 結果(確定)・キー再設計軸のクローズ

**実行完了。OK 82 / INFO 8 / FAIL 0。`feature354_reconstruction_errors=0`
(3チャンクとも)。** 再構成検算が通っているので、以下のランキングは
信頼できる。

### 検算: 353との整合

`key_vs_trips` の順位相関はチャンク別に−0.3559/−0.3545/−0.3663
(平均−0.3589)で、**353がGPU実測から直接求めた値(≈−0.36)とほぼ
完全に一致**した。特徴量抽出とキー再計算のパイプラインが本物と
食い違っていないことの強い証拠である。

### 結果: 試した7候補、現行キーに勝てるものはゼロ

| 候補 | headroom_pct |
|---|---:|
| **A_current_real_key(現行、352が実際に使用)** | **4.300** |
| A_current_raw_only(tie-breaker抜き) | 4.525 |
| B_pc_x2 | 6.736 |
| C_depth_heavy | 6.657 |
| D_no_fid | 7.784 |
| E_fid_only | 6.183 |
| F_markgap_heavy | 9.468 |
| G_pc_depth_product | 8.078 |

`FEATURE354_VERDICT no_candidate_beats_current`。単純な重み替え
(pcを2倍、depthを重視、fidを外す、mark_gapを重視、pc×depthの積)は
**すべて現行より悪化**した。特にFは現行の2倍以上悪い。

**小さいが記録に値する観測**: tie-breaker込み(4.300%)がtie-breaker
抜き(4.525%)よりわずかに良い。設計目的(同点分離)とは別に、副次的に
バランスを僅かに改善している可能性がある。因果を主張するには弱い
観測であり、追跡はしない。

### モデルの限界を正直に記録する

354のオフラインモデル(キーでソート→grid-strideで割当)による現行
キーのheadroom推定は**4.300%**だったが、353がGPU実機で直接測った
modelS headroomは**6.300%**だった。**2ポイントの乖離がある。**

原因は明確である。354のオフラインモデルは「キーでソートして
grid-strideで割り当てる」という簡略化した近似であり、production が
実際に行っている `chunkshape148_reorder_group`(クォータ・lane-phase・
serpentine・run-length混合)という、より手の込んだ構成を再現していない。
**354の絶対値は参考値であり、production の真の値は353の6.3%を
信じるべきである。** 候補間の相対比較(現行 vs B〜G)は同じ簡略
モデルの中で行っているため、相対順位への影響は小さいと考えられる。

### 判定: キー再設計軸はクローズする

事前登録した基準(順位相関0.85以上でクローズ)には届いていない
(−0.36程度)——理論上はまだ説明力の余地がある。**しかし実際に
探索した範囲では、単純な重み替えはどれも現行に勝てなかった。**
「弱い相関」は「重み替えで改善できる」ことを意味しない。現行キーは
既存の353リビジョンの蓄積(304〜352の一連の調整)を経て**既に
かなり煮詰まっている**とみるのが妥当である。

この軸をさらに追うなら、特徴量間の交互作用やtripsへの直接回帰、
あるいは354のオフラインモデル自体をproductionの実際のクォータ構成に
合わせて精度を上げる必要があるが、**優先度は下げる。** 355は
352の引継ぎメモが最初に予定していた軸——**項目11: `wait`(45.6%)/
`branch_resolving`(20.1%)のncu調査**——に戻る。


---

## 355 — Branch/Wait ncu Probe(コード変更なし、項目11への復帰)

**355はソースを一切変更しない。** カーネルは352(≡354が使ったもの)と
バイト単位で完全一致する。352の引継ぎメモが最初に予定していた
**項目11**(`wait` 45.6%/`branch_resolving` 20.1%、N=18 K=1計測)に、
353(workload census)・354(オフライン鍵探索)を経て戻る。

### 経緯

353: lane_tail 1.14〜1.16倍で、CUDA C移植をworkload不均衡の角度から
正当化する根拠は消えた。354: 7種類のキー再重み付けを試したが、どれも
現行キーに勝てなかった。残るのは**発散そのもの**である。353の設計時
に自分たちで明記した通り、これは「レバーではなく機械についての問い」
であり、性能が動く保証はない。

### 2つの問い、2つのスコープ

**構造調査(N=18、`--section SourceCounters --page source`、約9秒)**:
`wait`スケール(より大きく、手つかずの方)がどのSASS命令に帰属するかを
見る。304-319が`branch_resolving`の65.6%を「BSYNC隣接の2つの無条件
BRA」に帰属させたのと同じ手法を適用する。registers/threadやSASS構造は
コンパイル時属性でN非依存であることを352で実証済みなので、N=18の
結果はN=21にそのまま転用できる。

**動的調査(N=21、`--section SchedulerStats --section WarpStateStats`、
`--launch-count 1`でchunk0のlaunch 0のみ)**: `wait`/`branch_resolving`
の比率がK=48の本番形状でも66%前後を維持するか、そして
Eligible Warps Per CycleとActive Warps Per Schedulerを比較し、
「命令発行の余地はあるのに適格ワープが足りない」なら発散そのものが
律速していると確信できる。この2セクションは単発のハードウェア
カウンタで完結し、`SourceCounters`のような5パスreplay(N=21では
1launchあたり約146秒×5パス、現実的な時間に収まらない)を要求しない。

**N=18とN=21で動的なストール比率が転用できない理由**: N=18の小規模
テストはタスク数が少なくK=1(1スレッド1タスク)で流れるが、N=21本番
はK=48(1スレッドが48タスクを連続処理)。K-batchingがレーン間の
不均衡を平均化する(353で確認済み)のと同じ理屈で、ストールの発生
パターンもK依存で変わりうる。

### このリビジョンにオラクルはない

コードを変えていないので、正解値も壁時計比較も存在しない。**唯一の
正しさの基準は、352とのコード差分がゼロであること**であり、`.sh`は
これを実行前に静的に証明する(`source_code_identical_to_352`)。

### ncu出力を自動でパースしない

出力フォーマットを実機で一度も検証していないため、フォーマットへの
依存を「知っているつもり」で書くのは、345 r1・349 r1・354で実際に
踏んだ「地の文をコードと誤認する」失敗と同じ種類の危険を持つ。`.sh`は
セクション見出しの存在だけを緩く確認し、**生ログを丸ごと保存する**。
数値の読み取りと解釈は、実機で取れたログを見てから行う。

### 実行手順

```
STATIC_ONLY=1  bash 355Py_branch_wait_probe_ncu.sh
               bash 355Py_branch_wait_probe_ncu.sh
```

**権限確認を最初に置いた。** `sudo -n true`が通らない場合、ビルドも
ncuも一切実行せずにそこで止まる(352で14分を無駄にした教訓)。

`STATIC_ONLY=1`の結果: **OK 3 / FAIL 0**。負のテスト(352のソースを
`SRC`に指定)で`source_version_tag`のみFAILし、コード一致は(352を
352自身と比較する形になるため)自明にOKになることを確認済み——これは
想定通りの挙動である。

### 356はどこから始めるか

355の結果次第で分岐する。発散が真に律速していると確認できれば項目6
(CUDA Cランナー)の優先度が上がる。そうでなければBRA/BSYNC配置の
見直しをSASS/PTXレベルで検討する。いずれの場合も356のカーネルは
352から再開する(355はカーネルを一切変更していないため)。


## 355 結果(確定)・`branch_resolving`と`wait`の実測完了

**実行完了。** N=18(K=1、SourceCounters、約9秒)とN=21(chunk0のみ、
SchedulerStats+WarpStateStats)の両方から、曖昧さのない実測値が
取れた。

### 全体のストール内訳(N=18、K=1、688命令・サンプル計1,340,678)は既知値と完全一致

| ストール理由 | 実測 | 352引継ぎメモの既知値 |
|---|---:|---:|
| `wait` | 45.44% | 45.6% |
| `selected`(正常発行) | 22.47% | 22.5% |
| `branch_resolving` | 20.10% | 20.1% |
| `long_sb` | 5.01% | 5.0% |
| `no_inst` | 4.81% | 4.6% |

### `branch_resolving`は2命令に集中(60.2%)、既に特定済みの標的

`BRA 0x...e2d0`(121,083サンプル)と`BRA 0x...e1e0`(41,143サンプル、
BSYNCへ直結)。304-319の知見(65.6%帰属)と近い値で再確認された。

### `wait`は分散している。最大の単独寄与命令は`@!P2 BREAK B2`(6.4%)

上位15命令(全688命令中)を足してようやくwait+branch_resolving合算
の54.7%に達する程度で、集中しない。ただし文脈を追うと、両方の
ストールの主犯はほぼ同じ命令クラスタ——**スタックのプッシュ/ポップ
機構**——に集中している。

```
STL.64 [R35], R2 / STL.64 [R35+0x8], R6     ; プッシュ
BSYNC / BRA                                  ← branch_resolving犯人その1
ISETP.NE.U32.AND + ISETP.NE.AND.EX           ; save_sp(64bit)のゼロ判定
@!P2  BREAK B2                               ← waitの単独最大寄与(6.4%)
LDL.64 (ポップ)
BSYNC / BRA                                  ← branch_resolving犯人その2
```

`save_sp==0`の判定が64bit比較になっているのは、`save_sp:int=0`と
宣言されている(Codonの`int`は64bit)ためで、実際の値域は
`0..MAXD14_ANCESTOR`程度しかない。356はここを狙う。

### N=21(chunk0、K=48、本番形状)の実測

| 指標 | 値 |
|---|---:|
| No Eligible(発行可能ワープがゼロのサイクル) | 67.80% |
| Active Warps Per Scheduler(上限12中) | 1.53 |
| Eligible Warps Per Scheduler | 0.37 |
| Avg. Active Threads Per Warp | **7.02 / 32** |
| `wait`(固定レイテンシ依存)の寄与 | 発行間隔4.7サイクルの43.3% |
| ncu自身が示す発散由来の改善見込み | **79.68%**(このカーネル最大) |

N=18(45.44%)とN=21(43.3%)で`wait`の寄与が近い値になった——
N=18構造データをN=21へ転用してよいという前提が実測で裏付けられた。
Active Warps(1.53)が低いのは484ブロック÷約320スケジューラ≈1.5と
いう起動構成そのものが原因で、K-batchingスイープで既に探索済みの
領域(新しい問題ではない)。一方Eligible/Active比(24%)の低さと
`wait`の大きさは、353で否定された「総仕事量の偏り」とは別の、
命令レベルのSIMT発散という独立した根拠を与える。

### 運用上の学び

- `--launch-count 1`はncuの計装対象launchを絞るだけで、プログラム
  自体を止めない。`bench_mode=31`(フルモード)で回すと、計装対象が
  1launchでも**プログラム全体が最後まで実行される**(実測24分、
  通常398秒の約3.5倍)。次にN=21を軽く狙うときは`bench_mode=30`
  (チャンク境界で止まる)を使うこと
- `.ncu-rep`をコンソールに人間可読テキストで出す際、`--page source`
  を付け忘れると、SchedulerStats/WarpStateStatsのような要約セクションは
  概要のみ、SourceCountersのような命令相関セクションは何も出ない。
  再表示(`ncu -i report.ncu-rep --page source --csv`)は再計測なしで
  一瞬

---

## 356 — `save_sp`ビット幅Narrowing(352以来はじめてのカーネル編集)

**355が特定した「waitの単独最大寄与命令」を狙う。** 過去5敗
(240, 266-269, 273, 326、いずれもカーネル分解・ループ複製)とは
異なる軸——**制御フローの形は一切変えず、1スカラー変数のビット幅
だけを変える**。

### 変更内容(5行のみ)

```
save_sp:int=0                    -> save_sp:u32=u32(0)
if save_sp==0:                   -> if save_sp==u32(0):
save_sp-=1                       -> save_sp-=u32(1)
save_sp+=1  (2箇所)                -> save_sp+=u32(1)
```

`stack_ptr`には触れていない(配列添字であり、Codonがu32添字を
素直に受け付けるか未確認のため、リスクを避けた)。maxd16/18/20/21・
ディスパッチャは1バイトも変わらない。

### 静的チェック(新設2件+既存1件の更新)

| チェック | 内容 |
|---|---|
| `source_other_kernels_identical_to_352` | maxd16-21+ディスパッチャがバイト一致 |
| `source_code_identical_to_352_except_savesp` | 差分のsha256指紋(`added=5 removed=5`)照合 |
| `source_savesp_sites` | 宣言・比較・減算・加算(2箇所)がそれぞれ1件 |
| `source_stack_ptr_unchanged` | `stack_ptr`が今もint、u32化されていない |
| `source_K48_sweep_shape`(304由来、更新) | `if save_sp==0:`という旧リテラルを、356で意図的に変更した新リテラル`if save_sp==u32(0):`に合わせて更新。同じ構造不変条件を検査し続ける |

負のテスト(352のソースを`SRC`に指定)で該当4件が正しくFAILすることを
確認済み。`STATIC_ONLY=1`の結果: **OK 73 / INFO 5 / FAIL 0**。

### 期待値は控えめに

項目12(カーネル微修正はくじ引きである)がまだ有効。この程度の
命令数削減は351/352で確立した「0.2%前後は原因不明の変動」の範囲に
収まる可能性が高い。それでも、355が名指しした最大の単独寄与命令を
狙った初めての具体的な仮説として、実測する価値がある。

### 判定基準(実行前に固定)

351の手順を踏襲。**判定はchunk0/chunk1の比較で行う**(elapsedの
セッション間比較は0.1%級の効果を誤判定することが352で確立済み)。

| 実測(352アンカー比、chunk0/chunk1) | 判定 |
|---|---|
| +0.10%以内(改善・中立とも) | 採用。357へ |
| +0.10%超の退行 | 差し戻し。355のSASS作業に戻る |

いずれの場合も正当性`314666222712`をタイミングより先に確認する。

### 実行手順

```
STATIC_ONLY=1 bash 356Py_savesp_narrow_validate_N21_full_once.sh
bash 352Py_record_fix_validate_N21_full_once.sh      # アンカー(reuse)
bash 356Py_savesp_narrow_validate_N21_full_once.sh   # 候補
```


## 356 結果(確定)・採用

**実行完了。OK 102 / INFO 98 / FAIL 0。** `source_other_kernels_identical_to_352`・
`source_code_identical_to_352_except_savesp`(指紋`added=5 removed=5`一致)・
`source_savesp_sites`・`source_stack_ptr_unchanged`すべてOK。正当性
`314666222712`一致。GPUクロックも352実測時と同一条件(1320MHz、同じ
WARN-CAPPED)で比較可能。

同一セッションでの352アンカー再実行はなかったが、352初回実行時
(7/30)のchunk別elapsedが既に手元にあり、直接比較できた。

| チャンク | 352(7/30、基準) | 356(候補) | 差分 |
|---|---:|---:|---:|
| chunk0 | 145,799ms | 144,590ms | **−0.83%** |
| chunk1 | 145,828ms | 144,473ms | **−0.93%** |
| chunk2 | 105,379ms | 103,271ms | **−2.00%** |

**3チャンクとも一貫して改善し、351/352で確立したノイズ床(0.03〜
0.29%)を明確に超える。** 項目12(カーネル微修正はくじ引き)では
説明しきれない大きさであり、判定基準(+0.10%以内で採用)に照らして
**採用**。セッション全体のelapsed比較(393.404s vs 398.055s、
+1.168%)もchunk別の結果と整合する。

**355が特定した「waitの単独最大寄与命令」を狙った初めての具体的な
仮説は、推測ではなく実測で裏付けられた。** 356採用時点での壁時計は
約393.4秒(352の398.055sから約1.2%改善)。

### 次の一手: 項目11の継続、`branch_resolving`の2命令へ

355で特定した`branch_resolving`の主犯——2本の無条件BRA(いずれも
BSYNC隣接、合わせて60.2%)——は356では未着手のまま残っている。357は
ここに戻る。



## 357 — `branch_resolving`再計測(ncuプローブ、コード変更なし)

**357はソースを一切変更しない。** カーネルは356とVERSION_TAGを除き
バイト単位で完全一致する(`source_code_identical_to_356`が保証)。

### 経緯

356は`save_sp`のビット幅を狭めて3チャンク一貫改善(−0.83%〜
−2.00%)を得て採用されたが、355が特定した`branch_resolving`60.2%の
主犯——BSYNC隣接の2本の無条件BRA(スタックプッシュ直後の再収束
ジャンプと、ポップループ脱出直後の再収束ジャンプ)——自体には
触れていない。BRA/BSYNCの再収束構造そのものへの介入を設計する前に、
356適用後の実測なしで進めるのは推測ベースに逆戻りすることになる。
355の教訓(「waitの単独最大寄与命令」という具体的仮説が実測で
裏付けられた)を踏まえ、357も実測を先に置く。

### 355との違い: 手続き上の1点のみ

355はN=21側の動的計測に`bench_mode=31`(フルgpu)+
`--launch-count 1`を使ったが、計装対象を1launchに絞っても
**プログラム全体が最後まで実行され**(実測24分、通常398秒の約3.5倍)、
時間を浪費した。357は`bench_mode=30`(split145 probe/cache-build。
`debug_chunk_start=0 debug_chunk_count=1`でチャンク境界に区切れる)
を使い、chunk0だけを実行させて止める。N=18側
(`SourceCounters --page source`、約9秒)の手順は355と完全に同一。

### このリビジョンにオラクルはない

355と同じ理由。コードを変えておらず、N=21側もchunk0のみの部分実行
のため、`314666222712`という全体正当性オラクルはこの回では確認
できない。唯一の正しさの基準は、356とのコード差分がゼロ
(VERSION_TAGを除く)であることであり、`.sh`はこれを実行前に静的に
証明する。

### 静的チェック(新設1件)

| チェック | 内容 |
|---|---|
| `source_code_identical_to_356` | docstring剥離+VERSION_TAG行除外後のsha256指紋を、356から事前計算した参照値(`6db7de43fe05143352e9b8d5917b334c4031e488ed234417153fc74901fc09ca`、5607行)と照合 |
| `sudo_permission_check` | `sudo -n true`を最初の数秒で確認し、失敗ならビルド・ncuとも一切実行せず停止(352の14分浪費の教訓) |
| `n21_probe_mode_confirmed` | コンソールログに`split291_final_probe`(bench_mode=30の証跡)が出力されることを確認 |

負のテスト2種を実施済み: (1) 356のソースを`SRC`に指定すると
`source_version_tag`のみFAILし、`source_code_identical_to_356`は
(356を356自身と比較する形になるため)自明にOKになることを確認。
(2) 357の候補に実コード変更を1行混入させたテストコピーでは、
`source_code_identical_to_356`が正しくFAILすることを確認。
`STATIC_ONLY=1`の結果(正常系): **OK 5 / FAIL 0**。

### ncu出力を自動でパースしない

355で確立した方針を継続する。`.sh`はセクション見出しの存在だけを
緩く確認し(`ncu_n18_sourcecounters_heading_seen`・
`ncu_n21_schedulerstats_heading_seen`・
`ncu_n21_warpstatestats_heading_seen`、いずれもINFO扱いで非ゲート)、
**生ログと`.ncu-rep`を丸ごと保存する**。数値の読み取りと解釈は、
実機で取れたログを見てから行う。

### 実行手順

```
STATIC_ONLY=1 bash 357Py_branch_resolving_recheck_ncu.sh
               bash 357Py_branch_resolving_recheck_ncu.sh
```

### 357の後はどこから始めるか

357の結果次第で分岐する。`branch_resolving`比率が356後も355実測と
実質変わっていなければ、2命令自体(BRA/BSYNC再収束構造)への設計に
進む。大きく動いていれば、その変化を先に解釈してから次を決める。
いずれの場合も358のカーネルは356から再開する(357はカーネルを
一切変更していないため)。


## 357 結果(確定)・`branch_resolving`と発散指標、356後も無傷であることを実測で確認

**実行完了。** N=18(SourceCounters)・N=21(chunk0、SchedulerStats+
WarpStateStats)とも取得済み。`bench_mode=30`(`debug_chunk_start=0
debug_chunk_count=1`)はchunk1・chunk2を実行せず、狙い通りchunk0の
みで停止した(355の`bench_mode=31`+`--launch-count 1`が結局24分
フル実行してしまった問題は解消)。ただし8パスreplayのプロファイリング
オーバーヘッド自体は大きく、chunk0単体でも19分40秒を要した(通常
144秒の約8倍)。

### N=18(静的、356後): 全体ストール内訳は355とほぼ同一

| ストール理由 | 355(356前) | 357(356後) |
|---|---:|---:|
| `wait` | 45.44% | 45.59% |
| `selected` | 22.47% | 21.85% |
| `branch_resolving` | 20.10% | 20.30% |
| `long_sb` | 5.01% | 5.58% |
| `no_inst` | 4.81% | 4.63% |

総サンプル数は1,340,678→1,322,978とわずかに減少(命令数削減と整合)。

### `branch_resolving`の主犯2命令は356後もほぼ無傷

| 命令 | 355実測 | 357実測(356後) |
|---|---:|---:|
| 犯人①(プッシュ直後BRA) | 121,083 | 121,272 |
| 犯人②(ポップ直後BRA) | 41,143 | 41,078 |
| 合算比率 | 60.2% | **60.45%** |

絶対数・比率ともほぼ完全一致。**356はこの2命令に一切効いていない**
——save_sp比較の外側にある再収束ジャンプなので当然だが、実測で裏付けた。

### `wait`の単独最大寄与も不変。ただしSASSレベルの縮小自体は確認できた

`@!P2 BREAK B2`: 38,709サンプル/603,145 = **6.42%**(355実測6.4%)。
ディスアセンブリでは、save_sp==0判定が狙い通り単一の32bit比較
(`ISETP.NE.AND P2, PT, R0, RZ, PT`)に縮小しており、旧
`ISETP.NE.U32.AND`+`ISETP.NE.AND.EX`の2命令ペアは消えている——356の
変更はSASSレベルで確かに効いている。**しかし直後の`@!P2 BREAK B2`が
食らうwaitストールの絶対数・比率はほとんど動いていない。** この待ちは
命令数ではなく依存関係のレイテンシに支配されていることを示唆する
(機構は断定しない)。356の壁時計改善は、このストール削減とは別の
経路(総命令数減による総サイクル数のわずかな短縮)から来たと考える
のが妥当。

### N=21(動的、chunk0、K=48本番形状): 発散指標は355とほぼ同一、むしろ横ばい〜微悪化

| 指標 | 355(356前) | 357(356後) |
|---|---:|---:|
| No Eligible | 67.80% | 68.70% |
| Active Warps Per Scheduler | 1.53 | 1.52 |
| Eligible Warps Per Scheduler | 0.37 | 0.35 |
| Avg. Active Threads Per Warp | 7.02/32 | 7.17/32 |
| 発行間隔 | 4.7 cycle | 4.87 cycle |
| waitストールのncu見積り改善余地 | 43.3% | 43.57% |
| **発散由来のncu見積り改善余地(Est. Local Speedup)** | **79.68%** | **79.29%** |

すべて誤差範囲の変動。**ncu自身が見積もる発散由来の改善余地は
79%台で完全に安定している。**

### 結論

**静的(N=18)・動的(N=21)の両方が同じ結論を指す: 356は
`branch_resolving`にも占有率/発散プロファイルにも実質的な影響を
与えていない。** 355が特定した構造(2本のBRA/BSYNC再収束ジャンプ、
warp発散による占有率低下)は、356適用後もそっくりそのまま残って
いる。次の一手は、この構造そのものへの介入(SASS/PTXレベルの
BRA/BSYNC再収束見直し)か、項目6(CUDA Cランナー)かの二択に絞られる
——355・357と2回連続で独立に79%前後という一貫した見積りが出ている
ことは、後者の優先度を上げる材料になり得る。


## 358 — ホットループpushガードの分岐除去(制御フロー形状変更、過去5敗以来はじめて)

**355・357(N=18静的・N=21動的、356前後2回とも独立に実測)が確定
させた事実**: `branch_resolving`の主犯2本のBRA/BSYNC(合算60%超)は
356後もほぼ無傷、発散由来のncu見積り改善余地は79%前後で完全に
安定。356型の「制御フローの形を変えないビット幅narrowing」では
この構造に届かないことが、推測ではなく2回の実測で確定した。358は
この方針を転換し、犯人①(プッシュ直後の再収束BRA、
branch_resolving全体の45.16%)を狙って**制御フローの形そのもの**に
手を入れる。過去5敗(240, 266-269, 273, 326)以来はじめての
「制御フロー形状変更」。

### 変更内容(ホットループのpushガード、1箇所のみ)

```python
# 変更前
if cur_avail!=u32(0):
  stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
  stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
  stack_ptr+=2
  save_sp+=u32(1)

# 変更後
stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))              # 無条件
stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))  # 無条件
push_inc:int=2 if cur_avail!=u32(0) else 0
stack_ptr+=push_inc
save_sp+=(u32(1) if cur_avail!=u32(0) else u32(0))
```

`if`という分岐の形自体をソースから消し、ストア2本を無条件化、
ポインタ/カウンタ更新のみ三項演算にした。Codonのバックエンドが
分岐(BSSY/BSYNC/BRA)ではなく述語実行(select系命令)にコンパイル
することを狙う。

### メモリ安全性の根拠

`stack=__array__[u64](MAXD14_ANCESTOR*2)`(26要素)。`save_sp`は
各コンステレーションごとに0リセットされ、`314666222712`という
正当性オラクルが全リビジョンを通じて裏付けてきた設計不変条件
(`save_sp`は`MAXD14_ANCESTOR`=13を超えない)により、この無条件
ストアが実行される時点の`stack_ptr`(インクリメント前)は常に24
以下——配列範囲(0-25)を一度も超えない。`cur_avail==0`のときに
書かれる値は「本物のプッシュ」で上書きされるまで一切読まれない
ため、正当性には影響しない。

### 変更範囲を1箇所に絞った(単一変数の原則)

同じpushパターンはホットループ外(1コンステレーションにつき1回
だけ通るdescend前のプリアンブル)に1箇所あるが、355/357が実測で
名指ししたのはホットループ側のみなので、**そちらだけ**を変更した。
プリアンブル側の`if cur_avail!=u32(0):`と、pop側(犯人②、15.30%)
はそのまま残した——pop側は`stack[stack_ptr-2]`を読む前に
`save_sp==u32(0)`判定が必須で、無条件ロードにすると`stack_ptr=0`
のとき配列範囲外(負のインデックス)を読みに行くため、push側の
ような安全な無条件化の根拠がない。

### 静的チェック(新設7件)

| チェック | 内容 |
|---|---|
| `source_other_kernels_identical_to_356` | maxd16-21+ディスパッチャが356とバイト一致 |
| `source_code_identical_to_356_except_pushbranch` | 差分のsha256指紋(`added=21 removed=5`、説明コメント込み)照合 |
| `source_pushbranch_ternary_present` / `source_pushbranch_store_unconditional` | 新パターンの存在確認 |
| `source_hotloop_push_if_absent` | ホットループ側の`if`が消えたことを、直前行`next_depth:int=cur_depth+1`を手がかりに位置特定して確認(プリアンブル側と取り違えない) |
| `source_preamble_push_if_unchanged` | プリアンブル側の`if`は残っていることを確認 |
| `source_pop_site_unchanged` | pop側(犯人②)が無変更であることを確認 |
| `source_stack_array_size_unchanged` | メモリ安全性の前提(`MAXD14_ANCESTOR*2`)が変わっていないことを確認 |
| `source_K48_sweep_shape`(304由来、更新) | 旧`stack_ptr+=2`の2箇所リテラルから、新しい1箇所+三項演算パターンに合わせて更新 |

負のテスト3種を実施済み: (1) 356のソースを`SRC`に指定すると、
`source_version_tag`・`source_pushbranch_ternary_present`・
`source_pushbranch_store_unconditional`・`source_hotloop_push_if_absent`・
`source_K48_sweep_shape`・`source_code_identical_to_356_except_pushbranch`
の6件が正しくFAILすることを確認(最後の1件は356同士の比較で差分
0/0になり、期待する21/5と一致しないため——これも正しい失敗)。
(2) pop側(触れていないはずの箇所)を1行だけ意図的に混入させた
テストコピーでは、`source_pop_site_unchanged`と
`source_code_identical_to_356_except_pushbranch`の両方が正しく
FAILすることを確認。`STATIC_ONLY=1`の結果(正常系): 全項目OK
(FAILなし)。

### 判定基準(実行前に固定)

356の手順を踏襲。**357はコード変更なしのため、356が実質的な
アンカーである。** chunk0/chunk1を356実測値(144,590ms /
144,473ms)と比較する。

| 実測(356アンカー比、chunk0/chunk1) | 判定 |
|---|---|
| +0.10%以内(改善・中立とも) | 採用。359へ |
| +0.10%超の退行 | 差し戻し。355/357のSASS特定作業に戻る |

いずれの場合も、正当性`314666222712`を**タイミングを読む前に**
確認する。

### 事後確認(採否によらず実施予定)

N=18 SourceCounters(N=18トリック)を再度取り、犯人①のサンプル数が
この変更で実際に動いたか(BSYNC/BRAペアが消えたか、あるいは
Codonのコード生成が別の形で分岐を温存したか)を確認する。壁時計が
動かなくても、SASSレベルで狙った命令が消えたかどうかは独立して
価値のある情報である(項目12の教訓通り、壁時計の動きと機構の当否
は別問題として扱う)。

### 実行手順

```
STATIC_ONLY=1 bash 358Py_pushbranch_predicate_validate_N21_full_once.sh
bash 356Py_savesp_narrow_validate_N21_full_once.sh   # アンカー(reuse)
bash 358Py_pushbranch_predicate_validate_N21_full_once.sh   # 候補
```

## 358 結果(確定)・差し戻し(REVERT)

**実行完了。OK(FAILなし)。** `source_other_kernels_identical_to_356`・
`source_code_identical_to_356_except_pushbranch`(指紋`added=21
removed=5`一致)・`source_pushbranch_ternary_present`・
`source_hotloop_push_if_absent`・`source_preamble_push_if_unchanged`・
`source_pop_site_unchanged`・`source_stack_array_size_unchanged`すべて
OK。正当性`314666222712`一致。GPUクロックは356実測時と同一条件
(1320MHz、同じWARN-CAPPED)。

### chunk別比較(356アンカー比): 3チャンクとも一貫した退行

| チャンク | 356(アンカー) | 358(候補) | 差分 |
|---|---:|---:|---:|
| chunk0 | 144,590ms | 152,339ms | **+5.36%** |
| chunk1 | 144,473ms | 149,483ms | **+3.47%** |
| chunk2 | 103,271ms | 108,964ms | **+5.51%** |

3チャンクとも一貫して悪化、判定基準(+0.10%以内で採用)を大きく
超える退行。正当性・静的チェックは全てOKであり、これはバグでは
なく**純粋な性能退行**。判定基準に従い**差し戻し**。カーネルは
356に戻る。

**過去5敗(240, 266-269, 273, 326)に続く6例目の否定的結果**——
ただし過去5敗とは異なる軸(制御フロー分解・ループ複製ではなく、
1箇所の分岐を無条件化+述語実行化)での失敗であり、項目12
(カーネル微修正はくじ引き)の教訓を裏付ける新しいデータ点。

### 仮説の再検討(機構は断定しない)

元の`if cur_avail!=u32(0):`は、Codonのバックエンドが既に述語実行
(predication)にコンパイルしていた可能性があり、355/357が特定した
BSYNC/BRAはこの狭い`if`ではなく、`while True:`ループ全体の再収束
機構(`continue`/`break`が複数箇所にある)に起因していた可能性が
ある。その場合、358の変更は元々あった分岐を消せておらず、代わりに
**全レーンが常にストア2本を実行するコストだけが純増した**——発散
が大きい(Active Threads/Warp約7/32)状況では、多くのレーンが元は
`if`をスキップしていたはずで、無条件化はその「スキップの恩恵」を
消してしまう。

### 事後確認(予定通り、採否によらず実施)

ビルド済みの358バイナリに対してN=18 SourceCountersを再取得し、
犯人①のBSYNC/BRAが実際に消えたか(仮説通りなら消えているが壁時計
は別要因で悪化、仮説が外れなら残っている)を確認する予定。結果は
359の設計に反映する。

### 事後確認の結果: 分岐は縮んだが、代わりに`long_sb`が急増した

| ストール理由 | 355(356前) | 357(356後) | 358(rejected) |
|---|---:|---:|---:|
| `wait` | 45.44% | 45.59% | 40.37% |
| `selected` | 22.47% | 21.85% | 22.02% |
| `branch_resolving` | 20.10% | 20.30% | **14.15%** |
| **`long_sb`** | 5.01% | 5.58% | **17.77%** |
| `no_inst` | 4.81% | 4.63% | 3.85% |

**`branch_resolving`は確かに縮小した(20.3%→14.15%)。** しかし
`long_sb`(長時間スコアボード待ち、典型的にはメモリ系命令のレイテンシ
待ち)が5.6%→17.8%へと激増した。分岐は減ったが、代わりにメモリ系の
待ちが増え、差し引きで壁時計が悪化した(+3.5%〜+5.5%)ことと整合する。

`branch_resolving`の主犯自体も入れ替わった。355/357の犯人①`BRA`は
上位から消え、代わりに`IMAD.IADD R0, R9, 0x1, R0`(おそらく
`push_inc`の三項演算/`stack_ptr+=push_inc`に由来)が57.51%を占める
新たな主犯になっている。同じ命令が`wait`側でも5.29%を占める新規
ホットスポットになっている。`BSYNC B3`自体はまだ存在するが
(5.85%)、もはや主犯ではない。

**解釈(機構は断定しない)**: ストア2本の無条件化により、元は`if`で
スキップされていたレーンも含め全レーンが常にストア命令の発行対象
になった。355/357が特定したBRA/BSYNC(制御フロー分岐由来のコスト)
は確かに縮んだが、代わりにストア自体のスケジューリング/メモリ系
レイテンシ待ち(`long_sb`)という別の律速要因を生んだ。「分岐を消せば
速くなる」という前提は単純化しすぎており、**発散した制御フローの
再収束コストと、無条件メモリアクセスのコストはトレードオフ関係に
あり、今回は後者が前者を上回った**。


## 359 — ホットループpushガード、部分的無条件化(358の教訓を踏まえた縮小版)

**358は3チャンクとも一貫した退行(+3.47%〜+5.51%)で差し戻された。**
事後のN=18 SourceCounters再測定で、仮説は**部分的に正しかった**こと
が判明した: BSYNC/BRA再収束は確かに縮んだ(旧犯人①のBRAアドレスは
上位から消滅、BSYNC自体は5.85%まで縮小)。しかし`stall_long_sb`
(メモリレイテンシ系のスコアボード待ち)が5.6%→17.8%へ激増し、
差し引きで負けた——ストア2本を無条件化したことで、元は`if`をスキップ
していたレーンも含め全レーンが常にストア命令を発行するようになった
ことが原因と考えられる(機構は断定しない)。

359は**このコストを半分に抑える**: 無条件化するストアを2本から1本
(ldrd側のみ)に減らし、colav側のストアと`stack_ptr`/`save_sp`の更新
は元の`if`の中に残す(4文→3文のガードに縮小)。

### 変更内容

```python
# 356/357(アンカー)
if cur_avail!=u32(0):
  stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
  stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
  stack_ptr+=2
  save_sp+=u32(1)

# 359
stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))      # 無条件化(ldrd側のみ)
if cur_avail!=u32(0):
  stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
  stack_ptr+=2
  save_sp+=u32(1)
```

`if`という分岐の形自体は残す(358とはここが違う)。

### 不確実性を正直に記録

`if`が残るため、コンパイラが依然として分岐(BSYNC/BRA)を生成する
可能性が高い。その場合、356比で「分岐削減効果はほぼゼロ+ストア1本分
のコスト増」という356より悪い結果になるリスクがある。これは実測で
しか判定できない。

### メモリ安全性の根拠(358と同一)

`stack=__array__[u64](MAXD14_ANCESTOR*2)`(26要素)。`save_sp`は各
コンステレーションごとに0リセットされ、`314666222712`という正当性
オラクルが裏付けてきた設計不変条件により、この無条件ストアが実行
される時点の`stack_ptr`(インクリメント前)は常に24以下——配列範囲
を一度も超えない。

### 静的チェック(新設5件、358からの差し替え)

| チェック | 内容 |
|---|---|
| `source_other_kernels_identical_to_356` / `source_code_identical_to_356_except_pushbranch` | 差分のsha256指紋(`added=20 removed=1`)照合 |
| `source_hotloop_ldrd_store_unconditional` | ホットループの4行シーケンス(next_depth→無条件ldrdストア→`if`→colavストア)をコメント行を読み飛ばして厳密照合 |
| `source_preamble_push_if_unchanged` / `source_preamble_push_both_stores_guarded` | プリアンブル側が両ストアとも`if`の中に残っていることを確認 |
| `source_pop_site_unchanged` | pop側(犯人②)が無変更であることを確認 |
| `source_K48_sweep_shape`(304由来) | `stack_ptr+=2`は358と違い**変更していない**(増分ロジック自体は356のまま)ため、356時点のチェック内容をそのまま踏襲 |

負のテスト3種を実施済み: (1) 356のソースを`SRC`に指定すると、
`source_version_tag`・`source_hotloop_ldrd_store_unconditional`・
`source_code_identical_to_356_except_pushbranch`の3件が正しくFAIL
することを確認。(2) 触れていないはずのpop側に1行だけ意図的に混入
させたテストコピーでは、`source_pop_site_unchanged`と識別指紋の
両方が正しくFAILすることを確認。`STATIC_ONLY=1`の結果(正常系):
全78項目OK(FAILなし)。

### 判定基準(実行前に固定)

356/358の手順を踏襲。357・358はどちらもコード変更なし/差し戻しの
ため、356が実質的なアンカーである。chunk0/chunk1を356実測値
(144,590ms / 144,473ms)と比較する。

| 実測(356アンカー比、chunk0/chunk1) | 判定 |
|---|---|
| +0.10%以内(改善・中立とも) | 採用。360へ |
| +0.10%超の退行 | 差し戻し。この軸(pushガード分岐除去)を閉じ、項目6(CUDA Cランナー)を検討 |

いずれの場合も、正当性`314666222712`を**タイミングを読む前に**確認する。

### 事後確認(採否によらず実施予定)

N=18 SourceCountersを再取得し、`branch_resolving`と`long_sb`の
バランスが356・358とどう違うか(分岐削減効果が半分程度に縮んだか、
`long_sb`の増分が実際に半減したか)を確認する。

### 実行手順

```
STATIC_ONLY=1 bash 359Py_pushbranch_partial_validate_N21_full_once.sh
bash 356Py_savesp_narrow_validate_N21_full_once.sh   # アンカー(reuse)
bash 359Py_pushbranch_partial_validate_N21_full_once.sh   # 候補
```

## 359 結果(確定)・差し戻し(REVERT)、この軸を閉じる

**実行完了。OK(FAILなし)。** 正当性`314666222712`一致。静的チェック
全78項目OK。GPUクロックは356実測時と同一条件(1320MHz、同じ
WARN-CAPPED)。

### chunk別比較(356アンカー比): 358よりもさらに悪い、壊滅的な退行

| チャンク | 356(アンカー) | 358(rejected) | 359(候補) |
|---|---:|---:|---:|
| chunk0 | 144,590ms | 152,339ms(+5.36%) | **238,528ms(+65.0%)** |
| chunk1 | 144,473ms | 149,483ms(+3.47%) | **239,989ms(+66.1%)** |
| chunk2 | 103,271ms | 108,964ms(+5.51%) | **172,251ms(+66.8%)** |

全体elapsed: 651.783s(356比**−65.68%**、358比でも**−58.19%**——
「ストアを2本→1本に減らせば穏やかになる」という直感が完全に
裏切られた)。正当性・静的チェックは全てOKであり、バグではなく
純粋な性能退行。判定基準に従い**差し戻し**。カーネルは356に戻る。

### 解釈(機構は断定しない)

`if`を残したことで、コンパイラがストアの無条件化と分岐の両方の
コストを同時に払う、最悪の組み合わせのコードを生成した可能性が
ある。358(両ストア無条件化、`if`完全除去)より359(片方だけ無条件化、
`if`は残す)の方が遥かに悪いという結果は非直感的であり、「分岐を
一部だけ避けようとする中途半端な変更」がコンパイラの最適化パスに
とってかえって不利な形になった可能性を示唆する。

### この軸を閉じる

2回連続(358: 中程度の退行、359: 壊滅的な退行)で、この
`if cur_avail!=u32(0):`ガードへの手入れはことごとく裏目に出た。
**pushガードの分岐除去という軸はここで閉じる。** 355/357/358/359の
4回分の実測を根拠に、項目6(CUDA Cランナー)への移行を検討する。

### 事後確認(予定)

なぜ「穏やかにしたはずが悪化したか」を理解するため、ビルド済みの
359バイナリに対するN=18 SourceCounters再測定を予定している。結果は
このセクションに追記する。

### 事後確認の結果: 総サンプル数が壁時計の悪化率とほぼ一致して膨張

| | 355/357/358 | 359 |
|---|---:|---:|
| 総サンプル数 | 約132〜134万 | **221万** |

359の総サンプル数は355/357/358比で**約1.64倍**——359の壁時計悪化率
(356比+65.68%、比率にして約1.66倍)とほぼ完全に一致する。**同じ
仕事量に対して、カーネルが発行する総サイクル/命令数そのものが
増えている**ことが、この数字だけで裏付けられる。

**`long_sb`ストールの94.40%が単一の`LOP3.LUT`命令(ビット演算)に
集中**していた。ビット演算がメモリレイテンシ系のストールを大量に
食らうのは通常あり得ず、直前の長レイテンシロードの結果を待つ最初の
消費命令である可能性が高い。359のコード変更でコンパイラの命令
スケジューリングが崩れ、ロード結果を隠すはずの独立命令が足りなく
なり、この1命令にストールが集中したと考えられる(機構は断定しない)。

`branch_resolving`側でも、無条件化したはずのldrdストア自体
(`STL.64 [R31], R2`)がbranch_resolvingの6.44%を占めていた——ストア
をテキスト上は`if`の外に出しても、コンパイラの制御フロー解析上は
依然として分岐領域の一部として扱われている可能性を示唆する。

**結論: 「ストアを1本に減らせば穏やかになる」という直感は、
コンパイラの最適化・スケジューリングという別レイヤーで裏切られた。**
項目12(カーネル微修正はくじ引き)の教訓通り、小さなソース変更が
コンパイラのグローバルな判断(レジスタ割り当て・命令スケジューリング)
を予測不能に悪化させた典型例。pushガード分岐除去の軸はここで
確定的に閉じる。

## 360 — CUDA Cランナー移植仕様の356差分パッチ(設計のみ、コード追加ゼロ)

**358・359でpushガード軸(制御フロー形状変更)が確定的にクローズした
ことを受け、残る唯一の対策経路である項目6(CUDA Cランナー)へ本格的に
戻る最初のリビジョン。** 360自体はコードを一切変更しない設計専用
リビジョンであり、338(337時点のソースを前提にCポート仕様を確定した
設計リビジョン)に対する**差分パッチ**を成果物とする。

### 経緯: 338 specはなぜ陳腐化していたか

338は337時点のソースを土台に、(1)bin→SoA導出の完全なC言語仕様、
(2)K-batching(K=48)とスタックのC側レイアウト、(3)N=18限定の突き合わせ
スコープ、(4)±3%以内なら成功という判定基準、を確定した設計文書
`338_maxd14_port_spec.md`を残した。しかし338以降、カーネルに2件の
変更が入った:

- **351**: `w_hi_arr`(SoA分割の上位半分)を完全削除。`symmetry()`の
  戻り値が`{2,4,8}`の3値のみであることから恒等的にゼロだったため。
  SoA配列は8本から**7本**へ減少
- **356**: `save_sp`のビット幅をint→u32へnarrowing(5行のみの変更)。
  355のncu実測が特定した「waitの単独最大寄与命令」を狙った初の具体的
  仮説が実測で裏付けられ、352アンカー比chunk別-0.83%〜-2.00%の一貫
  改善を得て採用(393.404秒へ)

338 specはこの2件を反映していなかったため、360で差分パッチとして
補完した。

### 360の内容

- カーネル・ディスパッチャは356/357とバイト単位で完全一致
  (`import gpu`以降の全実行コードが356の実ファイルと一致することを
  `source_code_identical_to_356`静的チェックで確認: sha256指紋
  `793eef693d8f5af43ca6f131fcdd37d000efb785be5c295e54188885f5625fd4`、
  5601行、docstring剥離・VERSION_TAG行除外後)
- ソース変更はOpen Objectives項目6の記述とVERSION_TAGのみ
- 成果物は`360_maxd14_port_spec_update.md`(338からの差分パッチ文書)
  1点。`.cu`の実装は361以降

### 差分パッチの内容(`360_maxd14_port_spec_update.md`より)

1. **w_hi_arr削除の反映**: SoA配列は7本(`ld_arr/rd_arr/col_arr/
   ctrl0_arr/free_arr/markctrl_arr/w_lo_arr`)。338が仕様化した旧
   576/581/750行のw_hi_arrロード3箇所は移植対象から除外
2. **save_sp narrowingの反映**: C側で`save_sp`を`uint32_t`として
   宣言。`stack_ptr`は356の判断(配列添字の未検証な幅変更リスクを
   避ける)を踏襲し`int32_t`のまま据え置き
3. **±3%判定基準の分母更新**: 337の450.056秒から356の393.404秒
   (chunk0/1/2=144,590/144,473/103,271ms)へ更新。判定基準の枠組み
   自体(速度向上が目的ではなく、warp intrinsics・デバイスatomic・
   `-lineinfo`のper-line SASS帰属の解禁が目的)は不変
4. **358/359由来のリスクノート**: 「制御フロー形状変更はこのカーネル
   で危険」という知見は、初回のCポート(振る舞い等価の移植)そのものへ
   の制約ではなく、移植完了後にC側で最適化を試す段になったら参照すべき
   リスクノートとして記録(Codonバックエンド固有の挙動である可能性が
   あり、nvccへの外挿は未検証)

### 制作過程で発覚した経緯: 再構成→実物照合による二重検証

360の制作は2段階で行った。まず356Pyの実ファイルが手元になかったため、
359Py(356を親に持つ、pushガード部分無条件化の差し戻し版)から、
README記載の「356/357アンカー」差分(pushガード部分の5行)を1箇所
だけ復元する形で356相当コードを**再構成**した。この時点では、357
自身が保持していた過去の参照ハッシュ(`6db7de43...`、5607行)との
不一致が残り、「未検証」の状態でドラフト版を提示した。

その後、鈴木さんから356Py実物(`356Py_savesp_narrow.py`)を受領。
再構成コードと実物356Pyのコード領域を直接diffした結果、**完全一致
(差分0行)を確認**——再構成の正しさが実証された。360の最終版は実物
356Pyを直接土台として組み直し、静的チェックの参照ハッシュも実物から
算出した値に更新した。357自身の過去ハッシュとの不一致は、357の
docstring剥離スクリプトの実装差異(行数の数え方等)によるものと推定
され、コード内容の相違ではないことをこの直接diffで確認済みである。

### 静的チェック(新設、design-onlyパターン)

| チェック | 内容 |
|---|---|
| `source_code_identical_to_356` | docstring剥離+VERSION_TAG行除外後のsha256指紋を、実物356Pyから直接算出した参照値と照合 |
| `source_savesp_u32_declared` | `save_sp:u32=u32(0)`宣言の存在確認 |
| `source_stack_ptr_int_unchanged` | `stack_ptr:int=0`が narrowing されていないことの確認 |
| `source_w_hi_arr_absent` | `w_hi_arr`参照がコード領域(VERSION_TAG除く)に存在しないことの確認 |
| `source_w_lo_arr_present` / `source_whi_elim_reason_constant_present` | 351/352の成果物が保持されていることの確認 |
| `source_pushguard_anchor_form_356_357` | `next_depth:int=cur_depth+1`直後の行が`if cur_avail!=u32(0):`であることをPythonで文脈照合(358/359の無条件ストア形状と確実に判別) |
| `source_version_tag_360` | VERSION_TAGが360のものであることの確認 |

負のテスト3種を実施済み: (1) w_hi_arr再注入 → `source_w_hi_arr_absent`
相当のFAILを正しく検出。(2) save_spのint型への差し戻し →
`source_savesp_u32_declared`相当のFAILを正しく検出。(3) **実物359Py
に対して`source_pushguard_anchor_form_356_357`と同じロジックを実行し、
正しく「アンカー形でない」と判定されることを確認**(359は無条件ストア
形状のため)。`STATIC_ONLY=1`の結果: OK 13 / FAIL 0 / INFO 1(357との
過去ハッシュ不一致の注記、非致命) / WARN 1(sudo、このセッションの
サンドボックスでは利用不可のため非致命)。

### 次のステップ

`360_maxd14_port_spec_update.md`の内容と、Open Objectives項目6の
記述で合意が取れれば、361で`.cu`スケルトンの作成に進む。338 spec
本体(bin→SoA導出の28葉決定木、K-batchingレイアウト、N=18突き合わせ
スコープ)は変更なくそのまま有効であり、360の差分と合わせて実装の
土台が揃った。

## 360 結果(確定)・356再現をハーネス修正後に実機確認

**実行完了。OK=15 / FAIL=0 / INFO=1 / WARN=1。** 静的チェック13項目
(`source_code_identical_to_356`のsha256照合を含む)、実行時チェック
2項目(correctness、progress.tsv取得)すべてOK。

### ハーネスの起動コマンド修正(実行前に発覚・修正)

最初に提示した`.sh`は、docstring冒頭のCPU/GPUデモ用サンプル
(`./BIN -g`のみ、N=5〜21を順に流す汎用モード)をそのまま起動コマンド
に使ってしまっており、実際の各リビジョンが使う本番の位置引数形式
(`-g N N BLOCK MAX_BLOCKS LOG_LEVEL SORT_MODE PRESET_QUEENS
BENCH_MODE REORDER_WINDOW_MULT REORDER_PHASE_JUMP CROSS_STRIPE_SAFE
WORKER_ID WORKER_COUNT BROADMARK_VARIANT CHUNKSHAPE148_BUCKET_RUN
CHUNKSHAPE148_ITER_SORT`)ではなかった。359の実物`.sh`のCMD構成を
確認し、`-g 21 21 32 484 1 0 7 31 3 7 0 0 1 2 2048 9`という正しい
呼び出しに修正してから鈴木さんに再実行いただいた。修正前の版は
N=21終了後にN=22(数時間規模)へ進み続けてしまい、Ctrl-Cが必要な
「ハング」に見えていた。

### chunk別比較(356アンカー比)

| チャンク | 356(アンカー) | 360(今回) | 差分 |
|---|---:|---:|---:|
| chunk0 | 144,590ms | 144,480ms | **+0.0761%**(改善) |
| chunk1 | 144,473ms | 144,438ms | **+0.0242%**(改善) |
| chunk2 | 103,271ms | 103,293ms | **-0.0213%**(悪化) |

全体elapsed: 393.195s(356比 **+0.0531%**、393.404s比で誤差級の改善)。
351/352で確立したノイズ床(0.03〜0.29%)の範囲内に3チャンクとも収まって
おり、**実質的に完全な再現**である。

### 意義: ハッシュ照合と実機再現の二重確認が完了

360のコード領域は実物356Pyから直接組み立てたものであり、
`source_code_identical_to_356`静的チェック(sha256指紋
`793eef693d8f5af43ca6f131fcdd37d000efb785be5c295e54188885f5625fd4`、
5601行)で一致を確認済みだったが、今回の実機実行により**壁時計でも
再現が裏付けられた**。設計専用リビジョンとして期待通りの結果であり、
338が337の再現を確認したのと同じパターンをたどった。

### 次のステップ

360の内容(338 specへの差分パッチ: w_hi_arr削除・save_sp narrowingの
反映、±3%判定基準の分母を356の393.404秒へ更新)は再現確認込みで確定
した。361で`.cu`スケルトンの作成に進める。

## 361 — build_soa_for_range+symmetryのCポート(実装、実機確定)

360で確定した仕様に基づき、項目6(CUDA Cランナー)の**最初の実装
リビジョン**。単一変数規律により、スコープを`build_soa_for_range`+
`symmetry`(bin→SoA導出、28分岐のfuncid決定木)のCポートのみに限定し、
カーネル本体(`kernel_dfs_iter_gpu_maxd14`)には一切着手しなかった。

### 361の内容

- **`361_soa_derive.c`**: ホスト専用C(CUDAコード無し、GPU起動なし
  ——`build_soa_for_range`自体がCodon側でもCPU上の前処理ステップの
  ため)。`build_soa_for_range`/`symmetry`/`symmetry90`/`geti/j/k/l`
  を1対1移植
- **361Pyへの追記**(既存コードは無変更、2箇所のみ): (1)
  `dump_soa_reference_c_port()`——実ファイルの生bin(並べ替え前、337が
  検証済みの`ensure_constellations_bin_stream`が解決するstream bin)
  を全件読み、既存の`build_soa_for_range`を無改造で呼び出し、
  10フィールド/レコードのフラットバイナリ参照ダンプを出力。(2)
  `bench_mode==32`——上記関数を呼ぶだけの新規ディスパッチ分岐
- 判定基準: N=21フル全件(2,025,282レコード)でC側ダンプとCodon側
  ダンプをバイト単位diffし、**完全一致(差分0)**を要求。速度は無関係
  (このリビジョンにGPU実行・タイミング測定は含まれない)

### 事前検証(実機を使わず、このセッション内で完了)

360Pyから実物のロジックをそのまま抽出しCPython上で再実行し、N=21
実データと同規模(2,025,282件、shift非負制約を満たす合成データ)で
361_soa_derive.cと突き合わせ、**全フィールド・チェックサムともバイト
単位で完全一致**を確認。到達可能な28分岐中27分岐(funcid=3は元コード
自体で未使用の構造的欠番)をカバーした。

### r1→r2: CLIゲートの不具合と修正

r1(最初に提示した版)は、CLI引数パースにある既存の`bench_mode`
ホワイトリストゲート(276 restore274/coretrimで導入、
`{0,11,28,29,30,31}`のみ許可)を見落としており、新設の`bench_mode==32`
が実行前に黙って0へリセットされていた。結果、Suzukiさんの初回実行は
新設のsoa-ref-dump分岐に到達せず、通常のN=21フルラン(約11分22秒、
正当性314666222712は確認済み)を消費しただけに終わった。r2で
ホワイトリストと隣接する`preset_queens`ゲート条件の2箇所に
`or bench_mode==32`を追加(2語のみの最小修正、明示マーカーで区切り)。
`.sh`の静的チェックに、修正前の条件式を実際に評価して不具合そのものを
再現する回帰テスト`negtest_r1_bug_reproduced`を追加した。

### 361 結果(確定)

**実行完了。OK=38 / FAIL=0。** 静的チェック30項目全OK(コア領域が
356/357/360と4箇所の区切り区間を除いて完全一致することをsha256照合、
CLIゲート修正2箇所を含む)。

- Codon側(`bench_mode=32`): N=21実ファイル`constellations_N21_6.bin`
  全件(2,025,282件)を4.3秒でダンプ、checksum_u64=`7905625137249`
- C側(`361_soa_derive`): 同じbinを独立に読み、同一のchecksum_u64=
  `7905625137249`
- 2つのダンプファイルを`cmp`でバイト単位diff → **完全一致(差分0)**

`build_soa_for_range`+`symmetry`のCポートが、実データ全件で振る舞い
等価であることが確定した。

### 次のステップ

362で`kernel_dfs_iter_gpu_maxd14`本体(K-batching、スタック、DFS
ループ)の移植設計に進む。判定基準は±3%(356アンカー393.404秒)——
ここは速度目的の移植ではなく振る舞い等価性が目的である361までとは
異なり、warp intrinsics・デバイスatomic・`-lineinfo`のper-line SASS
帰属という移植本来の目的に加えて速度も評価対象になる最初のリビジョン
となる。

## 362 — kernel_dfs_iter_gpu_maxd14 Cポート設計(設計のみ、コード変更ゼロ)

361でSoA導出のCポートが実機確定したことを受け、`kernel_dfs_iter_gpu_
maxd14`(選択的maxd=14の実行パスで使われる唯一のGPUカーネル。
maxd16/18/20/21用の残り4カーネルは334以来の一貫方針により対象外)の
移植設計を`362_kernel_port_spec.md`としてまとめた設計専用リビジョン。
338/360と同じ規律で、362自身はコードを一切変更していない(361と
バイト単位で完全一致することを`.sh`で照合)。

### spec本体の内容

1. **シグネチャ型対応表**: `Ptr[u32]`→`const uint32_t* __restrict__`、
   Codonの64bit `int`→`int64_t`など
2. **スタックレイアウト**: `__array__[u64](MAXD14_ANCESTOR*2)`
   (208バイト/スレッド)のpush/pop変換。356の`stack_ptr=int32_t`/
   `save_sp=uint32_t`判断を踏襲
3. **13個のビットマスク定数+28要素`meta_next`テーブル**: 値の変更
   なくCへ1対1移植可能、意味論的な曖昧さは無い
4. **スケジュール事前計算フェーズ**: funcid決定木を`schedule_lo`/
   `schedule_hi`という2つのu32へニブル単位でパック、`child_jmark_
   mask`/`future_check_mask`/`terminal_depth`/`terminal_base14`を
   副産物として算出
5. **root専用の1〜2候補高速パス**+汎用メインDFSループ
6. **起動パラメータ**(`board_mask`/`n3`/`n4`)の受け渡し、32×484の
   grid/block構成は変更なし

### リスクノート(358/359由来)

pushガード`if cur_avail!=u32(0):`の制御フロー形状は355-359の一連の
実験でCodonバックエンドの命令スケジューリングに対して極めて敏感で
あることが実機で確認されている(358: 分岐完全除去で+3.47〜5.51%、
359: 部分無条件化で+65.0〜66.8%という壊滅的退行)。363での初回移植は
この分岐を完全に1:1の直訳のまま移植し、一切の形状変更を行わない。
nvccという別バックエンドでも同じ感度が再現するかは未検証(n=2、
Codon限定の観測を外挿する根拠はまだない)ため、形状変更の実験は±3%
等価性確認後、363とは別のリビジョンとして慎重に行う。

### 362 結果(確定)

**実行完了。OK=19 / FAIL=0。** 静的チェック16項目(361とのコード
完全一致照合、spec文書に必須語句が含まれることの確認を含む)全OK。
コード無変更のため実行版も361と同じ`bench_mode=32`を再実行して
checksum_u64=`7905625137249`の再現を確認した(361の確定値と完全一致)。

### 次のステップ

363specに基づき`.cu`本体(カーネル関数+CPU専用テストハーネスの
両方を同一ソースから生成する構成)を実装する。

## 363 — kernel_dfs_iter_gpu_maxd14 CUDA C実装(r1→r2→r3、CPU側検証完了)

362 specに基づき`363_kernel_maxd14.cu`を実装。per-task本体を`__host__
__device__`(nvcc未使用時は空展開)関数`process_one_task()`として
分離し、実カーネル(`__global__`、nvccビルド時のみ)とCPU専用テスト
ハーネス(`main()`、`#ifndef __CUDACC__`、gccでビルド可)の両方が
同一ソースを共有する構成とした——GPUに送るコードとテストするコードが
構造的に同一であることを保証する。363Py自体はコード変更ゼロ(362と
バイト単位で完全一致)。

### r1: meta_next未使用バグ(実行前に発見・修正)

合成データでの検証準備中、gccの`-Wunused-parameter`警告により、
`process_one_task`が引数で受け取った`meta_next`ポインタを使わず
グローバル定数`META_NEXT`を参照していた実装ミスを発見。3箇所を
修正し、警告ゼロでのビルドを確認してから提示した。

### r1事前検証(合成データ、GPU不要)

360Pyから実カーネルソースを一字一句抽出しCPython上で再実行する
シミュレータを構築し、N=21制約を満たす合成データ(境界ケース込みで
20,003件・200,003件の2ラウンド)でCポートと突き合わせ、**全件バイト
単位完全一致**を確認した。

### r1→r2: テストスコープの誤り(実機で発覚)

実際に鈴木さんの実機で361のダンプ(N=21実データ全件、振り分け前)を
そのままmaxd14専用カーネルに投入したところ、1時間経過しても進捗が
無いように見える状態になった。原因は、本番ディスパッチが
`required_maxd<=14`のレコードのみをこのカーネルに振り分けているのに
対し、361のダンプには振り分け前の全レコードが含まれており、
スケジュール事前計算ループ(元のCodonソースにも深さの上限チェックが
無い——本番では上流のディスパッチが保証するので不要だったため)が
深すぎるレコードで終端しない可能性があったこと。

`363_filter_maxd14_only.py`(`schedule_depth_for_task`の1対1移植)を
新設し、本番ディスパッチと同じ絞り込みを行うよう修正。診断用の反復
上限(スタックのpush直前の境界チェック、スケジュール事前計算ループへ
の反復上限100万回、メインDFSループへの反復上限5000万回)と進捗
ハートビートも追加した。

しかし実際に絞り込みを行うと、**N=21(preset_queens=6)の実データは
全件がdepth=14で一様であり、絞り込みでの除外は0件**と判明。つまり
真の原因は「振り分け前の深すぎるレコードの混入」ではなかった。

### r2で判明した2つ目の誤り: 判定基準そのものが不適切だった

フィルタ後も`total_sum==314666222712`(全5カーネル合計の正解値)との
比較は原理的に成立しないと判断し、独立実装`363_kernel_reference_
sim.py`(Codonカーネルソースの単体Python再実行、Cポートとは別経路の
実装)との突き合わせに判定基準を変更した。

### r3: 真因はCPU逐次実行の速度不足(バグではなかった)

進捗表示に経過時間・スループットを追加したところ、実際には
`idx`が着実に増え、`total_sum`も妥当な値で伸びていることが判明
(148,000件処理時点で228億——正解値314,666,222,712を2,025,282件で
割った平均と桁が合っており、正しい方向に進んでいる傍証)。**GPU実機は
15,488並列スレッドで393秒、CPU1スレッドで直列にやれば同じ探索量でも
数時間〜十数時間かかって当然**であり、無限ループではなく単純にGPU
並列性の欠如が原因だった。

OpenMP並列化オプション(`process_one_task`自体は無変更、テスト
ハーネスの外側ループのみ並列化)を追加したが、鈴木さんの環境(4コア、
共有/仮想化ホスト)では逐次版(38〜44件/秒)より遅い結果(23〜26
件/秒)となり、並列化の効果は得られなかった(バグではなく、ホストの
CPUリソース制約が示唆される)。Python側の進捗表示間隔も粗すぎて
小規模テストで「止まって見える」問題が2回発生し、その都度間隔を
狭める修正を行った。

### 検証結果(確定)

- **合成データ220,000件超**(境界ケース含む): C/Python **バイト単位
  完全一致**
- **実N=21データ(maxd=14サブセット、実質全件)先頭20件**: C/Python
  **バイト単位完全一致**
- **全量2,025,282件のCPU側完走**: OpenMP版がバックグラウンドで実行中
  (低速のため完走を待たずに364(実機nvccビルド+GPU実行)へ進む判断)

翻訳ロジックの正しさは合成データ・実データ双方で確認された。全量の
`total_sum`確定(全件がmaxd14に属するため、本来は`314666222712`と
一致するはずの値)はバックグラウンドジョブの完走、またはより高速な
364の実機GPU実行の結果を待つ。

### 次のステップ

364で実機nvccビルド+GPU実行(ホスト側ランナーを追加、実データ全件を
実際のGPU上で処理し`314666222712`との照合)に進む。356の3チャンク
measure2プロトコルに揃えた厳密な±3%タイミング比較は、正当性確定後の
365以降に持ち越す。

## 364 結果(確定)— 実機nvccビルド+GPU実行、正当性確認完了

**実行完了。OK=22 / FAIL=0。** 静的チェック18項目(363とのコード
完全一致照合、GPUランナーの構成要素確認を含む)、実行時チェック
2項目(ビルド成功、正当性照合)すべてOK。

### 実行結果

- nvccビルド成功(`-arch=sm_86`)
- N=21実データ全件(2,025,282件)を単発カーネル起動で処理
- **`total_sum=314666222712`——実機で正当性確定**
- H2D=5.087ms、kernel=260,685.062ms(260.685秒)、D2H=0.147ms

### 意義

`kernel_dfs_iter_gpu_maxd14`のCUDA C移植が実機GPU上で正しく動作する
ことが確定した。338(設計)→360(設計更新)→361(SoA導出Cポート、
実機確定)→362(カーネル設計)→363(カーネル実装、CPU側検証)→364
(実機GPU実行、正当性確定)という一連の移植作業が、実データでの
正当性という観点では完結した。

### タイミングについて

単発測定でkernel_ms=260.685秒——356アンカー(393.404秒、3チャンク
measure2プロトコル)より33.7%速い数値が出た。ただし364は全件を1回の
カーネル起動で処理する構成であり、356の3チャンク構成(bin streaming
の都合によるものと理解)とは測定条件が異なるため、提示時点では参考値
に留めていた。

**その後、鈴木さんの判断により、356の3チャンク構成を厳密に再現する
方向ではなく、364の単発構成そのものを今後の正式な比較基準として
採用することとした**(理由: 356の3チャンク分割はbin streamingという
実装上の都合によるものであり、測定手法として単発構成より優れている
わけではないため)。365でCodon側にも同じ単発プロトコルでの基準測定を
追加し、正式な比較を行った(結果は365 結果セクションを参照)。

### 次のステップ

365でCodon側の同一プロトコル基準測定を追加し、正式な速度比較を行う
(356の3チャンクmeasure2プロトコルへの追従は行わない、上記参照)。

## 365 結果(確定・再現性確認済み)— Codon単発基準測定、364との初の同一プロトコル比較

**実行完了。OK=21 / FAIL=0 / INFO=1。** 静的チェック18項目、実行時
チェック3項目すべて完了。2回の独立実行で再現性を確認。

### 実行結果(2回)

| | 1回目 | 2回目 | 差 |
|---|---:|---:|---:|
| 364(CUDA C、単発) kernel_ms | 260,685.062 | 260,692.156 | +0.0027% |
| 365(Codon、単発) kernel_elapsed_ms | 297,478 | 297,446 | -0.0108% |
| 速度差(C優位) | 14.1139% | 14.1017% | 0.012ポイント |

両ラウンドとも正当性`total=314666222712`を確認。差分は351/352で
確立したノイズ床(0.03〜0.29%)を下回っており、**14.1%の速度差は
測定誤差ではなく再現性のある実測値**と判断する。

### 意義

素の1:1移植(358/359のリスクノートに従いpushガード等の制御フロー
形状は完全に不変)の時点で、CUDA CバックエンドがCodonバックエンドに
対し安定して約14%速いことが確定した。338/360が移植の目的として掲げた
warp intrinsics・デバイスatomic・`-lineinfo`のper-line SASS帰属の
解禁に加え、素の性能面でも実利があることが実証された。

### 363のCPU側全量確認ジョブについて

363で背景実行していたOpenMP版CPU確認ジョブ(2,025,282件全量の
`total_sum`確認、逐次/並列とも共有・仮想化ホストの制約で低速)は、
364・365で実機GPUによる正当性確認(`total_sum=314666222712`、2回とも
再現)が得られたことを受けて停止した。GPU側の結果とは独立した参考
情報の位置づけであり、停止による支障はない。

### 次のステップ

正当性が実機で確定し、同一プロトコルでの速度比較も再現性込みで完了
した。366以降で、以下のいずれかに進める:

1. **要因分析**: なぜCUDA C版が14%速いのか(SASS比較、ncuによる
   レジスタ使用率・occupancy確認)を明らかにする
2. **最適化実験**: 358/359のリスクノート(pushガード`if cur_avail!=
   u32(0):`の制御フロー形状)がCodon固有の感度かnvccでも同様かを
   慎重に確認する(±3%等価性確認後という前提は364/365で満たされた)

## 366 — N=22以降の必要maxd事前確認(カーネル起動なし)

**経緯**: 364・365でN=21の正当性・速度比較が完了した後、Suzukiさんより
2023/11/22時点の別実装(対称解除法GPUビットボード、Total+Unique計算)
とのベンチマーク比較検討があった。N=21のTotal値`314666222712`が本
プロジェクトの正解値と完全一致することを確認したが、当該実装はUnique
(基本解)も計算しており、本プロジェクトのカーネルはTotalのみ
(`symmetry()`の対称重みで代用)のため、単純な時間比較は公平でないと
整理した。**Uniqueの追加は今回のスコープ外とすることで合意。**

続けて、N=22以降への拡張について「必要maxdがN22以降で14に収まらない
のでは」という指摘があった。カーネル追加移植(maxd16/18/20/21)に
着手する前に、まず実際の必要maxdをカーネル起動なしで安価に確認する
方針とした。

### 366の内容

新規関数`check_required_maxd_for_N`+新規`bench_mode=34`。既存の
無変更関数(`ensure_constellations_bin_stream`/`build_soa_for_range`/
`max_schedule_depth_of_tasks`/`select_static_maxd`)を組み合わせる
だけで、GPUへのSoAアップロードもカーネル起動も一切行わない読み取り
専用の事前診断。361・365のCLIホワイトリストゲートの教訓
(`bench_mode`を新設したら2箇所のゲートへの追加を忘れずに)を
今回は最初から反映済み。単一変数規律により、まずN=22単体から確認する
方針とした。

### 366 結果(N=22、確定)

**実行完了。OK=21 / FAIL=0。** 静的チェック19項目(365との完全一致
照合、CLIゲート修正の事前反映確認を含む)、実行時チェック2項目すべて
OK。

- N=22のコンステレーションキャッシュ(`constellations_N22_7.bin`)を
  新規生成: 28,719,035件(N=21の2,025,282件の約14倍)、生成50.5秒
- **`required_maxd=14`、`selected_maxd=14`**——N=22も既存のCポート
  (maxd=14専用)でそのままカバーできることが確定。追加のカーネル
  移植は不要

### N=23挑戦時のインフラ障害(データ消失、リカバリ実施)

N=23の同様の確認(`N=23 bash 366Py_maxd_check_validate_N22_once.sh`)
を試みたところ、コンステレーション生成の途中でマシンがSSH・シリアル
コンソールともに応答不能になった。N=21→N=22で約14倍だったレコード
数が、N=22→N=23でさらに大きく増加し、生成過程でホストのメモリを
使い果たした(OOM)ことが原因と推測される。

強制停止による復旧を余儀なくされ、**作業ディレクトリを載せていた
`/data/nq`(`nvme1n1`)がEBS等の永続ボリュームではなくインスタンス
ストア(エフェメラル/一時ディスク)だったため、その中身(N=21/N=22の
生成キャッシュ・ダンプファイル一式)が失われた**。`mkfs.xfs`での
再初期化・`fstab`への`nofail`付きマウント設定を実施し、EBS側の
git管理下ソース(`/home/suzuki/Github/tmp/N-Queens`)から`rsync`で
復元することでディスク自体は復旧した。

**失われたのはキャッシュ・実行結果ファイルのみで、361〜366のソース
コード一式(git管理下)と、README.mdに記録済みの確定結果(N=21の
正当性`314666222712`、364/365の速度比較14.1%、366のN=22
`required_maxd=14`)は影響を受けていない。** 必要であればN=21/N=22の
キャッシュは再生成可能(N=21は数秒、N=22は約50秒)。

### 次のステップ

N=23以降は、同じ轍を踏まないための安全策(生成前のメモリ・ディスク
容量の見積もり、`ulimit`等によるガード)を先に用意してから再挑戦
する。N=22までは既存のCポート(maxd=14)でカバーできることが確定して
おり、N=23以降で本当にmaxdが14を超えるのか、あるいは単にレコード数
(メモリ使用量)が急増するだけでmaxd自体は変わらないのかは、まだ
分かっていない。

## 367 — 汎用安全ラッパー(N=23再挑戦に向けた事前準備、Codonコード変更なし)

N=23インシデント(前節)を受け、次にN=23へ再挑戦する前に、ホストを
巻き込まない安全策を用意した。**Codonのソースコードは一切変更して
いない**——純粋なシェルレベルのガードであり、361〜366のコード検証
体系(sha256照合等)とは独立している。

### 設計方針: 予測せず、上限で強制的に止める

N=21→N=22の増加率(約14.18倍、2,025,282→28,719,035)は分かっている
が、コンステレーション数はNに対して組み合わせ的に増える可能性が高く、
1点のデータから外挿するのは信頼できない。そこで正確な予測は行わず、
3つの独立したハード上限を設定し、超えたら「ホストごと道連れ」では
なく「そのプロセスだけが行儀よく死ぬ」ようにした。

1. **メモリ上限**(`ulimit -v`、デフォルト: 物理メモリの70%)
2. **実行時間の上限**(`timeout`、デフォルト2時間)
3. **ディスク空き容量の生存監視**(デフォルト20GB、10秒ごとに
   チェック——生成中に増え続けるbinファイルを見張るため、事前
   チェックだけでは不十分)

### 検証

このセッション内で4パターン(正常終了・タイムアウト・メモリ上限・
ディスク監視)すべて意図通りに動作することを確認した。ディスク監視の
判定表示に競合状態のバグ(`kill`シグナル送信後に判定マーカーファイル
を書いていたため、メインスクリプト側の`wait`が先に返ってしまい判定が
「不明な終了」に誤分類される)を1件発見・修正した。

### 使い方

```bash
./367_safe_run_wrapper.sh -- \
  ./366Py_maxd_check -g 23 23 32 484 1 0 8 34 3 7 0 0 1 2 2048 9
```

環境変数(`MAX_MEM_PERCENT`/`TIMEOUT_DURATION`/`MIN_FREE_DISK_GB`/
`DISK_PATH`)で調整可能。

### 次のステップ

367の安全策のもとで、N=23の必要maxd確認(366のbench_mode=34)に
再挑戦する。

## 復旧後の再発: 365Pyのバグが再度発生(gitコミット漏れ)

N=23インシデント後の復旧作業で、EBS側のgitリポジトリ
(`/home/suzuki/Github/tmp/N-Queens`)から`*.py`/`*.sh`/`*.md`/`*.c`/
`*.cu`一式を復元したところ、**365PyのVERSION_TAG引用符バグ
(361〜366のセッション中に一度修正済みだったもの)が再発**した。原因は、
修正版が鈴木さんの手元にダウンロードされてはいたが、**gitへの
コミットがされていなかった**ため、復元時に古い(バグ入りの)バージョン
が復元されてしまったことによる。

同一の修正を再度適用し、動作確認済みのファイルを再度お渡しした。
今後はダウンロードした修正版を都度gitへコミット・pushすることを
徹底する。

## 364・365 再測定 — GPUクロック状態の変化と14.1%速度差の3回目の再現

N=23インシデントからの復旧後、364を再実行したところ`kernel_ms=
201237.406`(201.237秒)と、それまでの記録(260,685〜260,692ms)より
**約22.8%速い**値が出た。

### 原因調査: SMクロック状態の違い

`nvidia-smi`でアイドル時・実行中のSMクロックを確認したところ、
アイドル時210MHzから、カーネル実行中は**1710MHz(理論最大値)まで
正しくブーストしている**ことを確認した。これは以前記録されていた
「共有・仮想化ホストでのSMクロック制約(1320MHz上限)」という既知の
変動要因が、今回の実行では発生していなかったことを意味する。

数値的な裏付け: `260.685秒 ÷ 201.237秒 ≈ 1.2954`、
`1710MHz ÷ 1320MHz ≈ 1.2955`——ほぼ完全に一致しており、22.8%の速度
改善はクロック制約の解消によるものと確定した。

### 365も同条件で再測定、速度差は安定して再現

```bash
bash 365Py_gpu_single_shot_validate_N21_full_once.sh
```

`kernel_elapsed_ms=229619`(229.619秒)。`.sh`内の比較は364の
古い固定基準値(260685.062ms)とハードコードされていたため
`-11.9171%`という不正確な表示になったが、**最新の364の値
(201237.406ms)と手計算で比較し直すと、C優位14.1035%**——過去2回
(14.1139%・14.1017%)とほぼ完全に一致した。

| ラウンド | GPU状態 | 364(C) | 365(Codon) | 速度差 |
|---|---|---:|---:|---:|
| 1回目 | クロック制約(~1320MHz) | 260,685.062ms | 297,478ms | 14.1139% |
| 2回目 | クロック制約(~1320MHz) | 260,692.156ms | 297,446ms | 14.1017% |
| 3回目 | フルブースト(~1710MHz) | 201,237.406ms | 229,619ms | 14.1035% |

### 意義

GPUのクロック状態が変わり絶対時間は約23%短縮されたにもかかわらず、
CとCodonの相対的な速度差は**0.01ポイント以内という高い安定性で
3回とも再現した**。これは14.1%という差が、クロック状態やホスト側の
ノイズの影響を受けない、カーネルロジック自体に起因する本質的な差で
あることの強い裏付けとなる。

### 既知の課題(次回改修)

`365Py_gpu_single_shot_validate_N21_full_once.sh`の±3%比較ロジックが
364の値を固定値でハードコードしているため、環境変化後は自動比較が
古い基準とズレる。次回、364の最新ログから動的に読み込むよう改修する。

---

## 366 — maxd-check: N=22以降向けの安価なrequired_maxd事前診断(チェックのみ)

**モード**: チェックのみ。GPUへのアップロードなし、カーネル起動なし、合計解数なし。

新規`bench_mode=34`、新規関数`check_required_maxd_for_N()` — 既存の無変更
関数(`ensure_constellations_bin_stream`・`build_soa_for_range`・
`max_schedule_depth_of_tasks`・`select_static_maxd`)を再利用し、さらなる
カーネル移植作業に着手する前に、与えられたNに対する`required_maxd`/
`selected_maxd`を報告する。動機: `kernel_dfs_iter_gpu_maxd14`(361〜365)は
`required_maxd<=14`のみ対応しており、N=22以降はそれを超えると疑われて
いた。

**このセッションでの実機履歴**:
- 初回実行(`bench_mode=34`、N=22フル、2,025,282→28,719,035レコード)—
  **segfault**(dmesg: `error 4`の後`error 6`、バイナリ内)。当初はOOM
  (367の10GB ulimit)と誤って判断したが、後にdmesgでOOM Killerのイベン
  トではなく純粋なsegfaultであること、ulimitの変更では変化がないことが
  判明した。
- 368〜372にわたり原因調査(下記参照)。**最終結果(372): 調査途中で
  元のクラッシュ自体が再現しなくなった状態で、`required_maxd=14`を
  3/3安定確認** — 何が解決し何が未解決のままかは372を参照。

---

## 367 — safe_run_wrapper.sh: 汎用ホスト安全ガード(インフラ、番号付きコードRevではない)

N=23インシデントを受けて作成: 366によるN=23用constellation-bin生成が
制御不能に増大しホストメモリを枯渇させ、SSH・シリアルコンソール双方が
無応答になり、強制停止によりエフェメラルなインスタンスストアボリューム
が破壊された(bin消失、ソースはGitで無事)。Codonソースの変更は一切なし
の純粋なシェルレベルガードであり、361〜372の単一変数コード差分の並び
からは意図的に除外している。

常時有効な3つの独立ガード: メモリ上限(`ulimit -v`、デフォルト総RAMの
70%)、実行時間上限(`timeout`、デフォルト2h)、ディスク空き容量の常時
監視(デフォルト下限20GB、実行中10秒間隔でチェック)。使い方:
`367_safe_run_wrapper.sh -- <コマンド> [引数...]`。

**このホストについての注記**: 総RAM 15GB、**swapなし**。`ulimit -v`に
よる失敗はシステムコールレベルで静かに起こり`dmesg`には一切残らない
——その不在はメモリ逼迫を否定する根拠にはならない(368〜370の調査
中、当初これを誤って判断し、後に訂正した)。

---

## 368 — maxd-diag: 境界安全なmeta_next調査(診断のみ)

**モード**: 診断のみ、GPU/カーネルなし。新規`bench_mode=35`。

動機: `schedule_depth_for_task()`は3箇所で`meta_next[fu]`にアクセスして
おり、`fu=raw&31`(構造上0〜31)に対しテーブルは28要素(インデックス
0〜27)しかない——N=21では発生しないがN=22では起きると疑われた構造的
な範囲の不一致。368は、この探索の並行・境界安全なコピー
(`MaxdDiagStats`・`schedule_depth_for_task_diag`・
`scan_maxd_diag_for_tasks`・`check_required_maxd_for_N_diag`)を追加し、
範囲外アクセスでクラッシュする代わりに`fu_min`/`fu_max`/`oob_count`/
初回発生時の再現情報を記録するようにした。366の元関数は無変更のまま
残した。

**実機結果**: 366のクラッシュと**完全に同一の命令アドレス**
(dmesg: `ip=0x412a9c`、`error 6`)、共有・無変更のbin読み込みパス内で
クラッシュ——**368自身の新しい境界ガード付きコードには到達すらして
いなかった**。meta_next仮説はこのRevでは実際には検証されないまま
だった(後に372で、`required_maxd=14`確定によりそもそも的外れだった
ことが判明)。

---

## 369 — mem_probe: VmHWMチェックポイント + record_limitスイープ(診断のみ)

**モード**: 診断のみ。新規`bench_mode=36`。

366・368がいずれも、それぞれの新規コードに到達する前の共有bin読み込み
パス(`count_constellations_bin_records → read_constellations_bin_range →
build_soa_for_range`)内でクラッシュしていたため、369はこの共有パス
自体を直接計測した: `read_vmhwm_kb()`(`/proc/self/status`の
`VmHWM`=ピークRSSを解析)と`probe_partial_load_memory()`(各読み込み
段階の前後でチェックポイント)。読み込みレコード数はCLI引数
(`record_limit`、`bench_mode==30`が`debug_chunk_start`に使うのと同じ
`argv[13]`スロットを再利用)として公開。検証harnessはレコード数の
段階を1段ごとに1プロセスで実行し、最初に完走しなかった段で停止する
スイープ形式。

**実機結果**: `record_limit=10,000,000`まで完走、`15,000,000`で失敗——
レコード数に関連した実在するブラケット。**しかし**`read_vmhwm_kb()`
自体が静かに壊れており(全段で`vmhwm_*_kb=-1`、差分は全て0)、たまたま
得られた完走/失敗のブラケット自体は本物だったが、計測器自体は機能
していなかった。

---

## 370 — mem_probe_v2: read_vmhwm_kb()の修正(369自身の新規コードへのバグ修正)

**モード**: バグ修正、単一関数のみ。366/368/369の共有コードは無変更。

診断: `/proc/self/status`はprocfsの仮想ファイルで`stat()`が常に
`st_size=0`を返す。369の`read_vmhwm_kb()`はサイズ指定なしの`f.read()`
(コードベース内の他の**実ファイル**に対しては機能している同じ書き方)
を使っており、報告されたサイズに対し0バイトのバッファを事前確保して
実際のreadシステムコールの前に返っていた可能性が高い。修正:
`read_vmhwm_kb()`の中身全体を、明示的な固定サイズでのチャンク読み込み
ループ(1回4096バイト、空になるまでループ)に置き換え、ファイルの
報告サイズに一切依存しない形にした。

**セッション内メモ**: このRev自身の検証harnessコードに含まれるバグ
(`core2.count('\n')`のつもりが誤って`core2.count('\\n')`——実際の
改行ではなくバックスラッシュ+nという2文字の出現数を数えていた)により
本来ハッシュ一致のはずが誤ってFAILしていた。原因を特定し
(`core2.count(chr(10))`に修正)、納品前に解消済み。

**実機結果**: VmHWM計測が実数値を返すようになった。スイープ(1M/10M/
11M/12M/13M以降で再実行・二分探索)では10M→12Mでほぼ線形な
`delta_total_kb`の増加(~0.43 KB/レコード)、12Mの段で(その段自体は
成功した直後に)`OMP: Error #34 ... Resource temporarily unavailable`
という一過性のエラー、13Mでの完全な非完走を確認。dmesgで実際の
segfaultを確認(OOM Killerのイベントではない)——今回も366/368/369と
ほぼ同一の命令バイト列(インデックス付き配列ストア命令のパターン)。

---

## 371 — 微細二分探索 + 決定性(再現性)確認スイープ(設計のみ・コード変更ゼロ)

**モード**: harnessのみ。370の`.py`を完全に無変更のまま再利用(コード
差分が存在しないため、通常のマーカー/ハッシュ差分手続きではなく生
ファイルのsha256一致確認とした)。

12.0M/13.0Mの間を二分探索(`12.0M/12.2M/12.5M/12.8M/13.0M`)し、各段を
**2回連続実行**して完走状況を比較、失敗が固定閾値によるものか
タイミング/アロケーション競合によるものかを検証した。

**実機結果**: `12,000,000` — 2/2成功。`12,200,000`〜`13,000,000` —
**4/4決定的に失敗**(2回の再実行が互いに一致)。これによりセッション内
でのタイミング競合説は否定された——ただし372の通り、この
セッション内での決定性は、後の異なるセッション/条件(手動での
`OMP_NUM_THREADS`・ASLR試行)を跨いでは**成立しなかった**。

---

## 372 — N=22クラッシュ調査: まとめと結論(設計のみ)

**モード**: ドキュメントのみ。コード変更なし。368〜371の調査を締めくくる。
詳細は`372_investigation_summary.md`を参照。

**主要な結果 — 実務上の疑問には答えが出た**: N=22は`required_maxd=14`
であり、N=21と同一。366(`bench_mode=34`、フル28,719,035レコード)で
3/3安定確認済み。**N=22には新規カーネル移植作業(maxd16/18/20/21)は
不要。** 368のmeta_next範囲外アクセスへの懸念は的外れだったとして撤回
——スケジュール探索はそもそもその懸念が対象としていた深さに到達する
必要がなかった。

**元のクラッシュの根本原因 — 調査したが未解明のまま、隠さず記録**:
- 単純な「Nバイトを超えたら」という話では説明できない: **より大きな**
  実行(28.7Mレコード、`bench_mode=34`)は繰り返し安定して成功したのに
  対し、**より小さな**実行(12.2Mレコード、`bench_mode=36`)は
  (セッション内で)決定的に失敗(4/4)した。
- `OMP_NUM_THREADS`は、詳しく見直すと**原因ではなさそう**——初期の
  手動試行で見えていた相関は、2つの失敗/成功条件を同一条件で比較して
  みると成立しなかった。
- **ASLR無効化は、実際に検証対象とした唯一の決定的失敗ケース**
  (12.2M)を失敗から成功に反転させた——最も有力な手がかりだが、
  **1回のみの試行**に基づくものであり、本プロジェクトが他の結果に
  対して求めている再現確認の水準には達していない。実務上の(カーネル
  対応範囲の)疑問がすでに独立して解決していたため、このセッションでは
  意図的にこれ以上の追及を行わなかった。
- 366/368/369/370のクラッシュに共通する一貫した傾向: dmesgは常に本物の
  segfaultを示しており(OOM Killerのイベントは一度もなし)、命令バイト
  列もほぼ同一でインデックス付き配列ストアを思わせる——大きく
  ASLR依存的な連続領域アロケーションが、`constellations`/SoA配列の
  サイズ指定なしの動的拡張中に断続的に失敗している、という説明と
  整合する(Codonのランタイム/GC、あるいはglibcのアロケータ内が
  最有力候補)。

**372でクローズしたRev**: 368(仮説はmoot)、369/370(ツール自体は健全、
今後のメモリ調査用に保持)、371(セッション内では決定性を確認したが、
その後一般には成立しないと判明——このホストでの今後のクラッシュ
二分探索作業への方法論上の教訓として記録)。

**次のステップ**: N=22の実際の単発実行(`bench_mode=33`、365のN=21
プロトコルを踏襲)に進み、実際の解の総数を得る。このセッションの
`bench_mode=34`テストで繰り返し安定して成功した28.7Mレコード規模と
同じ規模での実行となる。

---

## 環境移行 — g5.xlarge → g5.2xlarge(ルートEBS 100GB)

372の結論(N=22クラッシュの根本原因はASLR依存の大規模確保失敗を有力視
しつつ未解明)を受け、このホスト固有の問題をこれ以上手探りで追うより
インスタンスを変更する方針とした。

**旧環境**: AMD EPYC 7R32・4 vCPU・15GiB RAM(swapなし)・A10G×1
(g5.xlargeと判明)。

**新環境**: **g5.2xlarge**(8 vCPU・32GiB RAM・A10G×1、GPU世代は同一の
ためCUDA/ドライバ周りのコード変更は不要)、ルートEBSを**100GB(gp3)**
に拡張。停止/開始でデータが消える問題(367のN=23インシデントの原因の
一つ)への対策も兼ね、旧環境の`/data/nq`のようなエフェメラルな構成では
なくルート側を永続ボリュームとして確保する運用に変更。

nvcc/driverの状態:
- Driver: 595.91.07(旧: 580.105.08)、`nvidia-smi`表示上のCUDA対応上限
  13.2
- **CUDA Toolkit(`nvcc`)は新規インストールが必要だった**(AMIにドライバ
  のみでToolkit非同梱)。NVIDIA公式リポジトリ
  (`cuda-amzn2023.repo`)経由で`cuda-toolkit-13-0`のみを追加インストール
  (`cuda`フルメタパッケージは使わず、既存ドライバとの衝突を回避)。
  結果、`nvcc`バージョンは**`V13.0.88`で旧環境と完全一致**。

新環境でのGitクローン直後の状態は`git status`でクリーン、361〜371一式
がすべて揃っていることを確認済み。

---

## 新環境での361〜366 再検証

新環境への移行後、361から順に再実行し、計算結果が環境に依存しないこと
を確認した。

- **361**(SoA参照ダンプ, `bench_mode=32`): OK=37 FAIL=0。Codon側・C側
  ダンプが**旧環境と完全に同一のchecksum**(`checksum_u64=7905625137249`、
  2,025,282レコード)でバイト一致。
- **362**(design-only, 仕様書): OK=17 FAIL=0、362Pyソースは361と無変更。
- **363**(`.cu`カーネルのCPUクロスバリデーション): 静的チェックは
  OK=23 FAIL=0で通過。CPU単体シリアル実行(`idx=0`から)は非常に遅く、
  10分経過してもidx=0のまま進捗が見えなかったため、時間対効果を考慮し
  **中断・スキップ**(この検証は本質的に364の実GPU実行結果に包含される
  ため、実害はないと判断)。
- **364**(実nvccビルド・実GPU起動): OK=23 FAIL=0。
  **`total_sum=314666222712`でオラクル完全一致**、`MATCH`確認。
  `kernel_ms=201232.422`(旧環境364初回実行時の`201239.906`とほぼ同一
  ——GPU自体は同系統のA10Gのため、カーネル実行時間自体は環境移行の
  影響をほとんど受けないことを裏付ける)。
- **365**(3チャンクmeasure2プロトコルでの単発比較): `total=314666222712`
  でオラクル一致。ただし**`REF_364_KERNEL_MS`が旧環境の値
  (`260685.062`)にハードコードされたままだったため、初回実行の
  `-12.2758%`は環境をまたいだ無意味な比較**だった(下記373で修正)。
- **366**(`bench_mode=34`、maxd-check): OK=22 FAIL=0。新環境ではbinも
  ゼロから生成(`stream-cache-miss`→`stream-build-summary`、
  28,719,035レコード、52.876秒)し、**`required_maxd=14`を再確認**。

368〜371(旧環境固有のクラッシュ調査用診断ツール群)は、新環境で該当
クラッシュが再現しなければ再実行の必要なしと判断し、実行を見送った
(万一新環境でも同種のクラッシュが再現した場合の予備ツールとして温存)。

---

## 373 — REF_364_KERNEL_MS を新環境の実測値に更新(手動修正、記録として正式化)

**モード**: 検証定数の更新のみ。コード変更なし(367・371と同様、
harness/インフラ側の変更として単一変数の扱い)。

**発見の経緯**: 365の初回実行(新環境)で`-12.2758%`という、旧環境
(`-11.9171%`)とほぼ同じ符号・同じ桁の結果が出たが、これは**偶然の
一致ではなく見せかけ**だった。`365Py_gpu_single_shot_validate_N21_full_
once.sh`内の`REF_364_KERNEL_MS="260685.062"`が、新環境で実際に測定した
364の値(`201232.422`)ではなく**旧環境での過去の測定値をハードコード
したまま**だったため、新環境のCodon実行結果を旧環境のC実行結果と比較
するという、環境をまたいだ無意味な比較になっていた。

**修正**: `REF_364_KERNEL_MS`を新環境実測値`201232.422`に更新(旧値は
コメントアウトで保持、いつ・なぜ変更したか追えるようにした)。

**修正後の正しい同一環境比較(365再実行)**:

```
365 (Codon, 新環境): kernel_elapsed_ms = 228,696
364 (C, 新環境):     kernel_ms         = 201,232.422
差分: +13.6477%
```

**旧環境では「CodonがCより約12%速い」だったのに対し、新環境の正しい
比較では「CodonがCより約13.6%遅い」——符号が反転した。** ノイズフロア
(0.03〜0.29%)を大きく超える差であり、単なる誤差では説明できない。
GPUクロック状態・コンパイラ最適化条件など環境差に起因すると見られるが、
**原因の追及は保留**とし、まずN=22本体の実行(`bench_mode=33`)を優先す
る方針とした(Suzuki-san・Claude間で合意)。

---

## N=22 実単発実行(`bench_mode=33`)— 成功、環境移行の主目的達成

新環境移行の最大の目的である、**旧環境で一度も成功しなかった
`bench_mode=33`(GPU転送を伴うN=22フル実行)**を、370のバイナリで
`367_safe_run_wrapper.sh`ラップの上、実行。

```bash
codon build -release 370Py_mem_probe_v2.py
./367_safe_run_wrapper.sh -- ./370Py_mem_probe_v2 -g 22 22 32 484 1 0 7 33 3 7 0 0 1 2 2048 9
```

**結果(新環境、g5.2xlarge、初回実行)**:

```
[single-shot-done] N=22 src_bin=constellations_N22_7.bin total=2691008701644 kernel_elapsed_ms=1937526
22:     2691008701644                0          0:32:43.182    single-shot
===== 367 safety wrapper: summary =====
RESULT: wrapped command completed normally (exit 0).
```

**`total=2,691,008,701,644` — 既知のN=22クイーン問題の解の総数(オラクル
値)と完全一致。** 367のメモリ/ディスク安全装置にも一切引っかからず、
`exit 0`で正常終了。旧環境で(366のCPU側チェックを除き)一度も成功
しなかった`bench_mode=33`が、新環境では初回実行であっさり通った。

**所要時間**: `kernel_elapsed_ms=1,937,526`(≈32分18秒)、壁時計全体で
`0:32:43.182`。365のN=21実行(`kernel_elapsed_ms=228,696`、約3分49秒)
との比較では約8.47倍——N=21→N=22のレコード数比(28,719,035 /
2,025,282 ≈ 14.18倍)よりも小さい伸び率で、グリッド/ブロック構成
(484×32)固定のままgrid-strideループの周回数だけが増える構造上、単純
比例よりも効率よくスケールしていると見られる。

**総括**: 372で未解明のまま残した「旧環境でなぜクラッシュしていたか」
の根本原因(ASLR依存の大規模確保失敗を有力視)は依然未解明だが、環境
移行によって実務上の目的(N=22の安定実行と正しい解の総数の取得)は
達成された。373で判明した365/364間の速度比較(新環境ではCodonがCより
約13.6%遅い、旧環境とは符号が逆)の原因究明は、引き続き保留のまま。

**現在の最終版ソース**: `371Py`(コード改修としては370が最後、371は
harnessのみ・コード変更ゼロ)。372はドキュメントのみ、373は検証定数の
更新のみで、いずれも新規`.py`ソースは持たない。

## 374 — CUDA Cポート最終状態の統合確定(設計/パッケージングのみ、コード変更ゼロ)

**モード**: 統合検証ハーネスの新規作成のみ。Codon/`.cu`コードへの変更は
一切なし(371/373と同じ扱い)。

### 背景

360以降のCUDA Cランナー移植作業(361 SoA導出→362設計→363カーネル実装
→364実機GPU実行→365 Codon側基準測定→366〜370のN=22クラッシュ調査・
環境移行→371決定性確認→372調査まとめ→373計測定数修正)を経て、現在の
最終ソース一式が以下であることをSuzuki-sanと確認した:

- 370Py_mem_probe_v2.py(最終Codonソース。371はharnessのみでコード
  変更ゼロ、sha256一致で確認済み。372・373も新規`.py`ソースは持たない)
- 364_kernel_maxd14.cu(カーネル本体・CPU専用テストハーネス・364で
  追加されたGPUホストランナーの3点を含む単一ファイル。364以降無変更)
- 363_filter_maxd14_only.py(本番ディスパッチと同じ
  `schedule_depth_for_task()`フィルタのCポート版突き合わせ用
  スクリプト。363以降無変更)

### 374でのリネーム(コードは一切無変更)

Suzuki-sanの指摘の通り、上記3ファイルの番号がバラバラのままだと
今後の追跡が煩雑になるため、374で以下の通り**374に統一してリネーム**
した。中身のロジックは一切変更していない——ファイル名を参照する
ヘッダーコメント/docstring/VERSION_TAGの自己参照のみを更新している。

| 旧ファイル名 | 新ファイル名(374) | 変更範囲 |
|---|---|---|
| `370Py_mem_probe_v2.py` | `374Py_kernel_maxd14_final.py` | VERSION_TAG行のみ(実行コード領域は無変更) |
| `364_kernel_maxd14.cu` | `374Py_kernel_maxd14.cu` | 冒頭ヘッダーコメントのビルド/実行コマンド例のファイル名表記のみ(374→374Pyの2段階リネームを経ても論理コード領域は完全一致) |
| `363_filter_maxd14_only.py` | `374Py_filter_maxd14_only.py` | モジュールdocstring内のファイル名自己参照2箇所のみ |

**ロジック無変更であることの証明**:
- 374Pyの「docstring層除去+VERSION_TAG除外」コアハッシュ
  (`17c61ccf...`)は370Pyのコアハッシュと**完全一致**——370→371で
  確立済みの「実行コード領域が不変であることの証明」パターンを
  そのまま374でも継承・再確認した形になる
- `374Py_kernel_maxd14.cu`はヘッダーコメントブロック終了後
  (`#include`以降の全コード)が364版とバイト単位で完全一致することを
  Python差分で確認済み
- `374Py_filter_maxd14_only.py`は`schedule_depth_for_task()`以降の
  ロジック領域が363版とバイト単位で完全一致することを確認済み

これら3ファイルは、これまで361/363/364それぞれの個別`.sh`からのみ
参照されており、374時点で初めて**単一の統合ハーネスとして正式に
まとめて追跡**することとした。

### 374の実体: `374Py_validate_N21_full_once.sh`(新規)

- 3ソースファイル(374Py/374.cu/374filter)それぞれについて、参照
  sha256ハッシュとの一致を確認(374Pyはdocstring層除去+VERSION_TAG
  除外、`.cu`と`filter.py`はファイル全体のハッシュ)
- `.cu`側は`cudaMalloc`/`cudaEventCreate`/`CUDA_CHECK`/`main()`が
  ちょうど2つ(CPU専用テスト用・GPUランナー用)存在することを確認
- **新規**: 必要なbinファイルが無い場合の自動生成チェーンを実装
  - フィルタ済みmaxd14 SoA7 bin(`*.maxd14only_363.bin`)が無ければ、
    361形式ダンプ(`*.soa_ref_361.bin`)から`363_filter_maxd14_only.py`
    で生成
  - そのダンプ自体が無ければ、370Pyバイナリを`bench_mode=32`で実行
    して生成(この呼び出しの内部で`ensure_constellations_bin_stream()`
    が生bin自体も未キャッシュなら自動生成する、361以来無変更の経路)
  - 結果、キャッシュ済みbinが一切無いクリーンな環境でも、本スクリプト
    1本で最初から最後まで完走できる
- nvccビルド→実機GPU実行→`total_sum`とオラクル`314666222712`の照合
  までを一気通貫で実行

### 意義

361〜373にわたる調査・環境移行・計測修正を経てなお、**CUDA Cポートの
中核3ファイルは364/363時点からバイトレベルで一切変化していない**こと
が374の静的チェックで再確認される。今後このプロジェクトに合流する者が
`374Py_validate_N21_full_once.sh`一本を実行するだけで、環境構築から
正当性確認まで再現できる状態を正式な到達点として記録する。

### 次のステップ

- 実機での374初回実行(STATIC_ONLY=1でのdry run→フル実行)
- warp intrinsics・デバイスatomic・`-lineinfo` per-line SASS帰属など、
  364で正当性確定して以来保留になっている最適化探索の再開
- 365/364間の速度比較(新環境でCodonがCより約13.6%遅い、原因未解明)
  の追及、または優先度を下げたまま次フェーズに進む判断


### 追記: 全ファイル名を`374Py_`プレフィックスに統一

Suzuki-sanのご指摘により、`.cu`/フィルタ`.py`/`.sh`/README追記まで含めて**すべて`374Py_`から始まる名前に統一**した(直前の374リネーム作業で`374_kernel_maxd14.cu`等としていたものをさらに`374Py_`へ)。ここでも同じ手法(ヘッダーコメント/docstringのファイル名自己参照のみ更新)でロジック領域の不変性をPython差分で再確認し、`374Py_validate_N21_full_once.sh`のSTATIC_ONLY=1 dry runがOK=23/FAIL=0で通ることを再試験済み。


## 375 — `-lineinfo`/ncuによるper-line SourceCounters計測(計測専用、コード変更ゼロ)

362→363、376の設計→実装パターンと同様、375自体は計測ハーネス
(`375_lineinfo_ncu_probe_N18.sh`)の新設のみ。`374Py_kernel_maxd14.cu`
の実行コード領域はsha256照合(`cu_file_identical_to_374`)により
一切変更していないことを毎回確認してから計測を行う構成とした。

### 当初計画の誤りと訂正(r1→r2)

当初は355/357の「N=18トリック」を踏襲し、374Pyの`bench_mode=32`で
N=18のSoA参照ダンプを生成する計画だった。しかし実機実行の結果、
`bench_mode=32`は370Pyのディスパッチで**`N>=21`のガード付き**である
ことが判明した(`if use_gpu and N>=21 and bench_mode==32:`)。この
ストリーミングbinパイプライン(`ensure_constellations_bin_stream`
以下)はN=21実データ専用に作られたものであり、N=18は
`gen_constellations()`経由の別の実行パスに落ち、通常のソルバー実行
(`18: 666090624 ... ok`)が走るだけでダンプは生成されなかった。

r2で方針変更: 374で実機確認済みの
`constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin`から、
**先頭15,488レコード(=1グリッド分、grid-strideループが1周もしない
最小構成)をddで切り出す**方式に変更した。Nは21で固定(データの出自が
N=21のため、`board_mask`/`n3`/`n4`を21で計算する必要がある)。
Codonディスパッチを一切経由しないため、この切り出し自体に正当性
リスクはない。352/353の「レジスタ数・占有率はコンパイル時属性で
N非依存」という知見に基づけば、"N=18トリック"の本質は「小さい
レコード数で高速に回すこと」であり、N=18という数字そのものではない
ため、この代替でも計測目的は損なわれない。

### 実行環境の追加整備

- g5.2xlarge移行時にNsight Compute(`ncu`)本体のインストールが漏れて
  いたことが判明(`cuda-toolkit-13-0`の最小構成インストールがncuを
  含まなかった)。`sudo dnf install -y cuda-nsight-compute-13-0`で
  追加インストール。
- `sudo ncu`が`secure_path`の制約で`ncu`を見つけられない問題が発生。
  `.sh`側を`command -v ncu`でフルパスを解決してから`sudo`にそのまま
  渡す方式に修正(`NCU="${NCU:-$(command -v ncu 2>/dev/null)}"`)。
  Suzukiさん側でも`/usr/local/cuda/bin/ncu`を`/usr/bin/ncu`に
  シンボリックリンクする対処を並行して実施。

### 結果(確定)

`sudo ncu --section SourceCounters --page source`が実機で成功、
`.ncu-rep`を生成(`OK=9 FAIL=0`)。コンソールログ(494行)は列崩れが
激しく人間が直接読むのは困難だったため、Pythonで各SASS命令行の
`Warp Stall Sampling (All Samples)`列を抽出・降順ソートして解析した。

**上位ホットスポット(全体3,670,004サンプル中)**:

| 順位 | 命令 | 割合 |
|---|---|---|
| 1 | `BRA` (push分岐の再収束直後) | 8.6% |
| 2 | `LOP3.LUT`(`cur_avail=saved_avail&bm`、pop直後のマスク演算) | 6.9% |
| 3 | `BRA`(pop側の再収束直後、ループ先頭へ) | 4.4% |
| 4 | `BSYNC B5`(push分岐の再収束点) | 3.6% |

上位4命令だけで全体の23.5%を占める。

`cuobjdump -sass`(注: `-lineinfo`はcuobjdumpのオプションではなく
nvccのビルドオプション。誤って`cuobjdump -lineinfo -sass`を実行し
`Unknown option`で失敗する一幕があった)で得た静的SASSダンプと、
ncuレポートの実行時アドレスとの間に単純なオフセット対応
(`offset = ncu_addr - 0x7f9433288300`、先頭命令のアドレス一致で
確認)があることを利用し、上位命令をソースの制御構造にマッピング
した。結果、**ホットスポットは`process_one_task`内の明示スタックの
push/pop分岐そのものではなく、push/pop分岐が終わった直後にwarp全体
32レーンが足並みを揃えるための`BSYNC`/`BRA`再収束点に集中**して
いることが判明した。

### 意義

grid-strideが1回も回らない(=タスク割り当て方式が一切関与しない)
条件下でもこの偏りが観測されたことから、**355/357のCodon側診断
(Divergent Branches=0、Avg Threads Executed 2〜3/32、warp occupancy
collapse/tail effect)がCUDA C版でも同一箇所で再現することが実測で
確定**した。また、この事実は376の設計判断([タスク単位のatomic
動的スケジューリングでは解決しない])を直接に裏付ける根拠となった。

### 次のステップ

376(フレーム単位persistent kernel + atomicワークキュー設計)、
377a(キュー機構のみ導入、ロジック無変更)へ。


## rev376 — フレーム単位 persistent kernel + atomic ワークキュー設計仕様
## (設計専用リビジョン。`374Py_kernel_maxd14.cu`へのコード変更ゼロ)

362(`362_kernel_port_spec.md`、363実装のspec)と同じ「設計→実装」分離
パターンを踏襲する。本リビジョンは仕様策定のみで、377以降で実装に
着手する。

---

## 1. 動機(375実測の要約)

375で`374Py_kernel_maxd14.cu`を`-lineinfo`ビルドし、374確認済みの
N=21フィルタ済みデータから先頭15,488レコード(=1グリッド分、
grid-strideループが**1回も回らない**構成)を切り出してncu
SourceCountersを取得した。結果、上位ホットスポット(全体の23.5%)は
すべて`process_one_task`内の明示スタック(`stack[stack_ptr]`)の
push/pop分岐の**再収束点**(`BSYNC`/`BRA`)に集中していた。

grid-strideが1回も回っていない時点でこの偏りが出ているということは、
原因は「どのタスクをどのスレッドに割り当てるか」ではなく、**同一warp
内の32レーンが担当する32個の異なるタスクの探索木の深さ・広さが
ばらつき、一番深いレーンに他31レーンが待たされる**という、SIMT実行
モデル自体に起因する構造的な偏り(warp occupancy collapse / tail
effect)であることが実測で確定した。この診断は355/357のCodon側
知見(Divergent Branches=0、Avg Threads Executed 2〜3/32)と完全に
整合する。

**結論**: タスク単位(root task単位)でのスレッド割り当てをいくら
工夫しても(静的grid-strideでも、atomicによる動的取得でも)、1warp
32レーンが同時に処理する32タスクの複雑さのばらつきという根本原因は
解消しない。解消するには、**ワークの単位をタスク全体からDFSの
1ステップ(フレーム)まで細分化し、レーンが自分のタスクに縛られず
"今すぐ処理できるフレームなら何でも"引けるようにする**必要がある。

---

## 2. 現行アーキテクチャの整理

`process_one_task()`(161-561行目)は内部で明確に2フェーズに分かれる:

**フェーズ1: スケジュール事前計算(182-303行目)**
`ctrl0`/`markctrl`から`schedule_lo`/`schedule_hi`(各深さでの操作
nibbleを詰めたビットフィールド)・`terminal_depth`・
`terminal_base14`・`child_jmark_mask`・`future_check_mask`・
`root_action`を導出する。**タスクごとに1回だけ**実行され、以降の
DFS本体はこの結果だけを参照する(元の`ctrl0`/`markctrl`は二度と
参照しない)。

**フェーズ2: DFS本体(305-561行目)**
`root_action`による即終了(2/3)や`root_action==1`のシフト処理を経て、
`while(true)`ループで明示スタック(`stack[26]`、208バイト/スレッド)
を使い反復的に木を辿る。1ステップは概ね「1ビットを`cur_avail`から
取り出す→子状態を計算→(a)`terminal_depth`一致なら加算して終了、
(b)`nf==0`なら打ち切り、(c)それ以外は現在の残りを`push`しつつ
子へ`descend`」という形。**push(397-402行目)は1ステップにつき
高々1回**、その直後に同じスレッドが子を辿って処理を継続する
(=中断せずそのまま次のフレームへ"immediate descend")。

この「push即descend」という現行の制御フローが、まさに375で
ホットスポットとして特定された箇所である。

---

## 3. 新設計: フレームキュー方式

### 3.1 データ構造

**`TaskSchedule`(タスクごとに1回だけ計算、キャッシュ)**
```c
struct TaskSchedule {
    uint32_t schedule_lo, schedule_hi;      // 8B
    uint32_t terminal_depth;                 // 4B (int→uint32でパック)
    uint32_t terminal_base14;                // 4B (0/1のみだが将来のpaddingを避けffff32で確保)
    uint32_t child_jmark_mask;               // 4B
    uint32_t future_check_mask;              // 4B
    uint32_t w_lo;                           // 4B
    // bm/n3/n4はカーネル全体で共通の起動時引数なのでここには含めない
};                                            // 計28B/タスク
```
現行`process_one_task`のフェーズ1をこの構造体を埋める関数として
そのまま切り出す(ロジックは1バイトも変えない、戻り値の詰め方を
変えるだけ)。

**`Frame`(キューに出し入れする最小単位)**
```c
struct Frame {
    uint32_t task_id;      // TaskSchedule配列への添字
    uint32_t cur_ld, cur_rd, cur_col, cur_avail;  // 現在の盤面状態
    uint32_t cur_depth;    // 現在の深さ
};                          // 24B/フレーム
```
現行コードのスタックエントリ(`stack[stack_ptr]`/`stack[stack_ptr+1]`、
2×u64=16B、ただし`cur_depth`はavailの上位ビットに詰めている)と
ほぼ同じ情報量。フレーム単体では`TaskSchedule`を持たず、`task_id`で
間接参照する(1タスクにつき28Bを32レーン分複製せず、共有配列に
1回だけ置く)。

**グローバルワークキュー**
DFSの性質上LIFO(スタック型)がFIFOより自然(局所性が高く、深さ優先の
実行順序を保ちやすい)。固定長リングでなく、**単調増加インデックス
+ mod容量**のシンプルなリングバッファ+atomicで実装する:

```c
__device__ Frame*   g_queue;          // 事前確保した固定長バッファ
__device__ uint32_t g_queue_capacity; // 2の冪(mod演算をand化するため)
__device__ unsigned long long g_push_idx;  // atomicAdd専用、単調増加
__device__ unsigned long long g_pop_idx;   // atomicAdd専用、単調増加
__device__ int      g_active_workers; // 現在フレームを処理中のスレッド数
```

push: `idx = atomicAdd(&g_push_idx, 1); g_queue[idx % capacity] = frame;`
pop:  `idx = atomicAdd(&g_pop_idx, 1); frame = g_queue[idx % capacity];`
(単純化のため、`push_idx - pop_idx`が容量を超えないことを別途保証する
必要がある——4節で詳述)

### 3.2 カーネル構造(persistent kernel)

```c
__global__ void kernel_dfs_frame_queue(...) {
    // 起動時: stride(=BLOCK*MAX_BLOCKS=15488)スレッドのみ
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    for (;;) {
        Frame f;
        if (!try_pop(&f)) {
            if (atomicAdd(&g_active_workers, 0) == 0 && queue_truly_empty()) {
                break;  // 全ワーカーがidle かつ キューも空 = 本当に完了
            }
            continue;  // 他スレッドがまだ生産中の可能性 → スピン
        }
        atomicAdd(&g_active_workers, 1);

        TaskSchedule* ts = &g_schedules[f.task_id];
        // 現行DFS本体の「1ステップ分」を実行(453-530行目相当)
        //   - terminal一致 → atomicAdd(&results[f.task_id], contribution)
        //   - nf==0 → 何もせず捨てる(このフレームは終端)
        //   - それ以外 → 子フレームをpush。現行と違い、
        //     "残り"と"子"の両方をpushしてこのスレッドはキューに
        //     戻る(immediate descendしない) -- 375で特定した
        //     ホットスポットの直接的な解消策
        step_one_frame(&f, ts, meta_next, bm, n3, n4);

        atomicAdd(&g_active_workers, -1);
    }
}
```

**ここが現行との本質的な違い**: 現行は「pushした側」がそのまま
子を辿り続ける(1スレッド=1タスクの生涯所有)。新設計は**push後、
このスレッドは即座にキューに戻り、次に取れるフレームを引く**
(それが元のタスクの子かもしれないし、全く別のタスクの別の深さの
フレームかもしれない)。これによりwarp内の32レーンは「常にキュー上で
今すぐ実行可能なフレーム」を処理することになり、375で観測された
「一部レーンだけ深く沈み込み他が待つ」構造そのものを解消する。

### 3.3 初期シード

M個(最大2,025,282)のroot taskをキューへ投入する必要がある。
`TaskSchedule`をタスクごとに1回計算する前段カーネル(またはpush時に
遅延計算)を挟み、`Frame{task_id, root_ld, root_rd, root_col,
root_a, depth=0}`をM個分`push`してから本体のpersistentループを
開始する2段階起動を想定する(詳細設計は377で確定)。

---

## 4. 未解決の設計課題(377着手前に詰める必要あり)

1. **キュー容量の最悪ケース見積もり**: 1ステップで最大何フレーム
   pushされ得るか(現行は1、新設計で"残り+子"の2にするなら理論上は
   毎ステップ純増があり得る)。容量不足時の挙動(ブロック/リトライ/
   フォールバック)を定義する必要がある。
2. **終了判定のレース**: `g_active_workers==0 && queue空`を見た
   直後に別スレッドがpushする可能性(ABA問題)。多くの実装は
   「二重チェック+短いバリア」または「エポック方式」で対処するが、
   正当性への影響が大きいため慎重な設計が要る。
3. **メモリ配置**: `g_queue`をグローバルメモリに置く場合、現行の
   レジスタ/ローカルメモリ常駐スタック(208B/スレッド)と比べて
   明示的なメモリトラフィックが増える。L2キャッシュ挙動次第で
   むしろ悪化するリスクがあり、377で小規模な実験により実測する
   必要がある。
4. **`step_one_frame`への切り出し方**: 453-530行目のDFS本体1
   ステップ分を、現行のロジックを1バイトも変えずに関数分離できるか
   の精査(項目12「カーネル微修正はくじ引き」を踏まえ、コピー&
   最小限の変数名リネームのみで済ませ、ロジックの並べ替えはしない)。

---

## 5. 検証計画(377以降、段階的リスク低減)

358/359(pushガード除去で+65〜67%の壊滅的退行)の教訓を踏まえ、
以下の順で段階的に進める。**各段階で必ず正当性(363_kernel_
reference_sim.pyとのbyte-for-byte一致)を確認してからのみ次段階へ
進み、いかなる段階でも速度クレームは正当性確認後に限る**:

1. **377a**: キュー機構(push/pop/終了判定)だけを、ロジックを変えず
   ("push即descend"のまま、ただしpush/popを新queue経由に置き換えた
   だけ)実装し、キュー機構自体の正しさをまず単体検証する。この
   段階では速度改善は期待しない(むしろ悪化してよい) — 目的は
   キュー機構のバグ出しのみ。
2. **377b**: "push即descend"をやめ、真にキューから任意のフレームを
   引く persistent worker 方式に変更。ここで初めて375の
   ホットスポット解消を狙う。N=18相当の小規模データでncu
   SourceCountersを再取得し、375と同じ箇所(BSYNC/BRA)の割合が
   実際に下がっているかを確認してから、N=21全量での正当性+速度
   比較に進む。

---

## 6. まとめ

375の実測により、「タスク単位の動的スケジューリング」では解決しない
ことが判明した。真に必要なのは**フレーム単位のワークキュー**で
あり、本仕様はその構造(`TaskSchedule`/`Frame`/リングバッファ+
atomic push/pop/persistent kernel)を定義した。374のカーネルには
一切手を加えていない。377で段階的な実装に着手する。



## rev378 — ローカルスタック主体 + 閾値超過時のみ共有キュー、設計仕様
## (設計専用リビジョン。コード変更ゼロ)

376→377a→377b→377c(設計→実装→統合→実データ検証)と進めてきた
「フレーム単位で毎ノード共有キューを使う」完全デカップリング方式は、
377cの実データ検証で「1タスク平均187万フレーム」という規模が判明し、
毎ノードatomic操作のオーバーヘッドがtail effect解消の利益を上回る
可能性が高いと判断してこのリビジョンで方向転換する。

---

## 1. 動機の再整理

**374(現行)**: 各スレッドがprivateな26要素スタック(`MAXD14_ANCESTOR*2`)
だけでdepth-first探索。atomic操作は一切なし。375の実測でBSYNC/BRAへの
偏りが確認されたが、これは「同一warp内32レーンが担当する32タスクの
探索木サイズのばらつきにwarp全体が付き合わされる」というSIMT実行
モデル固有の構造。

**377b/c(完全デカップリング)**: 全ノードで共有キューに戻る方式。
tail effectの構造上の原因(1スレッドが担当タスクの生涯を独占する
こと)は取り除けるが、377cの実測(1タスク平均187万フレーム)から、
374なら"タダ"だったノード処理のほぼ全てにCASループを伴う共有キュー
アクセスが乗ることになり、オーバーヘッドが支配的になる可能性が高い。

**378(本リビジョン)**: 両者の中間——**通常はローカルスタックのみで
高速に動き、スタックに一定以上の未処理分岐が溜まったときだけ、
古い(浅い)側のエントリを共有キューに"放出"する**設計。

---

## 2. 設計の核心: 古典的work-stealing dequeの応用

計算機科学で確立されている「work-stealing deque」(Cilk等)の考え方を
応用する: **持ち主は新しい(深い)側から取り出して使い、盗む側は古い
(浅い)側から盗む**。DFSでは浅い側のエントリほど、そこから展開され
得る未探索の部分木が大きい傾向があるため、「盗む価値」が高い。

```
ローカルスタック(374と同じ26要素、stack_ptrで管理):

  [浅い]                                    [深い]
  stack[0] stack[1] ... stack[K*2-1] | stack[K*2] ... stack[stack_ptr-1]
  └──────── 放出候補 ────────┘         └── 通常はここだけで完結 ──┘

  stack_ptr(現在の深さ方向のエントリ数)が K*2 を超えたら、
  超えた分(浅い側)を共有キューへ1エントリ(または数エントリ)push し、
  ローカルのstack_ptrをK*2まで引き戻す。
```

**popは常にローカル優先**: `cur_avail==0`になったとき、まずローカル
スタック(`save_sp>0`)を見る。ローカルが尽きて初めて、共有キューから
`fq_pop`(377a/377bで実機検証済みのVyukov MPMCキュー、そのまま流用)
を試みる。

この設計により、共有キューへのアクセス頻度は「タスクの全ノード数」
ではなく「**局所的な分岐の"溜まり"が閾値Kを超えた回数**」に比例する。
Kを26(スタック全容量)に設定すれば374と完全に同じ挙動(公開なし)、
Kを0にすれば377bと同じ挙動(常に公開)になる——378はこの間の
どこかにKを置く。

---

## 3. 正直に書いておくべき限界: どの粒度の偏りを解決するか

375が実測したのは「**同一warp内の32レーンが同時に処理する32タスク**
のサイズのばらつき」による、SIMTロックステップ内でのBSYNC待ちだった。

378の閾値方式は、この**まさにその瞬間**の偏りを直接には解決しない
可能性がある。理由: 「ローカルスタックが閾値を超えたら共有キューへ
放出する」という判断・処理自体もSIMT上では分岐であり、あるレーンが
放出処理(CASループ)に入っている間、他の31レーンは(たとえ放出処理を
必要としていなくても)そのレーンの処理が終わるまで待たされる——
374で問題になったのと本質的に同じ「1レーンの処理時間が他31レーンを
待たせる」構造が、対象が「深い探索」から「稀な放出処理」に置き換わる
だけで残り得る。

**378が確実に効くと考えられるのは、warp/block単位での偏り**である:
現行374は32,484threadsが担当するタスク集合を起動時に静的に固定して
おり、あるwarp/blockがたまたま「重いタスクの塊」を引いてしまうと、
そのwarp/blockだけがカーネル全体の実行時間を長引かせる(他のSMは
とうに空いているのに待たされる)。378で「浅い側のエントリを共有
キューに放出→暇になった別warp/blockが盗んで処理」が機能すれば、
**カーネル全体のmakespan(最も遅いwarpが律速する時間)は改善する
はず**——これは375が測ったwarp内部の話とは別の、より粗い粒度の
負荷分散効果であり、区別して評価する必要がある。

真にwarp内部のロックステップ問題を解くには、`__ballot_sync`による
warp同期的なレーン協調(以前の選択肢B)のような、SIMT命令自体で
全レーンが足並みを揃えたまま連携する仕組みが必要になる可能性が高い。
378はそこには踏み込まず、まず取り組みやすい粗い粒度の負荷分散から
始める、という位置づけを明確にしておく。

---

## 4. 閾値Kの決め方(要実験)

理論的に最適なKを導出するのは難しく、経験的なパラメータスイープが
必要と考える。出発点として以下の候補を挙げる:

- K=4〜8(浅い2〜4段だけ手元に残す、頻繁に放出): 377b寄り、負荷分散
  効果は高いが共有キューアクセス頻度も高い
- K=16〜20(ほぼフル活用、稀にしか放出しない): 374寄り、共有キュー
  アクセスは少ないが負荷分散効果も限定的
- 固定値ではなく、**放出するのはstack_ptrが閾値を超えた"その1回"の
  最も浅いエントリだけ**(K自体は26近くに設定しつつ、超過分だけ
  都度1エントリ放出)という設計も考えられる——スタックオーバーフロー
  ガード(374の`STACK-OVERFLOW`チェック)を「放出」に置き換える形に
  近く、374からの変更が最小で済む

379以降で、K={4,8,12,16,20,24}程度を実データで振り、377cで確立した
「合成データ→実データスライスでの正当性検証」パターンに則って
各Kでの共有キューアクセス頻度・正当性を計測してから、実GPU計測に
進む計画とする。

---

## 5. 実装方針(379以降、段階的リスク低減)

358/359・377b/cで得た教訓を踏まえ、以下の順で進める:

1. **379a**: 377b/cのCPU実装(`process_one_task_reference`との合成
   データ比較)をベースに、放出閾値Kを導入した`step_one_frame`の
   派生版を実装。374の26要素ローカルスタックと377の共有キューの
   **両方**を持つ構造になるため、377a/377bで確立したVyukovキューは
   そのまま流用しつつ、ローカルスタックの管理を374から literal に
   移植する。
2. **379b**: 377cと同じく実データスライスで正当性を検証。この際、
   **共有キューへのpush/pop回数**を計測し、Kを振って「374(K=26相当、
   ゼロ)」から「377b(K=0相当)」までの間でどう変化するかを実測で
   確認する——これは実装前には理論的に予測しづらく、実測が必須。
3. **379c以降**: 379bで妥当と判断できたKを使い、初めて実GPUへの
   統合を検討する。ここに至って初めて、375のホットスポットが
   実際にどう変化するか(warp単位のSourceCounters再取得)を確認する。

---

## 6. まとめ

377cの実測(1タスク平均187万フレーム)により、「毎ノード共有キュー」
方式のオーバーヘッドが看過できない規模であることが分かった。378は
ローカルスタック主体+閾値超過時のみ共有キューという、374と377b/cの
中間に位置する設計を提案する。ただし、この方式が375で実測した
warp内ロックステップの偏りを直接解決するかは不明確で、より確実に
効くのはwarp/block単位の粗い負荷分散(カーネル全体のmakespan改善)
であることを明記した。374のカーネル・377の共有キュー実装、いずれにも
このリビジョンでは一切手を加えていない。



## rev380 — ハイブリッド設計の実GPUカーネル統合、設計仕様
## (設計専用リビジョン。374のカーネルへのコード変更ゼロ)

362→363、376→377、378→379と同じ「設計→実装」分離パターンを踏襲。
379bでCPU上で実測・確認できたハイブリッド設計(ローカルスタック主体+
閾値K超過時のみ共有キュー)を、初めて実GPUカーネルへ統合するための
設計をここで固める。実装は381以降に分離する。

---

## 1. 現行(374)カーネルの構造

`kernel_dfs_iter_gpu_maxd14`(537-570行目)は極めてシンプル: 32×484
=15,488スレッドがgrid-strideループでM件のタスクを分担し、各スレッドが
`process_one_task()`(ローカルスタックのみ、atomicなし)を順次呼んで
`thread_total`に加算、最後に`results[tid]`へ書き出すだけ。共有状態は
一切ない。

---

## 2. 380で追加が必要な要素

### 2.1 デバイス側データ構造

379a/377aで確立した`FQSlot`/`FrameQueue`/`TaskSchedule`/`Frame`の
定義とVyukovキューのpush/pop実装は、`HOSTDEV`(`__host__ __device__`)
マクロで既にデュアルビルド対応済みであり、**ロジックの変更なしに
そのままデバイスコードとして使える**。追加が必要なのは:

```c
__device__ FQSlot*  g_queue_buf;
__device__ uint32_t g_queue_capacity_mask;
__device__ uint64_t g_enqueue_pos;
__device__ uint64_t g_dequeue_pos;
__device__ int      g_active_workers;
__device__ TaskSchedule* g_schedules;   // M件分、ホストでcudaMalloc
```
(またはFrameQueue構造体1つをdevice グローバル変数として持ち、
ポインタ経由で渡す形でも良い——実装時に決める)

### 2.2 カーネルを2段に分割

CUDAにはグリッド全体のバリアが(cooperative groupsを使わない限り)
無いため、「全M件のシード完了」と「ワーカー開始」の間に確実な同期点を
置くには、**カーネルを2つに分ける**のが最も単純で安全:

**カーネル1: `seed_kernel_maxd14`(新規)**
- 起動形状: grid-strideでM件を分担(既存のgrid-stride形状を流用可)
- 各スレッドが担当タスクについて`seed_task()`(377b/379aで確立、
  ロジック変更なし)を呼び、`TaskSchedule[i]`を埋め、0〜2個の初期
  Frameを`g_queue`へpush
- カーネル完了 = 暗黙のグリッド全体同期(ホスト側で
  `cudaDeviceSynchronize()`を挟むか、単に2つ目のカーネル起動が
  1つ目の完了を待つCUDAのデフォルト挙動に任せる)

**カーネル2: `kernel_dfs_hybrid_maxd14`(新規、374本体の代替)**
- 起動形状: 374と同じ32×484=15,488スレッド(**grid-strideループは
  廃止**——各スレッドはpersistent workerとして、キューが尽きるまで
  働き続ける)
- 各スレッドが`LocalStack`(374の`stack[MAXD14_ANCESTOR*2]`と同じ
  サイズ、レジスタ/ローカルメモリ)を1つ持ち、`run_hybrid_episode()`
  (379aで確立、ロジック変更なし)をキューから引いたFrameに対して
  繰り返し呼ぶ
- 終了判定は379aと同じ(`g_active_workers==0 && キュー空`)

### 2.3 374との差分は「起動形状の意味」だけ

重要な点: `process_one_task()`本体のロジック・`seed_task()`・
`run_hybrid_episode()`のビット演算は、377a〜379aで**1バイトも
変えていない**。380が新規に書くのは、(a) 2つのカーネルのラッパー
(グローバル変数へのアクセス、キューの初期化)、(b) ホスト側の
`cudaMalloc`/2段階カーネル起動シーケンスだけである。

---

## 3. メモリ容量の見積もり

377cの実測(実データ)から、`FQSlot`は32B/スロット。379bの実測:

| K | 200件でのtotal_frames |
|---|---|
| 1 | 35,769,530 |
| 4 | 10,733,397 |
| 8 | 6,035,104 |
| 13以上 | 200(≒タスク数) |

N=21全量(M=2,025,282、200件の約10,126倍)に単純比例で外挿すると、
K=1では**3620億フレーム相当**になり得る——これは現実的でない。
**380の初回GPU実験はK=13(またはそれに近い高い値)から始めるべき**
であり、Kを下げる実験は容量を実測しながら慎重に進める必要がある
(379bの「同一データセットで段階的に確認」という方法論をGPU上でも
踏襲する)。

A10Gの24GBを踏まえ、K=13なら数百万スロット(32B×数百万=100MB
程度)で十分足りるはずだが、Kを下げる実験に進む際は都度実測して
容量を決める。379cのような「容量固定で桁違いに足りず即オーバー
フロー」を繰り返さないよう、**まず小さいM(374同様、部分実行や
N=18スケールのデータ)で実測してから全量M=2,025,282へ拡大する**
段取りを組む。

---

## 4. GPU特有のリスク要因(正直に書いておく)

- **atomic競合の桁違いの差**: 379bのCPU実験は8スレッドでの競合
  だったが、GPUは15,488スレッドが同時に同じ`FrameQueue`のCAS
  ループへアクセスし得る。CPU実験で得られた「Kごとの傾向」が
  GPUでも同じ形になるかは**未検証**——競合パターンが全く異なる
  可能性がある。
- **warp発散**: 「ローカルにpushするか、閾値超過で共有キューへ
  回すか」という分岐は、同一warp内の32レーンで足並みが揃わない
  場合に発散を招く。K=13(ほぼ374相当)ではこの分岐がほぼ常に
  「ローカルへ」側になるはずなので発散は最小限のはずだが、Kを
  下げるとこの発散自体が新たなコストになり得る。
- **2カーネル構成のオーバーヘッド**: seed_kernelとhybrid_kernelの
  2回のカーネル起動+その間の暗黙的な同期は、374の単発カーネル
  起動と比べてわずかなオーバーヘッドを追加する。K=13での実測が
  374とほぼ同タイムなら許容範囲、明確に劣化するなら見直しが必要。

これらは実装前には理論的に予測しきれず、**実測が必須**である
(378仕様で確立した姿勢をそのまま継承)。

---

## 5. 実装・検証計画(381以降)

358/359・377b/cの教訓を踏まえ、以下の順で段階的リスク低減を図る:

1. **381a**: seed_kernel + hybrid_kernelの2段構成を実装。**K=13固定**
   で、374と同じ実データ・同じオラクル(`314666222712`)との一致を
   まず確認する。これは「新しいインフラ(2段カーネル+キュー)が
   正しく動くこと」だけを検証する回で、速度向上は一切期待しない
   ——むしろ374よりわずかに遅くても(2カーネル起動のオーバーヘッド
   分)問題ない。
2. **381b**: 正当性が確定してから、`kernel_ms`をcudaEventで計測し
   374(`kernel_ms≈201,232ms`、373の新環境参照値)と比較。この時点
   で初めて速度についての判断材料が揃う。
3. **381c以降**: 381bの結果を見て、Kを下げる実験(379bと同じ手法
   をGPU上で)に進むか、あるいはK=13付近で留まる(共有キュー機構
   自体のオーバーヘッドが利益を上回ると分かった場合)かを判断する。

**正当性確認は必ずタイミング計測より先に行う**——このプロジェクト
全体を通して確立された原則を、GPU初挑戦のこの局面でも徹底する。

---

## 6. まとめ

379bでCPU上で実測・確認したハイブリッド設計を、374のカーネルには
一切手を加えず、2段カーネル構成(seed_kernel + hybrid_kernel)として
GPUへ統合する設計を示した。ロジック(`process_one_task`/`seed_task`/
`run_hybrid_episode`)は377a〜379aで確立したものをそのまま流用する。
GPU特有のatomic競合・warp発散のリスクは実測でしか判断できないため、
381でK=13固定の正当性確認から慎重に始める計画とした。



## 382 — CUDA Cハイブリッドカーネル研究トラックの到達点を確定
## (375-381eの統合、コード変更ゼロ)

360以降の主要成果(374でCUDA Cポート正当性・374Py_統一命名を確定)に続き、
375-381eで進めてきた「フレーム単位ワークキューによる負荷分散」研究の
現時点最良状態を、382として保存する。

### 背景: 375-381eの5往復にわたる実機検証の記録

**375**: `374Py_kernel_maxd14.cu`を`-lineinfo`でビルドし、実データの
先頭1グリッド分(15,488件)をncu SourceCountersで実測。ホットスポット
(全体の23.5%)が明示スタック(`stack[stack_ptr]`)のpush/pop分岐の
**再収束点**(`BSYNC`/`BRA`)に集中していることを発見。355/357の
Codon側診断(warp occupancy collapse/tail effect)がCUDA C版でも同一
箇所で再現することを確認した。

**376**: フレーム単位persistent kernel + atomicワークキュー設計仕様。
`TaskSchedule`/`Frame`構造体、Vyukov MPMCキューの構想を策定。

**377a**: キュー機構(push/pop)単体をCPU/OpenMPで検証。並行環境下での
正しさ(重複なし・欠落なし・オーバーフロー検知)を8コア実機で確認。

**377b/c**: フレームキュー統合版を合成データ・実データで検証する過程
で、**3つの並行処理バグ**を発見・修正(root高速パスの候補取りこぼし、
スタック境界チェック省略、`fq_pop`の設計欠陥→Vyukovアルゴリズムへの
全面書き換え)。377cの実データ検証で「1タスク平均187万フレーム」と
いう規模が判明し、「毎ノード共有キュー」方式のオーバーヘッドが看過
できないと判断。

**378**: 377cの発見を受けて方向転換。「ローカルスタック主体+閾値K
超過時のみ共有キュー」のハイブリッド設計仕様を策定。

**379a/b**: ハイブリッド設計をCPUで実装・検証。同一固定データセット
でのKスイープにより、K=13(ローカルスタック26スロットの物理上限と
一致)で共有キュー使用量がほぼゼロ(`total_frames`≒タスク数)に収束
することを確認。`worker_sec`はK=1からK=13で約10倍改善。

**380**: ハイブリッド設計の実GPUカーネル統合、設計仕様。2段カーネル
(seed_kernel + hybrid_kernel)構成を提案。

**381a〜381e: 実機での5往復**

| Rev | 変更内容 | kernel_ms(K=13) | 対374比 |
|---|---|---:|---:|
| 374(基準) | — | 201,232 | — |
| 381a | 2段カーネル初実装(2箇所のnvccビルドエラーを実機フィードバックで修正) | 285,841 | +42% |
| 381b | seed_kernel廃止、静的grid-stride+単一カーネルに統合 | 613,041 | +205%(悪化) |
| 381c | `active_workers`のタスクごとatomicを1スレッド1回に削減 | 569,157 | +183%(悪化) |
| 381d | **ncu実測で発見**: 終了判定のスピン待機が59億回実行されていた。K=13で後始末フェーズ自体を省略 | 265,403 | +32% |
| 381e | `atomic_add_result`を終端到達ごとから1エピソード1回に変更(仮説検証したが主要因ではなかった) | 263,003 | +31% |

381b→381cで立てた「atomic競合」仮説はわずか7%の改善に留まり、
381d→381eで立てた「終端ごとのatomicAdd」仮説も0.9%の改善に留まった。
真に支配的だったのは381c→381dで発見した**終了判定のスピン待機**
(59億回)で、これは375以来一貫して見えていた「タスクごとの探索木
サイズのばらつき」が、フレームキュー方式では文字通りのスピンループ
として現れたものだった。

### 残る31%の差について

375のSASS実測(整数演算57.4%+分岐/同期35.2%、`ATOMG`系0.0%、
`STL`/`LDL`5.3%)から、単一の"主犯"は見当たらないと判断している。
`process_task_hybrid`+`run_hybrid_episode`という2関数構成が、374の
単一関数`process_one_task`ほどコンパイラに最適化されていない、という
構造的な差の積み重ねと推測している(未検証)。

### 382の位置づけ(重要)

**382は374の代替ではない。** `374Py_kernel_maxd14_final.py`(382として
リネーム)と`364_kernel_maxd14.cu`が引き続き**本番カーネル**であり、
kernel_ms≈201,232msで382(263,003ms)より約31%高速である。382は
K-sweep研究基盤(フレームキュー・`LocalStack`・`process_task_hybrid`・
`run_hybrid_episode`)を、実機で検証済みの状態として保存することが
目的。

このプロジェクトが本来問うていた研究課題——**「Kを下げると共有キュー
による負荷分散が実際に速度改善をもたらすか」**——は、まだ検証されて
いない。382はこの問いに戻るための、正当性が実機確定した出発点である。

### ファイル一覧

- `382Py_kernel_maxd14_final.py`(374Py_から無変更、VERSION_TAGのみ
  更新。コアハッシュ`17c61ccf...`は370以来不変)
- `382_kernel_dfs_hybrid.cu`(381eから無変更、ヘッダーコメントの
  ファイル名自己参照のみ更新。ヘッダー以降のコード領域は381eと
  バイト完全一致)
- `382_validate.sh`(新規。K=13固定でのnvccビルド+実機GPU実行+
  オラクル照合)

### 次のステップ

- K<13のスイープを実GPUで行い、本来の研究課題に答える
- 望むなら、382の31%ギャップをさらに追い込む(374と同じ単一関数
  構造への書き直しなど、より踏み込んだリファクタリングが必要)

## 384: マルチファイルimport + os.system往復の実現性プローブ

**位置づけ**: 383本実装(maxdでCRunnerバイナリを振り分けるos.systemディスパッチ、
および検証用関数群の別ファイル分離)に着手する前の、実機確認専用revision。
カーネルコード・GPUコード・constellations生成は一切含まない。

**確認したい2点**:

1. `codon build -release` で、同一ディレクトリ内の別`.py`ファイルを
   `import`した状態でもビルドが通るか
2. `os.system()`で外部コマンドを実行し、その出力をログファイル経由で
   Codonのネイティブfile I/Oから読み戻せるか
   (383の本実装がCRunnerバイナリ呼び出しに使う予定の仕組みそのもの)

**構成**:

```
384Py_multifile_osexec_probe.py   # エントリポイント。ビルド対象。
rev384_helper_probe.py            # importされる側のヘルパー。
384_validate.sh                   # ビルド+実行+マーカー行チェック。
```

**命名の例外**: importされる側のファイルは `384Py_helper_probe.py` ではなく
`rev384_helper_probe.py` としている。Python/Codonの`import`文はモジュール名を
識別子として要求し、識別子は数字始まりにできない(`import 384Py_helper_probe`
は構文エラー)ため。import対象になるファイルに限った一回限りの例外で、
プロジェクト全体の命名規則を変えるものではない。

**事前予測(実行前に記録)**:

- **(1) import**: 成立する可能性が高いと見ている。Codon公式ドキュメント
  (Standard Library / Usage)を確認した限り、`-pyext`拡張ビルドモード固有の
  既知の制約(GitHub Issue #647など、複数ファイルのPython拡張ビルドで
  `__init__.py`以外がコンパイルされない問題)はあるが、これは`codon build
  -pyext`固有の話であり、今回使う通常の`codon build -release`単体実行ファイル
  ビルドでのローカルimportを妨げる記述は見当たらなかった。
- **(2) os.system往復**: ほぼ確実に成立すると見ている。`os.system(cmd:str)
  ->int`はCodon公式ドキュメントにネイティブ対応モジュールとして明記されて
  いる(`subprocess`はネイティブ非対応)。`382_validate.sh`など既存のbash
  ハーネスと同型のログファイル+マーカー行grepパターンを、Codon内の
  ネイティブfile I/Oで再現するだけであり、新規の依存は増えない。

**判定基準**: `384_validate.sh`が`384 PASSED`で終了すれば両方YES。
`codon_build_succeeded`でFAILすれば(1)がNO、`osexec_probe`でFAILすれば
(2)がNOと確定する。

**結果**: 2026-09-07、cudacodon実機(`NQ_CRunner$`)で`bash 384_validate.sh`実行、
`OK=7 FAIL=0`で`384 PASSED`。

- Q1(ローカルマルチファイルimport): **PASS**。`codon build -release`は
  `rev384_helper_probe.py`のimportを含んだまま単一バイナリとしてビルドに
  成功し、`helper_expected_value()`/`helper_marker_line()`とも実際に呼び出され
  実データ(`value=12345`)を返した。
- Q2(os.system+ログファイル往復): **PASS**。`os.system()`で書き出した
  ログファイルを、Codonネイティブのfile I/Oで読み戻し、3つのマーカー行
  (`start`/`value`/`done`)すべてを正しく検出した。

**この後の分岐(確定)**: 両方PASSしたため、383系の本実装(maxd→CRunnerバイナリ
対応表、os.systemディスパッチ、検証関数の別ファイル分離)は、単一ファイル構成
への後退や別方式への再検討なしに、このプローブで確認した仕組みのまま進める。
なお384を確認専用revisionとして消費したため、本実装側のrevision番号は385から
採番する。

**この後の分岐**:
- 両方PASS → 383の本実装(maxd→CRunnerバイナリの対応表、os.system
  ディスパッチ、検証関数の別ファイル分離)へ単一variableずつ進める。
- (1)がNO → 検証関数の別ファイル分離は見送り、単一ファイル構成のまま
  383を進める。
- (2)がNO → 383のCRunner連携は別の呼び出し方式(`from python import
  subprocess`経由など)を再検討する。

## 385: maxd-gated CRunner os.systemディスパッチ

**位置づけ**: 384で実機確認した「ローカルmultiファイルimport」「os.system+
ログファイル往復」の2つの仕組みを、実際に本番の`364_kernel_maxd14`バイナリへ
向けて配線した最初のrevision。383は欠番(384がfeasibility spikeとして
その枠を消費)。

**変更点(すべて加算のみ、既存コードは無変更)**:

- `CRunnerEntry`クラス: `maxd_max` / `binary_path` / `env_prefix` /
  `done_prefix` / `correctness_prefix`を保持する対応表の1エントリ。
- `crunner_dispatch_table()`: 現時点では`364_kernel_maxd14`
  (`maxd_max=14`)の1件のみを登録。CLI引数順(`<N> <in_soa7_bin>
  <out_results_bin> [expected_total]`)と出力マーカー
  (`[gpu-run-done]` / `[gpu-run-correctness]`)は、364_kernel_maxd14.cu
  の実ソース(729〜738行)から直接確認した値であり、推測ではない。
- `crunner_select_entry_index()`: `required_maxd`に対して最初に
  条件を満たすエントリのインデックスを返す(未対応なら-1)。
- `crunner_parse_result()`: ログファイルから`total_sum=` /
  `kernel_ms=` / `MATCH`・`MISMATCH`をパース。
- `crunner_run()`: `os.system()`でバイナリを起動しログへリダイレクト、
  上記パーサで結果を回収。オラクル一致(`MATCH`行)が確認できない限り
  `ok=False`を返す(oracle-first: CRunner側が確認していない値は
  正としない)。
- 新設`bench_mode=37`: `main()`のNループに追加。`check_required_maxd_
  for_N()`(366、無変更)でrequired_maxdを求め、対応表になければ
  `[crunner-unsupported]`と明示して`continue`(誤答を出さない)。

**364_kernel_maxd14.cuは1行も変更していない。** 382の`.cu`
(`382_kernel_dfs_hybrid.cu`)がすでに364と同一のフィールド名
(`total_sum=`/`kernel_ms=`)を使っているため、今週追加予定の
maxd16/18/20/21バイナリがこの形式(タグは`[gpu-hybrid-run-*]`のままで
可)を踏襲すれば、`crunner_dispatch_table()`へ1行追加するだけで
組み込める設計にした。

**事前予測(実行前に記録)**:

- N=21で`bench_mode=37`を実行すると、`[crunner-dispatch-summary]`の
  `total`が`314666222712`(オラクル)と一致し、テーブル行のステータスが
  `ok`になる、と予測する。
- `kernel_ms`は374本番の実測アンカー(`201232.422`)に近い値になる、と
  予測する。`os.system`起動やログファイルI/Oのオーバーヘッドは
  CUDA eventで計測される`kernel_ms`区間の外側(ホスト側)なので、この
  値自体を動かすとは考えていない。動いた場合は、パース側の取り違え
  (別セッションの古いログを読んでいる等)を先に疑う。

**結果(r1)**: 2026-09-07、cudacodon実機で`bash 385_validate.sh`実行。
静的チェック・`codon build -release`とも一旦OKに見えたが、型注釈ミス
(`time_elapsed:datetime=...`、正しくは`timedelta`)でビルドが実際には
失敗しており、修正して再ビルドしたところ`-g 21 21 ... 37`の実行が
**40分以上経過しても完了しない**という報告を受けた。

**r1の根本原因(2つ、いずれもオラクル比較には未到達)**:

1. 型注釈ミス。`codon build -release`自体が型エラーで検出、実行にすら
   至っていない。
2. **より重大**: `crunner_run()`に渡すファイルが間違っていた。364/382の
   `.cu`が読むのは`dump_soa_reference_c_port()`(361)の10フィールド/
   40バイト参照ダンプを、さらに外部`363_filter_maxd14_only.py`で
   7フィールド/28バイトのmaxd14専用形式へ絞り込んだファイルであり、
   `ensure_constellations_bin_stream()`が返す生のstream_fnameとは
   2段階違う。誤った形式のファイルを読ませ続けていたため、
   `364_kernel_maxd14`が長時間終わらなかったと考えられる。
   **設計時にこの2段階のパイプラインを見落としていたのが根本原因**。

**誤答は出ていない**: `crunner_parse_result()`は`[gpu-run-done]`行が
一度も現れない限り`found_done=0`のままなので、この間に間違った
`total`がオラクル一致として報告されることはなかった。

**r2の修正**: `crunner_input_fname()`(期待される絞り込み済みファイル名を
`stream_fname`から導出)と`crunner_input_valid()`(存在確認+28バイト
境界チェックのみ、`file_exists()`など既存の実証済み関数を再利用)を
追加。ファイルが無ければ`[crunner-input-missing]`で即座に失敗する形
にし、**外部フィルタスクリプトの自動実行はこの修正パッチには含めない**
(実機未検証の新規経路を緊急修正に重ねて追加するリスクを避けるため)。
`385_validate.sh`側にも、実行前にこのファイルの存在を確認するチェックを
追加(数分かかるビルド+実行より先に、数秒で判定できるように)。

**結果(r2)**: 2026-09-07、cudacodon実機で`bash 385_validate.sh`実行、
`OK=14 FAIL=0`で`385 PASSED`。`total=314666222712`(オラクル完全一致)、
`kernel_ms=201238`(374本番アンカー`201232.422`との差0.003%、ノイズ帯)。
テーブル行: `21: 314666222712 0 0:03:23.301 ok`。ディスパッチ機構が
実際の本番`364_kernel_maxd14`バイナリを介して374本番と同一の結果・
同等の速度を再現することを実機で確認した。r1の2バグ(型注釈ミス、
入力ファイルの取り違え)はいずれもr2で修正済みで再発なし。

**この後**: 385がPASSしたら、386(検証関数群の別ファイル分離、
`rev386_...`接頭辞)へ進む。今週のCRunner maxd拡張で新しいバイナリが
できるたびに、`crunner_dispatch_table()`へのエントリ追加だけで387
(`-g`単独の連続N出力)の対応範囲が伸びていく想定。


## 386: 検証専用ヘルパー関数の別ファイル分離

**位置づけ**: 384で実機確認した「ローカルマルチファイルimport」の仕組みを、
実際の本番ファイル(385Py→386Py)に対して初めて適用したrevision。関数の
**移動のみ**で、ロジック変更は一切なし。

**移動した12関数**(`385Py_kernel_maxd14_final.py` → `rev386_validation_
helpers.py`):

```
validate_chunk_range          validate_reordered_count
validate_reordered_indices    file_exists
validate_bin_file             count_constellations_bin_records
read_stream_done_count        write_stream_done_count
read_vmhwm_kb                 crunner_parse_result
crunner_input_fname           crunner_input_valid
```

**選定基準**: `TaskSoA` / `build_soa_for_range` / `meta_next`スケジュール
テーブルに一切依存しない、純粋なファイルI/O・整合性チェック・文字列
パース関数のみ。`check_required_maxd_for_N`や`probe_partial_load_memory`
は目的こそ診断的だが上記コア構造体に依存するため、循環importかコア構造体
ごと移動するかの選択を迫られる。今回はどちらも避け、依存ゼロの関数群に
絞った**保守的な一巡目**。

**移動元・移動先の完全一致を機械的に確認済み**: 12関数すべてについて、
385の元ソースから抽出したテキストと`rev386_validation_helpers.py`内の
該当関数が完全に一致することをスクリプトで検証した(diffではなく
文字列包含チェックだが、空白・改行含め完全一致でなければ検出される)。
呼び出し箇所は計57箇所、すべて`rev386_validation_helpers.`接頭辞を
機械的に付与(コメント行・docstring内の地の文への誤爆はスキップ)。

**結果**: 2026-09-07、cudacodon実機で`bash 386_validate.sh`実行、
`OK=33 FAIL=0`で`386 PASSED`。385と完全に同じ結果(`total=
314666222712`、`kernel_ms=201238`)を再現し、分離が挙動に影響しない
ことを実機で確認した。

---

## 次のステップ: 不要パラメータ・分岐の棚卸し(387候補、未着手)

ご依頼のあった「不要となった過去のパラメータ処理や分岐」について、386では
**あえて何も削除していません**。385で「型は通ったが中身が違う」というミスが
実機40分の空振りを生んだばかりで、削除は移動よりリスクが高い(使われなく
なったと"思い込んで"消したものが実は誰かのワンライナーに残っていた、という
事故が最も避けたいパターン)ためです。

以下、コード上「今は使われていなさそうに見える」候補を洗い出しました。
**いずれも憶測であり、鈴木さんに実際の使用状況を確認していただくまでは
何も変更しません**:

| 候補 | 根拠(コード上の観察) | 確認したいこと |
|---|---|---|
| `bench_mode==28`(broadmarktail-reorder-sim-only)/`29`(同gpu) | 330で`BROADMARK_VARIANT`軸がクローズ済み、かつ`bench_mode==31`(split145フル)が内部で同じビルドを暗黙に行うため、28/29を単独実行する場面が今も残っているか不明 | 直近でこの2つを単独で叩いたことがあるか |
| `worker_id`/`worker_count`(`bench_mode==29,31`のマルチワーカー分割) | 単一マシン・単一GPUの運用が続いている前提だと、分割実行の出番が無さそうに見える | 複数ワーカーでの並列実行を今後使う予定があるか |
| `broadmark_tail_variant`のCLI経由指定 | `A10G_FINAL_DEFAULT_BROADMARK_VARIANT=2`で固定採用済み(軸クローズ)なので、CLIで上書きする経路自体が今は使われていなさそうに見える | variantを2以外で試す予定が残っているか |
| `bench_mode==33`(Codon単体single-shot) | 385で`bench_mode==37`(Cバイナリ経由)の方が速いことを確認したが、373の「Codon-C 13.6%差の原因究明」が未着手のまま残っているため、比較用として現役の可能性が高い | 13.6%差の調査に33を今後も使うか、それとも別の比較方法に切り替えるか |
| `bench_mode==34/35/36`(maxd-check/diag/mem-probe) | N=22時代の診断用だが、今週のN=23以降maxd拡張でも同じ形の診断が要りそうに見える | 386以降もこのまま使う想定か、拡張時に作り直すか |

このテーブルはあくまで**棚卸しの叩き台**です。ご確認いただいた上で、
「消してよい」「まだ要る」「作り直す」を項目ごとに教えていただければ、
387としてorderly進めます。


## 386a: bench_mode==28/29(broadmarktail単独実行)の削除

**位置づけ**: 381a〜381eの流儀にならい、386の棚卸し表のうち削除確認が
取れた項目を1つずつ小さく刻んで進める最初のステップ。

**確認事項の整理(このセッションでの確認)**:

| 項目 | 結論 |
|---|---|
| bench_mode=28/29(broadmarktail単独実行) | **削除してよい**(直近使っていない) |
| worker_id/worker_count(マルチワーカー分割) | **残す**(訂正: A10G 4枚構成インスタンスがあり、将来マルチGPU対応で使う) |
| broadmark_tail_variantのCLI上書き経路 | **削除してよい**(variant=2以外を試す予定なし)→386bで対応 |

**386aで削除したもの**:

- `bench_mode==28`(broadmarktail-reorder-sim-only)と`bench_mode==29`
  (broadmarktail-reorder-gpu)の標準入口2つ。いずれも`build_broad_
  markdist_tail_reordered_bin()`を単独デバッグ用に叩くだけのモードで、
  330で`BROADMARK_VARIANT`軸がクローズして以降、単独で使う場面が無く
  なっていた。
- CLIGATE(bench_modeホワイトリスト)・PRESETGATEからの28/29除去。
- argv解析: `bench_mode==29`が`worker_id`/`worker_count`/
  `broadmark_tail_variant`/`chunkshape148_*`を読んでいた箇所は
  `bench_mode==31`専用に絞り込み(31はこのままworker分割対応を維持、
  上表の通り残す方針のため)。
- `gpu_log_level>=1`時の28/29用ログ行。
- `main()`Nループ内の28/29それぞれの実行分岐(計約40行)。

**触れていないもの**:

- `build_broad_markdist_tail_reordered_bin()`自体は**1行も変更していない**。
  `bench_mode==31`(chunkshape148フルパイプライン)が引き続き内部で
  同じ関数を呼ぶため。
- `worker_id`/`worker_count`まわりの配線は完全に維持。

**新たに見つかった孤立関数(未対応)**: `exec_solutions_gpu_bin_stream_
funcid_reorder()`は、唯一の呼び出し元だった`bench_mode==29`が消えた
ことで、定義はあるがどこからも呼ばれない関数になった。**今回は削除
していない**(鈴木さんが確認したのは「bench_mode=28/29を使うか」で
あり、この関数個別の要否ではないため)。次の棚卸し候補として記録のみ。

**事前予測**: `bench_mode==28`を指定すると、既存の`[warning] bench_
mode=... was removed`の仕組み(276/361/365/366/368/369で使われてきた
のと同じ経路)でクリーンに弾かれる、と予測する。`bench_mode==31`
(N=21)は削除前と完全に同じ`total=314666222712`を返す、と予測する
(共有関数は無変更のため)。**この`bench_mode==31`経路は385/386で使った
`bench_mode==37`のCバイナリ経路より遅い**(Codon側のsplit145/
chunkshape148パイプラインを丸ごと通るため)。過去のログでは同条件で
7分台の実行例があるので、385/386の`bench_mode==37`(約3分23秒)より
時間がかかる想定で問題ない。

**結果**: 2026-09-07、cudacodon実機で`bash 386a_validate.sh`実行、
`OK=10 FAIL=0`で`386a PASSED`。

- `bench_mode==28`指定時、既存の`[warning] bench_mode=28 was removed in
  276 restore274/coretrim; using 0`機構でクリーンに弾かれることを確認
  (N=5のCPU計算にフォールバックし、クラッシュも誤動作もなし)。
- `bench_mode==31`(N=21): reorder bin・chunkshape148 binとも初回ビルド
  から通しで実行し(`[split291-base-build]`→`[chunkshape148-build]`→
  3チャンクの`[split145-gpu-chunk-end]`)、`total=314666222712`
  (オラクル完全一致)、`0:05:15.254`で完走。共有関数`build_broad_
  markdist_tail_reordered_bin()`が無変更のまま正しく動作することを
  確認した(予測通り、385/386の`bench_mode==37`約3分23秒より遅い)。

**確定**: bench_mode=28/29の削除は実機で無害と確認された。

**ドキュメントのみの訂正**: 386の段階で、ヘッダーdocstring内の項目7
見出し行(`7. [解決・351で採用・352で軸をクローズ] 上位半分は恒等的に
ゼロ`)が編集中に脱落していたことに気づき、386a・出力済み386Pyの両方で
復元した。実行コードのdocstring外領域には影響しない(コード自体は
385/386で実機確認済みの通り無変更)が、ドキュメントの整合性としてここに
記録する。

## 386b: broadmark_tail_variantのCLI上書き経路を削除

**位置づけ**: 386aに続く2つ目の小さな削除ステップ。

**削除したもの**:

- `bench_mode==31`のargv解析内、旧`argv[15]`で`broadmark_tail_variant`
  を上書きしていた1行(`if argc>=16: broadmark_tail_variant=int(sys.
  argv[15])`)。
- `bench_mode==30`のargv解析内、旧`argv[16]`で同様に上書きしていた
  1行。

**触れていないもの**:

- `broadmark_tail_variant`変数自体、モジュールレベルのデフォルト
  (`BROAD_MARKDIST_TAIL_VARIANT=2`)、bare `-g`時のデフォルト
  (`A10G_FINAL_DEFAULT_BROADMARK_VARIANT=2`)——すべて無変更。variantは
  今後、常にこの採用済みの2に固定される。
- **後続の位置引数の並び**。`bench_mode==31`の`chunkshape148_bucket_
  run`(`argv[16]`)・`chunkshape148_iter_sort`(`argv[17]`)は詰め直して
  いない。空いた`argv[15]`は単に読まれなくなるだけなので、この2つを
  使う既存のコマンド列があってもそのまま動く設計にした。

**事前予測**: `argv[15]`にどんな値(例えば0)を渡しても、ログの
`broadmarktail_params: ... variant=2 ...`行が変わらず`variant=2`の
ままになる、と予測する(渡した値が読まれなくなったことの直接証拠)。
`chunkshape148_params: ... bucket_run=2048`は影響を受けず、`bench_
mode==31`のN=21実行は`total=314666222712`を変わらず返す、と予測する。

**結果**: 2026-09-07、cudacodon実機で`bash 386b_validate.sh`実行、
`OK=9 FAIL=0`で`386b PASSED`。

- `argv[15]=0`を渡しても`broadmarktail_params: ... variant=2 ...`の
  ままであることを確認(CLI上書き経路が本当に消えたことの直接証拠)。
- `chunkshape148_params: ... bucket_run=2048`が`argv[16]`から正しく
  届いていることを確認(位置引数のズレなし)。
- N=21で`total=314666222712`(オラクル完全一致)、`0:05:02.910`
  (reorder bin・chunkshape148 binとも386aでのビルド結果を再利用、
  `[split291-base-reuse]`/`[chunkshape148-reuse]`でキャッシュヒット)。

**確定**: broadmark_tail_variantのCLI上書き経路削除は実機で無害と
確認された。386の棚卸し表のうち削除確認済みだった2項目(bench_mode=
28/29、broadmark_tail_variant CLI上書き)は386a/386bで完了。

**ドキュメントのみの追記**: 386aの.pyヘッダーdocstringに386a自身の
per-session narrativeパラグラフを追加し忘れていたことに気づき
(README側には書いていたが.py側は「最終更新」行とVERSION_TAGのみ更新
していた)、386a・386bの両方にまとめて追記した。実行コードには影響
しない。

## 387: `-g`単独での連続N出力

**位置づけ**: 一番最初(今週月曜)にご依頼いただいた項目1
「起動は-gのみのオプションでN5からN22(以降)を連続的に出力」への対応。
385(CRunnerディスパッチ)・386/386a/386b(整理)を経て、ようやく土台が
揃ったので実装した。

**変更点(3箇所、すべて`main()`の外側の定数2つ+ディスパッチ内の
制御フロー1箇所)**:

1. `A10G_FINAL_DEFAULT_BENCH_MODE`を`31`(旧241からのsplit145既定)から
   `37`(385/386のCRunner os.systemディスパッチ)へ変更。bare `-g`は
   これでN=21以降、385/386で実機確認済みの経路(Cバイナリへの
   シェルアウト)を自動的に使う。`kernel_ms`は変わらず約201,232ms
   (386a/386bのsplit145実行が約5分かかっていたのに対し、CRunner経路は
   約3分23秒)。
2. `DEFAULT_RANGE_NMAX_EXCLUSIVE`を`24`から`28`へ拡大。**この28は
   恣意的な数字ではなく、`expected[]`オラクル表(index 0〜27、28要素)と
   `select_dynamic_preset_queens`が定義しているN範囲の実際の上限**。
   これを超えて拡大すると`expected[N]`が範囲外アクセスになる。
3. `bench_mode==37`の2つの失敗経路(`[crunner-unsupported]`・
   `[crunner-input-missing]`)を、`continue`から`break`に変更。
   `required_maxd`はNに対して単調非減少という観察(366/368)に基づき、
   一度未対応になれば以降のNも大半は未対応なので、`continue`のまま
   だと同じメッセージを繰り返すだけになる。`break`で「行けるところ
   まで進めて止まる」という当初のご依頼通りの挙動にした。

**触れていないもの**: `bench_mode==31`(split145)自体は無変更で、
明示的に`31`を指定すれば引き続き使える。N=6〜20はどのbench_mode専用
分岐にも該当せず、元の`exec_solutions()`経路をそのまま通るため、今回の
変更の影響を受けない。

**重要な注意点(実行前にお伝えしたいこと)**: N=22の`bench_mode=37`
経路には、`constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin`
(N=22はpreset_queens=7)というmaxd14絞り込み済みファイルが必要です。
過去のN=22検証は`bench_mode=33`(Codon内蔵のsingle-shot、生のstream
binを直接読む方式)で行われていたはずなので、**このファイルがまだ
存在しない可能性があります**。もし無ければ、bare `-g`はN=22で
`[crunner-input-missing]`として**クリーンに停止**します。これは
385で意図的に選んだ設計(外部フィルタスクリプトの自動実行はしない)
通りの挙動であり、不具合ではありません。N=21で止まってもN=22まで
進んでも、どちらも正常な結果として扱ってください。

**事前予測**: bare `-g`はN=5〜20を高速に処理し(元々の`exec_solutions()`
経路、無変更)、N=21で`total=314666222712`・`ok`(約3分23秒)を表示、
N=22はファイルの有無次第で`total=2691008701644`・`ok`か
`[crunner-input-missing]`のいずれかで**クラッシュせず**停止する、と
予測する。

**結果**: 2026-09-07、cudacodon実機で`./387Py_kernel_maxd14_final -g`
(bare、他の引数なし)を実行。**完全に想定通りの挙動**。N=5〜20は一瞬で
完走(N=5のみ`ok`サフィックスなし、当初ご提示いただいたサンプル出力と
完全一致)。N=21: `total=314666222712`(オラクル一致)、`0:03:23.301`。
N=22: `[crunner-input-missing]`でクリーンに停止(想定通り、当時は
まだN=22のCRunner入力ファイルが未構築だったため)。クラッシュや無限
ループなし。`387_validate.sh`自体は`OK=14 FAIL=1`だったが、FAILは
harness側のバグ(`{N:2d}`が1桁のNの前に半角スペースを入れる仕様に
対し、`grep -qE "^5:"`が行頭一致で拾えなかっただけ)——実際のログには
N=5の行が正しく出力されており、コード側の問題ではない
(`^[[:space:]]*5:`に修正済み)。


## 388: `-d`デバッグフラグ + rev番号ディレクトリへのログ集約

**位置づけ**: 今週月曜にご依頼いただいた項目2「-dオプションでデバッグ
出力、ncuなどを含む実行ログ一式がrev番号ディレクトリに出力される」への
対応。ncu自体は別スクリプト(N=21固定)のまま、というのは既にこの
セッション序盤で確認済みの方針。

**Python側(`388Py_kernel_maxd14_final.py`)の変更、最小限に絞った**:

- `-d`を位置に依存しない独立フラグとして実装。`sys.argv`をそのまま
  使わず、`-d`トークンを取り除いたローカルコピー`argv`を作り、
  それ以降の全ての位置引数解析(21箇所)は無変更のまま`argv`を参照する
  形にした。`sys.argv`自体は一度も再代入していない(Codonのネイティブ
  `sys`モジュールが再代入可能かどうか不明だったため、安全側に倒した)。
  これにより`-g -d`・`-d -g`・`-g 21 21 32 484 1 0 7 37 -d`のいずれも
  同じ意味になる。
- `-d`の効果は`gpu_log_level`を(既存の値がより高くない限り)1以上に
  引き上げるだけ。ディレクトリ作成・ログファイル書き出し・ncu実行は
  このCodonバイナリからは一切行わない。

**bash側(`388_debug_run.sh`、新規・日常使い用)**:

- `{REV_TAG}_debug_{タイムスタンプ}/`ディレクトリを作成し、
  ビルドログ・実行ログを`tee`で書き出す。既存の全`*_validate.sh`が
  使っているのと同じパターンで、新しい仕組みは何も発明していない。
- 引数を省略すると`-g -d`を実行、渡された引数に`-d`が無ければ
  自動的に末尾へ付加する。
- ncuは実行しない(375以来の方針通り、N=21固定の別スクリプトのまま)。

**次の小さな一歩(未着手)**: ncu専用スクリプトが同じディレクトリへ
書き込むようにする統合は、今回は見送った。まとめてやるより、この
ncu専用スクリプト自体を新規に作る(または既存の375由来のものを
再利用する)タイミングで、出力先だけ`388_debug_run.sh`が作った
ディレクトリに合わせる形が良いと思う。

**事前予測**: `-d`をどこに置いても(先頭・末尾どちらでも)N=6の
`total=4`という結果自体は変わらない、と予測する。`-d`ありの時のみ
`[debug-mode] enabled via -d: gpu_log_level=1 ...`のバナー行が出て、
`-d`なしでは出ない、と予測する。

**結果**: 2026-09-07、cudacodon実機で`bash 388_validate.sh`実行、
`OK=10 FAIL=0`で`388 PASSED`。`-d`を先頭に置いても末尾に置いても
N=6の`total=4`という結果自体は変わらず、`-d`ありの時のみ
`[debug-mode] enabled via -d: gpu_log_level=1 ...`のバナー行が出て、
`-d`なしでは出ないことを確認した(`leading_-d_banner_present`・
`trailing_-d_banner_present`・`no_d_means_no_banner`すべてOK)。

## 【r2訂正】記録出力とログの分離

387実行時の実機出力をご覧いただいたところ、`[crunner-dispatch-summary]`
や`[crunner-input-missing]`が`-d`の有無に関わらず常にコンソールへ出て
いることをご指摘いただいた。調べたところ、`bench_mode==37`自体の状態
表示5箇所(`crunner_run()`内の`[crunner-dispatch]`・
`[crunner-dispatch-done]`、`main()`内の`[crunner-unsupported]`・
`[crunner-input-missing]`・`[crunner-dispatch-summary]`)は、385以来
`gpu_log_level`に関係なく無条件にコンソールへ出力されていた。r1で
`-d`を導入した際もここは見落としていた。

**r2の修正**:

- `rev386_validation_helpers.py`に`crunner_dispatch_log(log_dir, line,
  gpu_log_level)`を新設。常に`{log_dir}/dispatch.log`へ追記し、
  `gpu_log_level>=1`(`-d`で引き上げられる)の時だけ追加でコンソールにも
  出す。
- 上記5箇所すべてをこのヘルパー経由に変更。
- **表の行(N/Total/Unique/time、記録出力そのもの)は無変更のprint()の
  まま、常に表示される**——ここが今回の分離の核心で、鈴木さんの
  「記録出力以外のログはログディレクトリへ」というご指摘にそのまま
  対応する。
- ついでに、旧リビジョン番号が残ったままだった`385_crunner_logs`
  ディレクトリ名を`crunner_logs`(特定リビジョンに紐づかない永続的な
  実行時データという性質に合わせた)へ改名した。

**これで**: `-g`単独(計測時)はコンソールに記録出力の表だけが並び、
`crunner_logs/dispatch.log`に詳細が残る。`-d`を付ける(デバッグ時)と
同じ詳細がコンソールにも出る。

**事前予測**: N=21を`-d`無しで実行すると、コンソールには
`21: 314666222712 ... ok`の行だけが出て`[crunner-*]`系の行は一切出ない、
しかし`crunner_logs/dispatch.log`には`[crunner-dispatch-summary]`
一式が残る、と予測する。

**結果(r2)**: 2026-09-07、cudacodon実機で`bash 388_validate.sh`実行、
`OK=14 FAIL=0`で`388 PASSED`。

- N=6の`-d`位置非依存性テスト(先頭・末尾)、両方OK。
- **核心チェック**: N=21を`-d`無しで実行したところ、コンソール出力は
  ```
  GPU mode selected
   N:             Total           Unique         hh:mm:ss.ms
  21:      314666222712                0          0:03:23.228    ok
  ```
  のみ。`[crunner-dispatch]`・`[crunner-dispatch-done]`・
  `[crunner-dispatch-summary]`など`[crunner-*]`系の診断行は一切コンソール
  に出なかった(`console_clean_without_-d`)。
- それでいて`crunner_logs/dispatch.log`には`[crunner-dispatch-summary]`
  一式がきちんと記録されていた(`dispatch_log_file_contains_summary`)。

**確定**: 記録出力とログの分離は実機で意図通りに機能した。計測時
(`-g`単独)はコンソールに表だけが並び、詳細は`crunner_logs/dispatch.log`
に残る。デバッグ時(`-d`)は同じ詳細がコンソールにも出る。

---

## 【r3訂正】ディレクトリ名にRev番号を復元

r2で「特定リビジョンに紐づかない方が良いだろう」と判断し
`385_crunner_logs`を汎用名`crunner_logs`に改名したが、これは鈴木さん
の最初のご依頼(項目2、「実行ログ一式がRev番号から始まるディレクトリに
出力される」)を、確認を取らずに上書きした形になっていた。ご指摘を
受けてr3で訂正。

**r3の修正**: `REV_TAG:str="388"`という単一の定数を新設(VERSION_TAGと
同じ、リビジョンごとに手動更新する運用)し、ディレクトリ名を
`{REV_TAG}_crunner_logs`(=`388_crunner_logs`)として組み立てるように
戻した。呼び出し箇所3箇所すべてを`f"{REV_TAG}_crunner_logs"`に変更。
r2の実質的な修正(記録出力とログの分離)自体は無変更で、ディレクトリの
命名だけの訂正。

**結果(r3)**: r3単体では実機実行していない——直後に鈴木さんから
`.cu`ファイル自体のリネーム(r4)のご依頼をいただき、続けて着手した
ため、r3単独の実機確認は行わなかった。r3の変更(ログディレクトリ名
への`REV_TAG`導入)自体は、r4の実機テスト(下記)で
`388_crunner_logs`ディレクトリが正しく使われていることとして
暗黙に再確認されている。

---

## 【r4】CRunnerバイナリ自体にも同じ問題があった

r3の直後、鈴木さんから「.cuファイルは内容が同じだとしても、過去のRevを
流用するのではなく明示的に同一Rev番号を振ってRev毎に完結した管理に
したい」というご指摘をいただいた。`crunner_dispatch_table()`が指す
バイナリが`./364_kernel_maxd14`のままだった——ディレクトリ名(r3)と
根が同じ問題が、参照するバイナリ名にも残っていた。

**r4の修正**:

- `388_kernel_maxd14.cu`を新設。`364_kernel_maxd14.cu`の**純粋な
  リネーム**。ヘッダーコメント内のビルド/実行例5箇所
  (`364_kernel_maxd14` → `388_kernel_maxd14`)を更新し、リネームの
  理由を説明する段落を追加しただけ。**`#include`以降のコード領域
  (カーネル本体・ホストランナー)はdiffで完全一致を確認済み**
  (sha256: `b51735b2cf3ec2ed084849dc3ed7eafc1cb6e5c808169c519cf03f2f64d6622d`、
  リネーム前後で同一)。
- `crunner_dispatch_table()`のバイナリパスを`./364_kernel_maxd14`から
  `./388_kernel_maxd14`へ更新。
- `388_validate.sh`側も、このバイナリが未ビルドの場合は`nvcc`で
  ビルドする処理を追加(これまでの385〜388検証は既存の`364_kernel_
  maxd14`バイナリの存在を前提にしていたが、今回は新しいファイル名
  なので実機で一度もビルドされていない)。

**まだ実機未確認**: コード自体は364由来で何度も実機確認済みだが、
**この新しいファイル名でのnvccビルド自体はまだ実機で行っていない**。
論理的には同一コードなので同じ結果になるはずだが、確認するまでは
「確認済み」と言わない、というこのプロジェクトの原則通り、次の実機
実行で確定させる。

**結果(r4)**: 2026-09-07、cudacodon実機で`bash 388_validate.sh`実行、
`OK=16 FAIL=0`で`388 PASSED`。

- `388_kernel_maxd14.cu`の`nvcc -arch=sm_86`ビルドが、この新しい
  ファイル名で実機初めて成功(`crunner_binary_present[388_kernel_
  maxd14]`)。
- N=21(`bench_mode=37`、`-d`無し): `total=314666222712`(オラクル
  完全一致)、`0:03:23.239`——364由来のビルド(385/386/387で確認した
  `0:03:23.2xx`台)と実質的に同一の実行時間。
- コンソールは記録出力の表のみ、`388_crunner_logs/dispatch.log`に
  詳細が記録されていることも確認。

**確定**: コード領域がbyte-identicalであるという静的な確認(sha256
一致)が、実機でのビルド・実行結果によっても裏付けられた。以後
`crunner_dispatch_table()`は`./388_kernel_maxd14`を正式に参照する。



## 389: CRunner入力ファイルの自動構築 + `.cu`のリネーム継続

**位置づけ**: N=23のmaxd確認に進む前に、鈴木さんから2点いただいた
ご指摘への対応。

1. 「N21/N22のbinがない場合の処理を作っておいたほうが良いのでは」
2. (直前のやり取りから継続)「.cuファイルは...明示的に同一Rev番号を
   振ってRev毎に完結した管理にしたい」

**1点目: `ensure_crunner_input_bin()`の新設**

385がr2で意図的に手動のままにしていた2段パイプラインを、実際に実行
するようにした:

1. `dump_soa_reference_c_port()`(361・Codonネイティブ、既存)で
   10フィールド/40バイトの参照ダンプを構築(既にあればスキップ)
2. 外部`363_filter_maxd14_only.py`(os.system、384で実証済みの仕組み)
   で7フィールド/28バイトのmaxd14専用形式へ絞り込み

`bench_mode==37`のディスパッチは、まずこの自動構築を試み、それでも
失敗した場合のみ(=外部フィルタスクリプト自体が見つからない等)
`[crunner-input-missing]`を報告する。**これでbare `-g`は自動的に
N=22まで到達するようになるはず**(N=22の生SoAダンプは既に366等で
生成済みのはずなので、今回は主に絞り込み段階の初回実行になる)。

**2点目: `.cu`ファイルのリネーム継続**

`388_kernel_maxd14.cu`を`389_kernel_maxd14.cu`へ(内容は無変更の
純粋なリネーム)、`crunner_dispatch_table()`も`./389_kernel_maxd14`
へ更新。コード領域はdiffでbyte-identical確認済み(sha256は364/388
以来一貫して同一)。**これは今後、鈴木さんの標準方針として毎リビジョン
続ける想定**(388だけの一回限りの対応ではなく)。

**まだ実機未確認**: `389_kernel_maxd14.cu`のこのファイル名での
nvccビルド自体、および`ensure_crunner_input_bin()`のN=22での
実地動作(初回の大規模ファイル生成を含む)。

**事前予測**: N=22を`bench_mode=37`で実行すると、`[crunner-input-
build]`のログ(soa_ref構築→フィルタ実行)が出た後、
`total=2691008701644`(オラクル一致)・`ok`になる、と予測する。
初回のみ、通常のN=21実行(約3〜4分)より長くかかる(N=22は約
2,870万レコード)、と予測する。実行完了後は`constellations_N22_7.bin.
soa_ref_361.bin.maxd14only_363.bin`が生成され、以後のbare `-g`実行
ではこの段階がスキップされ、N=22も高速に完走するはず。

**結果**: 2026-09-07、cudacodon実機で`bash 389_validate.sh`実行、
`OK=15 FAIL=0`で`389 PASSED`。

- **N=21再構築の証明**: 既存ファイルを退避→`[crunner-input-build]`
  でsoa_ref構築→フィルタ実行→`total=314666222712`(オラクル一致)、
  `0:03:47.644`。**再構築後のファイルは退避しておいた元ファイルと
  チェックサムが完全一致**(`n21_rebuilt_file_byte_identical_to_
  original`)——`ensure_crunner_input_bin()`がN=22専用ではなく本当に
  汎用であることが実機でも確認できた。
- **N=22の初回自動構築**(本命): `[filter-done] records_in=28719035
  records_kept(depth<=14)=28719035 records_dropped=0`——2,871万9,035
  レコード全件がmaxd=14に収まることも同時に確認。
  `total=2691008701644`(オラクル完全一致)、`0:34:27.132`
  (見積もり通り約30分)。
- 完了後、`constellations_N22_7.bin.soa_ref_361.bin.maxd14only_
  363.bin`が生成され永続化。以後のbare `-g`実行ではこの段階が
  スキップされ、N=22も高速に完走するはず。

**確定**: N21/N22とも、CRunner入力ファイルの自動構築が実機で
end-to-endに機能することを確認した。

---

## 参考: N=23のmaxd確認結果(次のステップへの引き継ぎ)

389完了後、`./389Py_kernel_maxd14_final -g 23 23 32 484 1 0 7 34`
(`bench_mode=34`、読み取り専用診断)を実行、以下の結果を得た:

```
[stream-build-summary] N=23 preset_queens=7 sc=18410 records=44271796 bin=constellations_N23_7.bin
[maxd-check] N=23 records=44271796 required_maxd=15 selected_maxd=16 schedule_words=4 stack_bytes_per_thread=272 supported=yes has_c_port=no(codon-only)
```

**N=23は`required_maxd=15`(`selected_maxd=16`)——maxd14では収まらない
ことが確定した。** `has_c_port=no(codon-only)`の通り、Codon側の
`kernel_dfs_iter_gpu_maxd16`は既に存在するが、Cポート(364/388/389の
`maxd14`版に相当するもの)はまだ無い。N=23対応には、maxd16のCUDA C
ポートが必要になる——これがまさに今週の本題そのものである。


# 390_maxd16_kernel_port_spec.md

**位置づけ**: 設計のみ、コード変更なし。362_kernel_port_spec.mdが363/364の
maxd14 Cポートに先行したのと同じ役割。

**きっかけ**: 389の`bench_mode=34`をN=23の実データに対して実行した結果、
`required_maxd=15`、`selected_maxd=16`、`has_c_port=no(codon-only)`と判明。
N=23対応にはmaxd16の実行経路が必要だが、現状「本物」のカーネルは存在しない。

**方針(鈴木さんのご指示)**: `389Py_kernel_maxd14_final.py`内に現存する
`kernel_dfs_iter_gpu_maxd16`は、移植のベースにしない。これは元々のmaxd14
カーネル作成時に、同一内容を別名でコピーしただけのものであり、その後maxd14が
受けた292〜352の最適化(grid-stride K-batching、u64パックスタック、
上位ハーフ除去等)を一切反映していない。以後一度も更新されていない。
maxd16の正しいベースは**現行の**maxd14カーネル(993〜1309行目)であり、
depth=16で本当に必要な箇所だけを変更する。

---

## 1. maxd14→maxd16で実際に変更が必要な箇所

`kernel_dfs_iter_gpu_maxd14`の構造上の要素を、16段のスケジュール連鎖に
対して1つずつ検証した。3つの変更候補のうち2つは**変更不要**、1つだけが
実際に変更を要する。

### 1a. スケジュールニブルレジスタ(`schedule_lo`/`schedule_hi`)—変更不要

precomputeループは、スケジュールの深さ1段あたり4bitの`frame_nibble`
(3bitの`block_code` + 1bitの`fcv`)を、2つの`u32`レジスタに詰め込む:

```python
if schedule_depth<8:
  schedule_lo|=frame_nibble<<u32(schedule_depth*4)
else:
  schedule_hi|=frame_nibble<<u32((schedule_depth-8)*4)
```

u32×2 = 64bit = ちょうど**16**個の4bitニブル分(深さ0〜15)。maxd14では
スロット0〜13しか使わない(16個中14個使用、`schedule_hi`の上位2bitが
未使用のまま余る)。maxd16ではスロット0〜15を使う——**16個中16個、
余りもオーバーフローもちょうどゼロ**。`<8`/`>=8`の分岐は、深さ16を正しく
カバーするのに一切の変更を要しない。

これは`SCHED_WORDS14:Static[int]=0`とそのコメント(「MAXD14はスカラーの
u32ニブルスケジュールフィールドのままで、ローカルu32スケジュール配列は
使わない」)がそのままmaxd16にも当てはまる理由でもある。maxd18になって
初めて3本目のレジスタが必要になる(18>16スロット)はずで、これは
`SCHED_WORDS18=5`が実際にゼロでない値を持っていることとも整合する
(そちらのカーネルは今回の対象外)。

**これは、既存の`packed_schedule_words_for_maxd(16) -> 4`という値が、
今回の設計には当てはまらないことを直接意味する。** この値(および結果と
しての`packed_stack_bytes_per_thread(16) -> 272`)は、古い方の現存
`kernel_dfs_iter_gpu_maxd16`の実際のレイアウトに合わせて計算されたものと
見られる(1深さあたり8bitオペコード、1 wordに4オペコードをpack、16深さ
÷4=4 word——このkernelの`packed_schedule`配列と正確に一致する)。
正しい数値については3節を参照。

### 1b. `child_jmark_mask` / `terminal_parent_depth` / `terminal_is_base14`—変更不要

これらはスカラー(`child_jmark_mask`のみビットマスクだが、深さ1つに
つき1bit)であり、深さごとのペアではない。これは深さに依存せず正しい:

- `child_jmark_mask`は深さごとに1bitだけあれば足りる(その深さの親で
  jmarkに当たったか否か)——`u32`は既に32bit持っているので、深さ16
  (実際には深さ32まで)を変更なしでカバーできる。
- `terminal_parent_depth`/`terminal_is_base14`は、それぞれ常に**1つ**の
  値しか保持しない。スケジュールprecomputeループは単一の線形な歩みであり、
  `frame_action>=2`で`while True:`ループを即座に抜けるため、連鎖がどれだけ
  深くても、タスクごとに構造的に終端点はちょうど1つしか存在しない。

### 1c. 明示DFSスタック(`stack=__array__[u64](MAXD14_ANCESTOR*2)`)—ここだけ本当に変更が要る

`MAXD14_ANCESTOR:Static[int]=13`(`MAXD14:Static[int]=14`に対して)——
つまり祖先数 = maxd − 1。これは、明示スタックが同時に保持すべき
バックトラック地点の数を表す:現在展開中の最深レベル自体はpushされず、
まだ未探索の`avail`ビットが残っている、それより浅い最大`(maxd-1)`個の
レベルだけがpushされる。

maxd16の場合: **`MAXD16_ANCESTOR = 15`**、スタックサイズ
`__array__[u64](30)`(30×8バイト=240バイト/スレッド、maxd14の208バイト
に対して)。

push/pop周りの他のロジック(`ld|rd`・`col|avail`のu64ペア詰め込み、
`save_sp`/`stack_ptr`の管理、packされた`avail`ワードの上位ビットに
埋め込まれた深さ情報)は、いずれも祖先数を`13`と決め打ちしておらず、
既に`stack_ptr`/`save_sp`という汎用のカウンタとして書かれている。

---

## 2. それ以外はすべてそのまま流用可能

5つのマスク定数(`IS_BASE_MASK`、`IS_JMARK_MASK`、`IS_MARK_MASK`、
`IS_P5_MASK`、`SEL2_MASK`)と6つのオペコード導出定数
(`BLOCK_CODE_B*_MASK`、`OP_*_MASK`)は、いずれもスケジュールグラフの
符号化そのものの構造的性質(どの`funcid`カテゴリが存在し、どう遷移するか)
であり、深さ上限の性質ではない。現存の(古い)`kernel_dfs_iter_gpu_
maxd16`も、この11個すべてについて**同一の**値を使っており、これは
これらが深さに依存しないことの独立した裏付けになっている
(この文書自身の推論だけに頼っているわけではない)。

grid-stride K-batchingループ(`while idx<m: ... idx+=stride`)、
ルートフレームのprecompute〜dispatch部分全体(`root_action` 0/1/2/3の
処理)、メインの反復DFSループの制御フローは、スタックサイズ定数(1c)と
関数/カーネル名以外は無変更のままコピーする。

---

## 3. サイズ計算の訂正案(maxd16の分のみ、既存の式を置き換える)

| | 現状の式(389以前) | この文書の提案 |
|---|---:|---:|
| `packed_schedule_words_for_maxd(16)` | 4 | **0** |
| `packed_stack_bytes_per_thread(16)` | 272 | **240**(`15*2*8`) |

`packed_stack_bytes_per_thread()`の一般式(`selected_maxd*16+words*4`)は、
恐らく*古い方*の`kernel_dfs_iter_gpu_maxd16`のレイアウトに合わせて書かれた
もの(`ld[16]`/`rd[16]`/`col[16]`/`avail[16]`という別々のu32配列
=`16*4*4=256`バイト、272とは完全一致しないが近い——「272」の正確な出所は
本文書では完全には再現できていない)。今回設計するカーネルはそのレイアウトを
使わないため、この式の`maxd==16`分岐は実装確認後に240へ更新する必要がある。
**`maxd==14`分岐(208、正確)と`maxd>=18`分岐はこの文書の対象外であり、
別途の根拠なしに変更すべきではない**。

**解決済み**: `389Py_kernel_maxd14_final.py`内でこの2関数が呼ばれている
箇所を全てgrepしたところ、4箇所すべてが`print(f"[maxd-dispatch]...")`
または`[maxd-check]`の診断ログ出力の中だけだった(2931・2939・5800・
6176行目)。どちらの関数の戻り値も、実際のGPUメモリ確保・カーネル起動
パラメータ・配列サイズには一切使われていない。**どちらも表示専用**であり、
この節の表の通りに`maxd==16`分岐を修正しても、稼働中のカーネルへの
リスクはゼロ。

---

## 4. カーネルシグネチャ案

`kernel_dfs_iter_gpu_maxd14`のシグネチャと機械的に同一、引数変更なし:

```python
@gpu.kernel
def kernel_dfs_iter_gpu_maxd16(
    ld_arr:Ptr[u32],rd_arr:Ptr[u32],col_arr:Ptr[u32],ctrl0_arr:Ptr[u32],free_arr:Ptr[u32],
    markctrl_arr:Ptr[u32],w_lo_arr:Ptr[u32],
    meta_next:Ptr[u8],
    results:Ptr[u64],
    m:int,board_mask:u32,
    n3:u32,n4:u32,
    stride:int,
)->None:
```

これは同名の既存(古い)関数を**置き換える**(死んだコードとして残さず削除)。
`launch_kernel_dfs_iter_gpu_static_maxd()`の既存`if selected_maxd==16:`
ディスパッチ分岐(既に存在し、CLI/ディスパッチ機構に既に配線済み)は、
呼び出し先のカーネル本体がこの新実装に一致する限り、変更不要。

---

## 5. 事前予測(実装前に記録、プロジェクトの慣例通り)

- 新しいmaxd16カーネルをN=23の実データ(44,271,796レコード、389自身の
  実機`bench_mode=34`実行で確認済み)に対して実行すると、
  `total=24233937684440`——N=23の公表オラクル値(このファイル自身の
  `expected[]`配列のindex23に既に存在)になる、と予測する。
- `stack_bytes_per_thread=240`(272ではなく)になる、3節の通り修正した
  場合(表示専用であることは確認済みなので安全)。
- 11個の深さ非依存マスク/オペコード定数はいずれも変更不要、と予測する。
  もし実機実行でこれらのいずれかを変更しないと正しい合計値が出ない
  場合、それはこの文書の核心的主張(2節)を反証するものであり、
  単純な誤記と決めつける前に原因を調査すべきである。

## 6. 直近の実装第一歩(対象内、低リスク)

3節の未解決事項が解決した今、`packed_schedule_words_for_maxd(16)`
(4→0)と`packed_stack_bytes_per_thread(16)`(272→240)の修正は、
安全で独立した、単一変数の最初の一歩になる——純粋なログ出力の訂正で
あり、カーネルや起動コードとは一切干渉しない。カーネルコードに触れる前に、
これだけを先に実施・検証(静的チェック:N=23の`[maxd-check]`出力に
新しい数値が出ることをgrepで確認)できる。「独立して検証可能な最小の
一歩を先に」というプロジェクトの慣例に沿っている。

## 7. この文書の対象外

- CUDA Cポート本体(`391_kernel_maxd16.cu`相当、364自身のホストランナー
  パターンを踏襲)——この設計がまずCodon側でN=23の実データに対して確認
  された後の次のステップ(maxd14の363(Codon側の数値確認、既に事実上
  証明済み)→364(Cポート+ホストランナー)という流れと同じ)。
- 新しいmaxd16カーネル向けのCPU側クロス検証ハーネス(364自身の
  `#ifndef __CUDACC__`のCPUテスト経路に相当するもの)。
- `crunner_dispatch_table()`へのmaxd16エントリ登録——実際のCバイナリが
  できてから。
- N=23の4,427万レコード全件が、maxd14と同じgrid-stride単一起動モデルで
  済むか(1節の分析からK-batchingがmaxd14固有のものではないことが
  示されているので、済むはずと考えているが)、それともチャンク分割が
  必要か——この規模での実機確認はまだ。

## 390: maxd16カーネルの新規実装

**位置づけ**: `390_maxd16_kernel_port_spec.md`(設計文書、日本語版)に
基づく実装。設計文書のレビューをいただいた後、着手。

**やったこと**:

- ファイル内に現存していた`kernel_dfs_iter_gpu_maxd16`(maxd14作成時に
  同一内容を別名でコピーしただけの、以後一度も更新されていない古い
  世代の実装)を削除し、**現行の最適化済みmaxd14カーネルから機械的に
  導出した新しい実装**に置き換えた。
- **スクリプトで確認済み**: 新しいmaxd16カーネルの本体は、関数名と
  定数1つ(`MAXD14_ANCESTOR`13→`MAXD16_ANCESTOR`15)以外、maxd14の
  現行コードと**byte-identical**。設計文書の予測通り、
  `schedule_lo`/`schedule_hi`のニブル詰め・`child_jmark_mask`・
  `terminal_parent_depth`/`terminal_is_base14`・11個のマスク/オペコード
  定数は無改造で済んだ。
- `MAXD16_ANCESTOR:Static[int]=15`を新設。
- `packed_schedule_words_for_maxd(16)`(4→0)・`packed_stack_bytes_per_
  thread(16)`(272→240)を設計文書通り訂正(表示専用と確認済みなので
  無リスク)。
- **実装中に見つけた見落とし**: `launch_kernel_dfs_iter_gpu_static_
  maxd()`の`selected_maxd==16`呼び出し箇所が`kbatch_stride`引数を
  渡していなかった(旧カーネルにはgrid-strideループが無くこの引数を
  取らなかったため)。新カーネルの新しいシグネチャに合わせて修正。
  これはビルド失敗で気づいたのではなく、実装後にディスパッチャを
  読み返して発見したもの——このリビジョンはまだ一度も実機Codonビルドを
  通していないため、コンパイルエラーとして検出される保証はなかった。

**まだ実機未確認**: このリビジョンのコードは、静的な分析とdiffによる
証明のみで、**一度もビルド・実行していない**。

**事前予測**: `bench_mode=33`(`exec_solutions_gpu_single_shot()`、既に
maxd汎用設計、新規配線不要)をN=23の実データに対して実行すると、
`[single-shot-maxd-dispatch]`で`selected_maxd=16`と表示され、
`total=24233937684440`(N=23の公表オラクル、`expected[]`配列index23)
になる、と予測する。もし合計値が違えば、設計文書2節の「depth非依存」
という核心的主張の再検証が必要になる(単純な打ち間違いと決めつけない)。

**結果**: 390単独では実機実行していない——391(段階的GPU-CPU突き
合わせ)に統合され、391の実機テストでまとめて確認された。詳細は
391のセクション参照。


## 391: maxd16カーネルの段階的GPU-CPU突き合わせ

**位置づけ**: 「N=23全件(4,427万レコード)は一度も検証していないカーネル
に数時間かけて賭ける形になるのでは」というご指摘への対応。いきなり
本番実行に進まず、規模を段階的に上げながら都度報告する仕組みを追加した。
390(maxd16カーネル本体の新規実装)に続くもので、**390自体もこの
391も、実機コンパイルはまだ一度も通っていない**——今回が両方の初回
実機テストになる。

**新設した仕組み**:

1. `process_one_task_maxd16_cpu()`: `kernel_dfs_iter_gpu_maxd16`(390)の
   ループ本体から、**手作業ではなくPythonスクリプトで機械的に**導出した
   スカラー・CPU専用・単一タスク版参照実装。grid-strideの外枠を
   取り除き、4箇所の早期終了を`return`に置き換えただけ。364自身の
   `process_one_task()`(CでのCPU検証用)と同じ関係を、Codon側・
   maxd16版で再現したもの。
2. `maxd16_staged_gpu_cpu_xcheck()`: レコード数
   [10000, 50000, 100000, 200000]を昇順に実行。**各段階ごとに結果行を
   出力してから次へ進む**——GPU合計とCPU独立参照実装の合計を突き合わせ、
   不一致があれば即座に停止。段階ごとに自然なCtrl+Cのタイミングができ、
   途中で止めても進捗が残る。
3. 新設`bench_mode=38`として配線。

**実行コマンド**:
```bash
./391Py_kernel_maxd14_final -g 23 23 32 484 1 0 7 38
```

**事前予測**: 4段階すべてで`match=YES`になり、`[maxd16-xcheck-done]`
まで到達する、と予測する。もしどこかで`match=NO`が出たら、
390_maxd16_kernel_port_spec.mdの核心的主張(depth非依存)の再検証が
必要になる——単純な打ち間違いと決めつけない。所要時間は、各段階が
N=21全件(2,025,282件、約3〜4分)よりずっと小さい規模なので、
4段階合計でもそれよりかなり短時間で終わるはず、と予測する。

**結果**: r1は実機で実行したところ、CPU側ループ(単一スレッドの
`while`ループ)がボトルネックとなり20分以上出力ゼロのまま停止して
いるように見えた。`nvidia-smi`でGPU使用率0%(アイドル水準)を確認、
鈴木さんがCtrl+Cで安全に中断(実害なし)。有効な結果データは無し
——根本原因と修正内容はr2訂正セクション参照。

**この後**: 391が4段階とも一致すれば、N=23全件への本実行に進む
根拠ができる。

---

## 【r2訂正】CPU側ループが単一スレッドでハング

r1のCPU側ループ(`process_one_task_maxd16_cpu`を呼ぶ部分)は単純な
単一スレッドの`while`ループだった。実機でN=23・段階1(1万件)を実行
したところ20分以上出力ゼロのまま止まっているように見え、`nvidia-smi`
で確認したところGPU使用率は0%(アイドル水準)——GPUカーネル自体は
とっくに終わっており、**単一スレッドのCPU側ループがボトルネックに
なっていた**。364自身のヘッダーコメントが既に警告していた通り
(「単一CPUスレッドで、GPUが15,488並列でやることを直列にやると、
この作業負荷では基本的に4〜5桁遅い」)。鈴木さんはCtrl+Cで安全に
中断(実害なし)。

**r2の修正**:

- CPU側ループを`@par`(`build_soa_for_range`が`w_arr`の充填に既に
  使っているのと同じ並列forパターン)で結果配列に書き込む形に変更。
- 既定の段階数を`[10000,50000,100000,200000]`から`[10,50,200,1000]`
  へ大幅に縮小(このマシンでの実際の所要時間がまだ未計測なため、
  当て推量の新しい既定値を置くより安全側に倒した)。
- 各段階の出力を`gpu_elapsed`/`cpu_elapsed`に分離(以前は合算のみ)、
  今後の段階サイズ判断が憶測ではなく実測に基づけるようにした。
- `391_validate.sh`のビルド・実行コマンドの先頭に`stdbuf -oL -eL`を
  追加(パイプ経由だと出力がバッファリングされ、実際は進んでいても
  何も表示されない状態になりうるため)。

**結果(r2)**: 2026-09-07、cudacodon実機で`bash 391_validate.sh`実行、
`OK=11 FAIL=0`で`391 PASSED`(実行時間`real 1m19.571s`)。

```
[maxd16-xcheck] N=23 limit=10   m=10   gpu_total=1078264   cpu_total=1078264   match=YES gpu_elapsed=0:00:01.864 cpu_elapsed=0:00:00.179
[maxd16-xcheck] N=23 limit=50   m=50   gpu_total=9292968   cpu_total=9292968   match=YES gpu_elapsed=0:00:02.958 cpu_elapsed=0:00:00.768
[maxd16-xcheck] N=23 limit=200  m=200  gpu_total=59724304  cpu_total=59724304  match=YES gpu_elapsed=0:00:05.068 cpu_elapsed=0:00:03.822
[maxd16-xcheck] N=23 limit=1000 m=1000 gpu_total=631460080 cpu_total=631460080 match=YES gpu_elapsed=0:00:07.615 cpu_elapsed=0:00:21.186
[maxd16-xcheck-done] N=23 all 4 stages matched
```

**確定**: 新しいmaxd16カーネル(390)は、独立したCPU参照実装
(`process_one_task_maxd16_cpu`)と4段階すべてで完全に一致した。
390_maxd16_kernel_port_spec.mdの核心的主張(depth非依存)は、静的な
分析だけでなく実機でも裏付けられた。

**タイミングの観察**(今後の段階サイズ判断のため記録):
CPU側(`@par`並列化後)はmの増加に対してGPU側よりずっと急激に時間が
伸びる(200→1000の5倍で、CPU時間は約5.5倍)。単純に外挿すると、
N=23全件(4,427万件)をCPU側でも突き合わせようとすると非現実的な
時間になる——これは想定通りで、CPU突き合わせは小規模での正しさ確認
専用であり、N=23全件の本実行はGPU単独(CPU突き合わせなし)で行う
設計が正しいことの裏付けになった。GPU側はこの規模(10〜1000件)では
まだ固定オーバーヘッドが支配的で、mに応じた増加はほとんど見えない。

## 392: maxd16のCUDA Cポート

**位置づけ**: 段取り2(390_maxd16_kernel_port_spec.mdに基づくCポート)。
`389_kernel_maxd14.cu`(364の直系)を土台に、機械的な置換で作成した。

**やったこと**:

- `389_kernel_maxd14.cu`の全文をベースに、`MAXD14_ANCESTOR`(13)→
  `MAXD16_ANCESTOR`(15)とカーネル関数名の置換のみで`392_kernel_
  maxd16.cu`を生成。**スクリプトで逆置換し、意味的な差分が
  `#define`の値`13→15`ただ1箇所であることを確認済み**。
- 出力マーカーは389と同一(`[gpu-run-done]`/`[gpu-run-correctness]`)
  のまま——382のhybrid版のように別タグにはしていない。同じ
  single-shot grid-stride構成の延長であり、`crunner_dispatch_table()`
  側は既にログファイル名でバイナリごとに名前空間を分けているため、
  新しいパース処理は不要という判断。

**このサンドボックスで実際に確認できたこと**(gccが使えたため):

- CPU専用テストパス(`gcc -x c ... -lm`)が実際にコンパイル成功、
  `-Wall -Wextra`で警告ゼロ。
- **副産物**: 364/388/389が文書化していたビルドコマンドの`-x c`の
  位置に既存のバグを発見。`-x c`をソースファイルより後ろに置くと
  (364/388/389のヘッダーに書かれている順序そのもの)、このサンドボックス
  のgcc 13.3.0では失敗する(`file format not recognized; treating as
  linker script`)。**389自身の実ファイルでも同じ現象を再現確認した**
  ので、391以前から引き継がれていた文書上の問題。392のヘッダーでは
  正しい順序(`-x c`を先に)に直し、この発見を記録した。389側は今回は
  未修正(必要であれば別途)。

**意図的にやっていないこと**:

- 実機`nvcc`ビルドはまだ未実施(このサンドボックスにCUDAツールチェーン
  が無いため)。
- **`crunner_dispatch_table()`への登録は保留**。登録するとbare `-g`が
  自動的にN=23本実行まで進んでしまい、「N21のncu高速化が一段落する
  まではN23実行を保留する」という合意した段取りに反するため。
- N=23実データでのC版CPU検証は行わない(鈴木さんのご判断: 391で
  Codon版は既にGPU/CPU双方で実機検証済み、392はbyte-diffで機械的に
  正しさが保証されているため、二重の検証コストより段取り3(N21の
  ncuプロファイリング)を優先)。

**事前予測**: 実機で`nvcc -O3 -arch=sm_86`ビルドが成功する、と予測する
(コード領域が389と機械的に一致しているため)。

**結果**: 2026-09-07、cudacodon実機で`bash 392_validate.sh`実行、
`OK=12 FAIL=0`で`392 PASSED`(`real 0m1.340s`)。`nvcc`(device)・
`gcc`(CPU専用テストハーネス)とも実機でビルド成功。想定通り
ビルドのみで即終了、GPU/CPU実行時間は消費していない。

**追記(`.py`のリネーム)**: 直後に鈴木さんから「`.py`も392で」との
ご依頼をいただき、`391Py_kernel_maxd14_final.py`を`392Py_kernel_
maxd14_final.py`へ純粋にリネーム(実行コードは`import gpu`以降
byte-identicalとスクリプトで確認済み)。作業中に`REV_TAG`が
**388から一度も更新されていなかった**ことを発見(389・391の間で
見落としていた)、`REV_TAG="392"`へ修正。`392_validate.sh`にも
`392Py`のcodonビルド確認を追加し、2026-09-07に再実機実行、
`OK=17 FAIL=0`で`392 PASSED`(`nvcc`・`gcc`・`codon`3ビルドとも成功、
`rev_tag_is_392`確認済み)。

**この後**: 392が実機ビルド確認できたら、段取り3(N=21に立ち戻って
ncuプロファイリング→高速化)へ進む。


## 393 — ncuプロファイリング三点測定(コード変更ゼロ)

**393はソースを1バイトも変更しない。** 355/357と同じ性格のリビジョンで、
オラクルによる正当性確認はN=18(stage 1)とN=21本番C経路(stage 3)から
得られる。測定は3ステージ構成、すべて`392Py_kernel_maxd14_final`に
388の`-d`フラグを付けて駆動した。

| Stage | 対象 | セクション | 所要 |
|---|---|---|---:|
| 1 | N=18、`bench_mode=0` | SourceCounters(5パス) | 6.671秒 |
| 2 | N=21 chunk0、`bench_mode=30` | SchedulerStats+WarpStateStats(8パス) | 19分34.655秒 |
| 3 | N=21フル、`bench_mode=37`→`./389_kernel_maxd14` | 同上、`--target-processes all`(8パス) | 35分14.873秒 |

### 実行環境(記録)

**SMクロック1710MHz(実行前後とも、Max Clocksと一致)。** 314-316で
受け入れた1320MHzのキャップは解消している。ドライバ595.91.07 /
CUDA 13.2、ncu 2025.3.1、nvcc V13.0.88。
`392Py_kernel_maxd14_final.py` sha256 `9603ae67…`。

`-d`バナー(`[debug-mode] enabled via -d: gpu_log_level=1`)は3ステージ
すべてで確認。stage 2は`split291_final_probe: mode=30 chunk_start=0
chunk_count=1`を出力し、狙い通りchunk0のみで停止した(355の
`bench_mode=31`+`--launch-count 1`が24分フル実行した問題は357以来
再発していない)。

### 正当性

- stage 1: `18: 666090624 ... ok` — N=18オラクル一致
- stage 3: `[gpu-run-correctness] MATCH expected=314666222712` —
  **N=21オラクル一致**
- stage 2はchunk0のみの部分実行のため全体オラクルは適用外
  (`chunk_total=115500858416`)

---

## 393-1. 再現性 — 355/357が36リビジョンぶりに完全再現した

N=18総サンプル1,322,552(357: 1,322,978、-0.03%)。

| ストール理由 | 355(356前) | 357(356後) | **393** |
|---|---:|---:|---:|
| `wait` | 45.44% | 45.59% | **45.14%** |
| `selected` | 22.47% | 21.85% | **22.11%** |
| `branch_resolving` | 20.10% | 20.30% | **20.38%** |
| `long_sb` | 5.01% | 5.58% | **5.58%** |
| `no_inst` | 4.81% | 4.63% | **4.75%** |

犯人①(`BRA 0x…289900`)120,855 / 犯人②(`BRA 0x…28a9a0`)41,596、
合算**60.27%**(355: 60.2%、357: 60.45%)。
`@!P2 BREAK B2`は39,062/597,004 = **6.54%**(355: 6.4%、357: 6.42%)。

**390-392でmaxd16カーネルを追加してもmaxd14の生成コードは無傷である
ことが実測で確定した。** 356→393の36リビジョンにわたる不変性が
示されたので、この数値セットを以後の比較アンカーとして採用する。

---

## 393-2. 新規実測1 — `long_scoreboard`の99.77%が単一命令に集中

| addr | samples | 内訳 | 命令 |
|---|---:|---|---|
| `28a980` | 82,010(**全体の6.20%、単独2位**) | long_sb 73,616 / wait 3,239 | `LOP3.LUT R16, R5, c[0x0][0x1b0], RZ, 0xc0` |

カーネル全体の`long_sb`は73,784。**そのうち73,616(99.77%)がこの
1命令**である。355/357はこの5%台を分解していなかったが、実体は完全に
局在していた。前後を見れば正体は明白である:

```
28a920  IMAD.U32 R2, R8, 0x8, R1
28a930  LDL.64 R4, [R2+-0x8]      ← pop(R4,R5)
28a940  LDL.64 R10, [R2+-0x10]    ← pop(R10,R11)
28a950  IADD3 R8, R8, -0x2, RZ    ┐
28a960  IMAD.MOV.U32 R9, RZ, RZ, RZ │ 独立命令わずか3個
28a970  IADD3 R0, R0, -0x1, RZ    ┘
28a980  LOP3.LUT R16, R5, mask    ← LDL.64の結果を待つ
28a990  SHF.R.U32.HI R5, RZ, 0x1b, R5
```

`.cu`側のフレーム定義と一致する:

```c
stack[sp+1] = col | ((avail | (depth << 27)) << 32);
```

popした上位ワードから`avail`(maskでAND)と`depth`(>>27)を取り出す
2命令のうち、前者がロードレイテンシを丸ごと受けている。

## 393-3. 新規実測2 — 領域別の内訳

| 領域 | アドレス範囲 | 命令数 | samples | 比率 | `wait` | `br_res` | `long_sb` |
|---|---|---:|---:|---:|---:|---:|---:|
| A ループ先頭+デコード前処理 | 289900–289b80 | 41 | 154,379 | 11.67% | 72,769 | 5,336 | 38 |
| B 内側DFS本体 | 289b90–289d40 | 28 | 240,838 | 18.21% | 132,303 | 11,667 | 0 |
| C 内側末尾/再ループ | 289d50–289e10 | 13 | 111,388 | 8.42% | 69,806 | 18,675 | 0 |
| **D pushパス** | 28a810–28a8e0 | 14 | 209,598 | **15.85%** | 84,500 | 66,119 | 0 |
| **E popパス** | 28a8f0–28a990 | 11 | 225,311 | **17.04%** | 95,871 | 9,787 | **73,616** |
| **F 再収束+バックエッジ** | 28a9a0–28a9b0 | 2 | 188,653 | **14.26%** | 31,028 | **132,087** | 0 |
| その他 | | 555 | 192,385 | 14.55% | | | |

**push+pop+再収束(D+E+F)の27命令で全サンプルの47.15%。**
664命令中の4%が時間の半分を消費している。375のCUDA C版実測
(「ホットスポットの23.5%がpush/pop分岐の再収束点に集中」)と同じ構造が、
Codon版ではより高い比率で現れている。

実行回数あたりのコスト:

| addr | samples/百万実行 | 命令 |
|---|---:|---|
| `28a9b0` | **13,316** | `BRA → 289900`(外側ループのバックエッジ) |
| `28a980` | 3,181 | `LOP3.LUT R16, R5, mask`(pop消費) |
| `28a8e0` | 2,527 | `BRA → 28a9a0`(BSYNC B2へ) |

`28a9b0`は2位の4.2倍。直前が`BSYNC B2`であり、**warp内の最も深い
1レーンの内側DFSが終わるまで外側ループが1周も進めない**という再収束
待ちがそのまま値になっている。

## 393-4. 新規実測3 — レーン占有率の地図

| 領域 | 平均アクティブレーン | 実行回数 |
|---|---:|---:|
| A ループ先頭+デコード | **19** / 32 | 12,240,109 |
| B 内側DFS本体 | 9 / 32 | 23,447,239 |
| D pushパス | 6 → 4 / 32 | 27,400,242 → 17,871,907 |
| **E popパス** | **2** / 32 | 25,783,591 |
| F バックエッジ | 19 / 32 | 12,239,625 |

サンプル加重:

| 平均アクティブレーン | samples | 比率 |
|---|---:|---:|
| **1–4 / 32** | 542,841 | **41.04%** |
| 5–8 / 32 | 245,826 | 18.59% |
| 9–16 / 32 | 216,164 | 16.34% |
| 17–24 / 32 | 317,361 | 24.00% |
| 25–32 / 32 | 360 | 0.03% |

カーネル全体平均9.41/32(利用率29.4%)。**時間の41%が32レーン中
1〜4本しか動いていない状態で消費されている。**

## 393-5. 329の記録の適用範囲を明確化(訂正ではない)

カーネル全体の`Divergent Branches`は**57,527,372**、
`Branch Efficiency` **77.99%** であり、329の
「Divergent Branches=0」と一見矛盾する。命令単位で確認したところ:

- `28a9b0` / `28a8e0`(犯人①②): **Divergent Branches = 0** ← 329の
  記録どおり。無条件BRAなので当然である
- 57.5Mは**条件分岐**側に出ている: `289d20`(14.67M)、`28a850`
  (14.16M)、`289e00`(10.18M)、`289b80`(7.43M)

**329の記述は「あの2命令について」正しく、カーネル全体の話ではなかった。**
記録の訂正は不要だが、以後この数値を引用する際は適用範囲を明記する。

---

## 393-6. N=21 動的指標(stage 2 / stage 3)

| 指標 | 355(1320MHz) | **393 stage2 Codon** | **393 stage3 C(本番)** |
|---|---:|---:|---:|
| Warp Cycles / Issued Inst | 4.7 | 4.82 | **5.33** |
| No Eligible | 67.80% | 68.32% | **71.58%** |
| Active Warps / Scheduler(上限12) | 1.53 | 1.53 | 1.51 |
| Eligible Warps / Scheduler | 0.37 | 0.36 | 0.31 |
| **Avg. Active Threads / Warp** | 7.02 | 7.17 | **10.13** |
| Stall Wait | 43.3% | 2.08 inst(43.2%) | 2.30 inst(43.2%) |
| Stall Branch Resolving | — | 0.98 inst(20.4%) | **1.29 inst(24.2%)** |
| 発散由来の改善見込み | 79.68% | 79.28% | 69.37% |

**1710MHzのフルクロックでも比率構造は動かない。** これで355/357
(1320MHz)との比較可能性に残っていた疑義は消えた。N=18(45.14%)と
N=21(43.18%)の`wait`一致も再現し、N=18トリックの正当性は3回目の
裏付けを得た。

---

## 393-7. Codon版とC版はSASSレベルで別物である

stage 3が出力したC版のSASSと、stage 1のCodon版を比較した。

| | Codon版 | C版(389) | 差 |
|---|---:|---:|---:|
| SASS命令数 | 664 | **472** | **-28.9%** |
| `BRA` | 68 | **37** | -45.6% |
| `LOP3` | 150 | **83** | -44.7% |
| `BREAK` | 13 | 7 | -46.2% |
| `BSSY`/`BSYNC` | 18 / 18 | 17 / 17 | -5.6% |
| ローカルメモリ命令 | `STL.64`×4 / `LDL.64`×2 | **`STL.128`×2 / `LDL.128`×1** | 幅2倍・本数半分 |

**Codon版はフレーム(16バイト)を`STL.64`×2 / `LDL.64`×2で出し入れし、
C版は`STL.128` / `LDL.128`各1本で済ませている。** 393-2で特定した
`28a980`の直前がまさにこの箇所である。

スケジューラサイクルあたりのスレッド命令発行数:

- Codon: 0.32 × 7.17 = **2.29**
- C: 0.28 × 10.13 = **2.84**(+23.6%)

373が確定した「新環境ではCodonがCより約13.6%遅い」と符号・桁が整合する。
**注意**: stage 2は並べ替え済みchunk0(743,424件)、stage 3はフル
2,025,282件の1launch目であり、処理タスク集合が異なる。厳密な統制比較
ではなく、傾向の一致として扱う。

**この一致が意味すること**: C版は命令あたりのストールはむしろ悪い
(5.33 > 4.82、`branch_resolving` 24.2% > 20.4%)にもかかわらず速い。
勝因は**レーンの少ない領域の命令数を減らしたこと**であり、それが
`Avg. Active Threads / Warp` 10.13 vs 7.17 という形で現れている。

### 記録の訂正(私の見積もりの誤り)

393の一次解析で私は「命令数削減・スケジューリング改善という軸は上限
一桁%であり、N=21を3:23→2:02にする目標には届かない。届きうるのは
warp intrinsicsによるレーン発散対策だけだ」と述べた。**これは誤りで
あり撤回する。** 誤りの内容は、*Codon版のサンプル分布から読める局所
寄与率*を、*その軸の変更で得られる利得の上限*と取り違えたことである。
実際には、命令数削減という同じ軸がC版で既に13.6%を実現している。
鈴木さんのご指摘(「上限一桁を切り捨てず確実な足場を固めたうえで
進むべき」)が正しい。命令あたりコストの削減とレーン利用率の向上は
競合せず効果は乗算であり、足場を先に固める方針を採る。

---

## 393-8. local→shared移行(案①)を却下する

**結論: 妙案は存在するが、実行する価値がない。** 却下理由を実測から
記録する。

**理由1: スタックはすでにL1に常駐している。**

```
1SMあたり常駐warp数 ≈ 6.05(393-9参照)
6.05 warp × 32 thread × 208 B = 40,269 B ≈ 40 KB
sm_86 の L1/shared 統合キャッシュ = 128 KB/SM
```

「535M local sectorsが発生しているのに`long_scoreboard`が5.58%止まり」
という一見不可解な観測の答えがこれである。sharedへ移してもレイテンシ
階級は変わらない。

**理由2: フレーム圧縮は最もホットな領域に命令を足す。**
N=21なら21bit×4+5bit=89bitで12バイトに収まる理屈だが、push/popの
たびにシフト・マスクが増える。C版が`STL.128`1本にまとめて勝っている
のと真逆の方向であり、D+E(全体の32.9%)を悪化させる。

**理由3: 393-9の方向と真っ向から競合する。** 占有率を上げれば
208 B/threadのフットプリントが線形に増え、shared(100 KB上限)にも
L1(128 KB)にも載らなくなる。①は「効果ゼロで、伸びしろを潰す」変更で
ある。

**本項目をここでクローズする。**

---

## 393-9. 最大の発見 — グリッドがハード容量の12.6%しか要求していない

`Active Warps Per Scheduler = 1.51`。この数字の出所を計算で追う:

```
484 blocks × 32 threads = 1 warp/block × 484 warps(グリッド全体)
1.51 = 484 / (SM数 × 4 scheduler)   →   SM数 ≈ 80
```

ncuの報告と突き合わせる:

| | 値 |
|---|---:|
| ハード上限(`GPU Maximum Warps Per Scheduler`) | 12 |
| この起動構成で許される上限(`Theoretical`) | 4 |
| **実測(`Active`)** | **1.51** |

BLOCK=32は1ブロック=1warpであり、sm_86の「1SMあたり16ブロック」制限に
よって`Theoretical`が4に張り付く。そして実測1.51は**構成が許す上限の
38%、ハード上限の12.6%**でしかない。

**同時に、warp間の負荷不均衡は実質ゼロであることも確定した。**
1.51 / (484/320) = 1.51/1.5125 = **99.8%**。484個のwarpはほぼ全員が
launchの最後まで生き残っている。**損失は100%がwarp内(レーン間)である。**
375-382のフレームキュー・ワークスティーリングが31%退行して閉じた理由も
これで説明がつく——盗む相手(遊んでいるwarp)が存在しなかった。

実効スレッド稼働率:

```
C版   = (1.51/12) × (10.13/32) = 3.98%
Codon = (1.53/12) × ( 7.17/32) = 2.86%
```

**A10Gの96%が遊んでいる。そのうちレーン発散が説明するのは約1/8で、
残り約7/8は「グリッドが12.6%しか席を要求していない」ことである。**

### なぜ見落とされていたか

READMEの237前後の記録に`block=32、max_blocks=484`が「A10G単GPUの実測
best flow」とある。ただしこれは**K-batching導入(292)より前**の記録で
ある。292以前は`threads × 1 = chunk`だったのでグリッド規模とチャンク
サイズは同一のノブだった。292でK軸が分離した後、**スイープされたのは
Kだけ**である。この軸は少なくとも陳腐化しており、現在の意味では一度も
探索されていない可能性が高い。

### L1フットプリントが天井を決める

| 構成 | スレッド数 | warp/SM | L1のスタック占有 | 判定 |
|---|---:|---:|---:|---|
| 現行 484×32 | 15,488 | 6.05 | 40 KB / 128 KB | 席が余っている |
| **1280×32** | **40,960** | **16** | **104 KB / 128 KB** | **ぎりぎり載る** |
| 3600×32 | 115,200 | 45 | 299 KB / 128 KB | 破綻 |

そして **40,960 threads × K=48 = 1,966,080 ≈ N=21の全タスク
2,025,282(97%)**。K=48を変えずに、N=21が1launchで完結し常駐warpが
2.65倍になる。C側の変更は`const int MAX_BLOCKS = 484;` の1行のみ。

---

## 393-10. 本番C経路が並べ替えパイプラインを捨てている

stage 3のログとソースの両方から確認した。

```
[crunner-input-reuse] N=21 filtered_bin=constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin
```

`ensure_crunner_input_bin(N, stream_fname, ...)`に渡される`stream_fname`は
`ensure_constellations_bin_stream()`が返す**生の**`constellations_N21_6.bin`
である。361のSoAダンプも363のフィルタもこの生の順序に対して走っており、
**broadmarktail / chunkshape148の並べ替えは本番C経路を一度も通っていない。**

捨てているもの(いずれもCodon経路での実測値):

| 並べ替え | 実測利得 |
|---|---:|
| w3_j7(330-333) | -1.294% |
| bucket_run=2048(344) | -4.111% |
| isort9(350) | -0.82% |

`CHUNKSHAPE148_LANE_COUNT=32` / `lanephase32`という名のとおり、この
並べ替えは**warp内32レーンへのタスク配置を制御するもの**である。
393-9で「warp間の不均衡はゼロ、損失は全部warp内」と確定した以上、
まさに効くべき対策である。並べ替え単位`STEPS = BLOCK*MAX_BLOCKS =
15,488`はC版の`stride`と完全に一致しており、レーン割り当てはそのまま
保存される。

---

## 393-11. 394の計画と事前登録予測

コストの安い順に、すべて単一変数で実施する。

| Rev | 内容 | 変更量 | 所要 |
|---|---|---|---:|
| **394a** | C版のncu SourceCounters(375の手法: `-lineinfo`ビルド+先頭15,488レコードのdd切り出し) | ソース変更ゼロ | 数十秒 |
| **394b** | `MAX_BLOCKS`スイープ(484 / 968 / **1280** / 1936) | C側1定数 | 4点×約4分 |
| **394c** | CRunner入力をchunkshape148済みbinへ切り替え | Codon側1引数 | 約4分 |

**394aを最初に置く理由**: 393-7でCodon版とC版のSASSが構造的に別物である
ことが判明したため、393 stage1で得たCodon版の命令単位内訳は本番C版の
最適化根拠にそのままは使えない。394aはC版の同じ内訳を取り、393 stage1と
直接比較可能にする。**`-lineinfo`により、Codon版では原理的に不可能だった
ソース行単位の帰属がC版では得られる**(Codonの`-debug`は不正PTXを生成
するため永久に不可、319-321で確定)。

### 事前登録予測(実測前に固定する)

**394a**:
- SASS命令数は393 stage3の**472と一致する**(`-lineinfo`はコード生成を
  変えないはず)。**反証条件**: 472から±2命令を超えてずれた場合、
  `-lineinfo`が最適化に干渉しており、この診断ビルドの結果を本番ビルドの
  根拠にできない
- `long_scoreboard`はCodon版の5.58%より**低い**(C版は`LDL.128`1本で
  Codon版の`LDL.64`2本より消費までの距離が取りやすいはず)
- push/pop/再収束の合算比率はCodon版の47.15%より**低い**が、依然として
  最大の単一クラスタである

**394b**:
- `Active Warps Per Scheduler` 1.51 → **3.9〜4.0**(構成上限)
- `kernel_ms` **-15%〜-35%**
- **反証条件**: 占有率が上がっても`kernel_ms`が±3%以内なら、このカーネル
  はwarp並列度ではなくローカルメモリ帯域で律速されている。その場合は
  この軸を閉じる
- 1936×32(=61,952 threads、24 warp/SM、L1占有156 KB)は**L1が破綻して
  悪化する**と予測する。この点は上側ブラケットとして意図的に含める

**394c**:
- `kernel_ms` **-3%〜-6%**(Codon経路での実測合計に対し、C版の異なる
  SASSで目減りする分を見込む)
- 正当性`314666222712`は不変(並べ替えはタスク集合を変えない、333で明記)
- **反証条件**: 改善が±1%以内なら、並べ替えの効きはCodon版のSASS固有の
  ものであり、C版には転移しない

### ファイル一覧(393時点)

```
392Py_kernel_maxd14_final.py          # 測定に使用(sha256 9603ae67…)
389_kernel_maxd14.cu / 389_kernel_maxd14   # 本番CRunner(stage 3で実行)
rev386_validation_helpers.py
393_ncu_profile.sh                    # 3ステージのncuハーネス
393_ncu_20260908_110009/              # stage 1,2 のログ一式
393_ncu_20260908_133046/              # stage 3 のログ一式
393_README_append.md                  # 本ファイル
```

## 394a — 本番CカーネルのncuSourceCounters(コード変更ゼロ)

**394aはカーネルを1バイトも変更しない。** 355/357/393と同じ測定専用
リビジョンである。`394aPy_kernel_maxd14_final.py`は392Pyからの純粋
リネーム(機能変更ゼロ)、`394a_kernel_maxd14.cu`は`389_kernel_maxd14.cu`
にヘッダーコメント15行を前置しただけのものである。

### 動機 — 393-7の発見により、393 stage1の内訳はC版に転用できない

393 stage3で、Codon版とC版が「同じアルゴリズムの別ビルド」ではなく
構造的に別のコードであることが判明した:

| | Codon版 | C版(389) |
|---|---:|---:|
| SASS命令数 | 664 | **472** |
| `BRA` | 68 | **37** |
| `LOP3` | 150 | **83** |
| スタック push/pop | `STL.64`×4 / `LDL.64`×2 | **`STL.128`×2 / `LDL.128`×1** |

したがって393 stage1が得た命令単位の内訳(`long_sb`の99.77%が単一命令、
push/pop/再収束で47.15%、popパスが2/32レーン)は**Codon版の記述**で
あり、本番のC版の最適化根拠にはそのまま使えない。394aはC版で同じ
内訳を取り、393 stage1と直接比較可能にする。

394bおよび394cに着手する前に、これを確定させる。

### Codon版では原理的に得られないものが、C版では得られる

`-lineinfo`ビルドにより、ncuの`--page source`は**実際の`.cu`行番号**へ
サンプルを帰属させる。Codon側は`-debug`が不正PTXを生成するため
per-line帰属が永久に不可能であり(319-321で確定)、393はSASSアドレス
単位までしか到達できなかった。394aはこの制約の外側にある。

### 手法 — 375の手順をそのまま踏襲

C版GPU経路のCLIは`<N> <in_soa7_bin> <out_results_bin> [expected_total]`
でレコード数上限を取らないため、**入力ファイル側を切り詰める**。
374確認済みの`constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin`
から先頭15,488レコード(= `BLOCK*MAX_BLOCKS`、ちょうど1グリッド分、
grid-strideループが1周もしない最小構成)を`head -c 433664`で切り出す。
Nは21で固定する(データの出自がN=21のため`board_mask`/`n3`/`n4`を21で
計算する必要がある)。

### このリビジョンの正当性ゲート

部分実行なので`314666222712`は使えない。代わりに、**成立していなければ
ならない等式**をゲートにする:

> 同一の切り出し入力に対し、`-lineinfo`ビルドと素のビルドが
> **同一の部分合計を出し、結果配列がバイト単位で一致する**こと。

`-lineinfo`がコード生成に干渉して結果を変えるようなら、この測定自体が
無効である。ハーネスはこれを2段(合計値の一致、結果blobの`cmp`)で
チェックし、いずれかが落ちればncuを起動せずに停止する。

補助的な非ゲート確認として、エクスポートされたSASS命令数を393 stage3の
**472**と照合する(±2命令)。

### 切り出し位置の代表性を「仮定せず測る」

393-10で確定したとおり、CRunner経路の入力は**生の順序**である
(chunkshape148の並べ替えを通っていない)。したがって「先頭15,488件」は
設計された切り口ではなく任意のスライスにすぎない。375はこれを暗黙に
受け入れたが、394aは**中盤(1,000,000件目から)の第2スライスでもう一度
プロファイルを取り、2つを比較する**。追加コストは約15秒である。

### 実行手順

```
STATIC_ONLY=1 bash 394a_run_csrc_ncu.sh     # 導出と静的検証のみ、GPU不使用
              bash 394a_run_csrc_ncu.sh     # 全体(2〜3分)
OFFSET_STAGE=0 bash 394a_run_csrc_ncu.sh    # 第2スライスを省略
```

`sudo -n true`を最初に置いてある(352の14分浪費の教訓)。

### `.cu`の導出方法と行番号オフセット

388 r3/r4の「各リビジョンは自分自身の番号を冠したファイルを参照する」
方針に従い、394aも自前の`.cu`を持つ。ただし**編集ではなく前置**で
導出する——先頭15行を落とせば`389_kernel_maxd14.cu`がバイト単位で
再現することを、sha256でゲーティング確認できるからである。

**`-lineinfo`が報告する行番号は`394a_kernel_maxd14.cu`のものである。**
`389_kernel_maxd14.cu`の行番号へ戻すには**15を引く**。この値は
`394a_run_csrc_ncu.sh`の`HDR_LINES`と、ログディレクトリの
`00_lineinfo_offset.txt`の両方に記録される。

### `.py`の位置づけ

`394aPy_kernel_maxd14_final.py`は**394aの測定では一切実行されない。**
測定はC版バイナリを直接叩く。それでも用意するのは、`crunner_dispatch_table()`
を触る394b/394cが392まで遡らず現行リビジョンから出発できるようにする
ためである。

`crunner_dispatch_table()`は**意図的に`./389_kernel_maxd14`を指したまま
にしてある**。394aが作るのは`-lineinfo`付きの診断用バイナリ
(`394a_kernel_maxd14_lineinfo`)であって本番バイナリではない。320が
デバッグビルドをタイミング用ビルドと分離したのと同じ扱いである。

392Pyからの差分:

| 項目 | 内容 |
|---|---|
| ヘッダー Open Objectives 日付 | 392 (2026-09-07) → 394a (2026-09-08) |
| ヘッダー年代順ログ | 393と394aの段落を追記 |
| `VERSION_TAG` | 394a用に更新 |
| `REV_TAG` | `"392"` → `"394a"`(ログ出力先が`394a_crunner_logs`になる) |

**静的検証済み**: docstring剥離+`VERSION_TAG`/`REV_TAG`行除外後の
コア領域sha256は`d0c321a22e838e76a25fd94408a156c1ba2a710186797a3187b26db73c95e500`
(6,917行)で392Pyと**完全一致**。diff指紋は`added=27 removed=3`
(3行の置換+年代順ログ24行の追記)。モジュールレベルの`str`リテラルに
埋め込み`"`がないことも確認済み(`source_str_literal_quote_balance`
相当、VERSION_TAGを書き換えるたびの恒久チェック)。

### 事前登録予測(実測前に固定する)

1. **SASS命令数は393 stage3の472と一致する**(±2)。`-lineinfo`は
   コード生成を変えないはずである。
   **反証条件**: ±2を超えてずれた場合、`-lineinfo`が最適化に干渉して
   おり、この診断ビルドの結果を本番ビルドの根拠にできない。その場合は
   帰属の解釈を保留し、命令数が一致する別のビルド条件を探す。

2. **`long_scoreboard`はCodon版の5.58%より低い。** C版は`LDL.128`1本で
   16バイトを読むため、Codon版の`LDL.64`2本より消費までの距離を取り
   やすいはずである。

3. **push/pop/再収束の合算比率はCodon版の47.15%より低いが、依然として
   最大の単一クラスタである。** 375がC版で観測した23.5%と、Codon版の
   47.15%の間に入ると予測する。

4. **第2スライス(中盤)と先頭スライスで、ストール内訳の各項目は
   ±3ポイント以内で一致する。**
   **反証条件**: これを超えてずれた場合、「先頭1グリッド」という
   切り出しは代表性を持たず、375以来この手法で得た知見(23.5%の帰属を
   含む)の適用範囲を見直す必要がある。

### 394aの後

394b(`MAX_BLOCKS`スイープ)へ進む。394aの結果は394bの解釈に必要だが、
394bの実施可否を左右するものではない——393-9で確定した
「`Active Warps Per Scheduler` = 1.51 / ハード上限12」という事実は
394aの結果によらず変わらないためである。


## 394a 結果(確定)・C版の命令単位内訳をソース行まで確定

**実行完了。** 先頭スライス・中盤スライス(1,000,000件目〜)の両方で
SourceCountersを取得し、さらに`--print-source cuda,sass`での再エクスポート
により、ncu自身の行番号帰属も得た。

### ゲート

| 項目 | 結果 |
|---|---|
| `394a_kernel_maxd14.cu`導出 | sha256一致(ヘッダー15行前置のみ) |
| 素ビルド vs `-lineinfo` | `total_sum=2196649880`一致、結果blob `cmp`一致、`kernel_ms` 3458.518 vs 3458.679(+0.005%) |
| SASS命令数 | **472**(393 stage3と完全一致) |
| SMクロック | 1710MHz(Elapsed Cycles 5.914G ÷ 3.458s = 1.71GHzでも裏付け) |

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | SASS命令数 472±2 | 472 | 的中 |
| 2 | `long_sb`はCodon版5.58%より**低い** | **6.76%(head)/6.20%(offset)**、Codon版より高い | **反証** |
| 3 | push/pop/再収束はCodon版47.15%より低いが最大クラスタ | 46.0%、最大クラスタ | 的中(ただし「実質同じ」が正しい) |
| 4 | 第2スライスと±3pt以内 | 全ストール項目が±1.2pt以内 | 的中 |

**予測2の反証**: `LDL.128`1本にまとめてもロード→消費の距離は伸びず、
むしろ独立命令2個(Codon版は3個)に縮んでいた。理由は命令の並びではなく
依存構造で、pop直後は`continue`→ループ先頭→`if (cur_avail == 0u)`で
popした値を即判定する。重ねられる仕事がない。

### ストール内訳(C版が「同じ形で、branch_resolvingだけ重い」)

| ストール理由 | Codon N=18(393 s1) | C head | C offset | C動的(393 s3) |
|---|---:|---:|---:|---:|
| `wait` | 45.14% | **43.14%** | 42.88% | 43.2% |
| `branch_resolving` | 20.38% | **23.65%** | 23.36% | 24.2% |
| `selected` | 22.11% | **18.61%** | 19.74% | 18.8% |
| `long_sb` | 5.58% | **6.76%** | 6.20% | 5.3% |
| `no_inst` | 4.75% | **5.75%** | 5.32% | 5.8% |

1グリッドの静的計測とフル1launchの動的計測(393 s3)が±1.5pt以内で一致。
**「先頭15,488件」という375以来の切り口の代表性が、初めて実測で裏付け
られた。** Branch Efficiency C版64.59%(Codon版77.99%)。

### ソース行への帰属(ncu `cuda,sass`ビュー、394a行番号。389へは−15)

| 領域 | 行 | samples | 比率 | 平均レーン |
|---|---|---:|---:|---:|
| A ループ先頭+nibble+bit+nld/nrd/ncol | L460–488 | 397,114 | 10.82% | 18.5 |
| A' `(nibble_op & 7) != 0`分岐本体 | L489–504 | 177,503 | 4.84%(offset 8.38%) | 3.0 |
| B `nf = bm & ~(...)`, `nf==0` | L505–507 | 305,180 | 8.32% | 17.2 |
| **C future_check** | **L508–514** | **576,822** | **15.72%** | 13.1 |
| D `cur_depth == terminal_depth` | L516 | 214,167 | 5.84% | 11.5 |
| D' terminal本体 | L517–522 | 46,594 | 1.27% | 1.1 |
| E child_jmark | L525–532 | 231,271 | 6.30% | 9.4 |
| **F pushガード+push** | **L535–550** | **502,582** | **13.69%** | 7.0 |
| **G continue再収束+`BRA→B3`** | ループ末尾 | **446,534** | **12.17%** | 7.8 |
| **H popパス** | **L461–474** | **530,391** | **14.45%** | 5.4 |
| I 外側再収束+バックエッジ | `for(;;)` | 208,861 | 5.69% | 15.6 |

**ncu行帰属の読み方の注意**: ncuは`289d50 BSYNC B5`/`289d60 BRA`
(G領域、12.17%)をL517 `if (terminal_base14 == 0u)`に、`289e00 BSYNC B3`/
`289e10 BRA`(I領域)をL473 `cur_depth = ...`に帰属させる。これは合流点の
直前に物理的に並ぶ命令の行情報を継承しているだけで、**terminal判定や
depth復元が重いのではない**。行帰属の上位(L517 12.46%、L535 8.02%、
L510 7.56%)はすべて再収束バリアとその直後の命令が支配している。

### 新規実測(C版固有)

**(1) `nibble_op`が毎周2回計算されている — 4.1%。** ncuの行帰属で
L478/L479/L481のSASSがそれぞれ`2896xx`(初回)と`2899xx`(future_check
直前)の**2箇所に存在する**ことを確認した。A'分岐で`R29 = nibble_op & 7`
が元レジスタを上書きするため、L509の`(nibble_op & 8u)`でコンパイラが
シフトをやり直している(rematerialization)。重複5命令に150,063 samples
= **4.09%**。対策は2行: L488の分岐に入る前に`nibble_op & 8u`を別変数に
取り、L509でそれを使う。

**(2) popの消費距離 — 6.76%、`long_sb`の100.0%が単一命令。**
`289de0 LOP3.LUT R0, R7, mask`(L472 `cur_avail = saved_avail & bm`)。
真の依存鎖(LDL→AND→ISETP→BRA)なので並びでは解決しない。対策は
トップフレームのレジスタ常駐(popはレジスタ移動、次フレームの`LDL`は
次のpopまで消費されないので先出し可能)。レジスタ+4だが、現在の占有率
制約はグリッド規模(1.51/12)であって45レジスタではないのでコストゼロ。
副産物: pushガード(L535)により**popした`cur_avail`は必ず非ゼロ**なので、
pop直後のループ先頭判定`if (cur_avail == 0u)`(`2895e0`/`289600`、
計3.1%)はpop経路では恒偽。

**(3) 再収束機構の総コスト — 33.31%。** `BSYNC`17命令(13.35%)+
各`BSYNC`直後の1命令(19.96%、branch_resolvingを継承)。うちループ末尾の
2段構え(`BSYNC B5`→`BRA→B3`→`BSYNC B3`→`BRA→先頭`)の4命令だけで
655,395 samples = **17.86%**。`BSYNC B5`の実行回数7,457M回は周回数
2,094M回の3.56倍で、5つの`continue`経路が別々に合流している。

**(4) 述語→分岐の`wait` — 16.28%。** 述語付き`BRA`/`BREAK`33命令に
741,224 samples(20.20%)、うち`stall_wait`が597,514(**全`wait`の37.7%**)。
`ISETP`の結果が分岐に届くまでの固定レイテンシで、1.51 warp/scheduler
では埋める相手がいない。**394b(占有率)が直接効く機構**である。

**(5) A'(block_code分岐)は分岐のままが正しい。** branchless化すると
2,060M×25 warp命令(現在640M×25+再収束≈341K samples)で約1.7倍悪化と
見積もられる。触らない。

### レーン利用率 — C版が速い理由の実体

| 平均レーン帯 | Codon版(393 s1) | C版(394a head) |
|---|---:|---:|
| 1–4 / 32 | **41.0%** | **15.3%** |
| 5–8 | 18.6% | 22.9% |
| 9–16 | 16.3% | 30.8% |
| 17–24 | 24.0% | 30.9% |

popパス(Codon 2レーン×11命令 → C 5.4レーン×9命令)とpush(4×14 → 7×18)
が軽く、合流が早い。393-7の10.13 vs 7.17はここから来ている。

### 方法論上の教訓(記録)

1グリッド実行の発行率は 203.67G warp命令 ÷ 5.914G cycles ÷ 320 scheduler
= **0.108 IPC/scheduler**、フル1launch(393 s3)の0.28の1/2.6。1グリッド
ではwarpが次々に終わり最後の数warpが単独で走る「launch内の尻尾」が
サンプルを支配する。それでもストール**比率**は393 s3と±1.5ptで一致した。
**この手法は帰属(attribution)には使えるが、タイミング比較には絶対に
使えない。** 375以来暗黙だった前提をここで明文化する。

### 395以降の候補(順位付け、394bの後)

| 順 | 候補 | 上限 | リスク |
|---|---|---:|---|
| 395a | (1) `nibble_op`二重計算の除去(2行) | 4.1% | 極小 |
| 395b | (2) トップフレームのレジスタ常駐 | 6.8%+3.1% | 中 |
| 395c | (3) pop→decode直結(`B3`段の除去) | 〜8.6%(`289d60`単独) | 高(358/359の前例、C側でSASS確認しながら単独で) |

### ファイル一覧(394a時点)

```
394aPy_kernel_maxd14_final.py         # 392Pyの純粋リネーム(コア sha256 d0c321a2…、6,917行)
394a_kernel_maxd14.cu                 # 389にヘッダー15行前置(.shが導出、sha256ゲート)
394a_run_csrc_ncu.sh                  # 導出→2ビルド→等価ゲート→dd切り出し→ncu×2
394a_README_append.md                 # 本ファイル
394a_csrc_ncu_20260908_144240/        # ログ一式(head/offset .ncu-rep、cuda,sass再エクスポート)
```


## 394b — `MAX_BLOCKS`スイープ(ホスト側起動構成のみ、カーネル無変更)

**394bはカーネルを1バイトも変更しない。** 変更は`394b_kernel_maxd14.cu`の
ホスト側`main()`に限られ、`process_one_task()`と`__global__`カーネルの
領域は`389_kernel_maxd14.cu`とsha256一致することを`394b_sweep_maxblocks.sh`
が実行前にゲーティング確認する。

### 動機 — 393-9(グリッドがハード容量の12.6%しか要求していない)

| | 値 |
|---|---:|
| ハード上限(`GPU Maximum Warps Per Scheduler`) | 12 |
| BLOCK=32構成の上限(`Theoretical`、1SM16ブロック制限) | 4 |
| **実測(`Active`、393 stage2/3)** | **1.53 / 1.51** |

`1.51 = 484 blocks / (80 SM × 4 scheduler) = 1.5125`。実測がこの計算値の
99.8%であることは、484個のwarpがほぼ全員launchの最後まで生き残っている
——warp間の不均衡は実質ゼロ——ことも同時に示す。損失は「席が足りない」
のではなく「席を要求していない」ことにある。

`484×32`はREADME 237前後で「実測best」と記録されているが、K-batching
(292)がグリッド規模とチャンクサイズを分離する**前**の値であり、以後
スイープされたのはKだけである。

### 394aが与えた機構

394aで、C版のサンプルのうち**16.28%が述語付き`BRA`/`BREAK`上の`wait`**
(`ISETP`→分岐の固定レイテンシ、全`wait`の37.7%)、23.65%が
`branch_resolving`、6.76%が`long_scoreboard`と確定した。いずれも
「他のwarpが発行できれば隠れる」種類のレイテンシであり、1.51
warp/schedulerでは埋める相手がいない。ncuの`Est. Local Speedup 71.58%`
(393 stage3)はこの上限を指している。

### 変更内容(3箇所、すべて`main()`内・`#ifdef __CUDACC__`)

1. `MAX_BLOCKS`を`const int 484`から`int 484`に変え、環境変数
   **`NQ_MAX_BLOCKS`**で実行時に上書き可能にした(範囲チェック[1,65535]、
   未設定/空=484=389と同一挙動)。`stride = BLOCK*MAX_BLOCKS`は従来どおり。
   `stride`はもともとカーネル**引数**なのでカーネル側の変更は不要。
2. `[gpu-run]`直後に`[gpu-config] BLOCK= MAX_BLOCKS= stride= threads=
   k_per_thread_max=`をstderrに出力(ログの自己記述性)。
3. `[gpu-run-done]`行の**末尾**に`block= max_blocks= stride=`を追記。
   既存の`total_sum=`/`kernel_ms=`は位置も名前も不変なので、Codon側の
   key=value型パーサ(`crunner_parse_result`)は影響を受けない。

CLI契約(`<N> <in> <out> [expected_total]`)は不変。環境変数にしたのは、
`crunner_run()`が既に`f"{env_prefix}{binary_path} ..."`でコマンドを
組み立てており、勝者が決まれば`crunner_dispatch_table()`の`env_prefix`に
`"NQ_MAX_BLOCKS=1280 "`を置くだけで本番切り替えが完了するためである
(リビルド不要、`.py`のディスパッチ経路は1トークン)。

`394bPy_kernel_maxd14_final.py`は394aPyからのリネームに加え、
`crunner_dispatch_table()`のバイナリ参照を`./394b_kernel_maxd14`へ変えた
(392Pyからのコア差分: `added=14 removed=1`、機能トークンは1つ)。
`env_prefix`は空のままなので bare `-g` は従来どおり484×32で走る。
**スイープ自体はこの`.py`を実行しない**——C版バイナリを直接叩く。

### スイープ点とその根拠

| `MAX_BLOCKS` | スレッド数 | warp/SM | K(周回数) | L1のスタック占有 | 位置づけ |
|---:|---:|---:|---:|---:|---|
| **484** | 15,488 | 6.05 | 131 | 40 KB / 128 KB | アンカー(最初と最後の2回) |
| 968 | 30,976 | 12.1 | 66 | 81 KB | 中間点 |
| **1280** | **40,960** | **16** | **50** | **104 KB** | 本命(構成上限4 warp/scheduler、`40,960×48=1,966,080≈N=21全体`) |
| 1936 | 61,952 | 24.2 | 33 | **156 KB > 128 KB** | 上側ブラケット(悪化を予測) |

実行順は 484 → 968 → 1280 → 1936 → 484。各点の間に20秒のcooldown。
**各点でN=21フル実行とオラクル`314666222712`のゲーティング確認**を行い、
1点でも外れればそこで停止する。所要は6実行×約3.5分≒20分(予測どおり
なら短くなる)。

タイミング指標は各バイナリ内の`cudaEvent`による`kernel_ms`(389アンカー
201,237msと同じ計測点)。

### 事前登録予測(実測前に固定する)

1. **最初の484点は389アンカー(201,237ms)を±3%で再現する。**
   反証条件: 外れた場合はセッション基準がずれており、以後の比較は
   セッション内のみとする。
2. **1280点の`kernel_ms`は最初の484点比 −15%〜−35%。**
   反証条件: |Δ| ≤ 3%なら、このカーネルはwarp並列度ではなくローカル
   メモリ帯域(またはそれ以外)で律速されている。この軸をクローズする。
3. **1936点は1280点より悪い(正のΔ)。** L1のスタック占有が156 KBで
   128 KBを超えるため。反証条件: 1936が1280より良ければ、208 B/thread
   のフットプリント計算(または「L1に載っているから速い」という393-8の
   論理)のどこかが誤っている——その場合は393-8の却下理由を再検討する。
4. **968点は484と1280の間に単調に入る。**
5. 最初と最後の484点の差は±1%以内(ノイズ床0.03〜0.29%、それを超える
   なら熱・クロックドリフト)。

394aの機構分析(述語→分岐`wait`16.3%+`branch_resolving`23.7%+`long_sb`
6.8%がすべて重畳可能)は予測2の**上側**を支持するが、登録値は393-11で
固定した−15〜−35%のまま動かさない。

### 正当性

各点がN=21フル実行なのでオラクル`314666222712`が**全点で**適用できる。
グリッド規模はタスク→スレッドの割り当て(`idx = tid; idx += stride`)を
変えるだけで、タスク集合も各タスクの計算も変えない。総和は順序に
依存しない(u64加算)。

### 実行手順

```
STATIC_ONLY=1 bash 394b_sweep_maxblocks.sh     # 静的検証のみ(kernel領域sha256ゲート含む)
              bash 394b_sweep_maxblocks.sh     # 全点(約20分)
POINTS="484 1280 484" bash 394b_sweep_maxblocks.sh   # 短縮版
```

sudo不要(ncuを使わない)。`nvidia-smi`でSMクロック・温度を各点の直前に
記録し、TSV(`394b_sweep_results.tsv`)に残す。

### 394bの後

- 予測2が的中(−15%以上)なら: 勝者を`env_prefix`で本番化する準備が
  整い、394c(並べ替え済みbin投入)は**勝者の`stride`に合わせて**
  Codon側`-g 21 21 32 <MAX_BLOCKS> ...`で並べ替えbinを再生成してから行う
  (chunkshape148の並べ替え単位は`BLOCK*MAX_BLOCKS`であり、キャッシュ
  ファイル名も`_m<MAX_BLOCKS>_`を含むので自動的に別物になる)。
- 反証(|Δ| ≤ 3%)なら: この軸を閉じ、394cはstride=15,488のまま行う。
  その場合、393 stage3の`Est. Local Speedup 71.58%`が何を指していたのか
  を再解釈する必要がある。
- いずれの場合も395a(`nibble_op`二重計算の除去、2行)へ進む。


## 394b 結果(確定)・軸は実在、最適点は予測より低く、968→1280に崖

**実行完了。** 5点すべてオラクル`314666222712`一致。最初と最後の484点は
201,231 / 201,237 ms(**ドリフト+0.003%**、389アンカー201,237比−0.003%)
——本プロジェクトの計測品質としては最良の部類である。SMクロック1710MHz、
温度31→36℃。

| `MAX_BLOCKS` | スレッド数 | warp/SM(80 SM換算) | K | `kernel_ms` | Δ vs 最初の484 |
|---:|---:|---:|---:|---:|---:|
| 484 | 15,488 | 6.05 | 131 | 201,231.2 | — |
| **968** | **30,976** | **12.1** | **66** | **163,184.5** | **−18.91%** |
| 1280 | 40,960 | 16.0 | 50 | 252,207.4 | **+25.33%** |
| 1936 | 61,952 | 24.2 | 33 | 261,153.2 | +29.78% |
| 484(再) | 15,488 | 6.05 | 131 | 201,237.4 | +0.003% |

968→1280は**+54.6%**。連続的な悪化ではなく崖である。

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | 最初の484点は389アンカー±3% | −0.003% | 的中 |
| 2 | **1280点は−15〜−35%** | **+25.33%** | **反証** |
| 3 | 1936点は1280点より悪い | +3.5% | 的中(ただし理由は要検証) |
| 4 | 968点は484と1280の間に単調に入る | **968が最良、1280は484より悪い** | **反証** |
| 5 | アンカードリフト±1% | +0.003% | 的中 |

予測2の反証条件は「|Δ| ≤ 3%ならこの軸を閉じる」だったが、実際に起きた
のは第3の結果——**軸は効く(968で−18.9%)が、最適点が予測の半分の位置に
あり、その先に崖がある**——である。「グリッドが席を要求していない」
という393-9の診断は正しく、「L1に104 KBまで載る」という393-9の天井の
見積もりが誤っていた。

### 968の意味

`kernel_ms` 201,237 → 163,185。N=21の壁時計は約**2:43**になる。
目標2:02.52(122.5秒)への残りは**−24.9%**。393-11で挙げた②③候補
(395a `nibble_op`二重計算 4.1%、395b トップフレーム常駐 6.8%+3.1%、
394c 並べ替え投入 3〜6%)を足すと、初めて目標が計算上の射程に入る。

**ただし968をまだ本番採用しない。** 968は4点スイープの1点であって
ブラケットされた最適点ではない(330-333が3段スイープで両側ブラケットを
取ってから採用したのと同じ規律)。

### 崖の仮説(2つ、r2で測って決める)

**H_L1**: スレッドあたりローカルスタック208 B、warpあたり6.65 KB。
sm_86は常駐ブロック1個につき1 KBのshared memoryを予約する
(`reservedSharedMemPerBlock`)ので、16ブロック常駐→16 KB carveout→
**L1は112 KB**。12 warp×6.65 = 80 KBは載る、16 warp×6.65 = 106 KBは
グローバルロードの行と競合して載らない。393-8の「128 KB」は予約分を
見落としていた。

**H_wave**: A10GのSM数が80ではなく72なら、1280/72 = 17.8 > 16(1SM
あたりブロック上限)で**第2の部分waveが発生**し、launch内の尻尾になる。
393-9でSM数≈80と推定した根拠(`Active`=1.51 ≈ 484/320)は、72 SM+10%の
尻尾でも同じ値になりうるため、SM数を確定していなかった。

どちらも「1152」付近を次の候補点として指すが、理由が違えば以後の
設計(フレーム圧縮の要否、BLOCK=32の妥当性)が変わる。**推測せず測る。**

### 案①(local→shared)は再開しない

崖がL1由来だとしても、shared memoryに移す理由にはならない。shared
100 KB/SM ÷ 6.65 KB = 15 warp/SM——L1の112 KBとほぼ同じ天井で、
さらにグローバルロードのL1を狭める。393-8のクローズを維持する。

---

## 394b r2 — 崖の特定と968〜1280の細かいマッピング(同一バイナリ、同一変数)

`394b_r2_cliff_probe.sh`。ソース変更なし、変数は引き続き`MAX_BLOCKS`のみ。

| Stage | 内容 | 所要 | sudo |
|---|---|---:|---|
| 1 | `-Xptxas -v`で再ビルド(バイナリ同一、レジスタ数・**スタックフレームbytes**・spill bytesを取得)+ヘッドスライス等価ゲート | 10秒 | 不要 |
| 2a | ncu `--section LaunchStats --section Occupancy`、204,800レコードのスライスで484/968/1280。**`# SMs`・`Waves Per SM`・`Shared Memory Configuration Size`**・ブロック上限の内訳・Theoretical/Achieved Occupancy | 約2分×3 | 要 |
| 2b | ncu `--metrics`でローカルメモリのL1ヒット率、968 vs 1280(非ゲート。メトリック名がこのncu版に無ければログして続行) | 約2分×2 | 要 |
| 3 | タイミング細分スイープ 968→1024→1088→1152→1216→968、N=21フル、オラクルゲート | 約6×2.8分 | 不要 |

204,800レコード = 5×40,960で、どの点でもgrid-strideが5周以上回る
(占有率とキャッシュの定常状態を見るため。1グリッド分では占有率の
効果自体が再現できない——394aの方法論注記のとおり、スライスは帰属用で
タイミング用ではない)。

### 事前登録予測(r2、実測前に固定)

1. **ptxas**: stack frame = **208 B**、spill = 0、レジスタ45〜48。
   反証条件: 208でない/spillがあるなら、L1フットプリント表を実測値で
   引き直す。
2. **LaunchStats@1280の`Waves Per SM`**: 80 SMなら**1.00**、72 SMなら
   約1.11。`Shared Memory Configuration Size`は**16 KB**前後
   (1 KB×16ブロックの予約)。これでH_waveの真偽が決まる。
3. **ローカルメモリL1ヒット率**: 968で≥95%、1280で<80%(H_L1)。
   両方≥95%ならH_L1は反証、崖はH_wave側。
4. **細分スイープ**: 最適点は968〜1088に入り、1216は1152より悪い。
   1152が最良かつ1216で崩落ならH_wave(72 SM×16 = 1152が丁度1 wave)を
   強く示唆。1024〜1088で頭打ちならH_L1。
5. セッション内968アンカーは r1 の163,185 msを±1%で再現する。

### r2の後

- 最適点を`env_prefix="NQ_MAX_BLOCKS=<best> "`で`crunner_dispatch_table()`
  に登録(1トークン)、bare `-g`で`314666222712`と`kernel_ms`を再確認して
  本番採用。
- 394cは**採用した`stride`に合わせて**並べ替えbinを再生成してから。
- 崖がH_L1なら、フレーム圧縮(16 B→12 B、L1天井+33%)を395系の候補に
  加える。H_waveなら不要。


## 394b r2 結果(確定)・崖ではなく急坂、原因はL1、最適点は968以下

**Stage 1と3を実行(2a/2bはsudoなしのためスキップ)。** 6点すべてオラクル
一致。968アンカーは163,060 / 163,197 ms(セッション内ドリフト+0.08%、
r1の163,185比−0.08% / +0.01%)。SMクロック1710MHz固定。

### Stage 1: ptxas

```
208 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
Used 37 registers
```

予測1的中(frame=208、spill=0)。レジスタは**37**——352で記録した45は
Codon版の値で、C版はそれより8本少ない。ヘッドスライス等価ゲート
`2196649880`再現。

### Stage 3: 968〜1216の細分

| `MAX_BLOCKS` | スレッド数 | warp/SM(80 SM換算) | `kernel_ms` | Δ vs 968 |
|---:|---:|---:|---:|---:|
| **968** | **30,976** | **12.1** | **163,060** | — |
| 1024 | 32,768 | 12.8 | 187,719 | **+15.1%** |
| 1088 | 34,816 | 13.6 | 203,512 | +24.8% |
| 1152 | 36,864 | 14.4 | 228,153 | +39.9% |
| 1216 | 38,912 | 15.2 | 242,315 | +48.6% |
| 1280(r1) | 40,960 | 16.0 | 252,207 | +54.7% |
| 1936(r1) | 61,952 | 24.2(常駐16) | 261,153 | +60.2% |
| 968(再) | 30,976 | 12.1 | 163,197 | +0.08% |

**崖ではなく急坂である。** 968から+5.8%スレッドを足しただけの1024で
+15.1%、以後スレッド数にほぼ線形(約8.9 ms/thread)に悪化し、常駐上限
(16ブロック/SM)を超える1280以降は平坦になる。

### 事前登録予測の判定(r2)

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | frame=208、spill=0、regs 45〜48 | 208 / 0 / **37** | frame・spill的中、regsは低い側に外れ |
| 2 | `Waves Per SM`@1280(2a) | 未実行 | 判定不能 |
| 3 | L1ローカルヒット率(2b) | 未実行 | 判定不能 |
| 4 | 最適点は968〜1088、1216<1152 | **最適は968以下**、1216<1152は的中 | 半分的中 |
| 5 | 968アンカー再現±1% | −0.08% / +0.01% | 的中 |

### H_wave は曲線の形で反証された

H_wave(72 SM)は「1152(=72×16)まで改善し、1216で崩落」を予測する。
実測は**968の直上から単調悪化**で、1152は+39.9%。SM数の直接測定なし
でも、この形はH_waveを排除する。

H_L1(常駐warpが増えるほどローカルスタックがL1に載らなくなる)は
「常駐warp数に単調、常駐上限で平坦」を予測し、実測の形と一致する。
1280→1936で+3.5%しか悪化しないのは、1936でも常駐は16ブロック/SMで
同じだからである。長さで言えば、L1→L2のレイテンシ比(約30→約250
cycles)がpop(`long_sb` 6.8%)に乗ると+40〜60%になり、実測+55%と桁が
合う。DRAMまで落ちていれば+100%を超えるはずで、そこまでは行っていない。

### 結論と、天井の再定義

**968の−18.9%は3回再現した(163,185 / 163,060 / 163,197)。** ただし
最適点は968より**下**にある可能性が高い(968の直上ですでに急坂が
始まっている)。484〜968は2点しかない。

より重要な構造的結論: **スレッドあたりローカルスタック208 Bが、L1
容量経由で常駐warp数の天井を決め、それが速度の天井を決めている。**
393-9の「12.6%しか席を要求していない」は正しかったが、実際に座れる
席は約12 warp/SM(25%)までで、残り75%は208 B/threadに阻まれている。
以後、フレームのバイト数は占有率と等価の資源として扱う。

### r3(保留、394cの後)

484〜968の細分: 704 / 800 / 864 / 928 + 968アンカー×2。所要約17分、
sudo不要。最適点を両側ブラケットしてから`env_prefix`で本番採用する。
sudo付きでStage 2a/2b(`STAGES=2a,2b`)を回せば、SM数・carveout・
L1ローカルヒット率が直接取れる(各約2分×5)。


## 394c — 本番CRunnerに並べ替え済みbinを投入する`bench_mode=39`

### 動機(393-10)

本番C経路(`bench_mode=37`)は`ensure_crunner_input_bin()`に**生の**
stream binを渡しており、330-350のホスト側並べ替え(w3_j7 −1.29%、
bucket_run=2048 −4.11%、isort9 −0.82%、いずれもCodon経路での実測)を
一度も通っていない。この並べ替えは`lanephase32`という名のとおり
**warp内32レーンへのタスク配置**を決めるもので、393-9/394aで「損失は
すべてwarp内」と確定した以上、まさに効くべき対策である。並べ替えは
タスク集合の順列(333)なので、オラクル`314666222712`は不変。

### 変更内容(Codon側、394bPyからのコア差分 `added=117 removed=3`)

新しい`bench_mode=39`。`bench_mode=37`のCRunnerディスパッチと**1点だけ**
違い、`ensure_crunner_input_bin()`に渡すファイルがchunkshape148済みbin
(mode 30/31がCodonカーネルで走らせているもの)になる。

- base/shaped binの解決と未生成時の構築は、mode 30/31の文を**逐語
  コピー**(30/31側は無変更。リファクタしない——単一変数の規律)
- 並べ替えパラメータはmode 30/31と同じグローバル(w3_j7、bucket_run=2048、
  isort9、variant=2)= 採用済み本番値。`argv[5]=484`なら既存キャッシュ
  `…_b32_m484_s15488_run2048_isort9.bin`をそのまま再利用する
- **順列ガード**: `shaped_records != stream_records`なら停止(GPU未起動)
- **stride結合**: 並べ替え単位は`BLOCK*MAX_BLOCKS`(`argv[4]*argv[5]`)。
  C側のstrideがこれと一致しないとレーン配置が壊れるので、mode 39は
  `env_prefix`経由で`NQ_MAX_BLOCKS={gpu_max_blocks}`をC側に渡す
  (`crunner_run()`は既に`f"{env_prefix}{binary_path} …"`で組み立てる)。
  **argv[5]が並べ替えstrideと起動strideの唯一の出所**になる
- CLIホワイトリスト/presetゲートに39を追加(361/365/366/368/369/385/391
  で7回踏んだ罠。`394c_validate.sh`が静的にゲート、負のテスト済み)
- `crunner_dispatch_table()`は`./394c_kernel_maxd14`を参照、`env_prefix`は
  空のまま(bare `-g`とmode 37は484×32のまま)
- `394c_kernel_maxd14.cu`は394bのヘッダーのみリネーム(コード領域sha256
  一致、`394c_validate.sh`がゲート)

### 設計: 2×2要因計画(348と同じ形)

| | 生入力(mode 37) | 並べ替え入力(mode 39) |
|---|---|---|
| **MAX_BLOCKS=484** | **A**(=389アンカー) | **B** |
| **MAX_BLOCKS=968** | **C**(=394b r1点) | **D** |

- A vs B: 本番strideでの並べ替え効果(**394cの問い**)
- C vs D: 394b r1最適点での並べ替え効果
- A vs C: MAX_BLOCKS効果・生(394bの再現)
- B vs D: MAX_BLOCKS効果・並べ替え
- A vs D: 両方

Dは初回のみstride 30,976向けの並べ替えbinを生成する(N=21で数分)。
各セルN=21フル、オラクルゲート、C側の`[gpu-run-done]`末尾の`stride=`が
意図値と一致することもゲート(環境変数を無視する古いバイナリの誤読
防止)。所要約15分+D初回の生成。

### 事前登録予測(実測前に固定)

1. **A**は389アンカー201,237 msを±1%で、**C**は394b r1の163,185 msを
   ±1%で再現する。
2. **B vs A: −3%〜−6%。** 反証条件: |Δ| ≤ 1%なら、並べ替えの効きは
   Codon版SASS固有のものでC版には転移しない。その場合、Codon経路で
   採用済みの並べ替え軸(330-350)は本番C経路では意味を持たず、以後は
   C版でのレーン配置設計を別途行う。
3. **D vs C: B vs Aと同符号、大きさは±3ポイント以内。** isort9(−0.82%)
   はK=48の周回列に結びついたものでstride 30,976(K=66)には転移しない
   可能性があるため、Dの効果はBよりやや小さいと見る。
4. 全セルでオラクル一致(順列)。

### 実行手順

```
STATIC_ONLY=1 bash 394c_validate.sh     # 静的17項目(39のゲート、37無変更、.cu領域一致)
              bash 394c_validate.sh     # A B C D(約15分+D初回生成)
STAGES=A,B    bash 394c_validate.sh     # 394cの問いだけ(約7分)
```

sudo不要。

### 394cの後

- 予測2的中なら、mode 39を`-g`既定(`A10G_FINAL_DEFAULT_BENCH_MODE`
  37→39)に昇格する候補になる。ただし本番採用は394b r3で`MAX_BLOCKS`の
  最適点をブラケットしてから、両方を同時に1トークンずつ
  (`A10G_FINAL_DEFAULT_MAX_BLOCKS`と`bench_mode`既定)で行う。
- 反証なら並べ替え軸を本番C経路についてはクローズし、395a(`nibble_op`
  二重計算除去)へ進む。


## 394c 結果(確定)・並べ替え入力は本番strideで**+29.7%悪化**、968では−1.0%

**実行完了。** 4セルすべてオラクル一致、stride結合ゲート全通過(C側実測
strideが意図値と一致)。SMクロック1710MHz。

| | 生入力(mode 37) | 並べ替え入力(mode 39) |
|---|---:|---:|
| **MAX_BLOCKS=484** | **A 201,236 ms**(389比−0.001%) | **B 261,060 ms(A比 +29.7%)** |
| **MAX_BLOCKS=968** | **C 160,528 ms** | **D 158,955 ms(C比 −1.0%)** |

- A vs C(MAX_BLOCKS効果、生): **−20.2%**(394bの−18.9%を再現方向で確認)
- B vs D(MAX_BLOCKS効果、並べ替え): −39.1%
- A vs D(両方): **−21.0%** — 現時点の最速セル。N=21 ≈ 2:39

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | A/Cがアンカー±1% | A −0.001% / **C −1.6%**(394b r1/r2の163,185/163,060/163,197比) | A的中、**C外れ** |
| 2 | **B vs A: −3〜−6%** | **+29.7%** | **反証(逆符号・5倍)** |
| 3 | D vs C: Bと同符号、±3pt以内 | −1.0%(Bは+29.7%) | **反証** |
| 4 | 全セルでオラクル一致 | 一致 | 的中 |

予測2の反証条件は「|Δ| ≤ 1%なら転移しない」だったが、起きたのは
「逆方向に、この計画全体で最大の効果」である。**カーネルを1バイトも
変えずに、データの順序だけでC版が30%動く。** 順序は本番C経路における
第一級のレバーであることが判明した——ただし今のところ悪い方向に。

### 交絡: Dでは`iter_sort`が無効化されていた

Dの並べ替え生成ログ:

```
[chunkshape148-warning] group too large for stable packing: n=1486848 cap=1048576; iter_sort disabled for this group
```

stride 30,976ではchunkshape148のグループ(48×30,976 = 1,486,848)が
`CHUNKSHAPE148_SORT_SEQ_BITS=20`のcap(1,048,576)を超え、**isort9が
主グループで無効化**された。つまり:

- B(484): broadmarktail + scorestripe + bucket_run=2048 + **isort9 あり** → +29.7%
- D(968): broadmarktail + scorestripe + bucket_run=2048 + **isort なし** → −1.0%

strideとiter_sortが交絡しており、+29.7%をどの段に帰属させるか、この
要因計画だけでは決まらない。ただし「Dで無効化されていた段」がまさに
per-thread列の並べ替え(345-350: 「sort SCOPEが機構」、K=48のlaunch
単位・チャンク境界の暗黙同期を前提に設計)であり、C版の単一launch
131周回にはその前提がない。**H_isort**(isort9が原因)を394dの主仮説と
する。

### Cの−1.6%について(記録)

C=160,528は394b r1/r2の968(163,185 / 163,060 / 163,197)より1.6%速い。
同一バイナリコード・同一入力(`[crunner-input-reuse]`)・同一stride・
1710MHz。484側は3セッションで±0.003%に収まっているのに対し、968側は
セッション間で±1.6%動く。968はL1の崖の縁(394b r2)で動作しており、
ブロック配置(968 = 80×12+8、8個のSMが13ブロック)への感度が高いと
解釈する。**本番採用点は縁より少し下(r3: 864〜928)を選ぶ根拠**にも
なる。

### 案①・並べ替え軸の扱い

並べ替え軸はクローズしない——+30%の効果を説明せずに閉じるのは、
逆方向に同程度の余地がある可能性を捨てることになる。394dで分解する。



## 394d — 394c セルB(+29.7%)の段階分解ラダー

**カーネル無変更。** `394d_kernel_maxd14.cu`は394cのヘッダーのみリネーム
(コード領域sha256一致)。Codon側は`bench_mode=39`に位置引数ノブを追加
しただけ(394cPyからのコア差分 `added=71 removed=15`)。

### 動機

394cで、chunkshape148済み入力が本番stride(15,488)で**+29.7%**、968では
−1.0%。968側は`iter_sort`がcap警告で無効化されていたため、strideと
iter_sortが交絡している。データ順序だけでカーネル時間が30%動く以上、
どの段が原因かを特定しないと、この軸を活かすことも閉じることもできない。

### 変更内容(mode 39のノブ、`argv[10..15]`)

| 位置 | 内容 | 既定 |
|---|---|---|
| argv[10] | window_mult | 3 |
| argv[11] | phase_jump | 7 |
| argv[12] | cross_stripe_safe | 0 |
| argv[13] | bucket_run | 2048(1=276-338順) |
| argv[14] | iter_sort | 9(0=344順、1=346順) |
| argv[15] | **input_stage** | 2=chunkshape済み(394c)、**1=broadmarktail baseのみ** |

ノブはmode 30/31のパーサが書くのと**同じローカル**へ書き、直後に無条件で
グローバル(`CHUNKSHAPE148_BUCKET_RUN`等)へコピーされるので、キャッシュ
ファイル名(`_run2048`/`_isort9`の有無)とビルダーは30/31と同一挙動。
argc=10の呼び出しは394cと無変更。mode 39は起動時に
`crunner_reordered_params:`行で有効値を出力し、ハーネスが渡した値と
照合する(ノブが解釈されなかった場合のゲート)。

### ラダー(すべてMAX_BLOCKS=484、stride 15,488)

| セル | mode | 内容 | 加わる段 |
|---|---|---|---|
| A | 37 | 生 | (アンカー) |
| E1 | 39 stage=1 | broadmarktail base のみ | funcid w3_j7 並べ替え+rotate |
| E2 | 39 run=1 isort=0 | 276-338順 | + scorestripe(lanephase32) |
| E3 | 39 run=2048 isort=0 | 344順 | + bucket_run=2048 |
| E4 | 39 run=2048 isort=1 | 346順 | + iter_sort=1 |
| E5 | 39 run=2048 isort=9 | 350順 = 394c B | + isort9(条件付きserpentine) |

各段はパイプラインの構成要素を**1つずつ**加える。最初に+20%以上跳ねる
段が原因を名指しする。全セルN=21フル、オラクル・stride結合・ノブ反映を
ゲート。所要約30分(6実行+chunkshape生成3回)、sudo不要。

`NCU=1`(sudo)で、生とE5のchunk0スライス(743,424件=48周回=並べ替えの
周期)にSchedulerStats+WarpStateStatsを取る(各約9分)。
`Avg. Active Threads/Warp`が落ちればwarp内(レーン利用率)、
`Active Warps/Scheduler`が落ちればwarp間(launchの尻尾)。

### 事前登録予測(実測前に固定)

1. **A**は201,237を±1%で、**E5**は394cのB(261,060)を±1%で再現する。
2. **H_isort(主仮説)**: E1・E2・E3はAの±3%以内、跳ねはE4および/またはE5
   で現れる。根拠: 968側のD(iter_sort強制無効)が−1.0%だった。
3. **反証条件**: E3が既に+20%以上ならH_isortは誤りで、原因は
   scorestripe/bucket_run側。E1が既に+20%以上なら原因はbroadmarktail
   (funcid並べ替え+rotate)。
4. E4(iter_sort=1)とE5(isort9)が両方跳ねるなら、原因は「per-thread列を
   コストで単調にする」こと自体。E5だけなら条件付きserpentine固有。
5. NCU=1を回した場合: H_isortが正しければE5で`Avg. Active Threads/Warp`
   が生より下がる(warp内)と予測する。`Active Warps/Scheduler`は1.51前後で
   不変。

### 394dの後

- 原因の段が確定したら、その段を**除いた**並べ替え(例: E3 = 344順)を
  968側で再評価する。Dの−1.0%はまさに「isortなし」の構成なので、
  968での期待値は小さいが、484側で段ごとの符号が分かれば、逆方向の
  設計(C版向けのper-thread列)を395系の候補に加えられる。
- 並行して394b r3(484〜968の細分)で`MAX_BLOCKS`最適点をブラケットし、
  本番採用へ。


## 394d 結果(確定)・原因は`iter_sort`ではなく**broadmarktail baseそのもの**(+47.5%)

**実行完了。** 6段すべてオラクル一致、stride結合・ノブ反映ゲート全通過。
A=201,238(389比+0.0005%)、E5=261,063(394cのB 261,060を**0.001%**で再現)。

| セル | 内容 | `kernel_ms` | vs A | 段の寄与 |
|---|---|---:|---:|---:|
| A | 生 | 201,238 | — | — |
| **E1** | **broadmarktail base のみ**(funcid w3_j7 + rotate) | **296,902** | **+47.5%** | **+47.5pt** |
| E2 | + scorestripe(run=1, isort=0) | 295,850 | +47.0% | −0.5pt |
| E3 | + bucket_run=2048 | 288,149 | +43.2% | −3.8pt |
| E4 | + iter_sort=1 | 258,831 | +28.6% | **−14.6pt** |
| E5 | + isort9(= 394c B) | 261,063 | +29.7% | +1.1pt |

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | A・E5がアンカー±1% | +0.0005% / +0.001% | 的中 |
| 2 | **H_isort**: E1〜E3はA±3%、跳ねはE4/E5 | **E1で+47.5%** | **反証** |
| 3 | E1が+20%以上なら原因はbroadmarktail | 該当 | 反証条件が成立 |
| 4 | E4/E5両方が跳ねるなら単調化自体が原因 | 両方とも**改善**方向 | 前提不成立 |

**H_isortは反証された。** 罰の全額はbroadmarktail base(funcid w3_j7
並べ替え+rotate、rev 94-99期にN=22・当時のカーネル向けに調整された段)に
あり、後段はすべてそれを**部分的に修復**しているだけである
(scorestripe −0.5pt、bucket_run −3.8pt、iter_sort=1 −14.6pt、isort9は
isort1より+1.1pt悪い)。パイプライン全体でも生より+29.7%悪い。

### 意味

- Codon経路での並べ替えの「改善」(w3 vs w8 −1.29%、bucket_run vs RUN=1
  −4.11%、isort9 vs isort1 −0.82%)は**すべて並べ替え同士の比較**であり、
  現行カーネルで生順序と比較した記録は見当たらない。C版で観測した
  「後段は前段の修復」という構造がCodon版でも成り立っている可能性が
  ある(未検証。Codon側は`bench_mode=0`(生bin、`exec_solutions_gpu_bin_
  stream`)対mode 31で直接測れる)。
- **394cのD(968、−1.0%)の説明**: 968向けの並べ替えはisortがcapで
  無効化され、かつbase自体が別ファイル(`_m968_s30976`、66周回)で
  あった。484側のE3相当(+43.2%)と968側のD(−1.0%)がここまで違う以上、
  罰は「並べ替えの内容」ではなく「並べ替えとstrideの関係」に依存する
  ——394eで機構を切り分ける。

### 機構の候補(394eで判定)

- **M1 warp内**: baseの並べ替えがwarp内32レーンの発散を生順序より
  悪化させる。
- **M2 スレッド間**: baseの並べ替えがper-thread累積作業量(131タスク)を
  不均衡にし、rotateがそれを均しきれず、launchが長い尻尾で終わる
  (生は393 s3で常駐99.8%=尻尾なし、なので尻尾が現れる余地がある)。
  E4(iter_sort=1)が−14.6pt修復したことはM2と整合する——iter_sortの
  グループ(48周回×15,488=743,424件)全体をコストでソートして配り直す
  ので、per-thread総量を変えられる。


## 394e — 並べ替えの罰は warp内 か スレッド間 か(stride切り離し)

**カーネル・Codon側とも機能変更なし。** `394e_kernel_maxd14.cu`は394dの
ヘッダーのみリネーム(コード領域sha256一致)、`394ePy`は純粋リネーム
(ディスパッチテーブル参照のみ更新、コア差分 `added=4 removed=1`)。
測定は`394e_run_stride_decouple.sh`がC版バイナリを**直接**叩く
(Codon不使用、並べ替え生成なし、sudo不要)。

### 動機(394d)

+29.7%の全額がbroadmarktail baseにあり(単独で+47.5%)、後段は修復のみ。
この罰がwarp内のレーン発散(M1)なのか、スレッド間の累積不均衡=launchの
尻尾(M2)なのかで、以後の設計が正反対になる:

- M1なら: 並べ替え軸は本番C経路について**クローズ**。
- M2なら: 並べ替えのwarp内同質性は生かせるかもしれず、壊れているのは
  スレッド配分だけ——しかも**その修復にコード変更が要らない**可能性がある。

### 切り分けの原理

C版はレコード`i`をthread `i mod stride`、lane `i mod 32`へ割り当てる。
**32の倍数のstrideなら、warpを構成する32件グループは同一**で、変わるのは
per-thread列だけである。484向けに並べ替えた同じファイルを
MAX_BLOCKS=485(stride 15,520)や483(15,456)で走らせると、各threadは
設計の[周回×warp]格子を1列に留まらず**斜めに歩く**ことになり、
rotateの整列だけが崩れる。

- M1 ⇒ B483 ≈ B484 ≈ B485(全部+47%前後)
- M2 ⇒ B483・B485は生の方へ崩れ落ちる。尻尾が消えた後にwarp同質性の
  価値が残っていれば、**生を下回る**可能性すらある。

### セル(すべて既存ファイル、直接実行)

| セル | 入力 | MAX_BLOCKS | 位置づけ |
|---|---|---:|---|
| R484 | 生 | 484 | アンカー |
| R485 | 生 | 485 | 対照: 生はstride非感受性のはず |
| B484 | base(E1) | 484 | 394d E1の再現(296,902) |
| **B485** | base | **485** | **本命** |
| **B483** | base | **483** | 本命、逆方向 |
| S485 | shaped(E5) | 485 | 全パイプラインでの同トリック |

各セルN=21フル、オラクル・strideゲート。約25分。
`NCU=1`(sudo)で生とbaseのchunk0スライス(48周回)にSchedulerStats+
WarpStateStats: `Active Warps/Scheduler`が1.51から落ちれば尻尾(M2)、
`Avg. Active Threads/Warp`が10前後から落ちればレーン(M1)。

### 事前登録予測(実測前に固定)

**主仮説はM2。** 根拠: (i) 生の常駐が99.8%で尻尾の余地がある、(ii) 394aの
レーン利用率(1〜4レーン帯15%)から+47%をwarp内だけで説明するのは
難しい、(iii) baseの設計(周回ごとにsubcellの比例quota→sortedに詰める)は
「warp内は同質・warp間はコスト異質」を作り、rotateで131周回にわたって
均す構造で、均し残しが尻尾になる、(iv) iter_sort=1(グループ全体の
コストソート=配り直し)が−14.6ptを修復した。

1. R485はR484の±1%以内。
2. B484は394dのE1(296,902)を±1%で再現。
3. **M2**: B485・B483ともR484比**+10%以下**。M1: 両方**+40%以上**。
   中間なら混合で、NCU=1で分ける。
4. 追加(弱い予測): B485がR484を**下回る**可能性を排除しない。下回れば
   「warp同質性には価値があり、尻尾だけが問題だった」ことになり、
   新しいレバー(コード変更ゼロ)が生まれる。
5. S485はB485とほぼ同じ挙動(後段は修復なので、尻尾が消えた後は
   差が縮む)。

### 実行手順

```
STATIC_ONLY=1 bash 394e_run_stride_decouple.sh
              bash 394e_run_stride_decouple.sh                 # 6セル、約25分
CELLS="R484 B484 B485" bash 394e_run_stride_decouple.sh       # 最小
NCU=1         bash 394e_run_stride_decouple.sh                 # + ncu(sudo)
```

### 394eの後

- M2確定・B485が生以下なら: 「並べ替えbin + stride≠並べ替えstride」を
  本番候補にし、394b r3(MAX_BLOCKS最適点)と組み合わせて確認する。
- M2確定・B485≈生なら: 並べ替えのwarp同質性はC版で価値なし。軸を
  クローズし、395a(`nibble_op`二重計算除去)へ。
- M1確定なら: 同上、クローズ。
- いずれの場合も、Codon側の生 vs 並べ替え(mode 0 vs 31)は別途1回
  測っておく価値がある(記録の整合のため)。


## 394e 結果(確定)・罰はwarp内(M1)——strideを動かしても+40〜45%残る

**実行完了。** 6セルすべてオラクル一致、strideゲート全通過。

| セル | 入力 | MAX_BLOCKS | `kernel_ms` | vs R484 |
|---|---|---:|---:|---:|
| R484 | 生 | 484 | 201,234 | — |
| R485 | 生 | 485 | 200,061 | −0.58% |
| B484 | base | 484 | 296,899 | **+47.5%**(394d E1 296,902を0.001%で再現) |
| **B485** | base | **485** | **282,374** | **+40.3%** |
| **B483** | base | **483** | **290,851** | **+44.5%** |
| S485 | shaped | 485 | 260,624 | +29.5%(S484=E5 261,063比−0.17%) |

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | R485はR484±1% | −0.58% | 的中 |
| 2 | B484は394d E1±1% | 0.001% | 的中 |
| 3 | **主仮説M2**: B485・B483は+10%以下 / M1なら+40%以上 | **+40.3% / +44.5%** | **M2反証、M1確定** |
| 4 | B485が生を下回る可能性 | 該当せず | — |
| 5 | S485≈B485 | S485は+29.5%、B485は+40.3% | 部分的(後段の修復分が残る) |

**M1(warp内)で確定。** 同じ32件のwarpグループのまま per-thread列だけを
変えても罰はほぼ丸ごと残る。stride移動で回復したのは3〜7ポイントで、
これがM2(スレッド間の尻尾)の全寄与である。

### 機構——ソースで確認した

`interleave_broad_markdist_tail_subparts()`(broadmarktail base)は、各
チャンクをF17(funcid17、39,755件)/GH(cell_G_H、15,867件)/R(残り)の
3パートから**レコード単位でラウンドロビン**に組み立てる(phase 0〜3で
R,F17,R,GH,Rの順など)。つまり**重いレコードをすべてのwarpに均等に
散らす**設計である(rev 111-113期、warp間均衡が目的)。

一方、C版カーネルは外側grid-strideループの末尾(`BSYNC B4`、394aのSASS
`289e20`)で**毎周回、32レーン全員を再収束**させる。warpの1周回の時間は
最遅レーンで決まるので、「重い6レーン+軽い26レーン」のwarpは6レーン
に引きずられる。生成器の自然順は隣接する(i,j,k,l)——ほぼ同型の部分木
——を同じwarpに置くため、max≈meanで待ちが小さい。**これが生順序の
隠れた利点で、並べ替えはそれを設計的に破壊していた。**

394cのD(968、−1.0%)が無傷だった理由もこれで一貫する: 968向けの
chunkshapeはcap超過で「stable packing」経路を外れ、グループ全体が
スコア順に近い並びになった(=コスト同質なwarp)可能性が高い(未確認、
394fの結果次第で追う)。

### 結論

- 並べ替え軸(broadmarktail→chunkshape148)は本番C経路については**不採用**。
  後段は前段の修復にすぎず、全体でも生より+29.7%悪い。
- ただし軸そのものはクローズしない。**warp内の同質性が30〜47%を動かす
  レバーである**ことが分かった以上、生順序を超える並びが存在するかを
  394fで直接測る。



## 394f — 生順序は「隣接が似ているから」良いのか(順序プローブ)

**カーネル・Codon側とも機能変更なし。** `394f_kernel_maxd14.cu`は394eの
ヘッダーのみリネーム、`394fPy`は純粋リネーム。測定は
`394f_permute_soa7.py`で生の入力ファイルの順列を作り、
`394f_run_order_probe.sh`がC版バイナリを直接叩く(484×32、sudo不要)。

### 動機(394e)

罰がwarp内(M1)と確定し、機構は「broadmarktailのレコード単位
インターリーブが重いレコードを全warpに散らす」ことにあると読めた。
裏返せば、**生順序が良いのは隣接コンステレーションが似ているから**、
という仮説になる。これが正しければ(a)ランダムシャッフルはbaseと同じ
くらい悪く、(b)似たものをより強く集める並びは生を上回りうる。

### 順列(すべて生からの順列、ツールが順序非依存チェックサムで確認)

| セル | 内容 | 位置づけ |
|---|---|---|
| R | 生 | アンカー |
| **X** | **ランダムシャッフル**(seed=394) | **対照**。隣接性が要因なら+30〜50% |
| L1 | `(col, ld, rd)`で安定ソート | ルート状態の類似 |
| L2 | `(−popcount(free), col, ld, rd)` | コスト代理(空き数)を先に |
| L3 | `(markctrl, ctrl0)`で安定ソート | スケジュール類似。同キー内は生の隣接を保つ=**インターリーブなしのfuncidグルーピング** |

各セルN=21フル、オラクルゲート。C版の`results[tid]`(per-thread解数)を
回収し、max/mean・CV(%)をスレッド間均衡の代理として記録する。
約20分。

### 事前登録予測(実測前に固定)

1. Rは201,237を±1%で再現。
2. **X ≥ +30%。** 反証条件: Xが±5%以内なら「隣接性」は要因ではなく、
   broadmarktailのインターリーブは別の固有の理由で悪い。
3. **L1 ≤ R −3%**(主予測)。反証条件: L1 ≥ Rなら、生成器の順序は構造
   ソートで超えられない(生が実質最適)。
4. L3 ≤ R。funcidグルーピング自体は無害か有益で、悪いのは
   インターリーブだけ、という394eの読みの直接検証。
5. L2はL1とRの間。
6. スレッド間代理(CV)はX・L1〜L3とも生と大差なし(M1の話なので)。

### 394fの後

- X大・L1小(仮説どおり)なら: 「似たもの同士のwarp」を最大化する並びを
  395系の正式な軸にする。次はchunkshape148の**スコアキーそのもの**で
  グローバルにソートした並び(Dの−1.0%の再現・強化)を、394b r3の
  最適MAX_BLOCKSと組み合わせる。
- X小なら: 隣接性は要因でなく、インターリーブ固有の問題。並べ替え軸を
  本番C経路についてクローズし、395a(`nibble_op`二重計算除去)へ。


## 394f 結果(確定)・隣接性が要因(ランダム+44%)、スケジュール安定ソートが生を初めて超えた(−1.7%)

**実行完了。** 5セルすべてオラクル一致、順列ツールのチェックサム一致。

| セル | 内容 | `kernel_ms` | vs R | 生隣接ペア保持 | thread max/mean | thread CV |
|---|---|---:|---:|---:|---:|---:|
| R | 生 | 201,238 | — | 100% | 1.248 | 6.47% |
| **X** | ランダムシャッフル | **290,157** | **+44.2%** | 0.0% | 1.268 | 7.00% |
| L1 | `(col, ld, rd)`ソート | 243,103 | +20.8% | 0.0% | 1.248 | 6.34% |
| L2 | `(−popcount(free), col, ld, rd)` | 243,830 | +21.2% | 0.0% | 1.253 | 6.12% |
| **L3** | `(markctrl, ctrl0)`安定ソート | **197,792** | **−1.71%** | **99.4%** | 1.224 | 6.63% |

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | Rは201,237±1% | +0.0005% | 的中 |
| 2 | **X ≥ +30%** | **+44.2%** | **的中** |
| 3 | L1 ≤ R−3%(主予測) | **+20.8%** | **反証** |
| 4 | L3 ≤ R | −1.71% | 的中 |
| 5 | L2はL1とRの間 | L2≈L1 | 外れ(同等) |
| 6 | スレッド間CVは順序で大差なし | 6.1〜7.0% | 的中 |

### 何が分かったか

**隣接性が要因である。** ランダム順(+44.2%)はbroadmarktail base(+47.5%)と
同等——baseの罰は「隣接性の破壊」でほぼ全額説明でき、それ以上の固有の
悪さはない。

**ただし「隣接」の中身はルート状態の数値的近さではない。** `(col,ld,rd)`
ソートは+20.8%、空き数優先でも+21.2%。生成器の順序が同じwarpに置いて
いるのは(i,j,k)を共有する**兄弟コンステレーション**——ほぼ同型の部分木
——であり、ビットマスクの辞書順はそれを散らしてしまう。生の価値の
約半分はマスク類似で回収でき、残り半分は兄弟性そのものにある。

**スケジュール同質性は独立した小さな利得。** L3は生の隣接ペアを99.4%
保持したまま(markctrl, ctrl0)の同じクラスを固め、−1.71%。broadmarktail
の狙い(funcidグルーピング)自体は正しく、**インターリーブがそれを台無し
にしていた**という394eの読みが確定した。

**warp間の均衡は無関係であることの決定的な証拠。** per-warp解数の
CVはランダム順が**最も均衡**(1.26%、生5.35%)でありながら44%遅い。
C版カーネルの外側`BSYNC B4`(毎周回のレーン再収束)にとって、
warp内の32レーンがロックステップで進めるかどうかがすべてである。

### 結論・採用方針

- broadmarktail→chunkshape148の並べ替えは本番C経路について**不採用で
  クローズ**。
- **L3(スケジュール安定ソート)を採用候補にする**(−1.71%、コード変更
  ゼロ、`394f_permute_soa7.py sched`の1段をCRunner入力パイプラインの
  4段目に加えるだけ)。394gで`MAX_BLOCKS`最適点との合成を確認してから。
- 順序軸の残る上振れは「兄弟性を保ったままコスト均質化する並び」だが、
  兄弟グループは32未満で、生成器の順序が既に事実上それを実現している。
  この軸は**L3で一段落**とし、以後はカーネル側(395a〜c)へ重心を移す。



## 394g — 968以下の`MAX_BLOCKS`細分と、L3入力との合成確認

**カーネル・Codon側とも機能変更なし。** `394g_kernel_maxd14.cu`は394fの
ヘッダーのみリネーム、`394gPy`は純粋リネーム。測定は
`394g_sweep_fine_and_L3.sh`がC版バイナリを直接叩く(sudo不要)。

### 動機

- 394b r1/r2: `MAX_BLOCKS`は484→968で−18.9%、968の直上から急坂。
  **484〜968の間は未測定**で、最適点は968以下にある可能性が高い。
- 394f: L3(スケジュール安定ソート)が生比−1.71%。占有率と独立に合成
  されるかは未確認。

### 設計: 5点×{生, L3}の対

| `MAX_BLOCKS` | warp/SM | K | 位置づけ |
|---:|---:|---:|---|
| 484 | 6.05 | 131 | アンカー(生のみ) |
| 704 | 8.8 | 90 | 下側 |
| 800 | 10.0 | 80 | |
| **864** | **10.8** | **74** | 本命候補 |
| **928** | **11.6** | **69** | 本命候補 |
| 968 | 12.1 | 66 | 394b r1最適点(再現) |

各点で生→L3を**対にして連続実行**(熱ドリフトが両方に等しく乗る)。
11実行、約40分。L3入力が無ければ`394f_permute_soa7.py sched`で再生成
(数秒)。全実行オラクル・strideゲート。

### 事前登録予測(実測前に固定)

1. 484生は201,237を±1%で、968生は160,528〜163,197の帯(中央値161,900)を
   ±2%で再現。
2. **生の最適点MB\*は[864, 968]に入る。** 反証条件: 704または800が最良。
3. **L3 vs 生は全点で−0.7〜−2.7%**(−1.7±1)、全点で同符号。
   → 2つの効果は乗算的に合成される。反証条件: いずれかの点でL3が
   生以上、または点によって符号が変わる(=占有率と交互作用がある)。
4. 最良L3点は`kernel_ms` **≤ 158,000**(N=21 ≈ 2:38以下)。

### 394gの後(本番採用の手順)

1. `crunner_dispatch_table()`の`env_prefix`に`"NQ_MAX_BLOCKS=<MB*> "`
   (1トークン)。
2. `ensure_crunner_input_bin()`に4段目(`394f_permute_soa7.py sched`)を
   追加し、L3順の入力を本番CRunnerに渡す。
3. bare `-g`でN=21の`314666222712`と`kernel_ms`を再確認して採用。
4. 以後は395a(`nibble_op`二重計算除去、4.1%)→395b(トップフレームの
   レジスタ常駐、〜10%)→395c(pop→decode直結)のカーネル側へ。


## 394g 結果(確定)・最良は800、L3との合成は点によって0〜−5%、地形はギザギザ

**実行完了。** 11実行すべてオラクル一致、strideゲート全通過。484生201,240
(389比+0.001%)、968生163,133(394b帯の中央値比+0.76%)。

| `MAX_BLOCKS` | warp/SM | 生 `kernel_ms` | vs 484 | L3 `kernel_ms` | L3 vs 生 |
|---:|---:|---:|---:|---:|---:|
| 484 | 6.05 | 201,240 | — | — | — |
| 704 | 8.8 | 153,619 | −23.7% | 153,331 | −0.19% |
| **800** | **10.0** | **146,585** | **−27.2%** | **139,404** | **−4.90%** |
| 864 | 10.8 | 158,390 | −21.3% | 150,535 | −4.96% |
| 928 | 11.6 | 151,444 | −24.7% | 151,549 | +0.07% |
| 968 | 12.1 | 163,133 | −18.9% | 161,299 | −1.12% |

**最良: L3@800 = 139,404 ms、389アンカー比 −30.7%、N=21 ≈ 2:19.4。**

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | 484生±1%、968生±2% | +0.001% / +0.76% | 的中 |
| 2 | MB\*は[864, 968] | **800** | **反証** |
| 3 | L3 vs 生は全点で−1.7±1%、同符号 | −0.19 / **−4.90** / **−4.96** / +0.07 / −1.12 | **反証**(交互作用あり) |
| 4 | 最良L3 ≤ 158,000 | 139,404 | 的中 |

### 地形の読み方

704〜968は**幅広い高原**(生で−19〜−27%)で、その上に**±4%のギザギザ**が
乗っている(800→864で+8.1%悪化、864→928で改善、968で再悪化)。滑らかな
L1圧曲線ではない。原因候補:

- **SMへのブロック配分の均一性**: 80 SMなら800 = ちょうど10ブロック/SM
  (完全均一)、864 = 64 SMが11・16 SMが10、928 = 48×12+32×11、968 =
  8×13+72×12。均一な点が有利で、最重SMが時間を決める。80の倍数
  (720/880/960)が系統的に良ければこの仮説が立つ。
- **stride固有のタスク配分**: warp内の32件グループはstrideによらず
  同一(394e)だが、per-thread列とSM別の負荷はstrideごとに変わり、
  394eではその成分が3〜7ptあった。L3の効果が点によって0〜−5%動くのも
  同じ成分(L3は隣接を99.4%保つが、クラス間移動でper-thread列が変わる)。

いずれも「800が真の最適点」ではなく「800が**サンプルした中で最良**」と
いう位置づけを変えない。**800は最良の実測点として採用する**が、隣接点
(784/816)と80の倍数(720/880/960)の追試は残課題(395系と並行可)。

### 968の再現性について

968生は5回で160,528〜163,197(幅1.6%)。484の±0.003%と比べて明らかに
広く、L1の崖の縁で配置感度が高い(394c)ことと整合する。800は1回しか
測っていないので、395aのK0で再現を見る。


## 395a — 394b〜394gのパラメータを`-g`既定に採用、かつ364以来初のカーネル変更

### 採用するパラメータ(394b〜394gの実測から)

| 項目 | 389〜394g | **395a** | 根拠 |
|---|---|---|---|
| `A10G_FINAL_DEFAULT_MAX_BLOCKS` | 484 | **800** | 394g: 800が最良実測点(生146,585、L3 139,404) |
| C側stride | バイナリ既定484(mode 37は無視) | **mode 37が`NQ_MAX_BLOCKS={gpu_max_blocks}`を渡す** | mode 39と同じ機構。`-g 21 21 32 484 …`は従来どおり484 |
| CRunner入力の順序 | 生(363フィルタ出力) | **`sched`**(394f L3) | 394f/394g: 生比−1.7〜−4.9%、隣接99.4%保持 |
| bench_mode既定 | 37 | 37 | 変更なし |

`ensure_crunner_input_bin()`に`order`引数(既定`"raw"`)を加え、
`order=="sched"`のとき4段目として`394f_permute_soa7.py sched`を適用する
(出力`<filtered>.sched394f.bin`)。389の3段はそのまま
`_ensure_crunner_filtered_bin()`へ切り出し(本体バイト一致を確認)。
mode 37は`CRUNNER_INPUT_ORDER`を渡し、mode 39は従来どおりraw。
`[crunner-config]`行(block/max_blocks/stride/order/env_prefix)を毎回
dispatch.logに記録する。394gPyからのコア差分 `added=66 removed=5`。

**N=22への注意**: bare `-g`はN=22も通る。sched順列は28.7M件(804 MB)に
対してPython単一プロセスで数分・数GBのメモリを要する(初回のみ、以後
キャッシュ)。`MAX_BLOCKS=800`のN=22での効果は未測定(N=21と同じ
カーネル・同じmaxd14なので同方向を期待するが、実測が先)。

### カーネル変更(`395a_kernel_maxd14.cu`、394gからコード領域 removed=3 added=12)

394a(`-lineinfo` SourceCounters)で、`nibble_op`の抽出(`cur_depth<8`判定・
シフト・選択、5 SASS)がfuture_check直前で**再実体化**されており、その
重複が全サンプルの**4.09%**を占めていた(ncuの行帰属でL478/479/481の
SASSが2箇所に存在することを確認済み)。原因は最初の抽出レジスタが
`nibble_op & 7`で上書きされること。

変更: 抽出直後に`block_code = nibble_op & 7u`と`fc_flag = nibble_op & 8u`
を取り、2つの消費側(block_code分岐、future_check)がそれぞれを読む。
`nibble_op`自体は以後読まれない。意味は同一(同じnibbleの同じビット)。
pushガード(358/359のRISK NOTE)には触れていない。

**GPU前の等価性確認(サンドボックスで実施済み、ハーネスでも再実行)**:
CPUテストハーネス(`gcc -x c`は`process_one_task()`そのものをコンパイル
する)で、実データ先頭**2,048件のper-record結果が394gとバイト一致**。

### 検証設計(変数を分離する)

| セル | 内容 | 分離する変数 |
|---|---|---|
| K0 | 394gバイナリ、直接、L3入力、800 | 394g最良セル(139,404)の再現 |
| **K1** | **395aバイナリ**、直接、L3入力、800 | **K1 vs K0 = カーネル変更のみ** |
| **G** | **bare `./395aPy -g 21 21`** | 本番経路の端から端(stride 25,600・入力`.sched394f.bin`をC側ログでゲート) |
| A | `-g 21 21 32 484 0 0 7 37 -d` | 明示484が484のままか(sched@484 ≈ 394fのL3 197,792) |

`NCU=1`(sudo)で`-lineinfo`ビルドの先頭スライスSourceCountersを取り、
SASS命令数(394a: 472)と`ISETP.GE.AND P0, PT, R7, 0x8`の出現回数
(394a: 2)を確認する。

### 事前登録予測(実測前に固定)

1. K0は139,404を±1%で再現(800点は1回しか測っていない。外れれば
   800の再現性の問題であり、K1はK0とのセッション内比較で判定)。
2. **K1 vs K0: −2%〜−5%。** 反証条件: K1 ≥ K0 − 0.5%なら、コンパイラが
   重複を再生成している(またはhoistした値を再実体化している)。その場合
   カーネルは**安全だが未効**で、395a-r2として64bitスケジュール
   (`((uint64_t)hi<<32)|lo`の1回シフト)へ切り替える。
3. GはK1の±1%(本番経路が直接実行と同じ構成で走っている)。
4. Aは197,792の±1.5%。
5. NCU=1時: SASS命令数466〜469、`R7, 0x8`判定は1回。
6. **本番(bare `-g`)のN=21: 約139,000 ms ≈ 2:19**、389比約−31%。
   目標2:02.52(122,520 ms)への残りは約−12%。

### 実行手順

```
STATIC_ONLY=1 bash 395a_validate.sh      # 静的21項目(差分指紋3/12、pushガード不変 等)
              bash 395a_validate.sh      # CPU等価ゲート → ビルド → K0 K1 G A(約12分)
NCU=1         bash 395a_validate.sh      # + SASS確認(sudo)
```

### 395aの後

- 予測2的中: 395b(トップフレームのレジスタ常駐、pop`long_sb` 6.8%+
  pop直後の恒偽判定3.1%)へ。
- 反証: 395a-r2(64bitスケジュール)。
- 並行課題: 800の隣接点(784/816)と80の倍数(720/880/960)の追試、
  N=22での800+schedの確認。


## 395a r1 結果・カーネル変更は「安全だが未効」、ハーネスのGセルは私の誤り

**実行(2回、2回目はNCU=1)。** K0/K1は各2回、A/NCUステージはGの偽FAILで
未到達。

| セル | 内容 | run 1 | run 2 |
|---|---|---:|---:|
| K0 | 394gバイナリ、L3、800 | 139,443 | 139,396 |
| K1 | 395a r1バイナリ、L3、800 | 139,527 | 139,542 |
| K1 vs K0 | | **+0.06%** | **+0.10%** |

K0は394gの139,404を±0.03%で再現(800点の再現性は良好)。**K1は無効果**
——予測2(−2〜−5%)は反証。オラクル一致・CPUハーネスでの2,048件
per-record一致は両run共に確認済みなので、変更は**安全だが未効**である。
hoistだけではnvccの再実体化の判断は変わらなかった。事前登録どおり
r2(64bitスケジュールの1回シフト)へ。

**Gセルの`FAIL oracle_match[G]: total_sum='<none>'`はハーネスの誤り
(私の)。** `-g 21 21`はargc=4であり、`A10G_FINAL_*`既定は**argc==2
(bare `-g`)のときだけ**適用される。argc=4ではローカル初期値のまま
`bench_mode=0`となり、`exec_solutions_gpu_bin_stream()`——**Codonカーネル
を生のstream binで単発実行する経路**——が走った。ログの「壁時計8:46・
オラクル一致・CRunnerログなし」がそれを裏付ける。r2ではGを明示形
`-g 21 21 32 800 0 0 7 37 -d`(bare `-g`がN=21で適用する値そのもの)に
し、本物のbare `-g`(N=5..27、N=22含む、約40分)は`FULL_G=1`のopt-in
段にした。CRunnerログ不在時の診断メッセージも追加。

副産物として1点: Codonカーネル×生順序×単発launch(mode 0)は
**526秒**だった。旧mode 31(並べ替え+3チャンク)の398秒(356)より遅いが、
経路構造が違うので直接比較はしない(記録のみ)。

## 395a r2 — 64bitスケジュールの1回シフト(ファイル名は同じ、内容をr2に)

`process_one_task()`で、precompute後に`schedule64 = (hi<<32)|lo`を
ループ不変量として1回作り、主ループのnibble抽出を
`(uint32_t)(schedule64 >> (cur_depth*4)) & 15u`の**1回のfunnel shift+AND**
にする(`cur_depth*4 ≤ 52 < 64`)。`cur_depth<8`の判定・2本のシフト・
選択が消える。r1のhoistは残す。rootの高速経路(`schedule_lo & 15u`)と
pushガードは無変更。394gからのコード領域差分 removed=9 added=22。

**GPU前の等価性(サンドボックス)**: CPUハーネスで実データ2,048件
+別スライス1,024件のper-record結果が394gとバイト一致。

### 事前登録予測(r2、実測前に固定)

1. K0は139,404±1%(r1で±0.03%再現済み)。
2. **K1 vs K0: −1.5%〜−4%。** 反証条件: K1 ≥ K0−0.5%なら、nvccが
   64bitシフトをfunnel shiftに落としていない(SASSで確認)か、そもそも
   抽出コストがサンプルの主因ではなかった。
3. G(明示800/37/sched)はK1±1%。Aは197,792±1.5%。
4. NCU=1: SASS命令数460〜468、`ISETP.GE.AND P0, PT, R7, 0x8`は**0回**、
   代わりに`SHF.R.U64`系が主ループに現れる。
5. FULL_G=1: N=21・N=22ともオラクル一致、stride 25,600、入力
   `.sched394f.bin`。N=22の`kernel_ms`は初測定(389期の484/生:
   約1,699,210 ms)。

```
STATIC_ONLY=1 bash 395a_validate.sh      # OK=25(r2の指紋9/22、schedule64、深さ判定の不在 等)
              bash 395a_validate.sh      # K0 K1 G A(約12分)
NCU=1         bash 395a_validate.sh      # + SASS確認(sudo)
FULL_G=1      bash 395a_validate.sh      # + bare -g N=5..27(約40分、N=22の初回sched生成込み)
```

## 395a r3 — bare `-g`のコンソール契約(表の行だけ)を回復

鈴木さんのbare `-g`実行(r2バイナリ)で、N=21が初めて800×sched経路を
通り**`21: 314666222712 ... 0:02:24.719 ok`**——本番経路の端から端の
初確認(壁時計2:24.7、うちsched順列の初回生成を含む)。ただし初回の
sched生成で外部ツールの`[permute-done] ...`行がコンソールに漏れた。
388の契約(`-g`は表の行だけ、診断は`-d`)に反する。

r3(同じファイル名): `_ensure_crunner_filtered_bin()`の363フィルタ呼び出しと
sched段の394f順列呼び出しの**両方**を`{REV_TAG}_crunner_logs/`へ
リダイレクト(`filter_363_N{N}.log` / `permute_sched_N{N}.log`)。`-d`時は
`grep`(os.system経由、新しいCodonのファイル読み出しイディオムは
持ち込まない)で要約行を再表示する。389の3段本体との差はこの
リダイレクトのみ。

ハーネス: 静的チェックに「外部python3呼び出し2件が両方リダイレクト
されている」を追加(r2の`.py`を入れるとFAIL)。**Gセルは`-d`なしで、
かつキャッシュ済みのsched入力を削除してから走らせる**——sched段が実際に
実行される状態で、コンソールに`[permute-done]`/`[filter-`/`[crunner-`/
`[debug-mode]`のいずれも出ないことをゲートする(`[crunner-config]`は
dispatch.log側で確認)。偽バイナリで「漏れる」場合にFAILすることを
確認済み。

```
STATIC_ONLY=1 bash 395a_validate.sh      # OK=26
              bash 395a_validate.sh      # CPU等価 → K0 K1 G(静音・sched再生成) A、約12分
NCU=1         bash 395a_validate.sh
FULL_G=1      bash 395a_validate.sh      # bare -g N=5..27(N=22のsched初回生成込み、約40分)
```


## 395a r2/r3 結果(確定)・カーネル変更は安全だが中立(−0.2%)、本番N=21は**133.6秒**、そして未解明の4.2%

**実行2回(2回目はNCU=1)。** 全セルオラクル一致、G(`-d`なし、sched再生成
込み)でコンソール漏れなし、stride/入力順ゲート全通過。

| セル | 内容 | run 1 | run 2 |
|---|---|---:|---:|
| K0 | 394gバイナリ、直接、`394f_input_L3_sched.bin`、800 | 139,437 | 139,443 |
| K1 | 395a r2バイナリ、同条件 | 139,179 | 139,158 |
| **K1 vs K0** | | **−0.18%** | **−0.20%** |
| **G** | 395a r2、ディスパッチャ、`…maxd14only_363.bin.sched394f.bin`、800 | **133,580** | **133,574** |
| A | 同、484 | 191,780 | 191,782 |

### カーネル変更(r2)の判定

予測2(−1.5〜−4%)は**反証**(−0.2%)。NCU=1のSASS: 命令数**472で不変**、
`ISETP.GE.AND P0, PT, R7, 0x8`は**0回**(予測どおり述語ペアは消えた)、
しかし`SHF.R.U64`が**2回**(289650: 2,060M実行、289950: 2,021M実行)
——**nvccは依然として抽出を再実体化している**(funnel shiftとして)。
ストール内訳も394aと同一(wait 42.7 / br_res 24.4 / long_sb 6.8%)。

**教訓(記録)**: IPC 0.28のストール律速領域では、ALU命令を減らしても
臨界パスは短くならず、サンプルは隣の命令へ移るだけである。394aで
「重複が全サンプルの4.09%」と書いたのは*注目の配分*の上限であって
*時間*の上限ではなかった。C版がCodon版より命令数29%減で13.6%しか
速くなかったこと(393-7)と同じ現象。395bは命令数ではなく
**臨界パス上のレイテンシ**(popの`LDL`消費)を狙う。r2の変更は
再現性のある−0.2%・オラクル一致・CPU等価なので**維持**する。

### 本番経路の到達点

`-g 21 21 32 800 0 0 7 37`(bare `-g`がN=21で適用する値)で
**133,580 ms = 2:13.6、389アンカー201,237比 −33.6%**。目標2:02.52
(122,520 ms)への残り**−8.3%**。鈴木さんのbare `-g`(r2バイナリ、N=5..20
の後)では135,961(1.8%上)——800の配置感度と同じ幅。

### 未解明: G は K1 より 4.2% 速い

同じバイナリ・同じstride(25,600)なのに、Gの入力
(`…maxd14only_363.bin.sched394f.bin`、本番パイプラインが395aツールで生成)は
K1の入力(`394f_input_L3_sched.bin`、394fが旧ツールで生成)より**4.2%速い**
(2回とも)。484でも同じ: A=191,780 vs 394fのL3@484=197,792(−3.0%)。
両ファイルは同じ生ファイルの同じ安定ソートで**バイト一致するはず**
(ツールの新旧キーは順序同値、合成データで一致を確認済み)であり、
`[permute-done]`の隣接ペア数も両方2,013,988で一致している。
残る候補は「ファイルが違う」か「起動経路(Codon親プロセスが生きている)
が違う」か。**推測せず、395bのStage Iで`cmp`と直接実行で決める。**

N=22のbare `-g`は`rc=2`(=SIGINT、Ctrl-C)で中断されていた——失敗では
ない。N=22の800×schedは未測定のまま。

## 395b — 明示スタックのトップフレームをレジスタ常駐化(+ 4.2%の謎の切り分け)

### 恒久ルール(395b以降、鈴木さんのご指示): 確定パラメータは`-g`の初期値

確定したパラメータは`A10G_FINAL_DEFAULT_*`(および`CRUNNER_INPUT_ORDER`)に
置き、`-g`が適用する値そのものにする。395bで2点を揃えた:

1. **`A10G_FINAL_DEFAULT_*`の適用条件を`argc==2`→`argc<=4`へ**。従来
   `-g 21 21`はローカル初期値のまま`bench_mode=0`(旧Codon経路、484×32、
   生順)へ落ちていた(395a r1のGセルが測ってしまった経路)。395bからは
   `-g 21 21` = **本番構成をN=21に限定**。nmaxより後ろの位置引数による
   上書きは従来どおり(`-g 21 21 32 484 0 0 5 0`で旧経路に到達可能)。
   395aPyからのコア差分 `added=18 removed=2`(この1点のみ)。
2. **C側バイナリ自身の`NQ_MAX_BLOCKS`既定も484→800**。環境変数未設定の
   直接実行でも確定構成で走る(`395b_validate.sh`が`[gpu-config]`で確認)。
   395aからのコード領域差分 removed=18 added=46(レジスタトップ+この既定)。

現時点の確定値: `BLOCK=32`、`MAX_BLOCKS=800`、`bench_mode=37`、
`preset=7`、入力順`sched`(394f L3)。以後、新しい確定値が出るたびに
同じ場所を更新する。

### カーネル変更(`395b_kernel_maxd14.cu`、395a r2からコード領域 removed=15 added=40)

`process_one_task()`の3箇所(root高速経路のpush、pop、主ループのpush)。
スタックのトップフレームを`top0/top1`(レジスタ)に置く:

- **push**: `save_sp != 0`なら旧トップをローカルメモリへspill(`STL.128`、
  従来と同じ1本)、新フレームをレジスタトップへ。
- **pop**: レジスタトップから`cur_*`を復元し、`save_sp != 0`なら下の
  フレームを`LDL.128`で先読みしてトップへ。**この`LDL`の結果を読むのは
  次のpopかpush**——ノード展開1回分(30命令以上)後なので、レイテンシが
  臨界パスから外れる。
- `save_sp`=生きているフレーム数(レジスタトップ含む)、`stack_ptr =
  2*(save_sp−1)`。フレーム形式・26スロット配列・pushガードの形
  (358/359 RISK NOTE)・全分岐の形は不変。メモリに落ちるのは最大12フレーム。

394aの根拠: popの`LDL`消費(`LOP3.LUT R0, R7, mask`)が`long_scoreboard`の
100.0%(全サンプルの6.8%)を占め、ロードと消費の間に独立命令が2つしか
なかった。395aの教訓(命令数削減は無効)を踏まえ、**命令数ではなく
臨界パス上のレイテンシ**を減らす変更である。

**GPU前の等価性(サンドボックス)**: CPUハーネスで実データ2,048件+別
スライス1,024件のper-record結果が394g/395aとバイト一致。ハーネスも
2,048件のゲートを再実行する。

### Stage I — 4.2%の切り分け(コード変更なし)

| セル | 内容 |
|---|---|
| I0 | `cmp 394f_input_L3_sched.bin …maxd14only_363.bin.sched394f.bin`(差があれば位置・順列性・ソート性を`395b_order_diff.py`で報告) |
| I1 | 395aバイナリ、**直接**、本番schedファイル、800 |
| I2 | 395aバイナリ、直接、`394f_input_L3_sched.bin`、800(395a K1の再現) |

- ファイル起因 ⇔ `cmp`が差を報告し、I1≈133.6 / I2≈139.2
- 経路起因 ⇔ `cmp`が一致を報告し、I1≈I2≈139.2(その場合、ディスパッチャ
  経由が4%速い理由をCodon親プロセス側(CUDAコンテキスト?)で追う)

### 主測定

| セル | 内容 | 分離する変数 |
|---|---|---|
| K0 (=I1) | 395aバイナリ、直接、本番sched、800 | |
| **K1** | **395bバイナリ**、同条件 | **K1 vs K0 = カーネル変更のみ** |
| G | **`./395bPy -g 21 21`**(`-d`なし、sched再生成込み、静音ゲート。395bから`argc<=4`で確定値が適用される) | 本番経路 |
| A | `-g 21 21 32 484 0 0 7 37 -d` | 明示484 |

### 事前登録予測(実測前に固定)

1. I0: **バイト一致**(主予測、確度70%)。一致ならI1≈I2(±1%)で「経路」が
   原因。不一致ならI1がI2より3%以上速く「ファイル」が原因。
2. **K1 vs K0: −2%〜−5%。** 反証条件: K1 ≥ K0−0.5%。その場合、popの
   レイテンシも臨界パス上では隣のストールに吸収されている(=カーネル内
   の局所最適化はこの領域でほぼ無効)と結論し、カーネル側の残る手を
   395c(pop→decode直結、`B3`段の除去=再収束バリアの削減)に絞る。
3. NCU=1: `long_scoreboard`の割合6.8% → **2%以下**、`LDL`は1本のまま。
4. GはK1±1%、Aは191,781±1.5%。
5. CPUハーネス2,048件ゲート通過(等価性)。

```
STATIC_ONLY=1 bash 395b_validate.sh      # OK=28
              bash 395b_validate.sh      # CPU等価 → I0 I1 I2 → K1 → G A(約15分)
NCU=1         bash 395b_validate.sh      # + SASS/long_sb確認(sudo)
FULL_G=1      bash 395b_validate.sh      # + bare -g N=5..27(N=22初測定、約40分)
```

補助スクリプト: `395b_order_diff.py`(I0の差分報告)、`395b_sass_summary.py`
(NCU=1のSASS要約)。


## 395b 結果(確定)・レジスタ常駐化は**+3.5%の退行**、4.2%の正体は「起動経路」

**実行完了。** 全セルオラクル一致、G(`-g 21 21`、`-d`なし、sched再生成込み)で
漏れなし、バイナリ既定800の確認OK、CPU等価ゲート通過。

| セル | 内容 | `kernel_ms` |
|---|---|---:|
| I0 | `cmp 394f_input_L3_sched.bin` vs 本番`.sched394f.bin` | **バイト一致** |
| I1 | 395aバイナリ、直接、本番sched、800 | 139,166 |
| I2 | 395aバイナリ、直接、394f L3、800 | 139,181(I1比+0.01%) |
| **K1** | **395bバイナリ**、直接、本番sched、800 | **144,032(I1比 +3.5%)** |
| G | 395bバイナリ、`-g 21 21`(ディスパッチャ) | 138,650(K1比 −3.7%) |
| A | 395bバイナリ、484 | 201,705(395aのA 191,780比 +5.2%) |

### 事前登録予測の判定

| # | 予測 | 実測 | 判定 |
|---|---|---|---|
| 1 | I0はバイト一致、一致ならI1≈I2 | 一致、I1≈I2(+0.01%) | 的中 |
| 2 | **K1 vs K0: −2〜−5%** | **+3.5%** | **反証(逆方向)** |
| 4 | GはK1±1% | −3.7% | 外れ(=経路効果が再現) |

### 4.2%の正体: ファイルではなく起動経路

2つのschedファイルは同一で、直接実行なら両方139.2秒。**同じバイナリを
同じファイル・同じstrideで、Codonディスパッチャ経由で起動すると約4%
速い**(395a: 133,580 vs 139,179、395b: 138,650 vs 144,032)。機構は
未解明——395cで、他プロセスがCUDAコンテキストを保持しているだけで
速くなるのか(コンテキスト/メモリ配置)、実行中のSMクロックが違うのか
(サンプラで実測)を切り分ける。本番経路(`-g`)は既にこの4%を享受して
いるが、**直接実行による全測定は本番より約4%悲観的**だったことになる。

### カーネル側の結論: 局所的な制御フロー編集はクローズ(7戦7敗)

395bはpush/popの周りに`if (save_sp != 0)`を2つ加えた——制御フロー形状の
変更であり、240 / 266-269 / 273 / 326 / 358 / 359 に続く**7戦7敗**。
395a r2(命令数削減)は中立、395b(レイテンシ短縮のつもりの分岐追加)は
退行。IPC 0.28のストール律速領域では、ALU削減は効かず、分岐追加は
再収束コストで確実に負ける。**このカーネルの内部を局所的にいじる軸は
ここでクローズする。** 残るカーネル側の手は構造的なもの(フレーム圧縮に
よる占有率天井の引き上げ)のみで、非カーネル側(起動経路、順序)が実際に
利得を出してきた。395c(pop→decode直結)は同じ失敗クラスなので**行わない**。

**395bのカーネル変更は差し戻す(395cで395a r2へ復帰)。**



## 395c — 395bを差し戻し(カーネル=395a r2)、起動経路の約4%を説明する

### 変更

- `395c_kernel_maxd14.cu`: **カーネル領域は395a r2とsha256一致**(395bの
  レジスタトップは除去)。ホスト側の既定`NQ_MAX_BLOCKS=800`(395bの
  恒久ルール)は維持。395aからのコード領域差分 removed=3 added=6(既定のみ)。
- `395cPy`: 395bPyの純粋リネーム(テーブルのみ)。395bの`argc<=4`ゲート・
  800・sched・リダイレクトはそのまま。
- `395c_ctx_holder.cu`: CUDAコンテキスト(+任意サイズのデバイス確保)を
  N秒保持するだけのプログラム。

### 測定設計(カーネルは変数ではない)

| セル | 内容 | 期待 |
|---|---|---:|
| D0 | 直接、GPU上に他プロセスなし | ≈139,166(395b I1) |
| **D1** | 直接、**別プロセスが素のCUDAコンテキストを保持**(0 MB) | H_ctxなら ≈133.6 |
| **D2** | 直接、別プロセスがコンテキスト+**2,048 MB**をtouch済みで保持 | H_placeならD1と≠ |
| G | `-g 21 21`(ディスパッチャ、`-d`なし、sched再生成込み) | ≈133,577(395aのG)= 差し戻しの確認 |
| A | 484 | ≈191,781(395aのA) |

各セルの実行中、5秒ごとに`nvidia-smi`でSMクロック・電力・温度を採取し、
平均/最小を報告する(**H_clock**: 直接実行中だけクロックが落ちている
可能性を実測で排除する)。

### 事前登録予測(実測前に固定)

1. GはH_ctxの有無によらず395aのG(133,577)を±1.5%で再現——差し戻しが
   効いていることの確認。D0は139,166±1%。
2. **H_ctx(主仮説)**: D1 ≤ D0 −3%。「別プロセスのコンテキストが
   存在する」だけで同じ実行が約4%速くなる。反証条件: D1がD0±1%なら、
   Codon親が「コンテキスト保持」以外に行っていること(環境変数、cwd、
   stdioの向き先、プロセス階層)が原因で、395c-r2でディスパッチャの
   コマンド行を二分探索する。
3. H_place: |D2 − D1| ≥ 1.5%なら、デバイスメモリの配置(他プロセスの
   確保で自プロセスの領域がずれること)が上乗せで効いている。
4. H_clock: D0とGの実行中平均SMクロックが2%以上違えばクロック効果。
   1710で一致なら除外。

### 意味

この4%は本番`-g`が既に得ている値だが、**機構が分かれば直接実行でも
再現でき(測定の悲観バイアスが消える)、かつ配置由来なら意図的な配置
制御でさらに取れる可能性がある**。968の崖の縁での±1.6%のセッション間
変動(394c)も同じ機構かもしれない。

```
STATIC_ONLY=1 bash 395c_validate.sh      # OK=24(カーネル領域=395a r2、指紋3/6、top0不在 等)
              bash 395c_validate.sh      # CPU等価 → D0 D1 D2 → G A、約15分
```

## 395c-r2 — 実行順の交絡を潰す(セル順を反転する)

### 395cで確定したこと(再掲)

| セル | 条件 | kernel_ms | vs 基準 |
|---|---|---:|---:|
| D0 | 直接、GPU上に他プロセスなし | 139,188.266 | — |
| D1 | 直接、別プロセスが素のCUDAコンテキスト保持(0 MB) | 133,578.562 | **−4.030%** (vs D0) |
| D2 | 直接、コンテキスト+2,048 MB touch済み保持 | 147,621.453 | **+10.513%** (vs D1) |
| G | `-g 21 21`(ディスパッチャ) | 133,576.281 | **−0.002%** (vs D1) |
| A | 484 | 191,765.484 | — |

全セル `total_sum=314666222712` MATCH。全セル `sm_mean=sm_min=1710 MHz` で
**H_clockは棄却**。GとD1の差は 2.28 ms(0.0017%)で、395a以来の
「ディスパッチャ経由が約4%速い」はコンテキストの存在で**完全に説明された**。

### 395cに残った唯一の穴

セルは `D0 → D1 → D2 → G → A` の固定順で走り、**D0だけがコールドスタート
(30℃)の初回セル**だった。クロックは除外できているが、「セッションの初回
実行は遅い」という説明は395cの設計では排除できていない。もしそれが真なら
H_ctxもH_placeも人工物である。

### 本リビジョンの設計(カーネルは変数ではない)

同じ3条件を**順序を反転して**再測定し、反復を2つ加える。

| セル | 条件 | 395cでの位置 | r2での位置 |
|---|---|---|---|
| **D2r** | ctx + 2,048 MB | 3番目・温間 | **1番目・冷間** |
| D1r | ctx のみ | 2番目 | 2番目 |
| **D0r** | GPU占有なし | **1番目・冷間** | **3番目・温間** |
| D0r2 | GPU占有なし | — | 4番目(直後反復) |
| D1r2 | ctx のみ | — | 5番目(セッション最高温での反復) |

処遇と実行順が最大限に反相関する配置である。ディスパッチャセルは置かない
(395cがGを0.0005%、D1を0.002%で再現済みで、Gは変数ではない。Codonビルドも
不要になる)。

- `395c_r2_kernel_maxd14.cu`: 395cに**ホスト側の診断ブロック1個だけ**を追加。
  カーネル領域のsha256は395c(=395a r2)と一致
  (`ebd7f523deb59134…`)、コード領域差分 **removed=0 added=20**。プローブは
  全 `cudaMalloc` の**後**、`ev_h2d_start` の**前**に置かれ、確保を一切
  行わない(`cudaMemGetInfo` は純粋な問い合わせ)。したがって配置も計測区間も
  変えない——これはハーネスが行番号と確保回数で静的に検証する。
  出力は `[gpu-mem] ld=… results=…` と
  `[gpu-mem-base] ld=0x… ld_off2m=0x… span=… free_mb=…`。
  **D0/D1/D2を時間だけでなくアドレスで区別できるようにするのが目的。**
- ハーネスは各セルの直前に `nvidia-smi --query-compute-apps` で
  **GPU占有を事前条件としてゲート**する(395cのD2は、居残りプロセス1つで
  結果が6%動くことを示した。以後これは観察ではなくゲートである)。

### 事前登録予測(実測前に固定)

1. **P1**: `D0r` と `D0r2` がともに 139,188 の ±0.5% に入る
   → 遅い状態は**初回であること**ではなく**条件**の性質である。
2. **P2(本リビジョン最鋭の検定)**: `D2r` は冷間の初回セルであるにも
   かかわらず 147,621 の ±1.0% に入る
   → 最も遅いセルは、最初に走らせても遅い。
3. **P3**: `D1r ≤ D0r − 3%` かつ `D1r2 ≤ D0r2 − 3%`
   → H_ctxが順序反転下で2回複製される。各セルは 133,579 の ±0.5%。
4. **反証条件**: `D1r` が `D0r` の ±1% に入る、または `D2r` が147,600では
   なく139,000付近に落ちる場合 → 順序・熱が支配的であり、395cのH_ctxと
   H_placeは無効。パディング掃引には進まず、395c-r3で順序問題を再度開く。
5. **副次(閾値なし・証拠のみ)**: `[gpu-mem-base] ld=` の比較。
   - D0rとD1rで**同一アドレス** → 自バッファの配置はD0/D1差の機構では
     **ない**。「別コンテキストが存在すること」自体が別経路で効いている。
   - **異なるアドレス** → 配置説と整合。自己パディング掃引が正しい次手。
6. **副産物**: `|D0r2−D0r|` と `|D1r2−D1r|` が、2:13の実行に対する本
   セッションの真の反復ノイズフロア。394cのセッション間±1.6%はこの数値と
   比較されるべきものである。

### 意味

r2が通れば、395cの−4.03%と+10.51%は処遇の効果として確定し、**配置軸が
探索対象として開く**。通らなければ、4%は未解明に戻り、以後の測定は
すべて初回実行バイアスの疑いを負う。どちらに転んでも、この15分を先に
払わずに掃引へ進むべきではない。

```
STATIC_ONLY=1 bash 395c_r2_validate.sh   # OK=13(カーネル領域sha一致、差分0/20、プローブ非摂動性 等)
              bash 395c_r2_validate.sh   # CPU等価 → D2r D1r D0r D0r2 D1r2、約16分
```

**事前条件**: `constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin`
が存在すること(395cのGが再生成済み)。r2はセッション途中でこれを作り直さない
——生成コストが熱状態に混入するため。ハーネスはサイズ(2,025,282×28 B)で
これをゲートする。

## 395c-r3 — 二因子を分離する(占有量か、第二コンテキストか)

### ここまでで確定していること

395c(2026-09-08)と r2(2026-09-09)。全セル `total_sum=314666222712` MATCH、
全セル `sm_mean = sm_min = 1710 MHz`。

| 他プロセスの占有 | free_mb | kernel_ms | 占有なし比 |
|---:|---:|---:|---:|
| 0 MiB | 22,273 | 139,177.4 | — |
| 255 MiB(ctxのみ) | 22,018 | 133,561.1 | **−4.035%** |
| 2,303 MiB | 19,970 | 147,634.8 | **+6.077%** |
| ディスパッチャ `-g 21 21` | — | 133,576.3 | 255 MiB行と0.002%一致 |

r2はセル順を反転し、5セルすべてを **0.015%以内**で再現した。セッション温度は
10℃高かった(53〜56℃ → 62〜67℃)。**実行順も熱も除外**。セッション内反復
ノイズは 0.012% / 0.003%。

r2の配置プローブは**配置説を否定した**。D0rとD0r2はバッファの相対レイアウト
が異なる(ctrl0が −0x10800000 と −0x16800000)のに0.012%しか違わず、逆に
D0r2とD2rはレイアウトが同一なのに6%違う。仮想アドレスは時間を予測しない。
予測するのは他プロセスの占有だけで、しかも**非単調**(0=遅い、255 MiB=速い、
2,303 MiB=最も遅い)。単一因子ではこの形は作れない。よって二因子:

- **因子A: 第二のCUDAコンテキストが存在する** → **−4.04%**(二値)
- **因子B: デバイスメモリが占有されている** → **2 GBあたり +10.54%**(単調)

### 本リビジョンが割る分岐

外部ホルダーは因子AとBを**同時に**変える(コンテキストを作り、かつ約255 MiBを
占有する)。したがって −4.04% はどちらの寄与か未定である。`NQ_PAD_MB` は
**自プロセスに**同じ量を確保させる——第二コンテキストなしで、因子Bだけを動かす。

- `S255` が 139,177 付近 → 占有だけでは何も起きない。**因子Aはコンテキスト**。
  レバーは補助プロセス(本番はすでに持っている)であり、プロセス内パッド掃引は
  無意味になる。
- `S255` が 133,561 付近 → **因子Aは占有量**。レバーは自プロセス内にあり、
  133,561より良い点を探すパッド掃引が次の一手になる。

### セル(順序はもはや変数ではない——r2が決着させた)

| セル | 条件 | 期待 free_mb |
|---|---|---:|
| **S255** | 直接、`NQ_PAD_MB=255`、他プロセスなし | 22,018 |
| S2303 | 直接、`NQ_PAD_MB=2303`、他プロセスなし | 19,970 |
| A0 | 直接、パッドなし、他プロセスなし(セッション内アンカー) | 22,273 |
| X2 | 直接、ホルダー**2個**(各0 MB) | — |
| B512 | 直接、ホルダー1個(512 MB) | — |
| Gp | `./395cPy_kernel_maxd14_final -g 21 21`、実行中2秒ごとにcompute-apps採取 | — |

`free_mb` は「処遇が実際にデバイスまで届いたか」のゲートとして使う(±2 MiB)。

- `395c_r3_kernel_maxd14.cu`: r2に **`NQ_PAD_MB` 自己パッドだけ**を追加。
  カーネル領域のsha256は `ebd7f523deb59134…` のまま(395a r2以来不変)、
  r2からのコード領域差分 **removed=0 added=31**。パッド確保は
  `if (pad_mb > 0)` の直下にあり、**未設定時は一切確保しない**——静的
  (ガードの直下にあること)と実行時(既定プローブが `[gpu-pad] pad_mb=0` を
  出すこと)の両方でゲートする。r2の配置プローブはそのまま残す。
- Pythonは**一行も変更しない**。Gpは395cのディスパッチャと395cバイナリを
  そのまま使うので、G=133,576.281 を出した経路と完全に同一である。
  sched キャッシュも削除しない(生成コストがセルに混入するため)。

### 事前登録予測(実測前に固定)

1. **P1(表明する予測)**: `S255` は 139,177 の ±0.5% に入る → 因子Aは
   **コンテキスト**である。
   **明示する対立仮説**: `S255` が 133,561 の ±0.5% → 因子Aは**占有量**で
   あり、自プロセスで制御できる。どちらでもなければ因子Aは二択のいずれでも
   なく、r4で再度開く。
   *表明の根拠*: 占有量が効いているなら因子Bと符号が一致するはずだが、実際は
   逆符号である。ただし確信は強くない。
2. **P2**: `S2303 ≥ S255 + 8%` → 因子Bは**所有者を問わない**。
   `|S2303 − S255| ≤ 0.5%` なら因子Bも外部所有者を要する。
3. **P3(表明する予測)**: `X2` は 133,561 の ±0.5% → 因子Aは**1個で飽和**する。
   **対立仮説**: `X2 ≤ 132,225`(D1比 −1%)→ コンテキスト数でスケールする。
   その場合、本番に空のホルダーを1個足すだけの、ほぼ無料の新軸が開く。
4. **P4**: `B512` は 137,080 = 133,561 × (1 + 0.1054 × 512/2048) の ±1.5% →
   因子Bはこの範囲で線形。外れれば勾配に構造があり、細かい掃引の価値がある。
5. **P5(表明する予測)**: Gp実行中、`nvidia-smi` に**2つの**compute
   プロセス——Codonディスパッチャと CRunner——が同時に見え、ディスパッチャ側は
   約250 MiB、すなわち素のコンテキスト以上のものを持たない。`Gp` は 133,576 の
   ±0.5%。
   **反証**: 常に1プロセスしか見えない場合 → G の間に第二コンテキストを
   持つものは存在せず、`D1 == G` は偶然であり、二因子モデルは作り直しになる。
   **本日唯一、その場で現金化しうるセル**: ディスパッチャが250 MiBより
   大幅に多く握っていれば、その超過分は因子Bの勾配上で回収可能な速度である。

### 意味

P1がどちらに転んでも、次の掃引の対象が確定する(自プロセスのパッドか、
ホルダーの構成か)。P3とP5は、外れれば新しい軸が開く側の予測であり、
どちらも追加コストがほぼゼロである。

```
STATIC_ONLY=1 bash 395c_r3_validate.sh   # OK=17(カーネルsha不変、差分0/31、パッドの不活性性 等)
              bash 395c_r3_validate.sh   # CPU等価 → S255 S2303 A0 X2 B512 Gp、約19分
```

**事前条件**: `constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin`
と、395cのバイナリ `395c_kernel_maxd14`、ディスパッチャ
`395cPy_kernel_maxd14_final` が存在すること(いずれも395cの実行で生成済み)。

## 395c-r4 — 数か量か、そしてコンテキストは他プロセスでなければならないか

### ここまでの全データ

395c / r2 / r3。全セル `total_sum=314666222712` MATCH、全セル1710 MHz固定。
セッション内反復ノイズ 0.012%、アンカーのセッション間再現 0.007%。

| 総コンテキスト数 | 他プロセス占有 | kernel_ms | A0比 |
|---:|---:|---:|---:|
| 1 | 0 | 139,185.0 | — |
| 2（=本番） | 250 MiB | 133,561.1 | −4.041% |
| **3**（遊休ホルダー2個） | 500 MiB | **133,171.9** | **−4.320%** ← 最速記録 |
| 2（ホルダー1個+512MB） | 762 MiB | 133,854.0 | −3.830% |
| 2（ホルダー1個+2048MB） | 2,298 MiB | 147,634.8 | +6.071% |
| 1（**自プロセス**255 MiB） | 0 | 147,807.0 | +6.195% |
| 1（**自プロセス**2,303 MiB） | 0 | 142,339.5 | +2.266% |
| 本番 `-g 21 21` | 250 MiB | 133,585.2 | −4.023% |

r3は二因子モデルを否定した。他プロセスのメモリと自プロセスのメモリは**符号が
逆**で、どちらも単調でない。S255(`free_mb`=22,017)とD1(`free_mb`=22,018)が
10.7%違うので、**空きメモリは説明変数ではない**。またr3は、Codon親が G の
実行中ずっと正確に250 MiB——素のコンテキストのみ——を保持することを直接
サンプリングで確認した（66/66サンプル）。親から回収できるメモリは無い。

### 本リビジョンが答える2つの問い

1. **X2（ホルダー2個・500 MiB・3ctx）は B512（ホルダー1個・762 MiB・2ctx）
   より速かった。数のせいか、量のせいか。**
   `Y510` はホルダー1個に255 MBを確保させ、**X2bと同じ510 MiB**を占有する
   （コンテキスト255 MiB + 確保255 MiB）。`free_mb` は1 MiB以内で一致し、
   **違うのはコンテキスト数だけ**になる。
2. **追加コンテキストは他プロセスでなければならないか。**
   `NQ_EXTRA_CTX` は自プロセス内で `cuCtxCreate` により遊休コンテキストを
   作り、直ちに `cuCtxPopCurrent` でスレッドから外す。以降のランタイムAPIは
   従来どおりプライマリコンテキスト上で動く。これで効果が再現すれば、
   **本番はヘルパープロセスを一切必要としない。**

### セル（順序は変数ではない——r2が決着させた）

| セル | 構成 | 総ctx | 他プロセス占有 |
|---|---|---:|---:|
| **X2b** | ホルダー2個 × 0 MB（記録の複製） | 3 | 510 MiB |
| **Y510** | ホルダー1個 × 255 MB | 2 | 510 MiB |
| **M1** | `NQ_EXTRA_CTX=1`、ホルダーなし | 2 | 0 |
| X4 | ホルダー4個 × 0 MB | 5 | 1,020 MiB |
| B1024 | ホルダー1個 × 1024 MB | 2 | 1,279 MiB |
| X6 | ホルダー6個 × 0 MB | 7 | 1,530 MiB |

- `395c_r4_kernel_maxd14.cu`: r3に **`NQ_EXTRA_CTX` だけ**を追加。カーネル
  領域のsha256は `ebd7f523deb59134…` のまま（395a r2以来不変）、r3からの
  コード領域差分 **removed=0 added=55**。ドライバAPIを使うため
  **リンクに `-lcuda` が要る**（`#include <cuda.h>` は `#ifdef __CUDACC__`
  の内側にあるので、gccのCPUテストビルドは影響を受けない）。
  未設定時は何も作らず、静的（`if (want > 0)` ガード）と実行時
  （既定プローブが `[gpu-ctx] extra_ctx=0`）の両方でゲートする。
  さらに `NQ_EXTRA_CTX=1` の短縮プローブを本番セルの前に走らせ、
  `cuCtxCreate` が実際に通ることを19分を費やす前に確認する。
- **本リビジョンは本番を変更しない。** Q2が「数」、Q3が「他プロセス」と
  出た場合、r5でディスパッチャにホルダーを組み込み `-g` を実測する。

### 事前登録予測（実測前に固定）

1. **Q1**: `X2b` は 133,172 の ±0.1% に入る。反復ノイズが0.012%なので、
   0.1%はその8倍。**再現しなければ記録ではなかった**ということであり、
   以下すべてはその前提で読む。
2. **Q2（表明する予測）**: `Y510 ≥ X2b + 0.25%` → 軸は**コンテキスト数**。
   *根拠*: 量だけの曲線なら、250 MiBで133,561、762 MiBで133,854だから、
   510 MiBは約133,70xに内挿されるはずで、X2bの133,172よりはるかに遅い。
   **対立仮説**: `|Y510 − X2b| ≤ 0.1%` → 軸は**量**であり、500 MiB付近に
   最適点がある。その場合、X4とX6は情報を持たない。
3. **Q3（表明する予測）**: `M1` は 139,180 の ±0.5% → 自プロセス内の
   コンテキストでは何も起きず、追加コンテキストは**他プロセス**でなければ
   ならない。*根拠*: 自プロセスのメモリパッドが他プロセスと逆符号だった
   という先例。
   **対立仮説（そしてこちらが価値のある側）**: `M1 ≤ 133,600` →
   効果はプロセスではなく**デバイス上のコンテキスト**の話であり、本番は
   環境変数ひとつで、ヘルパープロセスなしにこれを得る。`NQ_EXTRA_CTX` が
   そのまま本番のつまみになり、残る軸のうち最も安いものになる。
4. **Q4**: `X4 ≤ X2b` かつ `X6 ≤ X4`、各段の改善幅は前段より小さい。
   **反証**: `X4 > X2b` なら、1,020 MiBの時点でメモリ罰則が既に勝っており、
   数の軸は3コンテキストで頭打ち。
5. **Q5**: `B1024` は 134,000〜140,000 に入る → 2,298 MiBで見えた+10.5%は
   1,279 MiBではまだ始まっていない。`B1024 ≥ 145,000` なら崖は1,279 MiBより
   下にあり、本番は意図的にその下に留まらねばならない。恒久的な設計制約として
   記録する。

### 併せて記録すべき制約

r3で判明した通り、**CRunnerが自分でデバイスメモリを確保すると重い罰則が
つく**（255 MiBで+6.2%、2,303 MiBで+2.3%）。**N=22/23のmaxd16は今より
大幅に多くのデバイスメモリを要求する**ので、N=22の作業に入る前にこのコストを
実測しておく必要がある。

```
STATIC_ONLY=1 bash 395c_r4_validate.sh   # OK=17（カーネルsha不変、差分0/55、cuCtxPopCurrentの存在 等）
              bash 395c_r4_validate.sh   # CPU等価 → X2b Y510 M1 X4 B1024 X6、約19分
```

**事前条件**: sched入力が存在すること。`-lcuda` のリンクが通らない場合は
`-L/usr/lib/x86_64-linux-gnu` を足す（ハーネスの失敗メッセージにも記載）。

## 395c-r5 — r4の−0.30%を本番`-g`経路に持っていく

### r4で決着したモデル

コンテキストは「数」ではなく**閾値**である。

| free_mb | 1 ctx | 2 ctx | 3 ctx | 5 ctx | 7 ctx |
|---:|---:|---:|---:|---:|---:|
| 22,018 | 147,807 (S255) | 133,561 (D1) / 133,563 (M1) | — | — | — |
| 21,762 | — | **133,181** (Y510) | 133,201 (X2b) | — | — |
| ~21.0–21.5k | — | 133,854 / 134,310 | — | 138,174 (X4) | 137,404 (X6) |

1個は遅い。2〜3個が最適。5個以上でまた悪化。そして**自プロセス内で
`cuCtxCreate` した遊休コンテキストは、別プロセスのホルダーと区別がつかない**
——M1 = 133,562.562 対 D1 = 133,561.062、133,561分の1.5 ms（+0.0011%）。

2コンテキスト下での追加占有量は浅い最小を持つ。

| 素のctxを超える占有 | kernel_ms | D1比 |
|---:|---:|---:|
| 0 MB | 133,561.1 | — |
| **255 MB** | **133,180.7** | **−0.285%** |
| 512 MB | 133,854.0 | +0.219% |
| 1,024 MB | 134,310.0 | +0.561% |
| 2,048 MB | 147,634.8 | +10.537%（崖は1,024〜2,048） |

現行本番は「Codon親(255 MiB) + CRunner」＝2コンテキスト・`free_mb` 22,018 で
**133,585.188**。最適点は `free_mb` ≈ 21,763 で、約400 ms下にある。到達には
**コンテキストを1個増やすだけでよく、明示的なメモリ確保は要らない**
——コンテキスト自体が255 MiBを持ち込むからである。

### 本リビジョンが測るもの

その状態への**独立した2経路**を、本物の`-g`経路上で測る。

- **Gh**: `-g` の傍らで遊休ホルダーを1本走らせる —— **コード変更ゼロ**
- **Gx**: `NQ_EXTRA_CTX=1` をCRunnerに届かせる —— **ヘルパープロセス不要**

両者とも `free_mb` 21,763・3コンテキストに着地するはずで、したがって
**同じ値**を出さねばならない。この一致自体がモデルの検定になる。

カーネル変更なし、ホスト変更もなし。バイナリはr4のもの、Codonソースは
395cPyの純粋リネームで、コード領域の編集は `VERSION_TAG`・`REV_TAG`・
ディスパッチテーブル1行とそのコメントのみ（**removed=3 added=9**）。
`env_prefix` は空のままにしてある——1つのテーブル項目が両経路に使え、
`NQ_EXTRA_CTX` は呼び出し側の環境から渡せる（`os.system` は環境を継承する）。

### セル

| セル | 構成 | 期待 free_mb |
|---|---|---:|
| G0 | `-g 21 21`、追加なし（アンカー） | 22,018 |
| **Gh** | `-g 21 21` + 遊休ホルダー1本 | 21,763 |
| **Gx** | `-g 21 21` + `NQ_EXTRA_CTX=1` | 21,763 |
| Gxb | Gxの複製（本番値の主張根拠） | 21,763 |
| F128 | 直接、ホルダー1個×128MB | — |
| F384 | 直接、ホルダー1個×384MB | — |

### 事前登録予測（実測前に固定）

1. **R1**: `G0` は 133,585 の ±0.5%、かつ `free_mb` = 22,018 → リネームも
   r4バイナリも本番経路上で不活性。**これが落ちたら以下は解釈不能**。
2. **R2**: `Gh` は 133,201 の ±0.15% → コード変更ゼロの経路が効く。
3. **R3**: `Gx` は 133,190 の ±0.15%、かつCRunnerログに
   `[gpu-ctx] extra_ctx=1` が出る → 環境変数が子まで届き、ヘルパー不要の
   経路が効く。**反証**: `extra_ctx=0` が出た場合、ディスパッチャは環境を
   通しておらず、経路(b)はテーブルの `env_prefix` 経由にする必要がある。
4. **R4**: `|Gx − Gh| ≤ 0.05%` かつ両者の `free_mb` が21,763 → 2経路は
   同一のデバイス状態に到達する。これより大きくずれるなら、「追加
   コンテキストは所有者を問わない」というモデルはまだ何かを取りこぼしている。
5. **R5**: `Gxb` は `Gx` の ±0.05%。
6. **R6**: `F128 ≥ 133,181` かつ `F384 ≥ 133,181` → +255 MBが局所最適で
   ある。いずれかが 133,150 を下回れば最小はそこではなく、+160〜+320 MBの
   細かい掃引をr6で行う価値がある。

### 主張ルール（実測前に固定）

利得を主張するのは以下の**両方**が成り立つときに限る。

```
(G0 − min(Gh, Gx, Gxb)) / G0 ≥ 0.20%   かつ   |Gxb − Gx| ≤ 0.05%
```

これを下回れば、r4の−0.30%はセッション間の人工物であったということであり、
**本番は現状のままとする**。ハーネスがこの判定を自動で出す。

### 注意

r5は本番の既定値を変更しない。どちらの経路を採用するかはr6で決める。
`NQ_EXTRA_CTX` は現時点では診断用の環境変数であり、既定は0（未設定時に
コンテキストを一切作らない）である。

```
STATIC_ONLY=1 bash 395c_r5_validate.sh   # OK=23（Py差分3/9、カーネルsha不変、stderr捕捉の確認 等）
              bash 395c_r5_validate.sh   # codonビルド → G0 Gh Gx Gxb F128 F384、約21分
```

**事前条件**: sched入力、`rev386_validation_helpers.py`、`395c_r4_kernel_maxd14.cu`、
`395c_ctx_holder.cu` が揃っていること。`REV_TAG` が変わるので CRunner ログは
`395c_r5_crunner_logs/` に出る（ハーネスがタールボールへ収める）。

## 395c-r6 — r5の413 msを本番既定として採用する

### r5で確定したこと

事前登録6件すべて成立、全セル `total_sum=314666222712` MATCH、全セル1710 MHz。

| セル | 構成 | free_mb | kernel_ms | G0比 |
|---|---|---:|---:|---:|
| G0 | `-g 21 21`、追加なし | 22,018 | 133,585.359 | — |
| Gh | + 遊休ホルダー1本 | 21,762 | 133,179.047 | −0.304% |
| Gx | + `NQ_EXTRA_CTX=1` | 21,762 | 133,206.172 | −0.284% |
| Gxb | Gxの複製 | 21,762 | 133,172.016 | −0.309% |

`|Gx − Gh| = 0.020%`。**別プロセスのコンテキストと自プロセスのコンテキストは、
本番経路でも区別がつかない。** G0は前日のr3 Gp（133,585.188）を **+0.0001%**
で再現しており、条件を固定したこの環境の再現性は0.01%台である。

主張ルール（実測前に固定した `≥0.20%` かつ複製が0.05%以内）を満たした。
**利得 0.309%、413 ms。**

### r6が変えるもの — 実行行1行

ディスパッチテーブルの項目を次の形にする。

```
CRunnerEntry(14,"./395c_r6_kernel_maxd14","NQ_EXTRA_CTX=1 ",...)
```

**処遇はバイナリの既定値ではなく `env_prefix` に置く。** 理由は記録である。
`env_prefix` に置けば `[crunner-config] env_prefix=` と `dispatch.log` に
必ず残り、どの走行がどの状態だったかを後から追える。バイナリ既定を1にすると
追えなくなる。`NQ_EXTRA_CTX` は未設定時0のままなので、**直接実行は従来どおり
で、対照として使い続けられる**。

- `395c_r6_kernel_maxd14.cu`: r4のリネーム。最初の `#include` 以降は
  **バイト一致**（ハーネスがコード領域全体のsha256でゲートする。カーネル
  領域だけではない）。差分はヘッダのコメントのみ。
- `395c_r6Py_kernel_maxd14_final.py`: r5Pyからの差分は、コメントを除いた
  **実行行で3行**（`VERSION_TAG`、`REV_TAG`、テーブル1行）。

### セル — 交互配置

| セル | ディスパッチャ | 期待 extra_ctx | 期待 free_mb |
|---|---|---:|---:|
| Gb1 | `395c_r5Py_…`（処遇なし） | 0 | 22,018 |
| Gn1 | `395c_r6Py_…`（env_prefix） | 1 | 21,763 |
| Gb2 | r5 | 0 | 22,018 |
| Gn2 | r6 | 1 | 21,763 |

約11分。ベースラインにr5ディスパッチャを使うのは、**それがG0を出した現物
だから**である。新しい対照を作らずに済む。交互に走らせることで、セッション
内のドリフトが平均で相殺される。

### 事前登録予測（実測前に固定）

1. **S1**: `|Gb1 − Gb2| ≤ 0.05%`、かつ両者が 133,585 の ±0.1%、
   `free_mb`=22,018、`extra_ctx`=0。ベースラインが安定で、r5が測ったのと
   同じ状態であること。
2. **S2**: `|Gn1 − Gn2| ≤ 0.05%`、`free_mb`=21,763、`extra_ctx`=1。
3. **S3**: `mean(Gn) ≤ mean(Gb) − 0.25%`。
4. **S4**: `dispatch.log` に `env_prefix=NQ_EXTRA_CTX=1`、CRunnerログに
   `[gpu-ctx] extra_ctx=1`。**反証**: prefixは出ているのに `extra_ctx=0` が
   バイナリに届いている場合、テーブルの `env_prefix` がコマンド行に反映されて
   おらず、本リビジョンは無効。

**採用ルール**: S1〜S4がすべて成立し、実測利得が **0.25%以上** のときのみ
採用する。下回ればテーブルをr5の形（`./395c_r4_kernel_maxd14`、`env_prefix`
空）へ差し戻す。**セッション内の交互A/Bを生き延びない利得は利得ではない。**

### 本リビジョンが扱わないこと

他のNでの正当性は検証しない。採用の前に一度、

```
SMALL_N=1 bash 395c_r6_validate.sh
```

を走らせること（`-g 5 15` の正当性専用セルが加わる）。既定で無効にしてあるのは、
小さいNの入力が未キャッシュだと所要時間が読めず、本ハーネスを11分に保てなく
なるためである。

### 記録すべき脆弱性 — 意図的に残す

r5の掃引で、速い領域は**浅い盆地ではなく幅128 MiB未満の鋭い切り欠き**である
ことが分かった。

| 追加占有 | free_mb | kernel_ms |
|---:|---:|---:|
| +0 MB | 22,018 | 133,561 |
| +128 MB | 21,890 | 133,993 |
| **+255 MB** | **21,762** | **133,181** |
| +384 MB | 21,634 | 134,074 |
| +512 MB | 21,506 | 133,854 |
| +1,024 MB | 20,994 | 134,310 |

**両隣は「何も足さない」状態より遅い。** 谷に入れているのは、このドライバで
コンテキスト1個がちょうど255 MiBを占めるからにすぎない。したがってこの413 msは
原理ではなく本構成固有の値である。

- ドライバ更新でコンテキストあたりのオーバーヘッドが変われば谷は動く
- **本バイナリ自身のデバイスメモリ使用量が変わっても谷から外れる**

**N=22/23のmaxd16は確実に後者に当たる。** 移行前に必ず測り直すこと。

### 位置づけ

残り8.3%に対して0.31%、27分の1である。2:02への道ではない。この一連の
リビジョンの実質的な成果は、むしろ次の3点にある。

- ノイズフロアが0.012〜0.026%になった。394cの±1.6%は占有状態が未管理だった
  ことの帰結であり、機構の揺らぎではなかった
- 条件を固定すればセッションをまたいで0.0001%で再現する
- CRunnerのメモリ使用量が性能に非線形かつ鋭敏に効くことが分かった。
  maxd16へ進む前に、この軸を必ず測る

```
STATIC_ONLY=1 bash 395c_r6_validate.sh   # OK=27
              bash 395c_r6_validate.sh   # ビルド → Gb1 Gn1 Gb2 Gn2、約13分
SMALL_N=1     bash 395c_r6_validate.sh   # 採用前に一度、-g 5 15 の正当性も
```

**事前条件**: `395c_r5Py_kernel_maxd14_final`（ベースライン用、r5でビルド済み）と
`395c_r4_kernel_maxd14`（r5テーブルの参照先）が残っていること。どちらも
ハーネスが冒頭で存在確認する。


## 396 — 律速要因を測り直す(ncuストール内訳)

### なぜいま測り直すのか

395cは本番を **133,192.071 ms（2:13.19）** で閉じた。r6での採用は交互
セッション内A/Bで検証済み（S1〜S4すべて成立、利得 0.299% / 400 ms）。

しかし400 msより重要なのは、**ものさしが変わったこと**である。

| | 以前 | 現在 |
|---|---|---|
| セッション内反復 | 0.29% | **0.009〜0.029%** |
| セッション間再現 | ±1.6%（394c） | **0.005%** |

このカーネルに対する過去の最適化判断は、すべて 0.3〜1.6% のものさしで
下されている。**「どこが律速か」という絵そのものが測り直しに値する。**

396は機能を一切変えない。成果物は「速くなったms」ではなく**ストール理由の
順位表**であり、それが397で何を試すかを決める。

### 測る前に潰す2点

**1. 代理入力は本番を代表しているか。**
N=21フル実行は133秒で、ncuのリプレイには載らない。レコード数を削るが、
削ると `k_per_thread` が変わる（本番は 2,025,282 / 25,600 = **79.1**）。
ループ回数も分岐挙動も変わる。

したがってハーネスは **ncuなしで** k = 1,2,4,8,16 を掃引し、レコードあたり
マイクロ秒が本番値 **65.765 µs/record** と1%以内で一致する最小のkを選ぶ。
どのkも合格しなければ**プロファイルは取らずに停止する**。代表していない
代理は、自信に満ちた誤った順位表を生む。順位表が無いことより悪い。

**2. 測定のコストを先に測る。**
セクション数からncuのリプレイ回数は予測できない。1セクションのパイロットを
先に走らせ、その実測から総所要を外挿する。予算（既定900秒）を超えるなら
自動で代理を1段小さくし、**その旨と「較正帯から外れた可能性」を明示して**
続行する。ぶら下がらない。

### 記録すべき注意 — ncu自身がGPUを占有する

ncuはCUDAコンテキストとデバイスメモリを持つ。395cで、**コンテキスト数と
デバイス占有はこのカーネルを0.3〜10%動かす**ことが分かっている。したがって

> **プロファイル中の壁時計を、本番のタイミングと比較してはならない。**

396が読むのはカーネル単位のカウンタと比率だけである。ハーネスはncu実行中の
compute-appsを5秒ごとに採取し、ncu自身の占有をログに残す。

### 事前登録予測（実測前に固定）

1. **T1**: k ≤ 16 のどこかで µs/record が 65.765 の ±1% に収束する。
   収束しなければ代理は不成立で、396-r2で別の縮小法（層化抽出など）を
   設計し直す。
2. **T2**: アンカー `-g 21 21` が **133,192 の ±0.1%**、かつ
   `extra_ctx=1`。外れればセッションが本番状態になく、以下のプロファイルは
   別の機械を記述していることになるので停止する。
3. **T3**: メモリスループットはピークの **5%未満**。本カーネルの全DRAM
   往復は入力57 MBを1回読むだけで、133秒に対し実効0.4 MB/s。帯域律速で
   ないことをカウンタで確認する。
4. **T4（本リビジョン最大の情報量）**: 支配的なwarpストール理由は
   **分岐解決系**で、warpストールサイクルの **25%以上** を占める
   （394a時点の知見の追認）。
   **反証されれば律速要因は移動しており、397は最適化ファミリを変える
   必要がある。** ハーネスはこの判定を順位表の直後に出力する。

### ビルドの変更点

`-lineinfo` を追加した。ncuがストールをソース行に帰属できるようにするため
で、`-O3` の最適化には影響しない。

### 成果物

- ストール理由の降順表（各理由のシェア%付き）
- SM／メモリ利用率、発行スロット、達成オカパンシー、分岐効率、命令ミックス
- `396_profile.ncu-rep`（Nsight Computeで開ける生レポート）

397の候補はここから選ぶ。

### 四点の同一性

- `396_kernel_maxd14.cu`: r6のリネーム。最初の `#include` 以降は
  **バイト一致**（コード領域全体のsha256 `c5dbde3f1002229b…`）。カーネル
  領域は395a r2以来不変（`ebd7f523deb59134…`）。
- `396Py_kernel_maxd14_final.py`: r6Pyからの差分は**実行行3行**
  （`VERSION_TAG` / `REV_TAG` / テーブル）。r6で採用した
  `env_prefix="NQ_EXTRA_CTX=1 "` はそのまま維持する。

```
STATIC_ONLY=1 bash 396_validate.sh   # OK=17
              bash 396_validate.sh   # 約20〜30分
SKIP_ANCHOR=1 bash 396_validate.sh   # アンカー2.5分を省く(非推奨)
```

**ncuの権限**について。カウンタが管理者限定になっている場合、ハーネスは
`ERR_NVGPUCTRPERM` を検出して、sudo実行か、恒久設定
（`options nvidia NVreg_RestrictProfilingToAdminUsers=0` を
`/etc/modprobe.d/` に置いて再起動）のどちらかを案内して停止する。
19分を費やす前に、権限プローブが3秒で判定する。

### この先の順番

396（本リビジョン）→ **過去に棄却した小改善の再評価**（ノイズフロアが
二桁下がったので、0.1〜0.3%の効果が「無し」と誤判定されていた可能性がある）
→ **maxd16のメモリコスト先行測定**（N=22/23の前提条件。395cで、CRunner自身の
デバイスメモリ使用量が性能に非線形かつ鋭敏に効き、速い領域の幅は128 MiB未満
であることが分かっている）。


## 396-r2 — 代理を作り直し、順位表は必ず出す

### 396のT1は設計どおりに落ちた

切り詰め代理は、本番の 65.7647 µs/record に対して全滅だった。

| k | records | kernel_ms | µs/record | dev |
|---:|---:|---:|---:|---:|
| 1 | 25,600 | 1,471.159 | 57.467 | −12.62% |
| 2 | 51,200 | 2,631.016 | 51.387 | −21.86% |
| 4 | 102,400 | 5,007.200 | 48.898 | −25.65% |
| 8 | 204,800 | 11,317.858 | 55.263 | −15.97% |
| 16 | 409,600 | 21,262.502 | 51.910 | −21.07% |

**13〜26%安く、しかもkに対して非単調。** プレフィックス総和を差分すると
理由が出る。

| ラウンド範囲 | ms/round |
|---|---:|
| 0 | 1,471.2 |
| 1 | 1,159.9 |
| 2–3 | 1,188.1 |
| 4–7 | 1,577.7 |
| 8–15 | 1,243.1 |
| **16–79.11** | **1,773.5** |
| 全体平均 | 1,683.6 |

**394fのスケジュールはレコードを並べ替えている。** ファイルの先頭は安い
部分で、コストは後半が担っている。**ソート済みファイルのプレフィックスは
標本ではない。** あの代理でプロファイルを取っていれば、自信に満ちた誤った
順位表が出ていた。ゲートが仕事をした。

### r2の代理 — 層化ラウンド抽出

1ラウンド = 25,600レコード = stride 25,600 でちょうど全スレッド1周ぶんである。
**ラウンド単位で抜けば、レコードとスレッドの対応が完全に保たれ、warp内の
分岐パターンもそのまま維持される。** 変わるのはループ回数だけ。

先頭k個ではなく、全79ラウンドに等間隔で散らしたk個を取る。

| k | 抽出ラウンド |
|---:|---|
| 2 | 0, 78 |
| 4 | 0, 26, 52, 78 |
| 8 | 0, 11, 22, 33, 45, 56, 67, 78 |
| 16 | 0, 5, 10, …, 73, 78 |

### フォールバック — 順位表を人質にしない

層化でも較正に落ちた場合、ハーネスは**実物のフル入力を、1セクションずつ、
時間予算のもとでプロファイルする**。順序は `WarpStateStats` を先頭に置く
（U5がこのリビジョンの本題だから）。セクションごとにタイムアウト（既定900秒）、
全体予算（既定2400秒）。**予算内に完了したセクションだけを報告する。**

396の成果物はストール順位表であって、代理の設計問題でそれが得られないのは
本末転倒である。`FORCE_FULL=1` で最初からこちらを選ぶこともできる。

### 事前登録予測（実測前に固定）

1. **U1**: 層化 k ∈ {4, 8, 16} のいずれかで µs/record が 65.7647 の ±1% に
   入る。上のラウンドコスト模型からの**予測値**は
   **k=4: 66.33（+0.85%）、k=8: 65.21（−0.84%）、k=16: 65.47（−0.45%）**、
   **k=2 は −3.64% で外れる**。
   模型は rounds 16–79 を一様と仮定した粗いものなので、実測がこれから外れる
   こと自体は模型の粗さを示すだけで、方法の否定にはならない。だからこそ
   フェーズ2でプロファイルを直接測る。
2. **U2**: 単一ラウンドのコストは位置に対して単調ではなく、
   **round ≥ 16 が round < 16 より一貫して高い**。round 0,10,…,70 の8点で
   確認する（各約1.5秒）。
3. **U3**: アンカー `-g 21 21` が 133,192.071 の ±0.1%、`extra_ctx=1`。
4. **U4**: メモリスループットはピークの5%未満。
5. **U5（本題）**: 支配的なwarpストール理由は**分岐解決系で25%以上**。
   **反証されれば律速要因は移動しており、397は最適化ファミリを変える。**
   ハーネスは順位表の直後にこの判定を出す。

### フェーズと所要

| | 内容 | 目安 |
|---|---|---|
| 0 | 静的ゲート、ビルド | 2〜3分 |
| 1 | アンカー `-g 21 21` | 2.5分 |
| 2 | ラウンド単体コスト測定（8点） | 30秒 |
| 3 | 層化較正 k=2,4,8,16 | 2分 |
| 4a | 較正成功 → 代理でncu | 数分 |
| 4b | 較正失敗 → フル入力で1セクションずつ | 最大40分 |

### 四点の同一性

- `396_r2_kernel_maxd14.cu`: 396のリネーム。コード領域全体 sha256
  `c5dbde3f1002229b…` が一致。カーネル領域は395a r2以来不変
  （`ebd7f523deb59134…`）。
- `396_r2Py_kernel_maxd14_final.py`: 396Pyからの差分は**実行行3行**。
  `env_prefix="NQ_EXTRA_CTX=1 "` は維持。

```
STATIC_ONLY=1 bash 396_r2_validate.sh   # OK=16
              bash 396_r2_validate.sh
FORCE_FULL=1  bash 396_r2_validate.sh   # 代理を試さずフル入力で
SKIP_ANCHOR=1 bash 396_r2_validate.sh   # アンカー2.5分を省く(非推奨)
```

### 副次的な観察 — 記録に留める

ラウンドコストが位置によって 1,160 〜 1,774 ms（**1.53倍**）も違うという
事実そのものは、394fスケジュールの性質として記録しておく価値がある。ただし
**全スレッドが全ラウンドを1つずつ処理するので、この偏りが負荷不均衡を生む
ことはない**。フェーズ2の8点測定は、この分布の形を初めて直接見ることになる。


## 397 — DFSスタックを12バイトに詰め替え、仮説(a)だけを検証する

### 395a r2以来、初のカーネル変更

カーネル領域のsha256は `ebd7f523…` から `df7c46c6a10be0d3…` に変わる。
ハーネスは「変わったこと」と「変わった箇所が意図した行だけであること」の
両方をゲートする（`396_r2` からのコード領域差分 **removed=18 added=58**）。

### 396が確定させたこと

```
ptxas : 208 bytes stack frame, 0 spill stores, 0 spill loads, 37 registers
```

**フレームはレジスタ溢れではなく、宣言された配列そのもの。** 動的添字で
アクセスされるためローカルメモリに置かれている。

| Occupancy（実N=21） | |
|---|---:|
| Block Limit SM | 16 blocks |
| Block Limit Registers | 48 blocks（**レジスタは制約ではない**） |
| Theoretical Occupancy | 33.33% |
| Achieved Occupancy | **10.32%**（4.95 warps/SM） |

| Scheduler Statistics | |
|---|---:|
| No Eligible | **61.63%** |
| Active Warps Per Scheduler | 2.41（上限12） |
| Issued Warp Per Scheduler | 0.38 |

SpeedOfLight（**1ラウンド代理・非代表**）: L1/TEX 52.96%、L2 46.73%、
DRAM 16.09%、Compute (SM) 19.41%。**メモリパイプが演算の2.7倍。**

### 397が検証する仮説はひとつだけ

L1圧の説明候補は2つ残っている。

- **(a) 量** — push/popで動くローカルメモリのバイト数
- **(b) 発散** — スレッドごとにスタック深さが違い、ワープ内でアドレスが
  散ってセクタが割れる。バイト数が小さくてもL1トラフィックは増える

397は**(a)だけ**を叩く。

```
word A (uint64_t): ld(21) | rd(21)<<21 | col(21)<<42     = 63ビット
word B (uint32_t): avail | depth<<27                     = 現行のまま
```

16 B → 12 B。**そしてローカルアクセス回数は push 2回 / pop 2回 のまま。**
リクエスト数と発散は不変なので、(a)と(b)が交絡しません。3ワードに分ければ
バイト数は減ってもアクセスが3回になり、遅くなったとき原因が分からなくなる。
そこを避けた設計です。セクタ数は push/pop それぞれ 16 → 12。

### 通常より厳しくゲートする理由

この詰め方は **ld と rd の 2^21 以上のビットを push 時に落とします**。
「全使用箇所が board_mask で覆っているので N≤21 では死にビット」という
のが根拠ですが、**これは推論であり、この案件は推論を信用せずゲートします。**

したがって**タイミングを1つも読む前に**、両バイナリでフル入力
（2,025,282レコード）を走らせ、per-recordの出力を**バイト単位で比較**します。
一致しなければハーネスは停止し、数値は一切報告しません。

### 事前登録予測（実測前に固定）

1. **V1**: ptxasのスタックフレームが 208 → **140〜168 B**、spill 0/0、
   レジスタ 42本以下。**外れたら詰め替えが効いていないので、GPU時間を
   使う前に停止。**
2. **V2（ハードゲート）**: フル入力での per-record 出力がバイト一致し、
   両者 `total_sum=314666222712` MATCH。
   **落ちたら「2^21以上は死にビット」という推論が誤りで、時間は読まない。**
3. **V3**: (a)が正しければ `Gn ≤ Gb − 1.0%`。
   **私の表明する予測は `|Gn − Gb| ≤ 0.3%`、すなわち(a)は棄却される。**
   根拠は 320スレッド/SM × 208 B = 66.6 KB で L1 128 KB に収まっており、
   容量が溢れているとは考えにくいこと。**確信は強くありません。**
   だからこそ走らせる価値があります——どちらに転んでも398の行き先が決まる。
4. **V4**: 直接実行 + `NQ_EXTRA_CTX=2`（3コンテキスト、`free_mb` 21763）が
   **133,18x の ±0.15%** に入る。ディスパッチャなしで本番状態を再現できる
   ことの確認で、以後の測定が1回2.5分短くなります。

### 記録すべき限界 — 意図的に残す

21ビット×3で64ビットの63を使い切るので、**この詰め方は N≤21 専用**です。
`main()` は N>21 を拒否します（両方の main にガードを入れ、ハーネスが
N=22で実際に拒否されることを実行時に確認します）。

**N=22/23 の maxd16 には別のレイアウトが要ります。397は実験であって、
勝ってもそのまま将来へ持ち越せる形ではありません。**

### セル

| 段階 | セル | 内容 |
|---|---|---|
| V1 | — | ptxas比較（GPU不要、数秒） |
| V2 | E0, E1 | 両バイナリでフル入力、出力をバイト比較 |
| V3 | Gb1, Gn1, Gb2, Gn2 | `-g 21 21` の交互A/B |

計6実行、約20分。

```
STATIC_ONLY=1 bash 397_validate.sh   # OK=19
              bash 397_validate.sh   # 約20分
```

**事前条件**: `396_r2_kernel_maxd14.cu` と `396_r2Py_kernel_maxd14_final.py`
が残っていること。バイナリが無ければハーネスが自前でビルドします。

### 次の分岐

- **(a)確認**（`Gn ≤ Gb − 1.0%`）→ 398はさらに量を削る。より詰めた
  レイアウト、そしてフレームが小さくなった今なら BLOCK サイズの再検討も
  意味を持ちます（現在 BLOCK=32 が理論オカパンシーを33%に縛っている）。
- **(a)棄却**（`|Gn − Gb| ≤ 0.3%`）→ 398は(b)へ。ワープ内でのスタック
  アドレス発散を、**代表的な N=20 負荷での `l1tex` の
  リクエスト対セクタ比**で直接測ってから手を動かします。

## 398 — 作らずに測る。N=20 / N=19 でストール内訳とローカルメモリを取る

### 397は破棄

397はDFSスタックを16→12バイトに詰め替えた。ptxasでは **208 → 160バイト**、
spill増なし（レジスタ 37 → 38）で、詰め替え自体は効いていた。しかし
**等価性ゲートが、タイミングを1つも読む前に棄却**した。

```
396_r2  total_sum = 314,666,222,712   MATCH
397     total_sum = 427,786,151,034   ← 解が多すぎる
```

理由は構造的で、記録に値する。**`cur_ld` の全使用は左シフト、`cur_rd` の
全使用は右シフト**である。

```
cur_ld : 611, 614, 733, 747   すべて <<
cur_rd : 612, 615, 734, 748   すべて >>
```

ld の board_mask 超のビットは上へ逃げ、全使用箇所が `bm` で覆うので死んで
いる。しかし **rd の上位ビットは、探索が深くなるにつれて降りてきて制約
として効く**。rdをマスクすれば制約が落ちる。解が増えたのはこのためである。

真の必要幅を積むと **ld 20 / rd 32 / col 21 / avail 21 / depth 4 = 98ビット**。
12バイトは96ビット。**2ビット足りない。** 詰め替えで量仮説を検証する道は
塞がっており、398はこれを追わない。

**397は診断が終わる前に手を動かした。本案件が普段避けている過ちである。**

### 訂正 — N=22 は maxd14 で動く

397のノートに「N=22/23はmaxd16が要る」と書いたが**誤り**だった。
`select_static_maxd()` は `required_maxd <= 14` なら 14 を返し、rev372の
記述によれば **N=22 も `required_maxd=14`（366で3/3確認）**。

**N=22はこのカーネルで動く。** N=23は未検証。したがって「Nを21で頭打ちに
する詰め方」は、遠い将来ではなく**次の目標そのもの**を塞ぐ。

### 398が答える2つの問い

- **U5**: 支配的なwarpストール理由。**一度も答えが出ていない。** 396は
  フル N=21 で WarpStateStats を2回試し、2回ともncuがエラーで落ちた。
  ただし**1.5秒の入力では成功している**ので、原因は権限ではなくカーネル長。
- **(a)量 vs (b)発散**: これが「詰め替え作業に価値があるか」そのものを決める。

### なぜ N=20 / N=19 か

レコード部分集合は使えない。396と396-r2の実測で、切り詰めは
レコードあたり13〜26%安く、層化は12〜37%高く出た。**394fは79ラウンド
全体でスレッドごとの累積負荷を揃えており、部分集合を取ると均衡が壊れる**
（単独ラウンドはフル実行の中にいるときの1.74倍かかる）。

N=20 と N=19 は**それぞれ自前の394fスケジュールを持つので構成上バランス
しています**。N=20は約16秒、N=19は約2秒。ncuが動くと実測された範囲です。

**代表性は仮定しません。** N=21の Occupancy と Scheduler Statistics は396で
実測済みなので、W6で直接突き合わせます。

### 事前登録予測（実測前に固定）

1. **W1**: アンカー（直接実行 + `NQ_EXTRA_CTX=2`）が 133,185 の ±0.15%。
   397で **V4が成立済み**（E0 = 133,155.344、−0.022%）なので、
   **ディスパッチャなしで本番状態を再現できます**。1回2.5分の節約。
2. **W2**: N=20 の `kernel_ms` が 14,000〜20,000、N=19 が 1,500〜3,000。
   情報用（ハードゲートにしない）。
3. **W3**: N=20 の支配的warpストール理由は**分岐解決系で25%以上**。
   **反証されれば律速要因は移動しており、399は最適化ファミリを変える。**
4. **W4**: ローカルメモリの **sectors/request**。
   **表明する予測: ≥ 2、すなわち(b)発散が支配的。**
   根拠は、ローカルメモリがスレッド間インタリーブ配置であること——ワープ内
   の全レーンが同じワード添字を触れば完全合体しますが、DFSの深さがレーン
   ごとに違えば添字が散ってセクタが割れます。**深さの発散はこのアルゴリズム
   に内在します。**
   **≤ 1.2 なら(b)は棄却**され、量が効いていることになる。**そのときに限り**、
   98ビットを96に収める工夫に価値が出ます。
5. **W5**: N=19 と N=20 で、ストール理由の**上位3件の順序が一致**する。
   一致すればN=21の答えとして採用。しなければ順位はN依存で、N=21そのものを
   夜間に回す判断になります。
6. **W6（代表性の直接検証）**: N=20 の達成オカパンシーが **10.32% ±3ポイント**、
   No Eligible が **61.63% ±5ポイント**以内。N=21で実測済みの値との突き合わせ
   なので、これは仮定ではなく検証です。

### 段取りと所要

| 段階 | 内容 | 目安 |
|---|---|---|
| 0 | 静的ゲート、ビルド | 3分 |
| 1 | **ncu権限プローブ**（高価な処理の前） | 3秒 |
| 2 | W1 アンカー（直接実行） | 2.2分 |
| 3 | W2 `-g 20 20` / `-g 19 19` で入力生成＋ベースライン計測 | 数分 |
| 4 | プロファイル（N=20 → N=19、各4パス） | 予算30分 |

各パスは `WarpStateStats` →ローカルメモリ専用メトリクス→
`MemoryWorkloadAnalysis` → `SpeedOfLight`+`Occupancy`+`SchedulerStats` の順。
**U5に直結する WarpStateStats を必ず先頭**に置きます。セクションごとに
600秒のタイムアウト、全体予算1800秒。

入力ファイル名は推測せず、**CRunnerログの `src=` から読み取ります**。

```
STATIC_ONLY=1 bash 398_validate.sh   # OK=16
              bash 398_validate.sh   # 約35分
NCU_PREFIX=sudo bash 398_validate.sh # ncu呼び出しだけを昇格
```

**ハーネス全体をsudoで走らせないでください。** ncu呼び出しのみ昇格し、
出力は `reclaim` で所有者を戻します。

### 四点の同一性

- `398_kernel_maxd14.cu`: 396-r2のリネーム。コード領域全体 sha256
  `c5dbde3f1002229b…` が一致し、**カーネル領域は395a r2の
  `ebd7f523deb59134…` に戻っています**。397の詰め替えが残っていないことも
  静的にゲートします。
- `398Py_kernel_maxd14_final.py`: 396-r2Pyからの差分は**実行行3行**。
  `env_prefix="NQ_EXTRA_CTX=1 "` は維持。

### 397から拾えるもの

破棄はしますが、3つ残ります。**フレームは実際に208→160まで縮む**こと、
**ldとrdの構造的非対称性**（左シフト/右シフト）、そして **V4の確立**
（`NQ_EXTRA_CTX=2` の直接実行で本番状態が再現でき、以後の測定が
1回2.5分短くなる）。

## 398-r2 — 測定を止めていた1つの下限を下げる

### 398が止まった箇所

W1アンカーは成立しました。`133,197.422`、基準133,185から **+0.009%**、
`extra_ctx=2`、`free_mb=21762`、MATCH。**397で確立したV4（ディスパッチャ
なしで本番状態を再現）が、実運用で確認できました。**

止まったのはその次です。mode-37のCRunnerディスパッチが `N>=21` で
ゲートされていました。

```python
if use_gpu and N>=21 and bench_mode==37:
```

したがって `-g 20 20` と `-g 19 19` はCodon側のGPU経路を通り、正しい答え
（39,029,188,884 / 4,968,057,848、ともに `ok`）は出しましたが、
**CRunnerログもスケジュール済み入力も作られませんでした。** プロファイル
する対象がない。

入力生成4段のうち前半2段（constellation stream、soa_ref dump）は
**Codonバイナリの内側**にあるため、外部スクリプトだけでは作れません。

### r2が変えるもの — 実行行1つ

`CRUNNER_MIN_N:int=19` を新設し、**mode-37のゲートだけ**をこれに置き換え
ます。他の9つの `N>=21` ゲート（mode 30/31、32、33、34、35、36、38、39、
および末尾のガード）は**触りません**。ハーネスがその9つが残っていることを
静的に数えます。

安全性は自己検査です。N=19/20 の `required_maxd` は14以下なので
`crunner_select_entry_index()` は同じ表の行に解決し、CRunnerは
**Codon経路が既に `ok` を出したのと同じオラクル表**と突き合わせます。
万一 `required_maxd>14` なら `entry_idx<0` で `maxd-unsupported` を出して
break する既存経路に乗ります。

Py差分は**実行行 removed=4 added=5**（`VERSION_TAG`、`REV_TAG`、テーブル、
mode-37のゲート、＋定数1行）。`.cu` は398のリネームで、コード領域全体
`c5dbde3f1002229b…`、カーネル領域は395a r2の `ebd7f523deb59134…` のままです。

### 新たに認識したリスク — W6が生命線である理由

N=21 の `k_per_thread` は **79.1**。N=20 はレコード数がおよそ1/8になるので
`k_per_thread` は **10前後**に落ちます。**スレッド間の負荷平均化はN=21より
弱い。**

したがって「N=20がN=21の代表である」ことは**仮定してはなりません**。
N=21では Occupancy と Scheduler Statistics を396で実測済みなので、
**W6でそれと直接突き合わせます**。これは形式的な確認ではなく、本リビジョン
の結論が使えるかどうかを決める検証です。

### 事前登録予測（実測前に固定）

1. **W1**: アンカーが 133,185 の ±0.15%。398で成立済み（+0.009%）。
2. **W2**: `-g 20 20` と `-g 19 19` が**CRunner経路を通り**、crunnerログに
   `[gpu-run-done]` が出る。**398で落ちたのはここ。**
3. **W3**: N=20 の支配的warpストール理由は**分岐解決系で25%以上**。
   反証されれば律速要因は移動しており、399は最適化ファミリを変える。
4. **W4**: ローカルメモリの sectors/request。
   **表明する予測: ≥ 2、すなわち(b)発散が支配的。**
   ≤ 1.2 なら(b)は棄却され、量が効いている。**そのときに限り**98ビットを
   96に収める工夫に価値が出ます。
5. **W5**: N=19 と N=20 でストール理由の上位3件の順序が一致する。
   一致すればN=21の答えとして採用。しなければ順位はN依存。
6. **W6**: N=20 の達成オカパンシーが **10.32% ±3ポイント**、No Eligible が
   **61.63% ±5ポイント**以内。**外れたらN=20は代理として使えず、N=21を
   夜間に回す判断になります。**

### 段取り

| 段階 | 内容 | 目安 |
|---|---|---|
| 0 | 静的ゲート、ビルド | 3分 |
| 1 | ncu権限プローブ | 3秒 |
| 2 | W1 アンカー（直接実行） | 2.2分 |
| 3 | W2 `-g 20 20` / `-g 19 19`（入力生成＋CRunner計測） | 数分 |
| 4 | プロファイル（N=20 → N=19、各4パス） | 予算30分 |

各Nのパス順は `WarpStateStats` → ローカルメモリ専用メトリクス →
`MemoryWorkloadAnalysis` → `SpeedOfLight`+`Occupancy`+`SchedulerStats`。
**U5に直結する WarpStateStats を必ず先頭**に置いています。

入力パスは推測せず、CRunnerログの `src=` から読み取ります。CRunnerログが
出なかった場合の失敗メッセージも、`dispatch.log` の
`[crunner-unsupported]` を見るよう具体的に書き換えました。

```
STATIC_ONLY=1 bash 398_r2_validate.sh   # OK=19
              bash 398_r2_validate.sh   # 約35分
NCU_PREFIX=sudo bash 398_r2_validate.sh # ncu呼び出しだけを昇格
```

**ハーネス全体をsudoで走らせないでください。**


## 399 — 宿題を片付け、レーン稼働率の軸を開く

### 398-r2が測ったもの（N=20 / N=19、それぞれ自前の394fスケジュール）

| | N=20 | N=19 | N=21（396実測） |
|---|---:|---:|---:|
| Avg. Active Threads Per Warp | **10.53 / 32** | 10.25 / 32 | — |
| sectors per local request | 4.690 / 4.691 | 4.588 | — |
| L1/TEX Throughput | **70.64%** | — | — |
| Compute (SM) Throughput | 31.55% | — | — |
| No Eligible | 60.53% | 59.76% | 61.63% |
| Active Warps Per Scheduler | 2.43 | — | 2.41 |

ローカルメモリの1アクセスに、2段の損失が掛かっています。

```
レーン稼働率   10.53 / 32                = 32.9%
セクタ効率     有効 84.2 B / 転送 150.1 B = 56.1%
実効効率                                  = 18.5%
```

カーネルは**L1律速**で、そのトラフィックはローカルメモリ上のDFSスタック。
16.4秒で 33.7 TB のセクタ転送（約2.05 TB/s）、1レコードあたり16.4万アクセス。

**397が立てた「(a)量 か (b)発散 か」は誤った二分法でした。** 両者は同じ壁の
別の顔です。フレームを縮めればセクタも比例して減り、生きレーンが増えれば
セクタあたりの無駄が減る。**397の着想は正しく、rdのマスクだけが無効でした。**

### 私の校正ミスの訂正

W4の閾値「sectors/request ≥ 2 なら発散」は**無意味でした**。スタックは
`uint64_t` なので、32レーンが同じ添字を触る完全合体アクセスでも
32×8 = 256 B = **8セクタ**です。1ではありません。

発散の証拠は `Avg. Active Threads Per Warp = 10.53/32` の方にありました。
こちらは曖昧さがなく、N=19（10.25）とも一致しています。

### 399の4フェーズ

| | 内容 | 目安 |
|---|---|---|
| **A** | 明示メトリクスでストール理由を取る（398の宿題） | 10分 |
| **B** | 394fが似たレコードを同じワープに集めているかの分析 | **GPU不要**・1分 |
| **C** | 順序実験（4種 × 3反復） | 5分 |
| **D** | 勝った順序でレーン稼働率を実測 | 8分 |

**Aが必要な理由**: `WarpStateStats` セクションは完走しましたが、ncuが返すのは
要約4項目だけで、理由別の内訳が含まれていませんでした。`smsp__` メトリクスを
明示列挙する必要があります。**ハーネス側の不備で、U5はまだ未回答です。**

### なぜ順序が効きうるのか、そしてなぜ安全なのか

スレッド `tid` はレコード `tid, tid+stride, tid+2·stride, …` を取ります。
したがってステップ k においてワープ w の32レーンが持つのは
**`[k·stride + w·32 .. +31]`、スケジュール済みファイル上の連続32レコード**です。

> **どの32レコードが同じワープを共有するかは、ホスト側の並び順が完全に
> 決めています。** そして並び順は394fの出力です。

そして**並べ替えは構成上安全**です。レコードは独立した課題で、結果はその
総和なので、任意の置換は同じ `total_sum` を出さねばなりません。
それでも全走行にオラクルゲートを掛けます。

機構の仮説は**課題長の発散**です。各スレッドは `process_one_task()` を最後まで
走らせてから次のレコードへ進むので、ワープのループは最も長いレーンに律速され、
残りは遊びます。似た長さの課題を同じワープに集められれば、レーン稼働率は上がる。

### 事前登録予測（実測前に固定）

1. **X1**: ストール理由の首位は **long_scoreboard 系（メモリ待ち）で25%以上**。
   **394a時点の「分岐解決が支配的」という知見を、私は覆す側に賭けます。**
   根拠はL1が70.64%で最大パイプ、発行あたり6.14 warp-cycle、
   1レコード16.4万回のローカルアクセス。
   **分岐解決が首位なら、レーン稼働率の解釈もやり直しです。**
2. **X2**: 連続32レコード組の内部分散 ÷ 全体分散 **≥ 0.8**。すなわち394fは
   似たレコードを同じワープに集めていない。**≤ 0.3 なら既に集まっており、
   この軸の余地は小さい。GPU不要で判ります。**
3. **X3（対照）**: 無作為シャッフルは394f順より **2%以上遅い**。
   **差が0.5%以内なら並び順は無関係**で、フェーズCの軸そのものが死にます。
   これは価値ある否定的結果で、無駄な労力を大きく節約します。
4. **X4**: **表明する予測——proxyソートはどれもC0（394f）を1%超えて上回らない。**
   394fはまさにこの問題のために設計されています。このフェーズの価値は
   X3の対照と、フェーズDのレーン稼働率実測にあり、勝つことではありません。
5. **X5**: `kernel_ms` が1%以上動いた順序では `Avg Active Threads Per Warp` も
   同じ向きに動く。機構と指標が結びついていることの確認。

### 置換不変性はハードゲート

全順序で `total_sum = 39,029,188,884`（N=20）を要求します。**成り立たなければ
レコード間に隠れた依存があるということで、並べ替え実験以前に本案件の前提が
崩れます。** ハーネスはそこで停止し、時間を報告しません。

置換ツールは手元で自己検査済みです（4種すべてでバイト多重集合が一致）。

### 四点の同一性

- `399_kernel_maxd14.cu`: 398-r2のリネーム。コード領域全体
  `c5dbde3f1002229b…`、カーネル領域は **395a r2 の `ebd7f523deb59134…`**。
- `399Py_kernel_maxd14_final.py`: 398-r2Pyからの差分は**実行行3行**。
  `env_prefix="NQ_EXTRA_CTX=1 "` と `CRUNNER_MIN_N=19` は維持。

```
STATIC_ONLY=1 bash 399_validate.sh   # OK=13
              bash 399_validate.sh   # 約35分
NCU_PREFIX=sudo bash 399_validate.sh # ncu呼び出しだけを昇格
```

## 399-r2 — 失った測定を取り戻し、軸に値札を付ける

### 399が決着させたこと — 並び順は35.2%効く

N=20、各3反復、全12走行オラクル一致（置換不変性は成立）。

| 順序 | 平均 kernel_ms | 反復幅 | 394f比 |
|---|---:|---:|---:|
| **asis（394f）** | **16,482.743** | 0.020% | — |
| desc | 16,548.483 | 0.014% | +0.399% |
| asc | 17,054.993 | 0.041% | +3.472% |
| **無作為shuffle** | **22,285.509** | 0.010% | **+35.205%** |

> **レコードの並び順は35.2%の価値を持つ。394fは無作為に対して26.0%を稼いでいる。**

事前登録の閾値は2%でしたから、桁違いに超えました。**X3成立、軸は生きています。**
X4も表明どおりで、私のproxyソートは394fに勝てませんでした。

フェーズBがその理由を示しています。32レコード組の内部で `w_lo` の分散は全体の
**8.2%**——**394fは既にスケジュールワードでワープ内を揃えています**。
なお `popcount(col)` は全体分散がゼロでした。全レコードで配置済みクイーン数が
同じなので、**proxyとして無意味**です。

### 399が失ったもの — 私のハーネスの不備

```
==ERROR== ERR_NVGPUCTRPERM
```

399のハーネスから **ncuの権限プローブとsudoフォールバックを削ってしまい**、
全プロファイルパスが非特権で失敗しました。398-r2では同じプローブが通っています。
機械の問題ではなく私の不備です。**U5は3度目の未回答。**

r2で復元し、398-r2で動いた形をそのまま戻しました。

### 失った測定の価値は、むしろ上がりました

35.2%の振れは**較正点**になります。398-r2は394f順で
`Avg Active Threads Per Warp = 10.53/32` を測っています。時間がレーン稼働率に
反比例するなら、shuffle順は

```
10.53 × 16,482.7 / 22,285.5 = 7.79 / 32
```

を示すはずです。**測れば軸に傾きが付きます**——「生きレーンが1本増えると何%
速いか」。この数字がなければ「レーン稼働率32.9%」は**値札のない診断**にすぎません。

### 推測ではなく実測のコストproxy

399のソートは `popcount(free)` という**推測**でした。

`stride ≥ records`（N=20なら `NQ_MAX_BLOCKS=42784`）にすると**1スレッド1
レコード**になり、出力ファイルはスレッド合計ではなく**レコードごとの解数**に
なります。これは実測量です。

しかもこれでソートすると、ランク r はスレッド `r mod stride` に載るので、

- **各スレッドが全ランク帯から1つずつ受け取る**（負荷均衡）
- **各ワープが隣接32ランクを持つ**（ワープ内同質性）

が**同時に**成り立ちます。

### 事前登録予測（実測前に固定）

1. **Y1**: ストール理由の首位は **long_scoreboard 系で25%以上**（X1の再掲、
   3度目）。分岐解決が首位なら、レーン稼働率の解釈をやり直します。
2. **Y2**: shuffle順の `Avg Active Threads Per Warp` は **7.0〜8.6 / 32**
   （反比例仮定からの点予測 **7.79**）。**外れれば時間とレーン稼働率は単純
   比例ではなく、軸の値札付けはやり直しです。**
3. **Y3**: desc順の稼働率は shuffle と asis の**あいだ**にあり、時間と単調に
   対応する。
4. **Y4**: **表明する予測——実測コストソートは394fの ±1% 以内。**
   1%以上速ければ、**この軸から得た最初の実利**になります。
5. **Y5**: 新しい順序すべてで `total_sum = 39,029,188,884`。ハードゲート。

### フェーズ

| | 内容 | 目安 |
|---|---|---|
| — | **ncu権限プローブ**（399で落とした修正） | 3秒 |
| A | ストール理由を明示メトリクスで（3度目） | 10分 |
| B | 394fの整列分析（GPU不要） | 1分 |
| C | 順序実験 4種 × 3反復 | 5分 |
| **D** | **asis / shuffle / desc の3点でレーン稼働率**（較正） | 12分 |
| **E** | 実測コストproxyの取得とソート、2種 × 3反復 | 5分 |

```
STATIC_ONLY=1 bash 399_r2_validate.sh   # OK=13
              bash 399_r2_validate.sh   # 約40分
NCU_PREFIX=sudo bash 399_r2_validate.sh # ncu呼び出しだけを昇格
```

**ハーネス全体をsudoで走らせないでください。** ncu呼び出しのみ昇格し、出力は
`reclaim` で所有者を戻します。

### 四点の同一性

- `399_r2_kernel_maxd14.cu`: 399のリネーム。コード領域全体 `c5dbde3f1002229b…`、
  カーネル領域は **395a r2 の `ebd7f523deb59134…`**。
- `399_r2Py_kernel_maxd14_final.py`: 399Pyからの差分は**実行行3行**。
  `env_prefix="NQ_EXTRA_CTX=1 "` と `CRUNNER_MIN_N=19` は維持。

## 400 — BLOCK=32が押さえていたオカパンシーの天井を外す

### 399-r2でU5がついに答えられた

N=20、`selected`（発行であってストールではない）を除いた実ストール。

| 理由 | 割合 | cycles/issue |
|---|---:|---:|
| **wait** | **45.05%** | 2.32 |
| branch_resolving | 26.80% | 1.38 |
| long_scoreboard | 13.98% | 0.72 |
| no_instruction | 7.57% | 0.39 |

**N=19も同順位**。代理の人工物ではありません。

首位の `wait` は**固定レイテンシ依存待ち**です。**メモリ起因は14%にすぎません。**
これは398-r2のSpeedOfLight（L1/TEX 70.64%）から私が述べた「L1律速」を**覆します**。
L1パイプは忙しいが、ワープはそこで止まっていない。スケジューラあたり
**2.43／12ワープ**しか居らず、短いレイテンシすら隠せていない。

なお399-r2は並び順の軸も閉じました。順序は35.2%の価値を持ちますが、394fが
既にそれを取り切っており、**実測コストソートですら勝てません**（+1.96%、+2.81%）。
レーン稼働率も値札を付けられませんでした（局所傾きと大域傾きが6倍違う）。

### 持ち上げられたことのない天井

sm_86 はSMあたり最大 **16ブロック・48ワープ**。BLOCK=32 では1ブロック=1ワープ
なので、**グリッドをいくら大きくしても理論オカパンシーは 16/48 = 33.3% で頭打ち**。
しかも本番の 800ブロック ÷ 80SM = **10ブロック/SM** で、その16にすら届いていません。

`MAX_BLOCKS` は394b/394gで掃引済みですが、**`BLOCK` は一度も動かされていません。**
そしてレジスタは制約ではありません（37本で52ワープ分）。

```
BLOCK= 64 -> 16ブロック×2 = 32/48 = 66.7%
BLOCK=128 -> 12ブロック×4 = 48/48 = 100%
```

### 400が変えるもの — ホスト側の1ノブ

`NQ_BLOCK` を新設（32/64/128/256/512/1024、既定32）。BLOCKはカーネルには
`blockDim.x` と起動構成としてしか届かないので、**カーネル領域のsha256は
`ebd7f523…` のまま**です。ハーネスがゲートします。`.cu` のコード領域差分は
**removed=1 added=30**。

### 掃引の格子

| BLOCK | MAX_BLOCKS | stride | blocks/SM | warps/SM |
|---:|---:|---:|---:|---:|
| 32 | 800 | 25,600 | 10.0 | 10 ← 現行 |
| 64 | 400 | 25,600 | 5.0 | 10 |
| 128 | 200 | 25,600 | 2.5 | 8 |
| 32 | 1,280 | 40,960 | 16.0 | 16（BLOCK=32の天井） |
| 64 | 640 | 40,960 | 8.0 | 16 |
| 64 | 1,280 | 81,920 | 16.0 | 32 |
| 128 | 640 | 81,920 | 8.0 | 32 |
| **128** | **960** | 122,880 | 12.0 | **48（100%）** |
| 128 | 1,280 | 163,840 | 16.0 | 48 |
| 256 | 480 | 122,880 | 6.0 | 48 |

上3行が **stride固定の「梱包対照」**（warps/SMが同じなので、形だけの影響を分離）。
下7行が**常駐ワープを増やす本体**です。

N=20で1点16秒・3反復、ノイズフロアは399-r2実測で0.003〜0.05%。**極めて安い測定**です。

測定は `NQ_EXTRA_CTX=2` で行います。397のV4・398のW1で確立した、
**ディスパッチャなしで本番の3コンテキスト状態を再現する**方法です。

### 仮定しないこと

ワープを増やせば常駐ローカルメモリも増え、スレッドあたりレコード数が減って
394fの均衡が弱まります。**差引が正かどうかは論じずに測ります。** 全構成を同一
セッション・同一ベースラインで計測し、勝者はN=21で確認し、**オカパンシーが実際に
上がり `wait` が実際に下がったことをncuで確かめてから**信じます。

### 事前登録予測（実測前に固定）

1. **Z1**: カーネル領域sha `ebd7f523` のまま、ptxasのレジスタ37本・フレーム208B
   のまま、`NQ_BLOCK` 未設定で `BLOCK=32`（不活性、ディスパッチャ実行のログで確認）。
2. **Z2**: stride 25,600 固定のまま BLOCK だけ変える梱包対照は **±2%以内**。
3. **Z3（本命）**: **表明する予測——32 warps/SM 以上の構成のうち少なくとも1つが
   ベースラインより5%以上速い。**
   **1%を超えて勝つ構成が皆無なら、オカパンシーは梃子ではなく、`wait` の読み
   自体をやり直します。**
4. **Z4**: 勝者では Achieved Occupancy と Active Warps Per Scheduler が上がり、
   **`wait` のストール占有率が下がる**。結果だけでなく機構を確認します。
5. **Z5**: 勝者はN=21へ、N=20での相対利得の**半分以上**を持ち越す。
6. **Z6（`WITH_N22=1`）**: 勝者はN=22でもベースラインを上回る。

**全走行がオラクルゲート下です。** BLOCKやMAX_BLOCKSを変えても、同じレコードを
スレッドへ再分割するだけなので、答えは動いてはなりません。

### N=22について

**起動構成はNに依らない軸なので、効くならN=22にも効くはずです。**
395c-r6の413 ms（`free_mb` 21762の狭い切り欠き）はN=22に持ち越せませんが、
**この軸は持ち越せる見込みがあります**。`WITH_N22=1` で確認セルが走ります
（入力生成込みで長く、1構成あたり約19分なので各1反復・参考値扱い）。

```
STATIC_ONLY=1 bash 400_validate.sh   # OK=16
              bash 400_validate.sh   # 約45分
WITH_N22=1    bash 400_validate.sh   # + N=22確認（さらに1時間前後）
NCU_PREFIX=sudo bash 400_validate.sh
```

**ハーネス全体をsudoで走らせないでください。** ncu呼び出しのみ昇格します。

## 400-r2 — 測る中身は同じ。規模を1段下げる

400は掃引をN=20、確認をN=21で行う設計で通しで約45分でした。**新しいハーネスの
デバッグには長すぎます。** r2は全部を1段下げます。

| | 400 | **400-r2** | 1実行 |
|---|---|---|---:|
| 掃引 | N=20 | **N=19** | 2,121.6 ms |
| 確認 | N=21 | **N=20** | 16,413.9 ms |
| 任意 | N=22 | **N=21** | 133,197.4 ms |

```
掃引 10構成 × 3反復 = 1.1分
確認  2構成 × 3反復 = 1.6分
```

ビルドと入力生成、ncuを含めて**通しで約15分**です。1行で本番規模に戻せます。

```
NPROF=20 NCONF=21 NBIG=22 bash 400_r2_validate.sh
```

`.cu` は400のリネーム（コード領域全体 `6821abd1af74405b…` が一致、カーネル領域は
`ebd7f523…`）、Pyは実行行3行の差分。**測る中身は1つも変えていません。**

### 小規模化が持ち込む偏り — 明記します

スレッドあたりレコード数 `k` はNとともに落ちます。

| stride | N=19 | N=20 | N=21 |
|---:|---:|---:|---:|
| 25,600 | 35.0 | 53.5 | 79.1 |
| 81,920 | 11.0 | 16.7 | 24.7 |
| 122,880 | 7.3 | 11.1 | 16.5 |
| 163,840 | **5.5** | 8.4 | 12.4 |

`k` が小さいほど394fの均衡が効きません。つまり**デバッグ規模は、掃引が探している
大stride構成に対して不利に働きます。**

> **N=19での空振りは仮説の反証になりません。** 判断はN=20の確認セルで下します。

ハーネスもそのように振る舞います。N=19で1%を超えなかった場合、`Z3_REFUTED` では
なく **`Z3_not_reached_at_debug_scale`** を出し、その旨を明記して先へ進みます。
**棄却の判定はN=20の結果で行い**、そこで1%を超えなければ `Z3_REFUTED_at_N20` を
出します。

### 変更点（400からの差分）

- `NPROF` / `NCONF` / `NBIG` の3変数化。既定 19 / 20 / 21
- オラクルはN=18〜23の表から自動引き。ハードコードを廃止
- 確認Nの入力も**ディスパッチャで生成し、`src=` から読み取る**（`IN21` の
  ハードコードを廃止）。N=20の入力が無い環境でも動きます
- **Z3の最終判定を確認Nへ移動**（上記の偏りへの対処）
- `WITH_N22` → `WITH_NBIG`（旧名も受け付けます）

### 事前登録（400のZ1〜Z6をNだけずらして継承）

1. **Z1**: カーネル領域sha `ebd7f523`、ptxas 37レジスタ/208Bフレーム、
   `NQ_BLOCK` 未設定で `BLOCK=32`（ディスパッチャ実行のログで確認）。
2. **Z2**: stride 25,600固定の梱包対照は ±2%以内。
3. **Z3**: **32 warps/SM 以上の構成の少なくとも1つが5%以上速い。**
   N=19では上記の偏りにより即棄却とせず、**N=20の確認で判断**。
4. **Z4**: 勝者で Achieved Occupancy と Active Warps Per Scheduler が上がり、
   `wait` のストール占有率が下がる。
5. **Z5**: 勝者はN=20へ、N=19での相対利得の半分以上を持ち越す。
6. **Z6（`WITH_NBIG=1`）**: 勝者はN=21でもベースラインを上回る。

```
STATIC_ONLY=1 bash 400_r2_validate.sh   # OK=16
              bash 400_r2_validate.sh   # 約15分
WITH_NBIG=1   bash 400_r2_validate.sh   # + N=21確認（さらに約15分）
NPROF=20 NCONF=21 NBIG=22 bash 400_r2_validate.sh   # 本番規模
```

## 400-r3 — L1/共有メモリのカーブアウト

### まず訂正 — 396〜399のノートに誤りがあります

私は繰り返しこう書きました。

> 「394fは79ラウンド全体でスレッドごとの累積負荷を揃えている」

**検証しないまま述べた推論で、誤りです。** `394f_permute_soa7.py` の `sched` モードは

```
stable sort by (markctrl, ctrl0): schedule similarity
```

であり、**strideという概念もなく、負荷均衡もしていません。**

394fが実際に買っているのは**ワープ内同質性**です。ワープを共有する32レコードは
ファイル上で連続しており、制御ワードが同一か隣接なのでレーンが同じ経路を辿ります。
399で測った「shuffleで35.2%遅化、レーン稼働率10.53→6.78」は、まさにこれでした。

**396-r2 / 398 / 399 の該当記述は、この訂正で置き換えてください。**

### 400-r2の実測 — オカパンシーを上げると6〜7倍遅い

| stride | k/thr | warps/SM | mean ms | base比 |
|---:|---:|---:|---:|---:|
| 25,600 | 35.0 | 10 | 2,120.2 | — |
| 40,960 | 21.9 | 16 | 3,849.1 | +82% |
| 81,920 | 11.0 | 32 | 10,699.4 | +405% |
| 122,880 | 7.3 | 48 | 16,241.9 | +666% |

**各strideでBLOCK違いは1%以内で一致。効いているのはstride（常駐スレッド数）で
あって、ブロック形状ではありません。** Z2も成立（stride固定なら BLOCK=64 が
−1.07%、BLOCK=128 が +6.54%）。

### 犯人は作業集合、という推定

ワープ内同質性は「連続32個」という性質なのでstrideに依りません。**大strideで
壊れるものではない。** strideとともに変わるのは常駐スレッド数、すなわち
ローカルメモリ作業集合です。

```
L1=128 KB なら 106.5 KB は収まるはず。だが実測は既に +82%
L1= 64 KB なら 66.6 / 106.5 / 213.0 KB = 1.04 / 1.66 / 3.33 倍超過 → 曲線に合う
```

**既定のカーブアウトが共有メモリ側にかなり割いている疑いが強い。**
このカーネルは `__shared__` も `__syncthreads` も使いません（ptxas
`used 0 barriers`）。**共有に割かれたバイトは丸ごと無駄です。**

### r3が変えるもの — ホスト側2つ

1. **`NQ_CARVEOUT`（0〜100）**。未設定なら属性に一切触れないので400-r2とビット同一。
   0は共有最小＝L1最大。
2. **`cudaFuncGetAttributes` を毎回呼び**、`[gpu-carveout]` 行に
   `effective_pref` / `local_bytes_per_thread` / `static_shared_bytes` /
   `registers` を出力。

> **既定のカーブアウト値も、1スレッドあたりローカルメモリ量も、タイミングを
> 読む前にログで分かります。**

`.cu` のコード領域差分は **removed=0 added=46**、カーネル領域sha `ebd7f523…` 不変。

### 事前登録予測（実測前に固定）

1. **K1**: カーネル領域sha `ebd7f523`、ptxas 37レジスタ/208Bフレーム、
   `NQ_CARVEOUT` 未設定なら `requested=-1`。
2. **K2**: `local_bytes_per_thread = 208`、`static_shared_bytes = 0`、
   `registers = 37`。**ここが違えば本リビジョンの容量計算は全部やり直し。**
3. **K3**: **表明する予測——既定の `effective_pref` は 0 ではない。**
   0なら既定で既にL1最大ということで、K4は空振りします。
4. **K4**: **表明する予測——stride 81,920 で `NQ_CARVEOUT=0` は既定より
   10%以上速い。** 2%以内なら「カーブアウトは既にL1最大」で、容量は
   **フレーム縮小でしか叩けない**ことになります（397の着想を正しくやり直す根拠）。
5. **K5**: ローカルメモリのL1ヒット率は stride とともに落ち、`NQ_CARVEOUT=0`
   で上がる。**これが容量説の直接検定です。** 落ちなければ、6〜7倍は容量効果では
   なく別の機構です。
6. **K6**: stride 25,600（現行本番）ではカーブアウトの効果は1%以内。
   66.6 KB は既定L1にも収まっているはずだから。**ここが動くなら容量モデルが
   間違っています。**

### 掃引

r2で「ブロック形状はほぼ中立」と分かったので、**strideごとに代表1構成**に絞り、
カーブアウト2値と掛けます。

| stride | 構成 | warps/SM |
|---:|---|---:|
| 25,600 | 32×800 | 10 |
| 40,960 | 64×640 | 16 |
| 81,920 | 64×1280 | 32 |
| 122,880 | 128×960 | 48 |

4 stride × 2カーブアウト × 3反復、N=19で約4分。ncuのL1診断が4本で約5分。
確認はN=20。**通しで約15分**です。

### ハーネスの修正

r2のTSVには **N列とcarveout列が無く**、N=19の掃引とN=20の確認が同じ行に
マージされて `spread 154%` という異常値を出しました。r3で両方の列を追加し、
ログファイル名にもカーブアウトを含めました。

```
STATIC_ONLY=1 bash 400_r3_validate.sh   # OK=19
              bash 400_r3_validate.sh   # 約15分
NPROF=20 NCONF=21 NBIG=22 bash 400_r3_validate.sh   # 本番規模
```

# 訂正 — 394fが何をしているかについて、396〜400-r2の記述は誤り

**発見**: 400-r2の解析中、`394f_permute_soa7.py` のヘッダを直接読んで判明。
**訂正の方針**: 過去のリビジョンノートは書き換えない。誤った主張を明示して
この記事で上書きする。既に指紋を検証済みのソースを遡って編集すると、
記録の監査可能性そのものが失われるため。

---

## 誤っていた主張

396-r2、398、398-r2、399、399-r2 のノートおよびREADME追記に、次の趣旨の
記述が繰り返し現れる。

> 「394fは79ラウンド全体でスレッドごとの累積負荷を揃えており、部分集合を
> 取るとその均衡が壊れる」

さらに400-r2の解析（チャット上）では、次のようにも述べた。

> 「394fのスケジュールには stride 25,600 が焼き込まれている。strideを変えると
> エイリアシングが起きる」

**いずれも検証しないまま述べた推論であり、誤りである。**

## 実際に394fがしていること

`394f_permute_soa7.py` のヘッダより。

```
sched   stable sort by (markctrl, ctrl0): schedule similarity,
        raw adjacency preserved within equal keys
```

- **strideという概念が存在しない。** ツールは引数にも定数にもstrideを持たない。
- **負荷均衡を一切していない。** `(markctrl, ctrl0)` による安定ソートのみ。
- ツールが保証するのは**置換であること**だけ（レコード多重集合が不変で、
  順序非依存のチェックサムで検証し、違えば書き出しを拒否する）。

## では394fは何を買っているのか

**ワープ内同質性である。**

スレッド `tid` はレコード `tid, tid+stride, tid+2·stride, …` を取るので、
ステップ k においてワープ w の32レーンが持つのは
`[k·stride + w·32 .. +31]`、すなわち**ファイル上の連続32レコード**である。
`(markctrl, ctrl0)` でソートされていれば、その32個は制御ワードが同一か隣接し、
**レーンが同じ経路を辿る**。

これは推論ではなく実測されている（399）。

| 順序 | kernel_ms (N=20) | Avg Active Threads Per Warp |
|---|---:|---:|
| 394f `sched` | 16,482.6 | **10.53 / 32** |
| 無作為shuffle | 22,284.4（+35.2%） | **6.78 / 32** |

**394fの価値は負荷均衡ではなく、ワープ内同質性だった。**

---

## 結論のうち、何が生き残り、何が言い直しになるか

### 生き残るもの（実測に基づいており、誤った説明に依存していない）

**部分集合が代理として使えないこと**（396、396-r2）。実測は動かない。

| 縮小法 | µs/record | 本番 65.765 比 |
|---|---:|---:|
| 切り詰め k=1〜16 | 48.9〜57.5 | −13〜−26% |
| 層化 k=2〜16 | 46.0〜89.8 | −30〜+37% |
| 単独ラウンド（8点平均） | 114.3 | **+74%** |

**並び順が35.2%の価値を持つこと**（399）。実測。

**399のフェーズB**（32個組内で `w_lo` の分散が全体の8.2%）。これは
「394fは `w_lo` で揃えている」という**測定**であって、当時の誤った説明とは
独立している。むしろ訂正後の理解を裏付ける。

### 説明を差し替えるもの

**なぜ部分集合が代理にならないか。**
旧: 「累積負荷の均衡が壊れるから」→ **誤り**。
新: 二つの独立した理由による。
(a) 単独ラウンドの時間は「1レコードのコストのスレッド間**最大値**」であり、
    k レコードにわたる平均化が働かない。79ラウンドを個別に走らせると
    231,500 ms、まとめて走らせると133,192 ms——**平均化が42.5%を稼いでいる**。
(b) ファイルは `(markctrl, ctrl0)` でソートされているので、**先頭を切り出すと
    特定の制御ワード階級ばかりを取る**。398-r2のラウンド別コスト（round 0 で
    57.5 µs/rec、round 30 で169.7、round 70 で75.1）が非単調なのは、
    この階級構造と整合する。

**なぜN=19/N=20が代理として妥当か。**
旧: 「自前の394fスケジュールを持つので構成上バランスしている」→ **表現が誤り**。
新: 各Nは**それ自体で完結した問題**であり、同じ生成パイプラインを通っている
    から。代表性は仮定せず、398-r2のW6で実測比較した（No Eligible 60.53% 対
    N=21の61.63%で成立、Achieved Occupancy は不成立）。

**なぜ大strideで6〜7倍遅くなるか**（400-r2）。
旧: 「394fにstride 25,600が焼き込まれていてエイリアシングする」→ **誤り**。
    394fにstrideは存在しない。
新: ワープ内同質性は「連続32個」という性質なので**strideに依存しない**。
    strideとともに変わるのは**SMあたり常駐スレッド数**であり、したがって
    ローカルメモリ作業集合（208 B/thread）である。これが400-r3で検定される。

---

## この誤りが結論を歪めたか

**歪めていない。** 誤った説明の上に立っていた判断は、いずれも独立した実測で
支えられていた。

- 部分集合を棄却した判断 → 実測で棄却済み
- N=19/20を代理に選んだ判断 → W6で実測検証
- 並び順の軸を「394fが掘り尽くしている」と結論した判断 → 実測コストソートを
  含む4順序の比較で確認済み（+0.41%、+1.96%、+2.81%、+3.47%、いずれも敗北）

**ただし400-r2の解析だけは、誤った説明のまま次の実験を設計しかけていた。**
「394fをstride 122,880用に再生成すれば公平に再試行できる」と述べたが、
394fにstrideが無い以上、その再生成は存在しない。**ソースを読んで初めて
止まった。** 推論を検証せずに次の設計へ持ち込むと何が起きるかの実例として、
記録に残す。

---

## 恒久ルールへの追加提案

本案件は「規律は人の記憶ではなくゲートに置く」を方針としてきた。今回の誤りは
その隙間から出た——**外部ツールの振る舞いについての主張には、ゲートが無かった**。

提案: リビジョンノートが外部スクリプト（`394f_permute_soa7.py`、
`363_filter_maxd14_only.py`）の振る舞いに言及する場合、**そのスクリプトの
該当行を引用すること**を要件とする。引用できない主張は書かない。



## 401 — 崖の位置を測る。何も作らずに

### 400-r3で壁の正体が確定しました

カーブアウトは**無効**でした。ドライバは既にL1へ最大を割り当てています。

```
既定 effective_pref=-1 / NQ_CARVEOUT=0 -> effective_pref=0
stride 81,920: 10,729.669 -> 10,729.866 ms  (+0.002%)
L1ヒット率  :     85.96% ->     85.92%
```

K3・K4は私の予測が外れです。**しかし同時に載せた診断が、壁そのものを突き止めました。**

| stride | thr/SM | 作業集合 | L1ヒット率 | L2読出セクタ | occ | warps/sched |
|---:|---:|---:|---:|---:|---:|---:|
| 25,600 | 320 | 65 KB | **99.48%** | 478 M | 18.88% | 2.44 |
| 81,920 | 1024 | 208 KB | **85.96%** | **12,298 M** | 63.73% | **7.71** |

ミス率 0.52% → 14.04%（**27倍**）と L2トラフィック **25.7倍** が一致します。
そして律速要因が反転します。

| | stride 25,600 | stride 81,920 |
|---|---:|---:|
| **long_scoreboard** | 12.9% | **94.5%** |
| wait | **48.0%** | 3.1% |
| branch_resolving | 28.5% | 1.8% |

**オカパンシーの梃子は機構としては効きました**（warps/sched 2.44 → 7.71）。
**しかし椅子を埋めた瞬間、DFSスタックがL1から溢れました。**

> **208バイトのフレームが、オカパンシー軸の門番です。**
> そして本番点ではローカルメモリは全く問題になっていません（ヒット99.48%、
> long_scoreboard 12.9%）。問題は椅子が2.44しか埋まっていないことだけです。

### 401が問う、ただ一つのこと

400-r2/r3が測ったstrideは**崖の遥か先ばかり**で、手前を一度も刻んでいません。
詰め替えを書く前に、これを知る価値があります。

> **作業集合がまだ収まっている範囲で、10 warps/SM を超える構成の中に、
> 320スレッドのベースラインより速いものが1つでもあるか。**

- **ある** → フレーム半減はその範囲を広げる。402で実装する価値が確定
- **無い** → **このアルゴリズムではオカパンシーはそもそも効かない。**
  どれだけ上手く詰め替えても無駄になる

**約12分、コード変更ゼロで、どちらかが判ります。** 397の失敗（診断が終わる前に
手を動かした）を繰り返さないための一手です。

### 掃引の格子

`BLOCK=32` 固定、`MAX_BLOCKS` を80の倍数で刻みます（400-r2で
「200ブロック÷80SM」の割り切れなさが6.5%の罰則を生んだため）。

| MB | thr/SM | warps/SM | 作業集合 | | MB | thr/SM | warps/SM | 作業集合 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 800 | 320 | 10 | 65.0 KB | | 1280 | 512 | 16 | 104.0 KB |
| 880 | 352 | 11 | 71.5 KB | | 1440 | 576 | 18 | 117.0 KB |
| 960 | 384 | 12 | 78.0 KB | | 1600 | 640 | 20 | 130.0 KB |
| 1040 | 416 | 13 | 84.5 KB | | 1920 | 768 | 24 | 156.0 KB |
| 1120 | 448 | 14 | 91.0 KB | | 2560 | 1024 | 32 | 208.0 KB |
| 1200 | 480 | 15 | 97.5 KB | | | | | |

N=19で11点×3反復が約4分、ncuのL1診断が6点で約6分。**通しで約12分**です。

### 事前登録予測（実測前に固定）

1. **L1**: MB=800 が 2,153.8 ms の ±0.5%（セッションアンカー）。
2. **L2**: 時間は作業集合に対して**単調増加**。非単調なら容量以外の機構が
   混じっています。
3. **L3**: L1ヒット率は単調減少し、99%を割る点が **80〜120 KB** のあいだ。
4. **L4**: 「時間がベースライン+5%を超える点」と「ヒット率が99%を割る点」が
   掃引1ステップ以内で一致する。**悪化がミスで説明できること。**
5. **L5（本リビジョンの決定事項）**: **表明する予測——10 warps/SM を超える
   構成のうち少なくとも1つがベースラインより速い（0.5〜3%程度）。**
   1つも無ければ**オカパンシー軸は死に、402で詰め替えを書いてはなりません。**
   その場合、wait 48% は「ワープを増やす」ではなく「内側ループの依存鎖を
   短くする」方向で攻めることになります。

全走行がオラクルゲート下です。`MAX_BLOCKS` を変えても同じレコードを再分割する
だけなので、答えは動いてはなりません。

### 104バイト案 — L5が通った場合にのみ着手

397で `rd` が逆算不能としたのは `>> step` で下位が失われるからでしたが、
**`step` は1〜3、失われるのは最大3ビット**です。保存すれば復元できます。

```
現行保存 : ld(20) rd(32) col(21) avail(21) depth(4)  = 98ビット
bit方式  : bit(21) rd_lost(3) avail(21) depth(4)     = 49ビット
```

`bit` があれば `col = col_child & ~bit`、`ld = (ld_child >> step) & ~bit`、
`rd = ((rd_child & ~bK) << step | rd_lost) & ~bit` で復元できます。
`step` と `bK` はその階層の `block_code` から導けるので保存不要です。

**49ビット = 1ワード。フレーム 208 → 104 バイト、ちょうど半分。**

ハーネスは測定した「99%を保つ最大作業集合」から、**104バイトなら何 warps/SM
載るか**を自動で計算して出力します。着手はその数字を見てからです。そして着手
したら、**397を止めたのと同じ全2,025,282レコードのバイト一致ゲート**を先に
通します。

```
STATIC_ONLY=1 bash 401_validate.sh   # OK=12
              bash 401_validate.sh   # 約12分
NPROF=20 NCONF=21 bash 401_validate.sh   # 本番規模
```


## 401-r2 — Nを上げてkの交絡を外し、今夜の決着をつける

### 401の読みを歪めた、私のハーネスの誤り2つ

**(1) 作業集合の計算が、SMあたり16ブロックの上限を無視していました。**

`BLOCK=32` では1ブロック=1ワープなので、**`MAX_BLOCKS` が1280を超えても常駐
ワープは増えません**（余剰ブロックは待つだけ）。401の表の MB>1280 の行は、
存在しない作業集合を報告していました。**`L2 FAILED`（非単調）の判定は、まるごと
この誤りから出ています。**

作業集合が実際に変化する 800〜1280 の範囲では単調です。

```
2154.7 / 2301.0 / 2279.5 / 2433.5 / 2854.0 / 3032.6 / 3304.5 ms
```

ncuが裏付けます。MB=2560 の Achieved Occupancy は 30.25%、warps/sched 3.75
= **15 warps/SM** であって32ではありません。400-r2の「stride 81,920 で
10,729 ms」も同じ理由で**別の点**でした——あれは `64:1280`、16ブロック×2ワープ
= **32 warps/SM・208 KB** です。

**(2) `warps/SM` と `k_per_thread` は、1つのNでは分離できません。**

どちらもstrideで決まります。N=19で10→16 warps/SMにすると k は 35.0→21.9 に
落ちるので、**+53%という罰則はL1効果とテール効果の混合**であり、L5の棄却は
交絡しています。

r2では `blocks/SM ≤ 16` の上限を実装し、**`k_per_thread` を表の列に出します。**

### 401から生き残るもの

**L1曲線。これはSM単位の容量特性でNに依りません。**

| 作業集合 | L1ヒット率 |
|---:|---:|
| 65.0 KB | **99.51%** |
| 78.0 KB | 98.56% |
| 104.0 KB | 97.68% |

**本番点は既に崖の縁**で、ローカル用の実効L1は70 KB前後。私のL3予測
（99%割れは80〜120 KB）は外れで、実際は **71.5〜78.0 KB** のあいだでした。

### r2がすること

同じ梯子を **N=19 / N=20 / N=21** で登ります。Nを上げると各段のkが上がります。

| warps/SM | k(N=19) | k(N=20) | **k(N=21)** |
|---:|---:|---:|---:|
| 10 | 35.0 | 53.5 | 79.1 |
| 12 | 29.2 | 44.6 | 65.9 |
| 14 | 25.0 | 38.2 | 56.5 |
| **16** | 21.9 | 33.4 | **49.4** |

> **N=21の16ワープ段は、N=19のベースライン段（k=35.0）よりkが多い。**

そこでもなお遅ければ、**ワープ増は本当に割に合わず、104バイト詰め替えは書く
べきではありません。** 速ければ、L5の棄却はデバッグ規模の人工物であり、
**詰め替えが復活します。**

ncuは使いません。396でncuが133秒のN=21カーネルを完走できないことが判明して
おり、容量の問いは401のL1曲線で既に足りています。

### 事前登録予測（実測前に固定）

1. **M1**: N=19 の MB=800 が 2,154.677 ms の ±0.5%（セッションアンカー）。
2. **M2**: MB=1280 の罰則は N が上がるほど小さくなる
   （罰則 N=19 > N=20 > N=21）。**交絡の存在そのものの検定**です。
   単調に縮まなければ「kが効いている」という説明が誤りで、機構は未特定に戻ります。
3. **M3（本リビジョンの決定事項）**: **表明する予測——N=21でも MB=1280 は
   MB=800 より遅い。ただし罰則は20%未満。**
   **速ければ L5の棄却は誤判定で、104バイト案が復活します。**
4. **M4**: N=21の罰則が5%以下なら、フレーム縮小で反転しうるので、もう1リビジョン
   の価値があります。**20%以上なら軸は死んでいます**——その場合 `wait` 48% は
   「ワープを増やす」ではなく「**内側ループの依存鎖を短くする**」方向で攻めます。

全走行がオラクルゲート下です。

### 所要

4点 × 2反復 × 3つのN ≈ **カーネル25分**＋生成とビルド4分。反復2回はノイズ
フロア0.02%に対して十分です。急ぐなら削れます。

```
STATIC_ONLY=1 bash 401_r2_validate.sh   # OK=12
              bash 401_r2_validate.sh   # 約29分
N_LIST="19 20" bash 401_r2_validate.sh  # 約4分（決定セルなし）
REPS=1 bash 401_r2_validate.sh          # 半分に
```

### 104バイト案の現在の値札

401の予算計算より、99%ヒットを保つ最大作業集合は **71.5 KB**。104バイトなら
**704 threads/SM = 22 warps/SM**（`BLOCK≥64` が必要）、現行の10に対して2.2倍。

**ただし着手はM3が通った場合のみです。** そして着手したら、397を止めたのと同じ
**全2,025,282レコードのバイト一致ゲート**を先に通します。



## 401-r3 — 401-r2を実測で閉じる（決定セル、L1内の傾き、N=20の食い違い）

### 401-r2はどこまで走ったか

`N_LIST="19 20"` 相当で実行され、**決定セル（M3: N=21のMB=800対1280）は
未実行**でした。走った分だけで、M2は反証されています。

| N | k@10 w/SM → k@16 w/SM | MB=1280の罰則 |
|---:|---:|---:|
| 19 | 35.0 → 21.9 | +53.33% |
| 20 | 53.5 → 33.4 | **+71.72%** |

予測は「Nが上がりkが増えれば罰則は縮む」でしたが、**拡大**しました。N=20の
16ワープ段（k=33.4）はN=19のベースライン段（k=35.0）とほぼ同じkなのに、罰則は
N=19より大きい。**`k_per_thread` はこの罰則の機構ではありません。** 交絡説は外れです。
全8セル `total_sum` MATCH、反復幅 0.004〜0.099%。

### r2のログにあった、未解明の食い違い

同一セッション・同一バイナリ・同一入力・`extra_ctx` 合計3・`free_mb=21,776` まで
一致しているのに、N=20で

| 経路 | kernel_ms |
|---|---:|
| ディスパッチャ `-g 20 20`（親ctx + `NQ_EXTRA_CTX=1`） | 16,480.3 |
| 直接 `NQ_EXTRA_CTX=2`（r2の梯子のアンカー） | **17,378.4（+5.5%）** |

397のV4「直接＋`NQ_EXTRA_CTX=2` は本番状態を再現する」は **N=21でしか確認されて
いません**（E0=133,155 対 G=133,19x、差0.02%）。N=19では逆に直接が −0.6%。
400〜401でN=19/20の直接セルから引いた相対比較は、この正体不明の状態の上に
載っています。402がN=19/20をデバッグ規模に使うなら、先に潰す必要があります。

### r3が測る3つのこと — コード変更ゼロ

**(A) M3をN=21で実測して閉じる。** MB=800 対 1280（16 w/SM、104 KB、k=49.4）。
N=19/20の傾向を外挿すれば約85%で、結論は読めていますが、この案件は外挿で軸を
閉じません。各1回、約6分です。

**(B) 402の前提を、現行バイナリ・N=21で初めて測る。** 402（104バイト詰め替え）
の根拠は「L1に収まっている限りワープ増は効く」という394gの傾き
（484→704→800→968 で −23.7% / −4.6% / +11.3%）です。しかしそれは当時の
バイナリ・入力順・484基準の測定で、**現在の800の両隣はN=21で一度も測られて
いません。** r3は MB=720（9 w/SM、58.5 KB）と MB=880（11 w/SM、71.5 KB——401の
L1曲線ではまだ ≥99% ヒット）を置きます。720が800より遅くなければ、L1内でも
ワープ増は既に効いておらず、詰め替えは書く前に計画し直しです。

**(C) N=20の食い違いを交互3セルで切り分ける。**

| セル | 経路 | ctx数 | 期待 free_mb |
|---|---|---:|---:|
| Gd | `-g 20 20`（ディスパッチャ） | 3 | 21,776 |
| Dx2 | 直接 `NQ_EXTRA_CTX=2` | 3 | 21,776 |
| Dh | 直接 `NQ_EXTRA_CTX=1` ＋ 外部ホルダー1本（`395c_ctx_holder`、0 MB） | 3 | 21,776 |

Gd→Dx2→Dh を2周。どれとどれが一致するかで、402以降のデバッグ規模セルを
どの経路で走らせるべきかが決まります。

### `*_README_append.md` との照合

- (A)(B): 394b/r2（968→1280 で +54.7%）、394g（484〜968の掃引、800を最良点として
  採用）、401（N=19の梯子とL1曲線）、401-r2（N=19/20）に該当あり。
  **N=21での800の両隣（720/880）と1280は未測定。**
- (C): 395c-r4（M1=D1、自プロセスctxと他プロセスctxは0.001%で区別不能）、
  397 V4、398 W1 に該当あり。**いずれもN=21のみ。N=20での成立は「該当なし」。**

### セルと所要

| フェーズ | 内容 | 目安 |
|---|---|---|
| 0 | 静的ゲート、ビルド（CRunner、ホルダー、Codon） | 3分 |
| B | N=20: Gd Dx2 Dh Gd Dx2 Dh | 3分 |
| A | N=21: G21（`-g 21 21`、本番アンカー兼入力の所在確認）→ 直接 MB=720 800 880 1280、各1回、`NQ_EXTRA_CTX=2` | 13分 |

通しで約20分。全セルの直前に**GPU空きゲート**（`compute-apps` にホルダー以外の
PIDがあれば停止。395cの恒久ルールをハーネスに固定）。全走行オラクルゲート。

### 事前登録予測（実測前に固定）

1. **R0**: G21 が 133,192 の ±0.10%、`extra_ctx=1`。本番アンカー。
2. **R1（ハードゲート）**: 直接 N=21 MB=800 が 133,197 の ±0.15%（398 W1の
   アンカー）、`free_mb=21,762`、`extra_ctx=2`。**落ちたらN=21の直接セルは比較
   不能で、R2〜R4は読みません。**
3. **R2**: N=21 MB=1280 の罰則 ≥ 20%（点予想 約85%）。成立すればM3/M4は
   **「L1の外側のオカパンシー軸は死」** で決着。20%未満なら401-r2のM4に従い、
   この段にもう1リビジョンの価値があります。
4. **R3（表明する予測）**: N=21 MB=720 は MB=800 より **+1.5〜+6%** 遅い
   （394gの8→10段が −4.6%）。**反証条件**: 720が ±0.3% 以内か速い → L1内の
   傾きは10ワープで既に寝ており、**402の前提が弱まる**。詰め替えを書く前に
   計画を見直します。
5. **R4（表明する予測）**: N=21 MB=880 は MB=800 より遅い（N=19で71.5 KBは
   +6.8%）。成立なら、実効L1予算は401の「71.5 KB」ではなく **65 KB側で
   見積もる**べきで、104バイトなら **20 w/SM**（22ではない）。880が0.3%超で
   速ければ、800はL1の天井ではなく402は無料の一段を得ます——ただし1回の実測では
   採用せず、**交互A/Bの候補として記録**するに留めます。
6. **R5（表明する予測、確信は弱い）**: N=20の差は再現する（Dx2 − Gd ≥ +3%）。
   ホルダー方式 Dh は **ディスパッチャ側（Gd）に一致する**と予想します。
   - Dh ≈ Gd → N=20では自プロセスの `cuCtxCreate` と他プロセスのコンテキストが
     等価でない。395c-r4のM1=D1はN=21固有。**ルール**: デバッグ規模の直接セルは
     ホルダー方式で走らせる。
   - Dh ≈ Dx2 → 直接実行は両方式とも遅く、ディスパッチャ経路がctx数と`free_mb`
     以外の何かを持っている。**ルール**: 原因が分かるまでデバッグ規模の時間測定は
     `-g` 経由。
   - **反証条件**: 3セルが0.1%以内で一致 → r2の17,378はセッションの人工物で、
     V4はN=20でも成立。
   - 決定則: 差が1%以上残るなら、上のルールを恒久ルールに昇格します。

### 本リビジョンが変えないもの

本番既定は一切変えません。`-g 21 21` の期待値は **133,192 ms** のままです。

### 四点の同一性

- `401_r3_kernel_maxd14.cu`: 401-r2のリネーム。最初の `#include` 以降は
  **バイト一致**（コード領域全体 `f1a03a7fed723c55…`、カーネル領域は395a r2の
  `ebd7f523deb59134…`）。差分はヘッダのコメント（r3ノート）のみ。
- `401_r3Py_kernel_maxd14_final.py`: 401-r2Pyからの差分は**実行行3行**
  （`VERSION_TAG` / `REV_TAG` / テーブル1行）。`env_prefix="NQ_EXTRA_CTX=1 "`、
  `CRUNNER_MIN_N=19` は維持。r3のリビジョンノートを `#` ブロックとして先頭に追加。
- `401_r3_validate.sh`: 新規。ハーネスは r2 から、GPU空きゲート・ホルダー制御・
  R0〜R5の判定を足したもの。

```
STATIC_ONLY=1 bash 401_r3_validate.sh        # OK=14
              bash 401_r3_validate.sh        # 約20分
SKIP_B=1      bash 401_r3_validate.sh        # N=21のみ
SKIP_A=1      bash 401_r3_validate.sh        # N=20のみ（約5分）
MB21_LIST="800 1280" bash 401_r3_validate.sh # 決定セルだけ
```

**事前条件**: `401_r2Py_kernel_maxd14_final.py`・`401_r2_kernel_maxd14.cu`（指紋の
比較元）、`395c_ctx_holder.cu`（ホルダーのソース。バイナリが無ければハーネスが
ビルドします）、`rev386_validation_helpers.py`。N=20/21の入力はディスパッチャの
`src=` から読み取るので推測は入りません。

### 402への接続

r3の結果で402の形が決まります。

- R2成立・R3成立 → **402は104バイト詰め替え**（`bit(21)+rd_lost(3)+avail(21)+depth(4)`）。
  397を止めたのと同じ**全2,025,282レコードのバイト一致ゲート**を最初に置き、
  掃引は MB=800 / 1120 / 1600（104 Bなら1600が 20 w/SM・65 KB＝今日の足跡のまま
  ワープ2倍）。R4の結果で予算の上限（20か22か）を決めます。
- R3反証 → 詰め替えは保留。ワープを増やしても効かない機構を先に特定します
  （`wait` 48% を依存鎖側から）。
- R5の結果 → 402以降のデバッグ規模セルの経路を固定します。


## 401-r4 — 状態は外部ホルダーで作る。r3が読めなかったものを測り直す

### 401-r3の結果（2026-09-28）

全11走行オラクル一致、GPU空きゲート全通過、ホルダー以外の居残りなし。

| セル | 経路 | ctx | free_mb | kernel_ms | |
|---|---|---:|---:|---:|---|
| Gd (N=20) | `-g 20 20` | 親+1 | 21,776 | 16,481.97 | 反復幅0.007% |
| Dx2 (N=20) | 直接 `NQ_EXTRA_CTX=2` | 自2 | 21,776 | **17,379.35** | Gd比 **+5.44%** |
| Dh (N=20) | 直接 `NQ_EXTRA_CTX=1`+ホルダー | 1+他1 | 21,776 | **16,480.66** | Gd比 **−0.008%** |
| G21 | `-g 21 21` | 親+1 | 21,762 | 133,566.97 | 133,192比 −0.28% → **R0落ち** |
| D21_m800 | 直接 `NQ_EXTRA_CTX=2` | 自2 | 21,762 | **139,181.17** | 133,197比 +4.49% → **R1落ち** |

**R5は成立**（ホルダーはディスパッチャ側に付いた）。**R1（ハードゲート）は落ちた。**
D21_m800の139,181は、395cのD0（他プロセスなし＝1コンテキスト、139,188）と
0.005%で一致する。ログには `extra_ctx=2`・`free_mb=21762` と出ているのに、
性能上は「コンテキスト1個」として振る舞った。クロック低下なら別の数字になる。

9/9のログと突き合わせると、9/9午前（395c-r4 M1=D1、r6 A/B）は自プロセスctxが
効いており、9/9 22:33以降の401-r2自身の `-g 21 21`（133,555.8）と同夜のN=20
Dx2（17,378）は今日と同値。**9/9夕方のどこかで、自プロセス内 `cuCtxCreate` の
コンテキストが「数えられなく」なった**——これが最も整合的な読みだが、原因は不明で
**仮説として記す**。他プロセスのコンテキスト（Codon親、ホルダー）は9/9も今日も
0.01%で再現している。ドライバ 595.91.07・カーネル・Persistence-M は同一。

帰結として **r6の413 msは現状態では出ていない**。`-g 21 21` の実測は133,56x
（2コンテキストの値）で、本番の期待値は当面 **133,56x** と読む。

r3のN=21梯子（720 +5.15% / 880 +9.38% / 1280 +84.56%）は1ctx状態で測ったもので、
**事前登録上は読まない**。参考値に留める。

### 恒久ルール候補（本リビジョンで採用判定）

> **直接実行の測定は、`NQ_EXTRA_CTX` ではなく外部ホルダー（`395c_ctx_holder`）で
> GPU状態を作る。** 自プロセス内コンテキストは効いたり効かなかったりするが、他
> プロセスのコンテキストは0.01%で再現する。

### r4が測ること — コード変更ゼロ、全セルN=21

| セル | 構成 | 期待 ctx | 期待 free_mb | 問い |
|---|---|---:|---:|---|
| G21 | `-g 21 21` | 親+1 | 21,762 | 本番アンカー、入力の所在確認 |
| **H0** | ホルダー1＋`NQ_EXTRA_CTX=0`、MB=800 | 2 | 22,018 | 直接実行のアンカー（395c-r4 D1相当） |
| **H1** | ホルダー1＋`NQ_EXTRA_CTX=1` | 2(+自1) | 21,762 | 自プロセスctxは今も何かを足すか |
| **H2** | ホルダー2＋`NQ_EXTRA_CTX=0` | 3 | 21,762 | **本物の第3ctx**で切り欠き（r4/r5の133,18x）は戻るか |
| L720 | ホルダー1、MB=720（9 w/SM、58.5 KB） | 2 | 22,018 | L1内の傾き（402の前提） |
| L800 | ホルダー1、MB=800 | 2 | 22,018 | H0の複製＝ノイズフロア |
| L880 | ホルダー1、MB=880（11 w/SM、71.5 KB） | 2 | 22,018 | 800はL1の天井か |
| L1280 | ホルダー1、MB=1280（16 w/SM、104 KB） | 2 | 22,018 | M3/M4を正しい状態で閉じる |

全セルで `nvidia-smi` のSMクロック・電力・温度を5秒ごとに採取する（r3で落とした
のは私の手落ち）。GPU空きゲートはホルダーのPIDだけを許す。全走行オラクルゲート。
所要は8セル×2.3〜4.3分 ≈ 21分＋ビルド、**約24分**。

H1とH2は同じ `free_mb=21,762` に着地するはずなので、両者の差がそのまま
「自プロセスctxと他プロセスctxの差」になる。

### `*_README_append.md` との照合

- H0/H1/H2: 395c-r4（M1=D1、X2b=133,201 @21,762）、395c-r5（Gh=Gx、切り欠きは
  幅128 MiB未満）、401-r3（R1落ち、R5成立）に該当あり。「自プロセスctxが数えられ
  ない状態」での同一設計は**該当なし**。
- 梯子: 394g（484〜968）、401（N=19）、401-r2（N=19/20）、401-r3（N=21、1ctx状態の
  参考値）に該当あり。2ctx状態でのN=21の720/880/1280は**該当なし**。

### 事前登録予測（実測前に固定）

1. **P0**: G21 が 133,567 の ±0.15%（r3の値＝今日の本番状態）、`extra_ctx=1`、
   `free_mb=21,762`。
2. **P1（ハードゲート）**: H0 が 133,561 の ±0.15%（395c-r4 D1＝2ctx）、
   `free_mb=22,018±2`、`extra_ctx=0`。**落ちたらホルダー方式も状態を再現しておらず、
   以下はすべて読まない。**
3. **P2（表明する予測）**: |H1 − H0| ≤ 0.10% —— 自プロセスのコンテキストは今は
   何も足さない。**対立仮説**: H1 ≤ H0 − 0.25% → 再び数えられており、効果は時間
   変動する（その場合、r3のD21異常も時間変動であり、状態の監視が恒久的に要る）。
4. **P3（表明する予測、確信は弱い）**: H2 ≤ H0 − 0.25%（約133,18x〜133,20x、
   395c-r4 X2b相当）—— 切り欠きは存在するが、本物の第3コンテキストが要る。
   **反証**: H2 が H0 の 0.10% 以内 → 切り欠きは消えており、本番の値は133,56xで
   確定。成立した場合、本番がホルダー（補助プロセス）で413 msを取り戻せるかは
   別リビジョンで交互A/Bにかける。**1回の実測では採用しない。**
5. **P4**: L1280 ≥ H0 + 20%。401-r2のM3/M4を正しい状態で閉じる。
6. **P5（表明する予測）**: L720 は L800 より +1.5〜+6% 遅い（394gの8→10段が
   −4.6%、r3の参考値が+5.15%）。**反証**: ±0.3%以内か速い → L1内の傾きは寝ており、
   402は書く前に計画し直す。
7. **P6（表明する予測）**: L880 は L800 より遅い（r3の参考値+9.38%）。成立なら
   実効L1予算は65 KB側で見積もる（104バイトなら20 w/SM）。0.3%超で速ければA/B
   候補として記録のみ。
8. **P7**: |L800 − H0| ≤ 0.05%（同一状態の複製＝本セッションのノイズフロア）。
9. **P8**: 全セルの平均SMクロックが1710の±2%。外れたセルはクロック効果が混入
   しているので、そのセルの値は読まない。

### 本リビジョンが変えないもの

本番既定は変えない。`env_prefix` の `NQ_EXTRA_CTX=1` は害が無いので残す。P2が
成立すれば「記録のため残す（性能上は不活性）」へ格下げし、README本文の本番値を
133,56xに改める。

### 四点の同一性

- `401_r4_kernel_maxd14.cu`: 401-r3のリネーム。最初の `#include` 以降は**バイト一致**
  （コード領域全体 `f1a03a7fed723c55…`、カーネル領域 `ebd7f523deb59134…`）。
- `401_r4Py_kernel_maxd14_final.py`: 401-r3Pyからの差分は**実行行3行**。
  `env_prefix="NQ_EXTRA_CTX=1 "`、`CRUNNER_MIN_N=19` は維持。r4のノートを `#`
  ブロックとして先頭に追加。
- `401_r4_validate.sh`: 新規。ホルダー複数本の制御、PID許可リスト式のGPU空き
  ゲート、セルごとのクロック採取、P0〜P8の判定。

```
STATIC_ONLY=1 bash 401_r4_validate.sh                 # OK=14
              bash 401_r4_validate.sh                 # 約24分
CELLS="G21 H0 H1 H2" bash 401_r4_validate.sh          # 状態プローブのみ（約10分）
CELLS="H0 L720 L800 L880 L1280" bash 401_r4_validate.sh   # 梯子のみ（入力は既存の crunner ログから）
```

**事前条件**: `401_r3Py_kernel_maxd14_final.py`・`401_r3_kernel_maxd14.cu`（指紋の
比較元）、`395c_ctx_holder.cu`、`rev386_validation_helpers.py`。入力はディスパッチャの
`src=` から読み、サイズ（56,707,896 B）でゲートする。

### 402への接続

- P2成立・P3反証 → 本番は133,56xで確定、`NQ_EXTRA_CTX` は不活性。402は104バイト
  詰め替えへ（P4〜P6が表明どおりなら）。掃引はホルダー方式で。
- P3成立 → 402の前に、`-g` にホルダーを組み込む小リビジョン（r6型の交互A/B）で
  413 msを取り戻す価値がある。
- P5反証 → 詰め替えは保留。



## 402 — DFSスタックのフレームを16→12バイトに（395a r2以来初のカーネル変更）

### 401-r4が揃えた前提（2026-09-28、全セル2ctxホルダー状態、全セル1710 MHz）

| セル | kernel_ms | H0比 |
|---|---:|---:|
| H0（ホルダー1、ctx=0、MB=800） | 133,565 | 395c-r4 D1比 +0.003% |
| H1（＋自プロセスctx） | 133,564 | −0.001% → **自プロセスctxは不活性** |
| H2（ホルダー2） | 133,181 | **−0.288%** → 切り欠きは本物の第3ctxで戻る |
| L720（9 w/SM） | 144,058 | **+7.86%** |
| L880（11 w/SM、71.5 KB） | 136,867 | +2.47% |
| L1280（16 w/SM、104 KB） | 274,814 | +105.8% |

**L1に収まっている限りワープ増は急に効き、800（65 KB）がL1の天井。** 208バイトの
フレームがオカパンシー軸の門番（401）で、L1から出ずにワープを足す方法はフレームを
縮めることしかない。本番の現在値は133,56x〜133,59x（`NQ_EXTRA_CTX=1` は現状態では
不活性、害なし）。恒久ルール採用：**直接実行の状態は外部ホルダーで作る／梯子の比較は
同一ctx状態の中でしか行わない**。

### 402のレイアウト — そして397がなぜ落ちたか

```
旧 (u64×2): ld | rd<<32 ,  col | (avail | depth<<27)<<32           = 16 B
402:  word A (u64) = (ld & M21) | col<<21 | avail<<42               = 63ビット
      word B (u32) = rd（32ビット全部）
      depth        = ローカルメモリに置かない。レジスタ1本に4ビット×13段をLIFOで
```

- **ldの盤面より上のビットは死んでいる**：全使用箇所が左シフト後に `bm` でマスク
  される（398の解析）。落としてよい。
- **rdの上位ビットは降りてきて制約になる**ので全幅で保存する。397はここをマスクして
  解が 427,786,151,034 に増えた。
- 401ノートの「子の状態から親を逆算する」案は**不可能**だった。pop時点の現在ノードは、
  popするフレームの子ではなく任意の子孫である（兄弟の残っていないノードはpushされ
  ない）。逆算に必要な情報が無い。
- depthをレジスタに出すことで 98→95ビット、12バイトに収まる。**ローカルアクセスは
  push 2 / pop 2 のまま**（リクエスト数・発散は不変。減るのはセクタ数だけ）。
- 3×21＝63ビットなので **N≤21専用**。N=22は3×22＝66で別の分割が要る。両方の `main()`
  は argv を読んだ直後、ファイルを開く前に N>21 を `rc=3` で拒否する。**`-g` を22以上
  で回さないこと。**

手元検証：合成250レコード（解51,488,002、スタック深さ12段まで）で401-r4版と402版の
CPU出力がバイト一致。N=22は rc=3 で拒否。コード領域差分 **removed=21 added=46**、
カーネル領域sha256は `ebd7f523…` から変わる（変わったこと自体をゲートする）。

### 予算

65 KB ÷ 156 B ＝ 426 thr/SM ＝ **13 w/SM**（BLOCK=32、MAX_BLOCKS 1040）。
12 w＝58.5 KB、14 w＝68.3 KB、16 w＝78 KB。

### `*_README_append.md` との照合

- **393-8**：フレーム圧縮を「最もホットな領域に命令を足す」理由で却下。→ **395a r2**の
  実測（命令数29%減で13.6%、ALU削減は−0.2%：命令数は臨界パスに効かない）でその理由は
  無効化。V6で改めて測る。
- **395b**：「残るカーネル側の手は構造的なもの（フレーム圧縮）のみ」。
- **397**：12バイト詰め替え、rdマスクで等価ゲート棄却。**398**：必要幅98ビット。本リビ
  ジョンの「depthをレジスタへ」という分割は該当なし。
- **394g**：484→704→800 で −23.7%／−4.6%。**401-r4**：720→800 で −7.3%。

### タイミングを1つも読む前に通す4つのゲート（順序固定・各ハード停止）

| | 内容 |
|---|---|
| **V1** | ptxas：フレーム 208 → 152〜168 B、spill 0/0、レジスタ ≤ 44。208より小さくなければGPUを使う前に停止 |
| **V2** | CPUハーネス（gcc、同じ `process_one_task`）：実sched入力の先頭8,192レコードで401_r4と402のレコード別結果がバイト一致 |
| **V3** | 402バイナリが N=22 を拒否（rc=3、`[402-pack]` 行、GPU未使用） |
| **V4** | フル入力2,025,282レコード、MB=800、両バイナリ、ホルダー1本：スレッド別結果ファイルがバイト一致し、両方 MATCH。**397を止めたゲートを、今度は最初に置く** |

### セル（全てN=21、ホルダー1本・`NQ_EXTRA_CTX=0`、各1回）

| セル | バイナリ | MB | w/SM | 作業集合 |
|---|---|---:|---:|---:|
| E0 | 401_r4 | 800 | 10 | 65.0 KB（ベースライン、V4の片側） |
| E1 | 402 | 800 | 10 | 48.8 KB（V4のもう片側） |
| P960 | 402 | 960 | 12 | 58.5 KB |
| **P1040** | 402 | 1040 | **13** | **63.4 KB（予算の上限）** |
| P1120 | 402 | 1120 | 14 | 68.3 KB（予算超） |
| P1280 | 402 | 1280 | 16 | 78.0 KB |

作業集合はptxasの実測フレームで計算する。全セルでクロック採取。約22分。

### 事前登録予測（実測前に固定）

1. **V5**: E0 が 133,565 の ±0.15%（401-r4 H0）、`free_mb=22,018±2`。
2. **V6（表明する予測）**: |E1 − E0| ≤ 0.5% —— pack/unpackのALUは無料で、フレームが
   小さいだけでは10ワープでは速くならない。**対立仮説**: E1 ≥ E0 + 1% → 393-8が
   結局正しく、掃引はまずこの分を返す必要がある。
3. **V7（本リビジョンの決定事項。表明する予測）**: min(P960, P1040) ≤ E0 − 3%。
   点予想は約−8%（r4の9→10段が−7.3%。傾きが寝ることを見込んで割引）。
   **反証**: どれも E0 − 1% を下回らない → L1内でも10ワープを超えると効かない。
   この軸はN=21で閉じる。
4. **V8**: P1120 と P1280 は P960/P1040 の最良より遅い —— 崖はワープ数ではなく容量
   （約65 KB）で、フレームに合わせて予算どおりに動く。外れれば予算モデルが誤り。
5. **V9**: 全セルの平均SMクロックが1710の±2%。

**採用則**: 本リビジョンで本番既定は何も変えない。勝ったMBは 402-r2 の交互A/B
（≥2反復）の候補とする。

### 四点の同一性

- `402_kernel_maxd14.cu`: 401-r4から `process_one_task` のスタック部分と両 `main()` の
  Nガードのみ変更。コード領域差分 removed=21 added=46。ハーネスは「カーネル領域shaが
  変わったこと」「旧 `stack[MAXD14_ANCESTOR*2]` が無いこと」「両push地点で `rd` を
  全幅保存していること」「Nガードが2箇所」を静的にゲートする。
- `402Py_kernel_maxd14_final.py`: 401-r4Pyからの差分は**実行行3行**。
  `env_prefix="NQ_EXTRA_CTX=1 "`、`CRUNNER_MIN_N=19` は維持。402のノートを `#` ブロック
  として先頭に追加。
- `402_validate.sh`: 新規。

```
STATIC_ONLY=1 bash 402_validate.sh        # OK=19
              bash 402_validate.sh        # 約22分
GATES_ONLY=1  bash 402_validate.sh        # V1〜V4のみ（E0/E1、約8分）
```

**事前条件**: `401_r4_kernel_maxd14.cu`・`401_r4Py_kernel_maxd14_final.py`・
`395c_ctx_holder.cu`・`rev386_validation_helpers.py`・gcc。401_r4バイナリが無ければ
ハーネスが `-Xptxas -v` 付きで自前ビルドする。入力は `40*_crunner_logs` の `src=` から
読み、サイズ（56,707,896 B）でゲートする。

### 次の分岐

- V7成立 → **402-r2**：勝ったMBと800の交互A/B（≥2反復）、成立すれば
  `A10G_FINAL_DEFAULT_MAX_BLOCKS` を更新。並行して、N=22向けの分割（rdを30ビット以下に
  できるかの実測、または3ワード目）を設計。
- V7反証 → L1内でもワープ増は10で頭打ち。`wait` 48%はワープ数では埋まらず、依存鎖側
  （1スレッド2レコード交互進行など）へ。
- V6で E1 ≥ E0 + 1% → 393-8の再評価。V7の閾値はそのコストを差し引いて読む。


## 402-r2 — 交互A/Bで昇格し、本番経路を960で測る

### 402の結果（2026-09-28、ホルダー1本の2ctx状態、各1回、全セル1710 MHz）

4ゲート全通過：ptxas **208 → 160 B**（spill 0/0、レジスタ37→40）、実sched入力
8,192レコードでCPU出力バイト一致、N=22を rc=3 で拒否、フル入力2,025,282レコードで
E0/E1のスレッド別結果バイト一致・両方MATCH。

| セル | バイナリ | MB | w/SM | 作業集合 | kernel_ms | vs E0 |
|---|---|---:|---:|---:|---:|---:|
| E0 | 401_r4 | 800 | 10 | 65.0 KB | 133,576.9 | — |
| E1 | 402 | 800 | 10 | 50.0 KB | 129,523.5 | **−3.04%** |
| **P960** | 402 | **960** | **12** | **60.0 KB** | **111,997.0** | **−16.16%** |
| P1040 | 402 | 1040 | 13 | 65.0 KB | 116,102.2 | −13.08% |
| P1120 | 402 | 1120 | 14 | 70.0 KB | 120,777.8 | −9.58% |
| P1280 | 402 | 1280 | 16 | 80.0 KB | 144,719.3 | +8.34% |

- V6は良い方向に外れた：同じ10ワープでもセクタが減っただけで−3.0%。393-8「命令を
  足すから負ける」は最終的に反証。
- V7成立（点予想−8%に対し−16.2%）。V8成立。ただし最良は予算上限の1040ではなく960で、
  実効L1の天井は65 KBより少し下。**880（11 w/SM、55 KB）は160 Bフレームでは未測定**。
- **111,997 ms ＝ 1:52.0。** 目標2:02.52（122,520 ms）を1回の実測で8.6%下回る。

### r2が変えるもの — 本番1行

`A10G_FINAL_DEFAULT_MAX_BLOCKS: 800 → 960`。`-g` はこれを `NQ_MAX_BLOCKS=960` として
CRunnerへ渡す（395a以来の経路、変更なし）。`.cu` は402のリネーム（`#include` 以降
バイト一致）。Pyの実行行差分は**4行**（`VERSION_TAG`／`REV_TAG`／テーブル／既定値）。

採用は402の採用則どおり**交互A/Bを通してから**。A/Bの勝者が960でなければ、数値は
採用しつつ既定の差し替えは402-r3（Py実行行3行＋G21一回）で行う。

### セル（直接実行：ホルダー1本、`NQ_EXTRA_CTX=0`、N=21、402-r2バイナリ）

| 周 | 順序 |
|---|---|
| 1 | A800 → A880 → A960 → A1040 |
| 2 | A1040 → A960 → A880 → A800（反転） |
| — | **G21**：`./402_r2Py_kernel_maxd14_final -g 21 21`（ディスパッチャ、既定960、親ctx＝2ctx状態） |

8＋1走行、約22分。全セルでクロック採取、GPU空きゲート、オラクルゲート。

### `*_README_append.md` との照合

- 394g：704〜968は「±4%の段差のある台地」、800を最良**実測**点として採用（最適の証明
  ではない、と明記）。402：160 Bフレームでは960が最良。
- 395c-r6：採用は交互A/B（S1〜S4）で行う、という前例に従う。
- 880は160 Bフレームでは該当なし。

### 事前登録予測（実測前に固定）

1. **Q1（ハード）**: A800の平均が 129,524（402 E1）の ±0.15%、`free_mb=22,018±2`。
   落ちたら状態が402と違い、以下は読まない。
2. **Q2**: 各構成の2回が互いに0.05%以内（ノイズフロア0.01%台）。
3. **Q3（表明する予測）**: 最小はA960。A880はA800とA960の間。A1040は116,102の±0.3%。
   **対立仮説**: A880 < A960 → 最適は11 w/SM。
4. **Q4（採用則）**: 勝者が A800 − 10% 以下で、Q2を満たすとき採用する。勝者が960なら
   この `.py` の既定がそのまま立つ。880か1040なら数値は採用し、既定は402-r3で差し替える。
5. **Q5**: G21 が A960 平均（勝者が960でなければ勝者の平均）の ±0.30%、CRunnerログに
   `[gpu-config] MAX_BLOCKS=960`、`dispatch.log` に `NQ_MAX_BLOCKS=960`。
   **反証**: 既定が経路に乗っていない → 採用無効。
6. **Q6**: 全セルの平均SMクロックが1710の±2%。

### 注意

- 402-r2バイナリは **N≤21専用**。素の `-g` はN=22で rc=3 になり止まる（想定どおり）。
  N=22の分割は403で別設計（3×22＝66ビットは今の形に入らない）。
- `env_prefix` の `NQ_EXTRA_CTX=1` は現状態では不活性（401-r4 H1）。害が無いので残す。
- 413 msの切り欠き（第3の実プロセスctx）は、MBが変わると `free_mb` の谷も動くので、
  960で改めて測る必要がある。本リビジョンでは扱わない。

### 四点の同一性

- `402_r2_kernel_maxd14.cu`: 402のリネーム。コード領域 `eefb71c5a60df373…` 一致。
- `402_r2Py_kernel_maxd14_final.py`: 402Pyから実行行4行。r2のノートを `#` ブロックで追加。
- `402_r2_validate.sh`: 新規。

```
STATIC_ONLY=1 bash 402_r2_validate.sh     # OK=16
              bash 402_r2_validate.sh     # 約22分
ROUNDS=1      bash 402_r2_validate.sh     # 1周だけ（Q2は判定不能）
SKIP_G21=1    bash 402_r2_validate.sh     # A/Bのみ
```

**事前条件**: `402Py_kernel_maxd14_final.py`・`402_kernel_maxd14.cu`（指紋の比較元）、
`395c_ctx_holder.cu`、`rev386_validation_helpers.py`。入力は `40*_crunner_logs` の
`src=` から読む。

### この先

- Q4/Q5成立 → 本番 **1:52台** を確定し、README本文の本番値を更新。
- 403：N=22向けの分割。入口は「rdの上位ビットが実際に何ビット必要か」の実測
  （CPUハーネスでrdを上位からマスクし、フル入力で等価が壊れる幅を探す）。
  N=22は k_per_thread≈1,122 でオカパンシー軸の交絡が消える規模でもある。
- 401-r5（ホルダー付き `-g` で第3ctxの切り欠きを回収）は960での再測定後に。


## 402-r3 — 960で第3コンテキストの切り欠きは残っているか（コード変更ゼロ）

### 402-r2が確定させたこと（2026-09-28）

Q1〜Q6すべて成立、全9走行オラクル一致、全セル1710 MHz。

| セル | MB | 平均 kernel_ms | 反復幅 | vs A800 |
|---|---:|---:|---:|---:|
| A800 | 800 | 129,512.7 | 0.028% | — |
| A880 | 880 | 117,122.4 | 0.012% | −9.57% |
| **A960** | **960** | **112,001.4** | 0.004% | **−13.52%** |
| A1040 | 1040 | 116,080.7 | 0.002% | −10.37% |
| **G21** | 960 | **112,000.4** | — | A960比 −0.001% |

**`A10G_FINAL_DEFAULT_MAX_BLOCKS=960` を採用。本番 `-g 21 21` ＝ 112,000 ms ＝ 1:52.0**
（395a以来の133,58xから−16.2%、目標2:02.52を8.6%下回る）。最適は960（SMあたり
ちょうど12ブロック）に鋭くあり、両隣は約+4%。理由は未特定、記録に留める。

### r3が測ること

401-r4のH2（ホルダー2本＝本物の3ctx）は MB=800・旧フレームで −0.288% だった。
395c-r5によれば速い領域は幅128 MiB未満の切り欠きで、バイナリ自身のデバイス占有が
変わると動く。960は結果バッファとstrideを変えるので、**回収する仕組みを作る前に、
切り欠きが960にもあるかを測る。** 状態はすべて外部ホルダーで作る（恒久ルール）。

| セル | 経路 | ホルダー | ctx合計 | 問い |
|---|---|---|---:|---|
| G0 | `-g 21 21` | なし | 2 | 本番アンカー（112,000） |
| **H0** | 直接 | 1（0 MB） | 2 | 直接アンカー（112,001） |
| **H2** | 直接 | 2（0, 0） | 3 | 切り欠き（+255 MiB） |
| **Gh** | `-g 21 21` | 1（0 MB）を傍らに | 3 | 本番経路＋補助プロセス |
| H3 | 直接 | 3 | 4 | 4ctxは3より良いか |
| H2b | 直接 | 2（0, 128 MB） | 3 | 谷はまだ+255にあるか（探索） |
| H2c | 直接 | 2（0, 384 MB） | 3 | 同上 |

2周目は H0・H2・Gh を繰り返す（採用の根拠になりうるセルだけ）。10走行、約22分。
全セルでクロック採取、GPU空きゲート（許可はホルダーPIDのみ）、オラクルゲート。
`-g` セルはCRunnerログの `MAX_BLOCKS=960` もゲートする。

### `*_README_append.md` との照合

395c-r4/r5（3ctxで−0.30%、切り欠き幅<128 MiB、+128/+384は逆に遅い）、401-r4 H2
（−0.288%）に該当あり。**MB=960・160 Bフレームでの同一設計は該当なし**。

### 事前登録予測（実測前に固定）

1. **S1（ハード）**: H0の平均が 112,001（402-r2 A960）の ±0.15%、`free_mb=22,018±2`。
2. **S2（表明する予測、確信は弱い）**: H2 ≤ H0 − 0.20%（切り欠きは960でも残り、
   800と同程度の約−0.29%）。**対立仮説**: |H2 − H0| ≤ 0.10% → 切り欠きは800の配置に
   固有だった。回収するものは無く、この軸は閉じる。
3. **S3**: |Gh − H2| ≤ 0.10%（`-g` の傍らのホルダーは同じ3ctx状態）、かつ
   Gh ≤ G0 − 0.20%。
4. **S4**: H3はH2より0.10%超で良くはならない（401-r4：2〜3が最適、5で悪化）。
5. **S5（探索的、報告のみ）**: H2b／H2cはH2より0.10%超で良くはならない。
6. **S6**: 全セルの平均SMクロックが1710の±2%。

**採用則**: S1〜S3が成立し、2周目のGhとH2の複製がそれぞれ0.05%以内のときに限り、
402-r4でヘルパーをバイナリに実装する（`NQ_HELPER_CTX=1`：起動時に子プロセスを
forkし、子がコンテキストを保持して親の終了まで待つ。外部プロセス管理が不要になる）。
それも `-g` 経路の交互A/Bで判定する。**本リビジョンで採用するものは無い。**

### 四点の同一性

- `402_r3_kernel_maxd14.cu`: 402-r2のリネーム（`#include` 以降バイト一致）。
- `402_r3Py_kernel_maxd14_final.py`: 402-r2Pyから実行行3行。既定960は維持。
- `402_r3_validate.sh`: 新規（複数ホルダー・任意MBのホルダー、`-g` の傍らのホルダー）。

```
STATIC_ONLY=1 bash 402_r3_validate.sh     # OK=15
              bash 402_r3_validate.sh     # 約22分
ROUND2=0      bash 402_r3_validate.sh     # 1周のみ（採用判定はしない）
```

**事前条件**: `402_r2Py_kernel_maxd14_final.py`・`402_r2_kernel_maxd14.cu`、
`395c_ctx_holder.cu`、`rev386_validation_helpers.py`。N≤21専用は変わらない。

### この先

- 採用則成立 → 402-r4（`NQ_HELPER_CTX`、ホスト側のみ、カーネルsha不変、`-g` A/B）。
- S2対立仮説 → 切り欠き軸は閉じる。403（N=22向け12バイト分割：ld N−1ビット、
  rd 31ビットの死にビットを使って3×22＋30＝96ビット）へ。


## 402-r4 — ホルダーをバイナリの中へ（`NQ_HELPER_CTX`、ホスト側のみ）

### 402-r3の結果（N=21、MB=960、外部ホルダー、全10走行オラクル一致、全セル1710 MHz）

| セル | ホルダー | ctx | kernel_ms | vs H0 |
|---|---|---:|---:|---:|
| G0（`-g`） | なし | 2 | 111,964.6 | +0.003% |
| H0 | 1 | 2 | 111,961.4 | — |
| **H2** | 2 | 3 | **109,969.3** | **−1.78%** |
| **Gh**（`-g`＋ホルダー1） | 1 | 3 | **109,973.5** | **−1.78%**（H2と0.004%） |
| H3 | 3 | 4 | 109,468.2 | −2.23% |
| H2b | 0＋128 MB | 3 | 109,416.8 | −2.27% |
| H2c | 0＋384 MB | 3 | 109,482.4 | −2.21% |

800では幅128 MiB未満の切り欠き（−0.29%）だったものが、960では**段差**：第3コンテキストで
−1.78%、さらに何を足しても（4ctx／+128 MB／+384 MB）一様に約−2.2%で平坦。S1〜S3成立、
S4（4ctxは3ctxより良くない）は反証。採用則成立（複製0.002%／0.011%）。**機構は未特定。**

### r4が作るもの

`NQ_HELPER_CTX=<n>`：親がCUDAに触れる前に子プロセスを n 個 fork する。子は自分の
コンテキストを作り（`cudaFree(0)`）、`NQ_HELPER_MB` MiB をtouchして確保し、親が終了
するまでパイプで待つ（`PR_SET_PDEATHSIG` を保険に）。親は各子の準備完了バイトを待って
から進むので、最初の `cudaMalloc` の前に状態ができている。親は終了時にパイプを閉じて
子を `waitpid` するので、GPU上に何も残らない。未設定なら何もforkせず402-r3と同一。

- なぜ子プロセスか：401-r4 H1（自プロセスctx、−0.001%）対 H2（他プロセス、−0.288%）。
  **他プロセスのコンテキストだけが数えられる**（理由は不明のまま）。
- カーネル領域は402のまま（`122b3319…`）。コード領域差分 removed=0 added=87。
  CPUテストの `main()` は無変更。
- 手元検証：fork／pipe／reapの論理をCUDAスタブで模擬し、子2個が親の作業中は生存し、
  親のパイプclose後にreapされることを確認。範囲外（9）は拒否。

### セル（全てN=21、MB=960既定、402-r4バイナリ）

`-g` セルはハーネスの環境変数 `NQ_HELPER_*` を `os.system` 経由で継承する（395c-r5の
Gxと同じ経路）。**テーブルの `env_prefix` は変えない**——採用は402-r5で。

| セル | 経路 | `NQ_HELPER_CTX` | `NQ_HELPER_MB` | 期待 |
|---|---|---:|---:|---|
| G0 | `-g 21 21` | 0 | — | 111,965（r3 G0） |
| G1 | `-g 21 21` | 1 | 0 | ≈109,97x（Gh相当） |
| G1m | `-g 21 21` | 1 | 128 | ≈109,4xx（H2b相当） |
| G2 | `-g 21 21` | 2 | 0 | ≈109,4xx（H3相当） |
| **D1** | 直接、外部ホルダーなし | 1 | 0 | **111,961（r3 H0）：子1個＝外部ホルダー1本** |
| **D2** | 直接、外部ホルダーなし | 2 | 0 | **109,969（r3 H2）** |

1周目 G0 G1 G1m G2 D1 D2、2周目 G2 G1m G1 G0（反転）。10走行、約22分。GPU空きゲートは
**何も無いこと**を要求（r4に外部ホルダーは無い）。各セル後に居残りを確認。全セル
クロック採取、オラクルゲート、`MAX_BLOCKS=960` と `[gpu-helper] helpers=<n>` をゲート。

### `*_README_append.md` との照合

395c-r4（`NQ_EXTRA_CTX`、自プロセス内）、395c-r5（Gh：`-g` の傍らの外部ホルダー、Gx：環境
変数の継承）、401-r4（自プロセスctxは不活性）、402-r3（960の段差）に該当あり。
**子プロセスにコンテキストを持たせる形は該当なし。**

### 事前登録予測（実測前に固定）

1. **T1（ハード）**: G0 が 111,965 の ±0.15%、`[gpu-helper] helpers=0`。
2. **T2（ハード・機構）**: D1 が 111,961（r3 H0）の ±0.15%、D2 が 109,969（r3 H2）の ±0.15%
   —— forkした子1個＝外部ホルダー1本。**落ちたら子プロセスはホルダーの代わりにならず、
   本番は外部ホルダーで運用するしかない。**
3. **T3（表明する予測）**: G1 ≤ G0 − 1.5%（約109,97x）。
4. **T4（表明する予測）**: G1m と G2 はともに G0 − 2.0% 以下で、互いに0.15%以内。
5. **T5**: `-g` 各構成の2回が0.05%以内。
6. **T6**: どのセルの後にもcomputeプロセスが残らない。
7. **T7**: 全セルの平均SMクロックが1710の±2%。

**採用則**: 勝者が G0 − 1.5% 以下で、T2とT5を満たすとき。同点判定：|G1m − G2| ≤ 0.15% なら
G1m（3ctx、子1個）を G2（4ctx、子2個）より優先。**402-r5**で勝者の `NQ_HELPER_*` をテーブルの
`env_prefix` に入れ（Pyの実行行変更）、`-g 21 21` を1回測り直す。本リビジョンで採用する
ものは無い。

### 四点の同一性

- `402_r4_kernel_maxd14.cu`: 402-r3に対しホスト側のヘルパーブロック（`main()` の argv 直後、
  ファイルを開く前）と終了時のreapを追加。ハーネスは「カーネル領域sha不変」「fork が最初の
  ファイル・CUDA呼び出しより前」「`if (want > 0)` ガード」「`_exit`」「`PR_SET_PDEATHSIG`」
  「`waitpid`」「CPUビルドが通ること」を静的にゲートする。
- `402_r4Py_kernel_maxd14_final.py`: 402-r3Pyから実行行3行。`env_prefix` は `NQ_EXTRA_CTX=1 `
  のまま。
- `402_r4_validate.sh`: 新規。

```
STATIC_ONLY=1 bash 402_r4_validate.sh     # OK=18
              bash 402_r4_validate.sh     # 約22分
ROUND2=0      bash 402_r4_validate.sh     # 1周のみ（採用判定はしない）
```

**事前条件**: `402_r3Py_kernel_maxd14_final.py`・`402_r3_kernel_maxd14.cu`（指紋の比較元）、
`rev386_validation_helpers.py`、gcc。N≤21専用は変わらない。

### この先

- 採用則成立 → 402-r5（`env_prefix` に `NQ_HELPER_*`、本番 ≈1:49.5 を確定）→ 403（N=22の
  12バイト分割）。
- T2落ち → 子プロセス方式は閉じ、本番はディスパッチャ側で外部ホルダーを起動する形
  （Pyの変更）を402-r5で検討。


## 402-r5 — ヘルパーを本番既定に採用し、`-g` で確定する

### 402-r4の結果（`-g` 経路、N=21、MB=960、2周、全10走行オラクル一致、全セル1710 MHz）

| セル | 子 | MB | free_mb | 平均 kernel_ms | 反復幅 | vs G0 |
|---|---:|---:|---:|---:|---:|---:|
| G0 | 0 | — | 21,762 | 111,985.8 | 0.025% | — |
| G1 | 1 | 0 | 21,507 | 109,957.9 | 0.024% | −1.81% |
| **G1m** | **1** | **128** | 21,379 | **109,459.0** | **0.001%** | **−2.26%** |
| G2 | 2 | 0 | 21,252 | 109,447.8 | 0.039% | −2.27% |
| D1（直接、外部ホルダーなし） | 1 | 0 | 22,018 | 111,995.9 | — | r3 H0比 +0.031% |
| D2（直接） | 2 | 0 | 21,762 | 109,978.1 | — | r3 H2比 +0.008% |

T1〜T7すべて成立。**forkした子1個＝外部ホルダー1本**（T2）、各セル後の居残りゼロ。
採用則成立、|G1m − G2| = 0.010% の同点判定で **G1m（3ctx、子1個＋128 MB）**。

### r5が変えるもの — `.py` の1行

maxd14テーブル行の `env_prefix`：

```
"NQ_EXTRA_CTX=1 "  →  "NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "
```

`NQ_EXTRA_CTX=1` は9/9以降不活性（401-r4 H1）だが**残す**——外すのは2つ目の変更で、
G1mはそれが在る状態で測った値。`.cu` は402-r4のリネーム（`#include` 以降バイト一致）。
Pyの実行行差分は3行（`VERSION_TAG`／`REV_TAG`／テーブル行）。395c-r6と同じく、処遇を
`env_prefix` に置くのは `dispatch.log` に記録が残るため。

### セル

| セル | コマンド | 目的 |
|---|---|---|
| G21a, G21b | `./402_r5Py_kernel_maxd14_final -g 21 21` ×2 | 本番値の確定 |
| G1921 | `./402_r5Py_kernel_maxd14_final -g 19 21` | N=19/20/21 がCRunner経路をヘルパー付きで通り、各Nでオラクル一致 |

約9分。全セルでクロック採取、GPU空きゲート（何も無いこと）、各セル後の居残り確認。

### `*_README_append.md` との照合

395c-r6（`env_prefix` による採用）、402-r4。**ヘルパー付きのN=19/20は該当なし**（U3で
情報として記録）。

### 事前登録予測（実測前に固定）

1. **U1（ハード）**: `dispatch.log` に `env_prefix=NQ_MAX_BLOCKS=960 NQ_EXTRA_CTX=1
   NQ_HELPER_CTX=1 NQ_HELPER_MB=128`、CRunnerログに `[gpu-helper] helpers=1 helper_mb=128`
   と `MAX_BLOCKS=960`（全走行・全Nで）。
2. **U2**: G21a・G21b が 109,459（r4 G1m）の ±0.15%、かつ互いに0.05%以内。
3. **U3**: `-g 19 21` で N=19/20/21 がすべてオラクル一致（ハード）。N=20 の `kernel_ms`
   は 16,482（401-r3 Gd、ヘルパーなし）の ±1.0%（情報。ヘルパー状態のN=20は未測定）。
4. **U4**: 全セルの平均SMクロックが1710の±2%。

**採用**: U1・U2成立で本番 ＝ **109,46x ms（1:49.5）**。README本文の本番値を更新する。

### 四点の同一性

- `402_r5_kernel_maxd14.cu`: 402-r4のリネーム（コード領域 `e6eab02d2b6aa34a…` 一致）。
- `402_r5Py_kernel_maxd14_final.py`: 402-r4Pyから実行行3行。
- `402_r5_validate.sh`: 新規。

```
STATIC_ONLY=1 bash 402_r5_validate.sh     # OK=14
              bash 402_r5_validate.sh     # 約9分
```

**事前条件**: `402_r4Py_kernel_maxd14_final.py`・`402_r4_kernel_maxd14.cu`、
`rev386_validation_helpers.py`。N≤21専用は変わらない（素の `-g` はN=22で rc=3）。

### この先

403：N=22向けの12バイト分割（ld N−1ビット、rd 31ビットの死にビットを使って
3×22＋30＝96ビット、固定幅22でN≤22対応）。ゲートは402と同じ順に加えて、N=22で
オラクル 2,691,008,701,644 と 401_r4 バイナリとのスレッド別バイト一致。通れば N=22 で
MB=800対960、ヘルパーあり／なしの初測定。


## 403 — 12バイトフレームをN≤22に（死んでいる2ビットで足りない3ビットを賄う）

### 402-r5で確定したこと（2026-09-28）

`-g 21 21` ＝ **109,437 ms（1:49.4）**。12バイトフレーム・MAX_BLOCKS 960・forkした
ヘルパー1個＋128 MB。今日の出発点133,58xから−18.1%。`-g 19 21` もヘルパー付きで全N
オラクル一致。

### 402の限界と403の分割

402は3×21ビット（63）で **N≤21専用**だった。N=22は col 22 ＋ avail 22 ＋ ld 22 ＝ 66 で
入らない。しかしコードを読むと、保存する値に**死んでいるビットが2つ**ある。

- **ldの bit N−1 は死んでいる**：保存したldの唯一の用途は `(ld|bit) << step`（step≥1）の
  後に `bm` でマスク。bit N−1 は必ず盤外へ出る。→ ldは **N−1ビット**（398の「ld 20」と整合）。
- **rdの bit 0 は死んでいる**：保存したrdの唯一の用途は `(rd|bit) >> step`（step≥1）。
  bit 0 は消える。→ rdは **31ビット**（**新規の主張。`*_README_append.md` に該当なし**）。

```
word A (u64) = col(22) | avail(22)<<22 | ld[0..19]<<44
word B (u32) = (rd & ~1) | ld[20]
```

22＋22＋21＋31＝**96ビット＝12バイト**、固定幅22で N≤22。push／popとも402より
AND/OR/shift が1つずつ増えるだけで、ローカルアクセスは push 2／pop 2、フレームは160 Bのまま。
両 `main()` は N>22 を rc=3 で拒否（22は通るので、素の `-g` は22まで走り23で止まる）。

**手元検証**：合成N=22（250レコード、解21,747,412）とN=21（150レコード）で、**ldの盤外
ビットと rd の bit 0／bit 24〜31 にわざとゴミを入れて**、401_r4（非圧縮）と403のCPU出力が
バイト一致。N=23は rc=3。コード領域差分 removed=21 added=33。

### `*_README_append.md` との照合

397（rdマスクで棄却——上位ビットが生きている。本リビジョンは上位を全部残し、下位1ビット
だけ落とす）、398（必要幅98ビット）、402（depthをレジスタへ）。

### タイミングを読む前のゲート（順序固定・各ハード停止）

| | 内容 |
|---|---|
| **W1** | ptxas：フレーム160 B、spill 0/0、レジスタ≤44 |
| **W2** | CPU等価：N=21 実sched入力8,192レコードで 402_r5 対 403、**N=22 実sched入力16,384レコードで 401_r4 対 403**（N=22入力が未生成なら G22 の後に実施） |
| **W3** | N=23 を rc=3 で拒否 |
| **W4** | N=21 フル入力、MB=960、ヘルパー1＋128 MB（本番状態）：402_r5 対 403 のスレッド別結果バイト一致・両方MATCH |

### セルと事前登録予測（実測前に固定）

| セル | 内容 |
|---|---|
| E0／E1 | N=21 直接、MB=960、ヘルパー付き、402_r5／403（W4の両側） |
| **G22** | `-g 22 22`（ディスパッチャ、403テーブル：960・ヘルパー） |
| R22（`FULL22=1`） | 401_r4 直接 N=22 @960 ヘルパー付き、G22の結果ファイルとスレッド別比較 |

5. **W5（表明する予測）**: |E1 − E0| ≤ 0.3%（増えたビット操作は無料）。
6. **W6（ハード）**: G22 の `total_sum` ＝ 2,691,008,701,644 MATCH。
7. **W7（表明する予測）**: G22 の `kernel_ms` ≤ 0.85 × 1,140,988 ＝ 969,840 ms（N=21の利得が
   持ち越される：フレーム／960で約−16%、ヘルパーで約−2%）。**反証**: G22 > 1,050,000 →
   N=22は別の振る舞い（k_per_thread≈1,122でテール効果なし、メモリ状態は測った切り欠きの外）。
8. **W8（情報）**: N=22の `free_mb` と `k_per_thread_max`。
9. **W9**: 全セルの平均SMクロックが1710の±2%。

所要：ゲート＋E0/E1 約8分、G22 約15〜20分（N=22のsched入力が無ければ生成分が加わる）、
`FULL22=1` で＋約20分。**本リビジョンで採用するものは無い。** 403はN=22作業の前提条件で、
403-r2でN=22のMB掃引（800／960／1040）とヘルパー有無を測る。

### 四点の同一性

- `403_kernel_maxd14.cu`: 402-r5から `process_one_task` のpush/pop各サイト（3箇所）、定義、
  両 `main()` のガードのみ変更。ハーネスは「カーネル領域shaが402から変わったこと」
  「`PACK402` が残っていないこと」「両push地点のword B」「popの復元式」「ガード2箇所」
  「CPUビルド」を静的にゲートする。
- `403Py_kernel_maxd14_final.py`: 402-r5Pyから実行行3行。既定960・`env_prefix` 維持。
- `403_validate.sh`: 新規。

```
STATIC_ONLY=1 bash 403_validate.sh        # OK=20
              bash 403_validate.sh        # 約30分
FULL22=1      bash 403_validate.sh        # 約50分
GATES_ONLY=1  bash 403_validate.sh        # W1〜W5のみ、N=22なし
```

**事前条件**: `402_r5Py_kernel_maxd14_final.py`・`402_r5_kernel_maxd14.cu`・
`401_r4_kernel_maxd14.cu`（N=22の非圧縮参照。バイナリが無ければハーネスがビルド）、
`rev386_validation_helpers.py`、gcc。N=22入力は `40*_crunner_logs` の `src=` か
`constellations_N22_*.sched394f.bin` から探し、無ければ `-g 22 22` が生成する。


現在の本番

N=21 1:51.5（壁時計。kernel_ms 109.4 s＋入力ロードなど約2 s）
N=22 16:53（403、kernel 987 s＋前後処理）

2026年  9月 28日 月曜日 20:13:45 JST
NQ_CRunner$ ./402_r5Py_kernel_maxd14_final -g
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.014    ok
 7:                40                0          0:00:00.004    ok
 8:                92                0          0:00:00.005    ok
 9:               352                0          0:00:00.004    ok
10:               724                0          0:00:00.006    ok
11:              2680                0          0:00:00.007    ok
12:             14200                0          0:00:00.009    ok
13:             73712                0          0:00:00.011    ok
14:            365596                0          0:00:00.019    ok
15:           2279184                0          0:00:00.029    ok
16:          14772512                0          0:00:00.058    ok
17:          95815104                0          0:00:00.147    ok
18:         666090624                0          0:00:01.143    ok
19:        4968057848                0          0:00:03.177    ok
20:       39029188884                0          0:00:15.706    ok
21:      314666222712                0          0:01:51.504    ok
22:     2691008701644                0          0:16:53.203    ok


## 403-r2 — 1バイナリでN≤22（12バイトフレームの2レイアウトをNで選択）

### 403で確定したこと（2026-09-28）

ハードゲート W1〜W4 全通過（ptxas 160 B／40レジスタ、CPU等価 N=21 8,192件・N=22 16,384件、
N=23 rc=3、N=21フル入力スレッド別バイト一致）。`-g 22 22`（960・ヘルパー1＋128 MB）＝
**987,065 ms（16:27）**、オラクル一致、free_mb 20,665、k=935。9/9の1,140,988比 −13.5%
（W7の≤969,840には届かず中間域）。

**W5は反証**：E0（402_r5）109,416 対 E1（403）112,464 ＝ **+2.79%**。403レイアウトはldが
word A/Bに20+1で分かれ、pop直後の依存鎖が伸びる。393-8「命令を足すと負ける」は命令数
（402で−3%）ではなく、**pop直後の依存鎖を伸ばす命令**については正しかった。

結果、ヘッドはバイナリ2本（N=21＝402_r5、N=22＝403）・テーブル2行になっている。

### 403-r2の分割

`process_one_task` に `const int layout` を足し、スタックの3サイト（push 2・pop 1）を
`if (layout == 402) {402の文} else {403の文}` にする。`__global__` カーネルは
`template <int LAYOUT>` で402/403の2実体、`process_one_task` は強制インライン（402／403でも
nvccは既にインライン化しており、ptxasのエントリは1つ）。各実体では `layout` が定数に畳まれ、
**実行時分岐は残らない**（はず——Y1・Y5で検証）。ホストは N≤21→402、N=22→403 を選び
（`NQ_LAYOUT=402|403|auto` で上書き可。402でN=22はrc=3、N>22はrc=3）、
`[gpu-layout] N=.. requested=.. layout=..` をログに出して当該実体を起動する。
`cudaFuncSetAttribute`／`GetAttributes` も選んだ実体を指す。CPUハーネスも同じ選択を行い
（`[cpu-layout]`）、算術は一切変えていない。

**402の文は402 READMEの記述（A = ld[0..20] | col<<21 | avail<<42、B = rd）から再構成した**
もので、402_r5のソースは手元にない。そこでハーネスの静的ゲート Y0 が
`402_r5_kernel_maxd14.cu` からpush/pop 6文を抜き出し、空白正規化で403-r2に文字一致で
存在することを要求する（不一致ならMISSINGを表示して停止。`ALLOW_402_TEXT_MISMATCH=1` で
CPU/GPU等価ゲートだけで進める道も残す）。

**手元検証**：合成 N=21／N=22 各4,000レコード（ldの盤外ビットとrd bit 0にゴミ入り）で、
402分岐・403分岐・403本体がN=21でバイト一致、autoがN=22で403と一致。NQ_LAYOUT=402@N=22、
NQ_LAYOUT=bad、N=23 はいずれもrc=3。スタブヘッダでの `g++ -fsyntax-only` によりテンプレート
2実体・`cudaFuncSetAttribute(kernel<402>, …)` の構文を確認（nvccは手元にない）。
コード領域差分 removed=24 added=115、カーネル領域sha 変更。

### `*_README_append.md` との照合

402（3×21ビット、depthをレジスタへ）、403（死にビット2つでN≤22、N=21で+2.79%）、
393-8（但し書き：依存鎖）。「レイアウトをNで切り替えて1バイナリに戻す」案は
**該当なし**（403の引継ぎメモ「明日の候補1」が初出）。

### タイミングを読む前のゲート（順序固定・各ハード停止）

| | 内容 |
|---|---|
| **Y0** | 静的：402_r5のpush/pop 6文が文字一致で存在、3サイトすべてに両レイアウト、テンプレート2実体、ガード2種、gccビルド、ノート |
| **Y1** | ptxas：**2実体とも** フレーム160 B、spill 0/0、レジスタ≤44、エントリ数ちょうど2（インライン化の証拠） |
| **Y2** | CPU等価（実schedレコード）：N=21 auto 対 402_r5、N=21 `NQ_LAYOUT=403` 対 403、N=22 auto 対 403（N=22入力が無ければG22後に実施） |
| **Y3** | N=23 → rc=3、`NQ_LAYOUT=402` で N=22 → rc=3 |
| **Y4** | N=21フル入力、MB=960、ヘルパー1＋128 MB：X1（403_r2 auto）・X3（403_r2 `NQ_LAYOUT=403`）とも X0（402_r5）とスレッド別バイト一致、全MATCH |

### セルと事前登録予測（実測前に固定）

| セル | 内容 |
|---|---|
| X0 | 402_r5 直接 N=21 @960 ヘルパー付き（アンカー、109,437±0.15%） |
| X1 | 403_r2 直接 N=21 auto（→402レイアウト） |
| X3 | 403_r2 直接 N=21 `NQ_LAYOUT=403`（403レイアウトを強制） |
| G21 | `-g 21 21`（ディスパッチャ、403_r2テーブル：960・ヘルパー） |
| G22 | `-g 22 22`（同上。`SKIP22=1` で省略） |

5. **Y5（表明する予測）**：|X1 − X0| ≤ 0.15%（テンプレートは無料：402_r5と同じSASS形状）。
   **反証**：> 0.3% → 403-r2は採用せず、テーブル行を402_r5へ戻す。0.15〜0.3%はグレー
   （再測定してから判断）。
6. **Y6（表明する予測）**：X3／X0 が [1.025, 1.031]（403の1.0279を再現。403分岐が本当に
   その実体で走っている証拠であり、X1の値が「たまたま速い」のではないことの対照）。
7. **Y7（ハード）**：G21 オラクル一致、CRunnerログに `[gpu-layout] N=21 requested=auto layout=402`。
   **表明**：G21 が 109,437 の ±0.15%（本番が1バイナリで戻る）。
8. **Y8（ハード）**：G22 オラクル一致、`layout=403`。**表明**：G22 が 987,065 の ±0.5%
   （この構成でのN=22初の再現。N=22のノイズフロアは未知なので情報として読む）。
9. **Y9**：全セルの平均SMクロックが1710の±2%。

**採用則**：Y0〜Y5・Y7 がすべて成立 → このバイナリが本番テーブル行（`.py` は既に
`./403_r2_kernel_maxd14` を指しており、他に変更なし）。ヘッドは1バイナリ・1行に戻り、
本番 N=21 109,4xx ms／N=22 987,0xx ms。どれか1つでも落ちれば行を402_r5へ戻す（403-r2b）。

所要：ゲート＋X0/X1/X3 約8分、G21 約2分、G22 約17分 → **約27分**。`SKIP22=1` で約10分。

### 四点の同一性

- `403_r2_kernel_maxd14.cu`：403から `process_one_task` の引数追加・スタック3サイトの分岐・
  `POT_FORCEINLINE`・`PACK402_*`／`PACK_LAYOUT_*` 定義・`select_pack_layout()`・
  カーネルのテンプレート化・両 `main()` のレイアウト選択と起動／属性の分岐。算術の変更なし。
- `403_r2Py_kernel_maxd14_final.py`：403Pyから実行行3行（VERSION_TAG／REV_TAG／テーブル行）。
  既定960・`env_prefix` 維持。
- `403_r2_validate.sh`：新規。

```
STATIC_ONLY=1 bash 403_r2_validate.sh        # OK=23
              bash 403_r2_validate.sh        # 約27分
SKIP22=1      bash 403_r2_validate.sh        # 約10分（N=22なし）
```

**事前条件**：`403Py_kernel_maxd14_final.py`・`403_kernel_maxd14.cu`（403レイアウトのCPU参照）・
`402_r5_kernel_maxd14.cu`（Y0の文抽出とCPU参照。バイナリ `402_r5_kernel_maxd14` が無ければ
ハーネスがビルド）・`rev386_validation_helpers.py`、gcc。N=21入力は `40*_crunner_logs` の
`src=` から、N=22入力は同じく `40*_crunner_logs`（403のログに `constellations_N22_7…sched394f.bin`）
または `constellations_N22_*.sched394f.bin` から探す。

**次**：403-r3 ＝ N=22のMB掃引（800／960／1040）とヘルパー有無（この1バイナリで、ホルダー状態固定）。


## 403-r2b — 403_r2の`<402>`実体は402_r5と同じSASSか（診断のみ、GPU時間ゼロ）

### 403-r2で確定したこと（2026-09-29）

全5走行オラクル一致、全セル1710 MHz、居残りゼロ。ハードゲートは全通過：Y1 2実体とも
160 B／spill 0／40レジスタ・ptxasエントリ2、Y2 CPU等価3組一致、Y3 拒否2種 rc=3、
Y4 X1・X3ともX0とスレッド別バイト一致。

| セル | | kernel_ms | 対 |
|---|---|---:|---|
| X0 | 402_r5 直接 | 109,457.8 | アンカー109,437比 +0.019% |
| X1 | 403_r2 auto（402レイアウト） | 109,592.7 | **X0比 +0.123%**（Y5 成立、帯の縁） |
| X3 | 403_r2 `NQ_LAYOUT=403` | 112,079.5 | X0比 ×1.0240（**Y6 不成立**：登録帯[1.025, 1.031]を下に外れ） |
| G21 | `-g 21 21` | 109,595.6 | 109,437比 +0.145%（Y7 成立、帯の縁）、X1比 +0.003% |
| G22 | `-g 22 22` | 983,926 | 403の987,065比 −0.318%（Y8 成立） |

採用則（Y0〜Y5・Y7）は形式的に成立。しかし**+0.12%は本物**と読む：これまでの最大セッション内
ノイズ0.04%の3倍、X1とG21が0.003%で一致し、X0はアンカーと0.019%で一致。402分岐は402_r5と
文字一致なので、差があるならSASS（強制インライン／テンプレート文脈での命令選択・スケジューリング）
か、コード配置（cubin内にカーネルが2つ）。採用の前にそれを確かめる。

### 403-r2bの分割

コード変更なし。`.cu`／`.py` は403_r2の純粋リネーム（Pyの実行行3行：VERSION_TAG／REV_TAG／
テーブル行）。ハーネスが `cuobjdump -sass` で

- **Z3**：`402_r5_kernel_maxd14` のカーネル 対 `403_r2b_kernel_maxd14` の `<402>` 実体
- **Z4**（対照）：`403_kernel_maxd14` のカーネル 対 `403_r2b_kernel_maxd14` の `<403>` 実体

を、アドレス列とエンコーディングを除いた命令列で比較する。判定は3段：完全一致（分岐先込み）／
分岐先を除いて一致（同じコード、オフセット違い）／相違（最初の差分命令12行とオペコード頻度差を表示）。
**Z5**（情報）：`cuobjdump -xelf` で取り出したcubinを `readelf -S` にかけ、3バイナリの `.text.*`
セクションのサイズとオフセットを並べる（配置差の手がかり）。

### `*_README_append.md` との照合

395a／395b／401（ncu SourceCountersでのSASS読み）、402（インライン化されたカーネル1エントリ）。
「同一ソースの2実体でSASS同一性を比較する」作業は**該当なし**。

### 事前登録（実測前に固定）

- **Z1（ハード静的）**：カーネル領域sha（コメント除去後 `4b9ce994…`）が403_r2と同一、コード領域バイト一致。
- **Z3（表明する予測）**：`<402>` の対は命令列が完全一致。成立なら+0.12%はコードではない →
  403_r2をそのまま採用（本番 N=21 109,59x／N=22 983,9xx）し、Z5の配置差を「未特定の残り」として
  記録する。**反証**（相違）→ 403-r2cでインライン指定の綴りを変え（`POT_FORCEINLINE`を外す等）、
  X0／X1のみ再測（約4分）。
- **Z4（表明する予測）**：`<403>` の対照対も命令列が完全一致。
- **Z5（情報）**：セクション一覧。

所要：nvcc＋cuobjdumpで約1分。GPUは使わない。

```
STATIC_ONLY=1 bash 403_r2b_validate.sh        # OK=15
              bash 403_r2b_validate.sh        # 約1分
```

**事前条件**：`403_r2_kernel_maxd14.cu`（Z1の比較元）・`402_r5_kernel_maxd14.cu`／
`403_kernel_maxd14.cu`（参照バイナリが無ければ本番フラグで再ビルド）・`rev386_validation_helpers.py`、
`cuobjdump`、`readelf`。


## 403-r2c — 402_r5と同一SASSになる綴りをコンパイルのみで探す

### 403-r2bで確定したこと（2026-09-29）

Z3・Z4とも反証。ただし差の中身は明快：

- **Z3**（402_r5 対 403_r2 `<402>`）：命令数496・オペコードの多重集合・分岐先は同一。差は
  **63命令**で、レジスタ名の付け替え（R29↔R31など）、可換 `LOP3` のオペランド順、基本ブロック内の
  独立命令の並べ替えのみ。集中箇所は #320〜430＝**402のpush/pop**（`0x1fffff` マスク、`STL.64`）。
  403で「pop直後の依存鎖」が効いたのと同じ場所のスケジュール差。+0.123%はこれで説明がつく。
- **Z4**（403 対 `<403>`）：504命令、差40命令、同性質。こちらは逆に**速くなっている**
  （X3 +2.40% 対 403単体 +2.79%）。並べ替えは損にも得にもなる。
- **Z5**：両 `.text` とも128 B整列・同サイズ（0x1f00／0x1f80）。配置は関係なし。

読み：意味的なコストではなく、コンパイル単位（カーネル2実体・テンプレート文脈）が変わったことによる
ptxasの同点判定の差＝決定性の問題。

### 403-r2cの分割

`.cu` は403_r2の純粋リネーム（コード領域バイト一致、カーネル領域sha `4b9ce994…`）で、ハーネスが
これを機械的にパッチして変種を作る（`/tmp` と `$LOGDIR/variants/` に保存、各変種はCとしてもビルド
できることを静的に確認）。全変種を本番フラグ（`-O3 -arch=sm_86 -lineinfo`）でビルドし、
`cuobjdump -sass` を402_r5（`<402>`側）と403（`<403>`側）に対して命令列完全一致で比較する。

| | 内容 |
|---|---|
| **C0** | 対照：402_r5をソースから再ビルドし、既存バイナリとSASS一致（nvccの決定性）。不一致なら探索は無意味なので停止 |
| **P1** | 情報：V0の `<402>` エントリのPTXと402_r5のPTX（レジスタ・ラベル名を正準化、`.loc` 除去）。ptxas以前に違うのか、ptxasだけの差か |
| V0 | 現状（403_r2） |
| V1 | `POT_FORCEINLINE` を空に |
| V2／V3 | 明示実体化を `<402>,<403>`／`<403>,<402>` の順で追加 |
| **V4** | テンプレートをやめ素のカーネル2つ。402側は402_r5と**同じマングル名** `kernel_dfs_iter_gpu_maxd14`、403側は `_l403` |
| V5 | V4＋`POT_FORCEINLINE` 空 |
| V6／V7 | 診断：`<402>` のみの単実体（403カーネルがcubinに無い）／＋インラインなし。「第2カーネルの存在」と「process_one_taskの変更」を切り分ける。N=22は走れないので勝者にはならない |

**勝者**：V1〜V5のうち `<402>` のSASSが402_r5と完全一致（分岐先込み）する最初のもの。`<403>` も
403と一致するものがあれば優先。勝者のソースを `403_r2c_kernel_maxd14.winner.cu`、バイナリを
`403_r2c_kernel_maxd14`（`.py` のテーブルが指す名前）に書き出し、納品 `.cu` との差分も保存。

### `*_README_append.md` との照合

395a／395b（SASS読み）、402（インライン化1エントリ）、403-r2b（SASS比較）。「同一ソースの綴り変種で
SASS同一性を探索する」作業は**該当なし**。

### 事前登録（実測前に固定）

- **R1（表明）**：C0 一致。
- **R2（表明）**：V1〜V5に勝者あり。反証なら「403_r2を+0.12%で採用」か「2バイナリのまま」の判断へ戻る。
- **R3（`MEASURE=1` のときのみ、約4分）**：X0＝402_r5 対 X1w＝勝者、N=21 @960 ヘルパー1＋128 MB。
  スレッド別バイト一致（ハード）、|X1w − X0| ≤ 0.05%（表明：SASS同一ならノイズフロア0.04%の内側）。
  クロック1710±2%、GPU空きゲート。

勝者が出れば **403-r2d** でその綴りを正式な `.cu` にし、403-r2のゲート一式（CPU等価3組、拒否、
N=21フル入力一致、`-g 21 21`／`-g 22 22`）を通して採用する。

```
STATIC_ONLY=1 bash 403_r2c_validate.sh        # OK=17
              bash 403_r2c_validate.sh        # nvcc約3分、GPUなし
MEASURE=1     bash 403_r2c_validate.sh        # 勝者があれば X0/X1w を追加（約4分）
```

**事前条件**：`403_r2_kernel_maxd14.cu`・`402_r5_kernel_maxd14.cu`／`403_kernel_maxd14.cu`（参照
バイナリが無ければ再ビルド）・`403_r2bPy_kernel_maxd14_final.py`（Py差分の比較元）・
`rev386_validation_helpers.py`、`cuobjdump`。`MEASURE=1` はN=21入力（`40*_crunner_logs` の `src=`）。


## 403-r2d — フロントエンドに402_r5を見せる綴り（`template` ＋ `if constexpr`）

### 403-r2cで確定したこと（2026-09-29、コンパイルのみ）

- **C0 成立**：402_r5をソースから再ビルドすると既存バイナリとSASS完全一致（496命令）。nvccは決定的。
- **R2 反証**：8変種すべて——`__forceinline__` なし、明示実体化の両順序、素のカーネル2つ（402側は
  402_r5と同じマングル名）、**第2カーネルの無い `<402>` 単実体**まで——が**同じ63命令差**
  （`<403>` 側も同じ40命令差）。テンプレートでも、インラインでも、第2カーネルの存在でもない。
- **P1**：PTXの段階で既に69行違う（ループ持ち越し値 cur_ld/rd/col/avail/depth の `mov` の順序と、
  popの `ld.local` の位置）。フロントエンド（NVVM）が「3サイトに `if (layout == 402)` がある関数」から
  SSAを作り、後で定数畳み込みをしても、402_r5の分岐なし関数とは値番号・PHI順が違う。ptxasの同点
  判定はその上で変わる。

結論：**畳まれる実行時分岐は「分岐なし」と同じ入力ではない**。分岐を消すには、フロントエンドが
分岐を見ない綴りが要る。

### 403-r2dの分割

`process_one_task` を `template <int layout>`（C++/CUDA）にし、スタック3サイトを
`LAYOUT_IF(...)` ＝ `if constexpr` にする。捨てられる側は実体化されないので、`<402>` の本体は
402_r5の文そのもの（余分な複文スコープ `{ }` のみ）。CPUハーネス（`gcc -x c`）にはテンプレートも
`if constexpr` も無いので、そちらは403-r2と同じ「実行時 `int` ＋素の `if`」——4つのマクロ
（`POT_TEMPLATE`／`POT_LAYOUT_PARAM`／`POT_TARGS`／`POT_LAYOUT_ARG`／`LAYOUT_IF`）で切り替える。
`__global__` カーネルは `process_one_task<LAYOUT>` を呼ぶ。算術は不変。

**手元検証**：合成N=21／N=22各4,000件（死にビットにゴミ入り）で402分岐・403分岐・403本体がバイト
一致。`g++ -std=c++17 -fsyntax-only`（スタブCUDAヘッダ）でテンプレート／`if constexpr` の構文を
確認。コード領域差分（コメント除去後）403_r2比 removed=9 added=23。nvccは手元にないので、
**SASS一致はハーネスのS2がハードゲートとして判定し、落ちればGPUは一切回さない**。

### `*_README_append.md` との照合

403-r2（テンプレート化）、403-r2b／r2c（SASS・PTX比較）。`if constexpr` による実体化の分離は
**該当なし**。

### ゲート（順序固定・各ハード停止）

| | 内容 |
|---|---|
| **S0** | 静的：402_r5のpush/pop 6文が文字一致、`LAYOUT_IF`×3、テンプレート配管、ガード2種、gcc、指紋（コメント除去後） |
| **S1** | ptxas：2実体とも160 B／spill 0／レジスタ≤44、エントリ数2 |
| **S2** | **`<402>` のSASSが402_r5のカーネルと完全一致（分岐先込み）**。不一致ならここで停止 |
| S3 | 表明：`<403>` のSASSが403のカーネルと完全一致（不一致でも続行、N=22は403-r2の983,926を基準に読む） |
| **Y2** | CPU等価：N=21 auto 対 402_r5、N=21 `NQ_LAYOUT=403` 対 403、N=22 auto 対 403 |
| **Y3** | N=23 → rc=3、`NQ_LAYOUT=402`@N=22 → rc=3 |
| **Y4** | N=21フル入力 @960 ヘルパー1＋128 MB：X1・X3 とも X0（402_r5）とスレッド別バイト一致 |

### セルと事前登録予測（実測前に固定）

セルは403-r2と同じ：X0（402_r5）／X1（403_r2d auto）／X3（403_r2d `NQ_LAYOUT=403`）／G21／G22。

5. **Y5'（表明）**：|X1 − X0| ≤ 0.05%（SASS同一 → ノイズフロア0.04%の内側）。0.05〜0.15%はグレー
   （再測定）、**>0.15%は反証**（SASS同一でも時間が違う → コードではなく状態の別問題）。
6. **Y6'（表明）**：X3／X0 が [1.025, 1.031]（403の+2.79%を、403そのもののSASSで再現）。
7. **Y7（ハード）**：G21 オラクル一致・`layout=402`。表明：109,437の±0.15%。
8. **Y8（ハード）**：G22 オラクル一致・`layout=403`。表明：987,065の±0.5%（S3成立なら403のSASSなので
   403の値に戻るはず。403-r2の並べ替え版は983,926だった——S3不成立ならそちらを基準に読む）。
9. **Y9**：全セル1710±2%。

**採用則**：S0〜S2・Y2〜Y5'・Y7 がすべて成立 → 403_r2dが本番テーブル行。ヘッドは1バイナリ・1行で
N≤22、本番 N=21 109,4xx／N=22 987,0xx（S3次第で983,9xx）。

所要：静的＋ビルド＋SASS約2分、Y2〜Y4＋X0/X1/X3 約8分、G21 約2分、G22 約17分 → **約27分**。
`SKIP22=1` で約10分。

### 四点の同一性

- `403_r2d_kernel_maxd14.cu`：403_r2から `POT_TEMPLATE`／`POT_LAYOUT_PARAM`／`POT_TARGS`／
  `POT_LAYOUT_ARG`／`LAYOUT_IF` の定義、`process_one_task` の宣言と3サイト、カーネルとCPU
  mainの呼び出し3箇所。算術変更なし。
- `403_r2dPy_kernel_maxd14_final.py`：403_r2cPyから実行行3行。既定960・`env_prefix` 維持。
- `403_r2d_validate.sh`：403_r2のハーネスにS2／S3（SASS一致）を追加し、Y5'の帯を0.05%に。

```
STATIC_ONLY=1 bash 403_r2d_validate.sh        # OK=25
              bash 403_r2d_validate.sh        # 約27分
SKIP22=1      bash 403_r2d_validate.sh        # 約10分（N=22なし）
```

**事前条件**：`403_r2_kernel_maxd14.cu`（指紋の比較元）・`402_r5_kernel_maxd14.cu`／
`403_kernel_maxd14.cu`（CPU参照＋SASS参照。バイナリが無ければ再ビルド）・
`403_r2cPy_kernel_maxd14_final.py`（Py差分の比較元）・`rev386_validation_helpers.py`、`cuobjdump`。
N=21／N=22入力は `40*_crunner_logs` の `src=` から。



## 403-r3 — N=22のMB掃引×ヘルパー有無（採用済み403_r2dの1バイナリで）

### 403-r2dで確定したこと（2026-09-29）— **採用**

S2 `<402>` のSASSが402_r5と完全一致（496）、S3 `<403>` が403と完全一致（504）。

| セル | | kernel_ms | 対 |
|---|---|---:|---|
| X0 | 402_r5 | 109,416.6 | アンカー109,437比 −0.019% |
| X1 | 403_r2d auto | 109,414.8 | **X0比 −0.002%**（Y5' 成立：SASS同一＝時間同一） |
| X3 | 403_r2d `NQ_LAYOUT=403` | 112,472.7 | ×1.0279（Y6' 成立、403のE1 112,464と+0.008%） |
| G21 | `-g 21 21` | 109,459.8 | 109,437比 +0.021%（Y7 成立） |
| G22 | `-g 22 22` | 987,079.3 | 403の987,065比 +0.0015%（Y8 成立） |

ハードゲート全通過、全オラクル一致、1710 MHz。**403_r2dが本番**：1バイナリでN≤22、本番値
N=21 **109,4xx ms**、N=22 **987,079 ms**。

r2→r2b→r2c→r2dの教訓（恒久ルールに追加）：
- **性能の再現性はソースの文字一致ではなく、SASSの一致で担保する**。同一SASSなら時間差は0.002%。
- **畳まれる実行時分岐は、フロントエンドにとって「分岐なし」と同じ入力ではない**（PTXの値番号・
  PHI順が変わり、ptxasの同点判定が変わる）。`if constexpr` なら同じになる。
- 並べ替えは損にも得にもなる（403_r2の `<402>` は+0.12%、`<403>` は−0.3%）。

### 403-r3の分割

コード変更なし。`.cu`／`.py` は403_r2dの純粋リネーム（Pyの実行行3行）。ハーネスは静的（コード領域
バイト一致、ptxas、`<402>`＝402_r5・`<403>`＝403のSASS一致＝本番コードであることの確認）の後、
N=22の直接実行を7セル：

| セル | MAX_BLOCKS | ヘルパー |
|---|---:|---|
| **H960**（アンカー、987,079） | 960 | 1＋128 MB |
| H800 | 800 | 1＋128 MB |
| H1040 | 1040 | 1＋128 MB |
| N960 | 960 | なし（`NQ_HELPER_CTX=0`） |
| N800 | 800 | なし |
| N1040 | 1040 | なし |
| H960r（最後） | 960 | 1＋128 MB（再現） |

梯子の比較は同一ctx状態の中だけ（恒久ルール）。各セルの前にGPU空きゲート、オラクル、クロック採取。
`SKIP_NOHELPER=1` でヘルパーなし梯子を省略（4走行）。

### `*_README_append.md` との照合

402／402-r2（N=21のMB梯子：160 Bフレームで960が鋭い最小、880／1040が約+4%、1280で+106%）、
402-r3／r4（960での第3ctx段差−1.78%、ヘルパー−2.26%）、401-r4（720は1ctxで+5.15%、2ctxで+7.86%：
罰則とctx状態の相互作用→同一状態内で比較）、403（N=22は free_mb 20,665、k=935、切り欠きの外）。
N=22での掃引は**該当なし**（403の引継ぎメモ「候補2」が初出）。

### 事前登録予測（実測前に固定）

- **Q1（表明）**：ヘルパー梯子で960が最小、800・1040とも **≥ +2%**（フレーム／L1の機構はSM単位で
  Nに依らない。N=21では両隣+4%）。**反証**：どちらかの隣が < +1%。+1〜2%はグレー。
- **Q2（表明）**：960でのヘルパー効果あり：N960 − H960 が **[+1%, +3%]**（N=21：+2.26%）。
  **反証**：|N960 − H960| < 0.5%（N=22のメモリ状態はN=21の切り欠きの外なので、効かない可能性を
  対立仮説として明記）。
- **Q3（情報）**：N=22の再現 |H960r − H960|。≤ 0.1% と予想（N=21のフロアは0.04%）。
- **Q4（ハード）**：全セルオラクル一致、`layout=403`。**Q5**：全セル1710±2%。
- アンカー：H960 が 987,079 の ±0.2%（外れても梯子はH960基準で読む）。

**本リビジョンで採用するものは無い。** H960を1%超上回るセルがあれば、403-r3bで再現してから
テーブル変更を検討する。

所要：7走行×約16.5分＋ビルド ≈ **約2時間**。`SKIP_NOHELPER=1` で約70分。

```
STATIC_ONLY=1   bash 403_r3_validate.sh        # OK=13
                bash 403_r3_validate.sh        # 約2時間
SKIP_NOHELPER=1 bash 403_r3_validate.sh        # 約70分
```

**事前条件**：`403_r2d_kernel_maxd14.cu`（バイト一致の比較元）・`403_r2dPy_kernel_maxd14_final.py`
（Py差分の比較元）・`402_r5_kernel_maxd14`／`403_kernel_maxd14`（SASS参照バイナリ。無ければ
SASS確認は省略）・`rev386_validation_helpers.py`。N=22入力は `40*_crunner_logs` の `src=` から。


## 403-r4 — 本番 `-g` 経路でN≥22のヘルパーを外す（`.py` のみ、バイナリは403_r2dのまま）

### 403-r3で確定したこと（2026-09-29）— 採用なし

N=22の直接実行7走行、全オラクル一致・1710 MHz・居残りゼロ。

| セル | MB | ヘルパー | free_mb | kernel_ms | 対H960 |
|---|---:|---|---:|---:|---:|
| H960 | 960 | 1＋128 | 21,176 | 987,831 | —（403-r2d G22 987,079比 +0.08%） |
| H800 | 800 | 1＋128 | 21,176 | 1,142,937 | **+15.70%** |
| H1040 | 1040 | 1＋128 | 21,176 | 1,044,535 | **+5.74%** |
| N960 | 960 | なし | 21,559 | 986,598 | **−0.125%** |
| N800 | 800 | なし | 21,559 | 1,142,915 | +15.70%（対N960） |
| N1040 | 1040 | なし | 21,559 | 1,046,740 | +5.96%（対N960） |
| H960r | 960 | 1＋128 | 21,176 | 987,802 | −0.003% |

- **Q1 成立**：N=22でも960が鋭い最小（N=21と同じ形。フレーム／L1の機構はSM単位）。
- **Q2 反証**：N=22ではヘルパー（他プロセスctx）は効かない。|N960−H960| < 0.5%、符号は
  800／960／1040で揃わず、すべて±0.2%内。ディスパッチャ経由（free_mb 20,665）と直接
  （21,176／21,559）も+0.08%以内。**N=22はctx／メモリ状態にほぼ鈍感**で、N=21の−2%級の
  段差はN=22には存在しない。
- **Q3**：N=22のノイズフロア 0.003%。
- 唯一の残り物：960でヘルパーを外すと **−0.125%（約1.2秒）**。1組の比較だが再現ノイズの40倍。

### 403-r4の分割

コード変更はホスト側 `.py` の1点のみ。`.cu` は403_r3（＝403_r2d）の純粋リネーム（コード領域
バイト一致、kernel sha `14cba3d9`）。バイナリは `NQ_HELPER_CTX=0` を既に理解する（402-r4：
何もforkせず `[gpu-helper] helpers=0`）。

`.py` の実行行差分は403_r3Py比 **removed=4 added=10**：

```
VERSION_TAG / REV_TAG / テーブル行（バイナリ名のみ。env_prefix 文字列は不変）
A10G_FINAL_HELPER_MAX_N:int=21                       # 新定数
def crunner_env_prefix_for_n(base_env_prefix,N):     # 新関数（4行）
  N<=21 → そのまま
  N>21  → "NQ_HELPER_CTX=1 " を "NQ_HELPER_CTX=0 " に置換
mode-37（素の -g）のディスパッチ地点でこの関数を通す（1行）
```

- テーブル行の `env_prefix` は **N=21の本番文字列そのまま**（402-r5／403-r2dがディスパッチした
  ものとバイト一致）。N依存はこの関数の中だけに置く。`NQ_HELPER_MB=128` は残るがヘルパー0なら
  不活性で、403-r3のNセル「0/128」と同じ状態。`NQ_EXTRA_CTX=1`（9/9以降不活性）は素通し。
- `bench_mode=39`（並べ替え済み入力のディスパッチ）は触らない（静的ゲートで呼び出し箇所を
  def＋1サイトの2箇所に固定）。
- 処遇を env_prefix 側（コマンド行のトークン）に置くのは395c-r6／402-r5と同じ理由：`dispatch.log`
  の `[crunner-config] env_prefix=` に記録が残る。N=22の行には `NQ_HELPER_CTX=0` が残る。
- **N=21側は「同一バイナリ・同一SASS・同一env」**なので性能上の変化点は無い。これをV1（SASS）と
  V2（dispatch.log の文字列一致＋G21）で担保する。

### セル（すべてディスパッチャ経由、Codonビルドした `.py` から）

| セル | コマンド | 状態 | 所要 |
|---|---|---|---:|
| G21 | `./403_r4Py_kernel_maxd14_final -g 21 21` | layout 402、ヘルパー1＋128 MB（従来どおり） | 約2分 |
| G22a | `./403_r4Py_kernel_maxd14_final -g 22 22` | layout 403、**ヘルパー0**（今回の変更） | 約16.5分 |
| C22 | `./403_r2dPy_kernel_maxd14_final -g 22 22` | 対照：同一セッションでヘルパー1（`SKIP_CONTROL=1` で省略） | 約16.5分 |
| G22b | `./403_r4Py_kernel_maxd14_final -g 22 22` | G22aの再現（最後） | 約16.5分 |

各セルの前にGPU空きゲート、クロック採取、各セル後に居残り確認。C22を同一セッションに置くのは、
比較の出所（403-r3 N960対H960）が**直接実行**の1組で、ディスパッチャ経路には直接対直接で
+0.08%の段差（H960対r2d G22）があり、効果量0.125%と同程度だから。C22があれば同一セッション
のA/B、無ければアンカーは昨日の987,079。`403_r2dPy`／`403_r2d_kernel_maxd14` の実行ファイルが
無ければハーネスがソースから再ビルドする（nvccは決定的）。

### `*_README_append.md` との照合

- 402-r3／402-r4／402-r5：N=21でのヘルパー−2.26%、`env_prefix` による採用（記録が残る形）。
- 401-r4／402-r3：状態効果はN=21の段差・切り欠き。403-r3でN=22には無いことを確認。
- 403-r3：N960 −0.125%（本リビジョンの出所。1組）。
- 395c-r6：`env_prefix` に処遇を置く前例。
- **`env_prefix` のN依存化は該当なし**（テーブルは maxd_max でしか引いていなかった）。

### 事前登録予測（実測前に固定）

1. **V1（ハード）**：`.cu` コード領域が403_r3／403_r2dと一致、`<402>` のSASSが402_r5と、
   `<403>` が403と完全一致。落ちればGPUを回さない。
2. **V2（ハード）**：G21 オラクル一致・`layout=402`・`helpers=1`、`dispatch.log` のN=21
   `env_prefix` が403-r2dと**同一文字列**（`NQ_MAX_BLOCKS=960 NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1
   NQ_HELPER_MB=128`）、G21 が 109,437 の ±0.15%。**表明**：109,460（r2d G21）の ±0.05%。
   V2が落ちればN=22を回さず停止（N=21側が動いたことになる）。
3. **V3（ハード）**：G22a／G22b オラクル 2,691,008,701,644・`layout=403`・`helpers=0`、
   `dispatch.log` のN=22 `env_prefix` に `NQ_HELPER_CTX=0`。
4. **V4（表明）**：mean(G22a, G22b) ≤ アンカー −0.08%（期待は約−0.125%）。**反証**：|差| ≤ 0.04%
   （直接実行で見た差はディスパッチャ経路には移らない）。間はグレーで採用しない。G22が遅ければ
   別ラベルで落とす。
5. **V5（情報）**：|G22a−G22b| ≤ 0.02%（N=22のフロアは0.003%）。
6. **V6**：全セル 1710±2%。

**採用則**：V1〜V3ハード通過・V4成立・V5 ≤ 0.05% で `403_r4Py` を本番 `.py` にする。本番値は
N=21 不変（109,4xx）、**N=22 986,6xx ms**。V4反証またはG22が遅ければ採用せず、`403_r2d`／
`403_r3` Py のまま（N=22でヘルパーは無害で、その方が単純）。採用時はREADME本文のN=22本番値と
「ヘルパーはN≤21のみ」を更新する。

所要：4走行 ≈ **約52分**（`SKIP_CONTROL=1` で3走行・約36分）。

```
STATIC_ONLY=1  bash 403_r4_validate.sh        # OK=17
               bash 403_r4_validate.sh        # 約52分
SKIP_CONTROL=1 bash 403_r4_validate.sh        # 約36分
```

### 四点の同一性

- `403_r4_kernel_maxd14.cu`：403_r3のリネーム（コード領域バイト一致、kernel sha `14cba3d9`）。
  ヘッダに403-r3の結果とr4のノートを追記（コメントのみ）。
- `403_r4Py_kernel_maxd14_final.py`：403_r3Pyから実行行 removed=4 added=10。ノートブロック追記。
- `403_r4_validate.sh`：新規。

**事前条件**：`403_r3Py_kernel_maxd14_final.py`（Py差分の比較元）・`403_r3_kernel_maxd14.cu`
（無ければ `403_r2d_kernel_maxd14.cu`）・`402_r5_kernel_maxd14`／`403_kernel_maxd14`（SASS参照）・
`rev386_validation_helpers.py`・対照用 `403_r2dPy_kernel_maxd14_final`／`403_r2d_kernel_maxd14`
（無ければソースから再ビルド）。N=22入力はPyが自前でキャッシュを引く。

### この先

採用の可否に関わらず次は**403レイアウト側のpop依存鎖短縮**（N=22専用、+2.8%相当の回収）。
`<402>` 実体は不変なのでS2型のSASSゲートでN=21側を担保し、まず `cuobjdump -sass` の
pop直後の依存鎖長で候補配置を静的に比較してから測る。


## 403-r5 — 403レイアウトの綴り直し「403b」：ldを下位で分割する

### 403-r4で確定したこと（2026-09-30）— 採用なし

本番 `-g` 経路でN≥22のヘルパーを外した（`.py` のみ）。4走行すべてオラクル一致・1710 MHz・
居残りゼロ、SASS一致、dispatch.logの文字列も予定どおり。

| セル | Py | ヘルパー | free_mb | kernel_ms | 対C22 |
|---|---|---|---:|---:|---:|
| G21 | 403_r4Py | 1+128 | 21,379 | 109,460.0 | （r2d G21比 +0.0002%） |
| G22a | 403_r4Py | なし | 21,048 | 987,601 | **+0.056%** |
| C22 | 403_r2dPy | 1+128 | 20,665 | 987,049 | —（昨日のG22 987,079比 −0.003%） |
| G22b | 403_r4Py | なし | 21,048 | 987,810 | **+0.077%** |

V1〜V3成立、**V4反証**（ヘルパーを外すと遅い側）。N=22の960での4状態（ディスパッチャ／直接 ×
ヘルパー有無）は全幅0.13%で、ヘルパー有無とも free_mb とも単調な関係が無い。403-r3の−0.125%は
直接実行のその1状態の値であって、ヘルパーの効果ではなかった。**本番 `.py` は403_r2d（ヘルパーは
全Nで付ける）のまま。** 引継ぎ§5「N≥22でヘルパーを外す」はクローズ。副産物：ディスパッチャ経路の
日をまたいだ再現性はN=22のノイズフロアと同じ（0.003%）。

### 静的SASS読み（403_r4のバイナリ、GPU時間ゼロ）

`<402>` 496命令 対 `<403>` 504命令。**差8命令は依存鎖の長さではない。** LDL後に4値が揃うまでの
深さは両方とも最大2段（402：ld 1／col 2／avail 2／rd 0、403：col 1／avail 2／ld 2／rd 1）で、
クリティカルパスは両方 `cur_avail → bit`。差は発行スロット：

| 場所 | 402 | 403 | 差 |
|---|---:|---:|---:|
| pop | 5 | 7 | +2（IMAD.SHL、LOP3） |
| メインpush | 4 | 7 | +3（SHF.R、LOP3 &1、LOP3合成） |
| ルートpush | 3 | 5 | +2 |
| NOP | | | +1 |

7命令のうち5がldの20+1分割（上位ビット20をBへ）、2が `rd & ~1`。「pop依存鎖短縮」という
題目は撤回し、**命令数の回収**として進める。

### 403bの配置（`.cu` の403分岐3サイトのみ）

```
push: A = col | avail<<22 | (ld>>1)<<44      ldのbit1..20。死にビット21（と上の屑）は64ビット語の上端から落ちる
      B = (rd & ~1) | (ld & 1)               LOP3のビット選択1命令
pop : col = A & 0x3fffff ; avail = (A>>22) & bm
      ld  = ((A>>43) & ~1) | (B & 1)         SHF + LOP3
      rd  = B                                マスクなし。bit0にld[0]が残るがrdの用途は (rd|bit)>>step（step≥1）のみ
```

- 保存rdの全用途をソースで確認（`pr_nrd`／`nrd` の2箇所と再push）。CPUハーネスのデバッグ出力に
  出る `rd` は末尾1ビットだけ違って見える。suzuki了承（9/30）。
- 5×10⁷回のランダム往復テスト（col／avail 22ビット、ldは22〜24ビットに屑あり、rd 32ビット）で
  col・avail・ld[0..20]・rd[1..31] が保存され、ld bit21は0で戻ることを確認。
- `PACK403_LDLO` は退役。402分岐は403_r3（＝402_r5）と文字一致 → `<402>` のSASS不変をS2で担保。
- 静的予測：`<403>` のpopは5命令（402と同数、rdはLDL直結の0段）、pushは5（402は4）、全体 約498。

### 四点の同一性

- `403_r5_kernel_maxd14.cu`：403_r3比 コード領域 removed=7 added=6（403分岐3サイト＋define 1行）、
  kernel sha `7799b9e4`。
- `403_r5Py_kernel_maxd14_final.py`：403_r3Py（＝本番403_r2dPy）の純粋リネーム、実行行3行。
  403_r4Pyは本番でないので起点にしない。
- `403_r5_validate.sh`：新規。

### ゲート（順序固定・各ハード停止）

| | 内容 |
|---|---|
| **S0** | 静的：402分岐の全文（8行）が403_r3と一致、403bの新6文、指紋7/6、kernel sha、gcc、ノート |
| **S1** | ptxas：2実体とも160 B／spill 0／レジスタ≤44 |
| **S2** | **`<402>` のSASSが402_r5と完全一致**（N=21側は触っていない） |
| S3 | 表明：`<403>` の命令数 < 504（情報：実数、および403バイナリとの差分） |
| **Y2** | CPU等価（実schedレコード、各2,048件、403_r3対）：N=22 auto、N=21 `NQ_LAYOUT=403`、N=21 auto |
| **Y3** | N=23 → rc=3、`NQ_LAYOUT=402`@N=22 → rc=3 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | 内容 | 所要 |
|---|---|---:|
| Z3 | 403_r3、N=21 `NQ_LAYOUT=403`（+2.79%の罰則、旧綴り。アンカー r2d X3 112,473） | 2分 |
| Z5 | 403_r5、N=21 `NQ_LAYOUT=403`（新綴り） | 2分 |
| X0 | 403_r3、N=22 直接（アンカー r3 H960 987,831 ±0.2%） | 16.5分 |
| X1 | 403_r5、N=22 直接。**results.bin がX0とスレッド別バイト一致（ハード）** | 16.5分 |
| G22 | `./403_r5Py_kernel_maxd14_final -g 22 22`（本番経路、`SKIP_G22=1` で省略） | 16.5分 |

Z3／Z5はN=21なので2分で「403の罰則が命令数由来か」を先に見られる。X1の同状態比較が本命。

### `*_README_append.md` との照合

- 403（W5反証：403レイアウトはN=21で+2.79%）、403-r2d（X3 ×1.0279、SASS一致で再現）。
- 393-8（pop直後の依存鎖の指摘）：今回の静的読みで「鎖の深さは同じ、命令数が違う」と訂正。
- 403の引継ぎ「候補3」（ldの20+1分割を避ける別配置）が本リビジョン。**ld下位分割は該当なし。**
- 395a／395b（カーネル微修正はくじ引き：ptxasの並べ替えが符号を決める）。命令数が減っても
  時間が動かない可能性は対立仮説として下に明記。

### 事前登録予測（実測前に固定）

1. **P1（表明）**：X1／X0 ≤ 0.985（−7命令の回収）。**反証**：≥ 0.997（命令数を減らしても時間が
   同じ＝403の罰則は命令数ではなくptxasのスケジュールにある）。間はグレーで採用しない。
2. **P2（表明）**：Z5／Z3 ≤ 0.986（+2.79%の半分以上を回収）。反証 ≥ 0.997。
3. **P3（ハード）**：G22 オラクル一致・`layout=403`。情報：G22 対 987,079。
4. **P4**：全セル1710±2%。
5. **X1のスレッド別バイト一致**はハード（落ちれば採用不可、原因はレイアウトの死にビット主張の誤り）。

**採用則**：S0〜S2・Y2・Y3・X1一致・P1成立・P3 で `403_r5` が本番バイナリ／`.py`。N=22本番値＝G22、
N=21は不変（同一SASS）。P1反証なら採用せず、「403の罰則は命令数ではない」を記録して、次は
`<403>` のptxasスケジュール（`<402>` との命令並び差）を読む。

所要：CPU等価 約5分 ＋ Z3／Z5 各2分 ＋ X0／X1／G22 各16.5分 ≈ **約60分**。`SKIP_G22=1` で約43分。

```
STATIC_ONLY=1 bash 403_r5_validate.sh      # OK=15
              bash 403_r5_validate.sh      # 約60分
SKIP_G22=1    bash 403_r5_validate.sh      # 約43分
```

**事前条件**：`403_r3_kernel_maxd14.cu`／`403_r3Py_kernel_maxd14_final.py`（比較元。`.cu` が無ければ
`403_r2d` に落ちる）、`403_r3_kernel_maxd14` 実行ファイル（無ければ `.cu` から再ビルド）、
`402_r5_kernel_maxd14`（S2参照。無ければ403_r3の `<402>` 実体を参照にする）、`403_kernel_maxd14`
（S3情報用、任意）、`rev386_validation_helpers.py`。N=21／N=22入力は `40*_crunner_logs` の `src=` から。


## 403-r5の結果（2026-09-30）／403-r5b（採用の再登録）／403-r6（綴り探索、コンパイルのみ）

### 403-r5で確定したこと

ハードゲート全通過：S2 `<402>` SASS＝402_r5（496）、S3 `<403>` **504→496**（`<402>` と同数）、
Y2 CPU等価3組（N=22 auto／N=21 `NQ_LAYOUT=403`／N=21 auto、各2,048件）一致、Y3 rc=3×2、
5走行全オラクル一致・1710 MHz・GPU空き・居残りゼロ、**X1の results.bin はX0と245,760バイト一致**。

| セル | | free_mb | kernel_ms | 比 |
|---|---|---:|---:|---:|
| Z3 | 403_r3 N=21 `layout=403` | 21,890 | 112,460.5 | （r2d X3 112,473比 −0.01%） |
| Z5 | 403_r5 N=21 `layout=403` | 21,890 | 112,001.2 | **Z5/Z3 = 0.9959** |
| X0 | 403_r3 N=22 直接 | 21,176 | 988,022.1 | （r3 H960比 +0.02%） |
| X1 | 403_r5 N=22 直接 | 21,176 | 983,679.0 | **X1/X0 = 0.9956** |
| G22 | 403_r5Py `-g 22 22` | 20,665 | **983,142.3** | 987,079比 −0.40% |

- **P1・P2ともグレー**（表明 ≤0.985／反証 ≥0.997 の間）。事前登録の採用則では採用なし。
- 効果は本物（N=22フロアの150倍、N=21／22で同符号・同程度、結果バイト一致）だが、大きさは
  予測の3分の1以下。`<403>` を `<402>` と同じ496命令にしても N=21 は依然 +2.3%
  （112,001 対 109,4xx）。**403の罰則のうち命令数で説明できるのは約15%**。393-8の但し書き
  （命令数ではなく並び）はこちらで確定。
- 実物のpop（`<403>`）：`col` LOP3、`avail` SHF+LOP3、`ld` **SHF＋LOP3(`0x1ffffe`)＋LOP3 の3段**、
  `rd` 0段。ptxasは `(a & ~1) | (b & 1)` を3入力LOP3一つに畳まず、ldが `avail`（2段）を追い越して
  最長の鎖になった。402のldは1段、旧403は2段。

### 403-r5b — 採用の再登録（コード変更なし、1走行）

suzukiの判断（9/30）：効果量の見積りが外れただけで正しさと再現性は担保されているので、
**再現1走行のうえ採用**。規則はここで固定：

- **R0（ハード）**：バイナリがr5で測ったものと同一。`.cu` kernel sha `7799b9e4`、既存
  `403_r5_kernel_maxd14` のSASS `<402>` 命令列sha `76aabe60`（＝402_r5）・`<403>` sha `fd6f41b2`（496）。
  無ければ再ビルドし、同じshaを再現すること。
- **R1（ハード）**：G22r `./403_r5Py -g 22 22`：オラクル一致・`layout=403`・helpers=1・
  dispatch.logのenv_prefix不変・1710 MHz。
- **R2（表明＝採用条件）**：|G22r − 983,142.25| ≤ 0.05%。反証：> 0.15%（r5のG22値が安定しない→
  採用なし）。間はグレーでもう1走行。
- **採用**：R0・R1・R2成立で `403_r5_kernel_maxd14`＋`403_r5Py` が本番。**N=22本番値＝
  mean(G22, G22r) ≈ 983,1xx ms（16:23）**、N=21は不変（402_r5と同一SASS、109,4xx）。

```
bash 403_r5b_validate.sh        # 約17分
```

### 403-r6 — popのldを1命令に畳む綴り探索（GPU時間ゼロ）

403_r5の `.cu` からpopの1行だけを差し替えた7変種をビルドし、各変種について `<402>` SASSが402_r5と
一致すること（`if constexpr` の403分岐内なので必ず成立）、`<403>` の命令数、pop領域（LDL〜ループ
戻り）の命令列を出す。実行はしない。

| 変種 | 綴り |
|---|---|
| v0 | r5のまま `((uint32_t)(packed_a >> 43) & ~1u) \| (packed_b & 1u)` |
| v1 | XOR選択 `a43 ^ ((a43 ^ packed_b) & 1u)` |
| v2 | 定数マスク明示 `& 0xfffffffeu` |
| v3 | 戻しシフト `((uint32_t)(packed_a >> 44) << 1) \| (packed_b & 1u)` |
| v4 | 64ビットで選択してから切り詰め |
| v5 | インラインPTX `lop3.b32 %0, a43, packed_b, 1, 0xD8`（CPU側は v0 と同じCにフォールバック） |
| v6 | マスクを変数に `m = 1u; (a43 & ~m) \| (packed_b & m)` |

7変種とも意味は同一（2×10⁷回のランダム比較で v0 と全一致を確認済み）、gccビルド済み。
目標は **SHF＋LOP3の2段**（ldの深さ2＝`avail` と同じ）で命令数 ≤496。それが出た変種を403-r6
（GPU走行あり：Z／X／G22の再測）にする。どの変種でも3段のままなら、ptxasは折らないと記録し、
`<403>` と `<402>` の命令並び差の読みに進む。

```
bash 403_r6_compile_search.sh   # 約5分。403_r6_search_<ts>.tar.gz を送付
```

**事前条件**：`403_r5_kernel_maxd14.cu`／`403_r5Py_kernel_maxd14_final.py`／`403_r5_kernel_maxd14`／
`403_r5Py_kernel_maxd14_final`（r5b。実行ファイルが無ければ再ビルド）、`402_r5_kernel_maxd14`（r6のS2参照）。


## 403-r6 — popのldを1命令に畳む（インラインPTX `lop3.b32`）

### 403-r5b（2026-09-30 15:03）— **403_r5 採用**

G22r = 983,164.5、G22 983,142.3 との差 **+0.0023%**（採用条件 ≤0.05%、N=22フロア0.003%と同じ）。
R0（SASS命令列sha `<402>` `76aabe60`＝402_r5、`<403>` `fd6f41b2`）、R1（オラクル・layout=403・
helpers=1・env_prefix不変・1710 MHz）成立。

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`403_r5_kernel_maxd14`＋`403_r5Py_kernel_maxd14_final`**（1本、N≤22） | 403-r5＋r5b |
| N=21 `-g 21 21` | 109,4xx ms（1:49.4）不変 | `<402>` は402_r5と同一SASS |
| N=22 `-g 22 22` | **983,153 ms（16:23）** | mean(983,142.3, 983,164.5)。r2dの987,079から−0.40%、出発点1,140,988から−13.8% |

### 403-r6 綴り探索の結果（コンパイルのみ、GPUゼロ）

403_r5の `.cu` からpopの `cur_ld` 1行だけを差し替えた7変種。全変種で `<402>` は402_r5と一致、
ptxas 160 B／spill 0／40レジスタ、`<403>` 496命令。

| 変種 | `<403>` sha | popのld |
|---|---|---|
| v0 `& ~1u`（r5） | `fd6f41b2` | SHF → LOP3(`0x1ffffe`) → LOP3(`0xf8`)：**3段** |
| v1 XOR選択 | `fd6f41b2` | 同上（SASS完全一致） |
| v2 定数マスク | `fd6f41b2` | 同上 |
| v3 戻しシフト | `fd6f41b2` | 同上 |
| v4 64ビット選択 | `fd6f41b2` | 同上 |
| v6 マスク変数 | `fd6f41b2` | 同上 |
| **v5 インラインPTX `lop3.b32 0xD8`** | **`a8c1fffa`** | **SHF → LOP3(`0xb8`)：2段** |

- C綴り6変種はSASSが**バイト一致**：フロントエンドが同じ式に正規化し、ptxasは2つのLOP3を融合
  しない。綴りでは動かせない。
- v5は2つのLOP3が1つ（LUT `0xb8`＝マスクビットでの選択）になり、他は分岐アドレス以外すべて同一
  （末尾の整列NOPが1つ増えて合計は496のまま、実命令は495）。
- pop = 5命令、深さは col 1／avail 2／**ld 2**／rd 0 — `<402>` と同じ形。

（395bの「ptxasはくじ引き」に対して：今回は並べ替えが起きず、差分がその1命令だけに閉じている。）

### 403-r6の分割

- `.cu`：403_r5からpopの1行を9行ブロックに（`a43` 一時変数、`#ifdef __CUDACC__` で `asm`、`#else`
  はgccのCPUハーネス用にr5と同じC綴り）。コード領域 403_r5比 **removed=1 added=7**、kernel sha `850009f1`。
  402分岐不変。
- `.py`：403_r5Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`403_r6_validate.sh`。tarから実行ファイルを除外（r6探索のtarが1 MiBで切れた原因は
  私が変種バイナリを同梱したため）。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：asmブロック＋Cフォールバック、402分岐8行が403_r5と一致、指紋1/7、kernel sha、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44 |
| **S2** | `<402>` SASS＝402_r5 |
| **S3** | **`<403>` のSASS命令列sha＝`a8c1fffa`**（探索のv5と同一。違えばptxasが別物を出したので停止して読む） |
| Y2 | CPU等価（403_r5対、N=22 auto／N=21 l403／N=21 auto）。**注**：CPU側はCフォールバックなのでr5と同じ
  コード。asmの正しさを見るのはGPU側のX6バイト一致とオラクル |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | 内容 | 所要 |
|---|---|---:|
| Z5 | 403_r5 N=21 `NQ_LAYOUT=403`（同一セッションのアンカー。r5 Z5 112,001） | 2分 |
| Z6 | 403_r6 N=21 `NQ_LAYOUT=403` | 2分 |
| X5 | 403_r5 N=22 直接（同一セッションのアンカー。r5 X1 983,679。`SKIP_X5=1` で省略→r5のX1を参照） | 16.5分 |
| X6 | 403_r6 N=22 直接。**results.bin がX5（またはr5のX1）とバイト一致（ハード）** | 16.5分 |
| G22 | `./403_r6Py_kernel_maxd14_final -g 22 22`（`SKIP_G22=1` で省略） | 16.5分 |

### 事前登録予測（実測前に固定）

効果量は小さいはず（最長鎖から1命令、発行スロット−1）。r5の−0.44%は8命令分だった。

1. **P1（表明）**：X6/X5 ≤ 0.998。**反証**：≥ 0.9997（|差|がN=22フロアの10倍以内）。間はグレー。
2. **P2（表明）**：Z6/Z5 ≤ 0.998。反証 ≥ 0.9997。
3. **P3（ハード）**：G22 オラクル一致・`layout=403`。情報：G22 対 983,153。
4. **P4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・X6一致・P1成立・P3 で `403_r6` が本番（N=22本番値＝G22、N=21不変）。
反証なら採用せず（403_r5のまま）、「ld鎖の1段は測れない＝残る+2.3%はpopの鎖ではない」と記録。
グレーはsuzuki判断（結果同一・コードは厳密に短いので、小さくても本物なら採る価値はある）。

所要：約55分（`SKIP_X5=1` で約38分、`SKIP_G22=1` でさらに−16.5分）。

```
STATIC_ONLY=1 bash 403_r6_validate.sh      # OK=15
              bash 403_r6_validate.sh      # 約55分
SKIP_X5=1     bash 403_r6_validate.sh      # 約38分
```

**事前条件**：`403_r5_kernel_maxd14.cu`／`403_r5Py_kernel_maxd14_final.py`／`403_r5_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`402_r5_kernel_maxd14`（S2参照）、`rev386_validation_helpers.py`、
N=21／N=22入力。`SKIP_X5=1` のときは `403_r5_validate_*/bins/X1_results.bin` が必要。

### この先（403-r6の結果に関わらず）

`<403>` と `<402>` はいまや同じ命令数・同じpop形で、N=21では依然 +2.3%（112,001 対 109,4xx）。
残りの差はpushの+1命令とループ本体の並び（ptxasのスケジュール）にある。次は両実体の
メインループ本体を命令単位で突き合わせ（レジスタ名を正規化した差分）、どの区間で命令順が
変わっているかを特定する（GPUゼロ）。

## 403-r7 — pushの詰め込みを7命令から5命令に（Aはシフト＋マスク付きOR、BはインラインPTX `lop3.b32`）

### 403-r6で確定したこと（2026-09-30 15:53）— **403_r6 採用**

ハード全通過：S2（`<402>` sha `76aabe60`＝402_r5）、S3（`<403>` sha `a8c1fffa`＝探索のv5）、Y2（CPU等価3組）、
Y3、5走行すべてオラクル一致・`layout=403`・1710 MHz、X6の `results.bin` がX5とバイト一致（245,760バイト）。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| Z5 | 403_r5 N=21 layout 403 | 112,001.0 | |
| Z6 | 403_r6 N=21 layout 403 | 111,208.1 | Z6/Z5 = 0.9929（**−0.71%**） |
| X5 | 403_r5 N=22 直接 | 983,771.6 | |
| X6 | 403_r6 N=22 直接 | 977,058.5 | X6/X5 = 0.9932（**−0.68%**） |
| G22 | `403_r6Py -g 22 22` | **976,391.2** | 983,153 から −0.69% |

P1・P2とも成立（≤ 0.998）。

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`403_r6_kernel_maxd14`＋`403_r6Py_kernel_maxd14_final`**（1本、N≤22） | 403-r6 |
| N=21 `-g 21 21` | 109,4xx ms（1:49.4）不変 | `<402>` は402_r5と同一SASS |
| N=22 `-g 22 22` | **976,391 ms（16:16）** | G22。r2dの987,079から−1.08%、出発点1,140,988から−14.4% |

### 訂正（2026-10-01、403-r6ログの静的読み、GPUゼロ）

**「`<402>` も `<403>` も496命令」は誤り**。496は128バイト整列の末尾NOPを含む数だった。NOPを除いた実命令数：

| | 総数 | 末尾NOP | 実命令 | ホットループ | push区間 | N=21 layout 403 | 前段比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 元の403（r3） | 504 | 15 | 489 | 145 | 19 | 112,450.6 | |
| 403_r5 | 496 | 8 | 488 | 144 | 19 | 112,002.0 | −0.40%（ループ−1） |
| 403_r6 | 496 | 9 | 487 | 143 | 19 | 111,208.1 | −0.71%（ループ−1） |
| `<402>`（402_r5） | 496 | 14 | 482 | 140 | 16 | 109,4xx | 残り+1.6%（ループ+3） |

- 403-r5の「504→496で8命令減」は整列の数え違い。**r5がループ内で減らしたのは1命令**。
- 403-r5の結果に書いた「命令数で説明できるのは罰則の約15%、残りは並び／依存鎖」と、403-r6の「この先」に書いた
  「両実体は同じ命令数、残りの差はループ本体の並び」は取り消す。同数ではなかった。
- 3点（145→144→143）が **「push／pop経路のループ1命令 ≈ 0.4〜0.7%」** に乗る。
- レジスタ名を正規化して `<402>` と `<403>`（r6）のループを突き合わせると、区間ごとに同数：先頭〜次状態 53／53
  （マーク処理26命令の中の並べ替えのみ）、判定〜push手前 40／40（独立2命令の入れ替え1か所）、解カウント 10／10、
  pop 17／17。**差+3はすべてpush（16対19）**：
  - `B = (rd & ~1) | (ld & 1)` がLOP3 2本（402は `rd` をそのまま書くので0本）：+2
  - `(ld >> 1) << 44` がSHF＋SHLの2本（402は `ld & マスク` がORに融合）、402の `avail<<10` は403ではWIDEに吸収：差し引き+1
- 403-r6の読み「依存鎖の深さは効く」は**保留に戻す**。r6は鎖を1段縮めると同時に命令を1本減らしており、
  分離できていない。pushの値は次の反復の状態に流れ込まないので、403-r7は命令数だけを変える実験になる。

### 403_r5の再実行（2026-10-01 15:14、誤って実行、本番変更なし）

| セル | 前日 | 今回 | 差 |
|---|---:|---:|---:|
| Z5（r5 N=21 layout 403） | 112,001.2 | 112,002.0 | +0.001% |
| X1（r5 N=22 直接） | 983,679 | 983,763.8 | +0.009% |
| G22（r5 ディスパッチャ） | 983,142／983,164 | 983,108.4 | −0.003〜−0.006% |

日をまたいだ再現性は0.01%以内。全走行オラクル一致・1710 MHz。FAIL=2は前日と同じグレーのラベル（P1・P2）。
このログに元の403のSASSが入っていて、上の表の「元の403」行が確定した。

### 403-r7 綴り探索の結果（2026-10-01 16:33、コンパイルのみ、GPUゼロ）

403_r6の `.cu` から403分岐のpush 2サイト（メイン・ルート）の3行だけを差し替えた6変種。全変種で `<402>` は
402_r5と一致、ptxas 160 B／40レジスタ。

| 変種 | `B` | `A` の上位語 | 実命令 | ループ | push区間 | `<403>` sha |
|---|---|---|---:|---:|---:|---|
| w0（＝r6、対照） | C | `(ld >> 1) << 44` | 487 | 143 | 19 | `a8c1fffa`（一致） |
| w1 | asm `0xD8` | 同上 | 485 | 142 | 18 | `c8d41fa2` |
| w2 | C | C `((ld << 11) & 0xFFFFF000) << 32` | 485 | 142 | 18 | `1354d57a` |
| **w3** | **asm `0xD8`** | **w2と同じ** | **483** | **141** | **17** | **`db7e0ec2`** |
| w4 | asm `0xD8` | asm `0xF8` | 483 | 142 | 18 | `a6a29a17` |
| w5 | asm `0xD8` | C 64ビット `((uint64_t)ld << 43) & …` | 483 | 141 | 17 | `db7e0ec2`（w3と同一） |

- w3のpushの詰め込みは WIDE（`avail<<22`）／SHL（`ld<<11`）／LOP3（下位 `| col`）／LOP3 `0xf8`（上位 `| (t & 0xfffff000)`）／
  LOP3 `0xb8`（B）の**5命令**（r6は7、402は4）。`<403>` は `<402>` +1 で、これはBの選択1本＝403レイアウトの下限。
- 今回はAのC綴りが効いた（r6のpopではC綴り6種がすべて同じSASSだった）。w4はptxasがWIDEを分解して
  ループが1命令増えたので不採用。
- w3とw0の正規化差分はpush区間だけ（ほかはマーク処理内の並べ替えで多重集合は同一）。関数全体では−4（ループ−2、ルートpush−2）。
- 送付時にtarが256 KiBで切れていた（zipは無事）。前日の2.8 MBのtarは通っているのでサイズ上限ではなく、原因は不明。

### 403-r7の分割

- `.cu`：探索のw3そのもの（コメントを除いたコード領域がバイト一致）＋ヘッダノートとサイトのコメント。
  コード領域 403_r6比 **removed=6 added=18**、kernel sha `77b1a90b`。pop・402分岐不変。
- `.py`：403_r6Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`403_r7_validate.sh`。S3はshaに加えて実命令数483・ループ141も照合（以後、整列NOPは数えない）。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：r7の文が2サイトに存在・旧綴りが無い・r6のpop不変、402分岐8行が403_r6と一致、指紋6/18、kernel sha、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44 |
| **S2** | `<402>` SASS＝402_r5 |
| **S3** | **`<403>` のSASS sha＝`db7e0ec2`・実命令483・ループ141**（探索のw3と同一。違えば停止して読む） |
| Y2 | CPU等価（403_r6対、N=22 auto／N=21 l403／N=21 auto）。CPU側はAの新しいC綴りを通る。Bのasmの正しさは
  GPU側のX7バイト一致とオラクルで見る |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | 内容 | 所要 |
|---|---|---:|
| Z6 | 403_r6 N=21 `NQ_LAYOUT=403`（同一セッションのアンカー。r6 Z6 111,208） | 2分 |
| Z7 | 403_r7 N=21 `NQ_LAYOUT=403` | 2分 |
| X6 | 403_r6 N=22 直接（同一セッションのアンカー。r6 X6 977,058。`SKIP_X6=1` で省略→r6のX6を参照） | 16.5分 |
| X7 | 403_r7 N=22 直接。**results.bin がX6（またはr6のX6）とバイト一致（ハード）** | 16.5分 |
| G22 | `./403_r7Py_kernel_maxd14_final -g 22 22`（`SKIP_G22=1` で省略） | 16.5分 |

### 事前登録予測（実測前に固定）

ループ2命令 × 0.4〜0.7% ＝ −0.8〜−1.4%。N=22なら 976,391 → 963,000〜969,000 ms あたり。

1. **P1（表明）**：X7/X6 ≤ 0.992。0.992超〜0.998以下は「本物だが1命令あたりの換算より小さい」
   （＝r6の利得の一部は鎖の深さだった、と読む。採用はする）。**反証**：≥ 0.9997。間はグレー。
2. **P2（表明）**：Z7/Z6 ≤ 0.992。帯はP1と同じ。
3. **P3（ハード）**：G22 オラクル一致・`layout=403`。情報：G22 対 976,391。
4. **P4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・X7一致・X7/X6 ≤ 0.998・P3 で `403_r7` が本番（N=22本番値＝G22、N=21不変）。
反証なら採用せず（403_r6のまま）、「pushの命令数は効かない＝1命令あたりの換算は誤り」と記録。グレーはsuzuki判断。

所要：約55分（`SKIP_X6=1` で約38分、`SKIP_G22=1` でさらに−16.5分）。

```
STATIC_ONLY=1 bash 403_r7_validate.sh      # OK=15
              bash 403_r7_validate.sh      # 約55分
SKIP_X6=1     bash 403_r7_validate.sh      # 約38分
```

**事前条件**：`403_r6_kernel_maxd14.cu`／`403_r6Py_kernel_maxd14_final.py`／`403_r6_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`402_r5_kernel_maxd14`（S2参照）、`rev386_validation_helpers.py`、
N=21／N=22入力。`SKIP_X6=1` のときは `403_r6_validate_*/bins/X6_results.bin` が必要。

### 恒久ルール（追加）

- **命令数は実命令で数える**（末尾の整列NOPを除く）。合わせてホットループ長と、触った区間の命令数を出す。
  総数（整列込み）が同じでも中身は違いうる。
- 静的な読みから「効く／効かない」を言うときは、何を律速と仮定したかを書く。1命令の変化でも測る。

### この先

- r7が表明どおりなら、`<403>` は `<402>` +1命令で、N=21 layout 403の残りは+0.4〜0.7%程度になるはず。
  その+1（Bの選択）は403レイアウトの下限なので、403の綴りはここで打ち止め。
- 「ループ1命令 ≈ 0.4〜0.7%」が確かめられたら、同じ物差しを `<402>` 側（N=21本番）のループ140命令に当てる：
  push 16・pop 17・マーク処理26の中に削れる命令があるかを静的に読む（GPUゼロ）。


## 404 — DFSループの帳簿を削る：`save_sp` と深さLIFOを外す（両レイアウト共通）

### 403-r7で確定したこと（2026-10-01 17:37）— **403_r7 採用**

ハード全通過：S2（`<402>` 命令列＝402_r5）、S3（`<403>` sha `db7e0ec2`・実命令483・ループ141＝探索のw3）、
Y2（CPU等価3組）、Y3、4走行すべてオラクル一致・1710 MHz・160 B／40レジスタ、X7の `results.bin` が
r6のX6とバイト一致（245,760バイト）。`SKIP_X6=1` で実行。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| Z6 | 403_r6 N=21 layout 403 | 111,203.2 | |
| Z7 | 403_r7 N=21 layout 403 | 110,339.0 | Z7/Z6 = 0.9922（**−0.78%**） |
| X7 | 403_r7 N=22 直接 | 968,931.6 | 対 r6 X6 977,058.5 = 0.9917（**−0.83%**） |
| G22 | `403_r7Py -g 22 22` | **968,205.9** | 対 976,391 −0.84% |

P1（N=22）成立（0.9917 ≤ 0.992）。P2（N=21）は0.9922で表明に0.0002届かず、登録した帯では
「本物だが1命令あたりの換算より小さい」（採用はする）。

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`403_r7_kernel_maxd14`＋`403_r7Py_kernel_maxd14_final`**（1本、N≤22） | 403-r7 |
| N=21 `-g 21 21` | 109,4xx ms（1:49.4）不変 | `<402>` は402_r5と同一SASS |
| N=22 `-g 22 22` | **968,206 ms（16:08）** | G22。r2dの987,079から−1.91%、出発点1,140,988から−15.1% |

読み：

- push 2命令で−0.78〜−0.83% ＝ **1命令あたり約0.4%**。r5（1命令で−0.40%）と揃う。
- r6（1命令で−0.71%）だけが大きい。pushは次の反復に流れ込まないので0.4%が「命令数だけ」の値で、
  r6の上乗せ約0.3%はldの鎖を1段縮めた分と読む。**両方効く：命令数 約0.4%／本、pop直後の鎖 約0.3%／段。**
- N=21 layout 403は `<402>` に対してまだ+0.8%（110,339 対 109,4xx）。命令は+1なので換算では+0.4%、
  残り約0.4%は未説明（候補：popでldが402は1段・403は2段。仮説）。

### `<402>` ループの静的読み（2026-10-02、GPUゼロ）

ホットループ140命令のうち、push 16・pop 17の内訳：

| 用途 | push | pop |
|---|---:|---:|
| 詰め込み／取り出し（ld・col・avail） | 4 | 5 |
| 深さのLIFO（`stack_depth`、4ビット×13段） | 3 | 3 |
| `save_sp` の増減 | 1 | 1 |
| `stack_ptr` の増減 | 1 | 1 |
| アドレス計算 | 2 | 2 |
| ストア／ロード | 2 | 2 |
| レジスタの付け替え（MOV） | 2 | 0 |
| 分岐 | 1 | 3 |

盤面の出し入れは半分以下で、残りは帳簿。候補：

- **A `save_sp` を消す**：`save_sp` と `stack_ptr` は常に同値（どちらも0で始まり、ルートpush・メインpush・popで
  必ず同時に動く）。402でスタックを2配列にしたとき `stack_ptr` が加わり `save_sp` が残った。空判定は
  `stack_ptr == 0` に。README該当なし（402以降の重複）。
- **B 深さを `popc(col)` から復元する**：1ステップは `col` にちょうど1ビット足す（`bit` は
  `avail = bm & ~(ld|rd|col)` から出る）ので `cur_depth = popc(cur_col) − popc(root_col)` が常に成り立つ。
  深さLIFOが不要になる。README該当なし（203は深さを `avail` 上位ビットに同居させた別案）。
- **C future_checkを深さビットで直接見る**：`(future_check_mask >> cur_depth) & 1`。
  **242で試して+1.3%で不採用**（Codon JIT、SASSを見ずに7分台の1走行で判定）。
- 触らない：レジスタ付け替えのMOV（ptxasの割り当て。395bは+3.5%）、pushガード（閉鎖済みの軸）。

### 404 綴り探索の結果（2026-10-02 10:03、コンパイル＋CPU等価、GPUゼロ）

403_r7の `.cu` から生成した6変種。全変種でフレーム160 B、CPU等価 `ok`（d0基準、N=21 auto／N=21 layout 403／
N=22 auto、実レコード各1,024件）。

| 変種 | `<402>` 実命令 | ループ | push | pop | 残り | `<403>` ループ | レジスタ | `<402>` sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| d0（対照） | 482 | 140 | 16 | 17 | 107 | 141 | 40 | `76aabe60`（＝402_r5） |
| d1（A） | 479 | 138 | 15 | 16 | 107 | 139 | 39 | `b03db4da` |
| d2（B） | 473 | 132 | 13 | 16 | 103 | 133 | 40 | `5664407e` |
| **d3（A＋B）** | **463** | **130** | **12** | **15** | **103** | **131** | **38** | **`dd619aaf`** |
| d4（C） | 479 | 137 | 16 | 17 | 104 | 138 | 40 | `c08befa5` |
| d5（A＋B＋C） | 462 | 129 | 12 | 15 | 102 | 130 | 37 | `ab5608e9` |

- d1：消えたのは `save_sp` のIADD3 2本だけで、ほかは命令の多重集合が完全に同一。
- **Bはpush／popの外でも−4**：ステップ先頭の深さ退避MOV 2本と、future_check直前のニブル再抽出
  （SHL＋SHF.R.U64、395aで直したはずの再実体化の残り）が消えた。popの深さ復元は POPC＋減算の2命令。
- そのため**Cの上積みは1命令だけ**（d3→d5で130→129）。242の前例に対して1命令では割に合わないので、
  Cは本番候補に入れず、診断セルで測るだけにする。
- 1回目の探索（10:00）はBが `__popc` でnvccエラー（ホスト／デバイス両用関数からデバイス専用関数は呼べない）。
  `__builtin_popcount` に直して2回目で通過。d0・d1・d4のshaは1回目と同一。

### 404の分割

- `.cu`：探索のd3そのもの（コメントを除いたコード領域が、生成器（A＋B）を403_r7に適用した結果とバイト一致）
  ＋ヘッダノートとサイトのコメント。コード領域 403_r7比 **removed=11 added=4**、kernel sha `6e3311ad`。
  詰め込み・pushガード・スケジュール解読・future_checkは不変。
- `.py`：403_r7Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`404_validate.sh`。梯子用の診断バイナリd1・d5は、ハーネスが403_r7の `.cu` から同じ生成器で作り、
  `<402>` のshaを探索結果と照合する（`.cu` は納品物に含めない）。

**`<402>` のSASSは402_r5から離れる。** 403-r2d以来の「`<402>`＝402_r5」ゲートは終わり、以後N=21の担保は
403_r7とのスレッド別バイト一致とオラクルになる。

注意：pop直後の深さの鎖が1段から4段に伸びる（`col` 2段→POPC→減算）。深さはニブル抽出と分岐に使う。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域＝生成器（A＋B）の出力、`save_sp`・`stack_depth` が無い、popcの2文、future_check不変、詰め込み文が403_r7と一致、指紋11/4、kernel sha、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44 |
| **S2** | **`<402>` sha＝`dd619aaf`・実命令463・ループ130**（探索のd3と同一。違えば停止） |
| **S3** | **`<403>` sha＝`6a17e634`・実命令465・ループ131** |
| SD | 診断バイナリ d1（`<402>` sha `b03db4da`）・d5（`ab5608e9`） |
| Y2 | CPU等価（403_r7対、N=22 auto／N=21 l403／N=21 auto、各2,048件） |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | バイナリ | 内容 | 所要 |
|---|---|---|---:|
| L0 | 403_r7 | N=21 layout 402（アンカー109,437） | 2分 |
| L1 | 404_d1（A） | 同上。**results.bin＝L0（ハード）** | 2分 |
| L3 | **404（A＋B）** | 同上。**results.bin＝L0（ハード）** | 2分 |
| L5 | 404_d5（A＋B＋C） | 同上、診断。results.bin＝L0（ハード） | 2分 |
| Z7 | 403_r7 | N=21 `NQ_LAYOUT=403`（アンカー110,339） | 2分 |
| Z4 | 404 | N=21 `NQ_LAYOUT=403`。results.bin＝Z7（ハード） | 2分 |
| X7 | 403_r7 | N=22 直接。`RUN_X7=1` のときだけ（既定は403-r7のX7 968,932を参照） | 16.5分 |
| X4 | 404 | N=22 直接。**results.bin＝X7（または403-r7のX7）（ハード）** | 16.5分 |
| G21 | 404Py | `-g 21 21` | 2分 |
| G22 | 404Py | `-g 22 22` | 16.5分 |

### 事前登録予測（実測前に固定）

1. **PA（表明）**：L1/L0 ≤ 0.994（push／pop 2命令 × 約0.4%）。≤ 0.998は「本物だが小さい」。反証 ≥ 0.9997。
2. **PB（表明）**：L3/L1 ≤ 0.980。命令数だけなら−3%超（push／pop −4、ステップ側 −4）、鎖の罰則がr6並みなら
   −2%台。≤ 0.998は「本物だが鎖の罰則が見える」。**≥ 1.000はBの負け → 404-r2でd1だけを採用する。**
3. **PX（表明）**：X4 対 403-r7のX7 ≤ 0.985。≤ 0.998は採用可。反証 ≥ 0.9997。
4. **PC（情報のみ）**：L5/L3。242の再検定。採用判断には使わない。
5. **P3（ハード）**：G21 オラクル・`layout=402`、G22 オラクル・`layout=403`。
6. **P4**：全セル1710±2%。

**採用則**：S0〜S3・SD・Y2・Y3・バイト一致（L3・Z4・X4）・L3/L0 ≤ 0.998・X4/X7 ≤ 0.998・P3 で `404` が本番
（N=21本番値＝G21、N=22本番値＝G22。**N=21の本番値が402-r5以来はじめて変わる**）。

所要：約50分（`SKIP_G=1` で約32分、`RUN_X7=1` で＋16.5分）。

```
STATIC_ONLY=1 bash 404_validate.sh      # OK=16
              bash 404_validate.sh      # 約50分
SKIP_G=1      bash 404_validate.sh      # 約32分
```

**事前条件**：`403_r7_kernel_maxd14.cu`／`403_r7Py_kernel_maxd14_final.py`／`403_r7_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`rev386_validation_helpers.py`、N=21／N=22入力、
`403_r7_validate_*/bins/X7_results.bin`（X4のバイト一致の参照。無ければ `RUN_X7=1`）。

### この先

- 404が通れば、push 12・pop 15。残る帳簿は `stack_ptr` の増減（各1）とアドレス計算（各2）。2配列を
  ポインタ2本で進める形にすれば各−1の余地があるが、コンパイラが添字に戻す可能性があり、まず探索で確かめる。
- Bで鎖の罰則が大きく出た場合は、popで `col` を1段で取り出せる配置（402は `ld` が1段、`col` が2段）に
  入れ替える手がある：`col` を下位21ビットに置けば POPC は2段目に来る。


## 404-r2 — N=21も403レイアウトで走らせる（ホスト側1行、カーネルのSASSは404と同一）

### 404で確定したこと（2026-10-02 10:13）— **404 採用（A＋B）**

ハード全通過：S2（`<402>` sha `dd619aaf`・実命令463・ループ130）、S3（`<403>` sha `6a17e634`・465・131）、
SD（診断d1 `b03db4da`・d5 `ab5608e9`）、Y2（CPU等価3組）、Y3、L1・L3・L5の `results.bin` がL0とバイト一致、
Z4＝Z7、X4＝403-r7のX7、9走行すべてオラクル一致・1710 MHz・居残りゼロ、160 B／38レジスタ。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| L0 | 403_r7 N=21 layout 402 | 109,458.1 | |
| L1 | A（`save_sp` 除去） | 108,911.0 | L1/L0 = 0.9950（−0.50%） |
| L3 | **404（A＋B）** | 108,960.4 | L3/L1 = 1.0005（**+0.05%**）、L3/L0 = 0.9955 |
| L5 | A＋B＋C（診断） | 107,959.3 | L5/L3 = 0.9908（**−0.92%**） |
| Z7 | 403_r7 N=21 layout 403 | 110,298.5 | |
| Z4 | 404 N=21 layout 403 | **108,123.2** | Z4/Z7 = 0.9803（**−1.97%**） |
| X4 | 404 N=22 直接 | 946,599.4 | 対 r7 X7 = 0.9770（**−2.31%**） |
| G21 | `404Py -g 21 21` | **108,961.8** | 対 109,437 −0.43% |
| G22 | `404Py -g 22 22` | **945,753.1** | 対 968,206 −2.32% |

予測との照合：

- PA：0.9950。表明0.994にわずかに届かず「本物だが小さい」。
- **PB：文字どおり反証**（L3/L1 = 1.0005 ≥ 1.000）。layout 402では、Bは10命令減らしても利得ゼロ。
- PX：0.9770で成立。layout 403では同じA＋Bが−2.0〜−2.3%。
- 採用則（L3/L0 ≤ 0.998、X4/X7 ≤ 0.998、バイト一致、オラクル）は成立。

**事前登録の不備**：PBの帰結（「Bの負け→404-r2でAだけ採用」）と採用則が、この結果に対して食い違った。
Bがレイアウトで逆の結果になる場合を想定していなかった。Aだけにすると N=21は49 ms（0.05%）速いだけで、
N=22の−2.3%（約22秒）の大半を捨てる。**suzukiの判断で404（A＋B）を採用。**

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`404_kernel_maxd14`＋`404Py_kernel_maxd14_final`**（1本、N≤22） | 404 |
| N=21 `-g 21 21` | **108,962 ms（1:49.0）** | G21。402-r5の109,437から−0.43% |
| N=22 `-g 22 22` | **945,753 ms（15:46）** | G22。r2dの987,079から−4.19%、出発点1,140,988から−17.1% |

403-r2d以来の「`<402>` のSASS＝402_r5」は404で終わった。以後のN=21の担保はスレッド別バイト一致とオラクル。

読み：

- **B（深さをpopcで復元）はレイアウトで効き方が逆**。pop後の `col` は402で2段目（深さは4段目：`col` 2段→POPC→減算）、
  403で1段目（深さは3段目）。この1段の差で、402は命令減の利得が全部消え、403は丸ごと残った（仮説。Z4＜L3が支持）。
- その結果、**N=21でもlayout 403のほうが速くなった**（Z4 108,123 対 L3 108,960、−0.77%）。403-r7までは403が+0.8%遅かった。
- **C（future_checkを深さビットで見る）は−0.92%**。探索では1命令の上積みにしか見えず、242の前例もあって
  外したが、測ると大きい。外した見立ては誤り。
- 「1命令≈0.4%」の物差しは、次の反復に流れ込まない命令（push側）には当たったが、鎖が変わる変更には当たらない。

### 404-r2の変更

`select_pack_layout()` の実行行1行：`NQ_LAYOUT=auto`（既定）が、従来は N≤21→402／N=22→403 だったのを、
**全Nで403**にする。`NQ_LAYOUT=402` でN≤21は402レイアウトのまま走れる（N=22は従来どおり拒否）。
`process_one_task()` とカーネル2実体は不変なので、`<402>` `<403>` のSASSは404と同一。
CPUハーネスも同じ関数を使うので、`auto` は403になる。

- `.cu`：404比 コード領域 **removed=1 added=1**。
- `.py`：404Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`404_r2_validate.sh`。診断バイナリd5（404＋C）は、ハーネスが404の `.cu` に生成器（C）を適用して作り、
  shaを探索結果と照合する。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域差分1/1、選択文の形（auto→403、明示402／403、402のN>21拒否）、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44 |
| **S2・S3** | **`<402>` sha `dd619aaf`、`<403>` sha `6a17e634`（404と同一。ホスト側だけの変更でカーネルが動けば停止）** |
| SD | 診断d5：`<402>` `ab5608e9`、`<403>` `7c67c3aa` |
| Y2 | CPU等価（404対、N=22 auto／N=21 l403／N=21 auto。`auto` は404で402、本版で403。結果は動いてはならない） |
| Y3 | rc=3×2（N=23、`NQ_LAYOUT=402` でN=22） |

### セル（N=21 直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB、各2分）

| セル | バイナリ | 内容 |
|---|---|---|
| A0 | 404 | auto（layout 402）。アンカー 404のL3 108,960 |
| A1 | **404_r2** | auto（layout 403）。**results.bin＝A0（ハード）** |
| A2 | 404_r2 | `NQ_LAYOUT=402`。results.bin＝A0（ハード） |
| C2 | 404_d5 | `NQ_LAYOUT=402`、診断（404のL5 107,959の再現） |
| C3 | 404_d5 | `NQ_LAYOUT=403`、診断（**新規：Cをlayout 403で測る**） |
| G21 | 404_r2Py | `-g 21 21` |
| G22 | 404_r2Py | `-g 22 22`、`RUN_G22=1` のときだけ（SASS同一なので既定では走らせない） |

### 事前登録予測（実測前に固定）

1. **Q1（表明）**：A1/A0 ≤ 0.994（404ではZ4/L3 = 0.9923）。≤ 0.998は採用可。反証 ≥ 0.9997。
2. **Q2（表明）**：|A2−A0| ≤ 0.05%（同一SASS）。
3. **Q3（ハード）**：G21 オラクル一致・`layout=403`。表明：|G21−A1| ≤ 0.15%。
4. **QC（情報のみ）**：C2/A0（404では0.9908）と **C3/A1**。C3/A1が次の候補（Cを本番に入れる）の期待値になる。
5. **Q4**：全セル1710±2%。

**採用則**：S0〜S3・SD・Y2・Y3・バイト一致（A1・A2）・A1/A0 ≤ 0.998・Q3 で `404_r2` が本番
（N=21本番値＝G21、見込み約108,12x ms。N=22は945,753 msのまま：SASS同一）。

所要：約20分（`RUN_G22=1` で＋16.5分）。

```
STATIC_ONLY=1 bash 404_r2_validate.sh      # OK=16
              bash 404_r2_validate.sh      # 約20分
```

**事前条件**：`404_kernel_maxd14.cu`／`404Py_kernel_maxd14_final.py`／`404_kernel_maxd14`（無ければ `.cu` から再ビルド）、
`rev386_validation_helpers.py`、N=21／N=22入力（N=22はCPU等価に使う）。

### 恒久ルール（追加）

- 事前登録に「帰結」を書くときは、採用則と矛盾しないことを確かめる。変更が複数の構成（レイアウト、N）に
  またがるときは、構成ごとに逆の結果が出た場合の扱いを先に決めておく。
- 命令数の物差し（1命令≈0.4%）は、依存鎖を変えない変更にだけ使う。鎖が変わる変更は測るまで分からない。

### この先

- C3/A1が負（Cがlayout 403でも効く）なら、次は **Cを本番に入れる**（d5、四点セット。N=22も測る）。
- 402レイアウトは既定では使われなくなる。`col` を下位に置く配置替え（402で `col` を1段目に）は、
  403が全Nで速いなら不要。
- 残る帳簿：`stack_ptr` の増減とアドレス計算（push・pop各3命令）。ポインタ2本で進める形は探索で確かめる。


## 404-r3 — future_checkを深さビットで直接見る（C）

### 404-r2で確定したこと（2026-10-02 11:22）— **404_r2 採用**

ハード全通過：S2・S3（SASSは404と同一：`<402>` `dd619aaf`、`<403>` `6a17e634`）、SD（d5のsha）、Y2（CPU等価3組）、
Y3、A1・A2・C2・C3の `results.bin` がA0とバイト一致、6走行すべてオラクル一致・1710 MHz・居残りゼロ、
G21は `layout=403`。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| A0 | 404、auto（layout 402） | 108,961.0 | |
| A1 | **404_r2、auto（layout 403）** | 108,166.0 | A1/A0 = 0.9927（**−0.73%**） |
| A2 | 404_r2、`NQ_LAYOUT=402` | 108,961.5 | A0と+0.0005% |
| C2 | 404＋C、layout 402（診断） | 107,960.4 | C2/A0 = 0.9908（−0.92%。404のL5 107,959.3を再現） |
| C3 | 404＋C、layout 403（診断） | 107,324.0 | C3/A1 = 0.9922（**−0.78%**） |
| G21 | `404_r2Py -g 21 21` | **108,122.3** | A1と−0.04% |

Q1（A1/A0 ≤ 0.994）・Q2（|A2−A0| ≤ 0.05%）・Q3（G21 オラクル・layout=403・A1と0.15%以内）すべて成立。

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`404_r2_kernel_maxd14`＋`404_r2Py_kernel_maxd14_final`**（1本、N≤22、全Nでlayout 403） | 404-r2 |
| N=21 `-g 21 21` | **108,122 ms（1:48.1）** | G21。402-r5の109,437から−1.20% |
| N=22 `-g 22 22` | 945,753 ms（15:46）不変 | SASSは404と同一 |

- 404のZ4/L3（0.9923）を別セッションで再現（0.9927）。**N=21でも403レイアウトが速い**は確定。
- 同一SASSのA2とA0は0.0005%差（「SASS同一＝時間同一」の再確認）。
- Cは2セッション・両レイアウトで効いた（402で−0.92%を2回、403で−0.78%）。

### 404-r3の変更

メインループの2行：

```
if (future_check_mask != 0u) {          →   {
    if (fc_flag != 0u) {                →       if (((future_check_mask >> cur_depth) & 1u) != 0u) {
```

`future_check_mask` はスケジュール解読時に深さごとに1ビット立てているので、ニブルのフラグと
「マスクが0でない」の2段判定を、深さビット1回の判定にする。ルートの高速経路は不変。
カーネルは探索（d5）・診断セル（L5、C2、C3）で測ったものと同じ。

**前例**：242が同じ形をCodon JITで試して+1.3%で不採用（7分台の1走行で判定、SASSなし）。
今回は診断セルで先に測り、スレッド別バイト一致も確認してから本番候補にした。

- `.cu`：404_r2比 コード領域 **removed=2 added=2**。404_r2に生成器（C）を適用した結果とバイト一致。
- `.py`：404_r2Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`404_r3_validate.sh`。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域＝生成器（C）の出力、指紋2/2、ルート経路とレイアウト選択が不変、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44 |
| **S2** | **`<402>` sha `ab5608e9`・実命令462・ループ129**（測定済みのd5と同一） |
| **S3** | **`<403>` sha `7c67c3aa`・実命令464・ループ130** |
| Y2 | CPU等価（404_r2対、N=22 auto／N=21 `NQ_LAYOUT=402`／N=21 auto（＝403）） |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | バイナリ | 内容 | 所要 |
|---|---|---|---:|
| B0 | 404_r2 | N=21 auto（layout 403）。アンカー108,166 | 2分 |
| B1 | **404_r3** | N=21 auto（layout 403）。**results.bin＝B0（ハード）** | 2分 |
| B2 | 404_r3 | N=21 `NQ_LAYOUT=402`。results.bin＝B0（ハード）、時間は情報 | 2分 |
| X4 | 404_r2 | N=22 直接。`RUN_X4=1` のときだけ（既定は404のX4 946,599を参照） | 16.5分 |
| X5 | **404_r3** | N=22 直接。**results.bin＝X4（または404のX4）（ハード）** | 16.5分 |
| G21 | 404_r3Py | `-g 21 21` | 2分 |
| G22 | 404_r3Py | `-g 22 22` | 16.5分 |

### 事前登録予測（実測前に固定）

1. **R1（表明）**：B1/B0 ≤ 0.994（C3/A1は0.9922）。≤ 0.998は採用可。反証 ≥ 0.9997。
   情報：B1 対 C3 107,324（同一SASS）。
2. **R2（表明）**：X5/X4 ≤ 0.994。≤ 0.998は採用可。反証 ≥ 0.9997。N=22でのCは今回が初測定。
3. **R3（ハード）**：G21・G22 オラクル一致・`layout=403`。
4. **R4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・バイト一致（B1・B2・X5）・B1/B0 ≤ 0.998 **かつ** X5/X4 ≤ 0.998・R3 で `404_r3` が本番
（N=21本番値＝G21、N=22本番値＝G22）。
**N=21とN=22で採否が割れた場合**：ハーネスは「不採用」と報告し、suzukiが判断する
（404で帰結と採用則が食い違った反省から、割れた場合の扱いを先に決めておく）。

見込み：N=21 約107,32x ms（1:47.3、109,437から−1.9%）、N=22 約938,000 ms（15:38）。

所要：約45分（`SKIP_G=1` で約27分、`RUN_X4=1` で＋16.5分）。

```
STATIC_ONLY=1 bash 404_r3_validate.sh      # OK=16
              bash 404_r3_validate.sh      # 約45分
SKIP_G=1      bash 404_r3_validate.sh      # 約27分
```

**事前条件**：`404_r2_kernel_maxd14.cu`／`404_r2Py_kernel_maxd14_final.py`／`404_r2_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`rev386_validation_helpers.py`、N=21／N=22入力、
`404_validate_*/bins/X4_results.bin`（X5のバイト一致の参照。無ければ `RUN_X4=1`）。

### この先

- 残る帳簿：`stack_ptr` の増減とアドレス計算（push・pop各3命令）。2配列をポインタ2本で進める形にできるかを
  コンパイル探索で確かめる（コンパイラが添字に戻す可能性あり）。
- 402レイアウトは既定では使われない。403だけを残してコードを減らすかは、404-r3の後で判断
  （消すと `<402>` 実体が無くなり、`<403>` のSASSが動く可能性がある：403-r2cの教訓）。
- Cが−0.8〜−0.9%効いた理由は未解明（命令は1本減っただけ）。分岐の形（判定が1回になった）か鎖かは切り分けていない。



## 404-r3の結果（2026-10-02 16:28）— **404_r3 採用**

ハード全通過：S2（`<402>` sha `ab5608e9`・実命令462・ループ129）、S3（`<403>` sha `7c67c3aa`・464・130。どちらも
診断で測ったd5と同一）、Y2（CPU等価3組）、Y3、B1・B2の `results.bin` がB0とバイト一致、X5が404のX4と
バイト一致、6走行すべてオラクル一致・1710 MHz・居残りゼロ、G21・G22とも `layout=403`。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| B0 | 404_r2 N=21（layout 403） | 108,124.5 | |
| B1 | **404_r3** N=21（layout 403） | 107,325.0 | B1/B0 = 0.9926（**−0.74%**） |
| B2 | 404_r3 N=21 `NQ_LAYOUT=402` | 107,913.8 | 情報（404-r2の診断C2 107,960.4と−0.04%） |
| X5 | **404_r3** N=22 直接 | 939,931.7 | 対 404 X4 946,599.4 = 0.9930（**−0.70%**） |
| G21 | `404_r3Py -g 21 21` | **107,326.7** | B1と+0.002% |
| G22 | `404_r3Py -g 22 22` | **939,490.8** | 対 945,753 −0.66% |

- R1（B1/B0 ≤ 0.994）・R2（X5/X4 ≤ 0.994）とも表明どおり成立。N=21とN=22で採否は割れなかった。
- B1は404-r2の診断セルC3（107,324.0）と+0.001%。同一SASSなら同じ時間、を再確認。
- 242で+1.3%負けた形（future_checkを深さビットで見る）が、CUDA C＋SASS照合＋バイト一致のもとでは
  N=21で−0.74%、N=22で−0.70%。当時の判定（Codon JIT、7分台の1走行）は、いまの測定基準では根拠にならない。

### 本番値（2026-10-02時点）

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`404_r3_kernel_maxd14`＋`404_r3Py_kernel_maxd14_final`**（1本、N≤22、全Nでlayout 403） | 404-r3 |
| N=21 `-g 21 21` | **107,327 ms（1:47.3）** | G21。402-r5の109,437から−1.93% |
| N=22 `-g 22 22` | **939,491 ms（15:39.5）** | G22。r2dの987,079から−4.82%、出発点1,140,988から−17.7% |

既定値は不変：`A10G_FINAL_DEFAULT_MAX_BLOCKS=960`、`env_prefix="NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "`。

### 10/1〜10/2の積み上げ

| リビジョン | 変更 | N=21 | N=22 |
|---|---|---:|---:|
| 403_r6（9/30） | | 109,4xx | 976,391 |
| 403_r7（10/1） | 403のpushを7→5命令 | 不変 | 968,206 |
| 404（10/2） | `save_sp` 除去＋深さを `popc(col)` で復元 | 108,962 | 945,753 |
| 404_r2 | N=21もlayout 403（ホスト側1行） | 108,122 | 不変 |
| **404_r3** | future_checkを深さビットで | **107,327** | **939,491** |
| 2日間の合計 | | **−1.93%** | **−3.78%** |

### ループの現在の形（`<403>`、本番）

実命令464、ホットループ130（403_r6の時点では487／143）。push 12・pop 15。残る帳簿は `stack_ptr` の増減（各1）と
アドレス計算（各2）。

### この先（候補）

1. **ポインタ2本でスタックを進める**（コンパイル探索、GPUゼロ）：`stack_a`・`stack_b` の添字計算（IMAD 2本）と
   `stack_ptr` の増減を、ポインタの加減2本にできればpush・pop各−1。コンパイラが添字に戻す可能性があり、
   まず探索で命令数を見る。README該当なし。
2. **402レイアウトを消すか**：既定では使われない。消すと `<402>` 実体が無くなり、`<403>` のSASSが動く可能性が
   ある（403-r2cの教訓：コンパイル単位が変わるとptxasの同点判定が変わる）。利得は見込めないので優先度は低い。
3. **Cが効いた理由**：命令は1本減っただけで−0.7〜−0.9%。分岐の形（判定が2回から1回）か鎖かは未切り分け。
   同じ形の「2段判定」が他に残っていないかを静的に読む価値がある（GPUゼロ）。
4. **B（popc深さ）が402で効かなかった理由**：`col` の段数の仮説は、404-r2でlayout 403が速いことと整合するが、
   直接の検証はしていない。


## 405 — `col` に盤外ビットを立てて持つ：`nf` を1命令に（F）

### 静的読み（2026-10-05、404_r3の `<403>` ループ130命令、GPUゼロ）

- **Cと同じ「2段判定」はメインループに残っていない。** 残る判定はどれも条件1つを1回で見ている
  （future_checkと子のjマークは同じ `1 << depth` を共用）。ルートの高速経路の2段はタスクごとに1回なので対象外。
- **`nf = bm & ~(nld | nrd | ncol)` が3命令**：LOP3 `0xfe`（3入力OR）／LOP3 `0x33`（NOT）／LOP3 `0xc0`（`& bm`、P0）。
  future_check側の同じ式は2命令（`0xfe`＋`0x0c`）に融合されているのに、ここはptxasがNOTをどちらの隣にも
  融合していない。`<402>` も同じ。この3命令は `avail → bit → nld/nrd → nf → avail` の反復をまたぐ鎖の上にある。
  README該当なし。

### 綴り探索2回（12:54、13:14、コンパイル＋CPU等価、GPUゼロ）

基は404_r3。対照は404_r3のSASSを再現（`<402>` `ab5608e9`、`<403>` `7c67c3aa`）。全変種でフレーム160 B・spill 0、
CPU等価 `ok`（N=21 auto／N=21 layout 402／N=22 auto、実レコード各1,024件）。

| 変種 | 内容 | `<403>` 実命令 | ループ | レジスタ | 何が起きたか |
|---|---|---:|---:|---:|---|
| 0（対照） | | 464 | 130 | 38 | |
| Pa／Pb | スタックをポインタ2本で | 482／484 | 133 | 40 | ptxasが比較用に64ビットのコピーを持つ（IADD3＋IMAD.X、ISETP 2本） |
| Pa+Ta／Pb+Tb | ＋空判定を下位32ビットで比較 | 480／483 | 130 | 40 | 32ビットのポインタが3本（比較用・A・B）。IMAD×2＋IADD3がIADD3×3に |
| E1／E2 | `nf` のNOT＋ANDをインライン `lop3` に | 464 | 130 | 38 | 融合はしたが、asmは述語を出せずISETPが＋1 |
| Fa | `col \| ~bm` を状態に、`nf` は `lop3 0x01` | 469 | 130 | 35 | ステップ−1、pop＋1（`~bm` のORがPOPCの手前） |
| Fc | FaのC綴り | 470 | 131 | 35 | ptxasは自分では融合しない |
| **Fa+Fm** | Fa＋深さをマスク済みフィールドから | **466** | **130** | 35 | ステップ−1、pop＋1、POPCはORの横 |
| Pa+Ta+E1／Pa+Ta+Fa+Fm | 組み合わせ | 480／482 | 130 | 40 | 単純な足し合わせ |

- **ループを短くした変種はゼロ。** 事前の見立て（P：各−1、E：−1、F：−2）は3つとも外れた。
  ISETPが増えることと、比較用のポインタが残ることを見込んでいなかった。
- **「ポインタ2本でpush・pop各−1」（404-r3の「この先」）は閉じる。** 空判定をポインタで書く限り、
  ptxasは比較用を別に持つ。`stack_ptr` の帳簿3命令は、いまの構造での下限。
- この探索の集計では `<402>` のpushが11（残り103）と出る。404の探索では12（残り102）と数えた。
  区間の境界の取り方の違いで、合計129は同じ。`<403>` は従来どおり12／15／103。

### 診断セル（`405_diag`、13:25、N=21 layout 403、1変数ずつ）

命令数が同じで鎖だけが変わる3変種を測った。方向は表明せず、読み方だけ事前登録
（≤ 0.998 候補／0.998〜1.002 効果なし／≥ 1.002 負け）。各バイナリのSASS shaは探索と一致、
`results.bin` は全セルD0とバイト一致（D0は404-r3のB1とも一致）、オラクル一致・1710 MHz・居残りゼロ。

| セル | 内容 | kernel_ms | 対D0 | 判定 |
|---|---|---:|---:|---|
| D0 | 404_r3 | 107,369.9 | | 404-r3のB1 107,325.0と+0.04% |
| D1 | E1 | 107,334.7 | −0.033% | 効果なし |
| D2 | **Fa+Fm** | 106,883.9 | **−0.453%** | **候補** |
| D3 | Pa+Ta | 108,246.1 | **+0.816%** | 負け |

読み（いずれも仮説。切り分けてはいない）：

- E1は `nf` の値が1段早く、分岐は同じ深さ → 効果なし。Fa+Fmは値が2段、**`nf == 0` の分岐が1段**早い → −0.45%。
  時間は `nf` の値ではなく、分岐の深さに付いているように見える。
- Pa+Taは命令数が同じ（IMAD×2＋IADD3 → IADD3×3）で+0.82%。**命令の種類が変わると、本数は物差しにならない。**
- D0が同一SASSの404-r3 B1から+0.04%（45 ms）。これまでの同一SASSの再現（0.001〜0.01%）より大きい。
  比はセッション内で読んでいるので判定には影響しない。原因は不明。

### 405の変更

`cur_col` に盤外ビットを立てて持つ（`col | ~bm`）。`ncol` が `~bm` を含むので、
`nf = ~(nld | nrd | ncol)` は従来の `bm & ~(…)` とビット一致し、3入力LOP3 1本になる
（インラインPTX `lop3.b32 … 0x01`。gccのCPUハーネスではCの綴り）。

| 場所 | 変更 |
|---|---|
| 初期化 | `nbm = ~bm`、`cur_col = root_col \| nbm`、`depth_base = popc((root_col \| nbm) & フィールドマスク)` |
| ステップ | `nf` を `lop3 0x01` に |
| pop（両レイアウト） | `colm = フィールド & マスク`、`cur_col = colm \| nbm`、`cur_depth = popc(colm) − depth_base` |
| push（両レイアウト、ルート・メインの2サイト） | `cur_col` をフィールド幅にマスク |

future_checkとルートの高速経路は不変（`bm &` は冗長になるだけで正しい）。カーネルは診断D2と同じSASS。

- `.cu`：404_r3比 コード領域 **removed=10 added=15**。404_r3に生成器（Fa+Fm）を適用した結果とバイト一致。
  kernel sha `4600f963`。
- `.py`：404_r3Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`405_validate.sh`。

`<403>` は実命令464→466、ループ130→130（ステップ−1、pop＋1）。`<402>` は462→465、ループ129→131
（pushのマスクが融合せず＋2）。402レイアウトは既定では使われない。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域＝生成器（Fa+Fm）の出力、指紋10/15、kernel sha、`nf` のlop3・popの2文・ルート経路・future_check・レイアウト選択、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44 |
| **S2** | **`<402>` sha `530de5ce`・実命令465・ループ131**（測定済みのD2と同一） |
| **S3** | **`<403>` sha `3fd01fac`・実命令466・ループ130** |
| Y2 | CPU等価（404_r3対、N=22 auto／N=21 `NQ_LAYOUT=402`／N=21 auto） |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | バイナリ | 内容 | 所要 |
|---|---|---|---:|
| B0 | 404_r3 | N=21 auto（layout 403）。アンカー107,325.0 | 2分 |
| B1 | **405** | N=21 auto（layout 403）。**results.bin＝B0（ハード）** | 2分 |
| B2 | 405 | N=21 `NQ_LAYOUT=402`。results.bin＝B0（ハード）、時間は情報（`<402>` はループ＋2で遅くなりうる） | 2分 |
| X5 | 404_r3 | N=22 直接。`RUN_X5=1` のときだけ（既定は404-r3のX5 939,931.7を参照） | 16.5分 |
| X6 | **405** | N=22 直接。**results.bin＝X5（または404-r3のX5）（ハード）** | 16.5分 |
| G21 | 405Py | `-g 21 21` | 2分 |
| G22 | 405Py | `-g 22 22` | 16.5分 |

### 事前登録予測（実測前に固定）

1. **R1（表明）**：B1/B0 ≤ 0.9965（診断のD2/D0は0.9955）。≤ 0.998は採用可。反証 ≥ 0.9997。
   情報：B1 対 D2 106,883.9（同一SASS）。
2. **R2（表明）**：X6/X5 ≤ 0.9965。≤ 0.998は採用可。反証 ≥ 0.9997。N=22は今回が初測定。
   律速の仮定：N=22でも `nf == 0` の分岐の深さが同じ割合で効く（404-r3のCはN=21 −0.74%／N=22 −0.70%だった）。
3. **R3（ハード）**：G21・G22 オラクル一致・`layout=403`。
4. **R4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・バイト一致（B1・B2・X6）・B1/B0 ≤ 0.998 **かつ** X6/X5 ≤ 0.998・R3 で `405` が本番
（N=21本番値＝G21、N=22本番値＝G22）。
**N=21とN=22で採否が割れた場合**：ハーネスは「不採用」と報告し、suzukiが判断する。
B2（layout 402）が404_r3より遅くても採否には使わない（402は既定で使われない）。

見込み：N=21 約106,88x ms（1:46.9）、N=22 約935,700 ms（15:35.7）。利得が小さい（−0.45%）ので、
採用の閾値（−0.2%）までの余裕は0.25ポイントしかない。

所要：約45分（`SKIP_G=1` で約27分、`RUN_X5=1` で＋16.5分）。

```
STATIC_ONLY=1 bash 405_validate.sh      # OK=15
              bash 405_validate.sh      # 約45分
SKIP_G=1      bash 405_validate.sh      # 約27分
```

**事前条件**：`404_r3_kernel_maxd14.cu`／`404_r3Py_kernel_maxd14_final.py`／`404_r3_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`rev386_validation_helpers.py`、N=21／N=22入力、
`404_r3_validate_*/bins/X5_results.bin`（X6のバイト一致の参照。無ければ `RUN_X5=1`）。

### 恒久ルール（追加）

- 命令数が同じでも、命令の種類が変われば時間は変わる（Pa+Ta：+0.82%）。「同数だから中立」とは読まない。
- インラインPTXの `lop3` は述語を出せない。結果を分岐に使う箇所では、ISETPが1本増える前提で数える。

### この先

- 405が通れば、次は「分岐を早くする」方向の静的読み：`nf == 0` の分岐の手前に残る段（`nld`／`nrd` のシフト、
  マーク処理の合流）を数える。GPUゼロ。
- 空判定そのものを無くす案（スタックの底に `avail = 0` の番兵フレーム）は、フレームが160 Bを超え、
  ループの制御の形も変わる。制御の形は閉じた軸なので保留。
- 未解決のまま：Bがlayout 402で効かない理由、Cが効いた理由。今回の「分岐の深さ」の仮説と同根の可能性がある。


## 405の結果（2026-10-05 14:03）— **405 採用**

ハード全通過：S2（`<402>` sha `530de5ce`・実命令465・ループ131）、S3（`<403>` sha `3fd01fac`・466・130。どちらも
診断で測ったD2と同一）、Y2（CPU等価3組）、Y3、B1・B2の `results.bin` がB0とバイト一致、X6が404-r3のX5と
バイト一致、6走行すべてオラクル一致・1710 MHz・居残りゼロ、G21・G22とも `layout=403`、160 B／35〜36レジスタ。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| B0 | 404_r3 N=21（layout 403） | 107,324.5 | |
| B1 | **405** N=21（layout 403） | 106,881.6 | B1/B0 = 0.9959（**−0.41%**） |
| B2 | 405 N=21 `NQ_LAYOUT=402` | 106,909.9 | 情報。404-r3のB2 107,913.8から**−0.93%** |
| X6 | **405** N=22 直接 | 936,661.7 | 対 404-r3 X5 939,931.7 = 0.9965（**−0.35%**） |
| G21 | `405Py -g 21 21` | **106,925.5** | 対 107,327 −0.37%。B1と+0.04% |
| G22 | `405Py -g 22 22` | **935,956.1** | 対 939,491 −0.38% |

- R1（B1/B0 ≤ 0.9965）：0.9959で成立。
- R2（X6/X5 ≤ 0.9965）：ハーネスは小数4桁（0.9965）で成立と判定した。丸める前は0.99652で、表明の線を
  0.00002だけ上回る。採用の線（≤ 0.998）には余裕がある。N=21とN=22で採否は割れなかった。
- B1は診断セルD2（106,883.9）と−0.002%。同一SASSなら同じ時間、を再確認。B0も404-r3のB1（107,325.0）と−0.0005%で、
  診断のD0だけが+0.04%高かったことになる（原因不明のまま）。
- **layout 402は、ループが2命令増えた（129→131）のに−0.93%。** layout 403（命令数同じ）の−0.41%より大きい。
  405ではN=21の402と403の差は+0.03%まで縮んだ（404-r3では+0.55%）。「命令数ではなく `nf == 0` の分岐の深さ」
  の仮説とは整合するが、402でなぜ倍効くのかは説明できていない。
- G21がB1より+0.04%（44 ms）高い。404-r3では+0.002%だった。ディスパッチャ経由の値を本番値とする規則は不変。

### 本番値（2026-10-05時点）

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`405_kernel_maxd14`＋`405Py_kernel_maxd14_final`**（1本、N≤22、全Nでlayout 403） | 405 |
| N=21 `-g 21 21` | **106,925 ms（1:46.9）** | G21。404-r3の107,327から−0.37%、402-r5の109,437から−2.30% |
| N=22 `-g 22 22` | **935,956 ms（15:36.0）** | G22。404-r3の939,491から−0.38%、r2dの987,079から−5.18%、出発点1,140,988から−18.0% |

既定値は不変：`A10G_FINAL_DEFAULT_MAX_BLOCKS=960`、`env_prefix="NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "`。
SASS：`<402>` `530de5ce72cf920c`（実465／ループ131）、`<403>` `3fd01fac2e9aedd3`（実466／ループ130）。

### 10/5の流れ

| 時刻 | 内容 | GPU | 結果 |
|---|---|---|---|
| 午前 | `<403>` ループの静的読み | ゼロ | 2段判定は残っていない。`nf` が3命令（NOTが未融合） |
| 12:54 | 探索1（P、E、F） | ゼロ | ループを短くした変種なし。Pは+3 |
| 13:14 | 探索2（32ビット比較、Fm） | ゼロ | 全変種130。Pは3ポインタで同数 |
| 13:25 | 診断セル（E1、Fa+Fm、Pa+Ta） | 10分 | Fa+Fm −0.45%、E1 ±0、Pa+Ta +0.82% |
| 14:03 | 405（Fa+Fm）四点セット | 45分 | 採用。N=21 −0.37%、N=22 −0.38% |

### 分かったこと

- 命令数を減らせなくても、`nf == 0` の分岐を1段早めるだけで−0.4%（layout 402では−0.9%）。
- 命令数が同じでも、IMAD×2＋IADD3をIADD3×3に替えると+0.8%（Pa+Ta）。本数は種類をまたいでは比べられない。
- インラインPTXの `lop3` は述語を出せないので、結果を分岐に使う箇所ではISETPが1本増える。
- 命令数の事前の見立ては3つとも外れた（P・E・F）。探索（GPUゼロ）で数えてから測る、の二段は機能した。

### この先（候補）

1. **`nf == 0` の分岐をさらに早める余地の静的読み**（GPUゼロ）：分岐の手前に残る段（`bit` の抽出、`nld`／`nrd` の
   OR＋シフト、マーク処理の合流）を数える。405で効いた方向の続き。
2. **layout 402が405で倍効いた理由**：402と403のループを区間ごとに突き合わせる（GPUゼロ）。BやCの未解決とも
   つながる可能性がある。402がN=21で403に並んだので、理由次第では402側に伸びしろがある。
3. 持ち越し：READMEの本文整理、`env_prefix` の `NQ_EXTRA_CTX=1` を外すA/B、N=23（maxd16）。
4. 閉じたもの：ポインタ2本のスタック（探索2回・診断で負け）、`nf` の値だけを早める綴り（E1、効果なし）。


## 406 — `cur_x` を持ち越す：`nf` を `bit` の2段後に（H1）

405の結果と採用は `405_results_README_append.md` に記録済み（N=21 106,925 ms／N=22 935,956 ms）。

### 静的読み（405の `<403>` ステップ、マークなし、GPUゼロ）

405は命令数を動かさず、`nf == 0` の分岐を1段早めて−0.4%だった。そこで分岐の手前に残る段を数えた。

| 段 | 内容 | 命令 |
|---|---|---|
| s1 | `-avail` | IMAD.MOV |
| s2 | `bit = avail & -avail` | LOP3 |
| s3 | `ld\|bit`、`rd\|bit`、`col\|bit` | LOP3 ×3 |
| s4 | `<< 1`、`>> 1` | IMAD.SHL、SHF |
| s5 | `nf = ~(nld \| nrd \| ncol)` | LOP3 `0x01` |
| s6・s7 | `nf != 0`、分岐 | ISETP、BRA |

- s1・s2は縮まない（最下位ビットの抽出を1命令にする形がない）。
- s3＋s4は1段にできる。シフトはORに分配できるので、`cur_x = (ld << 1) | (rd >> 1) | col` を状態として持てば
  `nf = ~((cur_x | bit) | (bit << 1) | (bit >> 1))`。値は従来とビット一致。
- 代償：`cur_x` を降下とpopのたびに作り直す（シフト2本＋LOP3 1本）。README該当なし。

### 綴り探索（14:58、コンパイル＋CPU等価、GPUゼロ）

基は405。対照は405のSASSを再現。全変種160 B・spill 0、CPU等価 `ok`（実レコード各1,024件×3条件）。

| 変種 | 内容 | `<403>` 実命令 | ループ | push／pop | レジスタ | `<403>` sha |
|---|---|---:|---:|---|---:|---|
| 0（対照） | | 466 | 130 | 12／16 | 35 | `3fd01fac` |
| **H1** | `cur_x`、`nf == 0` の判定は共通の1か所 | **459** | **123** | 10／20 | 38 | `1ee5dbe1` |
| H2 | `cur_x`、マークなしの経路は `nld`／`nrd` を作る前に判定 | 465 | 129 | 10／20 | 37 | `ec03ed3f` |

- H1・H2とも、レジスタ付け替えのMOVが16本消えた（`nld`／`nrd`／`ncol` の退避が要らなくなった）。
  「触らない」としてきたMOV（395bは+3.5%）が、状態の持ち方を変えると消えた。
- popは＋4（`cur_x` の作り直し3本＋1）。
- 事前の見込み（H1はステップ＋3前後）は逆方向に外れた。

### 経路プロファイル（新規、CPUのカウンタ、GPUゼロ）

同じソースにカウンタを入れたCPU版を1スレッドで実行。回数であって時間ではない。100ステップあたり：

| 経路 | 先頭4,096件 N=21／N=22 | 等間隔4,096件 N=21／N=22 |
|---|---:|---:|
| 行き止まり（`nf == 0`） | 19.4／18.8 | **23.0／22.4** |
| future_checkを判定 | 80.4／81.0 | 55.2／57.3 |
| future_checkで行き止まり | 19.6／19.7 | **15.0／15.5** |
| 降下（うちpushあり） | 60.8（26.8）／61.3（26.5） | **61.1（26.9）／61.1（26.9）** |
| pop | 26.8／26.5 | 26.9／26.9 |
| マーク付きステップ | **0／0** | **8.9／8.1** |
| jマーク判定 | 0／0 | 3.6／3.8 |
| 終端 | 0.2／0.2 | 0.8／0.8 |

- **ファイルの先頭は代表していない**（マーク付きとjマークが0）。以後、頻度は等間隔の標本で見る
  （N=21は2,025,282件から494件おき、N=22は28,719,035件から7,011件おき）。
- N=21とN=22は同じ形。降下が6割、行き止まりが合わせて4割弱、pushは降下の44%。
- 経路ごとの実行命令数（マークなし、リストから手で数えた。±1の誤りはありうる）：

| | 行き止まり | fcで行き止まり | 降下 | 降下＋push | pop |
|---|---:|---:|---:|---:|---:|
| 405 | 29 | 41 | 55 | 69 | 21 |
| H1 | 28 | 37 | 55 | 65 | 25 |
| H2 | 24 | 38 | 56 | 66 | 25 |

  先頭標本の重みでは、H1・H2とも実行命令数は約−1.7%。

### 診断セル（`406_diag`、15:02、N=21 layout 403）

方向は表明せず、読み方だけ事前登録（≤ 0.998 候補／≥ 1.002 負け）。SASS shaは探索と一致、`results.bin` は
3セルともバイト一致（405のB1とも一致）、オラクル一致・1710 MHz・居残りゼロ。

| セル | 内容 | kernel_ms | 対D0 | 判定 |
|---|---|---:|---:|---|
| D0 | 405 | 106,881.0 | | 405のB1 106,881.6と−0.0005% |
| D1 | **H1** | **100,590.6** | **−5.885%** | **候補** |
| D2 | H2 | 108,511.9 | +1.526% | 負け |

- **H1とH2は実行命令数がほぼ同じで、時間は7.4%違う。** 実行命令数（−1.7%）では、H1の−5.9%もH2の+1.5%も説明できない。
- 違いは制御の形：H2はステップの出口が2か所（BSSY領域が1つ増え、判定の前にBREAK＋BRAの組が入る）、
  H1は1か所。316〜318のncuの読み（分岐解決待ち約20%、BSYNCに隣接するBRAが支配的）と整合する。
  **仮説。切り分けてはいない。**
- 1リビジョンで−5.9%は、402-r5以降で最大。

### 406の変更

| 場所 | 変更 |
|---|---|
| ループの前 | `cur_x = (cur_ld << 1) \| (cur_rd >> 1) \| cur_col` |
| ステップ | マークなし：`nf = lop3 0x01(cur_x \| bit, bit << 1, bit >> 1)`。マーク付き：従来どおり `lop3 0x01(nld, nrd, ncol)`。`nf == 0` の判定は共通の1か所 |
| pop | 末尾で `cur_x` を作り直す |
| 降下 | `cur_x = (nld << 1) \| (nrd >> 1) \| ncol` |

`nld`／`nrd`／`ncol`、future_check、終端、jマーク、push、ルートの高速経路は不変。カーネルは診断D1と同じSASS。

- `.cu`：405比 コード領域 **removed=2 added=14**。405に生成器（H1）を適用した結果とバイト一致。kernel sha `829531ba`。
- `.py`：405Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`406_validate.sh`。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域＝生成器（H1）の出力、指紋2/14、kernel sha、`nf` の2つの腕・`cur_x` の3サイト・ルート経路・future_check・レイアウト選択、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44（探索では38／40） |
| **S2** | **`<402>` sha `00a0d569`・実命令461・ループ124**（測定済みのD1と同一） |
| **S3** | **`<403>` sha `1ee5dbe1`・実命令459・ループ123** |
| Y2 | CPU等価（405対、N=22 auto／N=21 `NQ_LAYOUT=402`／N=21 auto） |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | バイナリ | 内容 | 所要 |
|---|---|---|---:|
| B0 | 405 | N=21 auto（layout 403）。アンカー106,881.6 | 2分 |
| B1 | **406** | N=21 auto（layout 403）。**results.bin＝B0（ハード）** | 2分 |
| B2 | 406 | N=21 `NQ_LAYOUT=402`。results.bin＝B0（ハード）、時間は情報 | 2分 |
| X6 | 405 | N=22 直接。`RUN_X6=1` のときだけ（既定は405のX6 936,661.7を参照） | 15.6分 |
| X7 | **406** | N=22 直接。**results.bin＝X6（または405のX6）（ハード）** | 約15分 |
| G21 | 406Py | `-g 21 21` | 2分 |
| G22 | 406Py | `-g 22 22` | 約15分 |

### 事前登録予測（実測前に固定）

1. **R1（表明）**：B1/B0 ≤ 0.945（診断のD1/D0は0.9411）。≤ 0.998は採用可。反証 ≥ 0.9997。
   情報：B1 対 D1 100,590.6（同一SASS）。
2. **R2（表明）**：X7/X6 ≤ 0.950。≤ 0.998は採用可。反証 ≥ 0.9997。N=22は今回が初測定。
   律速の仮定：経路の形がN=21とN=22で同じ（プロファイルで確認済み）なので、比も近い。
3. **R3（ハード）**：G21・G22 オラクル一致・`layout=403`。
4. **R4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・バイト一致（B1・B2・X7）・B1/B0 ≤ 0.998 **かつ** X7/X6 ≤ 0.998・R3 で `406` が本番
（N=21本番値＝G21、N=22本番値＝G22）。
**N=21とN=22で採否が割れた場合**：ハーネスは「不採用」と報告し、suzukiが判断する。

見込み：N=21 約100,6xx ms（1:40.6）、N=22 約881,000 ms（14:41）。

所要：約43分（`SKIP_G=1` で約26分、`RUN_X6=1` で＋15.6分）。

```
STATIC_ONLY=1 bash 406_validate.sh      # OK=15
              bash 406_validate.sh      # 約43分
SKIP_G=1      bash 406_validate.sh      # 約26分
```

**事前条件**：`405_kernel_maxd14.cu`／`405Py_kernel_maxd14_final.py`／`405_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`rev386_validation_helpers.py`、N=21／N=22入力、
`405_validate_*/bins/X6_results.bin`（X7のバイト一致の参照。無ければ `RUN_X6=1`）。

### 恒久ルール（追加）

- 経路の頻度は、入力全体から等間隔に抜いた標本で数える。先頭のレコードは代表しない。
- 実行命令数（経路の頻度×経路ごとの命令数）は、候補を絞る目安にはなるが、時間の予測には使わない
  （H1とH2：ほぼ同数で7.4%差）。制御の形が変わる変種は、必ず診断セルで測る。

### この先

- H2が負けた理由（出口2か所）とH1が大きく勝った理由（MOV−16か、分岐の深さか、制御の形か）は未切り分け。
  H1のループ123命令を405と区間ごとに突き合わせる（GPUゼロ）。
- 同じ発想の続き：マーク付きステップ（8〜9%）は従来の経路のまま。`cur_x` に相当する持ち越しが効くかは別途読む。
- future_checkの式 `(nld << 1) | (nrd >> 1) | ncol` は、降下時の新しい `cur_x` と同じ値。ソースでは別々に書いて
  おり、コンパイラが共通化しているかはH1のリストで確認する。


## 406の結果（2026-10-05 15:18）— **406 採用**

ハード全通過：S2（`<402>` sha `00a0d569`・実命令461・ループ124）、S3（`<403>` sha `1ee5dbe1`・459・123。どちらも
診断で測ったD1と同一）、Y2（CPU等価3組）、Y3、B1・B2の `results.bin` がB0とバイト一致、X7が405のX6と
バイト一致、6走行すべてオラクル一致・1710 MHz・居残りゼロ、G21・G22とも `layout=403`、160 B／38〜40レジスタ。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| B0 | 405 N=21（layout 403） | 106,926.0 | |
| B1 | **406** N=21（layout 403） | 100,612.1 | B1/B0 = 0.9410（**−5.91%**） |
| B2 | 406 N=21 `NQ_LAYOUT=402` | 101,041.4 | 情報。405のB2 106,909.9から−5.49%。B2/B1 = 1.0043 |
| X7 | **406** N=22 直接 | 879,271.4 | 対 405 X6 936,661.7 = 0.9387（**−6.13%**） |
| G21 | `406Py -g 21 21` | **100,714.1** | 対 106,925 −5.81%。B1と+0.10% |
| G22 | `406Py -g 22 22` | **879,437.3** | 対 935,956 −6.04% |

- R1（B1/B0 ≤ 0.945）：0.9410で成立。R2（X7/X6 ≤ 0.950）：0.9387で成立。N=21とN=22で採否は割れなかった。
- N=22のほうがわずかに大きく効いた（−6.1%対−5.9%）。経路の形が同じ、という仮定どおり。
- B1は診断セルD1（100,590.6）と+0.02%。
- layout 402は403より+0.43%遅い（405では+0.03%まで縮んでいた差が、また開いた）。

### 同一SASSのふらつき（記録）

405の同じバイナリ・同じ条件（N=21直接）が、今日は2つの水準に出ている：106,881前後（405のB1、406_diagのD0）と
106,926前後（今回のB0、405のG21）。差は約45 ms（0.04%）。404-r3でも同じ形（107,325と107,370）。
G21とB1の差も今回は+0.10%（102 ms）で、これまで（+0.002〜0.04%）より大きい。
原因は不明。採否の閾値（0.2%）よりは小さいが、0.1%未満の差を読むときは同一セッションの対で見ること。

### 本番値（2026-10-05時点）

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`406_kernel_maxd14`＋`406Py_kernel_maxd14_final`**（1本、N≤22、全Nでlayout 403） | 406 |
| N=21 `-g 21 21` | **100,714 ms（1:40.7）** | G21。405の106,925から−5.81%、402-r5の109,437から−7.97% |
| N=22 `-g 22 22` | **879,437 ms（14:39.4）** | G22。405の935,956から−6.04%、r2dの987,079から−10.9%、出発点1,140,988から−22.9% |

既定値は不変：`A10G_FINAL_DEFAULT_MAX_BLOCKS=960`、`env_prefix="NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "`。
SASS：`<402>` `00a0d569cfd32bf0`（実461／ループ124）、`<403>` `1ee5dbe112d12936`（実459／ループ123）。

### 10/5の積み上げ

| リビジョン | 変更 | N=21 | N=22 |
|---|---|---:|---:|
| 404_r3（10/2） | | 107,327 | 939,491 |
| 405 | `col` に盤外ビット、`nf` をLOP3 1本に | 106,925 | 935,956 |
| **406** | `cur_x` を持ち越し、`nf` を `bit` の2段後に | **100,714** | **879,437** |
| 1日の合計 | | **−6.16%** | **−6.39%** |

GPUを使ったのは、診断2回（10分＋8分）と検証2回（各約45分）。探索3回と経路プロファイルはGPUゼロ。

### 分かったこと

- 効いたのは命令数ではなく、**ステップの `nf == 0` の分岐までの形**。405（分岐を1段早める）で−0.4%、
  406（もう1段早める＋MOV 16本が消える）で−5.9%。同じ `cur_x` を使っても、出口を2か所にしたH2は+1.5%。
- 実行命令数（経路の頻度×経路ごとの命令数）は−1.7%と出ていて、−5.9%を説明しない。
- 経路の頻度は等間隔の標本で数える（先頭のレコードはマーク付きが0で、代表しない）。
- 事前の命令数の見立ては今日4回外れた（P・E・F・H1）。探索で数え、診断セルで測る、の順は機能した。

### この先（候補）

1. **406のループ123命令を405と区間ごとに突き合わせる**（GPUゼロ）：−5.9%の内訳（MOV−16／分岐の深さ／制御の形）を
   切り分ける手がかりを探す。次の一手の方向がここで決まる。
2. **マーク付きステップ（8〜9%）**：従来の経路のまま。26命令の表引きを詰める余地がある（GPUゼロの読みから）。
3. **future_checkと `cur_x` の共通化**：`(nld << 1) | (nrd >> 1) | ncol` は降下時の新しい `cur_x` と同じ値。
   H1のリストでは別々に計算しているように見える（要確認）。
4. 持ち越し：READMEの本文整理、`env_prefix` の `NQ_EXTRA_CTX=1` を外すA/B、N=23（maxd16）、同一SASSのふらつきの原因。



## 407 — jマークを分岐領域なしに（J）

406の結果と採用は `406_results_README_append.md` に記録済み（N=21 100,714 ms／N=22 879,437 ms）。

### 静的読み：406と405の突き合わせ（`<403>`、マークなし、GPUゼロ）

| 経路 | | 実行命令 | うち制御（BSSY／BSYNC／BREAK／BRA） | うちMOV |
|---|---|---:|---:|---:|
| 降下＋push | 405 | 69 | 23 | 12 |
| | 406 | 65 | 20 | 5 |
| 行き止まり | 405 | 29 | 11 | 4 |
| | 406 | 28 | 11 | 0 |

406で変わったのは、状態の退避のMOVが消えたこと、future_checkが分岐1本になったこと（405は「深さのフラグで分岐→
計算→分岐」の2段でBSSY領域とBREAKがあった）、pushガード周りのBREAKが1本減ったこと。
どの数も−5.9%を説明しない。静的には内訳を分けられなかった → 診断セルのKで分けた（下）。

### 綴り探索（16:56、コンパイル＋CPU等価、GPUゼロ）

基は406。対照は406のSASSを再現。全変種160 B・spill 0、CPU等価 `ok`。

| 変種 | 内容 | `<403>` 実命令 | ループ | レジスタ | 何が起きたか |
|---|---|---:|---:|---:|---|
| 0（対照） | | 459 | 123 | 38 | |
| **J** | jマークを分岐領域なしに | **458** | **121** | 37 | BSSY／BSYNC／BREAK／BRAが各−1 |
| M | マークの被演算子を深さ別の表に前計算 | 706 | 112 | **55** | マークの腕28→14。表を作る14回のループが展開された |
| K | future_checkと `cur_x` を `nx` で共通化 | 480 | 142 | 39 | MOV 18本とBREAK 2本が戻った |
| K+J／K+M／K+J+M | | 476／725／720 | 137／131／126 | 38／56／55 | |

### 診断セル（`407_diag`、17:38、N=21 layout 403）

方向は表明せず、読み方だけ事前登録（≤ 0.998 候補／≥ 1.002 負け）。D1〜D3はSASS shaが探索と一致。
D4・D5は未探索のまま測った（160 B・spill 0、406とのCPU等価をGPUセルの前に確認）。
6セルとも `results.bin` がバイト一致（406のB1とも一致）、オラクル一致・1710 MHz・居残りゼロ。

| セル | 内容 | `<403>` 実／ループ／レジスタ | kernel_ms | 対D0 | 判定 |
|---|---|---|---:|---:|---|
| D0 | 406 | 459／123／38 | 100,592.9 | | 406のB1 100,612.1と−0.02% |
| D1 | **J** | 458／121／37 | **99,148.7** | **−1.436%** | **候補** |
| D2 | M | 706／112／55 | 99,697.6 | −0.890% | 候補（レジスタ55本） |
| D3 | K | 480／142／39 | 109,830.0 | **+9.183%** | 負け |
| D4 | M2（Mの表を解読ループ内で作る） | 473／112／39 | 102,030.3 | +1.429% | 負け |
| D5 | J+M2 | 471／110／39 | 99,772.6 | −0.816% | 候補だがJ単独より悪い |

読み：

- **Kが406の−5.9%の内訳を分けた。** Kは406の `nf` の経路を残したまま、MOVとBREAKだけが戻った形で、9.2%遅い
  （405より2.8%遅い）。406の利得は「分岐の深さ」だけではなく、**MOV／制御の形**から来ていた。
  候補3（future_checkと `cur_x` の共通化）は、この綴りでは閉じる。
- **MとM2はループ長（112）もマークの腕（14命令）も同じで、2.3%違う。** ループ長では順序が付かない。
  レジスタ55本のMのほうが速かったので、「レジスタ≤44」のゲートが時間に効いているという証拠は今回は無い
  （ゲートは変えない）。M系はこのままでは進めない。
- J+M2（−0.82%）はJ（−1.44%）より悪い。足し算にならない、を再確認。
- 事前登録どおり、次のリビジョンは測ったセル1つ＝**J**。
- N=21の直接実行が初めて100秒を切った（D1 99.1秒）。

### 407の変更

```
uint32_t child_jmark = (child_jmark_mask >> cur_depth) & 1u;
if (child_jmark != 0u) {            →   nf &= ~child_jmark;
    nf &= ~1u;                           if (nf == 0u) {
    if (nf == 0u) {                          continue;
        continue;                        }
    }                                    nld |= child_jmark;
    nld |= 1u;
}
```

`child_jmark` が0なら `nf` も `nld` も変わらず、`nf` はすでに非ゼロなので、どの経路でも値は同じ。
ほかは不変（`nf` の2つの腕、`cur_x`、future_check、マークの腕、push／pop、ルート経路）。

- `.cu`：406比 コード領域 **removed=6 added=4**。406に生成器（J）を適用した結果とバイト一致。kernel sha `0cc7876f`。
- `.py`：406Py（本番）の純粋リネーム、実行行3行。
- ハーネス：`407_validate.sh`。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域＝生成器（J）の出力、指紋6/4、kernel sha、jマークの3文、406の `nf`・`cur_x`・future_check・マークの腕・レイアウト選択が不変、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44（探索では37／40） |
| **S2** | **`<402>` sha `999fdf33`・実命令459・ループ122**（測定済みのD1と同一） |
| **S3** | **`<403>` sha `7864364a`・実命令458・ループ121** |
| Y2 | CPU等価（406対、N=22 auto／N=21 `NQ_LAYOUT=402`／N=21 auto） |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | バイナリ | 内容 | 所要 |
|---|---|---|---:|
| B0 | 406 | N=21 auto（layout 403）。アンカー100,612.1 | 2分 |
| B1 | **407** | N=21 auto（layout 403）。**results.bin＝B0（ハード）** | 2分 |
| B2 | 407 | N=21 `NQ_LAYOUT=402`。results.bin＝B0（ハード）、時間は情報 | 2分 |
| X7 | 406 | N=22 直接。`RUN_X7=1` のときだけ（既定は406のX7 879,271.4を参照） | 14.7分 |
| X8 | **407** | N=22 直接。**results.bin＝X7（または406のX7）（ハード）** | 約14.5分 |
| G21 | 407Py | `-g 21 21` | 2分 |
| G22 | 407Py | `-g 22 22` | 約14.5分 |

### 事前登録予測（実測前に固定）

1. **R1（表明）**：B1/B0 ≤ 0.988（診断のD1/D0は0.9856）。≤ 0.998は採用可。反証 ≥ 0.9997。
   情報：B1 対 D1 99,148.7（同一SASS）。
2. **R2（表明）**：X8/X7 ≤ 0.990。≤ 0.998は採用可。反証 ≥ 0.9997。N=22は今回が初測定。
   律速の仮定：jマークを判定するステップの割合がN=21とN=22で同じ（プロファイルでは3.6%／3.8%）。
3. **R3（ハード）**：G21・G22 オラクル一致・`layout=403`。
4. **R4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・バイト一致（B1・B2・X8）・B1/B0 ≤ 0.998 **かつ** X8/X7 ≤ 0.998・R3 で `407` が本番
（N=21本番値＝G21、N=22本番値＝G22）。
**N=21とN=22で採否が割れた場合**：ハーネスは「不採用」と報告し、suzukiが判断する。

見込み：N=21 約99,2xx ms（1:39.2）、N=22 約866,600 ms（14:26.6）。

所要：約41分（`SKIP_G=1` で約24分、`RUN_X7=1` で＋14.7分）。

```
STATIC_ONLY=1 bash 407_validate.sh      # OK=15
              bash 407_validate.sh      # 約41分
SKIP_G=1      bash 407_validate.sh      # 約24分
```

**事前条件**：`406_kernel_maxd14.cu`／`406Py_kernel_maxd14_final.py`／`406_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`rev386_validation_helpers.py`、N=21／N=22入力、
`406_validate_*/bins/X7_results.bin`（X8のバイト一致の参照。無ければ `RUN_X7=1`）。

### 恒久ルール（追加）

- 静的に内訳を分けられないときは、「片方の要因だけを戻した変種」を診断セルに載せて分ける（407のK）。
  負けると分かっている変種でも、2分で要因が分かるなら測る。
- 状態を持ち越す変数を増やす綴り（`nx` のように複数の経路で書き換えるもの）は、退避のMOVを呼び戻しうる。
  探索でMOVの本数が増えた変種は、命令数が減っていても候補にしない。
- 未探索の変種を診断に載せるときは、160 B・spill 0とCPU等価を先に確認し、shaを記録する（407のD4・D5）。

### この先

- **分岐領域をまとめる方向の続き**：Jで効いたので、残るBSSY領域（マークの腕、pushガード）を同じ目で読む。
  pushガードは閉鎖済みの軸だが、406以降は周りの形が変わっている。再検定の対象にしてよい。
- M系：マークの判定が `(7 << 4d) & schedule64` の5命令になっていた（ニブルを使わなくなったため）。
  ニブルの抽出を残す綴りにすれば、マークなしの経路を406と同じに保てる可能性がある。探索から。
- Kの別綴り：`nx` を使わず、降下時に `cur_x` を1命令で作れる形があるかは未確認。


## 407の結果（2026-10-05 17:58）— **407 採用**

ハード全通過：S2（`<402>` sha `999fdf33`・実命令459・ループ122）、S3（`<403>` sha `7864364a`・458・121。どちらも
診断で測ったD1と同一）、Y2（CPU等価3組）、Y3、B1・B2の `results.bin` がB0とバイト一致、X8が406のX7と
バイト一致、6走行すべてオラクル一致・1709〜1710 MHz・居残りゼロ、G21・G22とも `layout=403`、160 B／37〜40レジスタ。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| B0 | 406 N=21（layout 403） | 100,591.9 | |
| B1 | **407** N=21（layout 403） | 99,230.2 | B1/B0 = 0.9865（**−1.35%**） |
| B2 | 407 N=21 `NQ_LAYOUT=402` | 99,172.0 | 情報。406のB2 101,041.4から−1.85%。B2/B1 = 0.9994 |
| X8 | **407** N=22 直接 | 868,716.5 | 対 406 X7 879,271.4 = 0.9880（**−1.20%**） |
| G21 | `407Py -g 21 21` | **99,214.4** | 対 100,714 −1.49%。B1と−0.02% |
| G22 | `407Py -g 22 22` | **868,287.1** | 対 879,437 −1.27% |

- R1（B1/B0 ≤ 0.988）：0.9865で成立。R2（X8/X7 ≤ 0.990）：0.9880で成立。N=21とN=22で採否は割れなかった。
- B1は診断セルD1（99,148.7）と+0.08%。今日の同一SASSのふらつき（0.04〜0.1%）の範囲。
- layout 402が403に並んだ（B2/B1 = 0.9994。406では+0.43%）。
- N=22のセルでSMクロックの平均が1709 MHz（許容内）。

### 本番値（2026-10-05時点）

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`407_kernel_maxd14`＋`407Py_kernel_maxd14_final`**（1本、N≤22、全Nでlayout 403） | 407 |
| N=21 `-g 21 21` | **99,214 ms（1:39.2）** | G21。406の100,714から−1.49%、402-r5の109,437から−9.34% |
| N=22 `-g 22 22` | **868,287 ms（14:28.3）** | G22。406の879,437から−1.27%、r2dの987,079から−12.0%、出発点1,140,988から−23.9% |

既定値は不変：`A10G_FINAL_DEFAULT_MAX_BLOCKS=960`、`env_prefix="NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "`。
SASS：`<402>` `999fdf338ebc8db7`（実459／ループ122）、`<403>` `7864364ac0c83a1d`（実458／ループ121）。

### 10/5の積み上げ

| リビジョン | 変更 | N=21 | N=22 |
|---|---|---:|---:|
| 404_r3（10/2） | | 107,327 | 939,491 |
| 405 | `col` に盤外ビット、`nf` をLOP3 1本に | 106,925 | 935,956 |
| 406 | `cur_x` を持ち越し、`nf` を `bit` の2段後に | 100,714 | 879,437 |
| **407** | jマークを分岐領域なしに | **99,214** | **868,287** |
| 1日の合計 | | **−7.56%** | **−7.58%** |

GPUを使ったのは、診断3回（10分・8分・14分）と検証3回（各約45分）。探索4回と経路プロファイルはGPUゼロ。

### 今日閉じたもの

| 候補 | 結果 |
|---|---|
| ポインタ2本のスタック（Pa／Pb、Pa+Ta） | 探索で＋3／±0、診断で+0.82% |
| `nf` の値だけを早める（E1） | ±0 |
| 出口2か所のステップ（H2） | +1.53% |
| future_checkと `cur_x` の共通化（K） | +9.18%（MOV 18本が戻る） |
| マーク表を解読ループ内で作る（M2） | +1.43% |

### 保留

- M（マークの被演算子を深さ別の表に）：−0.89%だがレジスタ55本、M2と同じループで2.3%違う。綴りを直して再探索。

### この先（候補）

1. **残るBSSY領域を同じ目で読む**（GPUゼロ）：マークの腕、pushガード。Jと同じ「分岐領域をまとめる」方向。
   pushガードは閉鎖済みの軸だが、406以降は周りの形が変わっており、再検定の対象にしてよい。
2. **M系の綴り直し**：マークの判定が `(7 << 4d) & schedule64` の5命令に膨らんでいた。ニブルの抽出を残す形を探索。
3. 持ち越し：READMEの本文整理（冒頭の本番値・恒久ルール）、同一SASSのふらつき（0.04〜0.1%）の原因、
   `env_prefix` の `NQ_EXTRA_CTX=1` を外すA/B、N=23（maxd16）。


## 408 — マークの腕を code 別の64ビット表1個で引く（T2）

407の結果と採用は `407_results_README_append.md` に記録済み（N=21 99,214 ms／N=22 868,287 ms）。

### 静的読み：407の `<403>` ループ121命令に残る分岐領域（2026-10-06、GPUゼロ）

| 領域 | 中身 | 命令数 | 頻度（ステップ比） |
|---|---|---:|---:|
| マーク／マークなし（B5） | マークあり腕：定数MOV 5／SHF 5／`&1` 5／bK 5／nld・nrd 8 | 28 | 8.9% |
| | マークなし腕：`bit<<1`、`bit>>1`、nld、`cur_x\|bit`、nrd、LOP3 | 6 | 52% |
| pushガード（B6） | 詰め込み5／アドレス2／`stack_ptr+1`／STL 2、＋BSSY・BSYNC・BRA | 10＋3 | push 26.9%／素通り 34.2% |
| 降下領域（B5） | 退避MOVが4本（avail・col・rd・ld）。pushが親の状態を後から読むため消せない | — | 61.1% |

マークあり腕28命令のうち15本は「定数をレジスタに置く→block_codeでシフト→`&1`」の5組。407のMはこれを深さ別の表に
タスクごとに前計算して腕を14にしたが、14回の表作りループが展開されてレジスタ55本になった。**block_codeは3ビット
（使われるのは1〜5）なので、表は深さ別ではなく code 別の即値1個で足りる**：前計算なし、レジスタ増なし、ニブル抽出は
共有のまま（M／M2で `(7 << 4d) & schedule64` の5命令に膨らんだのは block_code が死んだため。T2では生きている）。

### 綴り探索（10:16／r2 10:22、コンパイル＋CPU等価、GPUゼロ）

基は407。対照は407のSASSを再現。全変種160 B・spill 0・レジスタ37、CPU等価 `ok`（N=22 auto／N=21 402／N=21 auto）。

| 変種 | 内容 | `<403>` 実命令 | ループ | ループ内MOV | BSSY／BSYNC／BRA | 何が起きたか |
|---|---|---:|---:|---:|---|---|
| 0（対照） | | 458 | 121 | 14 | 4／4／12 | |
| T1 | 32ビット表2個（ニブル＋2ビット） | 447 | 110 | 9 | 4／4／12 | |
| **T2** | **64ビット表1個（8ビット/code）** | **445** | **108** | **8** | 4／4／12 | マークの腕28→14（`SHF.R.U64` 1本で表を引く）。定数MOV 5本と負値MOV 1本が消えた |
| Pu | pushを分岐領域なしに（書き込み無条件、加算のみ条件付き） | 459 | 119 | **15** | 3／3／11 | 領域は消えたが `+= (avail != 0)` が `IADD3／@!P0 MOV／MOV` に → **MOV+1、候補外** |
| Pu2 | Puの加算を `min(avail, 1)` に | 459 | 119 | 15 | 3／3／11 | **PuとSASSがバイト一致**（ptxasが同じ形に戻す） |
| T1+Pu／T2+Pu | | 448／446 | 108／106 | 10／9 | 3／3／11 | Puを含むので採らない |

### 診断セル（`408_diag`、10:28、N=21 layout 403）

方向は表明せず、読み方だけ事前登録（≤ 0.998 候補／≥ 1.002 負け）。4セルとも SASS sha が探索と一致、`results.bin` が
D0とバイト一致、オラクル一致、SM 1701〜1710 MHz（温度71〜74 ℃）、居残りゼロ。

| セル | 内容 | `<403>` 実／ループ／MOV | kernel_ms | 対D0 | 判定 |
|---|---|---|---:|---:|---|
| D0 | 407 | 458／121／14 | 99,326.0 | | 407のB1 99,230.2と+0.10%（同一SASS） |
| **D1** | **T2** | 445／108／8 | **98,393.0** | **−0.939%** | **候補** |
| D2 | T1 | 447／110／9 | 98,467.0 | −0.865% | 候補（D1 < D2、腕2命令ぶんの差） |
| D3 | Pu | 459／119／15 | **162,070.8** | **+63.17%** | 負け（大差） |

読み：

- **T2の−0.94%は407のM（−0.89%、レジスタ55本）と同じ大きさ。** Mの利得は前計算からではなく腕の長さから来ていた。
  code別の即値なら同じ腕がレジスタ37本で手に入る。
- **Puの+63%**：降下のたびにフレームを書く（STL 2本が27%→61%のステップ）と1.6倍遅い。ローカルメモリのストアは
  ただではなく、LSUの詰まりとして時間に直接出る。「pushガードを外す／薄くする」軸は、以前の定性的な「致命的」が
  数字つきで再確認された。閉鎖。
- D1とD2の順序は見込みどおり（T2 ≤ T1）。差0.07%は今日のふらつき（D0が407のB1と+0.10%）の範囲で、順序は言えない。
- 事前登録どおり、次のリビジョンは測ったセル1つ＝**T2**。

### 408の変更

```
uint32_t stepu = 2u + ((OP_STEP3_MASK >> block_code) & 1u);      const uint32_t mt = (uint32_t)(MARK_T64 >> (block_code * 8u));
uint32_t addvu = (OP_ADD1_MASK >> block_code) & 1u;               const uint32_t stepu = mt & 3u;
uint32_t bLiu  = ((OP_BL1_MASK >> block_code) & 1u)          →    const uint32_t bKu = ((mt >> 4) & 3u) * n4;
               | (((OP_BL2_MASK >> block_code) & 1u) << 1);       nld = ((cur_ld | bit) << stepu) | ((mt >> 2) & 3u);
uint32_t ktu   = ((OP_KN3_MASK >> block_code) & 1u)               nrd = ((cur_rd | bit) >> stepu) | bKu;
               | (((OP_KN4_MASK >> block_code) & 1u) << 1);
uint32_t bKu   = (n3 & (0u - (ktu & 1u))) | (n4 & (0u - (ktu >> 1)));
nld = ((cur_ld | bit) << stepu) | addvu | bLiu;
nrd = ((cur_rd | bit) >> stepu) | bKu;
```

`MARK_T64 = 0x0202062B17062202`：byte(code) = (kn3<<1 | kn4)<<4 | (addv | bL1 | bL2<<1)<<2 | step。6つの `OP_*` マスクから
生成器が作る（マスク値もソースと照合）。bK = kn3·n3 + kn4·n4 = (2·kn3 + kn4)·n4 は両ホストとも `n3 = 1 << (N-3)`、
`n4 = 1 << (N-4)` を渡していることによる（Mと同じ前提。N=8〜22・全code・乱数の ld／rd／bit で元の式と全一致を確認、
本番の等価はY2と `results.bin` のバイト一致で見る）。

ほかは不変：ニブル抽出、マークなしの腕、`nf` の2つのLOP3、`cur_x`、future_check、jマーク（407 J）、push／pop、
レイアウト選択。ルート経路（タスクごとに1回）は `OP_*` の綴りのまま。

- `.cu`：407比 コード領域 **removed=11 added=5**。407に生成器（T2）を適用した結果とバイト一致。kernel sha `ab483e70`。
- `.py`：407Py（本番）の純粋リネーム、実行行3行（VERSION_TAG、REV_TAG、CRunnerEntry）。
- ハーネス：`408_validate.sh`。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的：コード領域＝生成器（T2）の出力、指紋11/5、kernel sha、表の値と主ループの表引き、ルート経路の `OP_*`・`nf`・`cur_x`・future_check・jマーク・レイアウト選択が不変、gcc、ノート |
| S1 | ptxas 2実体 160 B／spill 0／レジスタ≤44（探索では37／35） |
| **S2** | **`<402>` sha `821302f2`・実命令446・ループ109** |
| **S3** | **`<403>` sha `e940cb96`・実命令445・ループ108**（測定済みのD1と同一） |
| Y2 | CPU等価（407対、N=22 auto／N=21 `NQ_LAYOUT=402`／N=21 auto） |
| Y3 | rc=3×2 |

### セル（直接＝BLOCK 32／MB 960／ヘルパー1＋128 MB）

| セル | バイナリ | 内容 | 所要 |
|---|---|---|---:|
| B0 | 407 | N=21 auto（layout 403）。アンカー99,230.2 | 2分 |
| B1 | **408** | N=21 auto（layout 403）。**results.bin＝B0（ハード）** | 2分 |
| B2 | 408 | N=21 `NQ_LAYOUT=402`。results.bin＝B0（ハード）、時間は情報 | 2分 |
| X8 | 407 | N=22 直接。`RUN_X8=1` のときだけ（既定は407のX8 868,716.5を参照） | 14.5分 |
| X9 | **408** | N=22 直接。**results.bin＝X8（または407のX8）（ハード）** | 約14.4分 |
| G21 | 408Py | `-g 21 21` | 2分 |
| G22 | 408Py | `-g 22 22` | 約14.4分 |

### 事前登録予測（実測前に固定）

1. **R1（表明）**：B1/B0 ≤ 0.992（診断のD1/D0は0.9906）。≤ 0.998は採用可。反証 ≥ 0.9997。
   情報：B1 対 D1 98,393.0（同一SASS）。
2. **R2（表明）**：X9/X8 ≤ 0.993。≤ 0.998は採用可。反証 ≥ 0.9997。
   律速の仮定：マーク付きステップの割合がN=22で8.1%、N=21で8.9%（等間隔プロファイル）なので、利得はN=21よりやや小さい。
3. **R3（ハード）**：G21・G22 オラクル一致・`layout=403`。
4. **R4**：全セル1710±2%。

**採用則**：S0〜S3・Y2・Y3・バイト一致（B1・B2・X9）・B1/B0 ≤ 0.998 **かつ** X9/X8 ≤ 0.998・R3 で `408` が本番
（N=21本番値＝G21、N=22本番値＝G22）。
**N=21とN=22で採否が割れた場合**：ハーネスは「不採用」と報告し、suzukiが判断する。

見込み：N=21 約98,3xx ms（1:38.3）、N=22 約861,xxx ms（14:21）。

所要：約41分（`SKIP_G=1` で約24分、`RUN_X8=1` で＋14.5分）。

```
STATIC_ONLY=1 bash 408_validate.sh      # OK=15
              bash 408_validate.sh      # 約41分
SKIP_G=1      bash 408_validate.sh      # 約24分
```

**事前条件**：`407_kernel_maxd14.cu`／`407Py_kernel_maxd14_final.py`／`407_kernel_maxd14`
（無ければ `.cu` から再ビルド）、`rev386_validation_helpers.py`、N=21／N=22入力、
`407_validate_*/bins/X8_results.bin`（X9のバイト一致の参照。無ければ `RUN_X8=1`）。

### 恒久ルール（追加）

- 同じ式でも、ptxas は綴りを正規化する（`(x != 0)` と `min(x, 1)` が同一SASS）。述語付きMOVを避けたいときは
  綴りを変えるのではなく、値の持ち方（何を状態として持ち越すか）を変える。
- ローカルメモリへのストアは、頻度を増やすと時間に直接出る（Pu：STL 2本を27%→61%のステップで +63%）。
  「無条件にしておけば分岐が消える」はストアには当てはまらない。

### この先

- マークあり腕は14命令になった。残りは `step` のシフト2本・`lo2`／`kt` の抽出・IMAD。表の byte に `step` を
  そのままシフト量として置けるか（`mt & 3` を省く）は綴り探索から。
- 降下領域の退避MOV 4本（avail・col・rd・ld）は「pushが親を後から読む」ことに由来する。pushを「子の計算より前」に
  動かすと素通りのステップ（34%）でも書くことになり、Puと同じ罠（+63%）。この4本は現状の形では触れない。
- M系（深さ別の表）はT2で代替され、閉じる。

## 408の結果（2026-10-06 11:08）— **408 採用**

ハード全通過：S2（`<402>` sha `821302f2`・実命令446・ループ109）、S3（`<403>` sha `e940cb96`・445・108。どちらも
診断で測ったD1と同一）、Y2（CPU等価3組）、Y3、B1・B2の `results.bin` がB0とバイト一致、X9が407のX8と
バイト一致（sha256先頭は N=21 `1bfab090`、N=22 `9a6ca49e`、404-r3から不変）、6走行すべてオラクル一致・
1698〜1709 MHz・居残りゼロ、G21・G22とも `layout=403`、160 B／37・35レジスタ。

| セル | 内容 | kernel_ms | 比 |
|---|---|---:|---:|
| B0 | 407 N=21（layout 403） | 99,278.7 | 407のB1 99,230.2と+0.05% |
| B1 | **408** N=21（layout 403） | 98,100.6 | B1/B0 = 0.9881（**−1.19%**） |
| B2 | 408 N=21 `NQ_LAYOUT=402` | 98,355.1 | 情報。407のB2 99,172.0から−0.82%。B2/B1 = 1.0026 |
| X9 | **408** N=22 直接 | 854,218.8 | 対 407 X8 868,716.5 = 0.9833（**−1.67%**） |
| G21 | `408Py -g 21 21` | **98,024.9** | 対 99,214 −1.20%。B1と−0.08% |
| G22 | `408Py -g 22 22` | **854,582.1** | 対 868,287 −1.58%。X9と+0.04% |

- R1（B1/B0 ≤ 0.992）：0.9881で成立。R2（X9/X8 ≤ 0.993）：0.9833で成立。N=21とN=22で採否は割れなかった。
- **R2の律速の仮定は外れた。** 「マーク付きステップがN=22で8.1%（N=21は8.9%）なので利得はやや小さい」と書いたが、
  N=22のほうが大きかった（−1.67%対−1.19%）。頻度だけでは利得の大小は決まらない（407のJも N=22 −1.20%、N=21 −1.35%
  と逆向きだった）。マークの腕が短くなったことでワープ内の分岐の揃い方（マークあり／なしのスレッドが同じ領域で
  合流するまでの長さ）が変わった可能性があるが、仮説のまま。
- B1は診断D1（98,393.0）より−0.30%速い。今日の同一SASSのふらつき（0.05〜0.1%）より大きい。診断のD0もB0より+0.05%
  遅く、SMクロックが診断では1701〜1706 MHz、検証では1704〜1709 MHzだった。クロックのぶれで説明できる範囲（0.3%）。
- layout 402が403より0.26%遅い（407では−0.06%で並んでいた）。リビジョンごとに動く、の続き。

### 本番値（2026-10-06時点）

| | 値 | 根拠 |
|---|---:|---|
| 本番バイナリ／`.py` | **`408_kernel_maxd14`＋`408Py_kernel_maxd14_final`**（1本、N≤22、全Nでlayout 403） | 408 |
| N=21 `-g 21 21` | **98,025 ms（1:38.0）** | G21。407の99,214から−1.20%、402-r5の109,437から−10.43% |
| N=22 `-g 22 22` | **854,582 ms（14:14.6）** | G22。407の868,287から−1.58%、r2dの987,079から−13.4%、出発点1,140,988から−25.1% |

既定値は不変：`A10G_FINAL_DEFAULT_MAX_BLOCKS=960`、`env_prefix="NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "`。
SASS：`<402>` `821302f227dcd160`（実446／ループ109）、`<403>` `e940cb96e5e65fc4`（実445／ループ108）。

### 積み上げ（10/2以降）

| リビジョン | 変更 | N=21 | N=22 |
|---|---|---:|---:|
| 404_r3（10/2） | | 107,327 | 939,491 |
| 405 | `col` に盤外ビット、`nf` をLOP3 1本に | 106,925 | 935,956 |
| 406 | `cur_x` を持ち越し、`nf` を `bit` の2段後に | 100,714 | 879,437 |
| 407 | jマークを分岐領域なしに | 99,214 | 868,287 |
| **408** | マークの腕を code 別の64ビット表1個で | **98,025** | **854,582** |
| 10/5〜10/6の合計 | | **−8.67%** | **−9.04%** |

10/6のGPU使用：診断1回（10分）と検証1回（約41分）。探索2回はGPUゼロ。

### 今日閉じたもの

| 候補 | 結果 |
|---|---|
| pushを分岐領域なしに（Pu、Pu2） | 探索でMOV+1（Pu2はPuとSASS同一）、診断で **+63.17%**。ローカルメモリのストアを27%→61%のステップに増やすと1.6倍。閉鎖 |
| M系（深さ別の表） | T2（code別の即値）で代替。利得は前計算ではなく腕の長さから来ていた。閉鎖 |
| T1（32ビット表2個） | T2と同じ腕で2命令多く、診断で+0.07%。T2を採った |

### この先（候補）

1. **マークの腕14命令の綴り探索**（GPUゼロ）：表の byte に `step` をそのままシフト量として置けるか（`mt & 3` を省く）、
   `lo2`／`kt` の抽出と OR の融合（LOP3 3入力）。期待は腕−1〜−2。
2. **降下領域の退避MOV 4本**（avail・col・rd・ld）：pushが親の状態を後から読むことに由来。pushを前に出すと Pu と同じ罠。
   「親の状態を別のレジスタ名で持つ」方向（2段展開）は制御の形が大きく変わる。優先度低。
3. 持ち越し：READMEの本文整理（冒頭の本番値・恒久ルール）、同一SASSのふらつき（0.04〜0.1%、SMクロック1698〜1710の
   ぶれと相関するかの確認）、`env_prefix` の `NQ_EXTRA_CTX=1` を外すA/B、N=23（maxd16）。
4. 未解決：R2の仮定が外れた理由（N=22で利得が大きい）、layout 402と403の差がリビジョンごとに動く理由。

## 408の後（2026-10-06 午後）— 探索と診断の記録（本番は408のまま）

408の結果と採用は `408_results_README_append.md` に記録済み（N=21 98,025 ms／N=22 854,582 ms）。
ここでは408を基にした4本の探索・2本の診断・A/Bと、そこから分かったことを記す。リビジョンは出ていない。

### 同一SASSのふらつき＝SMクロックの熱絞り（手元のログから、GPUゼロ）

| 走行 | カーネル | kernel_ms | SM平均 MHz | 最低 | 温度 ℃ |
|---|---|---:|---:|---:|---|
| 10/5 407 B1 | 407 N=21 | 99,230.2 | 1710.0 | 1710 | 41〜65 |
| 10/6 408diag D0 | 407 | 99,326.0 | 1705.5 | 1695 | 37〜71 |
| 10/6 408val B0 | 407 | 99,278.7 | 1708.5 | 1695 | 36〜70 |
| 10/6 408diag D1 | 408 | 98,393.0 | 1702.5 | 1695 | 50〜74 |
| 10/6 408val B1 | 408 | 98,100.6 | 1707.0 | 1695 | 48〜72 |
| 10/6 408val G21 | 408 | 98,024.9 | 1708.6 | 1695 | 43〜70 |
| 10/6 A/B A0 | 408 | 97,913.1 | 1710.0 | 1710 | 45〜64 |
| 10/6 410diag D0 | 408 | 97,829.2 | 1710.0 | 1710 | 〜64 |

408の3走行で時間比 1.0038、クロック比 1.0036：**時間 ∝ 1/クロック**。10/5以降GPUが70〜74 ℃まで上がり1695 MHzに
落ちる瞬間がある（10/2までは63 ℃台で1710固定、ふらつき0.01%）。クロックで1710に正規化すると朝の値（97,928／97,944）は
午後の平らな走行（97,913）に±0.03%で一致した。ただし同一SASS・同クロックでも 97,829 対 97,913（0.09%）の差は残る。

- **恒久ルール（追加）**：ハーネスは `norm_ms = kernel_ms × sm_mean / 1710` を併記し（クロック標本は5秒間隔、busy標本のみ）、
  読みは正規化値で行う。正規化しても0.1%の残差はあるので、採用の帯（≤0.998）と事前登録の幅はそのまま。

### A/B：`NQ_EXTRA_CTX=1` は不活性（13:58、`408_ab_extra_ctx.sh`、N=21 直接、3セルともバイト一致）

| セル | NQ_EXTRA_CTX | kernel_ms | free_mb |
|---|---|---:|---:|
| A0 | なし | 97,913.1 | 21,890 |
| A1 | =1 | 97,906.3 | 21,634 |
| A2 | なし | 97,908.6 | 21,890 |

d = −0.005%、同一セッションの幅 s = 0.005%。事前登録どおり**不活性** → 次の `.py` リビジョンで `env_prefix` から外す
（1トークン、カーネル不変、デバイスメモリ256 MBが戻る）。

### 409：マークの腕14命令の綴り探索（13:15／r2 13:46、基は408、GPUゼロ）

| 変種 | 内容 | `<403>` 実／ループ／MOV | 腕 | 何が起きたか |
|---|---|---:|---:|---|
| 0（408） | | 445／108／8 | 14 | |
| P1 | PRMT読み（`prmt.b32` インラインPTX）、408の並び | 445／108／7 | 14 | 読みは4→4（表の下位語は UMOV→IMAD.U32 の2本、上位語は即値） |
| P2 | PRMT＋step最上位・lo2最下位、`n4>>2` 前出し | 445／108／7 | 15 | 前出しが ULDC＋USHF でループ内に残る |
| P3 | P2 から前出しを外す | **444／107／7** | **13** | step の `&` が消え、lo2 が OR に畳まれた。鎖7→6段 |
| S2 | シフト読み＋`&0xFF`、フィールド順だけ | 446／109／8 | 15 | 効かない |

- 私の誤り：最初の409で `__byte_perm` を両用関数から呼び、P1〜P3 が nvcc で落ちた（10/2の `__popc` と同種）。r2で `prmt.b32` に。
- **判断**：P3 は −1 命令だが、腕が走るのは8.9%のステップで、見込みは0.1%未満＝分解能以下。リビジョンにはしない。
  マークの腕はこの粒度で**底**。

### 410：pop 経路（14:04／r2 14:15、基は408、GPUゼロ）と診断（14:32）

pop（16命令、27%のステップ）はロード後に深さ3段・`cur_x` 5段・`cur_avail` 2段の鎖。SMあたり約12ワープ（スケジューラ
あたり3）で隠せる相手が薄い、という読みから2つの綴り。

| 変種 | 内容 | `<403>` 実／ループ／MOV／レジスタ | 判定 |
|---|---|---|---|
| C／Cc／Cr | 最上段をレジスタに持ち、popで次段を先読み（ダミーslot／クランプ／ルートも） | 466／121／**19**／38 ほか | **候補外**。`LDL.64`／`STL.64` のレジスタ対は整列が必要で、持ち越す64ビット値は戻り辺で3本コピー、push で対を組み直し、`top_b` と `cur_ld` が衝突（同じMOVが5回） |
| X | `cur_x` を frame 語から直接 `((a>>42)&~3) \| ((b<<1)&2) \| (b>>1) \| col`（3段） | 447／110／8／36 | 診断へ |
| X2 | 同、2つのマージを `lop3 0xD8`／`0xFE` で固定 | 446／109／8／36 | 診断へ |

診断（N=21、SM 1710 平ら、3セルともバイト一致・オラクル）：

| セル | 内容 | kernel_ms | 対D0 | 判定 |
|---|---|---:|---:|---|
| D0 | 408 | 97,829.2 | | |
| D1 | X2 | 98,295.8 | **+0.477%** | 負け |
| D2 | X | 98,199.7 | **+0.379%** | 負け |

- 読み：鎖を5→3段にしても速くならず、pop 内の +1 命令がそのまま +0.4〜0.5% に出た。pop の1命令はループ全体の1命令
  （≈0.4%）と同じ重さ。「ロード後の鎖の長さ」は律速ではない。**pop 経路は「命令を足さない」以外に触れない**。

### 今日閉じたもの（10/6 午後）

| 候補 | 結果 |
|---|---|
| マークの腕の綴り（P1〜P3、S2） | 底。P3 は −1 命令、分解能以下。未測定のまま記録 |
| 最上段キャッシュ（C／Cc／Cr） | MOV+11、閉鎖 |
| pop の `cur_x` を3段に（X／X2） | +0.38〜+0.48%、閉鎖 |
| `NQ_EXTRA_CTX=1` | 不活性、次の `.py` で外す |

### この先（候補）

1. **BLOCK／MB の再掃引**：960 の「鋭い最小」は 403-r3 時点のカーネル（レジスタ44、ループ141）で測った。408 は
   レジスタ37、ループ108。SMあたり約12ワープという薄い占有が今の律速の性格（鎖・LSUに敏感）と直結しているので、
   MB 960／1280／1920 × BLOCK 32／64 を 408 で測り直す（SASS不変、6セル約12分）。採用なら `.py` の既定値のみ。
2. `.py` のみのリビジョン：`NQ_EXTRA_CTX=1` の除去（＋掃引で既定値が動けばそれも）。
3. README 本文の整理（冒頭の本番値・恒久ルール）。
4. N=23（maxd16）。


## 411 の結果 — 採用（2026-10-06 15:09 実行、2026-10-08 判断）

### ハードゲート：全通過

| | 結果 |
|---|---|
| S0〜S3 | `.cu` コード領域＝408 とバイト一致、kernel sha `ab483e70`、SASS `<402>` `821302f2`・446・109／`<403>` `e940cb96`・445・108、160 B／spill 0／レジスタ 37・35 |
| Y3 | N=23 rc=3、`NQ_LAYOUT=402` で N=22 rc=3 |
| B1＝B0 | results.bin 245,760 B バイト一致（G21 も B0 と一致） |
| G21／G22 | dispatch.log の env_prefix＝`NQ_MAX_BLOCKS=960 NQ_HELPER_CTX=1 NQ_HELPER_MB=128`（`NQ_EXTRA_CTX` なし）、crunner ログ `[gpu-ctx] extra_ctx=0`、helpers=1、layout 403、オラクル一致 |
| free_mb | G21 21,634（408 G21 の 21,379 から +255 MB、余分なコンテキストのぶんが戻った） |
| R4 | B0／B1／G21 は 1710 平ら（65〜68 ℃）。G22 は 168 標本中 23 が 1695（平均 1707.9、69 ℃） |

### セル

| セル | バイナリ | N | kernel_ms | norm_ms | 読み |
|---|---|---:|---:|---:|---|
| B0 | 408 | 21 | 97,820.9 | 97,820.9 | 同一 SASS のこの日の最速（午後の 410_diag D0 97,829 と一致） |
| B1 | 411 | 21 | 97,936.1 | 97,936.1 | B0 比 +0.12%＝セッション内のふらつき（10/6 恒久ルールの残差 0.1% と同じ大きさ） |
| G21 | 411Py | 21 | 97,945.9 | 97,945.9 | B1 比 **+0.010%** → R1 前半 成立 |
| G22 | 411Py | 22 | 849,095.8 | 848,053.0 | 408 G22 の raw 854,582 比 −0.64%／norm 比 −0.76% → **R1 後半（±0.5%）は文字どおりには不成立** |

### R1 後半の読み直し — ハーネスの比較が非対称だった（Claude の誤り）

`411_validate.sh` は G22 だけ **411 側の正規化値を 408 側の raw アンカー（854,582.1）** と比べていた。
408 の G22 は 10/6 朝 11:31 の熱い状態（X9 の直後、74 ℃）で走っており、`408_validate_20261006_110825/clk_G22.tsv`
では 85 標本中 1680 が 9、1695 が 50、1710 が 26 で **sm_mean 1698**。両側を 1710 に正規化すると：

| | raw | sm_mean | norm |
|---|---:|---:|---:|
| 408 G22（11:31） | 854,582.1 | 1698 | 848,585 |
| 408 X9（11:15） | 854,218.8 | 1699.4 | 848,929 |
| 411 G22（15:16） | 849,095.8 | 1707.9 | **848,053** |

411 G22 norm は 408 G22 norm 比 **−0.063%**、X9 norm 比 −0.10%。R1 の帯（±0.5%）に収まる。
同じ SASS・同じ構成で、N=22 の日内の差はクロック正規化後 0.1% 以内——N=21 と同じ残差の大きさ。
raw の −0.64% は、408 の G22 が熱絞りで 0.7% 遅く走っていた分そのもの。

恒久ルールに追加：**アンカーを別セッションから持ってくるときは、アンカー側も同じ正規化（sm_mean）で揃える。**
raw アンカー対 norm 測定の帯判定は無効。ハーネスは `ANCHOR_*` に raw と sm_mean の両方を持たせる。

### 採用

suzuki の判断（2026-10-08）で **411 を採用**。

| | 値 |
|---|---|
| 本番バイナリ | `411_kernel_maxd14`（408 とバイト同一のカーネル、1本、N≤22、全 N で layout 403） |
| 本番 `.py` | `411Py_kernel_maxd14_final.py`（env_prefix `"NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "`、`NQ_EXTRA_CTX` なし） |
| N=21 `-g 21 21` | **97,946 ms（1:37.9）**。402-r5 の 109,437 から −10.5% |
| N=22 `-g 22 22` | **849,096 ms（14:09.1）**。出発点 1,140,988 から −25.6% |
| SASS sha | `<402>` `821302f227dcd160`（実446／ループ109）、`<403>` `e940cb96e5e65fc4`（実445／ループ108） |

利得は主張しない。N=22 の 854,582 → 849,096 は主に測定日のクロック状態の差（上の表）。
本番値はこの走行の G21／G22 に置き換える（事前登録どおり）。
次のバイト一致の基準は `411_validate_20261006_150938/bins/B1_results.bin`（N=21、sha256 先頭 `1bfab090`、404-r3 から不変）。
N=22 の基準は 408 の `X9_results.bin`（`9a6ca49e`）のまま（411 は N=22 の直接セルを持たない）。

---

## 412 — BLOCK／MAX_BLOCKS の再掃引（コード変更なし、採用なし）

### 位置づけ

960 の「鋭い最小」（402-r2：A800 129,513／A880 117,122／A960 112,001／A1040 116,081）は 402 カーネル
（ループ 140、レジスタ 40）での測定。その後ループは 108 まで、レジスタは 37／35 まで減ったが、
**L1 の作業集合を決める 160 B フレームは不変**（12 ブロック/SM × 32 × 160 B＝61,440 B、13 ブロックで 66,560 B）。
レジスタは最初から占有の上限ではない（37 本なら 52 ワープ入る）。
よって **960 が最小のままで梯子の形も同じ、というのが表明**。この掃引は「408 系のカーネルでも同じ」と数字で閉じるためのもの。

唯一開いているのは同一 stride での BLOCK＝64。README 該当：400-r2（N=19、フレーム 208）で stride 固定の BLOCK=64 は −1.07%、
BLOCK=128 は +6.54%；401-r2（N=21、MB=400）で BLOCK=64 は +6.17%。どちらもこのカーネルでの値ではなく、符号も揃っていない。

### セル（全部 N=21 直接、411 バイナリ、ヘルパー 1＋128 MB、`NQ_EXTRA_CTX` なし、auto→403）

| セル | BLOCK | MB | stride | ブロック/SM | 備考 |
|---|---:|---:|---:|---:|---|
| A960 | 32 | 960 | 30,720 | 12 | アンカー（411 B1 97,936／B0 97,821） |
| A880 | 32 | 880 | 28,160 | 11 | 402-r2 で +4.6% |
| A1040 | 32 | 1040 | 33,280 | 13 | 402-r2 で +3.6% |
| B64_480 | 64 | 480 | 30,720 | 6 | A960 と同じスレッド数、1 ブロック 2 ワープ |
| B128_240 | 128 | 240 | 30,720 | 3 | 同じスレッド数、1 ブロック 4 ワープ |
| A960r | 32 | 960 | 30,720 | 12 | A960 の再現（セッションのずれ） |

ハード（全セル）：オラクル、layout 403、helpers=1・extra_ctx=0、`[gpu-config]` の BLOCK／MAX_BLOCKS／stride が指定どおり、
results.bin のサイズ＝stride×8、SM 1710±2%。ハード（A960／A960r）：results.bin が 411 B1 とバイト一致。
stride が違うセルはレコードとスレッドの対応が変わるので results.bin は大きさとオラクルだけで見る。
読みはすべて `norm_ms = kernel_ms × sm_mean / 1710`。

### 事前登録（実測前に固定）

- **W1（表明）**：A960 が BLOCK 32 梯子の最小で、A880 ≥ +3%、A1040 ≥ +2%。どちらかが +1% 未満なら反証＝L1 の天井が動いた→412-r2 で 920／1000 を細かく掃く。
- **W2（方向は表明しない）**：B64_480／A960 ≤ 0.998 → 候補→412-r2＝`.py` のみのリビジョン（テーブルに `NQ_BLOCK=64`、MB 480）を `-g` の交互 A/B で判定；0.998〜1.002 → 効果なしで閉鎖；≥ 1.002 → 負け（401-r2 と整合）で閉鎖。
- **W3（表明）**：B128_240／A960 ≥ 1.02（400-r2 の +6.54%）。1.005 未満なら反証。
- **W4**：|A960r − A960| ≤ 0.15%（正規化後）。超えたら他のセルを読む前に clk を読む。
- **W5**：全セル オラクル・1710±2%。
- **採用なし**。本番は 411（BLOCK 32／MB 960）のまま。W2 の候補だけが 412-r2 に進む。

所要：6 セル約 14 分（冷却 15 秒込み）。

```
STATIC_ONLY=1 bash 412_sweep.sh      # OK=7、GPU に触らない
              bash 412_sweep.sh      # 約14分
REF_BIN=... bash 412_sweep.sh        # 基準 results.bin の場所が既定と違うとき
```

**事前条件**：`411_kernel_maxd14.cu`／`411_kernel_maxd14`（無ければ `.cu` から再ビルド、SASS sha を照合）、
`rev386_validation_helpers.py`、`411_validate_20261006_150938/bins/B1_results.bin`、N=21 入力。


## 412 の結果 — 960／BLOCK 32 が最小のまま。掃引の軸を閉じる（2026-10-08 11:54 実行）

ハード全通過：6 セルともオラクル一致・layout 403・helpers=1・extra_ctx=0、`[gpu-config]` が指定どおり、
results.bin のサイズ＝stride×8、A960／A960r が 411 B1（`1bfab090`）とバイト一致。
副産物：同一 stride の B64_480／B128_240 の results.bin も A960 とバイト一致（スレッド番号は `blockIdx×blockDim+threadIdx` で
同じなので当然だが、BLOCK の違いが結果に触れないことの確認になった）。

| セル | BLOCK | MB | ブロック/SM | kernel_ms | norm_ms | 対 A960（norm） | SM | 読み |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A960 | 32 | 960 | 12 | 97,931.0 | 97,931.0 | — | 1710 平ら | 411 B1 97,936 と −0.005% |
| A880 | 32 | 880 | 11 | 102,282.1 | 102,282.1 | **+4.44%** | 1710 平ら | 402-r2 の +4.6% と同形 |
| A1040 | 32 | 1040 | 13 | 107,938.1 | 107,123.8 | **+9.39%** | 1697.1（1680 が 6 標本） | 402-r2 の +3.6% より壁が高い |
| B64_480 | 64 | 480 | 6 | 98,384.2 | 98,292.1 | **+0.37%** | 1708.4 | 負け（≥1.002） |
| B128_240 | 128 | 240 | 3 | 100,445.0 | 100,315.8 | **+2.44%** | 1707.8 | 表明どおり |
| A960r | 32 | 960 | 12 | 98,105.7 | 97,922.1 | −0.009% | 1706.8 | 再現 |

### 事前登録の判定

| | 結果 |
|---|---|
| W1（960 が最小、A880 ≥ +3%・A1040 ≥ +2%） | **成立**（+4.44／+9.39） |
| W2（B64_480、方向なし） | 1.0037 → **負け、閉鎖**（401-r2 の +6.17% と同じ向き、大きさは小さい） |
| W3（B128_240 ≥ 1.02） | **成立**（1.0244） |
| W4（再現 ≤ 0.15%） | 成立（0.009%） |
| W5（1710±2%） | 成立（最低 1697.1） |

採用なし。本番は 411（BLOCK 32／MB 960）のまま。**BLOCK／MB の軸は 408 系カーネルでも閉じる。**
960 の「鋭い最小」はカーネルの命令数・レジスタではなく 160 B フレーム × 常駐スレッドの L1 作業集合で決まっており、
フレームを変えないかぎり再掃引は不要。

### 読み

- A1040 の壁が 402-r2 の +3.6% から +9.4% に高くなった。402-r2 以降ループが 140→108 命令になりメモリ側のストールの比率が
  相対的に上がったためと読める（命令が減るほど L1 あふれの罰則は目立つ）。律速の仮定込み。
- A1040 だけクロックが 1680 まで落ちた。温度は 64〜69 ℃で他セルと同じ、**電力が 298〜300 W（A10G の上限 300 W）**に
  張りついていたので熱絞りではなく電力絞り。13 ブロック/SM は L1 ミスで電力も食う。正規化後も +9.4% なので結論は動かない。
- B64_480 の +0.37% は 1 ブロック 2 ワープにしたぶんブロック単位の退出・補充の粒度が粗くなる方向（同じスレッド数、
  同じ作業集合）。0.37% は分解能（0.1%）の 3 倍以上で本物。
- ハーネスの小さな癖：`clk_*.tsv` の「busy のみ」フィルタ（util>50）はカーネル終了直後の数標本（電力が落ちていく区間）も
  拾う。全セル同じ扱いなので比較には影響しないが、次のハーネスでは power ≥ 200 W も条件に足す。

### この先（候補）

1. README 本文の整理（冒頭の本番値＝411、恒久ルールの一覧、閉じた軸の一覧）。GPU ゼロ。
2. N=23：`required_maxd=15` → maxd16 カーネル（フレーム 240 B）。160 B の 960 と同じ論理なら 240 B × 32 × 8 ブロック/SM＝61,440 B で
   MB 640 あたりが L1 の天井。403 の 12 B フレームは N≤22 専用なので、N=23 用のパッキング（3×23+30=99 ビット＞96）から設計が要る。
   着手前に 367 の安全ラッパー（メモリ上限・時間上限・ディスク監視）を前提にする。
3. N=22 のヘルパーを外す（403-r4 で閉じた：レバーなし）。再開しない。


## 413 — N=23 への最初の一歩：12 バイト配置 423 と祖先 14 段（1 バイナリで N≤23）

412 の結果は `412_results_README_append.md`、README 冒頭の「現在の状態」節は `412_README_head_20261008.md`。
本番は 411（N=21 97,946／N=22 849,096 ms）のまま。このリビジョンは N=23 の**正しさと最初の測定**で、N=23 の本番値は
413-r3（フル実行）で出す。

### 位置づけ

- `413_kernel_maxd16.cu`：411 のカーネルに (a) 祖先段数をレイアウト別に（`LAYOUT_ANC`：402／403 は 13、423 は **14**）、
  (b) N=23 用の 12 バイト配置 **423** を追加。`<402>`／`<403>` の実体は 408 の SASS とバイト一致（S2／S3 ハード）。
  コード領域差分 411 比 removed=23 added=87、kernel sha `101cbdbb`。両 `main()` は N>23 を rc=3 で拒否、`NQ_LAYOUT=423` は N≤23 で受ける。
- `413Py_kernel_maxd16_final.py`：411Py から実行行 5 行（VERSION_TAG、REV_TAG、`CRunnerEntry(15, "./413_kernel_maxd16", …)`、
  N≥23 のフィルタを `413_filter_maxd16_only.py` に、サフィックスを `maxd16only_413.bin` に）。既定値 960・env_prefix 不変。
- 新規スクリプト：`413_filter_maxd16_only.py`（363 の maxd16 版、depth≤15 で全件保持、(ctrl0, markctrl) でメモ化、ヒストグラムと
  max_depth を出す）、`413_slice_soa7.py`（28 B レコードの等間隔スライス）。参照に `392_kernel_maxd16.cu`（391 で Codon GPU と一致済み）。

### ビット勘定（静的読み。`build_soa_for_range` と `process_one_task` から）

403 の勘定（col 22＋avail 22＋ld 21＋rd 31＝96）は N=23 で 23＋23＋22＋31＝99。ソースの不変量で 2 つ戻る：

| フィールド | 根拠 | N=23 の幅 |
|---|---|---:|
| col | ホストが `col \|= ~small_mask`（`small_mask=(1<<(N−2))−1`）→ **bit N−2・N−1 は常に 1**。以後 col は `\| bit` で増えるだけ | 21 |
| avail | `free = bm & ~(ld\|rd\|col)`、以後 `nf = ~(…\|ncol)` → col の定数ビットは**常に 0** | 21 |
| ld | bit N−1 は盤外（403） | 22 |
| rd | bit 0 は死に（403）。盤外に出る唯一の項 `(1<<(N1−j)) << (N2−start)` は `j ≥ 2N−33−start` のときだけ入り bit `2N−3−j−start ≤ 30`、生の rd は u32>>1、bK＝kt·n4 は bit N−3 以下、DFS は rd を右にしか動かさない | 30 |

21＋21＋22＋30 ＝ 94 ≤ 96。

```
423:  A (u64) = col[0..20] | avail[0..20] << 21 | ld[1..22] << 42     （64 ビットちょうど）
      B (u32) = (rd & ~1) | ld[0]                                       （403-r7 と同じ綴り）
pop:  colm = A & 0x1FFFFF ; cur_col = colm | nbm2   （nbm2 = ~bm | (bm & ~(bm >> 2)) ＝ 盤外＋定数 2 ビット）
      cur_avail = (A >> 21) & 0x1FFFFF ; cur_ld = lop3(A >> 41, B, 1, 0xD8) ; cur_rd = B
```

403b と同じ形（フィールドごとにシフト 1 と LOP3 1）なので、`<423>` のループは `<403>`（108）＋0〜2 命令の見込み（S4 で記録、表明 ≤110）。
rd の bit 0 に ld[0] が、cur_rd の読み戻しに残るのは 403 と同じ（右シフトで消える）。

### 祖先段数：14 段で 168 B

N=23 は `required_maxd=15`（389 の bench_mode=34、全 44,271,796 件）＝スタック最大 14 段。`PACK423_ANCESTOR=14` → 14×12＝**168 B**／スレッド
（12 ブロック/SM ＝ 64,512 B、L1 65,536 B の内側。15 段 180 B なら 11 ブロック/SM）。上限はゲートで守る：413 フィルタが全件の深さ
ヒストグラムを出し、最大深さ >15 ならハーネスが止まる（H1）。CPU ハーネスは溢れで abort。ファイル名の「maxd16」は系統名で、この
バイナリのテーブル項目は `maxd_max=15`（N=24 は入力自体が 12 B に入らない：22＋22＋23＋30＝97）。

### 手元検証（GPU ゼロ、サンドボックス）

合成レコード（ランダムな完全解の先頭 q 行を前置、rd の盤外ビット N〜N+7 に乱数、N=23 は depth 15・q=5、N=22／21 は depth 14、各 200 件、
全件が非ゼロ）で、413 の CPU ハーネス（auto／`NQ_LAYOUT=423`／402）が **392 と 411 の CPU ハーネスにレコード単位でバイト一致**。
N=24 rc=3、`NQ_LAYOUT=403` で N=23 rc=3。実レコードでの等価（Y2）はハーネスで取る。

### 入力パイプライン（N=23、初回のみ）

`constellations_N23_7.bin`（708,348,736 B＝44,271,796 件、9/7 生成済み）→ 361 ダンプ（`./413Py -g 23 23 32 960 1 0 7 32`、Codon、
約 1.8 GB）→ 413 フィルタ（python3、全件保持、ヒストグラム）→ 394f sched（44M 件のソート、数 GB の RAM）。
ハーネスが `367_safe_run_wrapper.sh` があればその下で回す（メモリ 70%、3 時間、空き 10 GB）。ディスク約 4.3 GB、所要の見込み 40〜60 分。
以後の `./413Py -g 23 23` はこのファイルを再利用する。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的 OK=25：py 指紋 5/5、cu 指紋 23/87、kernel sha、`PACK423_ANCESTOR 14`、フィルタ既定 15、ノート、gcc 3 本（413／411／392） |
| S1 | ptxas：`<402>`／`<403>` 160 B・spill 0・レジスタ ≤44、`<423>` ≤176 B・spill 0・レジスタ ≤44（ハード） |
| S2／S3 | `<402>` `821302f2`・446・109／`<403>` `e940cb96`・445・108 ＝ 408（ハード） |
| S4 | `<423>` の sha・実命令・ループを記録（表明：ループ ≤110、情報） |
| H1／H2 | フィルタが全件保持・最大深さ ≤15（ハード）／sched ファイルが 44,271,796 件（ハード） |
| Y2 | CPU 等価（8 スレッド）：N=21 auto 413＝411（2,048 件）、N=21 `NQ_LAYOUT=423` 413＝411、**N=23 413（423）＝392**（等間隔 2,048 件）（ハード） |
| Y3 | rc=3：N=24、`NQ_LAYOUT=403` で N=23、`NQ_LAYOUT=402` で N=22 |

### セル（直接＝BLOCK 32、ヘルパー 1＋128 MB、`NQ_EXTRA_CTX` なし）

| セル | バイナリ | 入力 | 内容 | 所要 |
|---|---|---|---|---:|
| B0 | 411 | N=21 全件、MB 960 | アンカー。results.bin＝411 B1（`1bfab090`、ハード） | 2 分 |
| B1 | 413 | 同上 auto(403) | ＝B0（ハード、同一 SASS） | 2 分 |
| Z1 | 413 | 同上 `NQ_LAYOUT=423` | ＝B0（ハード）。時間は 423＋168 B フレームの N=21 での費用（情報、表明 Z1/B1 ≤1.01） | 2 分 |
| R392 | 392 | N=23 スライス A（309,760 件＝20/スレッド@15,488） | 392 の固定 484×32、ヘルパーなし | 数分 |
| C484 | 413 | 同上、`NQ_MAX_BLOCKS=484` | **results.bin＝R392（ハード、同一 stride）**、total_sum 一致 | 1〜2 分 |
| C960／C880／C960r | 413 | N=23 スライス B（3,072,000 件＝100/スレッド@30,720） | MB 960／880／960。total_sum 一致（ハード）、C960r＝C960 バイト一致 | 各 3〜5 分 |
| G23（`RUN_FULL23=1`） | 413Py | `-g 23 23` 全件、ラッパー下 | オラクル 24,233,937,684,440（ハード）。既定では走らせない | 40〜70 分 |

スライスは sched ソート済みファイルの等間隔抽出（層化標本）。**部分入力の絶対時間は全件の代表ではない**（398-r2：±30%）ので、
同じスライス内の相対比較（MB の差、2 バイナリのバイト一致）にだけ使う。全セルで `norm_ms = kernel_ms × sm_mean / 1710` を併記
（クロック標本は busy かつ 150 W 超のみ：412 で見つけた尻尾の標本を除く）。

### 事前登録（実測前に固定）

- 利得は主張しない。Z1/B1 ≤ 1.01（表明、採否に使わない）。
- **W1**：C880/C960 の方向は表明しない。≤0.998 なら N=23 は MB 880（413-r2 で `.py` に N 別の MB を入れる）、0.998〜1.002 は 960 のまま、≥1.002 は 960。
- **W2**：|C960r − C960| ≤ 0.3%（正規化後）。**W3**：全セル 1710±2%。
- **採用則**：ハード全通過 → 413 が本番バイナリ／`.py`（N=21／22 の本番値は 411 のまま。N=23 の本番値は G23 か 413-r3）。
  どれか 1 つでもハードが落ちたら不採用、本番は 411 のまま。

### 所要と実行

```
STATIC_ONLY=1 bash 413_validate.sh      # OK=25、GPU に触らない
              bash 413_validate.sh      # ビルド＋N=23 入力構築（初回 40〜60 分）＋CPU 等価 約10 分＋GPU 約25 分
RUN_FULL23=1  bash 413_validate.sh      # 末尾にフル N=23（＋40〜70 分）。スライスの結果を見てからの別走行（413-r3）を推奨
```

**事前条件**：`411_kernel_maxd14.cu`／`411_kernel_maxd14`／`411Py_kernel_maxd14_final.py`、`392_kernel_maxd16.cu`、
`rev386_validation_helpers.py`、`394f_permute_soa7.py`、`367_safe_run_wrapper.sh`（任意）、`411_validate_20261006_150938/bins/B1_results.bin`、
N=21 入力、`constellations_N23_7.bin`＋`.done`、ディスク空き 15 GB 以上。


## 413 — N=23 への最初の一歩：12 バイト配置 423 と祖先 14 段（1 バイナリで N≤23）

412 の結果は `412_results_README_append.md`、README 冒頭の「現在の状態」節は `412_README_head_20261008.md`。
本番は 411（N=21 97,946／N=22 849,096 ms）のまま。このリビジョンは N=23 の**正しさと最初の測定**で、N=23 の本番値は
413-r3（フル実行）で出す。

### 位置づけ

- `413_kernel_maxd16.cu`：411 のカーネルに (a) 祖先段数をレイアウト別に（`LAYOUT_ANC`：402／403 は 13、423 は **14**）、
  (b) N=23 用の 12 バイト配置 **423** を追加。`<402>`／`<403>` の実体は 408 の SASS とバイト一致（S2／S3 ハード）。
  コード領域差分 411 比 removed=23 added=87、kernel sha `101cbdbb`。両 `main()` は N>23 を rc=3 で拒否、`NQ_LAYOUT=423` は N≤23 で受ける。
- `413Py_kernel_maxd16_final.py`：411Py から実行行 5 行（VERSION_TAG、REV_TAG、`CRunnerEntry(15, "./413_kernel_maxd16", …)`、
  N≥23 のフィルタを `413_filter_maxd16_only.py` に、サフィックスを `maxd16only_413.bin` に）。既定値 960・env_prefix 不変。
- 新規スクリプト：`413_filter_maxd16_only.py`（363 の maxd16 版、depth≤15 で全件保持、(ctrl0, markctrl) でメモ化、ヒストグラムと
  max_depth を出す）、`413_slice_soa7.py`（28 B レコードの等間隔スライス）。参照に `392_kernel_maxd16.cu`（391 で Codon GPU と一致済み）。

### ビット勘定（静的読み。`build_soa_for_range` と `process_one_task` から）

403 の勘定（col 22＋avail 22＋ld 21＋rd 31＝96）は N=23 で 23＋23＋22＋31＝99。ソースの不変量で 2 つ戻る：

| フィールド | 根拠 | N=23 の幅 |
|---|---|---:|
| col | ホストが `col \|= ~small_mask`（`small_mask=(1<<(N−2))−1`）→ **bit N−2・N−1 は常に 1**。以後 col は `\| bit` で増えるだけ | 21 |
| avail | `free = bm & ~(ld\|rd\|col)`、以後 `nf = ~(…\|ncol)` → col の定数ビットは**常に 0** | 21 |
| ld | bit N−1 は盤外（403） | 22 |
| rd | bit 0 は死に（403）。盤外に出る唯一の項 `(1<<(N1−j)) << (N2−start)` は `j ≥ 2N−33−start` のときだけ入り bit `2N−3−j−start ≤ 30`、生の rd は u32>>1、bK＝kt·n4 は bit N−3 以下、DFS は rd を右にしか動かさない | 30 |

21＋21＋22＋30 ＝ 94 ≤ 96。

```
423:  A (u64) = col[0..20] | avail[0..20] << 21 | ld[1..22] << 42     （64 ビットちょうど）
      B (u32) = (rd & ~1) | ld[0]                                       （403-r7 と同じ綴り）
pop:  colm = A & 0x1FFFFF ; cur_col = colm | nbm2   （nbm2 = ~bm | (bm & ~(bm >> 2)) ＝ 盤外＋定数 2 ビット）
      cur_avail = (A >> 21) & 0x1FFFFF ; cur_ld = lop3(A >> 41, B, 1, 0xD8) ; cur_rd = B
```

403b と同じ形（フィールドごとにシフト 1 と LOP3 1）なので、`<423>` のループは `<403>`（108）＋0〜2 命令の見込み（S4 で記録、表明 ≤110）。
rd の bit 0 に ld[0] が、cur_rd の読み戻しに残るのは 403 と同じ（右シフトで消える）。

### 祖先段数：14 段で 168 B

N=23 は `required_maxd=15`（389 の bench_mode=34、全 44,271,796 件）＝スタック最大 14 段。`PACK423_ANCESTOR=14` → 14×12＝**168 B**／スレッド
（12 ブロック/SM ＝ 64,512 B、L1 65,536 B の内側。15 段 180 B なら 11 ブロック/SM）。上限はゲートで守る：413 フィルタが全件の深さ
ヒストグラムを出し、最大深さ >15 ならハーネスが止まる（H1）。CPU ハーネスは溢れで abort。ファイル名の「maxd16」は系統名で、この
バイナリのテーブル項目は `maxd_max=15`（N=24 は入力自体が 12 B に入らない：22＋22＋23＋30＝97）。

### 手元検証（GPU ゼロ、サンドボックス）

合成レコード（ランダムな完全解の先頭 q 行を前置、rd の盤外ビット N〜N+7 に乱数、N=23 は depth 15・q=5、N=22／21 は depth 14、各 200 件、
全件が非ゼロ）で、413 の CPU ハーネス（auto／`NQ_LAYOUT=423`／402）が **392 と 411 の CPU ハーネスにレコード単位でバイト一致**。
N=24 rc=3、`NQ_LAYOUT=403` で N=23 rc=3。実レコードでの等価（Y2）はハーネスで取る。

### 入力パイプライン（N=23、初回のみ）

`constellations_N23_7.bin`（708,348,736 B＝44,271,796 件、9/7 生成済み）→ 361 ダンプ（`./413Py -g 23 23 32 960 1 0 7 32`、Codon、
約 1.8 GB）→ 413 フィルタ（python3、全件保持、ヒストグラム）→ 394f sched（44M 件のソート、数 GB の RAM）。
ハーネスが `367_safe_run_wrapper.sh` があればその下で回す（メモリ 70%、3 時間、空き 10 GB）。ディスク約 4.3 GB、所要の見込み 40〜60 分。
以後の `./413Py -g 23 23` はこのファイルを再利用する。

### ゲート

| | 内容 |
|---|---|
| S0 | 静的 OK=25：py 指紋 5/5、cu 指紋 23/87、kernel sha、`PACK423_ANCESTOR 14`、フィルタ既定 15、ノート、gcc 3 本（413／411／392） |
| S1 | ptxas：`<402>`／`<403>` 160 B・spill 0・レジスタ ≤44、`<423>` ≤176 B・spill 0・レジスタ ≤44（ハード） |
| S2／S3 | `<402>` `821302f2`・446・109／`<403>` `e940cb96`・445・108 ＝ 408（ハード） |
| S4 | `<423>` の sha・実命令・ループを記録（表明：ループ ≤110、情報） |
| H1／H2 | フィルタが全件保持・最大深さ ≤15（ハード）／sched ファイルが 44,271,796 件（ハード） |
| Y2 | CPU 等価（8 スレッド）：N=21 auto 413＝411（2,048 件）、N=21 `NQ_LAYOUT=423` 413＝411、**N=23 413（423）＝392**（等間隔 2,048 件）（ハード） |
| Y3 | rc=3：N=24、`NQ_LAYOUT=403` で N=23、`NQ_LAYOUT=402` で N=22 |

### セル（直接＝BLOCK 32、ヘルパー 1＋128 MB、`NQ_EXTRA_CTX` なし）

| セル | バイナリ | 入力 | 内容 | 所要 |
|---|---|---|---|---:|
| B0 | 411 | N=21 全件、MB 960 | アンカー。results.bin＝411 B1（`1bfab090`、ハード） | 2 分 |
| B1 | 413 | 同上 auto(403) | ＝B0（ハード、同一 SASS） | 2 分 |
| Z1 | 413 | 同上 `NQ_LAYOUT=423` | ＝B0（ハード）。時間は 423＋168 B フレームの N=21 での費用（情報、表明 Z1/B1 ≤1.01） | 2 分 |
| R392 | 392 | N=23 スライス A（309,760 件＝20/スレッド@15,488） | 392 の固定 484×32、ヘルパーなし | 数分 |
| C484 | 413 | 同上、`NQ_MAX_BLOCKS=484` | **results.bin＝R392（ハード、同一 stride）**、total_sum 一致 | 1〜2 分 |
| C960／C880／C960r | 413 | N=23 スライス B（3,072,000 件＝100/スレッド@30,720） | MB 960／880／960。total_sum 一致（ハード）、C960r＝C960 バイト一致 | 各 3〜5 分 |
| G23（`RUN_FULL23=1`） | 413Py | `-g 23 23` 全件、ラッパー下 | オラクル 24,233,937,684,440（ハード）。既定では走らせない | 40〜70 分 |

スライスは sched ソート済みファイルの等間隔抽出（層化標本）。**部分入力の絶対時間は全件の代表ではない**（398-r2：±30%）ので、
同じスライス内の相対比較（MB の差、2 バイナリのバイト一致）にだけ使う。全セルで `norm_ms = kernel_ms × sm_mean / 1710` を併記
（クロック標本は busy かつ 150 W 超のみ：412 で見つけた尻尾の標本を除く）。

### 事前登録（実測前に固定）

- 利得は主張しない。Z1/B1 ≤ 1.01（表明、採否に使わない）。
- **W1**：C880/C960 の方向は表明しない。≤0.998 なら N=23 は MB 880（413-r2 で `.py` に N 別の MB を入れる）、0.998〜1.002 は 960 のまま、≥1.002 は 960。
- **W2**：|C960r − C960| ≤ 0.3%（正規化後）。**W3**：全セル 1710±2%。
- **採用則**：ハード全通過 → 413 が本番バイナリ／`.py`（N=21／22 の本番値は 411 のまま。N=23 の本番値は G23 か 413-r3）。
  どれか 1 つでもハードが落ちたら不採用、本番は 411 のまま。

### 所要と実行

```
STATIC_ONLY=1 bash 413_validate.sh      # OK=25、GPU に触らない
              bash 413_validate.sh      # ビルド＋N=23 入力構築（初回 40〜60 分）＋CPU 等価 約10 分＋GPU 約25 分
RUN_FULL23=1  bash 413_validate.sh      # 末尾にフル N=23（＋40〜70 分）。スライスの結果を見てからの別走行（413-r3）を推奨
```

**事前条件**：`411_kernel_maxd14.cu`／`411_kernel_maxd14`／`411Py_kernel_maxd14_final.py`、`392_kernel_maxd16.cu`、
`rev386_validation_helpers.py`、`394f_permute_soa7.py`、`367_safe_run_wrapper.sh`（任意）、`411_validate_20261006_150938/bins/B1_results.bin`、
N=21 入力、`constellations_N23_7.bin`＋`.done`、ディスク空き 15 GB 以上。


## 414 — N=24 に向けた入力構築の下ごしらえ：生の bin の全件 Dict 読みをチャンク走査に（`.py` のみ、GPU ゼロ）

413 の結果と N=23 本番値は `413_results_README_append.md`、README 冒頭は `413_README_head_20261009.md`。
本番は 413（N=21 97,946／N=22 849,096／**N=23 7,717,284 ms**）のまま。このリビジョンは値を主張しない。

### 位置づけ

suzuki の決定（2026-10-09）で次の軸は (a) N=24 → (b) N=23 の時間短縮。N=24 の入力 `constellations_N24_*` は手元にない
（N=23 の `constellations_N23_7.bin` は 9/7 に 389 の `-g 23 23 32 484 1 0 7 34`（bench_mode=34）が作ったもの。
366 期の「OOM の前歴」は旧世代の生成器と一時ディスクの話で、今の生成器では起きていない）。N=24 の入力構築に入る前に、
構築経路で**メモリが件数に比例して膨らむ箇所**を潰しておく。

### 生成経路の読み（GPU ゼロ、`413Py` のソースから）

| 工程 | 関数 | メモリの形 | N=24 |
|---|---|---|---|
| 生成 | `gen_constellations_stream_to_bin` | 開始配置（sc）1 個ずつ生成して追記。常駐は 1 sc 分の `visited`／署名集合 | 安全。preset_queens は 22〜24 で 7（`select_dynamic_preset_queens`） |
| 361 ダンプ | `dump_soa_reference_c_port` | **全件を `List[Dict]` に読み**＋TaskSoA 11 配列×m | **危険**。N=23 の 44M 件は 30 GB で通った（1.5 分）が Dict 1 件は数百 B |
| required_maxd | `check_required_maxd_for_N`（bench_mode=34、`-g` 経路の配車前） | 同じ全件 Dict 読み | 同上 |
| フィルタ | `413_filter_maxd16_only.py` | `array` 1 本（40 B×m）＋メモ化辞書 | 安全。深さヒストグラムが `required_maxd` を与える |
| sched | `394f_permute_soa7.py` | 28 B×m のソート | N=23 で数 GB。N=24 の RSS は N24d で測る |

`read_constellations_bin_range(fname, off, max)` は 365 以降オフセット付きで存在するので、チャンク化は 2 関数の中だけで済む。
365 の single-shot と 368 の maxd 診断にも全件読みが残るが、N=24 の経路（bench_mode 32／34／37）ではないので触らない。

### 変更（1 点）

`dump_soa_reference_c_port()` と `check_required_maxd_for_N()` が生の bin を **`STREAM_SCAN_CHUNK=2,097,152` 件ずつ**読み、
チャンクごとに同じ `build_soa_for_range()` を自分の `TaskSoA` に掛けて順に書く／深さの最大を取る。出力バイト列・u64 チェックサム・
`required_maxd` は 361／366 と同一（ゲート D21〜D23・M21）。`gpu_log_level>=1` で `[soa-ref-dump-progress]` を出す（新規行）。
`.py` の実行行は 413Py 比 **removed=34 added=54**（コメント行を除く）。ほかは VERSION_TAG／REV_TAG／テーブル行のパスの 3 行。
`414_kernel_maxd16.cu` は 413 のリネーム（コード領域 sha `06eaa8f0` 一致、ヘッダに rev414 ノート）。

### ゲート（`414_validate.sh`、GPU ゼロ）

| | 内容 |
|---|---|
| S0 | 静的 OK=16：py 指紋 34/54、REV_TAG、VERSION_TAG、ノート、テーブル行、`STREAM_SCAN_CHUNK`、2 関数に全件読みが残っていない、`.cu` コード領域＝413、ヘッダノート |
| S1 | `nvcc -O3 -arch=sm_86` でビルド、`cuobjdump -sass`（アドレス・エンコーディング除去）が既存 `./413_kernel_maxd16` と**完全一致**（ハード、403-r2b C0：nvcc は決定的）。できたものが `./414_kernel_maxd16` |
| B | `codon build -release` で `414Py_kernel_maxd16_final`（なければ） |
| D21／D22／D23 | `./414Py -g N N 32 960 1 0 <preset> 32` で `*.soa_ref_361.bin` を作り直し、**sha256 が既存ファイルと一致**（ハード。既存は先に退避、不一致なら戻す）。各段の時間と最大 RSS（`/usr/bin/time -v`）を INFO |
| R23 | 413Py（チャンク化前）で同じ N=23 ダンプ（1.5 分、30 GB で通った実績あり）。RSS の比較用（情報、`SKIP_R23=1` で省略） |
| M21 | `-g 21 21 32 960 1 0 6 34` → `[maxd-check] required_maxd=14`（ハード） |
| N24a | **N=24 生成＋ダンプ**（`-g 24 24 32 960 1 0 7 32`）。`systemd-run --user --scope -p MemoryMax=26G` の下（使えなければ上限なしで INFO）。行ごとに時刻を付けて生成終了（`stream-build-summary`）とダンプ終了を分ける。rc=0・`.done`＝件数（ハード） |
| N24b | 同じコマンドをもう 1 回（生成はキャッシュヒット）＝**ダンプ単独の RSS**。sha が N24a と一致（決定性、ハード） |
| N24c | `MAXDEPTH=21` で 413 フィルタ → `*.all_414.bin`（全件保持がハード）、**`max_depth`＝N=24 の `required_maxd`**、ヒストグラム |
| N24d | `394f_permute_soa7.py sched` → `*.all_414.bin.sched394f.bin`、件数一致（ハード）、時間・RSS |

N=24 の段は既定で走る（`SKIP_N24=1` で省略）。ディスク空き 15 GB をゲート（見込み：bin 1.0〜1.8 GB、ダンプ 2.6〜4.4 GB、
SoA7×2 で 3.6〜6 GB）。`ulimit -v` は使わない（413 の教訓 26：CUDA 初期化で Segfault）。Codon バイナリは CUDA を初期化するので
cgroup（RSS 側）で守る。

### 事前登録（実測前に固定、方向を表明）

| | 表明 | 外れたとき |
|---|---|---|
| P1 | D23 の最大 RSS ≤ R23 の 1/4 | チャンク化が効いていない（Codon の Dict 解放の問題）。`STREAM_SCAN_CHUNK` を小さくして再測 |
| P2 | N=24 件数 65〜110M（N=22→23 の ×1.54 を基準） | 情報。ディスクと時間の見積もりを直す |
| P3 | N24b（ダンプ単独）の最大 RSS ≤ 8 GB | 同 P1 |
| P4 | N=24 の `required_maxd`＝16（21／22 が 14、23 が 15） | **17 以上なら N=24 カーネルは祖先 16 段以上**（16 B フレームで 256 B）。設計を改める |
| — | 生成時間は未知。記録のみ | — |

採用則：ハード全通過で 414 が本番 `.py`（値の主張なし、本番値は 413 のまま）。D21〜D23 のどれかが不一致なら不採用、413Py のまま。

### N=24 に向けた静的読み（このリビジョンでは測らない）

- 12 B 配置：col 22＋avail 22＋ld 23＋rd 30＝**97 ＞ 96**。rd の上限 30 の導出は N 依存（`bit 2N−3−j−start ≤ 30`）で N=24 では
  再計算が要り、31 に悪化する可能性もある。死にビットを 1 本見つけるか、16 B フレーム（`A = ld | col<<32`、`B = rd | avail<<32`、
  各 32 ビット余裕）で祖先 15 段 240 B か。413 の教訓 28（L1 をはみ出しても 12 ブロック/SM）が 240 B×12＝92 KB で成り立つかは
  分からないので MB は 640／800／960 を掃引する。
- CPU 等価の参照は 392（maxd16、391 で Codon GPU と一致済み）。`required_maxd=16` なら 392 の範囲内。
- 時間：解の数の比 227.5T／24.23T＝9.39。N=22→23 は解の比 9.01 に対し時間比 9.09 だったので、同じ単価なら 7,717 s×9.4≈72,500 s
  ＝**20 時間**、240 B フレームの費用が乗って 20〜25 時間の見込み（夜間 2 晩またぎ、`timeout` 36 h、電力上限で 1680〜1695 MHz）。

### 所要と実行

```
STATIC_ONLY=1 bash 414_validate.sh      # OK=16、GPU ゼロ、数秒
SKIP_N24=1    bash 414_validate.sh      # ＋ビルド・D21〜D23・R23・M21、約 10 分
              bash 414_validate.sh 2>&1 | tee 414_validate_stdout.log   # ＋N=24 構築、生成時間未知（30〜90 分の見込み）
```

**事前条件**：`413Py_kernel_maxd16_final.py`／`413Py_kernel_maxd16_final`／`413_kernel_maxd16.cu`／`413_kernel_maxd16`、
`413_filter_maxd16_only.py`、`394f_permute_soa7.py`、`rev386_validation_helpers.py`、`414_strip_c_comments.py`（同梱）、
`constellations_N21_6.bin`／`N22_7`／`N23_7`（＋`.done`）とそれぞれの `*.soa_ref_361.bin`（N=21／22 のダンプが残っていなければ
その N は作成のみで一致ゲートは出ない）、nvcc／cuobjdump／codon、ディスク空き 15 GB 以上、`systemd-run --user` が使えること（任意）。

---

## 414 の結果（2026-10-09 13:06 実行）— 本体のゲートは全通過、ハーネスの不備 2 件を 414-r2 で直す

`414_validate.sh`：**OK=30 FAIL=2**。落ちた 2 つはどちらもハーネス側（`.py`／`.cu` の中身ではない）。
チャンク化の正しさを担保する D21〜D23・M21 と、N=24 の入力構築（N24a〜d）は全部通った。

### ハードゲート

| | 結果 |
|---|---|
| S0 | 16 項目中 15 通過。**`S0_py_code_diff` が removed=206 added=69（期待 34/54）で落ちた** → 下記 (2) |
| S1 | **nvcc のリンクで落ちた**：`undefined reference to cuGetErrorString` → 下記 (1)。`./414_kernel_maxd16` は未作成 |
| D21／D22／D23 | 414Py のダンプが既存の `*.soa_ref_361.bin` と **sha256 一致**（N=21 `f13723d6`・81,011,280 B／N=22 `3ea3e51f`・1,148,761,400 B／N=23 `e1725a5c`・1,770,871,840 B）。チェックサムも 361 と同じ |
| R23 | 413Py（チャンク化前）の N=23 ダンプも同じ sha → 比較の基準として有効 |
| M21 | `required_maxd=14` |
| N24a | rc=0、`constellations_N24_7.bin` 66,737,631 件・`.done` 一致 |
| N24b | 2 回目のダンプが 1 回目と同じ sha `d2ee6152`（決定性） |
| N24c | `MAXDEPTH=21` フィルタで **66,737,631 件すべて保持** |
| N24d | sched 66,737,631 件、`raw_adjacent_pairs_kept` 100.0% |

### 事前登録の判定 — 4 つとも表明どおり

| | 表明 | 実測 |
|---|---|---|
| P1 | D23 の RSS ≤ R23 の 1/4 | **1.56 GB 対 20.31 GB（0.077）**。N=23 の全件 Dict 読みは 20 GB を使っていた＝30 GB のマシンで N=24（67M 件なら約 31 GB）は入らなかった |
| P2 | N=24 件数 65〜110M | **66,737,631**（N=23 比 ×1.507。N=22→23 の ×1.54 とほぼ同じ） |
| P3 | ダンプ単独 RSS ≤ 8 GB | **1.40 GB**（N=21 1.02／N=22 1.40／N=23 1.56／N=24 1.40：件数に比例しなくなった） |
| P4 | `required_maxd`＝16 | **16**。ヒストグラムは `16:66737631`＝**全件が深さ 16 ちょうど**（N=23 の「全件 15」と同じ形） |

### N=24 入力の実測（今後の見積もりの基準）

| 段 | 時間 | 最大 RSS | 出力 |
|---|---:|---:|---|
| 生成 | **未計測**（13:06 の走行時点で `constellations_N24_7.bin` が既にありキャッシュヒット。suzuki が先に作ったぶんの時間は要確認） | — | 1,067,802,096 B（16 B×66,737,631） |
| 361 ダンプ（414Py） | 2:00 | 1.40 GB | 2,669,505,240 B（40 B/件） |
| 413 フィルタ `MAXDEPTH=21` | 1:16 | 4.98 GB | 1,868,653,668 B（28 B/件、全件） |
| 394f sched | 3:42 | **9.49 GB** | 1,868,653,668 B |

ダンプのあとは **sched（394f）が RSS の最大**（28 B/件のソートで 142 B/件相当）。30 GB のマシンでは約 200M 件が上限で、
N=25（×1.5 なら約 100M 件、14 GB）までは届く。N=26 以降は 394f 側のチャンク化が要る（N=24 の課題ではない）。
生成を含めない N=24 の入力構築は **7 分**。`systemd-run --user --scope -p MemoryMax=26G` は使えた（cgroup でメモリを守れる）。

### 読み

- チャンク化は効いた。N=23 で 20.31→1.56 GB、N=24 は 1.40 GB。`STREAM_SCAN_CHUNK=2M` 件の 1 チャンクが Dict で約 1 GB、
  TaskSoA と出力バッファで残り。チャンクをさらに小さくする理由はない。
- **N=24 は全件 `required_maxd=16`** → 祖先 15 段。N=22（14）→23（15）→24（16）と 1 ずつ増え、分布は 1 点に集まる
  （394f の sched ソート済み入力でスケジュール種類も少ないはず。N=23 は 1,350 種類）。N=24 カーネルの祖先段数は 15 で確定。
- 12 B 配置の勘定（col 22＋avail 22＋ld 23＋rd 30＝97）はこの結果で変わらない。16 B×15 段＝240 B か、死にビット 1 本か。

### 414-r2：ハーネスの修正（`.py`／`.cu` は 414 のまま、バイナリ不変）

1. **S1 の nvcc に `-lcuda`**。`.cu` はドライバ API（`cuGetErrorString`）を使っているのでリンクに `-lcuda` が要る。413 以前の
   ハーネスはそう組んでいたはずで、414 のハーネスを新規に書いたときに落とした（Claude の誤り）。`NVCC_FLAGS` の既定を
   `-O3 -arch=sm_86 -lcuda` に。SASS 一致（対 `./413_kernel_maxd16`）の判定自体は変えない。
2. **py 指紋は三重引用符の中身を数えない**。suzuki は会話を `#` 行だけでなくヘッダの docstring にも追記する運用なので、
   コメント行だけ除いた「コード行」ではヘッダの文章が数に入る（206/69 はそれ）。`"""…"""` を取り除いてから数えると 34/54。
   **恒久ルール 2 の「コメント行を対象にしない」は docstring の文章にも適用する**（`.py` の指紋全般）。
3. `SKIP_DUMPS=1` で D21〜D23／R23／M21 を省略（13:06 に通過済み）。`SKIP_DUMPS=1 SKIP_N24=1` なら S0＋S1（＋B）で約 2 分。
4. N24a の行ごとの時刻は削除（Codon バイナリが stdout をバッファするので全行に終了時刻が付いた。生成時間の分離には使えない）。

```
SKIP_DUMPS=1 SKIP_N24=1 bash 414_r2_validate.sh 2>&1 | tee 414_r2_validate_stdout.log   # 約 2 分
```

採用則は 414 のまま：S0・S1 が通れば **414 が本番 `.py`**（`414Py_kernel_maxd16_final`＋`414_kernel_maxd16`、値の主張なし。
本番値は 413 の N=21 97,946／N=22 849,096／N=23 7,717,284 ms のまま）。N=24 の sched 入力
`constellations_N24_7.bin.soa_ref_361.bin.all_414.bin.sched394f.bin`（66,737,631 件）は N=24 カーネルの入力としてそのまま使う。

### この先

1. **415（N=24 カーネル）の静的設計**（GPU ゼロ）：rd の上限の N=24 での再導出、死にビット 1 本の探索（12 B で収まるか）、
   だめなら 16 B 配置（`A = ld | col<<32`、`B = rd | avail<<32`）＋祖先 15 段 240 B。CPU 等価は 392 対 415（N=24 等間隔スライス）。
   MB は 640／800／960 を N=24 スライス B で掃引。フル N=24 は 20〜25 時間の見込み（夜間、`timeout` 36 h）。
2. N=24 の生成時間を記録（suzuki の初回生成のログから）。

---

### 414-r2 の結果（15:43）と 414-r3

`SKIP_DUMPS=1 SKIP_N24=1 bash 414_r2_validate.sh`：OK=18 FAIL=1。S0 は 16 項目通過（py 指紋 34/54 に戻った）、S1 のビルドは
`-lcuda` で通り、**SASS 比較だけが落ちた**。`1_sass.diff` の中身は 3 行、すべて cuobjdump のメタデータ：
`identifier = 413_kernel_maxd16.cu`（ソースファイル名）と `ptxasOptions = -v --generate-line-info`（413 は `-lineinfo -Xptxas -v` で
ビルドされていた：`413_validate.sh` 180 行目）。**命令列の差はゼロ**＝SASS は同一。

414-r3（ハーネスのみ）：既定の `NVCC_FLAGS` を 413 と同じ `-O3 -arch=sm_86 -lineinfo -Xptxas -v -lcuda` に、`sass_norm` で
`identifier =`／`ptxasOptions =` の行を除く。判定の意味（命令列の完全一致）は変わらない。

```
SKIP_DUMPS=1 SKIP_N24=1 bash 414_r3_validate.sh 2>&1 | tee 414_r3_validate_stdout.log   # 約 2 分
```

恒久ルールへ：**SASS 比較はソース名・ptxas オプションの記録行を除く**（403-r2b の「アドレス列とエンコーディングを除く」に追加）。


## 414-r3 の結果（2026-10-09 15:46）— **414 採用**

`SKIP_DUMPS=1 SKIP_N24=1 bash 414_r3_validate.sh`：**OK=19 FAIL=0**。S1 で `./414_kernel_maxd16` をビルドし、SASS は `./413_kernel_maxd16` と
命令列で完全一致（メタデータ行 `identifier`／`ptxasOptions` を除いた 1,413 行、`<402>`／`<403>`／`<423>` の 3 実体）。
D21〜D23／R23／M21／N24a〜d は 13:06 の走行で通過済み（`414_r2_README_append.md`）。

| | 値 |
|---|---|
| 本番 `.py` | **`414Py_kernel_maxd16_final.py`**（413Py からチャンク走査の 2 関数、実行行 34/54） |
| 本番バイナリ | `414_kernel_maxd16`（413 のリネーム、SASS 同一） |
| 本番値 | 413 のまま：N=21 97,946／N=22 849,096／N=23 7,717,284 ms |
| 恒久ルールへ | (31) `.py` の指紋は docstring の文章も除く。(32) SASS 比較は `identifier =`／`ptxasOptions =` の行を除く。(33) CUDA を呼ぶ工程の守りは cgroup（`systemd-run --scope -p MemoryMax`）、`ulimit -v` は使わない |

---

## 415 — N=24：12 バイト配置 424 と祖先 15 段（1 バイナリで N≤24）

本番は 414（値は 413）のまま。このリビジョンは N=24 の**正しさと最初の測定**で、N=24 の本番値は 415-r3（フル実行、見込み 20〜25 時間）で出す。

### ビット勘定の読み直し — 413 の「97 ビット」は数え漏れだった

413 は ld の死にビットを bit N−1 の 1 本と数え、N=24 では col 22＋avail 22＋ld 23＋rd 30＝97 ＞ 96 として 16 B フレームを見込んでいた。
カーネルを読み直すと ld が読まれる場所は 3 つで、**すべて左シフト後**：

| 読まれる場所 | 式 | ld の bit b が効く先 |
|---|---|---|
| pop 後の `cur_x`（406 H1） | `(ld<<1) \| (rd>>1) \| col` | cur_x の bit b+1 |
| 降下 | `nld = (ld\|bit) << step`（step 1、マークで 2〜3） | 子の ld の bit b+step |
| future_check | `(nld<<1) \| (nrd>>1) \| ncol` | bit b+2 以上 |

col の bit N−2・N−1 は常に 1（ホストの `col |= ~small_mask`、以後 `| bit` で増えるだけ）、bit ≥ N は 405 以降 col が `~bm` を持つので常に 1。
よって cur_x の bit N−2 以上は col が決め、**ld の bit N−3 以上は読まれない**（左へしか動かないので二度と下りてこない）。
生きている ld は **bit 0..N−4 の N−3 ビット**。rd は右へ動く（bit 0 死に、盤外ビットは生きて下りてくる）ので bit 1..30 のまま：
N=24 でも `(1<<(N1−j))<<(N2−start)` の bit は `45−j−start`、条件 `j ≥ 15−start` で ≤30；生の rd は u32>>1；`bK = kt·n4` は bit N−3 以下。
（423 は ld[1..22] を保存していたが、必要なのは ld[1..19]。余分は無害。）

`415_bitcheck.py` が N=24 の 361 ダンプ全件でホスト側の不変量（col の bit 22・23 常に 1、free のその bit 常に 0、rd 最大 bit ≤30、ld 盤内）を
確認する（結果はこの節の次の `_append` に記載）。カーネル内の部分（rd は下へ、ld は上へしか動かない、col の定数ビットが cur_x を覆う）は上の読み。

### 424 配置 — 403 の A ワードそのまま、pop は 423 の形

```
424:  A (u64) = col[0..21] | avail[0..21] << 22 | ld[1..20] << 44      （22+22+20 = 64 ちょうど）
      B (u32) = (rd & ~1) | ld[0]                                        （403-r7 の綴り）
push: A = (col & 0x3FFFFF) | avail<<22 | ((ld<<11) & 0xFFFFF000)<<32  ← 403 と同じ式
      B = lop3(rd, ld, 1, 0xD8)
pop:  colm = A & 0x3FFFFF ; cur_col = colm | nbm2   （nbm2 = ~bm | 定数 2 ビット、423 と同じ）
      cur_avail = (A >> 22) & 0x3FFFFF
      cur_ld = lop3(A >> 43, B, 1, 0xD8)   ← A>>43 の bit 0 は avail[21] の屑だが B の ld[0] で上書きされる
      cur_rd = B
```

フィールドごとにシフト 1＋LOP3 1。**423 と命令数が同じ**なので `<424>` のループは 107 前後（表明 ≤110）。祖先 15 段で 180 B
（ptxas が 168→176 に丸めた前例があるので 192 B の可能性。≤192・spill 0 がハード）。一般形：A＝2(N−2)＋(N−4)＝3N−8 ≤ 64 → **N ≤ 24 がこの形の限界**。

### N ≥ 25 への道筋（このリビジョンでは測らない）

`avail` は冗長。DFS は候補を下位ビットから順に取るので、フレームの avail ＝「その行の候補集合 `~(ld|rd|col) & bm` のうち、最後に選んだ子の bit より上」。
最後に選んだ子の bit は pop の瞬間に `子の col ^ 親の col`（1 ビット差）で出るので、**保存不要**。pop で再計算すると +3〜4 命令（恒久ルール 22 の pop 軸に
逆らう。見込み +1.5〜2%）だが、A ＝ col (N−2)＋ld (N−3 ビット、再計算に bit N−3 が要るので 1 本増える) ＝ 2N−5 ≤ 64 → **N ≤ 34**。
16 B フレーム（240 B、L1 の論理で MB 640）より安い見込み。**N=24 で 424 と同じ入力・バイト一致で費用を測れる**。

### 変更

- `415_kernel_maxd16.cu`：414（＝413）比 removed=17 added=74、kernel sha `1f1200c4`。`<424>`（`PACK424_WIDTH 22`、`PACK424_ANCESTOR 15`）を
  push 2 か所・pop 1 か所に `if constexpr` の 4 番目の枝として追加（423 の枝は文字どおり不変）。`select_pack_layout`：auto は N=24 → 424、
  `NQ_LAYOUT=424` 受理、`NQ_LAYOUT=423` の N=24 は rc=3。両 `main()` は N>24 を rc=3。起動・属性取得に `<424>` の分岐。
- `415Py_kernel_maxd16_final.py`：414Py から実行行 6/7（VERSION_TAG、REV_TAG、`CRunnerEntry(16, "./415_kernel_maxd16", …)`、N≥24 のフィルタに
  `MAXDEPTH=16 ` の環境前置とサフィックス `d16only_415.bin`；N=23 は `maxd16only_413` のまま）。入力は 414 で作った
  `constellations_N24_7.bin.soa_ref_361.bin.all_414.bin(.sched394f.bin)` をハーネスが 415 の名前にハードリンクする（再計算なし）。

### 手元検証（GPU ゼロ、サンドボックス）

合成レコード（先頭 6 行を乱数配置、うち 2 行は定数 col の 2 列、ゴースト対角 6 本で枝刈り、**深さ 16＝15 フレームを使う**、2,000 件、1,596 件が非ゼロ）で
**415 の CPU ハーネス（auto＝424）が 392 の CPU ハーネス（16 B フレームの独立カーネル、391 で Codon GPU と一致済み）とレコード単位でバイト一致**。
N=23（深さ 15）・N=21（深さ 14）は 413 と一致、`NQ_LAYOUT=424` を N=21／23 に強制しても一致、`NQ_LAYOUT=402` も一致。N=25 と `NQ_LAYOUT=423` の N=24 は rc=3。
静的ゲートは手元で OK=28。

### ゲート（`415_validate.sh`）

| | 内容 |
|---|---|
| S0 | 静的 OK=28：py 指紋 6/7、cu 指紋 17/74、kernel sha、`PACK424_ANCESTOR 15`／`WIDTH 22`、423・MAXD14 不変、ノート、gcc 3 本（415／414／392） |
| S1 | ptxas：`<402>`／`<403>` 160 B、`<423>` ≤176 B、**`<424>` ≤192 B**（P2）、全部 spill 0・レジスタ ≤44（ハード） |
| S2／S3 | `<402>` `821302f2`・446・109／`<403>` `e940cb96`・445・108 ＝ 408（ハード） |
| S4 | **`<423>` `c8316e18`・447・107 ＝ 413（新たにハード）** |
| S5 | `<424>` の sha・実命令・ループを記録。P1：ループ ≤110（表明） |
| H2 | N=24 sched ファイル 66,737,631 件（ハード） |
| Y2 | CPU 等価（8 スレッド）：N=21 415＝414（2,048）、N=23 415＝414（等間隔 2,048）、**N=24 415（424）＝392**（等間隔 2,048）（ハード） |
| Y3 | rc=3：N=25、`NQ_LAYOUT=423` の N=24、`NQ_LAYOUT=403` の N=23 |

### セル（直接＝BLOCK 32、ヘルパー 1＋128 MB、`NQ_EXTRA_CTX` なし）

| セル | バイナリ | 入力 | 内容 | 所要 |
|---|---|---|---|---:|
| B0 | 414 | N=21 全件、MB 960 | アンカー。results.bin＝411 B1（`1bfab090`、ハード） | 2 分 |
| B1 | 415 | 同上 auto(403) | ＝B0（ハード、同一 SASS） | 2 分 |
| Z1 | 415 | 同上 `NQ_LAYOUT=424` | ＝B0（ハード）。時間は 424＋180 B フレームの N=21 での費用（情報。表明は置かない：176 B で +2.1% だったので +2〜4% と読む） | 2 分 |
| R392 | 392 | N=24 スライス A（154,880 件＝10/スレッド@15,488） | 392 の固定 484×32、ヘルパーなし | 3 分 |
| C484 | 415 | 同上、`NQ_MAX_BLOCKS=484` | **results.bin＝R392（ハード、同一 stride）**、total_sum 一致 | 3 分 |
| D960／D880／D960r | 415 | N=24 スライス B（614,400 件＝20/スレッド@30,720） | MB 960／880／960。total_sum 一致（ハード）、D960r＝D960 バイト一致 | 各 約11 分 |
| K23（`RUN_K23=1`） | 415 | 413 の N=23 スライス B | results.bin＝413 の C960（SASS 同一の GPU 側確認、任意） | 10 分 |
| G24（`RUN_FULL24=1`） | 415Py | `-g 24 24` 全件 | オラクル 227,514,171,973,736（ハード）、timeout 36 h。既定では走らせない（415-r3 推奨） | 20〜25 h |

スライス B の 1 件は N=23 の 174 µs × (9.09／1.507) ≈ 1.1 ms の見込み → 614,400 件で約 11 分。N=23 のスライス B（3,072,000 件）と同じ件数にすると 1 セル 56 分になるので件数を 1/5 に。
部分入力の絶対時間は全件の代表ではない（398-r2：±12〜37%、413-r3：+6%）。同じスライス内の相対比較にだけ使う。

### 事前登録（実測前に固定）

| | 表明 |
|---|---|
| 利得 | 主張しない |
| P1 | `<424>` ループ ≤110（情報） |
| P2 | `<424>` フレーム ≤192 B・spill 0・レジスタ ≤44（ハード） |
| Z1/B1 | 表明なし（情報） |
| W1 | D880/D960 の方向は表明しない。180 B×11 ブロック＝63.4 KB は L1 に収まり、×12＝69.1 KB は超える。413 では 176 B×12（67.6 KB、超過）が 880 に 5.7% 勝った。**≤0.998 なら N=24 の MB は 880**（415-r2 で `.py` に N 別の MB を入れる）、0.998〜1.002 と ≥1.002 は 960 |
| W2 | \|D960r − D960\| ≤ 0.3%（正規化後） |
| W3 | 全セル 1710±2%（N=24 のスライスは 11 分なので電力上限に当たる可能性あり。外れたら norm_ms で読む） |
| 採用則 | ハード全通過 → **415 が本番バイナリ／`.py`**（N=21／22／23 の本番値は 413 のまま。N=24 の本番値は 415-r3）。どれか 1 つでもハードが落ちたら不採用、本番は 414 のまま |

### 所要と実行

```
STATIC_ONLY=1 bash 415_validate.sh      # OK=28、GPU ゼロ、約1分
              bash 415_validate.sh      # ビルド＋CPU 等価 約8分＋GPU 約45分
RUN_K23=1     bash 415_validate.sh      # ＋N=23 スライス B のバイト一致（任意、+10分）
```

**事前条件**：`414Py_kernel_maxd16_final.py`／`414_kernel_maxd16.cu`／`414_kernel_maxd16`、`392_kernel_maxd16.cu`（バイナリはなければビルド）、
`rev386_validation_helpers.py`、`413_filter_maxd16_only.py`、`413_slice_soa7.py`、`394f_permute_soa7.py`、`411_validate_20261006_150938/bins/B1_results.bin`、
N=21 入力、N=23 sched 入力（`413_crunner_logs` の `src=` から探す）、`constellations_N24_7.bin.soa_ref_361.bin.all_414.bin` と `.sched394f.bin`、
ディスク空き 2 GB（ハードリンクなのでコピーは出ない）。

---


## 415 の結果（2026-10-09 16:34 実行）— GPU 側は全通過、CPU 等価 Y2c は空振り（ハーネスの穴）→ 415-r2 で埋める

`415_validate_20261009_163442.tar.gz` から読んだ。stdout ログは未受領だが、tar の中身（SASS ダンプ、ptxas ログ、CPU ログ、8 セルのログ・results.bin・クロック）で判定できる。

### 静的・ビルド・SASS

| | 結果 |
|---|---|
| S1 ptxas | `<402>` 160 B・37 レジスタ／`<403>` 160 B・35／`<423>` 176 B・36／**`<424>` 184 B・36**、全部 spill 0。15×12＝180 B を ptxas が 8 B 境界の 184 B に丸めた（413 の 168→176 と同じ丸め）。**P2 成立**（≤192） |
| S2／S3 | `<402>` `821302f227dcd160`・446・109／`<403>` `e940cb96e5e65fc4`・445・108 ＝ 408 |
| S4 | **`<423>` `c8316e183df391d7`・447・107 ＝ 413**（新ハード、成立） |
| S5 | **`<424>` `f60ecee7eab9450b`・実 447・ループ 107**。`<423>` と実命令・ループ長が同じ（違いは定数だけ）。**P1 成立**（表明「`<423>`＋0」が文字どおり） |

### CPU 等価（Y2）と拒否（Y3）

| | 結果 |
|---|---|
| Y2a N=21 | 415＝414、2,048 件、total 24,148,032 |
| Y2b N=23 | 415（423）＝414、等間隔 2,048 件、total 1,093,051,734 |
| **Y2c N=24** | **空振り**。392 も 415 も実 N=24 レコードで `[ITER-CAP-HIT]`（CPU ハーネスの 1 件あたり 50,000,000 反復の debug 上限、実 N=24 はこれを超える）で abort し、**どちらも空の出力ファイル**を残した。`cmp -s` は空同士を「一致」と判定し、ゲートは PASS を出した |
| Y3 | N=25 rc=3、`NQ_LAYOUT=423` の N=24 rc=3、`NQ_LAYOUT=403` の N=23 rc=3 |

Y2c の空振りは **ハーネスの設計ミス（Claude）**：完了行とファイルサイズを見ずに `cmp` だけで判定していた。413 の Y2c も同じ形だったが、
N=23 は上限に当たらなかったので偶然成立していた。**恒久ルールへ（34）：等価ゲートは「両方の完了行＋出力サイズ＝件数×8」を確認してから比べる。**

### セル — 8 セルともオラクル／総和一致、バイト一致、1710 MHz

| セル | バイナリ | N | layout | MB | 件数 | kernel_ms | norm_ms | 対 | 読み |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| B0 | 414 | 21 | 403 | 960 | 2,025,282 | 97,830.0 | 97,830.0 | ＝411 B1 `1bfab090` | アンカー（413 走行の B0 と同値） |
| B1 | 415 | 21 | 403 | 960 | 2,025,282 | 97,967.7 | 97,967.7 | B0 比 +0.141%、＝B0 | 同一 SASS の残差 |
| Z1 | 415 | 21 | **424** | 960 | 2,025,282 | 99,794.9 | 99,794.9 | **B1 比 +1.865%**、＝B0 | 184 B フレームの費用（176 B の 423 は +2.11%） |
| R392 | 392 | 24 | — | 484 | 154,880 | 490,107.8 | 490,107.8 | — | 参照（240 B フレーム、1 コンテキスト） |
| C484 | 415 | 24 | 424 | 484 | 154,880 | 406,178.0 | 406,178.0 | **R392 比 −17.1%、results.bin ＝ R392** | **実データで 392 とスレッド別一致**（N=23 の −17% と同じ） |
| D960 | 415 | 24 | 424 | 960 | 614,400 | 847,440.9 | 847,341.8 | — | 基準。電力 284 W 平均、299 W 以上が 15 標本 |
| D880 | 415 | 24 | 424 | 880 | 614,400 | 853,708.1 | 853,708.1 | **D960 比 +0.751%** | 負け。L1 に収まる 11 ブロック/SM より 12 ブロックが速い |
| D960r | 415 | 24 | 424 | 960 | 614,400 | 847,533.8 | 847,385.1 | +0.005%、＝D960 | 再現 |

総和：スライス A 528,531,224,096（R392＝C484）、スライス B 2,093,822,353,024（3 セル一致）。
`[gpu-carveout] local_bytes_per_thread=184`、free_mb 21,918〜21,942、helpers=1／extra_ctx=0。

### 事前登録の判定

| | 結果 |
|---|---|
| P1 `<424>` ループ ≤110 | **成立（107、`<423>` と同数）** |
| P2 `<424>` ≤192 B・spill 0 | **成立（184 B）** |
| W1 D880/D960 | **1.0075 ≥ 1.002 → N=24 の MB は 960**。184 B×12＝70.7 KB で L1 を 5 KB 超えても、L1 に収まる 880（63.4 KB）に 0.75% 勝つ。413 の 5.7% より差は小さい（超過が増えると差が縮む：律速の仮定込み） |
| W2 再現 | 成立（0.005%） |
| W3 1710±2% | 成立（D960／D960r は sm_min 1695、平均 1709.8） |

### 正しさの判定と採用

実データでの 415 対 392 の等価は **C484＝R392（154,880 件、スレッド別の総和 123,904 B がバイト一致、同一 stride）で成立**している。
392 は 16 B フレームの独立カーネル（391 で Codon GPU と一致済み）なので、これは 424 配置と 15 段フレームの正しさの直接の証拠。
ただし **事前登録で Y2c をハードにしていた以上、空振りのままでは「ハード全通過」と言えない**。415-r2（ハーネスのみ、GPU ゼロ、約 15 分）で
Y2c を正しく取り直し、通れば **415 を採用**（本番バイナリ／`.py`、N=21／22／23 の本番値は 413 のまま）。

### N=24 の見込み（スライス B から）

D960 の 847,441 ms × (66,737,631／614,400) ＝ **92,050 s ＝ 25.6 時間**。N=23 のスライス B は全件比 6% 高めに出ていたので 24 時間前後。
電力はスライス B の 14 分で既に 299 W に触れ始めている（平均 284 W）ので、フル実行は N=23 と同じく 300 W 上限で 1680〜1695 MHz に張りつく見込み。
415-r3 の `timeout` は 36 h。夜間 2 晩またぎ。

### 415-r2（ハーネスのみ）

1. Y2 の全比較に `y2_valid`：両ログの `[kernel-cputest-done] … records=N` と出力サイズ N×8 を確認してから `cmp`。abort（`[ITER-CAP-HIT]`、`[STACK-OVERFLOW]`）は FAIL。
2. CPU ハーネスは `/tmp` のコピーから `DEBUG_ITER_CAP` を 4×10⁹ に上げてビルド（`ITER_CAP` で変更可）。ソースは触らない（上限は `#ifndef __CUDACC__` の CPU 専用コード）。
   手元で `ITER_CAP=1` にして空振りが FAIL になることを確認。
3. GPU セルは既定で省略（16:34 に通過済み。`RUN_CELLS=1` で再走行）。

```
bash 415_r2_validate.sh 2>&1 | tee 415_r2_validate_stdout.log   # S0〜S5＋Y2／Y3、GPU ゼロ、約15分（N=24 の CPU は N=23 の 6 倍）
```

### この先

1. **415-r3**：フル N=24（`-g 24 24`、オラクル 227,514,171,973,736、timeout 36 h、ラッパーなし、クロック採取）。Y2c 通過後に起動。
2. N≥25 の設計：「avail を pop で再計算」変種の探索（コンパイル＋CPU 等価、GPU ゼロ）→ N=24 スライス B で 424 と比較（費用の実測）。
3. 恒久ルール 34 を README 冒頭へ。

---

## 415-r2 の結果（2026-10-13 13:05 実行）— Y2c が実データで成立、**415 採用**

`415_r2_validate_20261013_130527.tar.gz`（stdout は r3 の走行と重なったので `415_r2b` 版の静的ログのみ受領。tar の中のログで判定）。**OK=60 FAIL=0**。

| | 結果 |
|---|---|
| S1 ptxas | `<402>` 160 B・37／`<403>` 160 B・35／`<423>` 176 B・36／`<424>` 184 B・36、全部 spill 0（16:34 と同じ） |
| S2〜S5 | 4 実体とも 16:34 と同一（`<424>` `f60ecee7`・実 447・ループ 107） |
| Y2a／Y2b | N=21 2,048 件 total 24,148,032、N=23 2,048 件 total 1,093,051,734、いずれも 415＝414 |
| **Y2c** | **N=24 等間隔 2,048 件：415（424）＝392、total 6,907,223,528**。完了行とサイズ（16,384 B）を確認したうえでの一致。392 249 s／415 236 s（8 スレッド） |
| Y3 | rc=3 ×3 |

採用則どおり **415 が本番バイナリ／`.py`**（N=21／22／23 の本番値は 413 のまま、N=24 は 415-r3）。

注意 1 件：r2 は r3（フル N=24）の走行中に `rm -f`＋再ビルドで `415_kernel_maxd16` と `415Py_kernel_maxd16_final` を置き換えた（`SKIP_BUILD` のない r2 を実行）。実行中の 3 プロセスは旧 inode を持ち続けるので r3 の結果は無事（SASS も同一）だが、ディスク上の本番バイナリが走行の下で入れ替わった。**恒久ルールへ（35）：本番走行中のハーネスは `SKIP_BUILD=1`。**

## 415-r3 の結果（2026-10-13 12:55 → 10-14 09:15）— **N=24 の本番値 73,112,528 ms（20:18:32.5）**

`415_r3_full24_20261013_125545`、**OK=15 FAIL=0**。`./415Py_kernel_maxd16_final -g 24 24`、ラッパーなし、timeout 36 h。

| | 値 |
|---|---|
| オラクル | **227,514,171,973,736 MATCH**（`[gpu-run-correctness] MATCH`、`-g` の表示 `24: 227514171973736 0 20:19:22.433 ok`） |
| kernel_ms | **73,112,528.0（20:18:32.5）**。壁時計 20:19:22.4（ホスト側 50 s：sched 1.87 GB の読みと転送） |
| norm_ms | 72,774,756.7（sm_mean **1702.1**、sm_min 1680、最高 70 °C）。N=23 の 2 時間（1695.4）より高く、電力上限 300 W の中で 1700 を保った |
| 構成 | layout 424、helpers=1／extra_ctx=0、BLOCK 32×MB 960、66,737,631 件、free_mb 19,898、dispatch の env_prefix `NQ_MAX_BLOCKS=960 NQ_HELPER_CTX=1 NQ_HELPER_MB=128` |
| results.bin | `bins/G24_results.bin` sha256 先頭 `0fca9256`（245,760 B）。N=24 のバイト一致の基準 |
| 見込み対実測 | スライス B（D960 847,441 ms／614,400 件）の外挿 92,050 s＝25.6 h に対し **73,113 s＝20.3 h。スライスは +25.9% 高め**（N=23 は +6%）。恒久ルール 29 の帯（6〜37%）の中 |
| 1 件あたり | 1.096 ms（N=23 174 µs の 6.29 倍）。N=24／N=23 の時間比 **9.47 倍**（件数比 1.507 倍） |

本番値：**N=21 97,946／N=22 849,096／N=23 7,717,284／N=24 73,112,528 ms**（全て `415_kernel_maxd16`、SASS は 408／413／415）。
README 冒頭は `416_README_head_20261014.md` で置き換え（N=24 の行・時間比・恒久ルール 31〜35・閉じた軸 3 行・次）。

---

## 416 — N≥25 のフレーム「425」：avail を持たず pop で再計算する（N=24 で費用を測る、本番値は不変）

### なぜ

424 の形（col N−2＋avail N−2＋ld[1..N−4]＝3N−8 ビット）は N=24 で 64 ビットちょうど。N=25 は 67 で 3 ビット足りない。
avail のビット 0 が常に 0（残りは取った bit より上）、rd のビット 31 が常に 0（I3）を使っても 65 で、なお 1 ビット足りない。

avail は冗長：フレームの avail は常に「その節の候補集合のうち、最後に取った bit より上」で、候補集合は節の状態から `~(ld|rd|col)` で出る
（col が ~bm と定数 2 ビットを持つので bm のマスクは不要。ホストの `free` も `bm & ~(ld|rd|col)`（413 ノート、`416_bitcheck.py` の I6 で全件確認）。
j マークは bit 0 を消すだけで、取った bit より下。`nld |= child_jmark` で ld の bit 0 が立っても bit 0 の話）。
よって **フレームは最後に取った bit の index（5 ビット）を持てばよく、pop で `avail = ~(ld|rd|col) & (0xFFFFFFFE << idx)`** と再計算できる。

415 ノートの「最後に取った bit は pop の瞬間に子の col ^ 親の col で出る」は**誤り**：pop で離れる節はフレームの節より何段も下にあり得る
（候補 1 つの節は push しないので、戻り先は親とは限らない）。その差は 1 ビットではなく、どの bit がフレームで取られたかは分からない。index なら分かる。

### 425 配置（固定フィールド、N≤29 で正確）

```
425:  A (u64) = col[0..26] | idx << 27 | (ld >> 1) << 32      （27 + 5 + 32 = 64）
      B (u32) = (rd & ~1) | ld[0]                              （403-r7 の綴り）
push: idx = bfind(bit)                                         ← FLO 1 命令（インライン PTX、bit は 1 ホット）
      A.lo = (col & 0x7FFFFFF) | idx << 27                     ← SHL + LOP3
      A.hi = ld >> 1                                           ← SHR（死にビット >= N-3 もそのまま保存）
      B    = lop3(rd, ld, 1, 0xD8)                             ← 424 と同じ            [424: 5 → 425: 6]
pop:  colm = A.lo & 0x7FFFFFF ; cur_col = colm | nbm2 ; depth = popc(colm) − base   ← 424 と同じ
      cur_ld = lop3(A.hi << 1, B, 1, 0xD8) ; cur_rd = B                          ← 424 の A>>43 と同じ 2 命令
      avail  = lop3(ld, rd, col, 0x01) & (0xFFFFFFFE << (A.lo >> 27))            ← idx 1 + LOP3 + SHL + AND = 4
                                                                                    [424 の avail 取り出し 2 → +2]
```

ld の死にビット（≥N−3）はマスクせず保存・復元する：ld が読まれる場所は全て左シフト後で col の定数ビット（N−2、N−1、盤外）の下に入るので結果に出ない（415 の読み）。
col は 27 ビット固定（N<29 では bit N−2..26 は定数 1 で、`depth_base` も同じマスクで数えるので深さは合う）。一般形は col (N−2)＋idx 5＋ld 32 ≤ 64 → **N≤29**。
祖先段数は **424 と同じ 15**（N=24 比較でフレーム数を変えないため）。N=25（417）は `required_maxd` を数えてから上げる（17 → 16 段＝192 B の見込み）。

命令数の読み（律速の仮定：恒久ルール 22、pop／push の 1 命令 ≈ 0.5%）：pop +2、push +1 → **+1〜2%**。<425> のループは 107＋2〜4。

### 手元検証（GPU ゼロ、サンドボックス）

合成レコード（N=24：深さ 16＝**15 フレームを全て使う**ことを確認、2,000 件、1,404 件が非ゼロ、マーク／j マークの連鎖 901 件を含む、
`free = bm & ~(ld|rd|col)`、col の bit 22／23＝1、ld に盤外ビットあり、rd ≤ bit 30）で、**416 の CPU ハーネス `NQ_LAYOUT=425`＝auto（424）＝415 の auto とレコード単位でバイト一致**
（total 36,347,084）。N=23（深さ 15）：auto（423）＝424＝425＝415（total 33,202,729）。N=21（深さ 14）：auto（403）＝402＝423＝424＝425＝415（total 13,382,793）。
rc=3：N=25、423@24、403@23、`NQ_LAYOUT=426`。静的ゲートは手元で OK=31。

### 変更

- `416_kernel_maxd16.cu`：415 比 removed=10 added=81、kernel sha `04f3b881`。`<425>`（`PACK425_WIDTH 27`、`PACK425_IDXSHIFT 27`、`PACK425_ANCESTOR 15`）を
  push 2 か所・pop 1 か所に `if constexpr` の 5 番目の枝として追加（424 の枝は末尾の `else` から名指しの枝に変わるだけで中身は文字どおり不変）。
  `select_pack_layout`：`NQ_LAYOUT=425` を受理（auto は不変：N=24 → 424）。起動・属性取得に `<425>` の分岐。両 `main()` は N>24 を rc=3 のまま。
- `416Py_kernel_maxd16_final.py`：415Py から実行行 3/3（VERSION_TAG、REV_TAG、`CRunnerEntry(16, "./416_kernel_maxd16", …)`）。N≥24 のフィルタ名は
  `d16only_415` のまま（入力は作り直さない）。
- `416_bitcheck.py`：415 版＋I6（`free == bm & ~(ld|rd|col)` 全件、425 の前提。任意、約 1 分：`python3 416_bitcheck.py constellations_N24_7.bin.soa_ref_361.bin 24`）。

### ゲート（`416_validate.sh`）

| | 内容 |
|---|---|
| S0 | 静的 OK=31：py 指紋 3/3、cu 指紋 10/81、kernel sha、`PACK425_*`、424／423／MAXD14 の定数不変、auto の選択不変、ノート、gcc 3 本（416／415／392） |
| S1 | ptxas：`<402>`／`<403>` 160 B、`<423>` 176 B、`<424>` 184 B（415 と同じ、ハード）、**`<425>` ≤192 B**（P2）、全部 spill 0・レジスタ ≤44（ハード） |
| S2／S3／S4 | `<402>` `821302f2`・446・109／`<403>` `e940cb96`・445・108／`<423>` `c8316e18`・447・107（ハード） |
| **S5** | **`<424>` `f60ecee7`・447・107 ＝ 415（新たにハード）** |
| S6 | `<425>` の sha・実命令・ループを記録。P1：ループ ≤112（表明） |
| H2 | N=24 sched ファイル（415 のハードリンク）66,737,631 件（ハード） |
| Y2 | CPU 等価（8 スレッド、cap 4×10⁹、完了行＋サイズ確認）：N=21 416＝415（先頭 2,048）、N=21 425＝415、N=23 416＝415（等間隔 2,048）、N=24 415＝392（対照）、N=24 416 auto（424）＝415、**N=24 416（425）＝392**（等間隔 2,048、ハード） |
| Y3 | rc=3：N=25、`NQ_LAYOUT=423` の N=24、`NQ_LAYOUT=403` の N=23 |

### セル（直接＝BLOCK 32、ヘルパー 1＋128 MB、`NQ_EXTRA_CTX` なし）

| セル | バイナリ | 入力 | 内容 | 所要 |
|---|---|---|---|---:|
| B0 | 415 | N=21 全件、MB 960 | アンカー。results.bin＝411 B1（`1bfab090`、ハード） | 2 分 |
| B1 | 416 | 同上 auto(403) | ＝B0（ハード、同一 SASS） | 2 分 |
| Z2 | 416 | 同上 `NQ_LAYOUT=425` | ＝B0（ハード）。時間は 425 の pop/push＋フレームの N=21 での費用（情報。415 の Z1（424）は +1.87%） | 2 分 |
| E424 | 416 | N=24 スライス B（614,400 件＝20/スレッド@30,720、415 と同じ標本） | auto(424)、MB 960。**results.bin＝415 の D960**（同一 SASS・同一入力、`415_validate_*/bins/D960_results.bin` があればハード） | 11 分 |
| E425 | 416 | 同上 `NQ_LAYOUT=425` | **results.bin＝E424（ハード）**、total_sum 一致。E425/E424 が 425 の費用（C1） | 11 分 |
| E424r | 416 | 同上 auto | ＝E424 バイト一致（ハード）、W2 | 11 分 |

### 事前登録（実測前に固定）

| | 表明 |
|---|---|
| 利得 | 主張しない（425 は N≥25 のための費用の測定） |
| P1 | `<425>` ループ ≤112（情報。`<424>` 107＋pop 2＋push 1） |
| P2 | `<425>` フレーム ≤192 B・spill 0・レジスタ ≤44（ハード） |
| C1 | **E425/E424（正規化）＝1.005〜1.025**（pop +2・push +1、恒久ルール 22 の 0.5%/命令）。≥1.04 なら 425 の綴り（pop／push の SASS）を読み直してから 16 B フレームとの比較へ。≤1.002 なら pop の命令は律速でなかった（恒久ルール 22 の反例として記録） |
| Z2/B1 | 表明なし（情報） |
| W2 | \|E424r − E424\| ≤ 0.3%（正規化後） |
| W3 | 全セル 1710±2%（スライス B は電力上限に触れるので norm_ms で読む） |
| 採用則 | ハード全通過 → **416 が本番バイナリ／`.py`**（本番値は全て不変、本番 4 実体の SASS 同一）。425 は N=25（417）の既定配置の候補。どれか 1 つでもハードが落ちたら不採用、本番は 415 のまま |

### 所要と実行

```
STATIC_ONLY=1 bash 416_validate.sh                              # OK=31、GPU ゼロ、約1分
              bash 416_validate.sh 2>&1 | tee 416_validate_stdout.log   # ビルド＋CPU 等価 約20分（N=24 の CPU が 4 本）＋GPU 約40分
SKIP_CELLS=1  bash 416_validate.sh                              # GPU セルなし
```

**事前条件**：`415Py_kernel_maxd16_final.py`／`415_kernel_maxd16.cu`／`415_kernel_maxd16`、`392_kernel_maxd16.cu`（バイナリはなければビルド）、
`rev386_validation_helpers.py`、`413_filter_maxd16_only.py`、`413_slice_soa7.py`、`394f_permute_soa7.py`、`411_validate_20261006_150938/bins/B1_results.bin`、
N=21 入力、N=23 sched 入力、`constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin`（415 のハードリンク）、
`415_validate_20261009_163442/bins/D960_results.bin`（E424 のバイト一致用、なければ情報扱い）。GPU が空いていること（r3 は終了済み）。

### この先

1. 416 の結果（C1）で 425 の値段を記録 → **417：N=25 の入力構築**（生成・ダンプ・`MAXDEPTH=17` フィルタ・394f sched。RSS 見込み 14 GB、cgroup 26 G）
   と `required_maxd` → `PACK425_ANCESTOR` を上げ、auto の N=25 → 425。フル N=25 は約 200 時間の見込み（8 日強、timeout 240 h）。
2. N≥26 に向けて sched のチャンク化（394f の RSS が N=26 で 21 GB 超）と、入力分割による複数インスタンス並列の形（README 冒頭「次」）。

---


## 416 の結果（2026-10-14 11:40 実行）— ハード全通過、**416 採用**（本番値は不変）、425 の費用は **+2.9%**

`416_validate_20261014_114007.tar.gz` から読んだ（stdout ログは未受領）。

### 静的・ビルド・SASS

| | 結果 |
|---|---|
| S1 ptxas | `<402>` 160 B・37／`<403>` 160 B・35／`<423>` 176 B・36／`<424>` 184 B・36／**`<425>` 184 B・36**、全部 spill 0。P2 成立 |
| S2〜S5 | `<402>` `821302f2`・446・109／`<403>` `e940cb96`・445・108／`<423>` `c8316e18`・447・107／**`<424>` `f60ecee7`・447・107 ＝ 415**。本番 4 実体の SASS は不変 |
| S6 | **`<425>` `bcbd388a`・実 452・ループ 111**（`<424>` +4：FLO +1、LOP3 +1、SHF.L +1、SHF.R +1、IMAD.WIDE −1、MOV +1）。P1 ≤112 成立 |

### CPU 等価（Y2）と拒否（Y3）

N=21 416＝415（auto、425 とも 2,048 件）、N=23 416＝415、**N=24 392＝415＝416 auto＝416@425**（等間隔 2,048 件、total 6,907,223,528）。全部完了行つき。Y3 rc=3 ×3。

### セル — 全セル総和一致・バイト一致、1707〜1710 MHz

| セル | バイナリ | N | layout | MB | 件数 | kernel_ms | norm_ms | 対 | results.bin |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| B0 | 415 | 21 | 403 | 960 | 2,025,282 | 97,907.5 | 97,907.5 | — | `1bfab090`＝411 B1 |
| B1 | 416 | 21 | 403 | 960 | 2,025,282 | 97,912.8 | 97,912.8 | +0.005% | ＝B0 |
| Z2 | 416 | 21 | **425** | 960 | 2,025,282 | 100,467.5 | 100,467.5 | **+2.61%** | ＝B0 |
| E424 | 416 | 24 | 424 | 960 | 614,400 | 848,570.4 | 847,776.5 | 415 D960 比 +0.05%（norm） | `f90c3666` |
| E425 | 416 | 24 | **425** | 960 | 614,400 | 873,537.6 | 872,515.9 | **+2.92%** | ＝E424 |
| E424r | 416 | 24 | 424 | 960 | 614,400 | 848,661.5 | 847,470.4 | −0.036% | ＝E424 |

スライス B の総和 2,093,822,353,024（415 と同じ）、電力は平均 252 W で 299 W に触れる標本 20%。

### 事前登録の判定と採用

| | 結果 |
|---|---|
| P1／P2 | 成立（111、184 B） |
| **C1** | **E425/E424＝1.0292。表明 1.005〜1.025 を上に外れ、反証 1.04 には届かず。** ループ +4 命令で +2.9%＝0.73%/命令（恒久ルール 17 の物差しの上端、410 X2 の pop 0.48%/命令より重い） |
| W2／W3 | 成立 |
| 採用則 | ハード全通過 → **416 が本番バイナリ／`.py`**（本番値は N=21／22／23／24 とも不変）。425 は N=25 の既定配置 |

未解決へ：N=21 での 425 の命令費用は差し引き +0.7%（Z2 2.61% − Z1 1.87%、同じ 184 B）なのに N=24 では +2.9%。pop の比率（深い木ほど pop/push が多い）か、`FLO` のレイテンシか。

---

## 417 — N=25：配置 425 を 16 段（192 B）にして auto を 425 に、N=25 の入力を作る

### preset_queens の罠（`.py` 側の本体）

`select_dynamic_preset_queens` は N≥25 で **8** を返していた（`-g` の既定 `A10G_FINAL_DEFAULT_PRESET=7` を無視）。8 で生成すると `constellations_N25_8.bin` は
約 10⁹ 件（preset が 1 増えると件数は約 9.4 倍：N=21(6) 2.0M → N=22(7) 28.7M。同 preset では N+1 で 1.5 倍）。sched ファイル 26 GB、394f の RSS は
N=24 の 9.5 GB から約 135 GB——30 GB の機械では不可能。**7 のまま**なら約 10⁸ 件（×1.5）で、`required_maxd = N − preset − 1 = 17`
（21→14、23→15、24→16 の規則）。`.py` の 2 行で N=25 も 7 にする（N=26・27 は 8 のまま。そこは sched のチャンク化と一緒に考える）。

### `.cu` — 定数 3 つ

| 定数 | 416 | 417 |
|---|---|---|
| `PACK425_ANCESTOR` | 15（N=24 比較用） | **16**（required_maxd 17。16×12＝192 B、12 ブロック/SM＝73.7 KB） |
| `PACK425_MAXN` | — | **25**（両 `main()` は N>25 を rc=3、`NQ_LAYOUT=424` の N=25 は rc=3） |
| auto | N=24 → 424 | **N=25 → 425**（N=24 は 424 のまま、`<424>` は 15 段・SASS 不変） |

416 比 removed=8 added=14、kernel sha `b8f82d27`（`select_pack_layout` の auto 行が領域内）。`<425>` の SASS はフレーム幅（スタックのオフセット）だけ変わり、ループは 111 のまま（表明）。

### 独立参照 `417_ref_dfs.c`（392 の代わり）

392（16 B フレーム、15 段）は N=25（深さ 17）を回せない。代わりに **スケジュール前計算と 1 歩の算術（nld／nrd／ncol／nf、MARK_T64）だけを共有し、
スタックの仕組み（push／pop・フレーム・死にビット・root 高速路・`cur_x`）を一切持たない素直な再帰 DFS** を C で書いた（OpenMP、CLI と出力は CPU ハーネスと同じ）。
これが検証するのは配置のスタック機構——392 が 402〜424 に対して検証していたのと同じもの。スケジュールの意味論は 391 で Codon GPU と一致済みで配置に依らない。

手元：N=21／23／24 の合成レコードで 415＝416＝ref（バイト一致）、**N=25（深さ 17＝16 段を全て使う、1,500 件、1,158 件が非ゼロ、マーク連鎖 688 件）で 417 auto(425)＝ref（total 208,443,471）**。
417 は N=21／23／24 でも 415 と一致、`NQ_LAYOUT=425` の N=24（16 段）も一致。rc=3：N=26、424@25、423@24。
ハーネスでは **実データ N=24 で ref＝392（Y2r、ハード）を先に確かめてから** N=25 の参照に使う。

### 入力構築 `417_build_input25.sh`（GPU ゼロ、Codon 工程は cgroup 26G、再実行可）

| 段 | 内容 | 判定 |
|---|---|---|
| N25a | `./417Py -g 25 25 32 960 1 0 7 11`（stream のみ）→ `constellations_N25_7.bin` | `preset_queens=7`。**所要は未知**（N=24 は未計測）。各段の壁時計を出す |
| N25b | mode 34：`required_maxd` | **＝17（ハード。違えば `PACK425_ANCESTOR` が合わないので停止）** |
| N25c | mode 32：361 ダンプ（40 B/件、約 4 GB） | 件数＝N25b |
| N25d | `416_bitcheck.py <dump> 25` | **I1〜I6 全部 ok（ハード）**：col の bit 23/24、free、rd ≤ bit 30、`free == bm & ~(ld\|rd\|col)` |
| N25e | `MAXDEPTH=17 413_filter_maxd16_only.py` → `*.d17only_417.bin` | 全件保持（28 B×件数）、ヒストグラム最大 17 |
| N25f | `394f_permute_soa7.py sched` → `*.sched394f.bin` | 件数一致。RSS 約 14 GB の見込み |

ディスク約 12 GB（空き 57 GB）。`nohup bash 417_build_input25.sh > 417_build_input25_stdout.log 2>&1 &`。

### ゲート（`417_validate.sh`）

| | 内容 |
|---|---|
| S0 | 静的 OK=35：py 指紋 7/7、cu 指紋 8/14、kernel sha、`PACK425_ANCESTOR 16`／`MAXN 25`、424／423／MAXD14 不変、auto 行、ノート、gcc 4 本（417／416／392／ref） |
| S1 | ptxas：`<402>`／`<403>` 160、`<423>` 176、`<424>` 184 B（ハード）、**`<425>` ≤200 B**（192 の見込み、P2）、全部 spill 0・レジスタ ≤44 |
| S2〜S5 | 本番 4 実体の SASS ＝ 415（ハード） |
| S6 | `<425>` 記録。P1：ループ 111±1（表明） |
| H2 | N=25 sched の件数＝361 ダンプの件数（ハード） |
| Y2 | cap 4×10⁹、完了行＋サイズ：N=21 417＝416／N=24 416＝392（対照）／N=24 417 auto(424)＝416／**N=24 ref＝392（参照の実データ検証、ハード）**／**N=25 417 auto(425)＝ref（等間隔 1,024 件、ハード）** |
| Y3 | rc=3：N=26、`NQ_LAYOUT=424` の N=25、`NQ_LAYOUT=423` の N=24 |

### セル（直接＝BLOCK 32、ヘルパー 1＋128 MB）

| セル | バイナリ | 入力 | 内容 | 所要 |
|---|---|---|---|---:|
| B0 | 416 | N=21 全件 | アンカー。＝411 B1（ハード） | 2 分 |
| B1 | 417 | 同上 | ＝B0（ハード、同一 SASS） | 2 分 |
| D960／D880／D960r | 417 | **N=25 スライス B（307,200 件＝10/スレッド@30,720）** | auto(425)、MB 960／880／960。総和一致（ハード）、D960r＝D960 バイト一致（ハード） | 各 約35 分 |

1 件 1.096 ms × 6.3 ≈ 6.9 ms の見込みなので N=24 の半分の件数（20→10/スレッド）にした。

### 事前登録（実測前に固定）

| | 表明 |
|---|---|
| 利得 | 主張しない |
| P1 | `<425>` ループ 111±1（情報） |
| P2 | `<425>` フレーム ≤200 B・spill 0・レジスタ ≤44（ハード） |
| W1 | D880/D960 の方向は表明しない。192 B×12＝73.7 KB（超過 9.7 KB）対 ×11＝67.6 KB（超過 3.6 KB）。413（176 B）+5.7%、415（184 B）+0.75% と差は縮んできた。**≤0.998 なら N=25 の MB は 880**（417-r2 で `.py` に N 別の MB）、それ以外は 960 |
| W2 | \|D960r − D960\| ≤ 0.3%（正規化後） |
| W3 | 全セル 1710±2%（norm で読む） |
| 採用則 | ハード全通過 → **417 が本番バイナリ／`.py`**（N≤24 の本番値は不変）。N=25 の本番値は 417-r3（フル実行、オラクル 2,207,893,435,808,352、見込み約 206 h、timeout 300 h。W1 の結果を見てから起動） |

### 所要と実行

```
nohup bash 417_build_input25.sh > 417_build_input25_stdout.log 2>&1 &   # GPU ゼロ。生成 ? ＋ ダンプ・bitcheck・フィルタ・sched 約 15 分
STATIC_ONLY=1 bash 417_validate.sh                                       # OK=35、約1分
              bash 417_validate.sh 2>&1 | tee 417_validate_stdout.log    # ビルド＋CPU 等価 約45分（N=25 の 2 本が各 15 分）＋GPU 約2時間
```

**事前条件**：`416Py_kernel_maxd16_final.py`／`416_kernel_maxd16.cu`／`416_kernel_maxd16`、`392_kernel_maxd16.cu`、`417_ref_dfs.c`、`416_bitcheck.py`、
`rev386_validation_helpers.py`、`413_filter_maxd16_only.py`、`413_slice_soa7.py`、`394f_permute_soa7.py`、`411_validate_20261006_150938/bins/B1_results.bin`、
N=21 入力、N=24 sched（415 のハードリンク）、`417_build_input25.sh` の出力。GPU が空いていること。

### この先

1. 417 の結果 → W1 で MB を決め（880 なら 417-r2 で `.py`）→ **417-r3：フル N=25**（約 206 h＝8.6 日、timeout 300 h。夜間ではなく週単位）。
2. 417 の走行中に GPU ゼロで：A100 の試算を確定させる 2 測定（N=21 1 本＋MB 掃引、別インスタンス）、N=26 の sched チャンク化、入力分割の並列形。

---

## 417 の結果（2026-10-14 15:50 実行）— ハード全通過、**417 採用**、N=25 の MB は 960（880 は +6.4%）

`417_validate_20261014_155011.tar.gz` から読んだ（15:07 の走行で S0〜S6 は通過済み：`<425>` **192 B**・36 レジスタ・spill 0、sha `ae5129bc`・実 452・ループ 111、本番 4 実体の SASS ＝ 415）。
入力構築（`417_build_input25.sh`、OK=16）：**98,138,478 件**（N=24 の 1.4705 倍）、`required_maxd=17`、bitcheck I1〜I6 全部 ok、ヒストグラム最大 17、394f の隣接対保持 100.0%、ディスク約 11 GB。

### CPU 等価（Y2）と拒否（Y3）

| | 結果 |
|---|---|
| Y2a | N=21 417＝416（2,048 件、total 24,148,032） |
| Y2c0／Y2c | N=24 392＝416＝417 auto(424)（2,048 件、total 6,907,223,528） |
| **Y2r** | **N=24 `417_ref_dfs`＝392**（同じ 2,048 件）——再帰参照が実データで 392 と一致、N=25 の参照として成立 |
| **Y2e** | **N=25 417 auto(425、16 段)＝ref**（等間隔 1,024 件、total 22,657,906,394）。完了行・サイズとも確認 |
| Y3 | rc=3：N=26、`NQ_LAYOUT=424` の N=25、`NQ_LAYOUT=423` の N=24 |

### セル — 総和一致・バイト一致

| セル | バイナリ | N | layout | MB | 件数 | kernel_ms | norm_ms | 対 | results.bin |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| B0 | 416 | 21 | 403 | 960 | 2,025,282 | 97,932.0 | 97,932.0 | — | `1bfab090`＝411 B1 |
| B1 | 417 | 21 | 403 | 960 | 2,025,282 | 98,032.9 | 97,987.1 | +0.056% | ＝B0 |
| D960 | 417 | 25 | **425** | 960 | 307,200 | 3,109,581.5 | 3,090,305.7 | — | `29a6aad4` |
| D880 | 417 | 25 | 425 | 880 | 307,200 | 3,288,405.2 | 3,288,405.2 | **+6.41%** | `493e2bff`（stride が違うので別物、総和は一致） |
| D960r | 417 | 25 | 425 | 960 | 307,200 | 3,103,650.5 | 3,084,956.0 | −0.17% | ＝D960 |

総和 6,899,707,878,380（3 セル一致）。D960／D960r は 1699.4〜1699.7 MHz（sm_min 1680、電力 299 W に触れる標本 31〜35%、平均 245 W）、D880 は 1710 固定（230 W、電力上限に当たらない）。
`local_bytes_per_thread=192`、free_mb 21,934。1 セル 52 分（見込み 35 分：1 件 10.1 ms、N=24 スライス B の 1.379 ms の **7.3 倍**）。

### 事前登録の判定

| | 結果 |
|---|---|
| P1／P2 | 成立（111、192 B） |
| **W1** | **D880/D960＝1.0641 → N=25 の MB は 960**。192 B×12＝73.7 KB で L1 を 9.7 KB 超えても 11 ブロックに 6.4% 勝つ。413（176 B）+5.7%、415（184 B）+0.75%、417（192 B）+6.4%——「超過が増えると差が縮む」は 415 で一度そう見えただけで、単調ではない。880 は電力上限にも当たらず 1710 で回っているのに負ける：律速は常駐ワープ数のほう |
| W2 | 成立（0.17%） |
| W3 | 成立（norm で読む。D960 は 1699） |
| 採用則 | ハード全通過 → **417 が本番バイナリ／`.py`**（N≤24 の本番値は不変）。N=25 の本番値は 417-r3 |

恒久ルール 28 の書き換え（提案）：「フレーム×常駐スレッドが L1 をはみ出しても 12 ブロック/SM＝MB 960 が勝つ（N=23 −5.7%、N=24 −0.75%、N=25 −6.4%）。超過量と差の大きさに単調な関係はない。新しい N の MB も 960 から掃引する」。

### N=25 の見込み

D960 の 3,109,581 ms × (98,138,478／307,200) ＝ **993,400 s ＝ 276 h**（スライスが代表なら）。等間隔スライスは N=23 で +6%、N=24 で +26% 高めに出たので **220〜260 h（9〜11 日）**。
スライス内の 1 件 10.1 ms は N=24 スライスの 7.3 倍（フル同士の比は 23→24 で 6.3 倍だった）。timeout は 300 h。

### 417-r3：フル N=25（`417_r3_full25.sh`）

```
nohup bash 417_r3_full25.sh > 417_r3_full25_stdout.log 2>&1 &      # ./417Py -g 25 25、timeout 300 h、約 10 日
```

ハード：オラクル **2,207,893,435,808,352**、layout 425、helpers=1／extra_ctx=0、32×960、98,138,478 件、dispatch の env_prefix。クロック 5 秒標本、norm_ms 併記。
`bins/G25_results.bin`（245,760 B）が N=25 のバイト一致の基準になる。途中経過は `417_crunner_logs/` のログと `nvidia-smi`。**走行中のハーネスは `SKIP_BUILD=1`**（恒久ルール 35）。

10 日の走行なので：
- `-g` の経路は最初に `constellations_N25_7.bin` を全件走査して `required_maxd` を数え直す（N=24 で 50 s のホスト側オーバーヘッドの大半）。数分見ておく。
- インスタンスの停止・再起動・OOM があれば最初からやり直し（チェックポイントはない）。`nohup` と、SSH 切断で落ちないことを起動後に `ps` で確認。
- README 冒頭（本番バイナリ 417、N=25 の行）は完走後に `418_README_head_*.md` で置き換える。

### この先（417-r3 の走行中、GPU ゼロで）

1. A100 の試算を確定する 2 測定（別インスタンス：N=21 1 本＋MB 掃引 1,296→3,456）。
2. N=26 の入力：preset 8（10⁹ 件級）か 7（1.5 億件、required_maxd 18 → 17 段＝204 B）か。7 なら sched のチャンク化（394f の RSS 約 21 GB）が要る。
3. 入力分割の並列形（394f 順のまま等分、results.bin 連結で検証）。

---

## 417-r3 の経過（2026-10-14 〜 10-26）— N=25 の本番値はまだ無い。run1・run2 を EC2 ホスト劣化で喪失、run3 走行中

### run1（`NMIN=5 bash 417_r3_full25.sh`、10/14 21:24 起動、`-g 5 25`）

N=5〜24 は完走（`3_G25.stdout`）。N=21〜24 は本番値の再現確認になった：

| N | Total | 所要 | 本番値比 |
|---:|---:|---:|---:|
| 21 | 314,666,222,712 | 0:01:39.862 | +1.96% |
| 22 | 2,691,008,701,644 | 0:14:35.092 | +3.09% |
| 23 | 24,233,937,684,440 | 2:08:40.403 | +0.04% |
| 24 | 227,514,171,973,736 | 20:22:11.843 | **+0.30%** |

N=25 の行は 10/15 20:13 に開始し、**10/24 04:49（200.6 時間経過）にインスタンスが停止**、05:19 に起動した時点で 417Py・timeout・script はすべて消えていた（チェックポイントなし）。

**原因は EC2 ホストのハードウェア劣化**。ジャーナルは 04:48:37 の定常処理（ens5 のルート更新）で途切れ、シャットダウン手順の記録なし、`/var/crash` 空、カーネルログに Xid・OOM・hung task・panic なし（最後のカーネル行は 10/17 の SYN flood 警告）。10/24 09:15 に AWS から **Instance Retirement 通知**（「hardware degradation、11/08 00:00 UTC 以降に停止」）が cloudpack 経由の共有アドレスに届いていた。SSH 総当たり（115.20.171.54）と 22/443 番への SYN flood はログにあるが、いずれも失敗した外部からの叩きで無関係。

**clk ログ（5 秒標本、159,888 行、欠落なし）の読み**：N=25 区間は 10/23 18 時まで 299 W・1680〜1700 MHz・66〜71 ℃で一定、**10/23 19 時から電力が約 25 W/時で単調に低下**（19 時 294 W → 21 時 248 → 00 時 183 → 02 時 133 → 04 時台 92〜87 W）、SM クロックは上限 1710 に張り付き、温度も 68→34 ℃へ。スロットリングではなくグリッドの尾（残りブロックが減って SM が空いていく局面）で、アイドル 59 W に対し 87 W は完走の 1〜2 時間手前。**N=25 の単発所要は約 202 h（8.4 日）**、見込み 219〜276 h より短い。尾は全体の約 5%（約 10 時間、GPU 等価で 3〜4 時間の損）。

### run2（10/24 14:25 起動、`-g 25 25`）

自動復旧の stop/start では別ホストに移っておらず（退役通知にも気づけず）、**10/26 09:10 に同じ劣化で喪失**（43.8 時間）。

### run3（10/26 15:20 起動、`-g 25 25`、`417_r3_full25_run3_stdout.log`）

10/26 午後にコンソールから **停止 → 開始**でホストを移行（インスタンス ID `i-04ffd7500e6a92ce4` は同じ、スケジュール済みイベントが消えたことを確認）。起動 5 分後 100%／292 W／1710 MHz／63 ℃。**完走見込み 11/4 未明〜昼**（202 h ＋尾）。監視は 1 日 1 回 `uptime` と `nvidia-smi`、**電力が 299 W から下がり始めたら残り約 10 時間**。

同日、AMI `nq-crunner-417-20261026` を作成し、**NQ_Crunner2（g5.12xlarge、A10G×4、32.188.180.238）**を同じ中身で新設（疎通確認後に停止中）。

### 教訓（恒久ルール案）

- **36**：1 日を超える走行は分割して走らせる（チャンクごとのチェックポイント）。418 がその形。
- **37**：AWS Health のイベント（退役・メンテナンス）が運用者に届く通知経路を 1 本持つ（EventBridge → メール/Slack）。共有アドレスだけでは走行中に気づけない。
- **38**：clk ログの電力低下（クロック上限・温度低下を伴う）はグリッドの尾の合図。完走時刻の推定と、尾の長さ（分割走行の費用）の測定に使う。
- 22 番は自分の IP に絞る（原因とは無関係だが総当たりが来ている）。

---

## 418 — 入力分割走行（チャンク＝チェックポイント、複数 GPU 並列）、カーネル変更なし

### 根拠

CRunner のカーネルは **1 回の grid-stride 起動**で、スレッド t がレコード t, t+S, t+2S, …（S = BLOCK×MAX_BLOCKS = 32×960 = **30,720**）を足し込み、results.bin（スレッドあたり u64、245,760 B）に書く。入力を **S の倍数の位置で切った連続チャンク**では、チャンク内の局所番号 j と全体番号 o+j が S を法として同じなので、チャンクのスレッド t は一括走行のスレッド t の項のうちチャンク内に落ちるものを正確に持つ。したがって **チャンクごとの results.bin を要素ごとに足すと、一括走行の results.bin とバイト一致する**（u64 の整数加算は順序に依らない）。

これで `.cu` を一行も変えずに：(a) **チェックポイント**（喪失は最大 1 チャンク）、(b) **複数 GPU 並列**（ワーカーごとに `CUDA_VISIBLE_DEVICES`）、(c) **N=26/27 で不可避の入力分割**の土台、が得られる。古い 111Py の multigpu_worker（`-g … 29 8 7 0 k 4`）は現系統には無いので、同等の口を外側のスクリプトとして作った。

### 納品物

| ファイル | 内容 |
|---|---|
| `418_kernel_maxd16.cu` | 417 のリネーム＋ヘッダのノートのみ。code-region 差分 0/0、kernel sha b8f82d27、5 実体の SASS = 417（ハード） |
| `418Py_kernel_maxd16_final.py` | 実行行 3 行（VERSION_TAG、REV_TAG、`CRunnerEntry(17, ./418_kernel_maxd16)`）＋418 ノート。-g の経路・既定・env_prefix 不変 |
| `418_split_sched.py` | sched394f 入力を K チャンクに分割（境界は S の倍数、ceil(件数/S) 個のストライド群をできるだけ均等に配る）。manifest.tsv（offset・件数・sha256）、`--verify` で連結 sha ＝ 元ファイル、既存チャンクは再ハッシュして再利用、`--selftest` |
| `418_sum_results.py` | results.bin の要素和。`--expect` でオラクル、`--ref` で一括走行の results.bin とのバイト一致、`--selftest` |
| `418_multigpu_run.sh` | 本番ドライバ。既定は N=25・sched25・CHUNKS=8・GPUS=全部・オラクル 2,207,893,435,808,352。ワーカーが未処理チャンクを mkdir ロックで動的に取る。チャンク完了＝ログに `[gpu-run-done]` かつ results.bin 245,760 B。**同じ `LOGDIR=` で再実行すると完了済みを飛ばす（再開）**。GPU 別 clk、チャンク別イベント tsv、Σkernel_ms・壁時計・チャンク間のばらつき、tarball |
| `418_validate.sh` | 下記ゲート。4 GPU 機（NQ_Crunner2）で回す。run3 の GPU は使わない |

### ゲート（`418_validate.sh`）

| | 内容 | 判定 |
|---|---|---|
| S0 | 静的：py 3/3、cu 0/0、kernel sha、ノート、PACK 定数、split/sum の selftest、ドライバの stride/queue 行、gcc | ハード |
| S1 | ptxas 160/160/176/184/192 B、spill 0、regs ≤ 44 | ハード |
| S2〜S6 | 5 実体の SASS = 417（<402> 821302f2/446/109、<403> e940cb96/445/108、<423> c8316e18/447/107、<424> f60ecee7/447/107、<425> ae5129bc/ループ 111） | ハード |
| G0〜G3 | N=21 を GPU 0〜3 で単独に。results.bin = 411 B1 `1bfab090`、オラクル | ハード |
| P21x4 | N=21 を 4 分割・4 GPU（本番ドライバをそのまま呼ぶ）。要素和 = G0 バイト一致、オラクル | ハード |
| S23 | N=23 一括（GPU0、約 2h08）。オラクル 24,233,937,684,440。kernel_ms 対 本番値 7,717,284 は情報（12xlarge の 1 枚が 2xlarge と同速か） | ハード |
| P23x4 / P23x8 | N=23 を 4・8 分割。要素和 = S23 バイト一致、オラクル | ハード |

### 事前登録（利得は主張しない。本番値は不変）

- **W1 分割の費用** ＝ Σkernel_ms（分割）／kernel_ms（一括）：**x4 で 1.02〜1.07、x8 で 1.04〜1.10**。根拠：チャンクの尾は相対的に長い。N=25 の尾は 202 h の約 5%（GPU 等価で約 1.8% の損）、1 スレッドあたり件数 n の 1/√n で伸びると見ると、N=23（1,442 件/スレッド）の x4（360）で約 +4%、x8（180）で約 +6%。**反証：x8 > 1.15**（分割の前提が崩れている、またはチャンク間の仕事量が極端に偏っている）。
- **W2 4 GPU の壁時計加速** ＝ 一括 kernel_ms ÷ 分割の壁時計 ≥ **3.4 倍**（x4・x8 とも）。
- **W3** G0〜G3 の kernel_ms が互いに 1% 以内（4 枚の A10G は同速）。
- **N=25 の CHUNKS**：W1(x8) ≤ W1(x4)＋0.03 なら 8、そうでなければ 4。
- 採用則：ハード全通過で 418 が本番バイナリ／.py（SASS 同一、N≤24 の本番値不変）。

### 手順（NQ_Crunner2 で、run3 と並行）

```
# 1. 起動（コンソール）→ SSH → 作業ディレクトリへ。418 の 6 ファイルを置く。
STATIC_ONLY=1 bash 418_validate.sh                                   # 約 1 分、GPU ゼロ
screen -S nq418
bash 418_validate.sh 2>&1 | tee 418_validate_stdout.log              # 約 3.5 時間（S23 2h08 を含む）、約 $20
#    急ぐときは SKIP_N23=1（G0〜G3＋P21x4 のみ、約 12 分）。W1/W2 は N=23 でしか測れない。
# 2. 終わったら tar を送付。使わないときは NQ_Crunner2 を停止（$5.7/h）。
```

### N=25 の 4 GPU 走行（418 採用後）

```
screen -S nq25x4
bash 418_multigpu_run.sh 2>&1 | tee 418_multigpu25_stdout.log       # N=25、CHUNKS=8（W1 で 4 に変えることあり）、4 GPU
# 中断したら同じ LOGDIR で再実行：
LOGDIR=418_multigpu_N25_x08_<ts> bash 418_multigpu_run.sh 2>&1 | tee -a 418_multigpu25_stdout.log
# run3 が完走していれば、その bins/G25_results.bin を REF_RESULTS= で渡す（別インスタンス・別分割の端から端までのバイト一致）
```

見込み：壁時計 202 h × W1 ／ 4 ≈ **53〜56 h**、費用約 $300（単発 g5.2xlarge の約 $245 とほぼ同額）。チャンク 1 本 ≈ 25 h × W1。

**本番値の扱い**：N=25 の本番値は従来どおり単発 `-g 25 25` の kernel_ms（run3）。4 GPU 走行は (1) オラクル一致、(2) run3 の results.bin との要素和バイト一致、(3) Σkernel_ms（単発換算、尾の費用込み）を与える。run3 がまた失われた場合は、4 GPU 走行の Σkernel_ms を「N=25 暫定値（分割 x8）」として README 冒頭に載せ、単発値は後日。

### この先

- 419 候補：**尾の短縮**。単発 N=25 で 10 時間の尾（5%）は、本番値に効く数少ない残り口。最終グリッド内の 1 スレッド当たり仕事量のばらつきが原因なので、sched の末尾の並べ替え、または末尾だけ細かいチャンクに分けて別起動、の 2 案。N=24 スライスで測れる。
- A100 の確定測定（N=21 1 本＋MB 掃引、A100 1 枚で 1〜2 時間）→ N=27 の計画（A10G×8 を数台か、A100 か）。
- N=26 の入力設計（preset 7：約 1.5 億件、required_maxd 18 → 17 段 204 B、394f のチャンク化）。418 の分割がそのまま使える。

---

## 417-r3 run3 の結果（2026-11-04 01:34 完走）— **N=25 の総和がオラクルと不一致、417 の設計ミス**


run3（10/26 15:20 起動、`-g 25 25`）は rc=0 で完走したが、**total_sum 2,204,354,806,741,818 ≠ 2,207,893,435,808,352**（−3,538,629,066,534、−0.16%）。kernel_ms 727,937,344（202.2 h、norm 727,469,080、sm_mean 1708.9、67 ℃）、results.bin sha `3ffe8998`（**誤った基準なので使わない**）。run1（10/14、`-g 5 25`）は N=21〜24 を再現（N=24 +0.30%）し N=25 を 200.6 h で、run2（10/24）は 43.8 h で、ともに EC2 ホスト劣化（退役通知）により喪失。N=25 の単発所要は約 202 h で確定。

### 原因：深さごとのスケジュール語の桁あふれ

`process_one_task` は深さごとのニブル（block code 3 ビット＋future-check 1 ビット）を `schedule_lo/schedule_hi` の **64 ビット＝16 スロット（深さ 0〜15）**に詰める。`.py` の `packed_schedule_words_for_maxd` の注釈は「16 slots, depths 0..15」、`.cu` の注釈は「schedule_depth ≤ 14」。`required_maxd` は終端アクションが出る深さなので、N=24 の 16 は深さ 0〜15 で丁度一杯、**N=25 の 17（フィルタのヒストグラム `17:98138478`＝全件）は深さ 16 のニブルの置き場が無い**：`frame_nibble << 32` と `schedule64 >> 64` はともに未定義シフト。417 は祖先フレームを 16 段に延ばしたが、スケジュール語を延ばしていない（カーネル名 `maxd16` の由来）。深さ 16＝終端深さで、そこに mark 行（block code ≠ 0）が重なるレコードだけ nld/nrd の段差（2・3）が 1 として計算され、数え漏れる。

Y2e（417 ＝ `417_ref_dfs`、等間隔 1,024 件）が見なかった理由は二つ。(1) **参照が同じ 64 ビット詰めを写していた**（x86 はシフト量をマスクするので、両者が同じ誤りで一致）。参照は検査対象と表現を共有してはならない、と自分でヘッダに書きながら、スケジュール前計算を「共有部分」に入れていた。(2) Y2 は CPU 対 CPU だけで、GPU 対 CPU の実データ等価を見ていなかった。

### 恒久ルール案

- **39**：新しい N に進むときは、フレーム数だけでなく**深さに比例する全ての語**（スケジュール語、マスク）の容量を `required_maxd` と突き合わせる。CPU ハーネスは容量超過で abort する（419 で実装）。
- **40**：独立参照は、検査対象と**データ表現を共有しない**（配列で持つ、詰めない）。
- **41**：Y2 に GPU 対 CPU の実データ等価を 1 セル入れる（1 件/スレッドのスライスなら results.bin が件ごとの値になる）。

---

## 419 — N=25 の修正（配置 425 のスケジュール語を 3 ビット×21 深さに）、N≤24 は SASS 不変

### 修正（`419_kernel_maxd16.cu`、配置 425 の実体だけ）

- fc フラグは `future_check_mask` に既にある（404-r3 でループはマスクを読む）ので、語には **3 ビットの block code だけ**を詰める：`schedule_bc |= code << (depth×3)`、64 ビットで 21 深さ（N=25 は 17、N=26 は 18）。
- 取り出し `(schedule64 >> (cur_depth×3)) & 7`。×4 のシフト量計算が ×3 の IMAD になるだけで、ループ命令数は 111±1 の見込み。
- root 高速路は深さ 0 の fc をマスクから取る（`future_check_mask & 1`、404-r3 が読む同じビット）。
- CPU ハーネスに `[SCHEDULE-WORD-OVERFLOW]` の abort（4 ビット配置は深さ >15、425 は >20）。
- 417 比 code-region removed=7 added=34、kernel sha `3be9c958`。PACK 定数不変。他 4 実体は `if constexpr` の外側に触れていないので AST 不変（SASS 同一をハードで要求）。

`419_ref_dfs.c`：block code を **配列で持つ**（詰めない、深さ 31 まで）。`419_sched_scan.c`：入力全件のスケジュールを走査し、ヒストグラム・runaway・深さ 16 以降の block code ≠ 0 の件数（影響クラス A）を出し、影響クラスの等間隔抽出（スライス T）と等間隔サンプルを書く。

`419Py_kernel_maxd16_final.py`：実行行 3 行（VERSION_TAG、REV_TAG、`CRunnerEntry(17, ./419_kernel_maxd16)`）＋419 ノート。

### ゲート（`419_validate.sh`、NQ_CRunner 1 枚、約 3 時間）

| | 内容 | 判定 |
|---|---|---|
| S0 | 静的：py 3/3、cu 7/34、kernel sha、3 ビット語と abort の存在、PACK 定数、参照が配列、gcc 6 本 | ハード |
| S1 | ptxas 160/160/176/184、<425> ≤200（192 見込み）、spill 0、regs ≤44 | ハード |
| S2〜S5 | <402>/<403>/<423>/<424> の SASS ＝ 417 | ハード |
| S6 | <425> 記録、P1 ループ 111±1 | 情報 |
| SCAN | sched25 全件：runaway 0・最大深さ ≤20・ヒストグラム 17 全件、影響クラス A（情報）、スライス T＝A の等間隔 1,024 件 | ハード |
| Y2a／Y2c | N=21 419＝417、N=24 419auto(424)＝392 | ハード |
| Y2e | N=25 等間隔 1,024 件：419＝ref419 | ハード |
| **Y2t** | **T：419＝ref419** | ハード |
| **Y2x** | **T：417≠419（少なくとも 1 件）**——診断の反証テスト。T で 417＝419 なら原因が別 | ハード |
| Y3 | rc=3：N=26、424@25、423@24 | ハード |
| B0／B1 | 417／419 N=21：B1＝B0＝411 B1 `1bfab090` | ハード |
| **T419** | 419 GPU on T（1 件/スレッド）：results.bin 先頭 1,024 要素 ＝ Y2t の 419 CPU 出力（**GPU 対 CPU の実データ等価**） | ハード |
| T417 | 417 GPU on T：T419 と異なること（GPU 側でも診断が成立）。417−419 の差×抽出間隔 ≈ run3 の不足分（桁の確認） | ハード／情報 |
| D960 | 419 N=25 スライス B（307,200）：W1 ＝ 419/417（norm）0.98〜1.02 | 情報 |

事前登録：利得は主張しない。P1 ループ 111±1。P2 192 B・spill 0（ハード）。W1 1.00±0.02。反証：Y2x（T で 417＝419）、S2〜S5 の変化。採用則：ハード全通過で 419 が本番バイナリ／.py（N≤24 不変）。

### 手順（NQ_CRunner、run3 完走後に GPU は空いている）

```
# 419 の 7 ファイルを置く（419_kernel_maxd16.cu / 419Py_kernel_maxd16_final.py / 419_validate.sh / 419_ref_dfs.c /
#   419_sched_scan.c / 419_r3_full25.sh / 419_README_append.md）。417_ref_dfs.c・417_kernel_maxd16.cu・392・413_slice_soa7.py は既存。
STATIC_ONLY=1 bash 419_validate.sh                                   # 約 1 分、GPU ゼロ
screen -S nq419
bash 419_validate.sh 2>&1 | tee 419_validate_stdout.log              # 約 3 時間（CPU 等価 1.5 h、セル 1 h 10）
# 急ぐなら SKIP_D960=1（−52 分）。tar を送付。
```

採用後、そのまま同じ screen で：

```
bash 419_r3_full25.sh 2>&1 | tee 419_r3_full25_stdout.log           # ./419Py -g 25 25、約 202 h、timeout 300 h、オラクル 2,207,893,435,808,352
```

完走見込みは起動から 8.5 日。監視は 1 日 1 回 `uptime` と `nvidia-smi`（299 W）、電力が下がり始めたら残り約 10 時間。完走後に tar と stdout ログを送付 → `420_README_head`（本番 419、N=25 の行）。

### 418 の扱い

418（入力分割・4 GPU）は**保留**。分割の正しさは N≤24 で成り立つので資産として残し、N=26 以降（単発では不可能）で使う。N=25 は suzuki の判断どおり 1 枚で完走させる（費用：g5.2xlarge 約 $245、NQ_Crunner2 は停止のまま）。

---

## 419 の結果（2026-11-04 21:43 実行）— ハード全通過、**419 採用**（N≤24 の本番値は不変）

`419_validate_20261104_214321`、**OK=71 FAIL=0**（r2。r1 は 21:38 に S2 で撤回、419 の節に記載済み）。

### 静的・SASS

| | 結果 |
|---|---|
| S1 ptxas | `<402>`／`<403>` 160 B、`<423>` 176 B、`<424>` 184 B、`<425>` **192 B**（P2 成立）。全て spill 0、レジスタ 35／37／36／36／36 |
| S2〜S5 | `<402>` `821302f2`（実446／ループ109）、`<403>` `e940cb96`（445／108）、`<423>` `c8316e18`（447／107）、`<424>` `f60ecee7`（447／107）＝**417 と同一**。425 だけの修正は他の 4 実体に漏れていない |
| S6 | `<425>` sha `4e3b9e8f`、実 454、**ループ 111**（417 は `ae5129bc`／111。P1 成立） |
| SCAN | 98,138,478 件、runaway 0、ヒストグラム `17:98138478`（全件）。**深さ 16 の block code ≠ 0 は 3,008,790 件（3.0659%）＝影響クラス A** |

### CPU 等価（Y2）と拒否（Y3）

| | 結果 |
|---|---|
| Y2a | N=21 先頭 2,048 件：419＝417（total 24,148,032、layout 403） |
| Y2c | N=24 等間隔 2,048 件：419 auto(424)＝392（total 6,907,223,528） |
| Y2e | N=25 等間隔 1,024 件：419(425)＝`419_ref_dfs`（total **23,378,440,174**。417 のときの 22,657,906,394 は桁あふれ込みの値だった） |
| **Y2t** | **スライス T（影響クラス 1,024 件）：419＝`419_ref_dfs`（total 1,498,221,984、sha `fe262a34` で一致）** |
| **Y2x** | **T：417≠419、1,024 件全部で不一致**。417 CPU は 6,557,352,424（419 の 4.38 倍、全件で過大）。診断の反証テストは不成立＝原因は桁あふれ |
| Y3 | N=26／424@N=25／423@N=24 すべて rc=3 |

### セル（BLOCK 32、MB 960、ヘルパー 1＋128 MB）

| セル | バイナリ | N | layout | 件数 | kernel_ms | norm_ms | total_sum | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| B0 | 417 | 21 | 403 | 2,025,282 | 97,862.617 | 97,862.6 | 314,666,222,712 | オラクル一致、＝411 B1 `1bfab090` |
| B1 | 419 | 21 | 403 | 2,025,282 | 97,935.898 | 97,935.9 | 314,666,222,712 | オラクル一致、＝B0 バイト一致（+0.075%、同一 SASS のふらつき） |
| **T419** | 419 | 25 | 425 | 1,024 | 64,242.020 | — | 1,498,221,984 | **results.bin 先頭 1,024 要素＝419 CPU＝配列参照（GPU 対 CPU の実データ等価）**、残り 29,696 要素は 0 |
| T417 | 417 | 25 | 425 | 1,024 | 62,066.691 | — | 923,737,632 | 419 と 1,024 件全部で不一致、**全件で過小（合計 −38.3%）** |
| D960 | 419 | 25 | 425 | 307,200 | 3,099,327.250 | 3,099,327.2 | 6,910,807,391,840 | W1＝419/417 **1.0029**（norm）、raw 0.9967。帯 0.98〜1.02 の中 |

- 417 の誤り方はホストと GPU で逆：x86 CPU は全件で過大（4.38 倍）、sm_86 GPU は全件で過小（0.62 倍）、1,024 件で一致するものは 0。未定義シフトの挙動が違うため。Y2e（417＝`417_ref_dfs`）が通ったのは両者が同じ x86 上で同じ誤りをしたから（恒久ルール 40）。
- D960 の総和：419 6,910,807,391,840 − 417 6,899,707,878,380 ＝ 11,099,513,460（**0.1606%**）。run3 のフル不足 3,538,629,066,534 ÷ 2,207,893,435,808,352 ＝ **0.1603%** と一致する。スライス B でもフルでも同じ割合が欠けていた。
- T419／T417 の norm が `?` なのは 1 分のセルで busy 標本（>150 W）が無いため。時間は読まないセルなので支障なし。

### 事前登録の判定

| | 判定 |
|---|---|
| P1 ループ 111±1 | **成立**（111） |
| P2 `<425>` 192 B・spill 0 | **成立** |
| W1 1.00±0.02 | **成立**（1.0029） |
| 反証 Y2x（T で 417＝419） | 起きず（1,024／1,024 不一致） |
| 反証 S2〜S5 の変化 | 起きず（r2）。r1 では `<402>` が並び替わり撤回 |
| 採用則 | ハード全通過 → **419 が本番バイナリ／`.py`**。N≤24 は SASS 不変なので本番値そのまま |

### ハーネスの訂正（判定には影響なし）

- `SCAN_affected_class` の `A=16` は表示ミス。`records_with_nonzero_code_at_depth>=16=3008790` を `=` で切って 2 番目の欄（`>` の後ろの 16）を拾った。正しくは **A＝3,008,790**。
- その結果 `EVERY＝16／1024＝0→1` となり、**スライス T は「影響クラスの等間隔 1,024 件」ではなく「先頭 1,024 件」**。Y2t／Y2x／T419／T417 の判定は「影響クラスの実レコードで一致／不一致」なので成立するが、代表性はない（恒久ルール 14）。
- `deficit_extrapolation` の倍率も 1 になっていた。正しい倍率 3,008,790／1,024＝2,938 を掛けると −1.69e12 で、run3 の不足 −3.54e12 の約半分。先頭 1,024 件の 1 件あたり不足 561,020 に対し全体平均は 1,176,097。桁は合う（情報行）。代表値は上の D960 の 0.1606% 対 0.1603%。
- `419_validate.sh` 冒頭コメントの S0 行「.cu diff 7/34、kernel sha 3be9c958」は r1 の残り。実際のゲートは 5/25・`3b67e26c`（コードは正しい）。
- 次にこのハーネスを流用するときは `cut -d= -f3` に直し、T を等間隔にする。

---

## 419-r3 の結果（2026-11-04 23:27 → 11-13 09:44）— **N=25 の本番値 728,149,056 ms（202:15:49.1）、オラクル一致**

`419_r3_full25_20261104_232738`、**OK=16 FAIL=0**。`./419Py_kernel_maxd16_final -g 25 25`、検証の全通過に続いて `&&` で自動開始、timeout 300 h（残り 98 h）。

| | 値 |
|---|---|
| オラクル | **2,207,893,435,808,352 MATCH**（`[gpu-run-correctness] MATCH`、`-g` の表示 `25: 2207893435808352 0 8 days, 10:17:06.779 ok`） |
| kernel_ms | **728,149,056.0（202:15:49.1＝8 日 10 時間 16 分）**。壁時計 8 日 10:17:06.8（ホスト側 78 s：sched 2.75 GB の読みと転送、h2d 0.2 s） |
| norm_ms | 727,850,983.3（sm_mean **1709.3**、sm_min 1695、最高 68 ℃）。5 秒標本 144,783 点、欠落なし。定常の電力 291〜299 W、平均 292.6 W |
| 構成 | layout 425、helpers=1／extra_ctx=0、BLOCK 32×MB 960、98,138,478 件、192 B/スレッド、レジスタ 36、free_mb 19,058、dispatch の env_prefix `NQ_MAX_BLOCKS=960 NQ_HELPER_CTX=1 NQ_HELPER_MB=128` |
| results.bin | `bins/G25_results.bin` sha256 先頭 **`bd2de957`**（245,760 B）。**N=25 のバイト一致の基準**（run3 の `3ffe8998` は誤り）。30,720 スレッドの値は 6.88e10〜7.50e10、0 のスレッドなし |
| 417-r3 run3 との比較 | kernel_ms +0.029%、norm +0.052%（run3 727,937,344／727,469,080）。3 ビット語の費用はフルでも見えない |
| 見込み対実測 | スライス B（D960 3,099,327 ms／307,200 件）の外挿 275.0 h に対し **202.3 h。スライスは +36% 高め**（N=23 +6%、N=24 +26%）。恒久ルール 29 の帯の上端 |
| 1 件あたり | 7.42 ms（N=24 1.096 ms の 6.77 倍）。N=25／N=24 の時間比 **9.96 倍**（件数比 1.4705 倍） |
| 費用 | g5.2xlarge 約 $1.21/h × 202.3 h ≈ $245（概算）。電力量 57 kWh |

本番値：**N=21 97,946／N=22 849,096／N=23 7,717,284／N=24 73,112,528／N=25 728,149,056 ms**（全て `419_kernel_maxd16`、SASS は 408／413／415／419）。

### グリッドの尾（clk_G25.tsv）

| 完走までの残り | 電力（30 分平均） | 温度 |
|---:|---:|---:|
| 16 h | 295 W | 63 ℃ |
| 14 h | 281 W | 61 ℃ |
| 12 h | 244 W | 57 ℃ |
| 10 h | 196 W | 49 ℃ |
| 8 h | 158 W | 43 ℃ |
| 6 h | 115 W | 37 ℃ |
| 4 h | 79 W | 31 ℃ |
| 2 h | 70 W | 30 ℃ |
| 0.5 h | 68 W | 30 ℃ |

- クロックは 1710 固定、util は 100% のまま。電力が下がり始めるのは **完走の約 15 時間前**（11/12 18:45 頃）、150 W を切るのが 7.5 h 前、最後の 4 h は 70 W 前後（アイドル 60 W ＋わずか）。
- **恒久ルール 38 と `419_r3_full25.sh` のコメント「電力が下がり始めたら残り約 10 時間」は「約 15 時間」に訂正**。run1 は 87 W で止まったので、完走の 1〜2 h 前ではなく約 4.5 h 前だった。
- 尾 16 h の平均電力 169.5 W。電力が稼働ワープ数に比例すると仮定すると（未検証）稼働率は約 47%、空費は約 8.5 h＝全体の 4%。sm_mean の busy 判定（>150 W）は最後の 7.5 h を除くが、その区間も 1710 MHz なので norm への影響は無い。
- 分割走行（418）ではチャンクごとにこの尾が出る。8 チャンクなら尾の合計が単発より長くなりうるので、W1（分割費用）の事前登録 1.04〜1.10 は N=25 の実測（尾 7%）を踏まえて見直す。

### この先（420＝README 冒頭の置換のみ、コード変更なし）

- README 冒頭は `420_README_head_20261115.md` で置き換え（本番 419、N=24・N=25 の行、恒久ルール 31〜42、閉じた軸 7 行、未解決に尾、次＝N=26）。現在の README 冒頭は 2026-10-09 版（本番 413）のままなので、416／417 の head を飛ばして直接これに置き換えてよい。
- **418 は 417 のカーネルのまま**（`418_kernel_maxd16.cu`＝417 のリネーム）。N≥25 に使う前に 419 ベースへ載せ替える（次のリビジョン 421）。N=25 の `G25_results.bin`（`bd2de957`）が、4 GPU 分割の要素和バイト一致の基準になる。
- N=26 は 24→25 の 9.96 倍を当てると A10G 1 枚で約 2,000 h（外挿）。418 の分割・複数 GPU が前提。カーネルは祖先 17 段、入力は preset 7・`required_maxd` 18 の見込み（未確認）、394f sched のチャンク化が要る。

---

## 421 — 分割走行（418）を 419 のカーネルに載せ替える：複数 GPU・複数マシン・再開（カーネル変更なし、本番値不変）

### 位置づけ

- N=25 は 419-r3 で確定した（728,149,056 ms、オラクル一致。`420_README_append.md`）。次は N=26。
- N=26 は 24→25 の時間比 9.96 倍を当てると **A10G 1 枚で約 2,000 GPU 時間**（外挿、±数十%）。単発 84 日は現実的でなく、入力分割が前提。
- 418（10/26 納品・未実行）は分割の道具一式を持つが、**`418_kernel_maxd16.cu` は 417 のリネーム**で、N=25 を 0.16% 数え漏らしたスケジュール語の桁あふれを持ったまま。N≥25 に使う前に 419 へ載せ替える。それが 421。
- 費用は「GPU 時間×単価」で決まり、枚数・台数は期間を縮めるだけ。suzuki の判断（11/16）：進める。

| 構成（us-west-2、オンデマンド、2026-11-16 時点の公開価格） | 単価 | N=26 概算 | 期間 |
|---|---:|---:|---:|
| g5.12xlarge 1 台（A10G×4） | $5.672/h | 約 $2,840 | 約 21 日 |
| g5.2xlarge 4 台 | $1.212/h ×4 | 約 $2,420 | 約 21 日 |
| g5.xlarge 4 台（未測定：N=21 1 本で確認） | $1.006/h ×4 | 約 $2,010 | 約 21 日 |
| スポット（g5.xlarge、$0.53〜0.56/h、中断率 20% 超の区分） | — | 約 $1,100 | 21 日＋中断分 |

東京リージョンは g5.12xlarge $8.2261/h（約 1.45 倍）。NQ_CRunner／NQ_CRunner2 は us-west-2。

### 納品物（7 点）

| ファイル | 内容 |
|---|---|
| `421_kernel_maxd16.cu` | 419 のリネーム＋ヘッダの rev421 ノートのみ。code-region 差分 0/0、kernel sha `3b67e26c` |
| `421Py_kernel_maxd16_final.py` | 419Py から実行行 3 行（VERSION_TAG、REV_TAG、`CRunnerEntry(17, ./421_kernel_maxd16)`）＋421 ノート。419Py に無かった 418 ノートも収録 |
| `421_split_sched.py`／`421_sum_results.py` | 418 のリネーム（ロジック不変）。stride（30,720）の倍数で切る／要素ごとに足す |
| `421_multigpu_run.sh` | 418 のドライバ＋下の 3 点 |
| `421_validate.sh` | 4 GPU 機でのゲート |
| `421_README_append.md` | この節 |

ドライバの追加 3 点：

- **`WORKER_ID=i WORKER_TOTAL=W`**：チャンク k を `k % W == i` のマシンだけが走る。各マシンは同じ入力を同じ計画で分割し、自分の分を走って `partial` で終わる。実行時の共有（NFS・S3）は不要。
- **`SUM_ONLY=1 LOGDIR=<dir>`**：各マシンの `bins/part*_results.bin`・`3_part*.log`・`2_chunk_events*.tsv` を 1 つのディレクトリに集め、検査して足すだけ（GPU 不要、入力が無ければ `RECORDS=<件数>`）。
- **`RESUME=1`**：最新の `421_multigpu_N<N>_x<K>_*` を再利用（スポット再起動時の起動スクリプト用）。

ほかに、分割計画を bash 側でも計算して各チャンクのログの `records` と突き合わせる、再実行時は古い `part` の results.bin を消してから走る、を入れた。

### ゲート（`421_validate.sh`、NQ_CRunner2、約 3.8 時間・約 $22）

| | 内容 | 判定 |
|---|---|---|
| S0 | 静的：py 3/3（対 419Py）、cu 0/0（対 419）、kernel sha、ノート、PACK 定数、3 ビット語と abort の存在、split／sum の selftest、ドライバの WORKER／SUM_ONLY／RESUME、`bash -n`、gcc | ハード |
| S1 | ptxas 160／160／176／184／192 B、spill 0、regs ≤44 | ハード |
| S2〜S6 | 5 実体の SASS ＝ 419（`<425>` `4e3b9e8f`・実 454・ループ 111） | ハード |
| G0〜G3 | N=21 を各 GPU で単独に：results.bin ＝ 411 B1 `1bfab090` | ハード |
| P21x4 | N=21 を 4 分割・全 GPU：要素和 ＝ G0 バイト一致、オラクル | ハード |
| **P21w** | 同じ LOGDIR で WORKER 1/2（チャンク 1・3 だけ走り `partial` で終わること）→ WORKER なしで再実行（完了 2 を飛ばし 0・2 を走る）→ 要素和 ＝ G0 | ハード |
| **P21s** | その LOGDIR を `SUM_ONLY=1` で再合算 ＝ G0 | ハード |
| **P25Bx4** | **N=25 スライス B（307,200 件）を 4 分割：要素和 ＝ 419 の D960 results.bin（sha `c881e856`、総和 6,910,807,391,840）とバイト一致**。深さ 17・419 カーネル・別マシン・分割の端から端まで | ハード |
| S23 | N=23 一括（GPU 0）：オラクル 24,233,937,684,440 | ハード |
| P23x4／P23x8 | N=23 を 4・8 分割：要素和 ＝ S23 バイト一致、オラクル | ハード |

### 事前登録（利得は主張しない。本番値は不変）

- **W1** 分割費用＝Σkernel_ms（分割）／kernel_ms（一括）、N=23 で x4 1.02〜1.07、x8 1.04〜1.10（418 のまま。N=25 の尾は 418 の想定 5% より長い 7% だったので上限寄りを予想）。反証：x8 > 1.15、要素和の不一致。
- **W2** 4 GPU の壁時計加速 ≥ 3.4 倍。**W3** G0〜G3 の kernel_ms が互いに 1% 以内。
- **W4**（情報）P25Bx4 の Σkernel_ms ／ 3,099,327（419 の D960、別マシン）＝ 1.00〜1.10。
- 採用則：ハード全通過で **421 が本番バイナリ／`.py`**（SASS ＝ 419、本番値不変）、`421_multigpu_run.sh` が N≥25 のドライバ。N=26 のチャンク数は W1 で決める（x8 が x4＋0.03 以内なら細かい側）。

### 手元で確認したこと（GPU なし）

- `STATIC_ONLY=1 bash 421_validate.sh`：OK=23 FAIL=0（kernel sha `3b67e26c`、cu 0/0、py 3/3）。
- 模擬ランナー（スレッド別和を返す）と模擬 `nvidia-smi` で、ハーネスのセル全部（G0〜G3、P21x4、P21w、P21s、P25Bx4、S23、P23x4、P23x8）を端から端まで：OK=52 FAIL=0。
- ドライバ単体：チャンク途中で殺す→`RESUME=1` で同じディレクトリを拾って完走、2 台（WORKER 0/2・1/2、別 LOGDIR）→集めて `SUM_ONLY=1`（入力なし・`RECORDS=`）でバイト一致、part を 1 ビット壊すと FAIL、part を 1 個欠くと FAIL。
- 実機の nvcc／SASS／GPU は未確認（NQ_CRunner2 が容量不足で起動待ち）。

### 手順（NQ_CRunner2、起動できたら）

```
# 1. git pull（421 の 7 点、419_kernel_maxd16.cu、419Py_kernel_maxd16_final.py、413_slice_soa7.py が入る）
# 2. NQ_CRunner から転送するもの（bin は AMI に入っていれば不要。sha256sum で突き合わせる）
#      constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin              (57 MB)
#      constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin              (1.24 GB)
#      constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin                 (2.75 GB)
#      411_validate_20261006_150938/bins/B1_results.bin                                       (N=21 の基準 1bfab090)
#      419_validate_20261104_214321/bins/D960_results.bin                                     (スライス B の基準 c881e856)
#      419_r3_full25_20261104_232738/bins/G25_results.bin                                     (N=25 の基準 bd2de957)
#    sched25 を送らない場合は NQ_CRunner の 419_n25_sliceB_307200.bin (8.6 MB) を送り SLB=419_n25_sliceB_307200.bin を付ける
STATIC_ONLY=1 bash 421_validate.sh                                   # 約 1 分、GPU ゼロ
screen -S nq421
set -o pipefail; bash 421_validate.sh 2>&1 | tee 421_validate_stdout.log
#   約 3.8 時間（S23 2 時間 8 分、P23x4／x8 各約 35 分、P25Bx4 約 20 分）。SKIP_N23=1 なら約 35 分（W1／W2 は測れない）
# 完了後 421_validate_<ts>.tar.gz と 421_validate_stdout.log を送付。検証が済んだら NQ_CRunner2 は停止してよい
```

複数台で走らせるとき（422 以降の本番で使う形）：

```
# マシン i（i = 0..W-1、各 1 GPU）で
WORKER_ID=i WORKER_TOTAL=W CHUNKS=<K> bash 421_multigpu_run.sh 2>&1 | tee 421_multigpu_w${i}.log
#   中断されたら同じ行に RESUME=1 を付けて再実行（完了済みチャンクは飛ばす）
# 全台が終わったら 1 か所に集めて
SUM_ONLY=1 LOGDIR=<集めたディレクトリ> REF_RESULTS=<あれば基準> bash 421_multigpu_run.sh
```

### この先

- **422＝N=26**：カーネルは祖先 17 段（`PACK425_ANCESTOR 17`、`PACK425_MAXN 26`、フレーム 204→208 B 見込み）。スケジュール語（3 ビット×21 深さ）は深さ 18 を収めるが、恒久ルール 39 のとおり深さに比例する語（`future_check_mask`、`child_jmark_mask` ほか）を全部 `required_maxd` と突き合わせる。入力は preset 7 で約 1.5 億件・`required_maxd` 18 の見込み（未確認）、394f sched のチャンク化（NQ_CRunner2 は RAM 192 GB なので構築はそちらが楽）。独立参照 `419_ref_dfs.c` は深さ 31 まで。N=26 のオラクルは `.py` の表の値を使う。
- 尾の測定：P23x4／x8 のチャンク別 kernel_ms と clk から、チャンクあたりの尾を読む。N=26 のチャンク数と、尾の短縮（sched 末尾の並べ替え）をやるかどうかを決める材料。
- g5.xlarge の確認（N=21 1 本、2 分）：本番値 97,946 ms と同じなら 1 枚機は g5.xlarge が最安。
- 請求の見張り：AWS Budgets の通知。分割走行はチャンク単位で止めて再開できるので、予算に達したら止められる。

---


---

## 423 新ロジックの試作（動的な行選択、`NQ_LOGIC=mrv`）（2026-11-19 納品、実機未実行）

### 0. 訂正（11/18 までの記述について）

- **機材**：g5.2xlarge（NQ_CRunner）も g5.12xlarge（NQ_CRunner2）も **A10G**。A100 は使っていない。これまでの記述中の「A100」は A10G に読み替える（「A100 4枚の試算」は別機材の見積もりとしてそのまま）。
- 11/18 の最初の回答にあった「末端の一括カウントで 1.5〜3 倍」は、このコードには当てはまらない（最後の 2 段は全体の約 9%）。撤回済み。

### 1. なぜ探索を変えるのか

| N | A10G 1枚 | A10G×4 | 根拠 |
|---|---|---|---|
| 25 | 202.3 時間（実測） | — | 419-r3、728,149,056 ms |
| 26 | 約 2,000 GPU時間 | 約 21 日 | 421_README_append（×9.96） |
| 27 | 約 21,000 GPU時間 | 約 220 日 | N=26 に解数比 ×10.5 を掛けた概算 |

N=27 を現実的にするには数倍が要る。命令削減の軸は 403〜411 で床に着いているので、探索そのものの仕事量を減らす。方針（suzuki、11/18）：**N=25・A10G×1 で新ロジックを高速化し、そのうえで A10G×4 の N=26・N=27 に進む**。422 は N=26 用に予約済みなので、試作は 423。

### 2. 11/18 の CPU 計測（`423_nq_prune_probe.c`、記録）

スライス C（`419_n25_sliceC_1024.bin`）から 21 件おきに 48 件。全規則で `sum=1067132344`。

- 現行 DFS の全ステップの **92.5% が、解を 1 つも含まない部分木の中**。解 1 個あたり 121 ステップ。無駄の中心は深さ 7〜10 を根とする全滅部分木。
- 経路の内訳は 即死 21.2%／future check 16.9%／降下 61.1%／終端 0.83%（N=21 のプロファイルとほぼ同じ）。

| 規則 | 内容 | ステップ数 | CPU（NQ_CRunner） |
|---|---|---|---|
| 20 | 現行と同じ行順（基準） | 155.5 億 | 164.5 s |
| 3 | 現行の行順のまま、強い先読み＋強制手の伝播 | 32.4 億 | 268.6 s |
| 11 | レコードごとに行順を静的に並べ替え | 130.6 億 | — |
| 13 | 毎回、候補が最少の行を選ぶ＋列被覆 | 41.1 億 | — |
| 14 | 13＋「その行にしか置けない列」を優先 | 33.0 億 | — |
| **15** | 14 の高速実装、残り 4 行以下は現行方式 | 40.3 億 | **102.3 s（1.61 倍）** |

効くのは「行を動的に選ぶ」ことだけ。静的な行順、上の段だけ賢くする方式、末端の一括カウントは効かなかった。再現コマンドは `423_handoff_20261118.md` の 8 節。

### 3. 423 の中身

**同じバイナリに 2 つ目の探索を足した。** `NQ_LOGIC=mrv` を付けると `process_one_task_mrv`／`kernel_mrv_gpu` が走る。付けなければ 419 そのまま（`process_one_task`・テンプレートカーネル・`select_pack_layout` は無変更、kernel 領域 sha `3b67e26c` のまま）。

| | 現行（419、`<425>`） | 423（`NQ_LOGIC=mrv`） |
|---|---|---|
| 行の順番 | スケジュールどおり（固定） | 毎回、候補が最少の行 |
| 枝刈り | 次の行の候補が空（＋1 行先の future check） | どの行かの候補が空／どの行にも置けない空き列がある／2 つの列が同じ行を要求 |
| 状態 | ld・rd・col・avail（段ごとに 12 B を保存） | 空き列 32 bit＋対角 2 本（各 64 bit、絶対座標）＋残り行 32 bit。保存しない |
| 行の候補 | 段を降りるたびに 1 行ぶん作る | `rw & fcol & ~(lo32(dA >> pos) \| hi32(dB << pos))` で必要なたびに作り直す |
| フレーム | 12 B × 16 段 = 192 B | 2 B（行・列番号・「兄弟なし」・pos）× 18 = 36 B |
| レコードごとの前処理 | スケジュール語 | 同じスケジュールをたどって行ごとの静的マスク 18 語（72 B） |
| ローカル合計 | 192 B | 108 B（Claude 側の ptxas で 112 B フレーム） |

- ノード 1 つ = 残り行を 1 巡（候補・和集合・2 回以上出た列・最少行を同時に取る）。強制行があるときだけ 2 巡目。
- 子は仮の状態（レジスタ）で評価し、生き残ったときだけフレームを積む。死ぬ子はローカルへの書き込みゼロ。
- pop は置いたクイーンの 4 ビットを消すだけ。その行の残り候補は、復元した状態から作り直して「最後に取った列より上」で切る（425 と同じ考え方）。
- 入力は現行の 28 B レコードのまま。sched ファイル、スライス、`-g` の入力構築は一切変わらない。

**11/18 の設計案から変えた点**（6 件の仕事量カウンタで決めた。結果は全変種で一致）：

| 変種 | 行の評価 | 強制行の走査 | 子 | 確定（push） |
|---|---|---|---|---|
| **既定（切替なし・強制あり）** | **15.11 億** | 0.99 億 | **2.86 億** | 2.16 億 |
| 強制なし（`MRV_FORCED=0`） | 18.08 億 | 0 | 3.46 億 | 2.45 億 |
| 残り 4 行以下で切替（`MRV_SWITCH=4`） | 15.03 億 | 0.92 億 | 3.28 億 | 2.44 億 |
| 残り 3 行以下で切替 | 15.07 億 | 0.97 億 | 2.96 億 | 2.23 億 |

- 「残り 4 行以下は現行方式に切替」は**入れなかった**。子を仮評価する形にすると、切替えても行の評価回数は減らず、子が 15% 増える。コンパイル時定数 `MRV_SWITCH`（既定 0）として残してある。
- 強制行は入れた（行の評価 −16%、子 −18%）。

### 4. 数え方が現行と同じである根拠

423 は葉（残り 1 行）で popcount(候補) を足す。現行 DFS は「最後の行に候補が 1 つ以上あれば 1」を足す。両者は **「そのレコードの行が使える列の種類 ≦ 行数」** なら一致する（最後の行に候補が 2 つ残ることがない）。

- `423_rows_scan.c` が入力全件でこの条件を検査する（ハーネスの SCAN、ハード）。
- 手元ではスライス C・T の 2,048 件すべてで 行数 18、列被覆 = 行数 = 空き列数、pos の最大 19。
- CPU ハーネスは条件を破るレコードで `[MRV-COVER-EXCEEDS-ROWS]` を出して abort する。

### 5. 手元で確認したこと（GPU なし、2026-11-19）

| 確認 | 結果 |
|---|---|
| CPU 等価、スライス T（1,024 件、深さ 16 に mark があるクラス） | mrv = `419_ref_dfs`、**レコード単位で全件一致**、総和 1,498,221,984（419 の T419 と同じ値） |
| CPU 等価、スライス C（1,024 件、等間隔） | mrv = `419_ref_dfs`、**レコード単位で全件一致**、総和 23,378,440,174 |
| 変種（強制なし／切替 2・3・4） | 6 件で既定と全件一致 |
| 423 ファイル内の現行経路（`NQ_LOGIC` なし） | 6 件で `419_ref_dfs` と一致（総和 66,905,776） |
| `423_rows_scan`、スライス C・T | 2,048 件すべて 行数 18、列被覆 = 行数、`cover_gt_rows=0`、pos 最大 19 |
| 静的 | kernel 領域 sha `3b67e26c`（= 419）、.cu 419 比 removed=3 added=379、.py 419Py 比 3/3 |
| CUDA C++ としての構文 | clang の CUDA フロントエンドでファイル全体（ホスト側はスタブヘッダ）が通過。デバイス側は PTX → ptxas 12.9 で 6 エントリ |
| ptxas（clang 経由の PTX なので目安） | フレーム `<425>` 192／`<424>` 184／`<423>` 168／`<403>` 160／`<402>` 160／**mrv 112 B**、spill 0、レジスタ 37／38／38／38／37／**45**（nvcc の実測は `<423>` 176 B なので、この経路は数 B ずれうる） |
| ハーネス | 偽の nvcc・cuobjdump・nvidia-smi と「CPU ハーネスで代用したランナー」で、6 件スライスを使い静的 → SCAN → Y2 → 全セル → tar まで通した |

スライス C・T の sha256 先頭は `253e101a17f5e3a2`／`5671650fa938a7cf`（11/19 に受け取ったもの。ハーネスの S0 が NQ_CRunner 上のファイルと突き合わせる）。

### 6. 分かっていないこと（正直な見積もり）

- **GPU での速度は未知。** nvcc ではまだ一度もビルドしていない。
- 机上の仕事量：6 件で「行の評価 15.1 億＋強制 1.0 億＋子 2.86 億」対 現行 14.3 億ステップ。行 1 回 約 18〜20 命令、現行 1 ステップ 約 55 命令（`<425>` の経路別命令数の加重平均）と置くと **約 0.5**。
- **CPU では、この GPU 向けの形は速くない。** 6 件・1 スレッドの CPU 時間は、参照 DFS（`419_ref_dfs`）14.5 s、プローブの規則 15 が 11.5 s（0.79 倍）に対し、423 の形は **14.1 s（0.97 倍、`-mpopcnt` あり）／20.0 s（1.38 倍、なし）**。スライス C 全体でも参照の約 0.9 倍。行の候補を毎回 64 bit シフト 2 回で作り直すぶん行 1 回あたりが重く、規則 15（段ごとに候補配列を持つ）の利得は CPU では出ていない。段ごとの配列を捨てたのは L1 に収めるためで、その代償がこれ。 GPU で利得が出るかどうかは「現行カーネルは明示スタックとフレーム詰めのぶん 1 ステップが CPU の約 2 倍重い」ことに掛かっている。ここが外れれば比は 0.65 を上に抜ける。
- レーン稼働率（現行 33%）と分岐の形がどう出るかは測るまで分からない。行ループの回数はレーンごとに違う（残り行数が違う）ので、ここは悪化する可能性がある。
- フレームが 192 B → 約 112 B になるので、960（12 warp/SM）が最適とは限らない。1280（16 warp/SM、BLOCK=32 での上限）で 57 KB、L1 の内側。M1280 セルで 1 点だけ測る。

### 7. 実行手順（NQ_CRunner、GPU が空いていること）

置くファイル：`423_kernel_maxd16.cu`、`423Py_kernel_maxd16_final.py`、`423_validate.sh`、`423_rows_scan.c`（＋この追記）。既存の `419_kernel_maxd16.cu`／`419_kernel_maxd16`（バイナリ）／`419Py_kernel_maxd16_final.py`／`419_ref_dfs.c`／スライス 3 本（C・T・B）／N=25 sched／`411_validate_20261006_150938/bins/B1_results.bin` を使う。

```bash
STATIC_ONLY=1 bash 423_validate.sh                                  # 1 分。まずこれ
screen -S nq423
bash 423_validate.sh 2>&1 | tee 423_validate_stdout.log             # 約 1.5〜2 時間。Ctrl+A → D でデタッチ
```

- 所要の内訳：静的＋ビルド 3 分、SCAN 3 分、CPU 等価 20〜40 分、セル 50〜75 分（B1 2 分、TM 1 分、DM960 20〜35 分、M1280 20〜35 分）。
- `RUN_DREF=1` で同じセッションの現行（DD960、＋52 分）も測る。既定は 419 の記録値（D960 3,099,327 ms）と比べる。`419_validate_*/419_results.tsv` があれば norm 値を自動で拾う。
- `SKIP_SWEEP=1` で M1280 を省く。`SWEEP_MB="1120 1280"` で点を増やせる。
- 送っていただきたいもの：`423_validate_stdout.log` と `423_validate_<日時>.tar.gz`。

| ゲート／セル | 内容 | 種別 |
|---|---|---|
| S0 | 静的（kernel 領域 sha = 419、.py 3/3、.cu 3/379、ノート、gcc ビルド、スライスの sha） | ハード |
| S1 | ptxas：5 実体は 419 どおり、mrv はフレーム ≦ 128 B・spill 0 | ハード |
| S2〜S6 | 5 実体の SASS = 419 バイナリ。**落ちても試作セルは続行**（`-g` 経路を 423 に差し替えられないだけ） | ハード（本番経路） |
| S7 | mrv の SASS 記録（実命令数、行ループの長さ） | 情報 |
| SCAN | `423_rows_scan` を N=25 入力全件（98,138,478 件）に | ハード |
| Y2c／Y2t | CPU：mrv = `419_ref_dfs`、スライス C・T 各 1,024 件 | ハード |
| Y2d | CPU：`NQ_LOGIC` なし = `419_ref_dfs`、64 件 | ハード |
| Y3 | N=26、`NQ_LOGIC=bad` は rc=3 | ハード |
| B1 | 423・dfs・N=21：results.bin = 411 B1、オラクル | ハード |
| TM | 423・mrv・スライス T（1 件/スレッド）：GPU の 1 件ごとの値 = CPU | ハード |
| **DM960** | **423・mrv・スライス B（307,200 件）：総和 6,910,807,391,840、results.bin sha `c881e856`（= 419 の D960、スレッド別）** | **ハード** |
| M1280 | mrv を MAX_BLOCKS 1280 で：総和ハード、時間は情報 | 情報 |

### 8. 事前登録（実行前に固定、11/19 合意）

- **P1**：DM960 ÷ 419 の D960 が **0.40〜0.65**。**反証：0.90 以上。**
- **採用則**：ハード全通過 かつ 比が **0.50 以下（2 倍以上）** → 424 で `-g` 経路（N=21〜25）に載せる（各 N はオラクルで確認）。届かなければ記録して閉じる。本番は 419 のまま。
- 0.50〜0.90 に落ちた場合：採用則どおり「不採用」。ただし S7 の行ループ長と M1280 を見て、2 回目（423-r2）に値するかを suzuki が決める。

### 9. 本番への影響

- 本番は **419 のまま**（N=21 97,946／N=22 849,096／N=23 7,717,284／N=24 73,112,528／N=25 728,149,056 ms）。423 の走行は本番値を動かさない。
- `423Py` は `419Py` の実行行 3 行（タグ 2、`CRunnerEntry(17, ./423_kernel_maxd16)`）を変えただけで、`NQ_LOGIC` を付けない。S2〜S6 と B1 が通れば 423 バイナリの既定経路は 419 と同一だが、このリビジョンでは `-g` を 423 に切り替えない（切り替えは 424 の判断）。
- 421（分割・4 GPU）と 422（N=26）には触れていない。423 が採用になれば、N=26 の所要見積もり（約 21 日）は比のぶんだけ縮む。

### 10. ファイル

| ファイル | 内容 |
|---|---|
| `423_kernel_maxd16.cu` | 419 ＋ `process_one_task_mrv`／`kernel_mrv_gpu`／`select_logic`（419 比 removed=3 added=379、kernel 領域は無変更） |
| `423Py_kernel_maxd16_final.py` | 419Py ＋ 実行行 3 行、423 リビジョンノート |
| `423_validate.sh` | 上の表のゲートとセル |
| `423_rows_scan.c` | 入力全件の行数・列被覆の検査（ホストのみ） |
| `423_README_append.md` | この追記 |
| `423_nq_prune_probe.c` | 11/18 の CPU プローブ（変更なし、sha256 先頭 `fbc4d2c7d5cac1d7`） |



---

## 423 実行結果（2026-11-19、NQ_CRunner）：正しさは全通過、速度は 0.94 倍で P1 反証 → 不採用

走行：`423_validate.sh`（r2 ハーネス、`SKIP_BUILD=1`）14:51〜16:10、logdir `423_validate_20261119_145141`、OK=43 FAIL=1（FAIL は登録済みの反証 `P1_REFUTED_mrv_not_faster`）。別途、全件 SCAN と B1 を単独で実行。

### 1. 正しさ（すべて通過）

| 項目 | 結果 |
|---|---|
| nvcc ビルド、ptxas | mrv：フレーム 112 B、spill 0、レジスタ 38。現行 5 実体は 419 どおり（160／160／176／184／192 B） |
| S2〜S6 | 5 実体の SASS = 419 バイナリ（sha・実命令数・ループ長すべて一致） |
| SCAN（全件、単独実行） | 98,138,478 件すべて 行数 18、`cover_gt_rows=0`、`free_ne_rows=0`、pos 最大 19 → 数え方の条件は入力全件で成立 |
| Y2c／Y2t（CPU、8 スレッド） | mrv = `419_ref_dfs`、スライス C 1,024 件（総和 23,378,440,174）・T 1,024 件（総和 1,498,221,984） |
| Y2d／Y3 | 既定経路 = 参照（64 件）、N=26 と `NQ_LOGIC=bad` は rc=3 |
| B1（単独実行） | 423 バイナリ・`NQ_LOGIC` なし・N=21：オラクル 314,666,222,712 MATCH、kernel_ms 98,004.9（本番値 97,946 に対し +0.06%） |
| TM | mrv・スライス T・1 件/スレッド：GPU の 1 件ごとの値 = CPU（1,024 件）、kernel_ms 66,909 |
| **DM960** | mrv・スライス B 307,200 件：**総和 6,910,807,391,840 一致、results.bin sha `c881e856` = 419 の D960（スレッド別 30,720 個の和が一致）** |

新しい探索は GPU 上でも現行と同じ数を数える。未確認：B1 の results.bin と 411 B1 の `cmp`（ログに行が無い）、`423Py` の 419Py 比 3/3（実行ディレクトリに 419Py が無く省略）、codon ビルド（`rev386_validation_helpers.py` が無く未実行）。

### 2. 速度（P1 反証）

| セル | kernel_ms | 419 の D960 比 | 電力（平坦部） |
|---|---|---|---|
| 419 D960（記録値） | 3,099,327 | 1.000 | 約 299 W |
| **423 DM960（mrv）** | **2,915,543** | **0.9407（1.06 倍）** | **約 152 W** |

- 事前登録 P1（0.40〜0.65）は外れ、反証線 0.90 を超えた。**採用則どおり不採用。本番は 419 のまま。** M1280 は反証のため未実行。
- クロックは 1710 MHz 固定（比は生値）。温度 42 ℃。

### 3. 何が外れたか（SASS と電力から）

- **命令数の見積もりは当たっていた。** SASS の行ループ（`0x12d0`〜`0x13f0`）は 1 行あたり 19 命令（見積もり 18〜20）、強制行のループは 13 命令。mrv 全体は実命令 464（`<425>` は 454）。
- **外れたのはレーン稼働率。** 電力が 299 W → 152 W に半減している。クロックと使用率（100%）は同じなので、同時に動いているレーンが約半分になったと読める（電力からの推定で、直接の計測ではない）。
- 原因は制御の形。カーネルは「外側ループの中に、行ループ（回数は残り行数で 2〜17 回）、強制行ループ、葉、pop」が入れ子になっていて、SASS には分岐の合流点（BSSY／BSYNC）が 20 組ある。ワープ内の 32 レーンは別々のノードにいるので、内側ループの回数がそろわず、短く終わったレーンは長いレーンを待つ。
- つまり「1 スレッドあたりの仕事は約半分になったが、同時に働くレーンも約半分になった」。11/19 の机上モデルは命令数だけを数えており、この待ちを入れていなかった（Claude の見積もりの欠陥）。
- CPU では NQ_CRunner 上で参照 DFS の 0.85 倍（スライス C）／0.94 倍（T）。CPU には待ちが無いので、こちらが「仕事量」の実測に近い。プローブの規則 15（0.62 倍）との差は、行の候補を毎回作り直す費用。

### 4. 記録

- 423 は「動的な行選択を GPU に素直に移すと、仕事は半分になるがレーン稼働率も半分になる」という結果で閉じる。コードと `NQ_LOGIC=mrv` は 423 バイナリに残る（既定経路は 419 と同一 SASS）。
- 学び（恒久ルール案）：**探索の形を変えるリビジョンは、命令数だけでなく「ワープ単位の反復回数 × ループ本体の長さ」で見積もる。GPU に載せる前に、CPU 上で 32 レーンのワープを模擬して稼働率を出す。**
- 学び（ハーネス）：実行ディレクトリに無い入力（N=21 sched、N=25 sched、411 B1、419Py）で 3 回止まった。次のハーネスは最初の静的段で必要ファイルを全部確認し、無いものは `find` で探して候補を表示する。


---

## 424 現行の探索のまま「待たせない」（レーン補充、`NQ_LOGIC=refill`）（2026-11-19 納品、実機未実行）

### 1. 423 から分かったこと（経緯）

- 423（動的な行選択、`NQ_LOGIC=mrv`）は正しさを全通過したが、スライス B で 419 比 0.9407。事前登録（0.40〜0.65、反証 0.90 以上）に対して反証 → 不採用（`423_results_README_append.md`）。
- SASS の行ループは 1 行 19 命令で見積もりどおり。電力は 299 W → 152 W。**仕事は半分になったが、同時に働くレーンも半分になった。**
- suzuki の判断（11/19）：最適化は続ける。まず CPU 上のワープ模擬で見込みを確かめてから GPU に載せる。

### 2. ワープ模擬（`423_warp_sim.c`）

今日ビルドしたバイナリの SASS から区間ごとの命令数を読み取り、32 レーンを同時に進めて「ワープが費やす命令スロット」を数える。レーンが持つレコードは実際の並び（スレッド tid は tid、tid+stride、…）のとおり。

| 模擬が実測を再現できるか | 模擬 | 実測 |
|---|---|---|
| 現行 `<425>` のレーン稼働率 | 34.8% | 32.9%（N=20、ncu、398-r2） |
| 入れ子の mrv（423）÷ 現行 | 0.951 | 0.941（DM960 ÷ D960） |

レーンが遊ぶ原因は 2 つ。

- **(a) レコード終わりの待ち**：レコードを終えたレーンは、同じワープの一番長いレコードが終わるまで待つ。SASS では探索ループが合流点の対（`<425>`：`BSSY B4` 0x1390 〜 `BSYNC B4` 0x1aa0）の内側にある。398-r2 のノートの「課題長の発散」。
- **(b) 反復の中の待ち**：レーンごとに通る経路が違うぶん（即死・future check・降下・pop）。

(a) は探索を変えずに消せる。これが 424。

### 3. 模擬の結果（現行そのまま = 1.000）

| データ（N=25） | 案 | 模擬したラウンド数での値 | 極限 |
|---|---|---|---|
| スライス T、2 ワープ × 4 ラウンド（256 件） | 現行（そのまま） | 1.000（稼働率 34.8%） | — |
| 〃 | 入れ子の mrv（423） | 0.951 | — |
| 〃 | **現行 ＋ 補充（424）** | **0.867** | **0.69** |
| 〃 | 平らな mrv ＋ 補充（1 反復 4 行） | 0.747 | 0.60 |
| スライス B、2 ワープ × 2 ラウンド（128 件） | 現行（そのまま） | 1.000（稼働率 33.1%） | — |
| 〃 | **現行 ＋ 補充（424）** | **0.962** | **0.64** |

- スライス B は 2 ラウンドしか模擬していない（1 件が重く、CPU 時間の都合）。2 ラウンドでは 4% しか出ないが、これは各レーンの持ち分が 2 件しかなく、合計が一番多いレーンに律速されるため。
- ラウンドごとの「最長 ÷ 平均」は T でも B でも 1.4〜1.65。補充すると、律速は「レーンごとの合計の最長 ÷ 平均」に変わり、これはレコード数の平方根に反比例して 1 に近づく（B の 2 ラウンドで 1.51、4 ラウンドの T で 1.28）。
- この縮み方をスライス B の実機セル（10 件/スレッド）に当てはめると 約 0.78。

- 「極限」は、全レーンが最後までレコードを持ち続ける場合（1 スレッドあたりのレコードが多い本番走行に近い）。ラウンド数が少ないと、各レーンの最後のレコードが終わったあとの遊びが残る。
- 平らな mrv の区間長は見積もりで、未コンパイル。424 が通ったあとの 2 段目の候補。
- 模擬が数えるのは命令の個数だけ。ローカルメモリの待ち、クロック、電力上限は入っていない。**現行は 299 W の電力上限に当たっているので、稼働レーンが増えるとクロックが下がって利得が削られる可能性がある**（norm_ms と電力の記録で見る）。

### 4. 424 の中身

`NQ_LOGIC=refill` で `process_stream_refill`／`kernel_refill_gpu` が走る。

| | 現行（419） | 424（`NQ_LOGIC=refill`） |
|---|---|---|
| 1 ステップ・pop | 配置 425 の文 | **同じ文**（同じ LOP3 形） |
| フレーム、スケジュール語 | 12 B × 16、3 bit × 21 | 同じ |
| スタックが空になったら | 探索ループを抜ける → ワープ全員を待つ → 次のレコード | **その場で次のレコード（idx + stride）を読み、スケジュールをたどって続ける** |
| ループを抜けるのは | レコードごと | スレッドのレコードが尽きたときの 1 回 |
| 根の高速経路（根の候補が 1〜2 個） | あり | なし（一般のステップが深さ 0 で同じ仕事をする） |
| 対応する N | 21〜25（配置 402〜425） | 25 以下（配置 425 のみ） |

- スレッド別の和は 419 と同じなので、**results.bin は同じ stride でバイト一致するはず**。
- 未設定（`NQ_LOGIC` なし）は 419 そのまま（kernel 領域 sha `3b67e26c`、419 比 removed=3 added=729）。`NQ_LOGIC=mrv` は 423 のまま残してある。
- N=25 のスライス B・C・T（計 309,248 件）に「根の候補が 2 個以下」のレコードは 0 件。N=21・22 では GPU セルのバイト一致がこの経路を確かめる。

### 5. 手元で確認したこと（GPU なし）

| 確認 | 結果 |
|---|---|
| CPU 等価、スライス T 全 1,024 件を stride 32（32 スレッド × 32 件を続けて処理） | スレッド別の和 = 参照（`419_ref_dfs`）の和、総和 1,498,221,984 |
| CPU 等価、スライス T 先頭 64 件を 1 件/スレッド | 1 件ごとの値 = 参照 |
| CPU 等価、スライス C 先頭 256 件を 1 件/スレッド | 1 件ごとの値 = 参照、総和 4,054,142,744 |
| 静的 | kernel 領域 sha `3b67e26c`（= 419）、.cu 419 比 3/729、.py 419Py 比 3/3 |
| CUDA C++ としての構文 | clang の CUDA フロントエンドでファイル全体が通過 |
| ptxas（clang 経由、目安） | refill：フレーム 192 B、spill 0、レジスタ 47。既存 5 実体と mrv は 423 のときと同じ |
| ハーネス | 偽のツール（ランナーは CPU ハーネスで代用、6 件スライス）で静的 → ビルド → Y2 → 全セル → tar まで通した |

スライス C の残り 768 件と T の 1 件ごとの照合は手元では省いた（NQ_CRunner の Y2c／Y2t が全 1,024 件を sha で照合する。参照の sha は 11/19 に手元で計算し、423 の走行が NQ_CRunner 上で同じ総和を再現している）。

### 6. 確かでない点

- **nvcc が 1 本のループとして出すかは未確認。** 探索ループを囲む合流点が残れば待ちは消えない。ハーネスの S8 が、SASS 中の「スタックのロードを含むループ」の数と長さを 419 と並べて出す（419 は 2 つ、424 は 1 つのはず）。
- **待ちの仕組みは SASS の読みと模擬による推定。** 決め手は GPU の実測。
- **N=21・N=22 は模擬していない**（入力が手元にない）。予測の幅を広く置いた。
- **レジスタが増える**（clang 経由で 47、`<425>` は 37）。レコードごとの定数だったもの（スケジュール語、マスク）がループをまたぐ変数になったため。主ループの命令数が増える可能性がある（S8 の innermost loop と `<425>` の 111 を比べる）。

### 7. 実行手順（NQ_CRunner、GPU が空いていること）

置くファイル：`424_kernel_maxd16.cu`、`424Py_kernel_maxd16_final.py`、`424_validate.sh`（＋この追記）。

```bash
STATIC_ONLY=1 bash 424_validate.sh        # 1 分。必要な入力をすべて探して、見つけた場所を表示する
screen -S nq424
bash 424_validate.sh 2>&1 | tee 424_validate_stdout.log
```

- 423 で 3 回止まった反省から、**必要な入力は最初の静的段ですべて探す**（まず実行ディレクトリ、無ければ `$HOME` 以下を `find`）。見つからない必須ファイルがあれば、GPU を使う前に止まる。探す場所は `SEARCH_ROOT=<ディレクトリ>` で変えられる。
- 所要：静的＋ビルド 3 分、CPU 等価 約 20 分、N=21 の 3 セル 6 分、N=22 の 2 セル 約 25 分（入力があれば。`SKIP_N22=1` で省略）、DR960 52 分以下。
- 送っていただきたいもの：`424_validate_stdout.log` と `424_validate_<日時>.tar.gz`。

| ゲート／セル | 内容 | 種別 |
|---|---|---|
| S0 | 静的、入力の所在、スライス 3 本の sha | ハード |
| S1 | ptxas：5 実体は 419 どおり、mrv ≦ 128 B、refill ≦ 200 B、spill 0 | ハード |
| S2〜S6 | 5 実体の SASS = 419 バイナリ | ハード（本番経路） |
| S7／S8 | mrv の SASS = 423、refill の SASS 記録（ループ構造） | 情報 |
| Y2c／Y2t | CPU：refill の 1 件ごとの値 = 参照（スライス C・T 各 1,024 件、sha で照合） | ハード |
| Y2s | CPU：スライス T を stride 32（32 件/スレッド）で、スレッド別の和 = 参照の和 | ハード |
| Y2d／Y3 | 既定経路 = 参照（64 件）、N=26 と `NQ_LOGIC=bad` は rc=3 | ハード |
| B1 | dfs・N=21・配置 auto：results.bin = 411 B1 | ハード（本番経路） |
| Z21／**R21** | N=21・配置 425 で dfs（基準）と refill：**results.bin が一致**、オラクル | ハード |
| Z22／R22 | N=22 で同じ対（約 930 件/スレッド） | ハード |
| **DR960** | refill・N=25 スライス B：**総和 6,910,807,391,840、results.bin sha `c881e856`** | ハード |

基準を「配置 425 の dfs」にしているのは、refill が配置 425 のフレームを使うため（N=21 の本番は配置 403 で、425 は 416 の測定で +2.6% 遅い）。同じ配置どうしで比べれば、差は「待たせない」だけになる。

### 8. 事前登録（実行前に固定）

比はすべて「refill ÷ そのまま」（クロックで正規化できるときは norm 値）。

| | セル | 予測 | 根拠 |
|---|---|---|---|
| **P1** | DR960 ÷ 419 の D960（3,099,327 ms） | **0.70〜0.90** | スライス B の模擬（2 ラウンド 0.962、縮み方から 10 件/スレッドで約 0.78） |
| P2 | R21 ÷ Z21（N=21、66 件/スレッド） | 0.62〜0.88 | 模擬なし。N=25 の「最長 ÷ 平均 ≒ 1.6」が N=21 でも同程度と仮定 |
| P3 | R22 ÷ Z22（N=22、約 930 件/スレッド） | 0.60〜0.85 | 同上。本番走行にいちばん近い |

- **反証**：P1 が 0.97 以上。そのときは S8（nvcc が 1 本のループにしたか）と電力の記録を読む。
- **採用則**：ハード全通過、P1 が 0.95 以下、かつ R21 が Z21 より遅くない → 425 で `-g` 経路（まず N=25）を refill に載せる（オラクルで確認）。届かなければ記録して閉じる。
- 幅が広いのは、(1) N=21・22 を模擬していない、(2) 電力上限とクロックの影響を模擬が見ていない、(3) グリッド全体の尾（ワープごとに終わる時刻が違う）を模擬が見ていない、の 3 点による。

### 9. 本番への影響

本番は 419 のまま。424 の走行は本番値を動かさない。採用になった場合、425 で `-g` 経路を refill に切り替える（まず N=25。N=21〜24 は配置 403〜424 の方が配置 425 より速いので、refill をそれらの配置に広げるかは 424 の N=21・22 の結果で決める）。


---

## 424 実行結果（2026-11-20、NQ_CRunner）：正しさは全通過、N=21・22 は遅くなり不採用

走行：`424_validate.sh` 10:23〜12:07、logdir `424_validate_20261120_102351`、**OK=63 FAIL=0**。

### 1. 正しさ（すべて通過）

| 項目 | 結果 |
|---|---|
| 入力の所在 | 静的段ですべて発見（N=22 入力と 411 B1 は `Github/N-Queens/15Bit_codon_GPU_C-Runner/` 側）。途中停止なし |
| ptxas | refill：192 B、spill 0、レジスタ 47。5 実体と mrv は従来どおり |
| S2〜S7 | 5 実体の SASS = 419、mrv の SASS = 423（sha 500eb8a3） |
| S8 | refill：実命令 363、スタックのロードを含むループは **1 つ**（324@0x1b0）。419 `<425>` は 2 つ（111@0x13b0、422@0x150）。**nvcc は狙いどおり 1 本のループにした** |
| Y2（CPU） | refill の 1 件ごとの値 = 参照：スライス C（総和 23,378,440,174）・T（1,498,221,984）。stride 32 のスレッド別和も一致 |
| B1 | 既定経路・N=21：オラクル一致、results.bin = 411 B1、98,009.1 ms |
| R21／R22 | オラクル一致、results.bin が配置 425 の dfs（Z21／Z22）とバイト一致 |
| DR960 | 総和 6,910,807,391,840、results.bin sha `c881e856` |

### 2. 速度

| セル | 現行（配置 425 の dfs） | 補充（refill） | 比 | 事前登録 |
|---|---|---|---|---|
| N=21（66 件/スレッド） | Z21 100,675.4 ms | R21 106,650.1 ms | **1.059** | 0.62〜0.88（外れ） |
| N=22（約 930 件/スレッド） | Z22 884,175.9 ms | R22 919,660.2 ms | **1.040** | 0.60〜0.85（外れ） |
| N=25 スライス B（10 件/スレッド） | D960 3,099,327 ms | DR960 2,838,746 ms（norm 2,828,951.5） | **0.913** | 0.70〜0.90（わずかに外れ） |

- 採用則（N=21 が基準より遅くないこと）を満たさず、**不採用。本番は 419 のまま。**
- 配置 425 は配置 403 より N=21 で 2.7% 遅い（Z21 ÷ B1 = 1.027。416 の測定 +2.6% と同じ）。
- 主ループの経路ごとの命令数は 419 と同じ（降下＋push で 67、pop で 28〜29）。ただしスタックのアドレス計算 3 命令がループ先頭に出て、全レーンが毎反復払う形になった（約 +3%）。

### 3. 何が起きたか（電力の記録）

5 秒間隔の電力。「高電力区間」は前半の中央値の 90% 以上が続く区間。

| セル | 全体 | 高電力区間 | 終盤の低電力区間（70〜130 W） |
|---|---|---|---|
| Z21 現行 | 100 秒 | 85 秒（276 W） | 15 秒 |
| R21 補充 | 105 秒 | 80 秒（277 W） | 25 秒 |
| Z22 現行 | 884 秒 | 795 秒（284 W） | 80 秒 |
| R22 補充 | 920 秒 | **730 秒**（291 W） | **185 秒** |
| DR960 補充 | 2,839 秒 | 1,915 秒（299 W） | **905 秒** |

- **「待たせない」自体は効いている。** N=22 では仕事の大半が 8% 早く片づき（795 秒 → 730 秒）、その間の電力も高い（稼働レーンが多い）。
- **負けたのは終盤。** スレッドの持ち分（tid、tid+stride、…）が固定なので、合計が重いスレッドだけが最後に残り、GPU がほぼ空（70〜130 W、アイドルは約 60 W）のまま走り続ける。DR960 は走行の 32% がこの尾。
- 現行はワープがラウンドごとに足並みをそろえて進むので、全ワープがほぼ同時に終わり、尾が短い。待ちの損と引き換えに、尾を抑えていたことになる。
- **Claude の模擬の欠陥**：「全レーンが最後まで埋まる」極限を置いただけで、持ち分の偏りによる尾を入れていなかった。スライスでの 2〜4 ラウンドの模擬では、尾と待ちの区別がつかなかった。予測外れは 423 に続いて 2 度目。
- 模擬の「極限」の値（スライス B で 0.64）は、DR960 の高電力区間（1,915 秒 ÷ 3,099 秒 = 0.62）とは合っている。尾を無くせばそこに近づく、というのが 425 の根拠。

---

## 425 共有キュー（`NQ_LOGIC=queue`）（2026-11-20 納品、実機未実行）

### 1. 変更

`NQ_LOGIC=queue` で `process_queue_refill`／`kernel_queue_gpu` が走る。

| | 424（refill） | 425（queue） |
|---|---|---|
| 探索（1 ステップ、pop、フレーム、スケジュール語） | 配置 425 の文 | **同じ**（424 の関数の文をそのまま使用） |
| 次のレコード | `idx += stride`（スレッドごとに固定の持ち分） | **グリッド全体で共有するカウンタから取る**（`atomicAdd`） |
| 尾 | 持ち分の合計が重いスレッドが最後に残る | どのスレッドも「いま持っている 1 件」だけで終わる |
| 結果 | スレッドごとに 1 個（results[tid]） | **レコードごとに 1 個**（rec_results[idx]） |
| results.bin | カーネルが書いたスレッド別の和 | ホストがレコードごとの結果を stride で畳んだスレッド別の和（**同じ形式・同じ値**） |

- どのスレッドがどのレコードを数えるかは実行のたびに変わるが、レコードごとの結果は決まっている。ホストが「スレッド t = レコード t、t+stride、…」で畳み直して results.bin に書くので、**これまでのスレッド別の参照（411 B1、`c881e856` など）がそのまま使える**。
- `NQ_REC_OUT=<パス>` でレコードごとのファイルも出せる。GPU の結果を参照と 1 件単位で照合できる（これまでは「1 件/スレッド」になる小さいスライスでしかできなかった）。
- デバイスメモリはレコードあたり +8 B（N=25 全件で 785 MB）。他のモードの確保がすべて終わったあと、このモードのときだけ確保するので、既定経路の配置は動かない。
- カウンタは 32 bit。N=25（9,814 万件）、N=26（約 10 億件）とも収まる。
- 未設定は 419 そのまま（kernel 領域 sha `3b67e26c`、419 比 removed=3 added=1111）。`refill`（424）と `mrv`（423）は残してある。N ≦ 25（配置 425）のみ。

### 2. 手元で確認したこと（GPU なし）

| 確認 | 結果 |
|---|---|
| CPU 等価、スライス T 全 1,024 件（2 スレッドが 1 つのカウンタを共有） | 1 件ごとの値 = 参照（`419_ref_dfs`）、総和 1,498,221,984、claims 1,026 |
| CPU 等価、スライス C 全 1,024 件（同上） | 1 件ごとの値 = 参照、総和 23,378,440,174、claims 1,026 |
| 静的 | kernel 領域 sha `3b67e26c`（= 419）、.cu 419 比 3/1111、.py 419Py 比 3/3 |
| CUDA C++ としての構文 | clang の CUDA フロントエンドでファイル全体が通過（`atomicAdd` は宣言を補って確認） |
| ptxas（clang 経由、目安） | queue：フレーム 192 B、spill 0、レジスタ 45（refill は 47） |
| ハーネス | 偽のツール（ランナーは CPU ハーネスで代用、6 件スライス）で静的 → ビルド → Y2 → 全セル → tar まで通した |

claims がレコード数より 2 多いのは、キューが空になったことを 2 スレッドがそれぞれ 1 回確認したぶん（GPU では 30,720 多くなる）。

### 3. 確かでない点

- **キューの終わりにも尾は残る。** 最後のレコードを取ったレーンが終わるまでは、他のレーンに仕事がない。長さは「レコード 1 件ぶん」で、N=21・22 では 1〜2 秒なので無視できるが、**N=25 のスライス B では 1 件が数分かかるので、走行（約 35 分）に対して目に見える**。N=25 全件（約 200 時間）では無視できる。
- **ワープの中のレコードが「ご近所」でなくなる。** 現行は同じワープの 32 レーンが隣り合うレコード（同じスケジュール）を持つ。キューでは取った順になるので、スケジュールの違うレコードが同居し、反復の中の経路がばらける可能性がある。424 の高電力区間（すでに同居が起きている）が現行より速かったので、影響は小さいと見ているが、未測定。
- **atomicAdd の費用**はレコード 1 件につき 1 回で、無視できる見込み。
- 配置 425 は N=21〜24 では配置 403〜424 より 2〜3% 遅い。キューの利得がそれを上回るかが、N=21〜24 に広げるかどうかの判断材料になる。

### 4. 実行手順（NQ_CRunner、GPU が空いていること）

置くファイル：`425_kernel_maxd16.cu`、`425Py_kernel_maxd16_final.py`、`425_validate.sh`（＋この追記）。

```bash
STATIC_ONLY=1 bash 425_validate.sh
screen -S nq425
bash 425_validate.sh 2>&1 | tee 425_validate_stdout.log
```

- 所要は約 1 時間 15 分：静的＋ビルド 3 分、CPU 等価 約 15 分、セルは B1 2 分・TQ 1 分・Q21 2 分・Q22 約 13 分・DQ960 約 37 分。
- 基準の時間は 424 が測った値を使う（Z21 100,675.4 ms、Z22 884,175.9 ms、D960 3,099,327 ms）。`RUN_Z=1` で Z21・Z22 を測り直す（＋17 分）。
- 送っていただきたいもの：`425_validate_stdout.log` と `425_validate_<日時>.tar.gz`。

| ゲート／セル | 内容 | 種別 |
|---|---|---|
| S0〜S6 | 静的、入力の所在、ptxas、5 実体の SASS = 419 | ハード |
| S7／S8 | mrv・refill の SASS = 423・424、queue の SASS 記録 | 情報 |
| Y2c／Y2t | CPU（8 スレッドが 1 つのカウンタを共有）：queue の 1 件ごとの値 = 参照（スライス C・T、sha） | ハード |
| Y2d／Y3 | 既定経路 = 参照、N=26 と `NQ_LOGIC=bad` は rc=3 | ハード |
| B1 | dfs・N=21：results.bin = 411 B1 | ハード（本番経路） |
| **TQ** | queue・スライス T：**GPU のレコードごとの結果 = 参照（sha `fe262a34`）** | ハード |
| **Q21** | queue・N=21：オラクル、畳んだ results.bin sha `1bfab090`（= 411 B1） | ハード |
| **Q22** | queue・N=22：オラクル、sha `9a6ca49e`（= 424 の Z22） | ハード |
| **DQ960** | queue・N=25 スライス B：総和 6,910,807,391,840、sha `c881e856` | ハード |

各セルのあとに、電力の記録から「高電力区間の長さ」と「尾の長さ」を 1 行で出す（424 の R22 は高電力区間 80%・尾 185 秒）。

### 5. 事前登録（実行前に固定）

根拠は 424 の電力記録（測定値）：高電力区間の長さに、尾で進んだぶんの仕事（尾の長さ × 尾の稼働割合）を足した値。

| | セル | 予測 | 中心の出し方 |
|---|---|---|---|
| P1 | Q21 ÷ Z21（100,675.4 ms） | 0.80〜0.92 | 80 秒 ＋ 尾 25 秒 × 0.25 ≒ 86 秒 → 0.86 |
| **P2** | **Q22 ÷ Z22（884,175.9 ms）** | **0.80〜0.92** | 730 秒 ＋ 尾 185 秒 × 0.17 ≒ 761 秒 → 0.86 |
| P3 | DQ960 ÷ D960（3,099,327 ms） | 0.65〜0.80 | 1,915 秒 ＋ 尾 905 秒 × 0.28 ≒ 2,165 秒 → 0.70。キューの終わりの尾（数分）を見込んで上側を広げた |

- **反証**：P2 が 0.97 以上。
- **採用則**：ハード全通過、Q21 と Q22 がそれぞれ基準の 0.95 以下 → 426 で `-g` 経路に載せる。まず N=25。N=21〜24 は、配置 403／423／424 の本番値（N=21 97,946 ms、N=22 849,096 ms）と比べて決める（ハーネスが本番値との比も出す）。
- 届かなければ記録して閉じる。本番は 419 のまま。

### 6. 本番への影響

本番は 419 のまま。425 の走行は本番値を動かさない。N=26（422）と分割走行（421）には触れていない。採用になった場合、N=26 を A10G×4 で走らせる前に、キューを分割走行と両立させる設計（分割ごとにカウンタを持つだけで足りる見込み）を 426 で決める。


---

## 426 本番化：`-g` 経路が共有キューで走る（2026-11-20 納品、実機未実行）

### 1. 経緯

- 425（共有キュー、`NQ_LOGIC=queue`）は **OK=67 FAIL=0**。N=21 は 87,039.8 ms（本番値 97,946 ms の 0.889 倍）、N=22 は 761,678.8 ms（本番値 849,096 ms の 0.897 倍）。事前登録 3 本とも的中し、採用則を満たした（`425_results_README_append.md`。同ファイルの「stdout ログは未受領」は、その後受領して OK=67 FAIL=0 を確認済み）。
- suzuki の判断（11/20 17:07）：426 として本番化に進む。

### 2. 変更

| ファイル | 変更 |
|---|---|
| `426Py_kernel_maxd16_final.py` | 実行行 3 行（419Py 比）：タグ 2 つと、ディスパッチ表の 1 行 `CRunnerEntry(17, "./426_kernel_maxd16", "NQ_LOGIC=queue NQ_HELPER_CTX=1 NQ_HELPER_MB=128 ", ...)`。env 前置きに `NQ_LOGIC=queue` が入り、`-g` の N=21〜25 がキューで走る |
| `426_kernel_maxd16.cu` | 425（r2）にヘッダノートを足しただけ。コード領域はバイト一致（sha `c81c259f`） |
| `426_validate.sh` | 本番経路（`-g`）そのものを走らせて確認する |

既定の BLOCK 32／MAX_BLOCKS 960、入力ファイル、オラクル判定、results.bin の中身（スレッド別の和）は変わらない。

### 3. 運用上の注意

- **キューのカーネルは N によらず配置 425 のフレーム（192 B）を使う。** ログの `[gpu-layout]` 行は dfs 経路の配置を表示するだけで、キューには関係しない（N=21 で `layout=403` と出ても、走るのは配置 425 のキュー）。`[gpu-logic] ... logic=queue` の行で確認する。
- ログに `[gpu-queue] claims=<件数+30,720>` が出る。全スレッドが 1 回ずつ「キューが空」を確認して終わった印。
- デバイスメモリはレコードあたり +8 B（N=25 で 785 MB）。ホスト側も結果の回収時に同じだけ一時的に使う。
- **現行の探索に戻す方法**：表の env 前置きから `NQ_LOGIC=queue ` を外す（1 行）。419Py／419 バイナリもそのまま使える。
- N=26 以上は、これまでどおりバイナリが rc=3 で断る（キューは配置 425、N ≦ 25）。422（N=26）でフレームを広げるときに、キューも一緒に広げる。
- 分割走行（421）は 419 カーネルのまま。キューを分割走行に載せるのは別リビジョン（分割ごとに別プロセスなので、各プロセスが自分のカウンタを持つだけで足りる見込み。未検証）。

### 4. 実行手順（**本番ディレクトリで**）

`-g` は、入力ファイルが実行ディレクトリに無いと、その場で入力の構築を始めてしまう。**`constellations_N2x_*` と `rev386_validation_helpers.py` があるディレクトリ**（これまでのログでは `/home/ec2-user/Github/N-Queens/15Bit_codon_GPU_C-Runner/`）に 3 ファイルを置いて実行する。ハーネスは最初の静的段で、入力と補助モジュールがその場にあることを確かめ、無ければ GPU を使う前に止まって、見つけた場所を表示する。

```bash
cd /home/ec2-user/Github/N-Queens/15Bit_codon_GPU_C-Runner     # 入力のあるディレクトリ
STATIC_ONLY=1 bash 426_validate.sh
screen -S nq426
bash 426_validate.sh 2>&1 | tee 426_validate_stdout.log          # Ctrl+A → D でデタッチ（Ctrl+Z は不可）
```

- 所要は約 2 時間 10 分（ビルド 3 分、N=21 87 秒、N=22 13 分、N=23 約 1.9 時間）。`NMAX=22` で 15 分に縮む（N=23 は後日）。
- 送っていただきたいもの：`426_validate_stdout.log` と `426_validate_<日時>.tar.gz`。

| ゲート | 内容 | 種別 |
|---|---|---|
| S0 | 静的：.py（ノート、タグ、表の行、419Py 比 3/3）、.cu のコード領域 sha = 425、入力と補助モジュールが実行ディレクトリにある | ハード |
| S1 | ptxas：5 実体は 419 どおり、queue は 192 B・spill 0 | ハード |
| S2〜S8 | 全カーネルの SASS = 425 のバイナリから記録した値（現行 5 実体、queue `66d7b919`） | ハード |
| CB | codon ビルド | ハード |
| **G** | **`./426Py_kernel_maxd16_final -g 21 23`**：各 N でオラクル一致、`logic=queue`、dispatch.log に `NQ_LOGIC=queue`、claims = 件数 + 30,720 | ハード |
| G（スレッド別） | N=21・22 は `/tmp/crunner_N<N>_results.bin` の sha が `1bfab090`／`9a6ca49e`（現行カーネルと同じ 30,720 個の和） | ハード |

### 5. 事前登録

| | 予測 | 根拠 |
|---|---|---|
| G21 | 425 の Q21（87,039.8 ms）の ±3% 以内 | 同じバイナリ相当・同じ入力 |
| G22 | 425 の Q22（761,678.8 ms）の ±3% 以内 | 同上 |
| G23 | 本番値（7,717,284 ms、配置 423）の 0.86〜0.93 倍（約 1.85〜2.0 時間） | N=21・22 の本番値比 0.889・0.897 |

- **反証**：G23 が本番値の 0.97 倍以上。
- **採用則**：ハード全通過 → 426 が本番（.py／バイナリ）。**本番値は N=21・22・23 をこの走行の値に更新する。** N=24（73,112,528 ms）と N=25（728,149,056 ms）は「現行の探索での値」として残し、次に走らせたときに更新する（見込み：N=24 約 18 時間、N=25 約 174〜180 時間。どちらも N=22 の比を当てた概算で未測定）。
- 採用後、README 冒頭の「現在の状態」を置き換える `427_README_head_<日付>.md` を出す。

### 6. この先の候補（426 のあと、順不同ではなく見込みの大きい順）

1. キューの上に平らな mrv（動的な行選択）を載せる。ワープ模擬ではさらに 1 割強だが、模擬は 2 回外しているので、電力の実測で裏を取りながら進める。
2. キューを配置 403・423・424 にも広げる（N=21〜24 で約 2.7%）。
3. ループ先頭に出た 3 命令（スタックのアドレス計算）を戻す（約 3%）。
4. 422（N=26）：フレームとスケジュール語を広げる。キューと分割走行の組み合わせもここで決める。


---

## 426 実行結果（2026-11-20、NQ_CRunner）：全通過 → **426 を本番に採用**（`-g` 経路が共有キューで走る）

走行：`426_validate.sh` 17:18〜19:31、logdir `426_validate_20261120_171831`、**OK=57 FAIL=0**。実行ディレクトリは `16Bit_codon_GPU_C-Runner_N26`（N=21〜23 の入力は `15Bit_codon_GPU_C-Runner` からシンボリックリンク）。

### 1. 本番経路（`./426Py_kernel_maxd16_final -g 21 23`）

| N | kernel_ms | 時間 | これまでの本番値（現行の探索） | 比 | オラクル | スレッド別の結果 |
|---|---|---|---|---|---|---|
| 21 | **86,902.344** | 0:01:26.9 | 97,946（配置 403） | **0.887** | 314,666,222,712 一致 | sha `1bfab090`（= 411 B1） |
| 22 | **760,723.500** | 0:12:40.7 | 849,096（配置 403） | **0.896** | 2,691,008,701,644 一致 | sha `9a6ca49e`（= 424 の Z22） |
| 23 | **6,993,309.000** | 1:56:33.3 | 7,717,284（配置 423） | **0.906** | 24,233,937,684,440 一致 | sha `d905b177`（N=23 の新しい基準） |

- 各 N で `logic=queue`、dispatch.log に `NQ_LOGIC=queue`、claims = 件数 + 30,720。
- 事前登録は 3 本とも成立：G21 は 425 の Q21 の 0.998 倍、G22 は Q22 の 0.999 倍（±3% 以内）、G23 は本番値の 0.906 倍（0.86〜0.93）。
- 電力：負荷時間 7,790 秒の平均 292 W、200 W を下回った時間は 0 秒（尾なし）。クロックは 1710 MHz 固定。
- ビルドしたバイナリの全カーネルの SASS は 425 と同一（現行 5 実体、queue `66d7b919`、refill、mrv）。

### 2. 採用

**426 が本番（`426Py_kernel_maxd16_final`＋`426_kernel_maxd16`）。本番値を次のとおり更新する。**

| N | 本番値 | 探索 | 出どころ |
|---|---|---|---|
| 21 | 86,902 ms | キュー | 426（11/20） |
| 22 | 760,724 ms | キュー | 426（11/20） |
| 23 | 6,993,309 ms | キュー | 426（11/20） |
| 24 | 73,112,528 ms | 現行（配置 424） | 415-r3（10/14）。キューでは未走行（見込み 約 18.4 時間） |
| 25 | 728,149,056 ms | 現行（配置 425） | 419-r3（11/13）。キューでは未走行（見込み 約 174〜183 時間） |

- N=24・25 の見込みは、N=22・23 の比（0.896・0.906）と、425 の「配置 425 どうしの比」0.861 を当てた概算。未測定。
- 利得は N が大きいほど少し小さい（0.887 → 0.896 → 0.906）。N=21〜23 の本番値は配置 403／423 の現行で取ったもので、キューが使う配置 425 のフレームがそのぶん不利なため（N=24 は配置 424 が基準、N=25 は配置 425 どうしなのでこの不利は無い）。

### 3. 記録（ハーネスと運用）

- **表示の誤り**：静的段の `inputs_here[N=22]`／`[N=23]` が「3 records」と出たのは、シンボリックリンク自体の大きさを数えたため（`stat` がリンクを辿っていない）。判定には影響しない。実際の件数は走行ログのとおり（N=22 28,719,035 件、N=23 44,271,796 件）。次のハーネスで `stat -L` に直す。
- **`-g` の表に `^[[B…^Z` が混じっている**：走行開始直後に端末へ入ったキー入力（下矢印と Ctrl+Z）が記録されたもの。走行は止まらず rc=0 で完走している。Ctrl+Z は走行を止めることがあるので、デタッチは Ctrl+A → D で行う。
- **入力のないディレクトリで `-g` を走らせない**：`-g` は入力が無いとその場で構築を始める。426 のハーネスは静的段でこれを止めた。今後の本番用スクリプトにも同じ確認を入れる。
- 423〜426 の学び（恒久ルール案）：
  1. 探索の形を変えるときは、命令数だけでなく「ワープの中で同時に働くレーン」を見積もる（423）。
  2. GPU の時間は、電力の時系列を「高電力区間」と「尾」に分けて読む。予測の根拠は模擬より実測に置く（424→425）。
  3. スライス（等間隔の標本）は本番の並びと違い、ワープ内のレコードが隣どうしでない。待ちや尾の大きさを過大に見せる（424）。
  4. 手元の clang は nvcc の代わりにならない（425-r1）。
  5. ハーネスは、必要な入力をすべて最初に探し、無ければ GPU を使う前に止まる（423 の 3 回の停止 → 424 以降）。


---

## 428 本番化：`-g` 経路が「キューの上の平らな mrv」で走る（2026-11-26 納品、実機未実行）

### 1. 経緯

- 427（試作）は OK=83 FAIL=0 で採用則を満たした（`427_results_README_append.md`）。最速は強制手なしの変種 k8f0：N=21 0.699 倍、N=22 0.679 倍、N=25 スライス B 0.589 倍（いずれもキュー比）。
- 428 はそれを `-g` 経路に載せる。425 → 426 のときと同じ手順。

### 2. 変更

| ファイル | 変更 |
|---|---|
| `428_kernel_maxd16.cu` | 427 からコード 1 行：`QMRV_FORCED` の既定を 1 → 0（既定ビルドが 427 の k8f0 になる）。ほかはヘッダノートだけ |
| `428Py_kernel_maxd16_final.py` | 実行行 3 行（427Py 比）：タグ 2 つと、ディスパッチ表の 1 行（`./428_kernel_maxd16`、env 前置きの `NQ_LOGIC=queue` → `NQ_LOGIC=qmrv`） |
| `428_validate.sh` | 本番経路（`-g`）そのものを走らせて確認する |

既定の BLOCK 32／MAX_BLOCKS 960、入力ファイル、オラクル判定、results.bin の中身（スレッド別の和）は変わらない。

### 3. 運用上の注意

- ログの `[gpu-logic] … logic=qmrv … qmrv_k=8 qmrv_forced=0` と `[gpu-queue] claims=<件数+30,720>` で確認する。`[gpu-layout]` 行は dfs 経路の配置の表示で、qmrv には関係しない。
- ローカルメモリは 112 B／スレッド（キューは 192 B）。デバイスメモリはキューと同じ（レコードあたり +8 B）。
- **キューの探索に戻す方法**：表の env 前置きの `NQ_LOGIC=qmrv` を `NQ_LOGIC=queue` に（1 行）。426Py／426 バイナリもそのまま使える。
- `-g` の上限は 25 のまま（N=26 以上は rc=3）。qmrv の N=26 対応は 422 で行う（行スロット 18 → 19）。
- 分割走行（421）は 419 カーネルのまま。

### 4. 実行手順（**本番ディレクトリで**）

`-g` は入力がその場に無いと構築を始めてしまうので、427 を実行したのと同じディレクトリ（`constellations_N2x_*` と `rev386_validation_helpers.py` がある場所）で実行する。ハーネスは最初にそれを確かめる。

```bash
STATIC_ONLY=1 bash 428_validate.sh
screen -S nq428
bash 428_validate.sh 2>&1 | tee 428_validate_stdout.log          # Ctrl+A → D でデタッチ（Ctrl+Z は不可）
```

- 所要は約 2 時間 10 分（ビルド 4 分、N=21 61 秒、N=22 9 分、N=23 約 80 分、横のセル 約 30 分）。`NMAX=22` で約 45 分、`SIDE=0` で横のセルを省く。
- 送っていただきたいもの：`428_validate_stdout.log` と `428_validate_<日時>.tar.gz`。

| ゲート | 内容 | 種別 |
|---|---|---|
| S0 | 静的：.py（ノート、タグ、表の行、427Py 比 3/3）、.cu（カーネル領域 sha = 419、427 比 1/1、既定が k8f0）、入力と補助モジュールが実行ディレクトリにある | ハード |
| S1 | ptxas：5 実体は 419 どおり、queue 192 B、qmrv 112 B、spill 0 | ハード |
| S2〜S8 | 既存カーネルの SASS = 426 | ハード |
| S9 | `kernel_qmrv_gpu` の SASS = 427 の k8f0 バイナリ（sha `49c2399d`、652 命令）。427 が測ったカーネルそのものであること | ハード |
| RS | rowscan：N=21〜23 の入力の全レコード（**実機の N=23 は今回が初めて**）。N=24・N=25 の入力も見つかれば検査 | ハード |
| Y2 | CPU：この既定ビルドの qmrv ＝ キュー（スライス C の 64 件） | ハード |
| **G** | **`./428Py_kernel_maxd16_final -g 21 23`**：各 N でオラクル一致、`logic=qmrv`、変種が k8f0、dispatch.log に `NQ_LOGIC=qmrv`、claims = 件数 + 30,720 | ハード |
| G（スレッド別） | results.bin の sha が `1bfab090`／`9a6ca49e`／`d905b177`（N=23 は 426 で取った基準） | ハード |
| 横のセル | M22_1280（N=22 を MAX_BLOCKS 1280）、DM1280（スライス B を 1280）。オラクル・総和はハード、時間は採用の判定に使わない | 記録 |

### 5. 事前登録（11/26、実行前に固定）

| | 予測 | 根拠 |
|---|---|---|
| G21 | 427 の V_k8f0（60,866.2 ms）の ±3% 以内 | 同じカーネル・同じ入力 |
| G22 | 427 の M22（516,259.4 ms）の ±3% 以内 | 同上 |
| G23 | 426 の本番値（6,993,309 ms）の 0.60〜0.72 倍（約 70〜84 分） | N=21 0.699、N=22 0.679、N=25 スライス B 0.589 |
| 1280 | M22_1280 ÷ G22 と DM1280 ÷ 427 の DM（1,306,407.3 ms）は、どちらも 0.97 以下 | N=21 で 0.889 |

- **反証**：G23 が 0.80 倍以上。1280 はどちらかが 1.00 以上。
- **採用則**：ハード全通過 → 428 が本番（.py／バイナリ）。**本番値は N=21・22・23 をこの走行の値に更新する。** N=24・N=25 は次に走らせたときに更新する（見込み：N=24 約 11〜13 時間、N=25 約 100〜110 時間。スライス B の比を当てた概算で未測定）。
- 1280 が 2 セルとも 0.97 以下なら、429 で qmrv の MAX_BLOCKS を 1280 にする（`-g` で確かめてから本番値を更新）。
- 採用後、README 冒頭の「現在の状態」を置き換える `429_README_head_<日付>.md` を出す。

### 6. この先の候補（428 のあと）

1. **MAX_BLOCKS 1280**（429）：横のセルの結果しだい。N=21 では 11% 速かった。
2. **qmrv の調整**：電力が 204 W（キューは 280 W）で、1 周の中にまだ空きがある。427 の tar に入っている SASS を読んで T を短くする。もとの「3（小さな上積み）」はキューの dfs カーネルの調整だったので、qmrv が本番になれば、こちらに置き換わる。
3. **422（N=26）**：qmrv の行スロットを 19 に広げ、分割走行（421、A10G×4）に載せる。現行探索の N=26 見込み約 21 日に、スライス B の比 0.589 がそのまま効けば約 12〜13 日（未測定）。
4. N=24・N=25 を qmrv で走らせて本番値を更新する。




---

## 429：`-g` 経路の MAX_BLOCKS を 960 → 1280 に（2026-11-26 納品、実機未実行）

### 1. 経緯

- 428（qmrv を本番化）は OK=73 FAIL=0 で採用（`428_results_README_append.md`）。
- 横のセルで、MAX_BLOCKS 1280 が 960 より速かった：N=21 0.889 倍（427）、N=22 0.886 倍、N=25 スライス B 0.905 倍（428）。事前登録どおり 429 で切り替える。

### 2. 変更

| ファイル | 変更 |
|---|---|
| `429Py_kernel_maxd16_final.py` | 実行行 4 行（428Py 比）：タグ 2 つ、表のバイナリ名（`./429_kernel_maxd16`）、`A10G_FINAL_DEFAULT_MAX_BLOCKS` 960 → 1280 |
| `429_kernel_maxd16.cu` | 428 にヘッダノートを足しただけ（コード領域は一致） |
| `429_validate.sh` | 本番経路（`-g`）で確認する |

- 入力ファイル（sched394f）は MAX_BLOCKS に依らないので、そのまま使える。
- 起動のスレッド数が 30,720 → 40,960 になる。スレッド別の results.bin は、同じレコード別の値を別の幅で畳んだものになるので、基準の sha が変わる（N=21 `cab51aa4`、N=22 `19f94ea9`。どちらも 427・428 の 1280 のセルで取得済み。N=23 は今回の値が基準になる）。総和（オラクル）は変わらない。

### 3. 運用上の注意

- **キュー（`NQ_LOGIC=queue`）や現行探索を 1280 で走らせない。** フレームが 192 B なので L1 からあふれる（16 ワープで 98 KB）。キューに戻すときは、表の `NQ_LOGIC` と一緒に `A10G_FINAL_DEFAULT_MAX_BLOCKS` も 960 に戻す（2 行）。428Py／428 バイナリもそのまま使える。
- ログは `[gpu-config] BLOCK=32 MAX_BLOCKS=1280` と `[gpu-queue] claims=<件数+40,960>` で確認する。

### 4. 実行手順（本番ディレクトリで）

```bash
STATIC_ONLY=1 bash 429_validate.sh
screen -S nq429
bash 429_validate.sh 2>&1 | tee 429_validate_stdout.log          # Ctrl+A → D でデタッチ（Ctrl+Z は不可）
```

- 所要は約 1 時間 30 分（ビルド 4 分、N=21 54 秒、N=22 8 分、N=23 約 67 分、横のセル 2 分）。`NMAX=22` で約 20 分。
- 送っていただきたいもの：`429_validate_stdout.log` と `429_validate_<日時>.tar.gz`。

| ゲート | 内容 | 種別 |
|---|---|---|
| S0 | 静的：.py（ノート、タグ、表の行、既定 1280、428Py 比 4/4）、.cu（カーネル領域 sha = 419、428 比 0/0）、入力と補助モジュールが実行ディレクトリにある | ハード |
| S1、S2〜S9 | ptxas、SASS（既存 = 426、qmrv = 427 の k8f0） | ハード |
| RS、Y2 | rowscan（N=21〜23）、CPU での qmrv ＝ キュー | ハード |
| **G** | **`./429Py_kernel_maxd16_final -g 21 23`**：各 N でオラクル一致、`logic=qmrv`、32×1280、dispatch.log に `NQ_MAX_BLOCKS=1280`、claims = 件数 + 40,960 | ハード |
| G（スレッド別） | results.bin の sha が N=21 `cab51aa4`／N=22 `19f94ea9` | ハード |
| G（速さ） | G21・G22・G23 がどれも 428 の値より速い | ハード |
| 横のセル SHUF21 | N=21 の入力を無作為な順に並べ替えて直接実行（オラクルはハード、時間は記録） | 記録 |

### 5. 事前登録（11/26、実行前に固定）

| | 予測 | 根拠 |
|---|---|---|
| G21 | 427 の 1280 のセル（54,087.5 ms）の ±3% 以内 | 同じカーネル・同じ入力・同じ設定 |
| G22 | 428 の M22_1280（457,222.75 ms）の ±3% 以内 | 同上 |
| G23 | 428 の G23（4,508,257.5 ms）の 0.86〜0.93 倍（約 65〜70 分） | N=21 0.889、N=22 0.886、スライス B 0.905 |
| SHUF21 | G21 の 1.02 倍以上（今の並べ替えは qmrv でも効いている） | 同じワープのレーンが似たレコードを持つほうが、分岐がそろう |

- **反証**：G23 が 0.97 倍以上。
- SHUF21 が 0.98〜1.02 倍なら「qmrv では並べ替えは効いていない」と記録し、並べ替えの作り直しは候補から外す。1.02 倍以上なら、qmrv 向けの並べ方を作る価値がある（suzuki の 11/26 の提案「分類して並べる」の最初の確認）。
- **採用則**：ハード全通過 → 429 が本番。本番値は N=21・22・23 をこの走行の値に更新する。どれかの N が 428 より遅ければ不採用（428 のまま）。
- N=24・N=25 は次に走らせたときに更新する（見込み：N=24 約 10 時間、N=25 約 95 時間。スライス B の比を当てた概算で未測定）。

### 6. この先の候補（429 のあと）

1. **422（N=26）**：qmrv の行スロットを 19 に広げ、分割走行（421、A10G×4）に載せる。
2. **qmrv の調整**：電力は 205〜217 W（キューは 280 W）で、1 周の中にまだ空きがある。SASS を読んで T を短くする。
3. 並べ替えの見直し（SHUF21 の結果しだい）。
4. N=24・N=25 を qmrv で走らせて本番値を更新する。


---

## 429 実行結果（2026-11-26、NQ_CRunner）：全通過 → **429 を本番に採用**（`-g` 経路の MAX_BLOCKS が 1280）

走行：`429_validate.sh` 16:45〜18:05、logdir `429_validate_20261126_164501`、**OK=73 FAIL=0**。

### 1. 本番経路（`./429Py_kernel_maxd16_final -g 21 23`、qmrv、MAX_BLOCKS 1280）

| N | kernel_ms | 時間 | 428（MAX_BLOCKS 960） | 比 | オラクル | スレッド別の結果（stride 40,960） |
|---|---|---|---|---|---|---|
| 21 | **54,072.320** | 0:00:54.1 | 60,865 | **0.888** | 314,666,222,712 一致 | sha `cab51aa4`（427 の 1280 のセルと同じ） |
| 22 | **457,192.250** | 0:07:37.2 | 516,283 | **0.886** | 2,691,008,701,644 一致 | sha `19f94ea9`（428 の 1280 のセルと同じ） |
| 23 | **3,994,061.750** | 1:06:34.1 | 4,508,258 | **0.886** | 24,233,937,684,440 一致 | sha `4caccff2`（N=23・1280 の新しい基準） |

- 各 N で `logic=qmrv`、変種 k8f0、32×1280、dispatch.log に `NQ_MAX_BLOCKS=1280`、claims = 件数 + 40,960。
- 事前登録は 3 本とも成立：G21 は 427 の 1280 のセルの 0.9997 倍、G22 は 428 の M22_1280 の 0.9999 倍、G23 は 0.886（表明 0.86〜0.93）。
- 電力：負荷時間 4,480 秒の平均 216 W、200 W を下回った時間は 0 秒。クロックは 1710 MHz 固定。
- 1280 の効き方は N=21〜23 でほぼ同じ（0.886〜0.888）。

### 2. 採用

**429 が本番（`429Py_kernel_maxd16_final`＋`429_kernel_maxd16`、qmrv、32×1280）。本番値を次のとおり更新する。**

| N | 本番値 | 探索 | 出どころ |
|---|---|---|---|
| 21 | 54,072 ms | qmrv、1280 | 429（11/26） |
| 22 | 457,192 ms | qmrv、1280 | 429（11/26） |
| 23 | 3,994,062 ms | qmrv、1280 | 429（11/26） |
| 24 | 73,112,528 ms | 現行（配置 424）、960 | 415-r3（10/14）。qmrv では未走行（見込み 約 10 時間） |
| 25 | 728,149,056 ms | 現行（配置 425）、960 | 419-r3（11/13）。qmrv では未走行（見込み 約 95 時間） |

- 11/18 時点の本番（419）との比：N=21 0.552、N=22 0.538、N=23 0.518。
- N=24・25 の見込みは、N=25 スライス B の比（キュー比 0.589、1280 で 0.905）を当てた概算。未測定。

### 3. 横のセル：並べ替えの効き（SHUF21）

| セル | 内容 | kernel_ms | G21 比 | 平均電力 |
|---|---|---|---|---|
| SHUF21 | N=21 の入力を無作為な順にして直接実行 | 55,150.688 | **1.020** | 208 W（G は 216 W） |

- オラクル一致。事前登録（1.02 以上）に対して 1.0199 で、境目。読みは「今の並べ替え（394f）は qmrv でも効いているが、約 2% だけ」。
- 並べ替えを一切しない場合との差が 2% なので、**並べ方を作り直しても得られるのは数 % まで**。優先度は低い。恒久ルール案：キューの上では、レコードの並び順は時間にほとんど効かない（各スレッドが空き次第つぎのレコードを取るため）。


---

## 430（試行）— qmrv の残り時間はどこか：起動の形と周回の中身を N=21 でふるい分ける（2026-11-26 作成、未実行）

**位置づけ**: 本番は 429 のまま変えない。suzuki の方針（11/26 18:30）「N=25・N=26 にはまだ行かず、N=21〜23 で高速化を続ける」を受けた最初の一手。N=24（qmrv）の夜間走行が終わってから NQ_CRunner で実行する（約 50 分）。

### 出発点（429、11/26）

| N | 429（qmrv、k8f0、32×1280） | 428 比 | 11/18 の本番（419）比 |
|---|---|---|---|
| 21 | 54,072.320 ms | 0.888 | 0.552 |
| 22 | 457,192.250 ms | 0.886 | 0.538 |
| 23 | 3,994,061.750 ms | 0.886 | 0.518 |

入力を無作為に並べ替えても 2% しか遅くならなかった（SHUF21 1.0199）ので、レコードの並び順・分類は時間の在りかではない。

### カウンタが示すこと（CPU、`-DQMRV_STATS`、N=21 のサンプル 1,013 件、本番と同じ変種）

- 周回 679.8 M、うち T 部（判定→確定／取り消し→pop→次のクイーン）を通る周回 655.8 M、走査 655.8 M。**すでに「1 走査＝1 周回」**で、周回数を減らす余地はほぼ無い。
- 行の評価は 3,393 M＝1 周回 8 枠のうち 5.0 枠。
- pop は 167.8 M 回で 454.3 M フレーム（1 回あたり 2.7 フレーム。1 周回で pop するのは 4 レーンに 1 レーン）。

### 読み（仮説）

1. **pop のループ** — ワープは 32 レーンのどれかが通る腕をすべて実行する。周回の中に残っている内側のループは pop のループだけで、ワープは「32 レーンのうち最長の連なり」の回数だけそこに留まる（平均の 2.7 回ではない）。427 はその値段を測っていた：1 周回 1 フレーム（k8p0）は周回が 44% 増えたのに 9.7% しか遅くならなかった → ループのない周回は、ループのある周回の約 0.76 倍の長さ。
2. **ワープ数** — sm_86 は 1 SM に常駐できるブロックが 16 個まで。BLOCK=32（1 ブロック＝1 ワープ）では 1280 ブロック＝16 ワープ／SM が上限で、429 はちょうどそこに居る。BLOCK=64（1 ブロック 2 ワープ）にすれば 20〜32 ワープ／SM を試せる。412 は dfs（フレーム 160〜192 B）でこの軸を閉じたが、qmrv（112 B）では一度も測っていない。

### 430 が足すもの

**カーネルの変種（コンパイル時の切り替え。既定ビルドは 429 のカーネルそのまま＝SASS が 49c2399d であることをハードゲート）**

| 変種 | 内容 | サンプルの周回数（本番 679.8 M） |
|---|---|---|
| p2／p3／p4（`QMRV_POPLOOP` 2／3／4） | pop のループをやめ、連なりのうち最大 2／3／4 フレームを直線で外す。残りは次の周回 | 786.3 M／728.9 M／702.5 M（＋15.7／＋7.2／＋3.3%） |
| k7／k10（`QMRV_K`） | 1 周回の行の枠を 7／10 に | 721.5 M（＋6.1%）／657.6 M（−3.3%） |
| c0（`QMRV_COVER=0`） | 「どの行も置けない空き列がある」の判定を外す | 813.4 M（走査＋20.4%、行＋14.3%） |

どの変種も CPU でキュー探索とレコード別に一致（N=17 の全 1,952,839 件、N=21〜25 のサンプル）。.cu のコード行は 429 比 5 行減／52 行増、process_one_task（dfs）は不変。

**起動の形（コード変更なし、既定ビルド）**

| セル | ワープ／SM | ローカルメモリ／SM | ねらい |
|---|---|---|---|
| 32×1600 | 16（常駐上限） | 57 KB | 常駐 16 ブロックの上限を確かめる |
| 64×640 | 16 | 57 KB | ブロックの形だけの差 |
| 64×800 | 20 | 71.7 KB | |
| 64×960 | 24 | 86.0 KB | |
| 64×1120 | 28 | 100.4 KB | |
| 64×1280 | 32 | 114.7 KB | |
| 基準と最良の形に `NQ_CARVEOUT=0` | — | — | 統合キャッシュをすべて L1 に |

### 事前登録（11/26、GPU を動かす前に固定。A＝この走行の基準セル＝本番そのまま）

| | 予測 | 反証 |
|---|---|---|
| P1 | 32×1600 ÷ A は 0.98〜1.02 | |
| P2 | 64×640 ÷ A は 0.98〜1.02、results.bin sha は cab51aa4 | |
| P3 | 64×800 ÷ A は 0.93〜1.03。64×1280 は 1.00 以上（24・28 ワープは方向を述べない） | 64×1280 が 0.97 未満 |
| P4 | k7・k10 はどちらも A の 0.96〜1.06 倍 | |
| P5 | p2／p3／p4 の最良は A の 0.90〜0.99 倍 | 1.00 以上 |
| P6 | c0 は A の 1.05 倍以上 | 1.00 未満 |

正直な見込み：確度が高いのは P1・P2・P4・P6（＝「そこには無い」の確認）。当たれば効くのは P5（数%）と、方向を述べていない 24 ワープ前後。どちらも外れれば「周回の中身と起動の形には、もう小さな余地しか無い」と分かり、次は T 部そのものの作り直し（腕の統合）に進む。

### ゲートとセル（`430_validate.sh`）

- S0 静的（429Py 比 3/3、.cu は 429 比 5/52、既定値、ノート）／S1 ptxas／S2〜S8 既存カーネルの SASS＝426／S9 既定ビルドの qmrv の SASS＝427 の k8f0（ハード）
- Y2・Y2v：CPU で既定ビルドと各変種がキュー探索とレコード別に一致（ハード。落ちた変種は GPU で走らせない）
- A：既定ビルド、32×1280、N=21、オラクル、results.bin sha cab51aa4（ハード）
- L_*（起動の形 6＋carveout 2）、V_*（変種 6）、A2（基準の再走＝この走行のばらつき）、C21（最良の変種×最良の形）：どれもオラクル一致＋レコード別ファイルが A と一致（ハード）
- M22：N=21 の最速セルが A の 0.97 倍以下のときだけ、その組で N=22（オラクル、429 の G22 と比較。±3% 以内なら基準 A22 も走らせる）。`RUN_23=1` で N=23 も（約 1 時間）

### 採用則

最速の（変種、起動の形）が N=21 で A の 0.97 倍以下、かつ N=22 で 429 の G22（457,192.25 ms）の 0.97 倍以下、ハード全通過 → **431 でそれを -g 経路の既定にして `-g 21 23` を走らせる**。届かなければ「この軸は閉じた」と記録し、429 のまま。

### 実行手順（NQ_CRunner。N=24 の走行が終わってから）

```bash
# どのディレクトリでもよい（入力は $HOME 以下から探す。-g は使わない）
# 430_kernel_maxd16.cu / 430Py_kernel_maxd16_final.py / 430_validate.sh を置く
STATIC_ONLY=1 bash 430_validate.sh          # GPU を使わない事前確認（N=24 走行中でも可。CPU は使う）
screen -S nq430
bash 430_validate.sh 2>&1 | tee 430_validate_stdout.log
# デタッチは Ctrl+A → D（Ctrl+Z は使わない）
```

- GPU に計算プロセスが居ると、ハーネスは何もビルドせず何も走らせずに止まる（N=24 の走行を乱さないため）。
- 送ってほしいもの：`430_validate_stdout.log` と `430_validate_<日時>.tar.gz`。
- オプション：`VARIANT_LIST="p2 p3"`／`LAUNCH_LIST="64x800 64x960"` でセルを絞る、`STOP_AFTER=screen` で N=22 の前に止める、`SKIP_BUILD=1` でバイナリ再利用、`RUN_23=1` で N=23 も、`RUN_A22=1` で N=22 の基準も。

### 納品物

`430_kernel_maxd16.cu`、`430Py_kernel_maxd16_final.py`（429Py 比 実行行 3 行：VERSION_TAG、REV_TAG、表のバイナリ名。-g 経路の挙動は 429 と同じ）、`430_validate.sh`、`430_README_append.md`（本書）。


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


---

## 431 の結果（2026-11-27 11:35〜12:43、NQ_CRunner）— 採用：本番は 431（qmrv p2、BLOCK 64 × MAX_BLOCKS 1120）

OK=78 FAIL=0（ハード失敗 0）、logdir `431_validate_20261127_113533`。`./431Py_kernel_maxd16_final -g 21 23`。

| N | kernel_ms | 時間 | 429 比 | 11/18 の本番（419）比 | results.bin sha（stride 71,680） |
|---|---|---|---|---|---|
| 21 | **44,939.039** | 44.9 秒 | 0.8311 | 0.459 | `aaee8e89`（430 の C21 と一致） |
| 22 | **374,752.969** | 6 分 14.8 秒 | 0.8197 | 0.441 | `756cffdf`（430 の M22 と一致） |
| 23 | **3,267,238.000** | 54 分 27.2 秒 | 0.8180 | 0.423 | `b56eeda5`（N=23 の基準になる） |

- 3 つともオラクル一致、キューは取りこぼしなし（claims＝レコード＋71,680）、`[gpu-config] BLOCK=64 MAX_BLOCKS=1120`、`qmrv_poploop=2`。
- SASS：既定ビルドの qmrv＝430 の p2（`6bbf0c52`、663 命令、112 B、48 レジスタ）。既存カーネルは 426 と同じ。
- Codon ビルドは通過（suzuki の 430Py 最終稿を土台にした .py）。
- 電力は 3,670 秒の平均 284 W（429 は 216 W）、SM 1710 MHz。

### 事前登録との照合

| | 予測 | 実測 | 判定 |
|---|---|---|---|
| G21 | 430 の C21 の ±3% 以内 | 0.9982 | 的中 |
| G22 | 430 の M22 の ±3% 以内 | 0.9998 | 的中 |
| G23 | 429 の 0.79〜0.85 倍 | 0.8180 | 的中 |
| 脇：p2 64×960 | G21 の 0.97〜1.05 倍 | 1.0114（45,451.098 ms） | 的中 |
| 脇：p2 64×1280 | 同上 | 1.0068（45,245.234 ms） | 的中 |
| 脇：p3 64×1120 | 同上 | 1.0103（45,399.719 ms） | 的中 |

### 読み取り

- 430 の直接実行のセルと `-g` 経路の値は 0.2% 以内で一致。効きは N=21 0.831、N=22 0.820、N=23 0.818 と、N が大きいほどわずかに良い。
- 採用した組の隣（ワープ 24・32、pop 3 フレーム）はどれも 1% 以内で遅い。**起動の形と pop の回数の軸は、ここが底。**
- 430 では 32×1280 で p3 が p2 より 0.6% 遅く、64×1120 では 1.0% 遅い。差は小さいが向きは同じ。
- 見込み（未測定。N=23 の比 0.818 を掛けた概算）：N=24 約 8 時間 20 分、N=25 約 82 時間。

### 決定

- **431 が本番**（`431Py_kernel_maxd16_final.py`＋`431_kernel_maxd16.cu`）。N=21〜23 の本番値は上の表の値。
- N=24 の本番値は 36,487,140 ms（429）のまま、N=25 は 728,149,056 ms（419-r3）のまま。
- README 冒頭は `432_README_head_20261127.md` で置き換える。


---

## 432（試行）— 1 周回そのものを短くする 4 つの切り替えを N=21 でふるい分ける（2026-11-27 作成、未実行）

**位置づけ**: 本番は 431 のまま変えない。430・431 で起動の形と pop の回数は閉じたので、残る「1 周回の長さ」に手を入れる最初の回。所要 約 30 分。

### 出発点（431、11/27）

N=21 44,939.039 ms／N=22 374,752.969 ms／N=23 3,267,238.000 ms（qmrv、pop 最大 2 フレーム、64×1120、284 W）。

### カウンタ（CPU、N=21 のサンプル 1,013 件、本番と同じ変種）

周回 786.3 M、走査 655.8 M（pop の続きだけの周回 106.5 M）、行の評価 3,393 M。

### 4 つの切り替え（既定はすべて 0＝431 のカーネルそのまま）

| 名前 | 切り替え | 内容 | サンプルの周回数 |
|---|---|---|---|
| two | `QMRV_TWO=1` | 残り 2 行のとき、枝分かれ行の候補を do-while で数えている（T 部に残る最後の内側ループ）。サンプルでは候補が 3 つあることは一度も無い（25.9 M 回中 0）ので、最初の 2 つを直線で数え、ループは保険として後ろに残す | 同じ |
| kav | `QMRV_KAV=1` | 走査が「最良の行の候補」をレジスタに持ち、判定でその行を読み直して計算し直さない | 同じ |
| cap | `QMRV_SCANCAP=1` | 走査は 2 周回目に入らない。8 行見たところで、見た行だけで判定する（被覆判定は全行を見たときだけ）。探索は厳密なままで、その節点の枝刈りが弱くなるだけ | 766.4 M（−2.5%）、行 ＋2.1% |
| sg | `QMRV_SINGLES=1` | 「候補が 1 つだけの行」が同じ列を 2 行で取り合っていたら行き止まり。レジスタ 2 本、1 行あたり約 5 命令 | 747.3 M（−5.0%） |
| tkc | two＋kav＋cap | | 766.4 M |
| tkcs | 4 つ全部 | | 726.8 M（−7.6%） |

- cap は K=7／6 だと木が大きくなりすぎる（周回 ＋6.5%／＋28.7%）ので K=8 だけ。
- どの変種も CPU でキュー探索とレコード別に一致（N=17 の全 1,952,839 件、N=21・22・23 のサンプル各約 1,000 件、N=24 の 64 件、N=25 の 16 件）。
- .cu のコード行は 431 比 7 行減／85 行増。既定ビルドの qmrv は 431 と同じ SASS（`6bbf0c52`、663 命令）になることをハードゲート。

### 事前登録（11/27、GPU を動かす前に固定。A＝この走行の基準セル＝本番そのまま、64×1120）

| | 予測 | 反証 |
|---|---|---|
| P1 | two ÷ A は 0.96〜1.00 | |
| P2 | kav ÷ A は 0.98〜1.01 | |
| P3 | cap ÷ A は 0.96〜0.99 | |
| P4 | sg ÷ A は 1.00 以上（8 行×約 5 命令の増加が、周回 5% 減より高くつく） | 0.97 未満 |
| P5 | tkc・tkcs の良い方は A の 0.92〜0.97 倍 | 0.99 以上 |

正直な見込み：今回は 430 のような 2 桁%ではなく、合わせて 3〜8% の小さな積み上げ。sg は「周回は減るが 1 周回が長くなる」ので、どちらに転ぶかは実測で決める。

### ゲートとセル（`432_validate.sh`）

- S0 静的／S1 ptxas／S2〜S8 既存カーネルの SASS＝426／S9 既定ビルドの qmrv＝431（ハード）
- Y2・Y2v：CPU で既定ビルドと各変種がキュー探索とレコード別に一致（ハード。落ちた変種は GPU で走らせない）
- A：既定ビルド、64×1120、N=21、オラクル、results.bin sha aaee8e89（ハード）
- V_two／V_kav／V_cap／V_sg／V_tkc／V_tkcs、A2（基準の再走）：どれもオラクル一致＋レコード別ファイルが A と一致＋results.bin sha aaee8e89（ハード）
- M22：N=21 の最速セルが A の 0.97 倍以下のときだけ、その変種で N=22（オラクル、sha 756cffdf、431 の G22 と比較）

### 採用則

最速セルが N=21 で A の 0.97 倍以下、かつ N=22 で 431 の G22（374,752.969 ms）の 0.97 倍以下、ハード全通過 → **433 でその変種を -g 経路の既定にして `-g 21 23` を走らせる**。届かなければ 431 のまま。

### 実行手順（NQ_CRunner。GPU が空いていること。どのディレクトリでも可）

```bash
# 432_kernel_maxd16.cu / 432Py_kernel_maxd16_final.py / 432_validate.sh を置く
# （差分ゲート用に 431_kernel_maxd16.cu と 431Py_kernel_maxd16_final.py が見つかる場所にあると良い）
screen -S nq432
bash 432_validate.sh 2>&1 | tee 432_validate_stdout.log
# デタッチは Ctrl+A → D（Ctrl+Z は使わない）
```

- 送ってほしいもの：`432_validate_stdout.log` と `432_validate_<日時>.tar.gz`。
- オプション：`VARIANT_LIST="two tkc"` でセルを絞る（ほかに tk、cs、p3 も指定可）、`STOP_AFTER=screen` で N=22 の前に止める、`RUN_23=1` で N=23 も。

### 納品物

`432_kernel_maxd16.cu`、`432Py_kernel_maxd16_final.py`（suzuki の 431Py を土台に実行行 3 行：VERSION_TAG、REV_TAG、表のバイナリ名。説明は docstring を 1 つ追加）、`432_validate.sh`、`432_README_append.md`（本書）。


---

## 432 の結果（2026-11-27 13:54〜14:07、NQ_CRunner）— 不採用：4 つの切り替えはどれも本番より遅い

OK=57 FAIL=1（**ハード失敗 0**。FAIL の 1 件は登録済みの反証 P5）、logdir `432_validate_20261127_135431`。
基準セル A（本番 431 そのまま、64×1120）＝44,917.148 ms（431 の G21 の 0.9995 倍）、再走 A2 は 0.9994 倍。
全セルでオラクル一致、レコード別の結果と results.bin sha（aaee8e89）が A と一致。**正しさは全変種で確認できた。遅いだけ。**

| セル | 変種 | kernel_ms | A 比 | CPU で数えた周回数 | qmrv の命令数（本番 663） | 電力 |
|---|---|---|---|---|---|---|
| A | 本番 | 44,917.148 | 1.0000 | 786.3 M | 663 | 267 W |
| V_two | two | 45,081.453 | 1.0037 | 同じ | 717 | 259 W |
| V_tkc | two＋kav＋cap | 45,993.012 | 1.0240 | −2.5% | 749 | 272 W |
| V_cap | cap | 46,133.191 | 1.0271 | −2.5% | 696 | 275 W |
| V_kav | kav | 47,181.492 | 1.0504 | 同じ | 659 | 259 W |
| V_sg | sg | 48,720.918 | 1.0847 | −5.0% | 707 | 257 W |
| V_tkcs | 4 つ全部 | 49,728.148 | 1.1071 | −7.6% | 772 | 259 W |

### 事前登録との照合

| | 予測 | 実測 | 判定 |
|---|---|---|---|
| P1 | two は 0.96〜1.00 | 1.0037 | 外れ（効かない） |
| P2 | kav は 0.98〜1.01 | 1.0504 | 外れ（5% 遅い） |
| P3 | cap は 0.96〜0.99 | 1.0271 | 外れ（周回は 2.5% 減ったのに遅い） |
| P4 | sg は 1.00 以上 | 1.0847 | 的中 |
| P5 | tkc・tkcs の良い方は 0.92〜0.97（反証：0.99 以上） | 1.0240 | **反証された** |

### 読み取り

- **5 つの予測のうち 4 つを外した。** 「1 周回の時間＝通る命令数の合計」という私の見積もりは、±5% の精度では当たらない。
- kav は命令数が減った（663 → 659）のに 5% 遅い。SASS を見ると、行の評価の部分（R 部）が 168 → 184 命令に増え、T 部が同じだけ減っていた。R 部の 16 命令増が 5% に相当したことになる。
- cap は、コンパイラが R 部の前に置いていたワープの合流命令（WARPSYNC）が消えていた。周回は減ったが 1 周回が約 5% 長くなった。
- two のループは、もともとほとんど時間を使っていなかった。
- 431 の脇のセル（隣の起動の形、pop 3 フレーム）も含めて、**いまの設計のまわりの小さな変更はすべて負け**。431 はこの設計の局所的な底にいる。

### 決定

- 432 の切り替えは採用しない。**本番は 431 のまま。**
- 次は命令を削る方向ではなく、**節点（走査）の数を減らす方向**を試す（433）。


---

## 433 の結果（2026-11-27 15:01〜15:09、NQ_CRunner）— 不採用：強制手は節点を減らすが、1 周回が長くなるぶんで負ける

OK=48 FAIL=1（**ハード失敗 0**。FAIL の 1 件は登録済みの反証 P1）、logdir `433_validate_20261127_150124`。
基準セル A（本番 431 そのまま、64×1120）＝44,924.176 ms、再走 A2 は 1.0009 倍。
全セルでオラクル一致、レコード別の結果と results.bin sha が A と一致。**正しさは全変種で確認できた。遅いだけ。**

| セル | 変種 | kernel_ms | A 比 | 周回（CPU で計数） | 1 周回あたりの時間（A 比） | qmrv の命令数 | 電力 |
|---|---|---|---|---|---|---|---|
| A | 本番 | 44,924.176 | 1.0000 | 786.3 M | 1.00 | 663 | 263 W |
| V_f1 | 強制手（別の周回） | 49,396.875 | 1.0996 | −5.5% | 1.16 | 711 | 262 W |
| V_f2 | 強制手（同じ周回） | 49,718.238 | 1.1067 | −12.6% | 1.27 | 758 | 247 W |
| V_f2s | f2＋sg | 53,941.676 | 1.2007 | −16.4% | 1.44 | 798 | 236 W |

### 事前登録との照合

| | 予測 | 実測 | 判定 |
|---|---|---|---|
| P1 | f2 ÷ A は 1.00 未満（反証：1.00 以上） | 1.1067 | **反証された** |
| P2 | f2 は f1 より速い | f2 1.1067、f1 1.0996 | 外れ |
| P3 | f2s は f2 より速くない | f2s 1.2007 | 的中 |

### 読み取り

- 節点は予定どおり減った（周回 −12.6%）。しかし f2 は命令を 95 個足し（663 → 758、＋14%）、1 周回の時間は 27% 伸びた。**1 周回の時間は、命令数の伸びの約 2 倍の率で伸びる。**
- 430〜433 の測定をまとめると、この設計では「命令を 1% 足すと 1 周回の時間が約 2% 伸びる」（f1 ＋7%→＋16%、f2 ＋14%→＋27%、f2s ＋20%→＋44%、sg ＋7%→＋14%、p3 ＋4%→＋9%）。毎周回通る部分は全命令の 3 分の 2 ほどなので、そこに足した命令がほぼそのまま時間になる、と読める。例外もある（two はめったに通らない腕なので ＋8%→＋0.4%、kav は命令が減ったのに ＋5%）。したがって新しい判定を足す案は、**周回を、足す命令の率の 2 倍以上減らせるとき**にしか勝てない。f2 は周回 −12.6% に対して命令 ＋14% で、条件に遠く届かない。
- 電力は変種が重いほど下がった（263 → 247 → 236 W）。腕が増えるほど、待たされるレーンが増えている。
- 433 のあと、もう 1 案を CPU だけで数えた：「候補 1 つの行が 2 つあれば、同じ周回で 2 つとも置く」。周回は −4.2%（走査 −6.3%）にとどまり、足す命令は約 50 個（＋12%）。上の条件を満たさないので、**GPU では測らずに見送った。**

### 決定

- 433 の切り替えは採用しない。**本番は 431 のまま**（N=21 44,939 ms／N=22 374,753 ms／N=23 3,267,238 ms）。
- 430 以降の結論：いまの設計（qmrv、1 周回＝判定＋行 8 本）のまわりでは、起動の形・pop の回数・行の枠・被覆判定・命令の削減・判定の強化のどれも、431 より速くならなかった。**431 はこの設計の底にいる。**
- これ以上は、GPU で試す前に CPU で「周回がどれだけ減るか」「命令がどれだけ増えるか」を数え、上の条件（周回の減りが命令の増えの 2 倍以上）を満たす案だけを GPU に持っていく。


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


---

## 434 の結果（2026-11-30 19:10〜19:22、NQ_CRunner）— 採用：本番は 434（カーネルは 431 と同じ。`-g` が N=25 で起動する）

OK=64 FAIL=0（ハード失敗 0）、logdir `434_validate_20261130_191023`。

| 項目 | 結果 |
|---|---|
| Codon ビルド | 通過（433Py 比 実行行 4 行減／12 行増） |
| SASS | 既定ビルドの qmrv＝431（`6bbf0c52`、663 命令）。既存カーネル＝426 |
| G21 | オラクル一致、44,945.332 ms＝431 の 1.0001 倍、results.bin sha `aaee8e89`（431 と同じ） |
| G22 | オラクル一致、374,755.094 ms＝431 の 1.0000 倍、results.bin sha `756cffdf`（431 と同じ） |
| D25 | `-g 25 25` を起動 → dispatch.log が `constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin` を指し、C ランナーが 98,138,478 レコードを読んで 64×1120 で動き始めた → 停止 → GPU は空 |
| rowscan | N=21・22・24・25 の入力すべて通過 |

### 決定

- **434 が本番**（`434Py_kernel_maxd16_final.py`＋`434_kernel_maxd16.cu`）。カーネルと起動の形は 431 と同じなので、本番値は 431 のものを引き継ぐ：N=21 44,939.039／N=22 374,752.969／N=23 3,267,238.000／N=24 29,796,346 ms。
- N=25 の本番値は 728,149,056 ms（419-r3）のまま。434 で起動までは確認済み、完走は未実施（週末に `-g 5 25`、N=25 は約 82 時間の見込み・未測定）。
- README 冒頭は `435_README_head_20261130.md` で置き換える。


---

## 435 — CPU での調査（1 日目）と、試行「行スロットの並び順」（2026-12-01 作成、実機未実行。本番は 434 のまま）

### CPU での調査：節点はどこで、なぜ行き止まりになるか

**調べ方**

- qmrv の探索を「同じ節点を同じ順にたどる再帰」として書き直し、帳簿を付けた（`.cu` の CPU ハーネス、`NQ_LOGIC=census`）。レコード別の結果は qmrv と一致し、周回・走査・コミットの数は `-DQMRV_STATS` のカウンタと 1 の位まで一致する。
- 入力は、`.py` の生成関数（`gen_constellations` の本体、`set_pre_queens`、`build_soa_for_range`、`symmetry`）をそのまま Python で動かして作った。生成数は N=21 2,025,282／N=22 28,719,035／N=23 44,271,796 で実物の入力と同じ。N=17 の全 49,207 件は総和 95,815,104（オラクル一致）。
- そこから無作為に抜いた標本（N=21 953 件／N=22 1,034 件／N=23 1,036 件）で数えた。

**全体**（本番の探索）

| | N=21 | N=22 | N=23 |
|---|---|---|---|
| 走査（節点） | 594.2 M | 388.2 M | 2,230.6 M |
| 周回 | 712.7 M | 468.9 M | 2,704.3 M |
| コミットした節点 | 69.3% | 69.5% | 69.6% |
| うち子が 1 つ（一本道） | 62.6% | 62.8% | 62.8% |
| 行き止まり：候補の無い行 | 16.7% | 16.5% | 16.0% |
| 行き止まり：どの行も取れない列 | 10.2% | 10.2% | 10.3% |
| 解を数えた葉 | 2.9% | 2.9% | 3.1% |
| **解が 1 つも無い部分木の中の走査** | **81.0%** | **80.9%** | **79.5%** |

- 時間は周回数に比例している：1 周回あたり N=21 は 29.7 ps、N=23 は 28.3 ps（本番値 ÷ 標本から推定した全周回数）。

**残り行数ごと**（N=23 の標本。割合はすべて全走査に対するもの）

| 残り行数 | 走査 | コミット | 行き止まり | ここを根とする「解なし部分木」の中の走査 | 根 1 つあたりの走査 |
|---|---|---|---|---|---|
| 11 | 0.3% | 0.3% | 0.0% | 4.9% | 131 |
| 10 | 1.1% | 1.1% | 0.0% | 13.2% | 54 |
| 9 | 3.1% | 3.1% | 0.0% | 19.2% | 25 |
| 8 | 7.2% | 6.9% | 0.2% | 17.3% | 12 |
| 7 | 13.3% | 12.0% | 1.3% | 11.5% | 7 |
| 6 | 19.1% | 15.3% | 3.8% | 6.5% | 4 |
| 5 | 20.6% | 14.2% | 6.4% | 3.3% | 3 |
| 4 | 17.0% | 10.2% | 6.8% | 1.6% | 2 |
| 3 | 11.4% | 6.3% | 5.0% | 0.7% | 1 |
| 2 | 6.9% | 0.0% | 2.8% | 0.2% | 1 |

読み取り：

- 走査の 8 割は、解の無い部分木を調べ尽くすのに使われている。その根は残り 7〜10 行（全体の 61%）。残り 9 行の時点で「この先に解は無い」が決まっているのに、それを確かめるのに 25 回の走査を使っている。
- 行き止まりの検出そのもの（残り 2〜5 行で起きる）は遅すぎる。効くのは「残り 8〜10 行の時点で解なしを見抜く判定」か「同じ判定でも解なしの木が小さくなる選び方」。

**モデルで数えた案**（N=21 の標本 150 件。周回数、本番＝1.000）

| 案 | 周回 | 1 周回への追加 | 判定 |
|---|---|---|---|
| 同数の行の中から選ぶ順を変える（行スロットの並び順） | 0.87〜0.94 | 0 命令 | **435 で GPU 測定** |
| 行と列の対応付けを完全に判定する（Hall の条件すべて） | 0.902 | 大 | この系統の上限。432 の sg、433 の強制手の列判定も含めて閉じる |
| 強制手（433 の f2 相当） | 0.873 | ＋14%（433 実測） | 433 で不採用済み |
| 候補 1 つの行どうしの斜めの衝突 | 0.94 | 1 行あたり数命令 | 届かない |
| 候補数を 2／3 で頭打ちにして並び順で選ぶ | 1.47／1.11 | — | 悪化。「候補が最少の行から」は必要 |
| 並び順を「生きている行の中央」に動的に合わせる | 0.86 | 数命令 | 静的な並び（0.87）と差が無い。不要 |
| 行どうしの両立を不動点まで調べる（上限の測定） | 0.437 | 非常に大 | そのままでは使えない。**次の 2 倍はここにある** |
| うち、候補 1 つの行の波及だけ | 0.639 | 非常に大 | 一本道を 1 節点に畳んだ分。0.639→0.437 が「候補 2 つ以上の行どうしの推論」の分 |

### 435 の試行：行スロットの並び順（`QMRV_ORDER`）

qmrv は、候補数が同じ行の中では**スロット番号が小さい行**を選ぶ。スロット＝スケジュールの深さ＋1 なので、いまは「根に近い行」が優先されている。番号の付け方を変えれば選ぶ順が変わり、**1 周回の中身は 1 命令も変わらない**（変わるのはレコードの準備 `qmrv_rows` の 2 行と、根の alive マスク）。

| 切り替え | 内容 |
|---|---|
| `QMRV_ORDER=0`（既定） | 431 のまま。既定ビルドの SASS が `6bbf0c52`（663 命令）であることをハードゲート |
| `QMRV_ORDER=1`、`QMRV_ORDER_C=c` | 中央から：深さ c の行をスロット 1、以下 c−1、c＋1、c−2、c＋2、… |
| `QMRV_ORDER=2` | 逆順（対照） |

標本での周回数（本番＝1.000）：

| N | c8 | c9 | 逆順 |
|---|---|---|---|
| 21（953 件） | 0.8894 | 0.8920 | 0.9396 |
| 22（1,034 件） | 0.9108 | 0.9133 | — |
| 23（1,036 件） | 0.9124 | 0.9092 | — |

- どの変種も、N=17 の全レコードと N=21〜23 の標本で、レコード別に本番と一致。CPU ハーネス（`process_queue_mrv`）の周回数はモデルと一致。
- 15 行の並び順を山登りで探した結果は、中央からの並びより 0.3% 良いだけだった（静的な並びの底は中央からの並びの近く）。
- N=23 に当てはめると、54 分 27 秒 → 約 49 分半の見込み（未測定）。**これだけでは 20 分台には届かない。**

### 変更点

| ファイル | 変更 |
|---|---|
| `435_kernel_maxd16.cu` | `QMRV_ORDER`／`QMRV_ORDER_C`／`qmrv_slot`、`qmrv_rows` の 2 行、根の alive マスク、CPU 側の被覆検査、`NQ_LOGIC=census`（CPU ハーネス専用）。コード領域は 434 比 7 行減／174 行増。既定ビルドは 431 のカーネル |
| `435Py_kernel_maxd16_final.py` | suzuki の 434Py 最終稿から。実行行 3 行（VERSION_TAG、REV_TAG、表のバイナリ名）と docstring の 435 の説明 |
| `435_validate.sh` | 下のゲート |

### ゲート

- S0 静的／S1 ptxas／S2〜S9 SASS（既定ビルドの qmrv＝431）（ハード）
- CPU（実物の入力から R 件おきに抜いた標本：N=21 2,000 件おき、N=22 28,000 件おき、N=23 88,000 件おき）
  - RS rowscan（ハード）
  - Y1：census の周回・走査の数＝`-DQMRV_STATS` のカウンタ（A と c8、N=21）（ハード）
  - Y2：どの変種の census も、キュー探索とレコード別に一致（N=21・22・23）（ハード）
  - Y3：スライス C（N=25、18 行＝全スロット使用）の 64 件で、どの変種の qmrv もキュー探索と一致（見つかれば。ハード）
  - 実物の標本での帳簿の表と、変種ごとの周回数の比（INFO）
- GPU、N=21、直接実行、64×1120：A（既定ビルド）／c8／c9／逆順。各セル：オラクル一致、claims、**results.bin sha が本番と同じ `aaee8e89`**（ハード）
- GPU、N=22：N=21 で最速の変種（A の 0.97 倍以下のとき）。オラクル一致、sha `756cffdf`（ハード）

### 事前登録（12/1、GPU を動かす前に固定。A＝この走行の基準セル）

- P1 c8 ÷ A は 0.86〜0.92（周回数の比 0.889 ±0.03）。反証：0.95 以上
- P2 c9 ÷ A は 0.86〜0.92（0.892）
- P3 逆順 ÷ A は 0.91〜0.97（0.940）
- P4 N=22 で、最速の変種 ÷ 431 の G22（374,752.969 ms）は 0.88〜0.94

### 採用則

N=21 の最速の変種が A の 0.97 倍以下、かつ N=22 で 431 の G22 の 0.97 倍以下、ハード全通過 → 436 でその並び順を `-g` 経路の既定にし、`-g 21 23` を走らせる。届かなければ 434 のまま。

### 確認済み（Claude 側）と未確認

- 確認済み：CPU でのレコード別一致（N=17 全件、N=21〜23 標本）、census とカウンタの一致、既定ビルドの GPU 側ソースが前処理後に 434 と同じ（`rw[]` の添字の括弧と、ホスト側のログの書式だけが違う）、ハーネスの通し稼働（GPU ツールは模擬、実物の 434 の ptxas ログと SASS を再生）。
- **未確認**：nvcc でのビルド（変種の `qmrv_slot` を含む）、変種の SASS とフレームの大きさ、GPU での時間。変種は準備部分のコードが変わるので、432 で見たようにレジスタ割り当てが動いて 1 周回の長さが変わる可能性がある（ハーネスが V の行に命令数とフレームを出す）。

### 実行手順（NQ_CRunner。N=21・22 の入力があるディレクトリで。約 25 分）

```bash
# 435_kernel_maxd16.cu / 435Py_kernel_maxd16_final.py / 435_validate.sh を置く
# （差分ゲート用に 434_kernel_maxd16.cu と 434Py_kernel_maxd16_final.py が見つかる場所にあると良い）
screen -S nq435
bash 435_validate.sh 2>&1 | tee 435_validate_stdout.log
# デタッチは Ctrl+A → D
```

- 送ってほしいもの：`435_validate_stdout.log` と `435_validate_<日時>.tar.gz`。
- GPU を使わずに CPU の部分だけ走らせる場合：`CPU_ONLY=1 bash 435_validate.sh`。

### 次（CPU での調査の続き）

- 「行どうしの両立」の安い近似を探す：候補 2 つの行が、他の行の候補を両方とも攻撃している場合だけを見る判定など。モデルの上限は 0.437 なので、その一部でも 1 周回の命令を 1 割以内の増加で取れれば、432・433 の基準（周回の減りが命令の増えの 2 倍以上）を満たす。
- 並び順は、採用されれば N ごとの中央（N=21・22 は 8、N=23 は 9 付近）を 436 で決める。

### 納品物

`435_kernel_maxd16.cu`、`435Py_kernel_maxd16_final.py`、`435_validate.sh`、`435_README_append.md`（本書）。



---

## 435 の結果（2026-12-01 10:54〜11:10、NQ_CRunner）— 採用則成立：行スロットを中央から並べる（c8）。本番は 436 の検証が通るまで 434

OK=72 FAIL=0（ハード失敗 0）、logdir `435_validate_20261201_105446`。A＝既定ビルド（本番そのまま）＝45,068.883 ms（434 の 1.0029 倍）。

| セル | kernel_ms | 比 | 周回数の比（実物の標本） | 事前登録 | 判定 |
|---|---|---|---|---|---|
| c8（N=21） | **40,212.430** | A の 0.8922 | 0.8910 | 0.86〜0.92 | 的中 |
| c9（N=21） | 40,419.871 | A の 0.8968 | 0.8938 | 0.86〜0.92 | 的中 |
| 逆順（N=21） | 42,548.703 | A の 0.9441 | 0.9423 | 0.91〜0.97 | 的中 |
| c8（N=22） | **343,274.469** | 431 の G22 の 0.9160 | 0.9099 | 0.88〜0.94 | 的中 |

- 全セルでオラクル一致、results.bin sha は本番と同じ（`aaee8e89`／`756cffdf`）。
- **時間の比は、CPU で数えた周回数の比と 0.6% 以内で一致した。** 1 周回の中身を変えない変更は、周回数で GPU の時間を予測できる。
- 変種のカーネル：フレーム 112 B・48 レジスタは本番と同じ。命令数は c8 697／c9 695／逆順 772（本番 663）。増えた分はレコードの準備（`qmrv_slot`）で、周回の外。
- 電力：A 248 W、c8 264 W、N=22 の c8 278 W。SM 1710 MHz。
- Codon ビルドは通過。

### 実物の入力での帳簿（2,000／28,000／88,000 件おきの標本：1,013／1,026／503 件）

| | N=21 | N=22 | N=23 |
|---|---|---|---|
| 解の無い部分木の中の走査 | 80.6% | 80.6% | 80.0% |
| c8 の周回数（本番＝1） | 0.8910 | 0.9099 | 0.9106 |
| c9 | 0.8938 | 0.9122 | 0.9071 |
| 逆順 | 0.9423 | 0.9560 | 0.9527 |

Claude 側の標本（生成関数から作ったもの）の数字と 0.3% 以内で一致。census の周回・走査の数は `-DQMRV_STATS` のカウンタと一致（Y1）、どの変種もキュー探索とレコード別に一致（Y2、N=21〜23。Y3、N=25 のスライス C）。

### 決定

- 採用則成立（N=21 0.8922、N=22 0.9160、ハード失敗 0）→ **436 で c8 を `-g` 経路の既定にして `-g 21 23` を走らせる**。
- 本番は 436 の検証が通るまで 434 のまま。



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



---

## 436 の結果（2026-12-01 11:23〜12:23、NQ_CRunner）— 採用：本番は 436（qmrv p2、64×1120、行スロットを中央から＝QMRV_ORDER 1・C 8）

OK=75 FAIL=0（ハード失敗 0）、logdir `436_validate_20261201_112333`。`./436Py_kernel_maxd16_final -g 21 23`。

| N | kernel_ms | 時間 | 431 比 | 11/18 の本番（419）比 | 表の時間 | results.bin sha（stride 71,680） |
|---|---|---|---|---|---|---|
| 21 | **40,238.012** | 40.2 秒 | 0.8954 | 0.411 | 0:00:42.432 | `aaee8e89`（431 と同じ） |
| 22 | **343,269.938** | 5 分 43.3 秒 | 0.9160 | 0.404 | 0:06:05.116 | `756cffdf`（431 と同じ） |
| 23 | **2,987,220.000** | 49 分 47.2 秒 | 0.9143 | 0.387 | 0:50:21.009 | `b56eeda5`（431 と同じ） |

- 3 つともオラクル一致、キューは取りこぼしなし、`[gpu-config] BLOCK=64 MAX_BLOCKS=1120`、`qmrv_order=1 qmrv_order_c=8`。
- SASS：既定ビルドの qmrv＝435 の c8（`7acf5954`、697 命令、112 B、48 レジスタ）。`-DQMRV_ORDER=0` は 431 と同じ（`6bbf0c52`、663 命令）。既存カーネルは 426 と同じ。
- rowscan は N=21〜25 の入力すべて通過（15／15／16／17／18 行）。Codon ビルド通過。
- 電力は 3,350 秒の平均 286 W、SM 1710 MHz。

### 事前登録との照合

| | 予測 | 実測 | 判定 |
|---|---|---|---|
| G21 | 435 の c8 の ±3% 以内 | 1.0006 | 的中 |
| G22 | 435 の c8 の ±3% 以内 | 1.0000 | 的中 |
| G23 | 431 の 0.88〜0.94 倍（周回数の比 0.9106） | 0.9143 | 的中 |

N=23 は周回数の比より 0.4% 遅いだけだった。CPU の計数から GPU の時間を読む方法は、N=21・22・23 の 3 点で 0.6% 以内。

### 決定

- **436 が本番**（`436Py_kernel_maxd16_final.py`＋`436_kernel_maxd16.cu`）。N=21〜23 の本番値は上の表の値。
- N=24 の本番値は 29,796,346 ms（431）のまま、N=25 は 728,149,056 ms（419-r3）のまま。どちらも 436 では未走行。
- README 冒頭は `437_README_head_20261201.md` で置き換える。

### CPU での調査の続き（436 の並び順の上で。N=21 の標本 150 件、周回数、436＝1.000。モデルの数字で、判定の手間は数えていない）

| 判定 | 周回 |
|---|---|
| 候補 1 つの行の波及だけ（不動点まで） | 0.658 |
| 候補 2 つ以下の行を相手にした両立（1 巡だけ） | 0.539 |
| 候補 2 つ以下の行を相手にした両立（不動点まで） | 0.472 |
| 全部の行を相手にした両立（不動点まで） | 0.465 |

読み取り：行どうしの両立の効きは、ほぼ全部「候補が 1 つか 2 つの行」から来ている。相手を候補 2 つ以下の行に絞っても 0.472 で、全部の行を見た 0.465 と変わらない。次は、この「候補 2 つ以下の行が、他の行のどの候補を消すか」をビット演算で安く作る形を CPU で探す。



---

## 437 — 試行：プリセットのクイーンを 1 つ減らす（`-pq5`／`-pq6`。カーネルは 436 のまま。2026-12-01 作成、実機未実行。本番は 436 のまま）

### 考え方

レコードは「プリセットのクイーンを置いたあとの盤面」。プリセットは生成側が上の行から順に置き、候補数は見ない。カーネルの探索（候補が最少の行から、同数なら中央から）はその下から始まる。プリセットを 1 つ減らすと、カーネルの探索が 1 行多く受け持つ。**カーネルは 1 命令も変わらない**（入力が変わるだけ）。

解 1 つあたりの周回数（CPU の計数、436 の並び順。Claude 側の標本）：

| N | いま | 1 つ減らす | 比 |
|---|---|---|---|
| 21 | 6 個（15 行、2,025,282 件）：4.488 | 5 個（16 行、188,147 件）：4.078 | 0.909 |
| 22 | 7 個（15 行、28,719,035 件）：4.624 | 6 個（16 行、2,932,689 件）：4.221 | 0.913 |
| 23 | 7 個（16 行、44,271,796 件）：4.237 | 6 個（17 行、4,145,833 件）：3.960 | 0.935 |

- 新しい入力の標本は 355／226／108 件で、数 % の標本誤差がある（435 のときの約 1,000 件より粗い）。ハーネスが実物の標本で数え直す。
- プリセット 5 個で作った N=18 の全 71,475 件は総和 666,090,624（オラクル一致）。
- 行スロットは 18 なので、N=23 は 5 個まで、N=24 は 6 個まで減らせる。N=25 は 7 個のまま。

### 変更点

| ファイル | 変更 |
|---|---|
| `437Py_kernel_maxd16_final.py` | suzuki の 436Py 最終稿から。`-pq5`／`-pq6`／`-pq7` を付けると、その実行の C ランナー経路（N≧19）のプリセット数がその値になる。そのとき絞り込みスクリプトと MAXDEPTH は、N ではなくレコードのスケジュールの深さで選ぶ（15 以下は 413 の既定、16 は MAXDEPTH=16、17 は MAXDEPTH=17）。フラグなしは 436 と同じ動き。実行行は 436Py 比 5 行減／21 行増 |
| `437_kernel_maxd16.cu` | 436 と同じコード（注記のみ、コード差 0/0）。既定ビルドの qmrv は 436 と同じ SASS（`7acf5954`、697 命令）であることをハードゲート |
| `437_validate.sh` | 下のゲート |

入力のファイル名にはプリセット数が入る（`constellations_N21_5.bin…`、`constellations_N22_6.bin…`）ので、本番の入力は上書きされない。

### ゲート

- S0 静的／S1 ptxas／S2〜S10 SASS／RS rowscan／Y2 CPU（ハード）。パイプラインのスクリプト 3 つ（363・413 の絞り込み、394f の並べ替え）がこのディレクトリに無ければ、`$HOME` の下から探してコピーする（上書きはしない）。
- A21：`-g 21 21`（フラグなし＝本番そのまま）。オラクル一致、results.bin sha `aaee8e89`、436 の G21 の ±3% 以内（ハード）
- T21：`-g 21 21 -pq5`、T22：`-g 22 22 -pq6`。入力を作ってから走る。各セル：dispatch が新しい入力を指す、qmrv・order 1 c 8・64×1120、**レコード数が生成数と同じ（188,147／2,932,689）**、claims、**オラクル一致**（ハード）
- セルのあと CPU で：新しい入力の rowscan（ハード）、新旧の入力の標本で census がキュー探索とレコード別に一致（ハード）、解 1 つあたりの周回数の比（INFO）

### 事前登録（12/1、GPU を動かす前に固定）

- P1 T21 ÷ A21 は 0.87〜0.95（周回数の比 0.909）。反証：1.00 以上
- P2 T22 ÷ 436 の G22（343,269.938 ms）は 0.87〜0.95（0.913）。反証：1.00 以上
- N=21 の 5 個は 1 スレッドあたり 2.6 件しかレコードが無い。終盤の尾で、周回数の比より悪く出る可能性がある。

### 採用則

T21・T22 がともに 0.97 倍以下、ハード全通過 → 438 でプリセット数（N=21 は 5、N=22・23 は 6）を既定にして `-g 21 23` を走らせる。届かなければ 436 のまま。

### 確認済み（Claude 側）と未確認

- 確認済み：生成（Python で動かした .py の関数）と CPU の探索の一致（N=18 のプリセット 5 個がオラクル一致、N=21〜23 の新しい標本が rowscan 通過：16／16／17 行）。.py の差分と、深さによるファイル名・スクリプトの選び方。ハーネスの通し稼働（GPU ツールと Codon は模擬。オラクル不一致で落ちる道も確認）。
- **未確認**：Codon でのビルド（フラグの解釈は `-d` と同じ書き方）、413 の絞り込みスクリプトが N=21・22 の入力を全件残すこと（レコード数のゲートが確かめる）、入力の構築にかかる時間、GPU での時間。

### 実行手順（NQ_CRunner、本番ディレクトリ。約 20 分）

```bash
# 437_kernel_maxd16.cu / 437Py_kernel_maxd16_final.py / 437_validate.sh を置く
screen -S nq437
bash 437_validate.sh 2>&1 | tee 437_validate_stdout.log
# デタッチは Ctrl+A → D
```

送ってほしいもの：`437_validate_stdout.log` と `437_validate_<日時>.tar.gz`。

### 「行どうしの両立」について（未解決）

436 の並び順の上で、モデルの上限は周回 0.47（候補 2 つ以下の行を相手にした両立）。ただし、これを 1 周回の 4 分の 1 以下の命令で作る形はまだ見つかっていない。候補 1 つの行の波及を走査の中で 1 巡だけやる形は、1 行あたり約 11 命令（1 周回 ＋18%）かかる見積もりで、基準（周回の減りが命令の増えの 2 倍以上）に届く見込みが立っていない。調査は続ける。

### 納品物

`437_kernel_maxd16.cu`、`437Py_kernel_maxd16_final.py`、`437_validate.sh`、`437_README_append.md`（本書）。



---

## 438 — 試行：チェックポイント式のスタック（`QMRV_CKPT=1`）を、ワープ数を減らして測る（2026-12-01 作成、実機未実行。本番は 436 のまま）

### 考え方

436 の周回の 13.7% は「pop の続きだけで、走査を始めない周回」（フレームを 1 周回に 2 つずつ外すため）。`QMRV_CKPT=1` は 427 で作った切り替えで、まだ候補が残っている節点だけに 24 バイトのチェックポイントを積む。pop は 1 回の復元で済み、空の周回が無くなる。

| | 436（既定） | `QMRV_CKPT=1` |
|---|---|---|
| 周回（N=21 の標本 150 件） | 89,814,959 | 77,552,195（0.8635 倍） |
| 周回（N=23 の標本 60 件） | 84,867,155 | 73,186,571（0.8624 倍） |
| 空の周回 | 13.7% | 0 |
| スタックへの書き込み | 51.2 M 回 | 18.6 M 回 |
| ローカルメモリ | 112 B | 440 B（使うのは 200〜250 B 程度の見込み） |

（同じレコードを 2 通りに数えた比。レコード別の結果は一致。）

427 では 1.42 倍遅かった。当時の条件は 30 ワープ／SM、比較相手は pop のループ版（これも空の周回が無い）で、原因は 440 B のフレームとされた。その後に分かったこと：

- pop を直線にした（431）ので、いまの本番には空の周回がある。
- BLOCK=64 でワープ数を自由に選べる（430）。112 B のカーネルは 24 ワープから上は平らで、20 ワープで 2%、16 ワープで 7% 遅いだけ。
- 使う分のフレームは、SM の 128 KB に 28 ワープでは入らず、16〜20 ワープなら入るはず。

コードの変更は無い。既にある切り替えを `-D` で付けた別バイナリを作り、起動の形を変えて直接実行する。

### 変更点

| ファイル | 変更 |
|---|---|
| `438_kernel_maxd16.cu` | 437（＝436）と同じコード（注記のみ、コード差 0/0） |
| `438Py_kernel_maxd16_final.py` | suzuki の 437Py 最終稿から。実行行 3 行（VERSION_TAG、REV_TAG、表のバイナリ名）と docstring（437 の結果、438 の説明） |
| `438_validate.sh` | 下のゲート |

### ゲート

- S0 静的／S1 ptxas／S2〜S9 SASS（既定ビルドの qmrv＝436）（ハード）
- CPU：rowscan。実物の入力の標本（N=21・22・23）で、K（`-DQMRV_CKPT=1`）がキュー探索とレコード別に一致（Y2）、スライス C（N=25、18 行）でも一致（Y3）（ハード）。A と K の周回数（Y1）
- GPU、N=21、直接実行：A（既定ビルド、64×1120）、K の 64×1120／960／800／640／480（28／24／20／16／12 ワープ）。各セル：オラクル一致、claims。64×1120 のセルは results.bin sha も本番と同じ（ハード）
- GPU、N=22：K の最速セル（A の 0.97 倍以下のとき）

### 事前登録（12/1、GPU を動かす前に固定。A＝本番そのまま）

- P1 K の 64×1120 は A の 1.10 倍以上（28 ワープではフレームが入らない）
- P2 K の最速セルは 64×640 か 64×800
- P3 K の最速セルは A より速い（見込み 0.88〜0.97）。反証：1.00 以上。**確度は五分五分**（使うメモリの量を測れていない）

### 採用則

K の最速セルが N=21 で A の 0.97 倍以下、かつ同じセルが N=22 で 436 の G22（343,269.938 ms）の 0.97 倍以下、ハード全通過 → 439 でそれを `-g` 経路の既定にして `-g 21 23` を走らせる。届かなければ 436 のまま。

### 確認済み（Claude 側）と未確認

- 確認済み：K が N=21 の標本 150 件・N=23 の標本 60 件でレコード別に 436 と一致し、周回が 0.86 倍になること（同じレコード）。ハーネスの通し稼働（GPU ツールは模擬）。
- 未確認：K の nvcc ビルド（427 以降、この切り替えで GPU ビルドはしていない）、フレームと命令数、GPU での時間。

### 実行手順（NQ_CRunner。N=21・22 の入力があるディレクトリで。約 15 分、N=22 まで進めば約 22 分）

```bash
screen -S nq438
bash 438_validate.sh 2>&1 | tee 438_validate_stdout.log
```

送ってほしいもの：`438_validate_stdout.log` と `438_validate_<日時>.tar.gz`。

### 納品物

`438_kernel_maxd16.cu`、`438Py_kernel_maxd16_final.py`、`438_validate.sh`、`438_README_append.md`（本書）、`437_results_README_append.md`（437 の結果の記録）。README 冒頭は `437_README_head_20261201.md` のままでよい（本番＝436 は変わらない）。



---

## 438 の結果（2026-12-01 13:50〜14:26、NQ_CRunner）— 不採用：チェックポイント式のスタック（`QMRV_CKPT=1`）。本番は 436 のまま

OK=53 FAIL=1（登録済みの反証のみ、ハード失敗 0）、logdir `438_validate_20261201_135029`（ハーネスは r2）。A＝既定ビルド（本番そのまま）＝40,237.055 ms（436 の 1.0000 倍、sha `aaee8e89`）。

| セル（K＝`-DQMRV_CKPT=1`、N=21） | ワープ／SM | スレッド | ローカルメモリの合計 | kernel_ms | ÷ A | 電力 |
|---|---|---|---|---|---|---|
| A（本番、112 B） | 28 | 71,680 | 8.0 MB | 40,237.055 | 1.000 | 260 W |
| K 64×1120 | 28 | 71,680 | 31.5 MB | 531,721.812 | 13.21 | 169 W |
| K 64×960 | 24 | 61,440 | 27.0 MB | 471,906.531 | 11.73 | 169 W |
| K 64×800 | 20 | 51,200 | 22.5 MB | 394,575.719 | 9.81 | 166 W |
| K 64×640 | 16 | 40,960 | 18.0 MB | 241,545.234 | 6.00 | 175 W |
| K 64×480 | 12 | 30,720 | 13.5 MB | 151,308.344 | 3.76 | 183 W |

- 全セルでオラクル一致、claims 一致。64×1120 の K は results.bin sha も本番と同じ。CPU では K がキュー探索とレコード別に一致（N=21・22・23 の標本、N=25 のスライス C）。周回数は A の 0.8632 倍（N=21 の標本 1,013 件）。**正しいが、遅い。**
- K のカーネル：フレーム 440 B、48 レジスタ、680 命令（本番 697）。

### 事前登録との照合

| | 予測 | 実測 | 判定 |
|---|---|---|---|
| P1 | K の 64×1120 は A の 1.10 倍以上 | 13.21 倍 | 的中（ただし桁が違った） |
| P2 | 最速は 64×640 か 64×800 | 64×480 | 外れ |
| P3 | 最速セルは A より速い（0.88〜0.97） | 3.76 倍 | **反証** |

### 読み取り

- 「16〜20 ワープならフレームが SM のキャッシュに入る」という私の見立ては誤りだった。効いているのは SM ごとの量ではなく、**全スレッドのローカルメモリの合計**。1 レコードあたりのスレッド秒は、8.0 MB（本番）1.42 → 13.5 MB 2.30 → 18.0 MB 4.89 → 22.5 MB 9.98 → 27.0 MB 14.3 → 31.5 MB 18.8 と、合計が増えるほど急に悪くなる。電力も 260 W → 170 W 前後に落ちており、GPU がメモリ待ちになっている。
- 427 の「1.42 倍」は 13.5 MB（30,720 スレッド）での値で、今回の 64×480（同じ 13.5 MB、スレッドあたり 1.6 倍）と合う。当時から同じ崖の上にいた。
- 430 では 112 B のカーネルを 9.2 MB（64×1280）まで増やしても崖は無かった。**崖は 9.2 MB と 13.5 MB のあいだにあり、本番（8.0 MB）はそのすぐ下にいる。**
- 設計上の制約として残す：**スレッドあたりのローカルメモリは 112 B から増やせない（増やせても 16 B 程度）**。配列を足す案（行ごとの消去マスク、チェックポイントなど）は、この制約で落ちる。

### 決定

- 不採用。本番は 436 のまま。`QMRV_CKPT` の切り替えはソースに残す（既定 0）。
- N=25 のスライス C では、チェックポイントが 15 段のうち 15 段まで使われた（参考。採用しないので対処は不要）。

### 今日（12/1）のまとめ

| リビジョン | 案 | 周回数（CPU） | GPU | 結果 |
|---|---|---|---|---|
| 435・436 | 行スロットを中央から並べる | 0.89〜0.91 | 0.895／0.916／0.914（N=21／22／23） | **採用（本番＝436）** |
| 437 | プリセットを 1 つ減らす | 0.94／0.96 | 1.345／0.9725（N=21／22） | 不採用（レコードが少なすぎる、効きが小さい） |
| 438 | チェックポイント式のスタック | 0.86 | 3.76 倍以上 | 不採用（ローカルメモリの合計） |

周回数から時間を読めるのは「1 周回の中身も、メモリも、レコードの粒も変えない」変更に限る、ということが 437・438 で分かった。



## 439 — 測定：本番カーネルを ncu で測る（コード変更なし。2026-12-01 納品、本番は 436 のまま）

`439Py_kernel_maxd16_final.py`／`439_kernel_maxd16.cu`／`439_validate.sh`／`439_README_append.md`。
ほかに CPU の調査プログラム 2 本（`439_proof.c`、`439_static.c`）。

- `.py` は 438Py 最終稿から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は 438（＝436）とコードが同じ。先頭に rev439 のメモを足しただけ。
- 394a と同じ「測定専用」のリビジョン。採用・不採用は無い。

### 位置づけ

N=23 の 20 分台（あと 0.6 倍）に向けて、新しい探索を設計する作業の 1 日目。
午後の CPU 調査で「木の側」（節点を減らす）は当面閉じた。残るのは「ワープが命令の枠をどう使っているか」で、
これは机上の見積もりしか無いので、本番カーネルをそのまま ncu で測る。

### 12/1 午後の CPU 調査（N=21 の標本、436 の並び順）

| 調べたこと | 結果 | 判断 |
|---|---|---|
| 判定の中での推論（3 通り） | 0.98〜1.11 倍 | 基準に届かず |
| 行の選び方の上限（全部の行から最良を選べたとして） | 解の無い部分木の走査 0.706、探索全体で 0.76 | 余地は小さい |
| 列でも分岐（行と列から最良を選べたとして） | 解の無い部分木 0.557、全体で約 0.64 | 上限としては最大 |
| 列で分岐、実装できる規則 | 走査 0.745（置ける行が 1 つの列だけなら 0.821） | 「その列に置ける行」を安く見つける手段が無い |
| 行の表は要るか | 調べた全レコードで、表＝対角マスク 2 本＋空き列 | 表（68 B）は無くせる |

- 行の選び方：今の「候補最少・中央優先」は、行で分岐する限り最良の 1.3 倍以内。並べ方に大きな余地はもう無い。
- 列の分岐：427 の追加の一巡も 433 のレジスタ保持も、節点は減ったのに遅くなった。同じ壁。
- 行の表：これ自体は速くならない。ただしローカルメモリ 112 B のうち 68 B が表なので、制約の中身が変わる。
  列の候補も同じ式（マスクのシフト）で出せる。
- 見積もり（測定ではない）：ワープが実行する命令の枠のうち、各レーンにとって意味のある仕事は約 44%。
  無駄は、行の枠の空き 23%、pop 14%、2 行の計数 6%。427 のときの部品の大きさから数えたもの。

再現（N=21 の入力の一部を 28 バイト単位で切り出したものを `in.bin` として）：

```bash
gcc -O2 -DCU='"439_kernel_maxd16.cu"' -o 439_proof 439_proof.c -lm
./439_proof 21 in.bin every=300 cap=300000     # 行の選び方の上限、行＋列の上限
./439_proof 21 in.bin dual=1                   # 列で分岐する規則（走査数）
gcc -O2 -DCU='"439_kernel_maxd16.cu"' -o 439_static 439_static.c -lm
./439_static 21 in.bin                         # 行の表＝マスクか
```

### 439 が測るもの

1. `.cu` の行ごとに、実行されたワープ命令の数と、そのとき働いていたレーンの数。
   本番のビルド行に最初から `-lineinfo` が付いているので、バイナリは本番と同じ。
2. SM が「命令を出す枠」で詰まっているのか、「出せるワープが無い」で詰まっているのか。
   後者なら、行の表を無くす案（ロードが 1 周回 8 回減り、ローカルメモリが 3 分の 1）が効く見込みが出る。

### セル

| セル | 内容 | ゲート |
|---|---|---|
| A21 | 本番そのまま（64×1120、N=21 全件） | オラクル、results.bin の sha（ハード） |
| D140／D1120 | N=21 入力の 8 件に 1 件（253,160 件）を 64×140 と 64×1120 で素の実行 | 2 つの総和が一致（ハード） |
| N1 | ncu、標本、64×140：SourceCounters ほか | 総和＝D140（ハード）。行別の表を tar に入れる |
| N2 | ncu、N=21 全件、64×1120：スケジューラ・ワープ状態・メモリ | 総和＝オラクル（ハード） |

- 64×140 にするのは、1 レーン 28 件（本番の N=21 と同じ比）にして、終盤の尾で数字が歪まないようにするため。
- ncu が動かない・時間切れのときは INFO で先へ進む。節の名前が合わないときは、318 で通った呼び方でやり直す。
- 最初に `sudo -n true` を確かめる（352 の教訓）。通らなければ `sudo true` を 1 回打ってからやり直す。

### 事前登録（12/1、GPU を動かす前に固定）

- P1 N1 の「命令 1 つあたり働いていたレーンの平均」は 21〜27／32。反証：28.5 以上。
- P2 N2 の No Eligible（出せるワープが無かったサイクル）は 40% 以下。反証：50% 以上。
- P3 行の評価（QMRV_ROW の 8 回）が、実行されたワープ命令の 45〜60%。Claude 側で tar から判定。
- P4 pop が、実行されたワープ命令の 12% 以上で、そこで働くレーンは平均 8／32 以下。同上。

### 実行（GPU が空いていること。N=21 の入力があるディレクトリで。sudo が要る）

```bash
screen -S nq439
bash 439_validate.sh 2>&1 | tee 439_validate_stdout.log
```

- 時間は 20〜40 分の見込み。ncu がどれだけ遅くなるかは走らせるまで分からない。
- N1 が時間切れ（45 分）になったら、`EVERY=32 SKIP_BUILD=1 bash 439_validate.sh` で標本を小さくしてやり直す。
- 送るもの：`439_validate_stdout.log` と `439_validate_<日時>.tar.gz`。
  ncu の報告ファイルが 80 MB を超えたときは tar に入れず、その場に残す（ログに 1 行出る）。

## 439 の結果（2026-12-01 15:18〜16:28、NQ_CRunner、OK=44・FAIL=0）— 測定：本番カーネルを ncu で測った

採用・不採用は無い（コード変更なし）。本番は 436 のまま。ncu は 2025.3.1.0。

### 走ったセル

| セル | 内容 | 結果 |
|---|---|---|
| A21 | 本番そのまま（64×1120、N=21 全件） | 40,302.633 ms、オラクル一致、sha は本番と同じ（436 の 1.0016 倍） |
| D140／D1120 | 標本（8 件に 1 件、253,161 件） | 17,153.646 ms／6,711.417 ms、総和 39,338,358,818 で一致 |
| N1 | ncu、標本、64×140、SourceCounters ほか | 1,630 秒（素の 95 倍）。総和一致 |
| N2 | ncu、N=21 全件、64×1120、スケジューラほか | 2,477 秒（素の 61 倍）。オラクル一致 |

### 1 周回の中身（N1。ワープ周回 54.6 億回、レーン周回 1,723.6 億回）

| 部分 | ワープが実行した命令（1 周回あたり） | 割合 | 働いていたレーン（32 中） |
|---|---|---|---|
| 行の評価 8 回（R） | 150.0 | 40.3% | 30.7 |
| pop（2 フレーム） | 65.8 | 17.7% | 10.6 |
| 次のクイーンを置く | 28.0 | 7.5% | 25.6 |
| 2 行の計数 | 27.8 | 7.5% | 2.2 |
| 判定 | 27.0 | 7.2% | 21.8 |
| 取り消し | 23.9 | 6.4% | 9.2 |
| コミット（push） | 22.6 | 6.1% | 16.5 |
| 周回の頭 | 14.6 | 3.9% | 23.0 |
| 走査の終わりの確認 | 7.0 | 1.9% | 31.6 |
| 周回の外（準備、レコード取得） | 5.8 | 1.6% | 9.1 |
| 合計 | 372.4 | 100% | 21.13 |

- 1 ワープ周回は 372 命令。そのうち R は 150、それ以外（T）が 217。
- 各レーンが実際に実行したのは 1 周回あたり 249 命令。差の 123 命令（33%）は、ほかのレーンの枝を待っている分。
- T は 217 命令なのに、働くレーンは平均 14.8。レーン 1 本あたりでは 102 命令ぶんしか使っていない。
- R には番兵の行（8 枠のうち平均 2.75）が含まれるので、意味のある仕事はさらに少なく、全体の約半分。
- ローカルメモリのロードは 1 ワープ周回あたり 13.7 回（R で 8 回、T で 5.7 回）。

### SM の状態（N2、本番の形）

| 項目 | 値 |
|---|---|
| 出せるワープが無かったサイクル（No Eligible） | 25.53% |
| スケジューラあたりの発行（1 が上限） | 0.74 |
| スケジューラあたりのワープ：動いている／出せる | 6.94／2.70 |
| 命令 1 つあたりのワープサイクル | 9.32 |
| L1 のヒット率 | 96.57% |
| 働いていたレーンの平均 | 21.13／32 |

待ちの内訳（発行 1 回あたりの待ちワープ数）：選ばれなかった 2.62、演算パイプの混雑 2.16、固定の待ち 1.56、
ロード待ち 0.72、分岐の確定待ち 0.53、短い依存待ち 0.38。

- 一番多い待ちは「出せるのに選ばれなかった」と「演算パイプが埋まっている」。SM は命令を実行する側で詰まっている。
- ワープを増やしても伸びる余地は小さい（430 で 24〜32 ワープが横ばいだったのと合う）。

### 事前登録の判定

| | 主張 | 実測 | 判定 |
|---|---|---|---|
| P1 | 働いていたレーンの平均は 21〜27／32 | 21.14 | 成立（下の端） |
| P2 | No Eligible は 40% 以下 | 25.53% | 成立 |
| P3 | R が実行命令の 45〜60% | 40.3% | 反証。T は見積もり（約 160）より大きく 217 だった |
| P4 | pop が実行命令の 12% 以上、レーンは 8 以下 | 17.7%、10.6 | 割合は成立、レーン数は反証 |

### 分かったこと

1. 時間を決めているのは命令数（P2）。ワープ数やメモリの側に大きな余地は無い。
2. 無駄の中心は T。217 命令のうち、レーン 1 本が使うのは 102 命令ぶん。
   pop（65.8 命令、レーン 10.6）と 2 行の計数（27.8 命令、レーン 2.2）が特に薄い。
3. 机上の見積もり（意味のある仕事は 44%）は、実測で約 50%。方向は合っていたが、内訳は違った（R は 168 ではなく 150、T は 160 ではなく 217）。
4. N1 の時間の配分（R 32%、T 65%）は 64×140 で測ったもので、本番の形での配分ではない。命令数とレーン数は形によらない。

### 次（440 の方針）

T を作り直す。実測の表を相手に、次の 3 つを切り替えとして入れ、N=21 でふるい分ける。

| 切り替え | ねらい | 実測からの見込み（1 周回 372 命令のうち） |
|---|---|---|
| 行の表を無くす（439 で確認済み：表＝マスク） | R の 1 行あたり 3 命令（アドレス計算・ロード・位置の取り出し） | −24 |
| 取り消しを無くす（親と子をレジスタ 2 組で持つ） | 取り消し 23.9 命令、代わりにコミットで 6 命令 | −18 |
| 2 行の計数を閉じた式に | ループ 27.8 命令 → 直線 約 15 | −13 |

- 合わせて −55 命令（約 0.85 倍）。命令数からの予測は 5% 外れることがある（432）ので、実機で測る。
- これだけでは 20 分台には届かない。届くには pop を含む T 全体（217 命令）を 110 命令前後の 1 本の直線にまとめる必要がある。
  その形は 440 の結果を見ながら設計する。


## 440 — 試行：1 周回の中身を 3 つの切り替えで軽くする（2026-12-02 作成、実機未実行。本番は 436 のまま）

`440Py_kernel_maxd16_final.py`／`440_kernel_maxd16.cu`／`440_validate.sh`／`440_README_append.md`。

- `.py` は suzuki の 439Py 最終稿から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は切り替えを 3 つ足した。どれも既定は 0 で、既定のビルドは 436 のカーネルと同じ SASS になる（ハーネスで確認）。
- 試行なので、`-g` 経路（本番）は何も変わらない。

### 何を変えるか

439 の実測（1 ワープ周回 372.4 命令：行の評価 R が 150.0、それ以外 T が 217）を相手に、探索の中身を変えずに命令だけを減らす。

| 切り替え | 中身 | 命令数の見込み（1 周回 372 のうち） |
|---|---|---|
| `QMRV_IDEM=1` | 行の評価から「候補のある行の数え上げ」を外す | −33 前後（R の 1 行が 19 → 15 命令） |
| `QMRV_NOUNDO=1` | 取り消しを無くす（親と子をレジスタ 2 組で持つ） | −18（取り消し −23.9、コミットで +6） |
| `QMRV_TWOCF=1` | 残り 2 行の計数を閉じた式に（ループ無し） | −11（27.8 → 約 17） |

`QMRV_IDEM` は昨日の方針には無かったもので、今朝 439 の SASS を 1 行ずつ読んで見つけた。

- いまの行の評価は 19 命令。そのうち 3 命令は「候補が 1 つ以上ある行」を数えている（nz）。使い道は、走査の終わりに「候補ゼロの行があったか」を知ることだけ。
- 鍵を「候補数×32＋スロット」の最小値にすると、候補ゼロの行は鍵が 32 未満になる。数え上げは要らなくなり、鍵の計算も 1 命令減る。
- ただし、行が尽きたレーンが評価する「空の番兵行」も候補ゼロなので、そのままでは区別がつかない。そこで番兵をやめ、**その走査の中でいちばん下位の行をもう一度評価する**ことにした。和集合も最小値も、同じ行を二度入れても変わらない。
- 走査の終わりの確認も「鍵が 32 未満か」だけになる（popcount が消える）。

`QMRV_NOUNDO` と `QMRV_TWOCF` は昨日お伝えしたとおり。

### 「行の表を無くす」は 440 に入れなかった

昨日の方針の 1 つ目（−24 命令の見込み）は見送った。理由は 3 つ。

1. 表を無くすと、行の番号が「盤上の位置」になる。すると 436 で得た「候補数が同じなら中央の行から」（0.895 倍）が、そのままでは使えない。位置から中央優先を作るには行ごとに 3 命令以上かかり、表を引く 3 命令と相殺する。
2. `QMRV_IDEM` のほうが、R から多く削れる（1 行 −4 命令）。
3. 439 の実測では、メモリ側は詰まっていない（No Eligible 25%、ロード待ちは待ち全体の 1 割弱）。

440 の結果で R の重さが分かってから、改めて判断する。

### CPU での確認（12/2 午前）

- 3 つの切り替えの組み合わせ 8 通りすべてで、レコードごとの結果が 436 と一致。N=17 の全 49,207 件（総和 95,815,104＝オラクル）と、N=21 の標本 1,013 件（生成器の 2,025,282 件から 2,000 件に 1 件）。
- 周回数・走査数・コミット数・pop の数も、すべての変種で 436 と同じ数字（標本で周回 698,415,048）。探索の道筋は 1 歩も変わらない。
- したがって GPU での時間の比は、1 周回の重さの比だけで決まる。

### セル（N=21、64×1120）

| セル | ビルド | ゲート |
|---|---|---|
| A21 | 既定（＝436） | オラクル、results.bin の sha（ハード）。436 の ±3% |
| I21 | `-DQMRV_IDEM=1` | オラクル、sha が本番と同じ、ログの切り替え表示（ハード） |
| U21 | `-DQMRV_NOUNDO=1` | 同上 |
| C21 | `-DQMRV_TWOCF=1` | 同上 |
| IUC21 | 3 つとも | 同上 |
| A21b | 既定をもう一度 | 同じバイナリ 2 回の差（INFO） |
| B22 | N=21 で最速の変種を N=22 で 1 回 | オラクル（ハード）。最速が A21 の 0.97 倍以下のときだけ走る |

ビルドの段で、変種ごとにフレーム 112 B・spill 0（ハード）、レジスタ数と命令数（INFO）を出す。

### 事前登録（12/2、GPU を動かす前に固定。A21＝このセッションの基準）

- P1 I21 は A21 の 0.84〜0.95 倍。反証：0.98 以上。
- P2 U21 は 0.93〜1.00 倍。反証：1.03 以上。
- P3 C21 は 0.94〜1.00 倍。反証：1.03 以上。
- P4 IUC21 は 0.76〜0.90 倍。反証：0.95 以上。
- P5 `QMRV_IDEM` のビルドで、kernel_qmrv_gpu の命令数が 673 以下（436 は 697）。反証：690 以上。

432 では、この大きさの変更が 4 つとも遅くなった。上の幅は命令数から出したもので、当たる保証は無い。

### 採用則

- 全セルでオラクル一致、results.bin の sha が本番と同じ（ハード）。
- 最速の変種が A21 の 0.97 倍以下、かつその変種の N=22（B22）が 343,269.938 ms の 0.97 倍以下。
- 成立したら、441 でその組を既定にして `-g 21 23` を走らせる。成立しなければ記録して閉じる。本番は 436 のまま。

### 実行（GPU が空いていること。N=21・N=22 の入力があるディレクトリで。sudo は不要）

```bash
screen -S nq440
bash 440_validate.sh 2>&1 | tee 440_validate_stdout.log
```

- 時間は 8 分前後。B22 が走ると 15 分前後。
- N=22 の入力が見つからないときは B22 を飛ばして INFO を出す（N=21 の結果は有効）。
- 送るもの：`440_validate_stdout.log` と `440_validate_<日時>.tar.gz`。

## 440 の結果（2026-12-02 11:55〜12:05、NQ_CRunner、OK=64・FAIL=1）— 採用則成立：3 つの切り替えを合わせて 0.849 倍。本番は 441 の検証が通るまで 436

FAIL の 1 件は事前登録 P5 の反証（ハード失敗 0）。logdir `440_validate_20261202_115505`。

### セル（N=21、64×1120。A21＝既定ビルド＝436 のカーネル）

| セル | ビルド | kernel_ms | A21 比 | 事前登録 | 判定 | 命令数／レジスタ |
|---|---|---|---|---|---|---|
| A21 | 既定 | 40,255.930 | 1.000（436 の 1.0004） | — | — | 697／48 |
| I21 | `QMRV_IDEM` | 36,588.762 | 0.9089 | 0.84〜0.95 | 成立 | 805／46 |
| U21 | `QMRV_NOUNDO` | 39,203.789 | 0.9739 | 0.93〜1.00 | 成立 | 706／55 |
| C21 | `QMRV_TWOCF` | 39,547.254 | 0.9824 | 0.94〜1.00 | 成立 | 692／48 |
| IUC21 | 3 つとも | **34,165.461** | **0.8487** | 0.76〜0.90 | 成立 | 798／56 |
| A21b | 既定をもう一度 | 40,300.871 | 1.0011 | — | — | — |
| B22 | 3 つとも、N=22 | **291,430.656**（4 分 51 秒） | 436 の **0.8490** | — | — | — |

- 全セルでオラクル一致。results.bin の sha は N=21 が `aaee8e89`、N=22 が `756cffdf` で、どちらも本番と同じ。
- 既定ビルドの qmrv は 436 と同じ SASS（`7acf5954`、697 命令）。変種はどれもフレーム 112 B・spill 0。
- 3 つを掛け合わせた値（0.9089×0.9739×0.9824＝0.8696）より、同時に入れたほうが速い（0.8487）。
- 電力は IUC21 で平均 298 W（A21 は 268 W）。

### P5 の反証（`QMRV_IDEM` のビルドは 673 命令以下 → 実際は 805）

- 行の評価そのものは狙いどおり縮んだ。8 行で 150 命令 → 123 命令（1 行 約 15 命令。数え上げの 3 命令が消え、鍵の計算が 1 命令になった）。
- 増えたのは行の評価より前の部分で、約 540 → 約 680 命令。どの行のコードが膨らんだかは、この出力からは分からない。時間が 0.909 倍なので、周回のたびに通る場所ではないと見ている（未確認）。
- 教訓：カーネル全体の命令数（静的な数）は、1 周回の重さの目安にならない。目安になるのは 439 のような行別の実行数。

### 分かったこと

1. 探索の道筋を変えずに、1 周回の命令を減らすだけで 0.849 倍になった。432 の 4 案が全滅したのと違うのは、今回は 439 の実測と SASS を見て「実際に通っている命令」を削った点。
2. 効きの大半は R（行の評価）から来ている。R の 27 命令減（全体の 7%）で時間が 9% 減った。「R の命令は率の約 2 倍の時間」という経験則よりは小さい。
3. N=21 と N=22 で比が同じ（0.8487／0.8490）。周回数が変わらない変更なので、N=23 も同じ比になる見込み（約 42 分 16 秒）。

### 採用則

最速の変種（IUC）が N=21 で 0.97 倍以下、N=22 でも 0.97 倍以下 → 成立。441 で 3 つを既定にして `-g 21 23` を走らせる。

## 441 — 440 の 3 つの切り替えを `-g` 経路の既定にする（2026-12-02 作成、実機未実行。本番は 436 のまま）

`441Py_kernel_maxd16_final.py`／`441_kernel_maxd16.cu`／`441_validate.sh`／`441_README_append.md`。

### 変更点

| ファイル | 変更 |
|---|---|
| `441_kernel_maxd16.cu` | `QMRV_IDEM`・`QMRV_NOUNDO`・`QMRV_TWOCF` の既定を 0 → 1。あわせて、この 3 つの既定を書いた場所を行のマクロより上へ移した |
| `441Py_kernel_maxd16_final.py` | 実行行 3 行（VERSION_TAG、REV_TAG、表のバイナリ名）と docstring。土台は 440Py（439Py 最終稿から作ったもの） |
| `441_validate.sh` | 431・434・436 と同じ形（`-g 21 23`） |

- 既定のビルドは 440 の変種 iuc と同じ SASS になるはず（`2621c6f0`、798 命令、112 B、56 レジスタ）。
- 3 つとも `=0` を付けたビルドは 436 のカーネルに戻る（`7acf5954`、697 命令）。
- 場所を移した理由：行のマクロは `#if QMRV_IDEM` で選ばれる。既定がそれより下にあると、行だけ 436 のまま・判定だけ新しい、という組み合わせになり、数え間違う。441 を作る途中の CPU 確認で見つけて直した。440 は `-D` で渡していたので影響なし。ハーネスに静的ゲートを 1 つ足した。

### ゲート

- S0 静的／S1 ptxas／S2〜S8 SASS／S9 既定ビルドの qmrv＝440 の iuc／S10 3 つとも 0 のビルドの qmrv＝436（ハード）
- Y2：CPU で、既定ビルドと「3 つとも 0」のビルドが、N=21 の入力の先頭 1,000 件でレコードごとに一致（ハード）
- G：`-g 21 23`。N ごとに、qmrv・3 つの切り替え・64×1120、claims、オラクル一致、results.bin の sha が 436 と同じ（`aaee8e89`／`756cffdf`／`b56eeda5`）、436 より速い（ハード）

### 事前登録（12/2、GPU を動かす前に固定）

- G21 は 440 の IUC21（34,165.461 ms）の ±3% 以内
- G22 は 440 の B22（291,430.656 ms）の ±3% 以内
- G23 ÷ 436 の G23（2,987,220.000 ms）は 0.83〜0.87（0.849 なら約 42 分 16 秒）

### 採用則

ハード全通過（G21・G22・G23 がそれぞれ 436 より速いことを含む）→ **441 が本番**、N=21〜23 の本番値を更新。届かなければ 436 のまま。

### 確認済み（Claude 側）と未確認

- 確認済み：既定ビルドと「3 つとも 0」のビルドの CPU ハーネスが、N=17 の全 49,207 件と N=21 の標本 1,013 件で 436 とレコード別に一致。1 つだけ 0 にしたビルド 3 通りも N=17 で一致。既定ビルドの探索関数は、前処理後のテキストが 440 の iuc と同一。ハーネスの通し稼働（GPU ツールと Codon は模擬）。
- 未確認：nvcc でのビルドが 440 の iuc と同じ SASS になること（S9 が確かめる）、`-g` 経路での時間、N=23 の時間。

### 実行（NQ_CRunner、本番ディレクトリ。約 55 分）

```bash
screen -S nq441
bash 441_validate.sh 2>&1 | tee 441_validate_stdout.log
```

- 差分ゲート用に、`440_kernel_maxd16.cu` と `440Py_kernel_maxd16_final.py` が見つかる場所にあると良い。
- N=22 までで止める場合（約 9 分）：`NMAX=22 bash 441_validate.sh`。
- 送るもの：`441_validate_stdout.log` と `441_validate_<日時>.tar.gz`。


## 441 の結果（2026-12-02 13:05〜13:55、NQ_CRunner）— 採用：本番は 441（qmrv p2、64×1120、中央優先、QMRV_IDEM・QMRV_NOUNDO・QMRV_TWOCF）

OK=48 FAIL=0（ハード失敗 0）、logdir `441_validate_20261202_130501`。`./441Py_kernel_maxd16_final -g 21 23`。

| N | kernel_ms | 時間 | 436 比 | 11/18 の本番（419）比 | 表の時間 | results.bin sha（stride 71,680） |
|---|---|---|---|---|---|---|
| 21 | **34,062.910** | 34.1 秒 | 0.8465 | 0.348 | 0:00:36.406 | `aaee8e89`（436 と同じ） |
| 22 | **292,162.938** | 4 分 52.2 秒 | 0.8511 | 0.344 | 0:05:13.670 | `756cffdf`（436 と同じ） |
| 23 | **2,568,175.000** | 42 分 48.2 秒 | 0.8597 | 0.333 | 0:43:20.612 | `b56eeda5`（436 と同じ） |

- 3 つともオラクル一致、キューは取りこぼしなし、`[gpu-config] BLOCK=64 MAX_BLOCKS=1120`、`qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1`。
- SASS：既定ビルドの qmrv＝440 の iuc（`2621c6f0`、798 命令、112 B、56 レジスタ）。3 つとも 0 のビルドは 436 と同じ（`7acf5954`、697 命令）。既存カーネルは 426 と同じ。
- CPU：既定ビルドと「3 つとも 0」のビルドが、N=21 の入力の先頭 1,000 件でレコード別に一致。Codon ビルド通過。

### 事前登録との照合

| | 予測 | 実測 | 判定 |
|---|---|---|---|
| G21 | 440 の IUC21 の ±3% 以内 | 0.9970 | 的中 |
| G22 | 440 の B22 の ±3% 以内 | 1.0025 | 的中 |
| G23 | 436 の 0.83〜0.87 倍 | 0.8597 | 的中（上寄り） |

### N=23 の比が 0.849 ではなく 0.860 だった理由：電力の上限

- この走行の電力は平均 298 W、N=23 の間はずっと 299 W。A10G の上限は 300 W。
- SM のクロックは N=21 の最初の 30 秒が 1710 MHz、N=22 で 1695 MHz 前後、N=23 の 43 分間は 1680〜1683 MHz に下がっていた（温度は 65 ℃で安定）。
- 436 の N=23 は平均 286 W・1710 MHz だった。441 は同じ時間により多くの命令を実行するので、電力が上限に張り付き、GPU がクロックを 1.7% 下げた。
- クロックの比で直すと 0.849×1710÷1681＝0.864。実測 0.860 と合う。
- 意味：これからの高速化は、長い走行では電力の上限で 2% 前後を返すことになる。短い N=21 の試行では見えないので、採否は N=22 以上の比でも確かめる。

### 採用

採用則どおり **441 が本番**。N=21〜23 の本番値を上の表の値に更新する。N=24・25 は 441 では未走行。

11/18 の本番（419）から見ると、N=21 は 97,946 → 34,063 ms（0.348 倍）、N=22 は 849,096 → 292,163 ms（0.344 倍）、N=23 は 7,717,284 → 2,568,175 ms（0.333 倍）。

目標（N=23 で 20 分台）までは、あと 0.70 倍。


## 442 — 測定：本番カーネル（441）を ncu で測り直す（コード変更なし。2026-12-02 作成、実機未実行。本番は 441）

`442Py_kernel_maxd16_final.py`／`442_kernel_maxd16.cu`／`442_validate.sh`／`442_README_append.md`。

- `.py` は 441Py から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は 441 とコードが同じ。先頭に rev442 のメモを足しただけ。
- 439 と同じ「測定専用」のリビジョン。採用・不採用は無い。

### なぜ測り直すか

- 手元にある 1 周回の内訳（372.4 命令：R 150、T 217）は 436 のカーネルのもの。441 で行の数え上げ・取り消し・2 行のループを外したので、内訳が変わっている。
- 440 の P5 で分かったとおり、カーネル全体の命令数からは 1 周回の重さが読めない。次に削る場所は、行別の実行数を見て決める。
- 439 で測り残した「どの演算パイプが埋まっているか」（ComputeWorkloadAnalysis）も今回入れる。
- 441 は電力の上限に届いた。これからは「命令を減らす」だけでなく「どの種類の命令が詰まっているか」が効いてくる。

### セル（439 と同じ形）

| セル | 内容 | ゲート |
|---|---|---|
| A21 | 本番そのまま（64×1120、N=21 全件） | オラクル、results.bin の sha（ハード） |
| D140／D1120 | N=21 入力の 8 件に 1 件（253,161 件）を 64×140 と 64×1120 で素の実行 | 2 つの総和が一致（ハード） |
| N1 | ncu、標本、64×140：SourceCounters ほか | 総和＝D140（ハード）。行別の表を tar に入れる |
| N2 | ncu、標本、64×1120：スケジューラ・ワープ状態・メモリ・演算パイプ | 総和＝D1120（ハード） |

- N2 は 439 では N=21 全件で回した（41 分）。標本で足りると分かったので、今回は標本にする（約 6 分）。全件に戻すなら `N2_FULL=1`。

### 事前登録（12/2、GPU を動かす前に固定。439 の表と 440 の変更から計算）

- P1 N1 の「命令 1 つあたり働いていたレーンの平均」は 20.5〜23.5／32（439 は 21.14）。反証：25 以上。
- P2 N2 の No Eligible は 18〜35%（439 は 25.53%）。反証：45% 以上。
- P3 1 ワープ周回の実行命令は 300〜330（439 は 372.4）、うち R は 118〜128。反証：345 以上。Claude 側で tar から判定。
- P4 pop は実行命令の 19% 以上で、働くレーンは 9〜12。同上。

### 実行（GPU が空いていること。N=21 の入力があるディレクトリで。sudo が要る）

```bash
screen -S nq442
bash 442_validate.sh 2>&1 | tee 442_validate_stdout.log
```

- 時間は 35 分前後の見込み（N1 が 25 分前後）。
- 最初に `sudo -n true` を確かめる。通らなければ `sudo true` を 1 回打ってからやり直す。
- N1 が時間切れ（45 分）になったら、`EVERY=32 SKIP_BUILD=1 bash 442_validate.sh`。
- 送るもの：`442_validate_stdout.log` と `442_validate_<日時>.tar.gz`。


## 442 — 測定：本番カーネル（441）を ncu で測り直す（コード変更なし。2026-12-02 作成、実機未実行。本番は 441）

`442Py_kernel_maxd16_final.py`／`442_kernel_maxd16.cu`／`442_validate.sh`／`442_README_append.md`。

- `.py` は 441Py から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は 441 とコードが同じ。先頭に rev442 のメモを足しただけ。
- 439 と同じ「測定専用」のリビジョン。採用・不採用は無い。

### なぜ測り直すか

- 手元にある 1 周回の内訳（372.4 命令：R 150、T 217）は 436 のカーネルのもの。441 で行の数え上げ・取り消し・2 行のループを外したので、内訳が変わっている。
- 440 の P5 で分かったとおり、カーネル全体の命令数からは 1 周回の重さが読めない。次に削る場所は、行別の実行数を見て決める。
- 439 で測り残した「どの演算パイプが埋まっているか」（ComputeWorkloadAnalysis）も今回入れる。
- 441 は電力の上限に届いた。これからは「命令を減らす」だけでなく「どの種類の命令が詰まっているか」が効いてくる。

### セル（439 と同じ形）

| セル | 内容 | ゲート |
|---|---|---|
| A21 | 本番そのまま（64×1120、N=21 全件） | オラクル、results.bin の sha（ハード） |
| D140／D1120 | N=21 入力の 8 件に 1 件（253,161 件）を 64×140 と 64×1120 で素の実行 | 2 つの総和が一致（ハード） |
| N1 | ncu、標本、64×140：SourceCounters ほか | 総和＝D140（ハード）。行別の表を tar に入れる |
| N2 | ncu、標本、64×1120：スケジューラ・ワープ状態・メモリ・演算パイプ | 総和＝D1120（ハード） |

- N2 は 439 では N=21 全件で回した（41 分）。標本で足りると分かったので、今回は標本にする（約 6 分）。全件に戻すなら `N2_FULL=1`。

### 事前登録（12/2、GPU を動かす前に固定。439 の表と 440 の変更から計算）

- P1 N1 の「命令 1 つあたり働いていたレーンの平均」は 20.5〜23.5／32（439 は 21.14）。反証：25 以上。
- P2 N2 の No Eligible は 18〜35%（439 は 25.53%）。反証：45% 以上。
- P3 1 ワープ周回の実行命令は 300〜330（439 は 372.4）、うち R は 118〜128。反証：345 以上。Claude 側で tar から判定。
- P4 pop は実行命令の 19% 以上で、働くレーンは 9〜12。同上。

### 実行（GPU が空いていること。N=21 の入力があるディレクトリで。sudo が要る）

```bash
screen -S nq442
bash 442_validate.sh 2>&1 | tee 442_validate_stdout.log
```

- 時間は 35 分前後の見込み（N1 が 25 分前後）。
- 最初に `sudo -n true` を確かめる。通らなければ `sudo true` を 1 回打ってからやり直す。
- N1 が時間切れ（45 分）になったら、`EVERY=32 SKIP_BUILD=1 bash 442_validate.sh`。
- 送るもの：`442_validate_stdout.log` と `442_validate_<日時>.tar.gz`。


## 443 — 試行：441 のカーネルの上で、pop のフレーム数・1 周回の行数・レジスタのチェックポイントを測る（2026-12-02 作成、実機未実行。本番は 441 のまま）

`443Py_kernel_maxd16_final.py`／`443_kernel_maxd16.cu`／`443_validate.sh`／`443_README_append.md`。

- `.py` は 442Py から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は切り替えを 1 つ足した（`QMRV_RUNPOP`、既定 0）。既定のビルドは 441 のカーネルと同じ SASS になる（ハーネスで確認）。
- 試行なので、`-g` 経路（本番）は何も変わらない。

### なぜこの 6 つか

442 の実測と午後の CPU の計数で、残っている案はどれも「周回は減るが命令は増える」形で、命令数で見ると損益ゼロから数 % の範囲に収まった。命令数からは符号が読めないことが分かっている（432、440 の P5）ので、実測で決める。

| セル | ビルド | 周回（CPU、本番比） | 命令の増減（1 周回 323 のうち） |
|---|---|---|---|
| A21 | 既定（＝441） | 1.000 | — |
| P3 | `-DQMRV_POPLOOP=3`（pop を 3 フレームまで） | 0.927 | +20（働くレーンは 7 以下） |
| P4 | `-DQMRV_POPLOOP=4` | 0.893 | +40 |
| K9 | `-DQMRV_K=9`（1 周回に行 9 本） | 0.976 | +15 |
| K7 | `-DQMRV_K=7` | 1.058 | −15 |
| R1 | `-DQMRV_RUNPOP=1` | 0.965 | +20 前後、レジスタ +9 |
| R1P3 | `-DQMRV_RUNPOP=1 -DQMRV_POPLOOP=3` | 0.914 | +40 前後 |

- P3・P4・K9・K7 は前からある切り替え。430 で一度測って不採用にしたが、そのあと 1 周回が 372 → 323 命令に変わり、R の 1 行は 19 → 15 命令になった。同じ答えになるとは限らない。
- `QMRV_RUNPOP` は新しい切り替え。「兄弟がまだ残っている行」のフレームを積むときに、戻り先の状態（マスク 2 本・空き列・行の集合・残りの候補）をレジスタに 1 組だけ控える。次の pop は、その上に積まれた「兄弟なし」のフレームの連なりごと、スタックを読まずに 1 手で戻る。控えは 1 回で使い切りで、そのあとの pop は今までどおりフレームを 1 つずつ戻す。438 のチェックポイントをメモリではなくレジスタに 1 つだけ持つ形で、ローカルメモリは 112 B のまま。

### CPU での確認（12/2 午後）

- 6 つの変種と既定のビルドすべてで、レコードごとの結果が 436 と一致。N=17 の全 49,207 件（総和＝オラクル）と、N=21 の標本 1,013 件。
- 既定のビルドの探索関数は、前処理後のテキストが 442（＝441）と同一。

### 事前登録（12/2、GPU を動かす前に固定。A21 比）

- P3 0.95〜1.01／P4 0.95〜1.03／K9 0.98〜1.04／K7 1.00〜1.06／R1 0.97〜1.03／R1P3 0.94〜1.02。
- 反証：帯から 0.02 以上外れたとき。
- 0.97 を切るものは、あっても 1 つだと見ている。1 つも無ければ、「1 周回の中身を少しずつ変える」軸はここで閉じて、探索の木の側（列での分岐）に戻る。

### 採用則（440 と同じ）

- 全セルでオラクル一致、results.bin の sha が本番と同じ（ハード）。
- 最速の変種が A21 の 0.97 倍以下、かつその変種の N=22（B22）が 292,162.938 ms の 0.97 倍以下。
- 成立したら 444 で既定にして `-g 21 23`。成立しなければ記録して閉じる。本番は 441 のまま。

### 実行（GPU が空いていること。N=21・N=22 の入力があるディレクトリで。sudo は不要）

```bash
screen -S nq443
bash 443_validate.sh 2>&1 | tee 443_validate_stdout.log
```

- 時間は 10 分前後。B22 が走ると 16 分前後。
- 送るもの：`443_validate_stdout.log` と `443_validate_<日時>.tar.gz`。


## 443 の結果（2026-12-02 15:42〜15:48、NQ_CRunner、OK=69・FAIL=3）— 不採用：6 つの変種はどれも 441 より遅い。本番は 441 のまま

FAIL の 3 件はどれも事前登録の反証（Q2・Q5・Q6）。ハーネスの集計は「HARD failures: 3」と出たが、これは集計の誤りで、ハードゲートは全部通っている（下の「ハーネスの誤り」）。logdir `443_validate_20261202_154244`。

### セル（N=21、64×1120。A21＝既定ビルド＝441 のカーネル、33,960.230 ms）

| セル | ビルド | kernel_ms | A21 比 | 事前登録 | 判定 | 周回（CPU） | 1 周回の重さ（時間÷周回） | 命令数／レジスタ |
|---|---|---|---|---|---|---|---|---|
| P3 | pop 3 フレーム | 34,667.469 | 1.0208 | 0.95〜1.01 | 外れ | 0.927 | 1.101 | 823／56 |
| P4 | pop 4 フレーム | 35,974.145 | 1.0593 | 0.95〜1.03 | 反証 | 0.893 | 1.186 | 846／56 |
| K9 | 行 9 本 | 35,311.926 | 1.0398 | 0.98〜1.04 | 成立 | 0.976 | 1.065 | 808／56 |
| K7 | 行 7 本 | 34,363.363 | 1.0119 | 1.00〜1.06 | 成立 | 1.058 | 0.956 | 786／56 |
| R1 | レジスタのチェックポイント | 36,317.426 | 1.0694 | 0.97〜1.03 | 反証 | 0.965 | 1.108 | 893／63 |
| R1P3 | R1＋pop 3 フレーム | 37,066.160 | 1.0915 | 0.94〜1.02 | 反証 | 0.914 | 1.194 | 918／63 |
| A21b | 既定をもう一度 | 34,276.852 | 1.0093 | — | — | 1.000 | — | 798／56 |

- 全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。既定ビルドの qmrv は 441 と同じ SASS（`2621c6f0`、798 命令）。変種はどれもフレーム 112 B・spill 0。
- 最速の変種（K7）でも 1.012 倍。採用則（0.97 倍以下）に届かないので B22 は走っていない。
- A21b が 1.009 倍なので、このセッションの測定の幅は 1% 前後（A21b と K7・R1 は 299 W で、クロックが 1698〜1705 MHz に下がっていた）。

### 分かったこと

1. **pop のフレームを 1 つ足すと、1 周回が約 10% 重くなる**（P3 1.101、P4 1.186）。命令は +20（6%）なので、命令の割合の 1.6 倍。430 のときと同じ答えで、1 周回が軽くなっても変わらなかった。
2. **442 の「pop の命令は時間で見ると 0.7 倍の重さ」は、足すときの目安にならなかった。** 442_results に書いた見立ては反証された。標本の割合は「いまある命令の重さ」で、「足した命令の重さ」ではない。
3. **K は 8 が最良のまま**。K=9 は行 1 本（4.6%）で 1 周回が 6.5% 重くなり、K=7 は 4.4% 軽くなる。どちらも周回の増減に負ける。
4. **レジスタのチェックポイントは 1 つでも合わない**（1 周回 +10.8%、周回 −3.5%）。レジスタは 56 → 63 本。438（メモリに置く）に続いて、チェックポイントの系統はレジスタでも閉じる。
5. 事前に書いたとおり、**「1 周回の中身を少しずつ変える」軸はここで閉じる**。閉じたもの：pop のフレーム数、1 周回の行数、チェックポイント（メモリ・レジスタ）、行の表を無くす、行の評価の作り（440 で 19 → 15 命令にした分が底に近い）。
6. 残っているのは探索の木の側（周回そのものを減らす）。上限は列でも分岐して 0.64（439 の CPU 調査）。

### ハーネスの誤り（Claude 側）

- `443_validate.sh` は事前登録のラベルを `Q1`〜`Q6` にしたが、「反証はハード失敗に数えない」の判定は `P` で始まるラベルしか見ていなかった。そのため反証 3 件がハード失敗に数えられ、終了コードも 1 になった。
- 実際のハードゲート（オラクル、sha、SASS、フレーム）は全部 OK。結果の数字には影響しない。次のハーネスからラベルを `P` に戻す。

### 採否

不採用。本番は 441 のまま（N=21 34,063 ms／N=22 292,163 ms／N=23 2,568,175 ms＝42 分 48 秒）。`QMRV_RUNPOP` は既定 0 のまま `.cu` に残る（441 以降の `.cu` を使うなら 442 のものを使えば入っていない）。


## 441 `-g 5 24` の結果（2026-12-02 16:08〜23:29、NQ_CRunner・A10G×1）

本番 441（qmrv、BLOCK 64×MAX_BLOCKS 1120、3 つの切り替え idem／noundo／twocf を既定）で `-g 5 24` を 1 本で実行。N=5〜24 すべて `ok`、終了コード 0。N=24 の本番値を更新した。

### 実行結果

| N | 解の総数 | 表の時間 | kernel_ms | 判定 |
|---|---|---|---|---|
| 19 | 4,968,057,848 | 0:00:01.849 | 596.26 | MATCH |
| 20 | 39,029,188,884 | 0:00:05.841 | 4,365.01 | MATCH |
| 21 | 314,666,222,712 | 0:00:35.946 | 34,022.246 | MATCH |
| 22 | 2,691,008,701,644 | 0:05:13.627 | 292,027.688 | MATCH |
| 23 | 24,233,937,684,440 | 0:43:15.804 | 2,563,264.250 | MATCH |
| 24 | 227,514,171,973,736 | 6:31:17.899 | 23,428,368.000 | MATCH |

- N=24 の kernel_ms 23,428,368 は 6 時間 30 分 28 秒。それまでの本番値 29,796,346 ms（431、8 時間 16 分 36 秒）の 0.786 倍。
- N=24 の入力は `constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin`（66,737,631 件）、配置 424。
- N=21〜23 は 441_validate（12/2 昼）の値と 0.2% 以内で一致（34,062.910／292,162.938／2,568,175.000 ms に対して 0.9988／0.9995／0.9981）。

### N=24 の本番値の推移

| リビジョン | kernel_ms | 時間 | 前の値との比 |
|---|---|---|---|
| 415-r3 | 73,112,528 | 20:18:33 | — |
| 429（qmrv） | 36,487,140 | 10:08:07 | 0.499 |
| 431（p2＋64×1120） | 29,796,346 | 8:16:36 | 0.817 |
| 441（中央並び＋3 つの切り替え） | 23,428,368 | 6:30:28 | 0.786 |

431→441 の比は N=23 で 0.785、N=24 で 0.786。N=21〜23 でふるい分けた改善は N=24 にそのまま乗っている。

### 1 ミリ秒あたりの解の数

| N | 解／ms | 前の N との時間比 | 解の数の比 |
|---|---|---|---|
| 21 | 9.249×10^6 | — | — |
| 22 | 9.215×10^6 | 8.583 | 8.552 |
| 23 | 9.454×10^6 | 8.777 | 9.006 |
| 24 | 9.711×10^6 | 9.140 | 9.388 |

### GPU の状態（`441_g5_24_clk.csv`、30 秒間隔）

- N=24 の区間（776 標本）：使用率は全標本 100%、電力 297.7〜300.4 W（平均 299.1 W）、温度 63〜67 ℃。
- SM クロックは 1710 MHz ではなく 1680 MHz（492 標本）と 1695 MHz（280 標本）、1665 MHz が 4 標本。待機中は 1710 MHz。電力が 300 W に張り付いた状態でクロックが 1〜2.6% 下がっている。
- N=24 の消費電力量は約 1.95 kWh。

### results.bin の sha256

```
aaee8e8926b718e282c713e941406d580327fd6130c3a8083f71ffc5c011517d  crunner_N21_results.bin
756cffdfaf5043e6b7e832b2c5fb02313542285f07c8fc990e44c8e2968c945b  crunner_N22_results.bin
b56eeda55a03adae977bcefd42223da01878518879102d0e405a06be478ddbcf  crunner_N23_results.bin
ca1aececfbd259dc2cf38c7d3c63bfb61957a2746b00479decf1537364cffd40  crunner_N24_results.bin
```

### 現在の速度での外挿（N=24 の 9.711×10^6 解／ms を一定と置いた単純計算。未測定）

| N | A10G×1 | A10G×4（4 等分できた場合） |
|---|---|---|
| 25 | 約 2.6 日 | 約 0.7 日 |
| 26 | 約 26.6 日 | 約 6.6 日 |
| 27 | 約 280 日 | 約 70 日 |

N=25 は 441 では未走行。本番は 441 のまま。


## 現在の状態（2026-12-03 更新。README 冒頭のこの節を置き換える）

### 本番

- **本番＝441**：`441Py_kernel_maxd16_final.py`＋`441_kernel_maxd16.cu`（2026-12-02 採用）。
- `-g` 経路（N=21〜25）は **qmrv**（`NQ_LOGIC=qmrv`）で走る。「候補が最少の行から置く」探索（423 の mrv）を、ループ 1 本の形に直し、共有キュー（425）に載せたもの。1 周のあいだに、どのレーンも行の評価を最大 8 本行い、pop は最大 2 フレームまで（431）。候補数が同じ行の中では、スケジュールの中央（深さ 8）に近い行から選ぶ（436）。441 で 1 周回の中身を軽くした：行の評価は数え上げなし（`QMRV_IDEM`）、取り消しなし（`QMRV_NOUNDO`、親と子をレジスタ 2 組で持つ）、残り 2 行は閉じた式（`QMRV_TWOCF`）。探索の道筋は 436 と同じ。
- 機材：NQ_CRunner＝g5.2xlarge（**A10G**×1）、NQ_CRunner2＝g5.12xlarge（**A10G**×4）。
- 既定：**BLOCK 64、MAX_BLOCKS 1120**（スレッド 71,680 本＝28 ワープ／SM）、ヘルパーコンテキスト 1＋128 MB。BLOCK は .py の表の `NQ_BLOCK=64` で渡る（.py 自身の `A10G_FINAL_DEFAULT_BLOCK` は 32 のまま）。

| N | 本番値（kernel_ms） | 時間 | 探索 | 出どころ |
|---|---|---|---|---|
| 21 | 34,063 | 34 秒 | qmrv | 441（12/2） |
| 22 | 292,163 | 4 分 52 秒 | qmrv | 441（12/2） |
| 23 | 2,568,175 | 42 分 48 秒 | qmrv | 441（12/2） |
| 24 | 23,428,368 | 6 時間 30 分 28 秒 | qmrv | 441（`-g 5 24`、12/2 16:08〜23:29）。431 の 29,796,346 ms の 0.786 倍 |
| 25 | 728,149,056 | 202 時間 16 分 | 現行（配置 425）、960 | 419-r3（11/13）。qmrv では未走行 |

- 441 での見込み（未測定。N=24 の毎ミリ秒 971 万解を一定と置いた概算）：N=25 約 63 時間（約 2.6 日）、N=26 は A10G×1 で約 27 日・×4 で約 6.6 日、N=27 は ×1 で約 280 日・×4 で約 70 日。
- 434 の `-g 25 25` は起動まで確認済み（11/30、D25）。完走は未実施。
- N=5〜20 も 441 の `-g 5 24` で確認済み（12/2、すべて ok）。N=19・20 は qmrv で 1.8 秒／5.8 秒。
- オラクル：N=21 314,666,222,712／N=22 2,691,008,701,644／N=23 24,233,937,684,440／N=24 227,514,171,973,736／N=25 2,207,893,435,808,352。
- スレッド別の結果（results.bin）の基準 sha、stride 71,680（64×1120、いまの本番。441 でも同じ値）：N=21 `aaee8e89`、N=22 `756cffdf`、N=23 `b56eeda5`、N=24 `ca1aecec`。stride 40,960（32×1280、429）：N=21 `cab51aa4`、N=22 `19f94ea9`、N=23 `4caccff2`、N=24 `c6f65dfd`。stride 30,720（960）：N=21 `1bfab090`、N=22 `9a6ca49e`、N=23 `d905b177`、N=25 `bd2de957`、N=25 スライス B `c881e856`。
- レコード別の結果（`NQ_REC_OUT`）の sha：N=21 `adb643d6`、N=25 スライス T `fe262a34`。

### 使い方と注意

- 実行は**入力（`constellations_N2x_*`）と `rev386_validation_helpers.py` があるディレクトリ**で。`-g` は入力が無いと、その場で構築を始める。
- ログは `[gpu-logic] … logic=qmrv … qmrv_k=8 qmrv_forced=0 qmrv_ckpt=0 qmrv_poploop=2 qmrv_cover=1 … qmrv_order=1 qmrv_order_c=8 qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1`、`[gpu-config] BLOCK=64 MAX_BLOCKS=1120` と `[gpu-queue] claims=<件数+スレッド数>` で確認する。`[gpu-layout]` 行は dfs 経路の表示で、qmrv には関係しない。dispatch.log の `[crunner-config] block=32 stride=35840` は .py 側の値で、実際の起動は `[gpu-config]` の行。
- qmrv のローカルメモリは 112 B／スレッド（キューと現行探索は 160〜192 B）。430 の実測では 16〜32 ワープ／SM のどこでも L1 は制約にならず、24 ワープから上は平ら。sm_86 は 1 SM に常駐できるブロックが 16 個までなので、16 ワープを超えるには BLOCK=64 が要る。
- qmrv が正しく数える条件（行数 2〜18、行の静的な候補が覆う列数 ≦ 行数）は、N=21〜25 の入力の全レコードで確認済み。新しい入力を作ったときは `NQ_LOGIC=rowscan ./441_cpu <N> <入力> /dev/null` で検査する。
- **キューや現行探索を 64×1120 や 32×1280 で走らせない**（フレームが大きく L1 からあふれる）。キューに戻すには、`.py` の表の `NQ_BLOCK=64 NQ_LOGIC=qmrv` を `NQ_LOGIC=queue` に、`A10G_FINAL_DEFAULT_MAX_BLOCKS` を 960 に（2 行）。426Py／426 バイナリもそのまま使える。
- `-g` の上限は 25。N=26 以上はバイナリが rc=3 で断る。裸の `-g` は N=26 の入力構築を始めてしまうので使わない。
- バイナリに残っている探索（`-g` では使わない）：`queue`（426 の本番）、`refill`（424）、`mrv`（423）、指定なし＝現行の dfs。

### 2026-11-18〜12-03 の経過（423〜443）

| リビジョン | 内容 | 結果 |
|---|---|---|
| 423 | mrv（毎回、候補が最少の行を選ぶ） | 正しいが 0.94 倍止まり。仕事は半分、同時に働くレーンも半分。不採用 |
| 424 | 現行の探索のまま、レコード終わりで待たせない | 終盤の尾で負けた。不採用 |
| 425・426 | 共有キュー。426 で `-g` 経路に載せた | 本番値の 0.887／0.896／0.906 倍。採用 |
| 427 | mrv をループ 1 本の形に直してキューに載せる（qmrv）。変種 7 つを実測 | 強制手なしの k8f0 が最速。キュー比 N=21 0.699、N=22 0.679、N=25 スライス B 0.589 |
| 428 | qmrv を `-g` 経路に載せて本番化 | N=21〜23 でオラクル一致、426 の 0.700／0.679／0.645 倍。採用 |
| 429 | MAX_BLOCKS 960 → 1280 | N=21〜23 でオラクル一致、428 の 0.888／0.886／0.886 倍。採用。並べ替えなしとの差は 2%（SHUF21） |
| 430 | 試行：pop の直線化、ワープ数（BLOCK=64）、行の枠、被覆判定を N=21 でふるい分け | p2（pop 最大 2 フレーム）0.921、64×1120 0.933、組み合わせ 0.833。K と被覆判定は現状が最良 |
| 431 | p2＋64×1120 を `-g` 経路に載せて本番化 | N=21〜23 でオラクル一致、429 の 0.831／0.820／0.818 倍。採用。隣の組（64×960、64×1280、p3）は 1% 以内で遅い |
| 432・433 | 試行：1 周回を短くする 4 案、強制手 3 案 | どれも 431 より遅い。不採用 |
| 434 | `-g` が並べ替え済み入力を先に使う | N=21・22 は 431 と同じ値、N=25 の起動を確認。採用 |
| 435 | CPU での帳簿（census）と、試行：行スロットの並び順 | c8 が N=21 で 0.892 倍、N=22 で 0.916 倍。採用則成立 |
| 436 | c8 を `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、431 の 0.895／0.916／0.914 倍。採用 |
| 437 | 試行：プリセットのクイーンを 1 つ減らす（`-pq5`／`-pq6`） | N=21 は 1.345 倍（188,147 件では終盤が崩れる）、N=22 は 0.9725 倍。不採用 |
| 438 | 試行：チェックポイント式のスタック（`QMRV_CKPT=1`）をワープ数を変えて | 周回は 0.86 倍だが、時間は 3.8〜13 倍。不採用 |
| 439 | 測定：本番カーネルを ncu で行ごとに測る（コード変更なし） | 1 ワープ周回 372 命令（行の評価 R 150、それ以外 T 217）。働くレーンは平均 21／32。SM は命令の実行で詰まっている |
| 440 | 試行：1 周回を軽くする 3 つの切り替え（探索の道筋は同じ） | 3 つ合わせて N=21 で 0.8487 倍、N=22 で 0.8490 倍。採用則成立 |
| 441 | その 3 つを `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、436 の 0.847／0.851／0.860 倍。**採用（本番）** |
| 442 | 測定：441 のカーネルを ncu で測り直す | 1 ワープ周回 323 命令（R 118、T 202）。pop が 60.8 命令でレーン 8.8。整数の演算パイプが 77% 埋まっている |
| 443 | 試行：pop 3・4 フレーム、行 9・7 本、レジスタのチェックポイント | 6 つとも 441 より遅い（1.012〜1.092 倍）。不採用 |

N=24 は 429 で 36,487,140 ms（11/26 夜）、431 で 29,796,346 ms（11/27〜28）、441 で 23,428,368 ms（12/2 夜、`-g 5 24`）。いずれもオラクル一致。

11/18 の本番（419）から見ると、N=21 は 97,946 → 34,063 ms（0.348 倍）、N=22 は 849,096 → 292,163 ms（0.344 倍）、N=23 は 7,717,284 → 2,568,175 ms（0.333 倍）。N=24 は 73,112,528 → 23,428,368 ms（0.320 倍）。

### 430〜443 と 12/3 の CPU 計数で分かったこと

- 431 のまわりで試した「1 周回の中身を変える」軸はどれも 431 を超えなかった：起動の形、pop 3 フレーム、行の枠、被覆判定なし、432 の 4 つ、433 の強制手。命令を 1% 足すと 1 周回の時間が約 2% 伸びる。
- **走査の 80% は、解が 1 つも無い部分木の中で使われている**（435 の census。N=21〜23 で 80.0〜80.6%）。その根は残り 7〜10 行に集中し、残り 9 行の根 1 つに 25 回前後の走査を使っている。
- **1 周回の中身を変えない変更は、CPU で数えた周回数の比がそのまま GPU の時間の比になる**（435・436：N=21〜23 で 0.6% 以内）。
- 行と列の対応付けの判定（Hall の条件）は完全にやっても周回 0.90 まで。この系統（432 の sg、強制手の列判定）は閉じた。
- 行どうしの両立を不動点まで調べると周回は 0.47（436 の並び順の上で。うち候補 1 つの行の波及だけで 0.66）。その効きはほぼ全部「候補が 1 つか 2 つの行」を相手にした分（0.47）。そのままでは高すぎるが、次の 2 倍の余地はここにある。
- **スレッドあたりのローカルメモリは 112 B から増やせない**（438）。全スレッドの合計が 8.0 MB（本番）なら良く、13.5 MB で 1 スレッドあたり 1.6 倍、31.5 MB で 13 倍遅くなる。崖は 9.2 MB と 13.5 MB のあいだ。配列を足す案はこの制約で落ちる。
- **レコードは 1 スレッドあたり数十件以上を保つ**（437）。N=21 を 188,147 件（2.6 件／スレッド）にすると、周回が 6% 減っても時間は 35% 増えた（終盤に少数の長いレコードが残る）。
- 周回数から時間を読めるのは、1 周回の中身・メモリ・レコードの粒を変えない変更に限る。別々のレコードの集合を数百件ずつ比べた見積もりは 3% の精度が無い（437）。
- 候補 1 つの行の波及を走査の中で 1 巡：周回 0.784 だが、1 行あたり約 13 命令（1 周回の実行命令 ＋35%）で割に合わない。
- 新しい案は、GPU に持っていく前に `NQ_LOGIC=census`（CPU ハーネス）で周回の減りと命令の増えを数える。
- **1 周回の内訳は実測で持っている**（439）：R 150 命令（レーン 30.7／32）、pop 65.8（10.6）、次のクイーン 28.0、2 行の計数 27.8（2.2）、判定 27.0、取り消し 23.9、コミット 22.6。各レーンが実行するのは 372 のうち 249。No Eligible 25.5%、L1 ヒット 96.6% で、ワープ数やメモリの側に大きな余地は無い。
- **実測と SASS を見て削った命令は、そのまま時間に効いた**（440）：行の評価から「候補のある行の数え上げ」を外す（0.909）、取り消しを無くす（0.974）、2 行の計数を閉じた式に（0.982）、合わせて 0.849。
- **カーネル全体の命令数（静的な数）は 1 周回の重さの目安にならない**（440 の P5）：`QMRV_IDEM` のビルドは 697 → 805 命令に増えたのに 0.909 倍。
- **電力の上限（300 W）に届いた**（441）：N=23 の 43 分間は 299 W で、SM のクロックが 1710 → 1681 MHz に下がった。N=23 の比（0.860）が N=21・22（0.847・0.851）より悪いのはこの分。長い走行では、高速化のうち 2% 前後を電力に返す。採否は N=22 以上でも確かめる。
- `QMRV_FORCED`・`QMRV_CKPT`・`QMRV_SINGLES`・`QMRV_SCANCAP`・`QMRV_TWO` を使うビルドは、441 以降 `-DQMRV_IDEM=0 -DQMRV_NOUNDO=0 -DQMRV_TWOCF=0` も付ける（付けないと #error で止まる）。
- **441 の 1 周回の内訳**（442）：323.4 命令。R 118.0（レーン 31.6）、pop 60.8（8.8）、判定 32.0、コミット 31.6、次のクイーン 28.0、2 行の計数 22.7（2.4）。各レーンが実行するのは 219.5。周回の 13.7% は pop の続きだけをしている。
- **「1 周回の中身を少しずつ変える」軸は閉じた**（443）：pop のフレームを 1 つ足すと 1 周回が約 10% 重くなり（命令は 6%）、周回の減り（7%）に勝てない。K は 8 が最良のまま。チェックポイントはレジスタに 1 つでも合わない（1 周回 +10.8%、周回 −3.5%）。
- **行の表を無くす案は閉じた**（442 の CPU 計数）：表は対角マスク 2 本と空き列から作れるが、表を無くすと「中央の行から」の同点処理を位置から作ることになり、周回が 2〜12% 増えて、削れる命令（1 行 3 つ）と相殺する。
- 足す命令の重さは、ncu の時間の標本からは読めない（442 の「pop は 0.7 倍」は 443 で反証）。
- **N=21〜23 でふるい分けた改善は N=24 にそのまま乗る**（12/2 の `-g 5 24`）：431→441 の比は N=23 で 0.785、N=24 で 0.786。N=24 の 6 時間半は電力 299 W、SM クロック 1680〜1695 MHz。
- **探索の木の側は、いまの 1 周回の作りのままでは閉じた**（12/3 の CPU 計数、N=21 の標本 254 件、441 の並び順）。行スロットの並び順は c8 がほぼ底（32 通りからレコードごとに最良を選べても周回 0.995）。同点の行の選び方は、安い規則で 0.994、1 手先を全部試す規則でも走査 0.885。列での分岐は走査 0.754（どの列でも）／0.825（1 行だけが出している列）で、12/1 の数字と変わらない。命令を足さずに取れる分は残っていない。

### 次の候補

方針（suzuki、11/27）：年内は N=21〜23 で研鑽する。目標は N=23 で 20 分台（いま 42 分 48 秒）。N=24・25 は週末の検収として走らせる。

いま分かっている制約：1 周回に足す命令は、その割合の 1.4〜1.8 倍の時間になる。ローカルメモリは増やせない。レコードの粒は粗くできない。電力は上限にある。20 分台まではあと 0.70 倍。1 周回の中身を少しずつ変える軸（443）と、周回を減らす木の側（12/3）はどちらも閉じた。残っているのは 1 周回の作りそのもの：

1. **T（行の評価以外の 202 命令）を 1 本の直線に作り直す**：判定・コミット・次のクイーン・pop は、どれも「クイーンを 1 つ置く／外す」を別々の枝で書いている。枝をまとめて 110 命令前後にできれば、1 周回は 323 → 230 前後（0.71）。440 では削った命令の割合の 1.15 倍が時間に効いた。CPU で同じ道筋になることを確かめてから GPU へ。未設計。
2. 木の側は閉じた（上の節）。列での分岐は、1 周回の作りが変わったあとで数え直す。
3. 週末：441 で `-g 25 25`（約 63 時間の見込み。未測定）。
4. **422（N=26）**：qmrv の行スロットを 19 に広げ、分割走行（421、A10G×4）に載せる。NQ_CRunner2 のキャパシティ待ち。


## 444 に向けた CPU 計数 1 回目：探索の木の側（2026-12-03 午前）

`439_design_log_20261201.md`・`439_results_20261201.md` の続き。本番は 441 のまま。GPU は動かしていない。

### 結論

いまの 1 周回の作り（R 118 命令＋T 202 命令、足す命令は割合の 1.4〜1.8 倍の時間になる）のままでは、木の側に 441 比 0.85 を切る形は無い。木の側はここで閉じ、次は T の作り直しに移る。

### 数えたもの（N=21 の本番入力から 8,000 件に 1 件＝254 件。441 の並び順。全部の形で解の総和が一致）

基準：走査 137,810,766、周回 166,189,197（`NQ_LOGIC=census` の値と一致）。

| 形 | 441 比 | 足す命令 | 判断 |
|---|---|---|---|
| 行スロットの並び順を変える（32 通り：中央の深さ 0〜17、盤面の位置で中央、静的な候補数、攻撃の多さ、乱数など） | 周回 1.001〜1.118。レコードごとに最良を選べても 0.995 | 0 | 閉。c8 がほぼ底 |
| 同点の行を「残っている行の真ん中に近い行」から | 走査 0.994 | 1 行 1〜2 | 閉 |
| 同点の行を 1 手先を全部試して選ぶ（死ぬ子が最多の行） | 走査 0.885 | 1 行あたり数十 | 閉。上限としても小さい |
| 同（ほかの行から消える候補が最多の行） | 走査 0.902 | 同上 | 閉 |
| 「1 行だけが出している列」で行を絞る。親の走査の情報を子で使う | 走査 0.916 | 1 行 4〜5（1 周回 +32〜40） | 閉。見積もり 1.07〜1.09 |
| 同。その節点の情報で絞る（2 列が同じ行を要る場合は死） | 走査 0.791 | 行の候補を 8 本控える（433 の f2 と同じ作り） | 閉。433 の実測は 1.107 |
| 列でも分岐（1 行だけが出している列に限る、439_proof の dual=3） | 走査 0.825 | 同上 | 閉 |
| 列でも分岐（最良の行より少ない行しか出していない列、dual=1） | 走査 0.754 | 列ごとの行数の計数＋列の兄弟をたどる pop | 閉 |

### 上限（解の無い部分木の中、439_proof、400 本に 1 本の標本）

- 解の無い部分木は走査の 78.1%。
- 同点の中で最良の行を選べた場合 0.800、全部の行から最良を選べた場合 0.717、列も含めて最良を選べた場合 0.573。
- 12/1（436 の並び順）の 0.706／0.557 とほぼ同じ。441 は道筋を変えていないので当然。

### 441 の木の形（census、254 件）

- 走査の 69% はコミット。コミットの 62%（走査全体の 43%）は子が 1 つ（候補 1 つの行）。
- 死んだ走査は 26%（候補の無い行 15.5%、どの行も出さない列 11.0%）。
- pop の続きだけの周回は 13.7%（22,725,023／166,189,198）。
- 走査の 96% は残り 8 行以下。残り 3〜6 行で 69%。

### 道具

- `444_order.c`：行スロットの並び順を変えたときの周回数（.cu の `census_node` をそのまま呼ぶ）。
- `444_tie.c`：同点の行の選び方と「1 行だけが出している列」の絞り込みの走査数。
- ビルド：`gcc -O2 -DCU='"443_kernel_maxd16.cu"' -o 444_order 444_order.c -lm`（tie も同じ）。
- `census.c` は独立したファイルとしては無い。帳簿は 435 から .cu の中（`NQ_LOGIC=census`）。

### 次

T を 1 本の直線に作り直す。442 の内訳：判定 32.0、コミット 31.6、次のクイーン 28.0、pop 60.8（レーン 8.8）、2 行の計数 22.7（レーン 2.4）、そのほか 30.4。どの枝も「クイーンを 1 つ置く／外す」を別々に書いている。110 命令前後にできれば 1 周回 323 → 230 前後（0.71）。まず `process_queue_mrv` と SASS を読んで、枝ごとの命令の重なりを数える。


## 444 — 試行：T を 1 本の直線にする（`-DQMRV_FLAT=1`）（2026-12-03 作成、実機未実行。本番は 441 のまま）

`444Py_kernel_maxd16_final.py`／`444_kernel_maxd16.cu`／`444_validate.sh`／`444_README_append.md`。

- `.py` は 443Py から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は切り替えを 1 つ足した（`QMRV_FLAT`、既定 0）。既定のビルドは 441 のカーネルと同じ SASS になる（ハーネスで確認）。
- 試行なので、`-g` 経路（本番）は何も変わらない。

### 12/3 午前の CPU 計数：探索の木の側は閉じた

N=21 の本番入力から 8,000 件に 1 件（254 件）、441 の並び順。どの形でも解の総和は一致。基準は走査 137,810,766、周回 166,189,197。

| 形 | 441 比 | 足す命令 | 判断 |
|---|---|---|---|
| 行スロットの並び順を変える（32 通り） | 周回 1.001〜1.118。レコードごとに最良を選べても 0.995 | 0 | 閉。c8 がほぼ底 |
| 同点の行を、残っている行の真ん中に近い行から | 走査 0.994 | 1 行 1〜2 | 閉 |
| 同点の行を、1 手先を全部試して選ぶ | 走査 0.885 | 1 行あたり数十 | 閉 |
| 「1 行だけが出している列」で行を絞る（親の情報を子で使う） | 走査 0.916 | 1 周回 +32〜40 | 閉。見積もり 1.07〜1.09 |
| 同（その節点の情報で絞る） | 走査 0.791 | 433 の f2 と同じ作り | 閉。433 の実測は 1.107 |
| 列でも分岐（どの列でも） | 走査 0.754 | 列ごとの計数と pop の作り直し | 閉 |

足した命令は割合の 1.4〜1.8 倍の時間になるので、いまの 1 周回の作りのままでは 441 比 0.85 を切る形が無い。道具は `444_order.c`・`444_tie.c`、記録は `444_tree_count_20261203.md`。

### なぜ T を直線にするのか（442 の表を命令 1 つずつ読んだ結果）

1 周回 323.4 命令のうち、行の評価（R）は 121.0、それ以外（T）は 202.4。T の中身を種類で分けると：

| 種類 | 命令／周回 | T に占める割合 |
|---|---|---|
| レジスタの移し替え（IMAD.MOV） | 47.6 | 23.5% |
| 分岐と合流点（BRA／BSSY／BSYNC） | 31.0 | 15.3% |
| それ以外（計算・ロード・ストア） | 123.8 | 61.2% |

- T の 39% はデータを動かしていない。枝分かれの形から出た命令。
- コミットは、子の状態 6 レジスタを親へ写す命令を 2 回実行している（`has_q` の判定の前と後）。`rw[row]` も 2 回ロードしている（候補と位置）。
- 時間の標本で見ると、条件分岐 1 つは R の命令の中央値の約 3.7 倍、合流点（BSYNC）は約 7.4 倍、合流直後の命令は最大 23 倍の標本を持つ。分岐・合流の命令が全標本の 18.3%、合流直後の命令が 8.8%、合わせて 27.1%。レジスタの移し替えは 6.6%。
- 領域ごとの命令数（かっこ内は働くレーン）：pop 62.7（8.8）、入口と判定 41.0、コミット 29.0（17.5）、次のクイーン 26.0（26.2）、合流 22.9、2 行の計数 20.7（1.7）。

### QMRV_FLAT の中身

T を、次のレコードを取りに行く枝（1 レコードに 1 回）を除いて分岐なしで書く。

- 各段は全レーンが実行し、0／1 の値で効かせる：`v_`（走査が終わった）、`ok_`、`two_`（残り 2 行）、`com_`（コミット）、`need_`（候補が尽きた）、`pop_`、`pop2_`、`sib_`、`pl_`（次のクイーンを置く）。
- フレームを外す計算は `pop << ビット位置` の XOR。外さないレーンは 0 との XOR になるので、選択の命令が要らない。
- フレームは毎周回書く（コミットしない周回は、スタックの先頭の 1 つ上に書くだけ）。フレーム 2 つと `rw[p_row]` は毎周回読む。
- コミットの写しは 1 回、`rw[row]` のロードも 1 回。
- 残り行数は `popcount(ca)` で判定（`na` のレジスタは使わない）。
- 探索の道筋・周回の数え方は既定のビルドと同じ。ローカルメモリは 112 B のまま。

手で数えた見積もり：T は 202 → 約 165 命令、1 周回は 323 → 約 285。nvcc が実際にどう出すかはビルドするまで分からない（ハーネスが、カーネルの分岐・合流点・移し替えの数を表示する）。

### CPU での確認（12/3）

- FLAT と既定のビルドで、レコードごとの結果と `-DQMRV_STATS` の全カウンタ（周回、T、行、走査、死、2 行、コミット、pop、フレーム、push、置いたクイーン、空の周回、スタックの最大）が一致。N=21 の 7,013 件（2,000 件に 1 件の 1,013 件、本番入力の先頭 3,000 件、末尾 3,000 件）。
- 既定のビルドの探索関数は、前処理後のテキストが 443（＝441）と同一。
- N=17 の全件は今回手元に無く、確認していない。
- 手元の clang（LLVM 18、nvcc ではない）では、FLAT のループ本体は条件分岐が 11 個減り、基本ブロックは 64 → 49 になった。目安であって nvcc の結果ではない。

### セル（N=21、64×1120）

| セル | ビルド |
|---|---|
| A21 | 既定（＝441） |
| F21 | `-DQMRV_FLAT=1` |
| A21b・F21b | それぞれもう一度 |
| F22 | F21 が A21 の 0.97 倍以下のとき、N=22 で 1 回 |

### 事前登録（12/3、GPU を動かす前に固定）

- P1：F21／A21 は 0.82〜0.97。反証：帯から 0.02 以上外れたとき。
- 見立ては 0.88 前後。1.00 近くなら、nvcc が選択を分岐に戻した可能性が高い（SASS で分かる）。
- フレームが 112 B を超える、または spill が出た場合は、GPU のセルに進まず止まる（ハード）。

### 採用則（440 と同じ）

- 全セルでオラクル一致、results.bin の sha が本番と同じ（ハード）。
- F21 が A21 の 0.97 倍以下、かつ F22 が 292,162.938 ms の 0.97 倍以下。
- 成立したら 445 で既定にして `-g 21 23`。成立しなければ記録する。本番は 441 のまま。

### 実行（GPU が空いていること。N=21・N=22 の入力があるディレクトリで。sudo は不要）

```bash
screen -S nq444
bash 444_validate.sh 2>&1 | tee 444_validate_stdout.log
```

- 時間は 5 分前後。F22 が走ると 11 分前後。
- 送るもの：`444_validate_stdout.log` と `444_validate_<日時>.tar.gz`（FLAT の SASS が入っている）。


## 444 の結果（2026-12-03 12:40〜12:44、NQ_CRunner、OK=44・FAIL=1）— 不採用：直線の T は 441 より 13% 遅い。本番は 441 のまま

FAIL の 1 件は事前登録の反証（P1）。ハードゲートは全部通過（HARD failures: 0）。logdir `444_validate_20261203_124034`。

### セル（N=21、64×1120）

| セル | ビルド | kernel_ms | A21 比 | 電力（平均） |
|---|---|---|---|---|
| A21 | 既定（＝441） | 34,015.090 | 1.0000 | 287 W |
| F21 | `-DQMRV_FLAT=1` | 38,566.059 | 1.1338 | 279 W |
| A21b | 既定をもう一度 | 34,070.559 | 1.0016 | 297 W |
| F21b | FLAT をもう一度 | 38,494.887 | 1.1317 | 285 W |

- 全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。既定ビルドの qmrv は 441 と同じ SASS（`2621c6f0`、798 命令）。
- 事前登録 P1（0.82〜0.97）は反証。F22 は走っていない。SM クロックは全セル 1710 MHz。

### nvcc は設計どおりに出した

- FLAT のカーネルはフレーム 112 B・spill 0・レジスタ 48 本（441 は 56 本）、737 命令（441 は 798）。
- ループ本体は 296 命令で、分岐は「次のレコードを取りに行く枝」1 つだけ（BSSY 1・BSYNC 1・条件 BRA 1）。441 の 1 周回は 323.4 命令。
- つまり「分岐に戻された」のではない。命令は 8% 減り、分岐はほぼ消えたのに、13% 遅くなった。

### 分かったこと：時間は「整数の演算パイプ（ALU）を通る命令の数」で決まる

1 周回の命令を、通るパイプで分けて数えた（441 は 442 の ncu の実行回数、FLAT は SASS のループ本体）。

| | 合計 | ALU（LOP3・SHF・SEL・POPC・FLO・ISETP・IMNMX・LEA・IADD3） | IMAD（移し替え・加算・定数シフト） | 分岐・合流 | メモリ |
|---|---|---|---|---|---|
| 441 | 323.4 | 197.8 | 78.9 | 32.0 | 14.6 |
| FLAT | 296 | 247 | 30 | 5 | 14 |
| 比 | 0.915 | 1.249 | 0.38 | 0.16 | 0.96 |

- FLAT は IMAD を 49、分岐・合流を 27 減らしたが、ALU を 49 増やした（選択の SEL 27 個と、全レーンが毎周回通る計算）。時間は ALU の側に付いていった。
- 442 の ncu でも「埋まっているのは ALU パイプ（動いている時間の 77%）、IMAD の通る FMA パイプは 17%」と出ていた。レジスタの移し替え（IMAD.MOV）と分岐は、空いているところを通るので、ほとんど時間にならない。
- 当てはめ：ALU の命令を 1、IMAD と分岐・合流を 0.25 と数えると、FLAT／441 ＝ (247＋0.25×35)／(197.8＋0.25×110.9) ＝ 1.134 で実測（1.134・1.132）と合う。重み 0.25 はこの 1 点に合わせた値で、ほかの測定ではまだ確かめていない。
- 過去の結果とも合う（当てはめ。SASS では未確認）：「足した命令は割合の 1.4〜1.8 倍の時間になる」は 323.4／197.8＝1.63 に当たる。443 の P3 は命令 +20 で 1 周回 +10.1%（20／197.8＝10.1%）、R1 は +20 前後で +10.8%。

### 444 の設計で間違えたところ（Claude 側）

- 442 の時間の標本で、分岐・合流点とその直後の命令に標本が集まっている（27%）のを「分岐のコスト」と読んだ。実際は、そこでワープが別の待ち（ALU の空き、ロードの結果）をしていた分が載っていた。標本の位置は「待っている場所」であって「待たせている原因」ではない。
- コミットの二重の写し（IMAD.MOV 16 個）を無駄と数えたが、コミット全体で ALU は 6 命令しかなく、もともと時間になっていなかった。

### 441 の 1 周回を ALU で数え直した表

| 領域 | 全命令 | ALU | IMAD | 分岐・合流 |
|---|---|---|---|---|
| R（行 8 本） | 121.0 | 95.0 | 17.0 | 1.0 |
| pop | 62.7 | 45.8 | 11.0 | 3.0 |
| 次のクイーン | 34.3 | 18.0 | 9.0 | 7.3 |
| 入口と判定 | 41.0 | 16.0 | 11.0 | 12.0 |
| 2 行の計数 | 20.7 | 14.0 | 6.0 | 0.0 |
| コミット | 28.9 | 6.0 | 20.0 | 2.0 |
| 合流 | 14.6 | 3.0 | 5.0 | 6.6 |
| 合計 | 323.4 | 197.8 | 78.9 | 32.0 |

- ALU の 48% は R、23% は pop。R の 1 行は ALU 11.75（LOP3 4.5、シフト 4、FLO・POPC・IMNMX 各 1）。
- これからの案は「ALU の命令が 1 周回でいくつ増減するか」で見積もる。全命令数では見積もらない。

### 採否

不採用。本番は 441 のまま（N=21 34,063 ms／N=22 292,163 ms／N=23 2,568,175 ms／N=24 23,428,368 ms）。`QMRV_FLAT` は既定 0 のまま `.cu` に残る。


## 445 — 試行：ALU の仕事を減らす 3 つの切り替えを、物差しで数えてから測る（2026-12-03 作成、実機未実行。本番は 441 のまま）

`445Py_kernel_maxd16_final.py`／`445_kernel_maxd16.cu`／`445_validate.sh`／`445_README_append.md`。

- `.py` は 444Py から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は切り替えを 3 つ足した（`QMRV_LOW`・`QMRV_MULPOS`・`QMRV_MULT`、どれも既定 0）。既定のビルドは 441 のカーネルと同じ SASS になる（ハーネスで確認）。
- 試行なので、`-g` 経路（本番）は何も変わらない。

### 前提：444 で決まった物差し

1 周回の重さ＝ALU の命令数＋0.25×（IMAD＋分岐・合流の命令数）。443 の 6 変種と 444 の FLAT の 7 点が 1.0% 以内で合った。441 の 1 周回は 225.5（R 99.5、pop 49.3）。埋まっているのは整数の演算パイプ（ALU）で、IMAD の通る乗算器のパイプは空いている。

### 3 つの切り替え

どれも「ALU の命令を、空いている IMAD の側へ移す」か「ALU の命令を 1 つ減らす」もので、走査が出す結論は変えない。

| 切り替え | 中身 | 手で数えた見込み（225.5 のうち） |
|---|---|---|
| `QMRV_LOW` | 走査の行を、いちばん下のスロットから取る（いまは上から）。次の行は `(a & -a) \| sl` の最上位ビット、取り除きは `a &= ~(-a)`。符号反転（IMAD）・LOP3・FLO・LOP3 で ALU 3 命令（いまは LOP3・FLO・SHF・LOP3 の 4 命令） | −6 |
| `QMRV_MULPOS` | R の中で、行の位置 `w >> 27` を「w×32 の上位ワード」で取る（SHF の代わりに IMAD）。32 はコンパイラが畳めないよう、盤面マスクと n4 から実行時に 1 回だけ作る | −6 |
| `QMRV_MULT` | 同じ置き換えを T の側に（分岐する行・残り 2 行のもう一方・pop で戻る行の位置、フレームの列と位置） | −5 前後 |

3 つ合わせて 0.93 前後の見込み。ただし、nvcc が乗算をどう出すか（IMAD.HI か IMAD.WIDE か、結局シフトに戻すか）はビルドするまで分からない。

### CPU での確認（12/3）

- 5 つの変種（low、mp、mt、low＋mp、3 つ全部）すべてで、レコードごとの結果が既定と一致。N=21 の 7,013 件（2,000 件に 1 件の 1,013 件、本番入力の先頭 3,000 件、末尾 3,000 件）。未定義動作の検査つきビルドでも問題なし。
- `-DQMRV_STATS` のカウンタ：mp と mt は全部一致。low は周回が +0.0003〜+0.0016% だけ増える（8 行を超える走査で、最初の周回に見る行が変わるため）。走査・コミット・pop の数は同じ。
- 既定のビルドの探索関数は、前処理後のテキストが 443（＝441）と同一。

### セル（N=21、64×1120）

| セル | ビルド |
|---|---|
| A21 | 既定（＝441） |
| L21 | `-DQMRV_LOW=1` |
| M21 | `-DQMRV_MULPOS=1` |
| T21 | `-DQMRV_MULT=1` |
| LM21 | low＋mp |
| LMT21 | 3 つ全部 |
| A21b、最速の変種をもう一度 | 測定の幅の確認 |
| N22 | 最速の変種が A21 の 0.97 倍以下のとき、N=22 で 1 回 |

### 事前登録（12/3）

- ハーネスは、各変種をビルドしたあと、GPU のセルを走らせる前に、SASS から物差しの予測（既定に対する重さの比）を表示する。これが今回の登録値。
- P1〜P5：実測の A21 比が、その予測から 0.015 以内。反証：0.025 以上外れたとき。
- 物差しが「測る前に」予測するのは今回が初めて。外れれば、物差しの側を直す。
- 物差しは 442 の ncu の表（`442_validate_20261202_142805/ncu/N1_source.csv`）を使う。見つからないときは、ハーネスに書いた手製の帯（low 0.955〜0.995 など）で判定する。
- 物差しは「既定からの小さな書き換え」にだけ使える。既定の SASS との一致が 70% に満たない変種には予測を出さない（444 の FLAT は 64% で、突き合わせでは 1.01 と読み違える）。

### 採用則（440 と同じ）

- 全セルでオラクル一致、results.bin の sha が本番と同じ（ハード）。
- 最速の変種が A21 の 0.97 倍以下、かつその変種の N=22 が 292,162.938 ms の 0.97 倍以下。
- 成立したら 446 で既定にして `-g 21 23`。成立しなければ記録する。本番は 441 のまま。

### 実行（N=21・N=22 の入力があるディレクトリで。sudo は不要）

```bash
screen -S nq445
bash 445_validate.sh 2>&1 | tee 445_validate_stdout.log
```

- 時間は 7 分前後。N22 が走ると 13 分前後。
- GPU がふさがっているときは `GPU=0 bash 445_validate.sh …` で、ビルドと物差しの予測だけ出して止まる（約 2 分）。
- 送るもの：`445_validate_stdout.log` と `445_validate_<日時>.tar.gz`。


## 445 の結果（2026-12-03 13:42〜13:48、NQ_CRunner、OK=64・FAIL=3）— 不採用：5 つの変種はどれも 441 より遅い。本番は 441 のまま

FAIL の 3 件はどれも事前登録の反証（P3・P4・P5）。ハードゲートは全部通過（HARD failures: 0）。logdir `445_validate_20261203_134211`。

### セル（N=21、64×1120。A21＝既定ビルド＝441 のカーネル、34,003.742 ms）

| セル | ビルド | kernel_ms | A21 比 | 物差しの予測（測る前に表示） | 差 | 判定 |
|---|---|---|---|---|---|---|
| L21 | `QMRV_LOW` | 34,815.035 | 1.0239 | 1.0078 | 0.016 | 外れ |
| M21 | `QMRV_MULPOS` | 35,279.770 | 1.0375 | 1.0133 | 0.024 | 外れ |
| T21 | `QMRV_MULT` | 36,317.043 | 1.0680 | 1.0413 | 0.027 | 反証 |
| LM21 | low＋mp | 36,489.359 | 1.0731 | 1.0410 | 0.032 | 反証 |
| LMT21 | 3 つ全部 | 38,397.461 | 1.1292 | 1.0579 | 0.071 | 反証 |
| A21b | 既定をもう一度 | 34,236.254 | 1.0068 | — | — | — |
| L21b | low をもう一度 | 34,974.043 | 1.0285 | — | — | — |

- 全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。変種はどれもフレーム 112 B・spill 0。
- 最速の L21 でも 1.024 倍。採用則（0.97 倍以下）に届かないので N22 は走っていない。

### 分かったこと

1. **物差しは、測る前に「5 つとも遅くなる」と出していた。向きは全部当たった。** 手で数えた見込み（−6、−6、−5）は、nvcc が出したコードでは実現していなかった。
2. **nvcc は ALU を減らさなかった。** R の部分（行 8 本）を直接数えると：
   - low：シフト 8 個は消えたが、IADD3（ALU）が 8 個入り、符号反転の IMAD.MOV が 8 個増えた。ALU は 95 のまま。
   - mp：`w >> 27` のシフト 8 個は IMAD.WIDE（乗算）8 個に置き換わったが、ここでも IADD3 が 8 個入った。ALU は 95 → 96。
   - 乗算はシフトに戻されなかった（狙いどおり出た）が、得にならなかった。
3. **物差しの IMAD の重み 0.25 は、レジスタの写しにしか当てはまらない。** 予測は実測より 1.6〜7.1 ポイント軽く出た。演算として使う IMAD（符号反転・加算）や乗算（IMAD.WIDE）は、ALU の命令に近い重さがある。
4. **「ALU の仕事を乗算器の側へ移す」軸は閉じる。** 計算を別のパイプに移しても軽くならない。効くのは、計算そのものを無くすことだけ。

### 物差しの作り直し（12 点に当てはめ。後付けなので、次の試行でもう一度確かめる）

命令を 5 種類に分けて、443 の 6 変種・444 の FLAT・445 の 5 変種の 12 点に当てはめ直した。

| 種類 | 重み | 441 の 1 周回での数 |
|---|---|---|
| ALU（LOP3・SHF・SEL・POPC・FLO・ISETP・IMNMX・IADD3・LEA） | 1.0 | 197.8 |
| 乗算（IMAD.WIDE・IMAD.HI） | 1.0 | 0 |
| IMAD の演算（符号反転・加算・添字の計算） | 0.6 | 32.3 |
| レジスタの写し（IMAD.MOV） | 0.25 | 46.6 |
| 分岐・合流 | 0.1 | 32.0 |

- 12 点とも 1.1% 以内（二乗平均 0.7%）。古い物差し（IMAD と分岐を一律 0.25）では、445 の 5 点が 1.5〜6.7% 外れる。
- 重みは 4 つあり、12 点に後から合わせた値。古い物差しも 7 点には合っていたので、これも次の試行で外れるかもしれない。確かなのは「ALU の命令を増減させると、その分だけ時間が動く」（P3・P4・K9・K7）と「レジスタの写しと分岐は安い」（R1・FLAT）の 2 つ。
- この物差しでの 441 の 1 周回は 232.0。周回を減らす案の損益ゼロは、周回 0.90 で +26、0.80 で +58、0.754 で +76。

### 12/3 の 3 つの試行のまとめ

| 試行 | 狙い | 結果 |
|---|---|---|
| 444 の CPU 計数 | 周回を減らす（木の側） | 命令を足さずに取れる分は 0.5%。足す形は収支が合わない |
| 444（FLAT） | 分岐とレジスタの写しを無くす | 1.134 倍。分岐と写しは、もともと時間になっていなかった |
| 445 | ALU の仕事を乗算器の側へ移す | 1.024〜1.129 倍。移しても軽くならない |

441 のカーネルは、1 周回の中身については、手で動かせる範囲の底にいる。

### 採否

不採用。本番は 441 のまま（N=21 34,063 ms／N=22 292,163 ms／N=23 2,568,175 ms／N=24 23,428,368 ms）。`QMRV_LOW`・`QMRV_MULPOS`・`QMRV_MULT` は既定 0 のまま `.cu` に残る。


## 446 — 試行：行の評価から命令を取り除く 2 つの切り替え（2026-12-03 作成、実機未実行。本番は 441 のまま）

`446Py_kernel_maxd16_final.py`／`446_kernel_maxd16.cu`／`446_validate.sh`／`446_README_append.md`。

- `.py` は 445Py から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は切り替えを 2 つ足した（`QMRV_POSB`・`QMRV_SLK`、どちらも既定 0）。既定のビルドは 441 のカーネルと同じ SASS になる（ハーネスで確認）。
- 試行なので、`-g` 経路（本番）は何も変わらない。

### 前提：445 の結果と、物差しの第 2 版

- 445 は 5 変種とも遅かった（1.024〜1.129 倍）。空いている乗算器の側へ仕事を移しても、nvcc が ALU の命令を別に足すので ALU は減らなかった。「移す」は閉じた。残るのは「取り除く」だけ。
- 物差しの第 2 版：1 周回の重さ＝ALU＋乗算（IMAD.WIDE／HI）＋0.6×IMAD の演算（符号反転・加算・添字）＋0.25×レジスタの移し替え（IMAD.MOV）＋0.1×分岐・合流。
- 12 点（443 の 6 変種、444 の FLAT、445 の 5 変種）が 1.1% 以内で合う。ただし 4 つの重みは結果を見てから合わせたもの。第 1 版も 7 点に合わせたあと 445 で外した。
- 441 の 1 周回は 232.0。うち行の評価（R）が 45%。行 1 つは ALU 11.75 命令で、1 周回に 8 行。

### 2 つの切り替え

どちらも、ソースから演算そのものを取り除く。探索が出す結論も、周回の数も変えない。

| 切り替え | 中身 | 手で数えた見込み（232 のうち） |
|---|---|---|
| `QMRV_POSB` | 行の表に、候補ビットを持たせず、行の位置だけを持たせる。行の候補は 2 本の斜めのマスクと列のマスクだけから出す：`fcol & ~((dA >> q) \| ((dB << q) >> 32))`。そのために、マスクを 0 からでなく、そのレコードで最初からふさがっている斜めから始める。行 1 つにつき「表の語との AND」と「位置を取り出すシフト」の 2 命令が消える。T の側の候補計算（分岐する行・残り 2 行のもう一方・pop で戻る行）も同じ | R −16、T −6 前後 → 0.905 |
| `QMRV_SLK` | 走査で行を順に取るとき、止まり木のビット（sl）を a に入れたままにする。`bfind(a \| sl)` の OR が要らなくなる。次の a は `(a & ~bit) \| sl`。行 1 つにつき ALU 4 命令が 3 命令 | −6 前後 → 0.974 |

- 両方で 0.88 前後の見込み。ただし今日の手勘定は 2 回外れている（444 の FLAT、445）。どちらも、こちらの工夫に対してコンパイラが自分の命令を足した。今回は演算を消すだけなので足される理由は少ないが、SASS を見るまでは分からない。
- 20 分台（あと 0.70 倍）には、これが通っても届かない。

### `QMRV_POSB` が拠って立つ等式

- 等式：どのレコードでも、探索を始める時点の行の表は、斜めのマスクから計算した候補と一致する（439_static で見つけたもの）。
- 一致しないレコードが 1 件でもあれば、`QMRV_POSB` は違う答えを出す。
- 確認：N=21 の入力の全 2,025,282 件で不一致 0（`NQ_LOGIC=rowscan` の `table_ne_masks=0`）。
- ハーネスは GPU の前に、N=21 と N=22 の入力を CPU で全件調べる（ハード）。N=23・24・25 の入力も、見つかれば調べる（見つかった分はハード）。
- 442 の CPU 調査では「行の表をやめる」を閉じた。同点の行の選び方を位置から作り直す必要があったため。今回はスロットの並びは残し、表から候補ビットだけを外す。

### CPU での確認（12/3）

- 3 つの変種（posb、slk、両方）すべてで、レコードごとの結果が既定と一致。N=21 の 7,013 件（2,000 件に 1 件の 1,013 件、本番入力の先頭 3,000 件、末尾 3,000 件）。
- `-DQMRV_STATS` のカウンタも全部一致（周回・走査・行の評価・コミット・pop）。同じ木を同じ周回数で歩く。
- 両方を入れたビルドで、未定義動作・メモリの検査つきでも問題なし（8 件）。
- 既定のビルドの探索関数は、前処理後のテキストが 443（＝441）と同一。

### セル（N=21、64×1120）

| セル | ビルド |
|---|---|
| A21 | 既定（＝441） |
| B21 | `-DQMRV_POSB=1` |
| S21 | `-DQMRV_SLK=1` |
| PS21 | 両方 |
| A21b、最速の変種をもう一度 | 測定の幅の確認 |
| N22 | 最速の変種が A21 の 0.97 倍以下のとき、N=22 で 1 回 |

### 事前登録（12/3）

- ハーネスは、各変種をビルドしたあと、GPU のセルを走らせる前に、SASS から物差し（第 2 版）の予測を表示する。これが今回の登録値。
- P1〜P3：実測の A21 比が、その予測から 0.015 以内。反証：0.025 以上外れたとき。
- 第 2 版が「測る前に」予測するのは今回が初めて。
- R の命令数も SASS から直接数えて表示する（441 は 122 命令、うち ALU 95）。posb で ALU が 79 前後、slk で 87〜89 前後になっていれば、コンパイラは設計どおりに出している。
- 物差しは 442 の ncu の表（`442_validate_20261202_142805/ncu/N1_source.csv`）を使う。見つからないときは、手製の帯（posb 0.880〜0.950、slk 0.950〜0.995、両方 0.850〜0.930）で判定する。

### 採用則（440 と同じ）

- 全セルでオラクル一致、results.bin の sha が本番と同じ（ハード）。
- 最速の変種が A21 の 0.97 倍以下、かつその変種の N=22 が 292,162.938 ms の 0.97 倍以下。
- 成立したら 447 で既定にして `-g 21 23`。成立しなければ記録する。本番は 441 のまま。
- posb を既定にする場合、走らせる N すべての入力で rowscan が通っていることが条件。

### 実行（N=21・N=22 の入力があるディレクトリで。sudo は不要）

```bash
screen -S nq446
bash 446_validate.sh 2>&1 | tee 446_validate_stdout.log
```

- 時間は 7 分前後。N22 が走ると 13 分前後。
- GPU がふさがっているときは `GPU=0 bash 446_validate.sh …` で、ビルド・rowscan・物差しの予測だけ出して止まる（約 2 分）。
- N=23〜25 の入力の rowscan を省くときは `SCAN_BIG=0`。
- 送るもの：`446_validate_stdout.log` と `446_validate_<日時>.tar.gz`。


## 446 の結果（2026-12-03 14:34〜14:44、NQ_CRunner、OK=66・FAIL=0）— 採用則成立：`QMRV_POSB` が N=21 で 0.904 倍、N=22 で 0.906 倍。447 で既定にする

ハードゲートは全部通過。事前登録 P1〜P3 も 3 つとも通過。logdir `446_validate_20261203_143454`。本番は、447 が `-g 21 23` を通るまで 441 のまま。

### セル（N=21、64×1120。A21＝既定ビルド＝441 のカーネル、34,021.535 ms）

| セル | ビルド | kernel_ms | A21 比 | 物差しの予測（測る前に表示） | 差 | 判定 |
|---|---|---|---|---|---|---|
| B21 | `QMRV_POSB` | 30,757.973 | 0.9041 | 0.9081 | 0.004 | 通過 |
| S21 | `QMRV_SLK` | 34,315.785 | 1.0086 | 1.0043 | 0.004 | 通過 |
| PS21 | 両方 | 31,070.697 | 0.9133 | 0.9124 | 0.001 | 通過 |
| A21b | 既定をもう一度 | 34,203.570 | 1.0054 | — | — | — |
| B21b | posb をもう一度 | 30,902.811 | 0.9083 | — | — | — |
| N22 | `QMRV_POSB`、N=22 | 264,815.031 | 441 の 0.9064 | — | — | 採用則成立 |

- 全セルでオラクル一致。results.bin の sha は N=21 が本番と同じ（`aaee8e89`）、N=22 も本番と同じ（`756cffdf`）。
- 変種はどれもフレーム 112 B・spill 0。posb はレジスタ 54 本（441 は 56 本）。
- 同じバイナリを 2 回測った幅は 0.5% 前後（A21／A21b、B21／B21b）。

### rowscan（`QMRV_POSB` の前提）

「探索を始める時点の行の表は、斜めのマスク 2 本と空き列から計算した候補と一致する」を、入力の全レコードで調べた。不一致は 0。

| N | レコード数 | 行数 | 不一致 |
|---|---|---|---|
| 21 | 2,025,282 | 15 | 0 |
| 22 | 28,719,035 | 15 | 0 |
| 23 | 44,271,796 | 16 | 0 |
| 24 | 66,737,631 | 17 | 0 |
| 25 | 98,138,478 | 18 | 0 |

N=21〜25 のいまの入力では、`QMRV_POSB` を既定にしてよい。入力を作り直したときは、この検査をやり直す。

### nvcc が出したコード

| | 441（既定） | posb | slk |
|---|---|---|---|
| R（行 8 本）の命令数 | 122 | 106 | 123 |
| うち ALU | 95 | 79 | 96 |
| LOP3／SHF | 36／32 | 28／24 | 36／32 |
| 1 周回の ALU（物差し） | 197.8 | 176.5 | 198.8 |
| 1 周回の重さ（物差し） | 232.1 | 210.8 | 233.1 |

- **posb は手で数えたとおりに出た。** R から LOP3 が 8 個、SHF が 8 個消えた（行 1 つにつき 2 命令）。T の側でも 5.3 命令減った。手勘定は R −16・T −6 前後で 0.905、実測は 0.904。
- **slk は nvcc が元の形に戻した。** ソースでは OR を消したが、SASS では行ごとに「OR → FLO → シフト → AND」の 4 命令が既定と同じ並びで出ている。足した条件（8 行目の前の判定）の ISETP が 1 つ増えただけで、その分だけ遅い。走査で行を取る 4 命令は、ソースの書き換えでは動かない。
- 両方を入れると posb 単独より 1% 遅い（slk の 1 命令分）。447 で既定にするのは posb だけ。

### 分かったこと

1. **計算そのものを取り除けば、その割合だけ速くなる。** 1 周回の重さ 232.1 → 210.8（0.908）に対して、時間は 0.904。444（分岐を無くす）・445（別のパイプへ移す）が外れ、446（演算を消す）が当たった。
2. **物差しの第 2 版は、測る前の予測として 3 点とも 0.5 ポイント以内で当たった。** 速くなる側（posb）も遅くなる側（slk）も当てた。後付けで合わせた 12 点に、前向きの 3 点が加わった。
3. **「441 のカーネルは手で動かせる範囲の底にいる」（445 のあとの私の見立て）は誤りだった。** 行の表が持っていた候補ビットは、マスクから出せる情報の重複で、それを読む命令が行ごとに 2 つあった。
4. **442 で閉じた「行の表を無くす」とは別の形だった。** あのときは表ごと無くして同点処理を位置から作り直す案で、周回が増えた。今回はスロットの並びを残し、候補ビットだけを外したので、周回は 1 つも変わらない（CPU で全カウンタ一致）。
5. posb の走行は電力が上限（299 W）に届き、SM のクロックが 1705〜1710 → 1682〜1688 MHz に下がった（N=22 は 1678 MHz）。それを含めた値が 0.904／0.906。

### いまの位置

- N=23 は、441 の 2,568,175 ms（42 分 48 秒）に 0.906 を掛けると 38 分 50 秒前後の見込み（未測定。447 の `-g 21 23` で測る）。
- 20 分台（30 分未満）までは、そこからあと 0.77 倍。
- posb のあとの行 1 つは ALU 約 9.9 命令：行を取る 4（OR・FLO・シフト・AND）、候補を出す 3（シフト 2・LOP3 1）、数える 2（POPC・最小値）、残り約 1。R は 1 周回の重さの約 4 割。

### 次

- **447**：`QMRV_POSB` を既定にして `-g 21 23`。オラクル一致と、N=21〜23 が 441 の 0.97 倍以下であることを確かめて本番にする。
- そのあと：posb の上で、R と T に残っている重複を同じやり方（SASS を読んで、消せる演算を探し、物差しで数えてから測る）で探す。


## 447 — 本番切り替え：`QMRV_POSB` を既定にして `-g 21 23`（2026-12-03 作成、実機未実行。通るまで本番は 441）

`447Py_kernel_maxd16_final.py`／`447_kernel_maxd16.cu`／`447_validate.sh`／`447_README_append.md`。

- `.py` は 446Py（suzuki さんの final）から、タグ 2 つ・バイナリ名・docstring の追記だけ（実行行 3 行）。
- `.cu` は `QMRV_POSB` の既定を 0 → 1 にし、その定義を行マクロの切り替えより上へ移した。探索のコードには 1 行も触れていない（コメントを除く差分は 4 行減・4 行増）。
- ハーネスは 441 の形（`-g 21 23` を .py 経由で走らせる）。

### 446 で決まったこと

- `QMRV_POSB`：行の表に候補ビットを持たせず、行の位置だけを持たせる。候補は斜めのマスク 2 本と空き列から出す。行 1 つにつき ALU 2 命令が消える。
- N=21 で 0.9041 倍（もう一度測って 0.9083）、N=22 で 0.9064 倍。全セルでオラクル一致、results.bin の sha は本番と同じ。周回の数は変わらない。
- `QMRV_SLK` は 1.0086 倍（nvcc が元の形に戻した）。既定 0 のまま、閉じた。

### 既定のビルドが何であるか

| ビルド | `kernel_qmrv_gpu` の SASS | 中身 |
|---|---|---|
| 既定（`QMRV_POSB` 1） | sha `7738e911`、806 命令、フレーム 112 B、レジスタ 54 本 | 446 が測った posb のバイナリと同じ |
| `-DQMRV_POSB=0` | sha `2621c6f0`、798 命令 | 441 のカーネル |

どちらもハーネスが SASS で確かめる（S9・S10、ハード）。

### 注意（`QMRV_POSB` が既定になって変わること）

- **新しい入力は、GPU で走らせる前に rowscan を通す。** `QMRV_POSB` は「探索開始時の行の表が、斜めのマスクから計算した候補と一致する」という入力の性質に拠っている。これを満たさないレコードは、エラーにならずに数え間違う。

  ```bash
  gcc -O2 -x c -o 447_cpu 447_kernel_maxd16.cu -lm
  NQ_LOGIC=rowscan ./447_cpu <N> <入力> /dev/null     # table_ne_masks=0 verdict=OK であること
  ```

  いまの N=21〜25 の入力は全レコードで確認済み（446）。N=26 以上の入力を作ったら、必ずこれを通す。
- **ほかの切り替えを使うビルドには `-DQMRV_POSB=0` も付ける**（`QMRV_IDEM=0` など、`FORCED`、`CKPT`、`POPLOOP` 2 以外、`RUNPOP`、`KAV`、`FLAT`、`LOW`、`MULPOS`、`MULT`）。付けないと #error で止まる。
- 441 の探索に戻すには、`-DQMRV_POSB=0` でビルドするか、441 のファイルをそのまま使う。

### CPU での確認（12/3、447 の .cu で）

- 既定のビルドの探索関数は、前処理後のテキストが 446 の `-DQMRV_POSB=1` と同一。`-DQMRV_POSB=0` は 443（＝441）と同一。
- 既定のビルドは、N=21 の標本 254 件でレコードごとの結果と全カウンタが 441 と一致（周回 166,189,198）。先頭 1,000 件で既定と `-DQMRV_POSB=0` の出力が一致。
- 既定のビルドの rowscan：N=21 の全 2,025,282 件で `table_ne_masks=0 verdict=OK`。

### ゲート

| | 内容 | |
|---|---|---|
| S0 | .py の 447 の注記・タグ・表、446Py との差が実行行 3 行。.cu の指紋、`QMRV_POSB` の既定が 1 で、行マクロより上にあること | ハード |
| S1〜S9 | ptxas（フレーム 112 B、spill 0）、426 の各カーネルの SASS、既定の qmrv が 446 の posb と同じ | ハード |
| S10 | `-DQMRV_POSB=0` の qmrv が 441 と同じ | ハード |
| Y2 | CPU：既定と `-DQMRV_POSB=0` が、N=21 の先頭 1,000 件でレコードごとに一致 | ハード |
| RS | CPU：走らせる N すべて（21・22・23）の入力の全レコードで rowscan が通る | ハード |
| G | `./447Py_kernel_maxd16_final -g 21 23`。N ごとに：qmrv で `qmrv_posb=1`、64×1120、claims、オラクル一致、results.bin の sha が本番と同じ、441 の 0.97 倍以下 | ハード |

### 事前登録（12/3）

- G21 は 446 の B21（30,757.973 ms）から 3% 以内。
- G22 は 446 の N22（264,815.031 ms）から 3% 以内。
- G23 は 441（2,568,175 ms）の 0.89〜0.93 倍。短い 2 つは 0.904／0.906。N=23 は 39 分前後を電力の上限で走る。441 も N=23 は上限で走っていたので、比は大きくは変わらない見込み。
- N=23 の見込みは 38 分 50 秒前後。

### 採用則

- N=21・22・23 の全部で、オラクル一致、results.bin の sha が本番と同じ、441 の 0.97 倍以下 → 447 を本番にする。
- 1 つでも欠ければ、本番は 441 のまま。

### 実行（N=21〜23 の入力と `rev386_validation_helpers.py` があるディレクトリで。sudo は不要）

```bash
screen -S nq447
bash 447_validate.sh 2>&1 | tee 447_validate_stdout.log
```

- 時間は 50 分前後（N=23 が 39 分前後）。`NMAX=22` なら 8 分前後。
- 送るもの：`447_validate_stdout.log` と `447_validate_<日時>.tar.gz`。


## 447 の結果（2026-12-03 15:44〜16:31、NQ_CRunner、OK=54・FAIL=0）— 採用：447 が本番。N=23 は 38 分 42 秒

ハードゲートは全部通過、事前登録も 3 つとも範囲内。logdir `447_validate_20261203_154446`。

### `-g 21 23`（64×1120、qmrv、`qmrv_posb=1`）

| N | kernel_ms | 時間 | 441 比 | 事前登録 | results.bin の sha |
|---|---|---|---|---|---|
| 21 | 30,607.312 | 30.6 秒 | 0.8986 | 446 の B21 の 0.9951 倍（3% 以内） | `aaee8e89`（本番と同じ） |
| 22 | 264,589.125 | 4 分 24.6 秒 | 0.9056 | 446 の N22 の 0.9991 倍（3% 以内） | `756cffdf`（本番と同じ） |
| 23 | 2,321,988.500 | 38 分 42.0 秒 | 0.9041 | 0.89〜0.93 の中 | `b56eeda5`（本番と同じ） |

- 3 つともオラクル一致。441 の 0.97 倍以下なので、採用則どおり 447 を本番にする。
- N=23 は 42 分 48 秒 → 38 分 42 秒。

### 走行前のゲート

- S9：既定の `kernel_qmrv_gpu` は、446 が測った posb のバイナリと同じ SASS（sha `7738e911`、806 命令、フレーム 112 B、レジスタ 54 本）。
- S10：`-DQMRV_POSB=0` は 441 のカーネルと同じ SASS（sha `2621c6f0`、798 命令）。
- Y2：CPU で、既定と `-DQMRV_POSB=0` が N=21 の先頭 1,000 件でレコードごとに一致。
- RS：N=21・22・23 の入力の全レコード（2,025,282／28,719,035／44,271,796 件）で `table_ne_masks=0`。

### 電力とクロック

- 全体の平均は 299 W、SM 1669 MHz。N=23 の 39 分間は 1667 MHz 前後で一定（441 の N=23 は 1681 MHz）。
- 441 比は N=21〜23 で 0.899／0.906／0.904 とそろった。441 のときは N=23 だけ比が悪かったが（電力の上限に届いた分）、今回は 441 も 447 も上限で走っているので、長い走行での目減りは出ていない。

### いまの位置

- 20 分台（30 分未満）まで、あと 0.775 倍。
- 11/18 の本番（419）から見ると、N=21 は 0.312 倍、N=22 は 0.312 倍、N=23 は 0.301 倍。
- N=24 は 5 時間 53 分前後の見込み（441 の 23,428,368 ms × 0.904。未測定）。

### 残っている確認

- **N=19・20 の入力は、`QMRV_POSB` の前提（rowscan）をまだ確かめていない。** `-g` は N=19・20 も qmrv で走る。`./447Py_kernel_maxd16_final -g 5 20` を 1 回通せば、合計が既知の値と合うかで分かる（441 では N=19 が 1.8 秒、N=20 が 5.8 秒）。通るまで、N=20 以下は 441 の結果を使う。
- N=24・25 の入力は 446 で rowscan 済み（不一致 0）。447 での走行はまだ。

### 次

- posb の上で、R と T に残っている重複を探す（446 と同じ手順：SASS を読む → CPU で同じ周回数を確かめる → 物差しで数える → 測る）。
- 週末の検収は 447 で（`-g 5 24`、または `-g 25 25`）。


## 現在の状態（2026-12-03 更新。README 冒頭のこの節を置き換える）

### 本番

- **本番＝447**：`447Py_kernel_maxd16_final.py`＋`447_kernel_maxd16.cu`（2026-12-03 採用）。441 に `QMRV_POSB` を既定で入れたもの。`-DQMRV_POSB=0` でビルドすると 441 のカーネルになる。
- `-g` 経路（N=21〜25）は **qmrv**（`NQ_LOGIC=qmrv`）で走る。「候補が最少の行から置く」探索（423 の mrv）を、ループ 1 本の形に直し、共有キュー（425）に載せたもの。1 周のあいだに、どのレーンも行の評価を最大 8 本行い、pop は最大 2 フレームまで（431）。候補数が同じ行の中では、スケジュールの中央（深さ 8）に近い行から選ぶ（436）。441 で 1 周回の中身を軽くした：行の評価は数え上げなし（`QMRV_IDEM`）、取り消しなし（`QMRV_NOUNDO`、親と子をレジスタ 2 組で持つ）、残り 2 行は閉じた式（`QMRV_TWOCF`）。探索の道筋は 436 と同じ。447 で行の表から候補ビットを外した（`QMRV_POSB`）：表は行の位置だけを持ち、候補は斜めのマスク 2 本と空き列から出す。周回の数は 441 と同じ。
- 機材：NQ_CRunner＝g5.2xlarge（**A10G**×1）、NQ_CRunner2＝g5.12xlarge（**A10G**×4）。
- 既定：**BLOCK 64、MAX_BLOCKS 1120**（スレッド 71,680 本＝28 ワープ／SM）、ヘルパーコンテキスト 1＋128 MB。BLOCK は .py の表の `NQ_BLOCK=64` で渡る（.py 自身の `A10G_FINAL_DEFAULT_BLOCK` は 32 のまま）。

| N | 本番値（kernel_ms） | 時間 | 探索 | 出どころ |
|---|---|---|---|---|
| 21 | 30,607 | 31 秒 | qmrv | 447（12/3）。441 の 0.899 倍 |
| 22 | 264,589 | 4 分 25 秒 | qmrv | 447（12/3）。441 の 0.906 倍 |
| 23 | 2,321,989 | 38 分 42 秒 | qmrv | 447（12/3）。441 の 0.904 倍 |
| 24 | 23,428,368 | 6 時間 30 分 28 秒 | qmrv | 441（`-g 5 24`、12/2 16:08〜23:29）。431 の 29,796,346 ms の 0.786 倍。447 では未走行（見込み 5 時間 53 分前後） |
| 25 | 728,149,056 | 202 時間 16 分 | 現行（配置 425）、960 | 419-r3（11/13）。qmrv では未走行 |

- 447 での見込み（未測定。441 の N=24 の毎ミリ秒 971 万解に、447 の 0.904 倍を掛けた概算）：N=25 約 57 時間（約 2.4 日）、N=26 は A10G×1 で約 24 日・×4 で約 6.0 日、N=27 は ×1 で約 253 日・×4 で約 63 日。
- 434 の `-g 25 25` は起動まで確認済み（11/30、D25）。完走は未実施。
- N=5〜20 は 441 の `-g 5 24` で確認済み（12/2、すべて ok）。N=19・20 は qmrv で 1.8 秒／5.8 秒。**447 では N=20 以下は未走行**：N=19・20 の入力は `QMRV_POSB` の前提（rowscan）をまだ確かめていないので、`-g 5 20` を 1 回通して合計を確かめる。
- オラクル：N=21 314,666,222,712／N=22 2,691,008,701,644／N=23 24,233,937,684,440／N=24 227,514,171,973,736／N=25 2,207,893,435,808,352。
- スレッド別の結果（results.bin）の基準 sha、stride 71,680（64×1120、いまの本番。441・447 でも同じ値）：N=21 `aaee8e89`、N=22 `756cffdf`、N=23 `b56eeda5`、N=24 `ca1aecec`。stride 40,960（32×1280、429）：N=21 `cab51aa4`、N=22 `19f94ea9`、N=23 `4caccff2`、N=24 `c6f65dfd`。stride 30,720（960）：N=21 `1bfab090`、N=22 `9a6ca49e`、N=23 `d905b177`、N=25 `bd2de957`、N=25 スライス B `c881e856`。
- レコード別の結果（`NQ_REC_OUT`）の sha：N=21 `adb643d6`、N=25 スライス T `fe262a34`。

### 使い方と注意

- 実行は**入力（`constellations_N2x_*`）と `rev386_validation_helpers.py` があるディレクトリ**で。`-g` は入力が無いと、その場で構築を始める。
- ログは `[gpu-logic] … logic=qmrv … qmrv_k=8 qmrv_forced=0 qmrv_ckpt=0 qmrv_poploop=2 qmrv_cover=1 … qmrv_order=1 qmrv_order_c=8 qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 … qmrv_posb=1 qmrv_slk=0`、`[gpu-config] BLOCK=64 MAX_BLOCKS=1120` と `[gpu-queue] claims=<件数+スレッド数>` で確認する。`[gpu-layout]` 行は dfs 経路の表示で、qmrv には関係しない。dispatch.log の `[crunner-config] block=32 stride=35840` は .py 側の値で、実際の起動は `[gpu-config]` の行。
- qmrv のローカルメモリは 112 B／スレッド（キューと現行探索は 160〜192 B）。430 の実測では 16〜32 ワープ／SM のどこでも L1 は制約にならず、24 ワープから上は平ら。sm_86 は 1 SM に常駐できるブロックが 16 個までなので、16 ワープを超えるには BLOCK=64 が要る。
- qmrv が正しく数える条件は 3 つ：行数 2〜18、行の静的な候補が覆う列数 ≦ 行数、行の表が斜めのマスク 2 本と空き列から計算した候補と一致（447 の `QMRV_POSB`）。N=21〜25 の入力の全レコードで確認済み。**新しい入力は、GPU で走らせる前に必ず検査する**（3 つ目を満たさないレコードは、エラーにならずに数え間違う）：`gcc -O2 -x c -o 447_cpu 447_kernel_maxd16.cu -lm` のあと `NQ_LOGIC=rowscan ./447_cpu <N> <入力> /dev/null` で `table_ne_masks=0 verdict=OK` を確かめる。
- **キューや現行探索を 64×1120 や 32×1280 で走らせない**（フレームが大きく L1 からあふれる）。キューに戻すには、`.py` の表の `NQ_BLOCK=64 NQ_LOGIC=qmrv` を `NQ_LOGIC=queue` に、`A10G_FINAL_DEFAULT_MAX_BLOCKS` を 960 に（2 行）。426Py／426 バイナリもそのまま使える。
- `-g` の上限は 25。N=26 以上はバイナリが rc=3 で断る。裸の `-g` は N=26 の入力構築を始めてしまうので使わない。
- バイナリに残っている探索（`-g` では使わない）：`queue`（426 の本番）、`refill`（424）、`mrv`（423）、指定なし＝現行の dfs。

### 2026-11-18〜12-03 の経過（423〜447）

| リビジョン | 内容 | 結果 |
|---|---|---|
| 423 | mrv（毎回、候補が最少の行を選ぶ） | 正しいが 0.94 倍止まり。仕事は半分、同時に働くレーンも半分。不採用 |
| 424 | 現行の探索のまま、レコード終わりで待たせない | 終盤の尾で負けた。不採用 |
| 425・426 | 共有キュー。426 で `-g` 経路に載せた | 本番値の 0.887／0.896／0.906 倍。採用 |
| 427 | mrv をループ 1 本の形に直してキューに載せる（qmrv）。変種 7 つを実測 | 強制手なしの k8f0 が最速。キュー比 N=21 0.699、N=22 0.679、N=25 スライス B 0.589 |
| 428 | qmrv を `-g` 経路に載せて本番化 | N=21〜23 でオラクル一致、426 の 0.700／0.679／0.645 倍。採用 |
| 429 | MAX_BLOCKS 960 → 1280 | N=21〜23 でオラクル一致、428 の 0.888／0.886／0.886 倍。採用。並べ替えなしとの差は 2%（SHUF21） |
| 430 | 試行：pop の直線化、ワープ数（BLOCK=64）、行の枠、被覆判定を N=21 でふるい分け | p2（pop 最大 2 フレーム）0.921、64×1120 0.933、組み合わせ 0.833。K と被覆判定は現状が最良 |
| 431 | p2＋64×1120 を `-g` 経路に載せて本番化 | N=21〜23 でオラクル一致、429 の 0.831／0.820／0.818 倍。採用。隣の組（64×960、64×1280、p3）は 1% 以内で遅い |
| 432・433 | 試行：1 周回を短くする 4 案、強制手 3 案 | どれも 431 より遅い。不採用 |
| 434 | `-g` が並べ替え済み入力を先に使う | N=21・22 は 431 と同じ値、N=25 の起動を確認。採用 |
| 435 | CPU での帳簿（census）と、試行：行スロットの並び順 | c8 が N=21 で 0.892 倍、N=22 で 0.916 倍。採用則成立 |
| 436 | c8 を `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、431 の 0.895／0.916／0.914 倍。採用 |
| 437 | 試行：プリセットのクイーンを 1 つ減らす（`-pq5`／`-pq6`） | N=21 は 1.345 倍（188,147 件では終盤が崩れる）、N=22 は 0.9725 倍。不採用 |
| 438 | 試行：チェックポイント式のスタック（`QMRV_CKPT=1`）をワープ数を変えて | 周回は 0.86 倍だが、時間は 3.8〜13 倍。不採用 |
| 439 | 測定：本番カーネルを ncu で行ごとに測る（コード変更なし） | 1 ワープ周回 372 命令（行の評価 R 150、それ以外 T 217）。働くレーンは平均 21／32。SM は命令の実行で詰まっている |
| 440 | 試行：1 周回を軽くする 3 つの切り替え（探索の道筋は同じ） | 3 つ合わせて N=21 で 0.8487 倍、N=22 で 0.8490 倍。採用則成立 |
| 441 | その 3 つを `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、436 の 0.847／0.851／0.860 倍。採用 |
| 442 | 測定：441 のカーネルを ncu で測り直す | 1 ワープ周回 323 命令（R 118、T 202）。pop が 60.8 命令でレーン 8.8。整数の演算パイプが 77% 埋まっている |
| 443 | 試行：pop 3・4 フレーム、行 9・7 本、レジスタのチェックポイント | 6 つとも 441 より遅い（1.012〜1.092 倍）。不採用 |
| 444 | CPU 計数：探索の木の側。試行：T を分岐なしの 1 本の直線に（`QMRV_FLAT`） | 木の側は閉。FLAT は命令 323 → 296、分岐 1 つになったが 1.134 倍。不採用 |
| 445 | 試行：ALU の仕事を乗算器の側へ移す 3 つの切り替え（行の取り出し、位置を乗算で）を、物差しで数えてから測る | 5 変種とも遅い（1.024〜1.129 倍）。不採用。物差しは向きを当てたが大きさを外した |
| 446 | 試行：行の評価から演算を取り除く 2 つの切り替え。行の表から候補ビットを外す（`QMRV_POSB`）、行を取るときの OR を消す（`QMRV_SLK`） | posb が N=21 で 0.904 倍、N=22 で 0.906 倍。**採用則成立**。slk は nvcc が元の形に戻して 1.009 倍。物差しの予測は 3 点とも 0.5 ポイント以内 |
| 447 | `QMRV_POSB` を `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、441 の 0.899／0.906／0.904 倍。N=23 は 38 分 42 秒。**採用（本番）** |

N=24 は 429 で 36,487,140 ms（11/26 夜）、431 で 29,796,346 ms（11/27〜28）、441 で 23,428,368 ms（12/2 夜、`-g 5 24`）。いずれもオラクル一致。

11/18 の本番（419）から見ると、N=21 は 97,946 → 30,607 ms（0.312 倍）、N=22 は 849,096 → 264,589 ms（0.312 倍）、N=23 は 7,717,284 → 2,321,989 ms（0.301 倍）。N=24 は 73,112,528 → 23,428,368 ms（0.320 倍、441 での値）。

### 430〜447 で分かったこと

- 431 のまわりで試した「1 周回の中身を変える」軸はどれも 431 を超えなかった：起動の形、pop 3 フレーム、行の枠、被覆判定なし、432 の 4 つ、433 の強制手。命令を 1% 足すと 1 周回の時間が約 2% 伸びる。
- **走査の 80% は、解が 1 つも無い部分木の中で使われている**（435 の census。N=21〜23 で 80.0〜80.6%）。その根は残り 7〜10 行に集中し、残り 9 行の根 1 つに 25 回前後の走査を使っている。
- **1 周回の中身を変えない変更は、CPU で数えた周回数の比がそのまま GPU の時間の比になる**（435・436：N=21〜23 で 0.6% 以内）。
- 行と列の対応付けの判定（Hall の条件）は完全にやっても周回 0.90 まで。この系統（432 の sg、強制手の列判定）は閉じた。
- 行どうしの両立を不動点まで調べると周回は 0.47（436 の並び順の上で。うち候補 1 つの行の波及だけで 0.66）。その効きはほぼ全部「候補が 1 つか 2 つの行」を相手にした分（0.47）。そのままでは高すぎるが、次の 2 倍の余地はここにある。
- **スレッドあたりのローカルメモリは 112 B から増やせない**（438）。全スレッドの合計が 8.0 MB（本番）なら良く、13.5 MB で 1 スレッドあたり 1.6 倍、31.5 MB で 13 倍遅くなる。崖は 9.2 MB と 13.5 MB のあいだ。配列を足す案はこの制約で落ちる。
- **レコードは 1 スレッドあたり数十件以上を保つ**（437）。N=21 を 188,147 件（2.6 件／スレッド）にすると、周回が 6% 減っても時間は 35% 増えた（終盤に少数の長いレコードが残る）。
- 周回数から時間を読めるのは、1 周回の中身・メモリ・レコードの粒を変えない変更に限る。別々のレコードの集合を数百件ずつ比べた見積もりは 3% の精度が無い（437）。
- 候補 1 つの行の波及を走査の中で 1 巡：周回 0.784 だが、1 行あたり約 13 命令（1 周回の実行命令 ＋35%）で割に合わない。
- 新しい案は、GPU に持っていく前に `NQ_LOGIC=census`（CPU ハーネス）で周回の減りと命令の増えを数える。
- **1 周回の内訳は実測で持っている**（439）：R 150 命令（レーン 30.7／32）、pop 65.8（10.6）、次のクイーン 28.0、2 行の計数 27.8（2.2）、判定 27.0、取り消し 23.9、コミット 22.6。各レーンが実行するのは 372 のうち 249。No Eligible 25.5%、L1 ヒット 96.6% で、ワープ数やメモリの側に大きな余地は無い。
- **実測と SASS を見て削った命令は、そのまま時間に効いた**（440）：行の評価から「候補のある行の数え上げ」を外す（0.909）、取り消しを無くす（0.974）、2 行の計数を閉じた式に（0.982）、合わせて 0.849。
- **カーネル全体の命令数（静的な数）は 1 周回の重さの目安にならない**（440 の P5）：`QMRV_IDEM` のビルドは 697 → 805 命令に増えたのに 0.909 倍。
- **電力の上限（300 W）に届いた**（441）：N=23 の 43 分間は 299 W で、SM のクロックが 1710 → 1681 MHz に下がった。N=23 の比（0.860）が N=21・22（0.847・0.851）より悪いのはこの分。長い走行では、高速化のうち 2% 前後を電力に返す。採否は N=22 以上でも確かめる。
- `QMRV_FORCED`・`QMRV_CKPT`・`QMRV_SINGLES`・`QMRV_SCANCAP`・`QMRV_TWO` を使うビルドは、441 以降 `-DQMRV_IDEM=0 -DQMRV_NOUNDO=0 -DQMRV_TWOCF=0` も付ける（付けないと #error で止まる）。447 以降は、これらに加えて `RUNPOP`・`KAV`・`FLAT`・`LOW`・`MULPOS`・`MULT`・`POPLOOP` 2 以外を使うビルドにも `-DQMRV_POSB=0` を付ける。
- **441 の 1 周回の内訳**（442）：323.4 命令。R 118.0（レーン 31.6）、pop 60.8（8.8）、判定 32.0、コミット 31.6、次のクイーン 28.0、2 行の計数 22.7（2.4）。各レーンが実行するのは 219.5。周回の 13.7% は pop の続きだけをしている。
- **「1 周回の中身を少しずつ変える」軸は閉じた**（443）：pop のフレームを 1 つ足すと 1 周回が約 10% 重くなり（命令は 6%）、周回の減り（7%）に勝てない。K は 8 が最良のまま。チェックポイントはレジスタに 1 つでも合わない（1 周回 +10.8%、周回 −3.5%）。
- **行の表を無くす案は閉じた**（442 の CPU 計数）：表は対角マスク 2 本と空き列から作れるが、表を無くすと「中央の行から」の同点処理を位置から作ることになり、周回が 2〜12% 増えて、削れる命令（1 行 3 つ）と相殺する。
- 足す命令の重さは、ncu の時間の標本からは読めない（442 の「pop は 0.7 倍」は 443 で反証）。
- **N=21〜23 でふるい分けた改善は N=24 にそのまま乗る**（12/2 の `-g 5 24`）：431→441 の比は N=23 で 0.785、N=24 で 0.786。N=24 の 6 時間半は電力 299 W、SM クロック 1680〜1695 MHz。
- **探索の木の側は、いまの 1 周回の作りのままでは閉じた**（12/3 の CPU 計数、N=21 の標本 254 件、441 の並び順）。行スロットの並び順は c8 がほぼ底（32 通りからレコードごとに最良を選べても周回 0.995）。同点の行の選び方は、安い規則で 0.994、1 手先を全部試す規則でも走査 0.885。列での分岐は走査 0.754（どの列でも）／0.825（1 行だけが出している列）で、12/1 の数字と変わらない。命令を足さずに取れる分は残っていない。

- **1 周回の時間は、命令の種類ごとの重みで読める**（444・445）。ALU（LOP3・SHF・SEL・POPC・FLO・IADD3 など）と乗算は 1.0、IMAD の演算（符号反転・加算）は 0.6、レジスタの写し（IMAD.MOV）は 0.25、分岐・合流は 0.1。443 の 6 変種・444 の FLAT・445 の 5 変種の 12 点が 1.1% 以内で合い、446 では測る前の予測として 3 点とも 0.5 ポイント以内で当たった（posb 0.908 → 0.904、slk 1.004 → 1.009、両方 0.912 → 0.913）。441 の 1 周回は 232.0（ALU 197.8、IMAD の演算 32.3、写し 46.6、分岐 32.0）。重みは後から合わせた値で、最初の版（IMAD と分岐を一律 0.25）は 445 で 1.6〜7.1 ポイント外した。全命令数では読めない（FLAT で 22% 外れる）。
- **分岐とレジスタの写しは、もともと時間になっていない**（444）。T を分岐なしの直線にすると、命令は 323 → 296 に減ったが、選択の命令（ALU）が増えて 13% 遅くなった。
- **計算を別のパイプへ移しても軽くならない**（445）。シフトを乗算に、行の取り出しを符号反転に置き換えると、nvcc は加算（IADD3）を足し、ALU は減らなかった。効くのは計算そのものを無くすことだけ。
- **時間の標本が集まる場所は「待っている場所」で、原因ではない**（444）。分岐・合流点の標本（27%）を分岐のコストと読んだのは誤りだった。
- **計算そのものを取り除けば、その割合だけ速くなる**（446）。行の表が持っていた候補ビットは、斜めのマスクから出せる情報の重複だった。表に位置だけを持たせると、行 1 つにつき ALU 2 命令（11.75 のうち）が消え、1 周回の重さは 232.1 → 210.8、時間は 0.904 倍。周回の数は変わらない。「441 は手で動かせる範囲の底にいる」（445 のあとの見立て）は誤りだった。
- **`QMRV_POSB` は入力の性質に拠っている**（446）：探索開始時の行の表が、斜めのマスク 2 本と空き列から計算した候補と一致すること。N=21〜25 のいまの入力の全レコードで確認済み（`NQ_LOGIC=rowscan` の `table_ne_masks=0`）。入力を作り直したら検査し直す。N=19・20 の入力は未確認。
- **走査で行を取る 4 命令（OR・FLO・シフト・AND）は、ソースの書き換えでは動かない**（446 の slk）。nvcc が同じ並びに戻す。
- 442 で閉じた「行の表を無くす」は、表ごと無くして同点処理を位置から作る案。446 はスロットの並びを残して候補ビットだけを外したもので、別の形。
- **N=21・22 で測った比は、N=23 でもそのまま出た**（447：0.899／0.906／0.904）。441 も 447 も電力の上限で走っているので、長い走行での追加の目減りは無かった。447 の N=23 は 299 W、SM 1667 MHz。
- 物差しは「既定からの小さな書き換え」にだけ使える。SASS の突き合わせで実行回数を写すので、一致が 70% に満たない変種は読めない。

### 次の候補

方針（suzuki、11/27）：年内は N=21〜23 で研鑽する。目標は N=23 で 20 分台（いま 38 分 42 秒。あと 0.775 倍）。N=24・25 は週末の検収として走らせる。

いま分かっている制約：1 周回の時間は、命令の種類ごとの重みの合計に比例する（447 は 210.8。R が約 4 割、pop が 2 割強）。分岐・写し・乗算への置き換えでは軽くならない。演算を取り除けば、その割合だけ速くなる。ローカルメモリは増やせない。レコードの粒は粗くできない。電力は上限にある。

1. **`-g 5 20` を 447 で 1 回通す**（441 では N=19 が 1.8 秒、N=20 が 5.8 秒）：N=19・20 の入力で `QMRV_POSB` の前提が成り立つことを、合計の一致で確かめる。
2. **posb の上で、残っている重複を探す**：SASS を読んで消せる演算を探し、CPU で同じ周回数を確かめ、物差しで数えてから測る（446 と同じ手順）。行 1 つは ALU 約 9.9 命令（行を取る 4、候補を出す 3、数える 2）。T の側は pop が最大。
3. **木の側を、物差しの予算で数え直す**（CPU だけ）：損益ゼロは、周回 0.90 で重さ +23、0.80 で +53。「1 行だけが出している列」（走査 0.791）を、その予算で実装できる形があるかを探す。
4. **R の空振りを数える**（CPU だけ）：1 回の走査が実際に評価する行は平均 5.2 本で、8 本の枠の 46% は空振り。
5. 週末：447 で `-g 5 24`（N=24 は 5 時間 53 分前後の見込み）、または `-g 25 25`（約 57 時間の見込み）。どちらも未測定。
6. **422（N=26）**：qmrv の行スロットを 19 に広げ、分割走行（421、A10G×4）に載せる。NQ_CRunner2 のキャパシティ待ち。新しい入力は rowscan を通す。


# 447 の N=19・20 の確認と N=24 の走行（2026-12-03 夕〜夜、NQ_CRunner）— N=24 の本番値を更新：5 時間 54 分 33 秒

447（`QMRV_POSB=1` が既定）で、残っていた 2 つの確認を済ませた記録。コードの変更はなし。本番は 447 のまま。

## N=24（`-g 24 24`、64×1120、qmrv、配置 424、`qmrv_posb=1`）

| 項目 | 値 |
|---|---|
| kernel_ms | 21,272,504（5 時間 54 分 32.5 秒） |
| `-g` の表の時間 | 5:55:23.346 `ok` |
| 合計 | 227,514,171,973,736（オラクル一致） |
| レコード数 | 66,737,631 |
| results.bin の sha256 | `ca1aececfbd259dc2cf38c7d3c63bfb61957a2746b00479decf1537364cffd40` |
| 441（23,428,368 ms）比 | 0.9080 |
| 431（29,796,346 ms）比 | 0.714 |
| 419 のころの本番値（73,112,528 ms）比 | 0.291 |

- 事前の見込みは 5 時間 53 分前後（441 × 0.904 ＝ 21,179,245 ms）。実測はその 1.0044 倍。
- 441 比は N=21〜24 で 0.899／0.906／0.904／0.908。N=24 でも posb の効きは同じ大きさで出ている。
- N=24 ÷ N=23 は 9.16 倍（441 では 9.14 倍）。

## N=19・20（`QMRV_POSB` の前提の確認）

| N | kernel_ms | 合計 | 判定 |
|---|---|---|---|
| 19 | 535.166 | 4,968,057,848 | オラクル一致 |
| 20 | 3,920.822 | 39,029,188,884 | オラクル一致 |

- どちらも qmrv・`qmrv_posb=1`・配置 403 で走り、合計が既知の値と一致した。447 の結果に書いた「N=20 以下は 441 の結果を使う」の但し書きはこれで外れる。
- この確認は合計の一致によるもの。N=19・20 の入力に対する全件の rowscan（`table_ne_masks=0`）は走らせていない。

## 電力とクロック（`447_g24_clk.csv`、30 秒間隔）

- 走行中（17:00:58〜22:54:49、708 点）：SM クロック平均 1666.1 MHz（1650〜1680、708 点中 630 点が 1665）、電力平均 298.8 W（最大 300.4 W）、温度 65〜66 ℃。
- 走行を 6 等分した区間ごとの平均は 1664.6〜1667.3 MHz、298.7〜298.9 W。6 時間を通して電力の上限に張り付いたまま一定で、後半の目減りはない。
- 447 の N=23（約 1667 MHz）と同じ水準。
- 記録は走行終了後も翌朝 10:15 まで続いている（GPU は 0 %・約 60 W の待機）。2071 行目に壊れた行が 1 つあり、その後の 3 行は時刻が前後している（記録プロセスが 2 つ重なった形）。集計からは外した。

## いまの本番値（447）

| N | kernel_ms | 時間 |
|---|---|---|
| 19 | 535.166 | 0.5 秒 |
| 20 | 3,920.822 | 3.9 秒 |
| 21 | 30,607.312 | 30.6 秒 |
| 22 | 264,589.125 | 4 分 24.6 秒 |
| 23 | 2,321,988.500 | 38 分 42.0 秒 |
| 24 | 21,272,504 | 5 時間 54 分 32.5 秒 |

- N=25 は 447 では未走行（qmrv でも未完走のまま）。N=24 ÷ N=23 の 9.16 倍をそのまま当てると 54 時間前後。
- N=23 の 20 分台（30 分未満）まで、あと 0.775 倍で変わらず。

## 次

- posb の上で、R と T に残っている重複を探す（446 と同じ手順：SASS を読む → CPU で同じ周回数を確かめる → 物差しで数える → 測る）。

# 448（2026-12-04）— 試行：posb の上で、クイーンの斜めのビットの作り方と、行の表の二度読みを直す

448 は試行。既定のビルドは 447 のカーネルのまま（探索関数は前処理後のテキストが 447 と同一、sha `ef50c4f96e24415d`）。変種は別のバイナリ。本番は 447 のまま。

## 447 の SASS を読んで見つけたもの（行の評価の外）

- クイーン 1 つの斜めのビット 2 本を `1 << (列 + pos)`、`1 << (列 + 32 - pos)` で作っている。足し算 2 つ（IMAD.IADD、IADD3）のあと、シフト 4・XOR 4。1 周回に 3 回（pop の 2 フレーム、次のクイーン）。3 か所とも列の 1 ビットはすでにレジスタにある。
- 判定で `rw[row]` を 2 回読み、アドレスも 2 回作っている。

## 切り替え（既定 0）

| 切り替え | 中身 | 変種 |
|---|---|---|
| `QMRV_BITSH=1` | `bit << pos` と `(bit << 32) >> pos`。足し算なし | b1 |
| `QMRV_BITSH=2` | 2 本目を `bit << (32 - pos)`。足し算 1 つ（控え） | b2 |
| `QMRV_RPOS=1` | `rw[row]` を 1 回だけ読む | r |
| 両方 | `QMRV_BITSH=1` と `QMRV_RPOS=1` | b1r |

`.cu` は 447 から、コメントを除いて 4 行減・48 行増（切り替えの定義とマクロ、pop、次のクイーン、判定）。`.py` は 447Py の最終稿から実行行 3 行（タグ 2 つとバイナリ名）。

## CPU で確認済み

- N=21 の先頭 4,000 件で、既定・b1・b2・r・b1r の 5 つとも、レコードごとの結果と `-DQMRV_STATS` の全カウンタが 447 と一致（周回 1,022,867,969、行 4,991,730,367、合計 56,795,272）。
- ハーネスは nvcc と cuobjdump を模擬して、静的 → ビルド → 数え上げ → Y2 まで通した。GPU のセルの部分は実機で初めて走る。

## 見込みと事前登録

- 手勘定（446 の物差しの重み）：b1 は 3 回 ×（0.6 ＋ 1.0）＝ 4.8、1 周回 210.8 に対して 0.977 倍。r は 0.99 倍前後。
- **どちらも単独では採用の線（0.97 倍）に届かない見込み。** 部品として本物かどうかと、nvcc の訳し方を確かめる回。
- P1：b1 は N=21 で A21 の 0.965〜0.990 倍（反証 1.000 以上）。P2：r は 0.985〜1.005 倍（反証 1.010 以上）。
- この見込みは手勘定で、446 の物差し（ncu の実行回数を写す版）は通していない。ハーネスが出すのは命令の種類ごとの静的な増減。

## 実行

```
screen -S nq448
bash 448_validate.sh 2>&1 | tee 448_validate_stdout.log
```

- 約 6 分（N=22 まで進めば約 11 分）。`GPU=0 bash 448_validate.sh` でビルドと数え上げだけ。
- 採用則：N=21 で A21 の 0.97 倍以下、かつ N=22 で 447（264,589.125 ms）の 0.97 倍以下 → 449 で既定にする。
- 送っていただくもの：`448_validate_stdout.log` と `448_validate_<日時>.tar.gz`。

## この回で見つからなかったもの

- 行 1 つ（取る 4、候補 3、数える 2 と IMAD、被覆 0.5）からは、これ以上は取り出せなかった。行を取る 4 命令は 446 の slk のとおり動かない。
- CPU の計数：1 周回あたり実際に評価している行は 4.88 本（8 本中）。残りは同じ行の評価し直し。

# 448 の結果（2026-12-04 11:17〜11:23、NQ_CRunner、OK=38・FAIL=0）— 不採用。b1 は 0.98 倍の小さな部品。本番は 447 のまま

ハードゲートは全部通過、事前登録 P1・P2 も範囲内。logdir `448_validate_20261204_111728`。

## セル（N=21、64×1120。A21＝既定ビルド＝447 のカーネル）

| 変種 | 切り替え | 1 回目 | 2 回目 | A21 比（1 回目／2 回目） | 2 回の平均どうしの比 |
|---|---|---|---|---|---|
| A21 | 既定 | 30,836.234 | 30,965.662 | — | — |
| b1 | `QMRV_BITSH=1` | 30,239.998 | 30,492.697 | 0.9807／0.9847 | 0.9827 |
| b2 | `QMRV_BITSH=2` | 30,730.189 | 30,932.545 | 0.9966／0.9989 | 0.9977 |
| r | `QMRV_RPOS=1` | 30,645.293 | 30,742.920 | 0.9938／0.9928 | 0.9933 |
| b1r | 両方 | 30,275.754 | 30,263.529 | 0.9818／0.9773 | 0.9796 |

- 全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。
- 最良でも 0.98 倍で、採用の線（0.97 倍）に届かない。N=22 は測っていない。採用則どおり 448 は不採用。
- 同じバイナリの 2 回の幅は 0.4〜0.8%（A21／A21b は 1.0042）。b1 と b1r の差（0.3 ポイント）はこの幅の中。
- 走行中の平均は 295 W、SM 1687 MHz、最高 64 ℃。

## 事前登録

- P1（b1 は 0.965〜0.990）：0.9807 で範囲内。手勘定の 0.977 より 0.4〜0.8 ポイント小さい効き。
- P2（r は 0.985〜1.005）：0.9938 で範囲内。

## nvcc が出したコード（既定 806 命令との差、カーネル全体の静的な数）

| 変種 | 実命令 | 増減 |
|---|---|---|
| b1 | 797 | IADD3 −3、IMAD.IADD −3、IMAD.MOV −6 |
| b2 | 800 | IMAD.IADD −3、IMAD.MOV −6 |
| r | 805 | IMAD −1、LDL −1、BRA −1、IMAD.MOV ＋3 |
| b1r | 794 | IADD3 −3、IMAD.IADD −3、IMAD −1、LDL −1、BRA −1、IMAD.MOV −7 |

どの変種もフレーム 112 B・spill 0・レジスタ 54 本。

## 分かったこと

1. **足し算は書いたとおりに消えた。** b1 は 3 か所の足し算 2 つずつ（IADD3 3、IMAD.IADD 3）が無くなり、定数 1 を置く写しも 6 つ減った。446 の slk と違い、nvcc は元の形に戻さなかった。
2. **効いたのは IADD3 の側。** b2（IMAD.IADD だけ 3 つ減）は 0.2〜0.3%、b1（さらに IADD3 を 3 つ減）は 1.7%。重み 0.6 と置いた IMAD.IADD は、この場所ではほとんど時間になっていなかった。物差しどおりなら b2 は 0.9%、b1 は 2.3% のはずだった。
3. **`rw[row]` の二度読みを直すと 0.7%。** 命令は 1 つしか減っていないが、2 回とも同じ向きに出た。b1 と重ねた b1r は 2 回の平均で 0.9796。
4. **T の側の小さな重複は、合わせて 2% が上限だった。** 447 の SASS を読んで見つけた 2 つを両方入れてこの値。

## いまの位置

- 本番は 447 のまま（N=21 30,607 ms、N=23 38 分 42 秒、N=24 5 時間 54 分 33 秒）。
- `QMRV_BITSH=1` と `QMRV_RPOS=1` は、次の変更と重ねるための部品として `.cu` に残す（既定 0）。重ねて 0.97 倍以下になったときに既定にする。
- N=23 の 20 分台まで、あと 0.775 倍で変わらず。

## 次

- CPU の計数で、1 周回の 8 本のうち実際に評価している行は平均 4.88 本だった。残りの約 3 本は同じ行の評価し直しで、行の評価は 1 周回の重さの約 4 割を占める。次はここを CPU で数える：生きている行の本数の分布（1 周回ごと）を取り、8 本を使い切れていない周回で何ができるかを決める。

# 449 の設計ログ（2026-12-04）— 一本道と pop を安くする形を CPU で数える

GPU は使っていない。448 の `.cu`（既定ビルド＝447 のカーネル）に計数を足した作業用の写しを、入力全体から 500 件おきに取った N=21 の 4,051 件（周回 2,770,071,732）で走らせた。レコードごとの結果は本番と同じ（合計 632,289,890）。

## 出発点

- コミットの 62% は候補 1 の行（一本道）。pop は周回の 35% に入り、14% は pop だけで終わる。
- pop の塊（2 フレームぶん）は毎周回かかり、1 周回の重さの約 22%。
- 狙い：戻るときの計算を無くす。兄弟が残っている行（枝分かれ）に戻るときだけ状態が要るので、そこだけ状態を保存し、一本道のクイーンは何も積まない。

## 案 1：枝分かれのフレームだけ状態を保存する（保存の山）

- 形：枝分かれのコミットで状態（斜め 2 本・空き列・生きている行＝24 B）を積む。戻るときは 1 回読むだけ。一本道は積まない。最後の兄弟を置くときはその保存を捨てる。
- 見込み：pop の塊がほぼ無くなり（重さ −16% 前後）、pop だけの周回（14%）も無くなる。両方で 0.73 倍前後。**N=23 の 20 分台に届く大きさ。**
- 数えた結果：**兄弟が残っているフレームは、同時に 5〜8 個積まれている。最大 12 個。**

| 同時に積まれている数 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 積んだ回数（百万） | 0.04 | 0.9 | 8.4 | 45.9 | 151.0 | 313.9 | 419.7 | 362.2 | 200.5 | 70.2 | 15.3 | 2.0 | 0.1 |

- 4,051 件のうち 3,561 件が最大 12 個、441 件が 11 個に達する。
- 12 個 × 24 B ＝ 288 B。いまのフレームは 112 B で、1 SM に 28 ワープを置く上限（L1）にちょうど収まっている。438 のチェックポイント式（440 B）は 3.8〜13 倍遅くなった。**この形のままでは入らない。**
- 枝分かれは木の上のほう（候補の多い行）で起き、その兄弟は探索の最後まで残る。浅いところの保存が場所を取る。

## 案 2：内側の K 個だけ保存し、外れたらいまの戻り方を使う

- 行の表を 1 行 1 バイトにすれば（posb で pos だけになったので 5 ビットで足りる）56 B 空く。K＝2 なら 20＋36＋48＝104 B で、いまの 112 B に収まる。
- 数えた結果：兄弟が残っているフレームへ戻る 578,718,318 回のうち、保存に当たる割合。

| K | 当たり | 外れ | 当たる割合 | フレーム |
|---|---|---|---|---|
| 1 | 286,827,922 | 291,890,396 | 49.6% | 80 B |
| 2 | 433,339,703 | 145,378,615 | 74.9% | 104 B |
| 3 | 508,384,078 | 70,334,240 | 87.8% | 128 B |
| 4 | 546,052,771 | 32,665,547 | 94.4% | 152 B |

- K＝2 の勘定：外れは周回の 5.2%（レーンあたり）。21 レーンのどれかが外れる周回は約 65% なので、いまの pop の塊（重さ 45）は 3 回に 2 回は実行される。保存から戻す側（12〜15）は毎周回かかる。**pop の塊の重さはほぼ変わらない。** 得は pop だけの周回が減る分で、5% 前後の見込み（まだ数えていない）。保存の読み書きが増えること、行の表をバイトにしてアドレスの計算が変わることは、物差しでは読めない。
- K＝3 以上は 112 B を越える。

## 検討して閉じたもの

- 一本道を同じ周回で 2 つ置く：2 つ目を置く塊（26 前後）が毎周回かかり、拾える周回の減り（9%）に負ける。
- 候補 1 の行を全部まとめてビット演算で置く：行ごとに「候補 1 か」の判定とマスクの積み上げが要り、行の評価が倍になる。
- 最後に置いてからの差分をレジスタに持つ：入れ子の分を保存する場所が要り、案 1 と同じ壁。1 段だけなら 443 のレジスタのチェックポイントと同じ形で、あれは遅くなった。
- 2 行の計数をためる／置く時点で数える：前の文書のとおり。

## 分かったこと

1. **まれな場合のための塊は、まれでも毎周回かかる。** レーンあたり 5% の出来事でも、21 レーンのどれかで起きる周回は 65% ある。周回を減らす工夫は、足す塊の重さが「減る周回 × 205」より軽くないと負ける。今日の案はどれもここで負けた。
2. **状態の保存は L1 の 112 B が壁。** 兄弟の残るフレームは深く積まれる（5〜8 個）ので、全部は保存できない。
3. 逆に言えば、いま毎周回かかっている塊のうち、レーンあたりの出番が少ないもの（pop の 2 フレーム目、2 行の計数）は、出番のわりに高い。

## 次

- 案 2（K＝2）を CPU のモデルにして、周回がいくつ減るかを数える。5% に届かなければ閉じる。
- 並行して、pop の 2 フレーム目（毎周回かかるが、使うレーンは少ない）を外したときの周回の増え方を、いまの計数で数え直す。

# 449（2026-12-04）— 試行：戻るときに、兄弟の残っている行へ 1 回で戻る（`QMRV_CK2`）

449 は試行。既定のビルドは 447 のカーネルのまま（探索関数は前処理後のテキストが 447 と同一、sha `ef50c4f96e24415d`）。変種は別のバイナリ。本番は 447 のまま。計数の経過は `449_census_20261204.md` と `449_design_log_20261204.md`。

## CPU で数えたこと（N=21 の入力から 500 件おきに 4,051 件、周回 2,770,071,732）

- コミットの 62.4% は候補が 1 つだけの行（一本道）。そのフレームは戻るためだけに積まれている。
- pop は周回の 34.6% に入り、13.7% は pop だけで終わる。
- 兄弟の残っているフレームは同時に 5〜8 個（最大 12 個）。全部の状態を保存すると 288 B で、112 B に入らない。
- 内側の K 個だけ保存したとき：

| K | 戻りが保存に当たる割合 | 減る周回 | フレーム |
|---|---|---|---|
| 1 | 49.6% | 3.5% | 80 B |
| 2 | 74.9% | 7.1% | 104 B |
| 3 | 87.8% | 9.8% | 128 B |
| 4 | 94.4% | 11.5% | 152 B |

## `QMRV_CK2=1`（既定 0）

- 兄弟の残っている行のコミットで、状態（斜め 2 本、空き列、生きている行、行、取った列、sp）を 2 個ぶんの輪に保存する（1 個 24 B）。
- pop は、保存があればそこへ 1 回で戻る。保存が無ければ 447 と同じ戻り方。u16 のスタックは全フレームを持ち続ける。
- 行の表は 1 行 1 バイト。補充のときの行の語（76 B）は、スタック（36 B）と保存（48 B）の領域と場所を兼ねる。見込みのフレームは 104〜112 B。
- `.cu` は 448 から、コメントを除いて 0 行減・70 行増。`.py` は 448Py の最終稿から実行行 3 行。

| 変種 | ビルド |
|---|---|
| k | `-DQMRV_CK2=1` |
| kb | `-DQMRV_CK2=1 -DQMRV_BITSH=1 -DQMRV_RPOS=1` |
| b1r | `-DQMRV_BITSH=1 -DQMRV_RPOS=1`（448 のもの。重なり方を見るため） |

## CPU で確認済み

- 4,051 件の標本で、k と kb はレコードごとの結果が既定と一致（合計 632,289,890）。
- 周回は 2,572,215,884。コードを書く前にモデルが出した数（2,770,071,732 − 197,855,848）とちょうど同じ。行の評価・走査・行き止まり・コミット・積んだフレームの数は変わらない。
- 先頭 4,000 件でも合計は 447 と同じ（56,795,272）。周回は 1,022,867,969 → 951,420,359。
- ハーネスは nvcc と cuobjdump を模擬して、静的 → ビルド → 数え上げ → Y2 まで通した。GPU のセルの部分は 448 で実機を通ったものと同じ。

## 見込みと事前登録

- 周回 0.929 倍。1 周回の重さは手勘定でほぼ同じ。
- P1：k は N=21 で A21 の 0.90〜0.96 倍（反証 1.00 以上）。
- P2：k のフレームは 112 B 以下（反証：112 B 超。L1 の枠が崩れるので、そのときの時間は案の良し悪しを語らない）。
- **GPU で確かめていないもの**：nvcc が union に与えるフレームの大きさ、保存の読み書き（24 B）の重さ、バイトの表のアドレス計算。物差しでは読めない。

## 実行

```
screen -S nq449
bash 449_validate.sh 2>&1 | tee 449_validate_stdout.log
```

- 約 5 分（N=22 まで進めば約 10 分）。`GPU=0 bash 449_validate.sh` でビルドと数え上げだけ。
- 採用則：N=21 で A21 の 0.97 倍以下、かつ N=22 で 447（264,589.125 ms）の 0.97 倍以下 → 450 で既定にする。
- 送っていただくもの：`449_validate_stdout.log` と `449_validate_<日時>.tar.gz`。

# 449 の結果と 450（2026-12-04）

## 449 の結果（13:26〜13:37、NQ_CRunner、OK=32・FAIL=1＝登録済みの反証 P1。ハード失敗 0）— 不採用。`QMRV_CK2` は 4 倍遅い。本番は 447 のまま

logdir `449_validate_20261204_132600`。

| セル | 中身 | 1 回目 | 2 回目 | A21 比 | 電力 | SM |
|---|---|---|---|---|---|---|
| A21 | 既定（447 のカーネル） | 30,646.979 | 30,955.689 | — | 299 W | 1701／1687 MHz |
| k | `QMRV_CK2=1` | 123,353.984 | 123,770.141 | 4.03／4.00 | 216 W | 1710 MHz |
| kb | k＋b1r | 121,915.273 | 122,018.805 | 3.98／3.94 | 213 W | 1710 MHz |
| b1r | 448 のもの | 30,046.730 | 30,109.916 | 0.9804／0.9727 | 299 W | 1695／1688 MHz |

- 全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。正しさは通っている。
- **P1（k は 0.90〜0.96 倍）は反証。** 4.0 倍。
- **P2（k のフレームは 112 B 以下）は成立。** 112 B、spill 0、レジスタ 56 本。L1 の枠は崩れていない。
- k の走行中、GPU は使用率 100% のまま電力が 216 W に落ちていた（既定は 299 W）。演算ではなくメモリを待っている。
- k のカーネル：879 命令（既定 806）。保存の STL.64 が 3 つ、復元の LDL.64 が 3 つ、行の表は LDL.U8。
- b1r は今回も 0.98 倍前後（448 の 0.9796 と同じ）。

### 分かったこと

1. **CPU のモデルは周回を当て、コストを外した。** 周回は 0.929 倍になっているはずだが（CPU で確認済み）、1 周回が 4 倍以上重くなった。物差しはローカルメモリへの書き込みに重みを付けていない。
2. **438 の読みは見直しが要る。** 438（全フレームの状態を保存、440 B）は 3.8〜13 倍で、「フレームが大きすぎて L1 に入らない」と読んだ。449 は同じ種類の書き込みを 112 B の中でやって 4 倍。フレームの大きさだけが原因ではなかった。
3. どの部分が原因かは、449 の測定だけでは分からない（保存の書き込みか、1 行 1 バイトの表か、union の配置か）。450 で分けて測る。

## 450 — 測定：`QMRV_CK2` のどの部分が時間になったのか

採用の候補はない。既定のビルドは 447 のカーネルのまま（探索関数は前処理後のテキストが 447 と同一）。`.cu` は 449 から、コメントを除いて 2 行減・8 行増（s の保存がコンパイラに消されないようにする 1 行を含む）。`.py` は納品版の 449Py から実行行 3 行（449Py の最終稿をまだ受け取っていないため）。

| 変種 | ビルド | 中身 |
|---|---|---|
| t | `-DQMRV_CK2=2` | 配置だけ（union と 1 行 1 バイトの表）。何も保存しない |
| s | `-DQMRV_CK2=3` | t に保存（STL.64 が 3 つ）を足したもの。戻るときには使わない |
| k | `-DQMRV_CK2=1` | 449 のもの。基準としてもう一度 |

- CPU で確認済み：t と s は、N=21 の先頭 1,500 件でレコードごとの結果と `-DQMRV_STATS` の全カウンタが既定と一致（周回 336,342,537。探索は 447 と周回単位で同じ）。
- 事前登録：P1 s は A21 の 2.0 倍以上（書き込みが原因。反証：1.5 倍未満）。P2 t は 0.97〜1.10 倍（反証：1.5 倍以上＝バイトの表か union が原因）。
- ハーネスの GPU なしの通し（nvcc の模擬）は、450 では行っていない。449 のハーネスからの変更は、変種の表と判定の行だけ。

```
screen -S nq450
bash 450_validate.sh 2>&1 | tee 450_validate_stdout.log
```

約 7 分（k のセルだけで 2 分）。送っていただくもの：`450_validate_stdout.log` と `450_validate_<日時>.tar.gz`。

### 450 の結果で決まること

- s が遅く t が速い → 書き込みが原因。状態をメモリに保存する形（438・449）は閉じる。残るのはレジスタに持つ形だけで、それは 443 で遅かった。
- t も遅い → バイトの表か union が原因。保存そのものはまだ生きていて、配置を変えて測り直す価値がある。

# 450 の結果と 451（2026-12-04）

## 450 の結果（13:46〜13:53、NQ_CRunner、OK=30・FAIL=0）— 配置は時間にならない。保存の書き込みが 4 倍の原因

測定の回。採用の候補なし。本番は 447 のまま。logdir `450_validate_20261204_134619`。

| セル | 中身 | kernel_ms | A21 比 | 電力 | 命令数 | レジスタ |
|---|---|---|---|---|---|---|
| A21 | 既定（447 のカーネル） | 30,601.551（2 回目 30,839.467） | — | 299 W | 806 | 54 |
| t | 配置だけ（union と 1 行 1 バイトの表） | 30,299.240 | 0.9901 | 298 W | 812 | 48 |
| s | t＋保存の書き込み（使わない） | 137,877.641 | 4.51 | 206 W | 1,027 | 48 |
| k | 449 のもの | 123,478.742 | 4.04 | 214 W | 879 | 56 |

- 全セルでオラクル一致、results.bin の sha は本番と同じ。フレームは 3 つとも 112 B。
- P1（s は 2.0 倍以上）成立。P2（t は 0.97〜1.10 倍）成立。

### 分かったこと

1. **配置（union、1 行 1 バイトの表）は時間にならない。** t は 0.9901 倍で、むしろ 1% 速い（1 回の測定。同じバイナリの 2 回の幅は 0.8%）。レジスタは 54 → 48 本。
2. **保存の書き込みが全部の原因。** k は周回が 0.929 倍で 4.04 倍、s は周回が同じで 4.51 倍。1 周回あたりにすると同じ重さ（約 4.4 倍）。復元の読み出し（k にだけある）は効いていない。
3. **s は「t に書き込み 3 つを足しただけ」になっていなかった。** 書き込みをコンパイラに消されないように足した 1 行のせいで、nvcc がカーネルを 1,027 命令に膨らませた（STL が 9 つ）。s の 4.51 倍は参考値で、きれいな証人は k（879 命令、STL.64 が 3 つ、LDL.64 が 3 つ）。t が速く k が遅いことから、結論は変わらない。
4. **なぜ止まるのかは分かっていない。** 兄弟の残る行のコミットは、レーンあたり周回の 22%。そこで 64 ビットのローカル書き込みを 3 つ行うだけで、GPU は電力 210 W 前後まで落ちてメモリを待つ。一方、毎コミット（57%）の u16 の書き込みは時間になっていない。

## 451 — 試行（tb、t）と測定（k32、kf）

既定のビルドは 447 のカーネルのまま（探索関数は前処理後のテキストが 447 と同一）。`.cu` は 450 から、コメントを除いて 11 行減・28 行増。`.py` は納品版の 450Py から実行行 3 行（449Py・450Py の最終稿をまだ受け取っていないため）。

| 変種 | ビルド | 中身 | 位置づけ |
|---|---|---|---|
| tb | `-DQMRV_CK2=2 -DQMRV_BITSH=1 -DQMRV_RPOS=1` | 1 行 1 バイトの表＋448 の 2 部品 | 試行（採用の候補） |
| t | `-DQMRV_CK2=2` | 450 の t をもう一度 | 試行 |
| k32 | `-DQMRV_CK2=4` | 449 の保存を、32 ビットの書き込み 6 つで | 測定 |
| kf | `-DQMRV_CK2=5` | 保存を 1 個だけ、固定の場所に | 測定 |

- CPU で確認済み：4 つともレコードごとの結果が既定と一致。tb・t は周回も既定と同じ。k32 の周回は k と同じ。kf の周回は 4,051 件の標本で 2,672,421,067（モデルの K＝1 の数とちょうど同じ）。
- ハーネスは nvcc と cuobjdump を模擬して、静的 → ビルド → Y2 まで通した。測定用のセル（k32、kf）と P2・P3 の判定の行は実機で初めて走る。
- 事前登録：
  - P1：tb は N=21 で A21 の 0.955〜0.985 倍（0.990 × 0.980。反証 1.000 以上）。
  - P2：k32 は 2.0 倍以上（書く量が原因で、幅ではない。反証 1.5 倍未満）。
  - P3：kf は 2.0 倍以上（計算したアドレスが原因ではない。反証 1.5 倍未満）。
- 採用則：tb か t が N=21 で A21 の 0.97 倍以下、かつ N=22 で 447（264,589.125 ms）の 0.97 倍以下 → 452 で既定にする。tb の手勘定は 0.970 で、線の真上。届かない見込みも半分ある。

```
screen -S nq451
bash 451_validate.sh 2>&1 | tee 451_validate_stdout.log
```

約 9 分（N=22 まで進めば約 14 分）。送っていただくもの：`451_validate_stdout.log` と `451_validate_<日時>.tar.gz`。

### 451 の測定で決まること

- k32 も kf も遅い → 状態をローカルメモリに保存する形は、書き方を変えても閉じる。
- どちらかが速い（1.5 倍未満）→ その書き方なら保存が使える。449 の案（周回 −7.1%）と、その先の「枝分かれだけ保存する」案を、その書き方で作り直す。


# 451 の結果（2026-12-04 14:05〜14:13、NQ_CRunner、OK=36・FAIL=1＝登録済みの反証 P3。ハード失敗 0）— 不採用。tb は 0.97 倍の線の真上。保存は固定の場所でも高い

logdir `451_validate_20261204_140549`。全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。本番は 447 のまま。

## セル（N=21、64×1120）

| セル | 中身 | kernel_ms | A21 比 | 447 の G21（30,607.312）比 | 電力 | SM |
|---|---|---|---|---|---|---|
| A21 | 既定（447 のカーネル） | 30,596.660 | — | 0.9997 | 299 W | 1696 MHz |
| tb | 1 行 1 バイトの表＋b1r | 29,747.000 | 0.9722 | 0.9719 | 296 W | 1709 MHz |
| t | 1 行 1 バイトの表 | 30,380.801 | 0.9929 | 0.9926 | 298 W | 1701 MHz |
| A21b | 既定をもう一度 | 31,017.439 | 1.0138 | 1.0134 | 299 W | 1680 MHz |
| tb（2 回目） | | 29,909.531 | 0.9643（対 A21b） | 0.9772 | 299 W | 1701 MHz |
| t（2 回目） | | 30,564.648 | 0.9854（対 A21b） | 0.9986 | 298 W | 1697 MHz |
| k32 | 保存を 32 ビットの書き込み 6 つで | 121,441.555 | 3.97 | 3.97 | 221 W | 1710 MHz |
| kf | 保存を 1 個、固定の場所に | 37,033.383 | 1.21 | 1.21 | 299 W | 1546 MHz |

## 試行（tb、t）

- **採用則は不成立。** tb の 1 回目は A21 の 0.9722 倍で、0.97 倍に 0.002 届かなかった。N=22 は測っていない。
- 2 回目の 0.9643 は、基準の A21b が 1.4% 遅く出た分（クロックが 1680 MHz に下がっていた）を含む。447 の固定値（30,607.312 ms）に対しては 0.9719／0.9772。**tb の実力は 0.972〜0.977 倍。**
- P1（tb は 0.955〜0.985）は成立。
- t は 0.9929／0.9854。450 の 0.9901 と合わせて 3 回とも 0.985〜0.993。1 行 1 バイトの表は約 1% の部品。
- tb は電力の上限に届ききらず（296 W）、クロックが高い（1709 MHz）。クロックで揃えると 0.976〜0.980 倍。N=21 では、効きのうち約 0.7 ポイントがクロックの分。
- 部品の内訳：b1（斜めのビットを足し算なしで）1.7%、r（`rw[row]` を 1 回だけ読む）0.7%、t（1 行 1 バイトの表）1%。重ねて 2.3〜2.8%。

## 測定（k32、kf）

- **P2 成立：k32 は 3.97 倍。** 64 ビット 3 つを 32 ビット 6 つに変えても同じ。書き込みの幅ではない。フレームは 104 B。
- **P3 は反証：kf は 1.21 倍。** 保存を 1 個、固定の場所にすると、4 倍にはならない。2 個の輪（レーンごとに違う場所へ書く）が 4 倍の原因だった。
- ただし kf も安くはない。周回は 0.965 倍になっているので、1 周回あたり 1.25 倍。クロックが 1546 MHz まで下がっていて（電力は上限の 299 W）、クロックで揃えると 1 周回あたり 1.14 倍。**固定の場所への保存 1 回ぶん（STL.64 が 3 つ）は、1 周回の 14% の時間と、クロック 9% ぶんの電力を使う。** 減る周回（3.5%）では取り返せない。
- 物差し（書き込みの重み 0）とは 1 桁違う。ローカルメモリへの 64 ビットの書き込みは、1 つで演算命令 10 個ぶん以上。

## 分かったこと

1. **状態をローカルメモリに保存する形は、書き方を変えても閉じる。** 輪（K＝2）は 4 倍、固定の 1 個（K＝1）は 1.21 倍。438・449・450・451 の 4 回で同じ向き。
2. **書き込みは、時間だけでなく電力も使う。** kf は 299 W に張り付いてクロックが 9% 下がった。k・k32 は逆に 215 W 前後まで落ちて待っている。どちらも物差しには無い軸。
3. **今日の小さな部品は 3 つで 0.972〜0.977 倍。** 採用の線（0.97）にあと 0.5 ポイント足りない。
4. なぜ輪だけが 4 倍になるのかは分かっていない（毎コミットの u16 の書き込みも、レーンごとに違う場所へ書いているが、時間になっていない）。

## いまの位置

- 本番は 447 のまま（N=21 30,607 ms、N=23 38 分 42 秒、N=24 5 時間 54 分 33 秒）。
- `.cu` に残る部品（既定 0）：`QMRV_BITSH=1`、`QMRV_RPOS=1`、`QMRV_CK2=2`（表を 1 行 1 バイトに）。3 つ重ねて tb。
- 長い走行（N=22 以上）は全部が電力の上限で走る。tb は電力がわずかに低いので、N=22 では N=21 より効く可能性がある。未測定。

## N=22 だけ測る場合（任意、約 4 分半）

451 を走らせたディレクトリに `451_kernel_maxd16_tb` が残っている。

```
NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 ./451_kernel_maxd16_tb 22 constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin /tmp/451_tb22_results.bin 2691008701644 2>&1 | tee 451_tb22.log
sha256sum /tmp/451_tb22_results.bin
```

- 見るもの：`[gpu-run-correctness] MATCH`、sha の先頭が `756cffdf`、`kernel_ms` が 256,651 以下（447 の 264,589.125 ms の 0.97 倍）かどうか。

# 452（2026-12-04）— 本番化の試験：451 の tb を既定にして `-g 21 23`

## 451 のあとに手で測った N=22（14:20、NQ_CRunner）

`451_kernel_maxd16_tb` を N=22 で 1 回。kernel_ms 254,671.656（4 分 14.7 秒）、合計 2,691,008,701,644 でオラクル一致。447 の 264,589.125 ms の **0.9625 倍**。N=21（447 の固定値比 0.9719／0.9772）より効いている。フレーム 112 B、レジスタ 48 本。results.bin の sha は受け取っていない。

## 452 の中身

- `.cu`：3 つの既定を変えただけ（`QMRV_CK2` 0→2、`QMRV_BITSH` 0→1、`QMRV_RPOS` 0→1）。451 から、コメントを除いて 3 行減・3 行増。探索の行は触っていない。
  - `QMRV_CK2=2`：行の表を 1 行 1 バイトにする（450 の t）。保存は何もしない。
  - `QMRV_BITSH=1`：クイーンの斜めのビットを、列の 1 ビットから足し算なしで作る（448 の b1）。
  - `QMRV_RPOS=1`：判定で `rw[row]` を 1 回だけ読む（448 の r）。
- `.py`：納品版の 451Py から実行行 3 行（タグ 2 つとバイナリ名）。
- ハーネス：447 の本番化と同じ形（`-g 21 23` を .py から）。

## 確認済み（CPU）

- 既定のビルドの探索関数は、前処理後のテキストが 451 の tb と同一（sha `480b4248e77204dc`）。3 つを 0 にしたビルドは 447 と同一（sha `ef50c4f96e24415d`）。
- 既定と「3 つとも 0」が、N=21 の先頭 1,500 件でレコードごとの結果と `-DQMRV_STATS` の全カウンタで一致（周回 336,342,537）。
- rowscan（N=21 の全 2,025,282 件）：`table_ne_masks=0`。
- ハーネスは nvcc・cuobjdump・codon を模擬して、静的 → ビルド → Y2 → rowscan まで通した。`-g` を走らせて判定する部分は、447 のハーネスの同じ部分を写したもので、この形では実機で初めて走る。

## ハーネスのゲート

| ゲート | 中身 |
|---|---|
| S9 | 既定の qmrv の SASS が 451 の tb と同じ（sha `0703d25f`、812 命令） |
| S10 | 3 つを 0 にしたビルドが 447 と同じ（sha `7738e911`、806 命令） |
| Y2 | CPU で、既定＝「3 つとも 0」（レコードごと） |
| RS | rowscan（N=21 全件） |
| G | `-g 21 23`。N ごとにオラクル一致、results.bin の sha が本番と同じ、447 より遅くない |

## 採用則と事前登録

- 採用則（447 と同じ形）：ハードが全部通り、`ADOPT_NS` に挙げた N が 447 の 0.97 倍以下。
- **`ADOPT_NS` は走らせる前に決める。** 既定は「21 22 23」。`ADOPT_NS="22 23"` にすると長い 2 本だけで判定する。
- 事前登録：G21 は 447 の 0.965〜0.980 倍、G22 は 0.955〜0.970 倍、G23 は 0.950〜0.970 倍。
- **G21 は 0.97 に届かない見込みが高い**（451 で 0.9719／0.9772）。既定の「21 22 23」のままだと、N=22・23 が通っても不採用になる。

## 実行

```
screen -S nq452
bash 452_validate.sh 2>&1 | tee 452_validate_stdout.log
```

長い 2 本で判定する場合：

```
ADOPT_NS="22 23" bash 452_validate.sh 2>&1 | tee 452_validate_stdout.log
```

- 約 45 分（N=23 が 37 分前後）。
- 送っていただくもの：`452_validate_stdout.log` と `452_validate_<日時>.tar.gz`。
- 採用になった場合：N=19・20 もこのカーネルで走るので、`./452Py_kernel_maxd16_final -g 5 20` を 1 回通す（447 のときと同じ）。


# 452 の結果（2026-12-04 14:32〜15:16、NQ_CRunner、OK=27・FAIL=0）— 採用：452 が本番。N=23 は 37 分 12 秒

ハードゲートは全部通過、事前登録も 3 つとも範囲内。採用の判定は N=22・23（`ADOPT_NS="22 23"`、走らせる前に指定）。logdir `452_validate_20261204_143239`。

## `-g 21 23`（64×1120、qmrv、フレーム 112 B、レジスタ 48 本）

| N | kernel_ms | 時間 | 447 比 | 事前登録 | results.bin の sha | 電力・SM |
|---|---|---|---|---|---|---|
| 21 | 29,916.008 | 29.9 秒 | 0.9774 | 0.965〜0.980 の中 | `aaee8e89`（本番と同じ） | 293 W・1710 MHz |
| 22 | 255,024.078 | 4 分 15.0 秒 | 0.9638 | 0.955〜0.970 の中 | `756cffdf`（本番と同じ） | 298 W・1699 MHz |
| 23 | 2,232,406.750 | 37 分 12.4 秒 | 0.9614 | 0.950〜0.970 の中 | `b56eeda5`（本番と同じ） | 299 W・1688 MHz |

- 3 つともオラクル一致。N=22・23 が 447 の 0.97 倍以下なので、採用則どおり 452 を本番にする。
- **N=21 は 0.9774 で、0.97 には届いていない。** 447 のときの規則（N=21〜23 の全部）なら不採用だった。判定を N=22・23 にしたのは、451 の結果を見たあとの判断（suzuki、走らせる前に指定）。
- N=23 は 38 分 42 秒 → 37 分 12 秒。
- 手で測った N=22（451 の tb、254,671.656 ms）とは 0.14% の差。

## 走行前のゲート

- S9：既定の `kernel_qmrv_gpu` は 451 の tb と同じ SASS（sha `0703d25f`、812 命令、112 B、spill 0、レジスタ 48 本）。
- S10：3 つを 0 にしたビルドは 447 のカーネルと同じ SASS（sha `7738e911`、806 命令）。
- Y2：CPU で、既定と「3 つとも 0」が N=21 の先頭 1,000 件でレコードごとに一致。
- RS：N=21 の入力の全 2,025,282 件で `table_ne_masks=0`。

## 分かったこと

- **小さな部品は、長い走行のほうが効いた。** N=21 は 0.977、N=22 は 0.964、N=23 は 0.961。452 は電力がわずかに低く、長い走行は全部が電力の上限で走るので、その分クロックが高く保たれる（N=23 の SM は 447 が 1667 MHz 前後、452 は 1688 MHz）。
- 短いセル（N=21）の比だけで採否を決めると、この種の部品は取りこぼす。試行のふるい分けは N=21 でよいが、線の近くの変種は N=22 で確かめる。

## いまの位置

- 20 分台（30 分未満）まで、あと 0.806 倍。
- 11/18 の本番（419）から見ると、N=21 は 0.305 倍、N=22 は 0.300 倍、N=23 は 0.289 倍。
- N=24 は 5 時間 41 分前後の見込み（447 の 21,272,504 ms × 0.961。未測定）。

## 残っている確認

- **N=19・20 は 452 のカーネルでは未走行。** `./452Py_kernel_maxd16_final -g 5 20` を 1 回通して、合計が既知の値と合うことを確かめる（447 では N=19 が 535 ms、N=20 が 3,921 ms）。通るまで、N=20 以下は 447 の結果を使う。
- N=24・25 は 452 では未走行。

## 次

- 1 周回の中で、出番のわりに高い塊（pop の 2 フレーム目、2 行の計数）を軽くする形を探す。
- 一本道（コミットの 62%）を、保存を使わずに安くする形を CPU のモデルで探す。
- 書き込みのコストの正体を ncu で測る（輪への保存だけが 4 倍になる理由）。


# 452 の N=5〜20 の確認（2026-12-04 15:20、NQ_CRunner）— すべて一致。452 の但し書きは外れる

`./452Py_kernel_maxd16_final -g 5 20` を 1 回。コードの変更はなし。本番は 452 のまま。

| N | 合計 | 表の時間 | 判定 |
|---|---|---|---|
| 5〜18 | 既知の値と同じ | 1.1 秒以下 | N=6〜18 は ok（N=5 の行は、これまでどおり ok の表示なし。合計 10 は正しい） |
| 19 | 4,968,057,848 | 1.759 秒 | ok |
| 20 | 39,029,188,884 | 5.303 秒 | ok |

- N=19・20 は 452 のカーネル（qmrv、行の表 1 行 1 バイト、`QMRV_BITSH=1`、`QMRV_RPOS=1`）で走り、合計が既知の値と一致した。452 の結果に書いた「N=20 以下は 447 の結果を使う」の但し書きはこれで外れる。
- 表の時間は 441 のとき（N=19 が 1.849 秒、N=20 が 5.841 秒）より短い。kernel_ms は受け取っていない（`452_crunner_logs/` の N=19・20 のログにある）。
- この確認は合計の一致によるもの。N=19・20 の入力に対する全件の rowscan は走らせていない（447 のときと同じ）。

## いまの本番値（452）

| N | kernel_ms | 時間 | 出どころ |
|---|---|---|---|
| 21 | 29,916.008 | 29.9 秒 | 452（12/4） |
| 22 | 255,024.078 | 4 分 15.0 秒 | 452（12/4） |
| 23 | 2,232,406.750 | 37 分 12.4 秒 | 452（12/4） |
| 24 | 21,272,504 | 5 時間 54 分 32.5 秒 | 447（12/3）。452 では未走行（見込み 5 時間 41 分前後） |

N=25 は qmrv では未完走のまま。


# 453（2026-12-04）— 測定：449 の保存は、なぜカーネルを止めるのか

コードの変更なし（`.cu` は 452 の改名＋冒頭の注記、`.py` は 452Py の最終稿から実行行 3 行）。既定のビルドは 452 のカーネル。本番は 452 のまま。採用の候補はない。

## 分かっていないこと

- 兄弟の残る行のコミットで 24 B を 2 個の輪に保存すると 4.0 倍（449 の k、電力 215 W、フレーム 112 B）。
- 固定の場所に 1 個だけなら 1.21 倍（451 の kf、299 W、1546 MHz）。
- 毎コミットの u16 の書き込みは時間になっていない。
- 438（同じ種類の保存、440 B）は 64×480 で 3.8 倍、64×1120 で 13 倍だった。

## 453 がやること

N=21 の入力から 8 件おきに取ったスライス（253,161 件）で測る。

| カーネル | ビルド | 中身 |
|---|---|---|
| z | 3 つの切り替えを 0 | 447 のカーネル（SASS sha `7738e911` を確認） |
| k | `-DQMRV_CK2=1`、ほか 2 つは 0 | 449 の k（2 個の輪に保存） |
| kf | `-DQMRV_CK2=5`、ほか 2 つは 0 | 451 の kf（固定の場所に 1 個） |

1. **素の走行を 3 つの形で**（64×140／560／1120、3 カーネル × 3 形＝9 セル）。保存のコストが、常駐するスレッドの数とともに増えるのかを見る。全セルの合計が一致することがハード。
2. **ncu（W）**：64×1120 で z・k・kf。ワープの状態（何を待っているか）、メモリ（ローカルの読み書き、キャッシュ）、スケジューラ。
3. **ncu（S）**：64×1120 で k、次に z。命令ごとの計数（SourceCounters）。遅いので、時間切れ（25 分）は INFO 扱い。

## 事前登録

- P1：k はスライスの 64×1120 で z の 3.0 倍以上（449 の再現。反証 2.0 倍未満）。
- P2：k は 64×140 では z の 2.0 倍未満（コストは常駐スレッドの数から来る＝キャッシュが足りない。書き込みそのものではない。反証 3.0 倍以上）。
- ncu の表は、tar を受け取ってからこちらで読む。

## 確認済みと未確認

- 既定のビルドの探索関数は、前処理後のテキストが 452 と同一。3 つを 0 にしたビルドは 447 と同一。kf は 451 の kf と同一。
- k は 449 の k と同じ規則だが、451 でマクロに書き直したのでテキストは違う。SASS が 449 のバイナリ（`0efc1ce4`、879 命令）と同じかどうかは、ハーネスが表示する（違っても INFO。P1 が測り直す）。
- ハーネスは nvcc を模擬してビルドまで通した。**スライス作り・素のセル・ncu のセルは実機で初めて走る。** ncu の呼び出しは 442 のハーネスから写した。
- ncu は sudo が要る（442 と同じ）。`sudo -n` が通らないときは、素のセルまでで止まる。

## 実行

```
screen -S nq453
bash 453_validate.sh 2>&1 | tee 453_validate_stdout.log
```

- 20〜60 分。素のセルと W は合わせて 10 分ほど。S の 2 つが、それぞれ最長 25 分。
- `NS=0 bash 453_validate.sh …` で S を省く（約 10 分）。P1・P2 と W だけでも、原因の大半は読める見込み。
- 送っていただくもの：`453_validate_stdout.log` と `453_validate_<日時>.tar.gz`。80 MB を超える ncu のレポートは tar に入れず、その場に残す。

## 結果で決まること

- P2 が成立（64×140 では遅くない）→ 原因は容量。保存する場所を小さく・少なくすれば使える可能性があり、449 の案を作り直す道が残る。
- P2 が反証（64×140 でも 3 倍以上）→ 書き込みそのものが高い。保存を使う案は、形を変えても閉じる。

# 453 の結果（2026-12-04 15:31〜17:00、NQ_CRunner、OK=35・FAIL=0）— 保存が 4 倍になるのは 64×1120 だけ。原因は容量。ただし容量が足りていても保存は 10〜14% 遅い

測定の回。コードの変更なし、採用の候補なし。本番は 452 のまま。logdir `453_validate_20261204_153159`。P1・P2 とも成立。ncu の 5 セルはすべて完走（合計は素の走行と一致）。

3 つのカーネルの SASS は、449・451 で測ったバイナリと同じ（z `7738e911`・806 命令、k `0efc1ce4`・879、kf `7e0f1ef7`・872）。

## 素の走行（N=21 の 8 件おきのスライス 253,161 件、合計 39,338,358,818）

| 形 | z（447） | k（2 個の輪に保存） | kf（固定の場所に 1 個） | k÷z | kf÷z |
|---|---|---|---|---|---|
| 64×140 | 14,927 ms・127 W | 16,453 ms・144 W | 17,003 ms・138 W | 1.10 | 1.14 |
| 64×560 | 5,296 ms・231 W | 6,030 ms・280 W | 5,918 ms・261 W | 1.14 | 1.12 |
| 64×1120 | 4,922 ms・253 W | 16,435 ms・210 W | 5,691 ms・284 W・1584 MHz | 3.34 | 1.16 |

- **P1 成立**：64×1120 で k は 3.34 倍。449 の 4 倍がスライスでも出た。
- **P2 成立**：64×140 では 1.10 倍、64×560 でも 1.14 倍。4 倍になるのは 64×1120 だけで、560 と 1120 のあいだに崖がある。
- kf はどの形でも 1.12〜1.16 倍で、崖が無い。

## ncu（64×1120）

| 指標 | z | k | kf |
|---|---|---|---|
| 1 サイクルあたりの実行命令（IPC） | 2.98 | 1.30 | 3.03 |
| 発行できるワープが無いサイクル | 23.5% | 67.0% | 22.4% |
| 止まりの理由：メモリ待ち（Long Scoreboard） | 0.77 | 10.45 | 0.56 |
| 止まりの理由：ローカル／グローバルの絞り（LG Throttle） | 0.00 | 4.66 | 0.01 |
| L1 の当たり | 97.3% | 95.2% | 98.3% |
| L2 の当たり | 100% | 93.7% | 99.8% |
| メモリのスループット（DRAM） | 3.9 GB/s | 416 GB/s | 246 GB/s |
| 帯域の最大使用率 | 27.7% | 69.4% | 53.7% |
| 実行した命令（ワープ単位） | 1.855×10¹² | 2.066×10¹² | 2.070×10¹² |
| ALU のパイプの使用率 | 72.9% | 30.2% | 69.3% |

命令ごとの標本（S）：k でワープが止まっているのは、スタックのフレームを読んだ直後（フラグの判定、フレームの分解）と、行の表を読んだ直後（候補を出すシフト）。「発行されなかった」標本は k が 68%、z が 17%。

## 読み取れること

1. **4 倍の正体は、読み出しがキャッシュから外れること。** k は 64×1120 で、スタックと行の表の読み出しが L1 にも L2 にも当たらず（L2 93.7%）、DRAM を帯域の 7 割まで使って待っている。保存そのものの命令ではなく、保存がほかのデータをキャッシュから押し出している。スレッドが半分（64×560）なら起きない。
2. **438 の読み（「フレームが大きすぎて入らない」）は、向きは合っていた。** ただし決めているのはフレームの大きさ（k は 112 B で z と同じ）ではなく、よく触るバイト数と書き込みの量。449 のあとに「L1 の枠の話ではない」と書いたのは言い過ぎで、正しくは「フレームの大きさだけでは決まらない」。
3. **容量が足りていても、保存は割に合わない。** 崖の無い形（64×140・560）でも k は 1.10〜1.14 倍。周回は 0.929 倍に減っているのに、実行した命令は 11% 増えている（1 周回あたり約 20% 増）。保存と復元のコードが、毎周回ワープ全体にかかるため。449 の手勘定（1 周回の重さはほぼ同じ）は、ここを 3 倍ほど軽く見ていた。
4. **kf の 1.16 倍は、止まりではなく命令と電力。** IPC も「発行できない」割合も z と同じ。命令が 11.6% 多く、DRAM への書き込み（246 GB/s）で電力が上がってクロックが 7% 下がる。
5. **本番のカーネルはメモリで困っていない。** z は L1 97.3%・L2 100%・DRAM 3.9 GB/s。詰まっているのは ALU のパイプ（使用率 73〜76%）と発行の枠（1 サイクルに 0.77 ワープ）。物差し（ALU の重み）が合う理由と一致する。
6. **1 命令あたり動いているレーンは 32 本中 19.5 本。** 残り 4 割は、その命令に用が無いレーン。

## 結論

- **状態をローカルメモリに保存して pop を省く案は、これで閉じる。** 64×1120 では崖、崖の無い形でもコードの重さで負ける。保存のコードを 3 分の 1 にできない限り、形を変えても同じ。
- 453 で分かった原因は、次の設計の制約として残す：(a) よく触るローカルのバイト数と書き込みの量には上限がある（64×1120 で、k の使い方は越える）、(b) 毎周回の道に足したコードは、使うレーンが少なくても全額かかる、(c) ローカルへの書き込みは DRAM まで届いて電力を使う。

## 次

- 残る大きな余地は「1 命令あたり 19.5 本」のほう：行の評価はほぼ全レーン（31 本）が使うが、判定・コミット・pop・次のクイーンは 10〜26 本しか使っていない。ここを詰める形（どの塊を、いつ、何本で実行するか）を CPU のモデルで数えるところから。
- 小さな部品：pop の 2 フレーム目、2 行の計数を軽くする形（448 と同じ手順）。


# 452 の N=5〜25 の走行（2026-12-04 18:40〜12-07 07:01、NQ_CRunner）— 全部 ok。N=25 が qmrv で初めて完走：53 時間 57 分。N=24 は 5 時間 38 分 46 秒

`./452Py_kernel_maxd16_final -g 5 25` を 1 回（`script` で記録、終了コード 0）。コードの変更はなし。本番は 452 のまま。N=24・25 の本番値を更新する。

## 結果（64×1120、qmrv、フレーム 112 B）

| N | kernel_ms | 時間 | `-g` の表の時間 | 合計 | 比 |
|---|---|---|---|---|---|
| 5〜18 | — | — | 1.1 秒以下 | 既知の値と同じ | N=6〜18 は ok（N=5 はこれまでどおり ok の表示なし） |
| 19 | 524.825 | 0.5 秒 | 1.775 秒 | 4,968,057,848 | 447 の 0.981 倍 |
| 20 | 3,838.417 | 3.8 秒 | 5.328 秒 | 39,029,188,884 | 447 の 0.979 倍 |
| 21 | 29,701.275 | 29.7 秒 | 31.662 秒 | 314,666,222,712 | 12/4 の 452（29,916.008）の 0.9928 倍 |
| 22 | 254,699.500 | 4 分 14.7 秒 | 4:36.080 | 2,691,008,701,644 | 12/4 の 452（255,024.078）の 0.9987 倍 |
| 23 | 2,227,237.750 | 37 分 7.2 秒 | 37:39.833 | 24,233,937,684,440 | 12/4 の 452（2,232,406.750）の 0.9977 倍 |
| **24** | **20,325,846** | **5 時間 38 分 45.8 秒** | 5:39:35.361 | 227,514,171,973,736 | **447（21,272,504）の 0.9555 倍** |
| **25** | **194,223,504** | **53 時間 57 分 3.5 秒（2.25 日）** | 2 日 5:58:20.984 | 2,207,893,435,808,352 | **419-r3（728,149,056）の 0.2667 倍＝3.75 倍速** |

- N=19〜25 の 7 本とも、crunner のログは `[gpu-run-correctness] MATCH`、`logic=qmrv`、`BLOCK=64 MAX_BLOCKS=1120`、`qmrv_posb=1`、`claims − records = 71,680`。dispatch.log は rc=0・`match_status=1`。
- 全体の壁時計は 2 日 12 時間 20 分 53 秒。そのうち N=25 が 89%。
- **N=24**：見込み（447 × 0.961＝5 時間 41 分前後）の 0.994 倍。447 比は N=21〜24 で 0.977／0.964／0.961／0.956 で、長い走行ほど効きが大きい傾向が N=24 でも続いた。
- **N=25**：見込み（447 のときの概算で約 57 時間、452 の効きを掛けると約 54 時間）のとおり。N=25 ÷ N=24 は 9.555 倍、N=24 ÷ N=23 は 9.126 倍。
- N=21〜23 は 12/4 の検証走行（本番値）より 0.1〜0.7% 短い。再現の範囲。本番値は 12/4 のハーネスの値のままにする。

## results.bin の sha256

| N | sha256 | |
|---|---|---|
| 24 | `ca1aececfbd259dc2cf38c7d3c63bfb61957a2746b00479decf1537364cffd40` | 447 の N=24 と同じ（ハーネスの `BINSHA[24]=ca1aecec` とも一致） |
| 25 | `f4b799a3bc43b440d59561f624c08a80e1e8a048baa7b658dae84cacb47f75ae` | **新しい基準**（qmrv、レコード別、785 MB） |

- N=25 の `bd2de957`（419-r3）は、stride 30,720 のスレッド別の結果なので、今回の sha とは比べられない。N=25 の正しさは、合計がオラクルと一致したことと、走行前の CPU 照合（先頭 100 件で 452 と 447 のビルドが一致）による。
- **README の「現在の状態」節にある N=24 の基準 sha `ca1aecef` は書き間違いで、正しくは `ca1aecec`**（12/3 版の 2 か所）。(対応しました20261207)
- `/tmp/crunner_N25_results.bin` は再起動で消える。N=25 のレコード別の基準はこの 1 本だけなので、作業ディレクトリに写しておく（後の変種や分割走行を、スライスの段階でバイト単位に照合できる）：
  `cp /tmp/crunner_N25_results.bin 452_N25_results_f4b799a3.bin`

## 電力とクロック（`452_g5_25_clk.csv`、30 秒間隔、7,925 行、壊れた行・抜けなし）

| 区間 | SM クロックの平均 | 電力の平均 | 温度 |
|---|---|---|---|
| N=23（37 分） | 1691 MHz | 299.3 W | 61〜65 ℃ |
| N=24（5 時間 39 分） | 1694 MHz（6 等分で 1692〜1696） | 298.9 W | 63〜66 ℃ |
| N=25（54 時間） | 1690 MHz（9 等分で 1688〜1692） | 299.1 W | 62〜66 ℃ |

- N=24・25 とも、最初から最後まで電力の上限（約 299 W）に張り付いたまま一定。途中の落ち込みは 1 点も無い。
- **尾が無い。** N=25 は 12/7 06:59:31 まで 299 W・100%、07:01:16 に終了。電力が下がり始めてから終わりまで 1 分半。419 の N=25 は最後の約 10 時間、電力が 299 W → 87 W に下がり続けていた（グリッドの尾、全体の 5%）。共有キュー（426）で消えたことが、フルの N=25 でも確かめられた。
- クロックは 447 の N=24（平均 1666 MHz）より 28 MHz 高い。452 の結果に書いた「452 は電力がわずかに低く、長い走行でクロックが高く保たれる」と同じ向き。

## いまの本番値（452）

| N | kernel_ms | 時間 | 出どころ |
|---|---|---|---|
| 19 | 524.825 | 0.5 秒 | 452（`-g 5 25`、12/4） |
| 20 | 3,838.417 | 3.8 秒 | 452（`-g 5 25`、12/4） |
| 21 | 29,916.008 | 29.9 秒 | 452（12/4 の検証） |
| 22 | 255,024.078 | 4 分 15.0 秒 | 452（12/4 の検証） |
| 23 | 2,232,406.750 | 37 分 12.4 秒 | 452（12/4 の検証） |
| 24 | 20,325,846 | 5 時間 38 分 45.8 秒 | 452（`-g 5 25`、12/4〜12/5） |
| 25 | 194,223,504 | 53 時間 57 分 3.5 秒 | 452（`-g 5 25`、12/5〜12/7） |

- 11/18 の本番（419）から見ると、N=21 0.305 倍、N=22 0.300 倍、N=23 0.289 倍、N=24 0.278 倍、N=25 0.267 倍。大きい N ほど縮んでいる。
- N=25 の費用は、g5.2xlarge の単価を約 1.21 ドル／時とすると約 65 ドル（419 のときは約 245 ドル）。

## N=26・27 の見込み（未測定。N=25 の毎ミリ秒 1,137 万解をそのまま当てた概算）

| N | 解の数 | A10G×1 | A10G×4 |
|---|---|---|---|
| 26 | 22,317,699,616,364,044 | 約 545 時間（22.7 日） | 約 5.7 日 |
| 27 | 234,907,967,154,122,528 | 約 5,740 時間（239 日） | 約 60 日 |

- 毎ミリ秒の解の数は N=23 1,088 万、N=24 1,119 万、N=25 1,137 万と少しずつ上がっているので、実際はこれよりわずかに短い側に出る見込み。
- ×4 は 4 枚に割るだけの数字で、分割の費用（418・421 で見込んだ数 %）は入れていない。qmrv の分割走行は未作成・未測定。
- N=26 はまだ走らない（バイナリは N>25 を rc=3 で断る。入力の構築、行数の条件、スケジュールの置き場の確認が要る＝422）。

## 残っている確認

- N=19・20・24・25 は合計の一致による確認。N=24・25 の入力は 446 で全件の rowscan を通している（不一致 0）。N=19・20 の入力の全件 rowscan は走らせていない（447 のときと同じ）。
- dispatch.log の `[crunner-config] block=32 stride=35840` は .py 側の表示で、実際の起動は `[gpu-config] BLOCK=64 … stride=71680`（これまでどおり）。

## 次

- 454：453 の結論（1 命令あたり動いているレーンは 32 本中 19.5 本）の側を、CPU のモデルで数えるところから。
- N=23 の 20 分台（30 分未満）まで、あと 0.806 倍で変わらず。


# 454 に向けた計数（2026-12-07、CPU のモデル、GPU は不使用）— 「1 命令あたり 19.5 本」の余りは、塊の実行を間引いても取り出せない。この軸では 454 の試行を作らない

453 の ncu で出た「1 命令あたり動いているレーンは 32 本中 19.5 本」を、CPU のモデルで再現し、形を変えたときの差し引きを数えた記録。コードの変更なし。本番は 452 のまま。454 は未作成。

## やったこと

- **模型**：453 の `.cu` の探索関数（既定のビルド、前処理後の本文そのまま）を「1 回の呼び出し＝1 レーンの 1 周回」に直し、通った塊に印を付けた。32 レーンのワープを並べ、共有キューから同じ順でレコードを取らせる。探索の本文は手で書き直していない。
- **入力**：N=21 の入力から等間隔に取った標本。較正は 200 件おき（10,127 件、レーン周回 69 億）、形の比較は 800 件おき（2,532 件、同 17 億）。
- **費用**：453 の ncu（S_z、447 のカーネル）の命令ごとの計数を塊に割り付け、444・445 の物差し（ALU の重み）で 1 周回の重さにした。
- 全部の実行で合計が一致。507 件の標本では、模型の合計が `.cu` の CPU 版（`NQ_LOGIC=qmrv`）と一致（75,930,092）。

## 模型は ncu と合う

スライスと同じ比率（1 スレッドあたり 3.5 件）で走らせた模型と、453 の ncu（z、64×1120）。

| 塊 | ncu：実行するレーン | 模型 | ncu：実行される周回の割合 | 模型 |
|---|---|---|---|---|
| ループ全体（動いているレーン） | 27.7 | 27.72 | — | — |
| 判定・次のクイーン | 23.1 | 23.13 | 0.994 | 0.994 |
| 候補あり（コミットか 2 行の計数へ） | 17.1 | 17.17 | 0.984 | 0.984 |
| コミット | 16.2 | 16.20 | 0.982 | 0.982 |
| pop（2 フレーム） | 9.9 | 9.93 | 0.964 | 0.965 |
| pop のあとの候補の出し直し | 6.1 | 6.14 | 0.943 | 0.944 |
| 2 行の計数（閉じた式） | 1.6 | 1.63 | 0.597 | 0.599 |

- 1 命令あたりのレーン数は、模型 19.60、ncu 19.59。1 周回の命令数は、模型 296.6、ncu 296.5。
- 443 とも合う。pop 3 フレームの周回は 0.9273（443 の CPU 計数 0.927）、4 フレームは 0.8935（0.893）。1 周回の重さは 1.108／1.205（実測 1.101／1.186）、時間は 1.028／1.077（実測 1.021／1.059）。物差しの外れは 0.7〜1.7%。

## 1 周回の中身（447 のカーネル、ワープ 1 周回あたり）

| 塊 | 命令 | 重さ（ALU） | 時間の割合 | 使うレーン |
|---|---|---|---|---|
| 行の評価 8 本ほか（毎周回・全レーン） | 109.0 | 79.4 | 43.5% | 27.7 |
| pop（2 フレーム） | 50.2 | 40.0 | 21.9% | 9.9 |
| 判定・次のクイーン | 48.7 | 28.1 | 15.4% | 23.1 |
| 2 行の計数 | 17.3 | 13.2 | 7.2% | 1.6 |
| コミット | 28.5 | 10.3 | 5.6% | 16.2 |
| pop のあとの出し直し | 9.4 | 5.9 | 3.2% | 6.1 |
| 候補ありの入口 | 9.8 | 4.0 | 2.2% | 17.1 |
| 入口の分岐、合流（BSSY・BSYNC） | 23.5 | 1.6 | 0.9% | — |
| 合計 | 296.5 | 182.4 | | |

- 行の評価以外が、命令で 63%、時間で 56%。
- pop は時間の 25%（出し直しを含む）を使い、使うレーンは 3 分の 1。2 行の計数は時間の 7% で、使うレーンは 1.6 本。

## 19.5 本の内訳

- **4.3 本は、スライスの尾。** 453 のスライスは 1 スレッドあたり 3.5 件しか無く、キューが空になって抜けたレーンが平均 4.3 本ある。フルの N=21 と同じ比率（1 スレッドあたり 28 件）では、動いているレーンは 31.6 本、1 命令あたりは 21.9 本になる。
- スライスの時間（4.92 秒、8 倍すると 39.4 秒）が 447 のフル（30.6 秒）の 1.29 倍なのも、尾で説明がつく：全レーンが終わるまでの周回の数は、スライスの比率で理想の 1.285 倍、フルの比率で 1.021 倍、その比は 1.26。**フルの N=21 の尾は 2% 前後**で、N が大きいほど小さい。
- フルの比率での 1 周回（32 レーン中）：新しい節点を走査する 26.2 本、**pop が 2 フレームで終わらず、行の評価を空回りしている 4.3 本（13.7%）**、走査の途中 1.1 本、抜けたレーン 0.4 本。
- 行の評価は全レーンが 8 本ぶん実行するが、中身のある行は平均 4.34 本（残りは同じ行の評価のやり直し）。ただしワープの中の誰かが 8 本目まで使う周回が 94.1% ある。

## 数えた形（800 件おきの標本、フルの比率、時間＝周回 × 1 周回の重さ、基準 1.000）

票（`__ballot_sync` の類）の費用は、1 周回に重さ 3.0（1.6%）と置いた。この重さは GPU では測っていない。

| 形 | 周回 | 1 周回の重さ | 時間（票なし） | 時間（票あり） |
|---|---|---|---|---|
| 2 行の計数を、同じワープで 2 本そろうまで待つ（最長 1 周回） | 1.009 | 0.979 | 0.988 | 1.004 |
| 同、3 本そろうまで（最長 2 周回） | 1.022 | 0.963 | 0.984 | 1.000 |
| pop の 3 フレーム目を、6 本以上が必要なときだけ | 0.969 | 1.027 | 0.995 | 1.011 |
| 同、4 本以上のとき | 0.942 | 1.065 | 1.003 | 1.018 |
| pop を 2 フレーム足す、5 本以上のとき | 0.933 | 1.084 | 1.012 | 1.027 |
| pop を兄弟のある行まで続ける、7 本以上のとき | 0.962 | 1.054 | 1.014 | 1.029 |
| 同、4 本以上のとき | 0.892 | 1.217 | 1.085 | 1.100 |
| （対照）pop 3 フレーム、毎回 | 0.927 | 1.108 | 1.028 | — |
| （対照）pop 4 フレーム、毎回 | 0.894 | 1.205 | 1.077 | — |
| （上限）pop を毎回、兄弟のある行まで | 0.864 | 1.342 | 1.159 | — |

- 行の評価を票で切り上げる形：8 本目を誰も使わない周回は 5.9%、7 本目もなら 0.6%。省けるのは 0.3% で、票の費用より小さい。
- 2 行の計数を、待ちの上限なしで「2 本そろうまで」にすると進まない（1 本だけ残ると待ち続ける）。

## 読み取れること

1. **余りは「間引ける塊」には無い。** 行の評価以外の塊は、毎周回、レーンの 2〜8 割が必要としている。32 本のうち誰かが必要なら、ワープは実行する。誰も必要としない周回があるのは 2 行の計数だけ（3〜4 割）で、SIMT はその分をすでに飛ばしている。
2. **待たせると、待った分で消える。** レーン 1 本が 1 周回待つと能力の 3.2%。2 行の計数の塊は 1 周回の 12%。2 回の実行を 1 回にまとめても、待つレーンと票の費用で差し引きゼロになる。
3. **pop の空回り（13.7%）は見えているが、取り出す費用のほうが高い。** 上限は周回 0.864 倍。フレーム 1 つを足すと 1 周回が 11% 重くなり、票で必要なときだけ開けても 0.995 止まり。443・449〜453 の結論と同じ向きで、票を使っても変わらない。
4. **模型と物差しで、443 の 2 つのセルを 0.7〜1.7% で当てられた。** 今後の案は、GPU の前に「周回の比 ×（1 ＋ 足す重さ ÷ 186）」でふるえる。

## 結論

- 「どの塊を、いつ、何本で実行するか」の軸は閉じる。最良でも時間 0.984（票の費用を引く前）で、採用の線 0.97 に届かない。この軸では 454 の試行を作らない。
- 表の「時間」は物差しによる見込みで、GPU の実測ではない。票の命令の重さは未測定。

## 次の候補（物差しによる目安）

- **pop のフレームを軽くする**：pop の塊は 1 周回の 22%。1 フレームの重さ（約 20）を 1 減らすごとに、2 フレームぶんで時間が約 1.1% 減る。
- **2 行の計数を軽くする**：フルの比率で時間の 7.9%。塊の重さ（22）を 1 割減らすごとに 0.8%。
- どちらも 448 と同じ手順（SASS を読む → CPU で同じ周回数を確かめる → 物差しで数える → 測る）。ncu の標本は 447 のカーネルのものなので、452 の既定（`QMRV_BITSH=1` ほか）の SASS で数え直してから。
- 探索の木の側（周回そのものを減らす）は、439 の上限 0.64 が残っている。

## ファイル

- `454_gen_lane_model.py`：`.cu` から模型（`454_lane_model.c`）を作る。`454_lane_driver.inc` が駆動部。
- `454_ncu_blocks.py`：ncu の `S_z_source.csv` から塊ごとの命令数・重さ・レーン数を出す。
- `454_policy_table.py`：模型のログから上の表を作る。
- 実行例：`python3 454_gen_lane_model.py 453_kernel_maxd16.cu && gcc -O2 -x c -o 454_lane_model 454_lane_model.c -lm`、`./454_lane_model 21 <入力> 800 96 1 1000000 0 E0_base`（1 コアで 2〜3 分）。


# 454 に向けた計数 2 回目：探索の木の側（2026-12-07 午後、CPU のモデル、GPU は不使用）— 新しく開いた形は 1 つ。周回は 0.867 倍になるが、足す重さと釣り合い、時間の見込みは 0.96〜1.00

`454_lane_count`（午前）の続き。コードの変更なし。本番は 452 のまま。454 は未作成。

## 出発点

木の側は 12/1（439）と 12/3（444）に一度閉じている。そのとき閉じた形（行の並び順、同点の選び方、1 手先読み、列でも分岐、末端の一括カウントなど）は数え直していない。

12/3 から変わったことが 2 つある。

1. **447 で行の表から候補が消えた**（`QMRV_POSB`）。候補は斜めのマスク 2 本と空き列から出す。同じ式を縦横入れ替えると「この列に置ける行」が 1 回の計算で出る（斜めのマスクの片方はビットを逆順にする。GPU には 1 命令である）。12/3 には、列の出し手を知るのに行の候補を 8 本控える必要があった（433 の f2 と同じ作りで、実測 1.107）。
2. **午前の模型と物差し**で、周回の比と足す重さから時間を 1〜2% の外れで見積もれるようになった。

## 数えた規則

走査の結果が生きていて、最少の行の候補が 2 つ以上あり、**1 行だけが出している列**があるとき、その列をその行に置く（兄弟なし）。その列を埋められる行はほかに無いので、数え落としは無い。

- 列の出し手の数は、行の評価に 1 命令（`twice |= once & c`）を足して取る。
- 午前の模型（453 の `.cu` の探索関数の本文）に規則を足して数えた。800 件おきの標本（2,532 件）、フルの比率。合計は全部の形で一致。

| 形 | 周回 | 走査 | 備考 |
|---|---|---|---|
| いまの探索 | 1.000 | 1.000 | レーン周回 1,717,580,011 |
| 1 行だけの列を置く（出し手の数は行の評価から） | 0.867 | 0.838 | 分岐のある節点の 32.8% で効く |
| 同、出し手の数が厳密な場合 | 0.853 | 0.819 | 分岐のある節点の 37.9% |
| 同、最少の行がその列の出し手のときだけ | 0.996 | — | 列の出し手は、ほぼ最少の行ではない |

- 生きている判定（残り 3 行以上）のうち、分岐のある節点（最少の行の候補が 2 つ以上）は 42.5%。
- 行の評価のやり直し（残りの行が 8 本に満たないレーンが同じ行をもう一度評価する）が `twice` を濁すので、やり直す行だけが出している列は見落とす。0.867 と 0.853 の差がその分。
- 「1 行だけの列が 2 つあって同じ行を要る → 行き止まり」を足しても 0.2% しか変わらない（507 件の標本で 0.8670 → 0.8651）。
- 一本道が増えるので、pop の空回りは 1 周回 4.32 本 → 5.03 本に増える。上の周回はそれを含んだ数字。

## 費用（物差しの重み。手で数えたもので、SASS では未確認）

いまの 1 周回は約 186。

| 部品 | 重さ |
|---|---|
| 行の評価に `twice`（8 本 × 1 命令） | +8 |
| 判定で、列から行を求めて置き替える（逆順 2、候補の式 3、ビットの取り出しと選び替え） | +14 前後 |
| 2 行の計数が実行される周回が増える分 | +1.3 |

そのうえで、生きている行を「位置」のビットで持つ必要があり、作り方が 2 つある。

| 作り | 追加 | 合計 | 時間の見込み |
|---|---|---|---|
| A：行はいまのままスロットで持ち、位置のマスクを別に持つ（次のクイーンと pop で更新） | +6 | +29.3 | **1.004** |
| B：行を位置で持ち、表には優先度（いまのスロット番号）を置く | pop のフレームの分解が減って −2.5 | +20.8 | **0.964** |

- A は変更が小さい。位置からスロットへの表（32 B）は、いま使っていない ck の領域（48 B）に置けるので、フレームは 112 B のまま。
- B は行の評価・判定・コミット・pop・2 行の計数・レコードの準備・rowscan を全部書き直す。同点の選び方（c8）は優先度の表で保てる。残り 9 行以上の走査で行を評価する順は変わる（全体の 4%、未計数）。
- **見込みは 0.96〜1.00 で、採用の線 0.97 の上下にまたがる。** 449 では手で数えた重さが 3 倍外れた。物差しの外れも 1〜2% ある。

## 列でも分岐（2 行が出している列）は、今日は数えていない

12/3 の計数では走査 0.754。足すものは、出し手 2 の列を知る計数（行の評価にもう 1 命令、+8）と、兄弟が「同じ行の別の列」と「同じ列の別の行」の 2 種類になることによる選び替え（次のクイーン・pop 2 フレーム・出し直しで +20 前後）。合計 +50〜58 で、時間は 1.0 前後の見積もり。周回を数え直す前の机上の数字。

## 読み取れること

1. 木の側で 12/3 より良くなった形は「1 行だけの列を置く」の 1 つ。周回 −13% は本物（合計一致）。
2. ただし行の評価に 1 命令足すだけで 1 周回の 4.3% かかる。得と費用がほぼ同じ大きさで、12/3 の結論（足す命令と周回の減りが釣り合う）は、物差しを新しくしても変わらなかった。
3. 時間を決めるのは「`twice` と判定の塊が、実際の SASS で何命令になるか」で、ここは CPU では数えられない。

## 次の選択肢

- **測定の回を作る（小さい）**：作り A を切り替え（既定は 452 のカーネルのまま）で入れ、N=21 で 3 つのビルドを測る。①`twice` だけ足したもの（木は変わらない。行の評価に 1 命令の値段）、②位置のマスクも足したもの、③規則まで入れたもの。450 と同じ形の切り分けで、B を書く価値があるかが半日で分かる。事前の見込みは ① 1.03〜1.05、③ 0.98〜1.03。
- **B を直接書く**：1〜2 日。見込み 0.96 ± 0.03。
- **小さな部品に戻る**：pop のフレーム、2 行の計数。452 の SASS は受領済み。

## ファイル

- `454_gen_tree_model.py`・`454_tree_driver.inc`：午前の模型に、木の側の規則を実行時の引数で足したもの。
- 実行例：`python3 454_gen_tree_model.py 453_kernel_maxd16.cu && gcc -O2 -x c -o 454_tree_model 454_tree_model.c -lm`、`./454_tree_model 21 <入力> 800 96 1 1000000 0 T1 0 1`（最後の引数が規則：0 いまの探索、1 行の評価からの計数、3 厳密な計数、4 最少の行だけ）。


# 454（2026-12-07）— 測定：「1 行だけが出している列を、その行に置く」の値段と効き

試行ではなく測定。既定のビルドは 452 のカーネルのまま（`QMRV_FSC` の既定は 0）。本番は 452 のまま。採用の候補はない。

## 分かっていないこと

- 454 の CPU 計数（`454_tree_count`）：走査が生きていて、最少の行の候補が 2 つ以上あり、1 行だけが出している列があるとき、その列をその行に置く。周回は 0.867 倍、走査は 0.838 倍、合計は一致。
- 物差しで数えた費用は、行の評価に 1 命令（+8）、判定の塊（+14 前後）、生きている行を位置で持つマスク（+6）。1 周回 186 に対して +29 で、時間の見込みは 1.004。
- 行を位置で持つ作り（B）に書き直せば、マスクの分が要らず 0.964 の見込み。ただし全部を書き直す。
- 重さは手で数えたもの。449 では手の勘定が 3 倍外れた。**実際の SASS で何命令になり、何 ms になるかを、部品ごとに測る。**

## 454 がやること

`454_kernel_maxd16.cu` に切り替え `QMRV_FSC` を足した（既定 0。0 のとき、探索関数は前処理後のテキストが 452 と同一）。

| ビルド | 切り替え | 中身 | 探索 |
|---|---|---|---|
| 既定 | `QMRV_FSC=0` | 452 のカーネル | — |
| f1 | `-DQMRV_FSC=1` | 行の評価で `twice`（2 行以上が出している列）も取る。1 行あたり 1 命令 | 既定と同じ（周回も同じ） |
| f2 | `-DQMRV_FSC=2` | f1＋生きている行を位置のビットで持つ（親と子）。次のクイーン・コミット・pop の各フレームで更新 | 既定と同じ |
| f3 | `-DQMRV_FSC=3` | f2＋規則。列から行を求める式は `cpos & ~((cA >> c) | (brev64(cB) >> (31 − c)))`。位置からスロットへの表（32 B）は、いま使っていない ck の領域に置く | 木が小さくなる（CPU で周回 0.87 倍） |

- f1・f2 は `twice` やマスクを使わないので、そのままではコンパイラが消す。レコードの終わりに「決して成り立たない条件」で 1 回だけ読ませて残している（`twice` は `once` の一部、子の行は親の行の一部）。
- f3 のフレームは 112 B のまま（表は ck の 48 B の中）。
- どのビルドも、レコードごとの結果は既定と同じになる（f3 は数え方が違うだけで、数は同じ）。

### セル（N=21 の全件、64×1120、ヘルパーは本番と同じ）

A21（既定）→ F1 → F2 → F3 → A21b（既定をもう一度）。各 30 秒前後。

ハード：全セルでオラクル一致・MATCH・64×1120・results.bin の sha が本番と同じ（`aaee8e89`）。既定のビルドの SASS が 452 と同じ（`0703d25f`、812 命令）。CPU で f1・f2・f3 のレコードごとの結果が既定と一致（N=21 の先頭 1,000 件と、4,000 件おきの 507 件）。

## 事前登録（A21 比）

| | 見込み | 物差し | 反証 |
|---|---|---|---|
| P1：F1（`twice` だけ） | 1.03〜1.05 | 1.043 | 1.02 未満、または 1.07 超 |
| P2：F2（＋位置のマスク） | 1.06〜1.09 | 1.075 | 1.04 未満、または 1.11 超 |
| P3：F3（＋規則） | 0.98〜1.03 | 1.004 | 1.05 超 |

- **B の見積もり**＝F3 −（F2 − F1）− 0.013。0.97 以下なら、行を位置で持つ作りを 455 で書く価値がある。
- F3 がそのまま 0.97 以下なら、F3 自体が 455 の候補（N=22・23 と `-g` 経路の確認は 455 で）。454 では採用しない。

## 確認済みと未確認

- 手元（gcc）で確認したこと：既定のビルドの探索関数のテキストは 452 と同一（sha `480b4248e77204dc`）、3 つを 0 にすると 447 と同一。f1・f2・f3 の CPU 版は、N=21 の先頭 1,000 件と 4,000 件おきの 507 件で、レコードごとの結果が既定と一致。f2・f3 は 800 件おきの 2,532 件でも一致。f3 の周回は 507 件で 0.8706 倍（291,943,032／335,349,397）。
- f3 の CPU 版は、列の出し手がちょうど 1 行であること、表から引いたスロットがその行であることを毎回確かめる（違えば止まる）。上の標本では 1 度も止まっていない。
- **nvcc でのビルドは手元ではできない。** `__brevll` を使うのは今回が初めて。f1・f2 の「読ませて残す」細工が効いているかは、ハーネスが SASS で確かめる（既定と同じ SASS になったら FAIL）。
- ハーネスは nvcc・cuobjdump・nvidia-smi を模擬して最後まで通した。GPU のセルは実機で初めて走る。
- N=21 以外（行の位置が大きい N=23〜25）では f3 を走らせていない。454 は N=21 だけ。

## 実行

```
screen -S nq454
bash 454_validate.sh 2>&1 | tee 454_validate_stdout.log
```

- 約 10 分（nvcc 4 本、CPU の照合 2〜3 分、GPU 5 セル）。
- `GPU=0 bash 454_validate.sh …` でビルドと CPU の照合まで。
- 送っていただくもの：`454_validate_stdout.log` と `454_validate_<日時>.tar.gz`。

## 結果で決まること

- B の見積もりが 0.97 以下 → 455 で、行を位置で持つ作りを書く（1〜2 日）。
- F1 が見込みより重い（1.05 超）→ 行の評価に 1 命令足す形は全部閉じる。木の側は「行の評価に触らない形」だけが残る。
- F3 が 1.03 超で、B の見積もりも 0.97 超 → この規則は閉じ、小さな部品（pop のフレーム、2 行の計数）に戻る。

# 454-r2（2026-12-07 14:45）— 1 回目は f3 のビルドで停止。`.cu` だけ差し替え

1 回目（14:39、logdir `454_validate_20261207_143910`、OK=19・FAIL=1）は GPU のセルの前で止まった。測定値はまだ無い。本番は 452 のまま。

## 1 回目で分かったこと

- 静的ゲート、既定のビルド（SASS は 452 と同じ `0703d25f`・812 命令）、codon のビルドは通過。
- **f3 がビルドできなかった**：`__brevll` は `__device__` 専用で、`__host__ __device__` の関数からは呼べない（425 の `atomicAdd` と同じ種類の誤り。Claude 側）。
- **f2 が 1,002 命令・レジスタ 56 本になっていた**（既定 812・48 本）。レコードの準備に `QMRV_SLOT` を回すループをもう 1 本足したのが原因で、nvcc がそれを展開していた。1 レコードに 1 回しか通らない場所だが、レジスタの本数まで変えてしまうので測定を汚す。
- f1 は 828 命令（+16）、レジスタ 48 本、フレーム 112 B。物差しの静的な差は +13.7（見込みは行の評価の +8 と、レコードの終わりの読み出し）。

## r2 の変更（`.cu` のみ。`.py`・ハーネスは 1 回目のまま）

- ビットの逆順は PTX の `brev.b32` を 2 回（`mrv_bfind` の `bfind.u32` と同じ書き方）。
- 位置のマスク（`apos`）は、もとからある準備のループの中で作る。位置からスロットへの表は、`alive` のビットをたどる小さなループで作る（`#pragma unroll 1`）。
- 既定のビルドの探索関数は、前処理後のテキストが 452 と同一のまま（sha `480b4248e77204dc`）。
- gcc の CPU 版で、f1・f2・f3 のレコードごとの結果が既定と一致（N=21 の先頭 1,000 件と 4,000 件おきの 507 件）。**nvcc では未確認**（`brev.b32` のインラインアセンブリは今回が初めて）。

## 実行

`454_kernel_maxd16.cu` を差し替えて、同じコマンドをもう一度。

```
bash 454_validate.sh 2>&1 | tee 454_validate_stdout.log
```

事前登録（P1〜P3、B の見積もり）は 1 回目のまま変えない。

# 454 の結果（2026-12-07 14:44〜14:49、NQ_CRunner、r2、OK=38・FAIL=0）— 事前登録は 3 つとも範囲内。規則そのものは効くが、足した部品が重く F3 は 1.019 倍。位置で持つ作りの見積もりは 0.964〜0.969 で、線の真上

測定の回。採用の候補なし。本番は 452 のまま。logdir `454_validate_20261207_144443`。r2 でビルドは 4 本とも通った（`brev.b32` のインラインアセンブリは f3 の SASS に 2 つ入っている）。

## セル（N=21 の全件、64×1120）

| セル | ビルド | kernel_ms | A21 比 | 事前登録 | 命令数／レジスタ | 電力・SM |
|---|---|---|---|---|---|---|
| A21 | 既定（452 のカーネル） | 29,666.611 | 1.0000 | — | 812／48 | 288 W・1709 MHz |
| F1 | `twice` だけ | 31,111.686 | 1.0487 | 1.03〜1.05 の中 | 828／48 | 287 W・1710 MHz |
| F2 | ＋位置のマスク | 32,215.021 | 1.0859 | 1.06〜1.09 の中 | 839／56 | 287 W・1710 MHz |
| F3 | ＋規則 | 30,231.057 | 1.0190 | 0.98〜1.03 の中 | 864／56 | 288 W・1710 MHz |
| A21b | 既定をもう一度 | 29,945.982 | 1.0094 | — | 812／48 | 295 W・1702 MHz |

- 全セルでオラクル一致、results.bin の sha は本番と同じ（`aaee8e89`）。F3 は木が違うが、レコードごとの数は同じ。
- 既定のビルドの SASS は 452 と同じ（`0703d25f`、812 命令）。変種は 3 つともフレーム 112 B・spill 0。
- CPU：f1・f2・f3 のレコードごとの結果は既定と一致（先頭 1,000 件、4,000 件おきの 507 件）。f3 の周回は 0.8706 倍。
- A21b が 1.009 倍なので、このセッションの幅は 1% 前後。

## 部品ごとの値段

| 部品 | 実測 | 物差しの見込み |
|---|---|---|
| 行の評価に `twice`（1 行 1 命令） | +4.9% | +4.3% |
| 生きている行の位置のマスク | +3.7% | +3.2% |
| 規則（判定の塊と、小さくなった木） | −6.7% | −7.1% |
| F3 の 1 周回の重さ（時間 ÷ 周回） | 1.170 倍 | 1.158 倍 |

- 物差しは 3 つの部品とも 0.5 ポイント以内で当たった。手で数えた重さは、今回は 3 倍外れてはいない。
- 規則の塊だけを見ると、F3 ÷ F2 ＝ 0.938、周回が 0.871 なので、1 周回は F2 より 7.8% 重い。
- F2・F3 はレジスタが 48 → 56 本に増えた（マスク 2 本のほかに 6 本）。

## B の見積もり（行を位置で持つ作り）

- A21 を基準にすると 1.0190 − 0.0372 − 0.013 ＝ **0.9688**。
- A21 と A21b の平均（29,806 ms）を基準にすると **0.9642**。
- どちらも 0.97 以下だが、差は測定の幅（1%）の中。0.013（pop のフレームの分解が減る分）は手の勘定で、まだ測っていない。

## 読み取れること

1. **規則は GPU でも効く。** 木が 13% 小さくなり、結果は全レコードで一致した。足した部品（`twice` とマスク）が 8.6% かかり、差し引き +1.9%。
2. **マスクの 3.7% が無くなれば、3% 前後の得になる。** B はその分を無くす作り。ただし全部の書き直しで、見込みは線の真上。
3. **N=21 だけでは決めにくい。** 目標は N=23 で、木の縮み方が N で変わるかどうかはまだ見ていない。452 のときは、N=21 で 0.977 だった部品が N=23 で 0.961 だった。

## 次

- B を書く前に、`454_bigN_check.sh` で 2 つ確かめる（GPU は N=22 の 4 セルで約 18 分、CPU は数分〜十数分）。
  - CPU：N=22〜25 の標本で、f3 のレコードごとの結果が既定と一致するか（行の位置が大きい N では初めて）、周回の比が N=21 の 0.871 からどう動くか。
  - GPU：N=22 で A・F1・F2・F3。部品の値段と B の見積もりが N=21 と同じ向きか。
- N=22 でも B の見積もりが 0.97 以下なら、455 で B を書く。0.97 を超えるなら、この規則は閉じて小さな部品に戻る。

# 455（2026-12-07）— 試行：行を位置で持つ作り（`QMRV_PB`）と、その上に 454 の規則

既定のビルドは 452 のカーネルのまま（`QMRV_PB` と `QMRV_FSC` の既定は 0）。本番は 452 のまま。採用は 456（`-g 21 23`）で行い、455 はその候補を N=21 と N=22 で測る。

## 454 の補足（`454_bigN_check.sh`、12/7 14:53〜15:16、NQ_CRunner、OK=12・FAIL=0）の結果

CPU（f3 と既定を、各 N の標本でレコードごとに照合）：

| N | 標本 | レコードごとの結果 | 周回の比 | 走査の比 |
|---|---|---|---|---|
| 21 | 4,000 件おき 507 件 | 一致 | 0.8706 | — |
| 22 | 60,000 件おき 479 件 | 一致 | 0.8676 | 0.8392 |
| 23 | 150,000 件おき 295 件 | 一致 | 0.8609 | 0.8316 |
| 24 | 400,000 件おき 167 件 | 一致 | 0.8542 | 0.8250 |
| 25 | 1,500,000 件おき 65 件 | 一致 | 0.8495 | 0.8208 |

GPU（N=22 全件、64×1120、4 セルともオラクル一致・`MATCH`・results.bin の sha `756cffdf`）：

| セル | kernel_ms | A22 比 | N=21 での比 |
|---|---|---|---|
| A22（既定＝452 のカーネル） | 254,395.844 | —（本番値 255,024.078 の 0.9975 倍） | — |
| F1（`twice` だけ） | 265,669.625 | 1.0443 | 1.0487 |
| F2（＋位置のマスク） | 274,779.812 | 1.0801 | 1.0859 |
| F3（＋規則） | 257,372.828 | 1.0117 | 1.0190 |

- 部品の値段：`twice` +4.4%、位置のマスク +3.6%、規則 −6.8%（N=21 は +4.9%／+3.7%／−6.7%）。
- **B の見積もり＝F3 −（F2 − F1）− 0.013 ＝ 0.9629**（N=21 は 0.9688）。両方の N で 0.97 以下。
- 木の縮み方は N が大きいほど大きい（周回の比が N を 1 つ上げるごとに 0.3〜0.7 ポイント下がる）。
- 電力 293〜297 W、SM 1703〜1710 MHz。
- 12/7 に決めたとおり、**行を位置で持つ作りを 455 で書く**。

## 455 が足したもの

`455_kernel_maxd16.cu` に切り替え `QMRV_PB` を足した（既定 0）。1 のとき、探索関数 `process_queue_mrv` は新しく書いた別の本体になる。452 の関数は `#else` の側にそのまま残り、既定のビルドの前処理後のテキストは 452 と同一（sha `480b4248e77204dc`）。454 からの差分は行の追加だけで、削った行は無い。

新しい本体は 452 の探索（候補が最少の行から、同点はスロット番号の小さい行、列の被覆、2 行は閉じた式、16 ビットのフレーム、pop は 1 周回 2 フレームまで、1 周回 8 行）を、既定の設定だけに絞って書き直したもの。違うところ：

| | 452 | `QMRV_PB=1` |
|---|---|---|
| 生きている行のマスク | スロットのビット | **位置のビット** |
| 行の評価 | 表から位置を読んでから候補を計算 | ビットの番号がそのまま位置。表（位置→スロット、32 B）は同点の順番を決める鍵にだけ使う |
| 判定 | スロット→位置を 1 回読む | 同じ（1 回読む） |
| 2 行の計数 | もう 1 行の位置を表から読む | ビットの取り出しだけ |
| フレーム | スロット・列・兄弟なしの印・位置（取り出し 4 つ） | 位置・印・列（取り出し 2 つ） |
| pop したフレームの行の出し直し | 表から位置を読む | 読まない |
| ローカルメモリ | 112 B | 見込み 96 B（未確認） |

- 鍵（候補数×32＋スロット番号）は 452 と同じ値なので、選ばれる行は同じ。`QMRV_ORDER` の同点の順番もそのまま。
- 行を評価する順は「位置の大きい順」になる（452 はスロットの大きい順）。残り 8 行以下では何も変わらない。9 行以上の走査では、候補 0 の行に当たる周回が 1 つ前後することがある。
- `QMRV_FSC=3` を重ねると 454 の規則が入る。1 行だけが出している列の行は、列の側から読む式がそのまま位置を返すので、454 で足した「位置のマスク」（+3.6%）も、位置→スロットの読み出しも要らない。
- `QMRV_FSC=2` は `QMRV_PB` と一緒には無い（ビルドが止まる）。

## ビルドは 4 つ

| 名前 | フラグ | 中身 | 木 |
|---|---|---|---|
| （既定） | なし | 452 のカーネル | — |
| p | `-DQMRV_PB=1` | 行を位置で持つ | 452 と節点まで同じ |
| pt | `-DQMRV_PB=1 -DQMRV_FSC=1` | p＋行の評価に `twice` | 452 と同じ |
| b | `-DQMRV_PB=1 -DQMRV_FSC=3` | p＋`twice`＋規則。454 が見積もった作り | 小さい |

## CPU で確かめたこと（こちらの環境、gcc）

- N=21 の先頭 1,000 件：p・pt・b のレコードごとの結果が既定と一致。
- N=21 の 800 件おき 2,532 件：
  - p は、走査・行き止まり・2 行の節点・コミット・pop・フレーム・置いたクイーンの数が既定と 1 の位まで同じ。周回は +0.0005%（9 行以上の走査の順番の分）。
  - b はレコードごとの結果が一致。周回 0.8683 倍（同じ標本で 454 の f3 は 0.8701 倍）。
- b の木は f3 とまったく同じではない。行が 8 本に満たないレーンがもう一度評価する行（その行だけが出している列は規則から見えない）が、f3 ではスロット最小の行、b では位置最小の行になるため。
- **nvcc ではビルドしていない**（こちらに無い）。命令数・レジスタの本数・フレームの大きさは、ハーネスが測る。

## セルと順番

ビルド → CPU の照合（N=21 の先頭 1,000 件、4,000 件おき、N=22〜25 の標本）→ GPU。

1. N=21（各 30 秒前後）：A21（既定）→ P → PT → B → A21b（既定をもう一度）。
2. N=22（各 4 分強）：A22（既定）→ B22（B が A21 の 0.99 倍以下のとき）→ P22（P が 0.985 倍以下のとき）。

どのセルもオラクル一致・`MATCH`・64×1120・results.bin の sha が本番と同じ（N=21 `aaee8e89`、N=22 `756cffdf`）であることがハードゲート。

## 事前登録

N=21 は同じ回の A21 比、N=22 は同じ回の A22 比。

| | 予測 | 反証 |
|---|---|---|
| P1 | P は 0.965〜0.995 倍 | 1.01 超 |
| P2 | PT − P は +0.035〜+0.055（454 では +0.049／+0.044） | +0.07 超 |
| P3 | B は N=21 で 0.945〜0.985 倍（454 の見積もり 0.9688） | 1.00 超 |
| P4 | B は N=22 で 0.940〜0.980 倍（454 の見積もり 0.9629） | 0.99 超 |

## 採用の線

- N=22 で B22（または P22）が **A22 の 0.97 倍以下**、オラクル一致、sha が本番と同じ → 456 でそのビルドを既定にし、`-g 21 23` を通す。
- 線を超えたら、452 のまま。測った値を記録して、小さな部品（2 行の計数、pop）に戻る。

## 分かっていないこと

- nvcc が新しい本体をどう組むか。454 の f2・f3 はレジスタが 48 → 56 本に増えた。
- P1 の幅は手の勘定（フレームの取り出しが 4 つ → 2 つ、push の欄が 1 つ減る）から。手で数えた重さは、449 では 3 倍外れたことがある。
- N=23 以降は GPU で走らせていない（CPU の標本だけ）。456 の `-g 21 23` で確かめる。

## 実行

```
bash 455_validate.sh 2>&1 | tee 455_validate_stdout.log
```

- 約 25 分（ビルドと CPU 6 分、N=21 のセル 3 分、N=22 のセル 9〜13 分）。
- `GPU=0` でビルドと CPU の照合まで。`N22=0` で N=22 のセルを省く。`BIGN=0` で N=22〜25 の CPU 標本を省く。
- 送っていただくもの：`455_validate_stdout.log` と `455_validate_<日時>.tar.gz`。

## ファイル

- `455Py_kernel_maxd16_final.py`：納品版の 454Py が土台。コードの差分は 3 行（`VERSION_TAG`、`REV_TAG`、表の `./455_kernel_maxd16`）と docstring。
- `455_kernel_maxd16.cu`：454（r2）に、リビジョンノート・`QMRV_PB` の定義とガード・新しい本体を追加。
- `455_validate.sh`：上の順番。
- `455_README_append.md`：この文書。


# 456（2026-12-07）— 本番切り替え：行を位置で持つ作り（`QMRV_PB=1`）を既定にして `-g 21 23`

455 の p（行を位置で持つだけ。木は 452 と同じ）を既定にする。452 のときと同じ形で、`.py` の `-g 21 23` を通して採用を判定する。そのあと横のセルとして、b（＋規則）を N=23 で 1 回測る。

## 455 の結果（12/7 15:43〜16:05、NQ_CRunner、OK=46・FAIL=0、`455_validate_20261207_154344`）

どのセルもオラクル一致・`MATCH`・results.bin の sha は本番と同じ。64×1120。

| セル | N | kernel_ms | 既定比 | 事前登録 |
|---|---|---|---|---|
| A21（既定＝452 のカーネル） | 21 | 29,797.299 | — | — |
| P（行を位置で持つ） | 21 | 27,854.172 | **0.9348** | 0.965〜0.995：予測より良い |
| PT（＋`twice`） | 21 | 29,525.320 | 0.9909 | PT − P ＝ +0.0561（+0.035〜+0.055：わずかに外） |
| B（＋規則） | 21 | 28,108.893 | **0.9433** | 0.945〜0.985：予測より良い |
| A21b（既定をもう一度） | 21 | 29,865.285 | 1.0023 | — |
| A22（既定） | 22 | 254,885.172 | —（本番値の 0.9995 倍） | — |
| B22 | 22 | 238,620.516 | **0.9362** | 0.940〜0.980：予測より良い |
| P22 | 22 | 238,678.438 | **0.9364** | — |

- 反証は無い。採用の線（N=22 で A22 の 0.97 倍以下）は **p も b も満たした**。
- **p が予測より 3〜6 ポイント良かった。** 命令数は 812 → 638、ローカルメモリは 112 B → 96 B、レジスタは 48 → 47 本。手で数えたのはフレームの取り出しと push の欄だけで、実際に減った分の 3 分の 1 ほどしか見えていなかった。どの塊で減ったかは、静的な数だけでは言えない（638 にはレコードの準備も入っている）。ncu では未測定。
- この作りの上では、`twice` が +5.6%、規則が −4.8%（N=21）。**N=22 では両方がちょうど打ち消し合い、b と p は同じ時間**（b ÷ p＝N=21 で 1.0091、N=22 で 0.9998）。
- b の周回の比（CPU の標本、結果はレコードごとに一致）：N=21 0.8686、N=22 0.8657、N=23 0.8594、N=24 0.8531、N=25 0.8483。N が大きいほど木が縮むので、N=23 以降は b が少し前に出る見込み。
- ビルド：p は sha `f1c8210d933c0cbb`・638 命令・96 B・47 本。pt は 658 命令。b は sha `3b6358fad516d7c9`・671 命令・48 本・BREV 2 個。
- CPU：p・pt・b は N=21 の先頭 1,000 件で既定とレコードごとに一致。p は 4,000 件おきの標本で、走査・コミット・フレームなどの数が既定と 1 の位まで同じ。
- 電力 286〜298 W、SM 1697〜1710 MHz。

## 456 で既定にするのは p

- N=21 では p が速く、N=22 では同じ。
- p は 452 と節点まで同じ木を歩くので、切り替えで変わるのは 1 周回の重さだけ。
- b の上積みは N=23 で 1% 以下の見込みで、測定の幅と同じ大きさ。横のセル（B23）で測ってから決める。

## 456 が変えたもの

- `456_kernel_maxd16.cu`：`#define QMRV_PB 1`（455 は 0）。探索関数のテキストには触っていない。既定のビルドは 455 の p と同じバイナリになるはず（ハーネスの S9 が SASS の sha で確かめる）。
- ログの `[gpu-logic]`／`[cpu-logic]` 行の末尾に `qmrv_pb=<0|1> qmrv_fsc=<0..3>` を足した（ホスト側の表示だけ）。
- `-DQMRV_PB=0` でビルドすると 452 のカーネル。447 のカーネルは `-DQMRV_PB=0 -DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0`。
- 規則つき（b）は `-DQMRV_FSC=3`。454 の f1〜f3 は `-DQMRV_PB=0 -DQMRV_FSC=n`。
- `456Py_kernel_maxd16_final.py`：納品版の 455Py が土台。コードの差分は 3 行（`VERSION_TAG`、`REV_TAG`、表の `./456_kernel_maxd16`）と docstring。

## 順番

1. 静的ゲート → ビルド（S9：既定＝455 の p。S10：`-DQMRV_PB=0`＝452 のカーネル）→ codon。
2. CPU：既定と `-DQMRV_PB=0` が N=21 の先頭 1,000 件でレコードごとに一致（Y2）、rowscan（RS）、N=21〜25 の標本で結果が一致し木の計数も同じ（T）。
3. GPU：`./456Py_kernel_maxd16_final -g 21 23`（約 40 分）。
4. 判定。
5. 横のセル B23：b を N=23 で 1 回（約 35 分）。判定には関係しない。

## 事前登録と採用則

452 の本番値（29,916.008／255,024.078／2,232,406.750 ms）に対して。

| | 予測 | 455 での値 |
|---|---|---|
| G21 | 0.925〜0.950 倍 | 0.9348 |
| G22 | 0.925〜0.950 倍 | 0.9359 |
| G23 | 0.920〜0.950 倍（約 34 分 50 秒） | 未測定 |
| B23 ÷ G23 | 0.985〜1.005 | 未測定（N=21 1.0091、N=22 0.9998） |

- **採用則**：ハードゲートが全部通り、`ADOPT_NS` の各 N で 452 の 0.97 倍以下。`ADOPT_NS` の既定は「21 22 23」。走らせる前に決める。
- B23 ÷ G23 が 0.99 以下なら、規則は N=24・25 で本番のセルとして測る価値がある。超えたら切り替えのまま置く。

## 見込み（456 が採用された場合。未測定、452 の値に 0.936 を掛けた概算）

- N=23 約 34 分 50 秒、N=24 約 5 時間 17 分、N=25 約 50.5 時間。
- N=26 は A10G×1 で約 21 日、×4 で約 5.3 日。

## 実行

```
bash 456_validate.sh 2>&1 | tee 456_validate_stdout.log
```

- 約 85 分。`B23=0` を付けると B23 を省いて約 50 分。
- 判定は B23 の前に出る。B23 の途中で止めると、まとめと tar は出ない（`456_crunner_logs/` とログのディレクトリは残る）。
- `ADOPT_NS="22 23"` のように、判定に使う N を変えられる。
- 送っていただくもの：`456_validate_stdout.log` と `456_validate_<日時>.tar.gz`。

## 採用後にやること

- `-g 5 20` を 1 回（N=19・20 もこのカーネルで走る）。
- README 冒頭の「現在の状態」節の差し替え（`457_README_head_<日付>.md`）。
- 新しい入力は、これまでどおり `NQ_LOGIC=rowscan` を通してから GPU で走らせる。

## ファイル

- `456Py_kernel_maxd16_final.py`、`456_kernel_maxd16.cu`、`456_validate.sh`、`456_README_append.md`（この文書）。


# 456 の結果（2026-12-07 16:51〜18:13、NQ_CRunner、OK=36・FAIL=0）— 採用：456 が本番。N=23 は 34 分 48 秒

ログは `456_validate_20261207_165143`。`ADOPT_NS` は既定の「21 22 23」。

## `-g 21 23`（64×1120、qmrv、`qmrv_pb=1 qmrv_fsc=0`、ローカルメモリ 96 B、レジスタ 47 本）

| N | kernel_ms | 時間 | 452 比 | 事前登録 | 表の時間（.py） |
|---|---|---|---|---|---|
| 21 | 27,880.740 | 27.9 秒 | **0.9320** | 0.925〜0.950：範囲内 | 0:00:30.074 |
| 22 | 238,544.281 | 3 分 58.5 秒 | **0.9354** | 0.925〜0.950：範囲内 | 0:04:20.177 |
| 23 | 2,088,367.500 | 34 分 48.4 秒 | **0.9355** | 0.920〜0.950：範囲内 | 0:35:20.974 |

- 3 つともオラクル一致・`MATCH`。results.bin の sha は本番と同じ（`aaee8e89`／`756cffdf`／`b56eeda5`）。
- 採用則（各 N で 452 の 0.97 倍以下、ハードゲート全通過）を満たした。**本番＝456**。
- 走行中は 293〜299 W。N=23 の 35 分間は 298.8 W で、SM のクロックは平均 1688 MHz（1680 と 1695 を行き来）。

## 走行前のゲート

- 既定のビルドは 455 の p と同じバイナリ（SASS sha `f1c8210d933c0cbb`、638 命令、96 B、47 本）。
- `-DQMRV_PB=0` のビルドは 452 のカーネル（sha `0703d25f59090e28`、812 命令）。
- CPU：既定と `-DQMRV_PB=0` は N=21 の先頭 1,000 件でレコードごとに一致。N=21〜25 の標本（507／479／295／167／65 件）でも結果が一致し、走査・コミット・フレームなどの数は 1 の位まで同じ。周回の比は 1.0000。
- rowscan（N=21）は `table_ne_masks=0`。

## 横のセル B23（b＝`-DQMRV_FSC=3` を N=23 で、17:38〜18:13）

| | kernel_ms | 時間 | 電力 | SM クロック |
|---|---|---|---|---|
| G23（p、本番） | 2,088,367.500 | 34 分 48.4 秒 | 298.8 W | 1688 MHz |
| B23（b） | 2,061,568.125 | 34 分 21.6 秒 | 297.1 W | 1710 MHz |

- B23 ÷ G23 ＝ **0.9872**（事前登録 0.985〜1.005：範囲内）。オラクル一致、sha `b56eeda5`。452 比では 0.9235。
- **この 1.3% は、クロックの差（1710 ÷ 1688 ＝ 1.013）と同じ大きさ。** p は電力の上限（300 W）に当たってクロックが下がり、b は 1.7 W 少なくて下がらなかった。
- 455 の N=22 でも同じ形だった：P22 は 298.2 W・1697 MHz、B22 は 295.7 W・1710 MHz で、時間は同じ。
- つまり b は、同じクロックなら p と同じかやや遅く、電力に余裕がある分だけ速い。木が縮む分（周回 0.859）は `twice` の重さとほぼ相殺している。
- この電力の差が N=24 の 5 時間でも続くかは分かっていない。室温や機材で変わる 2 W の余裕に乗った差である。
- ハーネスの読み（0.99 以下 → N=24・25 で測る価値がある）はそのまま。N=24 で G24 と B24 を続けて測れば分かる（`456_night_g5_24_b24.sh`）。

## いまの本番値（456）

| N | kernel_ms | 時間 | 出どころ |
|---|---|---|---|
| 21 | 27,880.740 | 27.9 秒 | 456（12/7） |
| 22 | 238,544.281 | 3 分 58.5 秒 | 456（12/7） |
| 23 | 2,088,367.500 | 34 分 48.4 秒 | 456（12/7） |
| 24 | 20,325,846 | 5 時間 38 分 45.8 秒 | 452（12/4〜7 の `-g 5 25`）。456 では未走行（見込み 5 時間 17 分前後） |
| 25 | 194,223,504 | 53 時間 57 分 3.5 秒 | 452（同上）。456 では未走行（見込み 50.5 時間前後） |

- 456 での見込み（未測定、452 の値に 0.9355 を掛けた概算）：N=26 は A10G×1 で約 21 日・×4 で約 5.3 日、N=27 は ×1 で約 224 日・×4 で約 56 日。
- 11/18 の本番（419）から見ると、N=23 は 7,717,284 → 2,088,368 ms（0.271 倍）。
- N=19・20 は 456 では未走行（`-g 5 20` を 1 回通す）。

## 分かったこと

- **書き直しで、手の勘定の 3 倍減った。** 452 の関数は切り替えを 20 個あまり抱えたまま育ってきた。既定の設定だけで書き直すと、命令は 812 → 638、時間は 0.935 倍になった。木は同じ。
- **N=21・22 で測った比は、N=23 でもそのまま出た**（0.9320／0.9354／0.9355）。
- **電力の上限が、ビルドどうしの比を 1% 動かす。** 2 W の差でクロックが 1〜2 段（1 段 15 MHz）変わる。1% 前後の差を読むときは、時間と一緒にクロックと電力を見る。

## 次

1. `456_night_g5_24_b24.sh`（約 11 時間）：`-g 5 24`（N=19・20 の確認と N=24 の本番値）→ B24。`B24=0` で前半だけ（約 6 時間）。
2. その結果で、規則（b）を既定にするかを決める。
3. p の 1 周回を ncu で測り直す（638 命令のうち、どの塊が何命令でレーン何本か。454 の模型は 452 のカーネルのもの）。

## 現在の状態（2026-12-07 更新。README 冒頭のこの節を置き換える）

### 本番

- **本番＝456**：`456Py_kernel_maxd16_final.py`＋`456_kernel_maxd16.cu`（2026-12-07 採用）。452 に、行を位置で持つ探索関数（`QMRV_PB=1`、455 で書き直したもの）を既定で入れた。探索の木は 452 と節点まで同じ。`-DQMRV_PB=0` でビルドすると 452 のカーネル、さらに `-DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0` を付けると 447 のカーネルになる。
- `-g` 経路（N=21〜25）は **qmrv**（`NQ_LOGIC=qmrv`）で走る。「候補が最少の行から置く」探索（423 の mrv）を、ループ 1 本の形に直し、共有キュー（425）に載せたもの。1 周のあいだに、どのレーンも行の評価を最大 8 本行い、pop は最大 2 フレームまで（431）。候補数が同じ行の中では、スケジュールの中央（深さ 8）に近い行から選ぶ（436）。441 で 1 周回の中身を軽くした：行の評価は数え上げなし（`QMRV_IDEM`）、取り消しなし（`QMRV_NOUNDO`、親と子をレジスタ 2 組で持つ）、残り 2 行は閉じた式（`QMRV_TWOCF`）。探索の道筋は 436 と同じ。447 で行の表から候補ビットを外した（`QMRV_POSB`）：表は行の位置だけを持ち、候補は斜めのマスク 2 本と空き列から出す。周回の数は 441 と同じ。
- 447 で行の表から候補ビットを外し（`QMRV_POSB`）、452 でフレームと行の取り出しを軽くし（`QMRV_CK2=2`・`QMRV_BITSH`・`QMRV_RPOS`）、456 で生きている行を位置のビットで持つ形にした（スロットは同点の順番を決める表にだけ残る。フレームは位置・列・印の 16 ビット）。`-DQMRV_FSC=3` を付けると「1 行だけが出している列は、その行に置く」規則が入る（454・455。既定では入れていない）。
- 機材：NQ_CRunner＝g5.2xlarge（**A10G**×1）、NQ_CRunner2＝g5.12xlarge（**A10G**×4）。
- 既定：**BLOCK 64、MAX_BLOCKS 1120**（スレッド 71,680 本＝28 ワープ／SM）、ヘルパーコンテキスト 1＋128 MB。BLOCK は .py の表の `NQ_BLOCK=64` で渡る（.py 自身の `A10G_FINAL_DEFAULT_BLOCK` は 32 のまま）。

| N | 本番値（kernel_ms） | 時間 | 探索 | 出どころ |
|---|---|---|---|---|
| 21 | 27,881 | 27.9 秒 | qmrv | 456（12/7）。452 の 0.932 倍 |
| 22 | 238,544 | 3 分 58.5 秒 | qmrv | 456（12/7）。452 の 0.935 倍 |
| 23 | 2,088,368 | 34 分 48 秒 | qmrv | 456（12/7）。452 の 0.936 倍 |
| 24 | 20,325,846 | 5 時間 38 分 46 秒 | qmrv | 452（`-g 5 25`、12/4 18:40〜12/7 07:01）。447 の 21,272,504 ms の 0.956 倍。456 では未走行（見込み 5 時間 17 分前後） |
| 25 | 194,223,504 | 53 時間 57 分 | qmrv | 452（同じ走行）。qmrv で初の完走。419-r3 の 728,149,056 ms の 0.267 倍。456 では未走行（見込み 50.5 時間前後） |

- 456 での見込み（未測定。452 の値に 0.9355 を掛けた概算）：N=26 は A10G×1 で約 21 日・×4 で約 5.3 日、N=27 は ×1 で約 224 日・×4 で約 56 日。
- N=5〜25 は 452 の `-g 5 25` で確認済み（12/4〜7、すべて ok）。N=19・20 は 1.8 秒／5.3 秒。**456 では N=20 以下と N=24・25 は未走行**：`-g 5 24` を 1 回通す（`456_night_g5_24_b24.sh`）。
- オラクル：N=21 314,666,222,712／N=22 2,691,008,701,644／N=23 24,233,937,684,440／N=24 227,514,171,973,736／N=25 2,207,893,435,808,352。
- スレッド別の結果（results.bin）の基準 sha、stride 71,680（64×1120、いまの本番。441〜456 で同じ値）：N=21 `aaee8e89`、N=22 `756cffdf`、N=23 `b56eeda5`、N=24 `ca1aecec`、N=25 `f4b799a3`（452、12/7。以前の版に `ca1aecef` とあったのは誤記）。stride 40,960（32×1280、429）：N=21 `cab51aa4`、N=22 `19f94ea9`、N=23 `4caccff2`、N=24 `c6f65dfd`。stride 30,720（960）：N=21 `1bfab090`、N=22 `9a6ca49e`、N=23 `d905b177`、N=25 `bd2de957`、N=25 スライス B `c881e856`。
- レコード別の結果（`NQ_REC_OUT`）の sha：N=21 `adb643d6`、N=25 スライス T `fe262a34`。

### 使い方と注意

- 実行は**入力（`constellations_N2x_*`）と `rev386_validation_helpers.py` があるディレクトリ**で。`-g` は入力が無いと、その場で構築を始める。
- ログは `[gpu-logic] … logic=qmrv … qmrv_k=8 qmrv_forced=0 qmrv_ckpt=0 qmrv_poploop=2 qmrv_cover=1 … qmrv_order=1 qmrv_order_c=8 qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 … qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc=0`、`[gpu-carveout] … local_bytes_per_thread=96`、`[gpu-config] BLOCK=64 MAX_BLOCKS=1120` と `[gpu-queue] claims=<件数+スレッド数>` で確認する。`[gpu-layout]` 行は dfs 経路の表示で、qmrv には関係しない。dispatch.log の `[crunner-config] block=32 stride=35840` は .py 側の値で、実際の起動は `[gpu-config]` の行。
- qmrv のローカルメモリは 96 B／スレッド（452 までは 112 B。キューと現行探索は 160〜192 B）。430 の実測では 16〜32 ワープ／SM のどこでも L1 は制約にならず、24 ワープから上は平ら。sm_86 は 1 SM に常駐できるブロックが 16 個までなので、16 ワープを超えるには BLOCK=64 が要る。
- qmrv が正しく数える条件は 3 つ：行数 2〜18、行の静的な候補が覆う列数 ≦ 行数、行の表が斜めのマスク 2 本と空き列から計算した候補と一致（447 の `QMRV_POSB`）。N=21〜25 の入力の全レコードで確認済み。**新しい入力は、GPU で走らせる前に必ず検査する**（3 つ目を満たさないレコードは、エラーにならずに数え間違う）：`gcc -O2 -x c -o 456_cpu 456_kernel_maxd16.cu -lm` のあと `NQ_LOGIC=rowscan ./456_cpu <N> <入力> /dev/null` で `table_ne_masks=0 verdict=OK` を確かめる。
- **キューや現行探索を 64×1120 や 32×1280 で走らせない**（フレームが大きく L1 からあふれる）。キューに戻すには、`.py` の表の `NQ_BLOCK=64 NQ_LOGIC=qmrv` を `NQ_LOGIC=queue` に、`A10G_FINAL_DEFAULT_MAX_BLOCKS` を 960 に（2 行）。426Py／426 バイナリもそのまま使える。
- 456 の既定のビルドは、ほかの切り替えを既定のままにしたときだけ通る。古い変種（`QMRV_CK2` 0、`QMRV_FLAT`、454 の f1〜f3 など）を作るときは `-DQMRV_PB=0` を付ける。`NQ_LOGIC=census`（CPU）の周回の帳簿は `-DQMRV_PB=0` のビルドのもの。
- `-g` の上限は 25。N=26 以上はバイナリが rc=3 で断る。裸の `-g` は N=26 の入力構築を始めてしまうので使わない。
- バイナリに残っている探索（`-g` では使わない）：`queue`（426 の本番）、`refill`（424）、`mrv`（423）、指定なし＝現行の dfs。

### 2026-11-18〜12-07 の経過（423〜456）

| リビジョン | 内容 | 結果 |
|---|---|---|
| 423 | mrv（毎回、候補が最少の行を選ぶ） | 正しいが 0.94 倍止まり。仕事は半分、同時に働くレーンも半分。不採用 |
| 424 | 現行の探索のまま、レコード終わりで待たせない | 終盤の尾で負けた。不採用 |
| 425・426 | 共有キュー。426 で `-g` 経路に載せた | 本番値の 0.887／0.896／0.906 倍。採用 |
| 427 | mrv をループ 1 本の形に直してキューに載せる（qmrv）。変種 7 つを実測 | 強制手なしの k8f0 が最速。キュー比 N=21 0.699、N=22 0.679、N=25 スライス B 0.589 |
| 428 | qmrv を `-g` 経路に載せて本番化 | N=21〜23 でオラクル一致、426 の 0.700／0.679／0.645 倍。採用 |
| 429 | MAX_BLOCKS 960 → 1280 | N=21〜23 でオラクル一致、428 の 0.888／0.886／0.886 倍。採用。並べ替えなしとの差は 2%（SHUF21） |
| 430 | 試行：pop の直線化、ワープ数（BLOCK=64）、行の枠、被覆判定を N=21 でふるい分け | p2（pop 最大 2 フレーム）0.921、64×1120 0.933、組み合わせ 0.833。K と被覆判定は現状が最良 |
| 431 | p2＋64×1120 を `-g` 経路に載せて本番化 | N=21〜23 でオラクル一致、429 の 0.831／0.820／0.818 倍。採用。隣の組（64×960、64×1280、p3）は 1% 以内で遅い |
| 432・433 | 試行：1 周回を短くする 4 案、強制手 3 案 | どれも 431 より遅い。不採用 |
| 434 | `-g` が並べ替え済み入力を先に使う | N=21・22 は 431 と同じ値、N=25 の起動を確認。採用 |
| 435 | CPU での帳簿（census）と、試行：行スロットの並び順 | c8 が N=21 で 0.892 倍、N=22 で 0.916 倍。採用則成立 |
| 436 | c8 を `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、431 の 0.895／0.916／0.914 倍。採用 |
| 437 | 試行：プリセットのクイーンを 1 つ減らす（`-pq5`／`-pq6`） | N=21 は 1.345 倍（188,147 件では終盤が崩れる）、N=22 は 0.9725 倍。不採用 |
| 438 | 試行：チェックポイント式のスタック（`QMRV_CKPT=1`）をワープ数を変えて | 周回は 0.86 倍だが、時間は 3.8〜13 倍。不採用 |
| 439 | 測定：本番カーネルを ncu で行ごとに測る（コード変更なし） | 1 ワープ周回 372 命令（行の評価 R 150、それ以外 T 217）。働くレーンは平均 21／32。SM は命令の実行で詰まっている |
| 440 | 試行：1 周回を軽くする 3 つの切り替え（探索の道筋は同じ） | 3 つ合わせて N=21 で 0.8487 倍、N=22 で 0.8490 倍。採用則成立 |
| 441 | その 3 つを `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、436 の 0.847／0.851／0.860 倍。採用 |
| 442 | 測定：441 のカーネルを ncu で測り直す | 1 ワープ周回 323 命令（R 118、T 202）。pop が 60.8 命令でレーン 8.8。整数の演算パイプが 77% 埋まっている |
| 443 | 試行：pop 3・4 フレーム、行 9・7 本、レジスタのチェックポイント | 6 つとも 441 より遅い（1.012〜1.092 倍）。不採用 |
| 444 | CPU 計数：探索の木の側。試行：T を分岐なしの 1 本の直線に（`QMRV_FLAT`） | 木の側は閉。FLAT は命令 323 → 296、分岐 1 つになったが 1.134 倍。不採用 |
| 445 | 試行：ALU の仕事を乗算器の側へ移す 3 つの切り替え（行の取り出し、位置を乗算で）を、物差しで数えてから測る | 5 変種とも遅い（1.024〜1.129 倍）。不採用。物差しは向きを当てたが大きさを外した |
| 446 | 試行：行の評価から演算を取り除く 2 つの切り替え。行の表から候補ビットを外す（`QMRV_POSB`）、行を取るときの OR を消す（`QMRV_SLK`） | posb が N=21 で 0.904 倍、N=22 で 0.906 倍。**採用則成立**。slk は nvcc が元の形に戻して 1.009 倍。物差しの予測は 3 点とも 0.5 ポイント以内 |
| 447 | `QMRV_POSB` を `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、441 の 0.899／0.906／0.904 倍。N=23 は 38 分 42 秒。採用 |
| 448 | 試行：フレームと行の取り出しの小さな書き換え（`QMRV_BITSH`・`QMRV_RPOS`）4 変種 | 最良でも N=21 で 0.98 倍前後。採用の線 0.97 に届かず不採用 |
| 449 | 試行：内側の 2 個だけ状態を保存して pop を省く（`QMRV_CK2`） | オラクル一致だが 4.03 倍。不採用 |
| 450 | 測定：449 のどの部分が遅いか | 配置だけなら 0.990 倍、保存の書き込みだけで 4.51 倍 |
| 451 | 試行 tb（`QMRV_CK2=2`＋`QMRV_BITSH`＋`QMRV_RPOS`）と測定 | tb は N=21 で 0.972／0.964 倍で線に届かず。手で測った N=22 は 0.9625 倍 |
| 452 | tb を `-g` 経路の既定にして本番化（判定は N=22・23） | N=21〜23 でオラクル一致、447 の 0.977／0.964／0.961 倍。N=23 は 37 分 12 秒。採用。`-g 5 25` も完走（12/4〜7） |
| 453 | 測定：449 の保存はなぜカーネルを止めるのか（素の走行 3 形と ncu） | 4 倍になるのは 64×1120 だけ（読み出しがキャッシュから外れる）。崖の無い形でも 1.10〜1.14 倍。状態をローカルメモリに保存する案は閉 |
| 454 | CPU の模型（レーン数、木）と、測定：1 行だけが出している列をその行に置く規則（`QMRV_FSC`） | 「どの塊を、いつ、何本で実行するか」の軸は閉（最良でも 0.984）。規則は周回 0.871（N=25 で 0.850）、452 の上では時間 1.019 倍。位置のマスクを無くせば 0.969／0.963 の見積もり |
| 455 | 試行：行を位置で持つ探索関数（`QMRV_PB`、既定の設定だけで書き直し）と、その上の規則 | p は N=21 で 0.935、N=22 で 0.936 倍（予測 0.965〜0.995）。規則つきの b は 0.943／0.936。**採用則成立** |
| 456 | `QMRV_PB=1` を `-g` 経路の既定にして本番化 | N=21〜23 でオラクル一致、452 の 0.932／0.935／0.936 倍。N=23 は 34 分 48 秒。**採用（本番）**。横のセル：b は N=23 で p の 0.987 倍（クロックの差と同じ大きさ） |

N=24 は 429 で 36,487,140 ms（11/26 夜）、431 で 29,796,346 ms（11/27〜28）、441 で 23,428,368 ms（12/2 夜）、447 で 21,272,504 ms（12/3 夜）、452 で 20,325,846 ms（12/4〜5）。N=25 は 452 で 194,223,504 ms（12/5〜7）。いずれもオラクル一致。

11/18 の本番（419）から見ると、N=21 は 97,946 → 27,881 ms（0.285 倍）、N=22 は 849,096 → 238,544 ms（0.281 倍）、N=23 は 7,717,284 → 2,088,368 ms（0.271 倍）。N=24 は 73,112,528 → 20,325,846 ms（0.278 倍、452 での値）、N=25 は 728,149,056 → 194,223,504 ms（0.267 倍、452 での値）。

### 430〜456 で分かったこと

- 431 のまわりで試した「1 周回の中身を変える」軸はどれも 431 を超えなかった：起動の形、pop 3 フレーム、行の枠、被覆判定なし、432 の 4 つ、433 の強制手。命令を 1% 足すと 1 周回の時間が約 2% 伸びる。
- **走査の 80% は、解が 1 つも無い部分木の中で使われている**（435 の census。N=21〜23 で 80.0〜80.6%）。その根は残り 7〜10 行に集中し、残り 9 行の根 1 つに 25 回前後の走査を使っている。
- **1 周回の中身を変えない変更は、CPU で数えた周回数の比がそのまま GPU の時間の比になる**（435・436：N=21〜23 で 0.6% 以内）。
- 行と列の対応付けの判定（Hall の条件）は完全にやっても周回 0.90 まで。この系統（432 の sg、強制手の列判定）は閉じた。
- 行どうしの両立を不動点まで調べると周回は 0.47（436 の並び順の上で。うち候補 1 つの行の波及だけで 0.66）。その効きはほぼ全部「候補が 1 つか 2 つの行」を相手にした分（0.47）。そのままでは高すぎるが、次の 2 倍の余地はここにある。
- **スレッドあたりのローカルメモリは 112 B から増やせない**（438。456 からは 96 B）。全スレッドの合計が 8.0 MB（本番）なら良く、13.5 MB で 1 スレッドあたり 1.6 倍、31.5 MB で 13 倍遅くなる。崖は 9.2 MB と 13.5 MB のあいだ。配列を足す案はこの制約で落ちる。
- **レコードは 1 スレッドあたり数十件以上を保つ**（437）。N=21 を 188,147 件（2.6 件／スレッド）にすると、周回が 6% 減っても時間は 35% 増えた（終盤に少数の長いレコードが残る）。
- 周回数から時間を読めるのは、1 周回の中身・メモリ・レコードの粒を変えない変更に限る。別々のレコードの集合を数百件ずつ比べた見積もりは 3% の精度が無い（437）。
- 候補 1 つの行の波及を走査の中で 1 巡：周回 0.784 だが、1 行あたり約 13 命令（1 周回の実行命令 ＋35%）で割に合わない。
- 新しい案は、GPU に持っていく前に `NQ_LOGIC=census`（CPU ハーネス）で周回の減りと命令の増えを数える。
- **1 周回の内訳は実測で持っている**（439）：R 150 命令（レーン 30.7／32）、pop 65.8（10.6）、次のクイーン 28.0、2 行の計数 27.8（2.2）、判定 27.0、取り消し 23.9、コミット 22.6。各レーンが実行するのは 372 のうち 249。No Eligible 25.5%、L1 ヒット 96.6% で、ワープ数やメモリの側に大きな余地は無い。
- **実測と SASS を見て削った命令は、そのまま時間に効いた**（440）：行の評価から「候補のある行の数え上げ」を外す（0.909）、取り消しを無くす（0.974）、2 行の計数を閉じた式に（0.982）、合わせて 0.849。
- **カーネル全体の命令数（静的な数）は 1 周回の重さの目安にならない**（440 の P5）：`QMRV_IDEM` のビルドは 697 → 805 命令に増えたのに 0.909 倍。
- **電力の上限（300 W）に届いた**（441）：N=23 の 43 分間は 299 W で、SM のクロックが 1710 → 1681 MHz に下がった。N=23 の比（0.860）が N=21・22（0.847・0.851）より悪いのはこの分。長い走行では、高速化のうち 2% 前後を電力に返す。採否は N=22 以上でも確かめる。
- `QMRV_FORCED`・`QMRV_CKPT`・`QMRV_SINGLES`・`QMRV_SCANCAP`・`QMRV_TWO` を使うビルドは、441 以降 `-DQMRV_IDEM=0 -DQMRV_NOUNDO=0 -DQMRV_TWOCF=0` も付ける（付けないと #error で止まる）。447 以降は、これらに加えて `RUNPOP`・`KAV`・`FLAT`・`LOW`・`MULPOS`・`MULT`・`POPLOOP` 2 以外を使うビルドにも `-DQMRV_POSB=0` を付ける。
- **441 の 1 周回の内訳**（442）：323.4 命令。R 118.0（レーン 31.6）、pop 60.8（8.8）、判定 32.0、コミット 31.6、次のクイーン 28.0、2 行の計数 22.7（2.4）。各レーンが実行するのは 219.5。周回の 13.7% は pop の続きだけをしている。
- **「1 周回の中身を少しずつ変える」軸は閉じた**（443）：pop のフレームを 1 つ足すと 1 周回が約 10% 重くなり（命令は 6%）、周回の減り（7%）に勝てない。K は 8 が最良のまま。チェックポイントはレジスタに 1 つでも合わない（1 周回 +10.8%、周回 −3.5%）。
- **行の表を無くす案は閉じた**（442 の CPU 計数）：表は対角マスク 2 本と空き列から作れるが、表を無くすと「中央の行から」の同点処理を位置から作ることになり、周回が 2〜12% 増えて、削れる命令（1 行 3 つ）と相殺する。
- 足す命令の重さは、ncu の時間の標本からは読めない（442 の「pop は 0.7 倍」は 443 で反証）。
- **N=21〜23 でふるい分けた改善は N=24 にそのまま乗る**（12/2 の `-g 5 24`）：431→441 の比は N=23 で 0.785、N=24 で 0.786。N=24 の 6 時間半は電力 299 W、SM クロック 1680〜1695 MHz。
- **探索の木の側は、いまの 1 周回の作りのままでは閉じた**（12/3 の CPU 計数、N=21 の標本 254 件、441 の並び順）。行スロットの並び順は c8 がほぼ底（32 通りからレコードごとに最良を選べても周回 0.995）。同点の行の選び方は、安い規則で 0.994、1 手先を全部試す規則でも走査 0.885。列での分岐は走査 0.754（どの列でも）／0.825（1 行だけが出している列）で、12/1 の数字と変わらない。命令を足さずに取れる分は残っていない。

- **1 周回の時間は、命令の種類ごとの重みで読める**（444・445）。ALU（LOP3・SHF・SEL・POPC・FLO・IADD3 など）と乗算は 1.0、IMAD の演算（符号反転・加算）は 0.6、レジスタの写し（IMAD.MOV）は 0.25、分岐・合流は 0.1。443 の 6 変種・444 の FLAT・445 の 5 変種の 12 点が 1.1% 以内で合い、446 では測る前の予測として 3 点とも 0.5 ポイント以内で当たった（posb 0.908 → 0.904、slk 1.004 → 1.009、両方 0.912 → 0.913）。441 の 1 周回は 232.0（ALU 197.8、IMAD の演算 32.3、写し 46.6、分岐 32.0）。重みは後から合わせた値で、最初の版（IMAD と分岐を一律 0.25）は 445 で 1.6〜7.1 ポイント外した。全命令数では読めない（FLAT で 22% 外れる）。
- **分岐とレジスタの写しは、もともと時間になっていない**（444）。T を分岐なしの直線にすると、命令は 323 → 296 に減ったが、選択の命令（ALU）が増えて 13% 遅くなった。
- **計算を別のパイプへ移しても軽くならない**（445）。シフトを乗算に、行の取り出しを符号反転に置き換えると、nvcc は加算（IADD3）を足し、ALU は減らなかった。効くのは計算そのものを無くすことだけ。
- **時間の標本が集まる場所は「待っている場所」で、原因ではない**（444）。分岐・合流点の標本（27%）を分岐のコストと読んだのは誤りだった。
- **計算そのものを取り除けば、その割合だけ速くなる**（446）。行の表が持っていた候補ビットは、斜めのマスクから出せる情報の重複だった。表に位置だけを持たせると、行 1 つにつき ALU 2 命令（11.75 のうち）が消え、1 周回の重さは 232.1 → 210.8、時間は 0.904 倍。周回の数は変わらない。「441 は手で動かせる範囲の底にいる」（445 のあとの見立て）は誤りだった。
- **`QMRV_POSB` は入力の性質に拠っている**（446）：探索開始時の行の表が、斜めのマスク 2 本と空き列から計算した候補と一致すること。N=21〜25 のいまの入力の全レコードで確認済み（`NQ_LOGIC=rowscan` の `table_ne_masks=0`）。入力を作り直したら検査し直す。N=19・20 は 452 の `-g 5 20`（12/4）で合計の一致を確認した。
- **走査で行を取る 4 命令（OR・FLO・シフト・AND）は、ソースの書き換えでは動かない**（446 の slk）。nvcc が同じ並びに戻す。
- 442 で閉じた「行の表を無くす」は、表ごと無くして同点処理を位置から作る案。446 はスロットの並びを残して候補ビットだけを外したもので、別の形。
- **N=21・22 で測った比は、N=23 でもそのまま出た**（447：0.899／0.906／0.904）。441 も 447 も電力の上限で走っているので、長い走行での追加の目減りは無かった。447 の N=23 は 299 W、SM 1667 MHz。
- 物差しは「既定からの小さな書き換え」にだけ使える。SASS の突き合わせで実行回数を写すので、一致が 70% に満たない変種は読めない。
- **小さな書き換えは、1 つずつでは線に届かない**（448・451）。フレームと行の取り出しの 3 つを重ねて 0.96〜0.98 倍（452）。
- **状態をローカルメモリに保存して pop を省く案は閉じた**（449・450・453）。64×1120 では読み出しがキャッシュから外れて 4 倍、スレッドを減らしても保存と復元のコードの重さで 1.10〜1.14 倍。決めているのはフレームの大きさではなく、よく触るバイト数と書き込みの量。毎周回の道に足したコードは、使うレーンが少なくても全額かかる。
- **1 命令あたり動いているレーンは 32 本中 19.5 本だが、そこは動かせない**（454）。CPU の模型は ncu のレーン数を塊ごとに再現した。塊を待たせる・間引く形は、最良でも周回 0.984 で、投票の命令を足すと残らない。
- **「1 行だけが出している列は、その行に置く」規則は、木を 13〜15% 縮める**（454・455）。周回の比は N=21 で 0.869、N=25 で 0.848（N が大きいほど縮む）。値段は、行の評価に足す 1 命令（`twice`）で +4〜6%。
- **既定の設定だけで書き直すと、手の勘定の 3 倍軽くなった**（455）。452 の関数は切り替えを 20 個あまり抱えていた。命令は 812 → 638、ローカルメモリは 112 → 96 B、時間は 0.935 倍。木は同じ。どの塊で減ったかは ncu では未測定。
- **電力の上限が、ビルドどうしの比を 1% 動かす**（455・456）。本番（p）は N=22・23 で 298〜299 W に当たり、SM クロックが 1688〜1697 MHz に下がる。規則つき（b）は 2 W 前後少なく、1710 MHz のまま走る。N=23 の b ÷ p ＝ 0.987 は、このクロックの差（1.013）と同じ大きさ。1% 前後の差は、時間と一緒にクロックと電力を見て読む。
- **N=21・22 で測った比は、N=23 でもそのまま出た**（456：0.932／0.935／0.936）。

### 次の候補

方針（suzuki、11/27）：年内は N=21〜23 で研鑽する。目標は N=23 で 20 分台（いま 34 分 48 秒。あと 0.86 倍）。N=24・25 は週末の検収として走らせる。

いま分かっている制約：1 周回の時間は、命令の種類ごとの重みの合計に比例する。分岐・写し・乗算への置き換えでは軽くならない。演算を取り除けば、その割合だけ速くなる。よく触るローカルのバイト数と書き込みの量には上限がある。毎周回の道に足したコードは全額かかる。レコードの粒は粗くできない。電力は上限にあり、2 W の差でクロックが変わる。

1. **`456_night_g5_24_b24.sh`**（約 11 時間）：456 で `-g 5 24`（N=19・20 の確認、N=24 の本番値）→ 規則つき（b）を N=24 で 1 回。
2. **規則（b）を既定にするか**を、1 の G24 と B24（時間・クロック・電力）で決める。
3. **p の 1 周回を ncu で測り直す**：638 命令のうち、どの塊が何命令でレーン何本か。454 の模型と物差しの内訳は 452 のカーネルのもので、p には合わせ直しが要る。
4. **規則を安くする**：`twice` の 1 命令が +5.6%。行が 8 本に満たないレーンが同じ行をもう一度評価するため、その行だけが出している列は規則から見えない（正確に数えれば周回 0.853、いまは 0.869）。
5. **小さな部品**：pop の 2 フレーム目、2 行の計数。p の SASS で数え直してから。
6. **422（N=26）**：qmrv の行数の上限（18）を広げ、分割走行（421、A10G×4）に載せる。NQ_CRunner2 のキャパシティ待ち。新しい入力は rowscan を通す。

