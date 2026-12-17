#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
   ,     #_
   ~\_  ####_        N-Queens
  ~~  \_#####\       https://suzukiiichiro.github.io/
  ~~     \###|       N-Queens for github
  ~~       \#/ ___   https://github.com/suzukiiichiro/N-Queens
   ~~       V~' '->
    ~~~         /
      ~~._.   _/
         _/ _/
       _/m/'


Python/codon Ｎクイーン コンステレーション版 CUDA 高速ソルバ

鈴木は2026年12月、ミレニアム懸賞問題（世界7大難問）の1つである『P対NP問題』と密接に結びついたN-Queens問題のN26を92時間で解決し世界記録であるN27の解決に王手をかけた。N21-N23は1998年にフランス国立情報学自動制御研究所（INRIA）が300プロセッサで約2か月をかけて解決、N24は2024年に電気通信大学(日本)の研究グループが並列処理で22日間をかけて解決、N25は2005年にINRIAが260台のPCで約半年をかけて解決、N26は2009年にドレスデン工科大学(ドイツ)が377-FPGAで約10か月をかけて解決、その後、MCプロジェクト(ロシア)のスーパーコンピュータ（当時のTOP500掲載機）を使い2か月足らずで解決、N27は2016年にドレスデン工科大学が41-FPGAで約560日をかけて解決。Q(26) = 22,317,699,616,364,044（約2.2京通り）Q(27) = 234,907,967,154,122,528（約23.5京通り）

469 (2026-12-16)  N = 26 対応
  ・カーネルは 1 つのソースから 2 つ作る。
      ./469_kernel_maxd16   既定のビルド。468 のカーネルそのまま（SASS de5a076e63289e1c、616 命令、96 B）。N <= 25。
      ./469_kernel_n26      -DQMRV_N26=1。行の枠 19（N = 26、事前配置 7 個、スケジュールの深さ 18）。616 命令のまま、ブロック 104 B。
  ・この .py の変更は 6 か所：REV_TAG / VERSION_TAG、実行ファイルの表（深さ 17 まで → maxd16、18 → n26）、
    絞り込みファイルの名前と MAXDEPTH（深さ 18 → *.d18only_469.bin）、N >= 26 の並べ替えは 469_sched_sort.py、
    N = 26 の事前配置は 7 個（8 個だと 10 億件を超える）、preset_queens_for_sc()（下記）。N <= 25 の動きは 468 と同じ。
  ・不具合の回避：最終行のクイーン j の斜めの利きが 32 ビットに収まらないレコード（関数 8〜11 に回る）は、その利きが
    どこにも入らず、解を多く数える。N <= 25 では 1 件も無く、N = 26 が最初（43,036 件、開始位置 10 個）。
    その開始位置だけ事前配置を 8 個（j = 14）・9 個（j = 13）にして、この分岐を通るレコードを無くした。
  ・N = 26 の入力づくりは 469_build_input26.sh、分割しての本走行は 469_run26.sh（この .py の -g 26 26 は 1 本で走る）。

デタッチ
$ Ctrl + A + D

再開
$ screen -r nq25

実行
[g5.12xlarge x 1] N5-22[gpux1] N23-26[gpux4]
2026年 12月 16日 水曜日 17:03:03 JST
NQ_CRunner2$ set -o pipefail; bash 469_g5_26_run.sh 2>&1 | tee -a 469_g5_26_stdout.log
GPU mode selected                                                            
 N:             Total           Unique         hh:mm:ss.ms                  
 5:                10                0          0:00:00.000                  
 6:                 4                0          0:00:00.014    ok            
 7:                40                0          0:00:00.007    ok            
 8:                92                0          0:00:00.006    ok            
 9:               352                0          0:00:00.007    ok           
10:               724                0          0:00:00.008    ok           
11:              2680                0          0:00:00.009    ok           
12:             14200                0          0:00:00.009    ok           
13:             73712                0          0:00:00.016    ok           
14:            365596                0          0:00:00.022    ok           
15:           2279184                0          0:00:00.032    ok           
16:          14772512                0          0:00:00.058    ok           
17:          95815104                0          0:00:00.152    ok           
18:         666090624                0          0:00:01.108    ok           
19:        4968057848                0          0:00:01.742    ok           
20:       39029188884                0          0:00:04.243    ok           
21:      314666222712                0          0:00:22.390    ok           
22:     2691008701644                0          0:03:14.064    ok
23:    24233937684440                0          0:06:36.000    ok
24:   227514171973736                0          0:59:15.000    ok
25:  2207893435808352                0          9:09:32.000    ok


[g5.2xlarge]
2026年 12月 16日 水曜日 19:16:42 JST
NQ_CRunner$ bash 468_g5_24_run.sh
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
 5:                10                0          0:00:00.000
 6:                 4                0          0:00:00.007    ok
 7:                40                0          0:00:00.005    ok
 8:                92                0          0:00:00.005    ok
 9:               352                0          0:00:00.005    ok
10:               724                0          0:00:00.005    ok
11:              2680                0          0:00:00.007    ok
12:             14200                0          0:00:00.009    ok
13:             73712                0          0:00:00.013    ok
14:            365596                0          0:00:00.020    ok
15:           2279184                0          0:00:00.030    ok
16:          14772512                0          0:00:00.048    ok
17:          95815104                0          0:00:00.143    ok
18:         666090624                0          0:00:01.112    ok
19:        4968057848                0          0:00:01.763    ok
20:       39029188884                0          0:00:04.291    ok
21:      314666222712                0          0:00:22.287    ok
22:     2691008701644                0          0:03:15.061    ok
23:    24233937684440                0          0:25:32.252    ok
24:   227514171973736                0          3:44:56.607    ok
25:  2207893435808352                0  1 day, 11:12:07.771    ok

======================================================
GPU: ./468Py_kernel_maxd16_final -g 21 23   (the .py's path, the default build)
======================================================
21:      314666222712                0          0:00:22.751    ok
22:     2691008701644                0          0:03:16.335    ok
23:    24233937684440                0          0:25:31.576    ok

2026年 12月 11日 金曜日 16:06:08 JST
NQ_CRunner$ bash 466_g5_24_run.sh
466_g5_24  start 2026-12-11T16:06:11+09:00  ./466_kernel_maxd16 SASS e806f2598c35f1e1
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:24.073    ok
22:     2691008701644                0          0:03:29.879    ok
23:    24233937684440                0          0:27:38.392    ok
24:   227514171973736                0          4:05:16.591    ok
      
2026年 12月 10日 木曜日 14:00:32 JST
======================================================
GPU: ./463Py_kernel_maxd16_final -g 21 23
======================================================
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:24.467    ok
22:     2691008701644                0          0:03:29.527    ok
23:    24233937684440                0          0:27:48.668    ok
24:   227514171973736                0          4:08:13.246    ok 


2026年 12月  9日 水曜日 22:12:23 JST
./462Py_kernel_maxd16_final -g 5 24
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:25.683    ok
22:     2691008701644                0          0:03:44.242    ok
23:    24233937684440                0          0:29:41.864    ok
24:   227514171973736                0          4:26:21.896    ok

2026年 12月  8日 火曜日 16:48:39 JST
NQ_CRunner$ ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits; sleep 5; done ) > 461_g5_24_clk.csv 2>/dev/null &script -q -c "./461Py_kernel_maxd16_final -g 5 24" 461_g5_24_stdout.log; kill %1
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:27.128    ok
22:     2691008701644                0          0:03:57.089    ok
23:    24233937684440                0          0:31:25.862    ok
24:   227514171973736                0          4:42:05.507    ok

2026年 12月  7日 月曜日 18:18:33 JST
NQ_CRunner$ bash 456_night_g5_24_b24.sh 2>&1 | tee 456_night_stdout.log
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:29.777    ok
22:     2691008701644                0          0:04:20.624    ok
23:    24233937684440                0          0:35:18.719    ok
24:   227514171973736                0          5:18:18.952    ok

2026年 12月  4日 金曜日 18:40:18 JST
NQ_CRunner$ script -qfec "./452Py_kernel_maxd16_final -g 5 25" 452_g5_25_stdout.log
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:31.662    ok
22:     2691008701644                0          0:04:36.080    ok
23:    24233937684440                0          0:37:39.833    ok
24:   227514171973736                0          5:39:35.361    ok
25:  2207893435808352                0  2 days, 5:58:20.984    ok

2026年 12月  3日 木曜日 16:50:20 JST
======================================================
GPU: ./447Py_kernel_maxd16_final -g 5 23
======================================================
GPU mode selected
 N:             Total           Unique         hh:mm:ss.ms
21:      314666222712                0          0:00:33.012    ok
22:     2691008701644                0          0:04:46.509    ok
23:    24233937684440                0          0:39:15.317    ok
24:   227514171973736                0          5:55:23.346    ok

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
24:   227514171973736                0          6:31:17.899    ok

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
21:      314666222712                0          0:01:39.862    ok
22:     2691008701644                0          0:14:35.092    ok
23:    24233937684440                0          2:08:40.403    ok
24:   227514171973736                0         20:22:11.843    ok
25:  2207893435808352                0 8 days, 10:17:06.779    ok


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
"""

"""
ファイルを受け取りました。422 の作業を続けながら、先に AWS の件だけお答えします。

**作り直すだけでは確実になりません。効くのは「別のアベイラビリティゾーン（AZ）で作り直す」場合です。**

- 空きは「AZ ごと・インスタンスタイプごと」に決まります。停止中のインスタンスは元の AZ でしか起動できないので、その AZ に g5.12xlarge の空きが無い間は、何度やっても同じエラーになります。
- 同じ AZ に同じタイプで作り直しても、同じ空きを取りに行くので結果は変わりません。
- 別の AZ なら空いていることがあります。手順は、停止中の NQ_CRunner2 から AMI を作り（停止したままで作れます）、その AMI から g5.12xlarge を、**別の AZ のサブネットを選んで**起動します。us-west-2 の AZ を順に試す形です。
- 起動できたら、N=26 が終わるまで停止しないでください。停止すると枠を手放します。

**ただ、422 は 12xlarge を前提にしない作りにします。**

- 分割走行は「GPU 1 枚のインスタンスを何台か」でも同じように動きます（421 のドライバにある「何台目／全何台」の指定を引き継ぎます）。
- g5.2xlarge を NQ_CRunner の AMI から 3 台足せば、12xlarge 1 台と同じ 4 枚になります。1 枚のタイプの方が取りやすいことが多く（保証はありません）、以前の単価（g5.2xlarge 約 1.21 ドル／時、g5.12xlarge 約 5.67 ドル／時）なら 4 台で約 4.85 ドル／時と、少し安くなります。
- NQ_CRunner 1 台だけでも走れます（約 14.8 日）。途中で台数を増やすこともできます。

12xlarge が取れるのを待つより、**NQ_CRunner の AMI から g5.2xlarge を足す方**を勧めます。台数は、422 の検証が通ってから決めれば間に合います。

Now the driver edits.
"""

"""
NQ_CRunner2 が起動できたのは大きいです。**N=26 が終わるまで停止しないでください**（停止すると枠を手放します）。

これで段取りが変わります。

- NQ_CRunner は `-g 5 24` を走らせたまま。422 の検証と N=26 の入力づくりは、**空いている NQ_CRunner2 で今日すぐ始められます**。
- N=26 の本走行は NQ_CRunner2 の 4 枚で約 3.7 日の見込みです（1 枚なら約 14.8 日）。

422 の一式は今つくっています（カーネルの切り替え・`.py`・並べ替え・分割走行は手元の確認まで済み、残りは検証スクリプトと入力づくりのスクリプト）。その間に、NQ_CRunner2 の作業ディレクトリで次の出力をください。

```
df -h . ; free -g ; nproc ; nvidia-smi -L
ls -la constellations_N2[123]_*sched394f.bin 394f_permute_soa7.py 413_filter_maxd16_only.py rev386_validation_helpers.py
```

N=21・22 の入力ファイルが NQ_CRunner2 に無い場合は、検証の中で作るようにします。
"""

"""
情報ありがとうございます。バイナリは転送不要です（422 の検証が NQ_CRunner2 の上でビルドします。nvcc・codon・gcc が AMI のまま入っている前提）。**転送が要るのは N=21・22 の入力と小道具だけ**です。

NQ_CRunner で、次をそのまま実行してください（合計 1〜2 GB 程度。`-g 5 24` への影響はごく小さいはずです）。

```
cd /home/ec2-user/Github/N-Queens
K=/home/ec2-user/Github/amazonAWS/nlpkey.pem; DST=ec2-user@172.31.14.140
for d in 15Bit_codon_GPU_C-Runner 16Bit_codon_GPU_C-Runner_N2; do
  ssh -i $K $DST "mkdir -p /home/ec2-user/Github/N-Queens/$d"
  ( cd $d && ls constellations_N21_6.bin constellations_N21_6.bin.done constellations_N22_7.bin constellations_N22_7.bin.done \
      constellations_N2[12]_*maxd14only_363.bin constellations_N2[12]_*sched394f.bin \
      rev386_validation_helpers.py 394f_permute_soa7.py 363_filter_maxd14_only.py 413_filter_maxd16_only.py 2>/dev/null \
    | rsync -av --files-from=- -e "ssh -i $K" . $DST:/home/ec2-user/Github/N-Queens/$d/ )
done
```

- 2 つのディレクトリのどちらにあっても、あるものだけを同じ場所へ送ります。
- N=21・22 の入力が NQ_CRunner2 に届かなくても、検証の `-g 21 22` が作り直します（その場合は小道具 4 つだけあれば足ります）。
- N=23〜25 の入力は送らなくて構いません（その標本の比較は手元で済ませました。N=21〜25 の 5 標本とも、N=26 用のビルドは既定のビルドとレコード別の結果・カウンタが全部同じでした）。

422 の一式は、スクリプトの通し試験が終わりしだい出します。
"""

"""
ssh が、鍵ファイルの権限が広すぎるので使うのを断っています。鍵を「自分だけ読める」にしてから、同じコマンドをもう一度流してください。

```
chmod 600 /home/ec2-user/Github/amazonAWS/nlpkey.pem
```

そのあと、さきほどの `cd /home/ec2-user/Github/N-Queens` から `done` までを再実行です（`K=` と `DST=` の行も含めて）。

1 点だけ：この鍵は Git の作業ディレクトリの中にあるので、コミットに入っていないかは一度確かめておくと安心です（`git -C /home/ec2-user/Github/amazonAWS status` で追跡されていなければ大丈夫です）。
"""

"""
大丈夫です。むしろ良い知らせで、rsync は「送るものが無い」と言っています（送信 1,018 バイト、対象 2.55 GB）。**N=21・22 の入力と小道具は、NQ_CRunner2 の `15Bit_codon_GPU_C-Runner` に同じものがすでにあります。** NQ_CRunner 側の作業はこれで終わりです。

422 の作業場所は `16Bit_codon_GPU_C-Runner_N26` にします。**NQ_CRunner2 で**次を実行して、出力をください。

```
mkdir -p /home/ec2-user/Github/N-Queens/16Bit_codon_GPU_C-Runner_N26
cd /home/ec2-user/Github/N-Queens/16Bit_codon_GPU_C-Runner_N26
ln -sf ../15Bit_codon_GPU_C-Runner/constellations_N2[12]_* .
cp -p ../15Bit_codon_GPU_C-Runner/{rev386_validation_helpers.py,394f_permute_soa7.py,363_filter_maxd14_only.py,413_filter_maxd16_only.py} .
ls -la | head -30
df -h . ; free -g ; nproc ; nvidia-smi -L ; which codon ; /usr/local/cuda/bin/nvcc --version | tail -1
```

- 入力はコピーせず、リンクで見せるだけです（ディスクは増えません）。
- このあと、こちらから出す 422 の一式をこのディレクトリに置いて、検証 → N=26 の入力づくり → 本走行、の順に進めます。
"""

"""
Now the README section.

出す前の確認で、**N=26 で初めて表に出る不具合を 1 つ見つけました。** 一式はこれを直してから出します（まだ何も走らせないでください）。

- N=26 のレコードのうち、関数番号 9・10・11 のもの（全 1 億 4,173 万件のうち約 4 万 4 千件、開始位置 10 個ぶん）は、**今の数え方だと解を 2 倍以上多く数えます**。例：正しくは 313,328,936 のところ、カーネルは 740,521,988。
- 原因はカーネルではなく、`.py` のレコードの作り方（最終行のクイーンの斜めの利きを、32 ビットに収まらないときに入れない分岐）です。この分岐は N=25 以下では 1 件も通らないので、これまでの結果には影響しません。N=26 が最初です。
- 見つけた方法：事前配置の再帰を最後の行まで続けるだけの、まったく別の数え方を作って比べました。この数え方は N=14・15 の全件で既知の合計に一致し、N=26 の普通のレコード 4 件ではカーネル・参照と一致しています。

このまま走らせると、15 GPU 日かけて合計がオラクルと合わない、という結果になるところでした。直し方は決まっています（その 10 個の開始位置だけ事前配置を 1〜2 個増やして、問題の分岐を通らないようにする。カーネルは触りません）。直して確かめてから出します。

Both build trials pass on the final file. Sending the set and saving the notes to the project.

422 の一式（10 ファイル）を出しました。NQ_CRunner2 の `16Bit_codon_GPU_C-Runner_N26` に置いて、まず検証を流してください。実機ではまだ何も走らせていません。

```
bash 422_validate.sh 2>&1 | tee 422_validate_stdout.log            # 約 25 分
```

検証が通ったら、入力づくり、本走行の順です。

```
bash 422_build_input26.sh 2>&1 | tee 422_build_input26_stdout.log  # GPU は使わない。時間は未計測
screen -S nq26
set -o pipefail; bash 422_run26.sh 2>&1 | tee 422_run26_stdout.log   # 4 枚で約 3.7 日の見込み
```

## 出す前に見つけた不具合

N=26 で初めて通る分岐（関数番号 8〜11 のレコード）が、解を 2 倍以上多く数えていました。

- **影響**：N=26 の 43,036 件、開始位置 10 個ぶんです（先ほど「約 4 万 4 千件」と書いたのは数え違いでした）。そのまま走らせると、合計がオラクルと合いません。
- **これまでの結果**：N=25 以下では 1 件も通りません。N=25 の全 98,138,478 件を数え直して 0 件でした。
- **原因**：最終行のクイーンの斜めの利きが 32 ビットに収まらないとき、あとで入れるはずの処理が `.py` にもカーネルにもありません。
- **対処**：その 10 個の開始位置だけ事前配置を 8〜9 個に増やし、この分岐を通るレコードを無くしました。カーネルの命令は変えていません。
- **関門**：関数 8〜11 のレコードが入力に 1 件でもあれば、カーネルは走らずに止まります。
- **確認**：別の数え方（事前配置の再帰を最後の行まで続けるだけ）を作り、対処後は 4 件の元レコードとその子レコードの合計が、別の数え方・参照・カーネルの 3 通りで一致しました。小さい N で同じ状況を作った 6 通りでも、対処前は合計が大きく、対処後は既知の値に一致しています。

## 内容

- **カーネル**：1 つのソースから 2 本作ります。`./422_kernel_maxd16` は 468 と同じ SASS で N≦25 用、`./422_kernel_n26` は行の枠 19 本で N=26 用です。どちらも 616 命令で、ブロックだけ 96 B → 104 B になります。
- **N=26 の入力**：142,647,042 件（手元で数えた値。違えば入力づくりが止まります）。
- **本走行**：64 分割で、止めても失うのは走行中のかたまりだけです。`RESUME=1` で続きから走ります。

## できていないこと

- codon のビルド（`.py` の変更は 6 か所で、普通の Python の構文検査だけ）。
- GPU の実行すべて。104 B のブロックが時間にどう効くかは検証のセルで初めて測ります（登録は 0.99〜1.02、線は 1.03 以下）。
- N=26 の全件を通した確認はありません。確かめたのは標本と小さい N での再現です。実機の検証が 83 件を 3 通りで数えます。

NQ_CRunner2 は N=26 が終わるまで停止しないでください。NQ_CRunner の `-g 5 24` が終わったら、そのログもください（N=24 の登録は 13,420,000〜13,550,000 ms）。
"""

"""
469 に付け直します（468 の次の版なので、そのほうが筋が通ります）。中身は変えず、ファイル名・実行ファイル名・`REV_TAG`・入力ファイル名の `422` を `469` にして、ビルドと通し試験をやり直してから出します。

469 の番号で出し直しました。さきほどの 422 の一式は使わずに捨ててください。中身は同じで、番号だけが違います。

NQ_CRunner2 の `16Bit_codon_GPU_C-Runner_N26` に 10 ファイルを置いて、まず検証です。

```
bash 469_validate.sh 2>&1 | tee 469_validate_stdout.log            # 約 25 分
```

通ったら、入力づくり、本走行の順に進めます。

```
bash 469_build_input26.sh 2>&1 | tee 469_build_input26_stdout.log  # GPU は使わない。時間は未計測
screen -S nq26
set -o pipefail; bash 469_run26.sh 2>&1 | tee 469_run26_stdout.log   # 4 枚で約 3.7 日の見込み
```

## 変わった名前

- **実行ファイル**：`./469_kernel_maxd16`（N≦25、468 と同じ SASS）と `./469_kernel_n26`（N=26）。
- **`.py`**：`REV_TAG` は 469、ログは `469_crunner_logs`。
- **N=26 の入力**：`constellations_N26_7.bin.soa_ref_361.bin.d18only_469.bin.sched394f.bin`。
- **プロジェクトの文書**：`claude/469_design_20261216.md` に置き直し、422 の名前のものは消しました。

## 付け直したあとに確かめたこと

- 10 ファイルとも、番号を戻すと 422 の版と 1 文字も違いません。
- カーネルは 2 本とも同じ SASS のままです（`de5a076e63289e1c`／`e114f6f974d1d1f6`）。
- 3 本のスクリプトを、代わりのバイナリで最後まで通しました（検証は OK=49、入力づくりは OK=21、分割走行は OK=18）。
- codon のビルドと GPU の実行は、422 のときと同じく未確認です。

## 触っていない箇所

`.cu` の古いメモに「422 は N=26 用に取ってある」という文が 2 か所あります。当時の記録なのでそのままにしました。README の節には「422 は使わない」と 1 行入れてあります。
"""

"""
まだ止めないでください。NQ_CRunner では 11 時 16 分に始めた `bash 468_g5_24_run.sh`（`-g 5 24`）が走っていて、終わりは 15 時 40 分ごろの見込みです。今止めると、468 の N=24 の本番値（約 3 時間 45 分ぶん）を取り直すことになります。

終わったかどうかは、`screen -r` で戻るか、`nvidia-smi` に計算プロセスが残っていないかで分かります。

**終わって `468_g5_24_logs.tar.gz` を手元に取ったあとなら、止めて大丈夫です。**

- N=26 は検証・入力づくり・本走行とも NQ_CRunner2 だけで完結します。469 の一式は NQ_CRunner を使いません。
- 停止（終了ではなく）ならディスクは残るので、N=23〜25 の入力やログは消えません。
- 再開のとき、12xlarge と同じように空きが無くて起動できないことはありえます。1 枚のタイプなので起きにくいとは思いますが、保証はありません。

止めずに残す理由があるとすれば 1 つです。NQ_CRunner2 は N=26 で約 3.7 日ふさがります。その間に高速化の測定を続けるなら、本番値を測ってきた NQ_CRunner が要ります（以前の単価で約 1.21 ドル／時、1 日 29 ドルほど）。N=26 が終わるまで測定を休むなら、止めて構いません。
"""

"""
了解です。では NQ_CRunner は、それが終わるまで動かしたままにしてください。

- **終わる見込み**：19 時 10 分ごろです（約 4 時間 20 分。N=24 が約 3 時間 45 分で、登録は 13,420,000〜13,550,000 ms）。
- **終わったら**：`468_g5_24_logs.tar.gz` をください。それを取ったあとは、止めて大丈夫です。
- **screen の中で走らせていますか**：外で始めた場合は、SSH が切れると走行も止まります。その場合は今のうちに止めて、`screen -S g24` の中でやり直すほうが安全です（始めたばかりなので、失うのは数分です）。

その間、NQ_CRunner2 は空いているので、469 の検証を先に進められます。

```
bash 469_validate.sh 2>&1 | tee 469_validate_stdout.log
```
"""

"""
それなら安心です。NQ_CRunner はそのまま 19 時 10 分ごろまで待つだけです。

NQ_CRunner2 のほうは、469 の検証をいつ始めても大丈夫です。終わったら `469_validate_stdout.log`（または最後の summary の部分）を送ってください。
"""

"""
検証は OK=46・FAIL=1 でした。落ちた K26 は、カーネルではなくこちらのスクリプトの間違いです。直した 3 本（`469_validate.sh`・`469_run26.sh`・`469_README_append.md`）を差し替えて、検証をもう一度流してください。`.cu`・`.py`・ほかの 5 本はそのままです。

```
bash 469_validate.sh 2>&1 | tee 469_validate_stdout.log     # 約 35 分（K26 だけで約 10 分）
```

## 落ちた理由

- GPU の実行ファイルが出力ファイルに書くのは、レコード別の値を 71,680 個の枠に畳んだものでした。レコード別の値そのものは `NQ_REC_OUT` で指したファイルに出ます。検証と分割走行のスクリプトが、この 2 つを取り違えていました。
- GPU の数えた合計は参照と一致しています（7,839,283,878、`MATCH`、19 行、104 B）。
- 分割走行のスクリプトにも同じ取り違えがあり、そのままなら全部のかたまりが「未完了」になるところでした。両方直して、実物と同じ出力形式の代わりのバイナリで通し直しました。
- 最初の版は、試験用の代わりのバイナリの出力形式が実物と違っていたので、見逃しました。

## 実機で通ったこと（14:45 の走行）

| 項目 | 結果 |
|---|---|
| codon のビルド | 通った（手元で確認できなかった点） |
| SASS | 既定は 468 と同じ。N=26 用は 616 命令・104 B・48 本 |
| N=26 の 83 件（CPU） | 別の数え方・参照・カーネルの 3 通りが、レコード別に全部一致 |
| 関門 | 関数 8〜11 のレコードを断る |
| `-g 21 22` | N=21 20,376.795 ms、N=22 173,368.094 ms。オラクル一致、本番と同じ results.bin |
| N=21〜25 の標本 | N=26 用ビルドは既定のビルドと同じ。周回は 468 の値と一致 |
| 並べ替え | 394f とバイト単位で同じ（N=22 は 2,871 万件） |

- NQ_CRunner2 の GPU 0 は NQ_CRunner と同じ速さです（468 の値の 0.9977 倍と 0.9995 倍）。
- 先ほどの不具合の対処は、実機でも 83 件で確認できました（うち 20 件が、事前配置を増やした開始位置のレコードです）。

## 本走行で見ておく点

K26 は 83 件に 578.8 秒かかりました。レコード 1 件は 1 スレッドが数えるので、件数が少ないと GPU がほとんど空きます。本走行でも、各かたまりの終わりに同じ理由の尾が数分出る見込みです。64 かたまりで合計数時間（全体の 1〜2%）と見ていて、最初の数かたまりのログで確かめます。

まだ測れていないのは、N=21 のセル（104 B のブロックの影響）と、N=22 の 4 分割走行です。今回の検証で出ます。
"""

"""
検証は全部通りました（OK=55・FAIL=0、線も満たしています）。N=26 は `./469_kernel_n26` のまま走らせます。結果は `469_results_README_append.md` にまとめました。

## 結果

| 項目 | 結果 |
|---|---|
| N=26 の 83 件（CPU） | 別の数え方・参照・カーネルの 3 通りが、レコード別に全部一致 |
| 同じ 83 件（GPU） | `./469_kernel_n26` の結果が、参照とレコード別に一致（前回落ちた K26） |
| 104 B のブロックの影響 | N=21 のセルで **1.0002 倍**（登録 0.99〜1.02、線 1.03 以下）。時間は変わらない |
| `-g 21 22` | N=21 20,356.914 ms、N=22 173,362.453 ms。NQ_CRunner の 468 の 0.9967 倍と 0.9994 倍 |
| N=22 の 4 分割（4 枚） | オラクル一致。つないだ結果は 1 本走りの results.bin とバイト単位で同じ |

- 分割の上乗せは 1% ほどでした（かたまりの時間の合計が 1 本走りの 1.0106 倍。GPU 1〜3 の個体差も含んだ値です）。
- 4 枚とも 1710 MHz で動いています。
- 見つけた不具合の対処は、実機の CPU と GPU の両方で、この 83 件について確認できました。

## 見込み

N=26 は約 356 GPU 時間、4 枚で約 3.7 日（89 時間）です。分割の上乗せと、かたまりの終わりの尾は入っていません。最初の数かたまりが終わると `[progress]` の行に残りの見込みが出るので、そこで確かめます。

## 次（NQ_CRunner2）

```
screen -S nq26
bash 469_build_input26.sh 2>&1 | tee 469_build_input26_stdout.log   # GPU は使わない。時間は未計測
```

入力づくりの stream の段（codon）は時間を測ったことがないので、screen の中で流してください。次のどちらかなら、自分で止まります。

- 件数が 142,647,042 でない。
- 関数 8〜11 のレコードが 1 件でもある。

終わったら summary の部分を送ってください。OK なら、同じ screen で本走行です。

```
set -o pipefail; bash 469_run26.sh 2>&1 | tee 469_run26_stdout.log     # 4 枚で約 3.7 日
```

NQ_CRunner の `-g 5 24` は 19 時 10 分ごろに終わる見込みです。そちらのログもお待ちしています。
"""

"""
順調に始まっています。パスワードを聞かれたのは問題ありません。

- **パスワードの表示**：メモリの上限をかける仕組み（`systemd-run`）が、まず管理者権限の方法を試して断られたものです。そのあと一般ユーザーの方法に切り替わっていて（`cgroup_wrapper_available (--user, ...)` の行）、以降は聞かれません。
- **今の段**：ディスクの確認まで通ったので、次は codon のビルドと stream の段（N26a）です。この段は終わるまで画面に何も出ません。
- **進み具合の見方**：別の端末で次を打つと分かります。ファイルは開始位置ごとに伸びていき、最後は 2,282,352,672 バイト（142,647,042 件 × 16）になります。

```
ls -la constellations_N26_7.bin
```

screen の外で始めた場合だけ注意してください。SSH が切れると止まり、stream の段は最初からやり直しになります。
"""

"""
入力づくりは全部通りました（OK=22・FAIL=0、約 18 分）。本走行を始めてください。

```
screen -S nq26
cd /home/ec2-user/Github/N-Queens/16Bit_codon_GPU_C-Runner_N26
set -o pipefail; bash 469_run26.sh 2>&1 | tee 469_run26_stdout.log
```

## 入力の確認

- **件数**：142,647,042 件。手元で数えた値と一致しました。
- **深さの内訳**：16 が 500,656 件、17 が 457,631 件、18 が 141,688,755 件。これも手元の値と一致しています。
- **関数 8〜11 のレコード**：全件を見て 0 件です。
- **入力の関門（rowscan）**：全件が 17〜19 行で、問題なしです。
- **Python で作ったレコード**：開始位置 90 個ぶんが全部、入力に入っていました。

## 本走行の進み方

- **分け方**：64 かたまり、1 かたまり 2,228,860 件です。4 枚が順に取っていきます。
- **最初の表示**：始まると `[chunk-start]` が 4 行出ます。そのあとは、最初のかたまりが終わるまで何も出ません（平均 5.6 時間。かたまりごとに 2 倍近く開く見込みです）。
- **途中経過**：かたまりが終わるたびに `[chunk-done]` と `[progress]`（済んだ件数、残りの見込み）が出ます。
- **終わる見込み**：12 月 20 日（日）の朝です（約 89 時間）。最後に、合計をオラクルと 2 通りで比べます。
- **止めるとき**：`touch 469_run_N26_x064_*/STOP`。続きは `RESUME=1 bash 469_run26.sh 2>&1 | tee -a 469_run26_stdout.log` です。

最初の `[chunk-done]` と `[progress]` が出たら、その行を送ってください。尾の長さと、3.7 日の見込みが合っているかを、そこで確かめます。結果の節（`469_results_README_append.md`）には、入力づくりの結果を足してあります。
"""

"""
ありがとうございます。これで N=26 が走り始めました。

次にこちらで見るのは 2 つです。

- **NQ_CRunner の `-g 5 24`**：19 時 10 分ごろに終わる見込みです。`468_g5_24_logs.tar.gz` をください。そのあと NQ_CRunner は止めて構いません。
- **NQ_CRunner2 の最初の `[chunk-done]`**：早いかたまりで 3 時間台、遅いもので 8 時間前後になりそうです。今夜から明日の朝のどこかで出ます。

NQ_CRunner2 は 12 月 20 日の朝まで停止しないでください。
"""

"""
いいえ、NQ_CRunner2 で今走っているのは **N=26 だけ**です。N=5〜25 は走りませんし、いつもの表（`N: Total Unique hh:mm:ss.ms`）も出ません。

- **今の走行**：`469_run26.sh` は `.py` を通さずに、N=26 の入力を 64 かたまりに分けてカーネルを直接走らせます。画面に出るのは `[chunk-start]`・`[chunk-done]`・`[progress]` の行と、最後のオラクルとの照合です。
- **こうした理由**：`.py` の `-g 26 26` は N=26 を 1 本で走らせる作りです。GPU を 1 枚しか使わず（約 15 日）、途中で止まると最初からやり直しになります。

N=5〜26 の表がほしい場合は、次の形になります。

- **N=5〜24**：NQ_CRunner で今走っている `468_g5_24_run.sh` が出します（19 時 10 分ごろ）。
- **N=25**：468 の完走（12/16、1 日 11:12:07.771）の行があります。
- **N=26**：走行が終わったあと、結果から表と同じ書式の 1 行を作れます。小さなスクリプトをこちらで用意します。

1 つだけ決めていただきたいのは、N=26 の行に載せる時間です。

1. **4 枚での実時間**（約 3.7 日）。実際にかかった時間です。
2. **1 枚に換算した時間**（かたまりの kernel 時間の合計、約 14.8 日）。N=25 までの行（1 枚で測った値）と比べられます。

こちらの勧めは、表の行は 2 にして、1 を注記で添える形です。走行が終わるまでに決めていただければ間に合います。
"""

"""
はい、残しておくべきだと思います。ただし今の N=26 は止めずに、**N=26 が終わったあと同じマシンで N=5〜25 を取る**のを勧めます。

## 今は止めない理由

- 4 枚とも N=26 で埋まっています。並べて走らせると両方の時間が狂います。
- 順番を入れ替えても記録の中身は変わりません。止めれば、走った 40 分ぶんを捨てるだけです。

## 取り方の案（N=26 のあと、合計で約 10 時間半）

| N | 走らせ方 | 見込み |
|---|---|---|
| 5〜22 | いつもの `-g 5 22`（1 枚） | 約 4 分 |
| 23 | 4 枚に分割 | 約 7 分（1 枚だと 25 分） |
| 24 | 4 枚に分割 | 約 1 時間（1 枚だと 3 時間 45 分） |
| 25 | 4 枚に分割 | 約 9 時間（1 枚だと 35 時間） |
| 26 | 今の走行 | 約 89 時間 |

- **N=22 以下を 1 枚にする理由**：数秒〜数分で終わるので、分割すると上乗せのほうが目立ちます。
- **N=23〜25 を分割にする理由**：12xlarge の記録としては、4 枚で走った時間のほうが意味があります。1 枚の値は NQ_CRunner の記録とほぼ同じになります（NQ_CRunner2 の GPU 0 は、N=21・22 で NQ_CRunner の 0.9967 倍と 0.9994 倍でした）。
- **入力**：N=23〜25 の入力は NQ_CRunner2 にあります（今日の検証が標本を取れています）。
- **費用**：以前の単価（約 5.67 ドル／時）で 60 ドルほどです。

## 表の形

N=5〜26 を 1 枚の表にまとめます。N=23〜26 の行には、4 枚での実時間と、1 枚に換算した時間（かたまりの合計）の両方を載せます。

この方針でよければ、N=26 が走っている間に、N=5〜25 を取って表にまとめるスクリプトを用意します。N=23〜25 を 1 枚で取りたい場合は、合計が約 40 時間になります。どちらにするかだけ教えてください。
"""

"""
了解です。では今の走行は止めて、N=5〜26 を 12xlarge でまとめて走らせる形にします。1 本のスクリプトで順に流し、いつもの表の書式で 1 行ずつ出るようにします。用意するので少しお待ちください（今の N=26 は、スクリプトをお渡しするまで走らせたままで構いません）。
"""

"""
N=5〜26 をまとめて走らせる `469_g5_26_run.sh` を作りました。表の時間は、ご希望どおり 4 枚での実時間で、1 枚に換算した時間は最後の注記に出ます。`469_run26.sh` も差し替えてください（再開しても実時間を通算できるようにした r3 です）。

## 手順（NQ_CRunner2）

1. 今の N=26 を止めます。screen に戻って Ctrl+C を押し、GPU が空いたか確かめます。

```
screen -r nq26
# Ctrl+C のあと
pkill -f 469_kernel_n26 ; sleep 5 ; nvidia-smi --query-compute-apps=pid --format=csv,noheader
```

   最後のコマンドで何も出なければ空いています。

2. 2 本のファイルを置いて、同じ screen で流します。

```
rm -rf 469_run_N26_x064_*        # 止めた走行の残り（もう使いません）
set -o pipefail; bash 469_g5_26_run.sh 2>&1 | tee -a 469_g5_26_stdout.log
```

## 走る順番と見込み（合計で約 100 時間、12 月 20 日の夜ごろ）

| N | 走らせ方 | 見込み |
|---|---|---|
| 5〜22 | `-g 5 22`（GPU 0） | 約 4 分 |
| 23 | 16 分割・4 枚 | 約 7 分 |
| 24 | 32 分割・4 枚 | 約 1 時間 |
| 25 | 48 分割・4 枚 | 約 9 時間 |
| 26 | 64 分割・4 枚 | 約 89 時間 |

- **出力**：N が 1 つ終わるたびに、いつもの書式の行が出ます。最後に N=5〜26 の表と、N=23 以上の注記（分割数、実時間、1 枚に換算した時間、results.bin の sha）が出ます。
- **照合**：N=23〜26 は合計をオラクルと比べます。N=23 と N=25 は、NQ_CRunner の本番の results.bin とも比べます。
- **失敗したとき**：最初に失敗した N で止まります。
- **止める・続ける**：`touch 469_g5_26_logs/N26/STOP` で、各 GPU が今のかたまりを終えて止まります。同じコマンドをもう一度流せば、終わった N とかたまりを飛ばして続きから走ります。
- **ログ**：`469_g5_26_logs/` に全部残り、最後に `469_g5_26_logs.tar.gz` ができます。

## 確かめた範囲

代わりのバイナリで、通し、途中の失敗からのやり直し、停止からの再開を通しました。実機ではまだ走らせていません。N=19・20 の入力がこのディレクトリに無ければ、隣のディレクトリのものを使い、無ければ `.py` が作ります。

## 訂正 1 件

今朝の N=25 の結果に「レコード別の結果（748 MB）が 452 とバイト単位で同じ」と書いたのは誤りでした。同じだったのは results.bin で、これはレコード別の値を 71,680 個の枠に畳んだものです（今日の検証で分かった点）。プロジェクトの文書は直しました。README に貼った分も、その 1 行を直してください。

最初の数分で N=22 までの行が出るので、そこまで出たら一度送ってください。
"""
"""
はい、これで大丈夫です。狙いどおりに進んでいます。

- **カーネル**：2 本とも 469 のもの（既定は 468 と同じ SASS）と確認できています。
- **入力**：N=23〜26 の 4 つとも見つかっています（N=26 は 142,647,042 件）。
- **N=5〜22**：17 行とも `ok` です。N=21 は 20,413.572 ms、N=22 は 173,358.078 ms で、検証のときの値と揃っています。
- **N=19・20**：366.730 ms と 2,651.409 ms。468 のカーネルでは初めての値です（466 の 397.223／2,873.197 の 0.923 倍で、J の比と合っています）。
- **N=23**：16 かたまりが 4 枚に配られ始めています。

このあとの見込みです。

| N | 終わる見込み |
|---|---|
| 23 | 17 時 15 分ごろ |
| 24 | 18 時 15 分ごろ |
| 25 | 12 月 17 日の 3 時半ごろ |
| 26 | 12 月 20 日の 20 時半ごろ |

N=23 の行と、その下の `OK    N=23 ...` の行（4 枚での実時間と、1 枚に換算した時間が出ます）が出たら、一度送ってください。分割の上乗せと 4 枚のつり合いを、そこで確かめます。
"""

"""
いいえ、N=5〜22 は **1 枚（GPU 0）** で走っています。4 枚に分けているのは N=23 以上だけです。

## 1 枚にした理由

- **N=18 以下**：`.py` の中のカーネルで数える経路で、分割して配る仕組みがありません。そもそも 1 秒前後で終わります。
- **N=19・20**：カーネルの時間が 0.4 秒と 2.7 秒です。分割すると、かたまりごとの起動（数秒）のほうが長くなり、4 枚のほうが遅くなります。
- **N=21・22**：分割の効果は出ます。N=22 は今日の検証で 4 枚・4 分割を測っていて、実時間 60 秒でした（1 枚の表の時間は 3 分 14 秒）。N=21 は 20 秒が 10 秒弱になる程度の見込みです。

## 表での扱い

最後に出る表では、N=22 までが 1 枚、N=23 以上が 4 枚での実時間です。この区別は注記に出ます（「N >= 23: the row is the wall clock on the GPUs here」）。

## 4 枚の記録を N=22 以下にも足したい場合

今の走行は止めずに、N=26 が終わったあとで N=21・22 を 4 枚で走らせて、補足の行として足せます（合わせて 2 分ほど）。N=20 以下は、4 枚にしても記録として意味のある値にならないので、1 枚のままを勧めます。

足す場合は言ってください。N=26 が終わるまでに、そのためのコマンドを用意しておきます。
"""

"""
了解です。では今の形のまま（N=22 までは 1 枚、N=23 から 4 枚）で進めます。追加の作業はありません。

N=23 の行と `OK    N=23 ...` の行が出たら送ってください。
"""

"""
N=23 は狙いどおりです。合計はオラクルと 2 通りで一致し、つないで畳んだ結果は NQ_CRunner の本番の results.bin と同じでした（`b56eeda5`）。

| | 値 |
|---|---|
| 4 枚での実時間 | **6 分 36 秒**（表の行） |
| 1 枚に換算した時間（かたまりの合計） | 25 分 41.0 秒（1,541,012.8 ms） |
| NQ_CRunner の 1 本走り（468） | 24 分 57.3 秒（1,497,313.5 ms） |

- **分割の上乗せ**：かたまりの合計は 1 本走りの 1.029 倍でした（N=22 の 4 分割では 1.011 倍）。16 かたまりそれぞれの終わりの尾と、GPU 0・1 のクロックが少し下がった分（平均 1708・1702 MHz、電力が上限近く）が入っています。
- **4 枚のつり合い**：実時間 396 秒は、合計を 4 で割った 385 秒の 1.03 倍です。1 本走りに対しては 3.78 倍速でした。
- **かたまりのばらつき**：同じ件数でも 54 秒〜132 秒と 2.4 倍開いています。N=26 でも、かたまりごとの時間は揃いません。

N=26 への読み替えはこうなります。かたまりが長いほど、尾の割合は小さくなります。上乗せを 1〜3% と見ると、N=26 は 4 枚で 90〜92 時間あたりです。見込みの 89 時間から大きくは動きません。

次は N=24 で、18 時 15 分〜20 分ごろに終わる見込みです。ここからは放っておいて大丈夫です。区切りで見るなら、N=24 と N=25 の行が出たときに `OK    N=24 ...`・`OK    N=25 ...` の行を送ってください。
"""

"""
いえ、必要ありません。この走行はメモリをほとんど使わないので、あふれる心配はありません。

- **マシンのメモリ（186 GB）**：1 かたまりは約 220 万件で、入力は 62 MB ほどです。4 枚同時に走っても数百 MB です。最後に結果をつなぐ処理も、ブロックごとに読むので小さいままです。
- **GPU のメモリ（1 枚 23 GB）**：1 かたまりで使うのは 200 MB 前後です（レコードと結果で約 80 MB、補助のコンテキストが 128 MB）。
- **ディスク（残り 234 GB）**：N=23〜26 のレコード別の結果は、つないだ分も入れて合計 6 GB ほどです。

今日の検証と N=23 の 16 かたまりも、この条件で問題なく通っています。

それでも一度見ておきたい場合は、別の端末で次を 1 回打てば十分です。走行には影響しません（スクリプト自身も 5 秒ごとに GPU の状態を記録しています）。

```
free -g ; nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv
```

見張り続ける必要はありません。
"""

"""
N=24 も通りました。合計はオラクルと 2 通りで一致しています。

| | 値 |
|---|---|
| 4 枚での実時間 | **59 分 15 秒**（表の行） |
| 1 枚に換算した時間（かたまりの合計） | 3 時間 51 分 51.8 秒（13,911,828.5 ms） |
| かたまりのばらつき | 3 分 46 秒〜10 分 28 秒（2.8 倍） |

- **1 本走りとの比較**：NQ_CRunner の 468 の N=24 は、今夜 19 時 10 分ごろに出ます。登録（13,420,000〜13,550,000 ms）に対しては 1.03 倍前後で、N=23 の上乗せ（1.029 倍）と同じくらいです。
- **4 枚のつり合い**：実時間は、合計を 4 で割った値の 1.022 倍でした。
- **GPU の状態**：4 枚とも 1705〜1710 MHz、65〜70 ℃ です。

上乗せが N=23 と N=24 でほぼ同じ 3% だったので、N=25・26 も同じくらいと見ておきます。

| N | 4 枚での見込み | 終わる見込み |
|---|---|---|
| 25 | 約 9 時間 10 分 | 12 月 17 日の 3 時半ごろ |
| 26 | 約 92〜94 時間 | 12 月 20 日の深夜〜21 日の未明 |

N=26 は、先ほどの「20 日 20 時半ごろ」から数時間うしろにずれる見込みです。

あとは放っておいて大丈夫です。次に送っていただきたいのは 2 つです。

- NQ_CRunner の `468_g5_24_logs.tar.gz`（19 時 10 分ごろ）
- 明日の朝、N=25 の行と `OK    N=25 ...` の行
"""



import gpu
import sys
import os
import rev386_validation_helpers
from typing import List,Set,Dict,Tuple
from datetime import datetime

MAXD14:Static[int]=14
MAXD14_ANCESTOR:Static[int]=13
# 390: ancestors = maxd - 1 (see 390_maxd16_kernel_port_spec.md section
# 1c) -- the explicit DFS stack in kernel_dfs_iter_gpu_maxd16 needs to
# hold at most (maxd-1) simultaneous backtrack points.
MAXD16_ANCESTOR:Static[int]=15
MAXD16:Static[int]=16
MAXD18:Static[int]=18
MAXD20:Static[int]=20
MAXD21:Static[int]=21
SCHED_WORDS14:Static[int]=0  # 210 MAXD14 keeps scalar u32 nibble schedule fields, not local u32 schedule words
SCHED_WORDS16:Static[int]=4
SCHED_WORDS18:Static[int]=5
SCHED_WORDS20:Static[int]=5
SCHED_WORDS21:Static[int]=6

# 292: number of constellations each GPU thread processes sequentially in
# kernel_dfs_iter_gpu_maxd14 via a grid-stride loop (stride = BLOCK*MAX_BLOCKS,
# i.e. the already block/grid-tuned 32x484 launch is unchanged). K=1 reproduces
# 291 exactly (one task per thread, no batching). Edit this constant to sweep
# K=2/4/8/... ; selected_maxd>14 chunks always fall back to the original
# 1-task-per-thread launch regardless of this value (see
# exec_solutions_gpu_chunk_split145).
K_PER_THREAD_MAXD14:Static[int]=48
VERSION_TAG:str="469 PY-REVTAG: N = 26. Two kernel binaries from one source: ./469_kernel_maxd16 (required_maxd <= 17, N <= 25; 468's kernel text for text, SASS de5a076e63289e1c) and ./469_kernel_n26 (-DQMRV_N26=1: required_maxd 18, 19 row slots, a 104 B block; the same 616 instructions). N = 26 keeps 7 preset queens (8 would be about 1e9 records). The N = 26 input is built by 469_build_input26.sh and run in chunks by 469_run26.sh; this file's -g 26 26 runs it in one piece."


WHI_ELIM_REASON:str="351 removed the identically zero high half of the SoA w split introduced in 328, and 352 corrects the record without touching a line of executable code. symmetry() yields only 2, 4 or 8, so the high 32 bits of every w value were always zero and the three loads of them in each kernel epilogue were pure waste. Five kernel signatures lose one pointer parameter, the dispatcher builds one array instead of two, and each epilogue reads a single u32 and widens it. CORRECTION FROM 352: 351 said the u64 multiply was left alone because the compiler could not know the high operand was zero. That was wrong. The widened load is a provable zero extension, so the multiply fell from three IMADs to two and the accumulation folded into the widening MAD. A host-side guard ORs every element of w_arr and aborts if the high half is ever nonzero, so the invariant is checked rather than assumed. Host-side reordering is byte identical to 350, so the shaped bin is the same file and is reused. The measured effect on the full launches was 0.19 to 0.21 percent across three independent controls, but the SASS comparison rules out the generated code as the cause, so the epilogue axis is closed and the result is recorded as a measurement without a mechanism."
CROSS_STRIPE_SAFE_DEFAULT:bool=False
# ===395a-CRUNNER-ORDER-BEGIN===
# 395a: the ORDER in which the CRunner receives its SoA7 records. 394d/394e/
# 394f established that the C kernel's time moves by up to 44% with data
# order alone (kernel untouched): the generator's natural order keeps
# sibling constellations (near-isomorphic subtrees) in the same warp, and
# the outer grid-stride loop reconverges all 32 lanes every iteration, so
# lane lockstep is everything. The 330-350 broadmarktail/chunkshape148
# pipeline breaks that adjacency (+29.7% .. +47.5%) and is NOT used on
# this path. "sched" = 394f L3: a STABLE sort by (markctrl, ctrl0) that
# keeps 99.4% of the raw adjacent pairs and adds schedule homogeneity;
# measured -1.7% at 484, -4.9% at 800/864 (394g). "raw" = the 389..394g
# production behaviour. Applied as a 4th stage of ensure_crunner_input_bin()
# via the external tool below (same pattern as 363_filter_maxd14_only.py).
CRUNNER_INPUT_ORDER:str="sched"
CRUNNER_PERMUTE_SCRIPT:str="394f_permute_soa7.py"
# 437: -pq5 / -pq6 / -pq7 on the command line set PRESET_QUEENS_OVERRIDE for the C-runner path (N >= CRUNNER_MIN_N) of this run.
# CRUNNER_FILTER_DEPTH is then the schedule depth of the records (required_maxd), and the filter is chosen by it, not by N.
# Both stay 0 without the flag: nothing changes.
PRESET_QUEENS_OVERRIDE:int=0
CRUNNER_FILTER_DEPTH:int=0
# ===395a-CRUNNER-ORDER-END===

A10G_FINAL_DEFAULT_N:int=22
A10G_FINAL_DEFAULT_BLOCK:int=32
A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120  # 431: was 1280 (429 / 430). With NQ_BLOCK=64 in the table entry: 64 x 1120 = 71,680 threads = 28 warps / SM (430: 0.933 x 32 x 1280 for the same kernel; with QMRV_POPLOOP 2, 0.833 / 0.820 at N=21 / N=22). The dfs / queue kernels (160 - 192 B) must not be launched this way.
A10G_FINAL_DEFAULT_LOG_LEVEL:int=0
A10G_FINAL_DEFAULT_SORT_MODE:int=0
A10G_FINAL_DEFAULT_PRESET:int=7
A10G_FINAL_DEFAULT_BENCH_MODE:int=37  # 387: bare -g now defaults to the maxd-gated CRunner os.system dispatch (385/386/386a/386b) instead of 241's split145 mode31 -- same real-hardware-confirmed total/kernel_ms for N=21/22 (385, 386), and ~2x faster (kernel_ms~=201232 vs the split145 path's ~5 minute wall time seen in 386a/386b's own validate runs) since it shells out to the C binary instead of running Codon's own GPU kernel. mode31 itself is UNCHANGED and still reachable by passing 31 explicitly.
A10G_FINAL_DEFAULT_REORDER_WINDOW_MULT:int=3
A10G_FINAL_DEFAULT_REORDER_PHASE_JUMP:int=7
A10G_FINAL_DEFAULT_CROSS_STRIPE_SAFE:bool=False
A10G_FINAL_DEFAULT_WORKER_ID:int=0
A10G_FINAL_DEFAULT_WORKER_COUNT:int=1
A10G_FINAL_DEFAULT_BROADMARK_VARIANT:int=2
A10G_FINAL_DEFAULT_CHUNKSHAPE148_BUCKET_RUN:int=2048  # 344: ADOPTED (was 1). See CHUNKSHAPE148_BUCKET_RUN.
A10G_FINAL_DEFAULT_CHUNKSHAPE148_ITER_SORT:int=9  # 350: ADOPTED (was 1, and 0 before 346). See CHUNKSHAPE148_ITER_SORT.
CPU_FINAL_DEFAULT_N:int=22
# ===388-REVTAG-BEGIN===
# 388 r3: Suzuki's original request was explicit -- log output should
# land in a directory whose name starts with the revision number (his
# own example: "383"). 388 r2 renamed 385's hardcoded "385_crunner_logs"
# to a generic "crunner_logs", reasoning it was persistent runtime data
# not tied to one revision -- but that overrode Suzuki's stated
# preference without confirming the change first. r3 reverts that
# reasoning and restores the rev-numbered prefix via this single
# constant, updated each revision (the same maintenance habit as
# VERSION_TAG itself).
REV_TAG:str="469"
# ===388-REVTAG-END===
DEFAULT_RANGE_NMIN:int=5
CRUNNER_MIN_N:int=19  # 398-r2: lower bound of the mode-37 CRunner dispatch path, was the literal 21. N=20 and N=19 are needed as profiling targets because ncu cannot finish the 133 s N=21 kernel (396 tried twice) but does finish a 1.5 s one, and because record subsets are unusable -- 394f balances cumulative per-thread work over the whole set, so any subset runs 13-26% cheap (truncated) or 12-37% dear (stratified). N=20 and N=19 carry their own 394f schedule and are balanced by construction. required_maxd for both is <= 14, so crunner_select_entry_index() resolves to the same table row; correctness is checked against the same oracle the Codon path already matched.
DEFAULT_RANGE_NMAX_EXCLUSIVE:int=28  # 387: range() upper bound; outputs N=5..27, the actual ceiling of this file's own oracle table (expected[], 28 entries, indices 0-27) and select_dynamic_preset_queens' defined N ranges -- NOT an artificial cap. In practice bench_mode==37's break-on-unsupported-maxd (see the ===385-DISPATCH-INSERT-BEGIN=== block) stops the loop well before N=27 today, and will reach further as this week's CRunner maxd work registers more entries in crunner_dispatch_table(). Raising this constant further without also growing expected[] would crash on an out-of-range index, so this is not "24 -> 28" as an arbitrary bump; it is the real limit of what this file can even validate.

DISABLE_CONSTELLATION_SIGNATURE_PRUNE:bool=False

# 241: keep runtime globals required by broadmarktail/chunkshape148/split145
# core modes. These are not old diagnostics; mode28/29/30/31 and bare -g
# still depend on them for cache names, shaping order, and CLI overrides.
FUNCID_REORDER_V2_WINDOW_MULT:int=3
FUNCID_REORDER_V2_PHASE_JUMP:int=7
FUNCID_REORDER_V2_DEFAULT_REASON:str="N21 measured best w3_j7 (330-332 sweeps, kernel_reduce_ms 448789-448791 vs w8_j7 454672-454677, -1.294%; replaces the rev94-99-era N22-tuned w8_j7)"
BROAD_MARKDIST_TAIL_REORDER_VERSION:str="v4"
BROAD_MARKDIST_TAIL_REORDER_DEFAULT_REASON:str="333 w3j7-adopt: host-side parameter adoption only, kernel/dispatcher identical to 328-332; w3_j7 replaces the rev94-99-era N22-tuned w8_j7 as the funcid_reorder default based on the 330-332 three-stage sweep (W=3 bracketed interior optimum, J=7 confirmed, kernel_reduce_ms -1.294%, metric reproducible to 0.001% across four sessions); expected elapsed ~450.1s vs 456.0s baseline, correctness 314666222712 unchanged (reordering does not alter the task set)"
BROAD_MARKDIST_TAIL_VARIANT:int=2
BROAD_MARKDIST_TAIL_PHASE_SALT:int=53
BROAD_MARKDIST_TAIL_CELL_SALT:int=17
BROAD_MARKDIST_TAIL_RISK_SALT:int=11

class TaskSoA:
  def __init__(self,m:int)->None:
    self.ld_arr:List[u32]=[u32(0)]*m
    self.rd_arr:List[u32]=[u32(0)]*m
    self.col_arr:List[u32]=[u32(0)]*m
    self.row_arr:List[int]=[0]*m
    self.ctrl0_arr:List[u32]=[u32(0)]*m
    self.free_arr:List[u32]=[u32(0)]*m
    self.markctrl_arr:List[u32]=[u32(0)]*m
    self.jmark_arr:List[int]=[0]*m
    self.end_arr:List[int]=[0]*m
    self.mark1_arr:List[int]=[0]*m
    self.mark2_arr:List[int]=[0]*m
    self.funcid_arr:List[int]=[0]*m
    self.ijkl_arr:List[int]=[0]*m

def schedule_depth_for_task(ctrl0:u32,markctrl:u32,meta_next:List[u8])->int:
  IS_BASE_MASK_I:int=69222408
  IS_JMARK_MASK_I:int=4
  IS_MARK_MASK_I:int=199209203
  IS_P5_MASK_I:int=3840
  SEL2_MASK_I:int=34742338
  STP3_MASK_I:int=21266576

  raw:int=int(ctrl0)
  marks:int=int(markctrl)
  jmark:int=marks&31
  endm:int=(marks>>5)&31
  mark1:int=(marks>>10)&31
  mark2:int=(marks>>15)&31
  depth:int=0

  while True:
    fu:int=raw&31
    rowv:int=(raw>>5)&31

    if ((IS_P5_MASK_I>>fu)&1)!=0 and rowv==mark1:
      fu=int(meta_next[fu])

    if ((IS_BASE_MASK_I>>fu)&1)!=0 and rowv==endm:
      return depth

    stepv:int=1
    nextfid:int=fu
    if ((IS_MARK_MASK_I>>fu)&1)!=0:
      markv:int=mark2 if ((SEL2_MASK_I>>fu)&1)!=0 else mark1
      if rowv==markv:
        stepv=3 if ((STP3_MASK_I>>fu)&1)!=0 else 2
        nextfid=int(meta_next[fu])

    if ((IS_JMARK_MASK_I>>fu)&1)!=0 and rowv==jmark:
      nextfid=int(meta_next[fu])

    child_row:int=rowv+stepv
    depth+=1
    if depth>21 or child_row>31:
      return 22
    raw=nextfid|(child_row<<5)

def max_schedule_depth_of_tasks(soa:TaskSoA,m:int,meta_next:List[u8])->int:
  required_maxd:int=0
  i:int=0
  while i<m:
    d:int=schedule_depth_for_task(soa.ctrl0_arr[i],soa.markctrl_arr[i],meta_next)
    if d>required_maxd:
      required_maxd=d
    i+=1
  return required_maxd

def select_static_maxd(required_maxd:int)->int:
  if required_maxd<=14:
    return 14
  if required_maxd<=16:
    return 16
  if required_maxd<=18:
    return 18
  if required_maxd<=20:
    return 20
  if required_maxd<=21:
    return 21
  return 0

def packed_schedule_words_for_maxd(selected_maxd:int)->int:
  if selected_maxd==14:
    return 0
  # 390: was 4 -- computed against the OLD, now-replaced maxd16 kernel's
  # separate 8-bit-opcode packed_schedule array layout. The new maxd16
  # kernel (390_maxd16_kernel_port_spec.md section 1a) reuses maxd14's
  # own schedule_lo/schedule_hi register pair unchanged -- 2x u32 = 64
  # bits = exactly 16 four-bit nibble slots, sufficient for depths 0..15
  # with zero spare and zero overflow, so no separate device-memory
  # schedule array is needed at all. Confirmed documentation-only (see
  # spec section 3) before changing this value.
  if selected_maxd==16:
    return 0
  if selected_maxd==18:
    return 5
  if selected_maxd==20:
    return 5
  if selected_maxd==21:
    return 6
  return 0

def packed_stack_bytes_per_thread(selected_maxd:int)->int:
  if selected_maxd==14:
    return 208
  if selected_maxd==16:
    # 390: was computed via the general formula below (selected_maxd*16,
    # modeling the OLD maxd16 kernel's four separate MAXD16-sized u32
    # arrays -- 16*4*4=256, close to but not exactly the old 272). The
    # new maxd16 kernel (390_maxd16_kernel_port_spec.md section 1c) uses
    # maxd14's own ancestor-counted packed-u64 stack instead:
    # MAXD16_ANCESTOR(15)*2*8 bytes = 240. Special-cased here the same
    # way maxd14's own 208 is, rather than trying to make the general
    # formula below fit a design it was never written for.
    return 240
  words:int=packed_schedule_words_for_maxd(selected_maxd)
  if words==0:
    return 0
  return selected_maxd*16+words*4

@gpu.kernel
def kernel_dfs_iter_gpu_maxd14(
    ld_arr:Ptr[u32],rd_arr:Ptr[u32],col_arr:Ptr[u32],ctrl0_arr:Ptr[u32],free_arr:Ptr[u32],
    markctrl_arr:Ptr[u32],w_lo_arr:Ptr[u32],
    meta_next:Ptr[u8],
    results:Ptr[u64],
    m:int,board_mask:u32,
    n3:u32,n4:u32,
    stride:int,
)->None:
    IS_BASE_MASK:u32=u32(69222408)
    IS_JMARK_MASK:u32=u32(4)
    IS_MARK_MASK:u32=u32(199209203)
    IS_P5_MASK:u32=u32(3840)
    SEL2_MASK:u32=u32(34742338)

    BLOCK_CODE_B0_MASK:u32=u32(173707345)
    BLOCK_CODE_B1_MASK:u32=u32(12689458)
    BLOCK_CODE_B2_MASK:u32=u32(18088064)

    OP_STEP3_MASK:u32=u32(24)  # codes 3,4
    OP_ADD1_MASK:u32=u32(32)   # code 5
    OP_BL1_MASK:u32=u32(12)    # codes 2,3
    OP_BL2_MASK:u32=u32(16)    # code 4
    OP_KN3_MASK:u32=u32(18)    # codes 1,4
    OP_KN4_MASK:u32=u32(8)     # code 3

    # 292: stack arrays are allocated once per GPU thread and reused across
    # every constellation the thread processes in the grid-stride loop below.
    # 294: pack 4x u32 into 2x u64 (ldrd/colav). 295: merge into single
    # u64 array of size MAXD14_ANCESTOR*2 so push/pop accesses two adjacent
    # words at indices save_sp*2 and save_sp*2+1, improving cache-line
    # locality (both words land in same 128-bit cache line entry).
    # stack[ptr]   = ldrd  (lo32:ld  | hi32:rd)  where ptr=stack_ptr
    # stack[ptr+1] = colav (lo32:col | hi32:avail|(depth<<27))
    # 296: stack_ptr maintained directly (=save_sp*2) to avoid multiply.
    stack=__array__[u64](MAXD14_ANCESTOR*2)
    bm:u32=board_mask
    tid:int=(gpu.block.x*gpu.block.dim.x)+gpu.thread.x
    if tid>=stride:return

    # 292: grid-stride loop over K=ceil(m/stride) constellations per thread.
    # stride == grid*block, i.e. the already-tuned 32x484 launch config is
    # unchanged; only the number of constellations processed per thread grows.
    thread_total:u64=u64(0)
    idx:int=tid
    while idx<m:
      markctrl:u32=markctrl_arr[idx]
      jmark:u32=markctrl&u32(31)
      endm:u32=(markctrl>>u32(5))&u32(31)
      mark1:u32=(markctrl>>u32(10))&u32(31)
      mark2:u32=(markctrl>>u32(15))&u32(31)
      total:u64=u64(0)

      root_ld:u32=ld_arr[idx]
      root_rd:u32=rd_arr[idx]
      root_col:u32=col_arr[idx]
      root_a:u32=free_arr[idx]&bm
      if root_a==u32(0):
        idx+=stride
        continue

      schedule_raw:u32=ctrl0_arr[idx]
      schedule_depth:int=0
      schedule_lo:u32=u32(0)
      schedule_hi:u32=u32(0)
      child_jmark_mask:u32=u32(0)
      future_check_mask:u32=u32(0)
      terminal_parent_depth:int=0
      terminal_is_base14:u32=u32(0)
      root_action:u32=u32(0)
      while True:
        schedule_fu:u32=schedule_raw&u32(31)
        schedule_rowv:u32=(schedule_raw>>u32(5))&u32(31)

        if ((IS_P5_MASK>>schedule_fu)&u32(1))!=u32(0):
          if schedule_rowv==mark1:
            schedule_fu=u32(meta_next[int(schedule_fu)])

        frame_action:u32=u32(0)
        frame_nibble:u32=u32(0)
        frame_raw:u32=u32(0)
        schedule_isbu:u32=(IS_BASE_MASK>>schedule_fu)&u32(1)
        if schedule_isbu!=u32(0) and schedule_rowv==endm:
          frame_action=u32(3) if schedule_fu==u32(14) else u32(2)
        else:
          schedule_ismu:u32=(IS_MARK_MASK>>schedule_fu)&u32(1)
          schedule_block_code:u32=u32(0)
          schedule_stepv:u32=u32(1)
          schedule_use_futureu:u32=u32(1)-schedule_ismu
          schedule_nextfidu:u32=schedule_fu

          if schedule_ismu!=u32(0):
            schedule_markv:u32=mark2 if ((SEL2_MASK>>schedule_fu)&u32(1))!=u32(0) else mark1
            if schedule_rowv==schedule_markv:
              schedule_block_code=(
                ((BLOCK_CODE_B0_MASK>>schedule_fu)&u32(1))
                |(((BLOCK_CODE_B1_MASK>>schedule_fu)&u32(1))<<u32(1))
                |(((BLOCK_CODE_B2_MASK>>schedule_fu)&u32(1))<<u32(2))
              )
              schedule_stepv=u32(2)+((OP_STEP3_MASK>>schedule_block_code)&u32(1))
              schedule_use_futureu=u32(0)
              schedule_nextfidu=u32(meta_next[int(schedule_fu)])

          schedule_isju:u32=(IS_JMARK_MASK>>schedule_fu)&u32(1)
          if schedule_isju!=u32(0):
            if schedule_rowv==jmark:
              frame_action=u32(1)
              schedule_nextfidu=u32(meta_next[int(schedule_fu)])

          schedule_child_rowu:u32=schedule_rowv+schedule_stepv
          schedule_fcvu:u32=u32(0)
          if schedule_use_futureu!=u32(0) and schedule_child_rowu<endm:
            schedule_fcvu=u32(1)
          frame_nibble=schedule_block_code|(schedule_fcvu<<u32(3))
          frame_raw=schedule_nextfidu|(schedule_child_rowu<<u32(5))

        if schedule_depth==0:
          root_action=frame_action
        else:
          parent_depth:int=schedule_depth-1
          if frame_action==u32(1):
            child_jmark_mask|=u32(1)<<u32(parent_depth)
          elif frame_action>=u32(2):
            terminal_parent_depth=parent_depth
            terminal_is_base14=u32(1) if frame_action==u32(3) else u32(0)

        if frame_action>=u32(2):
          break

        if schedule_fcvu!=u32(0):
          future_check_mask|=u32(1)<<u32(schedule_depth)

        if schedule_depth<8:
          schedule_lo|=frame_nibble<<u32(schedule_depth*4)
        else:
          schedule_hi|=frame_nibble<<u32((schedule_depth-8)*4)
        schedule_raw=frame_raw
        schedule_depth+=1

      if root_action==u32(2):
        thread_total+=u64(w_lo_arr[idx])
        idx+=stride
        continue
      if root_action==u32(3):
        total+=u64(1) if ((root_a&~u32(1))!=u32(0)) else u64(0)
        thread_total+=total*u64(w_lo_arr[idx])
        idx+=stride
        continue
      if root_action==u32(1):
        root_a&=~u32(1)
        if root_a==u32(0):
          idx+=stride
          continue
        root_ld|=u32(1)

      terminal_depth:int=terminal_parent_depth
      terminal_base14:u32=terminal_is_base14

      save_sp:u32=u32(0)
      stack_ptr:int=0
      cur_depth:int=0
      cur_ld:u32=root_ld
      cur_rd:u32=root_rd
      cur_col:u32=root_col
      cur_avail:u32=root_a

      root_rest:u32=cur_avail&(cur_avail-u32(1))
      root_second:u32=root_rest&(u32(0)-root_rest)
      root_after_second:u32=root_rest^root_second

      if root_after_second==u32(0):
        root_first:u32=cur_avail&(u32(0)-cur_avail)
        pr_nibble_op:u32=schedule_lo&u32(15)
        pr_block_code:u32=pr_nibble_op&u32(7)
        pr_bit:u32=root_first

        pr_nld:u32=u32(0)
        pr_nrd:u32=u32(0)
        if pr_block_code!=u32(0):
          pr_stepu:u32=u32(2)+((OP_STEP3_MASK>>pr_block_code)&u32(1))
          pr_addvu:u32=(OP_ADD1_MASK>>pr_block_code)&u32(1)
          pr_bLiu:u32=(
            ((OP_BL1_MASK>>pr_block_code)&u32(1))
            |(((OP_BL2_MASK>>pr_block_code)&u32(1))<<u32(1))
          )
          pr_ktu:u32=(
            ((OP_KN3_MASK>>pr_block_code)&u32(1))
            |(((OP_KN4_MASK>>pr_block_code)&u32(1))<<u32(1))
          )
          pr_bKu:u32=(n3&(u32(0)-(pr_ktu&u32(1))))|(n4&(u32(0)-(pr_ktu>>u32(1))))
          pr_nld=((cur_ld|pr_bit)<<pr_stepu)|pr_addvu|pr_bLiu
          pr_nrd=((cur_rd|pr_bit)>>pr_stepu)|pr_bKu
        else:
          pr_nld=(cur_ld|pr_bit)<<u32(1)
          pr_nrd=(cur_rd|pr_bit)>>u32(1)
        pr_ncol:u32=cur_col|pr_bit
        pr_nf:u32=bm&~(pr_nld|pr_nrd|pr_ncol)
        pr_descend:u32=u32(1)
        if pr_nf==u32(0):
          pr_descend=u32(0)
        if pr_descend!=u32(0):
          if future_check_mask!=u32(0):
            if (pr_nibble_op&u32(8))!=u32(0):
              if (bm&~((pr_nld<<u32(1))|(pr_nrd>>u32(1))|pr_ncol))==u32(0):
                pr_descend=u32(0)

        if pr_descend!=u32(0):
          if terminal_depth==0:
            if terminal_base14==u32(0):
              total+=u64(1)
            else:
              total+=u64(1) if ((pr_nf&~u32(1))!=u32(0)) else u64(0)
            pr_descend=u32(0)

        if pr_descend!=u32(0):
          pr_child_jmark:u32=child_jmark_mask&u32(1)
          if pr_child_jmark!=u32(0):
            pr_nf&=~u32(1)
            if pr_nf==u32(0):
              pr_descend=u32(0)
            else:
              pr_nld|=u32(1)

        cur_avail=root_rest
        if pr_descend!=u32(0):
          if cur_avail!=u32(0):
            stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
            stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
            stack_ptr+=2
            save_sp+=u32(1)
          cur_ld=pr_nld
          cur_rd=pr_nrd
          cur_col=pr_ncol
          cur_avail=pr_nf
          cur_depth=1

      while True:
        if cur_avail==u32(0):
          if save_sp==u32(0):
            break
          save_sp-=u32(1)
          stack_ptr-=2
          packed_ldrd:u64=stack[stack_ptr]
          packed_colav:u64=stack[stack_ptr+1]
          cur_ld=u32(packed_ldrd)
          cur_rd=u32(packed_ldrd>>u64(32))
          cur_col=u32(packed_colav)
          saved_avail:u32=u32(packed_colav>>u64(32))
          cur_avail=saved_avail&bm
          cur_depth=int(saved_avail>>u32(27))
          continue

        nibble_op:u32=u32(0)
        if cur_depth<8:
          nibble_op=(schedule_lo>>u32(cur_depth*4))&u32(15)
        else:
          nibble_op=(schedule_hi>>u32((cur_depth-8)*4))&u32(15)
        bit:u32=cur_avail&(u32(0)-cur_avail)
        cur_avail=cur_avail^bit

        # 291: keep 289 normal-default nld/nrd + ncol-only early, but delay
        # block_code scalar creation to the special branch only.
        # nf is still computed once after the branch; 288 nf-default is intentionally not used.
        nld:u32=(cur_ld|bit)<<u32(1)
        nrd:u32=(cur_rd|bit)>>u32(1)
        ncol:u32=cur_col|bit
        if (nibble_op&u32(7))!=u32(0):
          block_code:u32=nibble_op&u32(7)
          stepu:u32=u32(2)+((OP_STEP3_MASK>>block_code)&u32(1))
          addvu:u32=(OP_ADD1_MASK>>block_code)&u32(1)
          bLiu:u32=(
            ((OP_BL1_MASK>>block_code)&u32(1))
            |(((OP_BL2_MASK>>block_code)&u32(1))<<u32(1))
          )
          ktu:u32=(
            ((OP_KN3_MASK>>block_code)&u32(1))
            |(((OP_KN4_MASK>>block_code)&u32(1))<<u32(1))
          )
          bKu:u32=(n3&(u32(0)-(ktu&u32(1))))|(n4&(u32(0)-(ktu>>u32(1))))
          nld=((cur_ld|bit)<<stepu)|addvu|bLiu
          nrd=((cur_rd|bit)>>stepu)|bKu
        nf:u32=bm&~(nld|nrd|ncol)
        if nf==u32(0):
          continue
        if future_check_mask!=u32(0):
          if (nibble_op&u32(8))!=u32(0):
            if (bm&~((nld<<u32(1))|(nrd>>u32(1))|ncol))==u32(0):
              continue

        if cur_depth==terminal_depth:
          if terminal_base14==u32(0):
            total+=u64(1)
          else:
            total+=u64(1) if ((nf&~u32(1))!=u32(0)) else u64(0)
          continue

        child_jmark:u32=(child_jmark_mask>>u32(cur_depth))&u32(1)
        if child_jmark!=u32(0):
          nf&=~u32(1)
          if nf==u32(0):
            continue
          nld|=u32(1)

        next_depth:int=cur_depth+1
        if cur_avail!=u32(0):
          stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
          stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
          stack_ptr+=2
          save_sp+=u32(1)
        cur_ld=nld
        cur_rd=nrd
        cur_col=ncol
        cur_avail=nf
        cur_depth=next_depth
      thread_total+=total*u64(w_lo_arr[idx])
      idx+=stride
    results[tid]=thread_total

# ===390-MAXD16-BEGIN===
# 390: kernel_dfs_iter_gpu_maxd16, REPLACING the stale copy that existed
# here since before the 292-352 maxd14 optimization sequence (it was an
# unmaintained duplicate of maxd14's ORIGINAL pre-optimization form, never
# updated afterward -- see 390_maxd16_kernel_port_spec.md for the full
# analysis). This new version is derived directly from the CURRENT
# kernel_dfs_iter_gpu_maxd14 (992-1310, unchanged) with exactly one
# structural change, per the spec's finding that everything else about
# maxd14's design is depth-invariant up to depth 16:
#   - the explicit DFS stack grows from MAXD14_ANCESTOR (13) to
#     MAXD16_ANCESTOR (15) ancestors, i.e. from 208 to 240 bytes/thread.
# Specifically NOT changed (per the spec's analysis, sections 1a/1b/2):
#   - schedule_lo/schedule_hi packing (2x u32 = 64 bits = exactly 16
#     four-bit nibble slots, already sufficient for depths 0..15)
#   - child_jmark_mask / terminal_parent_depth / terminal_is_base14
#     (scalar by construction, depth-independent)
#   - all 11 mask/opcode constants (IS_BASE_MASK etc.) -- structural
#     properties of the schedule-graph encoding, not of the depth limit
#   - the grid-stride K-batching loop and overall control flow
# Triggered by 389's real-hardware bench_mode=34 finding for N=23:
# required_maxd=15, selected_maxd=16, has_c_port=no(codon-only).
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
    IS_BASE_MASK:u32=u32(69222408)
    IS_JMARK_MASK:u32=u32(4)
    IS_MARK_MASK:u32=u32(199209203)
    IS_P5_MASK:u32=u32(3840)
    SEL2_MASK:u32=u32(34742338)

    BLOCK_CODE_B0_MASK:u32=u32(173707345)
    BLOCK_CODE_B1_MASK:u32=u32(12689458)
    BLOCK_CODE_B2_MASK:u32=u32(18088064)

    OP_STEP3_MASK:u32=u32(24)  # codes 3,4
    OP_ADD1_MASK:u32=u32(32)   # code 5
    OP_BL1_MASK:u32=u32(12)    # codes 2,3
    OP_BL2_MASK:u32=u32(16)    # code 4
    OP_KN3_MASK:u32=u32(18)    # codes 1,4
    OP_KN4_MASK:u32=u32(8)     # code 3

    # 292: stack arrays are allocated once per GPU thread and reused across
    # every constellation the thread processes in the grid-stride loop below.
    # 294: pack 4x u32 into 2x u64 (ldrd/colav). 295: merge into single
    # u64 array of size MAXD16_ANCESTOR*2 so push/pop accesses two adjacent
    # words at indices save_sp*2 and save_sp*2+1, improving cache-line
    # locality (both words land in same 128-bit cache line entry).
    # stack[ptr]   = ldrd  (lo32:ld  | hi32:rd)  where ptr=stack_ptr
    # stack[ptr+1] = colav (lo32:col | hi32:avail|(depth<<27))
    # 296: stack_ptr maintained directly (=save_sp*2) to avoid multiply.
    stack=__array__[u64](MAXD16_ANCESTOR*2)
    bm:u32=board_mask
    tid:int=(gpu.block.x*gpu.block.dim.x)+gpu.thread.x
    if tid>=stride:return

    # 292: grid-stride loop over K=ceil(m/stride) constellations per thread.
    # stride == grid*block, i.e. the already-tuned 32x484 launch config is
    # unchanged; only the number of constellations processed per thread grows.
    thread_total:u64=u64(0)
    idx:int=tid
    while idx<m:
      markctrl:u32=markctrl_arr[idx]
      jmark:u32=markctrl&u32(31)
      endm:u32=(markctrl>>u32(5))&u32(31)
      mark1:u32=(markctrl>>u32(10))&u32(31)
      mark2:u32=(markctrl>>u32(15))&u32(31)
      total:u64=u64(0)

      root_ld:u32=ld_arr[idx]
      root_rd:u32=rd_arr[idx]
      root_col:u32=col_arr[idx]
      root_a:u32=free_arr[idx]&bm
      if root_a==u32(0):
        idx+=stride
        continue

      schedule_raw:u32=ctrl0_arr[idx]
      schedule_depth:int=0
      schedule_lo:u32=u32(0)
      schedule_hi:u32=u32(0)
      child_jmark_mask:u32=u32(0)
      future_check_mask:u32=u32(0)
      terminal_parent_depth:int=0
      terminal_is_base14:u32=u32(0)
      root_action:u32=u32(0)
      while True:
        schedule_fu:u32=schedule_raw&u32(31)
        schedule_rowv:u32=(schedule_raw>>u32(5))&u32(31)

        if ((IS_P5_MASK>>schedule_fu)&u32(1))!=u32(0):
          if schedule_rowv==mark1:
            schedule_fu=u32(meta_next[int(schedule_fu)])

        frame_action:u32=u32(0)
        frame_nibble:u32=u32(0)
        frame_raw:u32=u32(0)
        schedule_isbu:u32=(IS_BASE_MASK>>schedule_fu)&u32(1)
        if schedule_isbu!=u32(0) and schedule_rowv==endm:
          frame_action=u32(3) if schedule_fu==u32(14) else u32(2)
        else:
          schedule_ismu:u32=(IS_MARK_MASK>>schedule_fu)&u32(1)
          schedule_block_code:u32=u32(0)
          schedule_stepv:u32=u32(1)
          schedule_use_futureu:u32=u32(1)-schedule_ismu
          schedule_nextfidu:u32=schedule_fu

          if schedule_ismu!=u32(0):
            schedule_markv:u32=mark2 if ((SEL2_MASK>>schedule_fu)&u32(1))!=u32(0) else mark1
            if schedule_rowv==schedule_markv:
              schedule_block_code=(
                ((BLOCK_CODE_B0_MASK>>schedule_fu)&u32(1))
                |(((BLOCK_CODE_B1_MASK>>schedule_fu)&u32(1))<<u32(1))
                |(((BLOCK_CODE_B2_MASK>>schedule_fu)&u32(1))<<u32(2))
              )
              schedule_stepv=u32(2)+((OP_STEP3_MASK>>schedule_block_code)&u32(1))
              schedule_use_futureu=u32(0)
              schedule_nextfidu=u32(meta_next[int(schedule_fu)])

          schedule_isju:u32=(IS_JMARK_MASK>>schedule_fu)&u32(1)
          if schedule_isju!=u32(0):
            if schedule_rowv==jmark:
              frame_action=u32(1)
              schedule_nextfidu=u32(meta_next[int(schedule_fu)])

          schedule_child_rowu:u32=schedule_rowv+schedule_stepv
          schedule_fcvu:u32=u32(0)
          if schedule_use_futureu!=u32(0) and schedule_child_rowu<endm:
            schedule_fcvu=u32(1)
          frame_nibble=schedule_block_code|(schedule_fcvu<<u32(3))
          frame_raw=schedule_nextfidu|(schedule_child_rowu<<u32(5))

        if schedule_depth==0:
          root_action=frame_action
        else:
          parent_depth:int=schedule_depth-1
          if frame_action==u32(1):
            child_jmark_mask|=u32(1)<<u32(parent_depth)
          elif frame_action>=u32(2):
            terminal_parent_depth=parent_depth
            terminal_is_base14=u32(1) if frame_action==u32(3) else u32(0)

        if frame_action>=u32(2):
          break

        if schedule_fcvu!=u32(0):
          future_check_mask|=u32(1)<<u32(schedule_depth)

        if schedule_depth<8:
          schedule_lo|=frame_nibble<<u32(schedule_depth*4)
        else:
          schedule_hi|=frame_nibble<<u32((schedule_depth-8)*4)
        schedule_raw=frame_raw
        schedule_depth+=1

      if root_action==u32(2):
        thread_total+=u64(w_lo_arr[idx])
        idx+=stride
        continue
      if root_action==u32(3):
        total+=u64(1) if ((root_a&~u32(1))!=u32(0)) else u64(0)
        thread_total+=total*u64(w_lo_arr[idx])
        idx+=stride
        continue
      if root_action==u32(1):
        root_a&=~u32(1)
        if root_a==u32(0):
          idx+=stride
          continue
        root_ld|=u32(1)

      terminal_depth:int=terminal_parent_depth
      terminal_base14:u32=terminal_is_base14

      save_sp:u32=u32(0)
      stack_ptr:int=0
      cur_depth:int=0
      cur_ld:u32=root_ld
      cur_rd:u32=root_rd
      cur_col:u32=root_col
      cur_avail:u32=root_a

      root_rest:u32=cur_avail&(cur_avail-u32(1))
      root_second:u32=root_rest&(u32(0)-root_rest)
      root_after_second:u32=root_rest^root_second

      if root_after_second==u32(0):
        root_first:u32=cur_avail&(u32(0)-cur_avail)
        pr_nibble_op:u32=schedule_lo&u32(15)
        pr_block_code:u32=pr_nibble_op&u32(7)
        pr_bit:u32=root_first

        pr_nld:u32=u32(0)
        pr_nrd:u32=u32(0)
        if pr_block_code!=u32(0):
          pr_stepu:u32=u32(2)+((OP_STEP3_MASK>>pr_block_code)&u32(1))
          pr_addvu:u32=(OP_ADD1_MASK>>pr_block_code)&u32(1)
          pr_bLiu:u32=(
            ((OP_BL1_MASK>>pr_block_code)&u32(1))
            |(((OP_BL2_MASK>>pr_block_code)&u32(1))<<u32(1))
          )
          pr_ktu:u32=(
            ((OP_KN3_MASK>>pr_block_code)&u32(1))
            |(((OP_KN4_MASK>>pr_block_code)&u32(1))<<u32(1))
          )
          pr_bKu:u32=(n3&(u32(0)-(pr_ktu&u32(1))))|(n4&(u32(0)-(pr_ktu>>u32(1))))
          pr_nld=((cur_ld|pr_bit)<<pr_stepu)|pr_addvu|pr_bLiu
          pr_nrd=((cur_rd|pr_bit)>>pr_stepu)|pr_bKu
        else:
          pr_nld=(cur_ld|pr_bit)<<u32(1)
          pr_nrd=(cur_rd|pr_bit)>>u32(1)
        pr_ncol:u32=cur_col|pr_bit
        pr_nf:u32=bm&~(pr_nld|pr_nrd|pr_ncol)
        pr_descend:u32=u32(1)
        if pr_nf==u32(0):
          pr_descend=u32(0)
        if pr_descend!=u32(0):
          if future_check_mask!=u32(0):
            if (pr_nibble_op&u32(8))!=u32(0):
              if (bm&~((pr_nld<<u32(1))|(pr_nrd>>u32(1))|pr_ncol))==u32(0):
                pr_descend=u32(0)

        if pr_descend!=u32(0):
          if terminal_depth==0:
            if terminal_base14==u32(0):
              total+=u64(1)
            else:
              total+=u64(1) if ((pr_nf&~u32(1))!=u32(0)) else u64(0)
            pr_descend=u32(0)

        if pr_descend!=u32(0):
          pr_child_jmark:u32=child_jmark_mask&u32(1)
          if pr_child_jmark!=u32(0):
            pr_nf&=~u32(1)
            if pr_nf==u32(0):
              pr_descend=u32(0)
            else:
              pr_nld|=u32(1)

        cur_avail=root_rest
        if pr_descend!=u32(0):
          if cur_avail!=u32(0):
            stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
            stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
            stack_ptr+=2
            save_sp+=u32(1)
          cur_ld=pr_nld
          cur_rd=pr_nrd
          cur_col=pr_ncol
          cur_avail=pr_nf
          cur_depth=1

      while True:
        if cur_avail==u32(0):
          if save_sp==u32(0):
            break
          save_sp-=u32(1)
          stack_ptr-=2
          packed_ldrd:u64=stack[stack_ptr]
          packed_colav:u64=stack[stack_ptr+1]
          cur_ld=u32(packed_ldrd)
          cur_rd=u32(packed_ldrd>>u64(32))
          cur_col=u32(packed_colav)
          saved_avail:u32=u32(packed_colav>>u64(32))
          cur_avail=saved_avail&bm
          cur_depth=int(saved_avail>>u32(27))
          continue

        nibble_op:u32=u32(0)
        if cur_depth<8:
          nibble_op=(schedule_lo>>u32(cur_depth*4))&u32(15)
        else:
          nibble_op=(schedule_hi>>u32((cur_depth-8)*4))&u32(15)
        bit:u32=cur_avail&(u32(0)-cur_avail)
        cur_avail=cur_avail^bit

        # 291: keep 289 normal-default nld/nrd + ncol-only early, but delay
        # block_code scalar creation to the special branch only.
        # nf is still computed once after the branch; 288 nf-default is intentionally not used.
        nld:u32=(cur_ld|bit)<<u32(1)
        nrd:u32=(cur_rd|bit)>>u32(1)
        ncol:u32=cur_col|bit
        if (nibble_op&u32(7))!=u32(0):
          block_code:u32=nibble_op&u32(7)
          stepu:u32=u32(2)+((OP_STEP3_MASK>>block_code)&u32(1))
          addvu:u32=(OP_ADD1_MASK>>block_code)&u32(1)
          bLiu:u32=(
            ((OP_BL1_MASK>>block_code)&u32(1))
            |(((OP_BL2_MASK>>block_code)&u32(1))<<u32(1))
          )
          ktu:u32=(
            ((OP_KN3_MASK>>block_code)&u32(1))
            |(((OP_KN4_MASK>>block_code)&u32(1))<<u32(1))
          )
          bKu:u32=(n3&(u32(0)-(ktu&u32(1))))|(n4&(u32(0)-(ktu>>u32(1))))
          nld=((cur_ld|bit)<<stepu)|addvu|bLiu
          nrd=((cur_rd|bit)>>stepu)|bKu
        nf:u32=bm&~(nld|nrd|ncol)
        if nf==u32(0):
          continue
        if future_check_mask!=u32(0):
          if (nibble_op&u32(8))!=u32(0):
            if (bm&~((nld<<u32(1))|(nrd>>u32(1))|ncol))==u32(0):
              continue

        if cur_depth==terminal_depth:
          if terminal_base14==u32(0):
            total+=u64(1)
          else:
            total+=u64(1) if ((nf&~u32(1))!=u32(0)) else u64(0)
          continue

        child_jmark:u32=(child_jmark_mask>>u32(cur_depth))&u32(1)
        if child_jmark!=u32(0):
          nf&=~u32(1)
          if nf==u32(0):
            continue
          nld|=u32(1)

        next_depth:int=cur_depth+1
        if cur_avail!=u32(0):
          stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
          stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
          stack_ptr+=2
          save_sp+=u32(1)
        cur_ld=nld
        cur_rd=nrd
        cur_col=ncol
        cur_avail=nf
        cur_depth=next_depth
      thread_total+=total*u64(w_lo_arr[idx])
      idx+=stride
    results[tid]=thread_total

# ===391-CPU-XCHECK-BEGIN===
# 391: process_one_task_maxd16_cpu -- a scalar, CPU-only, single-task
# reference implementation of the EXACT same bit-packed algorithm as
# kernel_dfs_iter_gpu_maxd16 (390), for cross-validation before
# committing GPU time to N=23's full 44.27M-record run. Mechanically
# derived from kernel_dfs_iter_gpu_maxd16's loop body via a Python
# script (not hand-transcribed): the grid-stride wrapper (tid/idx/
# stride/results[tid]) was stripped and its four early-exit
# "idx+=stride; continue" sites became direct "return <value>"
# statements; every other line -- including the two inner `while True:`
# loops' own break/continue semantics -- is untouched. This is the same
# relationship 364's own process_one_task() has to its __global__
# kernel (see 364_kernel_maxd14.cu's header), just on the Codon side
# instead of C, and for maxd16 instead of maxd14.
#
# Deliberately independent of kernel_dfs_iter_gpu_maxd16: takes plain
# scalar u32 arguments (not Ptr[u32] arrays) and meta_next as a plain
# List[u8] (not Ptr[u8]), so nothing about calling this function
# exercises any GPU-specific code path at all.
def process_one_task_maxd16_cpu(
    ld0:u32,rd0:u32,col0:u32,ctrl0_0:u32,free0:u32,markctrl0:u32,w_lo0:u32,
    meta_next:List[u8],
    board_mask:u32,n3:u32,n4:u32,
)->u64:
    IS_BASE_MASK:u32=u32(69222408)
    IS_JMARK_MASK:u32=u32(4)
    IS_MARK_MASK:u32=u32(199209203)
    IS_P5_MASK:u32=u32(3840)
    SEL2_MASK:u32=u32(34742338)

    BLOCK_CODE_B0_MASK:u32=u32(173707345)
    BLOCK_CODE_B1_MASK:u32=u32(12689458)
    BLOCK_CODE_B2_MASK:u32=u32(18088064)

    OP_STEP3_MASK:u32=u32(24)  # codes 3,4
    OP_ADD1_MASK:u32=u32(32)   # code 5
    OP_BL1_MASK:u32=u32(12)    # codes 2,3
    OP_BL2_MASK:u32=u32(16)    # code 4
    OP_KN3_MASK:u32=u32(18)    # codes 1,4
    OP_KN4_MASK:u32=u32(8)     # code 3

    stack=__array__[u64](MAXD16_ANCESTOR*2)
    bm:u32=board_mask

    markctrl:u32=markctrl0
    jmark:u32=markctrl&u32(31)
    endm:u32=(markctrl>>u32(5))&u32(31)
    mark1:u32=(markctrl>>u32(10))&u32(31)
    mark2:u32=(markctrl>>u32(15))&u32(31)
    total:u64=u64(0)

    root_ld:u32=ld0
    root_rd:u32=rd0
    root_col:u32=col0
    root_a:u32=free0&bm
    if root_a==u32(0):
      return u64(0)

    schedule_raw:u32=ctrl0_0
    schedule_depth:int=0
    schedule_lo:u32=u32(0)
    schedule_hi:u32=u32(0)
    child_jmark_mask:u32=u32(0)
    future_check_mask:u32=u32(0)
    terminal_parent_depth:int=0
    terminal_is_base14:u32=u32(0)
    root_action:u32=u32(0)
    while True:
      schedule_fu:u32=schedule_raw&u32(31)
      schedule_rowv:u32=(schedule_raw>>u32(5))&u32(31)

      if ((IS_P5_MASK>>schedule_fu)&u32(1))!=u32(0):
        if schedule_rowv==mark1:
          schedule_fu=u32(meta_next[int(schedule_fu)])

      frame_action:u32=u32(0)
      frame_nibble:u32=u32(0)
      frame_raw:u32=u32(0)
      schedule_isbu:u32=(IS_BASE_MASK>>schedule_fu)&u32(1)
      if schedule_isbu!=u32(0) and schedule_rowv==endm:
        frame_action=u32(3) if schedule_fu==u32(14) else u32(2)
      else:
        schedule_ismu:u32=(IS_MARK_MASK>>schedule_fu)&u32(1)
        schedule_block_code:u32=u32(0)
        schedule_stepv:u32=u32(1)
        schedule_use_futureu:u32=u32(1)-schedule_ismu
        schedule_nextfidu:u32=schedule_fu

        if schedule_ismu!=u32(0):
          schedule_markv:u32=mark2 if ((SEL2_MASK>>schedule_fu)&u32(1))!=u32(0) else mark1
          if schedule_rowv==schedule_markv:
            schedule_block_code=(
              ((BLOCK_CODE_B0_MASK>>schedule_fu)&u32(1))
              |(((BLOCK_CODE_B1_MASK>>schedule_fu)&u32(1))<<u32(1))
              |(((BLOCK_CODE_B2_MASK>>schedule_fu)&u32(1))<<u32(2))
            )
            schedule_stepv=u32(2)+((OP_STEP3_MASK>>schedule_block_code)&u32(1))
            schedule_use_futureu=u32(0)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_isju:u32=(IS_JMARK_MASK>>schedule_fu)&u32(1)
        if schedule_isju!=u32(0):
          if schedule_rowv==jmark:
            frame_action=u32(1)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_child_rowu:u32=schedule_rowv+schedule_stepv
        schedule_fcvu:u32=u32(0)
        if schedule_use_futureu!=u32(0) and schedule_child_rowu<endm:
          schedule_fcvu=u32(1)
        frame_nibble=schedule_block_code|(schedule_fcvu<<u32(3))
        frame_raw=schedule_nextfidu|(schedule_child_rowu<<u32(5))

      if schedule_depth==0:
        root_action=frame_action
      else:
        parent_depth:int=schedule_depth-1
        if frame_action==u32(1):
          child_jmark_mask|=u32(1)<<u32(parent_depth)
        elif frame_action>=u32(2):
          terminal_parent_depth=parent_depth
          terminal_is_base14=u32(1) if frame_action==u32(3) else u32(0)

      if frame_action>=u32(2):
        break

      if schedule_fcvu!=u32(0):
        future_check_mask|=u32(1)<<u32(schedule_depth)

      if schedule_depth<8:
        schedule_lo|=frame_nibble<<u32(schedule_depth*4)
      else:
        schedule_hi|=frame_nibble<<u32((schedule_depth-8)*4)
      schedule_raw=frame_raw
      schedule_depth+=1

    if root_action==u32(2):
      return u64(w_lo0)
    if root_action==u32(3):
      total+=u64(1) if ((root_a&~u32(1))!=u32(0)) else u64(0)
      return total*u64(w_lo0)
    if root_action==u32(1):
      root_a&=~u32(1)
      if root_a==u32(0):
        return u64(0)
      root_ld|=u32(1)

    terminal_depth:int=terminal_parent_depth
    terminal_base14:u32=terminal_is_base14

    save_sp:u32=u32(0)
    stack_ptr:int=0
    cur_depth:int=0
    cur_ld:u32=root_ld
    cur_rd:u32=root_rd
    cur_col:u32=root_col
    cur_avail:u32=root_a

    root_rest:u32=cur_avail&(cur_avail-u32(1))
    root_second:u32=root_rest&(u32(0)-root_rest)
    root_after_second:u32=root_rest^root_second

    if root_after_second==u32(0):
      root_first:u32=cur_avail&(u32(0)-cur_avail)
      pr_nibble_op:u32=schedule_lo&u32(15)
      pr_block_code:u32=pr_nibble_op&u32(7)
      pr_bit:u32=root_first

      pr_nld:u32=u32(0)
      pr_nrd:u32=u32(0)
      if pr_block_code!=u32(0):
        pr_stepu:u32=u32(2)+((OP_STEP3_MASK>>pr_block_code)&u32(1))
        pr_addvu:u32=(OP_ADD1_MASK>>pr_block_code)&u32(1)
        pr_bLiu:u32=(
          ((OP_BL1_MASK>>pr_block_code)&u32(1))
          |(((OP_BL2_MASK>>pr_block_code)&u32(1))<<u32(1))
        )
        pr_ktu:u32=(
          ((OP_KN3_MASK>>pr_block_code)&u32(1))
          |(((OP_KN4_MASK>>pr_block_code)&u32(1))<<u32(1))
        )
        pr_bKu:u32=(n3&(u32(0)-(pr_ktu&u32(1))))|(n4&(u32(0)-(pr_ktu>>u32(1))))
        pr_nld=((cur_ld|pr_bit)<<pr_stepu)|pr_addvu|pr_bLiu
        pr_nrd=((cur_rd|pr_bit)>>pr_stepu)|pr_bKu
      else:
        pr_nld=(cur_ld|pr_bit)<<u32(1)
        pr_nrd=(cur_rd|pr_bit)>>u32(1)
      pr_ncol:u32=cur_col|pr_bit
      pr_nf:u32=bm&~(pr_nld|pr_nrd|pr_ncol)
      pr_descend:u32=u32(1)
      if pr_nf==u32(0):
        pr_descend=u32(0)
      if pr_descend!=u32(0):
        if future_check_mask!=u32(0):
          if (pr_nibble_op&u32(8))!=u32(0):
            if (bm&~((pr_nld<<u32(1))|(pr_nrd>>u32(1))|pr_ncol))==u32(0):
              pr_descend=u32(0)

      if pr_descend!=u32(0):
        if terminal_depth==0:
          if terminal_base14==u32(0):
            total+=u64(1)
          else:
            total+=u64(1) if ((pr_nf&~u32(1))!=u32(0)) else u64(0)
          pr_descend=u32(0)

      if pr_descend!=u32(0):
        pr_child_jmark:u32=child_jmark_mask&u32(1)
        if pr_child_jmark!=u32(0):
          pr_nf&=~u32(1)
          if pr_nf==u32(0):
            pr_descend=u32(0)
          else:
            pr_nld|=u32(1)

      cur_avail=root_rest
      if pr_descend!=u32(0):
        if cur_avail!=u32(0):
          stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
          stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
          stack_ptr+=2
          save_sp+=u32(1)
        cur_ld=pr_nld
        cur_rd=pr_nrd
        cur_col=pr_ncol
        cur_avail=pr_nf
        cur_depth=1

    while True:
      if cur_avail==u32(0):
        if save_sp==u32(0):
          break
        save_sp-=u32(1)
        stack_ptr-=2
        packed_ldrd:u64=stack[stack_ptr]
        packed_colav:u64=stack[stack_ptr+1]
        cur_ld=u32(packed_ldrd)
        cur_rd=u32(packed_ldrd>>u64(32))
        cur_col=u32(packed_colav)
        saved_avail:u32=u32(packed_colav>>u64(32))
        cur_avail=saved_avail&bm
        cur_depth=int(saved_avail>>u32(27))
        continue

      nibble_op:u32=u32(0)
      if cur_depth<8:
        nibble_op=(schedule_lo>>u32(cur_depth*4))&u32(15)
      else:
        nibble_op=(schedule_hi>>u32((cur_depth-8)*4))&u32(15)
      bit:u32=cur_avail&(u32(0)-cur_avail)
      cur_avail=cur_avail^bit

      # 291: keep 289 normal-default nld/nrd + ncol-only early, but delay
      # block_code scalar creation to the special branch only.
      # nf is still computed once after the branch; 288 nf-default is intentionally not used.
      nld:u32=(cur_ld|bit)<<u32(1)
      nrd:u32=(cur_rd|bit)>>u32(1)
      ncol:u32=cur_col|bit
      if (nibble_op&u32(7))!=u32(0):
        block_code:u32=nibble_op&u32(7)
        stepu:u32=u32(2)+((OP_STEP3_MASK>>block_code)&u32(1))
        addvu:u32=(OP_ADD1_MASK>>block_code)&u32(1)
        bLiu:u32=(
          ((OP_BL1_MASK>>block_code)&u32(1))
          |(((OP_BL2_MASK>>block_code)&u32(1))<<u32(1))
        )
        ktu:u32=(
          ((OP_KN3_MASK>>block_code)&u32(1))
          |(((OP_KN4_MASK>>block_code)&u32(1))<<u32(1))
        )
        bKu:u32=(n3&(u32(0)-(ktu&u32(1))))|(n4&(u32(0)-(ktu>>u32(1))))
        nld=((cur_ld|bit)<<stepu)|addvu|bLiu
        nrd=((cur_rd|bit)>>stepu)|bKu
      nf:u32=bm&~(nld|nrd|ncol)
      if nf==u32(0):
        continue
      if future_check_mask!=u32(0):
        if (nibble_op&u32(8))!=u32(0):
          if (bm&~((nld<<u32(1))|(nrd>>u32(1))|ncol))==u32(0):
            continue

      if cur_depth==terminal_depth:
        if terminal_base14==u32(0):
          total+=u64(1)
        else:
          total+=u64(1) if ((nf&~u32(1))!=u32(0)) else u64(0)
        continue

      child_jmark:u32=(child_jmark_mask>>u32(cur_depth))&u32(1)
      if child_jmark!=u32(0):
        nf&=~u32(1)
        if nf==u32(0):
          continue
        nld|=u32(1)

      next_depth:int=cur_depth+1
      if cur_avail!=u32(0):
        stack[stack_ptr]=u64(cur_ld)|(u64(cur_rd)<<u64(32))
        stack[stack_ptr+1]=u64(cur_col)|(u64(cur_avail|(u32(cur_depth)<<u32(27)))<<u64(32))
        stack_ptr+=2
        save_sp+=u32(1)
      cur_ld=nld
      cur_rd=nrd
      cur_col=ncol
      cur_avail=nf
      cur_depth=next_depth
    return total*u64(w_lo0)
# ===391-CPU-XCHECK-END===

@gpu.kernel
def kernel_dfs_iter_gpu_maxd18(
    ld_arr:Ptr[u32],rd_arr:Ptr[u32],col_arr:Ptr[u32],ctrl0_arr:Ptr[u32],free_arr:Ptr[u32],
    markctrl_arr:Ptr[u32],w_lo_arr:Ptr[u32],
    meta_next:Ptr[u8],
    results:Ptr[u64],
    m:int,board_mask:u32,
    n3:u32,n4:u32,
)->None:
    IS_BASE_MASK:u32=u32(69222408)
    IS_JMARK_MASK:u32=u32(4)
    IS_MARK_MASK:u32=u32(199209203)
    IS_P5_MASK:u32=u32(3840)
    SEL2_MASK:u32=u32(34742338)

    BLOCK_CODE_B0_MASK:u32=u32(173707345)
    BLOCK_CODE_B1_MASK:u32=u32(12689458)
    BLOCK_CODE_B2_MASK:u32=u32(18088064)

    OP_STEP3_MASK:u32=u32(24)  # codes 3,4
    OP_ADD1_MASK:u32=u32(32)   # code 5
    OP_BL1_MASK:u32=u32(12)    # codes 2,3
    OP_BL2_MASK:u32=u32(16)    # code 4
    OP_KN3_MASK:u32=u32(18)    # codes 1,4
    OP_KN4_MASK:u32=u32(8)     # code 3

    ld=__array__[u32](MAXD18)
    rd=__array__[u32](MAXD18)
    col=__array__[u32](MAXD18)
    avail=__array__[u32](MAXD18)
    packed_schedule=__array__[u32](SCHED_WORDS18)
    bm:u32=board_mask
    i:int=(gpu.block.x*gpu.block.dim.x)+gpu.thread.x
    if i>=m:return

    markctrl:u32=markctrl_arr[i]
    jmark:u32=markctrl&u32(31)
    endm:u32=(markctrl>>u32(5))&u32(31)
    mark1:u32=(markctrl>>u32(10))&u32(31)
    mark2:u32=(markctrl>>u32(15))&u32(31)
    total:u64=u64(0)

    root_ld:u32=ld_arr[i]
    root_rd:u32=rd_arr[i]
    root_col:u32=col_arr[i]
    root_a:u32=free_arr[i]&bm
    if root_a==u32(0):
      results[i]=u64(0)
      return

    schedule_raw:u32=ctrl0_arr[i]
    schedule_depth:int=0
    pack_word:u32=u32(0)
    pack_word_index:int=0
    root_action:u32=u32(0)
    while True:
      schedule_fu:u32=schedule_raw&u32(31)
      schedule_rowv:u32=(schedule_raw>>u32(5))&u32(31)

      if ((IS_P5_MASK>>schedule_fu)&u32(1))!=u32(0):
        if schedule_rowv==mark1:
          schedule_fu=u32(meta_next[int(schedule_fu)])

      frame_action:u32=u32(0)
      frame_opcode:u32=u32(0)
      frame_raw:u32=u32(0)
      schedule_isbu:u32=(IS_BASE_MASK>>schedule_fu)&u32(1)
      if schedule_isbu!=u32(0) and schedule_rowv==endm:
        frame_action=u32(3) if schedule_fu==u32(14) else u32(2)
      else:
        schedule_ismu:u32=(IS_MARK_MASK>>schedule_fu)&u32(1)
        schedule_block_code:u32=u32(0)
        schedule_stepv:u32=u32(1)
        schedule_use_futureu:u32=u32(1)-schedule_ismu
        schedule_nextfidu:u32=schedule_fu

        if schedule_ismu!=u32(0):
          schedule_markv:u32=mark2 if ((SEL2_MASK>>schedule_fu)&u32(1))!=u32(0) else mark1
          if schedule_rowv==schedule_markv:
            schedule_block_code=(
              ((BLOCK_CODE_B0_MASK>>schedule_fu)&u32(1))
              |(((BLOCK_CODE_B1_MASK>>schedule_fu)&u32(1))<<u32(1))
              |(((BLOCK_CODE_B2_MASK>>schedule_fu)&u32(1))<<u32(2))
            )
            schedule_stepv=u32(2)+((OP_STEP3_MASK>>schedule_block_code)&u32(1))
            schedule_use_futureu=u32(0)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_isju:u32=(IS_JMARK_MASK>>schedule_fu)&u32(1)
        if schedule_isju!=u32(0):
          if schedule_rowv==jmark:
            frame_action=u32(1)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_child_rowu:u32=schedule_rowv+schedule_stepv
        schedule_fcvu:u32=u32(0)
        if schedule_use_futureu!=u32(0) and schedule_child_rowu<endm:
          schedule_fcvu=u32(1)
        frame_opcode=schedule_block_code|(schedule_fcvu<<u32(3))
        frame_raw=schedule_nextfidu|(schedule_child_rowu<<u32(5))

      if schedule_depth==0:
        root_action=frame_action
      else:
        parent_lane:int=(schedule_depth-1)&3
        parent_action_shift:u32=u32(parent_lane*8+4)
        pack_word|=frame_action<<parent_action_shift
        if (schedule_depth&3)==0:
          packed_schedule[pack_word_index]=pack_word
          pack_word_index+=1
          pack_word=u32(0)

      if frame_action>=u32(2):
        if schedule_depth>0 and (schedule_depth&3)!=0:
          packed_schedule[pack_word_index]=pack_word
        break

      opcode_shift:u32=u32((schedule_depth&3)*8)
      pack_word|=frame_opcode<<opcode_shift
      schedule_raw=frame_raw
      schedule_depth+=1

    if root_action==u32(2):
      results[i]=u64(w_lo_arr[i])
      return
    if root_action==u32(3):
      total+=u64(1) if ((root_a&~u32(1))!=u32(0)) else u64(0)
      results[i]=total*u64(w_lo_arr[i])
      return
    if root_action==u32(1):
      root_a&=~u32(1)
      if root_a==u32(0):
        results[i]=u64(0)
        return
      root_ld|=u32(1)

    sp:int=0
    ld[0]=root_ld
    rd[0]=root_rd
    col[0]=root_col
    avail[0]=root_a

    while True:
      a:u32=avail[sp]
      if a==u32(0):
        if sp==0:
          break
        sp-=1
        continue

      opcode_word:u32=packed_schedule[sp>>2]
      opcode:u32=(opcode_word>>u32((sp&3)*8))&u32(255)
      block_code:u32=opcode&u32(7)
      bit:u32=a&(u32(0)-a)
      avail[sp]=a^bit

      nld:u32=u32(0)
      nrd:u32=u32(0)
      if block_code!=u32(0):
        stepu:u32=u32(2)+((OP_STEP3_MASK>>block_code)&u32(1))
        addvu:u32=(OP_ADD1_MASK>>block_code)&u32(1)
        bLiu:u32=(
          ((OP_BL1_MASK>>block_code)&u32(1))
          |(((OP_BL2_MASK>>block_code)&u32(1))<<u32(1))
        )
        ktu:u32=(
          ((OP_KN3_MASK>>block_code)&u32(1))
          |(((OP_KN4_MASK>>block_code)&u32(1))<<u32(1))
        )
        bKu:u32=(n3&(u32(0)-(ktu&u32(1))))|(n4&(u32(0)-(ktu>>u32(1))))
        nld=((ld[sp]|bit)<<stepu)|addvu|bLiu
        nrd=((rd[sp]|bit)>>stepu)|bKu
      else:
        nld=(ld[sp]|bit)<<u32(1)
        nrd=(rd[sp]|bit)>>u32(1)
      ncol:u32=col[sp]|bit
      nf:u32=bm&~(nld|nrd|ncol)
      if nf==u32(0):
        continue
      if (opcode&u32(8))!=u32(0):
        if (bm&~((nld<<u32(1))|(nrd>>u32(1))|ncol))==u32(0):
          continue

      child_action:u32=(opcode>>u32(4))&u32(3)
      if child_action>=u32(2):
        if child_action==u32(2):
          total+=u64(1)
        else:
          total+=u64(1) if ((nf&~u32(1))!=u32(0)) else u64(0)
        continue
      if child_action==u32(1):
        nf&=~u32(1)
        if nf==u32(0):
          continue
        nld|=u32(1)

      sp+=1
      ld[sp]=nld
      rd[sp]=nrd
      col[sp]=ncol
      avail[sp]=nf
    results[i]=total*u64(w_lo_arr[i])

@gpu.kernel
def kernel_dfs_iter_gpu_maxd20(
    ld_arr:Ptr[u32],rd_arr:Ptr[u32],col_arr:Ptr[u32],ctrl0_arr:Ptr[u32],free_arr:Ptr[u32],
    markctrl_arr:Ptr[u32],w_lo_arr:Ptr[u32],
    meta_next:Ptr[u8],
    results:Ptr[u64],
    m:int,board_mask:u32,
    n3:u32,n4:u32,
)->None:
    IS_BASE_MASK:u32=u32(69222408)
    IS_JMARK_MASK:u32=u32(4)
    IS_MARK_MASK:u32=u32(199209203)
    IS_P5_MASK:u32=u32(3840)
    SEL2_MASK:u32=u32(34742338)

    BLOCK_CODE_B0_MASK:u32=u32(173707345)
    BLOCK_CODE_B1_MASK:u32=u32(12689458)
    BLOCK_CODE_B2_MASK:u32=u32(18088064)

    OP_STEP3_MASK:u32=u32(24)  # codes 3,4
    OP_ADD1_MASK:u32=u32(32)   # code 5
    OP_BL1_MASK:u32=u32(12)    # codes 2,3
    OP_BL2_MASK:u32=u32(16)    # code 4
    OP_KN3_MASK:u32=u32(18)    # codes 1,4
    OP_KN4_MASK:u32=u32(8)     # code 3

    ld=__array__[u32](MAXD20)
    rd=__array__[u32](MAXD20)
    col=__array__[u32](MAXD20)
    avail=__array__[u32](MAXD20)
    packed_schedule=__array__[u32](SCHED_WORDS20)
    bm:u32=board_mask
    i:int=(gpu.block.x*gpu.block.dim.x)+gpu.thread.x
    if i>=m:return

    markctrl:u32=markctrl_arr[i]
    jmark:u32=markctrl&u32(31)
    endm:u32=(markctrl>>u32(5))&u32(31)
    mark1:u32=(markctrl>>u32(10))&u32(31)
    mark2:u32=(markctrl>>u32(15))&u32(31)
    total:u64=u64(0)

    root_ld:u32=ld_arr[i]
    root_rd:u32=rd_arr[i]
    root_col:u32=col_arr[i]
    root_a:u32=free_arr[i]&bm
    if root_a==u32(0):
      results[i]=u64(0)
      return

    schedule_raw:u32=ctrl0_arr[i]
    schedule_depth:int=0
    pack_word:u32=u32(0)
    pack_word_index:int=0
    root_action:u32=u32(0)
    while True:
      schedule_fu:u32=schedule_raw&u32(31)
      schedule_rowv:u32=(schedule_raw>>u32(5))&u32(31)

      if ((IS_P5_MASK>>schedule_fu)&u32(1))!=u32(0):
        if schedule_rowv==mark1:
          schedule_fu=u32(meta_next[int(schedule_fu)])

      frame_action:u32=u32(0)
      frame_opcode:u32=u32(0)
      frame_raw:u32=u32(0)
      schedule_isbu:u32=(IS_BASE_MASK>>schedule_fu)&u32(1)
      if schedule_isbu!=u32(0) and schedule_rowv==endm:
        frame_action=u32(3) if schedule_fu==u32(14) else u32(2)
      else:
        schedule_ismu:u32=(IS_MARK_MASK>>schedule_fu)&u32(1)
        schedule_block_code:u32=u32(0)
        schedule_stepv:u32=u32(1)
        schedule_use_futureu:u32=u32(1)-schedule_ismu
        schedule_nextfidu:u32=schedule_fu

        if schedule_ismu!=u32(0):
          schedule_markv:u32=mark2 if ((SEL2_MASK>>schedule_fu)&u32(1))!=u32(0) else mark1
          if schedule_rowv==schedule_markv:
            schedule_block_code=(
              ((BLOCK_CODE_B0_MASK>>schedule_fu)&u32(1))
              |(((BLOCK_CODE_B1_MASK>>schedule_fu)&u32(1))<<u32(1))
              |(((BLOCK_CODE_B2_MASK>>schedule_fu)&u32(1))<<u32(2))
            )
            schedule_stepv=u32(2)+((OP_STEP3_MASK>>schedule_block_code)&u32(1))
            schedule_use_futureu=u32(0)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_isju:u32=(IS_JMARK_MASK>>schedule_fu)&u32(1)
        if schedule_isju!=u32(0):
          if schedule_rowv==jmark:
            frame_action=u32(1)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_child_rowu:u32=schedule_rowv+schedule_stepv
        schedule_fcvu:u32=u32(0)
        if schedule_use_futureu!=u32(0) and schedule_child_rowu<endm:
          schedule_fcvu=u32(1)
        frame_opcode=schedule_block_code|(schedule_fcvu<<u32(3))
        frame_raw=schedule_nextfidu|(schedule_child_rowu<<u32(5))

      if schedule_depth==0:
        root_action=frame_action
      else:
        parent_lane:int=(schedule_depth-1)&3
        parent_action_shift:u32=u32(parent_lane*8+4)
        pack_word|=frame_action<<parent_action_shift
        if (schedule_depth&3)==0:
          packed_schedule[pack_word_index]=pack_word
          pack_word_index+=1
          pack_word=u32(0)

      if frame_action>=u32(2):
        if schedule_depth>0 and (schedule_depth&3)!=0:
          packed_schedule[pack_word_index]=pack_word
        break

      opcode_shift:u32=u32((schedule_depth&3)*8)
      pack_word|=frame_opcode<<opcode_shift
      schedule_raw=frame_raw
      schedule_depth+=1

    if root_action==u32(2):
      results[i]=u64(w_lo_arr[i])
      return
    if root_action==u32(3):
      total+=u64(1) if ((root_a&~u32(1))!=u32(0)) else u64(0)
      results[i]=total*u64(w_lo_arr[i])
      return
    if root_action==u32(1):
      root_a&=~u32(1)
      if root_a==u32(0):
        results[i]=u64(0)
        return
      root_ld|=u32(1)

    sp:int=0
    ld[0]=root_ld
    rd[0]=root_rd
    col[0]=root_col
    avail[0]=root_a

    while True:
      a:u32=avail[sp]
      if a==u32(0):
        if sp==0:
          break
        sp-=1
        continue

      opcode_word:u32=packed_schedule[sp>>2]
      opcode:u32=(opcode_word>>u32((sp&3)*8))&u32(255)
      block_code:u32=opcode&u32(7)
      bit:u32=a&(u32(0)-a)
      avail[sp]=a^bit

      nld:u32=u32(0)
      nrd:u32=u32(0)
      if block_code!=u32(0):
        stepu:u32=u32(2)+((OP_STEP3_MASK>>block_code)&u32(1))
        addvu:u32=(OP_ADD1_MASK>>block_code)&u32(1)
        bLiu:u32=(
          ((OP_BL1_MASK>>block_code)&u32(1))
          |(((OP_BL2_MASK>>block_code)&u32(1))<<u32(1))
        )
        ktu:u32=(
          ((OP_KN3_MASK>>block_code)&u32(1))
          |(((OP_KN4_MASK>>block_code)&u32(1))<<u32(1))
        )
        bKu:u32=(n3&(u32(0)-(ktu&u32(1))))|(n4&(u32(0)-(ktu>>u32(1))))
        nld=((ld[sp]|bit)<<stepu)|addvu|bLiu
        nrd=((rd[sp]|bit)>>stepu)|bKu
      else:
        nld=(ld[sp]|bit)<<u32(1)
        nrd=(rd[sp]|bit)>>u32(1)
      ncol:u32=col[sp]|bit
      nf:u32=bm&~(nld|nrd|ncol)
      if nf==u32(0):
        continue
      if (opcode&u32(8))!=u32(0):
        if (bm&~((nld<<u32(1))|(nrd>>u32(1))|ncol))==u32(0):
          continue

      child_action:u32=(opcode>>u32(4))&u32(3)
      if child_action>=u32(2):
        if child_action==u32(2):
          total+=u64(1)
        else:
          total+=u64(1) if ((nf&~u32(1))!=u32(0)) else u64(0)
        continue
      if child_action==u32(1):
        nf&=~u32(1)
        if nf==u32(0):
          continue
        nld|=u32(1)

      sp+=1
      ld[sp]=nld
      rd[sp]=nrd
      col[sp]=ncol
      avail[sp]=nf
    results[i]=total*u64(w_lo_arr[i])

@gpu.kernel
def kernel_dfs_iter_gpu_maxd21(
    ld_arr:Ptr[u32],rd_arr:Ptr[u32],col_arr:Ptr[u32],ctrl0_arr:Ptr[u32],free_arr:Ptr[u32],
    markctrl_arr:Ptr[u32],w_lo_arr:Ptr[u32],
    meta_next:Ptr[u8],
    results:Ptr[u64],
    m:int,board_mask:u32,
    n3:u32,n4:u32,
)->None:
    IS_BASE_MASK:u32=u32(69222408)
    IS_JMARK_MASK:u32=u32(4)
    IS_MARK_MASK:u32=u32(199209203)
    IS_P5_MASK:u32=u32(3840)
    SEL2_MASK:u32=u32(34742338)

    BLOCK_CODE_B0_MASK:u32=u32(173707345)
    BLOCK_CODE_B1_MASK:u32=u32(12689458)
    BLOCK_CODE_B2_MASK:u32=u32(18088064)

    OP_STEP3_MASK:u32=u32(24)  # codes 3,4
    OP_ADD1_MASK:u32=u32(32)   # code 5
    OP_BL1_MASK:u32=u32(12)    # codes 2,3
    OP_BL2_MASK:u32=u32(16)    # code 4
    OP_KN3_MASK:u32=u32(18)    # codes 1,4
    OP_KN4_MASK:u32=u32(8)     # code 3

    ld=__array__[u32](MAXD21)
    rd=__array__[u32](MAXD21)
    col=__array__[u32](MAXD21)
    avail=__array__[u32](MAXD21)
    packed_schedule=__array__[u32](SCHED_WORDS21)
    bm:u32=board_mask
    i:int=(gpu.block.x*gpu.block.dim.x)+gpu.thread.x
    if i>=m:return

    markctrl:u32=markctrl_arr[i]
    jmark:u32=markctrl&u32(31)
    endm:u32=(markctrl>>u32(5))&u32(31)
    mark1:u32=(markctrl>>u32(10))&u32(31)
    mark2:u32=(markctrl>>u32(15))&u32(31)
    total:u64=u64(0)

    root_ld:u32=ld_arr[i]
    root_rd:u32=rd_arr[i]
    root_col:u32=col_arr[i]
    root_a:u32=free_arr[i]&bm
    if root_a==u32(0):
      results[i]=u64(0)
      return

    schedule_raw:u32=ctrl0_arr[i]
    schedule_depth:int=0
    pack_word:u32=u32(0)
    pack_word_index:int=0
    root_action:u32=u32(0)
    while True:
      schedule_fu:u32=schedule_raw&u32(31)
      schedule_rowv:u32=(schedule_raw>>u32(5))&u32(31)

      if ((IS_P5_MASK>>schedule_fu)&u32(1))!=u32(0):
        if schedule_rowv==mark1:
          schedule_fu=u32(meta_next[int(schedule_fu)])

      frame_action:u32=u32(0)
      frame_opcode:u32=u32(0)
      frame_raw:u32=u32(0)
      schedule_isbu:u32=(IS_BASE_MASK>>schedule_fu)&u32(1)
      if schedule_isbu!=u32(0) and schedule_rowv==endm:
        frame_action=u32(3) if schedule_fu==u32(14) else u32(2)
      else:
        schedule_ismu:u32=(IS_MARK_MASK>>schedule_fu)&u32(1)
        schedule_block_code:u32=u32(0)
        schedule_stepv:u32=u32(1)
        schedule_use_futureu:u32=u32(1)-schedule_ismu
        schedule_nextfidu:u32=schedule_fu

        if schedule_ismu!=u32(0):
          schedule_markv:u32=mark2 if ((SEL2_MASK>>schedule_fu)&u32(1))!=u32(0) else mark1
          if schedule_rowv==schedule_markv:
            schedule_block_code=(
              ((BLOCK_CODE_B0_MASK>>schedule_fu)&u32(1))
              |(((BLOCK_CODE_B1_MASK>>schedule_fu)&u32(1))<<u32(1))
              |(((BLOCK_CODE_B2_MASK>>schedule_fu)&u32(1))<<u32(2))
            )
            schedule_stepv=u32(2)+((OP_STEP3_MASK>>schedule_block_code)&u32(1))
            schedule_use_futureu=u32(0)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_isju:u32=(IS_JMARK_MASK>>schedule_fu)&u32(1)
        if schedule_isju!=u32(0):
          if schedule_rowv==jmark:
            frame_action=u32(1)
            schedule_nextfidu=u32(meta_next[int(schedule_fu)])

        schedule_child_rowu:u32=schedule_rowv+schedule_stepv
        schedule_fcvu:u32=u32(0)
        if schedule_use_futureu!=u32(0) and schedule_child_rowu<endm:
          schedule_fcvu=u32(1)
        frame_opcode=schedule_block_code|(schedule_fcvu<<u32(3))
        frame_raw=schedule_nextfidu|(schedule_child_rowu<<u32(5))

      if schedule_depth==0:
        root_action=frame_action
      else:
        parent_lane:int=(schedule_depth-1)&3
        parent_action_shift:u32=u32(parent_lane*8+4)
        pack_word|=frame_action<<parent_action_shift
        if (schedule_depth&3)==0:
          packed_schedule[pack_word_index]=pack_word
          pack_word_index+=1
          pack_word=u32(0)

      if frame_action>=u32(2):
        if schedule_depth>0 and (schedule_depth&3)!=0:
          packed_schedule[pack_word_index]=pack_word
        break

      opcode_shift:u32=u32((schedule_depth&3)*8)
      pack_word|=frame_opcode<<opcode_shift
      schedule_raw=frame_raw
      schedule_depth+=1

    if root_action==u32(2):
      results[i]=u64(w_lo_arr[i])
      return
    if root_action==u32(3):
      total+=u64(1) if ((root_a&~u32(1))!=u32(0)) else u64(0)
      results[i]=total*u64(w_lo_arr[i])
      return
    if root_action==u32(1):
      root_a&=~u32(1)
      if root_a==u32(0):
        results[i]=u64(0)
        return
      root_ld|=u32(1)

    sp:int=0
    ld[0]=root_ld
    rd[0]=root_rd
    col[0]=root_col
    avail[0]=root_a

    while True:
      a:u32=avail[sp]
      if a==u32(0):
        if sp==0:
          break
        sp-=1
        continue

      opcode_word:u32=packed_schedule[sp>>2]
      opcode:u32=(opcode_word>>u32((sp&3)*8))&u32(255)
      block_code:u32=opcode&u32(7)
      bit:u32=a&(u32(0)-a)
      avail[sp]=a^bit

      nld:u32=u32(0)
      nrd:u32=u32(0)
      if block_code!=u32(0):
        stepu:u32=u32(2)+((OP_STEP3_MASK>>block_code)&u32(1))
        addvu:u32=(OP_ADD1_MASK>>block_code)&u32(1)
        bLiu:u32=(
          ((OP_BL1_MASK>>block_code)&u32(1))
          |(((OP_BL2_MASK>>block_code)&u32(1))<<u32(1))
        )
        ktu:u32=(
          ((OP_KN3_MASK>>block_code)&u32(1))
          |(((OP_KN4_MASK>>block_code)&u32(1))<<u32(1))
        )
        bKu:u32=(n3&(u32(0)-(ktu&u32(1))))|(n4&(u32(0)-(ktu>>u32(1))))
        nld=((ld[sp]|bit)<<stepu)|addvu|bLiu
        nrd=((rd[sp]|bit)>>stepu)|bKu
      else:
        nld=(ld[sp]|bit)<<u32(1)
        nrd=(rd[sp]|bit)>>u32(1)
      ncol:u32=col[sp]|bit
      nf:u32=bm&~(nld|nrd|ncol)
      if nf==u32(0):
        continue
      if (opcode&u32(8))!=u32(0):
        if (bm&~((nld<<u32(1))|(nrd>>u32(1))|ncol))==u32(0):
          continue

      child_action:u32=(opcode>>u32(4))&u32(3)
      if child_action>=u32(2):
        if child_action==u32(2):
          total+=u64(1)
        else:
          total+=u64(1) if ((nf&~u32(1))!=u32(0)) else u64(0)
        continue
      if child_action==u32(1):
        nf&=~u32(1)
        if nf==u32(0):
          continue
        nld|=u32(1)

      sp+=1
      ld[sp]=nld
      rd[sp]=nrd
      col[sp]=ncol
      avail[sp]=nf
    results[i]=total*u64(w_lo_arr[i])

def launch_kernel_dfs_iter_gpu_static_maxd(
  selected_maxd:int,
  soa:TaskSoA,
  w_arr:List[u64],
  meta_next:List[u8],
  results:List[u64],
  m:int,
  board_mask_gpu:u32,
  n3_gpu:u32,
  n4_gpu:u32,
  grid_size:int,
  block_size:int,
  stride:int=0
)->bool:
  # 328 introduced the SoA split: w_arr (host-side List[u64], built by
  # build_soa_for_range -- UNCHANGED) was split into two densely-packed u32
  # arrays right here, at the GPU dispatch boundary only. That took L2
  # Theoretical Sectors Global Excessive on the w read from about 25000 to
  # zero, verified on the real kernel by the 329 ncu SourceCounters re-run.
  #
  # 351 REMOVES THE HIGH HALF. symmetry() returns only u64(2), u64(4) or
  # u64(8), so every element of w_arr is at most 8 and the high array was
  # identically zero: the three loads of it in each kernel epilogue always
  # returned 0. The parameter is gone from all five kernel signatures and
  # each epilogue now reads a single u32 and widens it. Nothing about
  # w_arr's generation, build_soa_for_range, or the CPU verification path
  # changes -- only this GPU-facing view. The u64 multiply is untouched;
  # folding the exponent into the unused markctrl bits 20-21 so that the
  # multiply degenerates into a shift is 352, kept separate on purpose so
  # that a regression in either step can be attributed to that step.
  #
  # 351 INVARIANT GUARD. The correctness of the removal rests entirely on
  # the claim that symmetry() stays inside 32 bits. The N=21 oracle would
  # catch a violation only as a wrong total, and only for N=21, so check
  # the invariant directly instead of assuming it. One OR pass over w_arr
  # costs well under a millisecond per launch against a ~400s run, and it
  # converts a silent wrong answer into a loud abort. Elements past m are
  # still zero and cannot trip it.
  w_hi_or:u64=u64(0)
  for v in w_arr:
    w_hi_or|=v
  if (w_hi_or>>u64(32))!=u64(0):
    print(f"[whi-error] w_arr high half is nonzero (or_all {int(w_hi_or)}); 351 assumes symmetry() stays within 32 bits")
    return False
  w_lo_arr:List[u32]=[u32(v&u64(0xffffffff)) for v in w_arr]
  if selected_maxd==14:
    kbatch_stride:int=stride if stride>0 else (grid_size*block_size)
    kernel_dfs_iter_gpu_maxd14(
      gpu.raw(soa.ld_arr),gpu.raw(soa.rd_arr),gpu.raw(soa.col_arr),
      gpu.raw(soa.ctrl0_arr),gpu.raw(soa.free_arr),
      gpu.raw(soa.markctrl_arr),gpu.raw(w_lo_arr),gpu.raw(meta_next),gpu.raw(results),
      m,board_mask_gpu,n3_gpu,n4_gpu,kbatch_stride,grid=grid_size,block=block_size
    )
    return True
  if selected_maxd==16:
    # 390: the new maxd16 kernel (replacing the old, stride-less one)
    # now has the same grid-stride K-batching loop as maxd14 (see
    # 390_maxd16_kernel_port_spec.md) and therefore needs the same
    # kbatch_stride argument maxd14 already passes below. Without this,
    # the call would not match the new kernel's signature at all.
    kbatch_stride16:int=stride if stride>0 else (grid_size*block_size)
    kernel_dfs_iter_gpu_maxd16(
      gpu.raw(soa.ld_arr),gpu.raw(soa.rd_arr),gpu.raw(soa.col_arr),
      gpu.raw(soa.ctrl0_arr),gpu.raw(soa.free_arr),
      gpu.raw(soa.markctrl_arr),gpu.raw(w_lo_arr),gpu.raw(meta_next),gpu.raw(results),
      m,board_mask_gpu,n3_gpu,n4_gpu,kbatch_stride16,grid=grid_size,block=block_size
    )
    return True
  if selected_maxd==18:
    kernel_dfs_iter_gpu_maxd18(
      gpu.raw(soa.ld_arr),gpu.raw(soa.rd_arr),gpu.raw(soa.col_arr),
      gpu.raw(soa.ctrl0_arr),gpu.raw(soa.free_arr),
      gpu.raw(soa.markctrl_arr),gpu.raw(w_lo_arr),gpu.raw(meta_next),gpu.raw(results),
      m,board_mask_gpu,n3_gpu,n4_gpu,grid=grid_size,block=block_size
    )
    return True
  if selected_maxd==20:
    kernel_dfs_iter_gpu_maxd20(
      gpu.raw(soa.ld_arr),gpu.raw(soa.rd_arr),gpu.raw(soa.col_arr),
      gpu.raw(soa.ctrl0_arr),gpu.raw(soa.free_arr),
      gpu.raw(soa.markctrl_arr),gpu.raw(w_lo_arr),gpu.raw(meta_next),gpu.raw(results),
      m,board_mask_gpu,n3_gpu,n4_gpu,grid=grid_size,block=block_size
    )
    return True
  if selected_maxd==21:
    kernel_dfs_iter_gpu_maxd21(
      gpu.raw(soa.ld_arr),gpu.raw(soa.rd_arr),gpu.raw(soa.col_arr),
      gpu.raw(soa.ctrl0_arr),gpu.raw(soa.free_arr),
      gpu.raw(soa.markctrl_arr),gpu.raw(w_lo_arr),gpu.raw(meta_next),gpu.raw(results),
      m,board_mask_gpu,n3_gpu,n4_gpu,grid=grid_size,block=block_size
    )
    return True
  return False

def dfs_iter(
  meta:List[Tuple[int,int,int]],blockK:List[int],blockL:List[int],board_mask:int,
  functionid:int,ld:int,rd:int,col:int,row:int,free:int,
  jmark:int,endmark:int,mark1:int,mark2:int
)->u64:
  total:u64=u64(0)

  stack:List[Tuple[int,int,int,int,int,int]]=[(functionid,ld,rd,col,row,free)]

  while stack:
    functionid,ld,rd,col,row,free=stack.pop()

    if not free:
      continue

    next_funcid,funcptn,avail_flag=meta[functionid]
    avail:int=free

    if funcptn==5 and row==endmark:
      if functionid==14:
        total+=u64(1) if (avail>>1) else u64(0)
      else:
        total+=u64(1)
      continue

    step:int=1
    add1:int=0
    row_step:int=row+1

    use_blocks:bool=False
    use_future:bool=(avail_flag==1)

    local_next_funcid:int=functionid

    _blockK:int=0
    _blockL:int=0

    if funcptn in (0,1,2):
      at_mark:bool=(row==mark1) if funcptn in (0,2) else (row==mark2)

      if at_mark and avail:
        step=2 if funcptn in (0,1) else 3
        add1=1 if (funcptn==1 and functionid==20) else 0
        row_step=row+step

        _blockK=blockK[functionid]
        _blockL=blockL[functionid]

        use_blocks=True
        use_future=False
        local_next_funcid=next_funcid

    elif funcptn==3 and row==jmark:
      avail&=~1

      ld|=1

      local_next_funcid=next_funcid

      if not avail:
        continue

    elif funcptn==4 and row==mark1:
      stack.append((next_funcid,ld,rd,col,row,avail))
      continue

    if use_blocks:
      while avail:
        bit:int=avail&-avail
        avail&=avail-1

        nld:int=((ld|bit)<<step)|add1|_blockL
        nrd:int=((rd|bit)>>step)|_blockK
        ncol:int=col|bit

        nf:int=board_mask&~(nld|nrd|ncol)

        if nf:
          stack.append((local_next_funcid,nld,nrd,ncol,row_step,nf))

      continue

    if not use_future:
      while avail:
        bit:int=avail&-avail
        avail&=avail-1

        nld:int=(ld|bit)<<1
        nrd:int=(rd|bit)>>1
        ncol:int=col|bit

        nf:int=board_mask&~(nld|nrd|ncol)

        if nf:
          stack.append((local_next_funcid,nld,nrd,ncol,row_step,nf))

      continue

    if row_step>=endmark:
      while avail:
        bit:int=avail&-avail
        avail&=avail-1

        nld:int=(ld|bit)<<1
        nrd:int=(rd|bit)>>1
        ncol:int=col|bit

        nf:int=board_mask&~(nld|nrd|ncol)

        if nf:
          stack.append((local_next_funcid,nld,nrd,ncol,row_step,nf))

      continue

    while avail:
      bit:int=avail&-avail
      avail&=avail-1

      nld:int=(ld|bit)<<1
      nrd:int=(rd|bit)>>1
      ncol:int=col|bit

      nf:int=board_mask&~(nld|nrd|ncol)

      if not nf:
        continue

      if board_mask&~((nld<<1)|(nrd>>1)|ncol):
        stack.append((local_next_funcid,nld,nrd,ncol,row_step,nf))

  return total

# 241: recursive CPU dfs fallback remains removed. CPU path uses dfs_iter only.

def build_soa_for_range(
    N:int,
    constellations:List[Dict[str,int]],
    off:int,
    m:int,
    soa:TaskSoA,
    w_arr:List[u64]
)->Tuple[TaskSoA,List[u64]]:
    board_mask:int=(1<<N)-1

    small_mask:int=(1<<max(0,N-2))-1

    N1:int=N-1
    N2:int=N-2

    for t in range(m):
        constellation:Dict[str,int]=constellations[off+t]

        jmark:int=0
        mark1:int=0
        mark2:int=0

        start_ijkl:int=constellation["startijkl"]
        start:int=start_ijkl>>20
        ijkl:int=start_ijkl&((1<<20)-1)

        j,k,l=getj(ijkl),getk(ijkl),getl(ijkl)

        ld:int=constellation["ld"]>>1
        rd:int=constellation["rd"]>>1

        col:int=(constellation["col"]>>1)|(~small_mask)

        col&=board_mask

        LD:int=(1<<(N1-j))|(1<<(N1-l))

        ld|=LD>>(N-start)

        if start>k:
            rd|=(1<<(N1-(start-k+1)))

        if j>=2*N-33-start:
            rd|=(1<<(N1-j))<<(N2-start)

        free:int=board_mask&~(ld|rd|col)

        endmark:int=0
        target:int=0

        j_lt_N3:bool=(j<N-3)
        j_eq_N3:bool=(j==N-3)
        j_eq_N2:bool=(j==N-2)

        k_lt_l:bool=(k<l)
        start_lt_k:bool=(start<k)
        start_lt_l:bool=(start<l)

        l_eq_kp1:bool=(l==k+1)
        k_eq_lp1:bool=(k==l+1)

        j_gate:bool=(j>2*N-34-start)

        if j_lt_N3:
            jmark=j+1

            endmark=N2

            if j_gate:
                if k_lt_l:
                    mark1,mark2=k-1,l-1

                    if start_lt_l:
                        if start_lt_k:
                            target:int=0 if (not l_eq_kp1) else 4
                        else:
                            target=1
                    else:
                        target=2
                else:
                    mark1,mark2=l-1,k-1

                    if start_lt_k:
                        if start_lt_l:
                            target=5 if (not k_eq_lp1) else 7
                        else:
                            target=6
                    else:
                        target=2
            else:
                if k_lt_l:
                    mark1,mark2=k-1,l-1
                    target=8 if (not l_eq_kp1) else 9
                else:
                    mark1,mark2=l-1,k-1
                    target=10 if (not k_eq_lp1) else 11

        elif j_eq_N3:
            endmark=N2

            if k_lt_l:
                mark1,mark2=k-1,l-1

                if start_lt_l:
                    if start_lt_k:
                        target=12 if (not l_eq_kp1) else 15
                    else:
                        mark2=l-1
                        target=13
                else:
                    target=14
            else:
                mark1,mark2=l-1,k-1

                if start_lt_k:
                    if start_lt_l:
                        target=16 if (not k_eq_lp1) else 18
                    else:
                        mark2=k-1
                        target=17
                else:
                    target=14

        elif j_eq_N2:
            if k_lt_l:
                endmark=N2
                if start_lt_l:
                    if start_lt_k:
                        mark1=k-1
                        if not l_eq_kp1:
                            mark2=l-1
                            target=19
                        else:
                            target=22
                    else:
                        mark2=l-1
                        target=20
                else:
                    target=21
            else:
                if start_lt_k:
                    if start_lt_l:
                        if k<N2:
                            mark1,endmark=l-1,N2
                            if not k_eq_lp1:
                                mark2=k-1
                                target=23
                            else:
                                target=24
                        else:
                            if l!=(N-3):
                                mark2,endmark=l-1,N-3
                                target=20
                            else:
                                endmark=N-4
                                target=21
                    else:
                        if k!=N2:
                            mark2,endmark=k-1,N2
                            target=25
                        else:
                            endmark=N-3
                            target=21
                else:
                    endmark=N2
                    target=21

        else:
            endmark=N2
            if start>k:
                target=26
            else:
                mark1=k-1
                target=27

        soa.ld_arr[t]=u32(ld)
        soa.rd_arr[t]=u32(rd)
        soa.col_arr[t]=u32(col)
        soa.row_arr[t]=start
        soa.ctrl0_arr[t]=u32(target)|(u32(start)<<u32(5))
        soa.free_arr[t]=u32(free)
        soa.markctrl_arr[t]=(
          u32(jmark&31)
          |(u32(endmark&31)<<u32(5))
          |(u32(mark1&31)<<u32(10))
          |(u32(mark2&31)<<u32(15))
        )
        soa.jmark_arr[t]=jmark
        soa.end_arr[t]=endmark
        soa.mark1_arr[t]=mark1
        soa.mark2_arr[t]=mark2
        soa.funcid_arr[t]=target
        soa.ijkl_arr[t]=ijkl

    @par
    for t in range(m):
        w_arr[t]=symmetry(soa.ijkl_arr[t],N)

    return soa,w_arr

# ===361-INSERT-BEGIN===
# 361: additive, read-only reference-dump for the CUDA C runner port's
# SoA-derivation cross-check (Open Objectives item 6). Reads ALL records
# directly from the raw stream bin (same file/format 337 already
# validated end-to-end: header-less 16-byte LE records ld/rd/col/
# startijkl), runs the UNMODIFIED build_soa_for_range()+symmetry() over
# every record in file order (off=0, m=total_records -- no reorder
# pipeline involved, so this checks the per-record derivation function
# in isolation, matching 361's single-variable scope), and writes a flat
# binary reference dump for byte-for-byte comparison against the new
# 361_soa_derive.c port. Per-record layout is 10 x u32 LE fields:
#   ld_arr[t] rd_arr[t] col_arr[t] row_arr[t] ctrl0_arr[t] free_arr[t]
#   markctrl_arr[t] funcid_arr[t] ijkl_arr[t] w_lo(=u32(w_arr[t]))
# Nothing above this marker differs from 356/360's code region.
# 414: the raw stream bin is scanned STREAM_SCAN_CHUNK records at a time.
# The whole-file read_constellations_bin_range(fname,0,total) of 361 held
# one Dict per record (44M Dicts for N=23 fitted in 30 GB; the 65-110M of
# N=24 would not be safe). Each chunk is built with the same
# build_soa_for_range() over its own TaskSoA and written in order, so the
# output bytes and the u64 checksum are identical to the 361 dump
# (414_validate.sh gates this with sha256 of the N=21/22/23 dumps).
STREAM_SCAN_CHUNK:int=1<<21

def dump_soa_reference_c_port(N:int,fname:str,out_fname:str,gpu_log_level:int=0)->Tuple[int,int]:
  total:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  checksum:u64=u64(0)
  written:int=0
  with open(out_fname,"wb") as f:
    off:int=0
    while off<total:
      constellations:List[Dict[str,int]]=read_constellations_bin_range(fname,off,STREAM_SCAN_CHUNK)
      m:int=len(constellations)
      if m<=0:
        break
      soa:TaskSoA=TaskSoA(m)
      w_arr:List[u64]=[u64(0)]*m
      soa,w_arr=build_soa_for_range(N,constellations,0,m,soa,w_arr)
      for t in range(m):
        fields:List[int]=[
          int(soa.ld_arr[t]),
          int(soa.rd_arr[t]),
          int(soa.col_arr[t]),
          soa.row_arr[t],
          int(soa.ctrl0_arr[t]),
          int(soa.free_arr[t]),
          int(soa.markctrl_arr[t]),
          soa.funcid_arr[t],
          soa.ijkl_arr[t],
          int(w_arr[t]),
        ]
        for v in fields:
          checksum+=u64(v&0xFFFFFFFF)
          b=int_to_le_bytes(v)
          f.write("".join(chr(c) for c in b))
        if gpu_log_level>=2 and off+t<5:
          print(f"[soa-ref-dump][sample] t={off+t} ld={fields[0]} rd={fields[1]} col={fields[2]} row={fields[3]} ctrl0={fields[4]} free={fields[5]} markctrl={fields[6]} funcid={fields[7]} ijkl={fields[8]} w={fields[9]}")
      written+=m
      off+=m
      if gpu_log_level>=1:
        print(f"[soa-ref-dump-progress] N={N} records={written}/{total}")
  return written,int(checksum)
# ===361-INSERT-END===

def auto_sort_mode(N:int)->int:
  if N==20 or N==21:
    return 9
  return 0

# [rev386] validate_chunk_range() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.validate_chunk_range

# [rev386] validate_reordered_count() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.validate_reordered_count

# [rev386] validate_reordered_indices() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.validate_reordered_indices

def popcount_int(x:int)->int:
  c:int=0
  while x:
    x&=x-1
    c+=1
  return c

def exec_solutions(N:int,constellations:List[Dict[str,int]],use_gpu:bool,gpu_block:int=32,gpu_max_blocks:int=484,gpu_log_level:int=0,gpu_sort_mode:int=-1,cross_stripe_safe:bool=CROSS_STRIPE_SAFE_DEFAULT,reorder_only:bool=False,chunk_only:bool=False,debug_chunk_start:int=0,debug_chunk_count:int=1)->None:
  N1:int=N-1
  N2:int=N-2
  board_mask:int=(1<<N)-1

  if gpu_sort_mode < 0:
    gpu_sort_mode = auto_sort_mode(N)

  FUNC_CATEGORY={
    "SQBkBlBjrB":3,"SQBlkBjrB":3,"SQBkBjrB":3,
    "SQd2BkBlB":3,"SQd2BkB":3,"SQd2BlkB":3,
    "SQd1BkBlB":3,"SQd1BlkB":3,"SQd1BkB":3,"SQd0BkB":3,
    "SQBklBjrB":4,"SQd2BklB":4,"SQd1BklB":4,
    "SQBlBjrB":0,"SQBjrB":0,"SQB":0,"SQBlBkBjrB":0,
    "SQBjlBkBlBjrB":0,"SQBjlBklBjrB":0,"SQBjlBlBkBjrB":0,"SQBjlBlkBjrB":0,
    "SQd2BlB":0,"SQd2B":0,"SQd2BlBkB":0,
    "SQd1BlB":0,"SQd1B":0,"SQd1BlBkB":0,"SQd0B":0
  }
  FID={
    "SQBkBlBjrB":0,"SQBlBjrB":1,"SQBjrB":2,"SQB":3,
    "SQBklBjrB":4,"SQBlBkBjrB":5,"SQBkBjrB":6,"SQBlkBjrB":7,
    "SQBjlBkBlBjrB":8,"SQBjlBklBjrB":9,"SQBjlBlBkBjrB":10,"SQBjlBlkBjrB":11,
    "SQd2BkBlB":12,"SQd2BlB":13,"SQd2B":14,"SQd2BklB":15,"SQd2BlBkB":16,
    "SQd2BkB":17,"SQd2BlkB":18,"SQd1BkBlB":19,"SQd1BlB":20,"SQd1B":21,
    "SQd1BklB":22,"SQd1BlBkB":23,"SQd1BlkB":24,"SQd1BkB":25,"SQd0B":26,"SQd0BkB":27
  }

  func_meta=[
    (1,0,0),#  0 SQBkBlBjrB   -> P1, 先読みなし
    (2,1,0),#  1 SQBlBjrB     -> P2, 先読みなし
    (3,3,1),#  2 SQBjrB       -> P4, 先読みあり
    (3,5,1),#  3 SQB          -> P6, 先読みあり
    (2,2,0),#  4 SQBklBjrB    -> P3, 先読みなし
    (6,0,0),#  5 SQBlBkBjrB   -> P1, 先読みなし
    (2,1,0),#  6 SQBkBjrB     -> P2, 先読みなし
    (2,2,0),#  7 SQBlkBjrB    -> P3, 先読みなし
    (0,4,1),#  8 SQBjlBkBlBjrB-> P5, 先読みあり
    (4,4,1),#  9 SQBjlBklBjrB -> P5, 先読みあり
    (5,4,1),# 10 SQBjlBlBkBjrB-> P5, 先読みあり
    (7,4,1),# 11 SQBjlBlkBjrB -> P5, 先読みあり
    (13,0,0),# 12 SQd2BkBlB    -> P1, 先読みなし
    (14,1,0),# 13 SQd2BlB      -> P2, 先読みなし
    (14,5,1),# 14 SQd2B        -> P6, 先読みあり（avail 特例）
    (14,2,0),# 15 SQd2BklB     -> P3, 先読みなし
    (17,0,0),# 16 SQd2BlBkB    -> P1, 先読みなし
    (14,1,0),# 17 SQd2BkB      -> P2, 先読みなし
    (14,2,0),# 18 SQd2BlkB     -> P3, 先読みなし
    (20,0,0),# 19 SQd1BkBlB    -> P1, 先読みなし
    (21,1,0),# 20 SQd1BlB      -> P2, 先読みなし（add1=1 は dfs 内で特別扱い）
    (21,5,1),# 21 SQd1B        -> P6, 先読みあり
    (21,2,0),# 22 SQd1BklB     -> P3, 先読みなし
    (25,0,0),# 23 SQd1BlBkB    -> P1, 先読みなし
    (21,2,0),# 24 SQd1BlkB     -> P3, 先読みなし
    (21,1,0),# 25 SQd1BkB      -> P2, 先読みなし
    (26,5,1),# 26 SQd0B        -> P6, 先読みあり
    (26,0,0),# 27 SQd0BkB      -> P1, 先読みなし
  ]
  F=len(func_meta)
  funcptn_by_fid:List[int]=[0]*F
  for f,(nxt,ptn,aflag) in enumerate(func_meta):
      funcptn_by_fid[f]=ptn
  is_base=[0]*F   # ptn==5
  is_jmark=[0]*F   # ptn==3
  is_mark=[0]*F   # ptn in {0,1,2}

  mark_sel=[0]*F  # 0:none 1:mark1 2:mark2
  mark_step=[1]*F  # 1 or 2 or 3
  mark_add1=[0]*F  # 0/1
  for f,(nxt,ptn,aflag) in enumerate(func_meta):
      if ptn==5:
          is_base[f]=1
      elif ptn==3:
          is_jmark[f]=1
      elif ptn==0 or ptn==1 or ptn==2:
          is_mark[f]=1
          if ptn==1:
              mark_sel[f]=2
              mark_step[f]=2
              if f==20:
                  mark_add1[f]=1
          else:
              mark_sel[f]=1
              mark_step[f]=2 if ptn==0 else 3

  n3=1<<max(0,N-3)   # 念のため負シフト防止
  n4=1<<max(0,N-4)   # N3,N4とは違います
  m=len(constellations)
  BLOCK=gpu_block
  MAX_BLOCKS=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  STEPS=BLOCK*MAX_BLOCKS
  m_all=len(constellations)

  if use_gpu:
    stripe_chunks:bool=(gpu_sort_mode==5 or gpu_sort_mode==6 or gpu_sort_mode==7 or gpu_sort_mode==8 or gpu_sort_mode==9 or gpu_sort_mode==10)
    balanced_stripe:bool=(gpu_sort_mode==7 or gpu_sort_mode==8)
    cross_stripe:bool=(gpu_sort_mode==9 or gpu_sort_mode==10)
    local_sort_mode:int=gpu_sort_mode
    work_constellations:List[Dict[str,int]]=constellations
    if reorder_only and not stripe_chunks:
      print(f"[reorder-only] N={N} sort_mode={gpu_sort_mode} stripe=0 original={m_all} steps={STEPS} ok")
      if m_all>0:
        constellations[0]["solutions"]=0
      return
    if stripe_chunks:
      n_chunks_est:int=(m_all + STEPS - 1)//STEPS
      reordered:List[Dict[str,int]]=[]
      validate_reorder:bool=(cross_stripe_safe or reorder_only)
      reordered_idx:List[int]=[]
      if cross_stripe:
        out_ch:int=0
        while out_ch<n_chunks_est:
          base:int=0
          while base*n_chunks_est<STEPS:
            src_ch:int=0
            while src_ch<n_chunks_est:
              rem:int=(src_ch + out_ch) % n_chunks_est
              within:int=base*n_chunks_est + rem
              if within<STEPS:
                idx:int=src_ch*STEPS+within
                if idx<m_all:
                  reordered.append(constellations[idx])
                  if validate_reorder:
                    reordered_idx.append(idx)
              src_ch+=1
            base+=1
          out_ch+=1
      elif balanced_stripe:
        out_ch:int=0
        while out_ch<n_chunks_est:
          slot:int=0
          while slot<STEPS:
            src_ch:int=slot % n_chunks_est
            base:int=slot // n_chunks_est
            within:int=(out_ch + base*n_chunks_est) % STEPS
            idx:int=src_ch*STEPS+within
            if idx<m_all:
              reordered.append(constellations[idx])
              if validate_reorder:
                reordered_idx.append(idx)
            slot+=1
          out_ch+=1
      else:
        within:int=0
        while within<STEPS:
          ch:int=0
          while ch<n_chunks_est:
            idx:int=ch*STEPS+within
            if idx<m_all:
              reordered.append(constellations[idx])
              if validate_reorder:
                reordered_idx.append(idx)
            ch+=1
          within+=1
      work_constellations=reordered
      if not rev386_validation_helpers.validate_reordered_count("stripe_reorder",m_all,len(work_constellations)):
        return
      if validate_reorder:
        if not rev386_validation_helpers.validate_reordered_indices("stripe_reorder",m_all,reordered_idx):
          return
      if reorder_only:
        print(f"[reorder-only] N={N} sort_mode={gpu_sort_mode} original={m_all} reordered={len(work_constellations)} chunks={n_chunks_est} steps={STEPS} ok")
        if m_all>0:
          constellations[0]["solutions"]=0
        return
      if gpu_sort_mode==5 or gpu_sort_mode==8 or gpu_sort_mode==10:
        local_sort_mode=4
      else:
        local_sort_mode=0
    if gpu_log_level>=1:
      print(f"[gpu-config] N={N} original=1 mixed32=1 hotpath=1 trunk75={BLOCK}x{MAX_BLOCKS} sort_mode={gpu_sort_mode} local_sort={local_sort_mode} stripe={1 if stripe_chunks else 0} balanced={1 if balanced_stripe else 0} cross={1 if cross_stripe else 0} cross_safe={1 if cross_stripe_safe else 0} reorder_only={1 if reorder_only else 0} chunk_only={1 if chunk_only else 0} chunk_start={debug_chunk_start} chunk_count={debug_chunk_count} block={BLOCK} max_blocks={MAX_BLOCKS} steps={STEPS} log_level={gpu_log_level}")
    soa:TaskSoA=TaskSoA(STEPS)
    results:List[u64]=[u64(0)]*STEPS
    gpu_total:int=0
    w_arr:List[u64]=[u64(0)]*STEPS

    sort_soa:TaskSoA=TaskSoA(STEPS)
    sort_w_arr:List[u64]=[u64(0)]*STEPS
    order:List[int]=[0]*STEPS

    meta_next: List[u8] = [ u8(1),u8(2),u8(3),u8(3),u8(2),u8(6),u8(2),u8(2), u8(0),u8(4),u8(5),u8(7),u8(13),u8(14),u8(14),u8(14), u8(17),u8(14),u8(14),u8(20),u8(21),u8(21),u8(21),u8(25), u8(21),u8(21),u8(26),u8(26) ]
    off = 0
    board_mask_gpu:u32=u32(board_mask)
    n3_gpu:u32=u32(1)<<u32(N-3)
    n4_gpu:u32=u32(1)<<u32(N-4)
    chunks:int=0
    executed_chunks:int=0
    if chunk_only:
      if debug_chunk_start<0:
        debug_chunk_start=0
      if debug_chunk_count<=0:
        debug_chunk_count=1
      if gpu_log_level>=1:
        print(f"[chunk-only] mode=7 executes selected chunks only; start={debug_chunk_start} count={debug_chunk_count}")
    while off < m_all:
      m = min(STEPS, m_all - off)
      chunk_index:int=chunks
      chunks+=1
      if chunk_only:
        run_this_chunk:bool=(chunk_index>=debug_chunk_start and chunk_index<debug_chunk_start+debug_chunk_count)
        if not run_this_chunk:
          if gpu_log_level>=2:
            print(f"[gpu-chunk-skip] N={N} chunk={chunk_index} off={off} m={m}")
          off += m
          continue
      executed_chunks+=1
      if cross_stripe_safe:
        if not rev386_validation_helpers.validate_chunk_range("gpu_chunk",off,off+m,m_all):
          return
      if gpu_log_level>=2:
        t0=datetime.now()
      build_soa_for_range(N,work_constellations, off, m,soa,w_arr)
      if gpu_log_level>=2:
        t1=datetime.now()
      use_sorted:bool=(local_sort_mode==1 or local_sort_mode==2 or local_sort_mode==3 or local_sort_mode==4)
      if gpu_log_level>=2:
        ts0=datetime.now()
      if use_sorted:
        nb:int=28
        if local_sort_mode==2:
          nb=6
        if local_sort_mode==3:
          nb=24  # funcptn 6種 x work bucket 4種
        if local_sort_mode==4:
          nb=48  # funcptn 6種 x work bucket 8種
        counts:List[int]=[0]*64
        pos:List[int]=[0]*64
        cur:List[int]=[0]*64
        for i in range(m):
          fid0:int=soa.funcid_arr[i]
          key:int=fid0
          if local_sort_mode==2:
            key=funcptn_by_fid[fid0]
          if local_sort_mode==3:
            ptn:int=funcptn_by_fid[fid0]
            depth:int=soa.end_arr[i]-soa.row_arr[i]
            if depth<0:
              depth=0
            pc:int=popcount_int(int(soa.free_arr[i]))
            wb:int=0
            if pc>=3:
              wb+=1
            if depth>=12:
              wb+=2
            key=ptn*4+wb
          if local_sort_mode==4:
            ptn:int=funcptn_by_fid[fid0]
            depth:int=soa.end_arr[i]-soa.row_arr[i]
            if depth<0:
              depth=0
            pc:int=popcount_int(int(soa.free_arr[i]))
            wb:int=0
            if pc>=2:
              wb+=1
            if pc>=4:
              wb+=2
            if depth>=10:
              wb+=4
            key=ptn*8+wb
          counts[key]+=1
        run:int=0
        for b in range(nb):
          pos[b]=run
          cur[b]=run
          run+=counts[b]
        for i in range(m):
          fid0:int=soa.funcid_arr[i]
          key:int=fid0
          if local_sort_mode==2:
            key=funcptn_by_fid[fid0]
          if local_sort_mode==3:
            ptn:int=funcptn_by_fid[fid0]
            depth:int=soa.end_arr[i]-soa.row_arr[i]
            if depth<0:
              depth=0
            pc:int=popcount_int(int(soa.free_arr[i]))
            wb:int=0
            if pc>=3:
              wb+=1
            if depth>=12:
              wb+=2
            key=ptn*4+wb
          if local_sort_mode==4:
            ptn:int=funcptn_by_fid[fid0]
            depth:int=soa.end_arr[i]-soa.row_arr[i]
            if depth<0:
              depth=0
            pc:int=popcount_int(int(soa.free_arr[i]))
            wb:int=0
            if pc>=2:
              wb+=1
            if pc>=4:
              wb+=2
            if depth>=10:
              wb+=4
            key=ptn*8+wb
          p:int=cur[key]
          order[p]=i
          cur[key]+=1
        for p in range(m):
          q:int=order[p]
          sort_soa.ld_arr[p]=soa.ld_arr[q]
          sort_soa.rd_arr[p]=soa.rd_arr[q]
          sort_soa.col_arr[p]=soa.col_arr[q]
          sort_soa.row_arr[p]=soa.row_arr[q]
          sort_soa.ctrl0_arr[p]=soa.ctrl0_arr[q]
          sort_soa.free_arr[p]=soa.free_arr[q]
          sort_soa.markctrl_arr[p]=soa.markctrl_arr[q]
          sort_soa.funcid_arr[p]=soa.funcid_arr[q]
          sort_soa.ijkl_arr[p]=soa.ijkl_arr[q]
          sort_w_arr[p]=w_arr[q]
      if gpu_log_level>=2:
        ts1=datetime.now()
      GRID = (m + BLOCK - 1) // BLOCK

      if use_sorted:
        required_maxd:int=max_schedule_depth_of_tasks(sort_soa,m,meta_next)
        selected_maxd:int=select_static_maxd(required_maxd)
        if gpu_log_level>=2:
          print(f"[maxd-dispatch] N={N} scope=exec chunk={chunk_index} m={m} required_maxd={required_maxd} selected_MAXD={selected_maxd} schedule_words={packed_schedule_words_for_maxd(selected_maxd)} stack_bytes_per_thread={packed_stack_bytes_per_thread(selected_maxd)} capacity_check=OK")
        if not launch_kernel_dfs_iter_gpu_static_maxd(selected_maxd,sort_soa,sort_w_arr,meta_next,results,m,board_mask_gpu,n3_gpu,n4_gpu,GRID,BLOCK):
          print(f"[maxd-error] unsupported required_maxd={required_maxd}; supported maximum is 21")
          return
      else:
        required_maxd:int=max_schedule_depth_of_tasks(soa,m,meta_next)
        selected_maxd:int=select_static_maxd(required_maxd)
        if gpu_log_level>=2:
          print(f"[maxd-dispatch] N={N} scope=exec chunk={chunk_index} m={m} required_maxd={required_maxd} selected_MAXD={selected_maxd} schedule_words={packed_schedule_words_for_maxd(selected_maxd)} stack_bytes_per_thread={packed_stack_bytes_per_thread(selected_maxd)} capacity_check=OK")
        if not launch_kernel_dfs_iter_gpu_static_maxd(selected_maxd,soa,w_arr,meta_next,results,m,board_mask_gpu,n3_gpu,n4_gpu,GRID,BLOCK):
          print(f"[maxd-error] unsupported required_maxd={required_maxd}; supported maximum is 21")
          return

      if gpu_log_level>=2:
        t2=datetime.now()
      chunk_total:int=0
      for i in range(m):
        chunk_total += int(results[i])
      gpu_total += chunk_total
      if gpu_log_level>=2:
        t3=datetime.now()
        print(f"[gpu-chunk] N={N} chunk={chunk_index} off={off} m={m} grid={GRID} sort={gpu_sort_mode}/{local_sort_mode} build={str(t1-t0)[:-3]} sort_time={str(ts1-ts0)[:-3]} kernel={str(t2-ts1)[:-3]} sum={str(t3-t2)[:-3]} partial_total={chunk_total}")
      off += m

    if m_all>0:
      constellations[0]["solutions"] = gpu_total
    if gpu_log_level>=1:
      print(f"[gpu-summary] N={N} constellations={m_all} chunks={chunks} executed_chunks={executed_chunks} direct_total=1 stripe={1 if stripe_chunks else 0} balanced={1 if balanced_stripe else 0} cross={1 if cross_stripe else 0} cross_safe={1 if cross_stripe_safe else 0} chunk_only={1 if chunk_only else 0}")
    return
  else:
    soa:TaskSoA = TaskSoA(m_all)
    results: List[u64] = [u64(0)] * m_all
    w_arr: List[u64] = [u64(0)] * m_all

    size=max(FID.values())+1
    blockK_by_funcid=[0]*size
    blockL_by_funcid=[0,1,0,0,1,1,0,2,0,0,0,0,0,1,0,1,1,0,2,0,0,0,1,1,2,0,0,0]
    for fn,cat in FUNC_CATEGORY.items():# FUNC_CATEGORY: {関数名: 3 or 4 or 0}
      fid=FID[fn]
      blockK_by_funcid[fid]=n3 if cat==3 else (n4 if cat==4 else 0)

    m_all = len(constellations) # CPUは全件を1回で SoA + w_arr を作る（これがないと壊れる）
    if m_all == 0:
      return
    soa, w_arr = build_soa_for_range(N,constellations, 0, m_all, soa, w_arr)
    results:List[u64] = [u64(0)] * m_all
    @par
    for i in range(m_all):
      cnt:u64 = dfs_iter(
          func_meta,
          blockK_by_funcid,blockL_by_funcid,
          board_mask,
          soa.funcid_arr[i],
          int(soa.ld_arr[i]), int(soa.rd_arr[i]), int(soa.col_arr[i]),
          soa.row_arr[i],int(soa.free_arr[i]),
          soa.jmark_arr[i], soa.end_arr[i],
          soa.mark1_arr[i], soa.mark2_arr[i])
      results[i]=cnt*w_arr[i]
  out = results
  for i, constellation in enumerate(constellations):
    constellation["solutions"] = int(out[i])

def mix64(x:u64)->u64:
  x=(x^(x>>u64(30)))*u64(0xBF58476D1CE4E5B9)
  x=(x^(x>>u64(27)))*u64(0x94D049BB133111EB)
  x^=(x>>u64(31))
  return x

def gen_list(cnt:int,seed:u64)->List[u64]:
  out:List[u64]=[]
  s:u64=seed
  for _ in range(cnt):
    s=s+u64(0x9E3779B97F4A7C15)
    out.append(mix64(s))
  return out

def init_zobrist(N:int,zobrist_hash_tables: Dict[int, Dict[str, List[u64]]])->Dict[str,List[u64]]:
  if N in zobrist_hash_tables:
    return zobrist_hash_tables[N]
  base_seed:u64=(u64(0xC0D0_0000_0000_0000)^(u64(N)<<u64(32)))
  tbl:Dict[str,List[u64]]={
    'ld':gen_list(N,base_seed^u64(0x01)),
    'rd':gen_list(N,base_seed^u64(0x02)),
    'col':gen_list(N,base_seed^u64(0x03)),
    'LD':gen_list(N,base_seed^u64(0x04)),
    'RD':gen_list(N,base_seed^u64(0x05)),
    'row':gen_list(N,base_seed^u64(0x06)),
    'queens':gen_list(N,base_seed^u64(0x07)),
    'k':gen_list(N,base_seed^u64(0x08)),
    'l':gen_list(N,base_seed^u64(0x09)),
  }
  zobrist_hash_tables[N]=tbl
  return tbl

def zobrist_hash(N:int, ld: int, rd: int, col: int, row: int, queens: int, k: int, l: int, LD: int, RD: int,zobrist_hash_tables:Dict[int, Dict[str, List[u64]]]) -> u64:
  tbl: Dict[str, List[u64]] = init_zobrist(N,zobrist_hash_tables)

  ld_tbl  = tbl["ld"]    # List[u64]
  rd_tbl  = tbl["rd"]    # List[u64]
  col_tbl = tbl["col"]   # List[u64]
  LD_tbl  = tbl["LD"]    # List[u64]
  RD_tbl  = tbl["RD"]    # List[u64]
  row_tbl = tbl["row"]   # List[u64]
  q_tbl   = tbl["queens"]# List[u64]
  k_tbl   = tbl["k"]     # List[u64]
  l_tbl   = tbl["l"]     # List[u64]

  mask: u64 = (u64(1) << u64(N)) - u64(1)

  ld64: u64  = u64(ld)  & mask
  rd64: u64  = u64(rd)  & mask
  col64: u64 = u64(col) & mask
  LD64: u64  = u64(LD)  & mask
  RD64: u64  = u64(RD)  & mask

  h: u64 = u64(0)

  m: u64 = ld64
  i: int = 0
  while i < N:
    if (m & u64(1)) != u64(0):
      h ^= u64(ld_tbl[i])
    m >>= u64(1)
    i += 1

  m = rd64; i = 0
  while i < N:
    if (m & u64(1)) != u64(0):
      h ^= u64(rd_tbl[i])
    m >>= u64(1)
    i += 1

  m = col64; i = 0
  while i < N:
    if (m & u64(1)) != u64(0):
      h ^= u64(col_tbl[i])
    m >>= u64(1)
    i += 1

  m = LD64; i = 0
  while i < N:
    if (m & u64(1)) != u64(0):
      h ^= u64(LD_tbl[i])
    m >>= u64(1)
    i += 1

  m = RD64; i = 0
  while i < N:
    if (m & u64(1)) != u64(0):
      h ^= u64(RD_tbl[i])
    m >>= u64(1)
    i += 1

  if 0 <= row < N:
    h ^= u64(row_tbl[row])
  if 0 <= queens < N:
    h ^= u64(q_tbl[queens])
  if 0 <= k < N:
    h ^= u64(k_tbl[k])
  if 0 <= l < N:
    h ^= u64(l_tbl[l])

  return h

def to_ijkl(i:int,j:int,k:int,l:int)->int:return (i<<15)+(j<<10)+(k<<5)+l
def mirvert(ijkl:int,N:int)->int:return to_ijkl(N-1-geti(ijkl),N-1-getj(ijkl),getl(ijkl),getk(ijkl))
def ffmin(a:int,b:int)->int:return min(a,b)
def geti(ijkl:int)->int:return (ijkl>>15)&0x1F
def getj(ijkl:int)->int:return (ijkl>>10)&0x1F
def getk(ijkl:int)->int:return (ijkl>>5)&0x1F
def getl(ijkl:int)->int:return ijkl&0x1F

def rot90(ijkl:int,N:int)->int:return ((N-1-getk(ijkl))<<15)+((N-1-getl(ijkl))<<10)+(getj(ijkl)<<5)+geti(ijkl)
def symmetry(ijkl:int,N:int)->u64:return u64(2) if symmetry90(ijkl,N) else u64(4) if geti(ijkl)==N-1-getj(ijkl) and getk(ijkl)==N-1-getl(ijkl) else u64(8)
def symmetry90(ijkl:int,N:int)->bool:return ((geti(ijkl)<<15)+(getj(ijkl)<<10)+(getk(ijkl)<<5)+getl(ijkl))==(((N-1-getk(ijkl))<<15)+((N-1-getl(ijkl))<<10)+(getj(ijkl)<<5)+geti(ijkl))

def check_rotations(ijkl_list:Set[int],i:int,j:int,k:int,l:int,N:int)->bool:
  return any(rot in ijkl_list for rot in [((N-1-k)<<15)+((N-1-l)<<10)+(j<<5)+i,((N-1-j)<<15)+((N-1-i)<<10)+((N-1-l)<<5)+(N-1-k),(l<<15)+(k<<10)+((N-1-i)<<5)+(N-1-j)])

jasmin_cache_global:Dict[Tuple[int,int],int]={}

def get_jasmin(N:int,c:int)->int:
  key=(c,N)
  if key in jasmin_cache_global:
    return jasmin_cache_global[key]
  result=jasmin(c,N)
  jasmin_cache_global[key]=result
  return result

def jasmin(ijkl:int,N:int)->int:
  arg=0
  min_val=ffmin(getj(ijkl),N-1-getj(ijkl))
  if ffmin(geti(ijkl),N-1-geti(ijkl))<min_val:
    arg=2
    min_val=ffmin(geti(ijkl),N-1-geti(ijkl))
  if ffmin(getk(ijkl),N-1-getk(ijkl))<min_val:
    arg=3
    min_val=ffmin(getk(ijkl),N-1-getk(ijkl))
  if ffmin(getl(ijkl),N-1-getl(ijkl))<min_val:
    arg=1
    min_val=ffmin(getl(ijkl),N-1-getl(ijkl))
  _rot90=rot90
  for _ in range(arg):
    ijkl=_rot90(ijkl,N)
  if getj(ijkl)<N-1-getj(ijkl):
    ijkl=mirvert(ijkl,N)
  return ijkl

def set_pre_queens_cached(
  N:int,
  ijkl_list:Set[int],
  subconst_cache:set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],
  ld:int, rd:int, col:int,
  k:int, l:int,
  row:int, queens:int,
  LD:int, RD:int,
  counter:List[int],
  constellations:List[Dict[str,int]],
  preset_queens:int,
  visited:Set[int],
  constellation_signatures:Set[Tuple[int,int,int,int,int,int]],
  zobrist_hash_tables: Dict[int, Dict[str, List[u64]]]
)->Tuple[Set[int], Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]], List[Dict[str,int]], int]:
  if preset_queens>=7:
    ijkl_list, subconst_cache, constellations, preset_queens = set_pre_queens(
      N, ijkl_list, subconst_cache,
      ld, rd, col,
      k, l,
      row, queens,
      LD, RD,
      counter, constellations, preset_queens,
      visited, constellation_signatures,
      zobrist_hash_tables
    )
    return ijkl_list, subconst_cache, constellations, preset_queens

  key:Tuple[int,int,int,int,int,int,int,int,int,int,int] = (
    ld, rd, col, k, l, row, queens, LD, RD, N, preset_queens
  )

  if key in subconst_cache:
    return ijkl_list, subconst_cache, constellations, preset_queens

  subconst_cache.add(key)

  ijkl_list, subconst_cache, constellations, preset_queens = set_pre_queens(
    N, ijkl_list, subconst_cache,
    ld, rd, col,
    k, l,
    row, queens,
    LD, RD,
    counter, constellations, preset_queens,
    visited, constellation_signatures,
    zobrist_hash_tables
  )
  return ijkl_list, subconst_cache, constellations, preset_queens

use_visited_prune:bool=False
def set_pre_queens(N:int,ijkl_list:Set[int],subconst_cache:Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],ld:int,rd:int,col:int,k:int,l:int,row:int,queens:int,LD:int,RD:int,counter:list,constellations:List[Dict[str,int]],preset_queens:int,visited:Set[int],constellation_signatures:Set[Tuple[int,int,int,int,int,int]],zobrist_hash_tables: Dict[int, Dict[str, List[u64]]])->Tuple[Set[int], Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]], List[Dict[str,int]], int]:
  board_mask= (1<<N)-1
  if use_visited_prune:
    h: int = int(zobrist_hash(N,ld & board_mask, rd & board_mask, col & board_mask, row, queens, k, l, LD & board_mask, RD & board_mask,zobrist_hash_tables))
    if h in visited:
      return ijkl_list, subconst_cache, constellations, preset_queens
    visited.add(h)

  if row==k or row==l:
    ijkl_list, subconst_cache, constellations, preset_queens = set_pre_queens_cached(N,ijkl_list,subconst_cache,ld<<1,rd>>1,col,k,l,row+1,queens,LD,RD,counter,constellations,preset_queens,visited,constellation_signatures,zobrist_hash_tables)
    return ijkl_list, subconst_cache, constellations, preset_queens
  if queens == preset_queens:
    if (not DISABLE_CONSTELLATION_SIGNATURE_PRUNE) and preset_queens <= 5:
      sig = (ld, rd, col, k, l, row)    # これが signature (tuple)
      if sig in constellation_signatures:
        return ijkl_list, subconst_cache, constellations, preset_queens
      constellation_signatures.add(sig)
    constellation={"ld":ld,"rd":rd,"col":col,"startijkl":row<<20,"solutions":0}
    constellations.append(constellation) #星座データ追加
    counter[0]+=1
    return ijkl_list, subconst_cache, constellations, preset_queens
  free=~(ld|rd|col|(LD>>(N-1-row))|(RD<<(N-1-row)))&board_mask
  while free:
    bit:int=free&-free
    free&=free-1
    ijkl_list, subconst_cache, constellations, preset_queens = set_pre_queens_cached(N,ijkl_list,subconst_cache,(ld|bit)<<1,(rd|bit)>>1,col|bit,k,l,row+1,queens+1,LD,RD,counter,constellations,preset_queens,visited,constellation_signatures,zobrist_hash_tables)

  return ijkl_list, subconst_cache, constellations, preset_queens

# 469: the preset count of ONE start constellation.
# build_soa_for_range() puts the last-row queen's (queen j's) second diagonal into rd only when it fits a signed 32-bit word:
# j >= 2*N-33-start (start = the first free row of a record). Below that it hands the record to the functions 8 .. 11
# (SQBjl...), and those, as they stand in this file and in every kernel made from it, never set that diagonal: such a record
# counts boards that queen j attacks (N = 26, measured against a plain row-by-row count: 740,521,988 for 313,328,936).
# No record of N <= 25 takes that branch (j >= (N-1)/2 after jasmin, and start >= preset_queens - 3), so nothing so far is
# touched by it; N = 26 with 7 preset queens is the first: 43,036 records of 10 start constellations (j = 13 or 14).
# The cure here keeps every record out of the branch: start >= preset - 3, so a start constellation with
# preset >= 2*N-30-j has start >= 2*N-33-j for all its records. Those start constellations get one or two more preset
# queens (N = 26: j = 14 -> 8, j = 13 -> 9); every other one keeps preset_queens, and for N <= 25 nothing changes at all.
def preset_queens_for_sc(N:int,j:int,preset_queens:int)->int:
  need:int=2*N-30-j
  if j<N-3 and need>preset_queens:
    return need
  return preset_queens

def gen_constellations(
  N:int,
  ijkl_list:Set[int],
  subconst_cache:Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],
  constellations:List[Dict[str,int]],
  preset_queens:int
)->Tuple[
  Set[int],
  Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],
  List[Dict[str,int]],
  int
]:
  halfN = (N + 1) // 2        # N の半分（切り上げ）。開始星座生成の範囲を絞るために使う
  N1:int = N - 1              # 最終列 index
  N2:int = N - 2

  subconst_cache.clear()

  constellation_signatures: Set[Tuple[int,int,int,int,int,int]] = set()

  if N % 2 == 1:
    center = N // 2
    ijkl_list.update(
      to_ijkl(i, j, center, l)
      for l in range(center + 1, N1)
      for i in range(center + 1, N1)
      if i != (N1) - l
      for j in range(N - center - 2, 0, -1)
      if j != i and j != l
      if not check_rotations(ijkl_list, i, j, center, l, N)
    )

  ijkl_list.update(
    to_ijkl(i, j, k, l)
    for k in range(1, halfN)
    for l in range(k + 1, N1)
    for i in range(k + 1, N1)
    if i != (N1) - l
    for j in range(N - k - 2, 0, -1)
    if j != i and j != l
    if not check_rotations(ijkl_list, i, j, k, l, N)
  )

  ijkl_list.update({to_ijkl(0, j, 0, l) for j in range(1, N2) for l in range(j + 1, N1)})

  ijkl_list = {get_jasmin(N, c) for c in ijkl_list}

  L = 1 << (N1)

  for sc in ijkl_list:
    subconst_cache.clear()

    constellation_signatures = set()

    i, j, k, l = geti(sc), getj(sc), getk(sc), getl(sc)

    Lj = L >> j
    Li = L >> i
    Ll = L >> l

    ld = (((L >> (i - 1)) if i > 0 else 0) | (1 << (N - k)))
    rd = ((L >> (i + 1)) | (1 << (l - 1)))
    col = (1 | L | Li | Lj)

    LD = (Lj | Ll)
    RD = (Lj | (1 << k))

    counter: List[int] = [0]     # set_pre_queens 側が増やす
    visited: Set[int] = set()    # 枝刈り用 visited（hash を入れる設計）

    zobrist_hash_tables: Dict[int, Dict[str, List[u64]]] = {}

    pq_sc:int = preset_queens_for_sc(N, j, preset_queens)   # 469
    ijkl_list, subconst_cache, constellations, pq_ret = set_pre_queens_cached(
      N, ijkl_list, subconst_cache,
      ld, rd, col,
      k, l,
      1,
      3 if j == N1 else 4,
      LD, RD,
      counter, constellations, pq_sc,
      visited, constellation_signatures,
      zobrist_hash_tables
    )

    base = to_ijkl(i, j, k, l)

    for a in range(counter[0]):
      constellations[-1 - a]["startijkl"] |= base

  return ijkl_list, subconst_cache, constellations, preset_queens

def read_uint32_le(b:str)->int:
  return (ord(b[0])&0xFF)|((ord(b[1])&0xFF)<<8)|((ord(b[2])&0xFF)<<16)|((ord(b[3])&0xFF)<<24)

def int_to_le_bytes(x:int)->List[int]:
  return [(x>>(8*i))&0xFF for i in range(4)]

# [rev386] file_exists() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.file_exists

# [rev386] validate_bin_file() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.validate_bin_file

# [rev386] count_constellations_bin_records() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.count_constellations_bin_records

# [rev386] read_stream_done_count() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.read_stream_done_count

# [rev386] write_stream_done_count() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.write_stream_done_count

def truncate_constellations_bin(fname:str)->None:
  with open(fname,"wb") as f:
    pass
  rev386_validation_helpers.write_stream_done_count(fname+".done",0)

def append_constellations_bin(fname:str,constellations:List[Dict[str,int]])->None:
  with open(fname,"ab") as f:
    for d in constellations:
      for key in ["ld","rd","col","startijkl"]:
        b=int_to_le_bytes(d[key])
        f.write("".join(chr(c) for c in b))

def gen_constellations_stream_to_bin(
  N:int,
  ijkl_list:Set[int],
  subconst_cache:Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],
  fname:str,
  preset_queens:int,
  gpu_log_level:int=0
)->Tuple[Set[int],Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],int,int]:

  halfN:int=(N+1)//2
  N1:int=N-1
  N2:int=N-2
  subconst_cache.clear()

  constellation_signatures:Set[Tuple[int,int,int,int,int,int]]=set()

  if N%2==1:
    center:int=N//2
    ijkl_list.update(
      to_ijkl(i,j,center,l)
      for l in range(center+1,N1)
      for i in range(center+1,N1)
      if i!=(N1)-l
      for j in range(N-center-2,0,-1)
      if j!=i and j!=l
      if not check_rotations(ijkl_list,i,j,center,l,N)
    )

  ijkl_list.update(
    to_ijkl(i,j,k,l)
    for k in range(1,halfN)
    for l in range(k+1,N1)
    for i in range(k+1,N1)
    if i!=(N1)-l
    for j in range(N-k-2,0,-1)
    if j!=i and j!=l
    if not check_rotations(ijkl_list,i,j,k,l,N)
  )

  ijkl_list.update({to_ijkl(0,j,0,l) for j in range(1,N2) for l in range(j+1,N1)})
  ijkl_list={get_jasmin(N,c) for c in ijkl_list}

  L:int=1<<(N1)
  total_count:int=0
  sc_index:int=0
  truncate_constellations_bin(fname)

  for sc in ijkl_list:
    subconst_cache.clear()
    constellation_signatures=set()

    i,j,k,l=geti(sc),getj(sc),getk(sc),getl(sc)
    Lj:int=L>>j
    Li:int=L>>i
    Ll:int=L>>l

    ld:int=(((L>>(i-1)) if i>0 else 0)|(1<<(N-k)))
    rd:int=((L>>(i+1))|(1<<(l-1)))
    col:int=(1|L|Li|Lj)
    LD:int=(Lj|Ll)
    RD:int=(Lj|(1<<k))

    counter:List[int]=[0]
    visited:Set[int]=set()
    zobrist_hash_tables:Dict[int,Dict[str,List[u64]]]={}
    sc_constellations:List[Dict[str,int]]=[]

    pq_sc:int=preset_queens_for_sc(N,j,preset_queens)   # 469
    ijkl_list,subconst_cache,sc_constellations,pq_ret=set_pre_queens_cached(
      N,ijkl_list,subconst_cache,
      ld,rd,col,
      k,l,
      1,
      3 if j==N1 else 4,
      LD,RD,
      counter,sc_constellations,pq_sc,
      visited,constellation_signatures,
      zobrist_hash_tables
    )

    base:int=to_ijkl(i,j,k,l)
    for a in range(counter[0]):
      sc_constellations[-1-a]["startijkl"]|=base

    if counter[0]>0:
      append_constellations_bin(fname,sc_constellations)
      total_count+=counter[0]

    if gpu_log_level>=2:
      print(f"[stream-build-sc] N={N} sc_index={sc_index} added={counter[0]} total={total_count}")

    sc_index+=1

  rev386_validation_helpers.write_stream_done_count(fname+".done",total_count)
  if gpu_log_level>=1:
    print(f"[stream-build-summary] N={N} preset_queens={preset_queens} sc={sc_index} records={total_count} bin={fname}")

  return ijkl_list,subconst_cache,total_count,preset_queens

def ensure_constellations_bin_stream(N:int,ijkl_list:Set[int],subconst_cache:Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],preset_queens:int,gpu_log_level:int=0)->Tuple[Set[int],Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]],int,int,str]:
  fname:str=f"constellations_N{N}_{preset_queens}.bin"
  records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  done_count:int=rev386_validation_helpers.read_stream_done_count(fname+".done")
  if records>0 and done_count==records:
    if gpu_log_level>=1:
      print(f"[stream-cache-hit] N={N} preset_queens={preset_queens} records={records} bin={fname}")
    return ijkl_list,subconst_cache,records,preset_queens,fname

  if rev386_validation_helpers.file_exists(fname):
    print(f"[stream-cache-warning] invalid/incomplete bin cache: {fname}; records={records} done={done_count}; rebuilding")
  else:
    if gpu_log_level>=1:
      print(f"[stream-cache-miss] N={N} preset_queens={preset_queens} bin={fname}; building")

  ijkl_list,subconst_cache,records,preset_queens=gen_constellations_stream_to_bin(N,ijkl_list,subconst_cache,fname,preset_queens,gpu_log_level)
  return ijkl_list,subconst_cache,records,preset_queens,fname

def stream_elapsed_text_to_ms(elapsed_text:str)->int:
  s:str=elapsed_text
  days:int=0
  day_parts=s.split(",")
  if len(day_parts)>1:
    day_tokens=day_parts[0].strip().split()
    if len(day_tokens)>0:
      days=int(day_tokens[0])
    s=day_parts[1].strip()

  hms=s.split(":")
  if len(hms)<3:
    return 0
  hours:int=int(hms[0])
  minutes:int=int(hms[1])
  sec_ms=hms[2].split(".")
  seconds:int=int(sec_ms[0])
  millis:int=0
  if len(sec_ms)>1:
    ms_str:str=sec_ms[1]
    if len(ms_str)==1:
      millis=int(ms_str)*100
    elif len(ms_str)==2:
      millis=int(ms_str)*10
    elif len(ms_str)>=3:
      millis=int(ms_str[0:3])
  return (((days*24+hours)*60+minutes)*60+seconds)*1000+millis

def format_ratio_3(num:int,den:int)->str:
  if den<=0:
    return "0.000"
  scaled:int=(num*1000)//den
  whole:int=scaled//1000
  frac:int=scaled%1000
  frac_s:str=str(frac)
  if frac<10:
    frac_s="00"+frac_s
  elif frac<100:
    frac_s="0"+frac_s
  return str(whole)+"."+frac_s

# 241: these helpers are used by the kept broadmarktail/split145
# cache-generation path. They are not removed diagnostics; removing them breaks
# mode28/29/30/31 and bare -g cache-miss builds.
def stream_funcid_reorder_risk_suffix(stats:List[int],m:int)->str:
  risky_a:int=stats[18+19]+stats[18+22]+stats[18+23]+stats[18+24]
  risky_b:int=stats[18+26]+stats[18+27]
  risky_c:int=stats[18+20]+stats[18+21]
  good:int=stats[18+0]+stats[18+4]+stats[18+5]+stats[18+12]+stats[18+16]+stats[18+17]+stats[18+18]
  other:int=m-risky_a-risky_b-risky_c-good
  if other<0:
    other=0
  s:str=""
  s+=f"\t{risky_a}\t{format_ratio_3(risky_a,m)}"
  s+=f"\t{risky_b}\t{format_ratio_3(risky_b,m)}"
  s+=f"\t{risky_c}\t{format_ratio_3(risky_c,m)}"
  s+=f"\t{good}\t{format_ratio_3(good,m)}"
  s+=f"\t{other}\t{format_ratio_3(other,m)}"
  return s

def funcid_reorder_make_quotas(rem_counts:List[int],total_remaining:int,m_target:int)->List[int]:
  quotas:List[int]=[0]*5
  if total_remaining<=0 or m_target<=0:
    return quotas

  g:int=0
  quota_sum:int=0
  while g<5:
    q:int=(rem_counts[g]*m_target)//total_remaining
    if q>rem_counts[g]:
      q=rem_counts[g]
    quotas[g]=q
    quota_sum+=q
    g+=1

  while quota_sum<m_target:
    best:int=-1
    best_room:int=-1
    g=0
    while g<5:
      room:int=rem_counts[g]-quotas[g]
      if room>best_room:
        best_room=room
        best=g
      g+=1
    if best<0 or best_room<=0:
      break
    quotas[best]+=1
    quota_sum+=1

  return quotas

def interleave_funcid_reorder_parts(part_b:List[Dict[str,int]],part_a:List[Dict[str,int]],part_c:List[Dict[str,int]],part_g:List[Dict[str,int]],part_o:List[Dict[str,int]],m_target:int)->List[Dict[str,int]]:
  out:List[Dict[str,int]]=[]
  ib:int=0
  ia:int=0
  ic:int=0
  ig:int=0
  io:int=0
  while len(out)<m_target:
    progressed:bool=False
    if ib<len(part_b):
      out.append(part_b[ib])
      ib+=1
      progressed=True
    if ig<len(part_g):
      out.append(part_g[ig])
      ig+=1
      progressed=True
    if ia<len(part_a):
      out.append(part_a[ia])
      ia+=1
      progressed=True
    if io<len(part_o):
      out.append(part_o[io])
      io+=1
      progressed=True
    if ic<len(part_c):
      out.append(part_c[ic])
      ic+=1
      progressed=True
    if not progressed:
      break
  return out

def stream_measure2_progress_header()->str:
  h:str="N\tpreset\tchunk\toff\tm\tblock\tmax_blocks\tsteps\tsort_mode\telapsed\telapsed_ms\tchunk_total\tgpu_total\tdone_records\ttotal_records\tremaining_records"
  h+="\tfree_popcount_sum\tfree_popcount_avg\tfree_popcount_min\tfree_popcount_max"
  h+="\trow_sum\trow_avg\trow_min\trow_max"
  h+="\tend_sum\tend_avg\tend_min\tend_max"
  h+="\tdepth_sum\tdepth_avg\tdepth_min\tdepth_max"
  h+="\tscore_sum\tscore_avg\tscore_min\tscore_max"
  h+="\tw2_count\tw4_count\tw8_count"
  fid:int=0
  while fid<28:
    h+=f"\tfuncid_{fid}_count"
    fid+=1
  h+="\n"
  return h

def stream_measure2_stats_suffix(stats:List[int],m:int)->str:
  s:str=""
  s+=f"\t{stats[0]}\t{format_ratio_3(stats[0],m)}\t{stats[1]}\t{stats[2]}"
  s+=f"\t{stats[3]}\t{format_ratio_3(stats[3],m)}\t{stats[4]}\t{stats[5]}"
  s+=f"\t{stats[6]}\t{format_ratio_3(stats[6],m)}\t{stats[7]}\t{stats[8]}"
  s+=f"\t{stats[9]}\t{format_ratio_3(stats[9],m)}\t{stats[10]}\t{stats[11]}"
  s+=f"\t{stats[12]}\t{format_ratio_3(stats[12],m)}\t{stats[13]}\t{stats[14]}"
  s+=f"\t{stats[15]}\t{stats[16]}\t{stats[17]}"
  fid:int=0
  while fid<28:
    s+=f"\t{stats[18+fid]}"
    fid+=1
  return s

def analyze_stream_chunk_input_stats(N:int,chunk_constellations:List[Dict[str,int]])->List[int]:
  m:int=len(chunk_constellations)
  stats:List[int]=[0]*46
  if m<=0:
    return stats

  stats[1]=999999999
  stats[4]=999999999
  stats[7]=999999999
  stats[10]=999999999
  stats[13]=999999999

  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)

  i:int=0
  while i<m:
    pc:int=popcount_int(int(soa.free_arr[i]))
    rowv:int=soa.row_arr[i]
    endv:int=soa.end_arr[i]
    depth:int=endv-rowv
    if depth<0:
      depth=0
    score:int=pc*depth

    stats[0]+=pc
    if pc<stats[1]:
      stats[1]=pc
    if pc>stats[2]:
      stats[2]=pc

    stats[3]+=rowv
    if rowv<stats[4]:
      stats[4]=rowv
    if rowv>stats[5]:
      stats[5]=rowv

    stats[6]+=endv
    if endv<stats[7]:
      stats[7]=endv
    if endv>stats[8]:
      stats[8]=endv

    stats[9]+=depth
    if depth<stats[10]:
      stats[10]=depth
    if depth>stats[11]:
      stats[11]=depth

    stats[12]+=score
    if score<stats[13]:
      stats[13]=score
    if score>stats[14]:
      stats[14]=score

    w:int=int(w_arr[i])
    if w==2:
      stats[15]+=1
    elif w==4:
      stats[16]+=1
    elif w==8:
      stats[17]+=1

    fid:int=soa.funcid_arr[i]
    if fid>=0 and fid<28:
      stats[18+fid]+=1

    i+=1

  return stats

def append_stream_progress(progress_fname:str,N:int,preset_queens:int,chunk_index:int,off:int,m:int,BLOCK:int,MAX_BLOCKS:int,STEPS:int,gpu_sort_mode:int,elapsed_text:str,elapsed_ms:int,chunk_total:int,gpu_total:int,total_records:int,stats:List[int])->None:
  done_records:int=off+m
  remaining_records:int=total_records-done_records
  if remaining_records<0:
    remaining_records=0
  with open(progress_fname,"a") as f:
    f.write(f"{N}\t{preset_queens}\t{chunk_index}\t{off}\t{m}\t{BLOCK}\t{MAX_BLOCKS}\t{STEPS}\t{gpu_sort_mode}\t{elapsed_text}\t{elapsed_ms}\t{chunk_total}\t{gpu_total}\t{done_records}\t{total_records}\t{remaining_records}")
    f.write(stream_measure2_stats_suffix(stats,m))
    f.write("\n")

def funcid_reorder_bucket(fid:int)->int:
  if fid==26 or fid==27:
    return 0
  if fid==19 or fid==22 or fid==23 or fid==24:
    return 1
  if fid==20 or fid==21:
    return 2
  if fid==0 or fid==4 or fid==5 or fid==12 or fid==16 or fid==17 or fid==18:
    return 3
  return 4

def funcid_reorder_bucket_label(g:int)->str:
  if g==0:
    return "B"
  if g==1:
    return "A"
  if g==2:
    return "C"
  if g==3:
    return "G"
  return "O"

def truncate_plain_bin(fname:str)->None:
  with open(fname,"wb") as f:
    pass

def stream_funcid_reorder_progress_header()->str:
  h:str=stream_measure2_progress_header().strip()
  h+="\trisky_a_count\trisky_a_ratio"
  h+="\trisky_b_count\trisky_b_ratio"
  h+="\trisky_c_count\trisky_c_ratio"
  h+="\tgood_count\tgood_ratio"
  h+="\tother_count\tother_ratio"
  h+="\n"
  return h

def profile_elapsed_ms_between(t0:datetime,t1:datetime)->int:
  return stream_elapsed_text_to_ms(str(t1-t0)[:-3])

def analyze_stream_chunk_input_stats_from_soa(soa:TaskSoA,w_arr:List[u64],m:int)->List[int]:
  stats:List[int]=[0]*46
  if m<=0:
    return stats

  stats[1]=999999999
  stats[4]=999999999
  stats[7]=999999999
  stats[10]=999999999
  stats[13]=999999999

  i:int=0
  while i<m:
    pc:int=popcount_int(int(soa.free_arr[i]))
    rowv:int=soa.row_arr[i]
    endv:int=soa.end_arr[i]
    depth:int=endv-rowv
    if depth<0:
      depth=0
    score:int=pc*depth

    stats[0]+=pc
    if pc<stats[1]:
      stats[1]=pc
    if pc>stats[2]:
      stats[2]=pc

    stats[3]+=rowv
    if rowv<stats[4]:
      stats[4]=rowv
    if rowv>stats[5]:
      stats[5]=rowv

    stats[6]+=endv
    if endv<stats[7]:
      stats[7]=endv
    if endv>stats[8]:
      stats[8]=endv

    stats[9]+=depth
    if depth<stats[10]:
      stats[10]=depth
    if depth>stats[11]:
      stats[11]=depth

    stats[12]+=score
    if score<stats[13]:
      stats[13]=score
    if score>stats[14]:
      stats[14]=score

    w:int=int(w_arr[i])
    if w==2:
      stats[15]+=1
    elif w==4:
      stats[16]+=1
    elif w==8:
      stats[17]+=1

    fid:int=soa.funcid_arr[i]
    if fid>=0 and fid<28:
      stats[18+fid]+=1

    i+=1

  return stats

def append_stream_funcid_reorder_progress(progress_fname:str,N:int,preset_queens:int,chunk_index:int,off:int,m:int,BLOCK:int,MAX_BLOCKS:int,STEPS:int,gpu_sort_mode:int,elapsed_text:str,elapsed_ms:int,chunk_total:int,gpu_total:int,total_records:int,stats:List[int])->None:
  done_records:int=off+m
  remaining_records:int=total_records-done_records
  if remaining_records<0:
    remaining_records=0
  with open(progress_fname,"a") as f:
    f.write(f"{N}\t{preset_queens}\t{chunk_index}\t{off}\t{m}\t{BLOCK}\t{MAX_BLOCKS}\t{STEPS}\t{gpu_sort_mode}\t{elapsed_text}\t{elapsed_ms}\t{chunk_total}\t{gpu_total}\t{done_records}\t{total_records}\t{remaining_records}")
    f.write(stream_measure2_stats_suffix(stats,m))
    f.write(stream_funcid_reorder_risk_suffix(stats,m))
    f.write("\n")

def broad_markdist_tail_variant_tag()->str:
  v:int=BROAD_MARKDIST_TAIL_VARIANT
  if v==0:
    return "v2base"
  if v==1:
    return "phase_only"
  if v==2:
    return "rotate_only"
  if v==3:
    return "wide_only"
  if v==4:
    return "phase_rotate"
  if v==5:
    return "wide_phase_rotate"
  return "unknown"

def broad_markdist_tail_variant_desc()->str:
  v:int=BROAD_MARKDIST_TAIL_VARIANT
  if v==0:
    return "112/111-like v2 baseline: boost=1, simple tail phase, fixed interleave"
  if v==1:
    return "phase only: boost=1, cell/risk-aware tail phase, fixed interleave"
  if v==2:
    return "rotate only: boost=1, simple tail phase, rotating F17/GH/R interleave"
  if v==3:
    return "wide only: boost=2, simple tail phase, fixed interleave"
  if v==4:
    return "phase+rotate: boost=1, cell/risk-aware tail phase, rotating interleave"
  if v==5:
    return "113-like full: boost=2, cell/risk-aware tail phase, rotating interleave"
  return "unknown broadmarktail variant"

def broad_markdist_tail_window_boost_value()->int:
  v:int=BROAD_MARKDIST_TAIL_VARIANT
  if v==3 or v==5:
    return 2
  return 1

def broad_markdist_tail_phase_salt_value()->int:
  v:int=BROAD_MARKDIST_TAIL_VARIANT
  if v==1 or v==4 or v==5:
    return 53
  return 31

def broad_markdist_tail_use_phase_mix()->bool:
  v:int=BROAD_MARKDIST_TAIL_VARIANT
  return v==1 or v==4 or v==5

def broad_markdist_tail_use_rotating_interleave()->bool:
  v:int=BROAD_MARKDIST_TAIL_VARIANT
  return v==2 or v==4 or v==5

def parse_chunk_list_spec(spec:str)->List[int]:
  out:List[int]=[]
  s:str=spec.strip()
  if s=="" or s=="-":
    return out
  parts:List[str]=s.split(",")
  for p in parts:
    t:str=p.strip()
    if t=="":
      continue
    v:int=int(t)
    if v>=0:
      out.append(v)
  return out

def funcid_mark_effective_values_from_soa(soa:TaskSoA,idx:int)->List[int]:
  ijkl:int=soa.ijkl_arr[idx]
  k:int=getk(ijkl)
  l:int=getl(ijkl)
  lo:int=k
  hi:int=l
  if lo>hi:
    tmp:int=lo
    lo=hi
    hi=tmp
  mark1:int=lo-1
  mark2:int=hi-1
  if mark1<0:
    mark1=0
  if mark2<0:
    mark2=0
  rowv:int=soa.row_arr[idx]
  mark_gap:int=mark2-mark1
  row_to_mark1:int=mark1-rowv
  row_to_mark2:int=mark2-rowv
  return [mark1,mark2,mark_gap,row_to_mark1,row_to_mark2,soa.jmark_arr[idx],soa.end_arr[idx]]

def chunk_list_contains(chunks:List[int],chunk_index:int)->bool:
  for v in chunks:
    if v==chunk_index:
      return True
  return False

def chunk_list_max(chunks:List[int])->int:
  mx:int=-1
  for v in chunks:
    if v>mx:
      mx=v
  return mx

def chunk_list_to_string(chunks:List[int])->str:
  s:str=""
  first:bool=True
  for v in chunks:
    if first:
      s=str(v)
      first=False
    else:
      s+=","+str(v)
  return s


def funcid_reorder_param_tag()->str:
  return f"w{FUNCID_REORDER_V2_WINDOW_MULT}_j{FUNCID_REORDER_V2_PHASE_JUMP}"

def stream_chunk_param_tag(block:int,max_blocks:int)->str:
  b:int=block
  mb:int=max_blocks
  if b<=0:
    b=32
  if mb<=0:
    mb=484
  steps:int=b*mb
  if steps<=0:
    steps=15488
  return f"b{b}_m{mb}_s{steps}"

def funcid_reorder_run_param_tag(block:int,max_blocks:int)->str:
  return f"{funcid_reorder_param_tag()}_{stream_chunk_param_tag(block,max_blocks)}"

def take_striped_records_from_buffer(buf:List[Dict[str,int]],q:int,chunk_index:int,group_id:int)->Tuple[List[Dict[str,int]],List[Dict[str,int]]]:
  taken_records:List[Dict[str,int]]=[]
  n:int=len(buf)
  if q<=0 or n<=0:
    return taken_records,buf
  if q>n:
    q=n

  selected:List[bool]=[False]*n
  step:int=n//q
  if step<=0:
    step=1

  start:int=(chunk_index*FUNCID_REORDER_V2_PHASE_JUMP+group_id*3)%step
  idx:int=start
  taken:int=0
  guard:int=0
  guard_limit:int=n*2+q+16

  while taken<q and guard<guard_limit:
    if not selected[idx]:
      selected[idx]=True
      taken_records.append(buf[idx])
      taken+=1
    idx+=step
    if idx>=n:
      idx=idx%n
    guard+=1

  i:int=0
  while taken<q and i<n:
    if not selected[i]:
      selected[i]=True
      taken_records.append(buf[i])
      taken+=1
    i+=1

  newbuf:List[Dict[str,int]]=[]
  i=0
  while i<n:
    if not selected[i]:
      newbuf.append(buf[i])
    i+=1

  return taken_records,newbuf

def funcid_markdist_risk_reorder_bucket_label(g:int)->str:
  if g==0:
    return "X"   # extreme exact tail
  if g==1:
    return "T"   # tail
  if g==2:
    return "H"   # heavy
  if g==3:
    return "M"   # medium / known-heavy fallback
  return "O"     # other

def funcid_markdist_risk_score(fid:int,mark_gap:int,d1:int)->int:
  if fid==5:
    if mark_gap==5 and d1==4:
      return 368385
    if mark_gap==3 and d1==5:
      return 283091
    if mark_gap==8 and d1==0:
      return 263545
    if mark_gap==5 and d1==5:
      return 239714
    if mark_gap==4 and d1==5:
      return 212174
    if mark_gap==7 and d1==0:
      return 170038
    if mark_gap==4 and d1==4:
      return 160513
    if mark_gap==2 and d1==4:
      return 81086
    if mark_gap==4 and d1==2:
      return 52036
    return 1928

  if fid==0:
    if mark_gap==3 and d1==0:
      return 278909
    if mark_gap==2 and d1==1:
      return 229048
    if mark_gap==2 and d1==2:
      return 21911
    if mark_gap==2 and d1==0:
      return 7626
    return 12654

  if fid==1:
    if mark_gap==3 and d1==-2:
      return 197600
    if mark_gap==4 and d1==-2:
      return 30436
    if mark_gap==2 and d1==-2:
      return 15648
    return 23653

  if fid==4:
    if mark_gap==1 and d1==2:
      return 23208
    if mark_gap==1 and d1==3:
      return 16755
    if mark_gap==1 and d1==1:
      return 15180
    if mark_gap==1 and d1==0:
      return 13930
    return 10456

  if fid==7:
    if mark_gap==1 and d1==1:
      return 22703
    if mark_gap==1 and d1==4:
      return 21049
    if mark_gap==1 and d1==3:
      return 20638
    if mark_gap==1 and d1==2:
      return 13311
    return 9606

  if fid==15:
    if mark_gap==1 and d1==3:
      return 237308
    if mark_gap==1 and d1==1:
      return 12596
    return 19458

  if fid==19:
    if mark_gap==5 and d1==0:
      return 61714
    if mark_gap==2 and d1==3:
      return 40407
    if mark_gap==2 and d1==0:
      return 7701
    return 10278

  if fid==22:
    if mark_gap==1 and d1==0:
      return 34009
    if mark_gap==1 and d1==4:
      return 27746
    if mark_gap==1 and d1==1:
      return 8152
    return 12353

  if fid==24:
    if mark_gap==1 and d1==0:
      return 94216
    if mark_gap==1 and d1==5:
      return 30767
    if mark_gap==1 and d1==2:
      return 5466
    return 9473

  if fid==12 or fid==16 or fid==17 or fid==18:
    return 5000
  if fid==20 or fid==21 or fid==23 or fid==25 or fid==26 or fid==27:
    return 3000
  return 1000

def funcid_markdist_risk_bucket_from_score(score:int)->int:
  if score>=200000:
    return 0
  if score>=50000:
    return 1
  if score>=15000:
    return 2
  if score>=5000:
    return 3
  return 4

def funcid_markdist_risk_bucket(fid:int,mark_gap:int,d1:int)->int:
  return funcid_markdist_risk_bucket_from_score(funcid_markdist_risk_score(fid,mark_gap,d1))

def stream_funcid_markdist_risk_reorder_progress_header()->str:
  h:str=stream_funcid_reorder_progress_header().strip()
  h+="\tmarkrisk_x_count\tmarkrisk_x_ratio"
  h+="\tmarkrisk_t_count\tmarkrisk_t_ratio"
  h+="\tmarkrisk_h_count\tmarkrisk_h_ratio"
  h+="\tmarkrisk_m_count\tmarkrisk_m_ratio"
  h+="\tmarkrisk_o_count\tmarkrisk_o_ratio"
  h+="\tmarkrisk_score_sum\tmarkrisk_score_avg\tmarkrisk_score_min\tmarkrisk_score_max"
  h+="\n"
  return h

def analyze_markdist_risk_stats_from_soa(soa:TaskSoA,m:int)->List[int]:
  out:List[int]=[0]*8
  if m<=0:
    return out
  out[6]=999999999
  out[7]=0
  i:int=0
  while i<m:
    fid:int=soa.funcid_arr[i]
    vals:List[int]=funcid_mark_effective_values_from_soa(soa,i)
    score:int=funcid_markdist_risk_score(fid,vals[2],vals[3])
    b:int=funcid_markdist_risk_bucket_from_score(score)
    if b<0 or b>4:
      b=4
    out[b]+=1
    out[5]+=score
    if score<out[6]:
      out[6]=score
    if score>out[7]:
      out[7]=score
    i+=1
  if out[6]==999999999:
    out[6]=0
  return out

def analyze_markdist_risk_stats(N:int,chunk_constellations:List[Dict[str,int]])->List[int]:
  m:int=len(chunk_constellations)
  stats:List[int]=[0]*8
  if m<=0:
    return stats
  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)
  stats=analyze_markdist_risk_stats_from_soa(soa,m)
  return stats

def stream_funcid_markdist_risk_reorder_suffix(risk_stats:List[int],m:int)->str:
  s:str=""
  s+=f"\t{risk_stats[0]}\t{format_ratio_3(risk_stats[0],m)}"
  s+=f"\t{risk_stats[1]}\t{format_ratio_3(risk_stats[1],m)}"
  s+=f"\t{risk_stats[2]}\t{format_ratio_3(risk_stats[2],m)}"
  s+=f"\t{risk_stats[3]}\t{format_ratio_3(risk_stats[3],m)}"
  s+=f"\t{risk_stats[4]}\t{format_ratio_3(risk_stats[4],m)}"
  s+=f"\t{risk_stats[5]}\t{format_ratio_3(risk_stats[5],m)}\t{risk_stats[6]}\t{risk_stats[7]}"
  return s

def append_stream_funcid_markdist_risk_reorder_progress(progress_fname:str,N:int,preset_queens:int,chunk_index:int,off:int,m:int,BLOCK:int,MAX_BLOCKS:int,STEPS:int,gpu_sort_mode:int,elapsed_text:str,elapsed_ms:int,total_records:int,stats:List[int],risk_stats:List[int])->None:
  done_records:int=off+m
  remaining_records:int=total_records-done_records
  if remaining_records<0:
    remaining_records=0
  with open(progress_fname,"a") as f:
    f.write(f"{N}\t{preset_queens}\t{chunk_index}\t{off}\t{m}\t{BLOCK}\t{MAX_BLOCKS}\t{STEPS}\t{gpu_sort_mode}\t{elapsed_text}\t{elapsed_ms}\t{0}\t{0}\t{done_records}\t{total_records}\t{remaining_records}")
    f.write(stream_measure2_stats_suffix(stats,m))
    f.write(stream_funcid_reorder_risk_suffix(stats,m))
    f.write(stream_funcid_markdist_risk_reorder_suffix(risk_stats,m))
    f.write("\n")

def interleave_funcid_markdist_risk_reorder_parts(part_x:List[Dict[str,int]],part_t:List[Dict[str,int]],part_h:List[Dict[str,int]],part_m:List[Dict[str,int]],part_o:List[Dict[str,int]],m_target:int)->List[Dict[str,int]]:
  out:List[Dict[str,int]]=[]
  ix:int=0
  it:int=0
  ih:int=0
  im:int=0
  io:int=0
  while len(out)<m_target:
    progressed:bool=False
    if ix<len(part_x):
      out.append(part_x[ix])
      ix+=1
      progressed=True
    if io<len(part_o):
      out.append(part_o[io])
      io+=1
      progressed=True
    if it<len(part_t):
      out.append(part_t[it])
      it+=1
      progressed=True
    if im<len(part_m):
      out.append(part_m[im])
      im+=1
      progressed=True
    if ih<len(part_h):
      out.append(part_h[ih])
      ih+=1
      progressed=True
    if not progressed:
      break
  return out

def make_broad_markdist_cell_buffers()->List[List[Dict[str,int]]]:
  out:List[List[Dict[str,int]]]=[]
  i:int=0
  while i<25:
    one:List[Dict[str,int]]=[]
    out.append(one)
    i+=1
  return out

def fill_constellation_buffer_from_bin_range(fname:str,buf:List[Dict[str,int]],off_record:int,target:int)->Tuple[List[Dict[str,int]],int]:
  if target<0:
    target=0
  while len(buf)<target:
    need:int=target-len(buf)
    chunk:List[Dict[str,int]]=read_constellations_bin_range(fname,off_record,need)
    got:int=len(chunk)
    if got<=0:
      break
    i:int=0
    while i<got:
      buf.append(chunk[i])
      i+=1
    off_record+=got
  return buf,off_record

def analyze_broad_markdist_cell_stats_from_soa(soa:TaskSoA,m:int)->List[int]:
  out:List[int]=[0]*25
  i:int=0
  while i<m:
    fid:int=soa.funcid_arr[i]
    broad:int=funcid_reorder_bucket(fid)
    vals:List[int]=funcid_mark_effective_values_from_soa(soa,i)
    risk:int=funcid_markdist_risk_bucket(fid,vals[2],vals[3])
    if broad<0 or broad>4:
      broad=4
    if risk<0 or risk>4:
      risk=4
    out[(broad*5+risk)]+=1
    i+=1
  return out

def analyze_broad_markdist_cell_stats(N:int,chunk_constellations:List[Dict[str,int]])->List[int]:
  m:int=len(chunk_constellations)
  out:List[int]=[0]*25
  if m<=0:
    return out
  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)
  out=analyze_broad_markdist_cell_stats_from_soa(soa,m)
  return out

def stream_broad_markdist_reorder_progress_header()->str:
  h:str=stream_funcid_markdist_risk_reorder_progress_header().strip()
  broad:int=0
  while broad<5:
    risk:int=0
    while risk<5:
      h+=f"\tcell_{funcid_reorder_bucket_label(broad)}_{funcid_markdist_risk_reorder_bucket_label(risk)}_count"
      risk+=1
    broad+=1
  h+="\n"
  return h

def stream_broad_markdist_cell_suffix(cell_stats:List[int])->str:
  s:str=""
  i:int=0
  while i<25:
    v:int=0
    if i<len(cell_stats):
      v=cell_stats[i]
    s+=f"\t{v}"
    i+=1
  return s

def append_stream_broad_markdist_reorder_progress(progress_fname:str,N:int,preset_queens:int,chunk_index:int,off:int,m:int,BLOCK:int,MAX_BLOCKS:int,STEPS:int,gpu_sort_mode:int,elapsed_text:str,elapsed_ms:int,total_records:int,stats:List[int],risk_stats:List[int],cell_stats:List[int])->None:
  done_records:int=off+m
  remaining_records:int=total_records-done_records
  if remaining_records<0:
    remaining_records=0
  with open(progress_fname,"a") as f:
    f.write(f"{N}\t{preset_queens}\t{chunk_index}\t{off}\t{m}\t{BLOCK}\t{MAX_BLOCKS}\t{STEPS}\t{gpu_sort_mode}\t{elapsed_text}\t{elapsed_ms}\t{0}\t{0}\t{done_records}\t{total_records}\t{remaining_records}")
    f.write(stream_measure2_stats_suffix(stats,m))
    f.write(stream_funcid_reorder_risk_suffix(stats,m))
    f.write(stream_funcid_markdist_risk_reorder_suffix(risk_stats,m))
    f.write(stream_broad_markdist_cell_suffix(cell_stats))
    f.write("\n")

def broad_markdist_make_cell_quotas(rem_counts:List[int],total_remaining:int,m_target:int)->List[int]:
  quotas:List[int]=[0]*25
  if total_remaining<=0 or m_target<=0:
    return quotas

  broad_rem:List[int]=[0]*5
  broad:int=0
  while broad<5:
    risk:int=0
    while risk<5:
      broad_rem[broad]+=rem_counts[broad*5+risk]
      risk+=1
    broad+=1

  broad_quotas:List[int]=funcid_reorder_make_quotas(broad_rem,total_remaining,m_target)

  broad=0
  while broad<5:
    bq:int=broad_quotas[broad]
    if bq>0 and broad_rem[broad]>0:
      cell_rem:List[int]=[0]*5
      risk=0
      while risk<5:
        cell_rem[risk]=rem_counts[broad*5+risk]
        risk+=1
      cell_q:List[int]=funcid_reorder_make_quotas(cell_rem,broad_rem[broad],bq)
      risk=0
      while risk<5:
        quotas[broad*5+risk]=cell_q[risk]
        risk+=1
    broad+=1

  qsum:int=0
  cell:int=0
  while cell<25:
    qsum+=quotas[cell]
    cell+=1
  while qsum<m_target:
    best:int=-1
    best_room:int=-1
    cell=0
    while cell<25:
      room:int=rem_counts[cell]-quotas[cell]
      if room>best_room:
        best_room=room
        best=cell
      cell+=1
    if best<0 or best_room<=0:
      break
    quotas[best]+=1
    qsum+=1

  return quotas

def interleave_broad_markdist_secondary_parts(parts:List[List[Dict[str,int]]],broad_quotas:List[int],m_target:int)->List[Dict[str,int]]:
  part_b:List[Dict[str,int]]=interleave_funcid_markdist_risk_reorder_parts(parts[0],parts[1],parts[2],parts[3],parts[4],broad_quotas[0])
  part_a:List[Dict[str,int]]=interleave_funcid_markdist_risk_reorder_parts(parts[5],parts[6],parts[7],parts[8],parts[9],broad_quotas[1])
  part_c:List[Dict[str,int]]=interleave_funcid_markdist_risk_reorder_parts(parts[10],parts[11],parts[12],parts[13],parts[14],broad_quotas[2])
  part_g:List[Dict[str,int]]=interleave_funcid_markdist_risk_reorder_parts(parts[15],parts[16],parts[17],parts[18],parts[19],broad_quotas[3])
  part_o:List[Dict[str,int]]=interleave_funcid_markdist_risk_reorder_parts(parts[20],parts[21],parts[22],parts[23],parts[24],broad_quotas[4])
  return interleave_funcid_reorder_parts(part_b,part_a,part_c,part_g,part_o,m_target)

def broad_markdist_tail_label(tail:int)->str:
  if tail==0:
    return "F17"
  if tail==1:
    return "GH"
  return "R"

def broad_markdist_tail_reorder_subcell_fname(N:int,preset_queens:int,broad:int,risk:int,tail:int)->str:
  return f"constellations_N{N}_{preset_queens}_broadmarktail_reorder_{BROAD_MARKDIST_TAIL_REORDER_VERSION}_{funcid_reorder_bucket_label(broad)}_{funcid_markdist_risk_reorder_bucket_label(risk)}_{broad_markdist_tail_label(tail)}.bin"

def broad_markdist_tail_reorder_output_fname(N:int,preset_queens:int,block:int=32,max_blocks:int=484)->str:
  return f"constellations_N{N}_{preset_queens}_broadmarktail_reorder_{BROAD_MARKDIST_TAIL_REORDER_VERSION}_{broad_markdist_tail_variant_tag()}_{funcid_reorder_run_param_tag(block,max_blocks)}.bin"

CHUNKSHAPE148_REORDER_VERSION:str="scorestripe_v9_lanephase32_octetfirstpairlock29"
CHUNKSHAPE148_DEFAULT_REASON:str="276 restores 274/271 final validated scorestripe_v9 task order/cache after 275 bucket diagnostic; CUDA kernels unchanged; 275 bucket diagnostic, 273 root0 direct kernel, 270 rootpre2flag, and 240 fid14 launch split rejected"

def chunkshape148_reorder_output_fname(N:int,preset_queens:int,block:int=32,max_blocks:int=484)->str:
  return f"constellations_N{N}_{preset_queens}_chunkshape148_{CHUNKSHAPE148_REORDER_VERSION}_{BROAD_MARKDIST_TAIL_REORDER_VERSION}_{broad_markdist_tail_variant_tag()}_{funcid_reorder_run_param_tag(block,max_blocks)}{chunkshape148_bucket_run_tag()}{chunkshape148_iter_sort_tag()}.bin"

CHUNKSHAPE148_SCORE_KEY_MAX:int=32767
CHUNKSHAPE148_LANE_COUNT:int=32
CHUNKSHAPE148_LANE_MASK:int=31

# 339: number of records emitted CONSECUTIVELY from one score bucket before
# rotating to the next bucket in interleave_order. 1 == the 276/274/271
# scorestripe_v9 behaviour that has been in place since 276 (one record per
# bucket, so an aligned group of 32 output records spans all 8 buckets).
#
# Why this knob exists (Open Objectives #8): a warp's 32 lanes process 32
# CONSECUTIVE records per grid-stride iteration (idx = n*stride + 32w + j).
# With RUN=1 every warp-iteration is deliberately made maximally
# heterogeneous in cost, which is exactly the intra-warp trip-count variance
# that 329 measured as the tail effect (Divergent Branches=0, Avg Threads
# Executed 2-3/32). With RUN=32 each aligned 32-record group is drawn from a
# SINGLE score bucket, so lanes inside a warp get similar-cost work.
#
# Inter-warp balance is preserved either way: build_chunkshape148_reordered_bin
# works in units of STEPS=BLOCK*MAX_BLOCKS=15488, i.e. exactly ONE grid-stride
# iteration, and rotates the bucket order by out_ch each iteration
# (order_pos=(oi+out_ch)%8). With RUN=32, warp w at iteration out_ch receives
# interleave_order[(w+out_ch)%8], so across the 131 iterations of an N=21 run
# every warp still sees all 8 buckets near-uniformly. This is what makes
# RUN=32 a strictly intra-warp change rather than a trade of one imbalance
# for another.
#
# RUN=1 reproduces the current cache byte-for-byte AND keeps the existing
# output filename unchanged (see chunkshape148_reorder_output_fname), so the
# 333-338 baseline stays reproducible without rebuilding anything.
# 344: ADOPTED. Changed from 1 (the 276-338 emit order) to 2048 after the
# 339-343 measurement campaign. 2048 is the smallest value at which the
# reordering SATURATES: 343 confirmed at the data level that the shaped bins
# produced by 2048, 4096, 8192, 16384 and 32768 are byte-identical (md5
# 283b038c2573848f6a5b945b20ec6102, 32404512 bytes, all five), so no larger
# value can do anything further. Measured N=21 elapsed 431.677s against the
# in-session RUN=1 control of 450.183s, i.e. -4.111%, with all three chunks
# improving together (-3.853%, -4.529%, -3.836%).
# Setting this back to 1 reproduces the 276-338 order exactly, including the
# cached shaped-bin filename, so the old baseline stays reachable at any time.
CHUNKSHAPE148_BUCKET_RUN:int=2048
# 343: raised again, 8192 -> 65536. 342 raised 256 -> 8192 on the reasoning
# that saturation would arrive near quotas[b] ~ STEPS/8 = 15488/8 ~ 1936.
# THAT REASONING WAS WRONG: 1936 is the AVERAGE quota, but quotas[] is
# proportional to each bucket's remaining population and merely SUMS to
# m_target = STEPS = 15488, so a single bucket's quota can be as large as
# 15488. A run emits min(RUN, quotas[b], remaining) records, therefore the
# guaranteed saturation point is RUN >= 15488, not ~1936 -- and 8192 was
# still BELOW it. 65536 clears 15488 with room to spare.
# The saturation claim is now a hard, falsifiable prediction: every
# RUN >= 15488 must emit every bucket's whole quota as one unbroken block,
# so all such values must produce BYTE-IDENTICAL shaped bins. 343 checks
# that by comparing file digests, which costs no GPU time at all.
# Raising the cap changes nothing for any RUN <= 8192, so every shaped-bin
# cache built in 339-342 stays valid.
CHUNKSHAPE148_BUCKET_RUN_MAX:int=65536
CHUNKSHAPE148_BUCKET_RUN_REASON:str="344 ADOPTED the bucket run-length knob at 2048, changed from the 339-343 source default of 1. 2048 is the saturation point: 343 showed that the shaped bins for 2048, 4096, 8192, 16384 and 32768 are byte-identical, so nothing above 2048 can differ. Measured -4.111% on N=21 against the in-session RUN=1 control. Passing 1 explicitly still reproduces the 276-338 order and its cache filename."

def chunkshape148_bucket_run_value()->int:
  r:int=CHUNKSHAPE148_BUCKET_RUN
  if r<1:
    r=1
  if r>CHUNKSHAPE148_BUCKET_RUN_MAX:
    r=CHUNKSHAPE148_BUCKET_RUN_MAX
  return r

def chunkshape148_bucket_run_tag()->str:
  # 339: RUN=1 must produce the SAME filename as 276-338 so the already-cached
  # shaped bin keeps being reused for the baseline. Only non-default values
  # add a suffix (and therefore get their own cache file).
  r:int=chunkshape148_bucket_run_value()
  if r==1:
    return ""
  return f"_run{r}"

# 345: sort scope knob. See the module docstring, Open Objectives item 9.
#   0  off. Byte-for-byte the 344 emit order, and the cache filename is
#      unchanged so the already-built 344 shaped bin keeps being reused.
#   1  sort one whole launch group (CHUNKSHAPE148_SORT_GROUP output chunks,
#      i.e. 48*15488 = 743424 records) ascending by key>>5, stable.
#   2  same, descending.
#   3  sort only inside each 15488-record output chunk, ascending by key>>5,
#      stable. This is the CONTROL: it has the same granularity as mode 1 but
#      the narrow scope, so it should reintroduce warp imbalance.
#   4  sort one whole launch group ascending by the full key, low 5 lane bits
#      included. This is the only mode that breaks the 276-era lane diffusion
#      inside a score class.
#   5  347: mode 1 followed by a SERPENTINE pass -- the order inside every
#      odd numbered 15488-record stratum is reversed. Mode 1 hands warp w the
#      ranks 32*w .. 32*w+31 in every stratum, so warp 0 always draws the
#      floor and warp 483 always draws the ceiling and the heaviest warp is
#      fixed. Serpentine makes each warp draw the ceiling half the time.
#   6  347: mode 2 followed by the same serpentine pass. Once the systematic
#      offset is removed, direction should become genuinely symmetric, so
#      this also probes the unexplained chunk2 direction dependence seen in
#      345 under mode 2.
#   7  348: mode 5 plus the LIGHT TAIL rotation -- serpentine AND the lightest
#      records placed in the ragged final stratum.
#   8  348: mode 1 plus the LIGHT TAIL rotation, with NO serpentine. Together
#      with modes 1, 5 and 7 this completes a 2x2 factorial over
#      {serpentine, none} x {heavy tail, light tail}. Both rotations are
#      no-ops when the group length is an exact multiple of iter_len, so on
#      the two full launches mode 8 is IDENTICAL to mode 1 and mode 7 is
#      IDENTICAL to mode 5, and only chunk2 can move.
#   9  349: CONDITIONAL serpentine. Serpentine is applied only when the group
#      length is an exact multiple of iter_len, so chunk0 and chunk1 get it
#      and chunk2 does not. By construction mode 9 is element-for-element
#      IDENTICAL to mode 5 on the two full launches and IDENTICAL to mode 1 on
#      the partial one, so its shaped bin is the concatenation of theirs and
#      its timing is fully determined by measurements that already exist.
# In every non-zero mode ONLY the write order changes: the picked indices are
# buffered and reordered, while quotas, the lane scan, phase_seed and
# written_by_bucket are untouched, so membership is preserved exactly.
# 350: ADOPTED at 9, the conditional serpentine. 346 adopted 1 after 345 swept
# 0/1/2/3/4 and established that SORT SCOPE is the mechanism. 347 and 348 then
# measured, twice, that serpentine helps a full launch and hurts the partial
# one, and 349 measured mode 9, which applies serpentine only to groups that
# are an exact multiple of iter_len: 398.988s against an in-session mode 1
# anchor of 402.301s, -0.824%, and -0.503% against mode 5.
# Two earlier defaults stay reachable: 1 reproduces 346 with its cached bin,
# and 0 reproduces the 344 order exactly, filename included.
CHUNKSHAPE148_ITER_SORT:int=9
CHUNKSHAPE148_ITER_SORT_MAX:int=9
# 345: group size in OUTPUT CHUNKS. Pinned to K_PER_THREAD_MAXD14 so that one
# group is exactly one GPU launch: shaping STEPS is BLOCK*MAX_BLOCKS = 15488
# while the launch STEPS is BLOCK*MAX_BLOCKS*K = 743424, so 48 output chunks
# are consumed by one launch. Keeping the group pinned to the launch is what
# makes the warp stratification argument hold and also keeps per-launch record
# counts identical to 344.
CHUNKSHAPE148_SORT_GROUP:int=48
# 345: stable-sort packing. A group holds at most 48*15488 = 743424 records,
# which needs 20 bits, so a sequence number is packed into the low 20 bits and
# the sort key above it. Sorting the packed integers is therefore stable by
# construction without relying on the sort implementation being stable.
CHUNKSHAPE148_SORT_SEQ_BITS:int=20
CHUNKSHAPE148_SORT_SEQ_MASK:int=1048575
CHUNKSHAPE148_ITER_SORT_REASON:str="350 ADOPTED the sort layout knob at 9, the conditional serpentine, changed from the 346 to 349 default of 1. 345 established that sort SCOPE is the mechanism and 346 adopted mode 1. 347 and 348 then measured twice that serpentine helps a full launch by about 1.25 percent and hurts the partial one by about 1.87 percent, replicating to two thousandths of a point, while the 348 factorial refuted the light tail idea in both rows and withdrew the self-compensation explanation. Mode 9 therefore applies serpentine only when the group length is an exact multiple of iter_len, which makes it element-for-element mode 5 on the full launches and mode 1 on the partial one; cmp confirmed the shaped bin is exactly that concatenation. Measured 398.988s against an in-session mode 1 anchor of 402.301s. The rule is EMPIRICAL: the mechanism behind the partial-launch penalty is not understood. Passing 1 reproduces 346 and passing 0 reproduces the 344 order and its cache filename."

def chunkshape148_iter_sort_value()->int:
  m:int=CHUNKSHAPE148_ITER_SORT
  if m<0:
    m=0
  if m>CHUNKSHAPE148_ITER_SORT_MAX:
    m=CHUNKSHAPE148_ITER_SORT_MAX
  return m

def chunkshape148_iter_sort_tag()->str:
  # 345: mode 0 must produce the SAME filename as 344 so the already-cached
  # shaped bin keeps being reused for the anchor run. Only non-zero modes add
  # a suffix and therefore get their own cache file.
  m:int=chunkshape148_iter_sort_value()
  if m==0:
    return ""
  return f"_isort{m}"

def chunkshape148_sort_group_chunks()->int:
  g:int=CHUNKSHAPE148_SORT_GROUP
  if g<1:
    g=1
  return g

def chunkshape148_reorder_group(picked:List[int],score_key_by_idx:List[int],mode:int,iter_len:int)->List[int]:
  # 345: reorder the indices picked for one launch group. Membership is never
  # changed here -- the returned list is a permutation of the input.
  n:int=len(picked)
  if mode<=0 or n<=1:
    return picked
  if n>(CHUNKSHAPE148_SORT_SEQ_MASK+1):
    print(f"[chunkshape148-warning] group too large for stable packing: n={n} cap={CHUNKSHAPE148_SORT_SEQ_MASK+1}; iter_sort disabled for this group")
    return picked

  span:int=iter_len
  if mode!=3 or span<1:
    span=n

  out:List[int]=[]
  base:int=0
  while base<n:
    seg:int=span
    if base+seg>n:
      seg=n-base
    packed:List[int]=[]
    j:int=0
    while j<seg:
      key:int=score_key_by_idx[picked[base+j]]
      part:int=0
      if mode==4:
        part=key
      elif mode==2 or mode==6:
        part=(CHUNKSHAPE148_SCORE_KEY_MAX>>5)-(key>>5)
        if part<0:
          part=0
      else:
        part=key>>5
      packed.append((part<<CHUNKSHAPE148_SORT_SEQ_BITS)|j)
      j+=1
    packed.sort()
    j=0
    while j<seg:
      out.append(picked[base+(packed[j]&CHUNKSHAPE148_SORT_SEQ_MASK)])
      j+=1
    base+=seg

  # 348: LIGHT TAIL rotation for modes 7 and 8.
  # grid-stride fixes WHERE the ragged stratum sits -- it is always the final
  # partial stride step -- but not WHICH records land in it. With a plain
  # ascending sort the ragged stratum receives the HEAVIEST records, and they
  # go to the low-index threads. In mode 1 that happened to be self
  # compensating, because those same threads drew the floor of every other
  # stratum, and 347 showed that serpentine destroys the compensation and
  # costs chunk2 +1.867%. Rotating the sorted group left by the remainder puts
  # the LIGHTEST records in the ragged stratum instead, which turns an accident
  # into a design. When the group length is an exact multiple of iter_len the
  # remainder is zero and this is a no-op, so full launches are untouched.
  if (mode==7 or mode==8) and iter_len>=1:
    rem:int=len(out)%iter_len
    if rem>0:
      rot:List[int]=[]
      ri:int=rem
      while ri<len(out):
        rot.append(out[ri])
        ri+=1
      ri=0
      while ri<rem:
        rot.append(out[ri])
        ri+=1
      out=rot

  # 349: CONDITIONAL serpentine, mode 9. 347 and 348 both measured the same
  # thing: serpentine helps a FULL launch and hurts the PARTIAL one. chunk0 and
  # chunk1 improved by about 1.25% while chunk2 regressed by 1.867% in 347 and
  # 1.865% in 348, a replication to two thousandths of a point. 348 also showed
  # that the light tail rotation makes chunk2 worse in BOTH rows, so the
  # self-compensation story offered in 347 was wrong and has been withdrawn.
  # The mechanism behind the chunk2 penalty is still NOT understood. Mode 9
  # therefore applies the treatment only where it measurably helps: serpentine
  # runs when the group is an exact multiple of iter_len and is skipped when a
  # ragged stratum is present. This is an EMPIRICAL rule, not a derived one.
  # It is stated in terms of launch shape rather than any N-specific constant,
  # so it carries over to other N unchanged.
  serp_on:bool=(mode==5 or mode==6 or mode==7)
  if mode==9 and iter_len>=1 and (len(out)%iter_len)==0:
    serp_on=True

  # 347: serpentine (boustrophedon) post-pass for modes 5, 6, 7 and 9.
  # A plain sorted launch group hands warp w the ranks 32*w .. 32*w+31 inside
  # EVERY stratum, so warp 0 always draws the floor of each stratum and warp
  # 483 always draws the ceiling. That fixes which warp is heaviest and
  # therefore fixes the makespan. Reversing the order inside every odd
  # numbered stratum makes each warp draw the ceiling in half the strata and
  # the floor in the other half, which equalises the warp totals. The reversal
  # is applied to whole iter_len slices, so the 32 alignment established in 340
  # is preserved exactly.
  if serp_on and iter_len>=1:
    serp:List[int]=[]
    sbase:int=0
    sidx:int=0
    while sbase<len(out):
      sseg:int=iter_len
      if sbase+sseg>len(out):
        sseg=len(out)-sbase
      if (sidx&1)==1:
        k:int=sseg-1
        while k>=0:
          serp.append(out[sbase+k])
          k-=1
      else:
        k2:int=0
        while k2<sseg:
          serp.append(out[sbase+k2])
          k2+=1
      sbase+=sseg
      sidx+=1
    out=serp
  return out

def chunkshape148_score_key_from_soa(soa:TaskSoA,idx:int,global_idx:int)->int:
  fid:int=soa.funcid_arr[idx]
  pc:int=popcount_int(int(soa.free_arr[idx]))
  depth:int=soa.end_arr[idx]-soa.row_arr[idx]
  if depth<0:
    depth=0

  mark_gap:int=soa.mark2_arr[idx]-soa.mark1_arr[idx]
  if mark_gap<0:
    mark_gap=-mark_gap
  row_to_end:int=soa.end_arr[idx]-soa.row_arr[idx]
  if row_to_end<0:
    row_to_end=0
  row_to_mark1:int=soa.mark1_arr[idx]-soa.row_arr[idx]
  if row_to_mark1<0:
    row_to_mark1=0

  raw:int=0
  raw+=pc*12
  raw+=depth*7
  raw+=row_to_end*3

  if fid==26 or fid==27:
    raw+=96
  elif fid==19 or fid==22 or fid==23 or fid==24:
    raw+=72
  elif fid==20 or fid==21:
    raw+=56
  elif fid==17:
    raw+=42
  elif fid==14:
    raw+=36
  elif fid==0 or fid==4 or fid==5 or fid==12 or fid==16 or fid==18:
    raw+=20
  else:
    raw+=8

  if pc>=5:
    raw+=20
  elif pc>=4:
    raw+=12
  elif pc>=3:
    raw+=6

  if depth>=13:
    raw+=20
  elif depth>=11:
    raw+=12
  elif depth>=9:
    raw+=6

  if mark_gap>=3:
    raw+=8
  if row_to_mark1>=4:
    raw+=4

  tie:int=(global_idx*13 + soa.ijkl_arr[idx]*7 + fid*5 + pc*3 + depth) & 31
  key:int=raw*32 + tie
  if key<0:
    key=0
  if key>CHUNKSHAPE148_SCORE_KEY_MAX:
    key=CHUNKSHAPE148_SCORE_KEY_MAX
  return key

def chunkshape148_build_thresholds_from_hist(hist:List[int],total_records:int)->List[int]:
  thresholds:List[int]=[0]*8
  if total_records<=0:
    thresholds[7]=CHUNKSHAPE148_SCORE_KEY_MAX
    return thresholds

  b:int=0
  cum:int=0
  k:int=0
  while k<=CHUNKSHAPE148_SCORE_KEY_MAX:
    cum+=hist[k]
    while b<7:
      target:int=(total_records*(b+1))//8
      if target<=0:
        target=1
      if cum>=target:
        thresholds[b]=k
        b+=1
      else:
        break
    k+=1

  while b<7:
    thresholds[b]=CHUNKSHAPE148_SCORE_KEY_MAX
    b+=1
  thresholds[7]=CHUNKSHAPE148_SCORE_KEY_MAX
  return thresholds

def chunkshape148_bucket_from_key(key:int,thresholds:List[int])->int:
  b:int=0
  while b<7:
    if key<=thresholds[b]:
      return b
    b+=1
  return 7

def chunkshape148_lane_from_key(key:int)->int:
  lane:int=key&CHUNKSHAPE148_LANE_MASK
  if lane<0:
    lane=0
  if lane>=CHUNKSHAPE148_LANE_COUNT:
    lane=lane&CHUNKSHAPE148_LANE_MASK
  return lane

def chunkshape148_make_quotas(rem_counts:List[int],total_remaining:int,m_target:int)->List[int]:
  quotas:List[int]=[0]*8
  if total_remaining<=0 or m_target<=0:
    return quotas

  b:int=0
  quota_sum:int=0
  while b<8:
    q:int=(rem_counts[b]*m_target)//total_remaining
    if q>rem_counts[b]:
      q=rem_counts[b]
    quotas[b]=q
    quota_sum+=q
    b+=1

  while quota_sum<m_target:
    best:int=-1
    best_room:int=-1
    b=0
    while b<8:
      room:int=rem_counts[b]-quotas[b]
      if room>best_room:
        best_room=room
        best=b
      b+=1
    if best<0 or best_room<=0:
      break
    quotas[best]+=1
    quota_sum+=1

  return quotas

def build_chunkshape148_reordered_bin(
  N:int,
  fname:str,
  preset_queens:int,
  gpu_block:int=32,
  gpu_max_blocks:int=484,
  gpu_log_level:int=0
)->Tuple[str,int,int]:
  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  STEPS:int=BLOCK*MAX_BLOCKS
  if STEPS<=0:
    STEPS=15488

  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  n_chunks:int=0
  if total_records>0:
    n_chunks=(total_records+STEPS-1)//STEPS

  out_fname:str=chunkshape148_reorder_output_fname(N,preset_queens,BLOCK,MAX_BLOCKS)
  progress_fname:str=f"progress_N{N}_{preset_queens}_chunkshape148_{CHUNKSHAPE148_REORDER_VERSION}_{BROAD_MARKDIST_TAIL_REORDER_VERSION}_{broad_markdist_tail_variant_tag()}_{funcid_reorder_run_param_tag(BLOCK,MAX_BLOCKS)}_sim.tsv"

  if gpu_log_level>=1:
    print(f"[chunkshape148-build-config] N={N} source={fname} records={total_records} chunks={n_chunks} steps={STEPS} bucket_run={chunkshape148_bucket_run_value()} iter_sort={chunkshape148_iter_sort_value()} sort_group={chunkshape148_sort_group_chunks()} output={out_fname} progress={progress_fname} reason={CHUNKSHAPE148_DEFAULT_REASON}")

  with open(progress_fname,"w") as pf:
    lane_header:str=""
    lane_i:int=0
    while lane_i<CHUNKSHAPE148_LANE_COUNT:
      lane_header+=f"\tl{lane_i}"
      lane_i+=1
    pf.write("N\tpreset\tchunk\tout_records\ttotal_records\telapsed\telapsed_ms\tb0\tb1\tb2\tb3\tb4\tb5\tb6\tb7"+lane_header+"\n")

  if total_records<=0:
    truncate_plain_bin(out_fname)
    rev386_validation_helpers.write_stream_done_count(out_fname+".done",0)
    return out_fname,0,0

  data:str=""
  with open(fname,"rb") as f:
    data=f.read()

  expected_bytes:int=total_records*16
  if len(data)<expected_bytes:
    print(f"[chunkshape148-warning] source byte count shorter than expected: bytes={len(data)} expected={expected_bytes}")
    total_records=len(data)//16
    n_chunks=(total_records+STEPS-1)//STEPS

  truncate_plain_bin(out_fname)
  rev386_validation_helpers.write_stream_done_count(out_fname+".done",0)

  score_key_by_idx:List[int]=[0]*total_records
  key_hist:List[int]=[0]*(CHUNKSHAPE148_SCORE_KEY_MAX+1)
  off:int=0
  classify_chunk:int=0
  key_min:int=CHUNKSHAPE148_SCORE_KEY_MAX
  key_max:int=0
  while off<total_records:
    m:int=STEPS
    remain:int=total_records-off
    if remain<m:
      m=remain

    chunk_constellations:List[Dict[str,int]]=[]
    i:int=0
    while i<m:
      p:int=(off+i)*16
      ld:int=read_uint32_le(data[p:p+4])
      rd:int=read_uint32_le(data[p+4:p+8])
      col:int=read_uint32_le(data[p+8:p+12])
      startijkl:int=read_uint32_le(data[p+12:p+16])
      chunk_constellations.append({"ld":ld,"rd":rd,"col":col,"startijkl":startijkl,"solutions":0})
      i+=1

    soa:TaskSoA=TaskSoA(m)
    w_arr:List[u64]=[u64(0)]*m
    build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)

    i=0
    while i<m:
      key:int=chunkshape148_score_key_from_soa(soa,i,off+i)
      if key<0:
        key=0
      if key>CHUNKSHAPE148_SCORE_KEY_MAX:
        key=CHUNKSHAPE148_SCORE_KEY_MAX
      score_key_by_idx[off+i]=key
      key_hist[key]+=1
      if key<key_min:
        key_min=key
      if key>key_max:
        key_max=key
      i+=1

    if gpu_log_level>=2:
      print(f"[chunkshape148-classify-chunk] N={N} chunk={classify_chunk} off={off} m={m}")
    off+=m
    classify_chunk+=1

  score_thresholds:List[int]=chunkshape148_build_thresholds_from_hist(key_hist,total_records)
  bucket_counts:List[int]=[0]*8
  lane_counts:List[int]=[0]*CHUNKSHAPE148_LANE_COUNT
  idx_count:int=0
  while idx_count<total_records:
    b0:int=chunkshape148_bucket_from_key(score_key_by_idx[idx_count],score_thresholds)
    lane0:int=chunkshape148_lane_from_key(score_key_by_idx[idx_count])
    bucket_counts[b0]+=1
    lane_counts[lane0]+=1
    idx_count+=1

  if gpu_log_level>=1:
    print(f"[chunkshape148-score-key] N={N} records={total_records} key_min={key_min} key_max={key_max} t0={score_thresholds[0]} t1={score_thresholds[1]} t2={score_thresholds[2]} t3={score_thresholds[3]} t4={score_thresholds[4]} t5={score_thresholds[5]} t6={score_thresholds[6]}")
    print(f"[chunkshape148-score-buckets] N={N} records={total_records} b0={bucket_counts[0]} b1={bucket_counts[1]} b2={bucket_counts[2]} b3={bucket_counts[3]} b4={bucket_counts[4]} b5={bucket_counts[5]} b6={bucket_counts[6]} b7={bucket_counts[7]}")
    lane_counts_text:str=""
    lane_i:int=0
    while lane_i<CHUNKSHAPE148_LANE_COUNT:
      lane_counts_text+=f" l{lane_i}={lane_counts[lane_i]}"
      lane_i+=1
    print(f"[chunkshape148-lanes] N={N} records={total_records}{lane_counts_text}")

  bucket_lane_indices:List[List[int]]=[]
  flat:int=0
  while flat<(8*CHUNKSHAPE148_LANE_COUNT):
    one:List[int]=[]
    bucket_lane_indices.append(one)
    flat+=1

  out_ch:int=0
  staged_total:int=0
  while out_ch<n_chunks:
    base:int=0
    while base*n_chunks<STEPS:
      src_ch:int=0
      while src_ch<n_chunks:
        rem:int=(src_ch+out_ch)%n_chunks
        within:int=base*n_chunks+rem
        if within<STEPS:
          idx:int=src_ch*STEPS+within
          if idx<total_records:
            bucket:int=chunkshape148_bucket_from_key(score_key_by_idx[idx],score_thresholds)
            lane_val:int=chunkshape148_lane_from_key(score_key_by_idx[idx])
            bucket_lane_indices[bucket*CHUNKSHAPE148_LANE_COUNT+lane_val].append(idx)
            staged_total+=1
        src_ch+=1
      base+=1
    out_ch+=1

  if staged_total!=total_records:
    print(f"[chunkshape148-warning] staged count mismatch: staged={staged_total} source={total_records}")

  bucket_lane_pos:List[int]=[0]*(8*CHUNKSHAPE148_LANE_COUNT)
  bucket_lane_rem:List[int]=[0]*(8*CHUNKSHAPE148_LANE_COUNT)
  bucket_rem:List[int]=[0]*8
  b:int=0
  while b<8:
    lane:int=0
    while lane<CHUNKSHAPE148_LANE_COUNT:
      flat=b*CHUNKSHAPE148_LANE_COUNT+lane
      cnt:int=len(bucket_lane_indices[flat])
      bucket_lane_rem[flat]=cnt
      bucket_rem[b]+=cnt
      lane+=1
    b+=1

  interleave_order:List[int]=[7,0,6,1,5,2,4,3]
  bucket_run:int=chunkshape148_bucket_run_value()  # 339
  iter_sort_mode:int=chunkshape148_iter_sort_value()  # 345
  sort_group_chunks:int=chunkshape148_sort_group_chunks()  # 345
  group_picked:List[int]=[]  # 345: picked indices buffered for one launch group
  group_chunks_held:int=0
  group_index:int=0

  written_total:int=0
  out_ch=0
  with open(out_fname,"ab") as out:
    while out_ch<n_chunks:
      t0:datetime=datetime.now()
      m_target:int=STEPS
      total_remaining:int=total_records-written_total
      if total_remaining<m_target:
        m_target=total_remaining

      quotas:List[int]=chunkshape148_make_quotas(bucket_rem,total_remaining,m_target)
      written_by_bucket:List[int]=[0]*8
      written_by_lane:List[int]=[0]*CHUNKSHAPE148_LANE_COUNT
      written_chunk:int=0

      quartet_index:int=out_ch//4
      octet_first_pair_phase_bias:int=0
      if (quartet_index&1)==0 and (out_ch&3)<2 and (((quartet_index+1)*4)+1)<n_chunks:
        octet_first_pair_phase_bias=29

      while written_chunk<m_target:
        made:int=0
        oi:int=0
        while oi<8:
          order_pos:int=(oi+out_ch)%8
          b=interleave_order[order_pos]
          # 339: emit up to bucket_run records from this bucket before
          # rotating. bucket_run==1 is byte-for-byte the 276-338 behaviour:
          # the loop body below is unchanged, it simply runs once.
          rep:int=0
          while rep<bucket_run:
            if quotas[b]<=0:
              break
            pair_phase_bias:int=0
            if (out_ch&1)==0:
              pair_phase_bias=11 if (out_ch&3)==0 else 1
            phase_seed:int=(out_ch*11 + quartet_index*17 + b*13 + pair_phase_bias + octet_first_pair_phase_bias) & CHUNKSHAPE148_LANE_MASK
            start_lane:int=(phase_seed + written_by_bucket[b]*5) & CHUNKSHAPE148_LANE_MASK
            found:int=-1
            scan:int=0
            while scan<CHUNKSHAPE148_LANE_COUNT:
              lane=(start_lane+scan) & CHUNKSHAPE148_LANE_MASK
              flat=b*CHUNKSHAPE148_LANE_COUNT+lane
              if bucket_lane_rem[flat]>0:
                found=lane
                break
              scan+=1
            if found<0:
              break
            flat=b*CHUNKSHAPE148_LANE_COUNT+found
            pick_idx:int=bucket_lane_indices[flat][bucket_lane_pos[flat]]
            # 345: buffer the pick instead of writing it here. The selection
            # rules below are byte-for-byte the 344 ones, so membership is
            # unchanged; only the eventual write order can differ.
            group_picked.append(pick_idx)
            bucket_lane_pos[flat]+=1
            bucket_lane_rem[flat]-=1
            bucket_rem[b]-=1
            quotas[b]-=1
            written_by_bucket[b]+=1
            written_by_lane[found]+=1
            written_chunk+=1
            made+=1
            rep+=1
            if written_chunk>=m_target:
              break
          if written_chunk>=m_target:
            break
          oi+=1
        if made==0:
          break

      written_total+=written_chunk
      t1:datetime=datetime.now()
      elapsed_text:str=str(t1-t0)[:-3]
      elapsed_ms:int=stream_elapsed_text_to_ms(elapsed_text)
      with open(progress_fname,"a") as pf:
        lane_values:str=""
        lane_i:int=0
        while lane_i<CHUNKSHAPE148_LANE_COUNT:
          lane_values+=f"\t{written_by_lane[lane_i]}"
          lane_i+=1
        pf.write(f"{N}\t{preset_queens}\t{out_ch}\t{written_chunk}\t{total_records}\t{elapsed_text}\t{elapsed_ms}\t{written_by_bucket[0]}\t{written_by_bucket[1]}\t{written_by_bucket[2]}\t{written_by_bucket[3]}\t{written_by_bucket[4]}\t{written_by_bucket[5]}\t{written_by_bucket[6]}\t{written_by_bucket[7]}"+lane_values+"\n")
      if gpu_log_level>=2:
        lane_debug:str=""
        lane_i:int=0
        while lane_i<CHUNKSHAPE148_LANE_COUNT:
          lane_debug+=f" l{lane_i}={written_by_lane[lane_i]}"
          lane_i+=1
        print(f"[chunkshape148-build-chunk] N={N} chunk={out_ch} written={written_chunk} total_written={written_total} b0={written_by_bucket[0]} b1={written_by_bucket[1]} b2={written_by_bucket[2]} b3={written_by_bucket[3]} b4={written_by_bucket[4]} b5={written_by_bucket[5]} b6={written_by_bucket[6]} b7={written_by_bucket[7]}{lane_debug}")
      out_ch+=1

      # 345: flush one launch group. The boundary is pinned to
      # CHUNKSHAPE148_SORT_GROUP output chunks, which is exactly one GPU
      # launch, and the group is also flushed when the source runs out.
      group_chunks_held+=1
      if group_chunks_held>=sort_group_chunks or out_ch>=n_chunks or written_total>=total_records:
        ordered:List[int]=chunkshape148_reorder_group(group_picked,score_key_by_idx,iter_sort_mode,STEPS)
        if len(ordered)!=len(group_picked):
          print(f"[chunkshape148-warning] group reorder changed length: in={len(group_picked)} out={len(ordered)}")
        gi:int=0
        while gi<len(ordered):
          pick_p:int=ordered[gi]*16
          out.write(data[pick_p:pick_p+16])
          gi+=1
        if gpu_log_level>=1:
          gk_min:int=CHUNKSHAPE148_SCORE_KEY_MAX
          gk_max:int=0
          gi=0
          while gi<len(ordered):
            gk:int=score_key_by_idx[ordered[gi]]
            if gk<gk_min:
              gk_min=gk
            if gk>gk_max:
              gk_max=gk
            gi+=1
          head_key:int=score_key_by_idx[ordered[0]] if len(ordered)>0 else 0
          tail_key:int=score_key_by_idx[ordered[len(ordered)-1]] if len(ordered)>0 else 0
          print(f"[chunkshape148-group-flush] N={N} group={group_index} chunks={group_chunks_held} records={len(ordered)} iter_sort={iter_sort_mode} key_min={gk_min} key_max={gk_max} head_key={head_key} tail_key={tail_key}")
        group_picked=[0]*0
        group_chunks_held=0
        group_index+=1

  rev386_validation_helpers.write_stream_done_count(out_fname+".done",written_total)
  reordered_records:int=rev386_validation_helpers.count_constellations_bin_records(out_fname)
  if written_total!=total_records:
    print(f"[chunkshape148-warning] record count mismatch: written={written_total} source={total_records}")
  if reordered_records!=written_total:
    print(f"[chunkshape148-warning] output count mismatch: file_records={reordered_records} written={written_total}")
  if gpu_log_level>=1:
    print(f"[chunkshape148-build-summary] N={N} records={reordered_records} chunks={n_chunks} output={out_fname} progress={progress_fname} valid={1 if rev386_validation_helpers.validate_bin_file(out_fname) else 0}")

  return out_fname,reordered_records,n_chunks

def broad_markdist_tail_subcell_index(broad:int,risk:int,tail:int)->int:
  return (broad*5+risk)*3+tail

def make_broad_markdist_tail_subcell_buffers()->List[List[Dict[str,int]]]:
  out:List[List[Dict[str,int]]]=[]
  i:int=0
  while i<75:
    one:List[Dict[str,int]]=[]
    out.append(one)
    i+=1
  return out

def broad_markdist_tail_bucket(fid:int,broad:int,risk:int)->int:
  if fid==17:
    return 0
  if broad==3 and risk==2:
    return 1
  return 2

def broad_markdist_tail_phase_group_id(subcell:int,broad:int,risk:int,tail:int)->int:
  gid:int=subcell
  if broad_markdist_tail_use_phase_mix():
    gid+=broad*BROAD_MARKDIST_TAIL_CELL_SALT
    gid+=risk*BROAD_MARKDIST_TAIL_RISK_SALT
    if tail==0:
      gid+=broad_markdist_tail_phase_salt_value()
    elif tail==1:
      gid+=broad_markdist_tail_phase_salt_value()*2
  else:
    if tail==0 or tail==1:
      gid+=broad_markdist_tail_phase_salt_value()
  return gid

def analyze_broad_markdist_tail_summary_from_soa(soa:TaskSoA,m:int)->List[int]:
  out:List[int]=[0]*4
  i:int=0
  while i<m:
    fid:int=soa.funcid_arr[i]
    broad:int=funcid_reorder_bucket(fid)
    vals:List[int]=funcid_mark_effective_values_from_soa(soa,i)
    risk:int=funcid_markdist_risk_bucket(fid,vals[2],vals[3])
    if broad<0 or broad>4:
      broad=4
    if risk<0 or risk>4:
      risk=4
    score:int=0
    if fid==17:
      out[0]+=1
      score+=4
    if broad==3 and risk==2:
      out[1]+=1
      score+=3
    if risk==2:
      out[2]+=1
      score+=1
    out[3]+=score
    i+=1
  return out

def analyze_broad_markdist_tail_summary(N:int,chunk_constellations:List[Dict[str,int]])->List[int]:
  m:int=len(chunk_constellations)
  out:List[int]=[0]*4
  if m<=0:
    return out
  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)
  out=analyze_broad_markdist_tail_summary_from_soa(soa,m)
  return out

def stream_broad_markdist_tail_reorder_progress_header()->str:
  h:str=stream_broad_markdist_reorder_progress_header().strip()
  h+="\ttail_funcid17_count"
  h+="\ttail_cell_G_H_count"
  h+="\ttail_markrisk_H_count"
  h+="\ttail_proxy_sum"
  h+="\ttail_proxy_avg"
  h+="\n"
  return h

def stream_broad_markdist_tail_summary_suffix(tail_stats:List[int],m:int)->str:
  f17:int=0
  gh:int=0
  hcnt:int=0
  proxy:int=0
  if len(tail_stats)>0:
    f17=tail_stats[0]
  if len(tail_stats)>1:
    gh=tail_stats[1]
  if len(tail_stats)>2:
    hcnt=tail_stats[2]
  if len(tail_stats)>3:
    proxy=tail_stats[3]
  return f"\t{f17}\t{gh}\t{hcnt}\t{proxy}\t{format_ratio_3(proxy,m)}"

def append_stream_broad_markdist_tail_reorder_progress(progress_fname:str,N:int,preset_queens:int,chunk_index:int,off:int,m:int,BLOCK:int,MAX_BLOCKS:int,STEPS:int,gpu_sort_mode:int,elapsed_text:str,elapsed_ms:int,total_records:int,stats:List[int],risk_stats:List[int],cell_stats:List[int],tail_stats:List[int])->None:
  done_records:int=off+m
  remaining_records:int=total_records-done_records
  if remaining_records<0:
    remaining_records=0
  with open(progress_fname,"a") as f:
    f.write(f"{N}\t{preset_queens}\t{chunk_index}\t{off}\t{m}\t{BLOCK}\t{MAX_BLOCKS}\t{STEPS}\t{gpu_sort_mode}\t{elapsed_text}\t{elapsed_ms}\t{0}\t{0}\t{done_records}\t{total_records}\t{remaining_records}")
    f.write(stream_measure2_stats_suffix(stats,m))
    f.write(stream_funcid_reorder_risk_suffix(stats,m))
    f.write(stream_funcid_markdist_risk_reorder_suffix(risk_stats,m))
    f.write(stream_broad_markdist_cell_suffix(cell_stats))
    f.write(stream_broad_markdist_tail_summary_suffix(tail_stats,m))
    f.write("\n")

def build_broad_markdist_tail_reorder_subcell_bins(N:int,fname:str,preset_queens:int,BLOCK:int,MAX_BLOCKS:int,gpu_log_level:int=0)->List[int]:
  STEPS:int=BLOCK*MAX_BLOCKS
  if STEPS<=0:
    STEPS=15488

  subcell:int=0
  while subcell<75:
    cell:int=subcell//3
    broad:int=cell//5
    risk:int=cell%5
    tail:int=subcell%3
    truncate_plain_bin(broad_markdist_tail_reorder_subcell_fname(N,preset_queens,broad,risk,tail))
    subcell+=1

  counts:List[int]=[0]*75
  chunk_index:int=0
  _read_uint32_le=read_uint32_le

  if gpu_log_level>=1:
    print(f"[broadmarktail-reorder-subcell-config] N={N} bin={fname} steps={STEPS} reason={BROAD_MARKDIST_TAIL_REORDER_DEFAULT_REASON}")

  with open(fname,"rb") as f:
    while True:
      chunk_constellations:List[Dict[str,int]]=[]
      i:int=0
      while i<STEPS:
        raw:str=f.read(16)
        if len(raw)<16:
          break
        ld:int=_read_uint32_le(raw[0:4])
        rd:int=_read_uint32_le(raw[4:8])
        col:int=_read_uint32_le(raw[8:12])
        startijkl:int=_read_uint32_le(raw[12:16])
        chunk_constellations.append({"ld":ld,"rd":rd,"col":col,"startijkl":startijkl,"solutions":0})
        i+=1

      m:int=len(chunk_constellations)
      if m==0:
        break

      soa:TaskSoA=TaskSoA(m)
      w_arr:List[u64]=[u64(0)]*m
      build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)

      buckets:List[List[Dict[str,int]]]=make_broad_markdist_tail_subcell_buffers()
      i=0
      while i<m:
        fid:int=soa.funcid_arr[i]
        broad=funcid_reorder_bucket(fid)
        vals:List[int]=funcid_mark_effective_values_from_soa(soa,i)
        risk=funcid_markdist_risk_bucket(fid,vals[2],vals[3])
        if broad<0 or broad>4:
          broad=4
        if risk<0 or risk>4:
          risk=4
        tail=broad_markdist_tail_bucket(fid,broad,risk)
        subcell=broad_markdist_tail_subcell_index(broad,risk,tail)
        buckets[subcell].append(chunk_constellations[i])
        counts[subcell]+=1
        i+=1

      subcell=0
      while subcell<75:
        if len(buckets[subcell])>0:
          cell=subcell//3
          broad=cell//5
          risk=cell%5
          tail=subcell%3
          append_constellations_bin(broad_markdist_tail_reorder_subcell_fname(N,preset_queens,broad,risk,tail),buckets[subcell])
        subcell+=1

      if gpu_log_level>=2:
        tail_stats:List[int]=analyze_broad_markdist_tail_summary_from_soa(soa,m)
        print(f"[broadmarktail-reorder-subcell-chunk] chunk={chunk_index} m={m} funcid17={tail_stats[0]} cell_G_H={tail_stats[1]} markrisk_H={tail_stats[2]} proxy_avg={format_ratio_3(tail_stats[3],m)}")
      chunk_index+=1

  if gpu_log_level>=1:
    total:int=0
    subcell=0
    while subcell<75:
      total+=counts[subcell]
      subcell+=1
    print(f"[broadmarktail-reorder-subcell-summary] N={N} records={total} funcid17={counts[broad_markdist_tail_subcell_index(3,0,0)]+counts[broad_markdist_tail_subcell_index(3,1,0)]+counts[broad_markdist_tail_subcell_index(3,2,0)]+counts[broad_markdist_tail_subcell_index(3,3,0)]+counts[broad_markdist_tail_subcell_index(3,4,0)]} cell_G_H={counts[broad_markdist_tail_subcell_index(3,2,0)]+counts[broad_markdist_tail_subcell_index(3,2,1)]+counts[broad_markdist_tail_subcell_index(3,2,2)]}")

  return counts

def broad_markdist_tail_make_subcell_quotas(rem_counts:List[int],total_remaining:int,m_target:int)->List[int]:
  quotas:List[int]=[0]*75
  if total_remaining<=0 or m_target<=0:
    return quotas

  cell_rem:List[int]=[0]*25
  subcell:int=0
  while subcell<75:
    cell:int=subcell//3
    cell_rem[cell]+=rem_counts[subcell]
    subcell+=1

  cell_quotas:List[int]=broad_markdist_make_cell_quotas(cell_rem,total_remaining,m_target)

  cell=0
  while cell<25:
    cq:int=cell_quotas[cell]
    if cq>0 and cell_rem[cell]>0:
      sub_rem:List[int]=[0]*5
      sub_rem[0]=rem_counts[cell*3]
      sub_rem[1]=rem_counts[cell*3+1]
      sub_rem[2]=rem_counts[cell*3+2]
      sub_q:List[int]=funcid_reorder_make_quotas(sub_rem,cell_rem[cell],cq)
      quotas[cell*3]=sub_q[0]
      quotas[cell*3+1]=sub_q[1]
      quotas[cell*3+2]=sub_q[2]
    cell+=1

  qsum:int=0
  subcell=0
  while subcell<75:
    qsum+=quotas[subcell]
    subcell+=1
  while qsum<m_target:
    best:int=-1
    best_room:int=-1
    subcell=0
    while subcell<75:
      room:int=rem_counts[subcell]-quotas[subcell]
      if room>best_room:
        best_room=room
        best=subcell
      subcell+=1
    if best<0 or best_room<=0:
      break
    quotas[best]+=1
    qsum+=1

  return quotas

def interleave_broad_markdist_tail_subparts(part_f17:List[Dict[str,int]],part_gh:List[Dict[str,int]],part_r:List[Dict[str,int]],m_target:int,cell:int,chunk_index:int)->List[Dict[str,int]]:
  out:List[Dict[str,int]]=[]
  i17:int=0
  ig:int=0
  ir:int=0
  phase:int=0
  if broad_markdist_tail_use_rotating_interleave():
    phase=(chunk_index+cell)%4
  while len(out)<m_target:
    progressed:bool=False

    if phase==0:
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if i17<len(part_f17) and len(out)<m_target:
        out.append(part_f17[i17])
        i17+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if ig<len(part_gh) and len(out)<m_target:
        out.append(part_gh[ig])
        ig+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
    elif phase==1:
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if ig<len(part_gh) and len(out)<m_target:
        out.append(part_gh[ig])
        ig+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if i17<len(part_f17) and len(out)<m_target:
        out.append(part_f17[i17])
        i17+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
    elif phase==2:
      if i17<len(part_f17) and len(out)<m_target:
        out.append(part_f17[i17])
        i17+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if ig<len(part_gh) and len(out)<m_target:
        out.append(part_gh[ig])
        ig+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
    else:
      if ig<len(part_gh) and len(out)<m_target:
        out.append(part_gh[ig])
        ig+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if i17<len(part_f17) and len(out)<m_target:
        out.append(part_f17[i17])
        i17+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True
      if ir<len(part_r) and len(out)<m_target:
        out.append(part_r[ir])
        ir+=1
        progressed=True

    if not progressed:
      break
  return out

def build_broad_markdist_tail_reordered_bin(
  N:int,
  fname:str,
  preset_queens:int,
  gpu_block:int=32,
  gpu_max_blocks:int=484,
  gpu_log_level:int=0,
  gpu_sort_mode:int=-1
)->Tuple[str,int,int]:

  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  STEPS:int=BLOCK*MAX_BLOCKS
  if STEPS<=0:
    STEPS=15488

  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  counts:List[int]=build_broad_markdist_tail_reorder_subcell_bins(N,fname,preset_queens,BLOCK,MAX_BLOCKS,gpu_log_level)
  counted_records:int=0
  subcell:int=0
  while subcell<75:
    counted_records+=counts[subcell]
    subcell+=1
  if counted_records!=total_records:
    print(f"[broadmarktail-reorder-warning] subcell count mismatch: counted={counted_records} total_records={total_records}")
    total_records=counted_records

  reorder_fname:str=broad_markdist_tail_reorder_output_fname(N,preset_queens,BLOCK,MAX_BLOCKS)
  truncate_plain_bin(reorder_fname)

  progress_fname:str=f"progress_N{N}_{preset_queens}_stream_broadmarktail_reorder_{BROAD_MARKDIST_TAIL_REORDER_VERSION}_{broad_markdist_tail_variant_tag()}_{funcid_reorder_run_param_tag(BLOCK,MAX_BLOCKS)}_sim.tsv"
  with open(progress_fname,"w") as pf:
    pf.write(stream_broad_markdist_tail_reorder_progress_header())

  rem_counts:List[int]=[0]*75
  read_offsets:List[int]=[0]*75
  subcell_buffers:List[List[Dict[str,int]]]=make_broad_markdist_tail_subcell_buffers()
  subcell=0
  while subcell<75:
    rem_counts[subcell]=counts[subcell]
    read_offsets[subcell]=0
    subcell+=1

  off:int=0
  chunk_index:int=0
  total_remaining:int=total_records

  if gpu_log_level>=1:
    print(f"[broadmarktail-reorder-build-config] N={N} records={total_records} steps={STEPS} output={reorder_fname} progress={progress_fname} param={funcid_reorder_run_param_tag(BLOCK,MAX_BLOCKS)} window_mult={FUNCID_REORDER_V2_WINDOW_MULT} phase_jump={FUNCID_REORDER_V2_PHASE_JUMP} weak_tail_window_boost={broad_markdist_tail_window_boost_value()} tail_variant={broad_markdist_tail_variant_tag()} reason={BROAD_MARKDIST_TAIL_REORDER_DEFAULT_REASON}")

  while total_remaining>0:
    m_target:int=STEPS
    if total_remaining<STEPS:
      m_target=total_remaining

    quotas:List[int]=broad_markdist_tail_make_subcell_quotas(rem_counts,total_remaining,m_target)
    cell_quotas:List[int]=[0]*25
    broad_quotas:List[int]=[0]*5
    subcell=0
    while subcell<75:
      cell:int=subcell//3
      broad:int=cell//5
      cell_quotas[cell]+=quotas[subcell]
      broad_quotas[broad]+=quotas[subcell]
      subcell+=1

    t0:datetime=datetime.now()

    parts:List[List[Dict[str,int]]]=make_broad_markdist_tail_subcell_buffers()
    subcell=0
    while subcell<75:
      q:int=quotas[subcell]
      if q>0:
        cell=subcell//3
        broad=cell//5
        risk:int=cell%5
        tail:int=subcell%3
        target:int=q*FUNCID_REORDER_V2_WINDOW_MULT
        if tail==0 or tail==1:
          target=target*broad_markdist_tail_window_boost_value()
        if target<q:
          target=q
        if target>rem_counts[subcell]:
          target=rem_counts[subcell]
        fname_subcell:str=broad_markdist_tail_reorder_subcell_fname(N,preset_queens,broad,risk,tail)
        newbuf:List[Dict[str,int]]=[]
        subcell_buffers[subcell],read_offsets[subcell]=fill_constellation_buffer_from_bin_range(fname_subcell,subcell_buffers[subcell],read_offsets[subcell],target)
        group_id:int=broad_markdist_tail_phase_group_id(subcell,broad,risk,tail)
        parts[subcell],newbuf=take_striped_records_from_buffer(subcell_buffers[subcell],q,chunk_index,group_id)
        subcell_buffers[subcell]=newbuf
        rem_counts[subcell]-=len(parts[subcell])
        if rem_counts[subcell]<0:
          rem_counts[subcell]=0
      subcell+=1

    cell_parts:List[List[Dict[str,int]]]=make_broad_markdist_cell_buffers()
    cell=0
    while cell<25:
      qcell:int=cell_quotas[cell]
      cell_parts[cell]=interleave_broad_markdist_tail_subparts(parts[cell*3],parts[cell*3+1],parts[cell*3+2],qcell,cell,chunk_index)
      cell+=1

    chunk_constellations:List[Dict[str,int]]=interleave_broad_markdist_secondary_parts(cell_parts,broad_quotas,m_target)
    m:int=len(chunk_constellations)
    if m==0:
      break

    append_constellations_bin(reorder_fname,chunk_constellations)
    stats:List[int]=analyze_stream_chunk_input_stats(N,chunk_constellations)
    risk_stats:List[int]=analyze_markdist_risk_stats(N,chunk_constellations)
    cell_stats:List[int]=analyze_broad_markdist_cell_stats(N,chunk_constellations)
    tail_stats:List[int]=analyze_broad_markdist_tail_summary(N,chunk_constellations)
    t1:datetime=datetime.now()
    elapsed_text:str=str(t1-t0)[:-3]
    elapsed_ms:int=stream_elapsed_text_to_ms(elapsed_text)
    append_stream_broad_markdist_tail_reorder_progress(progress_fname,N,preset_queens,chunk_index,off,m,BLOCK,MAX_BLOCKS,STEPS,gpu_sort_mode,elapsed_text,elapsed_ms,total_records,stats,risk_stats,cell_stats,tail_stats)

    if gpu_log_level>=2:
      print(f"[broadmarktail-reorder-build-chunk] chunk={chunk_index} off={off} m={m} B={stats[18+26]+stats[18+27]} A={stats[18+19]+stats[18+22]+stats[18+23]+stats[18+24]} C={stats[18+20]+stats[18+21]} G={stats[18+0]+stats[18+4]+stats[18+5]+stats[18+12]+stats[18+16]+stats[18+17]+stats[18+18]} O={m-(stats[18+26]+stats[18+27]+stats[18+19]+stats[18+22]+stats[18+23]+stats[18+24]+stats[18+20]+stats[18+21]+stats[18+0]+stats[18+4]+stats[18+5]+stats[18+12]+stats[18+16]+stats[18+17]+stats[18+18])} X={risk_stats[0]} T={risk_stats[1]} H={risk_stats[2]} M={risk_stats[3]} R={risk_stats[4]} funcid17={tail_stats[0]} cell_G_H={tail_stats[1]} tail_proxy_avg={format_ratio_3(tail_stats[3],m)}")

    off+=m
    chunk_index+=1
    total_remaining=total_records-off

  rev386_validation_helpers.write_stream_done_count(reorder_fname+".done",off)
  reordered_records:int=rev386_validation_helpers.count_constellations_bin_records(reorder_fname)
  if gpu_log_level>=1:
    print(f"[broadmarktail-reorder-build-summary] N={N} records={reordered_records} chunks={chunk_index} output={reorder_fname} progress={progress_fname} valid={1 if rev386_validation_helpers.validate_bin_file(reorder_fname) else 0}")

  return reorder_fname,reordered_records,chunk_index

def exec_solutions_gpu_bin_stream_funcid_reorder(
  N:int,
  fname:str,
  preset_queens:int,
  gpu_block:int=32,
  gpu_max_blocks:int=484,
  gpu_log_level:int=0,
  gpu_sort_mode:int=-1,
  cross_stripe_safe:bool=CROSS_STRIPE_SAFE_DEFAULT,
  chunk_only:bool=False,
  debug_chunk_start:int=0,
  debug_chunk_count:int=1,
  chunk_list_spec:str="",
  progress_suffix:str="",
  worker_id:int=0,
  worker_count:int=1
)->int:

  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  STEPS:int=BLOCK*MAX_BLOCKS
  if STEPS<=0:
    STEPS=15488

  if worker_count<=0:
    print(f"[worker-warning] invalid worker_count={worker_count}; using 1")
    worker_count=1
  if worker_id<0:
    print(f"[worker-warning] invalid worker_id={worker_id}; using 0")
    worker_id=0
  if worker_id>=worker_count:
    print(f"[worker-error] worker_id must be smaller than worker_count: worker_id={worker_id} worker_count={worker_count}")
    return 0

  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  run_param_tag:str=funcid_reorder_run_param_tag(BLOCK,MAX_BLOCKS)
  progress_fname:str=f"progress_N{N}_{preset_queens}_stream_funcid_reorder_v2_{run_param_tag}.tsv"
  if progress_suffix!="":
    progress_fname=f"progress_N{N}_{preset_queens}_stream_funcid_reorder_v2_{run_param_tag}_{progress_suffix}.tsv"
  if worker_count>1:
    if progress_suffix!="":
      progress_fname=f"progress_N{N}_{preset_queens}_stream_funcid_reorder_v2_{run_param_tag}_{progress_suffix}_worker{worker_id}of{worker_count}.tsv"
    else:
      progress_fname=f"progress_N{N}_{preset_queens}_stream_funcid_reorder_v2_{run_param_tag}_worker{worker_id}of{worker_count}.tsv"
  with open(progress_fname,"w") as pf:
    pf.write(stream_funcid_reorder_progress_header())

  selected_chunks:List[int]=parse_chunk_list_spec(chunk_list_spec)
  use_chunk_list:bool=(len(selected_chunks)>0)
  if chunk_only:
    if debug_chunk_start<0:
      debug_chunk_start=0
    if debug_chunk_count<=0:
      debug_chunk_count=1

  stop_after_chunk:int=-1
  if use_chunk_list:
    stop_after_chunk=chunk_list_max(selected_chunks)
  elif chunk_only:
    stop_after_chunk=debug_chunk_start+debug_chunk_count-1

  if gpu_log_level>=1:
    print(f"[funcid-reorder-v2-gpu-config] N={N} records={total_records} bin={fname} block={BLOCK} max_blocks={MAX_BLOCKS} steps={STEPS} sort_mode={gpu_sort_mode} chunk_only={1 if (chunk_only or use_chunk_list) else 0} chunk_start={debug_chunk_start} chunk_count={debug_chunk_count} chunk_list={chunk_list_to_string(selected_chunks)} worker={worker_id}/{worker_count} progress={progress_fname} param={funcid_reorder_param_tag()} window_mult={FUNCID_REORDER_V2_WINDOW_MULT} phase_jump={FUNCID_REORDER_V2_PHASE_JUMP} inner_log_level=0")

  gpu_total:int=0
  off:int=0
  chunk_index:int=0
  executed_chunks:int=0
  _read_uint32_le=read_uint32_le

  with open(fname,"rb") as f:
    while True:
      if stop_after_chunk>=0 and chunk_index>stop_after_chunk:
        break
      chunk_constellations:List[Dict[str,int]]=[]
      i:int=0
      while i<STEPS:
        raw:str=f.read(16)
        if len(raw)<16:
          break
        ld:int=_read_uint32_le(raw[0:4])
        rd:int=_read_uint32_le(raw[4:8])
        col:int=_read_uint32_le(raw[8:12])
        startijkl:int=_read_uint32_le(raw[12:16])
        chunk_constellations.append({"ld":ld,"rd":rd,"col":col,"startijkl":startijkl,"solutions":0})
        i+=1

      m:int=len(chunk_constellations)
      if m==0:
        break

      if chunk_only or use_chunk_list:
        run_this_chunk:bool=True
        if use_chunk_list:
          run_this_chunk=chunk_list_contains(selected_chunks,chunk_index)
        else:
          run_this_chunk=(chunk_index>=debug_chunk_start and chunk_index<debug_chunk_start+debug_chunk_count)
        if not run_this_chunk:
          if gpu_log_level>=2:
            print(f"[funcid-reorder-v2-gpu-chunk-skip] N={N} chunk={chunk_index} off={off} m={m}")
          off+=m
          chunk_index+=1
          continue

      if worker_count>1:
        run_worker_chunk:bool=((chunk_index % worker_count)==worker_id)
        if not run_worker_chunk:
          if gpu_log_level>=2:
            print(f"[funcid-reorder-v2-gpu-worker-skip] N={N} worker={worker_id}/{worker_count} chunk={chunk_index} off={off} m={m}")
          off+=m
          chunk_index+=1
          continue

      stats:List[int]=analyze_stream_chunk_input_stats(N,chunk_constellations)

      t0=datetime.now()
      if gpu_log_level>=1:
        print(f"[funcid-reorder-v2-gpu-chunk-start] N={N} worker={worker_id}/{worker_count} chunk={chunk_index} off={off} m={m}")

      inner_gpu_log_level:int=0
      exec_solutions(N,chunk_constellations,True,gpu_block,gpu_max_blocks,inner_gpu_log_level,gpu_sort_mode,cross_stripe_safe)

      chunk_total:int=0
      if m>0:
        chunk_total=chunk_constellations[0]["solutions"]
      gpu_total+=chunk_total
      executed_chunks+=1
      t1=datetime.now()
      elapsed_text:str=str(t1-t0)[:-3]
      elapsed_ms:int=stream_elapsed_text_to_ms(elapsed_text)
      append_stream_funcid_reorder_progress(progress_fname,N,preset_queens,chunk_index,off,m,BLOCK,MAX_BLOCKS,STEPS,gpu_sort_mode,elapsed_text,elapsed_ms,chunk_total,gpu_total,total_records,stats)
      if gpu_log_level>=1:
        print(f"[funcid-reorder-v2-gpu-chunk-end] N={N} worker={worker_id}/{worker_count} chunk={chunk_index} off={off} m={m} elapsed={elapsed_text} elapsed_ms={elapsed_ms} chunk_total={chunk_total} gpu_total={gpu_total}")

      off+=m
      chunk_index+=1

  if gpu_log_level>=1:
    print(f"[funcid-reorder-v2-gpu-summary] N={N} records={total_records} chunks={chunk_index} executed_chunks={executed_chunks} total={gpu_total} progress={progress_fname}")
    if worker_count>1:
      print(f"[worker-summary] N={N} worker={worker_id}/{worker_count} records={total_records} chunks={chunk_index} executed_chunks={executed_chunks} partial_total={gpu_total} progress={progress_fname}")

  return gpu_total

def exec_solutions_gpu_chunk_split145(
  N:int,
  chunk_constellations:List[Dict[str,int]],
  gpu_block:int=32,
  gpu_max_blocks:int=484,
  gpu_sort_mode:int=-1,
  cross_stripe_safe:bool=CROSS_STRIPE_SAFE_DEFAULT,
  split_mode:int=0,
  gpu_log_level:int=0,
  k_per_thread:int=1  # 292: constellations per GPU thread for the maxd14 grid-stride kernel
)->Tuple[int,List[int],List[int],str,int]:
  board_mask:int=(1<<N)-1

  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  if k_per_thread<=0:
    k_per_thread=1
  THREADS:int=BLOCK*MAX_BLOCKS
  if THREADS<=0:
    THREADS=15488
  STEPS:int=THREADS*k_per_thread

  m:int=len(chunk_constellations)
  soa:TaskSoA=TaskSoA(STEPS)
  w_arr:List[u64]=[u64(0)]*STEPS
  results:List[u64]=[u64(0)]*STEPS

  t0=datetime.now()
  build_soa_for_range(N,chunk_constellations,0,m,soa,w_arr)
  t1=datetime.now()
  stats:List[int]=analyze_stream_chunk_input_stats_from_soa(soa,w_arr,m)
  t2=datetime.now()

  d2base14_m:int=0
  d0_m:int=0
  i:int=0
  while i<m:
    fid:int=soa.funcid_arr[i]
    if fid==14:
      d2base14_m+=1
    if fid==26 or fid==27:
      d0_m+=1
    i+=1

  t3=datetime.now()

  board_mask_gpu:u32=u32(board_mask)
  n3_gpu:u32=u32(1)<<u32(N-3)
  n4_gpu:u32=u32(1)<<u32(N-4)
  chunk_total:int=0

  if gpu_log_level>=1:
    print(f"[split145-buckets] N={N} m={m} generic={m} d2base14={d2base14_m} d0={d0_m} rest=0 split_mode={split_mode} specialized=0")

  meta_next:List[u8]=[u8(1),u8(2),u8(3),u8(3),u8(2),u8(6),u8(2),u8(2),u8(0),u8(4),u8(5),u8(7),u8(13),u8(14),u8(14),u8(14),u8(17),u8(14),u8(14),u8(20),u8(21),u8(21),u8(21),u8(25),u8(21),u8(21),u8(26),u8(26)]

  if m>0:
    required_maxd:int=max_schedule_depth_of_tasks(soa,m,meta_next)
    selected_maxd:int=select_static_maxd(required_maxd)
    if gpu_log_level>=1:
      print(f"[maxd-dispatch] N={N} scope=split145 m={m} required_maxd={required_maxd} selected_MAXD={selected_maxd} schedule_words={packed_schedule_words_for_maxd(selected_maxd)} stack_bytes_per_thread={packed_stack_bytes_per_thread(selected_maxd)} capacity_check=OK")
    # 292: only kernel_dfs_iter_gpu_maxd14 supports the grid-stride K-batch
    # loop. When a chunk needs deeper schedule (rare; selected_maxd>14),
    # fall back to the original 1-task-per-thread launch so those kernels
    # (unmodified) keep covering every task in [0,m) correctly.
    GRID:int=0
    kbatch_stride:int=0
    if selected_maxd==14:
      GRID=MAX_BLOCKS
      kbatch_stride=THREADS
    else:
      GRID=(m+BLOCK-1)//BLOCK
      kbatch_stride=0
    if not launch_kernel_dfs_iter_gpu_static_maxd(selected_maxd,soa,w_arr,meta_next,results,m,board_mask_gpu,n3_gpu,n4_gpu,GRID,BLOCK,kbatch_stride):
      print(f"[maxd-error] unsupported required_maxd={required_maxd}; supported maximum is 21")
      error_stages:List[int]=[0]*10
      return 0,stats,error_stages,"0:00:00.000",0
    sum_count:int=kbatch_stride if selected_maxd==14 else m
    i=0
    while i<sum_count:
      chunk_total+=int(results[i])
      i+=1

  t4=datetime.now()
  stage_soa_ms:int=profile_elapsed_ms_between(t0,t1)
  stage_stats_ms:int=profile_elapsed_ms_between(t1,t2)
  stage_split_ms:int=profile_elapsed_ms_between(t2,t3)
  stage_kernel_reduce_ms:int=profile_elapsed_ms_between(t3,t4)
  stage_compute_ms:int=stage_soa_ms+stage_split_ms+stage_kernel_reduce_ms
  stage_no_read_ms:int=stage_compute_ms+stage_stats_ms
  elapsed_text:str=str(t4-t0)[:-3]
  elapsed_ms:int=stage_no_read_ms
  stages:List[int]=[stage_soa_ms,stage_stats_ms,stage_split_ms,stage_kernel_reduce_ms,stage_compute_ms,stage_no_read_ms,0,d0_m,d2base14_m,m]
  return chunk_total,stats,stages,elapsed_text,elapsed_ms

def exec_solutions_gpu_bin_stream_split145(
  N:int,
  fname:str,
  preset_queens:int,
  gpu_block:int=32,
  gpu_max_blocks:int=484,
  gpu_log_level:int=0,
  gpu_sort_mode:int=-1,
  cross_stripe_safe:bool=CROSS_STRIPE_SAFE_DEFAULT,
  chunk_only:bool=False,
  debug_chunk_start:int=0,
  debug_chunk_count:int=1,
  chunk_list_spec:str="",
  progress_suffix:str="split145",
  worker_id:int=0,
  worker_count:int=1,
  split_mode:int=2,
  k_per_thread:int=1  # 292: constellations per GPU thread (grid-stride K-batch); 1 = original 291 behavior
)->int:
  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  if k_per_thread<=0:
    k_per_thread=1
  STEPS:int=BLOCK*MAX_BLOCKS*k_per_thread
  if STEPS<=0:
    STEPS=15488
  if worker_count<=0:
    print(f"[worker-warning] invalid worker_count={worker_count}; using 1")
    worker_count=1
  if worker_id<0:
    print(f"[worker-warning] invalid worker_id={worker_id}; using 0")
    worker_id=0
  if worker_id>=worker_count:
    print(f"[worker-error] worker_id must be smaller than worker_count: worker_id={worker_id} worker_count={worker_count}")
    return 0

  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  run_param_tag:str=funcid_reorder_run_param_tag(BLOCK,MAX_BLOCKS)
  progress_fname:str=f"progress_N{N}_{preset_queens}_stream_split145_{run_param_tag}.tsv"
  if progress_suffix!="":
    progress_fname=f"progress_N{N}_{preset_queens}_stream_split145_{run_param_tag}_{progress_suffix}.tsv"
  if worker_count>1:
    if progress_suffix!="":
      progress_fname=f"progress_N{N}_{preset_queens}_stream_split145_{run_param_tag}_{progress_suffix}_worker{worker_id}of{worker_count}.tsv"
    else:
      progress_fname=f"progress_N{N}_{preset_queens}_stream_split145_{run_param_tag}_worker{worker_id}of{worker_count}.tsv"
  with open(progress_fname,"w") as pf:
    pf.write(stream_funcid_reorder_progress_header())

  selected_chunks:List[int]=parse_chunk_list_spec(chunk_list_spec)
  use_chunk_list:bool=(len(selected_chunks)>0)
  if chunk_only:
    if debug_chunk_start<0:
      debug_chunk_start=0
    if debug_chunk_count<=0:
      debug_chunk_count=1
  stop_after_chunk:int=-1
  if use_chunk_list:
    stop_after_chunk=chunk_list_max(selected_chunks)
  elif chunk_only:
    stop_after_chunk=debug_chunk_start+debug_chunk_count-1

  if gpu_log_level>=1:
    print(f"[split145-gpu-config] N={N} records={total_records} bin={fname} block={BLOCK} max_blocks={MAX_BLOCKS} steps={STEPS} sort_mode={gpu_sort_mode} chunk_only={1 if (chunk_only or use_chunk_list) else 0} chunk_start={debug_chunk_start} chunk_count={debug_chunk_count} chunk_list={chunk_list_to_string(selected_chunks)} worker={worker_id}/{worker_count} split_mode={split_mode} progress={progress_fname}")

  gpu_total:int=0
  off:int=0
  chunk_index:int=0
  executed_chunks:int=0
  _read_uint32_le=read_uint32_le
  with open(fname,"rb") as f:
    while True:
      if stop_after_chunk>=0 and chunk_index>stop_after_chunk:
        break
      chunk_constellations:List[Dict[str,int]]=[]
      i:int=0
      while i<STEPS:
        raw:str=f.read(16)
        if len(raw)<16:
          break
        ld:int=_read_uint32_le(raw[0:4])
        rd:int=_read_uint32_le(raw[4:8])
        col:int=_read_uint32_le(raw[8:12])
        startijkl:int=_read_uint32_le(raw[12:16])
        chunk_constellations.append({"ld":ld,"rd":rd,"col":col,"startijkl":startijkl,"solutions":0})
        i+=1
      m:int=len(chunk_constellations)
      if m==0:
        break
      if chunk_only or use_chunk_list:
        run_this_chunk:bool=True
        if use_chunk_list:
          run_this_chunk=chunk_list_contains(selected_chunks,chunk_index)
        else:
          run_this_chunk=(chunk_index>=debug_chunk_start and chunk_index<debug_chunk_start+debug_chunk_count)
        if not run_this_chunk:
          if gpu_log_level>=2:
            print(f"[split145-gpu-chunk-skip] N={N} chunk={chunk_index} off={off} m={m}")
          off+=m; chunk_index+=1; continue
      if worker_count>1:
        run_worker_chunk:bool=((chunk_index % worker_count)==worker_id)
        if not run_worker_chunk:
          if gpu_log_level>=2:
            print(f"[split145-gpu-worker-skip] N={N} worker={worker_id}/{worker_count} chunk={chunk_index} off={off} m={m}")
          off+=m; chunk_index+=1; continue

      t0=datetime.now()
      if gpu_log_level>=1:
        print(f"[split145-gpu-chunk-start] N={N} worker={worker_id}/{worker_count} chunk={chunk_index} off={off} m={m}")
      chunk_total:int=0
      stats:List[int]=[0]*46
      stages_inner:List[int]=[0,0,0,0,0,0,0]
      elapsed_text:str="0:00:00.000"
      elapsed_ms:int=0
      chunk_total,stats,stages_inner,elapsed_text,elapsed_ms=exec_solutions_gpu_chunk_split145(N,chunk_constellations,BLOCK,MAX_BLOCKS,gpu_sort_mode,cross_stripe_safe,split_mode,gpu_log_level,k_per_thread)
      gpu_total+=chunk_total
      executed_chunks+=1
      t1=datetime.now()
      elapsed_outer_text:str=str(t1-t0)[:-3]
      elapsed_outer_ms:int=stream_elapsed_text_to_ms(elapsed_outer_text)
      append_stream_funcid_reorder_progress(progress_fname,N,preset_queens,chunk_index,off,m,BLOCK,MAX_BLOCKS,STEPS,gpu_sort_mode,elapsed_outer_text,elapsed_outer_ms,chunk_total,gpu_total,total_records,stats)
      if gpu_log_level>=1:
        print(f"[split145-gpu-chunk-end] N={N} worker={worker_id}/{worker_count} chunk={chunk_index} off={off} m={m} elapsed={elapsed_outer_text} inner={elapsed_text} elapsed_ms={elapsed_outer_ms} chunk_total={chunk_total} gpu_total={gpu_total} soa_ms={stages_inner[0]} stats_ms={stages_inner[1]} split_ms={stages_inner[2]} kernel_reduce_ms={stages_inner[3]}")
      off+=m
      chunk_index+=1
  if gpu_log_level>=1:
    print(f"[split145-gpu-summary] N={N} records={total_records} chunks={chunk_index} executed_chunks={executed_chunks} total={gpu_total} split_mode={split_mode} progress={progress_fname}")
    if worker_count>1:
      print(f"[worker-summary] N={N} worker={worker_id}/{worker_count} records={total_records} chunks={chunk_index} executed_chunks={executed_chunks} partial_total={gpu_total} progress={progress_fname}")
  return gpu_total

def read_constellations_bin_range(fname:str,off_record:int,max_records:int)->List[Dict[str,int]]:
  out:List[Dict[str,int]]=[]
  if off_record<0:
    off_record=0
  if max_records<=0:
    return out
  _read_uint32_le=read_uint32_le
  with open(fname,"rb") as f:
    f.seek(off_record*16,0)
    i:int=0
    while i<max_records:
      raw:str=f.read(16)
      if len(raw)<16:
        break
      ld:int=_read_uint32_le(raw[0:4])
      rd:int=_read_uint32_le(raw[4:8])
      col:int=_read_uint32_le(raw[8:12])
      startijkl:int=_read_uint32_le(raw[12:16])
      out.append({"ld":ld,"rd":rd,"col":col,"startijkl":startijkl,"solutions":0})
      i+=1
  return out

def exec_solutions_gpu_bin_stream(
  N:int,
  fname:str,
  preset_queens:int,
  gpu_block:int=32,
  gpu_max_blocks:int=484,
  gpu_log_level:int=0,
  gpu_sort_mode:int=-1,
  cross_stripe_safe:bool=CROSS_STRIPE_SAFE_DEFAULT,
  chunk_only:bool=False,
  debug_chunk_start:int=0,
  debug_chunk_count:int=1
)->int:

  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  STEPS:int=BLOCK*MAX_BLOCKS
  if STEPS<=0:
    STEPS=15488

  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  progress_fname:str=f"progress_N{N}_{preset_queens}_stream_measure2.tsv"
  with open(progress_fname,"w") as pf:
    pf.write(stream_measure2_progress_header())

  if chunk_only:
    if debug_chunk_start<0:
      debug_chunk_start=0
    if debug_chunk_count<=0:
      debug_chunk_count=1

  if gpu_log_level>=1:
    print(f"[stream-gpu-config] N={N} records={total_records} bin={fname} block={BLOCK} max_blocks={MAX_BLOCKS} steps={STEPS} sort_mode={gpu_sort_mode} chunk_only={1 if chunk_only else 0} chunk_start={debug_chunk_start} chunk_count={debug_chunk_count} progress={progress_fname} inner_log_level=0 measure2=1")

  gpu_total:int=0
  off:int=0
  chunk_index:int=0
  executed_chunks:int=0
  _read_uint32_le=read_uint32_le

  with open(fname,"rb") as f:
    while True:
      chunk_constellations:List[Dict[str,int]]=[]
      i:int=0
      while i<STEPS:
        raw:str=f.read(16)
        if len(raw)<16:
          break
        ld=_read_uint32_le(raw[0:4])
        rd=_read_uint32_le(raw[4:8])
        col=_read_uint32_le(raw[8:12])
        startijkl=_read_uint32_le(raw[12:16])
        chunk_constellations.append({"ld":ld,"rd":rd,"col":col,"startijkl":startijkl,"solutions":0})
        i+=1

      m:int=len(chunk_constellations)
      if m==0:
        break

      if chunk_only:
        run_this_chunk:bool=(chunk_index>=debug_chunk_start and chunk_index<debug_chunk_start+debug_chunk_count)
        if not run_this_chunk:
          if gpu_log_level>=2:
            print(f"[stream-gpu-chunk-skip] N={N} chunk={chunk_index} off={off} m={m}")
          off+=m
          chunk_index+=1
          continue

      stats:List[int]=analyze_stream_chunk_input_stats(N,chunk_constellations)

      t0=datetime.now()
      if gpu_log_level>=1:
        print(f"[stream-gpu-chunk-start] N={N} chunk={chunk_index} off={off} m={m}")

      inner_gpu_log_level:int=0
      exec_solutions(N,chunk_constellations,True,gpu_block,gpu_max_blocks,inner_gpu_log_level,gpu_sort_mode,cross_stripe_safe)

      chunk_total:int=0
      if m>0:
        chunk_total=chunk_constellations[0]["solutions"]
      gpu_total+=chunk_total
      executed_chunks+=1
      t1=datetime.now()
      elapsed_text:str=str(t1-t0)[:-3]
      elapsed_ms:int=stream_elapsed_text_to_ms(elapsed_text)
      append_stream_progress(progress_fname,N,preset_queens,chunk_index,off,m,BLOCK,MAX_BLOCKS,STEPS,gpu_sort_mode,elapsed_text,elapsed_ms,chunk_total,gpu_total,total_records,stats)
      if gpu_log_level>=1:
        print(f"[stream-gpu-chunk-end] N={N} chunk={chunk_index} off={off} m={m} elapsed={elapsed_text} elapsed_ms={elapsed_ms} chunk_total={chunk_total} gpu_total={gpu_total}")

      off+=m
      chunk_index+=1

  if gpu_log_level>=1:
    print(f"[stream-gpu-summary] N={N} records={total_records} chunks={chunk_index} executed_chunks={executed_chunks} total={gpu_total} progress={progress_fname} measure2=1")

  return gpu_total

# ===391-STAGED-XCHECK-BEGIN===
# 391: staged GPU-vs-CPU cross-check for the new maxd16 kernel, before
# committing GPU time to N=23's full 44.27M-record run. Per Suzuki's
# request: run ASCENDING record-count stages (default 10,000 / 50,000 /
# 100,000 / 200,000), printing a result line after EACH stage (not just
# at the end), so a natural Ctrl-C point exists between every stage and
# progress is visible even if interrupted. Each stage compares the GPU
# kernel's total against process_one_task_maxd16_cpu()'s (391) totally
# independent scalar CPU computation over the SAME records -- stops
# immediately on the first mismatch rather than continuing to larger,
# more expensive stages on a kernel already shown to be wrong.
def maxd16_staged_gpu_cpu_xcheck(N:int,fname:str,record_limits:List[int],gpu_block:int=32,gpu_max_blocks:int=484,gpu_log_level:int=0)->bool:
  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  meta_next:List[u8]=[u8(1),u8(2),u8(3),u8(3),u8(2),u8(6),u8(2),u8(2),u8(0),u8(4),u8(5),u8(7),u8(13),u8(14),u8(14),u8(14),u8(17),u8(14),u8(14),u8(20),u8(21),u8(21),u8(21),u8(25),u8(21),u8(21),u8(26),u8(26)]
  board_mask:int=(1<<N)-1
  board_mask_gpu:u32=u32(board_mask)
  n3_gpu:u32=u32(1)<<u32(N-3)
  n4_gpu:u32=u32(1)<<u32(N-4)
  BLOCK:int=gpu_block if gpu_block>0 else 32
  MAX_BLOCKS:int=gpu_max_blocks if gpu_max_blocks>0 else 484
  STEPS:int=BLOCK*MAX_BLOCKS

  print(f"[maxd16-xcheck-start] N={N} total_records={total_records} stages={record_limits}")

  for limit in record_limits:
    m:int=limit if limit<total_records else total_records

    constellations:List[Dict[str,int]]=read_constellations_bin_range(fname,0,m)
    soa:TaskSoA=TaskSoA(m)
    w_arr:List[u64]=[u64(0)]*m
    soa,w_arr=build_soa_for_range(N,constellations,0,m,soa,w_arr)

    t_gpu0=datetime.now()
    results:List[u64]=[u64(0)]*STEPS
    ok:bool=launch_kernel_dfs_iter_gpu_static_maxd(16,soa,w_arr,meta_next,results,m,board_mask_gpu,n3_gpu,n4_gpu,MAX_BLOCKS,BLOCK,STEPS)
    if not ok:
      print(f"[maxd16-xcheck] N={N} limit={limit} m={m} GPU LAUNCH FAILED (launch_kernel_dfs_iter_gpu_static_maxd returned False)")
      return False
    gpu_total:u64=u64(0)
    for v in results:
      gpu_total+=v
    gpu_elapsed=datetime.now()-t_gpu0

    # 391 r2: a single CPU thread doing serially what the GPU does in
    # parallel is, per 364's own header note, "fundamentally ~4-5
    # orders of magnitude slower" -- r1 of this function used a bare
    # sequential while-loop and Suzuki caught it hanging (GPU idle at
    # 0%, minutes with zero output) on a mere 10,000-record stage. This
    # now writes into a results array via @par (the same parallel-for
    # pattern already used elsewhere in this file, e.g. build_soa_for_
    # range's w_arr fill), spreading the CPU-side work across however
    # many cores are available instead of one -- still far slower than
    # the GPU, but no longer single-threaded-slow.
    t_cpu0=datetime.now()
    w_lo_arr:List[u32]=[u32(v&u64(0xffffffff)) for v in w_arr]
    cpu_results:List[u64]=[u64(0)]*m
    @par
    for i in range(m):
      cpu_results[i]=process_one_task_maxd16_cpu(soa.ld_arr[i],soa.rd_arr[i],soa.col_arr[i],soa.ctrl0_arr[i],soa.free_arr[i],soa.markctrl_arr[i],w_lo_arr[i],meta_next,board_mask_gpu,n3_gpu,n4_gpu)
    cpu_total:u64=u64(0)
    for v in cpu_results:
      cpu_total+=v
    cpu_elapsed=datetime.now()-t_cpu0

    match:bool=(gpu_total==cpu_total)
    print(f"[maxd16-xcheck] N={N} limit={limit} m={m} gpu_total={int(gpu_total)} cpu_total={int(cpu_total)} match={'YES' if match else 'NO'} gpu_elapsed={str(gpu_elapsed)[:-3]} cpu_elapsed={str(cpu_elapsed)[:-3]}")
    if not match:
      print(f"[maxd16-xcheck] MISMATCH at limit={limit} -- stopping staged probe here, NOT proceeding to larger stages")
      return False

  print(f"[maxd16-xcheck-done] N={N} all {len(record_limits)} stages matched")
  return True
# ===391-STAGED-XCHECK-END===

# ===365-INSERT-BEGIN===
# 365: single-shot (non-chunked) N=21 GPU launch, mirroring 364's
# CUDA C host runner exactly: build SoA for the FULL record set (not
# capped at STEPS=15488 the way exec_solutions()'s internal while-loop
# chunks it), then call launch_kernel_dfs_iter_gpu_static_maxd() ONCE
# with m=total_records and stride=STEPS, letting the kernel's own
# grid-stride loop (unchanged since 292) cover every record in a
# single kernel launch -- the same architecture 364's runner uses to
# get kernel_ms=260685.062ms on real N=21 data. This exists so a fresh
# Codon-side baseline can be measured under the IDENTICAL single-shot
# protocol 364 already used for the C port, instead of the old 3-chunk
# measure2 protocol (356's 393.404s), per Suzuki's decision to adopt
# 364's simpler single-shot configuration as the new standard.
def exec_solutions_gpu_single_shot(N:int,fname:str,preset_queens:int,gpu_block:int=32,gpu_max_blocks:int=484,gpu_log_level:int=0)->Tuple[int,int]:
  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  constellations:List[Dict[str,int]]=read_constellations_bin_range(fname,0,total_records)
  m:int=len(constellations)
  BLOCK:int=gpu_block
  MAX_BLOCKS:int=gpu_max_blocks
  if BLOCK<=0:
    BLOCK=32
  if MAX_BLOCKS<=0:
    MAX_BLOCKS=484
  STEPS:int=BLOCK*MAX_BLOCKS

  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  soa,w_arr=build_soa_for_range(N,constellations,0,m,soa,w_arr)

  meta_next:List[u8]=[u8(1),u8(2),u8(3),u8(3),u8(2),u8(6),u8(2),u8(2),u8(0),u8(4),u8(5),u8(7),u8(13),u8(14),u8(14),u8(14),u8(17),u8(14),u8(14),u8(20),u8(21),u8(21),u8(21),u8(25),u8(21),u8(21),u8(26),u8(26)]
  board_mask:int=(1<<N)-1
  board_mask_gpu:u32=u32(board_mask)
  n3_gpu:u32=u32(1)<<u32(N-3)
  n4_gpu:u32=u32(1)<<u32(N-4)

  results:List[u64]=[u64(0)]*STEPS

  required_maxd:int=max_schedule_depth_of_tasks(soa,m,meta_next)
  selected_maxd:int=select_static_maxd(required_maxd)
  if gpu_log_level>=1:
    print(f"[single-shot-maxd-dispatch] N={N} m={m} required_maxd={required_maxd} selected_maxd={selected_maxd} grid={MAX_BLOCKS} block={BLOCK} stride={STEPS}")

  t0=datetime.now()
  ok:bool=launch_kernel_dfs_iter_gpu_static_maxd(selected_maxd,soa,w_arr,meta_next,results,m,board_mask_gpu,n3_gpu,n4_gpu,MAX_BLOCKS,BLOCK,STEPS)
  t1=datetime.now()
  if not ok:
    print(f"[single-shot-error] launch_kernel_dfs_iter_gpu_static_maxd failed for selected_maxd={selected_maxd} (unsupported maxd, or 351's w_hi invariant guard tripped)")
    return 0,0

  total:int=0
  for v in results:
    total+=int(v)

  elapsed_ms:int=int((t1-t0).total_seconds()*1000)
  return total,elapsed_ms
# ===365-INSERT-END===

# ===366-INSERT-BEGIN===
# 366: cheap, kernel-launch-free check of the required schedule depth
# (maxd) for a given N, BEFORE committing to porting any more kernels
# to C. kernel_dfs_iter_gpu_maxd14 (361-365) only covers required_maxd
# <=14; N=22-26 are expected to need more, per Suzuki's observation.
# This reuses existing, unmodified functions only (ensure_
# constellations_bin_stream, build_soa_for_range, max_schedule_depth_
# of_tasks, select_static_maxd) -- no new algorithmic code, just a
# read-only diagnostic composition of what already exists. No SoA
# array is uploaded to a GPU and no kernel is launched.
def check_required_maxd_for_N(N:int,fname:str,gpu_log_level:int=0)->Tuple[int,int,int]:
  # 414: chunked scan (STREAM_SCAN_CHUNK records per TaskSoA); required_maxd is the max over chunks.
  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  meta_next:List[u8]=[u8(1),u8(2),u8(3),u8(3),u8(2),u8(6),u8(2),u8(2),u8(0),u8(4),u8(5),u8(7),u8(13),u8(14),u8(14),u8(14),u8(17),u8(14),u8(14),u8(20),u8(21),u8(21),u8(21),u8(25),u8(21),u8(21),u8(26),u8(26)]

  m:int=0
  required_maxd:int=0
  off:int=0
  while off<total_records:
    constellations:List[Dict[str,int]]=read_constellations_bin_range(fname,off,STREAM_SCAN_CHUNK)
    mc:int=len(constellations)
    if mc<=0:
      break
    soa:TaskSoA=TaskSoA(mc)
    w_arr:List[u64]=[u64(0)]*mc
    soa,w_arr=build_soa_for_range(N,constellations,0,mc,soa,w_arr)
    d:int=max_schedule_depth_of_tasks(soa,mc,meta_next)
    if d>required_maxd:
      required_maxd=d
    m+=mc
    off+=mc
  selected_maxd:int=select_static_maxd(required_maxd)

  if gpu_log_level>=1:
    print(f"[maxd-check] N={N} records={m} required_maxd={required_maxd} selected_maxd={selected_maxd} "
          f"schedule_words={packed_schedule_words_for_maxd(selected_maxd)} stack_bytes_per_thread={packed_stack_bytes_per_thread(selected_maxd)} "
          f"supported={'yes' if selected_maxd>0 else 'NO (required_maxd>21, no existing kernel covers this)'} "
          f"has_c_port={'yes(maxd14)' if selected_maxd==14 else 'no(codon-only)'}")

  return m,required_maxd,selected_maxd
# ===366-INSERT-END===

# ===368-INSERT-BEGIN===
# 368: DIAGNOSTIC-ONLY revision. Does NOT modify check_required_maxd_
# for_N() or schedule_depth_for_task() from 366 -- both are left byte-
# identical and still reachable via bench_mode==34. This adds a
# parallel, bounds-safe COPY of the schedule-walk used only to survey
# the actual range of `fu` values (=raw&31, 0..31 by construction)
# that arise for a given N's task set, because meta_next (the 28-
# element table built into check_required_maxd_for_N, indices 0..27)
# is indexed by fu at three call sites in schedule_depth_for_task, and
# nothing in that function bounds-checks fu<len(meta_next) before
# doing so. N=21 apparently never produces fu>=28 (366/bench_mode=34
# never crashed there); a real-hardware run of 366/bench_mode=34 on
# N=22 segfaulted (dmesg: two `366Py_maxd_chec[...]: segfault at 0`
# events, error 4 then error 6) with no OOM-killer entry in dmesg and
# no allocation-failure message, consistent with an out-of-bounds
# array read/write rather than memory exhaustion. This revision exists
# to confirm or refute that hypothesis on real N=22 data WITHOUT
# crashing, by substituting a safe bounds check + sentinel return + a
# stats record at each of the three meta_next[fu] sites, so the full
# 28.7M-task scan can complete and report fu_min/fu_max/oob_count and
# a first-occurrence repro (task index, fu, ctrl0, markctrl) if any
# out-of-bounds access would have occurred.

class MaxdDiagStats:
  def __init__(self)->None:
    self.fu_min:int=999
    self.fu_max:int=-1
    self.oob_count:int=0
    self.oob_task_index:int=-1
    self.oob_fu:int=-1
    self.oob_ctrl0:u32=u32(0)
    self.oob_markctrl:u32=u32(0)
    self.tasks_scanned:int=0

def schedule_depth_for_task_diag(ctrl0:u32,markctrl:u32,meta_next:List[u8],stats:MaxdDiagStats,task_index:int)->int:
  IS_BASE_MASK_I:int=69222408
  IS_JMARK_MASK_I:int=4
  IS_MARK_MASK_I:int=199209203
  IS_P5_MASK_I:int=3840
  SEL2_MASK_I:int=34742338
  STP3_MASK_I:int=21266576
  META_NEXT_LEN:int=len(meta_next)

  raw:int=int(ctrl0)
  marks:int=int(markctrl)
  jmark:int=marks&31
  endm:int=(marks>>5)&31
  mark1:int=(marks>>10)&31
  mark2:int=(marks>>15)&31
  depth:int=0

  while True:
    fu:int=raw&31
    rowv:int=(raw>>5)&31

    if fu<stats.fu_min:
      stats.fu_min=fu
    if fu>stats.fu_max:
      stats.fu_max=fu

    if ((IS_P5_MASK_I>>fu)&1)!=0 and rowv==mark1:
      if fu>=META_NEXT_LEN:
        if stats.oob_count==0:
          stats.oob_task_index=task_index
          stats.oob_fu=fu
          stats.oob_ctrl0=ctrl0
          stats.oob_markctrl=markctrl
        stats.oob_count+=1
        return 23  # diagnostic sentinel: bailed at P5-branch meta_next[fu] site
      fu=int(meta_next[fu])

    if ((IS_BASE_MASK_I>>fu)&1)!=0 and rowv==endm:
      return depth

    stepv:int=1
    nextfid:int=fu
    if ((IS_MARK_MASK_I>>fu)&1)!=0:
      markv:int=mark2 if ((SEL2_MASK_I>>fu)&1)!=0 else mark1
      if rowv==markv:
        stepv=3 if ((STP3_MASK_I>>fu)&1)!=0 else 2
        if fu>=META_NEXT_LEN:
          if stats.oob_count==0:
            stats.oob_task_index=task_index
            stats.oob_fu=fu
            stats.oob_ctrl0=ctrl0
            stats.oob_markctrl=markctrl
          stats.oob_count+=1
          return 24  # diagnostic sentinel: bailed at MARK-branch meta_next[fu] site
        nextfid=int(meta_next[fu])

    if ((IS_JMARK_MASK_I>>fu)&1)!=0 and rowv==jmark:
      if fu>=META_NEXT_LEN:
        if stats.oob_count==0:
          stats.oob_task_index=task_index
          stats.oob_fu=fu
          stats.oob_ctrl0=ctrl0
          stats.oob_markctrl=markctrl
        stats.oob_count+=1
        return 25  # diagnostic sentinel: bailed at JMARK-branch meta_next[fu] site
      nextfid=int(meta_next[fu])

    child_row:int=rowv+stepv
    depth+=1
    if depth>21 or child_row>31:
      return 22
    raw=nextfid|(child_row<<5)

def scan_maxd_diag_for_tasks(soa:TaskSoA,m:int,meta_next:List[u8])->MaxdDiagStats:
  stats:MaxdDiagStats=MaxdDiagStats()
  i:int=0
  while i<m:
    d:int=schedule_depth_for_task_diag(soa.ctrl0_arr[i],soa.markctrl_arr[i],meta_next,stats,i)
    stats.tasks_scanned+=1
    i+=1
  return stats

def check_required_maxd_for_N_diag(N:int,fname:str,gpu_log_level:int=0)->MaxdDiagStats:
  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  constellations:List[Dict[str,int]]=read_constellations_bin_range(fname,0,total_records)
  m:int=len(constellations)

  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  soa,w_arr=build_soa_for_range(N,constellations,0,m,soa,w_arr)

  meta_next:List[u8]=[u8(1),u8(2),u8(3),u8(3),u8(2),u8(6),u8(2),u8(2),u8(0),u8(4),u8(5),u8(7),u8(13),u8(14),u8(14),u8(14),u8(17),u8(14),u8(14),u8(20),u8(21),u8(21),u8(21),u8(25),u8(21),u8(21),u8(26),u8(26)]

  stats:MaxdDiagStats=scan_maxd_diag_for_tasks(soa,m,meta_next)

  if gpu_log_level>=1:
    print(f"[maxd-diag] N={N} records={m} fu_min={stats.fu_min} fu_max={stats.fu_max} meta_next_len={len(meta_next)} "
          f"oob_count={stats.oob_count} first_oob_task_index={stats.oob_task_index} first_oob_fu={stats.oob_fu} "
          f"first_oob_ctrl0={int(stats.oob_ctrl0)} first_oob_markctrl={int(stats.oob_markctrl)}")

  return stats
# ===368-INSERT-END===

# ===369-INSERT-BEGIN===
# 369: DIAGNOSTIC-ONLY. Does not modify anything from 366/368 -- pure
# addition. 368's bench_mode=35 never reached its own bounds-guarded
# code: both 366 and 368 crashed at the identical instruction address
# (dmesg ip=0x412a9c, error 6) inside the shared, unmodified
# count_constellations_bin_records/read_constellations_bin_range/
# build_soa_for_range path, BEFORE schedule_depth_for_task(_diag) is
# ever reached. Raising 367's MAX_MEM_PERCENT from 70 to 95 (10GB to
# 14GB ulimit ceiling on this session's swapless 15GB-RAM host) made
# no difference -- same crash, same address. This revision instruments
# that shared loading path with /proc/self/status VmHWM (peak RSS)
# checkpoints at three points (after count, after the Dict-list read,
# after SoA build) and exposes the record count actually loaded as a
# CLI parameter (bench_mode==36), so the validation harness can sweep
# record_limit from a known-safe scale up toward N=22's full
# 28,719,035 and locate exactly where (if anywhere in this read-only
# path, as opposed to elsewhere) memory growth becomes unsustainable
# on this host, rather than guessing.

# ===370-VMHWM-FIX-BEGIN===
# 370: FIX to 369's own read_vmhwm_kb(). Real-hardware sweep showed
# vmhwm_*_kb=-1 on every rung (all deltas 0) -- the instrumentation
# itself was silently non-functional, even though the sweep's crash
# bracket (record_limit=10,000,000 OK, 15,000,000 FAIL) is real and
# independent evidence for the memory-scaling hypothesis. Suspected
# cause: /proc/self/status is a virtual (procfs) file that reports
# st_size=0 via stat(); a size-based read() (as 369 used, mirroring
# count_constellations_bin_records's pattern for REAL files) may
# preallocate a 0-byte buffer against that reported size and return
# immediately, before ever issuing the actual read syscall. The fix
# below reads in an explicit fixed-size chunk loop instead, which does
# not depend on the file's reported size at all -- same technique
# `cat`/most /proc readers use. This is a single-function
# MODIFICATION (not a pure insertion): the entire body of
# read_vmhwm_kb() changes; nothing else in 369 is touched.
# [rev386] read_vmhwm_kb() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.read_vmhwm_kb

def probe_partial_load_memory(N:int,fname:str,record_limit:int,gpu_log_level:int=0)->Tuple[int,int,int,int,int]:
  vm_start:int=rev386_validation_helpers.read_vmhwm_kb()
  total_records:int=rev386_validation_helpers.count_constellations_bin_records(fname)
  vm_after_count:int=rev386_validation_helpers.read_vmhwm_kb()

  m:int=record_limit
  if m<=0 or m>total_records:
    m=total_records

  constellations:List[Dict[str,int]]=read_constellations_bin_range(fname,0,m)
  vm_after_read:int=rev386_validation_helpers.read_vmhwm_kb()

  soa:TaskSoA=TaskSoA(m)
  w_arr:List[u64]=[u64(0)]*m
  soa,w_arr=build_soa_for_range(N,constellations,0,m,soa,w_arr)
  vm_after_soa:int=rev386_validation_helpers.read_vmhwm_kb()

  if gpu_log_level>=1:
    print(f"[mem-probe] N={N} total_records={total_records} record_limit={record_limit} loaded={m} "
          f"vmhwm_start_kb={vm_start} vmhwm_after_count_kb={vm_after_count} vmhwm_after_read_kb={vm_after_read} vmhwm_after_soa_kb={vm_after_soa}")

  return m,vm_start,vm_after_count,vm_after_read,vm_after_soa
# ===369-INSERT-END===

# ===385-INSERT-BEGIN===
# 385: maxd-gated CRunner dispatch. Registers already-verified, UNTOUCHED
# CRunner binaries (currently only 364_kernel_maxd14, real-hardware
# confirmed total_sum=314666222712 kernel_ms=201232.422 on N=21) against
# the required_maxd they support, and invokes them via os.system() plus
# a log-file round trip -- the same mechanism 384's probe confirmed
# works on real hardware (both the local multi-file import and the
# os.system round-trip; 384's probe files are standalone, not part of
# this file). No .cu file is modified by this revision: 364's CLI
# (<N> <in_soa7_bin> <out_results_bin> [expected_total]) and its
# "[gpu-run-done]" / "[gpu-run-correctness]" stdout markers were read
# directly from 364_kernel_maxd14.cu's own source, not guessed.
#
# Future maxd16/18/20/21 CRunner binaries (this week's work) are asked
# to follow 382_kernel_dfs_hybrid.cu's marker format exactly (it already
# matches 364's field names -- total_sum=/kernel_ms= -- only the
# "[gpu-hybrid-run-*]" tag differs) so each new binary can be registered
# as one CRunnerEntry line in crunner_dispatch_table() below, with no
# new parsing logic required. 364 itself is intentionally registered as
# a one-off legacy entry rather than modified to match.

class CRunnerEntry:
  def __init__(self,maxd_max:int,binary_path:str,env_prefix:str,done_prefix:str,correctness_prefix:str)->None:
    self.maxd_max:int=maxd_max
    self.binary_path:str=binary_path
    self.env_prefix:str=env_prefix
    self.done_prefix:str=done_prefix
    self.correctness_prefix:str=correctness_prefix

def crunner_dispatch_table()->List[CRunnerEntry]:
  # Sorted ascending by maxd_max. crunner_select_entry_index() below
  # returns the first entry whose maxd_max >= required_maxd. 364 is the
  # ONLY entry as of 385 -- N=22 also resolves to required_maxd=14 (366)
  # so this single entry already covers N=21 and N=22. N=23+ entries
  # get appended here as this week's CRunner maxd work lands, never by
  # editing 364's line.
  return [
    # 388: renamed from ./364_kernel_maxd14 to ./388_kernel_maxd14 --
    # pure rename per Suzuki's explicit request (each revision should
    # reference a binary carrying its OWN current revision number, not
    # a past one), zero code change (see 388_kernel_maxd14.cu's own
    # header note; code region confirmed byte-identical to 364_kernel_
    # maxd14.cu by diff, sha256 b51735b2...). Must be rebuilt under
    # this filename on real hardware before this entry is exercised
    # again -- the binary itself is not carried forward automatically.
    # 389: renamed ./388_kernel_maxd14 -> ./389_kernel_maxd14, same
    # standing per-revision-self-contained policy as 388's own rename
    # (388's own comment above this one documents the original 364->
    # 388 reasoning; this is now routine, not a one-off). Code region
    # confirmed byte-identical by diff (sha256 unchanged from 388/364).
    # NOT YET real-hardware built under this filename.
    # 394b: renamed ./389_kernel_maxd14 -> ./394b_kernel_maxd14 (per-
    # revision-self-contained policy, 388 r3/r4). 394b_kernel_maxd14.cu
    # is 389's kernel byte-for-byte (its process_one_task/__global__
    # region is sha256-checked against 389 by 394b_sweep_maxblocks.sh);
    # only the host-side launch config gained a run-time override,
    # NQ_MAX_BLOCKS, which defaults to 484 = exactly 389's behaviour.
    # env_prefix is deliberately left EMPTY here: bare -g keeps running
    # the production 484x32 config. The sweep itself does not go through
    # this table at all -- it drives the binary directly. If 394b finds
    # a winner, the intended production switch is ONE token in this
    # line, e.g. env_prefix="NQ_MAX_BLOCKS=1280 " (crunner_run() already
    # composes cmd as f"{env_prefix}{binary_path} ..."), not a rebuild.
    # NOT YET real-hardware built under this filename.
    # 394c: renamed ./394b_kernel_maxd14 -> ./394c_kernel_maxd14 (header-
    # only rename of the .cu, code region byte-identical to 394b, kernel
    # region byte-identical to 389). env_prefix still EMPTY: bare -g and
    # bench_mode=37 keep the production 484x32 config. The 394b sweep
    # winner is NOT adopted here -- 394b r2 showed the optimum is at or
    # below 968 and is not yet bracketed (r3 pending). bench_mode=39
    # below sets NQ_MAX_BLOCKS explicitly per run instead.
    # 394d: renamed ./394c_kernel_maxd14 -> ./394d_kernel_maxd14 (header-
    # only rename, code region byte-identical to 394c/394b, kernel region
    # to 389). env_prefix still EMPTY (bare -g / mode 37 = 484x32).
    # 394e: renamed ./394d_kernel_maxd14 -> ./394e_kernel_maxd14 (header-
    # only rename; code region byte-identical to 394d/394c/394b, kernel
    # region to 389). env_prefix still EMPTY.
    # 394f: renamed ./394e_kernel_maxd14 -> ./394f_kernel_maxd14 (header-
    # only rename; code region byte-identical to 394e..394b, kernel region
    # to 389). env_prefix still EMPTY.
    # 394g: renamed ./394f_kernel_maxd14 -> ./394g_kernel_maxd14 (header-
    # only rename; code region byte-identical to 394f..394b, kernel region
    # to 389). env_prefix still EMPTY -- production adoption of the 394g
    # sweep winner (and of the L3 schedule-sorted input) is a later,
    # separate one-token step once both are bracketed.
    # 395a: ./395a_kernel_maxd14 -- the first binary since 364 whose kernel
    # region is NOT byte-identical to 389's: process_one_task() hoists
    # block_code/fc_flag out of nibble_op (394a: the duplicated nibble
    # extraction carried 4.09% of samples). CPU-harness per-record results
    # on 2,048 real N=21 records are byte-identical to 394g's. env_prefix
    # stays EMPTY here: the stride now comes from gpu_max_blocks at the
    # dispatch site (===395a-MODE37-STRIDE===), not from this table.
    # 395b: ./395b_kernel_maxd14 -- register-resident top of the explicit
    # stack (process_one_task, three sites). CPU-harness per-record results
    # identical to 394g/395a on 3,072 real N=21 records. env_prefix EMPTY;
    # the stride comes from gpu_max_blocks at the dispatch site.
    # 395c: ./395c_kernel_maxd14 -- kernel region byte-identical to 395a r2
    # (395b's register-top change is REVERTED: +3.5% at 800, +5.2% at 484).
    # Host default NQ_MAX_BLOCKS=800 kept (policy). env_prefix EMPTY.
    # 395c-r5: ./395c_r4_kernel_maxd14 -- SAME kernel region (sha256
    # ebd7f523...); r2/r3/r4 added only host-side diagnostics plus the
    # NQ_PAD_MB and NQ_EXTRA_CTX treatments, inert unless those env vars
    # are set. env_prefix stays EMPTY so that NQ_EXTRA_CTX can be supplied
    # from the caller's environment (os.system inherits it) and this table
    # entry serves both the with- and without-treatment cells unchanged.
    # 415: one binary for N <= 24. maxd_max 16 = N=24 (required_maxd 16, 414's histogram: all 66,737,631 records); N=21/22 (14) and N=23 (15) resolve here too.
    # 417: maxd_max 17 = N=25 (required_maxd 17 with preset_queens 7, 16 frames of layout 425); N <= 24 resolve here too.
    # 428: the -g path runs the flat mrv search on the shared queue (NQ_LOGIC=qmrv; 427 adopted). NQ_LOGIC=queue here = 426's search.
    # 435: the binary name only. Its default build is the kernel of 431 (QMRV_ORDER 0); the slot-order variants are separate binaries of the trial.
    # 436: ./436_kernel_maxd16 -- the default build is 435's c8 (QMRV_ORDER 1, QMRV_ORDER_C 8).
    # 437: ./437_kernel_maxd16 -- 436's code under this revision's name.
    # 438: ./438_kernel_maxd16 -- the same code again (the trial of 438 builds its own binary with -DQMRV_CKPT=1).
    # 439: ./439_kernel_maxd16 -- the same code again (439 measures it with ncu; nothing is switched).
    # 440: ./440_kernel_maxd16 -- the default build is still 436's kernel (the trial's variants are separate binaries: _i, _u, _c, _iuc).
    # 441: ./441_kernel_maxd16 -- the default build has QMRV_IDEM, QMRV_NOUNDO and QMRV_TWOCF on (440's variant iuc).
    # 442: ./442_kernel_maxd16 -- the same code again (442 measures it with ncu; nothing is switched).
    # 443: ./443_kernel_maxd16 -- the default build is still 441's kernel (the trial's variants are separate binaries: _p3, _p4, _k9, _k7, _r1, _r1p3).
    # 444: ./444_kernel_maxd16 -- the default build is still 441's kernel (the trial's variant is a separate binary: _flat, built with -DQMRV_FLAT=1).
    # 445: ./445_kernel_maxd16 -- the default build is still 441's kernel (the trial's variants are separate binaries: _low, _mp, _mt, _lmp, _all).
    # 446: ./446_kernel_maxd16 -- the default build is still 441's kernel (the trial's variants are separate binaries: _posb, _slk, _ps).
    # 447: ./447_kernel_maxd16 -- the default build has QMRV_POSB on (446's variant posb); -DQMRV_POSB=0 is 441's kernel.
    # 448: ./448_kernel_maxd16 -- the default build is still 447's kernel (the trial's variants are separate binaries: _b1, _b2, _r, _b1r).
    # 449: ./449_kernel_maxd16 -- the default build is still 447's kernel (the trial's variants are separate binaries: _k, _kb, _b1r).
    # 450: ./450_kernel_maxd16 -- the same default again (450 measures 449's QMRV_CK2 in parts: _t, _s, _k).
    # 451: ./451_kernel_maxd16 -- the same default again (the trial's and the measurement's variants are separate binaries: _tb, _t, _k32, _kf).
    # 452: ./452_kernel_maxd16 -- the default build has QMRV_CK2 2, QMRV_BITSH 1, QMRV_RPOS 1 (451's variant tb); the three at 0 is 447's kernel.
    # 453: ./453_kernel_maxd16 -- the same code again (453 measures 449's save with ncu; its binaries _z, _k, _kf are the harness's).
    # 454: ./454_kernel_maxd16 -- the same code again (454 measures QMRV_FSC; its binaries _f1, _f2, _f3 are the harness's).
    # 455: ./455_kernel_maxd16 -- the same code again (455 tries QMRV_PB; its binaries _p, _pt, _b are the harness's).
    # 456: ./456_kernel_maxd16 -- the default build has QMRV_PB 1 (455's variant p); -DQMRV_PB=0 is 452's kernel.
    # 457: ./457_kernel_maxd16 -- the default build has QMRV_FSC 3 (455's variant b: 454's rule on 456's kernel); -DQMRV_FSC=0 is 456's kernel.
    # 458: ./458_kernel_maxd16 -- measurement; the same kernel as 457's (no code change).
    # 459: ./459_kernel_maxd16 -- trial of the launch shape; the same kernel as 457's (no code change), -g keeps 64 x 1120.
    # 460: ./460_kernel_maxd16 -- the default build is 457's kernel (the six switches QMRV_SLM / DX / OT / RB1 / T2S / POP2M are 0); the trial's variants are -D builds the harness runs.
    # 461: ./461_kernel_maxd16 -- the default build has 460's six switches on (variant B: N=21 0.8988 x, N=22 0.9012 x 457's); the same search as 457's.
    # 462: ./462_kernel_maxd16 -- the default build has QMRV_T2R 3, QMRV_SPP 1, QMRV_RZ 1 (612 instructions for 634); the same search as 461's, trip for trip.
    # 463: ./463_kernel_maxd16 -- the default build has QMRV_HQ 1, QMRV_PZ 2, QMRV_VN 1, QMRV_PV 1, QMRV_ONE 1, QMRV_MK 2 (588 instructions for 612); the same search as 462's, trip for trip.
    # 464: ./464_kernel_maxd16 -- a trial of QMRV_KP in cells; the default build is 463's kernel (SASS 93c65337e78ea439), so the -g path is 463's.
    # 465: ./465_kernel_maxd16 -- a trial of QMRV_KP 5 / 4 in cells (463's tree, the pos in the key); the default build is 463's kernel (SASS 93c65337e78ea439), so the -g path is 463's.
    # 466: ./466_kernel_maxd16 -- the default build has QMRV_ORDER_CR 1 (the centre of the tie order by the record's rows; 602 instructions, the 14 more in the record set-up); a trip is 463's.
    # 467: ./467_kernel_maxd16 -- a trial of QMRV_JMP 1 in cells (the pop jumps over the run of no-sibling frames; 466's tree, fewer trips); the default build is 466's kernel (SASS e806f2598c35f1e1), so the -g path is 466's.
    # 468: ./468_kernel_maxd16 -- QMRV_JMP 1 is the default build (the pop jumps over the run of no-sibling frames; 466's tree, trips x 0.867; SASS de5a076e63289e1c, 616 instructions). -DQMRV_JMP=0 is 466's kernel.
    # 469: ./469_kernel_maxd16 -- the same kernel as 468's (the default build; SASS de5a076e63289e1c). N <= 25.
    CRunnerEntry(17,"./469_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 ","[gpu-run-done]","[gpu-run-correctness]"),
    # 469: ./469_kernel_n26 -- the same source built with -DQMRV_N26=1: 19 row slots (required_maxd 18 = N 26 with 7 preset queens), N <= 26.
    #      The same 616 instructions; a thread's block is 104 B for 96 B. A separate binary, so that N <= 25 keeps 468's kernel untouched.
    CRunnerEntry(18,"./469_kernel_n26","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 ","[gpu-run-done]","[gpu-run-correctness]"),
  ]

def crunner_select_entry_index(required_maxd:int)->int:
  table:List[CRunnerEntry]=crunner_dispatch_table()
  for i in range(len(table)):
    if required_maxd<=table[i].maxd_max:
      return i
  return -1

# [rev386] crunner_parse_result() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.crunner_parse_result

def crunner_run(entry:CRunnerEntry,N:int,in_bin:str,out_bin:str,expected_total:int,log_dir:str,gpu_log_level:int=0)->Tuple[bool,int,float]:
  # Returns (ok, total_sum, kernel_ms). ok=False on ANY failure mode:
  # nonzero os.system exit, no done-line found, or an explicit MISMATCH
  # -- i.e. this never reports ok=True on anything short of a real
  # oracle MATCH line from the CRunner binary itself (oracle-first).
  os.system(f"mkdir -p {log_dir}")
  bin_tag:str=entry.binary_path.lstrip("./").replace("/","_")
  log_path:str=f"{log_dir}/crunner_{bin_tag}_N{N}.log"
  cmd:str=f"{entry.env_prefix}{entry.binary_path} {N} {in_bin} {out_bin} {expected_total} > {log_path} 2>&1"

  # 388: was "if gpu_log_level>=1: print(...)" -- now always recorded
  # to {log_dir}/dispatch.log via crunner_dispatch_log(), and ALSO
  # printed to the console only when gpu_log_level>=1 (unchanged
  # visibility behavior, just no longer lost on a plain -g run).
  rev386_validation_helpers.crunner_dispatch_log(log_dir,f"[crunner-dispatch] N={N} entry_maxd_max={entry.maxd_max} binary={entry.binary_path} cmd={cmd}",gpu_log_level)

  rc:int=os.system(cmd)
  found_done,total_sum,kernel_ms_x1000,match_status=rev386_validation_helpers.crunner_parse_result(log_path,entry.done_prefix,entry.correctness_prefix)
  kernel_ms:float=float(kernel_ms_x1000)/1000.0 if kernel_ms_x1000>=0 else -1.0
  ok:bool=(rc==0 and found_done==1 and match_status==1)

  rev386_validation_helpers.crunner_dispatch_log(log_dir,f"[crunner-dispatch-done] N={N} binary={entry.binary_path} rc={rc} found_done={found_done} total_sum={total_sum} kernel_ms={kernel_ms} match_status={match_status} log={log_path}",gpu_log_level)

  return ok,total_sum,kernel_ms
# ===385-INSERT-END===

# ===385-INPUT-FIX-BEGIN===
# 385 r2 (post-real-hardware fix): the FIRST version of this revision
# passed stream_fname (the raw, unfiltered stream bin from
# ensure_constellations_bin_stream()) straight to crunner_run(). That
# is the WRONG file. 364_kernel_maxd14 (and 382's hybrid variant) both
# read the maxd14-FILTERED SoA reference dump -- 7 fields, 28 bytes/
# record -- which is TWO pipeline stages removed from stream_fname:
#   (1) dump_soa_reference_c_port() [361, Codon-native, already in this
#       file] writes the full 10-field/40-byte reference dump
#   (2) the EXTERNAL 363_filter_maxd14_only.py script drops that to the
#       7-field/28-byte maxd14-only subset the .cu files actually read
# Passing the raw stream bin instead meant the real N=21 run on
# 2026-09-07 fed 364_kernel_maxd14 a file in the wrong format/size
# entirely, which is why it was still running 40+ minutes later instead
# of finishing in ~4 minutes. This was caught before any oracle
# comparison happened, not after -- crunner_parse_result() would have
# reported found_done=0 (no valid done line ever appears in that
# scenario), so no wrong total could have been printed as correct.
#
# The fix here is deliberately conservative: it does NOT attempt to run
# stage (2)'s external script automatically in this same patch (that
# would add a new, real-hardware-unverified code path -- os.system
# invoking a second Python process -- on top of an already-corrected
# revision). Instead it resolves the expected filtered filename (which
# matches 382_validate.sh's own SOA7_FILE default exactly) and fails
# fast with a clear message if it is not already present, rather than
# silently substituting the wrong file again.
# [rev386] crunner_input_fname() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.crunner_input_fname

# [rev386] crunner_input_valid() moved to rev386_validation_helpers.py -- see rev386_validation_helpers.crunner_input_valid

# ===389-AUTOBUILD-BEGIN===
# 389: 385's conservative choice (fail fast, never auto-build the
# maxd14-filtered CRunner input) left a real gap Suzuki hit directly:
# N=22's filtered file was never built (N=22 was historically validated
# via bench_mode=33's Codon-internal single-shot, which reads the raw
# stream bin directly, not this filtered format), so bare -g stopped at
# N=22 with [crunner-input-missing] every time. With 384's os.system
# mechanism now proven across 385-388 without incident, and N=23's
# generation about to be attempted anyway, it is time to close this gap
# rather than keep failing fast on every N whose filtered file was
# never built by hand.
#
# ensure_crunner_input_bin() runs the full 2-stage pipeline
# crunner_input_valid()'s docstring always described but 385 never
# executed:
#   (1) dump_soa_reference_c_port() [361, Codon-native] -- builds the
#       10-field/40-byte SoA reference dump from stream_fname, if it
#       does not already exist.
#   (2) the EXTERNAL 363_filter_maxd14_only.py script [os.system,
#       384-proven mechanism] -- filters that down to the 7-field/
#       28-byte maxd14-only format.
# Each stage is skipped if its output already exists and passes the
# same validity check crunner_input_valid() already uses, so re-running
# this on an N that already has a filtered file is a cheap no-op, not
# a rebuild.
def _crunner_filtered_fname(N:int,stream_fname:str)->str:
  # 437: with -pqK the name follows the schedule depth of the records (the stream name already carries the preset count).
  if CRUNNER_FILTER_DEPTH>0:
    return rev386_validation_helpers.crunner_input_fname(stream_fname) if CRUNNER_FILTER_DEPTH<=14 else (f"{stream_fname}.soa_ref_361.bin.maxd16only_413.bin" if CRUNNER_FILTER_DEPTH==15 else (f"{stream_fname}.soa_ref_361.bin.d16only_415.bin" if CRUNNER_FILTER_DEPTH==16 else (f"{stream_fname}.soa_ref_361.bin.d17only_417.bin" if CRUNNER_FILTER_DEPTH==17 else f"{stream_fname}.soa_ref_361.bin.d18only_469.bin")))
  # 434: the name of the filtered input, in one place (it was an expression inside _ensure_crunner_filtered_bin).
  return rev386_validation_helpers.crunner_input_fname(stream_fname) if N<=22 else (f"{stream_fname}.soa_ref_361.bin.maxd16only_413.bin" if N==23 else (f"{stream_fname}.soa_ref_361.bin.d16only_415.bin" if N==24 else (f"{stream_fname}.soa_ref_361.bin.d17only_417.bin" if N==25 else f"{stream_fname}.soa_ref_361.bin.d18only_469.bin")))
def _ensure_crunner_filtered_bin(N:int,stream_fname:str,gpu_log_level:int=0)->Tuple[str,bool]:
  # 413: N >= 23 uses the maxd16 filter (depth <= 15, keeps every record, prints the depth histogram) and its own suffix.
  # 415: N >= 24 runs the same filter with MAXDEPTH=16 (the 424 layout holds 15 frames) into *.d16only_415.bin.
  # 417: N >= 25 runs it with MAXDEPTH=17 (16 frames of layout 425) into *.d17only_417.bin; N = 24 keeps 415's file.
  filtered_fname:str=_crunner_filtered_fname(N,stream_fname)
  # 437: the filter follows a depth: the records' own with -pqK, else the one N has always had (14 / 15 / 16 / 17).
  # 469: N = 26 (7 preset queens) has depth 18: MAXDEPTH=18 into *.d18only_469.bin (19 row slots of ./469_kernel_n26).
  fdepth:int=CRUNNER_FILTER_DEPTH if CRUNNER_FILTER_DEPTH>0 else (14 if N<=22 else (15 if N==23 else (16 if N==24 else (17 if N==25 else 18))))
  filter_env:str="" if fdepth<=15 else ("MAXDEPTH=16 " if fdepth==16 else ("MAXDEPTH=17 " if fdepth==17 else "MAXDEPTH=18 "))
  if rev386_validation_helpers.crunner_input_valid(filtered_fname):
    if gpu_log_level>=1:
      print(f"[crunner-input-reuse] N={N} filtered_bin={filtered_fname}")
    return filtered_fname,True

  soa_ref_fname:str=f"{stream_fname}.soa_ref_361.bin"
  if not rev386_validation_helpers.file_exists(soa_ref_fname):
    if gpu_log_level>=1:
      print(f"[crunner-input-build] N={N} stage=soa_ref building -> {soa_ref_fname}")
    records,checksum=dump_soa_reference_c_port(N,stream_fname,soa_ref_fname,gpu_log_level)
    if gpu_log_level>=1:
      print(f"[crunner-input-build] N={N} stage=soa_ref done records={records} checksum_u64={checksum}")
  elif gpu_log_level>=1:
    print(f"[crunner-input-build] N={N} stage=soa_ref reuse -> {soa_ref_fname}")

  filter_script:str="363_filter_maxd14_only.py" if fdepth<=14 else "413_filter_maxd16_only.py"
  if not rev386_validation_helpers.file_exists(filter_script):
    if gpu_log_level>=1:
      print(f"[crunner-input-build] N={N} stage=filter FAILED: {filter_script} not found in current directory")
    return filtered_fname,False

  # 395a r3: redirected like the sched stage (the 363 filter prints
  # [filter-done]/[filter-depth-histogram] to stdout); -d re-surfaces them.
  filt_log:str=f"{REV_TAG}_crunner_logs/filter_363_N{N}.log"
  os.system(f"mkdir -p {REV_TAG}_crunner_logs")
  if gpu_log_level>=1:
    print(f"[crunner-input-build] N={N} stage=filter running: {filter_env}python3 {filter_script} {soa_ref_fname} {filtered_fname} > {filt_log} 2>&1")
  os.system(f"{filter_env}python3 {filter_script} {soa_ref_fname} {filtered_fname} > {filt_log} 2>&1")
  if gpu_log_level>=1:
    os.system(f"grep '^\\[filter-' {filt_log}")

  ok:bool=rev386_validation_helpers.crunner_input_valid(filtered_fname)
  if gpu_log_level>=1:
    print(f"[crunner-input-build] N={N} stage=filter {'done' if ok else 'FAILED'} -> {filtered_fname}")
  return filtered_fname,ok
def ensure_crunner_input_bin(N:int,stream_fname:str,gpu_log_level:int=0,order:str="raw")->Tuple[str,bool]:
  # 395a: the 3-stage build (361 dump -> 363 filter) is unchanged and is
  # factored into _ensure_crunner_filtered_bin() below, byte-for-byte the
  # 389 logic. The new 4th stage applies only when order=="sched": the
  # filtered bin is permuted by CRUNNER_PERMUTE_SCRIPT into a sibling-
  # preserving schedule-sorted order (394f L3). Callers that pass nothing
  # (bench_mode==39's reordered path) get the 389 behaviour exactly.
  # 434: the schedule-ordered file is what the runner reads. When it is there and valid it is used as it is: the filtered
  # file it was made from is not needed (417 deletes it at N=25; 431's -g 25 then tried to rebuild everything and failed).
  if order=="sched":
    sched_ready:str=f"{_crunner_filtered_fname(N,stream_fname)}.sched394f.bin"
    if rev386_validation_helpers.crunner_input_valid(sched_ready):
      if gpu_log_level>=1:
        print(f"[crunner-input-reuse] N={N} stage=order(sched) sched_bin={sched_ready} (taken first; the filtered bin is not needed)")
      return sched_ready,True
  filtered_fname,ok=_ensure_crunner_filtered_bin(N,stream_fname,gpu_log_level)
  if not ok or order!="sched":
    return filtered_fname,ok
  sched_fname:str=f"{filtered_fname}.sched394f.bin"
  if rev386_validation_helpers.crunner_input_valid(sched_fname):
    if gpu_log_level>=1:
      print(f"[crunner-input-reuse] N={N} stage=order(sched) sched_bin={sched_fname}")
    return sched_fname,True
  # 469: N >= 26 sorts with 469_sched_sort.py (the same order and the same bytes as 394f's sched, in a few hundred MB of RAM;
  # 394f would need about 24 GB for the 1.42e8 records of N = 26). N <= 25 keeps 394f.
  permute_script:str="469_sched_sort.py" if N>=26 else CRUNNER_PERMUTE_SCRIPT
  if not rev386_validation_helpers.file_exists(permute_script):
    if gpu_log_level>=1:
      print(f"[crunner-input-build] N={N} stage=order(sched) FAILED: {permute_script} not found in current directory")
    return sched_fname,False
  # 395a r3: the external tool's own output ([permute-done] ...) goes to the
  # rev-numbered log dir, never to the console. Bare -g prints table rows
  # only (388's contract); -d re-surfaces the tool's summary line.
  perm_log:str=f"{REV_TAG}_crunner_logs/permute_sched_N{N}.log"
  os.system(f"mkdir -p {REV_TAG}_crunner_logs")
  if gpu_log_level>=1:
    print(f"[crunner-input-build] N={N} stage=order(sched) running: python3 {permute_script} sched {filtered_fname} {sched_fname} > {perm_log} 2>&1")
  os.system(f"python3 {permute_script} sched {filtered_fname} {sched_fname} > {perm_log} 2>&1")
  if gpu_log_level>=1:
    # re-surface the tool's summary line on the console (-d only). Done
    # with grep via os.system -- the same mechanism that ran the tool --
    # rather than a new Codon file-read idiom in this file.
    os.system(f"grep '^\\[permute-done\\]' {perm_log}")
  ok2:bool=rev386_validation_helpers.crunner_input_valid(sched_fname)
  if gpu_log_level>=1:
    print(f"[crunner-input-build] N={N} stage=order(sched) {'done' if ok2 else 'FAILED'} -> {sched_fname}")
  return sched_fname,ok2

# ===389-AUTOBUILD-END===

def select_dynamic_preset_queens(N:int,preset_queens:int)->int:
  if N>=5 and N<=17:
    return 5
  elif N>=18 and N<=21:
    return 6
  elif N>=22 and N<=26:
    # 417: N = 25 stays at 7 (8 would mean ~1e9 records: 26 GB sched file, ~135 GB of RSS in 394f; 7 gives ~1e8, required_maxd 17).
    # 469: N = 26 stays at 7 too (141,731,791 records, required_maxd 18 = 19 rows a record; 8 would be over 1e9 records).
    return 7
  elif N==27:
    return 8
  return preset_queens

def _bit_total(N:int)->int:
  mask:int=(1<<N)-1
  def bt(row:int,left:int,down:int,right:int)->int:
    if row==N:
      return 1
    total:int=0
    bitmap:int=mask&~(left|down|right)
    while bitmap:
      bit:int=-bitmap&bitmap
      bitmap^=bit
      total+=bt(row+1,(left|bit)<<1,down|bit,(right|bit)>>1)
    return total
  return bt(0,0,0,0)

def main()->None:
  global FUNCID_REORDER_V2_WINDOW_MULT,FUNCID_REORDER_V2_PHASE_JUMP
  global BROAD_MARKDIST_TAIL_VARIANT
  global CHUNKSHAPE148_BUCKET_RUN
  global CHUNKSHAPE148_ITER_SORT
  global PRESET_QUEENS_OVERRIDE,CRUNNER_FILTER_DEPTH

  expected:List[int]=[0,0,0,0,0,10,4,40,92,352,724,2680,14200,73712,365596,2279184,14772512,95815104,666090624,4968057848,39029188884,314666222712,2691008701644,24233937684440,227514171973736,2207893435808352,22317699616364044,234907967154122528]
  # ===388-DEBUG-FLAG-BEGIN===
  # 388: -d is a free-standing debug flag, position-independent (can
  # appear anywhere: "-g -d", "-d -g", or even mixed into the numeric
  # positional args -- it is stripped out here before any positional
  # parsing happens, so every existing argv[N] meaning below is
  # completely unaffected by whether -d was present or not, or where).
  # This file's own "sys" module reference stays read-only throughout
  # (Codon's native sys.argv is not reassigned); a local filtered copy
  # is used instead, and every argv[N] read below this point uses
  # that local copy under the name `argv`.
  #
  # -d's effect in THIS file is deliberately minimal: it bumps
  # gpu_log_level up to at least 1 (if not already higher) so the
  # existing [xxx] diagnostic print lines -- already present throughout
  # this file, previously only visible by passing an explicit
  # gpu_log_level>=1 positional argument -- become visible without
  # having to know or type that argument. -d does NOT run ncu and does
  # NOT create or write to any directory itself -- see 388's companion
  # 388_debug_run.sh for the rev-numbered log-directory capture (the
  # same bash-tee pattern every *_validate.sh in this project already
  # uses), and see the HANDOFF notes on ncu's own stateful-kernel
  # caveats for why ncu stays a separate, N-fixed script rather than
  # something this per-N loop launches automatically.
  argv_raw:List[str]=sys.argv
  argv:List[str]=[]
  debug_mode:bool=False
  for tok in argv_raw:
    if tok=="-d":
      debug_mode=True
    elif tok=="-pq5":
      PRESET_QUEENS_OVERRIDE=5
    elif tok=="-pq6":
      PRESET_QUEENS_OVERRIDE=6
    elif tok=="-pq7":
      PRESET_QUEENS_OVERRIDE=7
    else:
      argv.append(tok)
  # ===388-DEBUG-FLAG-END===
  nmin:int=DEFAULT_RANGE_NMIN
  nmax:int=DEFAULT_RANGE_NMAX_EXCLUSIVE
  use_gpu:bool=False
  gpu_block:int=32
  gpu_max_blocks:int=484
  gpu_log_level:int=0
  gpu_sort_mode:int=-1
  cross_stripe_safe:bool=CROSS_STRIPE_SAFE_DEFAULT
  debug_chunk_start:int=0
  debug_chunk_count:int=1
  split_probe_chunk_list_spec:str=""
  bench_mode:int=0  # kept modes: 0 normal, 11 stream-bin-build-only, 28 broadmarktail sim, 29 broadmarktail gpu, 30 split145 probe/cache-build, 31 split145 full gpu
  reorder_window_mult:int=FUNCID_REORDER_V2_WINDOW_MULT
  reorder_phase_jump:int=FUNCID_REORDER_V2_PHASE_JUMP
  worker_id:int=0
  worker_count:int=1
  broadmark_tail_variant:int=BROAD_MARKDIST_TAIL_VARIANT
  chunkshape148_bucket_run:int=CHUNKSHAPE148_BUCKET_RUN
  chunkshape148_iter_sort:int=CHUNKSHAPE148_ITER_SORT
  preset_queens_arg:int=5
  requested_preset_arg:int=5
  # ===369-VARINIT-BEGIN===
  # 369: default for the new bench_mode==36 (mem-probe) mode's record
  # count. 1,000,000 is a conservative default known-safe scale (well
  # below N=21's full 2,025,282, which has run cleanly since 361).
  record_limit_arg:int=1000000
  # ===369-VARINIT-END===
  # ===394d-VARINIT-BEGIN===
  # 394d: which stage of the host-side reorder pipeline bench_mode==39
  # hands to the CRunner. 2 = chunkshape148-shaped bin (394c behaviour,
  # default), 1 = broadmarktail base bin only (funcid w/j reorder + rotate,
  # no scorestripe/bucket_run/iter_sort). Used to decompose 394c's B cell
  # (+29.7% at stride 15,488) rung by rung.
  crunner_input_stage:int=2
  # ===394d-VARINIT-END===
  argc:int=len(argv)

  if argc == 1:
    use_gpu=False
    nmin=CPU_FINAL_DEFAULT_N
    nmax=CPU_FINAL_DEFAULT_N+1
    bench_mode=0
    print("CPU auto mode selected")
    print("[241-default] no arguments: CPU N22 default; use -g for A10G range mode")
  elif argc >= 2:
    arg=argv[1]
    if arg == "-c":
      use_gpu=False
      print("CPU mode selected")
    elif arg == "-g":
      use_gpu=True
      print("GPU mode selected")
      # ===395b-DEFAULTS-GATE-BEGIN===
      # 395b: the A10G_FINAL_DEFAULT_* set (the CONFIRMED production
      # parameters -- standing policy from 395b on: every confirmed
      # parameter lives here and is what -g applies) is now applied for
      # argc<=4, i.e. for bare "-g" AND for "-g nmin nmax". Before 395b
      # only argc==2 got it; "-g 21 21" silently fell through to the
      # locals' initial values (bench_mode=0 = the legacy Codon kernel on
      # the raw stream bin, 484x32), which is how 395a r1's G cell ended
      # up measuring the wrong path (8:46, oracle OK, no CRunner log).
      # Any positional argument beyond nmax still overrides, exactly as
      # before, so "-g 21 21 32 484 0 0 5 0" still reaches the legacy path.
      if argc <= 4:
        gpu_block=A10G_FINAL_DEFAULT_BLOCK
        gpu_max_blocks=A10G_FINAL_DEFAULT_MAX_BLOCKS
        gpu_log_level=A10G_FINAL_DEFAULT_LOG_LEVEL
        gpu_sort_mode=A10G_FINAL_DEFAULT_SORT_MODE
        requested_preset_arg=A10G_FINAL_DEFAULT_PRESET
        preset_queens_arg=A10G_FINAL_DEFAULT_PRESET
        bench_mode=A10G_FINAL_DEFAULT_BENCH_MODE
        reorder_window_mult=A10G_FINAL_DEFAULT_REORDER_WINDOW_MULT
        reorder_phase_jump=A10G_FINAL_DEFAULT_REORDER_PHASE_JUMP
        cross_stripe_safe=A10G_FINAL_DEFAULT_CROSS_STRIPE_SAFE
        worker_id=A10G_FINAL_DEFAULT_WORKER_ID
        worker_count=A10G_FINAL_DEFAULT_WORKER_COUNT
        broadmark_tail_variant=A10G_FINAL_DEFAULT_BROADMARK_VARIANT
        chunkshape148_bucket_run=A10G_FINAL_DEFAULT_CHUNKSHAPE148_BUCKET_RUN
        chunkshape148_iter_sort=A10G_FINAL_DEFAULT_CHUNKSHAPE148_ITER_SORT
      # ===395b-DEFAULTS-GATE-END===
    else:
      print(f"Unknown option: {arg}")
      print("Usage: nqueens [-c | -g] [nmin nmax] [gpu_block gpu_max_blocks log_level sort_mode] [preset_queens] [bench_mode] [window] [phase] [cross_stripe_safe] [worker_id worker_count variant]")
      return

    if argc >= 4:
      nmin=int(argv[2])
      nmax=int(argv[3])+1
    if argc >= 5:
      gpu_block=int(argv[4])
    if argc >= 6:
      gpu_max_blocks=int(argv[5])
    if argc >= 7:
      gpu_log_level=int(argv[6])
    if argc >= 8:
      gpu_sort_mode=int(argv[7])
    if argc >= 9:
      requested_preset_arg=int(argv[8])
    if argc >= 10:
      bench_mode=int(argv[9])
      # ===361-CLIGATE-COMMENT-BEGIN===
      # 361: bench_mode==32 (the new soa-ref-dump-only mode) must be
      # added to this whitelist, or it is silently reset to 0 here
      # before the new dispatch branch (see ===361-DISPATCH-INSERT===
      # below) is ever reached. The next 3 lines are unchanged from
      # 356/357/360 except the added "or bench_mode==32" on line 1.
      # ===361-CLIGATE-COMMENT-END===
      # ===365-CLIGATE-COMMENT-BEGIN===
      # 365: bench_mode==33 (the new single-shot mode) added here too,
      # learning directly from 361's r1 bug (bench_mode==32 was
      # silently reset to 0 by this exact gate on the first real run).
      # The next 3 lines are unchanged from 356/357/360/361/362/363/364
      # except the added "or bench_mode==33" on line 1.
      # ===365-CLIGATE-COMMENT-END===
      # ===366-CLIGATE-COMMENT-BEGIN===
      # 366: bench_mode==34 (the new maxd-check mode) added here too,
      # applying the 361/365 lesson from the start. The next 3 lines
      # are unchanged except the added "or bench_mode==34" on line 1.
      # ===366-CLIGATE-COMMENT-END===
      # ===368-CLIGATE-COMMENT-BEGIN===
      # 368: bench_mode==35 (the new maxd-diag mode) added here too,
      # same lesson applied preemptively. The next 3 lines are
      # unchanged except the added "or bench_mode==35" on line 1.
      # ===368-CLIGATE-COMMENT-END===
      # ===369-CLIGATE-COMMENT-BEGIN===
      # 369: bench_mode==36 (the new mem-probe mode) added here too,
      # same lesson applied preemptively. The next 3 lines are
      # unchanged except the added "or bench_mode==36" on line 1.
      # ===369-CLIGATE-COMMENT-END===
      # ===385-CLIGATE-COMMENT-BEGIN===
      # 385: bench_mode==37 (the new maxd-gated CRunner dispatch mode)
      # added here too, same lesson applied preemptively (361/365/366/
      # 368/369 all learned this the same way). The next 3 lines are
      # unchanged except the added "or bench_mode==37" on line 1.
      # ===385-CLIGATE-COMMENT-END===
      # ===386a-CLIGATE-COMMENT-BEGIN===
      # 386a: bench_mode==28/29 (broadmarktail-reorder-sim-only and
      # broadmarktail-reorder-gpu, both standalone debug entry points
      # for build_broad_markdist_tail_reordered_bin -- confirmed unused
      # by Suzuki, function itself stays since bench_mode==31 still
      # calls it internally) REMOVED from this whitelist.
      # ===386a-CLIGATE-COMMENT-END===
      # ===391-CLIGATE-COMMENT-BEGIN===
      # 391: bench_mode==38 (the new staged maxd16 GPU-vs-CPU cross-
      # check) added here too, same lesson applied preemptively.
      # ===391-CLIGATE-COMMENT-END===
      # ===394c-CLIGATE-COMMENT-BEGIN===
      # 394c: bench_mode==39 (CRunner dispatch fed with the chunkshape148-
      # REORDERED input instead of the raw stream order) added here too,
      # same lesson applied preemptively (361/365/366/368/369/385/391).
      # ===394c-CLIGATE-COMMENT-END===
      if not (bench_mode==0 or bench_mode==11 or bench_mode==30 or bench_mode==31 or bench_mode==32 or bench_mode==33 or bench_mode==34 or bench_mode==35 or bench_mode==36 or bench_mode==37 or bench_mode==38 or bench_mode==39):
        print(f"[warning] bench_mode={bench_mode} was removed in 276 restore274/coretrim; using 0")
        bench_mode=0

    # ===361-PRESETGATE-COMMENT-BEGIN===
    # 361: bench_mode==32 added to this condition too, so preset_queens
    # is not silently forced to 5 (with a spurious warning) for the new
    # mode. Note this has no effect on which bin file gets resolved for
    # N=21 either way, since select_dynamic_preset_queens() overrides
    # preset_queens_arg for N>=20 regardless -- but forcing it silently
    # here is still misleading and worth fixing properly. The next 6
    # lines are unchanged from 356/357/360 except the added
    # "or bench_mode==32" on line 1.
    # ===361-PRESETGATE-COMMENT-END===
    # ===365-PRESETGATE-COMMENT-BEGIN===
    # 365: bench_mode==33 added here too, same reasoning as 361's
    # preset_queens gate fix. The next 6 lines are unchanged from
    # 356/357/360/361/362/363/364 except the added "or bench_mode==33"
    # on line 1.
    # ===365-PRESETGATE-COMMENT-END===
    # ===366-PRESETGATE-COMMENT-BEGIN===
    # 366: bench_mode==34 added here too. The next 6 lines are
    # unchanged except the added "or bench_mode==34" on line 1.
    # ===366-PRESETGATE-COMMENT-END===
    # ===368-PRESETGATE-COMMENT-BEGIN===
    # 368: bench_mode==35 added here too. The next 6 lines are
    # unchanged except the added "or bench_mode==35" on line 1.
    # ===368-PRESETGATE-COMMENT-END===
    # ===369-PRESETGATE-COMMENT-BEGIN===
    # 369: bench_mode==36 added here too. The next 6 lines are
    # unchanged except the added "or bench_mode==36" on line 1.
    # ===369-PRESETGATE-COMMENT-END===
    # ===385-PRESETGATE-COMMENT-BEGIN===
    # 385: bench_mode==37 added here too. The next 6 lines are
    # unchanged except the added "or bench_mode==37" on line 1.
    # ===385-PRESETGATE-COMMENT-END===
    # ===386a-PRESETGATE-COMMENT-BEGIN===
    # 386a: bench_mode==28/29 removed here too (see CLIGATE note above).
    # ===386a-PRESETGATE-COMMENT-END===
    # ===391-PRESETGATE-COMMENT-BEGIN===
    # 391: bench_mode==38 added here too.
    # ===391-PRESETGATE-COMMENT-END===
    # ===394c-PRESETGATE-COMMENT-BEGIN===
    # 394c: bench_mode==39 added here too.
    # ===394c-PRESETGATE-COMMENT-END===
    if bench_mode==11 or bench_mode==30 or bench_mode==31 or bench_mode==32 or bench_mode==33 or bench_mode==34 or bench_mode==35 or bench_mode==36 or bench_mode==37 or bench_mode==38 or bench_mode==39:
      preset_queens_arg=requested_preset_arg
    else:
      if requested_preset_arg!=5:
        print(f"[warning] preset_queens={requested_preset_arg} is disabled in normal modes; using 5")
      preset_queens_arg=5

    # ===386a: bench_mode==28/29 removed from this condition (their
    # broadmark_tail_variant/worker_id/worker_count argv parsing below
    # is removed accordingly); 30/31 unaffected.
    if bench_mode==30 or bench_mode==31:
      if argc >= 11:
        reorder_window_mult=int(argv[10])
      if argc >= 12:
        reorder_phase_jump=int(argv[11])
      if argc >= 13:
        cross_stripe_safe=(int(argv[12])!=0)
      if bench_mode==31:
        if argc >= 14:
          worker_id=int(argv[13])
        if argc >= 15:
          worker_count=int(argv[14])
        # ===386b: broadmark_tail_variant CLI override (was argv[15]
        # here) removed -- confirmed unused by Suzuki, variant stays
        # fixed at its adopted default (BROAD_MARKDIST_TAIL_VARIANT=2,
        # set at declaration / A10G_FINAL_DEFAULT_BROADMARK_VARIANT for
        # bare -g). argv[15] itself is intentionally left unconsumed
        # here (not renumbered) so argv[16]/argv[17] below keep their
        # existing positions for anyone with saved command lines.
        if argc >= 17:
          chunkshape148_bucket_run=int(argv[16])
        if argc >= 18:
          chunkshape148_iter_sort=int(argv[17])
      if bench_mode==30:
        if argc >= 14:
          debug_chunk_start=int(argv[13])
        if argc >= 15:
          debug_chunk_count=int(argv[14])
        if argc >= 16:
          split_probe_chunk_list_spec=argv[15]
        # ===386b: broadmark_tail_variant CLI override (was argv[16]
        # here) removed, same reasoning as the bench_mode==31 case
        # above. No further argv slots existed after this one for
        # bench_mode==30, so nothing needed renumbering.

    # ===394d-ARGPARSE-INSERT-BEGIN===
    # 394d: bench_mode==39 gains the same reorder knobs bench_mode==30/31
    # have, in a compact positional layout of its own (mode 39 never had
    # any argv past [9], so nothing is renumbered):
    #   argv[10] window_mult      (default FUNCID_REORDER_V2_WINDOW_MULT=3)
    #   argv[11] phase_jump       (default FUNCID_REORDER_V2_PHASE_JUMP=7)
    #   argv[12] cross_stripe_safe(default 0)
    #   argv[13] bucket_run       (default CHUNKSHAPE148_BUCKET_RUN=2048; 1 = 276-338 order)
    #   argv[14] iter_sort        (default CHUNKSHAPE148_ITER_SORT=9; 0 = 344 order, 1 = 346 order)
    #   argv[15] input_stage      (default 2 = shaped; 1 = broadmarktail base only)
    # The locals below are the SAME ones the 30/31 parser writes, and are
    # copied to the module globals unconditionally right after this block
    # (FUNCID_REORDER_V2_WINDOW_MULT=..., CHUNKSHAPE148_BUCKET_RUN=..., etc.),
    # so the cache filenames and the builders see them exactly as they
    # would for mode 30/31. Bare "-g 21 21 32 484 0 0 7 39" (argc=10) is
    # unchanged from 394c.
    if bench_mode==39:
      if argc >= 11:
        reorder_window_mult=int(argv[10])
      if argc >= 12:
        reorder_phase_jump=int(argv[11])
      if argc >= 13:
        cross_stripe_safe=(int(argv[12])!=0)
      if argc >= 14:
        chunkshape148_bucket_run=int(argv[13])
      if argc >= 15:
        chunkshape148_iter_sort=int(argv[14])
      if argc >= 16:
        crunner_input_stage=int(argv[15])
        if crunner_input_stage<1 or crunner_input_stage>2:
          print(f"[warning] input_stage={crunner_input_stage} is not 1 or 2; using 2 (shaped)")
          crunner_input_stage=2
    # ===394d-ARGPARSE-INSERT-END===

    # ===369-ARGPARSE-INSERT-BEGIN===
    # 369: bench_mode==36 (mem-probe) reuses the same argv[13] slot
    # 30 uses for debug_chunk_start -- unambiguous since this slot is
    # only read when bench_mode is one of 28/29/30/31 above, or 36
    # here; the two are mutually exclusive per invocation.
    if bench_mode==36:
      if argc >= 14:
        record_limit_arg=int(argv[13])
    # ===369-ARGPARSE-INSERT-END===

  # ===388-DEBUG-LOGLEVEL-BEGIN===
  # 388: -d bumps gpu_log_level up to at least 1 if it would otherwise
  # be lower, so the existing [xxx] diagnostic lines throughout this
  # file become visible without needing to know/type the numeric
  # gpu_log_level positional argument. Never LOWERS an explicitly
  # requested higher log_level.
  if debug_mode and gpu_log_level<1:
    gpu_log_level=1
  if debug_mode:
    print(f"[debug-mode] enabled via -d: gpu_log_level={gpu_log_level} (see 388_debug_run.sh for rev-numbered log-directory capture; ncu stays a separate, N-fixed script)")
  # ===388-DEBUG-LOGLEVEL-END===

  FUNCID_REORDER_V2_WINDOW_MULT=reorder_window_mult
  FUNCID_REORDER_V2_PHASE_JUMP=reorder_phase_jump
  BROAD_MARKDIST_TAIL_VARIANT=broadmark_tail_variant
  CHUNKSHAPE148_BUCKET_RUN=chunkshape148_bucket_run
  CHUNKSHAPE148_ITER_SORT=chunkshape148_iter_sort

  if use_gpu and gpu_log_level>=1:
    # ===386a: bench_mode==28/29 standalone-debug print lines removed
    # (their corresponding dispatch blocks are gone too, below).
    if bench_mode==30:
      print(f"split291_final_probe: mode={bench_mode} preset={preset_queens_arg} chunk_start={debug_chunk_start} chunk_count={debug_chunk_count} chunk_list={split_probe_chunk_list_spec}")
    if bench_mode==31:
      print(f"split291_final_full_gpu: mode={bench_mode} preset={preset_queens_arg} worker={worker_id}/{worker_count}")
    if bench_mode==30 or bench_mode==31:
      print(f"funcid_reorder_v2_params: window_mult={FUNCID_REORDER_V2_WINDOW_MULT} phase_jump={FUNCID_REORDER_V2_PHASE_JUMP} param={funcid_reorder_param_tag()} reason={FUNCID_REORDER_V2_DEFAULT_REASON}")
      print(f"broadmarktail_params: version={BROAD_MARKDIST_TAIL_REORDER_VERSION} variant={BROAD_MARKDIST_TAIL_VARIANT} tag={broad_markdist_tail_variant_tag()} window_boost={broad_markdist_tail_window_boost_value()} phase_mix={1 if broad_markdist_tail_use_phase_mix() else 0} rotate_interleave={1 if broad_markdist_tail_use_rotating_interleave() else 0} phase_salt={broad_markdist_tail_phase_salt_value()} reason={BROAD_MARKDIST_TAIL_REORDER_DEFAULT_REASON}")
    if bench_mode==39:
      print(f"crunner_reordered_params: input_stage={crunner_input_stage} window_mult={FUNCID_REORDER_V2_WINDOW_MULT} phase_jump={FUNCID_REORDER_V2_PHASE_JUMP} bucket_run={chunkshape148_bucket_run_value()} run_tag={chunkshape148_bucket_run_tag()} iter_sort={chunkshape148_iter_sort_value()} iter_sort_tag={chunkshape148_iter_sort_tag()} variant={broad_markdist_tail_variant_tag()} block={gpu_block} max_blocks={gpu_max_blocks} stride={gpu_block*gpu_max_blocks}")
    if bench_mode==30 or bench_mode==31:
      print(f"chunkshape148_params: version={CHUNKSHAPE148_REORDER_VERSION} bucket_run={chunkshape148_bucket_run_value()} run_tag={chunkshape148_bucket_run_tag()} reason={CHUNKSHAPE148_DEFAULT_REASON} run_reason={CHUNKSHAPE148_BUCKET_RUN_REASON}")
      print(f"chunkshape148_sort_params: iter_sort={chunkshape148_iter_sort_value()} iter_sort_tag={chunkshape148_iter_sort_tag()} sort_group={chunkshape148_sort_group_chunks()} k_per_thread={K_PER_THREAD_MAXD14} iter_sort_reason={CHUNKSHAPE148_ITER_SORT_REASON}")
      print(f"whi_elim_params: whi_elim=removed guard=or_all_high32 reason={WHI_ELIM_REASON}")

  print(" N:             Total           Unique         hh:mm:ss.ms")
  for N in range(nmin,nmax):
    start_time=datetime.now()
    if N<=5:
      total=_bit_total(N)
      dt=datetime.now()-start_time
      text=str(dt)[:-3]
      print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}")
      continue

    ijkl_list:Set[int]=set()
    constellations:List[Dict[str,int]]=[]
    subconst_cache:Set[Tuple[int,int,int,int,int,int,int,int,int,int,int]]=set()
    preset_queens:int=select_dynamic_preset_queens(N,preset_queens_arg)
    if PRESET_QUEENS_OVERRIDE>0 and N>=CRUNNER_MIN_N:
      preset_queens=PRESET_QUEENS_OVERRIDE  # 437

    if gpu_log_level>=1:
      print(f"[dynamic-preset] N={N} preset_queens={preset_queens}")

    if bench_mode==11:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      print(f"[stream-cache-only] N={N} preset_queens={preset_queens} records={stream_records} bin={stream_fname} valid={1 if rev386_validation_helpers.validate_bin_file(stream_fname) else 0}")
      print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    stream-cache-only")
      continue

    # ===386a: bench_mode==28 (broadmarktail-reorder-sim-only) and
    # bench_mode==29 (broadmarktail-reorder-gpu) standalone dispatch
    # blocks REMOVED -- confirmed unused by Suzuki. The function they
    # both called, build_broad_markdist_tail_reordered_bin(), is left
    # completely untouched: bench_mode==31 below still calls it
    # internally as part of the chunkshape148 pipeline.

    if use_gpu and N>=21 and (bench_mode==30 or bench_mode==31):
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      reorder_fname:str=broad_markdist_tail_reorder_output_fname(N,preset_queens,gpu_block,gpu_max_blocks)
      reorder_records:int=rev386_validation_helpers.count_constellations_bin_records(reorder_fname)
      steps_for_count:int=gpu_block*gpu_max_blocks
      if steps_for_count<=0:
        steps_for_count=15488
      reorder_chunks:int=0
      if reorder_records>0:
        reorder_chunks=(reorder_records + steps_for_count - 1)//steps_for_count
      done_count:int=rev386_validation_helpers.read_stream_done_count(reorder_fname+".done")
      if not (reorder_records==stream_records and done_count==stream_records and rev386_validation_helpers.validate_bin_file(reorder_fname)):
        if gpu_log_level>=1:
          print(f"[split291-base-build] N={N} stream_records={stream_records} existing_records={reorder_records} done_count={done_count} bin={reorder_fname}")
        reorder_fname,reorder_records,reorder_chunks=build_broad_markdist_tail_reordered_bin(N,stream_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level,gpu_sort_mode)
      elif gpu_log_level>=1:
        print(f"[split291-base-reuse] N={N} records={reorder_records} chunks={reorder_chunks} bin={reorder_fname} param={funcid_reorder_run_param_tag(gpu_block,gpu_max_blocks)}")
      base_reorder_fname:str=reorder_fname
      base_reorder_records:int=reorder_records
      shaped_fname:str=chunkshape148_reorder_output_fname(N,preset_queens,gpu_block,gpu_max_blocks)
      shaped_records:int=rev386_validation_helpers.count_constellations_bin_records(shaped_fname)
      shaped_chunks:int=0
      if shaped_records>0:
        shaped_chunks=(shaped_records+steps_for_count-1)//steps_for_count
      shaped_done:int=rev386_validation_helpers.read_stream_done_count(shaped_fname+".done")
      if not (shaped_records==base_reorder_records and shaped_done==base_reorder_records and rev386_validation_helpers.validate_bin_file(shaped_fname)):
        if gpu_log_level>=1:
          print(f"[chunkshape148-build] N={N} source_records={base_reorder_records} existing_records={shaped_records} done_count={shaped_done} bin={shaped_fname}")
        shaped_fname,shaped_records,shaped_chunks=build_chunkshape148_reordered_bin(N,base_reorder_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level)
      elif gpu_log_level>=1:
        print(f"[chunkshape148-reuse] N={N} records={shaped_records} chunks={shaped_chunks} bin={shaped_fname} source_bin={base_reorder_fname}")
      progress_suffix:str=f"split291_{'probe' if bench_mode==30 else 'full'}_{CHUNKSHAPE148_REORDER_VERSION}_{BROAD_MARKDIST_TAIL_REORDER_VERSION}_{broad_markdist_tail_variant_tag()}"
      chunk_only:bool=(bench_mode==30)
      total:int=exec_solutions_gpu_bin_stream_split145(N,shaped_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level,gpu_sort_mode,cross_stripe_safe,chunk_only,debug_chunk_start,debug_chunk_count,split_probe_chunk_list_spec if chunk_only else "",progress_suffix,worker_id if bench_mode==31 else 0,worker_count if bench_mode==31 else 1,0,K_PER_THREAD_MAXD14)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      status:str="ok" if expected[N]==total else f"ng({total}!={expected[N]})"
      if bench_mode==30:
        status="split145-probe"
      if bench_mode==31 and worker_count>1:
        status=f"partial-worker-{worker_id}-of-{worker_count}"
      if gpu_log_level>=1:
        print(f"[split291-{'probe' if bench_mode==30 else 'full'}-done] N={N} source_records={stream_records} base_reordered_records={base_reorder_records} shaped_records={shaped_records} chunks={shaped_chunks} bin={shaped_fname} base_bin={base_reorder_fname} param={funcid_reorder_run_param_tag(gpu_block,gpu_max_blocks)} chunkshape={CHUNKSHAPE148_REORDER_VERSION} window_mult={FUNCID_REORDER_V2_WINDOW_MULT} phase_jump={FUNCID_REORDER_V2_PHASE_JUMP} variant={broad_markdist_tail_variant_tag()} worker={worker_id}/{worker_count} total={total}")
        if bench_mode==31 and worker_count>1:
          print(f"[worker-done] N={N} worker={worker_id}/{worker_count} partial_total={total} expected_total={expected[N]}")
      print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}    {status}")
      continue

    # ===361-DISPATCH-INSERT-BEGIN===
    # 361: additive dump-only bench mode. Resolves the same raw stream
    # bin ensure_constellations_bin_stream() always resolves for this N
    # (no reorder pipeline touched), runs dump_soa_reference_c_port over
    # ALL records, and exits without computing a queens total -- this
    # mode validates the SoA-derivation function in isolation, matching
    # 361's single-variable scope (item 6 on Open Objectives).
    if use_gpu and N>=21 and bench_mode==32:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      out_fname:str=f"{stream_fname}.soa_ref_361.bin"
      records_written,checksum=dump_soa_reference_c_port(N,stream_fname,out_fname,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      print(f"[soa-ref-dump-done] N={N} src_bin={stream_fname} records={records_written} out={out_fname} checksum_u64={checksum}")
      print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    soa-ref-dump-only")
      continue
    # ===361-DISPATCH-INSERT-END===

    # ===365-DISPATCH-INSERT-BEGIN===
    # 365: single-shot (non-chunked) N=21 GPU run, mirroring 364's C
    # host runner protocol exactly (see exec_solutions_gpu_single_shot
    # above). Resolves the same stream bin path 361/362/363/364 all
    # use (no reorder pipeline touched -- broadmarktail/chunkshape148/
    # funcid_reorder are unchanged and unused by this mode, matching
    # 364's C runner which also reads the raw, pre-reorder stream bin).
    if use_gpu and N>=21 and bench_mode==33:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      total,kernel_elapsed_ms=exec_solutions_gpu_single_shot(N,stream_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      print(f"[single-shot-done] N={N} src_bin={stream_fname} total={total} kernel_elapsed_ms={kernel_elapsed_ms}")
      print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}    single-shot")
      continue
    # ===365-DISPATCH-INSERT-END===

    # ===366-DISPATCH-INSERT-BEGIN===
    # 366: maxd-check-only mode, no kernel launch. Resolves/generates
    # the constellation bin for this N (via the unchanged
    # ensure_constellations_bin_stream(), which already supports
    # arbitrary N -- select_dynamic_preset_queens() already handles
    # N up to 27), then reports required_maxd/selected_maxd so it can
    # be determined BEFORE committing to porting kernel_dfs_iter_gpu_
    # maxd16/18/20/21 to C whether N=22-26 actually need them, or fall
    # outside maxd<=21 entirely (in which case even the ORIGINAL Codon
    # kernels do not support that N, a separate and bigger question
    # from the C-port project in item 6).
    if use_gpu and N>=21 and bench_mode==34:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      records,required_maxd,selected_maxd=check_required_maxd_for_N(N,stream_fname,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      print(f"[maxd-check-done] N={N} src_bin={stream_fname} records={records} required_maxd={required_maxd} selected_maxd={selected_maxd}")
      print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    maxd-check-only")
      continue
    # ===366-DISPATCH-INSERT-END===

    # ===368-DISPATCH-INSERT-BEGIN===
    # 368: DIAGNOSTIC-ONLY mode. Does not call check_required_maxd_
    # for_N() (bench_mode==34, still intact above) -- calls the
    # bounds-safe parallel copy check_required_maxd_for_N_diag()
    # instead, to survey the fu range meta_next is indexed with and
    # confirm/refute the out-of-bounds hypothesis for N=22's real-
    # hardware segfault, without crashing.
    if use_gpu and N>=21 and bench_mode==35:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      stats:MaxdDiagStats=check_required_maxd_for_N_diag(N,stream_fname,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      print(f"[maxd-diag-done] N={N} src_bin={stream_fname} records={stats.tasks_scanned} fu_min={stats.fu_min} fu_max={stats.fu_max} "
            f"oob_count={stats.oob_count} first_oob_task_index={stats.oob_task_index} first_oob_fu={stats.oob_fu} "
            f"first_oob_ctrl0={int(stats.oob_ctrl0)} first_oob_markctrl={int(stats.oob_markctrl)}")
      print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    maxd-diag-only")
      continue
    # ===368-DISPATCH-INSERT-END===

    # ===369-DISPATCH-INSERT-BEGIN===
    # 369: DIAGNOSTIC-ONLY mode. Instruments the shared, unmodified
    # bin-load path (count_constellations_bin_records ->
    # read_constellations_bin_range -> build_soa_for_range) -- the
    # exact code both 366/bench_mode=34 and 368/bench_mode=35 crashed
    # inside, at the identical instruction address, before ever
    # reaching schedule_depth_for_task(_diag) -- with VmHWM (peak RSS)
    # checkpoints, and exposes record_limit_arg as a CLI-controlled
    # variable so a validation-harness sweep can locate the memory
    # threshold on real N=22 data without guessing.
    if use_gpu and N>=21 and bench_mode==36:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      loaded,vm_start,vm_after_count,vm_after_read,vm_after_soa=probe_partial_load_memory(N,stream_fname,record_limit_arg,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      print(f"[mem-probe-done] N={N} src_bin={stream_fname} record_limit={record_limit_arg} loaded={loaded} "
            f"vmhwm_start_kb={vm_start} vmhwm_after_count_kb={vm_after_count} vmhwm_after_read_kb={vm_after_read} vmhwm_after_soa_kb={vm_after_soa} "
            f"delta_read_kb={vm_after_read-vm_after_count} delta_soa_kb={vm_after_soa-vm_after_read} delta_total_kb={vm_after_soa-vm_start}")
      print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    mem-probe-only")
      continue
    # ===369-DISPATCH-INSERT-END===

    # ===385-DISPATCH-INSERT-BEGIN===
    # 385: maxd-gated CRunner dispatch. Determines required_maxd for
    # this N via the unchanged check_required_maxd_for_N() (366), looks
    # up a registered CRunner binary via crunner_select_entry_index(),
    # and if one exists, shells out to it via crunner_run() instead of
    # using either Codon GPU path (bench_mode=31/33) or the CPU path.
    # If no entry covers this N's required_maxd, this reports that
    # plainly rather than falling through to a kernel that cannot
    # actually handle the depth (oracle-first: never print a total that
    # wasn't confirmed correct by the CRunner binary's own MATCH line).
    # 387: on either failure mode below (maxd unsupported, or a
    # supported maxd whose CRunner input simply is not built yet),
    # this now BREAKS out of the N loop entirely rather than
    # continuing to the next N. Continuing served no purpose for bare
    # `-g`'s unbounded-range use case: required_maxd only grows with N
    # (366/366-diag), so once one N is unsupported, larger N almost
    # certainly are too -- looping through them would just repeat the
    # same message. This is what turns "print one unsupported row" into
    # "run as far as it can, then stop", matching the continuous-output
    # behavior requested for bare -g.
    # ===391-DISPATCH-INSERT-BEGIN===
    # 391: staged GPU-vs-CPU cross-check for the new maxd16 kernel
    # (390), requested by Suzuki before committing hours of GPU time to
    # N=23's full 44.27M-record run untested. Default stages: 10,000 /
    # 50,000 / 100,000 / 200,000 records, ascending, one result line
    # printed per stage (via maxd16_staged_gpu_cpu_xcheck(), which
    # itself stops at the first mismatch) -- giving natural Ctrl-C
    # points between stages and visible progress even if interrupted.
    if use_gpu and N>=21 and bench_mode==38:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      # 391 r2: was [10000,50000,100000,200000]. Even 10,000 records
      # hung for many minutes with zero output on real hardware (GPU
      # idle at 0% the whole time) because r1's CPU-side loop was
      # single-threaded -- see maxd16_staged_gpu_cpu_xcheck()'s own r2
      # comment. Shrunk by roughly 3 orders of magnitude as an
      # immediate safety measure; @par now spreads the CPU side across
      # available cores too, but the actual per-stage timing on THIS
      # machine is still unmeasured, so starting small and letting each
      # stage's own printed cpu_elapsed inform whether to try a bigger
      # manual run is safer than guessing a new default.
      record_limits:List[int]=[10,50,200,1000]
      all_matched:bool=maxd16_staged_gpu_cpu_xcheck(N,stream_fname,record_limits,gpu_block,gpu_max_blocks,gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      status:str="ok" if all_matched else "mismatch"
      print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    maxd16-staged-xcheck-{status}")
      continue
    # ===391-DISPATCH-INSERT-END===

    if use_gpu and N>=CRUNNER_MIN_N and bench_mode==37:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      records,required_maxd,selected_maxd=check_required_maxd_for_N(N,stream_fname,gpu_log_level)
      if PRESET_QUEENS_OVERRIDE>0:
        CRUNNER_FILTER_DEPTH=required_maxd  # 437
      entry_idx:int=crunner_select_entry_index(required_maxd)
      time_elapsed=datetime.now()-start_time
      text:str=str(time_elapsed)[:-3]
      if entry_idx<0:
        # 388: was an unconditional print() -- now always recorded to
        # crunner_logs/dispatch.log, and only ALSO shown on the
        # console when -d bumped gpu_log_level>=1. The table row right
        # below (the actual "record output") stays a plain print(),
        # always visible, exactly as before -- only the diagnostic
        # line above it moved.
        rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-unsupported] N={N} required_maxd={required_maxd} -- no registered CRunner binary covers this maxd yet",gpu_log_level)
        print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    maxd-unsupported")
        break
      table:List[CRunnerEntry]=crunner_dispatch_table()
      entry_base37:CRunnerEntry=table[entry_idx]
      # ===395a-MODE37-STRIDE===
      # 395a: the production path now passes its launch config to the C
      # binary. gpu_max_blocks (bare -g: A10G_FINAL_DEFAULT_MAX_BLOCKS=800;
      # explicit "-g 21 21 32 <n> ..." overrides) becomes NQ_MAX_BLOCKS
      # through the entry's env_prefix, exactly as bench_mode==39 already
      # does. Before 395a mode 37 ignored gpu_max_blocks for the launch
      # and the binary ran its own default (484), so "-g 21 21 32 484 ..."
      # is unchanged and "-g" now means 800x32.
      entry:CRunnerEntry=CRunnerEntry(entry_base37.maxd_max,entry_base37.binary_path,f"NQ_MAX_BLOCKS={gpu_max_blocks} {entry_base37.env_prefix}",entry_base37.done_prefix,entry_base37.correctness_prefix)
      # 389: was a fail-fast check against rev386_validation_helpers.
      # crunner_input_valid() alone. Now attempts the full 2-stage
      # auto-build (361 dump + external 363 filter script) via
      # ensure_crunner_input_bin() first, and only reports
      # crunner-input-missing if THAT also fails (e.g. the external
      # filter script itself is absent, or it ran but produced
      # something invalid) -- this is what closes the N=22 gap Suzuki
      # hit directly (bare -g stopping there every time because that
      # file had never been built by hand).
      # 395a: order=CRUNNER_INPUT_ORDER adds the 4th (sched) stage.
      filtered_fname,input_ok=ensure_crunner_input_bin(N,stream_fname,gpu_log_level,CRUNNER_INPUT_ORDER)
      rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-config] N={N} block={gpu_block} max_blocks={gpu_max_blocks} stride={gpu_block*gpu_max_blocks} input_order={CRUNNER_INPUT_ORDER} env_prefix={entry.env_prefix.strip()}",gpu_log_level)
      if not input_ok:
        rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-input-missing] N={N} expected={filtered_fname} -- auto-build via ensure_crunner_input_bin() (361 dump_soa_reference_c_port + external 363_filter_maxd14_only.py) was attempted and failed. Check {REV_TAG}_crunner_logs/dispatch.log or rerun with -d for [crunner-input-build] stage detail.",gpu_log_level)
        print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    crunner-input-missing")
        break
      out_bin:str=f"/tmp/crunner_N{N}_results.bin"
      ok,total,kernel_ms=crunner_run(entry,N,filtered_fname,out_bin,expected[N],f"{REV_TAG}_crunner_logs",gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      status:str="ok" if ok else f"ng(crunner total={total} kernel_ms={kernel_ms})"
      rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-dispatch-summary] N={N} binary={entry.binary_path} input={filtered_fname} total={total} kernel_ms={kernel_ms} expected={expected[N]}",gpu_log_level)
      print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}    {status}")
      continue
    # ===394c-DISPATCH-INSERT-BEGIN===
    # 394c: bench_mode==39 -- the CRunner dispatch of bench_mode==37, with
    # exactly ONE difference: the file handed to ensure_crunner_input_bin()
    # is the chunkshape148-REORDERED bin (the same one bench_mode==30/31
    # run Codon's own kernel on), not the raw stream bin. 393-10 found
    # that the production C path had never seen the 330-350 reordering
    # (w3_j7 -1.29%, bucket_run=2048 -4.11%, isort9 -0.82%, all measured
    # on the Codon path); the reordering is a permutation of the task
    # set (333), so the oracle is unchanged.
    #
    # The reorder unit is BLOCK*MAX_BLOCKS (= gpu_block*gpu_max_blocks
    # from argv[4]/argv[5]), and the C runner's stride must match it for
    # the lane grouping to be preserved. So this mode passes
    # NQ_MAX_BLOCKS={gpu_max_blocks} to the C binary through the entry's
    # env_prefix (394b_kernel_maxd14.cu onward reads it; crunner_run()
    # composes cmd as f"{env_prefix}{binary_path} ..."), making argv[5]
    # the single source of truth for BOTH the shaping stride and the
    # launch stride. With the default argv[5]=484 this is a pure
    # input-order change against bench_mode==37; with argv[5]=968 it is
    # the reorder AT the 394b r1 optimum (two variables, both explicit).
    #
    # The base/shaped bins are resolved and, if absent, built with the
    # SAME statements bench_mode==30/31 use (copied verbatim below, not
    # refactored -- single-variable discipline: the 30/31 path itself is
    # untouched). The reorder parameters come from the same globals the
    # 30/31 path uses (w3_j7, bucket_run=2048, isort9, variant=2), i.e.
    # the adopted production values, so for argv[5]=484 the already-
    # cached ..._b32_m484_s15488_run2048_isort9.bin is reused as-is.
    if use_gpu and N>=21 and bench_mode==39:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      reorder_fname:str=broad_markdist_tail_reorder_output_fname(N,preset_queens,gpu_block,gpu_max_blocks)
      reorder_records:int=rev386_validation_helpers.count_constellations_bin_records(reorder_fname)
      steps_for_count:int=gpu_block*gpu_max_blocks
      if steps_for_count<=0:
        steps_for_count=15488
      reorder_chunks:int=0
      if reorder_records>0:
        reorder_chunks=(reorder_records + steps_for_count - 1)//steps_for_count
      done_count:int=rev386_validation_helpers.read_stream_done_count(reorder_fname+".done")
      if not (reorder_records==stream_records and done_count==stream_records and rev386_validation_helpers.validate_bin_file(reorder_fname)):
        if gpu_log_level>=1:
          print(f"[crunner-reordered-base-build] N={N} stream_records={stream_records} existing_records={reorder_records} done_count={done_count} bin={reorder_fname}")
        reorder_fname,reorder_records,reorder_chunks=build_broad_markdist_tail_reordered_bin(N,stream_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level,gpu_sort_mode)
      elif gpu_log_level>=1:
        print(f"[crunner-reordered-base-reuse] N={N} records={reorder_records} chunks={reorder_chunks} bin={reorder_fname} param={funcid_reorder_run_param_tag(gpu_block,gpu_max_blocks)}")
      base_reorder_fname:str=reorder_fname
      base_reorder_records:int=reorder_records
      # 394d: input_stage==1 stops here and hands the broadmarktail base
      # bin to the CRunner; the chunkshape148 stage below is skipped
      # entirely (not built, not touched). input_stage==2 is 394c.
      shaped_fname:str=base_reorder_fname
      shaped_records:int=base_reorder_records
      shaped_chunks:int=reorder_chunks
      if crunner_input_stage>=2:
        shaped_fname=chunkshape148_reorder_output_fname(N,preset_queens,gpu_block,gpu_max_blocks)
        shaped_records=rev386_validation_helpers.count_constellations_bin_records(shaped_fname)
        shaped_chunks=0
        if shaped_records>0:
          shaped_chunks=(shaped_records+steps_for_count-1)//steps_for_count
        shaped_done:int=rev386_validation_helpers.read_stream_done_count(shaped_fname+".done")
        if not (shaped_records==base_reorder_records and shaped_done==base_reorder_records and rev386_validation_helpers.validate_bin_file(shaped_fname)):
          if gpu_log_level>=1:
            print(f"[crunner-reordered-shape-build] N={N} source_records={base_reorder_records} existing_records={shaped_records} done_count={shaped_done} bin={shaped_fname}")
          shaped_fname,shaped_records,shaped_chunks=build_chunkshape148_reordered_bin(N,base_reorder_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level)
        elif gpu_log_level>=1:
          print(f"[crunner-reordered-shape-reuse] N={N} records={shaped_records} chunks={shaped_chunks} bin={shaped_fname} source_bin={base_reorder_fname}")
      elif gpu_log_level>=1:
        print(f"[crunner-reordered-base-only] N={N} input_stage=1 records={shaped_records} bin={shaped_fname} (chunkshape148 stage skipped)")
      # Permutation guard (333: reordering does not alter the task set).
      # If the chosen bin does not carry exactly the stream's record
      # count, the oracle would not be comparable -- stop before the GPU.
      if shaped_records!=stream_records:
        rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-reordered-count-mismatch] N={N} stream_records={stream_records} shaped_records={shaped_records} bin={shaped_fname}",gpu_log_level)
        print(f"{N:2d}:{0:18d}{0:17d}{'':>21s}    crunner-reordered-count-mismatch")
        break
      records,required_maxd,selected_maxd=check_required_maxd_for_N(N,stream_fname,gpu_log_level)
      entry_idx:int=crunner_select_entry_index(required_maxd)
      time_elapsed=datetime.now()-start_time
      text:str=str(time_elapsed)[:-3]
      if entry_idx<0:
        rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-unsupported] N={N} required_maxd={required_maxd} -- no registered CRunner binary covers this maxd yet",gpu_log_level)
        print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    maxd-unsupported")
        break
      table:List[CRunnerEntry]=crunner_dispatch_table()
      entry_base:CRunnerEntry=table[entry_idx]
      # Stride coupling: the C runner's BLOCK*MAX_BLOCKS must equal the
      # shaping stride, so the lane grouping the reorder designed
      # survives the launch. NQ_MAX_BLOCKS is read by 394b_kernel_
      # maxd14.cu and later; older binaries silently ignore it (and
      # would then run 484x32 regardless -- the [gpu-run-done] line's
      # trailing stride= field, present since 394b, is what the harness
      # checks to catch that).
      entry:CRunnerEntry=CRunnerEntry(entry_base.maxd_max,entry_base.binary_path,f"NQ_MAX_BLOCKS={gpu_max_blocks} {entry_base.env_prefix}",entry_base.done_prefix,entry_base.correctness_prefix)
      filtered_fname,input_ok=ensure_crunner_input_bin(N,shaped_fname,gpu_log_level)
      if not input_ok:
        rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-input-missing] N={N} expected={filtered_fname} -- auto-build via ensure_crunner_input_bin() on the REORDERED bin was attempted and failed. Check {REV_TAG}_crunner_logs/dispatch.log or rerun with -d for [crunner-input-build] stage detail.",gpu_log_level)
        print(f"{N:2d}:{0:18d}{0:17d}{text:>21s}    crunner-input-missing")
        break
      rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-reordered-dispatch] N={N} input_stage={crunner_input_stage} shaped_bin={shaped_fname} shaping_stride={steps_for_count} block={gpu_block} max_blocks={gpu_max_blocks} bucket_run={chunkshape148_bucket_run_value()} iter_sort={chunkshape148_iter_sort_value()} env_prefix={entry.env_prefix.strip()}",gpu_log_level)
      out_bin:str=f"/tmp/crunner_N{N}_results_reordered.bin"
      ok,total,kernel_ms=crunner_run(entry,N,filtered_fname,out_bin,expected[N],f"{REV_TAG}_crunner_logs",gpu_log_level)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      status:str="ok" if ok else f"ng(crunner total={total} kernel_ms={kernel_ms})"
      rev386_validation_helpers.crunner_dispatch_log(f"{REV_TAG}_crunner_logs",f"[crunner-reordered-dispatch-summary] N={N} binary={entry.binary_path} input={filtered_fname} input_stage={crunner_input_stage} shaping_stride={steps_for_count} bucket_run={chunkshape148_bucket_run_value()} iter_sort={chunkshape148_iter_sort_value()} total={total} kernel_ms={kernel_ms} expected={expected[N]}",gpu_log_level)
      print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}    {status}")
      continue
    # ===394c-DISPATCH-INSERT-END===
    # ===385-DISPATCH-INSERT-END===

    if use_gpu and N>=21:
      ijkl_list,subconst_cache,stream_records,preset_queens,stream_fname=ensure_constellations_bin_stream(N,ijkl_list,subconst_cache,preset_queens,gpu_log_level)
      total:int=exec_solutions_gpu_bin_stream(N,stream_fname,preset_queens,gpu_block,gpu_max_blocks,gpu_log_level,gpu_sort_mode,cross_stripe_safe,False,0,1)
      time_elapsed=datetime.now()-start_time
      text=str(time_elapsed)[:-3]
      status:str="ok" if expected[N]==total else f"ng({total}!={expected[N]})"
      print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}    {status}")
      continue

    ijkl_list,subconst_cache,constellations,preset_queens=gen_constellations(N,ijkl_list,subconst_cache,constellations,preset_queens)
    if gpu_log_level>=1:
      print(f"[constellation-config] N={N} preset_queens={preset_queens} constellations={len(constellations)}")
    exec_solutions(N,constellations,use_gpu,gpu_block,gpu_max_blocks,gpu_log_level,gpu_sort_mode,cross_stripe_safe)
    total:int=sum(c['solutions'] for c in constellations if c['solutions']>0)
    time_elapsed=datetime.now()-start_time
    text=str(time_elapsed)[:-3]
    status:str="ok" if expected[N]==total else f"ng({total}!={expected[N]})"
    print(f"{N:2d}:{total:18d}{0:17d}{text:>21s}    {status}")

if __name__=="__main__":
  main()
