/*
 * 363_kernel_maxd14.cu
 *
 * rev471 -- the per-record results can be SAVED WHILE THE KERNEL RUNS, and a run can START FROM such a save. Host code only:
 *   the three kernels are 470's, instruction for instruction (the same SASS), and a run without the new switches does what 470 did.
 *   WHY. A chunk loses about 16 minutes at its end whatever its size (N = 26; 471's replay of the queue matched the measured tails,
 *   r = 0.97): its threads stop one by one and a warp runs until its last thread has stopped. 64 chunks lost 3.7 %; N = 27 in 128
 *   chunks would lose about 5 %. An order of the records that would shorten the tail needs their sizes before the run; what is
 *   known before the run removes a third of it. Fewer launches remove it: ONE launch for a GPU's whole share loses 0.2 %. But then
 *   a stop would cost the whole share -- unless the results are saved on the way.
 *   NQ_SNAP_OUT=<file> NQ_SNAP_SEC=<seconds>  (qmrv only): the kernel is launched on its own stream; a second host thread copies
 *       the per-record results off the device every NQ_SNAP_SEC seconds on another stream and writes them to <file> (written
 *       beside it, then renamed: the file is always a whole one). A record that is not finished is 0 in it.
 *   NQ_SNAP_IN=<file>  (qmrv only): the records whose value in <file> is not 0 are DONE; the others are run (a record that was in
 *       flight, and a record whose count really is 0 -- that one is counted again). The kernel gets the records to run, packed;
 *       the results go back to their places, and NQ_REC_OUT / <out> / the total are those of the whole input.
 *       The snapshot has a note beside it, <file>.info: the record count and a hash of the input. NQ_SNAP_IN refuses a snapshot
 *       whose note names another input (return code 1): a snapshot of another file would give a wrong total without any sign.
 *   A STOP. With NQ_SNAP_OUT set, SIGTERM or SIGINT makes the snapshot thread take ONE MORE snapshot and end the program with
 *       return code 5 ("stopped, the snapshot is the state"): a stop then costs the records in flight, not the time since the
 *       last snapshot. Without NQ_SNAP_OUT the signals do what they always did.
 *   NQ_SNAP_TEST_MB=<MB>  (a test's switch): every snapshot also copies that many MB of a spare device buffer to the host, so a
 *       short run with few records can carry the copy of a long run's snapshot (a quarter of N = 27 is 475 MB).
 *   WHAT IS NOT KNOWN before the machine has run it: whether the copy goes through while the kernel runs (or waits for its end),
 *   and whether it moves the kernel's time. 471_validate.sh measures both before it tries a stop and a restart.
 *
 * rev470 -- N = 27. ONE source, THREE binaries. The two of 469 are not touched (the same SASS):
 *     ./470_kernel_maxd16   the default build = 468's kernel (SASS de5a076e63289e1c, 616 instructions, 96 B, 48 registers): N <= 25.
 *     ./470_kernel_n26      -DQMRV_N26=1 = 469's N = 26 kernel (SASS e114f6f974d1d1f6, 616, 104 B, 48): 19 row slots, N <= 26.
 *     ./470_kernel_n27      -DQMRV_N27=1: 20 row slots (MRV_MAXROWS 20) and N <= 27 (MRV_MAXN 27). N = 27 with 7 preset queens has
 *                           schedule depth 19 = 20 rows a record (237,550,545 records; 199,996,156 of them have 20 rows, the others
 *                           17 .. 19: the start constellations that preset_queens_for_sc() gives 8, 9 or 10 preset queens).
 *                           616 instructions and 48 registers again (SASS a69a66194b3ddd41, nvcc 13.0.88 off the machine); 11
 *                           instructions differ from the N = 26 build, all of them in a constant (the row count, the block's
 *                           offsets). The block of a thread is 112 B (21 row words 84 B + rw 21 B).
 *   N = 27 is the LAST board size this row word holds: candidates in bits 0 .. 26, pos << 27 (the highest pos of N = 27 is 21).
 *   The key is pc << 5 | slot with slot <= 20; a frame is 16 bits (row slot 5, column 5, flag 1, pos 5); the diagonal words are
 *   64 bits (column + pos <= 26 + 31). Nothing in the search is new.
 *   Why a third binary and not 20 rows for N = 26 too: the 112 B block has not been measured on the GPU, and N = 26 has its
 *   per-record results from the 104 B binary. (On the CPU the 20-row build gives the default's / the N = 26 build's result and
 *   every counter on samples of N = 21, 23, 25 and 26.)
 *   QMRV_ORDER_CR: 20 rows take the centre 13 (rows - 7). Not tuned for 20 rows.
 *   Counted off the machine, CPU: 24 records of N = 27 from the start constellations with 8 .. 10 preset queens (17 .. 19 rows): the
 *   plain count == the reference == this kernel's 20-row build, a record. 4 records with 20 rows (function ids 0, 12, 19, 23):
 *   the plain count == the 20-row build, a record.
 *
 * rev469 -- N = 26. ONE source, TWO binaries (and one gate on the input: see refuse_p5_records -- records of the functions 8 .. 11 are
 *   refused; they are the records of a fault of the record builder that N = 26 is the first to reach):
 *     ./469_kernel_maxd16   the default build = 468's kernel text for text (SASS de5a076e63289e1c, 616 instructions, 96 B,
 *                           48 registers): N <= 25, 18 row slots. Nothing in it changes.
 *     ./469_kernel_n26      built with -DQMRV_N26=1: 19 row slots (MRV_MAXROWS 19) and N <= 26 (MRV_MAXN 26). N = 26 with 7
 *                           preset queens has schedule depth 18 = 19 rows a record (N = 25: depth 17 = 18 rows). The search, the
 *                           trip and its instructions are the default build's: 616 instructions and 48 registers again; only the
 *                           block of a thread grows, 96 B -> 104 B (20 row words 80 B + rw 20 B; pri 32 B and the frames 40 B
 *                           lie in the row words as before). qmrv only: the dfs / queue frames (layout 425) hold N <= 25.
 *   Why two: the 104 B block has not been measured, and N <= 25 is production. The .py sends required_maxd <= 17 to the first
 *   binary and 18 to the second.
 *   Nothing else is new for N = 26 in this kernel: a row word is candidates (bits 0 .. 26) | pos << 27, pos <= 31; the two diagonal
 *   words are 64 bits (column + pos <= 25 + 31); the key is pc << 5 | slot with slot <= 19; the schedule is walked once a record
 *   (qmrv_rows), not kept in a word; a frame is 16 bits. A record with more than MRV_MAXROWS rows or a pos above 31 is refused by
 *   NQ_LOGIC=rowscan (the gate of every new input) and stops the CPU harness.
 *   QMRV_ORDER_CR: 19 rows take the centre 12 (rows - 7), by the rule 466 counted up to 18 rows. Not tuned for 19 rows here: on N = 26
 *   samples the centre 11 (-DQMRV_ORDER_CD=8) counts slightly fewer trips (469's notes); the results a record are the same either way.
 *
 * rev468 -- PRODUCTION SWITCH, measured in 467's cells: QMRV_JMP 1 is the default -- a pop jumps over the run of no-sibling frames on top
 *   of the stack. The search tree is 466's (the same scans, commits and queens, the same result a record); the trips are 0.867 x 466's.
 *   467 on NQ_CRunner (2026-12-14 15:35 .. 15:51, 467_validate.sh, OK=39 FAIL=0), J = this build against D = 466's kernel, each binary run
 *   directly at 64 x 1120, SM 1710 MHz:
 *     N=21  D 22,091.965 / 22,065.514 ms   J 20,467.082 / 20,381.725 ms   J / D 0.9251
 *     N=22  D 188,100.469 ms               J 173,402.312 ms               J / D 0.9219   (at one clock 0.9220)
 *   Every cell: the oracle, MATCH, production's results.bin. Registered 0.92 .. 0.98, the line 0.985: met at both N.
 *   The default build's SASS is what 467 ran as J: de5a076e63289e1c, 616 instructions, 96 B, 48 registers. -DQMRV_JMP=0 is 466's kernel
 *   (e806f2598c35f1e1, 602). The [gpu-logic] line says qmrv_jmp=1.
 *   Registered for -g 21 23 against 466's values: N=21 0.915 .. 0.935, N=22 0.912 .. 0.932, N=23 0.910 .. 0.932 (about 25 min 5 s).
 *   The line: all three <= 0.985 x 466's -> production = 468.
 *
 * rev467 -- TRIAL J, counted off the machine on the real samples: QMRV_JMP 1 -- a pop jumps over the run of no-sibling frames on top of the
 *   stack. The default build (QMRV_JMP 0) is 466's kernel: the text of the search after the preprocessor is 466's, and so is the SASS
 *   (e806f2598c35f1e1, 602). Only the [gpu-logic] line has one more field (qmrv_jmp=).
 *   What it removes: 72% of the commits have a single child, and each pushes a frame that is only there to take its queen off again.
 *   A pop walks those frames two a trip; a trip that ends on one places nothing. On 466's T samples those idle trips are 15.9 .. 16.4%
 *   of all trips (N=21 .. 25).
 *   How: the node state (dA, dB, fcol, alive) becomes the BASE of the run -- a commit moves it to the node only when the frame it pushes
 *   has a sibling, and keeps the stack height above that frame (jsp). A pop sets sp = jsp (the state needs no restoring) and then pops
 *   as before, in the same trip. The queens are placed in the child state itself (ob = the bit in hand). The frames are still written.
 *   Counted (2026-12-14, CPU, the samples NQ_CRunner cut with 466_slices_for_count.sh = 466's T samples): the same result a record, the
 *   same scans / commits / queens; trips x 0.8677 (N=21), 0.8678 (22), 0.8668 (23), 0.8669 (24), 0.8670 (25); 81 .. 83% of the idle trips
 *   go. A model of the pop (467_treemodel.c with the walk) gives the kernel's idle trips to 2 .. 5 in 10^7 and the same numbers for J.
 *   SASS (nvcc 13.0.88): J de5a076e63289e1c, 616 instructions (+14: SEL +7, IMAD.MOV +8, LOP3 +2, SHF +1, CS2R +1, ULDC -5), 96 B, 48
 *   registers -- no register more than the default. Registered: J / D 0.92 .. 0.98 at N=21 and N=22; the line is 0.985.
 *   Also here, for counting only (CPU harness, never in a kernel): QMRV_ORDER_TAB 1 -- the slot table from NQ_QMRV_ORDER, and
 *   NQ_QMRV_TRIPS_OUT (the trips of each record). Used on 12/14 to count the shape of the tie order: 466's shape is the floor.
 *
 * rev466 -- PRODUCTION SWITCH, counted off the machine: QMRV_ORDER_CR 1 (the default) -- the centre of the tie order by the record's rows.
 *   Among rows with equally few candidates the search takes the lowest slot; since 436 the slots run centre first from schedule depth 8
 *   (QMRV_ORDER 1, QMRV_ORDER_C 8), a value counted on 12/3 at N=21, where a record has 15 rows. Counted again on the real inputs
 *   (2026-12-11 14:02 .. 14:08, NQ_CRunner, CPU, 465_count_order_c.sh, the samples of 465's T step; trips against centre 8):
 *     N=21 (15 rows, 507 records): 9 1.0007, 10 1.0090, 11 1.0206        N=22 (15 rows, 479): 9 1.0008, 10 1.0068, 11 1.0157
 *     N=23 (16 rows, 295): 9 0.9947, 10 0.9973, 11 1.0045                N=24 (17 rows, 167): 9 0.9905, 10 0.9888, 11 0.9929
 *     N=25 (18 rows, 65): 9 0.9853, 10 0.9780, 11 0.9764                 -- the best centre is rows - 7.
 *   QMRV_ORDER_CR 1: a record with more than QMRV_ORDER_C + QMRV_ORDER_CD (8 + 7) rows takes the depth rows - 7 as its centre; a record
 *   with 15 rows or fewer keeps 8, so its table -- and its tree, trip for trip -- is 463's (N=21, N=22). qmrv_rows is as it was: it
 *   puts a row's word at QMRV_SLOT(depth); the record set-up reads it there and gives the row the slot qmrv_slot_c(depth, centre).
 *   Counted (nvcc 13.0.88 on my side): 602 instructions for 588 (SASS sha e806f2598c35f1e1), all 14 in the record set-up; the
 *   instructions of a trip (everything outside the set-up) are 463's text for text, registers included; 96 B, 48 registers.
 *   -DQMRV_ORDER_CR=0 is 463's kernel (sha 93c65337e78ea439).
 *   CPU (records made by the .py's own generator run as Python): N=17 (all 49,207 records, 12 rows) and N=21 (1,012 records, 15 rows):
 *     the same result a record and every counter the same as 463's; records with 16, 17, 18 rows (73, 27, 9): the same result a
 *     record, and the trips counted with the centre fixed at 9, 10, 11 (241,445,378 / 514,752,474 / 1,311,561,803).
 *   WHAT 465 MEASURED (2026-12-11 11:09 .. 11:31, NQ_CRunner, OK=45, FAIL=0; logdir 465_validate_20261211_110911): P / D = 1.0183 at
 *     N=21, 1.0193 at N=22 (registered 0.965 .. 1.005; the line 0.985): QMRV_KP 5 not adopted, production stays 463. Q / D 1.0093.
 *     The verdict's read of rw is not what 464's K gained; a change of fewer than ten instructions moves the time by 1 .. 2 % either way.
 *   466: the N=21 cells Y N N Y (Y = -DQMRV_ORDER_CR=0), then -g 21 23. Line (set before the run): N=21 and N=22 <= 1.005 x 463's,
 *     N=23 <= 0.998 x 463's (the trips 0.9947) -> production = 466.
 *
 * rev465 -- TRIAL, counted off the machine: QMRV_KP 5 / 4 -- 463's order (the SAME tree, trip for trip) with the row's pos carried in the
 *   key, so the verdict takes the best row from the key and does not read rw[]. The DEFAULT build is 463's kernel (QMRV_KP 0: SASS
 *   sha 93c65337e78ea439, 588 instructions); the candidate P is built with -DQMRV_KP=5 -DQMRV_ONE=0, the control Q with -DQMRV_KP=4
 *   -DQMRV_ONE=0.
 *   Why: 464's K (pos breaks the tie; no table) made a trip 0.968 x 463's although it removed 16 of a trip's 232 instructions, and
 *   two things had changed at once: a row no longer read pri[] (8 loads and their 8 addresses, beside the row's own chain), and the
 *   verdict no longer read rw[] (one load, ON the chain key -> pos -> the best row's candidates -> the commit). 465 does the second
 *   alone. QMRV_KP 5: the table is 16 bits an entry, (slot << 5) | pos; a row's key is (pc << 10) + pk[pos] -- 11 instructions a row
 *   as 463's; the verdict's pos is key & 31. The block stays 96 B: the set-up sees its row words (76 B) and rw (19 B), the search
 *   sees pk (28 entries, 56 B) and the frames (38 B) laid over the row words' tail and rw (rw is not read after the set-up).
 *   QMRV_KP 4: the 8-bit table as it is, the key (pc << 10) + (pri[pos] << 5) + pos -- one instruction more a row (the control: what
 *   8 instructions beside the chain cost).
 *   Counted (nvcc 13.0.88 on my side), in the loop: 463 T 132 R 100; P: T 132 R 102 (the verdict -2: the load and its address; +2 and
 *   +1 for the constant 1 of QMRV_ONE 0, +1 a copy; SASS sha d021da8702f66bc5, 588 instructions, 96 B, 48 registers); Q: T 132 R 109
 *   (sha c7bb7f429ab57083, 601). With QMRV_ONE 1: KP 5 592 instructions (T 134 R 103), KP 4 593 (T 130 R 108).
 *   CPU (records made by the .py's own generator run as Python): P and Q against 463's -- the same result a record AND every counter
 *     the same (trips, rows, scans, commits, pops, frames ...): N=17 (all 49,207 records, the oracle 95,815,104, 404,397,207 trips),
 *     N=21 (1,012 random records of the 2,025,282), and records with one preset queen fewer for the deep stacks: N=22 (73 records,
 *     16 rows), N=23 (27, 17 rows), N=24 (9, 18 rows = MRV_MAXROWS; the highest pos 19). The sanitizers on P: nothing in the search.
 *   WHAT 464 MEASURED (2026-12-10 19:02 .. 19:24, NQ_CRunner, OK=41, FAIL=0; logdir 464_validate_20261210_190235): K / D = 1.0101 at
 *     N=21, 1.0009 at N=22 (registered 0.930 .. 0.975; the line 0.97): not adopted, production stays 463. L / D 1.1217. K's trips
 *     1.0434 (N=21) .. 1.0104 (N=25, 65 records). The night (464_night_k24.sh, 19:28 .. 03:38): N=24 K 14,599,097 ms (4 h 3 min
 *     19.1 s, 1710.0 MHz, 273 W), D 14,767,224 ms (4 h 6 min 7.2 s, 1705.1 MHz, 299 W): K / D = 0.9886, at one clock 0.9915. D's
 *     time x clock is the afternoon's (14,844,837 ms at 1696.0 MHz) to 0.01 %.
 *   465: N=21 cells, the GPU warmed by two runs first: D P Q Q P D; N=22 cells: D P P D (D = the default).
 *     Line (set before the run): P / D <= 0.985 at N=21 and at N=22 -> 466 makes QMRV_KP 5 the default and runs -g 21 23.
 *
 * rev464 -- TRIAL, counted off the machine: QMRV_KP -- what breaks a tie between rows with equally few candidates. The DEFAULT build is 463's
 *   kernel (QMRV_KP 0: SASS sha 93c65337e78ea439, 588 instructions); the candidate is built with -DQMRV_KP=2 -DQMRV_ONE=0.
 *   463 breaks a tie by the row's slot (centre first), read from pri[] -- a local-memory load and its address, 2 of a row's 11
 *   instructions. QMRV_KP 2 breaks it by the row's pos, highest first: the key is the signed pc * 32 - pos, no table is read, and
 *   the verdict takes the row from the key (no read of rw[] either). A DIFFERENT TREE: the same result a record, more trips.
 *   Counted (nvcc 13.0.88 on my side), in the loop: 463 T 132 R 100; QMRV_KP 2 with QMRV_ONE 0: T 133 R 86 (SASS sha 650308ccbe67427f,
 *   570 instructions, 96 B, 47 registers); QMRV_KP 1 (lowest pos first, a control): T 134 R 87 (sha 18acee897d2e7d74, 575).
 *   Trips against 463's (CPU, records made by the .py's own generator run as Python): QMRV_KP 2: N=17 (all 49,207 records, the
 *     oracle 95,815,104) 1.0350; N=21 (1,000 random records of the 2,025,282) 1.0440; N=22 (600) 1.0363; N=23 (400) 1.0302.
 *     QMRV_KP 1: N=21 1.1400. QMRV_KP 3 (pos ^ M): the best M (15) 1.0241 on 250 records where QMRV_KP 2 has 1.0465, for one more
 *     instruction a row -- not built here by default.
 *   WHAT 463 MEASURED (2026-12-10 13:18 .. 13:59, NQ_CRunner, OK=49, FAIL=0; logdir 463_validate_20261210_131848): -g 21 23: N=21
 *     22,261.240 ms, N=22 188,578.906, N=23 1,636,390.625 (27 min 16.4 s) = 0.9377 / 0.9301 / 0.9350 x 462's; the oracle, MATCH and
 *     production's results.bin at each N; 463 is production. The ruler (R + 0.6 x T) had said 0.914: the copies, compares and
 *     branches that 463 removed weigh less than the shifts and counts that 460 / 462 removed. The N=21 cells: H 0.9670, A 0.9560,
 *     B 0.9488, C 0.9327 x D, and D again 1.0063 x D -- the GPU warmed from 30 C to 64 C over the cells. The night's -g 5 24
 *     (14:07 .. 18:47): every N ok; N=19 398.732 ms, N=20 2,875.699, N=24 14,844,837 (4 h 7 min 24.8 s = 0.9317 x 462's).
 *   464: N=21 and N=22 cells, the GPU warmed by two runs first, 463 and the candidate in turn (D K L K D at N=21, D K K D at N=22).
 *     Line (set before the run): K / D <= 0.97 at N=21 and at N=22 -> 465 makes QMRV_KP 2 the default and runs -g 21 23.
 *
 * rev463 -- PRODUCTION SWITCH, counted off the machine: six switches in the T part, on by default -- QMRV_HQ 1, QMRV_PZ 2, QMRV_VN 1, QMRV_PV 1,
 *   QMRV_ONE 1, QMRV_MK 2. The same search as 462's, node for node and trip for trip (the same result a record, the same counters).
 *   kernel_qmrv_gpu: 588 instructions for 612; in the loop itself (the record set-up left out) T 132 for 155 and R 100 for 103.
 *   The default build must be SASS sha 93c65337e78ea439 (588, 96 B, 48 registers: nvcc 13.0.88 on my side, which gives 462's file 462's
 *   sha db93e5bf87b2891c); its search text after preprocessing is sha 5f66f720a892e81f.
 *   Y = -DQMRV_HQ=0 -DQMRV_PZ=0 -DQMRV_VN=0 -DQMRV_PV=0 -DQMRV_ONE=0 -DQMRV_MK=0 is 462's kernel (text sha 710dadba147a2911, SASS
 *   db93e5bf87b2891c, 612); Y and 462's Y (-DQMRV_T2R=0 -DQMRV_SPP=0 -DQMRV_RZ=0) is 461's, and so on down as before.
 *   WHAT 462 MEASURED (2026-12-09 15:07 .. 15:47, NQ_CRunner, OK=39, FAIL=0; logdir 462_validate_20261209_150703): -g 21 23: N=21
 *     23,740.982 ms, N=22 202,740.875, N=23 1,750,133.250 (29 min 10.1 s) = 0.9433 / 0.9435 / 0.9440 x 461's; the oracle, MATCH and
 *     production's results.bin at each N; 462 is production. The night's -g 5 24 (17:12 .. 22:12): every N ok; N=19 425.219 ms,
 *     N=20 3,075.869, N=24 15,932,621 (4 h 25 min 32.6 s = 0.9442 x 461's).
 *   HOW 463 WAS FOUND (2026-12-10, no GPU): the T part was read in SASS for what nvcc cannot know or does on every way out of a block.
 *     QMRV_HQ 1    "if (has_q != 0) push" at the commit. has_q is 0 at a record's root only. Now the root's commit pushes too: its
 *                  frame is flagged "no sibling" (p_av is 0 there -- what 462's QMRV_RZ rests on), a record is finished at sp <= 1,
 *                  and that frame is what stk[-1] was. has_q, its test, the second copy of the commit's six moves and two copies
 *                  in the rows go. Alone: 612 -> 601; the loop 258 -> 244.
 *     QMRV_PZ 2    the pop's "if the frame has a sibling" as a mask (the flag bit joins the shift count): no branch. Alone: 610.
 *     QMRV_VN 1    the verdict asks "two rows left?" first; the best row and its candidates are made on the commit's path only.
 *     QMRV_PV 1    the place takes the lowest bit of p_av before its test (bit != 0): no copy of p_av around the place.
 *     QMRV_ONE 1   the 1 of "1 << n" is bm & 1, made once: nvcc loaded the literal again in the pop, the place and the rows.
 *     QMRV_MK 2    no mode: key >= 32 says "a scan has ended and has no verdict"; the pop and the claim set key to 0.
 *     The last four change little alone and together with QMRV_HQ and QMRV_PZ: T 141 -> 132, R 101 -> 100.
 *     Counted and not kept: the commit's push before the best row (QMRV_VN 2: 606), QMRV_PZ 1 / 3, QMRV_MK 1.
 *     The ruler: time ~ R + 0.6 x T fits 457 -> 461 (0.899 measured) and 461 -> 462 (0.9435). It gives 463 0.914 x 462's.
 *   CPU (2026-12-10, gcc -DQMRV_STATS; plain sub-boards). 16 queens with 3 placed (2,236 records, 327,576,030 trips, sum 14,772,512):
 *     the default, each switch alone and the cells' builds == 462's file a record and in every counter. 18 queens with 4 placed,
 *     the first 4,000 records (1,235,523,467 trips): the default == 462's the same way. Address / undefined-behaviour sanitisers
 *     (the default, 300 records): nothing in the search. The N=21 input is not on my side: 463_validate.sh repeats this first.
 *   463: the .py's -g path runs ./463_kernel_maxd16; N=21 cells (D = Y, H, A, B and the default) and then -g 21 23. Lines (set
 *     before the run, x 462's 23,740.982 / 202,740.875 / 1,750,133.250 ms): 0.985 at each N.
 *
 * rev462 -- PRODUCTION SWITCH, counted off the machine: three switches, on by default -- QMRV_T2R 3, QMRV_SPP 1, QMRV_RZ 1. The same search
 *   as 461's, node for node and trip for trip (the same result a record, the same counters); 612 instructions for 634. The default
 *   build's kernel_qmrv_gpu must be SASS sha db93e5bf87b2891c (612, 96 B, 48 registers: nvcc 13.0.88 on my side, which gives 461's
 *   file 461's sha dfdfa6829d3b0b66); its search text after preprocessing is sha 710dadba147a2911.
 *   Y = -DQMRV_T2R=0 -DQMRV_SPP=0 -DQMRV_RZ=0 is 461's kernel (text sha 59b686b1cc0d0c26, SASS dfdfa6829d3b0b66, 634); Y and 461's Z
 *   (-DQMRV_SLM=0 -DQMRV_DX=0 -DQMRV_OT=0 -DQMRV_RB1=0 -DQMRV_T2S=0 -DQMRV_POP2M=0) is 457's; with -DQMRV_FSC=0 too, 456's;
 *   -DQMRV_PB=0 -DQMRV_FSC=0 is 452's (the three switches are in the QMRV_PB 1 function only, and need 461's defaults).
 *   WHAT 461 MEASURED (2026-12-08 15:55 .. 16:38, NQ_CRunner, OK=37, FAIL=0; logdir 461_validate_20261208_155535): -g 21 23 with 460's
 *     B as the default: N=21 25,167.479 ms, N=22 214,885.203, N=23 1,853,918.125 (30 min 53.9 s) = 0.8957 / 0.9005 / 0.8967 x 457's;
 *     the oracle, MATCH and production's results.bin at each N; every registered band held; 461 is production. The night's -g 5 24
 *     (16:48 .. 22:06): every N ok; N=19 449.545 ms, N=20 3,268.735, N=24 16,873,636 (4 h 41 min 13.6 s = 0.9023 x 457's kernel).
 *     N=23 is 53.9 s above 30 minutes: 0.971 x is what is missing.
 *   HOW 462 WAS FOUND (2026-12-09, no GPU): the T part of a trip derives again what the trip before it has just made, and carries one
 *     statement that never does anything. Each spelling was compiled and counted in SASS before it was kept.
 *     QMRV_T2R 3   the two-row count. A node with two rows left is scanned in ONE trip: row 1 evaluates the higher row, rows 2 .. 8
 *                  the lower one (sl stays in a). 461's verdict then derives both rows again: bfind(ca), bfind(sl), the other row's
 *                  pos, its candidate word (two shifts and a LOP3), two popcounts. Now the trip's oc1 / oc8 (the two candidate
 *                  words), its first and last bit index and the two popcounts stay in registers and the count is made from them
 *                  (it is symmetric in the two rows). The block: 23 instructions -> 15 (FLO -2, POPC -2, SHF -2, LOP3 -2); one
 *                  register copy more in the rows. 1 = the words only (631), 2 = and the indices (632), 3 = and the popcounts (627).
 *     QMRV_RZ 1    "if (live == 0) if (has_q == 0) p_av = 0" after the verdict. has_q is 0 only between a record's claim and its first
 *                  queen; the claim is made under p_av == 0 and nothing between the two writes p_av: the statement never changes
 *                  anything, but nvcc cannot know, and it costs every verdict a LOP3, a SEL and the copies that merge p_av / p_pos
 *                  around it. Without it: 634 -> 622. The CPU build checks the claim it rests on ([QMRV-RZ]).
 *     QMRV_SPP 1   the pop's first read as (stk - 1)[sp]: the IADD3 that made sp - 1 goes. 633.
 *     Counted and not kept: the stack by a pointer (64 bits wide to nvcc: 647); the frame as two bytes side by side (nvcc loads a
 *     word and takes it apart with PRMT: 634). QMRV_FB 1 (the frame in two byte tables: 3 ALU instructions fewer in the pop, two
 *     loads and one store more) is in the file and NOT in the default: what a load costs here is a measurement, not a count.
 *     All three together: 612 (IADD3 -1, SHF -2, LOP3 -3, FLO -2, POPC -2, SEL -1, IMAD.MOV -5, BRA -1).
 *   CPU (2026-12-09, gcc -DQMRV_STATS; plain sub-boards). 16 queens with 3 placed (2,236 records, 327,576,030 trips, sum 14,772,512):
 *     the default, each switch alone, T2R 1 / 2 / 3, QMRV_FB 1 and all together == 461's file a record and in every counter.
 *     18 queens with 4 placed, the first 4,000 records (1,235,523,467 trips): the default == Y the same way. Address /
 *     undefined-behaviour sanitisers (the default and QMRV_FB 1, 300 records): nothing in the search.
 *     The N=21 input is not on my side: 462_validate.sh repeats this on N=21's first records and on samples of N=21 .. 25 first.
 *   462: the .py's -g path runs ./462_kernel_maxd16; -g 21 23. Lines (set before the run, x 461's 25,167.479 / 214,885.203 /
 *     1,853,918.125 ms): 0.985 at each N. Registered: N=21 0.940 .. 0.970, N=22 0.940 .. 0.972, N=23 0.940 .. 0.972 (29 min 3 s ..
 *     30 min 2 s); by the ruler 0.951, by the instruction count 0.956. And: N=23 goes UNDER 30 minutes (it needs 0.9709).
 *
 * rev461 -- PRODUCTION SWITCH: 460's variant B is the default -- QMRV_SLM 1, QMRV_DX 1, QMRV_OT 6, QMRV_RB1 1, QMRV_T2S 1, QMRV_POP2M 4.
 *   The same search as 457's, node for node; 634 instructions for 671. The default build's kernel_qmrv_gpu must be the binary 460
 *   measured as B (SASS sha dfdfa6829d3b0b66, 634, 96 B, 48 registers); its search text after preprocessing is sha
 *   59b686b1cc0d0c26. Z = -DQMRV_SLM=0 -DQMRV_DX=0 -DQMRV_OT=0 -DQMRV_RB1=0 -DQMRV_T2S=0 -DQMRV_POP2M=0 is 457's kernel (text sha
 *   55ce75fbe6ddadab, SASS 3b6358fad516d7c9, 671); Z and -DQMRV_FSC=0 is 456's; Z and -DQMRV_PB=0 -DQMRV_FSC=0 is 452's.
 *   (QMRV_DX needs QMRV_SLM: give all six to go back. -DQMRV_FSC=0 alone builds now: QMRV_OT is 0 where there is no twice.)
 *   WHAT 460 MEASURED (2026-12-08 15:15 .. 15:33, NQ_CRunner, OK=47, FAIL=1 = the harness's own gate at the N=22 cell; logdir
 *     460_validate_20261208_151502). Every variant's SASS was the sha counted beforehand off the machine. CPU, the first 2,000
 *     records of N=21 (408,726,258 trips): every variant == the default a record and in every counter. N=21, 64 x 1120, means of
 *     two (x D = 28,039.571 ms): S 27,079.968 (0.9658), O 27,492.996 (0.9805), P 27,318.781 (0.9743), A 25,553.582 (0.9113),
 *     B 25,201.682 (0.8988). Every cell: the oracle, MATCH, production's results.bin, N=21's per-record file (adb643d6b02db8aa).
 *     Registered: S, O, P, A in their bands; B is 0.0125 from A (registered <= 0.012: outside by a hair, on the fast side).
 *     N=22, B: 215,069.375 ms = 0.9012 x 457's 238,636.844; the oracle, MATCH, production's results.bin (756cffdf); SM 1704.3 MHz
 *     (1695 in 38 % of the samples), 298.4 W. The cell was then failed by the harness: it took the input's size with stat, which
 *     does not follow a link; the per-record file was there and had 8 bytes a record (28,719,035 records, sha edb75f2aebd97d21).
 *     What the count said beforehand: A 0.900 by the ruler, 0.923 by the number of instructions; measured 0.9113. QMRV_DX: the
 *     ruler said nothing, the count 1.5 %; measured 1.4 %. QMRV_OT: 6 LOP3 off the rows bought 1.95 %, QMRV_SLM's 8 bought 3.4 %
 *     (SLM's were on the chain that walks the rows). Power: B draws 298.5 W at N=21 where D draws 287 -- the cap is near.
 *   461: the .py's -g path runs ./461_kernel_maxd16; -g 21 23. Lines (set before the run, x 457's 28,099.406 / 238,636.844 /
 *     2,067,500.375 ms): N=21 <= 0.93, N=22 <= 0.93, N=23 <= 0.95. Registered: N=21 0.885 .. 0.915, N=22 0.888 .. 0.915,
 *     N=23 0.890 .. 0.930 (30 min 40 s .. 32 min 3 s: N=23 does not go under 30 minutes with this revision).
 *
 * rev460 -- TRIAL: the same search with fewer instructions a trip. Six switches, all 0 by default: the default build is 457's kernel
 *   (process_queue_mrv is 457's text after preprocessing, sha 55ce75fbe6ddadab; kernel_qmrv_gpu must be 457's binary, SASS sha
 *   3b6358fad516d7c9, 671, 96 B, 48 registers). Every variant walks the same tree node for node: the same result a record and the
 *   same counters (trips, rows, scans, dead, pops) on the CPU. Production stays 457.
 *   WHAT 459 MEASURED (2026-12-08 13:44 .. 13:50, NQ_CRunner, r2, OK=30, FAIL=0; logdir 459_validate_20261208_134446): N=21, means
 *     of two: 64 x 1120 28,040.355 ms, 64 x 1200 27,998.811 (0.9985), 64 x 1280 27,869.300 (0.9939, +5.1 W). The line (0.97) was
 *     not met: the shape stays 64 x 1120 and that axis is closed. The per-record file was the same in all seven cells and in
 *     456's kernel (R21p): b == p on all 2,025,282 records of N=21 (sha adb643d6b02db8aa).
 *   HOW 460 WAS FOUND (2026-12-08 afternoon, no GPU): nvcc 13.0.88 (the machine's build, from the nvidia-cuda-nvcc wheel) compiles
 *     this file on my side to 457's SASS bit for bit (sha 3b6358fad516d7c9), so a spelling can be counted in SASS before it is run.
 *     458's ncu table gives how often each block runs. Read together:
 *     QMRV_SLM 1   the row walk. 457: jj = bfind(a | sl); a &= ~(1 << jj) -- OR, FLO, shift, AND a row. Now sl's bit stays in a:
 *                  jj = bfind(a); a ^= (1 << jj) & ~sl -- FLO, shift, one LOP3. The scan is over when the a the 8th row started
 *                  from was sl alone (ap == sl). 8 LOP3 fewer a trip, 1 SEL more. (446's QMRV_SLK was this idea in a spelling
 *                  nvcc turned back; this one it keeps: SASS 660.)
 *     QMRV_DX 1    with SLM: no code at the end of the trip for "a row has no candidate"; the trip's first test reads key too.
 *     QMRV_OT 6    once / twice. 457: twice |= once & c; once |= c for each row = 16 LOP3 a trip. Now the eight candidate
 *                  words are kept and combined three at a time (OR and majority, as a carry-save adder does): 10 LOP3. The
 *                  groups are packed in 64-bit words in the source only so that the optimiser does not factor cf out of the
 *                  candidate words (it did, and that cost more than it saved: OT 1 .. 5 are those spellings, kept for the record).
 *     QMRV_RB1 1   the rule's "rows that offer column c": brev32((uint32_t)(cB >> (c + 1))) for brev64(cB) >> (31 - c). One BREV.
 *     QMRV_T2S 1   the two-row count: hi = bfind(ca), lo = bfind(sl), the other row = hi ^ lo ^ r_pos, dd = hi - lo. 3 fewer.
 *     QMRV_POP2M 4 the pop. 457 takes the top frame off and then, under a predicate, the next one: two XORs a mask word. Now the
 *                  second frame's bits are shifts of a 0 / 1 flag and both go in with one XOR a word (6 LOP3 fewer); a frame
 *                  below the stack (stk[-1] = 0x20) takes the place of the test "is this the bottom frame".
 *     By the ruler (weights of 458's table; d = 196.0 a trip): rows 91.2 -> 78.2 (SLM -7, OT -6), pop 32.8 -> 29.0, commit -1.0,
 *     the rule -0.8, two rows -0.6, re-derive -0.5: A (all but DX) 176.3 = 0.900 x; by instruction count 271.6 / 294.1 = 0.923.
 *     B (A and DX) 176.3 by the ruler, 267.6 by count. SASS (my nvcc): S 660, O 665, P 656, A 634, B 634.
 *   CPU (2026-12-08, plain 16-queens sub-boards, 13 rows a record, gcc -DQMRV_STATS): every variant == the default a record and in
 *     every counter (2,236 records: 327,576,030 trips); address / undefined-behaviour sanitisers clean. The N=21 input was not on
 *     my side: 460_validate.sh repeats this on its first records before the GPU.
 *   CELLS (N=21, 64 x 1120, each binary run directly): W0 the default (warm-up), then two rounds of D (default), S (SLM 1),
 *     O (OT 6), P (POP2M 4), A (SLM 1, OT 6, RB1 1, T2S 1, POP2M 4), B (A and DX 1). Each: the oracle, MATCH, production's
 *     results.bin (aaee8e89) and the per-record file (adb643d6b02db8aa).
 *   REGISTERED (x the mean of D): S 0.950 .. 0.985; O 0.955 .. 0.990; P 0.960 .. 0.995; A 0.880 .. 0.940; B within 0.012 of A.
 *     I expect A near 0.91. The ruler says 0.900, the instruction count 0.923: which of the two A lands on is a result too.
 *   ADOPTION: every hard gate; the faster of A and B <= 0.97 x D at N=21 and then <= 0.97 x 457's 238,636.844 ms at N=22
 *     -> 461 makes those switches the default and runs -g 21 23. Otherwise recorded.
 * rev459 -- TRIAL: the launch shape again (64 x 1200, 64 x 1280 against 64 x 1120). NO CODE CHANGE: after preprocessing this file is
 *   457's, the default build's kernel_qmrv_gpu must be 457's binary (SASS sha 3b6358fad516d7c9, 671, 96 B, 48 registers). The
 *   cells set NQ_MAX_BLOCKS; the .py's -g path keeps 64 x 1120. Production stays 457.
 *   WHAT 458 MEASURED (2026-12-08 12:04 .. 12:40, NQ_CRunner, r2, OK=35, FAIL=0; logdir 458_validate_20261208_120455):
 *     G520: N=19 500.922 ms, N=20 3,644.662 ms (1.0155 / 1.0158 x 456's), results.bin == 456's (78028c62 / 03032c68).
 *     N=21 whole: d 28,045.701, p 27,835.852 ms (d / p 1.0075). The slice (every 8th, 64 x 1120): d 4,484.8, p 4,571.7 (0.9810).
 *     ncu, the slice: warp instructions d 1.643e12, p 1.679e12 (z, 447's: 1.855e12); warp trips d 5.410e9, p 6.224e9 (0.8692);
 *     instructions a warp trip d 301.8, p 267.6 (z 296.5); lanes an instruction d 19.30, p 19.98; issued a scheduler cycle
 *     0.73 / 0.75 (z 0.77); no eligible warp in 26.6 % / 24.9 % of the cycles (z 23.5 %); L1 hit 99.4 %, L2 100 %; ALU pipe 77.7 %.
 *     A warp trip of d, by the ruler (weight 195.9; p 169.4): rows 91.1 (46.5 %, 27.7 lanes), pop 32.6 (9.9 lanes), next queen
 *     20.4, two-row count 13.7 (1.8 lanes), verdict 10.4, commit 10.1, the rule 9.8 (its last 10 instructions run in 84 % of
 *     the trips for 2.65 lanes), re-derive 5.3, branches 2.5. The rule: trips 0.8692 x, a trip 1.1566 x, together 1.0053.
 *     P1 .. P4 held (slice d / p 0.9810; warp instructions 0.9785; lanes 19.30 / 19.98; 267.6 / 301.8 a trip).
 *   WHY THE SHAPE: 64 x 1120 was chosen at 431 with 112 B a thread (14 x 64 x 112 = 100 KB an SM). 456 made it 96 B: the 16 blocks
 *     an SM can hold are 16 x 64 x 96 = 98 KB. Occupancy limits (ncu): blocks 16, shared memory 16, registers 20, warps 24 blocks
 *     an SM; 1120 blocks are 14 an SM (7 warps a scheduler, 2.4 of them eligible on average), 1280 are 16.
 *   CELLS (the default build run directly, the whole N=21 input, BLOCK 64): W0 = 1120 once (warm-up, not counted), then 1120,
 *     1200, 1280 in this order, twice. Each: the oracle, MATCH, production's results.bin (460: WRONG as written. results.bin holds one
 *     sum a thread of the launch and belongs to ONE shape; what is the same at any shape is the per-record file of NQ_REC_OUT. See r2.)
 *   REGISTERED: P1 64 x 1280 is 0.960 .. 1.010 x 64 x 1120 (means of two); P2 1200 lies between the two (+- 0.5 %);
 *     P3 1280 draws at least 1 W more than 1120.
 *   ADOPTION: every hard gate; the fastest shape <= 0.97 x 64 x 1120 at N=21, and then <= 0.97 x 457's 238,636.844 ms at N=22
 *     -> 460 makes it the default and runs -g 21 23 (N=23 sits at the 300 W cap: the gain is judged there). Otherwise the
 *     shape stays 64 x 1120 and this axis is closed for this kernel.
 * rev458 -- MEASUREMENT: one trip of 457's kernel under ncu. NO CODE CHANGE: after preprocessing this file is 457's, the default
 *   build's kernel_qmrv_gpu must be 457's binary (SASS sha 3b6358fad516d7c9, 671 instructions, 96 B, 48 registers); -DQMRV_FSC=0
 *   is 456's kernel (sha f1c8210d933c0cbb, 638). Production stays 457; nothing is adopted here.
 *   WHAT 457 MEASURED (2026-12-08 10:56 .. 11:43, NQ_CRunner, OK=34, FAIL=0; logdir 457_validate_20261208_105629): -g 21 23 =
 *     28,099.406 / 238,636.844 / 2,067,500.375 ms = 1.0078 / 1.0004 / 0.9900 x 456's; every one the oracle and production's
 *     results.bin; the lines (1.02 / 1.01 / 0.995) are met: 457 is production. N=23 is 34 min 27.5 s.
 *     The clock at N=23 averaged 1704.9 MHz at 298.6 W (registered >= 1705 at <= 298.0: missed by 0.1 MHz and 0.6 W): 1710 MHz for
 *     the first 15 minutes, then 299 W and more and more of 1695 MHz (26 % at 1710 in the last five). At 456's clock G23 is
 *     0.9999 x 456's: at N=23 the whole 1.0 % is the clock; the tree's share begins at N=24 (0.8 %).
 *     CPU slices of N=21 .. 25: default == -DQMRV_FSC=0 per record, trips 0.8686 / 0.8657 / 0.8594 / 0.8530 / 0.8483.
 *   WHY 458: N=23 under 30 minutes needs 0.871 x more. 454's block table (which block, how many instructions, how many lanes)
 *     is of 447's kernel (453's S_z: 296.5 instructions a warp trip, 19.59 of 32 lanes an instruction). 456 rewrote the
 *     function (812 -> 638 static) and 457 put the rule on it; the table of what runs now does not exist.
 *   CELLS: d = the default (457's kernel), p = -DQMRV_FSC=0 (456's). The slice is 453's (every 8th record of N=21, 64 x 1120).
 *     G520: -g 5 20 through the .py (N=19 / 20 on this kernel; results.bin == 456's 78028c62 / 03032c68).
 *     A21 / P21: d and p on the whole N=21 input (the oracle, production's results.bin). Plain slice cells d, p, d, p.
 *     ncu W (scheduler, warp states, memory, compute; helper as production) and S (per instruction; no helper), d then p.
 *   REGISTERED: P1 on the slice d is 0.98 .. 1.03 x p (N=21 whole: 1.008).  From the ncu tables, read on Claude's side:
 *     P2 d executes 0.97 .. 1.03 x p's warp instructions; P3 d and p run 18.5 .. 21.5 of 32 lanes an instruction (447's: 19.59);
 *     P4 a warp trip is 250 .. 285 instructions in p and 295 .. 325 in d (447's: 296.5).
 * rev457 -- PRODUCTION SWITCH: QMRV_FSC 3 is the default (455's variant b: 454's rule on 456's kernel -- a column that exactly
 *   one row offers goes to that row). The .py's -g path runs ./457_kernel_maxd16. The form of 456: -g 21 23 through the .py.
 *   No line of the search is touched: the default's process_queue_mrv is 456's text with -DQMRV_FSC=3 after preprocessing
 *   (sha 55ce75fbe6ddadab), kernel_qmrv_gpu must be 455's b binary (SASS sha 3b6358fad516d7c9, 671 instructions, 96 B, no spill,
 *   48 registers, BREV x 2). -DQMRV_FSC=0 is 456's kernel (text sha 4986b76340ce5385, SASS sha f1c8210d933c0cbb, 638);
 *   -DQMRV_PB=0 -DQMRV_FSC=0 is 452's (text sha 480b4248e77204dc); with the three zeros as well, 447's.
 *   NOTE: -DQMRV_PB=0 ALONE is now 454's f3 (QMRV_FSC 3 stays), not 452's kernel.
 *   THE TREE IS NOT 452's: b walks a smaller tree (trips 0.8686 x at N=21 .. 0.8483 x at N=25, CPU slices); the per-record
 *   results are the same (results.bin sha == production's at N=21, 22, 23 and 24, every record).
 *   WHAT 456 MEASURED (2026-12-07, NQ_CRunner): 456_validate 16:51 .. 18:13, OK=36, FAIL=0: -g 21 23 = 27,880.740 / 238,544.281 /
 *     2,088,367.500 ms (0.9320 / 0.9354 / 0.9355 x 452): 456 is production. Side cell B23 (b) 2,061,568.125 ms = 0.9872 x G23.
 *     456_night_g5_24_b24 18:20 .. 12-08 05:31, rc 0: -g 5 24 all ok; N=19 493.266, N=20 3,587.912, N=21 27,862.217,
 *     N=22 238,397.062, N=23 2,086,102.875, N=24 19,050,656 ms (5:17:30.7 = 0.9373 x 452's 20,325,846), every one the oracle.
 *     B24 (b, this default) 18,701,600 ms (5:11:41.6) = 0.9817 x G24, MATCH, results.bin sha ca1aecec = G24's.
 *     Clock and power: G24 1692.0 MHz (1695: 79 %, 1680: 20 %), 299.1 W; B24 1709.9 MHz (1710: 99.6 %), 296.8 W. Of the 1.83 %,
 *     1.06 % is the clock (b draws 2.3 W less and stays under the 300 W cap) and 0.79 % is the smaller tree.
 *     b / p by N: 1.0091 (N=21), 0.9998 (22), 0.9872 (23), 0.9817 (24); at one clock about 1.007 (22), 1.000 (23), 0.992 (24).
 *   WHY IT IS SWITCHED: the gain grows with N (the trips ratio falls about 0.6 points an N) and the target is N=26 / 27; the
 *     per-record results were checked on every record up to N=24. The price: N=21 is about 0.9 % (0.25 s) slower. The gain is
 *     1 .. 2 %, under the usual 0.97 line: this switch is Suzuki's decision (2026-12-08), not an adoption-rule pass of a trial.
 *   WHAT 457 CHANGES: #define QMRV_FSC 3. Nothing else in the code.
 *   REGISTERED (against 456's production values 27,880.740 / 238,544.281 / 2,088,367.500 ms): G21 0.995 .. 1.020 x,
 *     G22 0.985 .. 1.010, G23 0.975 .. 0.995 (about 34 min 20 s); at N=23 the SM clock averages >= 1705 MHz at <= 298.0 W.
 *   ADOPTION (set before the run): every hard gate, and G21 <= 1.02 x, G22 <= 1.01 x, G23 <= 0.995 x 456's.
 *     G23 above 0.995 with the clock under 1705 MHz = the power margin was not there in that run: production stays 456 and the
 *     reading goes back to Suzuki (the tree's share at N >= 24 does not need the margin).
 *   AFTER ADOPTION: N=24 is B24's 18,701,600 ms (the same binary by SASS sha, run directly, not through -g); -g 5 20 once.
 *   A NEW INPUT still has to pass NQ_LOGIC=rowscan (QMRV_POSB); the CPU build of this file also stops at two rows with one pos.
 * rev456 -- PRODUCTION SWITCH: QMRV_PB 1 is the default (455's variant p: the rows kept by their pos; 452's tree node for node).
 *   The .py's -g path runs ./456_kernel_maxd16. The form of 452: -g 21 23 through the .py. No line of the search is touched:
 *   the default's process_queue_mrv is 455's text with -DQMRV_PB=1 after preprocessing (sha 4986b76340ce5385), kernel_qmrv_gpu
 *   must be 455's p binary (SASS sha f1c8210d933c0cbb, 638 instructions, 96 B, no spill, 47 registers). -DQMRV_PB=0 is 452's
 *   kernel (text sha 480b4248e77204dc, SASS sha 0703d25f, 812); -DQMRV_PB=0 with the three zeros is 447's.
 *   WHAT 455 MEASURED (2026-12-07 15:43 .. 16:05, NQ_CRunner, OK=46, FAIL=0; logdir 455_validate_20261207_154344), 64 x 1120,
 *     every cell the oracle, MATCH and production's results.bin:
 *       N=21  A21 29,797.299 ms | p 27,854.172 = 0.9348 x | pt 29,525.320 = 0.9909 | b 28,108.893 = 0.9433 | A21b 1.0023
 *       N=22  A22 254,885.172 ms | b 238,620.516 = 0.9362 x | p 238,678.438 = 0.9364 x (0.9359 x production's 255,024.078)
 *     p: 638 instructions (452: 812), 96 B, 47 registers; pt 658, b 671 (48 registers, BREV x 2). CPU: p / pt / b == default per
 *     record (first 1000 of N=21); p has the default's scans, commits, frames to the unit; b == default per record on slices
 *     of N=22 .. 25, trips 0.8686 (N=21) / 0.8657 / 0.8594 / 0.8531 / 0.8483 (N=25).
 *     Registered and found: P1 p 0.965 .. 0.995 -> 0.9348 (better than stated: the hand count saw a third of it); P2 twice
 *     + 0.035 .. 0.055 -> + 0.0561; P3 b at N=21 0.945 .. 0.985 -> 0.9433; P4 b at N=22 0.940 .. 0.980 -> 0.9362. No refutation.
 *     The line (0.97 x A22 at N=22) is met by both. On this build twice costs + 5.6 % and the rule gives - 4.8 % at N=21; at
 *     N=22 the two cancel (b / p = 1.0091 at N=21, 0.9998 at N=22). p is the same tree as 452 and the simpler build: p is switched.
 *   WHAT 456 CHANGES: #define QMRV_PB 1; the [gpu-logic] / [cpu-logic] line ends with qmrv_pb=<0|1> qmrv_fsc=<0..3> (host code).
 *     QMRV_FSC with the default: 1 = pt, 3 = b (2 does not exist with QMRV_PB 1). 454's f1 / f2 / f3 are -DQMRV_PB=0 -DQMRV_FSC=n.
 *     NQ_LOGIC=census (CPU) books the trips of 452's row order: its trips gate holds for -DQMRV_PB=0 builds only.
 *   A NEW INPUT still has to pass NQ_LOGIC=rowscan (QMRV_POSB); the CPU build of this file also stops at two rows with one pos.
 *   N=19 / 20 run this kernel too: -g 5 20 once after adoption.
 *   REGISTERED (against 452's production values 29,916.008 / 255,024.078 / 2,232,406.750 ms): G21 0.925 .. 0.950 x,
 *     G22 0.925 .. 0.950, G23 0.920 .. 0.950 (about 34 min 50 s). ADOPTION: every hard gate, and <= 0.97 x 452 at each N of ADOPT_NS.
 *   SIDE CELL (after the -g run; not part of the adoption): B23 = the b build (-DQMRV_FSC=3) at N=23, against G23.
 *     Registered: B23 is 0.985 .. 1.005 x G23 (b / p fell 0.9 points from N=21 to N=22; b's trips fall 0.7 points more at N=23).
 *     <= 0.99 -> the rule is worth a production cell at N=24 / 25; above -> it stays a switch.
 * rev455 -- TRIAL: the search with the rows kept by their POS (QMRV_PB 1), and 454's rule on it (QMRV_FSC 3). The default build is
 *   452's kernel (QMRV_PB 0, QMRV_FSC 0: process_queue_mrv is 452's text after preprocessing, sha 480b4248e77204dc; kernel_qmrv_gpu
 *   must be SASS sha 0703d25f, 812). Production stays 452; adoption is 456's (-g 21 23), if the line is met here at N=22.
 *   WHAT 454 MEASURED (2026-12-07, NQ_CRunner): r2 14:44, OK=38: N=21 A21 29,666.611 ms; F1 (twice) 1.0487 x, F2 (+ the mask of pos)
 *     1.0859 x, F3 (+ the rule) 1.0190 x; CPU trips of f3 0.8706 x. 454_bigN_check 14:53, OK=12: N=22 A22 254,395.844 ms; F1 1.0443,
 *     F2 1.0801, F3 1.0117; parts: twice + 4.4 %, the mask + 3.6 %, the rule - 6.8 %; CPU, f3 == default per record on slices of
 *     N=22 .. 25, trips 0.8676 / 0.8609 / 0.8542 / 0.8495 (the tree shrinks more as N grows). B = F3 - (F2 - F1) - 0.013 = 0.9688 at
 *     N=21 and 0.9629 at N=22: under 0.97 at both, so the build that needs no second mask is written here.
 *   QMRV_PB 1 (written for the defaults only, as QMRV_FSC is; a second process_queue_mrv, 452's function stays in the #else):
 *     alive / ca / a / sl are masks of pos. A row evaluation takes its pos from the bit index (no table read before the
 *     candidates) and adds pri[pos] = the row's slot to the key, so the key and the row that wins are 452's. The verdict reads
 *     rw[key & 31] (slot -> pos) once; the other row of a two-row node is a bfind; a frame is p_pos | 0x20 (no sibling) | q_bi << 6
 *     (two extractions when popped, not four; one field less when pushed); the row of a popped frame is evaluated without a table
 *     read. pri (32 B) and the frames (36 B) lie in the 76 B the record set-up's rwt uses: the block is 76 + 19 B (452: 84 + 19).
 *     Rows are taken from the highest pos down (452: the highest slot): nothing changes with <= 8 rows left; a scan of 9 rows or
 *     more may meet its dead row a trip earlier or later.
 *   QMRV_PB 1 with QMRV_FSC: 1 = twice in the row evaluation (read once a record so that it is kept); 3 = 454's rule. The row of
 *     a column that exactly one row offers is bfind(ca & ~((uint32_t)(cA >> c) | (uint32_t)(brev64(cB) >> (31 - c)))) -- its pos,
 *     which is all the commit needs: no second mask (454's + 3.6 %), no pos -> slot read. QMRV_FSC 2 does not exist with QMRV_PB.
 *   CPU, before the GPU (gcc; this file was not built with nvcc where it was written): first 1000 records of N=21, p / pt / b ==
 *     default per record. Every 800th record of N=21 (2,532): p has the default's scans, dead scans, two-row nodes, commits,
 *     pops, frames and queens to the unit, trips + 0.0005 % (the order of the rows in long scans); b == default per record,
 *     trips 0.8683 x (454's f3 on the same records: 0.8701 -- not the same tree: the row a short lane evaluates again, whose
 *     columns the rule does not see, is the lowest pos here and the lowest slot there).
 *   PRE-REGISTERED (64 x 1120; N=21 against A21 of the run, N=22 against A22 of the run):
 *     P1  p  is 0.965 .. 0.995 x at N=21.                                Refuted: > 1.01.
 *     P2  pt is p + 0.035 .. 0.055.                                      Refuted: > p + 0.07.
 *     P3  b  is 0.945 .. 0.985 x at N=21 (454's estimate 0.9688).        Refuted: > 1.00.
 *     P4  b  is 0.940 .. 0.980 x at N=22 (454's estimate 0.9629).        Refuted: > 0.99.
 *   THE LINE: b (or p) <= 0.97 x A22 at N=22, oracle MATCH, production's results.bin -> 456 makes it the default and runs -g 21 23.
 * rev454 -- MEASUREMENT: what "a column offered by exactly ONE row goes to that row" costs and gives (QMRV_FSC). The default
 *   build is 452's kernel (QMRV_FSC 0: process_queue_mrv is 452's text after preprocessing, sha 480b4248e77204dc; kernel_qmrv_gpu
 *   must be SASS sha 0703d25f, 812). Production stays 452; nothing is adopted here.
 *   WHY: 454's CPU count (454_tree_count, the lane model of 454_lane_count on 453's search text, every 800th record of N=21):
 *     with the rule the lane trips are 0.867 x (scans 0.838 x), every total the same. The rule needs the number of rows
 *     that offer each column (one more instruction a row evaluation: twice |= once & c), and the ROW of such a column. Since
 *     447 (QMRV_POSB) that row is one evaluation in the verdict: the rows that can take column c are
 *         alive_pos & ~( (uint32_t)(A >> c) | (uint32_t)(brev64(B) >> (31 - c)) )
 *     (A bit pos + c, B bit 32 + c - pos: the same two masks read along the column). 433's f2 had to keep eight rows' candidates.
 *   THE RULER (ALU weights, a trip = about 186): twice + 8, the verdict's block about + 14, the alive rows as a mask of their
 *     pos (next queen, two pop frames, commit) + 6: 0.867 x 1.158 = 1.004. A build that keeps the rows by pos would not need
 *     the second mask: about 0.964. The weights are counted by hand; 449's hand count was off by three. So: measure the parts.
 *   QMRV_FSC (written for the defaults only: CK2 2, BITSH 1, RPOS 1, POSB, NOUNDO, IDEM, TWOCF, POPLOOP 2, K 8):
 *     1  the row evaluation also keeps twice (the columns two rows or more offer). The search is the default's trip for trip.
 *        twice is read once a record (a test that is never true) so that the compiler keeps it.
 *     2  1, and the alive rows as a mask of their pos for the parent and the child (apos / cpos): set at the root, moved by the
 *        next queen, the commit and every popped frame. Read once a record the same way. The search is the default's.
 *     3  2, and the rule: the scan is alive, more than two rows are left, the best row has two candidates or more, and
 *        once & ~twice & ~1 is not empty (column 0 is exempt, as in the cover test) -> the lowest such column is given to its
 *        one row (pos -> slot from a 32-byte table in the unused ck words; the frame stays 112 B). No sibling: the column has
 *        no other row. A row of the scan that is evaluated again (QMRV_IDEM) puts its own columns into twice, so its
 *        columns are not seen: fewer forced columns, never a wrong one (the CPU build checks that exactly one row answers).
 *   EVERY variant gives the default's result for every record (the same count; 3 walks a smaller tree).
 *   PRE-REGISTERED (N=21, 64 x 1120, against the default of the same run):
 *     P1  f1 is 1.03 .. 1.05 x (the ruler: 1.043).           Refuted: < 1.02 or > 1.07.
 *     P2  f2 is 1.06 .. 1.09 x (1.075).                      Refuted: < 1.04 or > 1.11.
 *     P3  f3 is 0.98 .. 1.03 x (1.004).                      Refuted: > 1.05. (<= 0.97 would be a candidate for 455, not adopted here.)
 *     B   = f3 - (f2 - f1) - 0.013: what a build with the rows kept by pos would take. <= 0.97 -> it is worth writing.
 *   r2 (2026-12-07 14:45, after the first run stopped at the build of f3): brev64 is two PTX brev.b32 (as mrv_bfind's bfind.u32;
 *     __brevll cannot be called from a __host__ __device__ function), and the root set-up has no second loop over QMRV_SLOT
 *     (f2 was 1002 instructions and 56 registers for it: apos is now built in the loop that is there, the table from the bits of alive).
 * rev453 -- MEASUREMENT: why 449's save stalls the kernel. ncu and plain runs at three shapes; no code change (452's kernel).
 *   WHAT 452 MEASURED (2026-12-04 14:32, NQ_CRunner, OK=27, FAIL=0; logdir 452_validate_20261204_143239): -g 21 23,
 *     N=21 29,916.008 ms (0.9774 x 447), N=22 255,024.078 (0.9638), N=23 2,232,406.750 = 37 min 12 s (0.9614). Oracle MATCH and
 *     production's results.bin at each N. ADOPT_NS was "22 23", set before the run: 452 IS THE PRODUCTION. -g 5 20 (15:20):
 *     all ok, N=19 1.759 s, N=20 5.303 s in the table.
 *   WHAT IS NOT KNOWN: 449's k (three STL.64 to a two-entry ring at 22 % of the lane-trips) is 4.0 x in a 112 B frame, the GPU
 *     at 215 W; one entry at a fixed place (451's kf) is 1.21 x at 299 W and 1546 MHz; the frame's own u16 store at every commit
 *     costs nothing that shows. 438 (the same kind of store, 440 B) was 3.8 x at 64 x 480 and 13 x at 64 x 1120.
 *   453 builds three kernels from this file -- z (the three switches at 0 = 447's kernel), k (-DQMRV_CK2=1, the three at 449's
 *     values = 449's k), kf (-DQMRV_CK2=5 = 451's kf) -- and runs a slice (every 8th record of N=21):
 *       plain, at 64 x 140 / 560 / 1120: does the cost of the save grow with the number of resident threads?
 *       ncu at 64 x 1120 (warp states, memory, scheduler) for z, k, kf; ncu per instruction (SourceCounters) for k and z.
 *     P1: k is >= 3.0 x z on the slice at 64 x 1120 (449 again). Refuted: < 2.0 x.
 *     P2: k is < 2.0 x z at 64 x 140 (the cost comes with the resident threads -- a cache that is too small -- not with the
 *         store itself). Refuted: >= 3.0 x.
 *
 * rev452 -- PRODUCTION SWITCH: three defaults -- QMRV_CK2 2 (the row table is a byte a row), QMRV_BITSH 1, QMRV_RPOS 1. The .py's
 *   -g path runs ./452_kernel_maxd16. The form of 447: -g 21 23 through the .py. No line of the search is touched.
 *   The default kernel_qmrv_gpu must be 451's tb binary (SASS sha 0703d25f, 812 instructions, 112 B, no spill, 48 registers);
 *   -DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0 is 447's kernel (process_queue_mrv is 447's text after preprocessing, sha
 *   ef50c4f96e24415d; SASS sha 7738e911, 806 instructions).
 *   WHAT 451 MEASURED (2026-12-04 14:05, NQ_CRunner, OK=36, FAIL=1 = the registered refutation P3; logdir
 *     451_validate_20261204_140549): N=21, 64 x 1120, A21 30,596.660 / 31,017.439 ms. tb 29,747.000 / 29,909.531 = 0.9722 /
 *     0.9643 of its A21, 0.9719 / 0.9772 of 447's G21 (30,607.312): the trial's line (0.97) was missed by 0.002. t 0.9929 /
 *     0.9854. k32 (the save as six 32-bit stores) 3.97 x. kf (one saved state at a fixed place) 1.21 x at 1546 MHz, 299 W:
 *     a trip 1.25 x, 1.14 x at equal clock -- the fixed place is not what 449's 4 x was, and it is still far too dear.
 *     Saving the state in local memory is CLOSED in every form tried (438, 449, 450, 451).
 *     tb at N=22, run by hand (14:20): kernel_ms 254,671.656 = 0.9625 x 447's 264,589.125, oracle MATCH. Better than at N=21:
 *     tb draws a little less power and the long runs are all at the power limit.
 *   ADOPTION (as in 447): -g 21 23, oracle MATCH and production's results.bin at each N, and kernel_ms <= 0.97 x 447's at each
 *     N of ADOPT_NS (the harness's variable; default "21 22 23", set BEFORE the run).
 *   REGISTERED: G21 0.965 .. 0.980 x 447 (it may miss 0.97), G22 0.955 .. 0.970, G23 0.950 .. 0.970.
 *   CPU (2026-12-04): the default build == the three-zeros build per record AND in every -DQMRV_STATS counter (first 1,500
 *     records of N=21); the default's process_queue_mrv is 451's text with the three -D after preprocessing.
 *   A NEW INPUT still has to pass NQ_LOGIC=rowscan (QMRV_POSB); N=19 / 20 run this kernel too: -g 5 20 once after adoption.
 *
 * rev451 -- TRIAL (tb) and MEASUREMENT (k32, kf). The default build is 447's kernel.
 *   WHAT 450 MEASURED (2026-12-04 13:46, NQ_CRunner, OK=30, FAIL=0; logdir 450_validate_20261204_134619): N=21, 64 x 1120,
 *     A21 30,601.551 / 30,839.467 ms. t (QMRV_CK2 2: the union and the byte table, nothing saved) 30,299.240 = 0.9901, 298 W.
 *     s (QMRV_CK2 3: t and the saves, unused) 137,877.641 = 4.51 x, 206 W. k (QMRV_CK2 1) 123,478.742 = 4.04 x, 214 W.
 *     Oracle MATCH everywhere. All three frames 112 B; t and s 48 registers, k 56.
 *     READING: the layout costs nothing (t is 1 % FASTER, once); the three STL.64 of the save cost everything -- k has 0.929 x
 *     the trips and is 4.04 x, s has all the trips and is 4.51 x: per trip the same. s is not a clean "t + 3 stores": the line
 *     that keeps its stores alive made nvcc grow the kernel to 1,027 instructions (9 STL); k (879, 3 STL.64, 3 LDL.64) is the
 *     clean witness. WHY three local 64-bit stores at 22 % of the lane-trips stall the kernel is NOT known: the frame's u16
 *     store (every commit) costs nothing measurable.
 *   451, the trial: tb = QMRV_CK2 2 + QMRV_BITSH 1 + QMRV_RPOS 1 (the byte table and 448's two pieces). Hand product
 *     0.990 x 0.980 = 0.970. P1: tb is 0.955 .. 0.985 x A21. Refuted: >= 1.000. ADOPTION: <= 0.97 at N=21 and N=22.
 *   451, the measurement: k32 = QMRV_CK2 4 (the same 48 B as six 32-bit stores a save), kf = QMRV_CK2 5 (ONE saved state at a
 *     fixed address: 3 STL.64 to [frame + const]; the trips are K = 1's). P2: k32 >= 2.0 x A21 (it is the bytes, not the width).
 *     Refuted: < 1.5 x. P3: kf >= 2.0 x A21 (it is not the computed address). Refuted: < 1.5 x.
 *   CPU (2026-12-04): t+b1r, k32, kf == default per record; k32's trips == k's; kf's trips on the 4,051-record sample are
 *     2,672,421,067 = 2,770,071,732 - 97,650,665 (the model's K = 1).
 *
 * rev450 -- MEASUREMENT: which part of 449's QMRV_CK2 costs the time. No change to the default build (447's kernel).
 *   WHAT 449 MEASURED (2026-12-04 13:26, NQ_CRunner, OK=32, FAIL=1 = the registered refutation P1; logdir
 *     449_validate_20261204_132600): N=21, 64 x 1120, A21 30,646.979 / 30,955.689 ms. k (QMRV_CK2 1) 123,353.984 / 123,770.141
 *     = 4.03 / 4.00 x. kb 3.98 / 3.94 x. b1r 0.9804 / 0.9727. Oracle MATCH and production's results.bin in every cell.
 *     k's frame is 112 B, no spill, 56 registers (P2 held): the L1 budget is NOT what broke. During k the GPU drew 216 W at
 *     1710 MHz and 100 % (A21: 299 W): it waits for memory. k's kernel has 3 STL.64 (the save), 3 LDL.64 (the restore) and
 *     LDL.U8 for the row table. 449 is NOT adopted; QMRV_CK2 stays 0.
 *     The CPU model was right about the trips (x 0.929) and blind to the cost: the ruler gives a local store no weight.
 *     438 (QMRV_CKPT, 3 STL.64 a commit, 440 B) was 3.8 .. 13 x and was read as "the frame is too big": 449 has the same
 *     stores in 112 B and is 4 x.
 *   450: QMRV_CK2 2 (variant t: the union and the byte table, nothing saved) and 3 (variant s: t and the saves; no pop uses
 *     them). CPU (2026-12-04): t and s == default per record and in every -DQMRV_STATS counter.
 *     P1: s is >= 2.0 x A21 (the stores are what costs). Refuted: s < 1.5 x.   P2: t is 0.97 .. 1.10 x A21. Refuted: >= 1.5 x
 *     (then the byte table / the union is what costs).
 *
 * rev449 -- TRIAL: QMRV_CK2 (default 0, a separate binary) -- a pop goes straight to the innermost row that still has a sibling.
 *   The default build is 447's kernel (process_queue_mrv is 447's text after preprocessing, sha ef50c4f96e24415d; kernel_qmrv_gpu
 *   must be sha 7738e911).
 *   WHAT 448 MEASURED (2026-12-04 11:17, NQ_CRunner, OK=38, FAIL=0; logdir 448_validate_20261204_111728): N=21, 64 x 1120,
 *     A21 30,836.234 / 30,965.662 ms. b1 (QMRV_BITSH 1) 0.9807 / 0.9847, b2 0.9966 / 0.9989, r (QMRV_RPOS) 0.9938 / 0.9928,
 *     b1r 0.9818 / 0.9773. Oracle MATCH everywhere. nvcc dropped the sums as written (b1: IADD3 -3, IMAD.IADD -3). Not adopted
 *     (> 0.97); the two switches stay, default 0, to stack.
 *   WHAT THE CPU COUNT SAYS (2026-12-04, every 500th record of the N=21 input, 4,051 records, 2,770,071,732 trips):
 *     62.4 % of the commits take a row with ONE candidate; their frames are only there to be undone. A pop is in 34.6 % of the
 *     trips and 13.7 % of the trips pop and place nothing (the run of no-sibling frames is longer than two). The frames whose
 *     row still has a sibling stand 5 .. 8 deep (12 at most): saving the state of all of them is 288 B -- not inside 112 B.
 *     Saving the K innermost: a pop finds its row saved 49.6 / 74.9 / 87.8 / 94.4 % of the time for K = 1 .. 4, and the trips
 *     go down by 3.5 / 7.1 / 9.8 / 11.5 %. K = 2 fits (104 B) if the row table is a byte a row.
 *   QMRV_CK2 1: see the comment at its #define. Layout: a union of the set-up's row words (76 B) with { ck[6] (48 B),
 *     stk[18] (36 B) } = 88 B, and rw as uint8_t[19]. A saved entry: dA, dB, and one word with fcol (27 bits), the row (5),
 *     alive (19), the column taken (5) and sp (5).
 *   CPU (2026-12-04, gcc -DQMRV_STATS): CK2 == default per record on the 4,051-record sample, total 632,289,890, and its trips
 *     are 2,572,215,884 = 2,770,071,732 - 197,855,848: the number the model had given before the code was written. rows, scans,
 *     dead, commits and pushes are unchanged. With QMRV_BITSH 1 + QMRV_RPOS 1 on top: the same. First 4,000 records: total
 *     56,795,272 (== 447), trips 1,022,867,969 -> 951,420,359.
 *   HAND COUNT: trips x 0.929; a trip about as heavy (447's pop block now runs in the trips where a lane misses, about 70 %;
 *     the save and the restore are new). P1: k at N=21 is 0.90 .. 0.96 x A21. Refuted: >= 1.00.
 *   NOT READABLE FROM THE RULER: 24 B stored at every commit with a sibling left and loaded at every hit; the byte table's
 *     address; the frame nvcc gives the union (it must stay <= 112 B: the harness prints it).
 *
 * rev448 -- TRIAL: two switches on top of QMRV_POSB, default 0, each measured as a separate binary. The default build is 447's
 *   kernel (process_queue_mrv is 447's text after preprocessing, sha ef50c4f96e24415d; kernel_qmrv_gpu must be sha 7738e911).
 *   WHAT 447 MEASURED SINCE (2026-12-03 evening, NQ_CRunner): -g 5 20 all ok (N=19 535.166 ms, N=20 3,920.822 ms, oracle MATCH);
 *     -g 24 24: kernel_ms 21,272,504 (5 h 54 min 33 s) = 0.9080 x 441's 23,428,368, oracle MATCH, results sha ca1aecec,
 *     298.8 W, SM 1666 MHz, flat over the six hours.
 *   READ FROM 447's SASS (the trip outside the 8 rows):
 *     - a queen's two diagonal bits are made as 1 << (col + pos) and 1 << (col + 32 - pos): IMAD.IADD + IADD3 for the two
 *       sums, then 4 SHF and 4 LOP3. Three queens a trip (two frames of the pop, the next queen), every trip, predicated or not.
 *       The one-hot column bit is already there in all three places (1 << fi for fcol; bit = p_av & -p_av).
 *     - the verdict loads rw[row] twice (for the candidates, and again for r_pos) and builds its address twice.
 *   QMRV_BITSH 1: (uint64_t)bit << pos and ((uint64_t)bit << 32) >> pos -- no sum. QMRV_BITSH 2: the second as
 *     (uint64_t)bit << (32 - pos) -- one sum (in case nvcc makes something worse of the right shift).
 *   QMRV_RPOS 1: rw[row] read once into a register.
 *   The same bits, the same values: the search does not change. CPU (2026-12-04, gcc -DQMRV_STATS, first 4,000 records of the
 *     N=21 input): default, b1, b2, r and b1+r == 447 per record AND in every counter (trips 1,022,867,969, rows 4,991,730,367,
 *     commits 565,737,148, total 56,795,272).
 *   HAND COUNT (weights of 446's ruler): 3 x (0.6 + 1.0) = 4.8 of a trip's 210.8 -> 0.977 for b1; r about 0.99.
 *     Neither reaches the adoption line (0.97) alone. P1: b1 0.965 .. 0.990 (refuted >= 1.000). P2: r 0.985 .. 1.005 (refuted >= 1.010).
 *   NOT FOUND in this pass: nothing more to take out of a row (take 4, candidates 3, count 2 + IMAD, cover 0.5 -- the table costs
 *     one IMAD and a load); the take stays OR / FLO / SHF / AND (446's slk).
 *
 * rev447 -- PRODUCTION SWITCH: QMRV_POSB defaults to 1; the .py's -g path runs ./447_kernel_maxd16. The form of 441: -g 21 23
 *   through the .py. One default changes (and moves above the row macro); no line of the search is touched.
 *   WHAT 446 MEASURED (2026-12-03 14:34, NQ_CRunner, OK=66, FAIL=0; logdir 446_validate_20261203_143454):
 *     N=21, 64 x 1120, A21 (441's kernel) 34,021.535 ms: B21 (QMRV_POSB) 30,757.973 = 0.9041 (again: 0.9083), S21 (QMRV_SLK)
 *     34,315.785 = 1.0086, PS21 (both) 31,070.697 = 0.9133, A21b 1.0054. N22 (QMRV_POSB) 264,815.031 = 0.9064 x 441's 292,162.938.
 *     Oracle MATCH and production's results.bin everywhere. The adoption rule is met for QMRV_POSB.
 *     The ruler (v2) had said, before the GPU ran: 0.9081 / 1.0043 / 0.9124 -- off by 0.004 / 0.004 / 0.001 (P1 .. P3 passed).
 *     What nvcc did in R (8 rows): posb 122 -> 106 instructions, ALU 95 -> 79 (LOP3 36 -> 28, SHF 32 -> 24): as counted by hand.
 *     A trip: ALU 197.8 -> 176.5, weight 232.1 -> 210.8. slk: nvcc put the walk back into its old form (OR, FLO, SHF, AND a row)
 *     and one ISETP came with the new test: 123 instructions, ALU 96. QMRV_SLK stays 0 and is CLOSED.
 *     rowscan (table == masks, what QMRV_POSB rests on): no record fails in the inputs of N=21 .. 25 (2,025,282 / 28,719,035 /
 *     44,271,796 / 66,737,631 / 98,138,478 records).
 *   WHAT 447 CHANGES: #define QMRV_POSB 1. The default kernel_qmrv_gpu is 446's posb binary (SASS sha 7738e911, 806 instructions,
 *     frame 112 B, 54 registers); -DQMRV_POSB=0 is 441's kernel (2621c6f0, 798). The CPU harness: default == -DQMRV_POSB=0 per
 *     record AND in every -DQMRV_STATS counter (7,013 records of N=21, 446).
 *   A NEW INPUT: NQ_LOGIC=rowscan of a gcc build of this file (QMRV_POSB is on in it) must say table_ne_masks=0 verdict=OK before
 *     the input runs on the GPU -- a record that fails it would be counted WRONG, silently. The harness scans every N it runs.
 *   BUILDS WITH OTHER OPTIONS (QMRV_IDEM=0 ..., FORCED, CKPT, POPLOOP != 2, RUNPOP, KAV, FLAT, LOW, MULPOS, MULT): add -DQMRV_POSB=0.
 *   PRE-REGISTERED (2026-12-03): G21 within 3 % of 446's B21 (30,757.973 ms), G22 within 3 % of 446's N22 (264,815.031 ms),
 *     G23 / 441 (2,568,175 ms) in 0.89 .. 0.93 (the two shorter runs gave 0.904 / 0.906; 43 minutes at the power limit).
 *   ADOPTION: every N oracle MATCH, results.bin sha == production's, and <= 0.97 x 441 at N=21, 22 and 23 -> 447 is production.
 *
 * rev446 -- TRIAL (built, scanned, counted with the ruler's second version, then measured at N=21; the best once at N=22 when it
 *   passes; production stays 441): two switches that take instructions OUT of a row evaluation -- QMRV_POSB and QMRV_SLK. The
 *   default build is 441's kernel (process_queue_mrv is 443's text after preprocessing).
 *   WHAT 445 MEASURED (2026-12-03 13:42, NQ_CRunner, OK=64, FAIL=3 = registered refutations; logdir 445_validate_20261203_134211):
 *     all five variants slower than A21 (34,003.742 ms): L21 (QMRV_LOW) 1.0239 and 1.0285, M21 (QMRV_MULPOS) 1.0375, T21 (QMRV_MULT)
 *     1.0680, LM21 1.0731, LMT21 1.1292; A21b 1.0068. Oracle MATCH and production's results.bin everywhere. Not adopted.
 *     The ruler (ALU + 0.25 x (IMAD + branch)) had said, before the GPU ran, that all five would be slower -- the sign was right five
 *     times -- but 1.0078 / 1.0133 / 1.0413 / 1.0410 / 1.0579: too light by 1.6 to 7.1 points (P3, P4, P5 refuted).
 *     What nvcc did in R: low -- the 8 mask shifts went, 8 IADD3 (ALU) and 8 negations (IMAD.MOV) came: ALU 95 as before. mp -- the 8
 *     shifts became 8 IMAD.WIDE, and 8 IADD3 came with them: ALU 96. A multiply or a negation in the data path is not a register
 *     copy. "Move work to the multiplier pipe" is CLOSED: only removing work pays.
 *   THE RULER, SECOND VERSION (fitted to twelve points: 443's six variants, 444's FLAT, 445's five; all within 1.1 %, rms 0.7 %):
 *       weight of a trip = ALU + multiplies (IMAD.WIDE / HI) + 0.6 x IMAD arithmetic (negate, add, index) + 0.25 x register copies
 *                          (IMAD.MOV) + 0.1 x branch / sync.            441's trip: 232.0 (ALU 197.8, arithmetic 32.3, copies 46.6,
 *       branch / sync 32.0). Four weights fitted afterwards -- the first version also fitted its seven points and then missed. What
 *       stands on its own: adding or removing ALU instructions moves the time by their share (P3, P4, K9, K7); copies and
 *       branches are cheap (R1, FLAT).
 *   WHAT 446 TRIES (see the notes at the #defines):
 *     QMRV_POSB  the row table holds pos only; a row's candidates are fcol & ~((dA >> q) | ((dB << q) >> 32)) with the masks started
 *                at the record's blocked diagonals (439_static's finding). Out of a row evaluation: the AND with the row word and
 *                the shift for the pos -- 2 of its 11.75 ALU instructions; the same in T's four candidate computations.
 *                (442's CPU study closed "drop the row table" because the tie rule then had to come from pos; here the slots
 *                stay, only the candidate bits leave the table.)
 *     QMRV_SLK   the walk keeps sl's bit in a: row = bfind(a), a = (a & ~bit) | sl -- 3 ALU instructions for 4.
 *     By hand: posb -16 in R and about -6 in T of 232 (0.905), slk about -6 (0.974), both 0.88. My hand counts were wrong twice
 *     today, both times because the compiler answered a trick with instructions of its own; these two remove operations from
 *     the source, and the ruler reads the SASS before the GPU runs.
 *   CPU (2026-12-03): posb, slk and both == default per record AND in every -DQMRV_STATS counter (the same trips) on 7,013 records
 *     of N=21. rowscan: table == masks for all 2,025,282 records of the N=21 input (the harness scans N=22 .. 25 where found).
 *   CELLS (N=21, 64 x 1120): A21 default; B21 posb; S21 slk; PS21 both; A21b; the fastest once more. N22 = the fastest at N=22
 *     when <= 0.97 x A21.
 *   PRE-REGISTERED (2026-12-03): P1 .. P3 -- measured / A21 within 0.015 of the ruler's (v2) prediction, which the harness prints
 *     from the SASS before any GPU cell. Refuted: off by 0.025 or more. (Without 442's table: the hand-made bands.)
 *   ADOPTION (as 440): every cell oracle MATCH and results.bin sha == production's (HARD); the fastest <= 0.97 x A21 and N22 <=
 *     0.97 x 292,162.938 ms -> 447 makes it the default and runs -g 21 23 (posb then needs the rowscan of every N it runs).
 *
 * rev445 -- TRIAL (built, counted with 444's ruler, then measured at N=21; the best once at N=22 when it passes; production stays
 *   441): three switches that move work off the integer (ALU) pipe -- QMRV_LOW, QMRV_MULPOS, QMRV_MULT. The default build is 441's
 *   kernel (process_queue_mrv is 443's text after preprocessing).
 *   WHAT 444 MEASURED (2026-12-03 12:40, NQ_CRunner, OK=44, FAIL=1 = the registered refutation; logdir 444_validate_20261203_124034):
 *     F21 (-DQMRV_FLAT=1) 38,566.059 ms = 1.1338 x A21 (34,015.090), again 1.1317. Oracle MATCH, results.bin production's. P1
 *     (0.82 .. 0.97) refuted; not adopted. nvcc built it AS DESIGNED: frame 112 B, 48 registers, the loop 296 instructions with one
 *     branch (441's trip: 323.4) -- 8 % fewer instructions, almost no branch, 13 % slower.
 *   WHAT THAT SHOWED: time follows the instructions of the integer (ALU) pipe. By pipe, a warp trip:
 *                 all      ALU     IMAD    branch / sync   memory
 *       441      323.4    197.8    78.9       32.0          14.6
 *       FLAT     296      247      30          5            14
 *     FLAT took 49 IMAD and 27 branch / sync instructions out and put 49 ALU instructions in (27 SEL, and the steps every lane
 *     now takes at every trip). 442's ncu had said it: ALU pipe 77 % of the active cycles, FMA pipe (IMAD) 17 %.
 *     THE RULER: weight of a trip = ALU + 0.25 x (IMAD + branch / sync). Checked the same afternoon on 443's six variants (their
 *     SASS aligned with 441's, whose per-instruction counts 442's ncu table holds), predicted / measured weight of a trip:
 *       P3 1.093 / 1.101, P4 1.183 / 1.186, K9 1.055 / 1.065, K7 0.949 / 0.956, R1 1.106 / 1.108, R1P3 1.199 / 1.194,
 *       FLAT 1.134 / 1.132 -- all within 1.0 % (rms 0.6 %); counting ALL instructions misses FLAT by 22 % and R1 by 5 %.
 *     0.25 was set on FLAT; R1 (35 more IMAD) is its test. "An added instruction costs 1.4 .. 1.8 x its share" was 323.4 / 197.8.
 *     My reading of 442's samples was wrong: the samples at the branches and sync points (27 %) are where warps WAIT, not
 *     what they wait for. And the commit's double copy (16 IMAD.MOV) was never time: the commit has 6 ALU instructions.
 *     441's trip weighs 225.5: R 99.5 (a row 12.3), pop 49.3, place 22.1, entry + verdict 21.8, two-row count 15.5, commit 11.5,
 *     joins 5.9.
 *   WHAT 445 TRIES (see the notes at the #defines): QMRV_LOW -- the walk over the rows of a scan in 3 ALU instructions (4);
 *     QMRV_MULPOS -- a row's pos by a multiply (the high word of w * 32) in R; QMRV_MULT -- the same in T (pos of the rows T
 *     touches, a frame's fields). By hand: -6, -6 and about -5 of 225.5; together about 0.93. What nvcc makes of the multiply
 *     (IMAD.HI or IMAD.WIDE, or a shift after all) is not known before the build.
 *   CPU (2026-12-03): every variant == default per record on 7,013 records of N=21 (every 2,000th, the first 3,000, the last
 *     3,000). -DQMRV_STATS: mp and mt equal in every counter; low has +0.0003 .. +0.0016 % trips (a scan of more than 8 rows
 *     sees other rows first), everything else equal.
 *   CELLS (N=21, 64 x 1120): A21 default; L21 low; M21 mp; T21 mt; LM21 low + mp; LMT21 all three; A21b; the fastest once more.
 *     N22 = the fastest at N=22 when <= 0.97 x A21.
 *   PRE-REGISTERED (2026-12-03): the harness prints the ruler's prediction for each variant from its SASS BEFORE any GPU cell.
 *     P1 .. P5: measured / A21 within 0.015 of that prediction. Refuted: off by 0.025 or more. (Without 442's table: the
 *     hand-made bands of the harness.) This is the first time the ruler predicts before the measurement.
 *   ADOPTION (as 440): every cell oracle MATCH and results.bin sha == production's (HARD); the fastest <= 0.97 x A21 and N22 <=
 *     0.97 x 292,162.938 ms -> 446 makes it the default and runs -g 21 23. Otherwise recorded.
 *
 * rev444 -- TRIAL (screening at N=21, once at N=22 when it passes; production stays 441): T in ONE STRAIGHT LINE, -DQMRV_FLAT=1.
 *   The default build is 441's kernel (QMRV_FLAT 0: process_queue_mrv is 443's text after preprocessing).
 *   WHAT 443 MEASURED (2026-12-02, NQ_CRunner, OK=69, FAIL=3 = the registered refutations; logdir 443_validate_20261202_154244):
 *     all six variants slower than 441 (P3 1.021, P4 1.059, K9 1.040, K7 1.012, R1 1.069, R1P3 1.092 x A21). A frame more a pop
 *     makes a trip 10 % heavier for 7 % fewer trips; K stays 8; one checkpoint in registers does not pay. The axis "a little
 *     more or less inside the trip" is closed. (The summary's "HARD failures: 3" was the harness: labels Q1..Q6 were not
 *     recognised as registered refutations. 444's labels are P again.)
 *   441, -g 5 24 (2026-12-02 16:08 .. 23:29): N=5 .. 24 all ok. N=24 kernel_ms 23,428,368 (6 h 30 min 28 s) = 0.786 x 431's
 *     29,796,346; N=23 0.785 x 431. What N=21 .. 23 screen carries to N=24. 299 W and 1680 .. 1695 MHz through N=24.
 *   CPU, 2026-12-03 morning: the search-tree side (254 records of N=21, 441's order; every form == 441 in total).
 *     Row-slot orders (32 of them): 1.001 .. 1.118 x the trips, 0.995 with the best order chosen per record -- c8 is the floor.
 *     Ties broken dynamically: nearest the middle of the rows left 0.994 x the scans; one step ahead (the row with the most
 *     dead children) 0.885. Columns only one row offers: used at the node 0.791 / 0.825 (433's f2 measured 1.107 in time),
 *     the parent's used at the child 0.916 for 4 or 5 instructions a row. Branching on any column 0.754. Nothing under
 *     0.85 x at what an added instruction costs (1.4 .. 1.8 x its share): the tree side is CLOSED for this trip.
 *   WHY 444: 442's table read per instruction. Of T's 202.4 instructions a warp trip, 47.6 are register moves (IMAD.MOV) and
 *     31.0 are branches and their sync points (BRA / BSSY / BSYNC): 39 % of T moves no data. The commit copies the child's
 *     six registers TWICE (once before and once after the test of has_q); rw[row] is loaded twice (the candidates, then
 *     pos). And time: a conditional BRA holds 3.7 x the samples of the median instruction of R, a BSYNC 7.4 x, the first
 *     instruction after a sync point up to 23 x -- the branch and sync instructions hold 18.3 % of all samples of the kernel,
 *     the instructions right after a sync point 8.8 % (together 27.1 %); the moves 6.6 %.
 *   WHAT QMRV_FLAT DOES: see the note at its #define. One branch is left in T (the fetch of the next record, taken by a
 *     lane once per record). Counted by hand T is about 165 instructions (202.4), a trip about 285 (323.4); what nvcc makes
 *     of it is not known before the build -- the harness prints the kernel's branches, sync points and moves.
 *   CPU (2026-12-03): FLAT == default per record and in all 15 -DQMRV_STATS counters (trips, t, rows, scans, dead, two,
 *     commit, pop, popf, push, place, records, idle_t, maxsp) on 7,013 records of N=21: every 2,000th (1,013), the first
 *     3,000 and the last 3,000 of the production input. N=17 was not at hand this time.
 *   CELLS (N=21, 64 x 1120): A21 default; F21 -DQMRV_FLAT=1; A21b; F21b. F22 (N=22) when F21 <= 0.97 x A21.
 *   PRE-REGISTERED (2026-12-03, before the run): P1 F21 / A21 in 0.82 .. 0.97. Refuted: outside by 0.02 or more.
 *     I expect about 0.88; a result near 1.00 would mean nvcc turned the selects back into branches (the SASS will show).
 *   ADOPTION (as 440): every cell oracle MATCH and results.bin sha == production's (HARD); F21 <= 0.97 x A21 and F22 <= 0.97 x
 *     292,162.938 ms -> 445 makes it the default and runs -g 21 23. Otherwise recorded.
 *
 * rev443 -- TRIAL (screening at N=21, the best variant once at N=22; production stays 441): the trip's two knobs measured again on
 *   441's kernel (frames a pop takes off, rows a trip), and one new switch, QMRV_RUNPOP. The default build is 441's kernel.
 *   WHAT 442 MEASURED (2026-12-02, NQ_CRunner, OK=44, FAIL=0, ncu 2025.3.1.0, logdir 442_validate_20261202_142805; the slice,
 *     5.46 G warp trips as in 439). A warp trip of 441's kernel executes 323.4 instructions (439: 372.4), a lane 219.5 of them:
 *       rows (R)          118.0   36.5 %   31.6 lanes   32.9 % of the time samples
 *       pop                60.8   18.8 %    8.8         13.2 %
 *       verdict            32.0    9.9 %   21.8         13.7 %
 *       commit             31.6    9.8 %   16.9          5.5 %
 *       place              28.0    8.7 %   25.6         10.2 %
 *       two-row count      22.7    7.0 %    2.4          4.9 %
 *       pop / fetch test   12.0    3.7 %   22.2          5.9 %
 *       loop head          10.6    3.3 %   21.0          8.5 %
 *       end-of-scan test    3.0, dead child 2.0, not attributed 2.8.            T = 202.4 at 15.4 lanes.
 *     (Per instruction, attributed once: the csv by .cu line counts an inlined instruction under more than one line.)
 *     P1 held (21.44 lanes), P2 held (No Eligible 26.85 %), P3 held (323.4; R 118.0 at the edge of 118 .. 128), P4 missed by a
 *     hair on both halves (pop 18.8 % < 19 %, 8.8 lanes < 9).
 *     SM: issued 0.73 a cycle, issue slots busy 65 %, ALU pipe 77 % of the active cycles, FMA 17 % (the IMAD moves), memory
 *     pipes 24 %, L1 hit 97.4 %. Stalls per issue: not selected 2.14, wait 1.81, math pipe throttle 1.58, long scoreboard 0.82.
 *     The integer pipe is what is full.
 *   CPU, 2026-12-02 afternoon (a quarter of the N=21 sample: 254 records, 172.1 M trips in production; every variant == 441
 *     per record). Trips against production:
 *       the row table dropped (slot = pos): the tie rule must come from pos. pos ascending 1.123, descending 1.058,
 *         pos ^ 15 or ^ 12 1.031, rotation from four below the middle pos 1.023 -- for 3 instructions a row minus 1 or 2
 *         for the rule. A wash: CLOSED.
 *       rows a trip: K=7 1.058, K=9 0.976, K=10 0.968, K=12 0.966 (a row is 14.75 instructions = 4.6 %).
 *       frames a pop: 3 -> 0.927, 4 -> 0.893, the whole run 0.863 (13.7 % of the trips only pop). A frame is about 20
 *         instructions (6 %) at 7 lanes or fewer -- but 442 says a pop instruction costs 0.7 of an average one in time.
 *       checkpoints in registers: one 0.965 (half of the pops find it spent), two 0.928, three 0.902, four 0.885; a
 *         checkpoint is 8 or 9 registers, 9 moves at the commit and 9 at the pop. Two would be 72 or more registers.
 *     Every one of these is within a few per cent of break-even by instruction count, and 432 / 440 showed that such
 *     counts do not predict the sign. So 443 measures them: all but RUNPOP are switches that exist.
 *   CELLS (N=21, 64 x 1120): A21 default; P3 -DQMRV_POPLOOP=3; P4 -DQMRV_POPLOOP=4; K9 -DQMRV_K=9; K7 -DQMRV_K=7;
 *     R1 -DQMRV_RUNPOP=1; R1P3 -DQMRV_RUNPOP=1 -DQMRV_POPLOOP=3; A21b. The fastest at N=22 (B22) when <= 0.97 x A21.
 *   PRE-REGISTERED (2026-12-02, before the run; x A21): P3 0.95 .. 1.01; P4 0.95 .. 1.03; K9 0.98 .. 1.04; K7 1.00 .. 1.06;
 *     R1 0.97 .. 1.03; R1P3 0.94 .. 1.02. Refuted: outside the band by 0.02 or more. I do not expect more than one of them
 *     under 0.97.
 *   ADOPTION (as 440): every cell oracle MATCH and results.bin sha == production's (HARD); the fastest <= 0.97 x A21 and at
 *     N=22 <= 0.97 x 292,162.938 ms -> 444 makes it the default. Otherwise recorded and closed.
 *
 * rev442 -- MEASUREMENT: ncu on the production kernel (441's kernel_qmrv_gpu), per .cu line, as 439 did for 436's. No code change.
 *   WHAT 441 MEASURED (2026-12-02, NQ_CRunner, OK=48, FAIL=0, logdir 441_validate_20261202_130501; -g 21 23): N=21
 *     34,062.910 ms, N=22 292,162.938 ms, N=23 2,568,175.000 ms (42 min 48 s) = 0.8465 / 0.8511 / 0.8597 x 436; oracle MATCH and
 *     436's results.bin at each N. 441 is production. The run drew 299 W of the card's 300 W through N=23 and the SM clock
 *     went from 1710 to 1681 MHz: 0.849 x 1710 / 1681 = 0.864, which is N=23's ratio. The power cap now takes about 2 %.
 *   WHY 442: the next cut needs the trip's new shape. 439's table is of 436's trip (372.4 warp instructions: R 150.0, T 217);
 *     440 took the counter out of the row, the undo and the two-row loop, and the build's static size says nothing about a
 *     trip (440's P5). Also measured this time: which pipe is full (ComputeWorkloadAnalysis; 439 left it out).
 *   Cells as 439: A21 (production, all of N=21); the slice (every 8th record) at 64 x 140 and 64 x 1120; N1 = ncu
 *     SourceCounters on the slice at 64 x 140; N2 = ncu scheduler / warp states / memory / compute workload on the slice at
 *     64 x 1120 (439 ran all of N=21 there and found the slice would have done).
 *   PRE-REGISTERED (2026-12-02, before the run; from 439's table and 440's changes):
 *     P1  N1: lanes active per instruction 20.5 .. 23.5 of 32 (439: 21.14). Refuted: >= 25.
 *     P2  N2: No Eligible 18 .. 35 % (439: 25.53 %). Refuted: >= 45 %.
 *     P3  the warp trip executes 300 .. 330 instructions (439: 372.4), R 118 .. 128 of them. Refuted: >= 345. (Claude, from the tarball)
 *     P4  pop is >= 19 % of the instructions executed, with 9 .. 12 lanes at work. (Claude, from the tarball)
 *   No adoption: this revision measures.
 *
 * rev441 -- PRODUCTION SWITCH: QMRV_IDEM, QMRV_NOUNDO and QMRV_TWOCF default to 1. The three defaults, and their #ifndef block
 *   moved above QMRV_ROW (the row macro is picked by #if QMRV_IDEM: a default set below it would leave 436's row with the new
 *   verdict -- wrong counts; the CPU check caught it before anything was delivered. 440's -D builds were not affected).
 *   WHAT 440 MEASURED (2026-12-02, NQ_CRunner, OK=64, FAIL=1 = the registered refutation P5, HARD 0, logdir
 *     440_validate_20261202_115505; A21 = the default build = 40,255.930 ms = 1.0004 x 436; A21b 1.0011 x A21):
 *       I21   QMRV_IDEM     36,588.762 ms  0.9089 x A21   (P1 0.84 .. 0.95: held)    805 instructions, 46 registers
 *       U21   QMRV_NOUNDO   39,203.789 ms  0.9739         (P2 0.93 .. 1.00: held)    706, 55
 *       C21   QMRV_TWOCF    39,547.254 ms  0.9824         (P3 0.94 .. 1.00: held)    692, 48
 *       IUC21 all three     34,165.461 ms  0.8487         (P4 0.76 .. 0.90: held)    798, 56   (the product of the three: 0.8696)
 *       B22   all three, N=22: 291,430.656 ms = 0.8490 x 436's 343,269.938 ms, results.bin sha 756cffdf = production's.
 *     Every cell: oracle MATCH, results.bin sha aaee8e89 = production's (every thread's sum of record results), frame 112 B.
 *     The adoption rule is met (<= 0.97 at N=21 and at N=22).
 *     P5 REFUTED: the IDEM build has 805 real instructions, not <= 673. The row block did shrink as intended -- 123
 *       instructions for the 8 rows (436: 150): OR, FLO, mask, clear, address, LDL, pos, w & msk, two funnel shifts, the
 *       candidates, POPC, n * 32 + slot (one IMAD), min, and once |= c folded two rows to a LOP3 -- but the code BEFORE it grew
 *       from about 540 to about 680 instructions (IADD3 +26, ISETP +27, IMAD +38, four more BSSY regions). Which lines grew
 *       is not known (no line table in the dump); the time says they are not on the path of a trip. The static size of
 *       the kernel is not a measure of a trip: 439's per-line counts are.
 *   441: the three defaults. The default build's kernel_qmrv_gpu must be 440's iuc binary (SASS sha 2621c6f0, 798
 *     instructions, 112 B, 56 registers) and -DQMRV_IDEM=0 -DQMRV_NOUNDO=0 -DQMRV_TWOCF=0 must still give 436's (7acf5954,
 *     697, 48): HARD. A build with QMRV_FORCED, QMRV_CKPT, QMRV_SINGLES, QMRV_SCANCAP or QMRV_TWO now needs those three
 *     -D...=0 as well (the #error says so).
 *   PRE-REGISTERED (2026-12-02, before the run): G21 within 3 % of IUC21 (34,165.461 ms); G22 within 3 % of B22
 *     (291,430.656 ms); G23 / 436's G23 (2,987,220.000 ms) in 0.83 .. 0.87 (0.849 -> about 42 min 16 s).
 *   ADOPTION: every HARD gate (each of G21 .. G23: oracle MATCH, results.bin sha == 436's, faster than 436) -> 441 is
 *     production. Otherwise production stays 436.
 *
 * rev440 -- TRIAL (screening at N=21, the best variant once at N=22; production stays 436): three compile-time switches of the
 *   qmrv trip. The default build is 436's kernel (SASS-gated: 7acf5954, 697 instructions, 112 B, 48 registers).
 *   WHAT 439 MEASURED (2026-12-01, NQ_CRunner, OK=44, ncu 2025.3.1.0, logdir 439_validate_20261201_151829). A warp trip of the
 *     production kernel executes 372.4 instructions: the 8 row evaluations (R) 150.0 with 30.7 of 32 lanes at work, everything
 *     else (T) 217 with 14.8 lanes (pop 65.8 / 10.6 lanes, place 28.0 / 25.6, two-row count 27.8 / 2.2, verdict 27.0 / 21.8,
 *     undo 23.9 / 9.2, commit 22.6 / 16.5, head 14.6, end-of-scan test 7.0). A lane executes 249 of the 372. No Eligible 25.5 %,
 *     0.74 instructions issued per scheduler cycle, L1 hit 96.6 %: the SM is busy executing, not waiting for warps or memory.
 *     P1 (lanes 21 .. 27) held at 21.14, P2 (No Eligible <= 40 %) held, P3 (R = 45 .. 60 %) REFUTED (40.3 %; T is 217, not
 *     the 160 I had estimated), P4 half (pop 17.7 % held, its lanes 10.6 > 8).
 *   THE ROW, READ IN SASS (19 instructions): a | 1, FLO, the bit mask, clear the bit, address, LDL, pos, two funnel shifts, OR,
 *     the candidates, "any?" (a predicate), POPC, (n - 1) << 5, | slot, min, nz + 1, the select of nz, once |= c.
 *     Three of them count the rows that have a candidate (nz), only to learn at the end whether SOME row had none.
 *   440, THREE SWITCHES (each 0 by default; the note at the #defines has the detail):
 *     QMRV_IDEM 1    A lane with no row left evaluates the lowest alive row of its scan AGAIN instead of the empty sentinel
 *                    row, and the row statistics are made idempotent: once |= c; key = min(candidates << 5 | slot). A row
 *                    without a candidate then shows as key < 32, so nz and its three instructions a row go, (n << 5) + slot
 *                    is one LEA, and the end-of-scan test is "key < 32" (no popcount). Estimate: 19 -> 15 a row, -32 a trip in
 *                    R, about -3 in the test, +2 in place (sl = a & -a).
 *     QMRV_NOUNDO 1  The node being scanned lives in a second register set (cA, cB, cf, ca); dA, dB, fcol, alive stay the
 *                    parent. A dead child is dropped, a commit copies the child over the parent. Estimate: -23.9 (the undo),
 *                    +6 (the copy). Six more registers (48 -> about 54; 28 warps an SM hold up to 73).
 *     QMRV_TWOCF 1   Two rows left: popc(a) * popc(b) - popc(a & b) - popc((a << d) & b) - popc((a >> d) & b), no loop -- the
 *                    last inner loop of the trip goes. Estimate: 27.8 -> about 17.
 *     NOT IN 440: the search without the row table (439's static.c). With QMRV_IDEM the table costs a row 3 of its 15
 *     instructions, and without it the slot of a row is its pos, so "centre first among equals" (436, 0.895 x) would have
 *     to be computed in the row (>= 3 instructions) or given up. The memory side does not ask for it (No Eligible 25 %,
 *     load stalls 0.72 of 8 waiting warps). Left for after 440's numbers.
 *   CPU (2026-12-02): the eight combinations of the three switches == 436 per record on ALL 49,207 records of N=17 (sum
 *     95,815,104 = the oracle) and on the N=21 sample (1,013 records = every 2,000th of the generator's 2,025,282; sum
 *     159,463,816); -DQMRV_STATS on that sample: trips 698,415,048, scans 579,467,841, commits 400,925,305, pops, frames,
 *     dead scans and two-row nodes are the SAME NUMBERS in all variants (undo is not counted with QMRV_NOUNDO). So a variant's
 *     time ratio is the ratio of what a trip costs, nothing else. The default build's process_queue_mrv differs from 439's,
 *     after preprocessing, by two pairs of redundant parentheses.
 *   PRE-REGISTERED (2026-12-02, before any GPU run; A21 = this session's anchor = the default build, 64 x 1120, N=21):
 *     P1  I21 (QMRV_IDEM)                 0.84 .. 0.95 x A21. Refuted: >= 0.98.
 *     P2  U21 (QMRV_NOUNDO)               0.93 .. 1.00 x A21. Refuted: >= 1.03.
 *     P3  C21 (QMRV_TWOCF)                0.94 .. 1.00 x A21. Refuted: >= 1.03.
 *     P4  IUC21 (all three)               0.76 .. 0.90 x A21. Refuted: >= 0.95.
 *     P5  static: kernel_qmrv_gpu of the IDEM build has <= 673 real instructions (697 - 24). Refuted: >= 690.
 *     432's lesson stands: four changes of this size all lost there. The numbers above are instruction counts, not promises.
 *   ADOPTION (as 430 / 435): every cell oracle MATCH and results.bin sha == production's (HARD); the fastest variant
 *     <= 0.97 x A21, and that variant at N=22 (B22) <= 0.97 x 343,269.938 ms with oracle MATCH -> 441 makes it the default
 *     and runs -g 21 23. Otherwise recorded and closed, production stays 436.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo [-DQMRV_IDEM=1] [-DQMRV_NOUNDO=1] [-DQMRV_TWOCF=1] -o <bin> 440_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c [-D...] -o 440_cpu 440_kernel_maxd16.cu -lm ; NQ_LOGIC=qmrv ./440_cpu 21 <in> <out>
 *
 * rev439 -- no kernel change (the code is 438's = 436's). MEASUREMENT: ncu on the production kernel, per .cu line.
 *   2026-12-01. Production stays 436. The harness (439_validate.sh) builds this file as it stands (-lineinfo is already in the
 *   production build line) and profiles kernel_qmrv_gpu.
 *   WHY. The afternoon's CPU work (the .py note has the numbers) closed the tree side of the search for now: the best possible
 *   row choice would cut the scans of the solution-free subtrees to 0.706 (whole search: 0.76 at best), rows and columns
 *   together to 0.557 (a rule one can implement: scans 0.745, but it has to find the rows that offer a column -- the pass of
 *   427 and the kept registers of 433 both lost). What is left is how the warp spends its instruction slots. From the piece
 *   sizes written down at 427 (row 21, verdict 18, commit 13, two-row count 25, undo 12, pop 28, place 27) I ESTIMATE that
 *   a lane does useful work in about 44 % of the slots its warp executes (padding rows 23 %, pops 14 %, the two-row count
 *   6 %). A new trip is designed against those numbers, so they have to be measured, not estimated: this model has missed
 *   before (432). ncu gives, per .cu line, the warp instructions executed and the lanes active in them, and says whether the
 *   SM is short of issue slots or of eligible warps.
 *   ALSO FOUND (CPU, static.c): for every record tested (N=17 all 49,207; samples of N=21 / 22 / 23) the static row words
 *   are exactly "free column, not on a diagonal of (dA0, dB0)": the row table (68 of the 112 B) could be replaced by two
 *   64-bit masks and the row positions. Not used here.
 *
 * rev438 -- no kernel change (the code is 437's = 436's). TRIAL of an option that is already here: QMRV_CKPT 1, at fewer warps.
 *   WHAT 437 MEASURED (2026-12-01, NQ_CRunner, OK=69, HARD 0, logdir 437_validate_20261201_125938): one preset queen fewer.
 *     N=22 with 6 queens: 333,819.875 ms = 0.9725 x 436's G22 (stated 0.87 .. 0.95: outside). N=21 with 5 queens:
 *     54,222.996 ms = 1.3451 x A21 -- REFUTED (stated 0.87 .. 0.95). Both runs: oracle MATCH, every record of the generator.
 *     Trips per solution on the real samples: 0.9412 (N=21), 0.9620 (N=22); my own samples had said 0.909 / 0.913 -- two
 *     different record sets compared on 350 / 230 records each are not good to 3 %. (435's ratios were the SAME records
 *     counted twice: good to 0.3 %.) And N=21 with 188,147 records is 2.6 records a thread: the power trace falls from
 *     272 W to 73 W over the last 20 s of 54 -- the run ends on a few long records. Not adopted; the -pq flags stay, unused.
 *   ONE IN-SCAN SWEEP OF SINGLE-CANDIDATE PROPAGATION (CPU model, 150 records): trips 0.784 x 436 for about 13 instructions a
 *     row (+ 35 % of what a trip executes). Not taken to the GPU.
 *   WHAT 438 TRIES. 13.7 % of 436's trips are pop trips that start no scan: frames come off two a trip. QMRV_CKPT 1 (427)
 *     keeps a 24-byte checkpoint only for the nodes that still have a candidate, so a pop is one restore and no trip is
 *     idle: CPU counters, trips 0.8635 x 436 at N=21 (150 records), 0.8624 at N=23 (60 records); per record == 436.
 *     427 measured it 1.42 x slower -- at 30 warps / SM, against the pop LOOP (which had no idle trip either), and put it
 *     down to the 440 B frame. Since then: pops are straight-line (431), blocks of 64 allow any warp count (430), and 430
 *     found the 112 B kernel flat from 24 warps up, 2 % slower at 20, 7 % at 16. With about 200 - 250 B of the frame in
 *     use, the checkpoint kernel should fit the SM's 128 KB at 16 - 20 warps and not at 28.
 *   PRE-REGISTERED (2026-12-01; A = production, 64 x 1120, N=21; K = -DQMRV_CKPT=1):
 *     P1 K at 64 x 1120 >= 1.10 x A (the frame does not fit at 28 warps).
 *     P2 the fastest K cell is at 64 x 640 or 64 x 800.
 *     P3 the fastest K cell < 1.00 x A; stated range 0.88 .. 0.97. Refuted: >= 1.00. I hold this at about even odds.
 *   RULE: the fastest K cell <= 0.97 x A at N=21, then the same cell <= 0.97 x 436's G22 at N=22, every HARD gate -> 439 makes
 *     it the default of the -g path and runs -g 21 23. Otherwise 436 stays.
 *
 * rev437 -- no kernel change (the code is 436's). TRIAL in the .py: one preset queen fewer (-pq5 at N=21, -pq6 at N=22 / N=23).
 *   WHAT 436 MEASURED (2026-12-01, NQ_CRunner, OK=75 FAIL=0, logdir 436_validate_20261201_112333): -g 21 23 with the row slots
 *     centre first: 40,238.012 / 343,269.938 / 2,987,220.000 ms = 0.8954 / 0.9160 / 0.9143 x 431, oracle MATCH, 431's
 *     results.bin at every N. G23 sat 0.4 % above the trip ratio of the CPU count. 436 is production.
 *   THE NEXT COUNTS (CPU model, on top of 436's order, 150 records of the N=21 sample, trips, 436 = 1.000): pairwise
 *     consistency against the rows with one or two candidates 0.472 (every row: 0.465; one sweep 0.539; unit propagation
 *     alone 0.658). No bitwise form of it has been found yet that costs under about a quarter of a trip: the open problem.
 *   WHAT COSTS NOTHING IN THE KERNEL: the records themselves. A record = the board after the preset queens, which the
 *     generator places row by row from the top; the kernel's search (fewest candidates, centre first) starts below them.
 *     With one preset queen fewer the search owns one more row. Trips per solution, CPU count with 436's order:
 *       N=21: 5 queens (16 rows, 188,147 records) 4.078 against 6 (15 rows, 2,025,282) 4.488 = 0.909
 *       N=22: 6 queens (16 rows, 2,932,689) 4.221 against 7 (15 rows, 28,719,035) 4.624 = 0.913
 *       N=23: 6 queens (17 rows, 4,145,833) 3.960 against 7 (16 rows, 44,271,796) 4.237 = 0.935
 *     (samples of 355 / 226 / 108 records of the new inputs: a few per cent of sampling error). All of N=18 generated
 *     with 5 preset queens (71,475 records) sums to the oracle. 18 row slots hold N=23 down to 5 queens, N=24 to 6, N=25 at 7.
 *   437: the .py takes -pq5 / -pq6 / -pq7 (the preset queens of this run, for the C-runner path) and then chooses the
 *     filter by the schedule depth of the records instead of by N. Without the flag nothing changes.
 *   PRE-REGISTERED (2026-12-01): T21 (-pq5) / A21 in 0.87 .. 0.95; T22 (-pq6) / 436's G22 in 0.87 .. 0.95. Refuted: >= 1.00.
 *     N=21 has 2.6 records a thread with 5 queens: the end of the run may cost more than the trips say.
 *   RULE: both <= 0.97, oracle MATCH, every HARD gate -> 438 makes these the default presets and runs -g 21 23.
 *
 * rev436 -- PRODUCTION SWITCH: the row slots are ordered centre first (QMRV_ORDER 1, QMRV_ORDER_C 8 are the defaults). One code line.
 *   WHAT 435 MEASURED (2026-12-01, NQ_CRunner, OK=72 FAIL=0, logdir 435_validate_20261201_105446; A = production, 45,068.883 ms):
 *     c8 40,212.430 ms = 0.8922 x A, c9 40,419.871 = 0.8968, reversed 42,548.703 = 0.9441; N=22 c8 343,274.469 ms = 0.9160 x
 *     431's G22. Every cell: oracle MATCH and production's results.bin (aaee8e89 / 756cffdf). All four statements held, and
 *     the time ratio sat within 0.6 % of the trip ratio counted on the CPU (real-input samples: 0.8910 / 0.8938 / 0.9423;
 *     N=22 0.9099): for a change that leaves the trip alone, counting trips predicts the GPU.
 *     The variants' kernels: 112 B, 48 registers as production; 697 / 695 / 772 instructions against 663 -- the extra ones
 *     are qmrv_slot in the record set-up, outside the trip.
 *     The census on the real inputs (every 2,000th / 28,000th / 88,000th record) repeats the one of my own samples: 80.6 /
 *     80.6 / 80.0 % of the scans in subtrees without a solution at N=21 / 22 / 23.
 *   436: QMRV_ORDER defaults to 1 (C = 8: the order measured at both N). The default build's kernel_qmrv_gpu must be 435's c8
 *     (sha 7acf5954, 697 instructions, 112 B, 48 registers) and -DQMRV_ORDER=0 must still give 431's (6bbf0c52, 663): HARD.
 *     N=23 has 16 rows; its sample prefers C = 9 by 0.35 % of the trips (0.9071 against 0.9106). Not taken: C = 8 is the one
 *     measured on the GPU at two N, and one order for every N keeps this a one-line change.
 *   PRE-REGISTERED (2026-12-01): G21 within 3 % of 40,212.430 ms; G22 within 3 % of 343,274.469 ms; G23 / 431's G23
 *     (3,267,238.000 ms) in 0.88 .. 0.94 (trip ratio 0.9106), i.e. about 49 min 35 s. results.bin as 431 at every N.
 *   RULE: every HARD gate and G21, G22, G23 each faster than 431's -> 436 is production. Otherwise 434 stays.
 *
 * rev435 -- TRIAL (screening at N=21 / N=22; production stays 434): the ORDER of the row slots. Plus a census of the search (CPU).
 *   WHERE 434 ENDED (2026-11-30, NQ_CRunner, OK=64 FAIL=0, logdir 434_validate_20261130_191023): -g 21 22 = 1.0001 / 1.0000 x 431,
 *     the same results.bin; -g 25 25 starts on the schedule-ordered input (D25). 434 is production (431's kernel and values).
 *   THE CENSUS (NQ_LOGIC=census, CPU harness; the qmrv search as a recursion that keeps books -- per record == qmrv, and
 *     trips / scans / commits == the -DQMRV_STATS counters to the unit). Inputs: the .py's own generator run as Python
 *     (2,025,282 / 28,719,035 / 44,271,796 records generated at N=21 / 22 / 23, as the real inputs; all 49,207 records of N=17
 *     sum to the oracle), random samples of 953 / 1,034 / 1,036 records.
 *     N=23 sample: 2,230.6 M scans. 69.6 % commit (63 % of those with ONE child), 26.3 % are dead (a row without a candidate
 *     16.0 %, a column without a row 10.3 %), 3.1 % are leaves that count. 79.5 % OF THE SCANS LIE IN SUBTREES WITHOUT A
 *     SOLUTION (81.0 % at N=21, 80.9 % at N=22); their roots sit where 7 .. 10 rows are left (11.5 / 17.3 / 19.2 / 13.2 % of
 *     all scans), 25 scans a root at 9 rows, 54 at 10. Scans by rows left: 2: 6.9 %, 3: 11.4, 4: 17.0, 5: 20.6, 6: 19.1,
 *     7: 13.3, 8: 7.2. Time follows trips: 29.7 ps a trip at N=21, 28.3 ps at N=23 (from the samples).
 *   WHAT THE MODEL SAYS OF THE IDEAS (150 records of the N=21 sample; trips, production = 1.000):
 *     a full row / column matching test (Hall's condition, every subset size) 0.902 -- the ceiling of that family (432's
 *     singles, the forced column of 433 are parts of it): closed. Diagonal clash of single-candidate rows 0.94. Candidate
 *     counts capped at 2 / 3 (then the slot order decides) 1.47 / 1.11: fewest-candidates-first is needed.
 *     Pairwise consistency of the rows to a fixpoint 0.437 (unit propagation alone 0.639): far too dear as it is, but it
 *     says where the next factor of two is -- reasoning between rows that still have two or more candidates.
 *     THE SLOT ORDER: among rows with equally few candidates qmrv takes the lowest slot, and slot = schedule depth + 1, so
 *     "the row nearest the root row". Any other order costs nothing in a trip. Centre first (depth 8, 7, 9, 6, 10, ...):
 *     0.889 at N=21 (953 records), 0.9108 at N=22, 0.9124 at N=23; centre 9: 0.892 / 0.9133 / 0.9092; reversed 0.940 (N=21).
 *     A hill climb over all orders of the 15 depths ended 0.3 % under centre-first; the centre of the rows still alive
 *     (a dynamic rule) 0.86 against 0.87 for the static one on the same 150 records. So: a static order, centre first.
 *   435: QMRV_ORDER (compile time; default 0 = 431's text, SASS-gated). 1: depth QMRV_ORDER_C gets slot 1, then C-1, C+1,
 *     C-2, ... (qmrv_slot: depth 0 .. 17 -> slot 1 .. 18 one to one; a record with fewer rows leaves slots unused, so the
 *     set of alive slots is built from the depths, not from the row count). 2: reversed (a control).
 *     Touched: qmrv_rows (the two stores into rw[]), the root's alive mask, the CPU-side cover checks. Nothing in a trip.
 *     Every variant == production per record on all of N=17 and on the N=21 .. N=23 samples; the CPU harness's trips equal
 *     the model's.
 *   PRE-REGISTERED (2026-12-01, before any GPU run; A = this session's anchor = production, 64 x 1120, N=21):
 *     P1 c8 / A in 0.86 .. 0.92 (the trip ratio 0.889 +- 0.03). Refuted: >= 0.95.
 *     P2 c9 / A in 0.86 .. 0.92 (0.892).   P3 reversed / A in 0.91 .. 0.97 (0.940).
 *     P4 N=22: the fastest N=21 variant / 431's G22 (374,752.969 ms) in 0.88 .. 0.94.
 *     Every cell: results.bin sha == production's (aaee8e89 / 756cffdf: folded per-record values, order-free). HARD.
 *   RULE: the fastest variant <= 0.97 x A at N=21 and <= 0.97 x 431's G22 at N=22, every HARD gate passed -> 436 makes that
 *     order the default of the -g path and runs -g 21 23. Otherwise 434 stays.
 *
 * rev434 -- no kernel change (the code is 433's: the default build is 431's kernel, gated). The .py learns to take the N=25
 *   input it already has.
 *   WHAT 433 MEASURED (2026-11-27, NQ_CRunner, OK=48, HARD 0, logdir 433_validate_20261127_150124; A = production,
 *     44,924.176 ms): f1 1.0996, f2 1.1067, f2s 1.2007. The forced row cut the trips as counted (-12.6 % for f2) and made
 *     each trip 27 % longer (663 -> 758 instructions). REFUTED: I stated f2 < A. Across 430 .. 433: an instruction added to
 *     the part every trip runs costs about its share of that part in time, so a stronger verdict wins only when it removes
 *     about twice as large a share of the trips as it adds of instructions. A fifth idea (two single-candidate queens in one
 *     trip: -4.2 % trips for about +12 % instructions, CPU count only) was not taken to the GPU. 431 stays; the options of
 *     432 / 433 stay in the source, off.
 *   THE WEEKEND RUN (431, -g 5 25, started 2026-11-27 15:33): N=5 .. N=24 all ok. N=19 / N=20 run qmrv too (2.0 s / 7.2 s).
 *     N=24: kernel_ms 29,796,346 (8:16:36) = 0.8166 x 429's 36,487,140; the table says 8:17:25.066. Oracle MATCH.
 *     N=25 did NOT run: "crunner-input-missing". The .py insisted on the filtered file (...d17only_417.bin), which 417 deletes
 *     after the schedule-ordered file (...d17only_417.bin.sched394f.bin) is made; with only the latter on disk it rebuilt the
 *     stream and the 361 dump (2 min 37 s) and then had no filter script. N=25 had always been run by calling the runner
 *     directly; -g had never been taken to N=25, and I had said the inputs were confirmed.
 *   434: the .py looks for the schedule-ordered file FIRST and uses it when it is valid, whatever else is on disk.
 *     The harness starts -g 25 25, waits for the runner's [gpu-config] line, and stops it (D25): the dispatch is proven
 *     before a weekend is spent on it.
 *
 * rev433 -- TRIAL (screening at N=21; production stays 431): fewer nodes instead of fewer instructions.
 *   WHAT 432 MEASURED (2026-11-27, NQ_CRunner, OK=57, HARD 0, logdir 432_validate_20261127_135431; A = production,
 *     44,917.148 ms at 64 x 1120): two 1.0037, kav 1.0504, cap 1.0271, sg 1.0847, two+kav+cap 1.0240, all four 1.1071.
 *     Every variant was correct (per record == A) and every one was slower; four of my five statements were wrong.
 *     kav has FEWER instructions (659 against 663) and is 5 % slower: its row part grew from 168 to 184 instructions while
 *     the T part shrank by as many. cap lost the WARPSYNC the compiler puts in front of the row part. Counting instructions
 *     does not predict this kernel to 5 %. With 431's side cells (64x960, 64x1280, three frames a pop: all within 1 %,
 *     all slower) the picture is that 431 sits in a local minimum of this design. The four options stay in the source, off.
 *   433 TURNS TO THE NODE COUNT. On the N=21 sample the production search makes 655.8 M scans for 26 M counting leaves.
 *     QMRV_FORCED 1 (427: a column only one row offers forces that row, found by a second flat pass) cuts the scans to
 *     552.3 M (-15.8 %) but pays 57.9 M passes: trips 742.8 M (-5.5 %). 427 measured it 9 % slower than no forcing, in the
 *     pop-loop design at 960 blocks; it has not been run since.
 *     QMRV_FORCED 2 (new): no pass. The row part keeps the candidates and the slot of the rows it has just evaluated in
 *       registers (QMRV_KEEP); the verdict tests them against the columns only one row offers (QMRV_FSEL): a row with two
 *       such columns is a dead end, a row with one is branched on, for that column alone. A scan that took two trips sees
 *       only the rows of its last trip; a forced row among the earlier ones is then not used (exact either way).
 *       Sample: scans 554.2 M (-15.5 %), rows 2,905 M (-14.4 %), trips 687.0 M (-12.6 %).
 *       With QMRV_SINGLES 1 as well: scans 533.0 M, trips 657.6 M (-16.4 %).
 *       NOT with QMRV_SCANCAP: a verdict on part of the rows does not know which columns only one row offers (the CPU
 *       check caught it: wrong counts) -- the combination is an #error.
 *     Every variant offered == the queue search per record on the CPU (N=17 all records; N=21 .. N=25 samples).
 *   PRE-REGISTERED (2026-11-27, before any GPU run; A = this session's anchor = production, 64 x 1120). After 432 I do not
 *     trust my trip-length estimates, so the statements are about direction:
 *     P1 f2 / A < 1.00 (12.6 % fewer trips outweigh the longer trip). Stated range 0.90 .. 0.99. Refuted: >= 1.00.
 *     P2 f2 < f1 (the pass costs more than the kept registers).
 *     P3 f2s >= f2 (432: the singles test cost 8.5 % for 5 % of the trips).
 *   RULE: the fastest cell goes to N=22 when it is <= 0.97 x A; if it is also <= 0.97 x 431's G22 (374,752.969 ms) with
 *     every HARD gate passed, 434 makes it the default. Otherwise 431 stays.
 *
 * rev432 -- TRIAL (screening at N=21; production stays 431): the trip itself. Four compile-time options, all off by default.
 *   WHERE 431 ENDED (2026-11-27, NQ_CRunner, OK=78 FAIL=0, logdir 431_validate_20261127_113533): -g runs qmrv with
 *     QMRV_POPLOOP 2 at 64 x 1120. G21 44,939.039 ms / G22 374,752.969 ms / G23 3,267,238.000 ms (0.831 / 0.820 / 0.818
 *     x 429). results.bin sha (stride 71,680) aaee8e89 / 756cffdf / b56eeda5. 284 W. The neighbours (64x960, 64x1280,
 *     three frames a pop) are all within 1 % and slower: the launch and the pop count are closed.
 *   WHAT IS LEFT IN A TRIP (CPU counters, N=21 sample of 1,013 records, the production variant): 786.3 M trips for 655.8 M
 *     scans (106.5 M trips only continue a pop), 3,393 M rows. Each warp runs every arm any lane takes.
 *   THE OPTIONS:
 *     QMRV_TWO 1      two rows left: the candidates of the branching row are counted in a do-while -- the last inner loop
 *                     of the T part. On the sample that row never has a third candidate (two3 = 0 of 25.9 M), so the first
 *                     two are counted straight line and the loop stays behind them as a guard. Same trips, same work.
 *     QMRV_KAV 1      the scan keeps the candidates of its best row in a register (one select a row); the verdict does not
 *                     reload the row from local memory and recompute them. Same trips.
 *     QMRV_SCANCAP 1  a scan never takes a second trip: after QMRV_K rows the verdict is taken on the rows seen (dead if one
 *                     of them has no candidate; the cover test only when every row was seen). The search stays exact -- any
 *                     row may be branched on -- only the pruning of that node is weaker. Trips 766.4 M (-2.5 %), rows +2.1 %.
 *                     With K 7 / 6 the tree grows too much (+6.5 % / +28.7 % trips): only K 8 is offered.
 *     QMRV_SINGLES 1  a scan is dead when two rows have the same single candidate (both need that column). Two registers and
 *                     about five instructions a row. Trips 747.3 M (-5.0 %), scans -4.4 %.
 *     all four        trips 726.8 M (-7.6 %).
 *     Every variant == the queue search per record on the CPU (N=17 all records; N=21 .. N=25 samples).
 *   PRE-REGISTERED (2026-11-27, before any GPU run; A = this session's anchor = production, 64 x 1120):
 *     P1 two   / A in 0.96 .. 1.00.      P2 kav / A in 0.98 .. 1.01.      P3 cap / A in 0.96 .. 0.99.
 *     P4 sg    / A >= 1.00 (five instructions x 8 rows a trip cost more than 5 % of the trips). Refuted: < 0.97.
 *     P5 the best combination (two + kav + cap, with or without sg) in 0.92 .. 0.97 x A. Refuted: >= 0.99.
 *   RULE: the fastest cell goes to N=22 when it is <= 0.97 x A; if it is also <= 0.97 x 431's G22 (374,752.969 ms) with
 *     every HARD gate passed, 433 makes it the default. Otherwise 431 stays and these options are recorded as measured.
 *
 * rev431 -- qmrv pops at most two frames a trip, straight line (QMRV_POPLOOP 2), and the -g path launches 64 x 1120.
 *   WHAT 430 MEASURED (2026-11-27, NQ_CRunner, OK=72, HARD 0, logdir 430_validate_20261127_105148; A = production, 54,063.785 ms):
 *     the pop       p2 0.9209   p3 0.9263   p4 0.9488 x A (trips +15.7 / +7.2 / +3.3 %). Fitting time = trips x (b + frames x),
 *                   b = 0.675, x = 0.060 of A's trip: the loop cost the warp 5.4 pops a trip where a lane needs 0.67.
 *                   One frame a trip (p0, +42 % trips) would be 1.04 by the same fit (427 measured 1.097 at 960, forced rows).
 *     the launch    32x1600 1.0001 (16 resident blocks an SM: confirmed)   64x640 0.9997 (the block shape is nothing)
 *                   64x800 0.9545   64x960 0.9365   64x1120 0.9331   64x1280 0.9421 (20 / 24 / 28 / 32 warps an SM).
 *                   NQ_CARVEOUT=0: 1.0004 on A, 0.9993 on 64x1120 -- nothing.
 *                   REFUTED: I stated 32 warps (114.7 KB of frames) >= 1.00. It is 0.942: L1 is not what bounds this
 *                   kernel between 16 and 32 warps; the curve is flat from 24 up.
 *     K             k7 1.0173, k10 1.0390: flat, 8 stays.    cover test off: 1.2399 -- it stays.
 *     together      p2 at 64x1120: N=21 45,019.293 ms = 0.8327 x A (the product of the two alone is 0.8593);
 *                   N=22 374,836.781 ms = 0.8199 x 429's G22. 258 / 274 W (A: 218 W). Rule met.
 *   431: ONE code line -- the default of QMRV_POPLOOP is 2. The default build's kernel_qmrv_gpu is 430's p2 (SASS sha
 *     6bbf0c52, 663 instructions, 112 B, 48 registers; gated). The .py passes NQ_BLOCK=64 and NQ_MAX_BLOCKS=1120.
 *     The dfs / queue kernels are untouched and must NOT be launched at 64 x 1120 (160 .. 192 B frames).
 *   PRE-REGISTERED (2026-11-27): G21 within 3 % of 430's C21 (45,019.293 ms); G22 within 3 % of 430's M22 (374,836.781 ms);
 *     G23 / 429's G23 (3,994,061.75 ms) in 0.79 .. 0.85. Refuted: >= 0.90.
 *     Side cells (N=21, direct): p2 at 64x960 and 64x1280, p3 at 64x1120 -- each in 0.97 .. 1.05 x G21 (no better launch
 *     or pop count next to the one adopted).
 *
 * rev430 -- TRIAL (screening at N=21, nothing here changes production): where is the rest of qmrv's time?
 *   WHERE 429 ENDED (2026-11-26, NQ_CRunner, OK=73 FAIL=0, logdir 429_validate_20261126_164501): -g runs qmrv (k8f0) at
 *     32 x 1280. G21 54,072.320 ms / G22 457,192.250 ms / G23 3,994,061.750 ms (0.888 / 0.886 / 0.886 x 428; 0.552 / 0.538 /
 *     0.518 x the 11/18 production). results.bin sha (stride 40,960) cab51aa4 / 19f94ea9 / 4caccff2. 216 W. A random
 *     order of the N=21 input costs 2 % (SHUF21 1.0199), so the order of the records is not where the time is.
 *   WHAT THE COUNTERS SAY (CPU, -DQMRV_STATS, the N=21 sample of 1,013 records, the production variant):
 *     trips 679.8 M, of which 655.8 M do the T part; scans 655.8 M -> one trip a scan already. Rows evaluated 3,393 M =
 *     5.0 of the 8 slots of a trip. Pops 167.8 M events for 454.3 M frames (2.7 frames an event, one lane in four a trip).
 *   THE READING: a warp runs every arm any of its lanes takes. The pop loop is the only inner loop left in the trip, and
 *     the warp stays in it for the LONGEST run among its 32 lanes, not for the mean 2.7. 427 measured its price without
 *     naming it: one frame a trip (k8p0) made 44 % more trips and was only 9.7 % slower than k8, so a trip without the
 *     loop costs about 0.76 of a trip with it.
 *   430 ADDS (compile-time, the defaults are 429's kernel: the harness gates the SASS of the default build == 49c2399d):
 *     QMRV_POPLOOP 2 / 3 / 4   no loop: up to that many frames of a run, straight line (QMRV_POP1); the rest of the run
 *                              next trip. Trips on the sample: 786.3 M / 728.9 M / 702.5 M (+15.7 / +7.2 / +3.3 %).
 *     QMRV_K 9 .. 12           more row slots a trip. Trips: K=7 721.5 M (+6.1 %), K=9 663.1 M, K=10 657.6 M (-3.3 %),
 *                              K=12 655.9 M: nothing left to gain in trips above 8, and a slot costs about 20 instructions.
 *     QMRV_COVER 0             leaves out "a free column no row offers" (QMRV_COVER_OK). Scans 789.4 M (+20.4 %),
 *                              rows 3,877 M (+14.3 %): the test pays for itself many times over; the cell is there to show it.
 *     Every variant == the queue search per record on the CPU: N=17 all 1,952,839 records, and the N=21 .. N=25 samples.
 *   430 ALSO MEASURES THE LAUNCH (no code): sm_86 keeps at most 16 blocks resident on an SM, so with BLOCK=32 (a block
 *     is one warp) 1280 blocks = 16 warps / SM is the end of that road; NQ_MAX_BLOCKS above 1280 only queues blocks.
 *     BLOCK=64 puts two warps in a block: 64 x 800 / 960 / 1120 / 1280 = 20 / 24 / 28 / 32 warps / SM = 71.7 / 86.0 /
 *     100.4 / 114.7 KB of local memory at 112 B a thread. 412 closed this axis for the dfs kernels (160 .. 192 B);
 *     it has never been run for qmrv. NQ_CARVEOUT=0 (400-r3) is tried on the anchor and on the best launch.
 *   PRE-REGISTERED (2026-11-26, before any GPU run; A = this session's anchor cell, production as is):
 *     P1 32 x 1600 / A in 0.98 .. 1.02 (the 16-block cap: the extra blocks are never resident while work remains).
 *     P2 64 x 640 / A in 0.98 .. 1.02 (same 40,960 threads, the block shape alone), results.bin sha cab51aa4.
 *     P3 64 x 800 (20 warps, 71.7 KB) / A in 0.93 .. 1.03; 64 x 1280 (32 warps, 114.7 KB) >= 1.00. Refuted: 32 warps < 0.97.
 *        No direction is stated for 24 and 28 warps: where L1 ends for this kernel is what the cells are for.
 *     P4 k7 and k10 both in 0.96 .. 1.06 x A (the K axis is flat around 8).
 *     P5 the best of p2 / p3 / p4 in 0.90 .. 0.99 x A. Refuted: >= 1.00.
 *     P6 c0 >= 1.05 x A. Refuted: < 1.00.
 *   RULE: the fastest (variant, launch) cell goes to N=22 when it is <= 0.97 x A. If it is also <= 0.97 x 429's G22
 *     (457,192.25 ms) with every HARD gate passed, 431 makes it the default of the -g path and runs -g 21 23.
 *     Otherwise the axes are recorded as closed and 429 stays.
 *
 * rev429 -- MAX_BLOCKS 1280 for the -g path (a .py change; this file is 428's with this note, code region byte-identical).
 *   WHERE 428 ENDED (2026-11-26, NQ_CRunner, OK=73 FAIL=0, logdir 428_validate_20261126_144145): -g runs qmrv (k8f0).
 *     G21 60,864.785 ms / G22 516,283.062 ms / G23 4,508,257.5 ms = 0.700 / 0.679 / 0.645 x 426's queue values; oracle at
 *     each N, per-thread results sha 1bfab090 / 9a6ca49e / d905b177, kernel_qmrv_gpu SASS == 427's k8f0 (49c2399d),
 *     rowscan over every record of the real N=21 .. N=25 inputs OK (15 / 15 / 16 / 17 / 18 rows). 428 is production.
 *     Side cells at MAX_BLOCKS 1280: N=22 457,222.75 ms = 0.886 x G22; N=25 slice B 1,182,172.4 ms = 0.905 x 427's DM
 *     (427: N=21 0.889). 214 - 217 W against 205 W. The 112 B frame leaves room in L1 for 16 warps / SM (57 KB);
 *     the dfs kernels' 160 - 192 B did not (412: 960 was the minimum).
 *   429: A10G_FINAL_DEFAULT_MAX_BLOCKS 960 -> 1280 in the .py. The launch stride becomes 40,960, so the per-thread
 *     results.bin is a different folding of the same per-record values: its reference shas are the 1280 cells'
 *     (N=21 cab51aa4 from 427, N=22 19f94ea9 from 428); N=23 gets its reference from this run.
 *     NQ_LOGIC=queue / dfs must NOT be run at 1280 (192 B x 16 warps = 98 KB): going back to the queue search means
 *     putting 960 back as well.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 429_kernel_maxd16 429_kernel_maxd16.cu -lcuda
 *
 * rev428 -- PRODUCTION SWITCH: the -g path runs the flat mrv search on the shared queue (NQ_LOGIC=qmrv in the .py's
 *   env prefix). The source is 427's with ONE code line changed: QMRV_FORCED defaults to 0, i.e. the default build
 *   is 427's variant k8f0, the one its harness selected. kernel_qmrv_gpu must have the SASS of 427's k8f0 binary
 *   (sha 49c2399d55c0f066, 652 instructions, 112 B frame); every other kernel keeps 426's SASS. Both are gated.
 *   WHERE 427 ENDED (2026-11-26, NQ_CRunner, OK=83 FAIL=0, logdir 427_validate_20261126_125350):
 *     N=21, MAX_BLOCKS 960 (queue anchor Q21 87,023.2 ms; Q21r 0.9996 x):
 *       k8f0 60,866.2 ms 0.699 | k8 66,299.5 0.762 | k6 71,958.3 0.827 | k8p0 72,754.2 0.836 | k4 83,297.3 0.957
 *       k8ck 123,572.8 1.420 | k4ck 124,348.8 1.429 | k8f0 at MAX_BLOCKS 1280: 54,087.5 = 0.622 (0.889 x its 960 cell)
 *       every cell: oracle, per-record file == the queue's, results.bin sha 1bfab090.
 *     N=22  k8f0 516,259.4 ms = 0.679 x 426's G22 (760,723.5); oracle, sha 9a6ca49e.
 *     N=25 slice B (307,200)  k8f0 1,306,407.3 ms = 0.589 x 425's DQ960 (2,218,714.5); total 6,910,807,391,840,
 *       sha c881e856. Slice T: per record == the queue == the CPU (per-record sha fe262a34, 425's).
 *     rowscan: every record of the N=21, N=22 and N=25 inputs passes (15 / 15 / 18 rows).
 *   WHAT THE CELLS SAID THAT THE MODEL DID NOT:
 *     - forced rows LOSE on the GPU (k8 / k8f0 = 1.089) although they save 7 % of the trips: the forced pass makes
 *       T longer for every lane (701 against 652 instructions). P5's second half was wrong.
 *     - checkpoints lose badly (1.42): the 440 B frame, as feared, already at N=21.
 *     - the pop loop wins (k8p0 / k8 = 1.097): a short inner loop is cheaper than 44 % more trips.
 *     - board power is 204 W flat (queue: 280 W) with no tail on N=22 and slice B: a third of the lane-time is
 *       still idle inside the trip. P4 (>= 240 W) was outside its statement. That is the next thing to work on.
 *     - R is 157 instructions for 8 rows in SASS (0x1ed0 .. 0x28a0), as estimated; T with all its arms is longer
 *       than the 150 estimated.
 *     - slice B5 (2 records a thread) is too small: 3/8 of the queue's time there is tail. B5 said 0.522, slice B
 *       0.589 (P3 outside its statement), and B5 at MAX_BLOCKS 1280 (1.5 records a thread) decides nothing.
 *   428 KEEPS MAX_BLOCKS 960 (one change at a time) and measures 1280 beside it: slice B and N=22 directly.
 *   PRE-REGISTERED and ADOPTION: 428_validate.sh / 428_README_append.md.
 *   To go back to the queue search: replace NQ_LOGIC=qmrv by NQ_LOGIC=queue in the .py's table (one line); the
 *   426 .py / binary also still work.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 428_kernel_maxd16 428_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 428_cpu 428_kernel_maxd16.cu -lm
 *
 * rev427 -- THE mrv SEARCH, FLAT, ON THE SHARED QUEUE: NQ_LOGIC=qmrv runs process_queue_mrv / kernel_qmrv_gpu.
 *   A TRIAL, as 423 / 424 / 425 were. The -g path stays 426's (the .py's table still says NQ_LOGIC=queue), and
 *   nothing that exists is touched: process_one_task (kernel region sha 3b67e26c), the five dfs instantiations,
 *   queue, refill and mrv must keep the SASS of the 426 binary (gated). Unset / dfs / mrv / refill / queue behave
 *   as in 426.
 *   WHERE 426 ENDED (2026-11-20, OK=57 FAIL=0): the queue search is production. N=21 86,902 ms, N=22 760,724 ms,
 *   N=23 6,993,309 ms = 0.887 / 0.896 / 0.906 x the as-built values, oracle at each N, 292 W with no tail.
 *   N=24 and N=25 have not been run on the queue. Suzuki's order of 2026-11-26: this (the second step agreed on
 *   11/19), then the small gains (queue at layouts 403..424, the three loop-head instructions), then 422 (N=26).
 *   WHY 423's mrv LOST ALTHOUGH IT DID HALF THE WORK (read off the 426 binary's SASS, kernel_mrv_gpu): the row
 *   loop (0x12d0..0x13f0, 19 instructions a row) and the forced-row loop (0x1560..0x1620) each sit in their own
 *   BSSY / BSYNC pair inside the node loop, which sits inside the record loop. A lane waits at each of the three
 *   levels for the slowest lane of its warp. The queue (425) removed the outermost wait for the dfs search; this
 *   revision removes all three for mrv: ONE loop, and in every trip of it every lane does
 *     T  only if its scan has just ended: verdict, commit or undo, pop, place the next queen, start its scan
 *     R  QMRV_K row evaluations in a straight line (a lane with no row left evaluates a sentinel row).
 *   See the comment above process_queue_mrv for the state and the rules. The search rules are 423's (fewest
 *   candidates first, column cover, forced rows); two things differ: a node with two rows left is counted in
 *   registers instead of being committed, and the forced row is the one with the smallest key, not the first.
 *   WORK COUNTERS (CPU, one thread, Claude's side; "trip" = one pass of the loop by one lane):
 *                                        N=21, 1,013 records      N=25, 12 records
 *     queue search (426)  steps + pops   2,377.0 M + 641.1 M      4,427.3 M + 1,186.3 M
 *                         trips          3,018.1 M                5,613.5 M
 *     qmrv K=8            rows evaluated 3,232.8 M                4,954.1 M
 *                         scans          552.3 M (5.9 rows each)  837.1 M (5.9 rows each)
 *                         commits        408.5 M (1.35 children a node)   624.9 M
 *                         trips          634.1 M = 0.210 x        982.6 M = 0.175 x
 *     qmrv K=6 / K=4      trips          750.0 M / 981.3 M        - / about 1,500 M
 *     without forced rows (K=8)          679.8 M (+7 %)
 *     one frame a trip (QMRV_POPLOOP 0)  911.8 M (+44 %: 277.7 M trips only pop)
 *   423 already had the rows ~ steps relation (15.1e8 rows against 14.3e8 steps); what is new is that a trip
 *   carries up to eight rows, so the trips fall to a fifth.
 *   WHAT A TRIP COSTS IS NOT KNOWN. The queue kernel's trip is 109 instruction slots when every arm is taken by
 *   some lane (counted in its SASS: head 7, step 57, mark arm 15, terminal arm 7, pop 21, loop end 2). For qmrv
 *   nvcc has not seen the function. From 423's SASS a row is ~20 and the pieces of T add up to ~150 (verdict 18,
 *   commit 13, two-row count 25, undo 12, pop 28, place 27, branches), plus the pop loop's further passes:
 *   330..420 slots at K=8. That gives qmrv / queue = 0.64..0.81 at N=21 and 0.53..0.67 at N=25 -- an ESTIMATE,
 *   from a model of the kind that has missed twice in this series. The cells decide.
 *   VARIANTS (compile-time; the harness builds each and measures it at N=21, 87 s a cell):
 *     QMRV_K 8 / 6 / 4      rows a trip
 *     QMRV_FORCED 1 / 0     the forced-row pass
 *     QMRV_POPLOOP 1 / 0    a run of no-sibling frames in one trip, or one frame a trip (no inner loop at all)
 *     QMRV_CKPT 0 / 1       16-bit frames for every queen (112 B of local memory), or 24-byte checkpoints of the
 *                           nodes that still have a candidate (one restore a pop, a third of the pushes, but
 *                           200..300 B in use: over the L1 budget of 12 warps / SM at N=25)
 *   Local memory with frames: 19 row words + 18 x 2 B = 112 B against the queue kernel's 192 B, so 16 warps / SM
 *   (MAX_BLOCKS 1280, 57 KB) fit in L1: one cell.
 *   CHECKED ON CLAUDE'S SIDE (gcc; real records from 427_gen_records.c, a C port of the .py's generator and
 *   build_soa_for_range: it reproduces the record counts 2,025,282 / 28,719,035 / 44,271,796 / 66,737,631 /
 *   98,138,478 of N=21..25, and the dfs totals of N=16 / 17 / 18 over its records are 14,772,512 / 95,815,104 /
 *   666,090,624): qmrv per record == dfs / queue on every record of N=17 and N=18 and on equal-spaced samples of
 *   N=21 (1,013), N=22 (1,026), N=23 (1,006), N=24 (1,011) and N=25 (100); every variant on all of N=17 and on
 *   the N=21 sample. rowscan over EVERY generated record of N=21 / 22 / 23 / 24 / 25: 15 / 15 / 16 / 17 / 18 rows,
 *   pos <= 19, no record whose static cover exceeds its rows. g++ -fsyntax-only with stub CUDA headers accepts
 *   the device path of every variant; the harness was run end to end against stand-ins for nvcc / cuobjdump /
 *   nvidia-smi / codon.
 *   NOT MEASURED: anything on the GPU. nvcc has not seen this file.
 *   GATES / CELLS (427_validate.sh, NQ_CRunner, A10G x 1, about 2 h):
 *     S0 static / S1 ptxas / S2-S8 every 426 kernel's SASS == 426's (HARD) / S9 qmrv SASS recorded per variant
 *     RS rowscan (CPU): every record of the N=21, N=22 and N=25 inputs has 2..18 rows and a static cover no
 *        larger than its rows (HARD; 423_rows_scan did N=25 only)
 *     Y2 CPU: qmrv == queue per record on slice C and slice T (HARD); every variant on 64 records (HARD)
 *     Q21 queue, N=21, direct (the anchor of this session; oracle, results.bin sha 1bfab090) (HARD)
 *     V*  each variant, N=21: oracle, per-record file == Q21's, folded results.bin sha 1bfab090 (HARD); time, power
 *     T   the two fastest variants on slice T: per record == CPU (HARD)
 *     B5  slice B5 (every fifth record of slice B, 61,440): queue, then the two fastest variants (and the 1280
 *         cell's variant if that won): per record == queue (HARD)
 *     DM  the fastest of those on slice B (307,200): total 6,910,807,391,840, results.bin sha c881e856 (HARD)
 *     Q22 / M22  N=22, queue and that variant: oracle, sha 9a6ca49e (HARD)
 *   PRE-REGISTERED and ADOPTION: see 427_validate.sh and 427_README_append.md.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 427_kernel_maxd16 427_kernel_maxd16.cu -lcuda
 *          (variants: add -DQMRV_K=6, -DQMRV_FORCED=0, -DQMRV_POPLOOP=0, -DQMRV_CKPT=1)
 *   CPU:   gcc -O2 -fopenmp -x c -o 427_cpu 427_kernel_maxd16.cu -lm
 *          NQ_LOGIC=qmrv ./427_cpu 25 <in> <out>        (out = one u64 per RECORD, as the default mode)
 *          NQ_LOGIC=rowscan ./427_cpu 25 <in> /dev/null  (the row / cover check, no search)
 *          gcc -O2 -DQMRV_STATS -x c ...                 (work counters; run with one thread)
 *
 * rev426 -- PRODUCTION: the -g path runs the queue search. This file is 425_kernel_maxd16.cu (r2) with this note
 *   added; the code region is byte-identical (sha c81c259f0ad72b76), so every kernel's SASS is 425's
 *   (queue 66d7b91957692186 / real 355; the five 419 instantiations unchanged). The change is in the .py:
 *   the dispatch table's env prefix gains NQ_LOGIC=queue.
 *   WHERE 425 ENDED (2026-11-20, OK=67 FAIL=0): queue correct per record on the GPU (slice T sha fe262a34), N=21
 *   and N=22 oracle + per-thread sha (1bfab090 / 9a6ca49e), slice B c881e856. Times: Q21 87,039.8 ms = 0.865 x the
 *   as-built layout-425 run and 0.889 x production (97,946, layout 403); Q22 761,678.8 ms = 0.861 x and 0.897 x
 *   (849,096); slice B 0.714 x 419's D960. All three pre-registered bands held; the tails are gone (N=21 / 22:
 *   0 s; slice B 145 s, the end of the queue).
 *   NOTE for N <= 24: the queue kernel always uses layout-425 frames (192 B), whatever [gpu-layout] prints; the
 *   layout line describes the dfs path only. Layout 403/423/424 queue kernels would be ~2.7 % faster still (not done).
 *   Gate: 426_validate.sh runs ./426Py_kernel_maxd16_final -g 21 23 (oracle per N, N=21 / 22 per-thread sha).
 *
 * rev425 -- A SHARED QUEUE for the refill search: NQ_LOGIC=queue runs process_queue_refill / kernel_queue_gpu.
 *   Unset (or NQ_LOGIC=dfs) is still 419 exactly; NQ_LOGIC=refill (424) and NQ_LOGIC=mrv (423) are kept as they were.
 *   WHERE 424 ENDED (2026-11-20): correct everywhere (OK=63 FAIL=0; R21 / R22 results.bin == the dfs runs at layout
 *   425, slice B sha c881e856), nvcc kept ONE loop (S8: 324@0x1b0, the record loop is gone), and the times were
 *   R21 / Z21 = 1.059, R22 / Z22 = 1.040, DR960 / D960 = 0.913 -> not adopted (N=21 must not get slower).
 *   WHAT THE POWER TRACES SHOW (5 s samples; "plateau" = at or above 90 % of the first half's median):
 *                 total     plateau   tail (70-130 W, the board nearly idle)
 *     Z22 dfs     884 s     795 s      80 s
 *     R22 refill  920 s     730 s     185 s      <- the bulk of the work is done 8 % sooner, then a long tail
 *     DR960       2,839 s   1,915 s   905 s      <- 32 % of the run is tail
 *   Refill works while every lane has a record. But the records a thread owns are fixed (tid, tid + stride, ...),
 *   the totals per thread differ, and the heaviest threads run on alone at the end. The as-built kernel hides this:
 *   its warps advance round by round, so all of them finish together. Claude's warp model assumed lanes stay
 *   busy to the end ("limit" column) and did not model the tail -- the second prediction error of this series.
 *   THE CHANGE: a thread that needs a record takes the NEXT UNCLAIMED one from a counter shared by the whole grid
 *   (atomicAdd). No thread owns a list any more, so no thread can be left with more than one record of extra work.
 *   The search is process_stream_refill's, statement for statement; only "idx += stride" became "idx = claim()".
 *   RESULTS: one u64 PER RECORD (rec_results[idx] = count x weight), not per thread -- which thread counts a record
 *   is no longer fixed. The host folds them into the usual per-thread sums at the launch stride (thread t = records
 *   t, t + stride, ...) and writes those as results.bin, so every earlier per-thread reference still applies
 *   (411 B1 at N=21, c881e856 on slice B). NQ_REC_OUT=<path> also writes the per-record file.
 *   Device memory: + 8 B per record (N=25: 785 MB), allocated after everything else and only in this mode.
 *   NOT MEASURED: anything on the GPU. Expectation from 424's measured plateaus: see 425_validate.sh.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 425_kernel_maxd16 425_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 425_cpu 425_kernel_maxd16.cu -lm
 *          NQ_LOGIC=queue ./425_cpu 25 <in> <out>     (out = one u64 per RECORD, as the default mode)
 *
 * rev424 -- LANE REFILL for the 419 search: NQ_LOGIC=refill runs process_stream_refill / kernel_refill_gpu.
 *   Unset (or NQ_LOGIC=dfs) is still 419 exactly; NQ_LOGIC=mrv is 423's trial search, kept as it was.
 *   WHERE 423 ENDED (2026-11-19): correct everywhere (slice B per-thread sha c881e856, slice T per record, the whole-
 *   input rows scan, N=21 B1 == 411 B1) but DM960 / D960 = 0.9407 -> not adopted. SASS: the row loop is 19
 *   instructions as estimated; board power fell 299 W -> 152 W: half the work, half the lanes working.
 *   THE WARP MODEL (423_warp_sim.c; segment lengths read off the SASS; 32 lanes stepped together) reproduces both
 *   measurements: lane utilisation of 419 <425> 34.8 % (ncu, 398-r2: 32.9 %) and mrv / dfs 0.951 (measured 0.941).
 *   It attributes the idle lanes of 419 to two things: (a) a lane that finishes its record waits for the warp's
 *   longest record -- the search loop is inside BSSY B4 (0x1390) .. BSYNC B4 (0x1aa0) -- and (b) lanes on different
 *   paths inside one iteration. (a) can be removed WITHOUT touching the search: see process_stream_refill.
 *   MODEL NUMBERS, 419 as built = 1.000 (slots a warp spends; real lane streams cut from the inputs):
 *     slice T, 2 warps x 4 rounds:  dfs + refill 0.867 (0.69 if every lane stays busy to the end);
 *                                   flat mrv + refill 0.747 (0.60) -- the second step, not this revision.
 *     slice B, 2 warps x 3 rounds:  see 424_README_append.md.
 *   NOT MEASURED: anything on the GPU. nvcc has not seen this function; whether it keeps one loop (no BSSY/BSYNC
 *   pair around the search any more) is exactly what S8 reads from the SASS.
 *   GATES / CELLS (424_validate.sh): kernel region sha == 419; five instantiations' SASS == the 419 binary's;
 *     mrv's SASS == the 423 binary's when that binary is present; CPU: refill per record == 419_ref_dfs on slices C
 *     and T, and per-thread sums at stride 32 == sums of the reference; GPU: N=21 refill results.bin == the dfs
 *     run at NQ_LAYOUT=425 in the same session (the anchor: same layout, same frame); N=25 slice B refill:
 *     total 6,910,807,391,840 and results.bin sha c881e856.
 *   PRE-REGISTERED: see 424_validate.sh. Adoption: every HARD and the N=25 slice-B ratio <= 0.95 with N=21 not
 *     slower than its anchor -> 425 moves the -g path (N=25 first) to the refill kernel, oracle-gated.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 424_kernel_maxd16 424_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 424_cpu 424_kernel_maxd16.cu -lm
 *          NQ_LOGIC=refill NQ_CPU_STRIDE=<threads> ./424_cpu 25 <in> <out>   (out = one u64 per THREAD)
 *
 * rev423 -- A SECOND SEARCH in the same binary: NQ_LOGIC=mrv runs process_one_task_mrv / kernel_mrv_gpu.
 *   Unset (or NQ_LOGIC=dfs) is 419 exactly: process_one_task, the template kernel and select_pack_layout are
 *   untouched (kernel region sha 3b67e26c, the five instantiations must keep 419's SASS -- gated against the
 *   419 binary). 422 is reserved for N=26; this is the logic trial agreed on 2026-11-18/19.
 *   WHY: N=25 took 202.3 h on one A10G (419-r3, 728,149,056 ms); N=26 extrapolates to ~2,000 GPU-hours and
 *   N=27 to ~21,000. The instruction-level axis is at its floor (403..411), so the search itself has to do
 *   less. CPU probe of 2026-11-18 (423_nq_prune_probe.c, 48 equal-spaced N=25 records, sums identical):
 *   92.5 % of the DFS steps lie inside subtrees with no solution; choosing the row dynamically ("fewest
 *   candidates first" + column cover + forced rows, rule 15) cut the steps 155.5e8 -> 40.3e8 and the CPU time
 *   by 1.61x on NQ_CRunner. A static row order, a smarter top only, and batch counting at the bottom did not.
 *   WHAT RUNS (see the comment above process_one_task_mrv):
 *     - per record, once: the schedule walk builds 18 row words = static candidates | pos << 27 (72 B local)
 *     - state = free columns (32) + two absolute diagonals (64 + 64) + alive rows (32), all in registers;
 *       cand(row) = rw & fcol & ~(lo32(dA >> pos) | hi32(dB << pos)), recomputed whenever needed
 *     - a node = ONE pass over its alive rows (candidates, union, seen-twice, fewest); a second pass only
 *       when a forced row exists. A child is evaluated from a tentative state and committed only if it lives.
 *     - frame = 16 bits (row, column index, no-sibling flag, pos): 18 x 2 = 36 B; pop clears four bits.
 *     Local memory 108 B (clang NVPTX + ptxas 12.9 on Claude's side: 112 B frame, 0 spill, 45 registers;
 *     the same route gives 192 / 184 / 168 / 160 / 160 for <425>..<402>) against <425>'s 192 B.
 *   DIFFERENCES FROM THE 11/18 PLAN, decided on work counters (6 records, CPU, results identical):
 *     - no switch to the in-order search for the last rows: with the tentative-child form it saves no row
 *       evaluations (15.03e8 vs 15.11e8) and adds 15 % children. MRV_SWITCH stays as a compile-time knob (0).
 *     - forced rows stay (MRV_FORCED=1): -16 % row evaluations, -18 % children.
 *   COUNTS ARE THE DFS's: a leaf (one row left) adds popcount(candidates); exact when no record's rows can
 *   use more distinct columns than there are rows -- 423_rows_scan checks every record (HARD).
 *   NOT MEASURED YET: anything on the GPU. nvcc has not seen this file (clang's CUDA front end accepted the
 *   whole file, host and device, with stub headers). Work model, 6 records: 15.1e8 row evaluations +
 *   2.86e8 children against 14.3e8 DFS steps -> about 0.5x the instructions if a row costs ~18 and a step ~55.
 *   GATES / CELLS (423_validate.sh, NQ_CRunner, A10G x 1):
 *     S0 static (kernel region sha == 419; .py 3/3; notes) / S1 ptxas (five as 419; mrv frame <= 128, spill 0)
 *     S2-S6 the five instantiations' SASS == the 419 binary's (HARD for replacing 419 on the -g path)
 *     S7 mrv SASS recorded (real, row-loop length) / SCAN 423_rows_scan over the whole N=25 input (HARD)
 *     Y2 CPU: mrv == 419_ref_dfs on slice C (1,024 equal-spaced) and slice T (1,024 mark-at-depth-16) (HARD);
 *        dfs == ref on 64 (HARD) / Y3 rc=3 (N=26, NQ_LOGIC=bad)
 *     B1 N=21 dfs: results.bin == 411 B1 (HARD) / TM mrv on slice T, one record per thread == CPU (HARD)
 *     DM960 mrv on slice B (307,200): total 6,910,807,391,840 and results.bin sha c881e856 == 419's D960 (HARD)
 *     M1280 mrv at MAX_BLOCKS 1280 (16 warps/SM x 32 x 112 B = 57 KB, inside L1; total HARD, time info)
 *   PRE-REGISTERED: P1 DM960 / 419's D960 (3,099,327 ms) in 0.40..0.65. Refuted: >= 0.90.
 *     ADOPTION (as agreed): all HARD and DM960 <= 0.50 x D960 -> 424 puts NQ_LOGIC=mrv on the -g path
 *     (N=21..25, each oracle-gated). Otherwise recorded and closed, 419 stays.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 423_kernel_maxd16 423_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 423_cpu 423_kernel_maxd16.cu -lm     (NQ_LOGIC=mrv ./423_cpu 25 <in> <out>)
 *
 * rev419 -- the N=25 count was WRONG (417-r3 run3, 2026-11-04 01:34: total 2,204,354,806,741,818
 *   against the oracle 2,207,893,435,808,352, -3,538,629,066,534 = -0.16 %, 202.2 h on one A10G).
 *   CAUSE: the per-depth schedule word. process_one_task packs one 4-bit nibble per depth (block
 *   code 3 bits + fc flag) into schedule_lo/schedule_hi = 64 bits = depths 0..15. required_maxd is
 *   the depth of the terminal action, so N = 24 (16) fills the word exactly and N = 25 (17: every one
 *   of the 98,138,478 records, filter histogram 17:98138478) needs a nibble for depth 16 that has no
 *   slot: `frame_nibble << 32` and `schedule64 >> 64` are undefined shifts. 417 enlarged the stack
 *   (PACK425_ANCESTOR 16) and forgot the schedule word -- the kernel is called maxd16 for this reason,
 *   and the .py's packed_schedule_words_for_maxd says "16 slots, depths 0..15". The CPU gate Y2e did
 *   not see it because 417_ref_dfs.c copied the same packing (x86 masks the shift count, both sides
 *   agreed on the same wrong value) and because Y2 compares CPU against CPU only.
 *   FIX (layout 425 only; <402>/<403>/<423>/<424> must keep their SASS -- gated):
 *     - the fc flag is already in future_check_mask (404-r3), so the word stores the 3-bit block code
 *       only, in the SAME schedule_hi:schedule_lo pair: `code << (depth * 3)` -- 21 depths in 64 bits
 *       (N = 25 needs 17, N = 26 18); the depth-10 field straddles the two words;
 *     - extraction `(schedule64 >> (cur_depth * 3)) & 7` (a *3 IMAD instead of the *4 shift: cost ~0);
 *     - the root fast path takes depth 0's fc flag from the mask (`future_check_mask & 1`).
 *     The non-425 statements are kept verbatim: the packing sits in the else of an `if constexpr`, the two
 *     extraction sites use constant conditionals that fold per instantiation (r1 used if-constexpr blocks
 *     and a new variable there, and that re-ordered <402>'s SASS -- the 403-r2 lesson again).
 *     - CPU harness: [SCHEDULE-WORD-OVERFLOW] abort when a schedule exceeds the word (depth > 15 for
 *       4-bit layouts, > 20 for 425) -- the check that would have stopped 417 at Y2e.
 *   The independent reference is rewritten (419_ref_dfs.c): block codes in a plain array, no packing.
 *   GATES: SASS <402>/<403>/<423>/<424> == 417; 419 CPU == 419_ref_dfs on (a) 1,024 equal-spaced N=25
 *   records, (b) 1,024 records whose depth-16 block code is non-zero (the affected class, selected by
 *   419_sched_scan); 417 CPU differs on (b); GPU per-record == CPU on (b) (one record per thread);
 *   full N=25 oracle in 419_r3_full25.sh. Production values N <= 24 unchanged.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 419_kernel_maxd16 419_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 419_cpu 419_kernel_maxd16.cu -lm
 *
 * rev418 -- NO CODE CHANGE (this header note only). The 417 runner, renamed and rebuilt, becomes
 *   the per-chunk worker of the split / multi-GPU run (418_r3_multigpu25.sh).
 *   WHERE 417 STANDS: adopted 2026-10-14 15:50 (all HARD: Y2e 417(425) == 417_ref_dfs on 1,024
 *   real N=25 records, SASS <402>/<403>/<423>/<424> = 415, <425> ae5129bc / loop 111 / 192 B;
 *   W1 D880/D960 = 1.0641 -> MB 960). Production: N=21 97,946 / N=22 849,096 / N=23 7,717,284 /
 *   N=24 73,112,528 ms. N=25: 417-r3 run1 (-g 5 25, 10/14 21:24) reproduced N=21..24 (N=24 +0.30%)
 *   and ran N=25 for 200.6 h, then the EC2 host failed (10/24 04:49, hardware degradation,
 *   retirement notice); the clock log shows the run in its tail (power 299 -> 87 W over the last
 *   10 h, SM clock at 1710), i.e. within ~1-2 h of finishing: N=25 takes ~202 h on one A10G.
 *   run2 (10/24 14:25) was lost the same way on 10/26 09:10; run3 started 10/26 15:20 after a
 *   stop/start moved the instance to a healthy host.
 *   WHY 418: a 9-day single run has no checkpoint. The kernel is one grid-stride launch -- thread t
 *   sums records t, t+stride, t+2*stride, ... (stride = BLOCK x MAX_BLOCKS = 30,720) -- so an input
 *   cut at multiples of the stride splits into chunks whose per-thread results ADD UP, elementwise,
 *   to the single run's results.bin (byte-identical). Nothing in this file has to change: the
 *   chunks are separate input files (418_split_sched.py), each run by this binary unchanged, and
 *   418_sum_results.py adds the results.bin files. Chunks give (a) a checkpoint every chunk, (b) N
 *   GPUs in parallel (g5.12xlarge: 4 x A10G, CUDA_VISIBLE_DEVICES per worker), (c) the input
 *   split N=26/27 will need anyway.
 *   GATES (418_validate.sh, on the 4-GPU instance): code region identical to 417 (removed=0
 *   added=0, kernel sha b8f82d27), all five SASS instantiations identical to 417 (HARD); every GPU
 *   alone reproduces N=21 (results.bin == 411 B1 1bfab090, HARD); N=21 and N=23 split into 4 / 8
 *   chunks over 4 GPUs: elementwise sum == the single run's results.bin (HARD), oracle (HARD);
 *   pre-registered: chunking overhead (sum of chunk kernel_ms over the single kernel_ms) x4
 *   +2..+7 %, x8 +4..+10 % (the tail of a chunk is relatively longer: the N=25 tail was ~5 % of
 *   202 h); wall-clock speedup on 4 GPUs >= 3.4x.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 418_kernel_maxd16 418_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 418_cpu 418_kernel_maxd16.cu -lm
 *
 * rev417 -- N=25 on layout 425: 16 ancestor frames (192 B), auto = 425 at N = 25.
 *   WHERE 416 STANDS: adopted 2026-10-14 (416_validate 11:40: all HARD; <402>/<403>/
 *   <423>/<424> SASS = 415; <425> bcbd388a / 452 / 111, 184 B; E425/E424 = 1.0292 on the
 *   N=24 slice B, results.bin byte-identical; Z2 (425 at N=21) +2.61%). 425 costs +2.9%
 *   at N=24 (loop +4: FLO, LOP3, SHF.L, SHF.R; 0.73% per instruction -- the top of rule
 *   17's range). Production values unchanged: N=21 97,946 / N=22 849,096 / N=23
 *   7,717,284 / N=24 73,112,528 ms.
 *   THIS REVISION (three constants, no new code path):
 *     PACK425_ANCESTOR 15 -> 16   N=25 needs required_maxd 17 (preset 7: N - 7 - 1, as
 *                                 21->14, 22->14(7), 23->15, 24->16; gated by the 417 filter's
 *                                 histogram and the CPU harness's overflow abort). 16 x 12 =
 *                                 192 B/thread; 12 blocks/SM = 73.7 KB (> L1 by 9.7 KB; 415's
 *                                 184 B x 12 = 70.7 KB still beat 11 blocks by 0.75%).
 *     auto: N = 25 -> 425         (N = 24 stays 424; <424> keeps its 15 frames and SASS)
 *     PACK425_MAXN 25             both main()s refuse N > 25; NQ_LAYOUT=424 at N = 25 rc=3.
 *   <425>'s SASS changes only through the frame size (stack offsets); its loop stays 111
 *   (stated). The plain-C POT_ANC becomes 16 for every layout (CPU harness only; the
 *   overflow check still uses LAYOUT_ANC).
 *   N = 25 input: preset_queens 7 (the .py's select_dynamic_preset_queens said 8 for
 *   N >= 25, which would mean ~1e9 records -- 26 GB sched, 135 GB of RSS for 394f; 7
 *   gives ~1e8 records, required_maxd 17). Oracle 2,207,893,435,808,352.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 417_kernel_maxd16 417_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 417_cpu 417_kernel_maxd16.cu -lm
 *
 * rev416 -- the N >= 25 frame, measured at N = 24: layout 425 recomputes avail on pop.
 *   WHERE 415 STANDS: adopted 2026-10-13 (415_r2 13:05 OK=60: Y2c real-data N=24 CPU
 *   equivalence 415(424) == 392 on 2,048 records; SASS <402>/<403>/<423> unchanged,
 *   <424> f60ecee7 / 447 / 107, 184 B). 415-r3 full N=24 (2026-10-13 12:55 -> 10-14
 *   09:15): 227,514,171,973,736 MATCH, kernel 73,112,528 ms = 20:18:32.5 (norm
 *   72,774,757 at sm_mean 1702.1, sm_min 1680, 70 C). Production: N=21 97,946 /
 *   N=22 849,096 / N=23 7,717,284 / N=24 73,112,528 ms, all on 415_kernel_maxd16.
 *   The 424 shape ends at N = 24 (3N-8 <= 64). 425 drops the avail field:
 *     avail at a frame is always "the frame's candidate set, above the last bit
 *     taken", and the candidate set is bm & ~(ld|rd|col) of that node (the host's
 *     free is built the same way; the j-mark only clears bit 0, which is below any
 *     taken bit). So the frame keeps the INDEX of the last taken bit (5 bits) and
 *     pop recomputes avail = ~(ld|rd|col) & (0xFFFFFFFE << idx) -- col carries ~bm
 *     (405), so no bm mask is needed. (415's note said "child col ^ parent col";
 *     that bit is NOT recoverable on pop, because the node being left can be
 *     several rows below the frame. The index is.)
 *   425 layout (fixed fields, exact for N <= 29; NQ_LAYOUT=425 only in this revision):
 *     word A (u64) = col[0..26] | idx << 27 | (ld >> 1) << 32     (27 + 5 + 32)
 *     word B (u32) = (rd & ~1) | ld[0]                            (403-r7 spelling)
 *     push: idx = bfind(bit) (FLO, 1); A.lo = (col & 0x7FFFFFF) | idx << 27 (SHL + LOP3);
 *           A.hi = ld >> 1 (SHR); B = lop3(rd, ld, 1, 0xD8).            [424: 5, 425: 6]
 *     pop:  colm = A.lo & 0x7FFFFFF; cur_col = colm | nbm2; depth = popc(colm) - base;
 *           cur_ld = lop3(A.hi << 1, B, 1, 0xD8); cur_rd = B;
 *           avail = lop3(ld, rd, col, 0x01) & (0xFFFFFFFE << (A.lo >> 27)).
 *           [424: avail = (A >> 22) & mask (2); 425: idx (1) + LOP3 + SHL + AND (3) -> +2]
 *     ld's dead bits (>= N-3) are stored and restored unmasked: every read of ld is
 *     after a left shift under col's constant bits, so they never reach a result.
 *   Expected cost (rule 22, pop +2 and push +1 at ~0.5% each): +1..2% at N = 24 on the
 *   same input, results.bin byte-identical to 424 (HARD). PACK425_ANCESTOR = 15 here
 *   (the N = 24 comparison must not change the frame count); N = 25 (417) needs the
 *   N = 25 input first (required_maxd 17 expected -> 16 frames, 192 B) and raises it.
 *   <402>/<403>/<423>/<424> keep 415's SASS (S2-S5, HARD; the 425 branch is a fifth
 *   `if constexpr` arm). auto stays 424 at N = 24; both main()s still refuse N > 24.
 *   Build: nvcc -O3 -arch=sm_86 -lineinfo -Xptxas -v -o 416_kernel_maxd16 416_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 416_cpu 416_kernel_maxd16.cu -lm
 *
 * rev415 -- N=24: a fourth 12-byte layout (424) with 15 ancestor frames (180 B).
 *   413's budget (col 21 + avail 21 + ld 22 + rd 30 = 94 for N=23) counted only
 *   ld bit N-1 as dead. Reading the kernel again: ld is only ever read AFTER a
 *   left shift -- cur_x = (ld<<1)|(rd>>1)|col, nld = (ld|bit)<<step, and the
 *   future check (nld<<1)|(nrd>>1)|ncol -- and col's bits N-2, N-1 are always 1
 *   (host: col |= ~small_mask; the DFS only ORs bits in) while col's bits >= N
 *   hold ~bm since 405. So cur_x's bits >= N-2 are decided by col alone, and ld
 *   bits N-3, N-2, N-1 are never read (they only move up). Live ld bits are
 *   0..N-4 = N-3 bits; rd keeps bits 1..30 (bit 0 dead, off-board bits move
 *   DOWN into the board; the host's highest rd bit is 2N-3-j-start <= 30 for
 *   j >= 2N-33-start, the raw rd is a u32 >> 1, bK = kt*n4 <= bit N-3).
 *   424 layout (N = 24 only, auto for N = 24):
 *     word A (u64) = col[0..21] | avail[0..21] << 22 | ld[1..20] << 44   (64 bits)
 *     word B (u32) = (rd & ~1) | ld[0]                                   (403-r7 spelling)
 *   This is 403's A word with the constant col bits restored on pop as in 423
 *   (nbm2) and avail masked to 22 bits: the same instruction shape as 403/423
 *   (one shift + one LOP3 per field), so <424>'s loop is expected at <423> + 0.
 *   General bound of this shape: 2(N-2) + (N-4) = 3N-8 <= 64 -> N <= 24. N >= 25
 *   needs avail recomputed on pop (see the 415 note in the .py) or 16-byte frames.
 *   Ancestor count: N=24 needs required_maxd = 16 (414's histogram: all
 *   66,737,631 records at depth 16), i.e. 15 frames -> 15 x 12 = 180 B of local
 *   per thread (12 blocks/SM = 69,120 B; 413 showed 960 still wins over 880 with
 *   176 B x 12 = 67,584 B > L1). <402>/<403>/<423> keep 408/413's SASS (S2-S4).
 *   Both main()s refuse N > 24 with rc=3; NQ_LAYOUT=423 is refused at N = 24.
 *
 * rev413 -- N=23: a third 12-byte layout (423) and a per-layout ancestor count.
 *   The 403 budget (col 22 + avail 22 + ld 21 + rd 31 = 96) does not hold N=23
 *   (23 + 23 + 22 + 31 = 99). Two invariants of build_soa_for_range() give the
 *   bits back:
 *     col bits N-2 and N-1 are ALWAYS 1: the host sets col |= ~small_mask
 *     (small_mask = (1 << (N-2)) - 1) before masking with board_mask, and col
 *     only ever grows (ncol = cur_col | bit). So col needs N-2 bits (<= 21).
 *     avail bits N-2 and N-1 are ALWAYS 0: free = bm & ~(ld|rd|col) and every
 *     later avail is nf = ~(.. | ncol) -- both exclude col's bits. So avail
 *     needs N-2 bits (<= 21).
 *     ld bit N-1 is dead (403), rd bit 0 is dead (403), and rd's highest live
 *     bit is 30: the only host term above the board is
 *     (1 << (N1-j)) << (N2-start), taken only when j >= 2N-33-start, i.e.
 *     bit 2N-3-j-start <= 30; the raw rd field is a u32 >> 1 (<= bit 30);
 *     bK = kt * n4 (<= bit N-3); and the DFS only shifts rd down.
 *   423 layout (N <= 23, auto for N = 23):
 *     word A (u64) = col[0..20] | avail[0..20] << 21 | ld[1..22] << 42  (64 bits)
 *     word B (u32) = (rd & ~1) | ld[0]                         (403-r7 spelling)
 *   pop: colm = A & 0x1FFFFF, cur_col = colm | nbm2 where nbm2 = ~bm | the two
 *   constant col bits (bm & ~(bm >> 2)); cur_avail = (A >> 21) & 0x1FFFFF;
 *   cur_ld = lop3(A >> 41, B, 1, 0xD8); cur_rd = B. Same instruction shape as
 *   403b (one shift and one LOP3 per field), so the hot loop is expected at
 *   <403> + 0..2 instructions.
 *   Ancestor count: N=23 needs required_maxd = 15 (389's bench_mode=34 on all
 *   44,271,796 records), i.e. at most 14 frames on the explicit stack. The 423
 *   instantiation uses PACK423_ANCESTOR = 14 -> 14 x 12 = 168 B of local per
 *   thread (12 blocks/SM = 64,512 B, just under the 65,536 B L1), where 15
 *   frames (180 B) would allow only 11 blocks/SM. The bound is gated: the
 *   413 filter records the depth histogram of every N=23 record and the
 *   harness refuses a max depth above PACK423_ANCESTOR + 1; the CPU harness
 *   aborts on overflow. The <402> and <403> instantiations keep
 *   MAXD14_ANCESTOR = 13 and must keep 408's SASS byte for byte (S2/S3).
 *   Host: N > 23 is refused (rc=3); NQ_LAYOUT=423 is accepted for any N <= 23
 *   (the 21-bit col/avail fields are exact for N < 23 as well, which is what
 *   lets the N=21 cells check 423 against 411's per-thread results).
 *   Build: nvcc -O3 -arch=sm_86 -o 413_kernel_maxd16 413_kernel_maxd16.cu -lcuda
 *   CPU:   gcc -O2 -fopenmp -x c -o 413_cpu 413_kernel_maxd16.cu -lm
 *
 * rev411 -- CONSOLIDATION: the kernel is 408's, byte for byte (code region diff 0/0,
 *   kernel sha ab483e70, SASS <402> 821302f2 / 446 / 109, <403> e940cb96 / 445 / 108).
 *   The file is renamed so the four-piece set (.cu / .py / .sh / README append) carries
 *   one number. The ONE change of this revision is in the .py: env_prefix drops
 *   NQ_EXTRA_CTX=1 (A/B 2026-10-06 13:58, 408_ab_extra_ctx.sh: A0 unset 97,913.1 /
 *   A1 =1 97,906.3 / A2 unset 97,908.6 ms, d = -0.005%, scatter 0.005% -> INERT as
 *   registered; the extra in-process context cost 256 MB of device memory for nothing).
 *   Every direct cell since 405 already ran with NQ_EXTRA_CTX unset.
 *
 *   WHERE 408 STANDS (production since 2026-10-06 11:08): N=21 98,025 ms (1:38.0),
 *   N=22 854,582 ms (14:14.6). Closed on 10/6 afternoon, all on this kernel:
 *     mark arm respelled with PRMT (409, P3 444/107): -1 instruction on an 8.9% arm,
 *       below the 0.1% resolution -> not taken, axis at its floor
 *     push without a branch region (Pu/Pu2): +63.2% (local stores 27% -> 61% of steps)
 *     top-of-stack frame in registers (410 C/Cc/Cr): hot-loop MOV 8 -> 19 (LDL.64/STL.64
 *       register pairs must stay aligned) -> not a candidate
 *     pop's cur_x in 3 stages instead of 5 (410_r2 X/X2): +0.38 / +0.48% (one more pop
 *       instruction, chain length was not the limiter) -> closed
 *   Same-SASS scatter 0.1-0.4% on 10/5-10/6 = SM clock 1695-1710 MHz under 70-74 C;
 *   harnesses now report norm_ms = kernel_ms * sm_mean / 1710.
 *
 * 411 GATES / CELLS (harness 411_validate.sh, ~20 min)
 *   S0 static: code region == 408's byte for byte; .py = 408Py with 3 executable lines
 *      changed (VERSION_TAG, REV_TAG, CRunnerEntry: path ./411_kernel_maxd14 and
 *      env_prefix "NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "); no NQ_EXTRA_CTX anywhere in the code
 *   S1 ptxas 160 B / 0 spill / regs <= 44 ; S2 / S3 SASS sha == 408 ; Y3 rc=3 x 2
 *   B0 408 N=21 direct (anchor) / B1 411 N=21 direct (results.bin == B0, HARD; same SASS)
 *   G21, G22 = ./411Py -g (production path): dispatch.log env_prefix without NQ_EXTRA_CTX
 *      (HARD), crunner log [gpu-ctx] extra_ctx=0 (HARD), oracle + layout=403 (HARD),
 *      G21 results.bin == B0 (HARD)
 *   R1 (no gain claimed): |G21_norm / B1_norm - 1| <= 0.3% and |G22_norm / 854,582 - 1| <= 0.5%
 *      (N=22 compared across sessions, so the wider band); free_mb on G21 >= 21,379 + 200
 *   ADOPT: all HARD + R1 -> 411 is production; N=21 = G21, N=22 = G22 of this run.
 *
 * rev408 -- T2: the mark arm reads one 64-bit per-CODE table.
 *     mt = MARK_T64 >> (block_code * 8);  step = mt & 3;  lo2 = (mt >> 2) & 3;
 *     kt = (mt >> 4) & 3;  nld = ((ld | bit) << step) | lo2;  nrd = ((rd | bit) >> step) | kt * n4
 *   instead of five "constant -> shift by block_code -> & 1" extractions and the
 *   two-select bK. byte(code) = (kn3 << 1 | kn4) << 4 | (addv | bL1 | bL2 << 1) << 2 | step,
 *   built from the six OP_* masks (408_compile_search.sh generator); bK = kn3*n3 + kn4*n4
 *   = (2*kn3 + kn4) * n4 because both hosts pass n3 = 1 << (N-3), n4 = 1 << (N-4).
 *   Code region vs 407: removed=11 added=5 (= generator T2). Nothing else is touched:
 *   nibble extraction, no-mark arm, nf LOP3s, cur_x, future check, j-mark (407 J),
 *   push / pop, layout selection, root fast path (still the OP_* spelling; it runs once per task).
 *
 * WHY: 407 RESULT (2026-10-05 17:58) -- ADOPTED. Hard gates passed (S2 <402> 999fdf33 /
 *   459 / 122, S3 <403> 7864364a / 458 / 121 == diagnostic D1; CPU equality x3; B1, B2
 *   results.bin == B0; X8 == 406's X7; 6 runs oracle + 1709-1710 MHz; G21, G22 layout=403).
 *     B0 406 N=21 (403)     100,591.9
 *     B1 407 N=21 (403)      99,230.2   B1/B0 0.9865 (-1.35%)   R1 held
 *     B2 407 N=21 l402       99,172.0   (B2/B1 0.9994)
 *     X8 407 N=22           868,716.5   vs 406 X7 0.9880 (-1.20%) R2 held
 *     G21  99,214.4   G22 868,287.1
 *   Production = 407: N=21 99,214 ms (1:39.2), N=22 868,287 ms (14:28.3).
 *
 *   STATIC READ of the 407 <403> hot loop (121; 2026-10-06, GPU zero). Remaining branch
 *   regions: mark/no-mark (mark arm 28 instr, 8.9% of steps; no-mark 6), push guard
 *   (10 + BSSY/BSYNC/BRA; push 26.9%, skipped 34.2%), the descent region (4 state MOVs
 *   remain: avail, col, rd, ld -- the push reads the parent after the child exists).
 *   15 of the mark arm's 28 are five copies of "MOV const -> SHF by block_code -> & 1".
 *   407's M replaced them by a per-DEPTH table built per task (arm 14) but took 55
 *   registers (the 14-step table loop unrolled). block_code is 3 bits: a per-CODE table
 *   is an immediate -- no precompute, no registers, nibble extraction stays shared.
 *
 *   408 SEARCH (10:16 / r2 10:22, base 407; 160 B / 0 spill / 37 regs; CPU equal x3).
 *   <403> real / loop / hot-loop MOV:
 *     0      458 / 121 / 14
 *     T1     447 / 110 /  9   two 32-bit tables (nibble + 2-bit)
 *     T2     445 / 108 /  8   one 64-bit table: mark arm 28 -> 14 (one SHF.R.U64 reads it);
 *                             5 constant MOVs and 1 negate MOV gone from the loop
 *     Pu     459 / 119 / 15   push without a branch region (frame written on every descent,
 *                             increment conditional): BSSY/BSYNC/BRA -1 each, but
 *                             `+= (avail != 0)` became IADD3 / @!P0 MOV / MOV -> MOV +1,
 *                             NOT a candidate by the rule. Pu2 (`+= min(avail, 1)`)
 *                             compiled to the same SASS byte for byte.
 *     T1+Pu  448 / 108, T2+Pu 446 / 106 (Pu inside -> not taken)
 *
 *   DIAGNOSTIC CELLS (408_diag, 10:28, N=21 layout 403; results.bin == D0 for all four,
 *   oracle, SM 1701-1710 MHz; reading registered, no direction asserted):
 *     D0 407     99,326.0   (+0.10% vs 407 B1 99,230.2, same SASS)
 *     D1 T2      98,393.0   -0.939%   CANDIDATE
 *     D2 T1      98,467.0   -0.865%   candidate (T2 minus 2 instr in the same arm; D1 < D2)
 *     D3 Pu     162,070.8   +63.17%   LOSES BY A MILE: writing the frame on every descent
 *                                     (2 STL on 61% of steps instead of 27%) costs 1.6x.
 *                                     Local-memory stores are not free; the push-guard
 *                                     axis is closed again, now with a number.
 *   Reading: T2's -0.94% is the same size as 407's M (-0.89%, 55 registers) -- the
 *   per-task precompute was never the source of M's gain; the arm length was. The
 *   per-code immediate gives the same arm at 37 registers. As registered, the next
 *   revision is ONE measured cell: T2.
 *
 * 408 GATES / CELLS (harness 408_validate.sh)
 *   S0 static: code region == generator(T2) applied to 407; gcc.
 *   S1 ptxas 160 B / 0 spill / regs <= 44 (search: 37 / 35)                      HARD
 *   S2 <402> sha 821302f2, real 446, loop 109                                     HARD
 *   S3 <403> sha e940cb96, real 445, loop 108 (== diagnostic D1)                  HARD
 *   Y2 CPU per-record equality vs 407 (N=22 auto, N=21 l402, N=21 auto)          HARD
 *   Y3 rc=3 x 2                                                                   HARD
 *   B0 407 N=21 auto (403)  anchor 99,230.2 / B1 408 (== B0 bytes) / B2 408 l402 (== B0)
 *   X9 408 N=22 direct (== 407's X8 bytes, HARD) / G21, G22 (408Py -g)
 *   R1 STATED  B1/B0 <= 0.992 (diag D1/D0 0.9906); <= 0.998 adoptable; refuted >= 0.9997
 *   R2 STATED  X9/X8 <= 0.993 (marked steps 8.1% at N=22 vs 8.9% at N=21, so a
 *              slightly smaller gain); <= 0.998 adoptable; refuted >= 0.9997
 *   R3 HARD G21, G22 oracle, layout=403.  R4 1710 +-2%.
 *   ADOPT: hard gates, identities, B1/B0 <= 0.998 AND X9/X8 <= 0.998, R3 -> 408 is
 *   production (N=21 = G21, N=22 = G22). If the two N disagree: NOT adopted, Suzuki decides.
 *   Expected: N=21 ~98,3xx ms (1:38.3), N=22 ~861,xxx ms (14:21).
 *
 * rev407 -- J: the j-mark without a branch region.
 *     jm = (child_jmark_mask >> cur_depth) & 1;  nf &= ~jm;
 *     if (nf == 0) continue;                      nld |= jm;
 *   instead of `if (jm) { nf &= ~1; if (nf == 0) continue; nld |= 1; }`.
 *   Same values on every path (jm = 0 leaves nf and nld alone, and nf was
 *   already non-zero). Code region vs 406: removed=6 added=4
 *   (= generator J of 407_compile_search.sh). Nothing else is touched.
 *
 * WHY: 406 RESULT (2026-10-05 15:18) -- ADOPTED. Hard gates passed (S2 <402>
 *   00a0d569 / 461 / 124, S3 <403> 1ee5dbe1 / 459 / 123 == diagnostic D1; CPU
 *   equality x3; B1, B2 results.bin == B0; X7 == 405's X6; 6 runs oracle +
 *   1710 MHz; G21, G22 layout=403).
 *     B0 405 N=21 (403)      106,926.0
 *     B1 406 N=21 (403)      100,612.1   B1/B0 0.9410 (-5.91%)   R1 held
 *     B2 406 N=21 l402       101,041.4   (+0.43% vs B1)
 *     X7 406 N=22            879,271.4   vs 405 X6 0.9387 (-6.13%) R2 held
 *     G21 100,714.1   G22 879,437.3
 *   Production = 406: N=21 100,714 ms (1:40.7), N=22 879,437 ms (14:39.4).
 *   Same-SASS scatter today is 0.04-0.1% (405 at 106,881 and 106,926; G21 vs
 *   B1 +0.10%): differences under 0.1% are read within one session only.
 *
 *   STATIC READ, 406 vs 405 (<403>, no mark; instr / control / MOV):
 *     descend+push  405 69 / 23 / 12    406 65 / 20 / 5
 *     dead end      405 29 / 11 / 4     406 28 / 11 / 0
 *   plus: 406 folded the future check into one branch. None of these counts
 *   explains -5.9%.
 *
 *   407 SEARCH (16:56, base 406; 160 B / 0 spill; CPU equality ok). <403>
 *   real / loop / registers:
 *     0   459 / 123 / 38
 *     J   458 / 121 / 37   BSSY, BSYNC, BREAK, BRA -1 each
 *     M   706 / 112 / 55   mark operands decoded once per task into per-depth
 *                          words (mark arm 28 -> 14); the table loop unrolled
 *     K   480 / 142 / 39   future check and cur_x shared through one nx:
 *                          18 register MOVs and 2 BREAKs came back
 *
 *   DIAGNOSTIC CELLS (407_diag, 17:38, N=21 layout 403; results.bin == D0 for
 *   all six, oracle, 1710 MHz; no direction asserted):
 *     D0 406    100,592.9
 *     D1 J       99,148.7   -1.436%   CANDIDATE
 *     D2 M       99,697.6   -0.890%   (55 registers)
 *     D3 K      109,830.0   +9.183%   LOSES
 *     D4 M2     102,030.3   +1.429%   LOSES (M filled inside the decode loop;
 *                                     473 / 112 / 39; not searched)
 *     D5 J+M2    99,772.6   -0.816%   (471 / 110 / 39; worse than J alone)
 *   Reading:
 *   - K answers the question the static read could not: with 406's nf path
 *     kept and only the MOVs / BREAKs put back, the kernel is 9.2% slower
 *     (slower than 405). 406's gain came from the MOV / control shape, not
 *     from the branch depth alone.
 *   - M and M2 have the same hot loop length (112) and the same mark arm, and
 *     differ by 2.3%. Loop length does not order them. The M family is not
 *     taken forward as it stands.
 *   - As registered, the next revision is ONE measured cell: J.
 *
 * 407 GATES / CELLS (harness 407_validate.sh)
 *   S0 static: code region == generator(J) applied to 406; gcc.
 *   S1 ptxas.  S2 HARD: <402> sha 999fdf33 / 459 / 122.
 *   S3 HARD: <403> sha 7864364a / 458 / 121 (both == the measured D1).
 *   Y2 HARD: CPU per-record equality vs 406 (N=22 auto, N=21 auto, N=21 l402).
 *   Y3 rc=3 cases.
 *   B0 406 N=21 auto (403)         anchor 100,612.1
 *   B1 407 N=21 auto (403)         results.bin == B0  HARD (info: D1 99,149)
 *   B2 407 N=21 NQ_LAYOUT=402      results.bin == B0  HARD; time is info
 *   X8 407 N=22 direct             results.bin == 406's X7  HARD
 *      (anchor 406 X7 879,271.4; RUN_X7=1 measures 406 in this session)
 *   G21, G22 ./407Py -g
 *   R1 STATED: B1/B0 <= 0.988 (D1/D0 was 0.9856). <= 0.998 adoptable.
 *      Refuted >= 0.9997.
 *   R2 STATED: X8/X7 <= 0.990. <= 0.998 adoptable. Refuted >= 0.9997.
 *      N=22 first measured here; assumed: the j-mark share is the same
 *      (profile: tested on 3.6% / 3.8% of steps at N=21 / N=22).
 *   R3 HARD: G21 and G22 oracle, layout=403.  R4: 1710 MHz.
 *   If N=21 and N=22 disagree: Suzuki decides; the harness reports NOT adopted.
 *   ADOPT (S0-S3, Y2, Y3, identities, B1/B0 <= 0.998, X8/X7 <= 0.998, R3):
 *   407 is production, N=21 = G21, N=22 = G22.
 *
 * rev406 -- H1: a carried cur_x = (ld << 1) | (rd >> 1) | col (col already
 *   holds ~bm). Shifts distribute over OR, so on a step WITHOUT a mark
 *     nf = ~(((ld|bit) << 1) | ((rd|bit) >> 1) | col | bit)
 *        = ~((cur_x | bit) | (bit << 1) | (bit >> 1))
 *   -- bit for bit the same nf, formed two stages after `bit` instead of
 *   three. The mark arm keeps nf = ~(nld | nrd | ncol). One shared nf == 0
 *   test. cur_x is rebuilt on every descent and every pop (and once before
 *   the loop). nld / nrd / ncol and everything after the test are untouched.
 *   Code region vs 405: removed=2 added=14 (= generator H1 of
 *   406_compile_search.sh).
 *
 * WHY: 405 RESULT (2026-10-05 14:03) -- ADOPTED. Hard gates passed (S2 <402>
 *   530de5ce / 465 / 131, S3 <403> 3fd01fac / 466 / 130 == diagnostic D2; CPU
 *   equality x3; B1, B2 results.bin == B0; X6 == 404-r3's X5; 6 runs oracle +
 *   1710 MHz; G21, G22 layout=403).
 *     B0 404_r3 N=21 (403)      107,324.5
 *     B1 405    N=21 (403)      106,881.6   B1/B0 0.9959 (-0.41%)  R1 held
 *     B2 405    N=21 l402       106,909.9   -0.93% vs 404-r3's B2 (loop +2!)
 *     X6 405    N=22            936,661.7   vs 404-r3 X5 0.99652 (-0.35%)
 *                               (R2's stated 0.9965 held only at 4 digits)
 *     G21 106,925.5   G22 935,956.1
 *   Production = 405: N=21 106,925 ms (1:46.9), N=22 935,956 ms (15:36.0).
 *   405 moved no instruction count; it moved the nf == 0 branch one stage
 *   earlier. So the next read was: what else stands before that branch?
 *
 *   STATIC READ of 405's <403> step (no mark):
 *     s1 -avail / s2 bit / s3 ld|bit, rd|bit, col|bit / s4 <<1, >>1 /
 *     s5 nf (LOP3 0x01) / s6 ISETP / s7 BRA
 *   s1-s2 cannot shrink (no one-instruction lowest-bit). s3+s4 can, with the
 *   carried cur_x above.
 *
 *   406 SEARCH (14:58, base 405; 160 B / 0 spill; CPU equality ok). <403>:
 *     0    466 real / loop 130 / 35 regs
 *     H1   459 / 123 / 38   ptxas dropped 16 register MOVs (nld / nrd / ncol
 *                           no longer need saving); pop +4
 *     H2   465 / 129 / 37   no-mark arm tests nf BEFORE forming nld / nrd
 *   My count prediction (H1: step +3) was wrong again, this time the other way.
 *
 *   PATH PROFILE (CPU counters, per 100 steps; stride sample of 4,096 records
 *   over the whole input, N=21 / N=22):
 *     dead (nf == 0) 23.0 / 22.4     future-check dead 15.0 / 15.5
 *     descend 61.1 / 61.1 (push 26.9 / 26.9)   pop 26.9 / 26.9
 *     mark step 8.9 / 8.1   jmark tested 3.6 / 3.8   terminal 0.8 / 0.8
 *   (The FIRST 4,096 records have mark step = 0 and jmark = 0: the head of
 *   the file is not representative. N=21 and N=22 have the same shape.)
 *   Instructions executed per path, no mark (hand count from the listings):
 *             dead  fc-dead  descend  descend+push  pop
 *     405      29     41       55        69          21
 *     H1       28     37       55        65          25
 *     H2       24     38       56        66          25
 *   Weighted by the first-records profile both were about -1.7%.
 *
 *   DIAGNOSTIC CELLS (406_diag, 15:02, N=21 layout 403; shas == search,
 *   results.bin == D0 == 405's B1, oracle, 1710 MHz). No direction asserted.
 *     D0 405   106,881.0
 *     D1 H1    100,590.6   -5.885%   CANDIDATE
 *     D2 H2    108,511.9   +1.526%   LOSES
 *   H1 and H2 execute about the same number of instructions and differ by
 *   7.4% in time. The executed count explains neither. What differs: H2 has
 *   two exits from the step (an extra BSSY region and BREAK+BRA pairs before
 *   the test); H1 has one. Consistent with the old ncu reading (rev316-318:
 *   branch-resolving stalls ~20%, dominated by BRA next to BSYNC) -- a
 *   hypothesis, not separated here.
 *
 * 406 GATES / CELLS (harness 406_validate.sh)
 *   S0 static: code region == generator(H1) applied to 405; gcc.
 *   S1 ptxas.  S2 HARD: <402> sha 00a0d569 / 461 / 124.
 *   S3 HARD: <403> sha 1ee5dbe1 / 459 / 123 (both == the measured D1).
 *   Y2 HARD: CPU per-record equality vs 405 (N=22 auto, N=21 auto, N=21 l402).
 *   Y3 rc=3 cases.
 *   B0 405 N=21 auto (403)         anchor 106,881.6
 *   B1 406 N=21 auto (403)         results.bin == B0  HARD (info: D1 100,591)
 *   B2 406 N=21 NQ_LAYOUT=402      results.bin == B0  HARD; time is info
 *   X7 406 N=22 direct             results.bin == 405's X6  HARD
 *      (anchor 405 X6 936,661.7; RUN_X6=1 measures 405 in this session)
 *   G21, G22 ./406Py -g
 *   R1 STATED: B1/B0 <= 0.945 (D1/D0 was 0.9411). <= 0.998 adoptable.
 *      Refuted >= 0.9997.
 *   R2 STATED: X7/X6 <= 0.950. <= 0.998 adoptable. Refuted >= 0.9997.
 *      N=22 is measured here for the first time; assumed: same path shape as
 *      N=21 (the profile says so), hence a similar ratio.
 *   R3 HARD: G21 and G22 oracle, layout=403.  R4: 1710 MHz.
 *   If N=21 and N=22 disagree: Suzuki decides; the harness reports NOT adopted.
 *   ADOPT (S0-S3, Y2, Y3, identities, B1/B0 <= 0.998, X7/X6 <= 0.998, R3):
 *   406 is production, N=21 = G21, N=22 = G22.
 *
 * rev405 -- F: cur_col carries the off-board bits as state (col | ~bm), so
 *   the step's nf = ~(nld | nrd | ncol) is ONE 3-input LOP3 (inline PTX
 *   lop3.b32 0x01; the plain C spelling under gcc). nf itself is bit for bit
 *   what it was (the off-board bits of col' clear it exactly as `bm &` did).
 *   Three consequences, all local to the stack sites:
 *     pop   cur_col = (field & mask) | ~bm; depth = popc(field & mask) - base
 *           (POPC reads the masked field, beside the OR, not behind it)
 *     push  col is masked to its field (PACK403_MASK / PACK402_MASK)
 *     depth_base = popc((root_col | ~bm) & field mask)
 *   The future check and the root fast path keep their `bm & ~(...)` (still
 *   correct, the mask is merely redundant there). Code region vs 404_r3:
 *   removed=10 added=15 (= generator Fa+Fm of 405_r2_compile_search.sh).
 *
 * WHY: static read of 404_r3's <403> hot loop (2026-10-05). No two-stage test
 *   like C's is left in the main loop. But nf took THREE instructions:
 *     LOP3 0xfe (nld|nrd|ncol) / LOP3 0x33 (NOT) / LOP3 0xc0 (& bm, P0)
 *   ptxas folds the NOT in the future check (0x0c) but not here, and these
 *   sit on the loop-carried chain avail -> bit -> nld/nrd -> nf -> avail.
 *
 *   TWO COMPILE SEARCHES (12:54, 13:14; base 404_r3; CPU equality ok for
 *   all; 160 B / 0 spill for all). <403> real / loop (control 464 / 130):
 *     Pa, Pb     two stack pointers            482,484 / 133  ptxas keeps a
 *                64-bit copy of the compared pointer (IADD3+IMAD.X, 2 ISETP)
 *     Pa+Ta      + 32-bit empty test           480 / 130  three 32-bit
 *                pointers (compare copy, A, B): IADD3 x3 replaces
 *                IMAD x2 + IADD3. No gain in count.
 *     E1, E2     nf's NOT+AND as inline lop3   464 / 130  fused, but the
 *                asm has no predicate output: + ISETP
 *     Fa         this form, popc(cur_col)      469 / 130  step -1, pop +1
 *                (OR of ~bm in FRONT of POPC)
 *     Fc         Fa in plain C                 470 / 131  ptxas does not fuse
 *     Fa+Fm      this revision                 466 / 130  step -1, pop +1,
 *                POPC beside the OR
 *   NO variant shortens the loop. My three count predictions (P -1/-1, E -1,
 *   F -2) were all wrong: I had not allowed for the added ISETP nor for the
 *   pointer copy. "Two pointers save one each" (404-r3's outlook) is closed.
 *
 *   DIAGNOSTIC CELLS (405_diag, 13:25, N=21 layout 403, one variable each;
 *   SASS shas == the searches', results.bin == D0, oracle, 1710 MHz). No
 *   direction was asserted (count unchanged, only the chains move); the
 *   reading was fixed in advance: <= 0.998 candidate, >= 1.002 loses.
 *     D0 404_r3   107,369.9   (+0.04% vs 404-r3 B1 107,325.0)
 *     D1 E1       107,334.7   -0.033%   no effect: nf's value one stage
 *                                       earlier, branch at the same depth
 *     D2 Fa+Fm    106,883.9   -0.453%   CANDIDATE: branch one stage earlier,
 *                                       value two, step -1 / pop +1
 *     D3 Pa+Ta    108,246.1   +0.816%   LOSES with the same count
 *   Reading (hypotheses, not separated): E1 vs Fa+Fm says the time follows
 *   the nf == 0 BRANCH, not nf's value. D3 says three IADD3 are not three
 *   "IMAD, IMAD, IADD3" -- the count is not the cost when the kinds change.
 *
 * 405 GATES / CELLS (harness 405_validate.sh)
 *   S0 static: code region == generator(Fa+Fm) applied to 404_r3 (10/15); gcc.
 *   S1 ptxas.  S2 HARD: <402> sha 530de5ce / 465 / 131.
 *   S3 HARD: <403> sha 3fd01fac / 466 / 130 (both == the measured D2).
 *   Y2 HARD: CPU per-record equality vs 404_r3 (N=22 auto, N=21 auto,
 *      N=21 l402).  Y3 rc=3 cases.
 *   B0 404_r3 N=21 auto (403)      anchor 107,325.0
 *   B1 405    N=21 auto (403)      results.bin == B0  HARD (info: D2 106,884)
 *   B2 405    N=21 NQ_LAYOUT=402   results.bin == B0  HARD; time is info
 *      (<402> loop is 131, +2 vs 404_r3's 129: 402 may well be slower)
 *   X6 405    N=22 direct          results.bin == 404-r3's X5  HARD
 *      (anchor 404-r3 X5 939,931.7; RUN_X5=1 measures 404_r3 in this session)
 *   G21, G22 ./405Py -g
 *   R1 STATED: B1/B0 <= 0.9965 (D2/D0 was 0.9955). <= 0.998 adoptable.
 *      Refuted >= 0.9997.
 *   R2 STATED: X6/X5 <= 0.9965. <= 0.998 adoptable. Refuted >= 0.9997.
 *      N=22 is measured here for the first time.
 *   R3 HARD: G21 and G22 oracle, layout=403.  R4: 1710 MHz.
 *   If N=21 and N=22 disagree (one adoptable, one not): Suzuki decides; the
 *   harness reports NOT adopted.
 *   ADOPT (S0-S3, Y2, Y3, identities, B1/B0 <= 0.998, X6/X5 <= 0.998, R3):
 *   405 is production, N=21 = G21, N=22 = G22.
 *
 * rev404-r3 -- C: the future check reads the depth bit of future_check_mask
 *   directly, ((future_check_mask >> cur_depth) & 1u), instead of the
 *   schedule nibble's flag guarded by future_check_mask != 0. Two lines of
 *   the main loop (code-region diff vs 404_r2: removed=2 added=2). The root
 *   fast path is untouched. Kernel = the searched/measured diagnostic d5.
 *   PRECEDENT: rev242 tried this form under the Codon JIT and lost 1.3%
 *   (one 7-minute run, no SASS). Here it was first measured as a diagnostic
 *   cell, twice, under both layouts, with per-thread byte identity.
 *
 * WHY: 404-r2 RESULT (2026-10-02 11:22) -- ADOPTED. Hard gates passed (SASS
 *   == 404: <402> dd619aaf, <403> 6a17e634; d5 shas; CPU equality x3; A1, A2,
 *   C2, C3 results.bin == A0; 6 runs oracle + 1710 MHz; G21 layout=403).
 *     A0 404     auto (402)     108,961.0
 *     A1 404_r2  auto (403)     108,166.0   A1/A0 0.9927 (-0.73%)   Q1 held
 *     A2 404_r2  NQ_LAYOUT=402  108,961.5   +0.0005% vs A0          Q2 held
 *     C2 d5      layout 402     107,960.4   C2/A0 0.9908 (-0.92%; 404 L5 again)
 *     C3 d5      layout 403     107,324.0   C3/A1 0.9922 (-0.78%)
 *     G21 108,122.3 (-0.04% vs A1)                                  Q3 held
 *   Production = 404_r2: N=21 108,122 ms (1:48.1, -1.20% vs 402-r5's
 *   109,437), N=22 945,753 ms unchanged (same SASS as 404).
 *   C3 is this revision's kernel under the production layout: N=21 should
 *   land at ~107,32x.
 *
 * 404-r3 GATES / CELLS (harness 404_r3_validate.sh)
 *   S0 static: code region == generator(C) applied to 404_r2 (2/2); gcc.
 *   S1 ptxas.  S2 HARD: <402> sha ab5608e9 / 462 / 129.
 *   S3 HARD: <403> sha 7c67c3aa / 464 / 130 (both == the measured d5).
 *   Y2 HARD: CPU per-record equality vs 404_r2 (N=22 auto, N=21 l403 = auto,
 *      N=21 l402).  Y3 rc=3 cases.
 *   B0 404_r2 N=21 auto (403)      anchor 108,166
 *   B1 404_r3 N=21 auto (403)      results.bin == B0  HARD
 *   B2 404_r3 N=21 NQ_LAYOUT=402   results.bin == B0  HARD (info: 107,960)
 *   X5 404_r3 N=22 direct          results.bin == 404's X4  HARD
 *      (anchor 404 X4 946,599; RUN_X4=1 measures 404_r2 in the same session)
 *   G21, G22 ./404_r3Py -g
 *   R1 STATED: B1/B0 <= 0.994 (C3/A1 was 0.9922). <= 0.998 adoptable.
 *      Refuted >= 0.9997.
 *   R2 STATED: X5/X4 <= 0.994. <= 0.998 adoptable. Refuted >= 0.9997.
 *   R3 HARD: G21 and G22 oracle, layout=403.  R4: 1710 MHz.
 *   If N=21 and N=22 disagree (one adoptable, one not): Suzuki decides; the
 *   harness reports NOT adopted.
 *   ADOPT (S0-S3, Y2, Y3, identities, B1/B0 <= 0.998, X5/X4 <= 0.998, R3):
 *   404_r3 is production, N=21 = G21, N=22 = G22.
 *
 * rev404-r2 -- host-side only: NQ_LAYOUT=auto now selects the 403 layout at
 *   every N (it was 402 for N <= 21, 403 for N = 22). One executable line in
 *   select_pack_layout(); process_one_task() and both kernel instantiations
 *   are untouched, so <402> and <403> keep 404's SASS. NQ_LAYOUT=402 still
 *   runs the 402 layout for N <= 21.
 *
 * WHY: 404 RESULT (2026-10-02 10:13) -- ADOPTED (A+B). All hard gates passed
 *   (S2 <402> sha dd619aaf / 463 / 130, S3 <403> sha 6a17e634 / 465 / 131,
 *   diagnostic shas, CPU equality x3, L1/L3/L5 results.bin == L0, Z4 == Z7,
 *   X4 == 403-r7's X7, 9 runs oracle + 1710 MHz, 160 B / 38 registers).
 *     L0 403_r7  N=21 l402  109,458.1
 *     L1 A                  108,911.0   L1/L0 0.9950  (-0.50%)
 *     L3 404 = A+B          108,960.4   L3/L1 1.0005  (+0.05%: B gains nothing)
 *     L5 A+B+C (diag)       107,959.3   L5/L3 0.9908  (-0.92%)
 *     Z7 403_r7  N=21 l403  110,298.5
 *     Z4 404     N=21 l403  108,123.2   Z4/Z7 0.9803  (-1.97%)
 *     X4 404     N=22       946,599.4   vs r7 X7 0.9770 (-2.31%)
 *     G21 108,961.8 (-0.43% vs 109,437)   G22 945,753.1 (-2.32% vs 968,206)
 *   PB was refuted to the letter (L3/L1 >= 1.000) while the adoption rule
 *   held; the registration had not foreseen B depending on the layout.
 *   Suzuki decided: adopt 404. Production = 404: N=21 108,962 ms, N=22
 *   945,753 ms (15:46).
 *   Reading: B (popc depth) is worth nothing under 402 and the full ~-1.5%
 *   under 403. After a pop, 402 delivers col at 2 ops (so depth at 4), 403
 *   delivers col at 1 op (depth at 3). Hypothesis, supported by Z4 < L3:
 *   with 404 the 403 layout is FASTER than 402 at N=21 (108,123 vs 108,960,
 *   -0.77%); through 403-r7 it was 0.8% slower.
 *   C (future check from the depth bit) gave -0.92% under 402 although the
 *   search showed one instruction; my call to leave it out was wrong. It is
 *   measured again here under both layouts (diagnostic) and is the next
 *   candidate.
 *
 * 404-r2 GATES / CELLS (harness 404_r2_validate.sh)
 *   S0 static: code region differs from 404 by that one line (1/1); gcc.
 *   S1 ptxas.  S2/S3 HARD: <402> sha dd619aaf, <403> sha 6a17e634 (== 404).
 *   SD diagnostic d5 = generator(C) on 404: <402> ab5608e9, <403> 7c67c3aa.
 *   Y2 HARD: CPU per-record equality vs 404 (N=22 auto, N=21 l403, N=21 auto
 *      -- auto is 402 in 404 and 403 here; the results must not move).  Y3.
 *   N=21 direct, same session (2 min each):
 *     A0 404     auto (402)        anchor 404 L3 108,960
 *     A1 404_r2  auto (403)        results.bin == A0  HARD
 *     A2 404_r2  NQ_LAYOUT=402     results.bin == A0  HARD
 *     C2 d5      NQ_LAYOUT=402     diagnostic (404 L5 107,959)
 *     C3 d5      NQ_LAYOUT=403     diagnostic (new)
 *   G21 ./404_r2Py -g 21 21;  G22 only with RUN_G22=1 (same SASS as 404).
 *   Q1 STATED: A1/A0 <= 0.994 (404: Z4/L3 = 0.9923). Refuted >= 0.9997.
 *   Q2 STATED: |A2 - A0| <= 0.05% (same SASS).
 *   Q3 HARD: G21 oracle, layout=403.  STATED: |G21 - A1| <= 0.15%.
 *   QC: C2/A0 and C3/A1, information only.  Q4: 1710 MHz.
 *   ADOPT (S0-S3, Y2, Y3, identities, A1/A0 <= 0.998, Q3): 404_r2 is
 *   production, N=21 = G21, N=22 unchanged (945,753; same SASS).
 *
 * rev404 -- two bookkeeping removals in the DFS loop (both layouts):
 *   A  save_sp is dropped. It was always equal to stack_ptr (both start at 0
 *      and move together at the root push, the main push and the pop); the
 *      duplicate dates from 402, which added stack_ptr for the two-array
 *      frame and kept save_sp. The pop's empty test is now stack_ptr == 0.
 *   B  the 4-bit depth LIFO (stack_depth) is dropped. Every step adds exactly
 *      one bit to col (bit comes out of avail = bm & ~(ld|rd|col)), so
 *      cur_depth == popc(cur_col) - popc(root_col) at all times; the pop
 *      recomputes it (POPC + subtract) instead of popping it.
 *   Code-region diff vs 403_r7 (comment-stripped): removed=11 added=4.
 *   Nothing else changes: packing, push guard, schedule decode, future check.
 *
 * WHY (static read of the <402> loop + 404 compile search, 2026-10-02, GPU 0)
 *   <402> hot loop 140: push 16 = pack 4, depth LIFO 3, save_sp 1, stack_ptr
 *   1, addresses 2, stores 2, MOV 2, BRA 1; pop 17 = unpack 5, depth LIFO 3,
 *   save_sp 1, stack_ptr 1, addresses 2, loads 2, branch 3. Less than half
 *   of the push/pop is the board itself.
 *   Search (real instructions / loop / push / pop / rest of loop, <402>):
 *     d0 as is      482 / 140 / 16 / 17 / 107   (<402> == 402_r5: control OK)
 *     d1 A          479 / 138 / 15 / 16 / 107   only the two IADD3 are gone
 *     d2 B          473 / 132 / 13 / 16 / 103
 *     d3 A+B        463 / 130 / 12 / 15 / 103   sha dd619aaf  <- this file
 *     d4 C          479 / 137 / 16 / 17 / 104   (C = future check from the
 *     d5 A+B+C      462 / 129 / 12 / 15 / 102    depth bit; rev242's form)
 *   <403>: d0 483 / 141, d3 465 / 131 (sha 6a17e634). Frame 160 B in all;
 *   registers 40 -> 38 in d3. CPU per-record equality vs d0 held for every
 *   variant (N=21 auto, N=21 layout 403, N=22 auto, 1,024 real records each).
 *   B also removed 4 instructions OUTSIDE push/pop: the two depth save MOVs
 *   at the top of a step and the re-materialised nibble extraction before
 *   the future check (SHL + SHF.R.U64, the 395a leftover). With that gone C
 *   adds one instruction only, against rev242's -1.3% precedent: C is NOT
 *   in this file; the harness measures it as a diagnostic cell (L5).
 *   COST TO WATCH: after a pop, cur_depth now sits 4 dependent ops behind
 *   the loads (col 2 -> POPC -> subtract) instead of 1. 403-r6/r7 put one
 *   chain level at ~0.3% and one push/pop instruction at ~0.4%.
 *   <402> no longer equals 402_r5's SASS. N=21 is guarded from here on by
 *   per-thread byte identity against 403_r7 and the oracle.
 *
 * 403-r7 RESULT (2026-10-01) -- ADOPTED. S2 <402> == 402_r5, S3 <403> sha
 *   db7e0ec2 / real 483 / loop 141, X7 results.bin == r6's X6, oracle and
 *   1710 MHz on all 4 runs. Z7/Z6 = 0.9922 (110,339.0 vs 111,203.2), X7 vs
 *   r6 X6 = 0.9917 (968,931.6 vs 977,058.5), G22 968,205.9. Production =
 *   403_r7: N=21 109,4xx unchanged, N=22 968,206 ms (16:08). Two push
 *   instructions for -0.78..-0.83% = ~0.4% each, the same as r5; r6's 0.71%
 *   reads as ~0.4% (count) + ~0.3% (one level off the ld chain).
 *
 * 404 GATES / CELLS (harness 404_validate.sh)
 *   S0 static: code region == generator(A+B) applied to 403_r7; save_sp and
 *      stack_depth gone; 402/403 pack statements identical to 403_r7; gcc.
 *   S1 ptxas 160 B / 0 spill / regs <= 44.
 *   S2 HARD: <402> sha dd619aaf, real 463, loop 130 (the searched d3).
 *   S3 HARD: <403> sha 6a17e634, real 465, loop 131.
 *   Y2 HARD: CPU per-record equality vs 403_r7 (N=22 auto, N=21 l403, N=21
 *      auto).  Y3 rc=3 cases.
 *   N=21 ladder, direct, layout 402, same session (2 min each):
 *     L0 403_r7 | L1 d1 (A) | L3 404 (A+B) | L5 d5 (A+B+C, diagnostic)
 *     L1/L3/L5 results.bin == L0 (HARD). d1 and d5 are built by the harness
 *     from 403_r7 with the search's generator and checked by SASS sha.
 *   Z7 / Z4  N=21 NQ_LAYOUT=403, 403_r7 vs 404; Z4 results.bin == Z7 (HARD)
 *   X4       N=22 direct, 404; results.bin == 403-r7's X7 (HARD)
 *   G21, G22 ./404Py -g (production path)
 *   PA STATED: L1/L0 <= 0.994 (2 push/pop instructions at ~0.4%).
 *   PB STATED: L3/L1 <= 0.980. <= 0.998: real, chain cost visible.
 *      >= 1.000: B loses -> 404-r2 ships d1 only.
 *   PX STATED: X4 vs r7 X7 <= 0.985.  PC: L5/L3, information only.
 *   P3 HARD: G21 oracle layout=402, G22 oracle layout=403.  P4: 1710 MHz.
 *   ADOPT (S0-S3, Y2, Y3, identities, L3/L0 <= 0.998, X4/X7 <= 0.998, P3):
 *   404 is production for N <= 22; N=21 = G21, N=22 = G22.
 *
 * rev403-r7 -- push side of the 403b layout: 7 packing instructions -> 5.
 *   Code-region diff vs 403_r6 (comment-stripped): removed=6 added=18, the
 *   three push lines of the 403 branch at both push sites (main and root):
 *     A: ((uint64_t)(cur_ld >> 1) << 44)  ->  ((uint64_t)((cur_ld << 11) &
 *        0xFFFFF000u) << 32)   (same value; SHF+SHL+OR -> SHL + masked-OR)
 *     B: (cur_rd & ~1u) | (cur_ld & 1u)   ->  inline PTX lop3.b32 0xD8
 *        (#ifdef __CUDACC__; #else the C spelling for the gcc CPU harness)
 *   Pop and the 402 branches are untouched.
 *
 * WHY (static read of the 403-r6 SASS, 2026-10-01, GPU time zero)
 *   CORRECTION: "496 instructions in both <402> and <403>" counted the tail
 *   alignment NOPs (the function is padded to 128 B). Real instructions /
 *   hot loop: <402> 482 / 140; original 403 489 / 145; 403_r5 488 / 144;
 *   403_r6 487 / 143. So r5 removed ONE loop instruction (not eight) for
 *   -0.40%, r6 one more for -0.71%, and 3 remain for +1.6% at N=21: one
 *   loop instruction on the push/pop path ~ 0.4-0.7%.
 *   Register-normalised, the loop bodies of <402> and <403> r6 agree section
 *   by section (53/53, 40/40, solution count 10/10, pop 17/17; only
 *   reorderings). The whole +3 is the push (16 vs 19): B takes 2 LOP3
 *   (402: 0) and (ld >> 1) << 44 takes SHF + SHL (402: the mask fuses).
 *   "The rest is the schedule" (403-r5 note below) was an artifact of the
 *   padded count. "Chain depth matters" (403-r6 reading) is back on hold:
 *   r6 shortened the chain AND removed an instruction. The push feeds no
 *   loop-carried value, so r7 changes the instruction count only.
 *
 * 403-r7 COMPILE SEARCH (2026-10-01 16:33, GPU time zero; six variants)
 *   w0 as is              487 / 143 / push 19  sha a8c1fffa (control OK)
 *   w1 B asm              485 / 142 / 18
 *   w2 A C 32-bit         485 / 142 / 18
 *   w3 w1 + w2            483 / 141 / 17       sha db7e0ec2  <- this file
 *   w4 w1 + A asm 0xF8    483 / 142 / 18       (ptxas split the WIDE)
 *   w5 w1 + A C 64-bit    483 / 141 / 17       sha db7e0ec2 (== w3)
 *   All: <402> identical to 402_r5, frame 160, 40 registers. w3 vs w0
 *   differs only in the push (and a reordering inside the mark block).
 *   <403> is now <402> + 1 (the one select for B, the layout's floor).
 *
 * 403-r6 RESULT (2026-09-30) -- ADOPTED. All hard gates passed (S2 <402>
 *   sha 76aabe60, S3 <403> sha a8c1fffa, CPU equality x3, X6 results.bin ==
 *   X5, 5 runs oracle + 1710 MHz). Z6/Z5 = 0.9929 (111,208.1 vs 112,001.0),
 *   X6/X5 = 0.9932 (977,058.5 vs 983,771.6), G22 976,391.2. Production =
 *   403_r6 (N=21 109,4xx unchanged, N=22 976,391 ms = 16:16).
 *
 * 403-r7 GATES / CELLS (harness 403_r7_validate.sh)
 *   S0 static: r7 statements present (2 sites), 402 statements == 403_r6,
 *      fingerprint removed=6 added=18, kernel sha, gcc builds.
 *   S1 ptxas 160 B / 0 spill / regs <= 44.  S2 HARD: <402> == 402_r5.
 *   S3 HARD: <403> SASS sha == db7e0ec2 (the searched w3), real 483, loop 141.
 *   Y2 HARD: CPU per-record equality vs 403_r6 (N=22 auto, N=21 l403, N=21
 *      auto). The CPU side runs the new C spelling of A; B's asm is checked
 *      by the GPU side (X7 byte identity + oracle).  Y3 rc=3 cases.
 *   Z6 / Z7  N=21 NQ_LAYOUT=403 direct, 403_r6 vs 403_r7 (same session)
 *   X6 / X7  N=22 direct, 403_r6 vs 403_r7; X7 results.bin == X6 (HARD)
 *   G22      ./403_r7Py -g 22 22 (production path)
 *   P1 STATED: X7/X6 <= 0.992 (2 loop instructions at 0.4-0.7% each).
 *      <= 0.998: real but smaller than the per-instruction rate (then part of
 *      r6's gain was chain depth). Refuted: >= 0.9997. Between: grey.
 *   P2 STATED: Z7/Z6 <= 0.992; same bands.
 *   P3 HARD: G22 oracle, layout=403.  P4: 1710 MHz.
 *   ADOPT (S0-S3, Y2, Y3, X7 identity, X7/X6 <= 0.998, P3): 403_r7 is
 *   production, N=22 = G22, N=21 unchanged. Grey: Suzuki decides.
 *
 * rev403-r6 -- pop-side ld of the 403b layout pinned to ONE LOP3 (inline PTX).
 *   Code-region diff vs 403_r5: the one pop line becomes a 9-line block
 *   (a43 temp; #ifdef __CUDACC__ asm lop3.b32 0xD8 / #else the C spelling
 *   for the gcc CPU harness). Nothing else changes; 402 branches untouched.
 *
 * WHY (403-r6 compile search, 2026-09-30, GPU time zero): 403_r5's <403>
 *   pop reconstructs ld as SHF.R.U32.HI (hi >> 11) -> LOP3 & 0x1ffffe ->
 *   LOP3 | (B & 1): 3 dependent ops, one more than cur_avail (2), so ld
 *   became the longest chain out of the pop (402: 1 op). Six C spellings of
 *   the same expression (& ~1u, ^-select, explicit 0xfffffffe, shift-back,
 *   64-bit select, mask variable) all compiled to byte-identical SASS
 *   (496, sha fd6f41b2): the front end canonicalizes them and ptxas never
 *   fuses the two LOP3s. The inline-PTX variant compiled to a single
 *   LOP3.LUT ... 0xb8 (496 total with one more alignment NOP; sha a8c1fffa),
 *   everything else in the kernel identical modulo branch addresses.
 *   Result: pop = 5 ops (col 1, avail 2, ld 2, rd 0) -- the 402 shape.
 *
 * 403-r5 RESULT (2026-09-30) -- ADOPTED via 403-r5b. All hard gates passed
 *   (<402> == 402_r5; <403> 504 -> 496; CPU equality x3; X1 results.bin ==
 *   X0). Z5/Z3 = 0.9959, X1/X0 = 0.9956, G22 983,142 / G22r 983,164
 *   (+0.0023%). Production N=22 = 983,153 ms (16:23), N=21 unchanged. The
 *   instruction count explains only ~15% of the 403 penalty at N=21
 *   (112,001 vs 109,4xx with equal counts); the rest is schedule/chains.
 *
 * 403-r6 GATES / CELLS (harness 403_r6_validate.sh)
 *   S0 static: pop block present, 402 statements == 403_r5, fingerprint
 *      removed=1 added=7 vs 403_r5 code region; gcc builds.
 *   S1 ptxas 160 B / 0 spill / regs <= 44.  S2 HARD: <402> == 402_r5.
 *   S3 HARD: <403> SASS sha == a8c1fffa (the searched v5 binary), 496.
 *   Y2 HARD: CPU per-record equality vs 403_r5 (N=22 auto, N=21 l403,
 *      N=21 auto).  Y3 rc=3 cases.
 *   Z5 / Z6  N=21 NQ_LAYOUT=403 direct, 403_r5 vs 403_r6 (same session)
 *   X5 / X6  N=22 direct, 403_r5 vs 403_r6; X6 results.bin == X5 (HARD)
 *   G22      ./403_r6Py -g 22 22 (production path)
 *   P1 STATED: X6/X5 <= 0.998 (one op off the longest pop chain).
 *      Refuted: >= 0.9997 (|diff| within 10x the N=22 floor). Between: grey.
 *   P2 STATED: Z6/Z5 <= 0.998; refuted >= 0.9997.
 *   P3 HARD: G22 oracle, layout=403.  P4: 1710 MHz.
 *   ADOPT (S0-S3, Y2, Y3, X6 identity, P1 held, P3): 403_r6 is production,
 *   N=22 = G22, N=21 unchanged. Grey: Suzuki decides (results identical,
 *   code strictly shorter, so a small real gain is still worth taking).
 *
 * rev403-r5 -- the 403 layout re-spelled ("403b"): split ld at the BOTTOM.
 *   Code-region diff vs 403_r3 (comment-stripped): removed=7 added=6, all in
 *   the three 403 branches plus the retired PACK403_LDLO define. The 402
 *   branches are byte-identical to 403_r3 / 402_r5, so the <402>
 *   instantiation must keep 402_r5's SASS (S2, hard).
 *
 * WHY (static SASS reading of 403_r4's binary, 2026-09-30, GPU time zero)
 *   <402> 496 vs <403> 504 instructions. The 8 extra are NOT a longer
 *   dependency chain: after the two LDLs both layouts reach the four loop-
 *   carried values within 2 dependent ops (402: ld 1, col 2, avail 2, rd 0;
 *   403: col 1, avail 2, ld 2, rd 1), and the critical path is cur_avail ->
 *   bit in both. The 8 are issue slots: pop +2 (IMAD.SHL, LOP3), main push
 *   +3 (SHF.R, LOP3 &1, LOP3 merge), root push +2, NOP +1. Five of the
 *   seven ALU ops come from the ld[0..19] | ld[20] split at the TOP of ld,
 *   two from rd & ~1.
 *
 * WHAT CHANGES (403 branches only; arithmetic on the live bits unchanged)
 *   push: A = col | avail<<22 | (ld>>1)<<44 ; B = (rd & ~1) | (ld & 1)
 *         (ld>>1)<<44 keeps ld[1..20]; ld's dead bit 21 (and any junk above)
 *         falls off the top of the 64-bit word; B is one LOP3 bit-select.
 *   pop:  col = A & 0x3fffff ; avail = (A>>22) & bm ;
 *         ld = ((A>>43) & ~1) | (B & 1) ; rd = B  (UNMASKED: bit 0 = ld[0],
 *         dead for rd -- the only uses of the saved rd are (rd|bit)>>step,
 *         step >= 1, verified over every use in process_one_task; the value
 *         printed as rd by the CPU harness's debug lines may differ in bit 0,
 *         accepted by Suzuki 2026-09-30).
 *   Expected <403> SASS: pop 5 ops (= 402's 5; rd back to depth 0),
 *   push 5 (402: 4), about 498 instructions in total. Round-trip test on
 *   5e7 random (col, avail, ld with junk bits 22..24, rd): col, avail, ld
 *   bits 0..20 and rd bits 1..31 all preserved, ld bit 21 read back as 0.
 *
 * 403-r5 GATES / CELLS (harness 403_r5_validate.sh)
 *   S0 static: 402 branch statements byte-identical to 403_r3; 403 branch
 *      statements as above; fingerprint removed=7 added=6; gcc; notes.
 *   S1 ptxas: both instantiations 160 B / 0 spill / regs <= 44.
 *   S2 HARD: <402> SASS identical to 402_r5 (N=21 production untouched).
 *   S3 STATED: <403> instruction count < 504 (info: exact count).
 *   Y2 HARD: CPU per-record equality on real sched records vs 403_r3:
 *      N=22 auto, N=21 NQ_LAYOUT=403, N=21 auto.  Y3: rc=3 cases.
 *   X0 403_r3 N=22 direct @960 helper 1+128 (anchor, r3 H960 987,831 +-0.2%)
 *   X1 403_r5 N=22 direct, same state; per-thread results.bin == X0 (HARD)
 *   Z3/Z5 N=21 NQ_LAYOUT=403 direct, 403_r3 vs 403_r5 (the +2.79% penalty)
 *   G22 ./403_r5Py -g 22 22 (production path, helper 1)
 *   P1 STATED: X1/X0 <= 0.985 (refuted if >= 0.997; between: grey).
 *   P2 STATED: Z5/Z3 <= 0.986 (recover >= half of the +2.79%; refuted >= 0.997).
 *   P3 HARD: G22 oracle, layout=403; info: G22 vs 987,079.
 *   P4: 1710 MHz all cells.
 *   ADOPT (S0-S2, Y2-Y3, X1 identity, P1 held, P3): 403_r5 is the production
 *   binary/.py; N=22 production value = G22; N=21 unchanged (same SASS).
 *
 * 403-r4 RESULT (2026-09-30): NOT adopted. G21 109,460.0 (same SASS, same
 *   env: +0.0002% vs r2d G21). Helper OFF at N=22 via the dispatcher: G22a
 *   987,601 / G22b 987,810 vs same-session control C22 (403_r2dPy, helper 1)
 *   987,049 = +0.056% / +0.077% (V4 REFUTED; C22 reproduced yesterday's
 *   G22 987,079 to -0.003%). Across all four N=22 states (dispatcher/direct
 *   x helper on/off) the spread is 0.13% with no monotone relation to the
 *   helper or to free_mb: 403-r3's -0.125% was the value of one direct-run
 *   state, not a helper effect. Production stays 403_r2d (helper for all N).
 *
 * rev403-r3 -- NO code change (code region byte-identical to 403_r2d,
 *   comment-stripped kernel sha 14cba3d9...). N=22 sweep: MAX_BLOCKS
 *   800 / 960 / 1040 x helper {1 + 128 MB, none}, all direct, on this one
 *   binary, plus a 960+helper replicate for the N=22 noise floor.
 *
 * 403-r2d RESULT (2026-09-29): ADOPTED as the production binary.
 *   S2 <402> SASS identical to 402_r5 (496), S3 <403> identical to 403
 *   (504). X0 402_r5 = 109,416.6; X1 403_r2d = 109,414.8 (-0.002%: identical
 *   SASS, identical time); X3 layout 403 = 112,472.7 (x1.0279, 403's E1
 *   112,464 to +0.008%); G21 = 109,459.8 (+0.021% vs 109,437); G22 =
 *   987,079.3 (+0.0015% vs 403's 987,065). All hard gates, all oracles,
 *   1710 MHz. Lesson of r2..r2d: performance reproducibility is guaranteed
 *   by SASS identity, not by source-text identity; a folded runtime branch
 *   is not the same front-end input as no branch (if constexpr is).
 *   Head: ONE binary for N <= 22; production N=21 109,4xx, N=22 987,0xx.
 *
 * 403-r3 (harness only)
 *   Cells (direct, N=22, BLOCK=32, sched order; helper state fixed within
 *   each ladder, as the standing rule requires):
 *     H960 H800 H1040 : helper 1 + 128 MB      (H960 = anchor, 987,079)
 *     N960 N800 N1040 : no helper (NQ_HELPER_CTX=0)
 *     H960r           : replicate of H960 at the end (N=22 noise floor)
 *   Q1 STATED: within the helper ladder 960 is the minimum and both 800 and
 *      1040 are >= +2% (the frame/L1 mechanism is per-SM, so N-independent;
 *      N=21 had +4% on both sides). Refuted if either neighbour is < +1%.
 *   Q2 STATED: helper effect at 960 is present: N960 - H960 in [+1%, +3%]
 *      (N=21: +2.26%). Refuted if |N960 - H960| < 0.5% (N=22 sits outside
 *      the N=21 notch: free_mb 20,665).
 *   Q3 info: N=22 replicate |H960r - H960| (expected <= 0.1%).
 *   Q4 HARD: every cell oracle MATCH; Q5 1710 MHz; GPU empty before each.
 *   Nothing is adopted here. If any cell beats H960 by > 1%, 403-r3b
 *   replicates it before any table change.
 *
 * rev403-r2d -- the two-layout source, spelled so the FRONT END sees 402_r5.
 *   Code-region diff vs 403_r2 (comment-stripped): removed=9 added=23;
 *   kernel region sha changes from 403_r2's 4b9ce994....
 *
 * 403-r2c RESULT (2026-09-29, compile-only): C0 held (nvcc deterministic:
 *   402_r5 rebuilt = 402_r5 binary, 496 instructions). R2 REFUTED: ALL eight
 *   spellings -- no __forceinline__, explicit instantiation in either order,
 *   two plain kernels with 402_r5's exact mangled name, and even the single-
 *   <402> builds with no second kernel in the unit -- give exactly the same
 *   63-instruction SASS difference. So neither the template, nor inlining,
 *   nor the second kernel is the cause. P1: the PTX already differs (69
 *   canonical lines): the loop-carried `mov`s for cur_ld/rd/col/avail/depth
 *   are emitted in a different order and the pop's ld.local is placed
 *   differently. The front end (NVVM) builds SSA from a function that HAS an
 *   `if (layout == 402) ... else ...` at the three stack sites; folding it
 *   afterwards leaves different value numbering / PHI order than 402_r5's
 *   branch-free function, and ptxas then ties differently. Conclusion: a
 *   folded runtime branch is not the same input as no branch.
 *
 * WHAT r2d CHANGES (spelling only; arithmetic unchanged)
 *   process_one_task becomes `template <int layout>` (C++/CUDA) and the
 *   three stack sites use LAYOUT_IF = `if constexpr`: the discarded layout
 *   is not instantiated, so the <402> body the front end sees is 402_r5's
 *   statements with no branch (plus a harmless compound-statement scope).
 *   The plain-C CPU harness (gcc -x c) has no templates or if constexpr:
 *   there POT_LAYOUT_PARAM is `, const int layout`, LAYOUT_IF is `if`, and
 *   POT_TARGS/POT_LAYOUT_ARG pass the runtime int -- exactly 403-r2's CPU
 *   path. The __global__ kernel template calls process_one_task<LAYOUT>.
 *   Local check: 4,000 synthetic N=21 and N=22 records (garbage in the dead
 *   bits): 402 branch, 403 branch and 403 agree byte for byte; g++ -std=c++17
 *   -fsyntax-only with stub CUDA headers accepts the template/if constexpr.
 *
 * GATES (403_r2d_validate.sh; in order; HARD unless marked)
 *   S0  static (402_r5 push/pop verbatim, LAYOUT_IF x3, plumbing, guards,
 *       gcc build, fingerprints).
 *   S1  ptxas: both instantiations 160 B / spill 0 / regs <= 44, 2 entries.
 *   S2  SASS of <402> IDENTICAL to 402_r5's kernel (branch targets included).
 *       Nothing runs on the GPU unless this holds.
 *   S3  STATED: SASS of <403> identical to 403's kernel.
 *   Y2  CPU per-record equality x3; Y3 refusals x2; Y4 X1 and X3 per-thread
 *       identical to X0 (402_r5), N=21 @960 helper 1+128 MB.
 * PRE-REGISTERED (403_r2d_README_append.md)
 *   Y5' STATED |X1 - X0| <= 0.05% (identical SASS => inside the noise floor).
 *   Y6' STATED X3/X0 in [1.025, 1.031] (403's +2.79% with 403's own SASS).
 *   Y7  HARD -g 21 21 MATCH, layout=402; STATED within 0.15% of 109,437.
 *   Y8  HARD -g 22 22 MATCH, layout=403; STATED within 0.5% of 987,065.
 *   Y9  1710 MHz in every cell.
 *   ADOPTION: S0-S2, Y2-Y5', Y7 hold -> 403_r2d is the production table row
 *   (one binary, N <= 22; N=21 109,4xx, N=22 987,0xx).
 *
 * rev403-r2 -- ONE BINARY FOR N <= 22: both 12-byte layouts, chosen per N.
 *   Kernel region sha256 (comment-stripped) changes from 403's c0982cbc...;
 *   code-region diff vs 403: removed=25 added=99 code lines. From this
 *   harness on, every .cu diff/sha gate strips C comments first, so notes
 *   added to this file by hand never move a fingerprint (standing rule that
 *   the 403 harness still violated on the .cu side).
 *
 * WHERE WE STAND (403, 2026-09-28)
 *   402_r5: production -g 21 21 = 109,437 ms (1:49.4), N <= 21 only.
 *   403:    N=22 -g 22 22 = 987,065 ms (16:27, oracle MATCH, free_mb 20,665,
 *           k=935); all four hard gates passed (ptxas 160 B / 40 regs, CPU
 *           equality on 8,192 real N=21 and 16,384 real N=22 records, N=23
 *           refused, N=21 full input per-thread identical to 402_r5).
 *           BUT W5 was REFUTED: at N=21 the 403 layout costs +2.79%
 *           (E0 402_r5 = 109,416 vs E1 403 = 112,464). The fields cross the
 *           word boundary (ld is split 20+1) and the pop's dependency chain
 *           gets longer -- 393-8 was right about exactly that class of
 *           instruction. So 402_r5 stays production for N=21 and 403 is the
 *           N=22 binary: TWO binaries, TWO table rows in the head.
 *
 * WHAT 403-r2 DOES (host + kernel plumbing, NO arithmetic change)
 *   process_one_task() gains a `const int layout` parameter. Each of the
 *   three stack sites (two pushes, one pop) is `if (layout == 402) {402
 *   text} else {403 text}`. The 402 text is the 402/402_r5 push/pop
 *   RECONSTRUCTED from the 402 README (word A = ld[0..20] | col << 21 |
 *   avail << 42, word B = rd); 403_r2_validate.sh extracts the real 402_r5
 *   statements and requires them to be present here character-for-
 *   character (whitespace-normalised) before anything is built. First run
 *   caught one: 402_r5's pop reads `cur_rd = stack_b[stack_ptr];` directly
 *   (no packed_b local); this file now does the same in the 402 branch and
 *   keeps `packed_b` inside the 403 branch only. 6/6 statements match.
 *   The __global__ kernel becomes `template <int LAYOUT>` instantiated for
 *   402 and 403; process_one_task is force-inlined (nvcc already inlined it
 *   in 402/403 -- one ptxas entry, one 160 B frame) so `layout` is a
 *   compile-time constant in each instantiation and no runtime branch is
 *   emitted. The host picks N <= 21 -> 402, N = 22 -> 403 (NQ_LAYOUT=402|
 *   403|auto overrides; 402 at N=22 is refused rc=3; N > 22 still rc=3),
 *   prints "[gpu-layout] N=.. requested=.. layout=.." and launches that
 *   instantiation. cudaFuncSetAttribute / GetAttributes address the chosen
 *   instantiation. The CPU harness does the same ("[cpu-layout] ...") and
 *   passes the choice into process_one_task at run time.
 *   Local check (this file vs 403 on 4,000 synthetic N=21 and 4,000 N=22
 *   records with garbage in ld above the board and in rd bit 0): the 402
 *   branch, the 403 branch and 403 itself agree byte for byte at N=21; the
 *   auto path agrees with 403 at N=22. NQ_LAYOUT=402 at N=22, NQ_LAYOUT=bad
 *   and N=23 all return 3.
 *
 * GATES BEFORE ANY TIMING IS READ (403_r2_validate.sh; in order; HARD)
 *   Y0  static: 402_r5's push/pop statements present verbatim; both
 *       layouts present; template instantiated twice; guards; gcc builds.
 *   Y1  ptxas: BOTH instantiations frame 160 B, spill 0/0, regs <= 44.
 *   Y2  CPU per-record equality on real sched records: N=21 auto == 402_r5;
 *       N=21 NQ_LAYOUT=403 == 403; N=22 auto == 403.
 *   Y3  N=23 -> rc=3; NQ_LAYOUT=402 at N=22 -> rc=3.
 *   Y4  N=21 full input, MB=960, helper 1+128 MB: X1 (403_r2 auto) and X3
 *       (403_r2 NQ_LAYOUT=403) both per-thread byte-identical to X0
 *       (402_r5); all MATCH.
 * PRE-REGISTERED (403_r2_README_append.md; fixed before execution)
 *   Y5  stated: |X1 - X0| <= 0.15% (the template is free: same SASS shape
 *       as 402_r5). Refuted if > 0.3% -> 403-r2 is NOT adopted and the
 *       table row goes back to 402_r5.
 *   Y6  stated: X3 / X0 in [1.025, 1.031] (reproduces 403's +2.79%; proves
 *       the 403 branch is what runs when the 403 layout is selected).
 *   Y7  HARD oracle for -g 21 21 (G21), and its CRunner log shows
 *       "[gpu-layout] N=21 requested=auto layout=402"; stated: G21 within
 *       0.15% of 109,437 (production restored on one binary).
 *   Y8  HARD oracle for -g 22 22 (G22, SKIP22=1 skips it), log shows
 *       layout=403; stated: G22 within 0.5% of 987,065 (first replicate of
 *       N=22 at this configuration; the N=22 noise floor is not yet known).
 *   Y9  mean SM clock within 2% of 1710 in every cell.
 *   ADOPTION: Y0-Y5 and Y7 all hold -> this binary IS the production table
 *   row (the .py already names it; nothing else changes) and the head goes
 *   back to ONE binary, ONE row, production 109,4xx ms for N=21 and
 *   987,0xx ms for N=22. Any of them failing -> revert the row to 402_r5.
 *
 * rev403 -- KERNEL CHANGE: the 12-byte frame re-laid out for N <= 22.
 *   Kernel region sha256 changes from 402's 122b3319...; code-region diff vs
 *   402_r5: removed=21 added=33. Host side: only the guard (N > 22 refused).
 *
 * WHERE WE STAND (402-r5, 2026-09-28): production -g 21 21 = 109,437 ms
 *   (1:49.4): 12-byte frame, MAX_BLOCKS 960, one forked helper context with
 *   128 MB. The 402 layout (3 x 21 bits) refuses N=22, and N=22 is the next
 *   goal (baseline 1,140,988 ms with the 208-byte frame at MB=800, 9 Sep).
 *
 * THE LAYOUT -- two dead bits buy the 3 missing bits
 *   ld bit N-1 is dead: the saved ld is only used as (ld|bit) << step,
 *   step >= 1, then masked with bm. So ld needs N-1 bits (21 at N=22).
 *   rd bit 0 is dead: the saved rd is only used as (rd|bit) >> step,
 *   step >= 1. So rd needs 31 bits.
 *   word A (u64) = col(22) | avail(22) << 22 | ld[0..19] << 44
 *   word B (u32) = (rd & ~1) | ld[20]
 *   22 + 22 + 21 + 31 = 96 bits. Push/pop cost: one extra AND/OR/shift each
 *   vs 402; local accesses still 2 per push and 2 per pop; frame still 160 B.
 *   Local checks: synthetic N=22 (250 records, 21,747,412 solutions) and
 *   N=21 (150 records) with GARBAGE deliberately written into ld above the
 *   board and into rd bit 0 / rd bits 24-31: 401_r4 (unpacked) and 403 agree
 *   byte for byte. N=23 refused (rc=3).
 *
 * GATES BEFORE ANY TIMING IS READ (in this order)
 *   W1  ptxas: frame 160 B, spill 0/0, registers <= 44.
 *   W2  CPU harness: 402_r5 vs 403 on the first CPU_CHECK_RECORDS real N=21
 *       sched records, AND 401_r4 vs 403 on the first CPU_CHECK_RECORDS_22
 *       real N=22 sched records -> per-record results byte-identical.  HARD.
 *   W3  N=23 refused (rc=3, [403-pack]).  HARD.
 *   W4  N=21 full input, MB=960, helper 1+128 MB: 402_r5 vs 403 per-thread
 *       results byte-identical, both MATCH.  HARD.
 * PRE-REGISTERED (403_README_append.md; fixed before execution)
 *   W5  stated: |E1 - E0| <= 0.3% at N=21 (the extra shuffling is free;
 *       E0 = 402_r5 @960 with helper, ~109,4xx).
 *   W6  HARD: -g 22 22 through the dispatcher (403 table: MB=960, helper
 *       1+128 MB) gives total_sum 2,691,008,701,644 MATCH.
 *   W7  stated: G22 kernel_ms <= 0.85 x 1,140,988 = 969,840 (the N=21 gains
 *       carry to N=22: frame/960 about -16%, helper about -2%).
 *       Refuted if G22 > 1,050,000: N=22 behaves differently (k=1,122 per
 *       thread, no tail effect; memory state is outside every notch measured).
 *   W8  informational: free_mb at N=22, and [gpu-config] k_per_thread_max.
 *   W9  mean SM clock within 2% of 1710 in every cell.
 *   FULL22=1 (optional, +20 min): 401_r4 direct N=22 @960 with helper, and
 *   per-thread byte-equality against G22's result file.
 *   Nothing is adopted; 403 is the enabling step for N=22 work (403-r2:
 *   MB sweep at N=22, helper on/off).
 *
 * rev402-r5 -- NO code change. Byte-identical to 402_r4_kernel_maxd14.cu
 * below the first #include. The production change is in the .py: the table
 * env_prefix gains NQ_HELPER_CTX=1 NQ_HELPER_MB=128.
 *
 * WHAT 402-r4 MEASURED (2026-09-28; -g path, N=21, MB=960, 2 rounds)
 *   G0  no helper          111,985.8            spread 0.025%
 *   G1  1 child            109,957.9  -1.81%
 *   G1m 1 child + 128 MB   109,459.0  -2.26%    spread 0.001%   <- winner
 *   G2  2 children         109,447.8  -2.27%    (|G1m-G2| = 0.010%: tie -> G1m)
 *   D1  direct, 1 child, no holder   111,995.9  = r3 H0 (+0.031%)
 *   D2  direct, 2 children           109,978.1  = r3 H2 (+0.008%)
 *   T1..T7 all held: a forked child IS an external holder, helpers never
 *   outlive the parent, clocks 1710 in every cell.
 *
 * WHAT r5 DOES -- adopt on the production path and confirm.
 *   .py: env_prefix "NQ_EXTRA_CTX=1 NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "
 *   (NQ_EXTRA_CTX=1 is inert since 9 Sep but is left in place: removing it
 *   would be a second change, and G1m was measured with it present.)
 *   Cells: G21a, G21b = bare -g 21 21 twice; G1921 = -g 19 21 (N=19, 20, 21
 *   through the CRunner path with the helper, oracle-gated each).
 *
 * PRE-REGISTERED (402_r5_README_append.md; fixed before execution)
 *   U1  HARD: dispatch.log shows env_prefix=NQ_MAX_BLOCKS=960 NQ_EXTRA_CTX=1
 *       NQ_HELPER_CTX=1 NQ_HELPER_MB=128 and the CRunner log shows
 *       [gpu-helper] helpers=1 helper_mb=128, MAX_BLOCKS=960.
 *   U2  G21a, G21b within +-0.15% of 109,459 and within 0.05% of each other.
 *   U3  -g 19 21: N=19, 20, 21 all MATCH their oracles; N=20 within +-1.0%
 *       of 16,48x (401-r3 Gd; the helper state at N=20 is unmeasured, so
 *       this is informational for 19/20, hard only on the oracles).
 *   U4  mean SM clock within 2% of 1710 in every cell.
 *   Adoption: U1 and U2 -> production = 109,46x ms (1:49.5).
 *
 * rev402-r4 -- HOST-SIDE ONLY: NQ_HELPER_CTX / NQ_HELPER_MB. Kernel region
 * unchanged from 402 (122b331980495f8b..., the 12-byte frame). Code-region
 * diff vs 402_r3: removed=0 added=87. The CPU test main() is untouched.
 *
 * WHAT 402-r3 MEASURED (2026-09-28; N=21, MB=960, external holders)
 *   H0 (1 holder, 2 ctx)        111,961   G0 (-g, 2 ctx)        111,965
 *   H2 (2 holders, 3 ctx)       109,969  -1.78%
 *   Gh (-g + 1 holder, 3 ctx)   109,974  -1.78%   (Gh = H2 to 0.004%)
 *   H3 (4 ctx)                  109,468  -2.23%
 *   H2b (0 + 128 MB, 3 ctx)     109,417  -2.27%
 *   H2c (0 + 384 MB, 3 ctx)     109,482  -2.21%
 *   Not a notch as at 800 (-0.29%, < 128 MiB wide) but a step: a third
 *   context is -1.78%, and any further occupancy is a flat -2.2%. The
 *   adoption rule of r3 was met (replicates 0.002% / 0.011%).
 *
 * WHAT r4 BUILDS -- the holder inside the binary.
 *   NQ_HELPER_CTX=<n>: fork n children before any CUDA call; each creates
 *   its own context (cudaFree(0)), optionally touches NQ_HELPER_MB MiB, then
 *   blocks on a pipe until the parent exits (PR_SET_PDEATHSIG as backstop).
 *   The parent waits for each child's readiness byte, so the state exists
 *   before the first cudaMalloc. Unset = nothing forked = 402-r3 exactly.
 *   Why a child process and not NQ_EXTRA_CTX: 401-r4 H1 (in-process context,
 *   -0.001%) vs H2 (other process, -0.288%) -- only another process's
 *   context counts, for a reason still unknown.
 *
 * CELLS (all N=21, MB=960 default; -g cells inherit NQ_HELPER_* from the
 * harness environment -- os.system passes the environment through, and the
 * table's env_prefix is unchanged)
 *   G0 -g, helpers 0            G1 -g, HELPER_CTX=1
 *   G1m -g, CTX=1 MB=128         G2 -g, HELPER_CTX=2
 *   D1 direct, HELPER_CTX=1, NO external holder  (must equal H0's 2-ctx value)
 *   D2 direct, HELPER_CTX=2, no holder           (must equal H2's 3-ctx value)
 *   round 2: G2 G1m G1 G0 (reversed)
 *
 * PRE-REGISTERED (402_r4_README_append.md; fixed before execution)
 *   T1  HARD: G0 within +-0.15% of 111,965, [gpu-helper] helpers=0.
 *   T2  HARD (mechanism): D1 within +-0.15% of 111,961 (r3 H0) -- one
 *       forked child = one external holder. D2 within +-0.15% of 109,969.
 *   T3  stated: G1 <= G0 - 1.5% (about 109,97x, as Gh).
 *   T4  stated: G1m and G2 both <= G0 - 2.0% and within 0.15% of each other.
 *   T5  every -g config's two runs within 0.05%.
 *   T6  no compute process remains after any cell (the gate before the next
 *       cell would catch a straggler).
 *   T7  mean SM clock within 2% of 1710 in every cell.
 *   ADOPTION: winner <= G0 - 1.5% with T5. Tie-break: if |G1m - G2| <= 0.15%
 *   take G1m (3 contexts, one child) over G2 (4 contexts, two children).
 *   402-r5 then puts the winner's NQ_HELPER_* into the table's env_prefix
 *   (executable-line change in the .py) and re-measures -g 21 21 once.
 *   Nothing is adopted from this run.
 *
 * rev402-r3 -- NO code change. Byte-identical to 402_r2_kernel_maxd14.cu
 * below the first #include (12-byte frame, 160 B/thread).
 *
 * WHAT 402-r2 SETTLED (2026-09-28; Q1-Q6 all held)
 *   A800 129,512.7  A880 117,122.4  A960 112,001.4  A1040 116,080.7
 *   (2 interleaved rounds, spread <= 0.028%)  G21 -g 21 21 = 112,000.4
 *   A10G_FINAL_DEFAULT_MAX_BLOCKS=960 adopted. Production 1:52.0.
 *
 * WHAT r3 ASKS -- does the third-context notch exist at MB=960?
 *   401-r4 H2 (2 holders, 3 real contexts) was -0.288% at MB=800 with the
 *   old frame; 395c-r5 showed the fast region is a notch < 128 MiB wide and
 *   moves with the binary's own device footprint. MB=960 changes that
 *   footprint (results buffer, stride), so the notch must be re-measured
 *   before anything is built to recover it. Zero code change; every state
 *   is made by external holders (permanent rule).
 *   N=21, MB=960 (default), 402-r3 binary:
 *     G0    -g 21 21                     production anchor (parent ctx: 2 ctx)
 *     H0    1 holder                     direct 2-ctx anchor
 *     H2    2 holders (0 MB each)        3 real ctx, +255 MiB
 *     Gh    -g 21 21 + 1 holder alive    production path + helper: 3 ctx
 *     H3    3 holders                    4 ctx (401-r4: 2-3 optimal, 5 bad)
 *     H2b   holder(0) + holder(128 MB)   3 ctx, +383 MiB  } is the valley
 *     H2c   holder(0) + holder(384 MB)   3 ctx, +639 MiB  } still at +255?
 *   round 2 repeats H0 H2 Gh (the cells any adoption would rest on).
 *
 * PRE-REGISTERED (402_r3_README_append.md; fixed before execution)
 *   S1  HARD: mean H0 within +-0.15% of 112,001 (402-r2 A960), free_mb 22018.
 *   S2  stated (weak): H2 <= H0 - 0.20%  (the notch survives the move to
 *       960, about -0.29% as at 800).  Alt: |H2 - H0| <= 0.10% -> the notch
 *       was specific to the 800 landscape; nothing to recover, axis closed.
 *   S3  |Gh - H2| <= 0.10% (a holder beside -g is the same 3-ctx state) and
 *       Gh <= G0 - 0.20%.
 *   S4  H3 not better than H2 by more than 0.10%.
 *   S5  neither H2b nor H2c better than H2 by more than 0.10% (exploratory:
 *       report, do not conclude).
 *   S6  mean SM clock within 2% of 1710 in every cell.
 *   ADOPTION RULE: only if S1-S3 hold and the round-2 replicates of Gh and
 *   G0-vs-Gh are within 0.05% does 402-r4 implement the helper in the
 *   binary (NQ_HELPER_CTX: fork a child that holds a context until exit),
 *   itself gated by an interleaved A/B on the -g path. Nothing is adopted
 *   from this run.
 *
 * rev402-r2 -- NO code change. Byte-identical to 402_kernel_maxd14.cu below
 * the first #include (kernel region 122b331980495f8b..., the 12-byte frame).
 *
 * WHAT 402 MEASURED (2026-09-28; 1 holder, 2 contexts, N=21, one run each)
 *   gates: ptxas 208 -> 160 B, spill 0/0, 40 regs; CPU equivalence on 8,192
 *   real records; N=22 refused; full-input per-thread results byte-identical
 *   E0  401_r4 @800   133,576.9   (base)
 *   E1  402    @800   129,523.5   -3.04%   (fewer sectors alone pay -- 393-8
 *                                           finally refuted, V6 in the good
 *                                           direction)
 *   P960       @960   111,997.0  -16.16%   12 warps/SM, 60 KB   <- best
 *   P1040      @1040  116,102.2  -13.08%   13 warps/SM, 65 KB
 *   P1120      @1120  120,777.8   -9.58%
 *   P1280      @1280  144,719.3   +8.34%
 *   111,997 ms = 1:52.0, under the 2:02.52 target -- from one run.
 *
 * WHAT r2 DOES -- promote on an interleaved A/B, as 402's adoption rule says.
 *   Direct, 1 holder, NQ_EXTRA_CTX=0, 402-r2 binary:
 *     round 1: A800 A880 A960 A1040     round 2: A1040 A960 A880 A800
 *   (880 = 11 warps/SM, 55 KB, never measured with the 160 B frame; the
 *   optimum is somewhere in 880..1040.)  Then G21 = -g 21 21 through the
 *   dispatcher with A10G_FINAL_DEFAULT_MAX_BLOCKS=960 (this .py), so the
 *   production path itself is measured with the new default.
 *
 * PRE-REGISTERED (402_r2_README_append.md; fixed before execution)
 *   Q1  HARD: mean A800 within +-0.15% of 129,524 (402 E1), free_mb 22018.
 *   Q2  every config's two runs within 0.05% of each other.
 *   Q3  stated: A960 is the minimum; A880 lands between A800 and A960;
 *       A1040 within +-0.3% of 116,102.  Alt: A880 < A960 -> 11 warps/SM.
 *   Q4  ADOPTION: the winner is <= A800 - 10% and satisfies Q2. If the winner
 *       is 960, this .py's default stands. If it is 880 or 1040, the number
 *       is adopted but the default is changed in 402-r3 (3-line .py, one G21).
 *   Q5  G21 within +-0.30% of mean A960 (or of the winner if the winner is
 *       960), [gpu-config] MAX_BLOCKS=960, dispatch.log shows NQ_MAX_BLOCKS=960.
 *   Q6  mean SM clock within 2% of 1710 in every cell.
 *   Every run oracle-gated; GPU empty except the holder before every cell.
 *   N=22 is still refused by this binary (rc=3): bare -g stops there.
 *
 * rev402 -- FIRST KERNEL CHANGE SINCE 395a r2. The DFS stack frame goes
 * from 16 to 12 bytes. Kernel region sha256 CHANGES (harness gates that it
 * changed, and that the code-region diff vs 401_r4 is exactly removed=21
 * added=46). Host side: only the N>21 refusal.
 *
 * WHY NOW (401-r3/r4, 2026-09-28, all in the 2-context holder state)
 *   MB=720 (9 warps/SM)  +7.86%   MB=800 (10)  base   MB=880 (11) +2.47%
 *   MB=1280 (16, 104 KB) +105.8%
 *   Inside L1 more warps pay steeply; 800 is the top of L1 at 208 B/thread
 *   (65 KB). The 208-byte frame is the gatekeeper (401). Shrinking it is the
 *   only way to add warps without leaving L1. 393-8 rejected frame packing
 *   because it adds instructions; 395a r2 measured that ALU count does not
 *   move the critical path in this stall-bound regime, so that objection is
 *   set aside -- and measured again here (V6).
 *
 * THE LAYOUT (and why 397 failed)
 *   old frame (2 x u64): ld|rd<<32 , col|(avail|depth<<27)<<32   = 16 B
 *   402 frame:  word A (u64) = (ld & M21) | col<<21 | avail<<42    (63 bits)
 *               word B (u32) = rd, all 32 bits
 *               depth: NOT in local memory -- 4 bits per frame in one
 *                      register (stack_depth), LIFO, 13 x 4 = 52 bits
 *   ld's bits above the board are dead: every use is a LEFT shift followed
 *   by a mask with bm (398's analysis). rd's high bits come DOWN and are
 *   constraints, so rd is kept whole -- 397 masked rd and produced
 *   427,786,151,034 solutions instead of 314,666,222,712. 401's idea of
 *   rebuilding the parent from the child state is not possible: at pop time
 *   the current node is an arbitrary descendant of the popped frame, not
 *   its child (frames of nodes with no remaining siblings are never pushed).
 *   Local-memory accesses stay 2 per push and 2 per pop.
 *   3 x 21 = 63 bits, so this packing is valid for N <= 21 ONLY. N=22 needs
 *   3 x 22 = 66 and a different split; both main()s refuse N > 21 right
 *   after parsing argv, before opening any file.
 *
 * BUDGET
 *   65 KB / 156 B = 426 threads/SM = 13 warps/SM (MAX_BLOCKS 1040 at
 *   BLOCK=32). 12 warps = 58.5 KB, 14 warps = 68.3 KB, 16 warps = 78 KB.
 *
 * GATES BEFORE ANY TIMING IS READ (in this order)
 *   V1  ptxas: frame 208 -> 152..168 B, spill 0/0, registers <= 44.
 *   V2  CPU harness (gcc, same process_one_task): 401_r4 vs 402 on the
 *       first CPU_CHECK_RECORDS real sched records -> per-record results
 *       byte-identical.  HARD.
 *   V3  the binary refuses N=22 (rc=3, [402-pack] line), no GPU work.  HARD.
 *   V4  full input, 2,025,282 records, MB=800, both binaries: per-thread
 *       result files byte-identical and both MATCH the oracle.  HARD -- the
 *       gate that stopped 397, now first.
 * PRE-REGISTERED PREDICTIONS (402_README_append.md; fixed before execution)
 *   V5  E0 (401_r4 binary, MB=800, 1 holder) within +-0.15% of 133,565.
 *   V6  stated: |E1 - E0| <= 0.5% at MB=800 -- the pack/unpack ALU is free
 *       and the smaller frame alone does not help at 10 warps.
 *       Alt: E1 >= E0 + 1% -> 393-8 was right after all; the sweep must
 *       first pay that back.
 *   V7  THE DECISION. stated: min(P960, P1040) <= E0 - 3% (point guess
 *       about -8% from r4's 9->10 slope of -7.3%, discounted for a
 *       flattening slope). Refuted if nothing is below E0 - 1%: then more
 *       warps do not pay beyond 10 even inside L1, and this axis closes.
 *   V8  P1120 and P1280 are both slower than the best of P960/P1040: the
 *       cliff is a capacity (~65 KB), not a warp count, and moves with the
 *       frame exactly as the budget predicts.
 *   V9  mean SM clock within 2% of 1710 in every cell.
 *   Adoption rule: nothing becomes a production default from this run. A
 *   winning MB is an A/B candidate for 402-r2 (interleaved, >= 2 reps).
 *   Every run oracle-gated; GPU empty except the holder before every cell.
 *
 * rev401-r4 -- NO code change. Byte-identical to 401_r3_kernel_maxd14.cu
 * below the first #include; kernel region still ebd7f523... (395a r2).
 *
 * WHAT 401-r3 FOUND (2026-09-28)
 *   R5 held: at N=20 direct NQ_EXTRA_CTX=2 = 17,379 (+5.44% vs -g 20 20 =
 *   16,482) while direct NQ_EXTRA_CTX=1 + external holder = 16,481 (-0.008%).
 *   R1 (hard gate) FAILED: direct N=21 MB=800 with NQ_EXTRA_CTX=2 = 139,181,
 *   which is 395c's D0 (139,188; ONE context, no other process) to 0.005%,
 *   although the log said extra_ctx=2 and free_mb=21762. G21 = 133,567,
 *   i.e. the 2-context value; the 395c-r6 +413 ms was not present (nor in
 *   401-r2's own -g 21 21 log of 9 Sep 22:33+, 133,556). Same driver.
 *   Reading: since the evening of 9 Sep an in-process cuCtxCreate context
 *   no longer counts for this ~4% effect; another process's context still
 *   does, reproducibly to 0.01%. Cause unknown (stated as a hypothesis).
 *   The N=21 ladder r3 ran (720 +5.15%, 880 +9.38%, 1280 +84.56%) was
 *   measured in that 1-context state and is NOT read under the
 *   pre-registration.
 *
 * WHAT r4 DOES -- the state is made by an external holder, never by
 * NQ_EXTRA_CTX (proposed permanent rule). All N=21, MB=800 unless noted,
 * one holder = 395c_ctx_holder with 0 MB.
 *   G21   -g 21 21                          production anchor
 *   H0    1 holder, NQ_EXTRA_CTX=0          2 ctx, free_mb 22018  <- anchor
 *   H1    1 holder, NQ_EXTRA_CTX=1          does an in-process ctx add?
 *   H2    2 holders, NQ_EXTRA_CTX=0         3 real ctx, free_mb 21762: is
 *                                           the r4/r5 notch still there?
 *   L720 L800 L880 L1280  1 holder, ctx=0   the ladder, in the right state
 *   SM clock / power / temperature sampled every 5 s in every cell (dropped
 *   in r3 by mistake).
 *
 * PRE-REGISTERED (401_r4_README_append.md; fixed before execution)
 *   P0  G21 within +-0.15% of 133,567 (r3), extra_ctx=1, free_mb 21762.
 *   P1  HARD: H0 within +-0.15% of 133,561 (395c-r4 D1 = 2 ctx), free_mb
 *       22018 +-2, extra_ctx=0. If it fails nothing below is read.
 *   P2  stated: |H1 - H0| <= 0.10% -- an in-process context adds nothing
 *       now. Alt: H1 <= H0 - 0.25% -> it counts again (time-varying).
 *   P3  stated, weak: H2 <= H0 - 0.25% (~133,18x-133,20x as 395c-r4 X2b):
 *       the notch exists but needs a REAL third context. If H2 ~ H0 within
 *       0.10%, the notch is gone; 133,56x is the production number.
 *   P4  L1280 >= H0 + 20%  (closes 401-r2 M3/M4).
 *   P5  L720 slower than L800 by +1.5..+6%.  Refuted if within +-0.3% or
 *       faster -> inside-L1 slope flat; 402 re-planned before writing.
 *   P6  L880 slower than L800.  If faster by >0.3%: A/B candidate only.
 *   P7  |L800 - H0| <= 0.05% (same state, replicate = noise floor).
 *   P8  mean SM clock within 2% of 1710 in every cell.
 *   Every run oracle-gated; GPU empty before every cell except our holders.
 *
 * rev401-r3 -- NO code change. Byte-identical to 401_r2_kernel_maxd14.cu
 * below the first #include; kernel region still ebd7f523... (395a r2).
 *
 * WHY r3 (2026-09-28): 401-r2 ran with N_LIST="19 20" only, so the decision
 * cell (M3, N=21) never ran. What did run refuted M2: the MB=1280 penalty
 * GROWS with N (N=19 +53.3%, N=20 +71.7%), so records-per-thread is not the
 * mechanism. r3 closes the axis on measurement rather than extrapolation,
 * and measures the two things 402 (104-byte packing) actually rests on.
 *
 * THREE QUESTIONS, ZERO CODE CHANGE
 *   (A) M3 at N=21: MB=800 vs MB=1280 (16 warps/SM, 104 KB, k=49.4).
 *       Stated prediction: penalty >= 20%, i.e. M4 "axis dead OUTSIDE L1".
 *   (B) The premise of 402, measured for the first time at N=21 with the
 *       current binary: is the slope INSIDE L1 still positive? 394g (484 ->
 *       704 -> 800 -> 968: -23.7%, -4.6%, +11.3%) says more warps pay
 *       strongly while the stack stays resident. r3 adds MB=720 (9 warps/SM,
 *       58.5 KB) and MB=880 (11 warps/SM, 71.5 KB, still >=99% hit per 401).
 *       If 720 is NOT slower than 800, more warps do not pay even inside L1
 *       and the packing must be re-planned before it is written.
 *   (C) The N=20 discrepancy found in 401-r2's logs: same binary, same input,
 *       same 3 contexts, same free_mb=21776, yet dispatcher -g 20 20 =
 *       16,480 ms and direct NQ_EXTRA_CTX=2 = 17,378 ms (+5.5%). V4 (397)
 *       was only ever confirmed at N=21. r3 interleaves three N=20 cells
 *       (dispatcher / direct 2 ctx / direct 1 ctx + external holder) to see
 *       whether it reproduces and which side the holder takes. This decides
 *       how 402's debug-scale cells must be run.
 *
 * PRE-REGISTERED (401_r3_README_append.md; fixed before execution)
 *   R0  dispatcher -g 21 21 within +-0.10% of 133,192 (production anchor).
 *   R1  direct N=21 MB=800 within +-0.15% of 133,197 (398 anchor), free_mb
 *       21762, extra_ctx=2. Hard: if this fails the N=21 cells are not
 *       comparable and R2-R4 are not read.
 *   R2  N=21 MB=1280 penalty >= 20% (point guess ~85% from the N=19/20
 *       trend). Closes M3/M4: occupancy beyond L1 is dead.
 *   R3  N=21 MB=720 slower than MB=800 by +1.5..+6% (394g's 8->10 step was
 *       -4.6%). Refuted if 720 is within +-0.3% or faster: then the inside-L1
 *       slope has flattened at 10 warps and 402's premise is weakened.
 *   R4  N=21 MB=880 slower than MB=800 (N=19 gave +6.8% at 71.5 KB).
 *       If 880 is FASTER by >0.3%, 800 was not the top of L1 and 402 gets a
 *       free rung; record it as an A/B candidate, do not adopt from one run.
 *   R5  the N=20 gap reproduces: direct-2ctx minus dispatcher >= +3%.
 *       Stated (weak): the external holder sides with the dispatcher.
 *       Falsified if all three N=20 cells agree within 0.1% (then r2's
 *       17,378 was a session artefact and V4 holds at N=20 too).
 *   Every run is oracle-gated. GPU must be empty before every cell (the
 *   holder, when present, is the only allowed compute process).
 *
 * rev401-r3 -- NO code change. Byte-identical to 401_r2_kernel_maxd14.cu
 * below the first #include; kernel region still ebd7f523... (395a r2).
 *
 * WHY r3 (2026-09-28): 401-r2 ran with N_LIST="19 20" only, so the decision
 * cell (M3, N=21) never ran. What did run refuted M2: the MB=1280 penalty
 * GROWS with N (N=19 +53.3%, N=20 +71.7%), so records-per-thread is not the
 * mechanism. r3 closes the axis on measurement rather than extrapolation,
 * and measures the two things 402 (104-byte packing) actually rests on.
 *
 * THREE QUESTIONS, ZERO CODE CHANGE
 *   (A) M3 at N=21: MB=800 vs MB=1280 (16 warps/SM, 104 KB, k=49.4).
 *       Stated prediction: penalty >= 20%, i.e. M4 "axis dead OUTSIDE L1".
 *   (B) The premise of 402, measured for the first time at N=21 with the
 *       current binary: is the slope INSIDE L1 still positive? 394g (484 ->
 *       704 -> 800 -> 968: -23.7%, -4.6%, +11.3%) says more warps pay
 *       strongly while the stack stays resident. r3 adds MB=720 (9 warps/SM,
 *       58.5 KB) and MB=880 (11 warps/SM, 71.5 KB, still >=99% hit per 401).
 *       If 720 is NOT slower than 800, more warps do not pay even inside L1
 *       and the packing must be re-planned before it is written.
 *   (C) The N=20 discrepancy found in 401-r2's logs: same binary, same input,
 *       same 3 contexts, same free_mb=21776, yet dispatcher -g 20 20 =
 *       16,480 ms and direct NQ_EXTRA_CTX=2 = 17,378 ms (+5.5%). V4 (397)
 *       was only ever confirmed at N=21. r3 interleaves three N=20 cells
 *       (dispatcher / direct 2 ctx / direct 1 ctx + external holder) to see
 *       whether it reproduces and which side the holder takes. This decides
 *       how 402's debug-scale cells must be run.
 *
 * PRE-REGISTERED (401_r3_README_append.md; fixed before execution)
 *   R0  dispatcher -g 21 21 within +-0.10% of 133,192 (production anchor).
 *   R1  direct N=21 MB=800 within +-0.15% of 133,197 (398 anchor), free_mb
 *       21762, extra_ctx=2. Hard: if this fails the N=21 cells are not
 *       comparable and R2-R4 are not read.
 *   R2  N=21 MB=1280 penalty >= 20% (point guess ~85% from the N=19/20
 *       trend). Closes M3/M4: occupancy beyond L1 is dead.
 *   R3  N=21 MB=720 slower than MB=800 by +1.5..+6% (394g's 8->10 step was
 *       -4.6%). Refuted if 720 is within +-0.3% or faster: then the inside-L1
 *       slope has flattened at 10 warps and 402's premise is weakened.
 *   R4  N=21 MB=880 slower than MB=800 (N=19 gave +6.8% at 71.5 KB).
 *       If 880 is FASTER by >0.3%, 800 was not the top of L1 and 402 gets a
 *       free rung; record it as an A/B candidate, do not adopt from one run.
 *   R5  the N=20 gap reproduces: direct-2ctx minus dispatcher >= +3%.
 *       Stated (weak): the external holder sides with the dispatcher.
 *       Falsified if all three N=20 cells agree within 0.1% (then r2's
 *       17,378 was a session artefact and V4 holds at N=20 too).
 *   Every run is oracle-gated. GPU must be empty before every cell (the
 *   holder, when present, is the only allowed compute process).
 *
 * rev401-r2 -- NO code change. Byte-identical to 401_kernel_maxd14.cu below
 * the first #include; kernel region still ebd7f523...
 *
 * WHY r2: 401's sweep was read through two harness errors of mine.
 *
 *   (1) The footprint model ignored the hardware limit of 16 blocks per SM.
 *       With BLOCK=32 a block is one warp, so MAX_BLOCKS above 1280 adds no
 *       resident warps at all -- the extra blocks queue. Every row above
 *       MB=1280 in 401's table reported a footprint it never had, and the
 *       "L2 FAILED: time is not monotone" verdict came entirely from that.
 *       Over the range where the footprint really does change, 800 to 1280,
 *       the curve is monotone: 2154.7, 2301.0, 2279.5, 2433.5, 2854.0,
 *       3032.6, 3304.5 ms. ncu agrees -- MB=2560 reported Achieved
 *       Occupancy 30.25% and 3.75 warps per scheduler, i.e. 15 warps/SM,
 *       not 32. It also explains why 400-r2 measured 10,729 ms at "stride
 *       81,920": that was 64:1280, sixteen blocks of two warps = 32
 *       warps/SM and 208 KB, a different point from 32:2560's 16 warps/SM
 *       and 104 KB.
 *
 *   (2) warps/SM and k_per_thread cannot be separated at one N. Both follow
 *       from stride. At N=19 going from 10 to 16 warps/SM also drops
 *       records per thread from 35.0 to 21.9, so the +53% penalty mixes an
 *       L1 effect with a tail effect and L5's refutation is confounded.
 *
 * WHAT DOES SURVIVE FROM 401
 *   The L1 curve, which is a per-SM capacity property and does not depend
 *   on N: 65.0 KB -> 99.51% hit, 78.0 KB -> 98.56%, 104.0 KB -> 97.68%.
 *   The production point is already at the edge; the effective L1 for local
 *   is around 70 KB. My L3 prediction (the 99% crossing between 80 and
 *   120 KB) was wrong -- it is between 71.5 and 78.0 KB.
 *
 * WHAT r2 DOES
 *   Runs the same MAX_BLOCKS ladder at N=19, N=20 and N=21, because raising
 *   N raises k at every rung:
 *       warps/SM   k at N=19   k at N=20   k at N=21
 *          10        35.0        53.5        79.1
 *          16        21.9        33.4        49.4
 *   At N=21 the 16-warp rung has MORE records per thread than N=19's
 *   baseline rung. If it is still slower there, more warps genuinely does
 *   not pay and the 104-byte packing should never be written. If it is
 *   faster, L5's refutation was a debug-scale artefact and the packing is
 *   back on the table.
 *   No ncu: 396 established that ncu cannot finish the 133 s N=21 kernel,
 *   and the L1 curve from 401 already covers the capacity question.
 *
 * rev401 -- NO code change. Byte-identical to 400_r3_kernel_maxd14.cu below
 * the first #include; kernel region still ebd7f523... NQ_BLOCK and
 * NQ_CARVEOUT are inherited and both stay inert unless set.
 *
 * WHAT 400-r3 SETTLED
 *   The carveout knob does nothing: the driver already gives L1 its maximum.
 *     default effective_pref=-1, NQ_CARVEOUT=0 -> effective_pref=0
 *     stride 81,920: 10,729.669 -> 10,729.866 ms (+0.002%)
 *     L1 hit rate  :     85.96% ->     85.92%
 *   But the diagnostic it carried found the wall exactly:
 *     stride  25,600   320 thr/SM   66.6 KB   L1 hit 99.48%   L2 read   478 M
 *     stride  81,920   987 thr/SM  205   KB   L1 hit 85.96%   L2 read 12,298 M
 *   Miss rate 0.52% -> 14.04% is 27x, and L2 traffic 25.7x. They agree.
 *   And the bottleneck INVERTS with it:
 *                       stride 25,600     stride 81,920
 *     long_scoreboard        12.9%            94.5%
 *     wait                   48.0%             3.1%
 *     branch_resolving       28.5%             1.8%
 *   Occupancy did rise as intended -- warps per scheduler 2.44 -> 7.71 --
 *   but the DFS stack fell out of L1 the moment it did.
 *
 *   So the 208-byte frame is the gatekeeper of the whole occupancy axis,
 *   and at the production point local memory is not a problem at all:
 *   99.48% hit, long_scoreboard 12.9%.
 *
 * WHAT 401 ASKS, WITHOUT WRITING ANY PACKING
 *   Before building a smaller frame it is worth knowing whether more warps
 *   help AT ALL while the working set still fits. 400-r2 and r3 only ever
 *   sampled strides far past the cliff. 401 sweeps footprint finely from
 *   66.6 KB upward in ~6.7 KB steps and asks one question:
 *
 *     is ANY configuration with more than 10 warps/SM faster than the
 *     320-thread baseline?
 *
 *   If yes, extending that range by halving the frame is worth the risk,
 *   and 402 builds it. If no configuration beats the baseline, occupancy
 *   never helps for this algorithm and the packing work would be wasted
 *   however well it were done. Either answer costs about ten minutes and
 *   no code.
 *
 * rev400-r3 -- ONE more host-side knob: NQ_CARVEOUT, plus a
 * cudaFuncGetAttributes report on every run. Kernel region untouched
 * (sha256 still ebd7f523...).
 *
 * WHAT 400-r2 FOUND, and what it overturned
 *   Raising the thread count to raise occupancy makes this kernel 6 to 7
 *   times SLOWER, and at every stride the BLOCK variants agree to within
 *   1%: the driver is stride, not block shape.
 *     stride  25,600  k/thr 35.0   2,120 ms
 *     stride  40,960  k/thr 21.9   3,849 ms   +82%
 *     stride  81,920  k/thr 11.0  10,699 ms  +405%
 *     stride 122,880  k/thr  7.3  16,242 ms  +666%
 *   Z2 held: at constant stride, BLOCK=64 is 1.07% FASTER and BLOCK=128 is
 *   6.54% slower (200 blocks over 80 SMs divides badly). Packaging is
 *   nearly neutral; thread count is not.
 *
 * A CORRECTION THAT MATTERS MORE THAN THE MEASUREMENT
 *   Revisions 396 through 399 repeatedly stated that 394f "balances
 *   cumulative per-thread work over the whole set". That was never checked.
 *   394f_permute_soa7.py's sched mode is a stable sort by (markctrl,
 *   ctrl0) -- schedule similarity. There is no stride in the tool and no
 *   balancing. What 394f actually buys is WARP COHERENCE: the 32 records
 *   sharing a warp are consecutive in the file and therefore have the same
 *   or adjacent control words, so the lanes follow the same path. That is
 *   exactly what 399 measured -- shuffling costs 35.2% and drops lanes from
 *   10.53 to 6.78 of 32.
 *   Warp coherence does not depend on stride, so it cannot be what breaks
 *   at larger strides. What changes with stride is resident threads per SM,
 *   and with them the local-memory working set. Hence r3.
 *
 * rev400-r2 -- identical to 400_kernel_maxd14.cu below the first #include
 * (whole code region sha256 gated). r2 exists only to rescale the harness:
 * 400 swept at N=20 and confirmed at N=21, which is a 45-minute run and no
 * way to debug a new harness. r2 shifts every N down one -- sweep at N=19
 * (2.1 s a run), confirm at N=20 (16.4 s), optional check at N=21 -- and
 * the whole thing lands in about 15 minutes. NPROF/NCONF/NBIG put it back
 * at production scale in one line.
 *
 * ONE CAVEAT THE SMALLER SCALE INTRODUCES: records per thread falls with N,
 * so the large-stride configurations lose more of 394f's balancing at N=19
 * (k=5.5 at stride 163,840) than they would at N=21 (k=12.4). The debug
 * scale is therefore BIASED AGAINST exactly the configurations the sweep is
 * looking for. A null result at N=19 does not refute the hypothesis; the
 * N=20 confirmation is what counts.
 *
 * rev400 -- ONE host-side knob: NQ_BLOCK. The kernel region is untouched
 * (sha256 still ebd7f523...) because BLOCK only ever reached the kernel as
 * blockDim.x and the launch configuration.
 *
 * WHY, from 399-r2's stall breakdown (N=20, excluding `selected`, which is
 * issue rather than stall):
 *     wait               45.05%   2.32 cycles per issue
 *     branch_resolving   26.80%   1.38
 *     long_scoreboard    13.98%   0.72
 *     no_instruction      7.57%   0.39
 *   N=19 gives the same ranking, so this is not an artefact of the proxy.
 *   `wait` is fixed-latency dependency stalling. Memory is 14%. That
 *   overturns the "L1-bound" reading 398-r2's Speed-of-Light numbers
 *   suggested: the L1 pipe is busy, but the warps are not waiting on it.
 *   With 2.43 of 12 warp slots per scheduler filled, there is nothing to
 *   hide even short latencies with.
 *
 * THE CEILING THAT WAS NEVER LIFTED
 *   On sm_86 an SM holds at most 16 blocks and 48 warps. BLOCK=32 makes a
 *   block exactly one warp, so 16 blocks/SM caps theoretical occupancy at
 *   33.3% however large the grid is -- and 800 blocks over 80 SMs reaches
 *   only 10 of those 16. MAX_BLOCKS has been swept before (394b, 394g);
 *   BLOCK has sat at 32 throughout, which is what actually holds the
 *   ceiling down. Registers do not: 37 per thread allows 52 warps.
 *
 * WHAT 400 DOES NOT ASSUME
 *   Raising warps also raises the resident local-memory footprint and cuts
 *   records per thread, which weakens 394f's balancing. Whether the net is
 *   positive is measured, not argued: every configuration is timed at N=20
 *   with three reps against the same baseline in the same session, the
 *   winner is confirmed at N=21, and ncu checks that occupancy actually
 *   rose and `wait` actually fell before any of it is believed.
 *
 * rev399-r2 -- NO code change. Byte-identical to 399_kernel_maxd14.cu below
 * the first #include; kernel region still the 395a r2 sha256 ebd7f523...
 *
 * WHAT 399 SETTLED, and what it lost
 *   Phase C, N=20, three reps each, every run oracle-MATCH:
 *     394f order (asis)  16,482.743 ms   spread 0.020%
 *     desc               16,548.483 ms   +0.399%
 *     asc                17,054.993 ms   +3.472%
 *     random shuffle     22,285.509 ms   +35.205%
 *   Record ORDER is worth 35.2%. 394f's schedule buys 26.0% over random.
 *   That is far past the 2% threshold X3 was registered at, so ordering is
 *   a live axis -- and X4 held: neither crude popcount sort beat 394f.
 *   Phase B says why: within a 32-record warp group, the variance of w_lo
 *   is 8.2% of the file-wide variance, so 394f already aligns warps on the
 *   schedule word. popcount(col) turned out to have zero variance at all --
 *   every record has the same number of placed queens -- so it is not a
 *   proxy for anything.
 *
 *   Phases A and D produced nothing: ERR_NVGPUCTRPERM. The 399 harness had
 *   the ncu permission probe and its sudo fallback abbreviated away to a
 *   bare command -v. That is a harness defect, not a machine problem; the
 *   same probe worked in 398-r2. So U5 -- the dominant stall reason -- is
 *   STILL unanswered, at the third attempt.
 *
 * WHY THE LOST MEASUREMENT IS NOW WORTH MORE
 *   The 35.2% swing is a calibration point. 398-r2 measured 10.53 of 32
 *   active threads per warp on the 394f order. If time were inversely
 *   proportional to lane utilisation, the shuffled order should show
 *     10.53 * 16,482.7 / 22,285.5 = 7.79 of 32.
 *   Measuring it puts a slope on the axis: how much time one more live lane
 *   is worth. Without that number, "lane utilisation is 32.9%" is a
 *   diagnosis with no price on it.
 *
 * AND A CHEAPER COST PROXY THAN GUESSWORK
 *   399's orderings sorted on popcount(free), which is a guess at the work
 *   per record. With stride >= records -- NQ_MAX_BLOCKS = 42784 at N=20 --
 *   each thread takes exactly one record and the output file becomes the
 *   per-RECORD solution count instead of a per-thread sum. That is a
 *   measured quantity, and sorting on it gives per-thread balance and
 *   intra-warp coherence at the same time: rank r lands on thread
 *   r mod stride, so every thread gets one record from each rank band and
 *   every warp gets 32 adjacent ranks.
 *
 * rev399 -- NO code change. Byte-identical to 398_r2_kernel_maxd14.cu below
 * the first #include; kernel region still the 395a r2 sha256 ebd7f523...
 *
 * WHAT 398-r2 MEASURED, on N=20 and N=19 with their own 394f schedules
 *   Avg. Active Threads Per Warp   10.53 / 32   (N=19: 10.25)
 *   sectors per local request       4.690 ld / 4.691 st  (N=19: 4.588)
 *   L1/TEX Cache Throughput        70.64%   <- the top pipe
 *   Compute (SM) Throughput        31.55%
 *   No Eligible                    60.53%   (N=21 measured 61.63%)
 *   Active Warps Per Scheduler      2.43    (N=21 measured 2.41)
 *   Warp Cycles Per Issued Instr    6.14
 *
 *   Two multiplicative losses on every local-memory access:
 *     lane utilisation      10.53/32 = 32.9%
 *     sector efficiency     84.2 B useful / 150.1 B moved = 56.1%
 *     combined                                              18.5%
 *   The kernel is L1-bound and the L1 traffic is the DFS stack in local
 *   memory: 33.7 TB of sector traffic in 16.4 s, about 2.05 TB/s, and
 *   164,000 local accesses per record.
 *
 *   The (a) volume vs (b) divergence fork posed by 397 was a false
 *   dichotomy. Both are the same wall seen from two sides: fewer bytes per
 *   frame would cut sectors roughly proportionally, and more live lanes
 *   would cut the waste per sector. 397's idea was sound; only its masking
 *   of rd was invalid.
 *
 * WHY LANE UTILISATION IS THE TARGET
 *   32.9% is the largest single inefficiency this project has measured. The
 *   likely mechanism is task-length divergence rather than branch-shape
 *   divergence: each thread runs process_one_task() to completion before
 *   taking its next record, so a warp's loop lasts as long as its longest
 *   lane and the rest idle.
 *   Which 32 records share a warp is decided entirely on the HOST. Thread
 *   tid takes records tid, tid+stride, tid+2*stride, ..., so at step k the
 *   32 lanes of warp w hold records [k*stride + w*32 .. +31] -- thirty-two
 *   CONSECUTIVE records in the scheduled file. Grouping is a property of
 *   the ordering, and the ordering is 394f's output.
 *   Record order is also safe to change: records are independent tasks and
 *   the result is their sum, so any permutation must produce the same
 *   total_sum. 399 exploits that -- every ordering it tries is still gated
 *   on the oracle.
 *
 * rev398-r2 -- NO code change. Byte-identical to 398_kernel_maxd14.cu below
 * the first #include; kernel region still the 395a r2 sha256 ebd7f523...
 *
 * WHY r2: 398's profiling plan needed the CRunner to run at N=20 and N=19,
 * and it does not. The dispatcher gates the mode-37 CRunner path on
 * "N >= 21", so -g 20 20 and -g 19 19 took the Codon GPU path instead --
 * correct answers (39,029,188,884 and 4,968,057,848, both ok) but no
 * CRunner log, no scheduled input, and nothing to profile. The first two
 * stages that build that input (constellation stream, soa_ref dump) live
 * inside the Codon binary, so no external script can produce it either.
 * r2 lowers that one bound. The .cu is untouched.
 *
 * rev398 -- NO code change. Byte-identical to 396_r2_kernel_maxd14.cu below
 * the first #include; the kernel region is back to the 395a r2 sha256
 * ebd7f523... 397 is DISCARDED: see below.
 *
 * WHY 397 FAILED, and what it taught
 *   397 repacked the DFS stack frame from 16 bytes to 12 by holding ld, rd
 *   and col as three 21-bit fields. ptxas confirmed the frame shrank
 *   208 -> 160 bytes with no new spills (37 -> 38 registers). But the
 *   equivalence gate -- both binaries over the full 2,025,282-record input,
 *   per-record output compared byte for byte -- rejected it before any
 *   timing was read: 397 produced total_sum 427,786,151,034 against the
 *   oracle 314,666,222,712.
 *
 *   The reason is structural and worth keeping. Every use of cur_ld is a
 *   LEFT shift and every use of cur_rd is a RIGHT shift:
 *     cur_ld : lines 611, 614, 733, 747   all <<
 *     cur_rd : lines 612, 615, 734, 748   all >>
 *   So bits of ld above the board mask move further up and are dead -- every
 *   use site covers them with bm. Bits of rd above the board mask move DOWN
 *   as the search descends and become live constraints several levels later.
 *   Masking rd drops constraints, which is exactly why 397 counted more
 *   solutions than exist.
 *
 *   With the true widths -- ld 20, rd 32, col 21, avail 21, depth 4 -- a
 *   frame needs 98 bits. Twelve bytes is 96. The packing route to testing
 *   the volume hypothesis is two bits short, and 398 does not pursue it.
 *
 * WHAT 398 DOES
 *   Measures instead of building. 397 was written before the diagnosis was
 *   complete, which is the mistake this project otherwise avoids. 398 goes
 *   back to the measurement that was deferred twice:
 *     - U5 is still unanswered. WarpStateStats has never once completed.
 *     - The (a) volume vs (b) divergence fork is still open, and it decides
 *       whether any packing work is worth doing at all.
 *   Both are answered by profiling a workload that ncu can actually finish.
 *   396 showed ncu succeeds on a 1.5 s kernel and fails on a 191 s one, so
 *   398 profiles N=20 (about 16 s) and N=19 (about 2 s), each with its own
 *   394f schedule and therefore balanced by construction -- unlike the
 *   record subsets that 396 and 396-r2 both had to reject.
 *
 * A CORRECTION CARRIED INTO THIS FILE
 *   Earlier notes in 397 said N=22/23 would need maxd16. That is wrong.
 *   select_static_maxd() returns 14 for required_maxd <= 14, and the rev372
 *   notes record that N=22 also has required_maxd=14, confirmed 3/3 in 366.
 *   N=22 runs on THIS kernel. N=23 has not been checked. So a packing that
 *   caps N at 21 would block the next target, not some distant one.
 *
 * rev396-r2 -- NO code change at all. Byte-identical to 396_kernel_maxd14.cu
 * below the first #include, gated by a sha256 of the whole code region.
 *
 * WHY r2 EXISTS: 396's proxy calibration (T1) FAILED, exactly as it was
 * designed to. Truncating the scheduled input to its first k rounds gave
 * 48.9-57.5 us/record against the full run's 65.765 -- 13% to 26% too
 * cheap, and non-monotonic in k. Differencing the prefix sums shows why:
 *   round 0        1471.2 ms      rounds 4-7     1577.7 ms/round
 *   round 1        1159.9 ms      rounds 8-15    1243.1 ms/round
 *   rounds 2-3     1188.1 ms      rounds 16-79   1773.5 ms/round
 *   global mean 1683.6 ms/round
 * The 394f schedule orders records, so the head of the file is the cheap
 * part and the tail carries the cost. A prefix is not a sample.
 *
 * r2 replaces truncation with STRATIFIED ROUND SAMPLING: take k rounds
 * spread evenly over all 79, not the first k. A round is 25,600 records --
 * exactly one per thread at stride 25,600 -- so sampling whole rounds
 * preserves the record-to-thread mapping and therefore the within-warp
 * divergence pattern exactly; only the trip count changes.
 *
 * r2 also adds a fallback: if stratified sampling still fails calibration,
 * the harness profiles the REAL full input one section at a time under a
 * time budget, starting with WarpStateStats. The deliverable of 396 is the
 * stall ranking, and it should not be blocked by a proxy question.
 *
 * rev396 -- NO code change at all. Byte-identical to
 * 395c_r6_kernel_maxd14.cu below the first #include; only this header note
 * differs, gated by a sha256 of the whole code region. Renamed so that the
 * four 396 artifacts carry one revision number.
 *
 * WHY 396 EXISTS
 *   395c closed with the production path at 133,192.071 ms (2:13.19), a
 *   400 ms / 0.299% gain adopted in r6 and verified by an alternating
 *   within-session A/B. More important than the gain: the noise floor is
 *   now 0.009-0.029% within a session and 0.005% ACROSS sessions. Every
 *   earlier optimisation decision on this kernel was made with a ruler
 *   somewhere between 0.3% and 1.6%.
 *
 *   So the bottleneck picture itself is due a re-measurement. 396 profiles
 *   the CURRENT kernel with ncu and produces a ranked stall breakdown. It
 *   changes nothing and is expected to speed nothing up; its output is the
 *   ranked list that decides what 397 attempts.
 *
 * TWO THINGS 396 DOES BEFORE IT PROFILES
 *   1. Calibrates the proxy. An N=21 full run is 133 s, far too long to
 *      replay under ncu, so the profile uses a truncated record set. But
 *      truncating changes k_per_thread (production: 2,025,282 / 25,600 =
 *      79.1 records per thread), and with it the loop and divergence
 *      behaviour. The harness sweeps k and picks the smallest one whose
 *      microseconds-per-record match the full run within 1%. A proxy that
 *      fails that test is not used.
 *   2. Measures the cost of measuring. Section count drives ncu replay
 *      count, which is not predictable from the section list. A one-section
 *      pilot runs first and the total is extrapolated from it; if the
 *      projection exceeds the budget the harness drops to a smaller proxy
 *      and says so, rather than hanging.
 *
 * A CAVEAT WORTH RECORDING
 *   ncu itself holds a CUDA context and device memory. 395c established
 *   that context count and device occupancy move this kernel by 0.3% to
 *   10%, so a profiled run is NOT in the production memory state and its
 *   wall time must not be compared with production timings. The counters
 *   and ratios are per-kernel and are what 396 reads; the wall clock under
 *   ncu is not evidence about anything.
 *
 * rev395c-r6 -- NO code change at all. Byte-identical to
 * 395c_r4_kernel_maxd14.cu below the first #include; only this header note
 * differs, and the harness gates that with a sha256 of the whole code
 * region (not just the kernel). Renamed so that the four r6 artifacts carry
 * one revision number, and because the r6 dispatch table now names this
 * binary with a non-empty env_prefix.
 *
 * WHY r6 EXISTS
 *   395c-r5 measured, on the real -g path and with all six pre-registered
 *   predictions holding:
 *     G0  -g 21 21, nothing extra          133,585.359  free_mb 22,018
 *     Gh  + one idle holder process        133,179.047  free_mb 21,762
 *     Gx  + NQ_EXTRA_CTX=1                 133,206.172  free_mb 21,762
 *     Gxb replicate of Gx                  133,172.016  free_mb 21,762
 *   |Gx - Gh| = 0.020%: a context in another process and a context in ours
 *   are indistinguishable on the production path too. The gain over G0 is
 *   0.309%, i.e. 413 ms, and the claim rule fixed before the run
 *   (>=0.20% and replicated within 0.05%) was met.
 *
 *   r6 turns that into the shipped default by putting NQ_EXTRA_CTX=1 in the
 *   dispatch table's env_prefix -- in the table, not in this binary's
 *   default, so that every run records which state it was in via
 *   [crunner-config] env_prefix= and dispatch.log. NQ_EXTRA_CTX stays 0 when
 *   unset, so a direct run is unchanged and stays usable as a control.
 *
 * KNOWN FRAGILITY, recorded deliberately
 *   r5 also swept the neighbourhood and found the fast window is a NARROW
 *   NOTCH, not a basin:
 *     +0 MB 133,561 | +128 MB 133,993 | +255 MB 133,181 | +384 MB 134,074
 *     | +512 MB 133,854 | +1024 MB 134,310
 *   Both neighbours of the optimum are slower than adding nothing at all,
 *   and the window is under 128 MiB wide. What lands us in it is that one
 *   CUDA context happens to cost 255 MiB on this driver. So this 413 ms is
 *   a property of THIS configuration, not a principle:
 *     - a driver update that changes per-context overhead moves the notch;
 *     - ANY change to this binary's own device footprint moves us out of it.
 *   maxd16 for N=22/23 will allocate substantially more, so the notch must
 *   be re-measured there before any of this is assumed to carry over.
 *
 * rev395c-r4 -- IDENTICAL to 395c_r3_kernel_maxd14.cu except for the
 * NQ_EXTRA_CTX treatment (search for EXTRA CONTEXTS below), which is inert
 * unless NQ_EXTRA_CTX is set to a positive value. Needs -lcuda at link time
 * (driver API). The __global__ kernel and process_one_task() remain
 * byte-identical to 395a r2 / 395c / r2 / r3.
 *
 * rev395c-r3 -- IDENTICAL to 395c_r2_kernel_maxd14.cu except for the
 * NQ_PAD_MB self-pad (search for SELF-PAD below), which is inert unless
 * NQ_PAD_MB is set to a positive value. The __global__ kernel and
 * process_one_task() remain byte-identical to 395a r2 / 395c / r2.
 *
 * rev395c-r2 -- IDENTICAL to 395c_kernel_maxd14.cu except for one added
 * host-side diagnostic block ("[gpu-mem]" / "[gpu-mem-base]", search for
 * PLACEMENT PROBE below). The __global__ kernel and process_one_task()
 * are byte-identical to 395c, which is byte-identical to 395a r2; the
 * harness gates this with a sha256 of the kernel region. The probe runs
 * after every cudaMalloc and before ev_h2d_start, allocates nothing, and
 * therefore changes neither placement nor any timed region. Its purpose
 * is to let the D0/D1/D2 cells be distinguished by device ADDRESS, not
 * only by elapsed time.
 *
 * rev363 -- CUDA C port of kernel_dfs_iter_gpu_maxd14 (Open Objectives
 * item 6), per 362_kernel_port_spec.md. This is the sole GPU kernel
 * used on the selected_maxd==14 execution path; kernel_dfs_iter_gpu_
 * maxd16/18/20/21 remain out of scope (334-onward convention).
 *
 * The per-task body (720-1028 of 360Py/361Py/362Py) is factored into
 * process_one_task(), qualified HOSTDEV (see below) so that:
 *   - under nvcc (__CUDACC__ defined): HOSTDEV expands to
 *     "__host__ __device__", and the real __global__ kernel below
 *     calls it once per constellation inside the grid-stride loop.
 *   - under plain gcc/cc (__CUDACC__ undefined, no CUDA toolkit
 *     required): HOSTDEV expands to nothing, __global__/__device__/
 *     threadIdx/blockIdx are stubbed out by the #else branch below,
 *     and main() (also #ifndef __CUDACC__) drives process_one_task()
 *     directly over a dumped SoA input file for CPU-side cross-
 *     validation against a Python re-execution of the literal Codon
 *     kernel source, mirroring the method 361 already used
 *     successfully for build_soa_for_range()+symmetry().
 * This is a single source of truth: the exact same per-task logic
 * ships to the GPU and is what gets tested here, not a hand-copied
 * approximation of it.
 *
 * Every variable name below is kept identical to the Codon source
 * (schedule_lo, schedule_hi, child_jmark_mask, future_check_mask,
 * terminal_parent_depth, terminal_is_base14, root_action, pr_*, etc.)
 * so the two can be diffed side-by-side by eye, per project
 * discipline (see 361_soa_derive.c for the established pattern).
 *
 * RISK NOTE (358/359, carried forward from 362 spec section 2): the
 * push guard `if (cur_avail != 0)` immediately before every stack
 * push is ported here as a completely literal 1:1 translation, with
 * NO shape change. Do not touch this branch's form until +-3%
 * equivalence against the 356 anchor (393.404s) is confirmed on real
 * hardware, and even then treat any nvcc-side experiment as
 * unverified by the Codon-side findings (n=2 observations on a
 * different backend).
 *
 * Build (device, on cudacodon):
 *   /usr/local/cuda/bin/nvcc -O3 -arch=sm_86 -o 395c_kernel_maxd14 395c_kernel_maxd14.cu
 * Run (device):
 *   ./395c_kernel_maxd14 <N> <in_soa7_bin> <out_results_bin> [expected_total]
 *   e.g. ./395c_kernel_maxd14 21 constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin \
 *          /tmp/gpu_results.bin 314666222712
 *   395a: NQ_MAX_BLOCKS=800 ./395c_kernel_maxd14 21 <in> <out> 314666222712
 * Build (host-only CPU test, no CUDA toolkit needed, this sandbox):
 *   gcc -O2 -Wall -Wextra -x c -o 395c_kernel_maxd14_cputest 395c_kernel_maxd14.cu -lm
 * Build (host-only CPU test, OpenMP-parallelized outer loop):
 *   gcc -O2 -fopenmp -Wall -Wextra -x c -o 395c_kernel_maxd14_cputest_omp 395c_kernel_maxd14.cu -lm
 *   (394b: "-x c" moved BEFORE the source file in both gcc lines -- the
 *   389 header's order fails on gcc 13.3.0 with "file format not
 *   recognized"; noticed and recorded in 392, fixed in the header here.)
 *
 * r2 DIAGNOSTIC INSTRUMENTATION (CPU-test build only, #ifndef
 * __CUDACC__, zero effect on the real __global__ kernel): the r1
 * CPU-test binary hung indefinitely on Suzuki's real N=21 data
 * (2,025,282 records) after passing synthetic-only cross-validation.
 * The synthetic test data's validity filter only checked the three
 * shift-safety conditions build_soa_for_range() itself needs (see
 * 361_soa_derive.c), never verifying that the resulting SCHEDULE DEPTH
 * (child_jmark_mask/terminal_depth's precursor, walked in the
 * precompute phase above) actually reaches values near MAXD14=14 --
 * i.e. the exact regime this kernel exists to handle, and the exact
 * regime the r1 test suite never exercised. r2 adds: (1) a bounds
 * check immediately before each of the two stack pushes, aborting
 * with the offending record's index and field values if stack_ptr
 * would exceed the 26-slot (13-ancestor) array; (2) a 1,000,000-
 * iteration hard cap on the schedule-precompute loop and a
 * 50,000,000-iteration cap on the main DFS loop, each aborting with
 * full diagnostic state if hit; (3) wall-clock timing (elapsed/rate)
 * on the progress heartbeat, plus a per-record slow-record warning.
 * None of this changes process_one_task()'s actual arithmetic or
 * control flow on the non-error path. It turned out the real N=21
 * hang was NOT a bug at all -- the schedule-precompute cap never
 * fired (confirmed via 363_filter_maxd14_only.py: every real N=21
 * record is exactly depth=14, none dropped), and the main-loop cap
 * never fired either: it was genuinely still running, just extremely
 * slowly, because a single CPU thread doing serially what the GPU
 * does across 15,488 parallel threads is fundamentally ~4-5 orders of
 * magnitude slower for this workload. r2 also adds an optional OpenMP
 * build (#ifdef _OPENMP) parallelizing the CPU-test harness's outer
 * per-record loop (process_one_task() itself is untouched) as a
 * partial mitigation, purely for faster CPU-side validation runs --
 * this has no bearing on the real kernel's behavior or performance.
 *
 * 364 ADDITION: a host-side GPU runner (main(), #ifdef __CUDACC__
 * only) that uploads a SoA7 input file (same 7-field format the CPU
 * test harness and 363_filter_maxd14_only.py use) plus META_NEXT to
 * device memory, launches kernel_dfs_iter_gpu_maxd14 with the
 * unchanged production 32x484 grid/block config, downloads results,
 * sums them, times each phase (H2D/kernel/D2H) via cudaEvent, and
 * optionally checks the total against an expected value. This is a
 * single-shot, non-chunked run: it establishes real-hardware
 * correctness first; wiring it into the exact 3-chunk measure2
 * protocol for a true +-3% comparison against the 356 anchor
 * (393.404s) is deferred to a later revision once correctness here is
 * confirmed. Nothing outside this new host-side main() differs from
 * 363 (r2) -- process_one_task() and the __global__ kernel itself are
 * byte-identical.
 *
 * 388 RENAME (pure rename, zero code change): per Suzuki's explicit
 * request, CRunner binaries referenced by crunner_dispatch_table()
 * (385Py onward) should carry the CURRENT revision's number rather
 * than a past revision's, so each revision stays self-contained
 * instead of silently depending on an old file by reference. This
 * file is renamed from 364_kernel_maxd14.cu to 388_kernel_maxd14.cu
 * with ONLY the header's illustrative build/run command examples
 * updated to match (5 occurrences, all in this comment block, lines
 * 42-50) -- everything from the first #include onward, including
 * process_one_task() and the __global__ kernel, is confirmed
 * byte-identical to 364_kernel_maxd14.cu by direct diff. Real-hardware
 * confirmed 2026-09-07: nvcc build under this filename succeeded,
 * N=21 total=314666222712 kernel_ms~=201237, matching 364's own
 * anchor.
 *
 * 389 RENAME (pure rename, zero code change, same reasoning as 388's
 * own rename note directly above -- this is now the standing policy
 * for every future revision, not a one-off): renamed from
 * 388_kernel_maxd14.cu to 389_kernel_maxd14.cu. Only the header's
 * illustrative build/run command examples were updated (the same 5
 * occurrences), plus this paragraph. Code region confirmed byte-
 * identical to 388_kernel_maxd14.cu (and therefore to 364's) by direct
 * diff. NOT YET real-hardware built under this filename.
 *
 * 394b CHANGE (host-side launch configuration only; kernel byte-
 * identical): derived from 389_kernel_maxd14.cu. Three edits, all in
 * main() under #ifdef __CUDACC__ -- process_one_task() and the
 * __global__ kernel are untouched and compile to the same 472 SASS
 * instructions 393 stage3 / 394a observed:
 *   (1) MAX_BLOCKS becomes an int initialised to 484 and overridable
 *       at run time via the environment variable NQ_MAX_BLOCKS
 *       (range-checked, [1,65535]; unset or empty = 484 = 389 behaviour
 *       exactly). stride = BLOCK*MAX_BLOCKS follows, as before. stride
 *       was ALREADY a kernel argument, so no kernel change is needed.
 *   (2) a "[gpu-config] BLOCK=.. MAX_BLOCKS=.. stride=.. threads=..
 *       k_per_thread_max=.." line is printed to stderr right after
 *       "[gpu-run]", so every log is self-describing.
 *   (3) "block= max_blocks= stride=" are APPENDED to the end of the
 *       "[gpu-run-done]" stdout line. The existing total_sum= /
 *       kernel_ms= fields are unchanged and stay in place, so the
 *       Codon side's key=value parser (crunner_parse_result) is
 *       unaffected. 394b's sweep harness drives this binary directly
 *       and does not go through the dispatcher at all.
 * Why: 393-9. ncu measured Active Warps Per Scheduler = 1.51 against a
 * hardware maximum of 12 and a 4-warp ceiling for this BLOCK=32 config.
 * 1.51 = 484 blocks / (80 SMs x 4 schedulers) exactly -- the grid is
 * simply too small to occupy the machine. 484x32 dates from before
 * K-batching (292) decoupled grid size from chunk size; only K has been
 * swept since. 394b sweeps MAX_BLOCKS in {484, 968, 1280, 1936} with
 * K=48 untouched. 1280x32 = 40,960 threads is the L1-footprint-limited
 * target (16 warps/SM x 32 x 208 B = 104 KB of 128 KB) and happens to
 * make 40,960 x 48 = 1,966,080 ~= all of N=21 in one launch.
 * Real-hardware confirmed 2026-09-08 (394b r1/r2): default config
 * reproduces 389 (201,231 / 201,237 ms, oracle MATCH); NQ_MAX_BLOCKS=968
 * gives 163,060..163,197 ms (-18.9%, three runs within 0.08%).
 *
 * 394c RENAME (header only, zero code change): 394b_kernel_maxd14.cu ->
 * 394c_kernel_maxd14.cu. The code region is byte-identical to 394b's
 * (and the kernel region to 389's). 394c's change is on the Codon side
 * (bench_mode=39 feeds this binary the chunkshape148-REORDERED input and
 * sets NQ_MAX_BLOCKS to the shaping stride); nothing here needed to
 * move. Real-hardware confirmed 2026-09-08 (394c factorial): A=201,236
 * (raw, 484), B=261,060 (reordered, 484, +29.7%), C=160,528 (raw, 968),
 * D=158,955 (reordered-without-iter_sort, 968). All four oracle MATCH.
 *
 * 394d RENAME (header only, zero code change): 394c_kernel_maxd14.cu ->
 * 394d_kernel_maxd14.cu. Code region byte-identical to 394c/394b, kernel
 * region to 389. 394d's change is on the Codon side (bench_mode=39 gains
 * bucket_run / iter_sort / input_stage knobs to decompose cell B).
 * Real-hardware confirmed 2026-09-08 (394d ladder, 484): raw 201,238;
 * base-only 296,902 (+47.5%); +scorestripe 295,850; +bucket_run 288,149;
 * +iter_sort=1 258,831; +isort9 261,063 (= 394c B to 0.001%). All MATCH.
 *
 * 394e RENAME (header only, zero code change): 394d_kernel_maxd14.cu ->
 * 394e_kernel_maxd14.cu. Code region byte-identical to 394d/394c/394b,
 * kernel region to 389. 394e drives this binary directly at
 * NQ_MAX_BLOCKS 483/484/485 on inputs shaped for 484, to separate an
 * intra-warp mechanism from an inter-thread (launch-tail) one.
 * Real-hardware confirmed 2026-09-08 (394e): raw 201,234 / 200,061 at
 * 484/485; base 296,899 / 282,374 / 290,851 at 484/485/483 -> the
 * penalty survives the stride shift: intra-warp (M1).
 *
 * 394f RENAME (header only, zero code change): 394e_kernel_maxd14.cu ->
 * 394f_kernel_maxd14.cu. Code region byte-identical to 394e..394b, kernel
 * region to 389. 394f drives this binary on permutations of the raw
 * input (random / state-sorted / free-sorted / schedule-sorted).
 * Real-hardware confirmed 2026-09-08 (394f, 484): raw 201,238; random
 * +44.2%; (col,ld,rd)-sorted +20.8%; free-count-sorted +21.2%;
 * schedule-sorted (stable) -1.71% -- the first order to beat raw.
 *
 * 394g RENAME (header only, zero code change): 394f_kernel_maxd14.cu ->
 * 394g_kernel_maxd14.cu. Code region byte-identical to 394f..394b,
 * kernel region to 389. 394g sweeps MAX_BLOCKS 704/800/864/928 (+484/968
 * anchors) on raw and on the L3 input.
 * Real-hardware confirmed 2026-09-08 (394g): raw 484 201,240 | 704
 * 153,619 | 800 146,585 | 864 158,390 | 928 151,444 | 968 163,133; L3 at
 * 800 = 139,404 (-30.7% vs the 389 anchor). All MATCH.
 *
 * 395a -- FIRST KERNEL CHANGE SINCE 364. process_one_task() main loop:
 * the nibble is split into `block_code = nibble_op & 7u` and
 * `fc_flag = nibble_op & 8u` immediately after extraction, and those two
 * scalars are what the block_code branch and the future check consume.
 * Nothing else in the kernel moves. Motivation and the evidence are in
 * the comment at the change site and in 394a_README_append.md (the
 * duplicated extraction carried 4.09% of samples). Semantics are
 * identical: both consumers read the same bits of the same nibble.
 * r1 RESULT (2026-09-08, real hardware): oracle MATCH, CPU-harness
 * per-record results identical to 394g on 2,048 real records, but
 * kernel_ms 139,527 / 139,542 vs the 394g control's 139,443 / 139,396
 * (+0.07%): the hoist alone did NOT change what nvcc emits.
 * r2: the schedule is materialised once per task as a 64-bit value
 * (schedule64, loop-invariant) and the main loop extracts its nibble
 * with a single funnel shift + AND, replacing the cur_depth<8 test, two
 * shifts and a select. This removes the predicated pair regardless of
 * the compiler's rematerialisation choice. Semantics unchanged
 * (schedule_depth <= 14 -> shift amount <= 52). The root fast path's
 * `schedule_lo & 15u` (depth 0) is untouched. Push guard untouched.
 * 395a_validate.sh checks the SASS with ncu when sudo is available and
 * always checks the N=21 oracle.
 * r2 RESULT (2026-09-08): oracle MATCH; SASS still 472; the cur_depth<8
 * predication is gone but nvcc still rematerialises the extraction
 * (2 x SHF.R.U64); -0.2% vs the 394g control. Safe, neutral, kept.
 *
 * 395b (REVERTED here) tried a register-resident top of the explicit
 * stack: +3.5% at 800x32 (144,032 vs 139,166 direct), +5.2% at 484. The
 * two extra `if (save_sp != 0u)` guards around push/pop are control-flow
 * shape changes in the hottest region -- the same class that failed in
 * 240, 266-269, 273, 326, 358 and 359. Seven for seven: kernel-local
 * control-flow edits are CLOSED as an axis for this kernel.
 *
 * 395c: kernel region is byte-identical to 395a r2 (the last confirmed-
 * safe kernel). Host side keeps the 395b policy default (NQ_MAX_BLOCKS
 * default 800). 395c's measurement is not about the kernel at all: it
 * isolates why the same binary on the same file runs ~4% faster when
 * launched by the Codon dispatcher than directly (395a: 133,580 vs
 * 139,179; 395b: 138,650 vs 144,032) -- see 395c_validate.sh.
 * NOT YET real-hardware built under this filename.
 * Also carries the 394b/394c/394f/394g production parameters, which live
 * on the Codon side (395aPy: MAX_BLOCKS 800 by default, passed via
 * NQ_MAX_BLOCKS; input in the L3 schedule-sorted order). This binary's
 * own NQ_MAX_BLOCKS default stays 484 for direct-invocation continuity.
 * NOT YET real-hardware built under this filename.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __CUDACC__
#define HOSTDEV __host__ __device__
#else
#define HOSTDEV
/* Stubs so this file parses as plain C when not compiled by nvcc.
 * None of these are exercised outside the #ifdef __CUDACC__ guarded
 * __global__ kernel and its launch machinery below. */
#define __restrict__
#endif

/* ---------------------------------------------------------------------
 * Constants -- 13 bitmasks (362 spec section 3) and the 28-element
 * meta_next table (362 spec section 4). Values unchanged from Codon.
 * ------------------------------------------------------------------- */
static const uint32_t IS_BASE_MASK        = 69222408u;
static const uint32_t IS_JMARK_MASK       = 4u;
static const uint32_t IS_MARK_MASK        = 199209203u;
static const uint32_t IS_P5_MASK          = 3840u;
static const uint32_t SEL2_MASK           = 34742338u;

static const uint32_t BLOCK_CODE_B0_MASK  = 173707345u;
static const uint32_t BLOCK_CODE_B1_MASK  = 12689458u;
static const uint32_t BLOCK_CODE_B2_MASK  = 18088064u;

static const uint32_t OP_STEP3_MASK       = 24u;   /* codes 3,4 */
static const uint32_t OP_ADD1_MASK        = 32u;   /* code 5 */
static const uint32_t OP_BL1_MASK         = 12u;   /* codes 2,3 */
static const uint32_t OP_BL2_MASK         = 16u;   /* code 4 */
static const uint32_t OP_KN3_MASK         = 18u;   /* codes 1,4 */
static const uint32_t OP_KN4_MASK         = 8u;    /* code 3 */
/* 408 (T2): per-code table, byte(code) = (kn3 << 1 | kn4) << 4 | (addv | bLi) << 2 | step.
 * Built from the six OP_* masks above (408_compile_search.sh generator). */
static const uint64_t MARK_T64 = 0x0202062B17062202ULL;

static const uint8_t META_NEXT[28] = {
    1,2,3,3,2,6,2,2,0,4,5,7,13,14,14,14,17,14,14,20,21,21,21,25,21,21,26,26
};

#define MAXD14_ANCESTOR 13
/* 403: the 12-byte frame for N <= 22, using two provably dead bits.
 *   ld's bit N-1 is dead: the saved ld is only ever used as (ld|bit) << step
 *   with step >= 1, then masked with bm, so bit N-1 leaves the board. ld
 *   therefore needs N-1 bits (<= 21).
 *   rd's bit 0 is dead: the saved rd is only ever used as (rd|bit) >> step
 *   with step >= 1, so bit 0 is shifted out. rd therefore needs 31 bits.
 *   403-r5 ("403b" spelling of the same 96-bit budget):
 *   word A (u64) = col(22) | avail(22) << 22 | ld[1..20] << 44   (64 bits)
 *   word B (u32) = (rd & ~1) | ld[0]                              (32 bits)
 *   (403 .. 403-r3 held ld[0..19] in A and ld[20] in B's bit 0; the split
 *   at the TOP of ld cost ld>>20, &1, and a <<20 on pop. Splitting at the
 *   BOTTOM lets every move be a shift the compiler already emits plus one
 *   LOP3 bit-select, and cur_rd is read back unmasked: its bit 0 carries
 *   ld[0], which is dead for rd.)
 *   22 + 22 + 21 + 31 = 96 bits = 12 bytes, valid for N <= 22. (402 used
 *   3 x 21 bits and was N <= 21 only.) Both main()s refuse N > 22 right after
 *   parsing N, before opening any file. Both dead-bit claims are gated by the
 *   harness: CPU per-record equality at N=21 and N=22 and the full-input
 *   per-thread equality at N=21, before any timing is read. */
#define PACK403_WIDTH 22
#define PACK403_MASK  ((1u << PACK403_WIDTH) - 1u)     /* col, avail: 22 bits */
/* 403-r5: PACK403_LDLO (ld bits 0..19 in word A) is gone -- word A now holds
 * ld >> 1 (bits 1..20) and word B holds ld bit 0 in rd's dead bit 0. */
/* 403-r2: BOTH 12-byte layouts live in this file and are selected per N by
 * the host (N <= 21 -> 402 layout, N = 22 -> 403 layout). process_one_task
 * takes the layout as a parameter; every caller passes a compile-time
 * constant (the __global__ kernel is a template instantiated twice, the
 * CPU harness passes the host's choice), and process_one_task is force-
 * inlined, so each instantiation contains ONE layout and no runtime branch.
 *   402 layout: word A = ld[0..20] | col << 21 | avail << 42 ; word B = rd.
 *   403 layout: word A = col | avail << 22 | ld[1..20] << 44 ; word B =
 *               (rd & ~1) | ld[0]   (403-r5 spelling; see the 403 note above).
 * NQ_LAYOUT=402|403|auto (default auto) overrides the host's choice; 402
 * with N = 22 is refused (rc=3). */
#define PACK_LAYOUT_402 402
#define PACK_LAYOUT_403 403
#define PACK402_WIDTH 21
#define PACK402_MASK  ((1u << PACK402_WIDTH) - 1u)     /* ld, col, avail: 21 bits */
/* 413: the N=23 layout. col and avail are stored WITHOUT their two constant top
 * bits (N-2, N-1: always 1 in col, always 0 in avail), ld without its dead bit
 * N-1, rd without its dead bit 0 (see the rev413 header note). */
#define PACK_LAYOUT_423 423
#define PACK423_MAXN    23
#define PACK423_WIDTH   21
#define PACK423_MASK    ((1u << PACK423_WIDTH) - 1u)   /* col, avail: 21 bits */
#define PACK423_ANCESTOR 14                            /* required_maxd 15 -> 14 frames */
/* 415: the N=24 layout. 403's A word (col 22 | avail 22 | ld[1..20]) with the two
 * constant col bits restored on pop (as 423) and avail masked to 22 bits. ld bits
 * N-3.. are dead (see the rev415 header note). */
#define PACK_LAYOUT_424 424
#define PACK424_MAXN    24
#define PACK424_WIDTH   22
#define PACK424_MASK    ((1u << PACK424_WIDTH) - 1u)   /* col, avail: 22 bits */
#define PACK424_ANCESTOR 15                            /* required_maxd 16 -> 15 frames */
/* 416: the N >= 25 layout, measured at N = 24. No avail field: the frame keeps the index
 * of the last bit taken (5 bits) and pop recomputes avail = ~(ld|rd|col) & (~1 << idx)
 * (see the rev416 header note). col[0..26] | idx << 27 in the low word, ld >> 1 in the
 * high word (dead bits included, unmasked); B as in 403-r7. Exact for N <= 29. */
#define PACK_LAYOUT_425 425
#define PACK425_WIDTH   27
#define PACK425_MASK    ((1u << PACK425_WIDTH) - 1u)   /* col: 27 bits; idx in bits 27..31 */
#define PACK425_IDXSHIFT 27
#define PACK425_MAXN    25                             /* 417: N = 25 (required_maxd 17 -> 16 frames); N = 26 needs 17 frames */
#define PACK425_ANCESTOR 16                            /* 417: was 15 (416, the N = 24 comparison); required_maxd 17 -> 16 frames */
#define LAYOUT_ANC(L)   (((L) == PACK_LAYOUT_425) ? PACK425_ANCESTOR : ((L) == PACK_LAYOUT_424) ? PACK424_ANCESTOR : ((L) == PACK_LAYOUT_423) ? PACK423_ANCESTOR : MAXD14_ANCESTOR)
#define LAYOUT_MASK(L)  (((L) == PACK_LAYOUT_402) ? PACK402_MASK : ((L) == PACK_LAYOUT_423) ? PACK423_MASK : ((L) == PACK_LAYOUT_424) ? PACK424_MASK : ((L) == PACK_LAYOUT_425) ? PACK425_MASK : PACK403_MASK)
#ifdef __cplusplus
#define POT_ANC         LAYOUT_ANC(layout)             /* template constant */
#else
#define POT_ANC         PACK425_ANCESTOR               /* plain C: the largest (= PACK424_ANCESTOR); the overflow check uses LAYOUT_ANC */
#endif
#ifdef __CUDACC__
#define POT_FORCEINLINE __forceinline__
#else
#define POT_FORCEINLINE inline __attribute__((always_inline))
#endif
/* 403-r2d: the layout is a TEMPLATE parameter of process_one_task and the
 * three stack sites use `if constexpr`, so the discarded layout is not even
 * instantiated: the 402 instantiation's AST is 402_r5's (no dead branch for
 * the front end to fold, which is what re-ordered the PTX in 403-r2/r2c).
 * The plain-C CPU harness (gcc -x c) has no templates: there the layout is a
 * runtime parameter and a plain `if`, exactly as in 403-r2. */
#ifdef __cplusplus
#define POT_TEMPLATE      template <int layout>
#define POT_LAYOUT_PARAM
#define POT_TARGS(L)      <L>
#define POT_LAYOUT_ARG(L)
#define LAYOUT_IF(c)      if constexpr (c)
#else
#define POT_TEMPLATE
#define POT_LAYOUT_PARAM  , const int layout
#define POT_TARGS(L)
#define POT_LAYOUT_ARG(L) , L
#define LAYOUT_IF(c)      if (c)
#endif

/* ---------------------------------------------------------------------
 * 423: process_one_task_mrv -- the same per-record count as process_one_task, searched in a different
 * ORDER: at every node the row with the fewest candidates is taken next (ties: lowest row slot), a column
 * that no remaining row can take kills the node (column cover), and a column that exactly one row can take
 * forces that row (see the rev423 header note; CPU probe rule 15 of 2026-11-18).
 *
 * State (no per-level copies):
 *   rw[j]   per-record, static: row slot j's candidate columns against the PRE-PLACED queens only (the
 *           host's ld/rd/col, the mark rows' extra diagonals, the j-mark and base-14 exclusions -- built
 *           once per record below, by walking the schedule exactly as the DFS does) | pos << 27, pos = the
 *           row's distance from the root row (marks skip 2 or 3 rows). Bits 0..N-1 hold the columns, so
 *           N <= 27; MRV_MAXN keeps it at 25 for this revision.
 *   fcol    free columns (32 bit)            alive   row slots still to place (32 bit)
 *   dA,dB   the two diagonals of the queens placed by the search, absolute: a queen at (pos p, column i)
 *           sets dA bit i + p and dB bit i - p + 32. Row at pos q is attacked on column s - q by dA bit s
 *           and on column t - 32 + q by dB bit t:
 *             cand(row) = rw & fcol & ~( lo32(dA >> q) | hi32(dB << q) )
 *   frame   16 bits per placed queen: row slot (5) | column index (5) | "no sibling left" (1) | pos (5).
 *           Pop clears the queen's four bits; the remaining candidates of that row are recomputed from the
 *           restored state and cut above the last taken column (the 425 idea, 416).
 * A child is evaluated from a TENTATIVE state held in registers and only committed (frame pushed) when it
 * survives, so a dead child costs no local store.
 *
 * Counting: a leaf is a node with one row left; it adds popcount(candidates). The DFS adds 1 per placement
 * of all rows but the last whose last row keeps >= 1 candidate. The two agree when the last row can never
 * have two candidates, i.e. when the rows' static candidates cover at most as many columns as there are
 * rows -- gated over every record by 423_rows_scan (HARD) and by the per-record / per-thread equalities.
 * ------------------------------------------------------------------- */
#ifndef QMRV_N26
#define QMRV_N26 0            /* 469: 1 = the N = 26 binary (19 row slots, N <= 26, qmrv only). 0 = 468's kernel. */
#endif
#ifndef QMRV_N27
#define QMRV_N27 0            /* 470: 1 = the N = 27 binary (20 row slots, N <= 27, qmrv only). 0 = 469's two kernels. */
#endif
#if QMRV_N26 && QMRV_N27
#error "470: QMRV_N26 and QMRV_N27 are two binaries; set one"
#endif
#if QMRV_N27
#define MRV_MAXROWS 20        /* N = 27: schedule depth 19 -> 20 row slots (root row + depths 0..18) */
#define MRV_MAXN    27        /* the last N of this row word: candidates are bits 0 .. 26 */
#elif QMRV_N26
#define MRV_MAXROWS 19        /* N = 26: schedule depth 18 -> 19 row slots (root row + depths 0..17) */
#define MRV_MAXN    26
#else
#define MRV_MAXROWS 18        /* N = 25: schedule depth 17 -> 18 row slots (root row + depths 0..16) */
#define MRV_MAXN    25
#endif
#ifndef MRV_SWITCH
#define MRV_SWITCH  0         /* nodes with <= MRV_SWITCH rows left scan only their two highest row slots (no cover, no forcing); 0 = never */
#endif
#ifndef MRV_FORCED
#define MRV_FORCED  1         /* 1: a column offered by exactly one row forces that row */
#endif
#if !defined(__CUDACC__) && defined(MRV_STATS)
static uint64_t mrv_st_rows, mrv_st_children, mrv_st_commits, mrv_st_force_rows, mrv_st_leaves, mrv_st_leaf_multi, mrv_st_pops, mrv_st_repops;
#define MRV_COUNT(x) ((x)++)
#else
#define MRV_COUNT(x) ((void)0)
#endif

HOSTDEV POT_FORCEINLINE
static uint32_t mrv_bfind(uint32_t x) {          /* index of the highest set bit, x != 0 */
#ifdef __CUDACC__
    uint32_t r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
#else
    return 31u - (uint32_t)__builtin_clz(x);
#endif
}

HOSTDEV POT_FORCEINLINE
static uint32_t mrv_cand(uint32_t w, uint64_t dA, uint64_t dB, uint32_t fcol) {
    const uint32_t q = w >> 27;
    return w & fcol & ~((uint32_t)(dA >> q) | (uint32_t)((dB << q) >> 32));
}

/* One pass over the rows of a node. Returns 0 when the node is dead, else 1 with the row to branch on
 * (*out_row, its pos in *out_pos) and the candidates to try there (*out_av, non-zero). */
HOSTDEV POT_FORCEINLINE
static uint32_t mrv_scan(const uint32_t *rw, uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive,
                         uint32_t *out_row, uint32_t *out_pos, uint32_t *out_av) {
    uint32_t once = 0, twice = 0, key = 0xFFFFFFFFu, c, a = alive;
#if MRV_SWITCH > 0
    const uint32_t full = ((uint32_t)__builtin_popcount(alive) > (uint32_t)MRV_SWITCH) ? 1u : 0u;
    if (full == 0u) {
        const uint32_t t1 = 1u << mrv_bfind(alive);
        const uint32_t r1 = alive ^ t1;
        a = t1 | ((r1 != 0u) ? (1u << mrv_bfind(r1)) : 0u);
    }
#else
    const uint32_t full = 1u;
#endif
    do {
        const uint32_t jj = mrv_bfind(a);
        a ^= 1u << jj;
        c = mrv_cand(rw[jj], dA, dB, fcol);
        MRV_COUNT(mrv_st_rows);
        twice |= once & c;
        once |= c;
        const uint32_t k = ((uint32_t)__builtin_popcount(c) << 5) | jj;
        if (k < key) key = k;
    } while (a != 0u && c != 0u);
    if (c == 0u) return 0u;                                   /* a row with no candidate */
    if (full != 0u && (fcol & ~once & ~1u) != 0u) return 0u;  /* a free column no row can take (column 0 exempt: j-mark / base 14) */
    uint32_t row = key & 31u;
    uint32_t w = rw[row];
    uint32_t av = mrv_cand(w, dA, dB, fcol);
#if MRV_FORCED
    const uint32_t uniq = once & ~twice & ~1u;                /* columns offered by exactly one row */
    if (full != 0u && uniq != 0u && (key >> 5) > 1u) {
        uint32_t u, jj;
        a = alive;
        do {
            jj = mrv_bfind(a);
            a ^= 1u << jj;
            w = rw[jj];
            u = mrv_cand(w, dA, dB, fcol) & uniq;
            MRV_COUNT(mrv_st_force_rows);
        } while (u == 0u && a != 0u);
        if ((u & (u - 1u)) != 0u) return 0u;                  /* two columns need the same row */
        row = jj;
        av = u;
    }
#endif
    *out_row = row;
    *out_pos = w >> 27;
    *out_av = av;
    return 1u;
}

HOSTDEV POT_FORCEINLINE
static uint64_t process_one_task_mrv(
    uint32_t root_ld, uint32_t root_rd, uint32_t root_col,
    uint32_t root_a_in, uint32_t ctrl0, uint32_t markctrl, uint32_t w_lo,
    const uint8_t* __restrict__ meta_next,
    uint32_t bm, uint32_t n4
#ifndef __CUDACC__
    , int64_t debug_idx
#endif
) {
    const uint32_t jmark = markctrl & 31u;
    const uint32_t endm  = (markctrl >> 5) & 31u;
    const uint32_t mark1 = (markctrl >> 10) & 31u;
    const uint32_t mark2 = (markctrl >> 15) & 31u;

    uint32_t root_a = root_a_in & bm;
    if (root_a == 0u) {
        return 0;
    }

    /* --- schedule walk (the state machine of process_one_task, same names) + the static row masks --- */
    uint32_t rw[MRV_MAXROWS];
    uint32_t schedule_raw = ctrl0;
    int      schedule_depth = 0;
    uint32_t walk_ld = root_ld, walk_rd = root_rd, walk_pos = 0;
    uint32_t nrows = 0;
#ifndef __CUDACC__
    uint32_t static_cover = 0;
#endif
    for (;;) {
        uint32_t schedule_fu   = schedule_raw & 31u;
        uint32_t schedule_rowv = (schedule_raw >> 5) & 31u;
        if (((IS_P5_MASK >> schedule_fu) & 1u) != 0u) {
            if (schedule_rowv == mark1) {
                schedule_fu = (uint32_t)meta_next[schedule_fu];
            }
        }
        uint32_t frame_action = 0;
        uint32_t frame_raw = 0;
        uint32_t schedule_block_code = 0;
        uint32_t schedule_isbu = (IS_BASE_MASK >> schedule_fu) & 1u;
        if (schedule_isbu != 0u && schedule_rowv == endm) {
            frame_action = (schedule_fu == 14u) ? 3u : 2u;
        } else {
            uint32_t schedule_ismu = (IS_MARK_MASK >> schedule_fu) & 1u;
            uint32_t schedule_stepv = 1;
            uint32_t schedule_nextfidu = schedule_fu;
            if (schedule_ismu != 0u) {
                uint32_t schedule_markv =
                    (((SEL2_MASK >> schedule_fu) & 1u) != 0u) ? mark2 : mark1;
                if (schedule_rowv == schedule_markv) {
                    schedule_block_code =
                        ((BLOCK_CODE_B0_MASK >> schedule_fu) & 1u)
                        | (((BLOCK_CODE_B1_MASK >> schedule_fu) & 1u) << 1)
                        | (((BLOCK_CODE_B2_MASK >> schedule_fu) & 1u) << 2);
                    schedule_stepv = 2u + ((OP_STEP3_MASK >> schedule_block_code) & 1u);
                    schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                }
            }
            uint32_t schedule_isju = (IS_JMARK_MASK >> schedule_fu) & 1u;
            if (schedule_isju != 0u) {
                if (schedule_rowv == jmark) {
                    frame_action = 1u;
                    schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                }
            }
            frame_raw = schedule_nextfidu | ((schedule_rowv + schedule_stepv) << 5);
        }

        if (schedule_depth == 0) {
            /* the root row (slot 0, pos 0): the three root actions exactly as process_one_task */
            if (frame_action == 2u) {
                return (uint64_t)w_lo;
            }
            if (frame_action == 3u) {
                return (uint64_t)(((root_a & ~1u) != 0u) ? 1u : 0u) * (uint64_t)w_lo;
            }
            if (frame_action == 1u) {
                root_a &= ~1u;
                if (root_a == 0u) {
                    return 0;
                }
                walk_ld |= 1u;
            }
            rw[0] = root_a;
        } else {
            /* row slot schedule_depth: walk_ld / walk_rd already carry the step of depth schedule_depth - 1 */
            uint32_t rc = bm & ~(walk_ld | walk_rd | root_col);
            if (frame_action >= 2u) {
                if (frame_action == 3u) rc &= ~1u;            /* terminal row, base 14 */
            } else {
                const uint32_t jm = (frame_action == 1u) ? 1u : 0u;
                rc &= ~jm;                                    /* j-mark row */
                walk_ld |= jm;
            }
            if (rc == 0u) {
                return 0;
            }
#ifndef __CUDACC__
            if (schedule_depth >= MRV_MAXROWS || walk_pos > 31u) {
                fprintf(stderr, "[MRV-ROWS-OVERFLOW] debug_idx=%lld row=%d pos=%u (MRV_MAXROWS=%d, pos <= 31) ctrl0=%u markctrl=%u\n",
                        (long long)debug_idx, schedule_depth, walk_pos, MRV_MAXROWS, ctrl0, markctrl);
                fflush(stderr);
                abort();
            }
#else
            if (schedule_depth >= MRV_MAXROWS) {
                return 0;                                     /* cannot happen for a gated input; the total would miss the oracle */
            }
#endif
            rw[schedule_depth] = rc | (walk_pos << 27);
        }
#ifndef __CUDACC__
        static_cover |= rw[schedule_depth] & 0x07FFFFFFu;
#endif
        nrows = (uint32_t)schedule_depth + 1u;
        if (frame_action >= 2u) {
            break;
        }
        /* the step of this depth (408's table for a mark row) */
        if (schedule_block_code != 0u) {
            const uint32_t mt = (uint32_t)(MARK_T64 >> (schedule_block_code * 8u));
            const uint32_t stepu = mt & 3u;
            walk_ld = (walk_ld << stepu) | ((mt >> 2) & 3u);
            walk_rd = (walk_rd >> stepu) | (((mt >> 4) & 3u) * n4);
            walk_pos += stepu;
        } else {
            walk_ld <<= 1;
            walk_rd >>= 1;
            walk_pos += 1u;
        }
        schedule_raw = frame_raw;
        schedule_depth += 1;
    }
#ifndef __CUDACC__
    /* the leaf count is exact only if the last row can never keep two candidates (see the note above) */
    if ((uint32_t)__builtin_popcount(static_cover) > nrows) {
        fprintf(stderr, "[MRV-COVER-EXCEEDS-ROWS] debug_idx=%lld rows=%u static_cover=0x%x ctrl0=%u markctrl=%u\n",
                (long long)debug_idx, nrows, static_cover, ctrl0, markctrl);
        fflush(stderr);
        abort();
    }
#endif

    /* --- the search --- */
    uint16_t stk[MRV_MAXROWS];
    uint64_t dA = 0, dB = 0;
    uint32_t fcol = bm & ~root_col;
    uint32_t alive = (nrows >= 32u) ? 0xFFFFFFFFu : ((1u << nrows) - 1u);
    uint32_t cur_row = 0, cur_pos = 0, cur_av = 0;
    uint64_t total = 0;
    int      sp = 0;

    if (mrv_scan(rw, dA, dB, fcol, alive, &cur_row, &cur_pos, &cur_av) == 0u) {
        return 0;
    }
    for (;;) {
        if (cur_av == 0u) {
            if (sp == 0) {
                break;
            }
            sp -= 1;
            const uint32_t f = (uint32_t)stk[sp];
            const uint32_t fi = (f >> 5) & 31u;
            cur_row = f & 31u;
            cur_pos = f >> 11;
            dA ^= (uint64_t)1 << (fi + cur_pos);
            dB ^= (uint64_t)1 << (fi + 32u - cur_pos);
            fcol ^= 1u << fi;
            alive ^= 1u << cur_row;
            MRV_COUNT(mrv_st_pops);
            if ((f & 0x400u) != 0u) {
                continue;                                     /* that queen was the row's last candidate */
            }
            MRV_COUNT(mrv_st_repops);
            cur_av = mrv_cand(rw[cur_row], dA, dB, fcol) & (0xFFFFFFFEu << fi);
            continue;
        }
        const uint32_t bit = cur_av & (0u - cur_av);
        cur_av ^= bit;
        const uint32_t bi = mrv_bfind(bit);
        const uint64_t ndA = dA ^ ((uint64_t)1 << (bi + cur_pos));
        const uint64_t ndB = dB ^ ((uint64_t)1 << (bi + 32u - cur_pos));
        const uint32_t nfcol = fcol ^ bit;
        const uint32_t nalive = alive ^ (1u << cur_row);
        MRV_COUNT(mrv_st_children);
        if ((nalive & (nalive - 1u)) == 0u) {
            /* one row left: every candidate of it is a solution */
            const uint32_t lc = (uint32_t)__builtin_popcount(mrv_cand(rw[mrv_bfind(nalive)], ndA, ndB, nfcol));
            total += lc;
#if !defined(__CUDACC__) && defined(MRV_STATS)
            mrv_st_leaves++; mrv_st_rows++; if (lc > 1u) mrv_st_leaf_multi++;
#endif
            continue;
        }
        uint32_t ch_row, ch_pos, ch_av;
        if (mrv_scan(rw, ndA, ndB, nfcol, nalive, &ch_row, &ch_pos, &ch_av) == 0u) {
            continue;
        }
#ifndef __CUDACC__
        if (sp >= MRV_MAXROWS) {
            fprintf(stderr, "[MRV-STACK-OVERFLOW] debug_idx=%lld sp=%d\n", (long long)debug_idx, sp);
            fflush(stderr);
            abort();
        }
#endif
        stk[sp] = (uint16_t)(cur_row | (bi << 5) | ((cur_av == 0u) ? 0x400u : 0u) | (cur_pos << 11));
        sp += 1;
        MRV_COUNT(mrv_st_commits);
        dA = ndA;
        dB = ndB;
        fcol = nfcol;
        alive = nalive;
        cur_row = ch_row;
        cur_pos = ch_pos;
        cur_av = ch_av;
    }
    return total * (uint64_t)w_lo;
}

/* ---------------------------------------------------------------------
 * 424: process_stream_refill -- the 419 search (layout 425, statement for statement) with ONE change of
 * structure: a thread that finishes a record takes its next record inside the same loop.
 *
 * Why. Both kernels built so far run "for each record { set-up; search loop }". In SASS the search loop sits
 * between a BSSY and its BSYNC (419 <425>: 0x1390 / 0x1aa0), so a lane that empties its stack waits there until
 * every lane of the warp has finished its own record: a round lasts as long as its longest record. The warp
 * model (423_warp_sim.c) reproduces the measured lane utilisation with that rule (34.8 % against ncu's 32.9 %)
 * and 423's result (0.951 against 0.941), and puts the waiting at 13-31 % of the kernel time.
 * Here "stack empty" no longer leaves the loop: it loads record idx + stride, walks its schedule and goes on.
 * The loop is left once, when the thread has no record left. Lanes still idle while another lane of the warp
 * runs the set-up (a few thousand instruction slots per record against millions for the search).
 *
 * What is NOT changed: one DFS step and one pop are the layout-425 statements of process_one_task (the same
 * LOP3 forms), the frame is the same 12 B x 16, the schedule word the same 3 bit x 21. The root fast path
 * (a root with one or two candidates handled before the loop) is dropped: the general step does the same work
 * at depth 0, and the per-record / per-thread equalities cover such records.
 * Per-thread sums are those of the 419 kernel, so results.bin must be byte-identical at the same stride.
 * N <= 25 only (layout 425).
 * ------------------------------------------------------------------- */
HOSTDEV POT_FORCEINLINE
static uint64_t process_stream_refill(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    int64_t tid, int64_t m, int64_t stride,
    uint32_t bm, uint32_t n4
) {
    const uint32_t nbm = ~bm;
    const uint32_t nbm2 = nbm | (bm & ~(bm >> 2));
    uint64_t thread_total = 0;
    uint64_t total = 0;                 /* the current record's count */
    uint32_t w_lo = 0;                  /* ... and its weight */
    int64_t  idx = tid - stride;        /* the first refill makes it tid */

    int      stack_ptr = 0;
    int      cur_depth = 0;
    uint32_t cur_ld = 0, cur_rd = 0, cur_col = 0, cur_avail = 0, cur_x = 0;
    uint64_t schedule64 = 0;
    uint32_t child_jmark_mask = 0, future_check_mask = 0, terminal_base14 = 0;
    int      terminal_depth = 0, depth_base = 0;
    uint64_t stack_a[PACK425_ANCESTOR];
    uint32_t stack_b[PACK425_ANCESTOR];

    for (;;) {
        if (cur_avail == 0u) {
            if (stack_ptr == 0) {
                /* ---- the record is finished (or this is the start): bank it and take the next one ---- */
                thread_total += total * (uint64_t)w_lo;
                total = 0;
                idx += stride;
                if (idx >= m) {
                    break;
                }
                uint32_t root_a = free_arr[idx] & bm;
                w_lo = w_lo_arr[idx];
                if (root_a == 0u) {
                    continue;
                }
                uint32_t root_ld = ld_arr[idx];
                const uint32_t root_rd = rd_arr[idx];
                const uint32_t root_col = col_arr[idx];
                const uint32_t ctrl0 = ctrl0_arr[idx];
                const uint32_t markctrl = markctrl_arr[idx];
                const uint32_t jmark = markctrl & 31u;
                const uint32_t endm  = (markctrl >> 5) & 31u;
                const uint32_t mark1 = (markctrl >> 10) & 31u;
                const uint32_t mark2 = (markctrl >> 15) & 31u;

                uint32_t schedule_raw = ctrl0;
                int      schedule_depth = 0;
                uint32_t schedule_lo = 0, schedule_hi = 0;
                uint32_t new_jmark_mask = 0;
                uint32_t new_fc_mask = 0;
                int      terminal_parent_depth = 0;
                uint32_t terminal_is_base14 = 0;
                uint32_t root_action = 0;
                for (;;) {
                    uint32_t schedule_fu   = schedule_raw & 31u;
                    uint32_t schedule_rowv = (schedule_raw >> 5) & 31u;
                    if (((IS_P5_MASK >> schedule_fu) & 1u) != 0u) {
                        if (schedule_rowv == mark1) {
                            schedule_fu = (uint32_t)meta_next[schedule_fu];
                        }
                    }
                    uint32_t frame_action = 0;
                    uint32_t frame_nibble = 0;
                    uint32_t frame_raw = 0;
                    uint32_t schedule_fcvu = 0;
                    uint32_t schedule_isbu = (IS_BASE_MASK >> schedule_fu) & 1u;
                    if (schedule_isbu != 0u && schedule_rowv == endm) {
                        frame_action = (schedule_fu == 14u) ? 3u : 2u;
                    } else {
                        uint32_t schedule_ismu = (IS_MARK_MASK >> schedule_fu) & 1u;
                        uint32_t schedule_block_code = 0;
                        uint32_t schedule_stepv = 1;
                        uint32_t schedule_use_futureu = 1u - schedule_ismu;
                        uint32_t schedule_nextfidu = schedule_fu;
                        if (schedule_ismu != 0u) {
                            uint32_t schedule_markv =
                                (((SEL2_MASK >> schedule_fu) & 1u) != 0u) ? mark2 : mark1;
                            if (schedule_rowv == schedule_markv) {
                                schedule_block_code =
                                    ((BLOCK_CODE_B0_MASK >> schedule_fu) & 1u)
                                    | (((BLOCK_CODE_B1_MASK >> schedule_fu) & 1u) << 1)
                                    | (((BLOCK_CODE_B2_MASK >> schedule_fu) & 1u) << 2);
                                schedule_stepv = 2u + ((OP_STEP3_MASK >> schedule_block_code) & 1u);
                                schedule_use_futureu = 0;
                                schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                            }
                        }
                        uint32_t schedule_isju = (IS_JMARK_MASK >> schedule_fu) & 1u;
                        if (schedule_isju != 0u) {
                            if (schedule_rowv == jmark) {
                                frame_action = 1u;
                                schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                            }
                        }
                        uint32_t schedule_child_rowu = schedule_rowv + schedule_stepv;
                        if (schedule_use_futureu != 0u && schedule_child_rowu < endm) {
                            schedule_fcvu = 1u;
                        }
                        frame_nibble = schedule_block_code | (schedule_fcvu << 3);
                        frame_raw = schedule_nextfidu | (schedule_child_rowu << 5);
                    }
                    if (schedule_depth == 0) {
                        root_action = frame_action;
                    } else {
                        int parent_depth = schedule_depth - 1;
                        if (frame_action == 1u) {
                            new_jmark_mask |= (1u << parent_depth);
                        } else if (frame_action >= 2u) {
                            terminal_parent_depth = parent_depth;
                            terminal_is_base14 = (frame_action == 3u) ? 1u : 0u;
                        }
                    }
                    if (frame_action >= 2u) {
                        break;
                    }
                    if (schedule_fcvu != 0u) {
                        new_fc_mask |= (1u << schedule_depth);
                    }
#ifndef __CUDACC__
                    if (schedule_depth > 20) {
                        fprintf(stderr, "[SCHEDULE-WORD-OVERFLOW] refill idx=%lld schedule_depth=%d (the 425 3-bit word holds 0..20) ctrl0=%u markctrl=%u\n",
                                (long long)idx, schedule_depth, ctrl0, markctrl);
                        fflush(stderr);
                        abort();
                    }
#endif
                    {
                        const int sh425 = schedule_depth * 3;
                        if (sh425 < 32) {
                            schedule_lo |= (frame_nibble & 7u) << sh425;
                            if (sh425 > 29) {
                                schedule_hi |= (frame_nibble & 7u) >> (32 - sh425);
                            }
                        } else {
                            schedule_hi |= (frame_nibble & 7u) << (sh425 - 32);
                        }
                    }
                    schedule_raw = frame_raw;
                    schedule_depth += 1;
                }

                if (root_action == 2u) {
                    total = 1u;                              /* banked with w_lo on the next pass */
                    continue;
                }
                if (root_action == 3u) {
                    total = ((root_a & ~1u) != 0u) ? 1u : 0u;
                    continue;
                }
                if (root_action == 1u) {
                    root_a &= ~1u;
                    if (root_a == 0u) {
                        continue;
                    }
                    root_ld |= 1u;
                }
                terminal_depth  = terminal_parent_depth;
                terminal_base14 = terminal_is_base14;
                child_jmark_mask = new_jmark_mask;
                future_check_mask = new_fc_mask;
                schedule64 = ((uint64_t)schedule_hi << 32) | (uint64_t)schedule_lo;
                cur_depth = 0;
                cur_ld = root_ld;
                cur_rd = root_rd;
                cur_col = root_col | nbm;
                cur_avail = root_a;
                depth_base = (int)__builtin_popcount((root_col | nbm) & PACK425_MASK);
                cur_x = (cur_ld << 1) | (cur_rd >> 1) | cur_col;
                continue;
            }
            /* ---- pop (layout 425, as process_one_task) ---- */
            stack_ptr -= 1;
            uint64_t packed_a = stack_a[stack_ptr];
            uint32_t packed_b = stack_b[stack_ptr];
            const uint32_t a_lo = (uint32_t)packed_a;
            { const uint32_t colm = a_lo & PACK425_MASK; cur_col = colm | nbm2; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
            { const uint32_t a_hi1 = (uint32_t)(packed_a >> 32) << 1;
#ifdef __CUDACC__
              asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(cur_ld) : "r"(a_hi1), "r"(packed_b), "r"(1u));
#else
              cur_ld  = (a_hi1 & ~1u) | (packed_b & 1u);
#endif
            }
            cur_rd  = packed_b;
            { uint32_t nf425;
#ifdef __CUDACC__
              asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf425) : "r"(cur_ld), "r"(cur_rd), "r"(cur_col));
#else
              nf425 = ~(cur_ld | cur_rd | cur_col);
#endif
              cur_avail = nf425 & (0xFFFFFFFEu << (a_lo >> PACK425_IDXSHIFT)); }
            cur_x = (cur_ld << 1) | (cur_rd >> 1) | cur_col;
            continue;
        }

        /* ---- one step (layout 425, as process_one_task) ---- */
        const uint32_t nibble_op  = (uint32_t)(schedule64 >> (cur_depth * 3)) & 7u;
        const uint32_t block_code = nibble_op & 7u;
        uint32_t bit = cur_avail & (0u - cur_avail);
        cur_avail = cur_avail ^ bit;

        uint32_t nld = (cur_ld | bit) << 1;
        uint32_t nrd = (cur_rd | bit) >> 1;
        uint32_t ncol = cur_col | bit;
        if (block_code != 0u) {
            const uint32_t mt = (uint32_t)(MARK_T64 >> (block_code * 8u));
            const uint32_t stepu = mt & 3u;
            const uint32_t bKu = ((mt >> 4) & 3u) * n4;
            nld = ((cur_ld | bit) << stepu) | ((mt >> 2) & 3u);
            nrd = ((cur_rd | bit) >> stepu) | bKu;
        }
        uint32_t nf;
        if (block_code != 0u) {
#ifdef __CUDACC__
            asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf) : "r"(nld), "r"(nrd), "r"(ncol));
#else
            nf = ~(nld | nrd | ncol);
#endif
        } else {
            const uint32_t xb = cur_x | bit, b1 = bit << 1, b2 = bit >> 1;
#ifdef __CUDACC__
            asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf) : "r"(xb), "r"(b1), "r"(b2));
#else
            nf = ~(xb | b1 | b2);
#endif
        }
        if (nf == 0u) {
            continue;
        }
        if (((future_check_mask >> cur_depth) & 1u) != 0u) {
            if ((bm & ~((nld << 1) | (nrd >> 1) | ncol)) == 0u) {
                continue;
            }
        }
        if (cur_depth == terminal_depth) {
            if (terminal_base14 == 0u) {
                total += 1u;
            } else {
                total += ((nf & ~1u) != 0u) ? 1u : 0u;
            }
            continue;
        }
        uint32_t child_jmark = (child_jmark_mask >> cur_depth) & 1u;
        nf &= ~child_jmark;
        if (nf == 0u) {
            continue;
        }
        nld |= child_jmark;

        int next_depth = cur_depth + 1;
        if (cur_avail != 0u) {
#ifndef __CUDACC__
            if (stack_ptr >= PACK425_ANCESTOR) {
                fprintf(stderr, "[STACK-OVERFLOW] refill idx=%lld stack_ptr=%d cur_depth=%d\n", (long long)idx, stack_ptr, cur_depth);
                fflush(stderr);
                abort();
            }
#endif
            { uint32_t pidx425;
#ifdef __CUDACC__
              asm("bfind.u32 %0, %1;" : "=r"(pidx425) : "r"(bit));
#else
              pidx425 = 31u - (uint32_t)__builtin_clz(bit);
#endif
              stack_a[stack_ptr] = (uint64_t)((cur_col & PACK425_MASK) | (pidx425 << PACK425_IDXSHIFT))
                                  | ((uint64_t)(cur_ld >> 1) << 32); }
            { uint32_t pb425;
#ifdef __CUDACC__
              asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb425) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
              pb425 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
              stack_b[stack_ptr] = pb425; }
            stack_ptr += 1;
        }
        cur_ld = nld;
        cur_rd = nrd;
        cur_col = ncol;
        cur_x = (nld << 1) | (nrd >> 1) | ncol;
        cur_avail = nf;
        cur_depth = next_depth;
    }
    return thread_total;
}

/* ---------------------------------------------------------------------
 * 425: process_queue_refill -- process_stream_refill (424) with the record list replaced by a shared queue.
 * The text below is the 424 function; the only differences are the argument list, the start value of idx, and
 * the five lines that bank a finished record and take the next one (see the rev425 header note for why).
 * Returns the number of records this thread searched (not used by the kernel).
 * ------------------------------------------------------------------- */
/* r2: under nvcc this function is __device__ ONLY. atomicAdd has no host version, and nvcc refuses a call to it
 * from a __host__ __device__ function (425-r1 stopped there; clang's CUDA front end had accepted it). */
#ifdef __CUDACC__
#define QUEUE_DEV __device__
#define QUEUE_CLAIM(p) atomicAdd((unsigned int*)(p), 1u)
#else
#define QUEUE_DEV
#define QUEUE_CLAIM(p) __atomic_fetch_add((p), 1u, __ATOMIC_RELAXED)
#endif
QUEUE_DEV POT_FORCEINLINE
static uint64_t process_queue_refill(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ rec_results, uint32_t* next_idx, int64_t m,
    uint32_t bm, uint32_t n4
) {
    const uint32_t nbm = ~bm;
    const uint32_t nbm2 = nbm | (bm & ~(bm >> 2));
    uint64_t thread_total = 0;
    uint64_t total = 0;                 /* the current record's count */
    uint32_t w_lo = 0;                  /* ... and its weight */
    int64_t  idx = -1;                  /* no record yet */

    int      stack_ptr = 0;
    int      cur_depth = 0;
    uint32_t cur_ld = 0, cur_rd = 0, cur_col = 0, cur_avail = 0, cur_x = 0;
    uint64_t schedule64 = 0;
    uint32_t child_jmark_mask = 0, future_check_mask = 0, terminal_base14 = 0;
    int      terminal_depth = 0, depth_base = 0;
    uint64_t stack_a[PACK425_ANCESTOR];
    uint32_t stack_b[PACK425_ANCESTOR];

    for (;;) {
        if (cur_avail == 0u) {
            if (stack_ptr == 0) {
                /* ---- the record is finished (or this is the start): bank it and take the next one ---- */
                if (idx >= 0) {
                    rec_results[idx] = total * (uint64_t)w_lo;   /* one result per RECORD */
                    thread_total += 1u;
                }
                total = 0;
                idx = (int64_t)QUEUE_CLAIM(next_idx);            /* the next unclaimed record of the whole grid */
                if (idx >= m) {
                    break;
                }
                uint32_t root_a = free_arr[idx] & bm;
                w_lo = w_lo_arr[idx];
                if (root_a == 0u) {
                    continue;
                }
                uint32_t root_ld = ld_arr[idx];
                const uint32_t root_rd = rd_arr[idx];
                const uint32_t root_col = col_arr[idx];
                const uint32_t ctrl0 = ctrl0_arr[idx];
                const uint32_t markctrl = markctrl_arr[idx];
                const uint32_t jmark = markctrl & 31u;
                const uint32_t endm  = (markctrl >> 5) & 31u;
                const uint32_t mark1 = (markctrl >> 10) & 31u;
                const uint32_t mark2 = (markctrl >> 15) & 31u;

                uint32_t schedule_raw = ctrl0;
                int      schedule_depth = 0;
                uint32_t schedule_lo = 0, schedule_hi = 0;
                uint32_t new_jmark_mask = 0;
                uint32_t new_fc_mask = 0;
                int      terminal_parent_depth = 0;
                uint32_t terminal_is_base14 = 0;
                uint32_t root_action = 0;
                for (;;) {
                    uint32_t schedule_fu   = schedule_raw & 31u;
                    uint32_t schedule_rowv = (schedule_raw >> 5) & 31u;
                    if (((IS_P5_MASK >> schedule_fu) & 1u) != 0u) {
                        if (schedule_rowv == mark1) {
                            schedule_fu = (uint32_t)meta_next[schedule_fu];
                        }
                    }
                    uint32_t frame_action = 0;
                    uint32_t frame_nibble = 0;
                    uint32_t frame_raw = 0;
                    uint32_t schedule_fcvu = 0;
                    uint32_t schedule_isbu = (IS_BASE_MASK >> schedule_fu) & 1u;
                    if (schedule_isbu != 0u && schedule_rowv == endm) {
                        frame_action = (schedule_fu == 14u) ? 3u : 2u;
                    } else {
                        uint32_t schedule_ismu = (IS_MARK_MASK >> schedule_fu) & 1u;
                        uint32_t schedule_block_code = 0;
                        uint32_t schedule_stepv = 1;
                        uint32_t schedule_use_futureu = 1u - schedule_ismu;
                        uint32_t schedule_nextfidu = schedule_fu;
                        if (schedule_ismu != 0u) {
                            uint32_t schedule_markv =
                                (((SEL2_MASK >> schedule_fu) & 1u) != 0u) ? mark2 : mark1;
                            if (schedule_rowv == schedule_markv) {
                                schedule_block_code =
                                    ((BLOCK_CODE_B0_MASK >> schedule_fu) & 1u)
                                    | (((BLOCK_CODE_B1_MASK >> schedule_fu) & 1u) << 1)
                                    | (((BLOCK_CODE_B2_MASK >> schedule_fu) & 1u) << 2);
                                schedule_stepv = 2u + ((OP_STEP3_MASK >> schedule_block_code) & 1u);
                                schedule_use_futureu = 0;
                                schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                            }
                        }
                        uint32_t schedule_isju = (IS_JMARK_MASK >> schedule_fu) & 1u;
                        if (schedule_isju != 0u) {
                            if (schedule_rowv == jmark) {
                                frame_action = 1u;
                                schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                            }
                        }
                        uint32_t schedule_child_rowu = schedule_rowv + schedule_stepv;
                        if (schedule_use_futureu != 0u && schedule_child_rowu < endm) {
                            schedule_fcvu = 1u;
                        }
                        frame_nibble = schedule_block_code | (schedule_fcvu << 3);
                        frame_raw = schedule_nextfidu | (schedule_child_rowu << 5);
                    }
                    if (schedule_depth == 0) {
                        root_action = frame_action;
                    } else {
                        int parent_depth = schedule_depth - 1;
                        if (frame_action == 1u) {
                            new_jmark_mask |= (1u << parent_depth);
                        } else if (frame_action >= 2u) {
                            terminal_parent_depth = parent_depth;
                            terminal_is_base14 = (frame_action == 3u) ? 1u : 0u;
                        }
                    }
                    if (frame_action >= 2u) {
                        break;
                    }
                    if (schedule_fcvu != 0u) {
                        new_fc_mask |= (1u << schedule_depth);
                    }
#ifndef __CUDACC__
                    if (schedule_depth > 20) {
                        fprintf(stderr, "[SCHEDULE-WORD-OVERFLOW] queue idx=%lld schedule_depth=%d (the 425 3-bit word holds 0..20) ctrl0=%u markctrl=%u\n",
                                (long long)idx, schedule_depth, ctrl0, markctrl);
                        fflush(stderr);
                        abort();
                    }
#endif
                    {
                        const int sh425 = schedule_depth * 3;
                        if (sh425 < 32) {
                            schedule_lo |= (frame_nibble & 7u) << sh425;
                            if (sh425 > 29) {
                                schedule_hi |= (frame_nibble & 7u) >> (32 - sh425);
                            }
                        } else {
                            schedule_hi |= (frame_nibble & 7u) << (sh425 - 32);
                        }
                    }
                    schedule_raw = frame_raw;
                    schedule_depth += 1;
                }

                if (root_action == 2u) {
                    total = 1u;                              /* banked with w_lo on the next pass */
                    continue;
                }
                if (root_action == 3u) {
                    total = ((root_a & ~1u) != 0u) ? 1u : 0u;
                    continue;
                }
                if (root_action == 1u) {
                    root_a &= ~1u;
                    if (root_a == 0u) {
                        continue;
                    }
                    root_ld |= 1u;
                }
                terminal_depth  = terminal_parent_depth;
                terminal_base14 = terminal_is_base14;
                child_jmark_mask = new_jmark_mask;
                future_check_mask = new_fc_mask;
                schedule64 = ((uint64_t)schedule_hi << 32) | (uint64_t)schedule_lo;
                cur_depth = 0;
                cur_ld = root_ld;
                cur_rd = root_rd;
                cur_col = root_col | nbm;
                cur_avail = root_a;
                depth_base = (int)__builtin_popcount((root_col | nbm) & PACK425_MASK);
                cur_x = (cur_ld << 1) | (cur_rd >> 1) | cur_col;
                continue;
            }
            /* ---- pop (layout 425, as process_one_task) ---- */
            stack_ptr -= 1;
            uint64_t packed_a = stack_a[stack_ptr];
            uint32_t packed_b = stack_b[stack_ptr];
            const uint32_t a_lo = (uint32_t)packed_a;
            { const uint32_t colm = a_lo & PACK425_MASK; cur_col = colm | nbm2; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
            { const uint32_t a_hi1 = (uint32_t)(packed_a >> 32) << 1;
#ifdef __CUDACC__
              asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(cur_ld) : "r"(a_hi1), "r"(packed_b), "r"(1u));
#else
              cur_ld  = (a_hi1 & ~1u) | (packed_b & 1u);
#endif
            }
            cur_rd  = packed_b;
            { uint32_t nf425;
#ifdef __CUDACC__
              asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf425) : "r"(cur_ld), "r"(cur_rd), "r"(cur_col));
#else
              nf425 = ~(cur_ld | cur_rd | cur_col);
#endif
              cur_avail = nf425 & (0xFFFFFFFEu << (a_lo >> PACK425_IDXSHIFT)); }
            cur_x = (cur_ld << 1) | (cur_rd >> 1) | cur_col;
            continue;
        }

        /* ---- one step (layout 425, as process_one_task) ---- */
        const uint32_t nibble_op  = (uint32_t)(schedule64 >> (cur_depth * 3)) & 7u;
        const uint32_t block_code = nibble_op & 7u;
        uint32_t bit = cur_avail & (0u - cur_avail);
        cur_avail = cur_avail ^ bit;

        uint32_t nld = (cur_ld | bit) << 1;
        uint32_t nrd = (cur_rd | bit) >> 1;
        uint32_t ncol = cur_col | bit;
        if (block_code != 0u) {
            const uint32_t mt = (uint32_t)(MARK_T64 >> (block_code * 8u));
            const uint32_t stepu = mt & 3u;
            const uint32_t bKu = ((mt >> 4) & 3u) * n4;
            nld = ((cur_ld | bit) << stepu) | ((mt >> 2) & 3u);
            nrd = ((cur_rd | bit) >> stepu) | bKu;
        }
        uint32_t nf;
        if (block_code != 0u) {
#ifdef __CUDACC__
            asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf) : "r"(nld), "r"(nrd), "r"(ncol));
#else
            nf = ~(nld | nrd | ncol);
#endif
        } else {
            const uint32_t xb = cur_x | bit, b1 = bit << 1, b2 = bit >> 1;
#ifdef __CUDACC__
            asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf) : "r"(xb), "r"(b1), "r"(b2));
#else
            nf = ~(xb | b1 | b2);
#endif
        }
        if (nf == 0u) {
            continue;
        }
        if (((future_check_mask >> cur_depth) & 1u) != 0u) {
            if ((bm & ~((nld << 1) | (nrd >> 1) | ncol)) == 0u) {
                continue;
            }
        }
        if (cur_depth == terminal_depth) {
            if (terminal_base14 == 0u) {
                total += 1u;
            } else {
                total += ((nf & ~1u) != 0u) ? 1u : 0u;
            }
            continue;
        }
        uint32_t child_jmark = (child_jmark_mask >> cur_depth) & 1u;
        nf &= ~child_jmark;
        if (nf == 0u) {
            continue;
        }
        nld |= child_jmark;

        int next_depth = cur_depth + 1;
        if (cur_avail != 0u) {
#ifndef __CUDACC__
            if (stack_ptr >= PACK425_ANCESTOR) {
                fprintf(stderr, "[STACK-OVERFLOW] queue idx=%lld stack_ptr=%d cur_depth=%d\n", (long long)idx, stack_ptr, cur_depth);
                fflush(stderr);
                abort();
            }
#endif
            { uint32_t pidx425;
#ifdef __CUDACC__
              asm("bfind.u32 %0, %1;" : "=r"(pidx425) : "r"(bit));
#else
              pidx425 = 31u - (uint32_t)__builtin_clz(bit);
#endif
              stack_a[stack_ptr] = (uint64_t)((cur_col & PACK425_MASK) | (pidx425 << PACK425_IDXSHIFT))
                                  | ((uint64_t)(cur_ld >> 1) << 32); }
            { uint32_t pb425;
#ifdef __CUDACC__
              asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb425) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
              pb425 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
              stack_b[stack_ptr] = pb425; }
            stack_ptr += 1;
        }
        cur_ld = nld;
        cur_rd = nrd;
        cur_col = ncol;
        cur_x = (nld << 1) | (nrd >> 1) | ncol;
        cur_avail = nf;
        cur_depth = next_depth;
    }
    return thread_total;
}

/* ---------------------------------------------------------------------
 * 427: process_queue_mrv -- the mrv search (423: fewest candidates first, column cover, forced rows) made FLAT
 * and put on the shared queue (425). NQ_LOGIC=qmrv / kernel_qmrv_gpu. See the rev427 header note.
 *
 * Why 423 lost. Its node is "for each alive row { candidates }" INSIDE "for each child", and in SASS the row
 * loop sits in its own BSSY / BSYNC pair (0x12d0 .. 0x1400, 19 instructions a row): the warp waits there for
 * the lane with the most rows, then again in the forced-row loop, then for the longest record. Half the work,
 * half the lanes (board power 299 W -> 152 W).
 * Here there is ONE loop. One trip =
 *   T  (only for a lane whose scan has just ended): the verdict of that scan, then commit or undo, pop,
 *      place the next queen, start its scan;
 *   R  QMRV_K row evaluations, straight line, no branch. A lane that has no row left evaluates row slot 0, a
 *      sentinel with no candidates, which changes nothing.
 * So every lane does up to K rows in every trip of the warp, and a lane that needs T does it in the same trip.
 * A finished record is banked and the next unclaimed one taken inside T (the 425 queue, the same five lines).
 *
 * State (as 423 unless noted):
 *   rw[1 .. nrows]   static row words (candidates against the pre-placed queens | pos << 27); rw[0] = 0, the
 *                    sentinel. Row slot = schedule depth + 1 (423: schedule depth).
 *   dA, dB, fcol, alive   the node being scanned, INCLUDING its tentative queen (423 kept parent and child in
 *                    two register sets; here a dead child is undone with four XORs).
 *   p_row, p_pos, p_av    the parent's branching row, its pos, its candidates still to try; q_bi the column of
 *                    the tentative queen; has_q = 0 only while the root is scanned.
 *   a, msk, once, twice, nz, key, na, mode   the scan: rows still to evaluate, the column mask it uses (fcol;
 *                    the forced pass: the columns offered by exactly one row), the union / seen-twice sets,
 *                    the number of rows that had a candidate, the smallest (candidates - 1) << 5 | slot,
 *                    the number of alive rows, 0 = no scan / 1 = scan / 2 = forced pass.
 *   stk[]            QMRV_CKPT 0 (default): 16 bits per committed queen, as 423 (row slot 5 | column 5 |
 *                    no-sibling 1 | pos 5). Most nodes have ONE child (1.35 children a node on the N=21
 *                    sample), so no-sibling frames come off in runs (3.1 frames a pop): QMRV_POPLOOP 1 takes
 *                    a run off in one trip, 0 one frame a trip.
 *   ck[]             QMRV_CKPT 1: instead, one 24-byte checkpoint per node on the path that still has a
 *                    candidate to try (the dfs kernel's rule: nothing is pushed for a node with no sibling
 *                    left); pop is one restore. At most MRV_MAXROWS - 3 are live; 4 - 7 are typical at N=21,
 *                    6 - 9 at N=25, so the local memory in use is about twice that of the frames.
 * A scan is dead when a row has no candidate (nz + rows left != na: tested once a trip, which stops the scan)
 * or a free column is offered by no row. The forced pass is a second scan with msk = those columns: the row it
 * finds (key < QMRV_KEY_NONE) is branched on. 423 took the first such row in slot order and killed the node
 * when that row was needed by two columns; this takes the row with the smallest key, so such a node may be
 * found dead a level later. The counts are the same.
 * Two rows left: the node is not committed. Each candidate of the chosen row is placed in registers and
 * popcount(candidates of the other row) is added (423 committed it and visited each child as a leaf).
 * Counting is exact under the same condition as 423 (the rows' static candidates cover at most as many columns
 * as there are rows): NQ_LOGIC=rowscan (CPU harness) checks every record of an input.
 * ------------------------------------------------------------------- */
#ifndef QMRV_K
#define QMRV_K 8              /* row evaluations per trip (1 .. 12) */
#endif
#ifndef QMRV_FORCED
#define QMRV_FORCED 0         /* 1: a column offered by exactly one row forces that row (a second, flat pass). 2 (433): the same, found among the rows of the trip, no pass. 428: 0 -- 427 measured 1 as 8.9 % slower */
#endif
#ifndef QMRV_CKPT
#define QMRV_CKPT 0           /* 0: 423's 16-bit frame for every committed queen (pop = undo, frame by frame; 112 B of local);
                               * 1: 24-byte checkpoints of the nodes that still have a candidate to try (pop = one restore;
                               * up to 436 B of local, 200 - 300 B of it in use) */
#endif
#ifndef QMRV_POPLOOP
#define QMRV_POPLOOP 2        /* QMRV_CKPT 0 only. 1: a run of no-sibling frames is popped in one trip (a loop); 0: one frame a trip;
                               * 2 .. 4 (430): up to that many frames a trip, straight line.
                               * 431: the default is 2 (430: 0.921 x the loop at N=21; with 64 x 1120, 0.833 / 0.820) */
#endif
#ifndef QMRV_ORDER
#define QMRV_ORDER 1          /* 436: the default is 1 (435: 0.892 x at N=21, 0.916 x at N=22). 435: which row slot a row of the schedule gets. Among rows with equally few candidates the search takes the
                               * LOWEST slot, so the slot order is the order of preference -- set once per record, nothing in a trip changes.
                               * 0: slot = schedule depth + 1 (431: the row nearest the root row first).
                               * 1: centre first -- depth QMRV_ORDER_C gets slot 1, then C-1, C+1, C-2, C+2, ...
                               * 2: reversed -- the deepest row of an 18-row record gets slot 1 (a control). */
#endif
#ifndef QMRV_ORDER_C
#define QMRV_ORDER_C 8        /* QMRV_ORDER 1: the schedule depth (0 = the root row) preferred among equals */
#endif
#if QMRV_ORDER == 0
#define QMRV_SLOT(d_) ((d_) + 1)
#else
#if QMRV_ORDER_C < 0 || QMRV_ORDER_C >= MRV_MAXROWS || QMRV_ORDER > 2
#error "QMRV_ORDER is 0, 1 or 2; QMRV_ORDER_C is a schedule depth (0 .. MRV_MAXROWS - 1)"
#endif
/* depth 0 .. MRV_MAXROWS - 1 -> slot 1 .. MRV_MAXROWS, one to one (a record with fewer rows leaves some slots unused) */
HOSTDEV POT_FORCEINLINE
static uint32_t qmrv_slot(int d) {
#if QMRV_ORDER == 2
    return (uint32_t)(MRV_MAXROWS - d);
#else
    const int e = d - QMRV_ORDER_C;
    int r;
    if (e >= 0) {
        r = (e <= QMRV_ORDER_C) ? 2 * e : d;                                   /* past the mirror of depth 0: the depths that are left, in order */
    } else {
        r = (-e <= MRV_MAXROWS - 1 - QMRV_ORDER_C) ? (-2 * e - 1) : (MRV_MAXROWS - 1 - d);
    }
    return (uint32_t)r + 1u;
#endif
}
#define QMRV_SLOT(d_) qmrv_slot(d_)
#endif
#ifndef QMRV_ORDER_CR
#define QMRV_ORDER_CR 1       /* 466: the default is 1. The centre of QMRV_ORDER 1 by the record's rows. 0 = QMRV_ORDER_C for every record (436 .. 465).
                               * 1 = a record with more than QMRV_ORDER_C + QMRV_ORDER_CD rows takes the depth rows - QMRV_ORDER_CD as its centre
                               * (16 rows: 9, 17: 10, 18: 11); a record with fewer rows keeps QMRV_ORDER_C -- its table, and so its tree, is 463's.
                               * Only what the record set-up writes into rw / pri changes; a trip's code does not. */
#endif
#ifndef QMRV_ORDER_CD
#define QMRV_ORDER_CD 7       /* QMRV_ORDER_CR 1: the centre is this many depths above the record's row count */
#endif
#if QMRV_ORDER_CR
#if QMRV_ORDER != 1 || QMRV_ORDER_CD < 1 || QMRV_ORDER_C + QMRV_ORDER_CD > MRV_MAXROWS
#error "466: QMRV_ORDER_CR is written for QMRV_ORDER 1; QMRV_ORDER_CD is 1 .. MRV_MAXROWS - QMRV_ORDER_C"
#endif
/* qmrv_slot with the centre c given at run time (0 <= c < MRV_MAXROWS): depth 0 .. MRV_MAXROWS - 1 -> slot 1 .. MRV_MAXROWS, one to one;
 * with c == QMRV_ORDER_C it is qmrv_slot. */
HOSTDEV POT_FORCEINLINE
static uint32_t qmrv_slot_c(int d, int c) {
    const int e = d - c;
    int r;
    if (e >= 0) {
        r = (e <= c) ? 2 * e : d;
    } else {
        r = (-e <= MRV_MAXROWS - 1 - c) ? (-2 * e - 1) : (MRV_MAXROWS - 1 - d);
    }
    return (uint32_t)r + 1u;
}
#endif
#ifndef QMRV_ORDER_TAB
#define QMRV_ORDER_TAB 0      /* 467: COUNTING ONLY, the CPU harness (gcc -x c). 1 = the record set-up takes a row's slot from a table [rows][depth] that
                               * the run fills once: every row count starts as QMRV_ORDER_CR 1 gives it (so without NQ_QMRV_ORDER the search is the
                               * default build's, trip for trip), and NQ_QMRV_ORDER="17:10,9,11,8,...;18:11,10,12,..." replaces the order of the row
                               * counts it names -- the schedule depths of a record with that many rows, the most preferred first (slot 1, 2, ...).
                               * The default build (0) has none of this text: its kernel is 466's. nvcc refuses 1. */
#endif
#if QMRV_ORDER_TAB
#if defined(__CUDACC__) || !QMRV_ORDER_CR
#error "467: QMRV_ORDER_TAB is for the CPU harness (gcc -x c) and is written on QMRV_ORDER_CR 1"
#endif
static uint8_t qmrv_otab[MRV_MAXROWS + 1][MRV_MAXROWS];       /* [rows][depth] -> slot 1 .. MRV_MAXROWS */
static uint64_t *qmrv_rtrips;                                 /* NQ_QMRV_TRIPS_OUT (with -DQMRV_STATS, one thread): the trip counter at each claim */
static void qmrv_otab_init(void) {
    const char *e = getenv("NQ_QMRV_ORDER");
    for (int r = 0; r <= MRV_MAXROWS; r++) {
        const int c = (r > QMRV_ORDER_C + QMRV_ORDER_CD) ? r - QMRV_ORDER_CD : QMRV_ORDER_C;
        for (int d = 0; d < MRV_MAXROWS; d++) qmrv_otab[r][d] = (uint8_t)qmrv_slot_c(d, c);
    }
    if (e == NULL || e[0] == '\0') {
        fprintf(stderr, "[qmrv-order-tab] NQ_QMRV_ORDER is not set: every row count has the order of QMRV_ORDER_CR 1\n");
        return;
    }
    const char *p = e;
    while (*p != '\0') {
        char *q;
        const long r = strtol(p, &q, 10);
        int seen[MRV_MAXROWS], n = 0, ok = (q != p && *q == ':' && r >= 1 && r <= MRV_MAXROWS);
        for (int d = 0; d < MRV_MAXROWS; d++) seen[d] = 0;
        p = ok ? q + 1 : p;
        while (ok) {
            const long d = strtol(p, &q, 10);
            if (q == p || d < 0 || d >= r || seen[d] || n >= r) { ok = 0; break; }
            seen[d] = 1;
            qmrv_otab[r][d] = (uint8_t)(++n);
            p = q;
            if (*p == ',') { p++; continue; }
            break;
        }
        if (!ok || n != (int)r || (*p != ';' && *p != '\0')) {
            fprintf(stderr, "[QMRV-ORDER-TAB] NQ_QMRV_ORDER='%s': each entry is <rows>:<the depths 0 .. rows-1, each once, comma separated>, entries separated by ';'\n", e);
            exit(2);
        }
        fprintf(stderr, "[qmrv-order-tab] rows=%ld slots by depth:", r);
        for (int d = 0; d < (int)r; d++) fprintf(stderr, " %d", (int)qmrv_otab[r][d]);
        fprintf(stderr, "\n");
        if (*p == ';') p++;
    }
}
#endif
#define QMRV_CKN      (MRV_MAXROWS - 3)       /* checkpoints: a queen is committed only while three rows or more are left */
#define QMRV_SLOTS    (MRV_MAXROWS + 1)       /* slot 0 = sentinel */
#define QMRV_KEY_NONE 0xFFFFFFE0u             /* (0 - 1) << 5: what a row without candidates gives */
#if !defined(__CUDACC__) && defined(QMRV_STATS)
/* work counters of the CPU harness (run it with one thread): trips, trips with T, rows evaluated, scans started,
 * scans stopped at a row without candidates, forced passes, two-row nodes, commits, undos, trips with a pop,
 * frames popped, frames pushed, queens placed, records, T trips that started no scan */
static uint64_t qm_cksave, qm_ckhit;
static uint64_t qm_trips, qm_t, qm_rows, qm_scans, qm_dead, qm_forced, qm_two, qm_commit, qm_undo, qm_pop, qm_popf, qm_push, qm_place, qm_refill, qm_idle_t, qm_two3;
static int qm_maxsp;
#define QM_COUNT(x) ((x)++)
#define QM_MAXSP(v) do { if ((v) > qm_maxsp) qm_maxsp = (v); } while (0)
#else
#define QM_COUNT(x) ((void)0)
#define QM_MAXSP(v) ((void)0)
#endif

/* The schedule walk of one record (the state machine of process_one_task, same names; the text is 423's with
 * the row slot shifted by one). Returns 1 when the record has to be searched: rw[1 .. *out_nrows] are built.
 * Returns 0 when its count is known: *out_imm (0 or 1). Returns 2 when it has more rows than MRV_MAXROWS. */
HOSTDEV POT_FORCEINLINE
static uint32_t qmrv_rows(
    uint32_t root_ld, uint32_t root_rd, uint32_t root_col, uint32_t root_a,
    uint32_t ctrl0, uint32_t markctrl,
    const uint8_t* __restrict__ meta_next,
    uint32_t bm, uint32_t n4,
    uint32_t *rw, uint32_t *out_nrows, uint32_t *out_imm
) {
    const uint32_t jmark = markctrl & 31u;
    const uint32_t endm  = (markctrl >> 5) & 31u;
    const uint32_t mark1 = (markctrl >> 10) & 31u;
    const uint32_t mark2 = (markctrl >> 15) & 31u;
    uint32_t schedule_raw = ctrl0;
    int      schedule_depth = 0;
    uint32_t walk_ld = root_ld, walk_rd = root_rd, walk_pos = 0;
    *out_imm = 0u;
    *out_nrows = 0u;
    for (;;) {
        uint32_t schedule_fu   = schedule_raw & 31u;
        uint32_t schedule_rowv = (schedule_raw >> 5) & 31u;
        if (((IS_P5_MASK >> schedule_fu) & 1u) != 0u) {
            if (schedule_rowv == mark1) {
                schedule_fu = (uint32_t)meta_next[schedule_fu];
            }
        }
        uint32_t frame_action = 0;
        uint32_t frame_raw = 0;
        uint32_t schedule_block_code = 0;
        uint32_t schedule_isbu = (IS_BASE_MASK >> schedule_fu) & 1u;
        if (schedule_isbu != 0u && schedule_rowv == endm) {
            frame_action = (schedule_fu == 14u) ? 3u : 2u;
        } else {
            uint32_t schedule_ismu = (IS_MARK_MASK >> schedule_fu) & 1u;
            uint32_t schedule_stepv = 1;
            uint32_t schedule_nextfidu = schedule_fu;
            if (schedule_ismu != 0u) {
                uint32_t schedule_markv =
                    (((SEL2_MASK >> schedule_fu) & 1u) != 0u) ? mark2 : mark1;
                if (schedule_rowv == schedule_markv) {
                    schedule_block_code =
                        ((BLOCK_CODE_B0_MASK >> schedule_fu) & 1u)
                        | (((BLOCK_CODE_B1_MASK >> schedule_fu) & 1u) << 1)
                        | (((BLOCK_CODE_B2_MASK >> schedule_fu) & 1u) << 2);
                    schedule_stepv = 2u + ((OP_STEP3_MASK >> schedule_block_code) & 1u);
                    schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                }
            }
            uint32_t schedule_isju = (IS_JMARK_MASK >> schedule_fu) & 1u;
            if (schedule_isju != 0u) {
                if (schedule_rowv == jmark) {
                    frame_action = 1u;
                    schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                }
            }
            frame_raw = schedule_nextfidu | ((schedule_rowv + schedule_stepv) << 5);
        }

        if (schedule_depth == 0) {
            /* the root row (slot 1, pos 0): the three root actions exactly as process_one_task */
            if (frame_action == 2u) {
                *out_imm = 1u;
                return 0u;
            }
            if (frame_action == 3u) {
                *out_imm = ((root_a & ~1u) != 0u) ? 1u : 0u;
                return 0u;
            }
            if (frame_action == 1u) {
                root_a &= ~1u;
                if (root_a == 0u) {
                    return 0u;
                }
                walk_ld |= 1u;
            }
            rw[QMRV_SLOT(0)] = root_a;
        } else {
            /* row slot schedule_depth + 1 (435: QMRV_SLOT): walk_ld / walk_rd already carry the step of depth schedule_depth - 1 */
            uint32_t rc = bm & ~(walk_ld | walk_rd | root_col);
            if (frame_action >= 2u) {
                if (frame_action == 3u) rc &= ~1u;            /* terminal row, base 14 */
            } else {
                const uint32_t jm = (frame_action == 1u) ? 1u : 0u;
                rc &= ~jm;                                    /* j-mark row */
                walk_ld |= jm;
            }
            if (rc == 0u) {
                return 0u;
            }
            if (schedule_depth >= MRV_MAXROWS || walk_pos > 31u) {
                *out_nrows = (uint32_t)schedule_depth + 1u;
                return 2u;                                    /* cannot happen for a gated input (rowscan) */
            }
            rw[QMRV_SLOT(schedule_depth)] = rc | (walk_pos << 27);
        }
        *out_nrows = (uint32_t)schedule_depth + 1u;
        if (frame_action >= 2u) {
            break;
        }
        /* the step of this depth (408's table for a mark row) */
        if (schedule_block_code != 0u) {
            const uint32_t mt = (uint32_t)(MARK_T64 >> (schedule_block_code * 8u));
            const uint32_t stepu = mt & 3u;
            walk_ld = (walk_ld << stepu) | ((mt >> 2) & 3u);
            walk_rd = (walk_rd >> stepu) | (((mt >> 4) & 3u) * n4);
            walk_pos += stepu;
        } else {
            walk_ld <<= 1;
            walk_rd >>= 1;
            walk_pos += 1u;
        }
        schedule_raw = frame_raw;
        schedule_depth += 1;
    }
    return 1u;
}

/* 440: three switches of the trip. 441: all three are 1 by default (440: together 0.849 x at N=21 and at N=22); with all three
 * set to 0 the kernel is 436's (SASS-gated). The defaults stand HERE, above QMRV_ROW, because QMRV_ROW is chosen by #if QMRV_IDEM
 * (440 had them below it: right only while they were given with -D). None changes what a
 * trip decides: per record, and trip for trip, the search is 436's (the CPU harness's -DQMRV_STATS counters are equal). */
/* 447: QMRV_POSB defaults to 1 (446: 0.9041 x at N=21, 0.9064 x at N=22, the same trips). Its default stands HERE, above the #if
 * that picks the row macro (441 did the same for QMRV_IDEM); what it is: the note at its #error block below. */
#ifndef QMRV_POSB
#define QMRV_POSB 1
#endif
#ifndef QMRV_IDEM
#define QMRV_IDEM 1           /* 1: a lane with no row left evaluates the LOWEST ALIVE ROW OF ITS SCAN again (sl), not the
                               * sentinel row. Every row statistic is then made idempotent: once |= c, and the key is
                               * min(candidates << 5 | slot) -- a row WITHOUT a candidate gives a key < 32, so "a row has no
                               * candidate" is key < 32 and the counter nz (compare, add, select: 3 instructions a row) and
                               * the popcount of the stop test are gone; (count << 5) + slot is one LEA (was LEA + OR). */
#endif
#ifndef QMRV_NOUNDO
#define QMRV_NOUNDO 1         /* 1: the node being scanned (the parent WITH its tentative queen) lives in a second register
                               * set cA / cB / cf / ca (423's way). A dead child is dropped (no undo: 4 XORs and their two
                               * 64-bit shifts); a commit copies the child over the parent. dA / dB / fcol / alive = the parent. */
#endif
#ifndef QMRV_TWOCF
#define QMRV_TWOCF 1          /* 1: two rows left, closed form (no loop). With a = the candidates of the branching row, b = those
                               * of the other row, d = the distance of their pos: the pairs (x in a, y in b) are
                               * popc(a) * popc(b); a pair clashes when y == x (column), y == x << d or y == x >> d (the two
                               * diagonals) -- three disjoint cases as d >= 1. */
#endif
/* one row evaluation of the scan (see the note above); slot 0 is the sentinel */
#if QMRV_FORCED == 2 && QMRV_SCANCAP
#error "QMRV_FORCED 2 needs every row of the scan in once / twice: not with QMRV_SCANCAP"
#endif
#if QMRV_FORCED == 2
#define QMRV_KEEP(i_, c_, jj_) kc##i_ = (c_); kj##i_ = (jj_);
/* 433: one kept row against the columns only one row offers: a row with two of them is a dead end; a row with one is forced */
#define QMRV_FSEL(i_) { const uint32_t u_ = kc##i_ & uniq; f_bad |= u_ & (u_ - 1u); if (u_ != 0u) { f_row = kj##i_; f_av = u_; } }
#else
#define QMRV_KEEP(i_, c_, jj_)
#endif
#if QMRV_IDEM
/* 440: the idempotent row. sl = the lowest alive row of the scan (never 0), so a | sl is never 0 and a finished lane
 * evaluates a row it has already seen: once and key do not change. */
#if QMRV_LOW || QMRV_MULPOS || QMRV_POSB || QMRV_SLK
/* 445: the row with QMRV_LOW and / or QMRV_MULPOS; 446: or QMRV_POSB / QMRV_SLK. 447: QMRV_POSB is 1 by default (defined above);
 * LOW, MULPOS and SLK are given with -D (their defaults, 0, stand further down: this #if sees them undefined = 0, which is right).
 * -DQMRV_POSB=0 alone gives 441's row (the #else below). */
#if QMRV_SLK
#define QMRV_ROW_NEXT() const uint32_t jj_ = mrv_bfind(a); a = (a & ~(1u << jj_)) | sl;
#elif QMRV_LOW
#define QMRV_ROW_NEXT() const uint32_t ng_ = 0u - a; const uint32_t jj_ = mrv_bfind((a & ng_) | sl); a &= ~ng_;
#else
#define QMRV_ROW_NEXT() const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_);
#endif
#if QMRV_POSB
#define QMRV_ROW_CAND(w_) qmrv_cand_pos((w_), QN_A, QN_B, msk)
#elif QMRV_MULPOS
#define QMRV_ROW_CAND(w_) qmrv_cand_mul((w_), QN_A, QN_B, msk, k32)
#else
#define QMRV_ROW_CAND(w_) mrv_cand((w_), QN_A, QN_B, msk)
#endif
#if QMRV_FSC
/* 454: the same row, and twice = the columns that two rows or more of the scan offer */
#define QMRV_ROW(i_) do { \
        QMRV_ROW_NEXT() \
        const uint32_t c_ = QMRV_ROW_CAND(rw[jj_]); \
        twice |= once & c_; \
        once |= c_; \
        const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; \
        if (kk_ < key) { key = kk_; QMRV_KAV_SET(c_) } \
    } while (0)
#else
#define QMRV_ROW(i_) do { \
        QMRV_ROW_NEXT() \
        const uint32_t c_ = QMRV_ROW_CAND(rw[jj_]); \
        once |= c_; \
        const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; \
        if (kk_ < key) { key = kk_; QMRV_KAV_SET(c_) } \
    } while (0)
#endif
#else
#define QMRV_ROW(i_) do { \
        const uint32_t jj_ = mrv_bfind(a | sl); \
        a &= ~(1u << jj_); \
        const uint32_t c_ = mrv_cand(rw[jj_], QN_A, QN_B, msk); \
        once |= c_; \
        const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; \
        if (kk_ < key) { key = kk_; QMRV_KAV_SET(c_) } \
    } while (0)
#endif
#else
#define QMRV_ROW(i_) do { \
        const uint32_t jj_ = mrv_bfind(a | 1u); \
        a &= ~(1u << jj_); \
        const uint32_t c_ = mrv_cand(rw[jj_], QN_A, QN_B, msk); \
        twice |= once & c_; \
        once |= c_; \
        nz += (c_ != 0u) ? 1u : 0u; \
        const uint32_t kk_ = (((uint32_t)__builtin_popcount(c_) - 1u) << 5) | jj_; \
        QMRV_SINGLES_ROW(c_, kk_) \
        if (kk_ < key) { key = kk_; QMRV_KAV_SET(c_) } \
        QMRV_KEEP(i_, c_, jj_) \
    } while (0)
#endif

/* 430: one frame off the stack (the text of the pop below), for the straight-line variants QMRV_POPLOOP 2 .. 4 */
#if QMRV_MULT
#define QMRV_F_COL(f_) (QMRV_HI32((f_), k27) & 31u)
#define QMRV_F_POS(f_) QMRV_HI32((f_), k21)
#else
#define QMRV_F_COL(f_) (f_ >> 5) & 31u          /* no outer parentheses: the default build's text is 443's, token for token */
#define QMRV_F_POS(f_) f_ >> 11
#endif
#ifndef QMRV_CK2
#define QMRV_CK2 2            /* 452: the default is 2 (the byte row table; nothing saved). 449: 1 = the two innermost rows that still have a sibling keep their state (dA, dB, fcol, alive,
                               * the row, the column taken, sp) in a two-entry ring in local memory. A pop goes to the top
                               * entry in one step, whatever the run of no-sibling frames above it; with no entry left the pop
                               * is 447's (two frames a trip off the u16 stack, which still holds every frame). To stay inside
                               * 112 B the row table is a byte a row and the set-up's row words share the block of the stack
                               * and the ring. The search is the same; only pop trips with nothing placed go away. */
#endif
/* 450: QMRV_CK2 2 = the layout of 1 only (the union, the byte table), nothing saved; 3 = the layout and the saves, never used
 * (every pop is 447's). Both are 447's search trip for trip: they say which part of 1 costs the time. */
/* 451: 4 = 1 with the ring as 32-bit words; 5 = one saved state at a fixed place (K = 1). */
#if QMRV_CK2 < 0 || QMRV_CK2 > 5
#error "QMRV_CK2 must be 0 .. 5"
#endif
#if QMRV_CK2 && (!QMRV_POSB || QMRV_RUNPOP != 0 || QMRV_CKPT != 0 || QMRV_POPLOOP != 2)
#error "QMRV_CK2 is written on QMRV_POSB with QMRV_POPLOOP 2, without QMRV_RUNPOP / QMRV_CKPT"
#endif
#ifndef QMRV_BITSH
#define QMRV_BITSH 1          /* 452: the default is 1. 448: how a queen's two diagonal bits are made (pop, and the next queen).
                               * 0 = 447: (uint64_t)1 << (col + pos) and (uint64_t)1 << (col + 32 - pos): two sums a queen.
                               * 1 = from the queen's one-hot column bit: (uint64_t)bit << pos and ((uint64_t)bit << 32) >> pos: no sum.
                               * 2 = (uint64_t)bit << pos and (uint64_t)bit << (32 - pos): one sum.
                               * The same two bits (pos <= 31, col <= 26): the search does not change. */
#endif
#ifndef QMRV_RPOS
#define QMRV_RPOS 1           /* 452: the default is 1. 448: 1 = the verdict reads rw[row] once (447 reads it for the candidates and again for r_pos) */
#endif
#if (QMRV_BITSH != 0 || QMRV_RPOS != 0) && !QMRV_POSB
#error "QMRV_BITSH / QMRV_RPOS are written on QMRV_POSB (447's default)"
#endif
#if QMRV_BITSH < 0 || QMRV_BITSH > 2
#error "QMRV_BITSH must be 0, 1 or 2"
#endif
#if QMRV_BITSH == 1
#define QMRV_QA(col_, bit_, pos_) ((uint64_t)(bit_) << (pos_))
#define QMRV_QB(col_, bit_, pos_) (((uint64_t)(bit_) << 32) >> (pos_))
#elif QMRV_BITSH == 2
#define QMRV_QA(col_, bit_, pos_) ((uint64_t)(bit_) << (pos_))
#define QMRV_QB(col_, bit_, pos_) ((uint64_t)(bit_) << (32u - (pos_)))
#endif
#if QMRV_BITSH
#define QMRV_POP1_BITS() { const uint32_t fb_ = 1u << fi; dA ^= QMRV_QA(fi, fb_, p_pos); dB ^= QMRV_QB(fi, fb_, p_pos); fcol ^= fb_; }
#else
#define QMRV_POP1_BITS() dA ^= (uint64_t)1 << (fi + p_pos); dB ^= (uint64_t)1 << (fi + 32u - p_pos); fcol ^= 1u << fi;
#endif
#if QMRV_FSC >= 2
#define QMRV_POP1() do { \
        sp -= 1; \
        f = (uint32_t)stk[sp]; \
        fi = QMRV_F_COL(f); \
        p_row = f & 31u; \
        p_pos = QMRV_F_POS(f); \
        QMRV_POP1_BITS() \
        alive ^= 1u << p_row; \
        apos ^= 1u << p_pos; \
        QM_COUNT(qm_popf); \
    } while (0)
#else
#define QMRV_POP1() do { \
        sp -= 1; \
        f = (uint32_t)stk[sp]; \
        fi = QMRV_F_COL(f); \
        p_row = f & 31u; \
        p_pos = QMRV_F_POS(f); \
        QMRV_POP1_BITS() \
        alive ^= 1u << p_row; \
        QM_COUNT(qm_popf); \
    } while (0)
#endif
#ifndef QMRV_RUNPOP
#define QMRV_RUNPOP 0         /* 443: 1 = ONE checkpoint in registers. A commit whose frame's row still has a sibling saves the parent
                               * (dA, dB, fcol, alive), that row, its pos, its remaining candidates and sp; frames pushed after it
                               * whose row has none left do not touch it. The next pop restores it in one step -- the whole run of
                               * no-sibling frames and the frame under them -- without reading the stack; the checkpoint is then
                               * spent and later pops go frame by frame (QMRV_POPLOOP) until a commit saves a new one.
                               * Needs QMRV_NOUNDO (the parent is still in its registers at the commit). 9 more registers.
                               * QMRV_STATS counts the checkpoint pops in "undo=". */
#endif
#if QMRV_RUNPOP && (!QMRV_NOUNDO || QMRV_CKPT != 0)
#error "443: QMRV_RUNPOP needs QMRV_NOUNDO 1 and QMRV_CKPT 0"
#endif
#ifndef QMRV_FLAT
#define QMRV_FLAT 0           /* 444: 1 = T (everything of a trip but the rows) is ONE STRAIGHT LINE: no branch but the fetch of the
                               * next record. Each step of T is taken by every lane and switched by a 0 / 1 value of its own:
                               * v (a scan has ended), ok, two (two rows left), com (commit), need (no candidate left), pop, pop2,
                               * sib, pl (place). A frame is undone by XORing (pop << bit), so an undo that does not happen is an
                               * XOR with 0; the rest are selects. The frame is stored at every trip (above the top when there is
                               * no commit) and the frames are read at every trip. What a trip decides is the default build's, trip
                               * for trip: the -DQMRV_STATS counters are equal.
                               * Why: 442 -- of T's 202.4 instructions a warp trip, 47.6 are register moves and 31.0 are branches
                               * and their sync points, and the branches, the sync points and the instructions right after them
                               * hold 27 % of all time samples. */
#endif
#ifndef QMRV_TWO
#define QMRV_TWO 0            /* 432: 1 = two rows left: the first two candidates are counted straight line (the loop stays for a third) */
#endif
#ifndef QMRV_KAV
#define QMRV_KAV 0            /* 432: 1 = the scan keeps the candidates of its best row in a register (the verdict does not reload them) */
#endif
#ifndef QMRV_SINGLES
#define QMRV_SINGLES 0        /* 432: 1 = a scan is dead when two rows have the same single candidate */
#endif
#ifndef QMRV_SCANCAP
#define QMRV_SCANCAP 0        /* 432: 1 = a scan ends after one trip (QMRV_K rows): the verdict uses the rows seen; no cover test then */
#endif
#if QMRV_KAV
#define QMRV_KAV_SET(c_) kav = (c_);
#else
#define QMRV_KAV_SET(c_)
#endif
#if QMRV_SINGLES
#define QMRV_SINGLES_ROW(c_, kk_) { const uint32_t s1_ = ((kk_) < 32u) ? (c_) : 0u; dup |= sing & s1_; sing |= s1_; }   /* kk_ < 32: exactly one candidate */
#define QMRV_SINGLES_RESET() sing = 0u; dup = 0u;
#define QMRV_SINGLES_OK() (dup == 0u)
#else
#define QMRV_SINGLES_ROW(c_, kk_)
#define QMRV_SINGLES_RESET()
#define QMRV_SINGLES_OK() (1)
#endif
#ifndef QMRV_COVER
#define QMRV_COVER 1          /* 1: a scan is dead when a free column is offered by no row. 0 (430 variant): that test is left out */
#endif
#if QMRV_COVER
#define QMRV_COVER_OK(fc_, on_) ((((fc_) & ~(on_)) & ~1u) == 0u)
#else
#define QMRV_COVER_OK(fc_, on_) (1)
#endif
#if (QMRV_IDEM || QMRV_NOUNDO || QMRV_TWOCF) && (QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_SINGLES != 0 || QMRV_SCANCAP != 0 || QMRV_TWO != 0)
#error "440: QMRV_IDEM / QMRV_NOUNDO / QMRV_TWOCF are written for the production variant (FORCED 0, CKPT 0, SINGLES 0, SCANCAP 0, TWO 0)"
#endif
#if QMRV_FLAT && (!QMRV_IDEM || !QMRV_NOUNDO || !QMRV_TWOCF || QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_POPLOOP != 2 || QMRV_RUNPOP != 0 || QMRV_KAV != 0 || QMRV_COVER != 1 || QMRV_SINGLES != 0 || QMRV_SCANCAP != 0 || QMRV_TWO != 0)
#error "444: QMRV_FLAT is written for the production options (IDEM 1, NOUNDO 1, TWOCF 1, FORCED 0, CKPT 0, POPLOOP 2, RUNPOP 0, KAV 0, COVER 1, SINGLES 0, SCANCAP 0, TWO 0)"
#endif
/* 445: three switches that move work off the integer (ALU) pipe. 444 found, and 443's six variants confirmed to 1 %, that a trip
 * weighs  ALU instructions + 0.25 x (IMAD + branch / sync instructions): the ALU pipe is the full one, the multiplier (FMA)
 * pipe -- IMAD -- is not. None of the three changes what a scan decides. All default to 0 (441's kernel). */
#ifndef QMRV_LOW
#define QMRV_LOW 0            /* 1: the rows of a scan are taken from the LOWEST alive slot up (was: the highest down). The next row is
                               * (a & -a) | sl -- sl is the lowest alive row of the scan, so the highest bit of that is the row -- and
                               * a &= ~(-a) takes it out: negate (IMAD), LOP3, FLO, LOP3 = 3 ALU a row (was LOP3, FLO, SHF, LOP3 = 4).
                               * The verdict is a minimum over the rows: the same. A scan of more than QMRV_K rows sees other rows
                               * in its first trip, so a row without a candidate can stop it a trip earlier or later. */
#endif
#ifndef QMRV_MULPOS
#define QMRV_MULPOS 0         /* 1: in R, a row's pos (w >> 27) is the high word of w * 32 (IMAD, not SHF). 32 is computed once, at
                               * run time, from the board mask and n4 (k32), so that the compiler keeps the multiply. */
#endif
#ifndef QMRV_MULT
#define QMRV_MULT 0           /* 1: the same in T -- the pos of the branching row, of the other row (two rows left) and of the row
                               * a pop comes back to, and a frame's column and pos (f >> 5, f >> 11). */
#endif
#if (QMRV_LOW || QMRV_MULPOS || QMRV_MULT) && (!QMRV_IDEM || !QMRV_NOUNDO || !QMRV_TWOCF || QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_POPLOOP != 2 || QMRV_RUNPOP != 0 || QMRV_KAV != 0 || QMRV_FLAT != 0)
#error "445: QMRV_LOW / QMRV_MULPOS / QMRV_MULT are written for the production options (IDEM 1, NOUNDO 1, TWOCF 1, FORCED 0, CKPT 0, POPLOOP 2, RUNPOP 0, KAV 0, FLAT 0)"
#endif
#define QMRV_HI32(x_, k_) ((uint32_t)(((uint64_t)(x_) * (uint64_t)(k_)) >> 32))    /* the high word of a 32 x 32 product */
/* mrv_cand with the pos taken by a multiply (k32 = 32 at run time) */
HOSTDEV POT_FORCEINLINE
static uint32_t qmrv_cand_mul(uint32_t w, uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t k32) {
    const uint32_t q = QMRV_HI32(w, k32);
    return w & fcol & ~((uint32_t)(dA >> q) | (uint32_t)((dB << q) >> 32));
}
/* 446: QMRV_POSB -- the row table holds a row's POS only; its candidates come from the two diagonal masks.
 * 439 found (439_static.c) that a row's static candidates are exactly "free column and no pre-placed queen on either diagonal":
 * with fA / fB = the diagonals that hold a static candidate of some row of the record, dA0 = ~fA and dB0 = ~fB give
 *     rw[j] & F == F & ~((dA0 >> q) | ((dB0 << q) >> 32))      for every row j (q = its pos, F = the free columns).
 * So the search starts from (dA0, dB0) instead of (0, 0) and a row's candidates are fcol & ~((dA >> q) | ((dB << q) >> 32)):
 * the AND with the row word and the shift that took the pos out of it are gone -- two ALU instructions a row evaluation
 * (LOP3 and SHF.R.U32.HI), 16 a trip in R and a few in T, and nothing is put in their place. The row slots, and with them the
 * order among rows with equally few candidates, are untouched: the search is the default build's, trip for trip.
 * The equality above is a property of the INPUT: NQ_LOGIC=rowscan counts the records where it fails (table_ne_masks; the
 * verdict is FAIL then in a QMRV_POSB build), and the CPU harness aborts on such a record. */
/* 447: the default (1) is defined above the row macro. Every build with an option outside the list below adds -DQMRV_POSB=0. */
#if QMRV_POSB && (!QMRV_IDEM || !QMRV_NOUNDO || !QMRV_TWOCF || QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_POPLOOP != 2 || QMRV_RUNPOP != 0 || QMRV_KAV != 0 || QMRV_FLAT != 0 || QMRV_LOW != 0 || QMRV_MULPOS != 0 || QMRV_MULT != 0)
#error "447: QMRV_POSB (1 by default) is written for the production options (IDEM 1, NOUNDO 1, TWOCF 1, FORCED 0, CKPT 0, POPLOOP 2, RUNPOP 0, KAV 0, FLAT 0, LOW 0, MULPOS 0, MULT 0): add -DQMRV_POSB=0"
#endif
/* 446: QMRV_SLK -- the walk over the rows of a scan without its OR. The default takes row = bfind(a | sl) and clears it: LOP3, FLO,
 * SHF, LOP3. Here a KEEPS the bit of sl (the lowest alive row of the scan) for as long as the scan runs -- a = (a & ~bit) | sl is
 * one LOP3 of three inputs -- so the row is bfind(a): FLO, SHF, LOP3, three ALU instructions a row (four), and the chain from one
 * row to the next is one instruction shorter. sl is evaluated last and then again and again (idempotent, as before). The scan
 * is over when a was sl alone BEFORE the last row of the trip: then a = 0 as before, and T sees what it has always seen. A lane
 * without a scan gets a = sl before the rows (one LOP3 a trip). Rows a trip: QMRV_K 8 only. Same trips, same verdicts. */
#ifndef QMRV_SLK
#define QMRV_SLK 0
#endif
#if QMRV_SLK && (!QMRV_IDEM || !QMRV_NOUNDO || !QMRV_TWOCF || QMRV_K != 8 || QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_FLAT != 0 || QMRV_LOW != 0 || QMRV_SCANCAP != 0)
#error "446: QMRV_SLK is written for IDEM 1, NOUNDO 1, TWOCF 1, K 8, FORCED 0, CKPT 0, FLAT 0, LOW 0, SCANCAP 0"
#endif
#ifndef QMRV_FSC
#define QMRV_FSC 3            /* 457: the default is 3 (456's night run: 0.9817 x at N=24, 0.9872 x at N=23). 454 (measurement): 1 = the row evaluation keeps twice; 2 = and the alive rows as a mask of their pos;
                               * 3 = and a column that exactly one row offers goes to that row. See the rev454 header note. */
#endif
#if QMRV_FSC < 0 || QMRV_FSC > 3
#error "QMRV_FSC must be 0 .. 3"
#endif
#if QMRV_FSC && (!QMRV_IDEM || !QMRV_NOUNDO || !QMRV_TWOCF || !QMRV_POSB || QMRV_K != 8 || QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_FLAT != 0 || QMRV_LOW != 0 || QMRV_SCANCAP != 0 || QMRV_SLK != 0 || QMRV_KAV != 0 || QMRV_SINGLES != 0 || QMRV_MULPOS != 0 || QMRV_MULT != 0 || QMRV_RUNPOP != 0 || QMRV_POPLOOP != 2 || QMRV_CK2 != 2 || QMRV_BITSH != 1 || QMRV_RPOS != 1 || QMRV_COVER != 1)
#error "454: QMRV_FSC is written for the defaults of 452 only"
#endif
#ifndef QMRV_PB
#define QMRV_PB 1             /* 456: the default is 1 (455: 0.9348 x at N=21, 0.9364 x at N=22). 455 (trial): 1 = the rows are kept by their pos (alive / ca / a are masks of pos, the frame holds no slot, the key's
                               * tie order comes from a pos -> slot byte table). With QMRV_FSC 1 / 3: twice / 454's rule on that build. See the rev455 header note. */
#endif
#if QMRV_PB != 0 && QMRV_PB != 1
#error "QMRV_PB must be 0 or 1"
#endif
#if QMRV_PB && (!QMRV_IDEM || !QMRV_NOUNDO || !QMRV_TWOCF || !QMRV_POSB || QMRV_K != 8 || QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_FLAT != 0 || QMRV_LOW != 0 || QMRV_SCANCAP != 0 || QMRV_SLK != 0 || QMRV_KAV != 0 || QMRV_SINGLES != 0 || QMRV_MULPOS != 0 || QMRV_MULT != 0 || QMRV_RUNPOP != 0 || QMRV_POPLOOP != 2 || QMRV_CK2 != 2 || QMRV_BITSH != 1 || QMRV_RPOS != 1 || QMRV_COVER != 1)
#error "455: QMRV_PB is written for the defaults of 452 only"
#endif
#if QMRV_PB && QMRV_FSC == 2
#error "455: QMRV_FSC 2 is 454's second mask; there is none with QMRV_PB (use 0, 1 or 3)"
#endif
#ifndef QMRV_RB1
#define QMRV_RB1 1            /* 461: the default is 1. 460: 0 = the rows that offer column c from brev64(cB) >> (31 - c) (two BREV). 1 = from
                               * brev32((uint32_t)(cB >> (c + 1))): the same 32 bits (bit r = cB's bit 32 + c - r), one BREV.
                               * 2 = 1, and the column is the HIGHEST one a single row offers (bfind(u), 1 << c) instead of the lowest
                               * (u & -u, bfind): the same count a record, the forced queens placed in another order. */
#endif
#ifndef QMRV_POP2M
#define QMRV_POP2M 4          /* 461: the default is 4 (460: 0.9743 x alone). 460: 0 = a pop takes the top frame off and then, under a branch, the next one (two XORs a word).
                               * 1 = both frames' bits are made first (the second one's from a 0 / 1 flag) and go in with one XOR a word. */
#endif
#ifndef QMRV_T2S
#define QMRV_T2S 1            /* 461: the default is 1. 460: 0 = the two-row count as 441 wrote it (o_pos = bfind(ca ^ 1 << r_pos), dd = |o_pos - r_pos|).
                               * 1 = hi = bfind(ca), lo = bfind(sl) (sl is ca's lowest bit), o_pos = hi ^ lo ^ r_pos, dd = hi - lo. */
#endif
#if QMRV_RB1 < 0 || QMRV_RB1 > 2 || QMRV_T2S < 0 || QMRV_T2S > 1
#error "460: QMRV_RB1 is 0 .. 2, QMRV_T2S is 0 or 1"
#endif
#ifndef QMRV_T2R
#define QMRV_T2R 3            /* 462: the default is 3. The two-row count from what the rows have just made. A scan of two rows is one trip: its
                               * row 1 is the higher row, its rows 2 .. 8 the lower one (sl). 0 = 461 (the verdict derives both rows again).
                               * 1 = the two candidate words are the trip's oc1 and oc8 (the count is the same with the two exchanged);
                               * 2 = 1, and dd = row 1's bit index - row 8's (no bfind); 3 = 2, and the two popcounts are the rows' too. */
#endif
#ifndef QMRV_SPP
#define QMRV_SPP 1            /* 462: the default is 1. The pop's first read. 0 = stk[sp - 1] (461: sp - 1 is made, then the address). 1 = (stk - 1)[sp]: the
                               * address from sp itself, one instruction fewer. (The stack by a pointer instead of sp was counted too:
                               * the pointer is 64 bits wide to nvcc, 647 instructions; not kept.) */
#endif
#ifndef QMRV_FB
#define QMRV_FB 0             /* 462: NOT in the default (more loads and a store for fewer ALU instructions: to be measured, not counted). 0 = a frame is one 16-bit word, p_pos | 0x20 (no sibling) | q_bi << 6 (461). 1 = a frame is two bytes in
                               * two tables: fa[sp] = p_pos | 0x80 (no sibling), fb[sp] = q_bi. Nothing to shift out of a word: the pop
                               * has three ALU instructions fewer and two byte loads more, the push one byte store more. The same
                               * 38 bytes, the same frames. (Two bytes side by side in one table: nvcc loads them as a word and takes
                               * them apart with PRMT -- 634 again; not kept.) */
#endif
#ifndef QMRV_RZ
#define QMRV_RZ 1             /* 462: the default is 1. 0 = after a verdict that leaves no branching row, "if (has_q == 0) p_av = 0" (461: a test and a select in
                               * every trip that has a verdict). 1 = that statement is not there. It never changes anything: has_q is 0
                               * only between a record's claim and its first queen, the claim is made with p_av == 0, and nothing
                               * between the two writes p_av. The CPU build stops ([QMRV-RZ]) if that is ever not so. */
#endif
#if QMRV_T2R < 0 || QMRV_T2R > 3 || QMRV_SPP < 0 || QMRV_SPP > 1 || QMRV_FB < 0 || QMRV_FB > 1 || QMRV_RZ < 0 || QMRV_RZ > 1
#error "462: QMRV_T2R is 0 .. 3, QMRV_SPP, QMRV_FB and QMRV_RZ are 0 or 1"
#endif
#ifndef QMRV_VN
#define QMRV_VN 1             /* 463: the default is 1. The verdict's order. 0 = 462 (the best row and its candidates first, then "two rows left?"). 1 = "two rows left?" first: the
                               * two-row count reads nothing of the best row (462's QMRV_T2R 3), so r_pos / av are made on the commit's
                               * path only and go straight to p_pos / p_av -- no copy of the two on the paths that do not commit. The same
                               * verdicts (a node with two rows never took 454's rule: it needs na > 2). */
#endif
#ifndef QMRV_HQ
#define QMRV_HQ 1             /* 463: the default is 1. "if (has_q != 0) push" at the commit. 0 = 462. 1 = the commit always pushes: the root's commit (the only one with
                               * has_q == 0) writes a frame too, flagged "no sibling" (p_av is 0 there: what QMRV_RZ rests on), and a record
                               * is finished at sp <= 1 instead of sp <= 0. That frame is what stk[-1] was: the frame under the bottom
                               * one. has_q, its test and the second copy of the commit's six moves go. The same trips. */
#endif
#ifndef QMRV_PZ
#define QMRV_PZ 2             /* 463: the default is 2. The pop's "if the frame has a sibling: p_av = ..." (p_av is 0 before it). 0 = 462 (a test and a branch).
                               * 1 .. 3 = no branch: the mask is 0 when the flag is set. 1: 0xFFFFFFFE shifted by fi + (f & 0x20) in 64 bits;
                               * 2: by fi | (f & 0x20); 3: (0xFFFFFFFE << fi) & (((f >> 5) & 1) - 1). */
#endif
#ifndef QMRV_PV
#define QMRV_PV 1             /* 463: the default is 1. The place. 0 = 462 (if (p_av != 0) { bit = lowest of p_av; p_av ^= bit; ... }). 1 = bit and p_av ^= bit are made
                               * before the test, which is then "bit != 0": with p_av == 0 the two leave p_av as it is. */
#endif
#ifndef QMRV_ONE
#define QMRV_ONE 1            /* 463: the default is 1. The constant 1 of "1 << n" in the trip. 0 = the literal (nvcc loads it into a register again in the pop, in the place and
                               * in the rows). 1 = bm & 1, made once before the loop (bm is odd; nvcc cannot know and keeps it). */
#endif
#ifndef QMRV_MK
#define QMRV_MK 2             /* 463: the default is 2. "A scan has ended and has no verdict yet". 0 = mode (462). 1 = key says it: the verdict sets key to 0, the
                               * place and the claim set it to "none" as before, and a row can only lower it; the verdict runs when key >= 32.
                               * 2 = as 1, but key is set to 0 where a lane is left WITHOUT a scan (the pop, the claim), not in the verdict:
                               * every way out of a verdict is a place (key = none), a pop or a claim. key starts at 0. mode is kept for
                               * the CPU statistics only. Needs QMRV_VN. */
#endif
#if QMRV_VN < 0 || QMRV_VN > 2 || QMRV_HQ < 0 || QMRV_HQ > 1 || QMRV_PZ < 0 || QMRV_PZ > 3 || QMRV_PV < 0 || QMRV_PV > 1 || QMRV_ONE < 0 || QMRV_ONE > 1 || QMRV_MK < 0 || QMRV_MK > 2
#error "463: QMRV_VN, QMRV_HQ, QMRV_PV, QMRV_ONE and QMRV_MK are 0 or 1, QMRV_PZ is 0 .. 3"
#endif
#if QMRV_MK && !QMRV_VN
#error "463: QMRV_MK is written in QMRV_VN's verdict"
#endif
#if QMRV_ONE
#define QMRV_1 one_
#else
#define QMRV_1 1u
#endif
#if (QMRV_VN || QMRV_HQ || QMRV_PZ || QMRV_PV || QMRV_ONE || QMRV_MK) && !(QMRV_PB && QMRV_T2R == 3 && QMRV_RZ && QMRV_FSC >= 3 && QMRV_RB1 == 1 && QMRV_POP2M == 4 && !QMRV_FB)
#error "463: QMRV_VN / QMRV_HQ / QMRV_PZ are written on 462's defaults (QMRV_T2R 3, QMRV_RZ 1, QMRV_FSC 3, QMRV_RB1 1, QMRV_POP2M 4, QMRV_FB 0)"
#endif
#if !defined(__CUDACC__)
#define QMRV_HQ_CHECK() do { if ((has_q == 0u && p_av != 0u) || sp >= MRV_MAXROWS) { fprintf(stderr, "[QMRV-HQ] pb idx=%lld sp=%d has_q=%u p_av=0x%x: the root's frame would not be flagged, or the stack is full\n", (long long)idx, sp, has_q, p_av); fflush(stderr); abort(); } } while (0)
#else
#define QMRV_HQ_CHECK() ((void)0)
#endif
#if !defined(__CUDACC__) && defined(QMRV_STATS)
#define QMRV_HQ_STAT() do { if (has_q != 0u) { qm_push++; } QM_MAXSP(sp - 1); } while (0)    /* the counters as 462's: the root's frame is not a queen's */
#else
#define QMRV_HQ_STAT() ((void)0)
#endif
/* 463: the commit's push without the test of has_q */
#define QMRV_HQ_PUSH() do { QMRV_HQ_CHECK(); stk[sp] = (uint16_t)(p_pos | ((p_av == 0u) ? 0x20u : 0u) | (q_bi << 6)); sp += 1; QMRV_HQ_STAT(); } while (0)
#ifndef QMRV_JMP
#define QMRV_JMP 1            /* 468: the default (467's trial J, taken). 1 = a pop jumps over the run of no-sibling frames on top of the stack; 0 = 466's kernel.
                               * A frame without a sibling is only there to take its queen off again. The pop walks such frames two a trip, and a
                               * trip that ends on one places nothing (idle_t, 16% of the trips: 72% of the commits have one child).
                               * With 1 the node state (dA, dB, fcol, alive) is the BASE of that run: a commit moves it to the node only when the
                               * frame it pushes has a sibling (jsp = the stack above that frame); a frame without one leaves it where it is.
                               * The pop sets sp = jsp -- the state is the base already, nothing is restored -- and then pops as before, in the
                               * same trip. The frames are still written: a run that ends up under a frame with a sibling is walked later.
                               * Because the node state is no longer the node, the queens are placed in the child state itself: the queen in
                               * hand comes off and the next goes on with one XOR (ob = the bit in hand; 0 after a commit or a pop), the
                               * commit takes the branching row out of ca, and the pop copies where it landed into the child state.
                               * The search tree is the default build's: the same scans, commits and queens, the same result a record.
                               * Counted on 466's T samples (N=21 .. 25): trips x 0.8677 / 0.8678 / 0.8668 / 0.8669 / 0.8670. */
#endif
#if QMRV_JMP && !(QMRV_PB && QMRV_HQ && QMRV_POP2M >= 4 && QMRV_PV)
#error "467: QMRV_JMP is written on 466's default build (QMRV_PB 1, QMRV_HQ 1, QMRV_POP2M 4 or 5, QMRV_PV 1)"
#endif
#if QMRV_FB
#define QMRV_FR_NOSIB 0x80u
#else
#define QMRV_FR_NOSIB 0x20u
#endif
#if QMRV_FSC >= 3 && QMRV_RB1
HOSTDEV POT_FORCEINLINE
static uint32_t qmrv_brev32(uint32_t x) {            /* bit 31 - i of the result = bit i of x */
#ifdef __CUDACC__
    uint32_t r_;
    asm("brev.b32 %0, %1;" : "=r"(r_) : "r"(x));
    return r_;
#else
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    return __builtin_bswap32(x);
#endif
}
#endif
#if QMRV_FSC >= 3
HOSTDEV POT_FORCEINLINE
static uint64_t qmrv_brev64(uint64_t x) {            /* bit 63 - i of the result = bit i of x */
#ifdef __CUDACC__
    /* r2: two brev.b32, written as mrv_bfind's bfind.u32 is (__brevll is __device__ only: not callable from a __host__ __device__ function) */
    const uint32_t lo_ = (uint32_t)x, hi_ = (uint32_t)(x >> 32);
    uint32_t rl_, rh_;
    asm("brev.b32 %0, %1;" : "=r"(rl_) : "r"(lo_));
    asm("brev.b32 %0, %1;" : "=r"(rh_) : "r"(hi_));
    return ((uint64_t)rl_ << 32) | (uint64_t)rh_;
#else
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return __builtin_bswap64(x);
#endif
}
#endif
HOSTDEV POT_FORCEINLINE
static uint32_t qmrv_cand_pos(uint32_t q, uint64_t dA, uint64_t dB, uint32_t fcol) {
    return fcol & ~((uint32_t)(dA >> q) | (uint32_t)((dB << q) >> 32));
}
#if QMRV_NOUNDO
#define QN_A cA
#define QN_B cB
#define QN_F cf
#define QN_L ca
#else
#define QN_A dA
#define QN_B dB
#define QN_F fcol
#define QN_L alive
#endif
#if QMRV_IDEM
#define QMRV_ROWS_OK()   (!QMRV_KDEAD(key))                            /* no row without a candidate */
#define QMRV_ROWS_DEAD() (QMRV_KDEAD(key))
#else
#define QMRV_ROWS_OK()   (nz == na)
#define QMRV_ROWS_DEAD() (nz + (uint32_t)__builtin_popcount(a) != na)
#endif

#if QMRV_PB
/* ---------------------------------------------------------------------
 * 455: process_queue_mrv WITH THE ROWS KEPT BY THEIR POS (QMRV_PB 1). The search of 452 (fewest candidates first, ties to the
 * lowest slot, column cover, two rows in closed form, 16-bit frames, at most two frames a pop trip, 8 rows a trip, the
 * idempotent row), written once more for the defaults only. What is different from the function in the #else below:
 *   alive / ca / a / sl   masks of POS (bit q = the row at pos q is alive), not of slots.
 *   a row evaluation      c = qmrv_cand_pos(jj, cA, cB, cf) straight from the bit index; key = (popcount(c) << 5) + pri[jj],
 *                         pri[pos] = the row's slot: the same key as 452's, so the same row wins (QMRV_ORDER's ties as they are).
 *   the verdict           r_pos = rw[key & 31] (slot -> pos, the one read of rw); the other row of a two-row node is
 *                         bfind(ca ^ (1 << r_pos)): no table.
 *   a frame               p_pos | (no sibling ? 0x20 : 0) | q_bi << 6. No slot in it: fi = f >> 6, p_pos = f & 31.
 *   QMRV_FSC 1 / 3        twice in the row evaluation / 454's rule. The row of a column that one row offers is
 *                         bfind(ca & ~((uint32_t)(cA >> c) | (uint32_t)(brev64(cB) >> (31 - c)))): its pos, which is all the
 *                         commit needs. No second mask, no pos -> slot read in the verdict.
 *   the block             pri (32 B) and the frames (36 B) lie in the words the record set-up's rwt uses (76 B); rw is 19 B.
 * Rows are evaluated from the highest POS down (452: the highest slot down). With at most 8 rows left that changes nothing; a scan
 * of 9 rows or more may meet its dead row a trip earlier or later (the same verdict). QMRV_FSC 0 and 1 walk 452's tree node for
 * node; 3 walks a smaller one (not f3's exactly: the row a short lane evaluates again is the lowest pos, not the lowest slot).
 * ------------------------------------------------------------------- */
#if QMRV_FSC
#define QMRV_PB_TWICE(c_) twice |= once & (c_);
#else
#define QMRV_PB_TWICE(c_)
#endif
#ifndef QMRV_SLM
#define QMRV_SLM 1            /* 461: the default is 1 (460: N=21 0.9658 x alone). 460: 0 = 457's walk (jj = bfind(a | sl); a &= ~bit). 1 .. 4: sl's bit stays in a, so the OR of every row
                               * goes: jj = bfind(a) and the bit is taken out unless it is sl's. The scan is over when the a the 8th row
                               * started from was sl alone (ap == sl). The spellings: 1 a ^= bit & ~sl; 2 a &= ~bit | sl;
                               * 3 a = (a & ~bit) | sl (446's QMRV_SLK, which nvcc turned back); 4 a -= bit & ~sl. Same rows, same order. */
#endif
#ifndef QMRV_OT
#define QMRV_OT 6             /* 461: the default is 6 (460: 0.9805 x alone). 460: 0 = once / twice row by row (twice |= once & c; once |= c). 1 / 2: the eight candidate words are kept
                               * and once / twice are made after the rows from groups of three (carry-save): the same two words.
                               * 1 majority as (x & y) | (z & (x | y)); 2 as (x & y) | (z & (x ^ y)). Needs QMRV_FSC. */
#endif
#ifndef QMRV_DX
#define QMRV_DX 1             /* 461: the default is 1 (460: B / A = 0.9863). 460, with QMRV_SLM: 1 = no code at the end of the trip for the row without a candidate; the trip's first
                               * test is (ap == sl || key < 32) instead. The same trips. */
#endif
#if QMRV_DX && !QMRV_SLM
#error "460: QMRV_DX needs QMRV_SLM"
#endif
#if QMRV_SLM < 0 || QMRV_SLM > 4 || QMRV_OT < 0 || QMRV_OT > 9
#error "460: QMRV_SLM is 0 .. 4, QMRV_OT is 0 .. 2"
#endif
#if QMRV_OT && !QMRV_FSC
#undef QMRV_OT
#define QMRV_OT 0             /* 461: no twice without QMRV_FSC -- nothing to make (460 stopped the build here; the default is 6 now) */
#endif
#if (QMRV_T2R || QMRV_SPP || QMRV_FB || QMRV_RZ) && !(QMRV_PB && QMRV_SLM == 1 && QMRV_OT && QMRV_T2S && QMRV_POP2M == 4 && QMRV_FSC)
#error "462: QMRV_T2R / QMRV_SPP / QMRV_FB / QMRV_RZ are written on 461's defaults (QMRV_PB 1, QMRV_SLM 1, QMRV_OT, QMRV_T2S 1, QMRV_POP2M 4)"
#endif
#ifndef QMRV_KP
#define QMRV_KP 0             /* 464 (trial): what breaks a tie between rows with equally few candidates. 0 = the row's slot, read from pri[] (463).
                               * 1 = the row's pos itself, lowest first; 2 = pos, highest first (the key is signed: pc * 32 - pos);
                               * 3 = pos ^ QMRV_KP_M, lowest first. With 1 .. 3 a row reads no table, and the verdict gets the row from the key.
                               * 465 (trial): 4 and 5 keep 463's order (the slot from the table: the SAME tree, trip for trip) and put the
                               * row's pos into the key below the slot, so the verdict takes the pos from the key and does not read rw.
                               * 4 = pc << 10 | pri[pos] << 5 | pos (one instruction more a row); 5 = the table holds (slot << 5) | pos
                               * as 16 bits (a row's instructions as 463's; the block: pk 56 B + the frames 38 B, rw lies under the frames). */
#endif
#ifndef QMRV_PKN
#define QMRV_PKN 28           /* 465, QMRV_KP 5: entries of the 16-bit table = the highest pos + 1 that a record may have (N <= 28) */
#endif
#ifndef QMRV_KP_M
#define QMRV_KP_M 8
#endif
#if QMRV_KP && !(QMRV_VN && QMRV_MK == 2)
#error "464: QMRV_KP is written on 463's defaults"
#endif
#if QMRV_ORDER_CR && !QMRV_PB
#error "466: QMRV_ORDER_CR is in the QMRV_PB search only; build an older kernel with -DQMRV_ORDER_CR=0"
#endif
#if QMRV_KP == 5 && (QMRV_FB || QMRV_POP2M < 4 || !QMRV_HQ)
#error "465: QMRV_KP 5 lays its table and the frames out for QMRV_FB 0, QMRV_POP2M 4, QMRV_HQ 1"
#endif
#if QMRV_KP == 0
#define QMRV_KK(pc_, jj_)   (((pc_) << 5) + (uint32_t)pri[jj_])
#define QMRV_KPOS(kv_)      ((uint32_t)rw[(kv_) & 31u])
#elif QMRV_KP == 1
#define QMRV_KK(pc_, jj_)   (((pc_) << 5) + (jj_))
#define QMRV_KPOS(kv_)      ((kv_) & 31u)
#elif QMRV_KP == 2
#define QMRV_KK(pc_, jj_)   (((pc_) << 5) - (jj_))
#define QMRV_KPOS(kv_)      ((0u - (kv_)) & 31u)
#elif QMRV_KP == 3
#define QMRV_KK(pc_, jj_)   (((pc_) << 5) + ((jj_) ^ (uint32_t)QMRV_KP_M))
#define QMRV_KPOS(kv_)      (((kv_) & 31u) ^ (uint32_t)QMRV_KP_M)
#elif QMRV_KP == 4
#define QMRV_KK(pc_, jj_)   (((pc_) << 10) + ((uint32_t)pri[jj_] << 5) + (jj_))   /* 465: 463's order (pc, then the slot), the pos below it */
#define QMRV_KPOS(kv_)      ((kv_) & 31u)
#elif QMRV_KP == 5
#define QMRV_KK(pc_, jj_)   (((pc_) << 10) + (uint32_t)pri[jj_])                   /* 465: pri[pos] is 16 bits here: (slot << 5) | pos */
#define QMRV_KPOS(kv_)      ((kv_) & 31u)
#else
#error "QMRV_KP is 0 .. 5"
#endif
#if QMRV_KP == 2
#define QMRV_KLT(a_, b_)    ((int32_t)(a_) < (int32_t)(b_))
#define QMRV_KDEAD(k_)      ((int32_t)(k_) <= 0)
#define QMRV_KNONE          0x7FFFFFE0u
#elif QMRV_KP >= 4
#define QMRV_KLT(a_, b_)    ((a_) < (b_))
#define QMRV_KDEAD(k_)      ((k_) < 1024u)                                          /* pc is 0: a row without a candidate (and 0: no scan) */
#define QMRV_KNONE          QMRV_KEY_NONE
#else
#define QMRV_KLT(a_, b_)    ((a_) < (b_))
#define QMRV_KDEAD(k_)      ((k_) < 32u)
#define QMRV_KNONE          QMRV_KEY_NONE
#endif
#if QMRV_SLM == 0
#define QMRV_PB_NEXT() const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_);
#elif QMRV_SLM == 1
#define QMRV_PB_NEXT() const uint32_t jj_ = mrv_bfind(a); a ^= (QMRV_1 << jj_) & ~sl;
#elif QMRV_SLM == 2
#define QMRV_PB_NEXT() const uint32_t jj_ = mrv_bfind(a); a &= ~(1u << jj_) | sl;
#elif QMRV_SLM == 3
#define QMRV_PB_NEXT() const uint32_t jj_ = mrv_bfind(a); a = (a & ~(1u << jj_)) | sl;
#else
#define QMRV_PB_NEXT() const uint32_t jj_ = mrv_bfind(a); a -= (1u << jj_) & ~sl;
#endif
#if QMRV_OT == 2
#define QMRV_MAJ(x_, y_, z_) (((x_) & (y_)) | ((z_) & ((x_) ^ (y_))))
#else
#define QMRV_MAJ(x_, y_, z_) (((x_) & (y_)) | ((z_) & ((x_) | (y_))))
#endif
#if QMRV_OT && QMRV_T2R >= 2
#define QMRV_PB_ROW(i_) \
        uint32_t oc##i_, oj##i_, op##i_; \
        do { \
        QMRV_PB_NEXT() \
        const uint32_t c_ = qmrv_cand_pos(jj_, cA, cB, cf); \
        const uint32_t pc_ = (uint32_t)__builtin_popcount(c_); \
        oc##i_ = c_; oj##i_ = jj_; op##i_ = pc_; \
        const uint32_t kk_ = QMRV_KK(pc_, jj_); \
        if (QMRV_KLT(kk_, key)) { key = kk_; } \
    } while (0)
#elif QMRV_OT
#define QMRV_PB_ROW(i_) \
        uint32_t oc##i_; \
        do { \
        QMRV_PB_NEXT() \
        const uint32_t c_ = qmrv_cand_pos(jj_, cA, cB, cf); \
        oc##i_ = c_; \
        const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + (uint32_t)pri[jj_]; \
        if (kk_ < key) { key = kk_; } \
    } while (0)
#else
#define QMRV_PB_ROW(i_) do { \
        QMRV_PB_NEXT() \
        const uint32_t c_ = qmrv_cand_pos(jj_, cA, cB, cf); \
        QMRV_PB_TWICE(c_) \
        once |= c_; \
        const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + (uint32_t)pri[jj_]; \
        if (kk_ < key) { key = kk_; } \
    } while (0)
#endif
#define QMRV_PB_POP1() do { \
        sp -= 1; \
        f = (uint32_t)stk[sp]; \
        fi = f >> 6; \
        p_pos = f & 31u; \
        QMRV_POP1_BITS() \
        alive ^= 1u << p_pos; \
        QM_COUNT(qm_popf); \
    } while (0)

QUEUE_DEV POT_FORCEINLINE
static uint64_t process_queue_mrv(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ rec_results, uint32_t* next_idx, int64_t m,
    uint32_t bm, uint32_t n4
) {
    /* one block: the record set-up's row words (rwt), and after the set-up the priority table and the frames. The set-up runs
     * with the stack empty; pri is written after the last read of rwt. */
#if QMRV_FB
    /* 462: the frames as two byte tables (fa: p_pos and the flag, fb: q_bi), one entry below the stack as 460's: 32 + 19 + 19 = 70 B */
    union { uint32_t w[QMRV_SLOTS]; struct { uint8_t pri[32]; uint8_t fa[MRV_MAXROWS + 1]; uint8_t fb[MRV_MAXROWS + 1]; } s; } qu;
    uint32_t * const rwt = qu.w;
    uint8_t  * const pri = qu.s.pri;    /* pos -> slot (the tie order of QMRV_ORDER) */
    uint8_t  * const fa = qu.s.fa + 1;
    uint8_t  * const fb = qu.s.fb + 1;
#elif QMRV_POP2M >= 4
    /* 460: one frame more, below the stack (stk[-1] = 0x20: "its row has no candidate left"). A pop that takes the bottom frame and
     * finds it without a sibling takes this one too: sp becomes -1, nothing is derived, and the next trip claims a record
     * (which sets sp to 0 and every mask anew). 32 + 38 = 70 B, inside the 76 B of the set-up's words as before. */
#if QMRV_KP == 5
    /* 465: the set-up's view is its row words (76 B) and rw (19 B); the search's view is the 16-bit table (56 B) and the frames (38 B).
     * pk is written after the last read of rwt and does not reach rw; the frames lie over rwt's tail and over rw, and the first frame
     * is pushed after the set-up (QMRV_HQ: nothing is written below the stack). No read of rw after the set-up. 96 B as before. */
    union { struct { uint32_t w[QMRV_SLOTS]; uint8_t rw[QMRV_SLOTS]; } su; struct { uint16_t pk[QMRV_PKN]; uint16_t stk[MRV_MAXROWS + 1]; } s; } qu;
    typedef char qmrv_pk_fits_[(sizeof(qu) <= 96u && QMRV_PKN <= 32 && sizeof(qu.s.pk) + 0u <= sizeof(qu.su.w)) ? 1 : -1];
    uint32_t * const rwt = qu.su.w;
    uint16_t * const pri = qu.s.pk;     /* pos -> (slot << 5) | pos */
    uint16_t * const stk = qu.s.stk + 1;
    uint8_t  * const rw = qu.su.rw;     /* slot -> pos; the set-up only */
#else
    union { uint32_t w[QMRV_SLOTS]; struct { uint8_t pri[32]; uint16_t stk[MRV_MAXROWS + 1]; } s; } qu;
    uint32_t * const rwt = qu.w;
    uint8_t  * const pri = qu.s.pri;    /* pos -> slot (the tie order of QMRV_ORDER) */
    uint16_t * const stk = qu.s.stk + 1;
#endif
#else
    union { uint32_t w[QMRV_SLOTS]; struct { uint8_t pri[32]; uint16_t stk[MRV_MAXROWS]; } s; } qu;
    uint32_t * const rwt = qu.w;
    uint8_t  * const pri = qu.s.pri;    /* pos -> slot (the tie order of QMRV_ORDER) */
    uint16_t * const stk = qu.s.stk;
#endif
#if QMRV_KP != 5
    uint8_t rw[QMRV_SLOTS];             /* slot -> pos; read once, by the verdict */
#endif
    uint64_t thread_total = 0;
    uint64_t total = 0;                 /* the current record's count */
    uint32_t w_lo = 0;                  /* ... and its weight */
    int64_t  idx = -1;                  /* no record yet */

    uint64_t dA = 0, dB = 0;            /* the parent */
    uint32_t fcol = 0, alive = 0;       /* alive: bit q = the row at pos q */
    uint64_t cA = 0, cB = 0;            /* the node being scanned (the parent with its tentative queen) */
    uint32_t cf = 0, ca = 0;
#if QMRV_MK
    uint32_t a = 0, once = 0, key = 0u, na = 0, mode = 0;
#else
    uint32_t a = 0, once = 0, key = QMRV_KEY_NONE, na = 0, mode = 0;
#endif
#if QMRV_ONE
    const uint32_t one_ = bm & 1u;      /* 463: 1 (bm is odd), as a value nvcc keeps in a register */
#endif
#if QMRV_FSC
    uint32_t twice = 0;
#endif
    uint32_t p_pos = 0, p_av = 0, q_bi = 0, has_q = 0;
    int      sp = 0;
#if QMRV_JMP
    int      jsp = 0;                   /* 467: the stack above the last frame with a sibling: the frames from jsp up have none */
    uint32_t ob = 0;                    /* the bit of the queen in hand; 0 after a commit or a pop */
#endif
    uint32_t sl = 1u;                   /* the row a finished lane evaluates again; pos 0 (no candidates: cf is 0) until the first scan */
#if QMRV_SLM
    uint32_t ap = 1u;                   /* 460: the a the trip's last row started from; ap == sl = every row of the scan has been evaluated */
    a = 1u;
#endif
#if QMRV_T2R
    uint32_t r1c = 0u, r8c = 0u;        /* 462: the candidate words of the last trip's rows 1 and 8 */
#endif
#if QMRV_T2R >= 2
    uint32_t r1j = 0u, r8j = 0u;        /* ... their bit indices (pos) */
#endif
#if QMRV_T2R >= 3
    uint32_t r1p = 0u, r8p = 0u;        /* ... and the popcounts of the two words */
#endif

    pri[0] = 0u;                        /* read by the rows of a lane that has had no scan yet */
    for (;;) {
        QM_COUNT(qm_trips);
#if QMRV_SLM && QMRV_DX
        if (ap == sl || QMRV_KDEAD(key)) {    /* 460: ... or a row without a candidate has been met (key stays under 32 until the next scan) */
#elif QMRV_SLM
        if (ap == sl) {
#else
        if (a == 0u) {
#endif
            QM_COUNT(qm_t);
#if QMRV_VN
#if QMRV_MK
            mode = 0u;                                              /* read by the CPU statistics only */
            if (!QMRV_KDEAD(key)) {                                       /* a scan has ended, and no row was without a candidate */
#else
            if (mode != 0u) {
#endif
                /* ---- the verdict of the scan that has just ended (463: two rows left is asked first) ---- */
#if !defined(__CUDACC__)
                uint32_t live_ = 0u;
#endif
                const uint32_t kv_ = key;
#if QMRV_MK == 1
                key = 0u;                                           /* this scan has its verdict */
#endif
#if QMRV_MK
                if (QMRV_COVER_OK(cf, once)) {
#else
                mode = 0u;
                if (QMRV_ROWS_OK() && QMRV_COVER_OK(cf, once)) {
#endif
                    if (na == 2u) {
                        /* two rows left, closed form: the scan of this node was the last trip, row 1 = the higher row (r1c), rows 2 .. 8 = sl (r8c) */
#if !defined(__CUDACC__)
                        {
                            const uint32_t rp_ = QMRV_KPOS(kv_);
                            const uint32_t av_ = qmrv_cand_pos(rp_, cA, cB, cf);
                            const uint32_t hi_ = mrv_bfind(ca), lo_ = mrv_bfind(sl);
                            const uint32_t oq_ = hi_ ^ lo_ ^ rp_;
                            const uint32_t ob_ = qmrv_cand_pos(oq_, cA, cB, cf);
                            const uint32_t x1_ = (rp_ == hi_) ? av_ : ob_, x8_ = (rp_ == hi_) ? ob_ : av_;
                            if (((ca >> rp_) & 1u) == 0u || av_ == 0u || r1c != x1_ || r8c != x8_ || r1j != hi_ || r8j != lo_
                                || r1p != (uint32_t)__builtin_popcount(x1_) || r8p != (uint32_t)__builtin_popcount(x8_)) {
                                fprintf(stderr, "[QMRV-T2R] pb idx=%lld ca=0x%x pos=%u: the rows' words 0x%x / 0x%x are not the two rows' candidates 0x%x / 0x%x\n",
                                        (long long)idx, ca, rp_, r1c, r8c, x1_, x8_);
                                fflush(stderr);
                                abort();
                            }
                        }
#endif
                        const uint32_t dd = r1j - r8j;
                        total += r1p * r8p
                               - (uint32_t)__builtin_popcount(r1c & r8c)
                               - (uint32_t)__builtin_popcount((r1c << dd) & r8c)
                               - (uint32_t)__builtin_popcount((r1c >> dd) & r8c);
                        QM_COUNT(qm_two);
                    } else {
#if QMRV_VN >= 2
                        /* commit: the tentative queen's frame goes on the stack first (the last use of the old p_pos / p_av),
                         * then the best row and its candidates are made in p_pos / p_av themselves */
#if !defined(__CUDACC__)
                        const uint32_t o_pos_ = p_pos, o_av_ = p_av;
#endif
#if QMRV_HQ
                        QMRV_HQ_PUSH();
#else
                        if (has_q != 0u) {
#if !defined(__CUDACC__)
                            if (sp >= MRV_MAXROWS) {
                                fprintf(stderr, "[QMRV-STACK-OVERFLOW] pb idx=%lld sp=%d\n", (long long)idx, sp);
                                fflush(stderr);
                                abort();
                            }
#endif
                            stk[sp] = (uint16_t)(p_pos | ((p_av == 0u) ? 0x20u : 0u) | (q_bi << 6));
                            sp += 1;
                            QM_COUNT(qm_push);
                            QM_MAXSP(sp);
                        }
#endif
#define r_pos p_pos
#define av p_av
                        r_pos = rw[kv_ & 31u];
                        av = qmrv_cand_pos(r_pos, cA, cB, cf);
#else
                        uint32_t r_pos = QMRV_KPOS(kv_);
                        uint32_t av = qmrv_cand_pos(r_pos, cA, cB, cf);
#endif
                        /* 454's rule: the best row branches, and a column has exactly one row -> that queen is forced (na > 2 here) */
                        if ((av & (av - 1u)) != 0u) {
                            const uint32_t u_ = once & ~twice & ~1u;
                            if (u_ != 0u) {
                                const uint32_t ub_ = u_ & (0u - u_);
                                const uint32_t uc_ = mrv_bfind(ub_);
                                const uint32_t rs_ = ca & ~((uint32_t)(cA >> uc_) | qmrv_brev32((uint32_t)(cB >> (uc_ + 1u))));
#if !defined(__CUDACC__)
                                if (rs_ == 0u || (rs_ & (rs_ - 1u)) != 0u) {
                                    fprintf(stderr, "[QMRV-FSC] pb idx=%lld column=%u rows=0x%x: not exactly one row\n", (long long)idx, uc_, rs_);
                                    fflush(stderr);
                                    abort();
                                }
#endif
                                r_pos = mrv_bfind(rs_);
                                av = ub_;
#if !defined(__CUDACC__)
                                if ((qmrv_cand_pos(r_pos, cA, cB, cf) & ub_) == 0u) {
                                    fprintf(stderr, "[QMRV-FSC] pb idx=%lld column=%u pos=%u: the row does not offer the column\n", (long long)idx, uc_, r_pos);
                                    fflush(stderr);
                                    abort();
                                }
#endif
                            }
                        }
#if !defined(__CUDACC__)
#if QMRV_KP == 5
                        if (na < 3u || ((ca >> r_pos) & 1u) == 0u || av == 0u || ((uint32_t)pri[r_pos] >> 5) == 0u || ((uint32_t)pri[r_pos] & 31u) != r_pos) {
#else
                        if (na < 3u || ((ca >> r_pos) & 1u) == 0u || av == 0u || (uint32_t)pri[r_pos] == 0u || (uint32_t)rw[pri[r_pos]] != r_pos) {
#endif
                            fprintf(stderr, "[QMRV-STATE] pb idx=%lld na=%u pos=%u av=%u key=0x%x ca=0x%x\n", (long long)idx, na, r_pos, av, kv_, ca);
                            fflush(stderr);
                            abort();
                        }
                        live_ = 1u;
#endif
#if QMRV_VN >= 2
#if !defined(__CUDACC__)
                        (void)o_pos_; (void)o_av_;
#endif
#if QMRV_JMP
#error "467: QMRV_JMP is not written for this commit (the default build does not come here)"
#endif
                        dA = cA;
                        dB = cB;
                        fcol = cf;
                        alive = ca;
                        QM_COUNT(qm_commit);
#undef r_pos
#undef av
#else
                        /* commit: this node becomes the parent; the tentative queen's frame goes on the stack */
#if QMRV_HQ
                        QMRV_HQ_PUSH();
#else
                        if (has_q != 0u) {
#if !defined(__CUDACC__)
                            if (sp >= MRV_MAXROWS) {
                                fprintf(stderr, "[QMRV-STACK-OVERFLOW] pb idx=%lld sp=%d\n", (long long)idx, sp);
                                fflush(stderr);
                                abort();
                            }
#endif
                            stk[sp] = (uint16_t)(p_pos | ((p_av == 0u) ? 0x20u : 0u) | (q_bi << 6));
                            sp += 1;
                            QM_COUNT(qm_push);
                            QM_MAXSP(sp);
                        }
#endif
#if QMRV_JMP
                        if (p_av != 0u) {                              /* 467: the frame just pushed has a sibling: this node is the base */
                            dA = cA;
                            dB = cB;
                            fcol = cf;
                            alive = ca;
                            jsp = sp;
                        }
                        ca ^= QMRV_1 << r_pos;                         /* the children's rows: the place no longer takes the row out */
                        ob = 0u;
#else
                        dA = cA;
                        dB = cB;
                        fcol = cf;
                        alive = ca;
#endif
                        p_pos = r_pos;
                        p_av = av;
                        QM_COUNT(qm_commit);
#endif
                    }
                }
#if !defined(__CUDACC__)
                if (live_ == 0u && has_q == 0u && p_av != 0u) {      /* 462: the root is dead, or was counted above: p_av is 0 as the claim left it */
                    fprintf(stderr, "[QMRV-RZ] pb idx=%lld: p_av=0x%x at a root without a branching row\n", (long long)idx, p_av);
                    fflush(stderr);
                    abort();
                }
#endif
            }
#else
            if (mode != 0u) {
                /* ---- the verdict of the scan that has just ended ---- */
                uint32_t live = 0u, av = 0u, r_pos = 0u;
                mode = 0u;
                if (QMRV_ROWS_OK() && QMRV_COVER_OK(cf, once)) {
                    r_pos = rw[key & 31u];
                    av = qmrv_cand_pos(r_pos, cA, cB, cf);
                    live = 1u;
#if QMRV_FSC >= 3
                    /* 454's rule: the best row branches, and a column has exactly one row -> that queen is forced */
                    if (na > 2u && (av & (av - 1u)) != 0u) {
                        const uint32_t u_ = once & ~twice & ~1u;
                        if (u_ != 0u) {
#if QMRV_RB1 == 2
                            const uint32_t uc_ = mrv_bfind(u_);
                            const uint32_t ub_ = 1u << uc_;
#else
                            const uint32_t ub_ = u_ & (0u - u_);
                            const uint32_t uc_ = mrv_bfind(ub_);
#endif
#if QMRV_RB1
                            const uint32_t rs_ = ca & ~((uint32_t)(cA >> uc_) | qmrv_brev32((uint32_t)(cB >> (uc_ + 1u))));
#else
                            const uint32_t rs_ = ca & ~((uint32_t)(cA >> uc_) | (uint32_t)(qmrv_brev64(cB) >> (31u - uc_)));
#endif
#if !defined(__CUDACC__)
                            if (rs_ == 0u || (rs_ & (rs_ - 1u)) != 0u) {
                                fprintf(stderr, "[QMRV-FSC] pb idx=%lld column=%u rows=0x%x: not exactly one row\n", (long long)idx, uc_, rs_);
                                fflush(stderr);
                                abort();
                            }
#endif
                            r_pos = mrv_bfind(rs_);
                            av = ub_;
#if !defined(__CUDACC__)
                            if ((qmrv_cand_pos(r_pos, cA, cB, cf) & ub_) == 0u) {
                                fprintf(stderr, "[QMRV-FSC] pb idx=%lld column=%u pos=%u: the row does not offer the column\n", (long long)idx, uc_, r_pos);
                                fflush(stderr);
                                abort();
                            }
#endif
                        }
                    }
#endif
                }
                if (live != 0u) {
#if !defined(__CUDACC__)
                    if (na < 2u || ((ca >> r_pos) & 1u) == 0u || av == 0u || (uint32_t)pri[r_pos] == 0u || (uint32_t)rw[pri[r_pos]] != r_pos) {
                        fprintf(stderr, "[QMRV-STATE] pb idx=%lld na=%u pos=%u av=%u key=0x%x ca=0x%x\n", (long long)idx, na, r_pos, av, key, ca);
                        fflush(stderr);
                        abort();
                    }
#endif
                    if (na == 2u) {
                        /* two rows left, closed form (QMRV_TWOCF): av is every candidate of the branching row here */
#if QMRV_T2R
                        /* 462: the scan of this node was the last trip: row 1 = the higher row (r1c), rows 2 .. 8 = sl (r8c) */
#if !defined(__CUDACC__)
                        {
                            const uint32_t hi_ = mrv_bfind(ca), lo_ = mrv_bfind(sl);
                            const uint32_t oq_ = hi_ ^ lo_ ^ r_pos;
                            const uint32_t ob_ = qmrv_cand_pos(oq_, cA, cB, cf);
                            const uint32_t x1_ = (r_pos == hi_) ? av : ob_, x8_ = (r_pos == hi_) ? ob_ : av;
                            if (r1c != x1_ || r8c != x8_
#if QMRV_T2R >= 2
                                || r1j != hi_ || r8j != lo_
#endif
#if QMRV_T2R >= 3
                                || r1p != (uint32_t)__builtin_popcount(x1_) || r8p != (uint32_t)__builtin_popcount(x8_)
#endif
                                ) {
                                fprintf(stderr, "[QMRV-T2R] pb idx=%lld ca=0x%x pos=%u: the rows' words 0x%x / 0x%x are not the two rows' candidates 0x%x / 0x%x\n",
                                        (long long)idx, ca, r_pos, r1c, r8c, x1_, x8_);
                                fflush(stderr);
                                abort();
                            }
                        }
#endif
#if QMRV_T2R >= 2
                        const uint32_t dd = r1j - r8j;
#else
                        const uint32_t dd = mrv_bfind(ca) - mrv_bfind(sl);
#endif
#if QMRV_T2R >= 3
                        total += r1p * r8p
#else
                        total += (uint32_t)__builtin_popcount(r1c) * (uint32_t)__builtin_popcount(r8c)
#endif
                               - (uint32_t)__builtin_popcount(r1c & r8c)
                               - (uint32_t)__builtin_popcount((r1c << dd) & r8c)
                               - (uint32_t)__builtin_popcount((r1c >> dd) & r8c);
#else
#if QMRV_T2S
                        const uint32_t hi_ = mrv_bfind(ca), lo_ = mrv_bfind(sl);
                        const uint32_t o_pos = hi_ ^ lo_ ^ r_pos;
                        const uint32_t dd = hi_ - lo_;
#else
                        const uint32_t o_pos = mrv_bfind(ca ^ (1u << r_pos));
#endif
                        const uint32_t ob = qmrv_cand_pos(o_pos, cA, cB, cf);
#if !QMRV_T2S
                        const uint32_t dd = (o_pos > r_pos) ? (o_pos - r_pos) : (r_pos - o_pos);
#endif
                        total += (uint32_t)__builtin_popcount(av) * (uint32_t)__builtin_popcount(ob)
                               - (uint32_t)__builtin_popcount(av & ob)
                               - (uint32_t)__builtin_popcount((av << dd) & ob)
                               - (uint32_t)__builtin_popcount((av >> dd) & ob);
#endif
                        live = 0u;
                        QM_COUNT(qm_two);
                    } else {
                        /* commit: this node becomes the parent; the tentative queen's frame goes on the stack */
#if QMRV_HQ
                        QMRV_HQ_PUSH();
#else
                        if (has_q != 0u) {
#if !defined(__CUDACC__)
                            if (sp >= MRV_MAXROWS) {
                                fprintf(stderr, "[QMRV-STACK-OVERFLOW] pb idx=%lld sp=%d\n", (long long)idx, sp);
                                fflush(stderr);
                                abort();
                            }
#endif
#if QMRV_FB
                            fa[sp] = (uint8_t)(p_pos | ((p_av == 0u) ? QMRV_FR_NOSIB : 0u));
                            fb[sp] = (uint8_t)q_bi;
#else
                            stk[sp] = (uint16_t)(p_pos | ((p_av == 0u) ? 0x20u : 0u) | (q_bi << 6));
#endif
                            sp += 1;
                            QM_COUNT(qm_push);
                            QM_MAXSP(sp);
                        }
#endif
#if QMRV_JMP
                        if (p_av != 0u) {                              /* 467: the frame just pushed has a sibling: this node is the base */
                            dA = cA;
                            dB = cB;
                            fcol = cf;
                            alive = ca;
                            jsp = sp;
                        }
                        ca ^= QMRV_1 << r_pos;                         /* the children's rows: the place no longer takes the row out */
                        ob = 0u;
#else
                        dA = cA;
                        dB = cB;
                        fcol = cf;
                        alive = ca;
#endif
                        p_pos = r_pos;
                        p_av = av;
                        QM_COUNT(qm_commit);
                    }
                }
#if QMRV_RZ
#if !defined(__CUDACC__)
                if (live == 0u && has_q == 0u && p_av != 0u) {      /* 462: the root is dead, or was counted above: p_av is 0 as the claim left it */
                    fprintf(stderr, "[QMRV-RZ] pb idx=%lld: p_av=0x%x at a root without a branching row\n", (long long)idx, p_av);
                    fflush(stderr);
                    abort();
                }
#endif
#else
                if (live == 0u) {
                    if (has_q == 0u) {
                        p_av = 0u;                                  /* the root is dead, or was counted above */
                    }
                }
#endif
            }
#endif
            if (p_av == 0u) {
#if QMRV_JMP
#if !defined(__CUDACC__) && defined(QMRV_STATS)
                qm_undo += (uint64_t)(sp - jsp);                     /* the frames jumped (undo counts nothing else in this path) */
#endif
                sp = jsp;                                            /* 467: the run on top in one step; the node state is its base already */
#endif
#if QMRV_POP2M >= 4
#if QMRV_HQ
                if (sp <= 1) {                                       /* 463: only the root's frame is left, or nothing */
#else
                if (sp <= 0) {
#endif
                    sp = 0;
#if QMRV_JMP
                    jsp = 0;
#endif
#else
                if (sp == 0) {
#endif
                    /* ---- the record is finished (or this is the start): bank it and take the next one ---- */
                    if (idx >= 0) {
#if QMRV_FSC == 1
                        if ((twice & ~once) != 0u) total += 1u;          /* never true (twice is part of once); the read keeps twice */
#endif
                        rec_results[idx] = total * (uint64_t)w_lo;       /* one result per RECORD */
                        thread_total += 1u;
                    }
                    total = 0;
#if QMRV_MK == 2
                    key = 0u;                                        /* 463: no scan until the set-up below starts one */
#endif
                    idx = (int64_t)QUEUE_CLAIM(next_idx);                /* the next unclaimed record of the whole grid */
#if QMRV_ORDER_TAB && defined(QMRV_STATS)
                    if (qmrv_rtrips != NULL && idx <= m) qmrv_rtrips[idx] = qm_trips;   /* 467, counting: the trips of the records before this one */
#endif
                    if (idx >= m) {
                        break;
                    }
                    QM_COUNT(qm_refill);
                    const uint32_t root_a = free_arr[idx] & bm;
                    w_lo = w_lo_arr[idx];
                    has_q = 0u;
                    if (root_a != 0u) {
                        uint32_t nrows = 0u, imm = 0u;
                        const uint32_t rc = qmrv_rows(ld_arr[idx], rd_arr[idx], col_arr[idx], root_a,
                                                      ctrl0_arr[idx], markctrl_arr[idx], meta_next, bm, n4,
                                                      rwt, &nrows, &imm);
#if !defined(__CUDACC__)
                        if (rc == 2u) {
                            fprintf(stderr, "[MRV-ROWS-OVERFLOW] qmrv idx=%lld rows=%u (MRV_MAXROWS=%d, pos <= 31)\n", (long long)idx, nrows, MRV_MAXROWS);
                            fflush(stderr);
                            abort();
                        }
                        if (rc == 1u) {
                            uint32_t cover = 0u;
                            for (uint32_t s = 0u; s < nrows; s++) cover |= rwt[QMRV_SLOT(s)] & 0x07FFFFFFu;
                            if ((uint32_t)__builtin_popcount(cover) > nrows || nrows < 2u) {
                                fprintf(stderr, "[MRV-COVER-EXCEEDS-ROWS] qmrv idx=%lld rows=%u static_cover=0x%x\n", (long long)idx, nrows, cover);
                                fflush(stderr);
                                abort();
                            }
                        }
#endif
                        if (rc == 1u) {
                            /* the root scan: no queen placed, every row alive */
                            uint64_t fA = 0, fB = 0;
                            uint32_t sm_ = 0u;                           /* the slots of depths 0 .. nrows - 1 */
#if !defined(__CUDACC__)
                            uint32_t w0[QMRV_SLOTS];
                            for (int s = 0; s < QMRV_SLOTS; s++) w0[s] = rwt[s];
#endif
#if QMRV_ORDER_CR
                            const int cr_ = (nrows > (uint32_t)(QMRV_ORDER_C + QMRV_ORDER_CD)) ? (int)nrows - QMRV_ORDER_CD : QMRV_ORDER_C;   /* 466 */
#endif
#if QMRV_ORDER_TAB
                            (void)cr_;
#endif
                            fcol = bm & ~col_arr[idx];
                            alive = 0u;
                            for (uint32_t dd = 0u; dd < nrows; dd++) {
                                /* 446: the diagonals that hold a static candidate; every other one is blocked from the start */
#if QMRV_ORDER_CR
                                const uint32_t s0_ = (uint32_t)QMRV_SLOT((int)dd);          /* where qmrv_rows put the row's word */
#if QMRV_ORDER_TAB
                                const uint32_t s_ = (uint32_t)qmrv_otab[nrows][dd];         /* 467, counting: the slot from the run's table */
#else
                                const uint32_t s_ = qmrv_slot_c((int)dd, cr_);              /* the row's slot = its place in the tie order */
#endif
                                const uint32_t w_ = rwt[s0_];
#else
                                const uint32_t s_ = (uint32_t)QMRV_SLOT((int)dd);
                                const uint32_t w_ = rwt[s_];
#endif
                                const uint32_t q_ = w_ >> 27;
                                const uint32_t c_ = w_ & fcol;
                                fA |= (uint64_t)c_ << q_;
                                fB |= (uint64_t)c_ << (32u - q_);
                                alive |= 1u << q_;
                                sm_ |= 1u << s_;
                                rw[s_] = (uint8_t)q_;
#if !defined(__CUDACC__) && QMRV_KP == 5
                                if (q_ >= (uint32_t)QMRV_PKN) {
                                    fprintf(stderr, "[QMRV-PK] idx=%lld slot=%u pos=%u: the 16-bit table has %d entries\n", (long long)idx, s_, q_, QMRV_PKN);
                                    fflush(stderr);
                                    abort();
                                }
#endif
                            }
                            dA = ~fA;
                            dB = ~fB;
#if !defined(__CUDACC__)
                            if ((uint32_t)__builtin_popcount(alive) != nrows) {
                                fprintf(stderr, "[QMRV-PB] idx=%lld rows=%u pos mask=0x%x: two rows at one pos\n", (long long)idx, nrows, alive);
                                fflush(stderr);
                                abort();
                            }
                            for (uint32_t dd = 0u; dd < nrows; dd++) {
                                const uint32_t sw_ = (uint32_t)QMRV_SLOT((int)dd);         /* the row's word */
#if QMRV_ORDER_TAB
                                const uint32_t s_ = (uint32_t)qmrv_otab[nrows][dd];
#elif QMRV_ORDER_CR
                                const uint32_t s_ = qmrv_slot_c((int)dd, cr_);
#else
                                const uint32_t s_ = sw_;
#endif
                                if (qmrv_cand_pos(rw[s_], dA, dB, fcol) != (w0[sw_] & 0x07FFFFFFu)) {
                                    fprintf(stderr, "[QMRV-POSB] idx=%lld slot=%u: the row's candidates 0x%x are not what the masks give (0x%x)\n",
                                            (long long)idx, s_, w0[sw_] & 0x07FFFFFFu, qmrv_cand_pos(rw[s_], dA, dB, fcol));
                                    fflush(stderr);
                                    abort();
                                }
                            }
#endif
                            /* pos -> slot. After the loop above: the table lies in the words rwt used. One row a pass (454 r2: not unrolled). */
#ifdef __CUDACC__
#pragma unroll 1
#endif
                            for (uint32_t al_ = sm_; al_ != 0u; ) {
                                const uint32_t s_ = mrv_bfind(al_);
                                al_ ^= 1u << s_;
#if QMRV_KP == 5
                                pri[rw[s_]] = (uint16_t)((s_ << 5) | (uint32_t)rw[s_]);
#else
                                pri[rw[s_]] = (uint8_t)s_;
#endif
                            }
#if QMRV_FB
                            fa[-1] = (uint8_t)QMRV_FR_NOSIB;             /* after the last read of rwt, as pri */
                            fb[-1] = (uint8_t)0u;
#elif QMRV_POP2M >= 4 && !QMRV_HQ
                            stk[-1] = (uint16_t)0x20u;                   /* after the last read of rwt, as pri */
#endif
                            cA = dA;
                            cB = dB;
                            cf = fcol;
                            ca = alive;
                            a = alive;
                            sl = a & (0u - a);
                            once = 0u;
#if QMRV_FSC
                            twice = 0u;
#endif
                            key = QMRV_KNONE;
                            na = nrows;
                            mode = 1u;
                            QM_COUNT(qm_scans);
                        } else {
                            total = (uint64_t)imm;                       /* banked with w_lo on the next trip (rc 2: 0) */
                        }
                    }
                } else {
                    /* ---- pop: take the queen of the top frame off; its row is the branching row again. A second frame in the
                     * same trip when the first one's queen was its row's last candidate (QMRV_POPLOOP 2). ---- */
                    uint32_t f, fi;
                    QM_COUNT(qm_pop);
#if QMRV_MK == 2
                    key = 0u;                                        /* 463: no scan, unless the place below starts one */
#endif
#if QMRV_POP2M
                    {
                        /* 460: the top frame always; the one under it when the top one's row has no candidate left (t2_). The second
                         * frame's bits are shifts of t2_ (0 or 1), so both frames go into the masks with one XOR a word, and
                         * stk[sp] after the step is the frame whose row branches next (the top one again when t2_ is 0). */
#if QMRV_FB
#if QMRV_SPP
                        const uint32_t f1_ = (uint32_t)(fa - 1)[sp];
                        const uint32_t i1_ = (uint32_t)(fb - 1)[sp], q1_ = f1_ & 31u;
#else
                        const uint32_t f1_ = (uint32_t)fa[sp - 1];
                        const uint32_t i1_ = (uint32_t)fb[sp - 1], q1_ = f1_ & 31u;
#endif
                        const uint32_t t2_ = f1_ >> 7;
                        const uint32_t b1_ = 1u << i1_;
                        sp = sp - 1 - (int)t2_;
                        f = (uint32_t)fa[sp];
                        fi = (uint32_t)fb[sp];
#else
#if QMRV_SPP
                        const uint32_t f1_ = (uint32_t)(stk - 1)[sp];
#else
                        const uint32_t f1_ = (uint32_t)stk[sp - 1];
#endif
#if QMRV_POP2M >= 4
                        const uint32_t t2_ = (f1_ >> 5) & 1u;
#elif QMRV_POP2M == 2
                        const uint32_t t2_ = (f1_ >> 5) & (uint32_t)(sp > 1);
#elif QMRV_POP2M == 3
                        uint32_t t2_ = 0u;
                        if ((f1_ & 0x20u) != 0u) { if (sp != 1) { t2_ = 1u; } }
#else
                        const uint32_t t2_ = ((f1_ & 0x20u) != 0u && sp != 1) ? 1u : 0u;
#endif
                        const uint32_t i1_ = f1_ >> 6, q1_ = f1_ & 31u;
                        const uint32_t b1_ = QMRV_1 << i1_;
#if QMRV_POP2M == 5
                        f = (uint32_t)(stk + sp - 1)[-(int)t2_];
                        sp = sp - 1 - (int)t2_;
#else
                        sp = sp - 1 - (int)t2_;
                        f = (uint32_t)stk[sp];
#endif
                        fi = f >> 6;
#endif
                        p_pos = f & 31u;
                        {
                            const uint32_t b2_ = t2_ << fi;
                            dA ^= QMRV_QA(i1_, b1_, q1_) ^ QMRV_QA(fi, b2_, p_pos);
                            dB ^= QMRV_QB(i1_, b1_, q1_) ^ QMRV_QB(fi, b2_, p_pos);
                            fcol ^= b1_ ^ b2_;
                            alive ^= (QMRV_1 << q1_) ^ (t2_ << p_pos);
                        }
                        QM_COUNT(qm_popf);
#if !defined(__CUDACC__) && defined(QMRV_STATS)
#if QMRV_HQ
                        if (t2_ != 0u && sp >= 1) qm_popf++;            /* 463: the root's frame is not counted */
#else
                        if (t2_ != 0u && sp >= 0) qm_popf++;
#endif
#endif
                    }
#else
                    QMRV_PB_POP1();
                    if ((f & 0x20u) != 0u && sp != 0) {
                        QMRV_PB_POP1();
                    }
#endif
#if QMRV_JMP
                    cA = dA;                                         /* 467: the queens are placed in the child state */
                    cB = dB;
                    cf = fcol;
                    ca = alive ^ (QMRV_1 << p_pos);
                    ob = 0u;
                    jsp = sp;
#endif
#if QMRV_PZ == 1
                    p_av = qmrv_cand_pos(p_pos, dA, dB, fcol) & (uint32_t)(0xFFFFFFFEull << (fi + (f & 0x20u)));     /* 463: 0 when the frame has no sibling */
#elif QMRV_PZ == 2
                    p_av = qmrv_cand_pos(p_pos, dA, dB, fcol) & (uint32_t)(0xFFFFFFFEull << (fi | (f & 0x20u)));
#elif QMRV_PZ == 3
                    p_av = qmrv_cand_pos(p_pos, dA, dB, fcol) & (0xFFFFFFFEu << fi) & (((f >> 5) & 1u) - 1u);
#else
                    if ((f & QMRV_FR_NOSIB) == 0u) {
                        p_av = qmrv_cand_pos(p_pos, dA, dB, fcol) & (0xFFFFFFFEu << fi);
                    }
#endif
                }
            }
#if QMRV_PV
            const uint32_t bit = p_av & (0u - p_av);                /* 463: 0 when there is nothing to place */
            p_av ^= bit;
            if (bit != 0u) {
#else
            if (p_av != 0u) {
                /* ---- place the next queen of the branching row and start the scan of that child ---- */
                const uint32_t bit = p_av & (0u - p_av);
                p_av ^= bit;
#endif
                q_bi = mrv_bfind(bit);
#if QMRV_JMP
                {
                    const uint32_t x_ = ob ^ bit;                    /* 467: the queen in hand off, the next one on */
                    cA ^= (uint64_t)x_ << p_pos;
                    cB ^= ((uint64_t)x_ << 32) >> p_pos;
                    cf ^= x_;
                    ob = bit;
                }
#else
                cA = dA ^ QMRV_QA(q_bi, bit, p_pos);
                cB = dB ^ QMRV_QB(q_bi, bit, p_pos);
                cf = fcol ^ bit;
                ca = alive ^ (QMRV_1 << p_pos);
#endif
                has_q = 1u;
                a = ca;
                sl = a & (0u - a);
                once = 0u;
#if QMRV_FSC
                twice = 0u;
#endif
                key = QMRV_KNONE;
                na = (uint32_t)__builtin_popcount(ca);
                mode = 1u;
                QM_COUNT(qm_place);
                QM_COUNT(qm_scans);
            }
#if !defined(__CUDACC__) && defined(QMRV_STATS)
#if QMRV_SLM
            if (mode == 0u) qm_idle_t++;
#else
            if (a == 0u) qm_idle_t++;
#endif
#endif
        }

        /* ---- R: 8 rows, no branch ---- */
#if !defined(__CUDACC__) && defined(QMRV_STATS)
        const uint32_t qm_a0 = a;
#if QMRV_SLM
        const uint32_t qm_ap0 = ap;         /* != sl: a scan of 9 rows or more is under way */
#endif
#endif
        QMRV_PB_ROW(1);
        QMRV_PB_ROW(2);
        QMRV_PB_ROW(3);
        QMRV_PB_ROW(4);
        QMRV_PB_ROW(5);
        QMRV_PB_ROW(6);
        QMRV_PB_ROW(7);
#if QMRV_SLM
        ap = a;
#endif
        QMRV_PB_ROW(8);
#if QMRV_T2R
        r1c = oc1; r8c = oc8;               /* 462: read by the two-row count of the next trip */
#endif
#if QMRV_T2R >= 2
        r1j = oj1; r8j = oj8;
#endif
#if QMRV_T2R >= 3
        r1p = op1; r8p = op8;
#endif
#if QMRV_OT == 3
        {   /* 460: the same, two groups side by side in 64-bit words (so that the optimiser keeps the candidate words as they are) */
            const uint64_t x_ = (uint64_t)oc1 | ((uint64_t)oc4 << 32), y_ = (uint64_t)oc2 | ((uint64_t)oc5 << 32), z_ = (uint64_t)oc3 | ((uint64_t)oc6 << 32);
            const uint64_t o_ = x_ | y_ | z_, t_ = QMRV_MAJ(x_, y_, z_);
            const uint32_t oA_ = (uint32_t)o_, oB_ = (uint32_t)(o_ >> 32), tA_ = (uint32_t)t_, tB_ = (uint32_t)(t_ >> 32);
            const uint32_t oC_ = oc7 | oc8 | once, tC_ = QMRV_MAJ(oc7, oc8, once);
            twice |= tA_ | tB_ | tC_ | QMRV_MAJ(oA_, oB_, oC_);
            once = oA_ | oB_ | oC_;
        }
#elif QMRV_OT == 4
        {   /* 460: as 3, and the third group (rows 7, 8 and the scan's once) in 64-bit words too: both halves hold the same three words in turn */
            const uint64_t x_ = (uint64_t)oc1 | ((uint64_t)oc4 << 32), y_ = (uint64_t)oc2 | ((uint64_t)oc5 << 32), z_ = (uint64_t)oc3 | ((uint64_t)oc6 << 32);
            const uint64_t o_ = x_ | y_ | z_, t_ = QMRV_MAJ(x_, y_, z_);
            const uint32_t oA_ = (uint32_t)o_, oB_ = (uint32_t)(o_ >> 32), tA_ = (uint32_t)t_, tB_ = (uint32_t)(t_ >> 32);
            const uint64_t u_ = (uint64_t)oc7 | ((uint64_t)oc8 << 32), v_ = (uint64_t)oc8 | ((uint64_t)once << 32), w_ = (uint64_t)once | ((uint64_t)oc7 << 32);
            const uint64_t o3_ = u_ | v_ | w_, t3_ = QMRV_MAJ(u_, v_, w_);
            const uint32_t oC_ = (uint32_t)o3_, tC_ = (uint32_t)(t3_ >> 32);
            twice |= tA_ | tB_ | tC_ | QMRV_MAJ(oA_, oB_, oC_);
            once = oA_ | oB_ | oC_;
        }
#elif QMRV_OT == 5
        {   /* 460: as 4, and the second level side by side too (low half: the three groups' once words; high half: their twice words) */
            const uint64_t x_ = (uint64_t)oc1 | ((uint64_t)oc4 << 32), y_ = (uint64_t)oc2 | ((uint64_t)oc5 << 32), z_ = (uint64_t)oc3 | ((uint64_t)oc6 << 32);
            const uint64_t o_ = x_ | y_ | z_, t_ = QMRV_MAJ(x_, y_, z_);
            const uint64_t u_ = (uint64_t)oc7 | ((uint64_t)oc8 << 32), v_ = (uint64_t)oc8 | ((uint64_t)once << 32), w_ = (uint64_t)once | ((uint64_t)oc7 << 32);
            const uint64_t o3_ = u_ | v_ | w_, t3_ = QMRV_MAJ(u_, v_, w_);
            const uint64_t p_ = (uint64_t)(uint32_t)o_ | ((uint64_t)(uint32_t)t_ << 32);                   /* oA | tA << 32 */
            const uint64_t q_ = (o_ >> 32) | (t_ & 0xFFFFFFFF00000000ULL);                                  /* oB | tB << 32 */
            const uint64_t r_ = (uint64_t)(uint32_t)o3_ | (t3_ & 0xFFFFFFFF00000000ULL);                    /* oC | tC << 32 */
            const uint64_t o2_ = p_ | q_ | r_, m2_ = QMRV_MAJ(p_, q_, r_);
            twice |= (uint32_t)(o2_ >> 32) | (uint32_t)m2_;
            once = (uint32_t)o2_;
        }
#elif QMRV_OT == 6 || QMRV_OT == 7
        {   /* 460: as 4 with the second-level majority spelled so that it is not spread over the ORs (6: with XORs; 7: in 64-bit words) */
            const uint64_t x_ = (uint64_t)oc1 | ((uint64_t)oc4 << 32), y_ = (uint64_t)oc2 | ((uint64_t)oc5 << 32), z_ = (uint64_t)oc3 | ((uint64_t)oc6 << 32);
            const uint64_t o_ = x_ | y_ | z_, t_ = QMRV_MAJ(x_, y_, z_);
            const uint32_t oA_ = (uint32_t)o_, oB_ = (uint32_t)(o_ >> 32), tA_ = (uint32_t)t_, tB_ = (uint32_t)(t_ >> 32);
            const uint64_t u_ = (uint64_t)oc7 | ((uint64_t)oc8 << 32), v_ = (uint64_t)oc8 | ((uint64_t)once << 32), w_ = (uint64_t)once | ((uint64_t)oc7 << 32);
            const uint64_t o3_ = u_ | v_ | w_, t3_ = QMRV_MAJ(u_, v_, w_);
            const uint32_t oC_ = (uint32_t)o3_, tC_ = (uint32_t)(t3_ >> 32);
#if QMRV_OT == 6
            const uint32_t m2_ = ((oA_ ^ oB_) & (oA_ ^ oC_)) ^ oA_;
            twice |= tA_ | tB_ | tC_ | m2_;
            once = oA_ | oB_ | oC_;
#else
            const uint64_t p_ = (uint64_t)oA_ | ((uint64_t)oB_ << 32), q_ = (uint64_t)oB_ | ((uint64_t)oC_ << 32), r_ = (uint64_t)oC_ | ((uint64_t)oA_ << 32);
            const uint64_t o2_ = p_ | q_ | r_, m2_ = QMRV_MAJ(p_, q_, r_);
            twice |= tA_ | tB_ | tC_ | (uint32_t)(m2_ >> 32);
            once = (uint32_t)o2_;
#endif
        }
#elif QMRV_OT
        {   /* 460: once / twice of the eight rows and what the scan had before them, three at a time */
            const uint32_t oA_ = oc1 | oc2 | oc3, tA_ = QMRV_MAJ(oc1, oc2, oc3);
            const uint32_t oB_ = oc4 | oc5 | oc6, tB_ = QMRV_MAJ(oc4, oc5, oc6);
            const uint32_t oC_ = oc7 | oc8 | once, tC_ = QMRV_MAJ(oc7, oc8, once);
            twice |= tA_ | tB_ | tC_ | QMRV_MAJ(oA_, oB_, oC_);
            once = oA_ | oB_ | oC_;
        }
#endif
#if !defined(__CUDACC__) && defined(QMRV_STATS)
#if QMRV_SLM
        if (mode == 1u) {                   /* a lane without a scan may walk what a stopped scan left (QMRV_DX): not rows of a scan */
            qm_rows += (uint64_t)__builtin_popcount(qm_a0) - (uint64_t)__builtin_popcount(a) + ((ap == sl && (qm_a0 != sl || qm_ap0 != sl)) ? 1u : 0u);
        }
#else
        qm_rows += (uint64_t)__builtin_popcount(qm_a0) - (uint64_t)__builtin_popcount(a);
#endif
#endif
        /* ---- stop the scan: a row without a candidate ---- */
#if QMRV_SLM && QMRV_DX
        /* 460: nothing to do here: the test at the top of the trip reads key. */
#if !defined(__CUDACC__) && defined(QMRV_STATS)
        if (mode == 1u && QMRV_ROWS_DEAD()) QM_COUNT(qm_dead);
#endif
#else
        if (mode == 1u) {
            if (QMRV_ROWS_DEAD()) {
#if QMRV_SLM
                a = sl;
                ap = sl;
#else
                a = 0u;
#endif
                QM_COUNT(qm_dead);
            }
        }
#endif
    }
    return thread_total;
}
#else   /* QMRV_PB 0: 452's function, as it stands */
QUEUE_DEV POT_FORCEINLINE
static uint64_t process_queue_mrv(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ rec_results, uint32_t* next_idx, int64_t m,
    uint32_t bm, uint32_t n4
) {
#if QMRV_CK2
    /* 449: one block for the record set-up's row words (rwt), and after it for the frames (stk) and the two saved states
     * (ck): the set-up runs with the stack empty and nothing saved. The row table itself is a byte a row (pos only). */
#if QMRV_CK2 == 4
    /* 451: the ring as twelve 32-bit words (the same 48 B, stored and loaded a word at a time) */
    union { uint32_t w[QMRV_SLOTS]; struct { uint32_t ck[12]; uint16_t stk[MRV_MAXROWS]; } s; } qu;
    uint32_t * const ck = qu.s.ck;
#define QK_PUT(i_, v_) do { const uint64_t v64_ = (v_); ck[2u * (i_)] = (uint32_t)v64_; ck[2u * (i_) + 1u] = (uint32_t)(v64_ >> 32); } while (0)
#define QK_GET(i_) ((uint64_t)ck[2u * (i_)] | ((uint64_t)ck[2u * (i_) + 1u] << 32))
#else
    union { uint32_t w[QMRV_SLOTS]; struct { uint64_t ck[6]; uint16_t stk[MRV_MAXROWS]; } s; } qu;
    uint64_t * const ck = qu.s.ck;
#define QK_PUT(i_, v_) ck[(i_)] = (v_)
#define QK_GET(i_) ck[(i_)]
#endif
    uint32_t * const rwt = qu.w;
    uint16_t * const stk = qu.s.stk;
    uint8_t rw[QMRV_SLOTS];
    uint32_t cv = 0u, ct = 0u;          /* how many of the two saved states are valid; which one is the top */
#else
    uint32_t rw[QMRV_SLOTS];
#endif
#if QMRV_CKPT
    uint64_t ck[3 * QMRV_CKN];
#else
#if !QMRV_CK2
    uint16_t stk[MRV_MAXROWS];
#endif
#endif
    uint64_t thread_total = 0;
    uint64_t total = 0;                 /* the current record's count */
    uint32_t w_lo = 0;                  /* ... and its weight */
    int64_t  idx = -1;                  /* no record yet */

    uint64_t dA = 0, dB = 0;
    uint32_t fcol = 0, alive = 0;
    uint32_t a = 0, msk = 0, once = 0, twice = 0, nz = 0, key = QMRV_KEY_NONE, na = 0, mode = 0;
    uint32_t p_row = 0, p_pos = 0, p_av = 0, q_bi = 0, has_q = 0;
    int      sp = 0;
#if QMRV_RUNPOP
    uint64_t sA = 0, sB = 0;            /* 443: the state under the topmost frame that still had a sibling (one checkpoint, in registers) */
    uint32_t sF = 0, sL = 0, s_av = 0, s_row = 0, s_pos = 0, rv = 0;
    int      s_sp = 0;
#endif
#if QMRV_NOUNDO
    uint64_t cA = 0, cB = 0;            /* 440: the node being scanned (dA / dB / fcol / alive are its parent) */
    uint32_t cf = 0, ca = 0;
#endif
#if QMRV_FSC >= 2
    uint32_t apos = 0, cpos = 0;        /* 454: the alive rows as a mask of their pos (the parent's, the child's) */
#endif
#if QMRV_FSC >= 3
    uint8_t * const inv = (uint8_t*)qu.s.ck;   /* 454: pos -> slot, 32 bytes of the ck words (unused with QMRV_CK2 2; the set-up's rwt is done with them by then) */
#endif
#if QMRV_IDEM
    uint32_t sl = 1u;                   /* 440: the row a finished lane evaluates again; slot 0 (rw[0] = 0) until the first scan */
#endif
#if QMRV_FORCED == 2
    uint32_t kc1 = 0, kc2 = 0, kc3 = 0, kc4 = 0, kc5 = 0, kc6 = 0, kc7 = 0, kc8 = 0;
    uint32_t kj1 = 0, kj2 = 0, kj3 = 0, kj4 = 0, kj5 = 0, kj6 = 0, kj7 = 0, kj8 = 0;
#endif
#if QMRV_KAV
    uint32_t kav = 0;
#endif
#if QMRV_SINGLES
    uint32_t sing = 0, dup = 0;
#endif
#if QMRV_SCANCAP
    uint32_t part = 0, seen = 0;
#endif

    rw[0] = 0u;                         /* the sentinel row: no candidates, pos 0 */
#if QMRV_MULPOS || QMRV_MULT
    /* 445: 32 = 2^5 = n4 >> (N - 9), N = the bits of the board mask -- a value the compiler cannot fold. k21 / k27: f >> 11 / f >> 5. */
    const uint32_t k32 = n4 >> ((uint32_t)__builtin_popcount(bm) - 9u);
#if QMRV_MULT
    const uint32_t k21 = k32 << 16, k27 = k32 << 22;
#endif
#if !defined(__CUDACC__)
    if (k32 != 32u) { fprintf(stderr, "[QMRV-K32] k32=%u (bm=0x%x n4=0x%x)\n", k32, bm, n4); fflush(stderr); abort(); }
#endif
#endif
#if QMRV_FLAT
    stk[0] = 0u;                        /* 444: the frames are read at every trip, the bottom one before any is pushed */
#endif
    for (;;) {
        QM_COUNT(qm_trips);
#if QMRV_FLAT
        {
            /* ---- T in a straight line (444). t_: this lane has no row left to evaluate; v_: a scan has just ended ---- */
            const uint32_t t_ = (a == 0u) ? 1u : 0u;
            const uint32_t v_ = t_ & mode;
            const uint32_t row = key & 31u;                          /* the row with the fewest candidates (slot 0 when there was no scan) */
            const uint32_t w_ = rw[row];
            const uint32_t r_pos = w_ >> 27;
            const uint32_t av = mrv_cand(w_, cA, cB, cf);
            const uint32_t ok_ = v_ & ((key >= 32u) ? 1u : 0u) & (QMRV_COVER_OK(cf, once) ? 1u : 0u);
            const uint32_t two_ = ok_ & (((uint32_t)__builtin_popcount(ca) == 2u) ? 1u : 0u);
            const uint32_t com_ = ok_ ^ two_;
#if !defined(__CUDACC__)
            if (t_ != 0u) QM_COUNT(qm_t);
            if (ok_ != 0u && (row == 0u || av == 0u)) {
                fprintf(stderr, "[QMRV-STATE] flat idx=%lld row=%u av=%u key=0x%x\n", (long long)idx, row, av, key);
                fflush(stderr);
                abort();
            }
            if (sp >= MRV_MAXROWS) {
                fprintf(stderr, "[QMRV-STACK-OVERFLOW] flat idx=%lld sp=%d\n", (long long)idx, sp);
                fflush(stderr);
                abort();
            }
            if (two_ != 0u) QM_COUNT(qm_two);
            if (com_ != 0u) QM_COUNT(qm_commit);
            if ((com_ & has_q) != 0u) { QM_COUNT(qm_push); QM_MAXSP(sp + 1); }
#endif
            {
                /* two rows left: the closed form (QMRV_TWOCF), added when two_ */
                const uint32_t wo = rw[mrv_bfind((ca ^ (1u << row)) | 1u)];
                const uint32_t ob = mrv_cand(wo, cA, cB, cf);
                const uint32_t o_pos = wo >> 27;
                const uint32_t dd = (o_pos > r_pos) ? (o_pos - r_pos) : (r_pos - o_pos);
                const uint32_t cnt = (uint32_t)__builtin_popcount(av) * (uint32_t)__builtin_popcount(ob)
                                   - (uint32_t)__builtin_popcount(av & ob)
                                   - (uint32_t)__builtin_popcount((av << dd) & ob)
                                   - (uint32_t)__builtin_popcount((av >> dd) & ob);
                total += (uint64_t)(cnt & (0u - two_));
            }
            /* commit (com_): the tentative queen's frame goes on the stack -- written at every trip, kept when com_ & has_q --
             * and the child becomes the parent. A dead or counted root (v_, no commit, no queen) has nothing left. */
            stk[sp] = (uint16_t)(p_row | (q_bi << 5) | ((p_av == 0u) ? 0x400u : 0u) | (p_pos << 11));
            sp += (int)(com_ & has_q);
            dA = (com_ != 0u) ? cA : dA;
            dB = (com_ != 0u) ? cB : dB;
            fcol = (com_ != 0u) ? cf : fcol;
            alive = (com_ != 0u) ? ca : alive;
            p_row = (com_ != 0u) ? row : p_row;
            p_pos = (com_ != 0u) ? r_pos : p_pos;
            p_av = (com_ != 0u) ? av : (((v_ & (has_q ^ 1u)) != 0u) ? 0u : p_av);
            mode &= t_ ^ 1u;
            const uint32_t need_ = t_ & ((p_av == 0u) ? 1u : 0u);    /* the branching row has no candidate left */
            if (need_ != 0u && sp == 0) {
                /* ---- the record is finished (or this is the start): bank it and take the next one (the one branch of T) ---- */
                if (idx >= 0) {
                    rec_results[idx] = total * (uint64_t)w_lo;       /* one result per RECORD */
                    thread_total += 1u;
                }
                total = 0;
                idx = (int64_t)QUEUE_CLAIM(next_idx);                /* the next unclaimed record of the whole grid */
                if (idx >= m) {
                    break;
                }
                QM_COUNT(qm_refill);
                const uint32_t root_a = free_arr[idx] & bm;
                w_lo = w_lo_arr[idx];
                has_q = 0u;
                if (root_a != 0u) {
                    uint32_t nrows = 0u, imm = 0u;
                    const uint32_t rc = qmrv_rows(ld_arr[idx], rd_arr[idx], col_arr[idx], root_a,
                                                  ctrl0_arr[idx], markctrl_arr[idx], meta_next, bm, n4,
                                                  rw, &nrows, &imm);
#if !defined(__CUDACC__)
                    if (rc == 2u) {
                        fprintf(stderr, "[MRV-ROWS-OVERFLOW] qmrv idx=%lld rows=%u (MRV_MAXROWS=%d, pos <= 31)\n", (long long)idx, nrows, MRV_MAXROWS);
                        fflush(stderr);
                        abort();
                    }
                    if (rc == 1u) {
                        uint32_t cover = 0u;
                        for (uint32_t s = 0u; s < nrows; s++) cover |= rw[QMRV_SLOT(s)] & 0x07FFFFFFu;
                        if ((uint32_t)__builtin_popcount(cover) > nrows || nrows < 2u) {
                            fprintf(stderr, "[MRV-COVER-EXCEEDS-ROWS] qmrv idx=%lld rows=%u static_cover=0x%x\n", (long long)idx, nrows, cover);
                            fflush(stderr);
                            abort();
                        }
                    }
#endif
                    if (rc == 1u) {
                        /* the root scan: no queen placed, every row alive; the root is scanned as a child without a queen */
                        dA = 0;
                        dB = 0;
                        fcol = bm & ~col_arr[idx];
#if QMRV_ORDER == 0
                        alive = ((2u << nrows) - 2u);
#else
                        alive = 0u;
                        for (uint32_t dd = 0u; dd < nrows; dd++) alive |= 1u << QMRV_SLOT((int)dd);
#endif
                        a = alive;
                        msk = fcol;
                        cA = 0;
                        cB = 0;
                        cf = fcol;
                        ca = alive;
                        sl = a & (0u - a);
                        once = 0u;
                        key = QMRV_KEY_NONE;
                        mode = 1u;
                        QM_COUNT(qm_scans);
                    } else {
                        total = (uint64_t)imm;                       /* banked with w_lo on the next trip (rc 2: 0) */
                    }
                }
            }
            {
                /* pop (pop_): the queen of the top frame comes off; a second frame in the same trip (pop2_) when the first
                 * was its row's last candidate. Both frames are read at every trip; (pop << bit) is 0 when there is no pop.
                 * sib_: the row of the last frame taken off has a candidate left -- those above the one taken. */
                const uint32_t pop_ = need_ & ((sp != 0) ? 1u : 0u);
                const int s1 = sp - ((sp != 0) ? 1 : 0);
                const uint32_t f1 = (uint32_t)stk[s1];
                const uint32_t pop2_ = pop_ & (f1 >> 10) & ((s1 != 0) ? 1u : 0u);
                const int s2 = s1 - ((s1 != 0) ? 1 : 0);
                const uint32_t f2 = (uint32_t)stk[s2];
                const uint32_t fi1 = (f1 >> 5) & 31u, q1 = f1 >> 11;
                const uint32_t fi2 = (f2 >> 5) & 31u, q2 = f2 >> 11;
                dA ^= ((uint64_t)pop_ << (fi1 + q1)) ^ ((uint64_t)pop2_ << (fi2 + q2));
                dB ^= ((uint64_t)pop_ << (fi1 + 32u - q1)) ^ ((uint64_t)pop2_ << (fi2 + 32u - q2));
                fcol ^= (pop_ << fi1) ^ (pop2_ << fi2);
                alive ^= (pop_ << (f1 & 31u)) ^ (pop2_ << (f2 & 31u));
                const uint32_t fl = (pop2_ != 0u) ? f2 : f1;
                const uint32_t fi = (fl >> 5) & 31u;
                sp -= (int)(pop_ + pop2_);
                p_row = (pop_ != 0u) ? (fl & 31u) : p_row;
                p_pos = (pop_ != 0u) ? (fl >> 11) : p_pos;
                const uint32_t sib_ = pop_ & ((fl >> 10) ^ 1u);
                const uint32_t pn = mrv_cand(rw[p_row], dA, dB, fcol) & (0xFFFFFFFEu << fi);
                p_av = (sib_ != 0u) ? pn : p_av;
#if !defined(__CUDACC__)
                if (pop_ != 0u) { QM_COUNT(qm_pop); QM_COUNT(qm_popf); }
                if (pop2_ != 0u) QM_COUNT(qm_popf);
#endif
            }
            {
                /* place (pl_): the next queen of the branching row, and the scan of that child starts */
                const uint32_t pl_ = t_ & ((p_av != 0u) ? 1u : 0u);
                const uint32_t bit = p_av & (0u - p_av) & (0u - pl_);
                const uint32_t qb = mrv_bfind(bit | 1u);
                p_av ^= bit;
                q_bi = (pl_ != 0u) ? qb : q_bi;
                cA = (pl_ != 0u) ? (dA ^ ((uint64_t)1 << (qb + p_pos))) : cA;
                cB = (pl_ != 0u) ? (dB ^ ((uint64_t)1 << (qb + 32u - p_pos))) : cB;
                cf = (pl_ != 0u) ? (fcol ^ bit) : cf;
                ca = (pl_ != 0u) ? (alive ^ (1u << p_row)) : ca;
                has_q |= pl_;
                a = (pl_ != 0u) ? ca : a;
                msk = cf;                                            /* the scan's mask is the child's free columns, always */
                sl = (pl_ != 0u) ? (ca & (0u - ca)) : sl;
                once = (pl_ != 0u) ? 0u : once;
                key = (pl_ != 0u) ? QMRV_KEY_NONE : key;
                mode |= pl_;
#if !defined(__CUDACC__)
                if (pl_ != 0u) { QM_COUNT(qm_place); QM_COUNT(qm_scans); }
#if defined(QMRV_STATS)
                if (t_ != 0u && a == 0u) qm_idle_t++;
#endif
#endif
            }
        }
#else
        if (a == 0u) {
            QM_COUNT(qm_t);
            if (mode != 0u) {
                /* ---- the verdict of the scan that has just ended ---- */
                uint32_t live = 0u, row = 0u, av = 0u;
#if QMRV_RPOS
                uint32_t rp_ = 0u;                                  /* 448: rw[row], read once */
#endif
                if (mode == 1u) {
                    mode = 0u;
#if QMRV_SCANCAP
                    const uint32_t okv = (part != 0u) ? ((nz == seen) ? 1u : 0u) : ((nz == na && QMRV_COVER_OK(fcol, once)) ? 1u : 0u);
                    part = 0u;
                    if (okv != 0u && QMRV_SINGLES_OK()) {
#else
                    if (QMRV_ROWS_OK() && QMRV_COVER_OK(QN_F, once) && QMRV_SINGLES_OK()) {
#endif   /* every row has a candidate, every free column a row (column 0 exempt) */
                        row = key & 31u;
#if QMRV_FORCED == 2
                        /* 433: the forced row is looked for among the rows this trip has just evaluated (kept in registers):
                         * no second pass. A scan that took two trips sees only the rows of its last trip -- a forced row
                         * among the earlier ones is then simply not used (the search is exact either way). */
                        uint32_t f_bad = 0u, f_row = 0u, f_av = 0u;
                        {
                            const uint32_t uniq = once & ~twice & ~1u;  /* columns offered by exactly one row */
                            if (uniq != 0u && (key >> 5) != 0u) {
                                QMRV_FSEL(1)
#if QMRV_K >= 2
                                QMRV_FSEL(2)
#endif
#if QMRV_K >= 3
                                QMRV_FSEL(3)
#endif
#if QMRV_K >= 4
                                QMRV_FSEL(4)
#endif
#if QMRV_K >= 5
                                QMRV_FSEL(5)
#endif
#if QMRV_K >= 6
                                QMRV_FSEL(6)
#endif
#if QMRV_K >= 7
                                QMRV_FSEL(7)
#endif
#if QMRV_K >= 8
                                QMRV_FSEL(8)
#endif
#if QMRV_K >= 9
#error "QMRV_FORCED 2 keeps at most 8 rows"
#endif
                            }
                        }
                        if (f_bad == 0u) {
                            if (f_row != 0u) {
                                row = f_row;
                                av = f_av;
                                QM_COUNT(qm_forced);
                            } else {
                                av = mrv_cand(rw[row], dA, dB, fcol);
                            }
                            live = 1u;
                        }
#else
#if QMRV_FORCED == 1
                        const uint32_t uniq = once & ~twice & ~1u;  /* columns offered by exactly one row */
                        if (uniq != 0u && (key >> 5) != 0u) {
                            a = alive;                              /* the forced pass: the same rows against those columns */
                            msk = uniq;
                            key = QMRV_KEY_NONE;
                            mode = 2u;
                            QM_COUNT(qm_forced);
                        } else
#endif
                        {
#if QMRV_KAV
                            av = kav;
#elif QMRV_MULT
                            av = qmrv_cand_mul(rw[row], QN_A, QN_B, QN_F, k32);
#elif QMRV_RPOS
                            rp_ = rw[row];
                            av = qmrv_cand_pos(rp_, QN_A, QN_B, QN_F);
#elif QMRV_POSB
                            av = qmrv_cand_pos(rw[row], QN_A, QN_B, QN_F);
#else
                            av = mrv_cand(rw[row], QN_A, QN_B, QN_F);
#endif
                            live = 1u;
#if QMRV_FSC >= 3
                            /* 454: the best row branches (two candidates or more), and a column has exactly one row: that queen is forced */
                            if (na > 2u && (av & (av - 1u)) != 0u) {
                                const uint32_t u_ = once & ~twice & ~1u;
                                if (u_ != 0u) {
                                    const uint32_t ub_ = u_ & (0u - u_);
                                    const uint32_t uc_ = mrv_bfind(ub_);
                                    const uint32_t rs_ = cpos & ~((uint32_t)(cA >> uc_) | (uint32_t)(qmrv_brev64(cB) >> (31u - uc_)));
#if !defined(__CUDACC__)
                                    if (rs_ == 0u || (rs_ & (rs_ - 1u)) != 0u) {
                                        fprintf(stderr, "[QMRV-FSC] idx=%lld column=%u rows=0x%x: not exactly one row\n", (long long)idx, uc_, rs_);
                                        fflush(stderr);
                                        abort();
                                    }
#endif
                                    rp_ = mrv_bfind(rs_);
                                    row = (uint32_t)inv[rp_];
                                    av = ub_;
#if !defined(__CUDACC__)
                                    if (((ca >> row) & 1u) == 0u || (uint32_t)rw[row] != rp_ || (qmrv_cand_pos(rp_, cA, cB, cf) & ub_) == 0u) {
                                        fprintf(stderr, "[QMRV-FSC] idx=%lld column=%u pos=%u slot=%u: the table or the row is wrong\n", (long long)idx, uc_, rp_, row);
                                        fflush(stderr);
                                        abort();
                                    }
#endif
                                }
                            }
#endif
                        }
#endif
                    }
                } else {
                    mode = 0u;
                    row = key & 31u;                                /* the row a forced column needs */
                    av = mrv_cand(rw[row], dA, dB, msk);
#if QMRV_RPOS
                    rp_ = rw[row];
#endif
                    live = ((key >> 5) == 0u) ? 1u : 0u;            /* it needs that row for one column only */
                }
                if (mode == 0u) {
                    if (live != 0u) {
#if QMRV_MULT
                        const uint32_t r_pos = QMRV_HI32(rw[row], k32);
#elif QMRV_POSB
#if QMRV_RPOS
                        const uint32_t r_pos = rp_;
#else
                        const uint32_t r_pos = rw[row];
#endif
#else
                        const uint32_t r_pos = rw[row] >> 27;
#endif
#if !defined(__CUDACC__)
                        if (na < 2u || row == 0u || av == 0u) {
                            fprintf(stderr, "[QMRV-STATE] idx=%lld na=%u row=%u av=%u key=0x%x\n", (long long)idx, na, row, av, key);
                            fflush(stderr);
                            abort();
                        }
#endif
                        if (na == 2u) {
                            /* two rows left: each candidate here leaves one row; its candidates are solutions */
                            const uint32_t wo = rw[mrv_bfind(QN_L ^ (1u << row))];
#if QMRV_TWOCF
                            {
                                /* 440: closed form (see QMRV_TWOCF above); av is every candidate of the branching row here */
#if QMRV_MULT
                                const uint32_t ob = qmrv_cand_mul(wo, QN_A, QN_B, QN_F, k32);
                                const uint32_t o_pos = QMRV_HI32(wo, k32);
#elif QMRV_POSB
                                const uint32_t ob = qmrv_cand_pos(wo, QN_A, QN_B, QN_F);
                                const uint32_t o_pos = wo;
#else
                                const uint32_t ob = mrv_cand(wo, QN_A, QN_B, QN_F);
                                const uint32_t o_pos = wo >> 27;
#endif
                                const uint32_t dd = (o_pos > r_pos) ? (o_pos - r_pos) : (r_pos - o_pos);
                                total += (uint32_t)__builtin_popcount(av) * (uint32_t)__builtin_popcount(ob)
                                       - (uint32_t)__builtin_popcount(av & ob)
                                       - (uint32_t)__builtin_popcount((av << dd) & ob)
                                       - (uint32_t)__builtin_popcount((av >> dd) & ob);
                            }
#else
#if QMRV_TWO
                            {
                                const uint32_t lb = av & (0u - av);
                                av ^= lb;
                                const uint32_t li = mrv_bfind(lb);
                                total += (uint32_t)__builtin_popcount(mrv_cand(wo, dA ^ ((uint64_t)1 << (li + r_pos)),
                                                                               dB ^ ((uint64_t)1 << (li + 32u - r_pos)), fcol ^ lb));
                            }
                            if (av != 0u) {
                                const uint32_t lb = av & (0u - av);
                                av ^= lb;
                                const uint32_t li = mrv_bfind(lb);
                                total += (uint32_t)__builtin_popcount(mrv_cand(wo, dA ^ ((uint64_t)1 << (li + r_pos)),
                                                                               dB ^ ((uint64_t)1 << (li + 32u - r_pos)), fcol ^ lb));
                            }
                            while (av != 0u) {
                                QM_COUNT(qm_two3);
#else
                            do {
#endif
                                const uint32_t lb = av & (0u - av);
                                av ^= lb;
                                const uint32_t li = mrv_bfind(lb);
                                total += (uint32_t)__builtin_popcount(mrv_cand(wo, QN_A ^ ((uint64_t)1 << (li + r_pos)),
                                                                               QN_B ^ ((uint64_t)1 << (li + 32u - r_pos)), QN_F ^ lb));
#if QMRV_TWO
                            }
#else
                            } while (av != 0u);
#endif
#endif   /* QMRV_TWOCF */
                            live = 0u;
                            QM_COUNT(qm_two);
                        } else {
                            /* commit: this node becomes the parent */
#if QMRV_CKPT
                            /* the old parent is kept only if it has a candidate left: its state (this node's without
                             * the tentative queen), its row and the queen's column. word 0 = dA (bits 0..55) | row << 56,
                             * word 1 = dB (bits 1..56) | column << 57, word 2 = fcol | alive << 32. */
                            if (has_q != 0u && p_av != 0u) {
#if !defined(__CUDACC__)
                                if (sp >= QMRV_CKN) {
                                    fprintf(stderr, "[QMRV-STACK-OVERFLOW] idx=%lld sp=%d\n", (long long)idx, sp);
                                    fflush(stderr);
                                    abort();
                                }
#endif
                                ck[3 * sp]     = (dA ^ ((uint64_t)1 << (q_bi + p_pos))) | ((uint64_t)p_row << 56);
                                ck[3 * sp + 1] = (dB ^ ((uint64_t)1 << (q_bi + 32u - p_pos))) | ((uint64_t)q_bi << 57);
                                ck[3 * sp + 2] = (uint64_t)(fcol ^ (1u << q_bi)) | ((uint64_t)(alive ^ (1u << p_row)) << 32);
                                sp += 1;
                                QM_COUNT(qm_push);
                                QM_MAXSP(sp);
                            }
#else
                            /* the tentative queen's frame goes on the stack */
                            if (has_q != 0u) {
#if !defined(__CUDACC__)
                                if (sp >= MRV_MAXROWS) {
                                    fprintf(stderr, "[QMRV-STACK-OVERFLOW] idx=%lld sp=%d\n", (long long)idx, sp);
                                    fflush(stderr);
                                    abort();
                                }
#endif
                                stk[sp] = (uint16_t)(p_row | (q_bi << 5) | ((p_av == 0u) ? 0x400u : 0u) | (p_pos << 11));
#if QMRV_CK2 == 1 || QMRV_CK2 >= 3
                                if (p_av != 0u) {                   /* 449: this row has a sibling left: save the state to come back to */
#if QMRV_CK2 != 5
                                    ct ^= 1u;
#endif
                                    QK_PUT(3u * ct, dA);
                                    QK_PUT(3u * ct + 1u, dB);
                                    QK_PUT(3u * ct + 2u, (uint64_t)(fcol | (p_row << 27)) | ((uint64_t)alive << 32) | ((uint64_t)q_bi << 51) | ((uint64_t)(uint32_t)sp << 56));
#if QMRV_CK2 == 5
                                    cv = 1u;                        /* 451: one entry, at a fixed place */
#else
                                    cv = (cv < 2u) ? cv + 1u : 2u;
#endif
                                    QM_COUNT(qm_cksave);
                                }
#endif
#if QMRV_RUNPOP
                                if (p_av != 0u) {                   /* 443: this frame's row has a sibling left: the parent is the place to come back to */
                                    sA = dA; sB = dB; sF = fcol; sL = alive;
                                    s_av = p_av; s_row = p_row; s_pos = p_pos; s_sp = sp; rv = 1u;
                                }
#endif
                                sp += 1;
                                QM_COUNT(qm_push);
                                QM_MAXSP(sp);
                            }
#endif
#if QMRV_NOUNDO
                            dA = cA;                                /* 440: the child becomes the parent */
                            dB = cB;
                            fcol = cf;
                            alive = ca;
#endif
#if QMRV_FSC >= 2
                            apos = cpos;
#endif
                            p_row = row;
                            p_pos = r_pos;
                            p_av = av;
                            QM_COUNT(qm_commit);
                        }
                    }
                    if (live == 0u) {
#if QMRV_NOUNDO
                        if (has_q == 0u) {
                            p_av = 0u;                              /* 440: a dead child is dropped -- the parent's registers were never touched */
                        }
#else
                        if (has_q != 0u) {
#if QMRV_CKPT
                            if (p_av != 0u)                         /* no sibling left: the pop below restores a checkpoint */
#endif
                            {
                                /* undo the tentative queen: back at the parent */
                                dA ^= (uint64_t)1 << (q_bi + p_pos);
                                dB ^= (uint64_t)1 << (q_bi + 32u - p_pos);
                                fcol ^= 1u << q_bi;
                                alive ^= 1u << p_row;
                                QM_COUNT(qm_undo);
                            }
                        } else {
                            p_av = 0u;                              /* the root is dead, or was counted above */
                        }
#endif   /* QMRV_NOUNDO */
                    }
                }
            }
            if (mode == 0u) {
                if (p_av == 0u) {
                    if (sp == 0) {
                        /* ---- the record is finished (or this is the start): bank it and take the next one ---- */
                        if (idx >= 0) {
#if QMRV_FSC == 1
                            if ((twice & ~once) != 0u) total += 1u;      /* 454: never true (twice is part of once); the read keeps twice */
#elif QMRV_FSC == 2
                            if (((twice & ~once) | (cpos & ~apos)) != 0u) total += 1u;   /* 454: never true (the child's rows are among the parent's); the read keeps both */
#endif
                            rec_results[idx] = total * (uint64_t)w_lo;   /* one result per RECORD */
                            thread_total += 1u;
                        }
                        total = 0;
                        idx = (int64_t)QUEUE_CLAIM(next_idx);            /* the next unclaimed record of the whole grid */
                        if (idx >= m) {
                            break;
                        }
                        QM_COUNT(qm_refill);
                        const uint32_t root_a = free_arr[idx] & bm;
                        w_lo = w_lo_arr[idx];
                        has_q = 0u;
                        if (root_a != 0u) {
                            uint32_t nrows = 0u, imm = 0u;
                            const uint32_t rc = qmrv_rows(ld_arr[idx], rd_arr[idx], col_arr[idx], root_a,
                                                          ctrl0_arr[idx], markctrl_arr[idx], meta_next, bm, n4,
#if QMRV_CK2
                                                          rwt, &nrows, &imm);
#if QMRV_CK2 == 3
                            /* 450: the saves must not be dead stores to the compiler. bm is never 0: this line never runs. */
                            if (bm == 0u) total += ck[3u * ct] ^ ck[3u * ct + 1u] ^ ck[3u * ct + 2u];
#endif
                            cv = 0u;
#else
                                                          rw, &nrows, &imm);
#endif
#if !defined(__CUDACC__)
                            if (rc == 2u) {
                                fprintf(stderr, "[MRV-ROWS-OVERFLOW] qmrv idx=%lld rows=%u (MRV_MAXROWS=%d, pos <= 31)\n", (long long)idx, nrows, MRV_MAXROWS);
                                fflush(stderr);
                                abort();
                            }
                            if (rc == 1u) {
                                uint32_t cover = 0u;
#if QMRV_CK2
                                for (uint32_t s = 0u; s < nrows; s++) cover |= rwt[QMRV_SLOT(s)] & 0x07FFFFFFu;
#else
                                for (uint32_t s = 0u; s < nrows; s++) cover |= rw[QMRV_SLOT(s)] & 0x07FFFFFFu;
#endif
                                if ((uint32_t)__builtin_popcount(cover) > nrows || nrows < 2u) {
                                    fprintf(stderr, "[MRV-COVER-EXCEEDS-ROWS] qmrv idx=%lld rows=%u static_cover=0x%x\n", (long long)idx, nrows, cover);
                                    fflush(stderr);
                                    abort();
                                }
                            }
#endif
                            if (rc == 1u) {
                                /* the root scan: no queen placed, every row alive */
                                dA = 0;
                                dB = 0;
                                fcol = bm & ~col_arr[idx];
#if QMRV_ORDER == 0
                                alive = ((2u << nrows) - 2u);            /* slots 1 .. nrows */
#else
                                alive = 0u;                              /* 435: the slots of depths 0 .. nrows - 1 */
                                for (uint32_t dd = 0u; dd < nrows; dd++) alive |= 1u << QMRV_SLOT((int)dd);
#endif
#if QMRV_POSB
                                {
                                    /* 446: the diagonals that hold a static candidate; every other one is blocked from the start.
                                     * The table keeps the pos only. */
                                    uint64_t fA = 0, fB = 0;
#if QMRV_FSC >= 2
                                    apos = 0u;                           /* 454: every row of the record, by its pos */
#endif
#if !defined(__CUDACC__)
                                    uint32_t w0[QMRV_SLOTS];
#if QMRV_CK2
                                    for (int s = 0; s < QMRV_SLOTS; s++) w0[s] = rwt[s];
#else
                                    for (int s = 0; s < QMRV_SLOTS; s++) w0[s] = rw[s];
#endif
#endif
                                    for (uint32_t dd = 0u; dd < nrows; dd++) {
                                        const uint32_t s_ = (uint32_t)QMRV_SLOT((int)dd);
#if QMRV_CK2
                                        const uint32_t w_ = rwt[s_];
#else
                                        const uint32_t w_ = rw[s_];
#endif
                                        const uint32_t q_ = w_ >> 27;
                                        const uint32_t c_ = w_ & fcol;
                                        fA |= (uint64_t)c_ << q_;
                                        fB |= (uint64_t)c_ << (32u - q_);
#if QMRV_FSC >= 2
                                        apos |= 1u << q_;
#endif
#if QMRV_CK2
                                        rw[s_] = (uint8_t)q_;
#else
                                        rw[s_] = q_;
#endif
                                    }
                                    dA = ~fA;
                                    dB = ~fB;
#if !defined(__CUDACC__)
                                    for (uint32_t dd = 0u; dd < nrows; dd++) {
                                        const uint32_t s_ = (uint32_t)QMRV_SLOT((int)dd);
                                        if (qmrv_cand_pos(rw[s_], dA, dB, fcol) != (w0[s_] & 0x07FFFFFFu)) {
                                            fprintf(stderr, "[QMRV-POSB] idx=%lld slot=%u: the row's candidates 0x%x are not what the masks give (0x%x)\n",
                                                    (long long)idx, s_, w0[s_] & 0x07FFFFFFu, qmrv_cand_pos(rw[s_], dA, dB, fcol));
                                            fflush(stderr);
                                            abort();
                                        }
                                    }
#endif
                                }
#endif
                                a = alive;
                                msk = fcol;
#if QMRV_RUNPOP
                                rv = 0u;
#endif
#if QMRV_NOUNDO
#if QMRV_POSB
                                cA = dA;                                 /* 446: the root's masks are (dA0, dB0) */
                                cB = dB;
#else
                                cA = 0;                                  /* 440: the root is scanned as a child without a queen */
                                cB = 0;
#endif
                                cf = fcol;
                                ca = alive;
#endif
#if QMRV_FSC >= 2
                                cpos = apos;
#endif
#if QMRV_FSC >= 3
                                /* 454: pos -> slot. After the loops above: the table lies in the words the set-up's rwt used. */
#ifdef __CUDACC__
#pragma unroll 1
#endif
                                for (uint32_t al_ = alive; al_ != 0u; ) {
                                    const uint32_t s_ = mrv_bfind(al_);
                                    al_ ^= 1u << s_;
                                    inv[rw[s_]] = (uint8_t)s_;
                                }
#endif
#if QMRV_IDEM
                                sl = a & (0u - a);
#endif
                                once = 0u;
                                twice = 0u;
                                nz = 0u;
                                key = QMRV_KEY_NONE;
                                QMRV_SINGLES_RESET()
                                na = nrows;
                                mode = 1u;
                                QM_COUNT(qm_scans);
                            } else {
                                total = (uint64_t)imm;                   /* banked with w_lo on the next trip (rc 2: 0) */
                            }
                        }
                    } else {
#if QMRV_CKPT
                        /* ---- pop: restore the newest node that has a candidate left; its row is the branching row again ---- */
                        sp -= 1;
                        const uint64_t c0 = ck[3 * sp], c1 = ck[3 * sp + 1], c2 = ck[3 * sp + 2];
                        const uint32_t fi = (uint32_t)(c1 >> 57);
                        dA = c0 & 0x00FFFFFFFFFFFFFFULL;
                        dB = c1 & 0x01FFFFFFFFFFFFFFULL;
                        fcol = (uint32_t)c2;
                        alive = (uint32_t)(c2 >> 32);
                        p_row = (uint32_t)(c0 >> 56);
                        const uint32_t pw = rw[p_row];
                        p_pos = pw >> 27;
                        p_av = mrv_cand(pw, dA, dB, fcol) & (0xFFFFFFFEu << fi);            /* the candidates above the one taken */
                        QM_COUNT(qm_pop);
                        QM_COUNT(qm_popf);
#else
                        /* ---- pop: take the queen of the top frame off; its row is the branching row again.
                         * QMRV_POPLOOP: frames whose queen was its row's last candidate are taken off in the
                         * same trip (most nodes have one child, so they come in runs). ---- */
                        uint32_t f, fi;
                        QM_COUNT(qm_pop);
#if QMRV_CK2
                        if (cv != 0u && QMRV_CK2 != 2 && QMRV_CK2 != 3) {   /* 449: the innermost row with a sibling left is saved: one step */
                            const uint64_t c2 = QK_GET(3u * ct + 2u);
                            dA = QK_GET(3u * ct);
                            dB = QK_GET(3u * ct + 1u);
                            fcol = (uint32_t)c2 & 0x07FFFFFFu;
                            p_row = ((uint32_t)c2 >> 27) & 31u;
                            alive = (uint32_t)(c2 >> 32) & 0x0007FFFFu;
                            fi = (uint32_t)(c2 >> 51) & 31u;
                            sp = (int)((uint32_t)(c2 >> 56) & 31u);
                            p_pos = rw[p_row];
                            p_av = qmrv_cand_pos(p_pos, dA, dB, fcol) & (0xFFFFFFFEu << fi);
#if QMRV_CK2 != 5
                            ct ^= 1u;
#endif
                            cv -= 1u;
                            f = 0u;
                            QM_COUNT(qm_ckhit);
                        } else {
#endif
#if QMRV_RUNPOP
                        if (rv != 0u) {                             /* 443: the whole run above the checkpoint, and its frame, in one step */
                            dA = sA; dB = sB; fcol = sF; alive = sL;
                            p_av = s_av; p_row = s_row; p_pos = s_pos; sp = s_sp; rv = 0u;
                            QM_COUNT(qm_undo);
                        } else {
#endif
#if QMRV_POPLOOP == 1
                        do {
#endif
                            sp -= 1;
                            f = (uint32_t)stk[sp];
#if QMRV_MULT
                            fi = QMRV_HI32(f, k27) & 31u;
                            p_row = f & 31u;
                            p_pos = QMRV_HI32(f, k21);
#else
                            fi = (f >> 5) & 31u;
                            p_row = f & 31u;
                            p_pos = f >> 11;
#endif
#if QMRV_BITSH
                            QMRV_POP1_BITS()
#else
                            dA ^= (uint64_t)1 << (fi + p_pos);
                            dB ^= (uint64_t)1 << (fi + 32u - p_pos);
                            fcol ^= 1u << fi;
#endif
                            alive ^= 1u << p_row;
#if QMRV_FSC >= 2
                            apos ^= 1u << p_pos;
#endif
                            QM_COUNT(qm_popf);
#if QMRV_POPLOOP == 1
                        } while ((f & 0x400u) != 0u && sp != 0);
#endif
#if QMRV_POPLOOP >= 2
                        /* 430: no loop -- up to QMRV_POPLOOP frames of a run, straight line; the rest of the run next trip */
                        if ((f & 0x400u) != 0u && sp != 0) {
                            QMRV_POP1();
#if QMRV_POPLOOP >= 3
                            if ((f & 0x400u) != 0u && sp != 0) {
                                QMRV_POP1();
#if QMRV_POPLOOP >= 4
                                if ((f & 0x400u) != 0u && sp != 0) {
                                    QMRV_POP1();
                                }
#endif
                            }
#endif
                        }
#endif
                        if ((f & 0x400u) == 0u) {
#if QMRV_MULT
                            p_av = qmrv_cand_mul(rw[p_row], dA, dB, fcol, k32) & (0xFFFFFFFEu << fi);
#elif QMRV_POSB
                            p_av = qmrv_cand_pos(rw[p_row], dA, dB, fcol) & (0xFFFFFFFEu << fi);
#else
                            p_av = mrv_cand(rw[p_row], dA, dB, fcol) & (0xFFFFFFFEu << fi);   /* the candidates above the one taken */
#endif
                        }
#if QMRV_CK2
                        }
#endif
#if QMRV_RUNPOP
                        }
#endif
#endif
                    }
                }
                if (p_av != 0u) {
                    /* ---- place the next queen of the branching row and start the scan of that child ---- */
                    const uint32_t bit = p_av & (0u - p_av);
                    p_av ^= bit;
                    q_bi = mrv_bfind(bit);
#if QMRV_BITSH
                    cA = dA ^ QMRV_QA(q_bi, bit, p_pos);               /* 448: the same two bits, from the one-hot column bit */
                    cB = dB ^ QMRV_QB(q_bi, bit, p_pos);
                    cf = fcol ^ bit;
                    ca = alive ^ (1u << p_row);
#if QMRV_FSC >= 2
                    cpos = apos ^ (1u << p_pos);
#endif
#elif QMRV_NOUNDO
                    cA = dA ^ ((uint64_t)1 << (q_bi + p_pos));          /* 440: the child = the parent and this queen */
                    cB = dB ^ ((uint64_t)1 << (q_bi + 32u - p_pos));
                    cf = fcol ^ bit;
                    ca = alive ^ (1u << p_row);
#else
                    dA ^= (uint64_t)1 << (q_bi + p_pos);
                    dB ^= (uint64_t)1 << (q_bi + 32u - p_pos);
                    fcol ^= bit;
                    alive ^= 1u << p_row;
#endif
                    has_q = 1u;
                    a = QN_L;
                    msk = QN_F;
#if QMRV_IDEM
                    sl = a & (0u - a);
#endif
                    once = 0u;
                    twice = 0u;
                    nz = 0u;
                    key = QMRV_KEY_NONE;
                    QMRV_SINGLES_RESET()
                    na = (uint32_t)__builtin_popcount(QN_L);
                    mode = 1u;
                    QM_COUNT(qm_place);
                    QM_COUNT(qm_scans);
                }
#if !defined(__CUDACC__) && defined(QMRV_STATS)
                if (a == 0u) qm_idle_t++;
#endif
            }
        }
#endif   /* QMRV_FLAT */

        /* ---- R: QMRV_K rows, no branch ---- */
#if !defined(__CUDACC__) && defined(QMRV_STATS)
        const uint32_t qm_a0 = a;
#endif
#if QMRV_SLK
        a |= sl;                              /* 446: a lane without a scan evaluates sl again; a scanning lane has the bit already */
#endif
        QMRV_ROW(1);
#if QMRV_K >= 2
        QMRV_ROW(2);
#endif
#if QMRV_K >= 3
        QMRV_ROW(3);
#endif
#if QMRV_K >= 4
        QMRV_ROW(4);
#endif
#if QMRV_K >= 5
        QMRV_ROW(5);
#endif
#if QMRV_K >= 6
        QMRV_ROW(6);
#endif
#if QMRV_K >= 7
        QMRV_ROW(7);
#endif
#if QMRV_K >= 8
#if QMRV_SLK
        const uint32_t a_pre = a;             /* 446: sl alone here = this last row evaluates sl (again): every row has been seen */
#endif
        QMRV_ROW(8);
#endif
#if QMRV_K >= 9
        QMRV_ROW(9);
#endif
#if QMRV_K >= 10
        QMRV_ROW(10);
#endif
#if QMRV_K >= 11
        QMRV_ROW(11);
#endif
#if QMRV_K >= 12
        QMRV_ROW(12);
#endif
#if !defined(__CUDACC__) && defined(QMRV_STATS)
#if QMRV_SLK
        qm_rows += (qm_a0 == 0u) ? 0u : ((uint64_t)__builtin_popcount(qm_a0) - ((a_pre == sl) ? 0u : (uint64_t)__builtin_popcount(a)));
#else
        qm_rows += (uint64_t)__builtin_popcount(qm_a0) - (uint64_t)__builtin_popcount(a);
#endif
#endif
#if QMRV_SLK
        if (a_pre == sl) {
            a = 0u;                           /* 446: the scan is over (or there was none) */
        }
#endif
        /* ---- stop the scan: a row without a candidate (scan), or the forced row is found (forced pass) ---- */
        if (mode == 1u) {
            if (QMRV_ROWS_DEAD()) {
                a = 0u;
                QM_COUNT(qm_dead);
            }
#if QMRV_SCANCAP
            else if (a != 0u) {                 /* rows are left: the verdict is taken on the rows seen */
                seen = na - (uint32_t)__builtin_popcount(a);
                part = 1u;
                a = 0u;
            }
#endif
        }
#if QMRV_FORCED == 1
        else if (mode == 2u) {
            if (key < QMRV_KEY_NONE) {
                a = 0u;
            }
        }
#endif
    }
    return thread_total;
}
#endif  /* QMRV_PB */

#ifndef __CUDACC__
/* ---------------------------------------------------------------------
 * 435: NQ_LOGIC=census (CPU harness only) -- the qmrv search of this build, written as a recursion that keeps books:
 * the same nodes in the same order (the verdict of a scan, the row it branches on, the two-row count are the
 * statements of process_queue_mrv), and the same trips (QMRV_K rows a trip, a scan stopped at the trip in which a
 * row has no candidate, QMRV_POPLOOP 2: two frames a pop trip). Gated by the harness: per record == NQ_LOGIC=qmrv,
 * trips / scans / commits == the -DQMRV_STATS counters of process_queue_mrv.
 * What it adds: every scan is booked under the number of rows left at its node, with its outcome, and every
 * subtree that holds no solution is booked once, at its root ("barren": the parent has a solution, this child none).
 * The default kernel options only (QMRV_FORCED 0, QMRV_CKPT 0, QMRV_POPLOOP 2, QMRV_COVER 1, no 432 option).
 * ------------------------------------------------------------------- */
#define CENSUS_NA 20
typedef struct { uint64_t sol, scans, trips; } census_sub_t;
static uint64_t cs_scans[CENSUS_NA], cs_dead_row[CENSUS_NA], cs_dead_cover[CENSUS_NA], cs_leaf0[CENSUS_NA], cs_leafp[CENSUS_NA], cs_commit[CENSUS_NA], cs_kids[CENSUS_NA][5];
static uint64_t cs_barren_roots[CENSUS_NA], cs_barren_scans[CENSUS_NA], cs_barren_trips[CENSUS_NA], cs_scan_trips, cs_idle;
static const uint32_t *cs_rw;

/* frame_nosib: -1 = this node is the root (no frame); 0 / 1 = its queen's frame says "siblings left" / "no sibling".
 * run_above / bottom_above: the run of no-sibling frames under this node's own frame, and whether it reaches the bottom. */
static census_sub_t census_node(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive, int frame_nosib, int run_above, int bottom_above, int *committed) {
    census_sub_t r = {0, 1, 0};
    const uint32_t na = (uint32_t)__builtin_popcount(alive);
    uint32_t a = alive, once = 0u, nz = 0u, key = QMRV_KEY_NONE, t = 0u, dead = 0u;
    *committed = 0;
    cs_scans[na]++;
    while (a != 0u && dead == 0u) {
        for (int i = 0; i < QMRV_K; i++) {
            const uint32_t jj = mrv_bfind(a | 1u);
            a &= ~(1u << jj);
            const uint32_t c = mrv_cand(cs_rw[jj], dA, dB, fcol);
            once |= c;
            nz += (c != 0u) ? 1u : 0u;
            const uint32_t kk = (((uint32_t)__builtin_popcount(c) - 1u) << 5) | jj;
            if (kk < key) key = kk;
        }
        t++;
        if (nz + (uint32_t)__builtin_popcount(a) != na) dead = 1u;
    }
    cs_scan_trips += t;
    r.trips = t;
    if (dead != 0u) { cs_dead_row[na]++; return r; }
    if (!QMRV_COVER_OK(fcol, once)) { cs_dead_cover[na]++; return r; }
    const uint32_t row = key & 31u;
    uint32_t av = mrv_cand(cs_rw[row], dA, dB, fcol);
    const uint32_t r_pos = cs_rw[row] >> 27;
    if (na == 2u) {
        const uint32_t wo = cs_rw[mrv_bfind(alive ^ (1u << row))];
        do {
            const uint32_t lb = av & (0u - av);
            av ^= lb;
            const uint32_t li = mrv_bfind(lb);
            r.sol += (uint32_t)__builtin_popcount(mrv_cand(wo, dA ^ ((uint64_t)1 << (li + r_pos)), dB ^ ((uint64_t)1 << (li + 32u - r_pos)), fcol ^ lb));
        } while (av != 0u);
        if (r.sol != 0u) cs_leafp[na]++; else cs_leaf0[na]++;
        return r;
    }
    *committed = 1;
    cs_commit[na]++;
    { const int k = __builtin_popcount(av); cs_kids[na][k > 4 ? 4 : k]++; }
    const int my_run = (frame_nosib == 1) ? run_above + 1 : 0;      /* the no-sibling frames from this node's own frame down */
    const int my_bottom = (frame_nosib == 1) ? bottom_above : 0;
    int last_committed = 0;
    uint64_t b_roots = 0, b_scans = 0, b_trips = 0;
    while (av != 0u) {
        const uint32_t b = av & (0u - av);
        av ^= b;
        const uint32_t bi = mrv_bfind(b);
        int cc = 0;
        const census_sub_t c = census_node(dA ^ ((uint64_t)1 << (bi + r_pos)), dB ^ ((uint64_t)1 << (bi + 32u - r_pos)), fcol ^ b, alive ^ (1u << row),
                                           (av == 0u) ? 1 : 0, (frame_nosib < 0) ? 0 : my_run, (frame_nosib < 0) ? 1 : my_bottom, &cc);
        r.sol += c.sol; r.scans += c.scans; r.trips += c.trips;
        if (c.sol == 0u) { b_roots++; b_scans += c.scans; b_trips += c.trips; }
        last_committed = cc;
    }
    if (r.sol != 0u) { cs_barren_roots[na - 1u] += b_roots; cs_barren_scans[na - 1u] += b_scans; cs_barren_trips[na - 1u] += b_trips; }
    /* the pop: it starts in the trip of the last child's verdict when that child did not commit. Frames come off two a
     * trip; a trip that ends on a no-sibling frame places nothing (an idle trip). */
    if (last_committed == 0 && frame_nosib >= 0) {
        const uint64_t idle = (my_bottom != 0) ? (uint64_t)((my_run + 1) / 2) : (uint64_t)(my_run / 2);
        cs_idle += idle;
        r.trips += idle;
    }
    return r;
}

static int census_main(int64_t N, int64_t m, const uint32_t *ld_a, const uint32_t *rd_a, const uint32_t *col_a, const uint32_t *ctrl0_a,
                       const uint32_t *free_a, const uint32_t *markctrl_a, const uint32_t *wlo_a, uint32_t bm, uint32_t n4, FILE *fout, const char *out_path) {
#if QMRV_FORCED != 0 || QMRV_CKPT != 0 || QMRV_POPLOOP != 2 || QMRV_COVER != 1 || QMRV_TWO != 0 || QMRV_KAV != 0 || QMRV_SINGLES != 0 || QMRV_SCANCAP != 0
    (void)N; (void)m; (void)ld_a; (void)rd_a; (void)col_a; (void)ctrl0_a; (void)free_a; (void)markctrl_a; (void)wlo_a; (void)bm; (void)n4; (void)fout; (void)out_path;
    fprintf(stderr, "ERROR: NQ_LOGIC=census books the default qmrv options only\n");
    return 1;
#else
    uint64_t total_sum = 0, other_trips = 1;                         /* 1: the trip in which the queue is found empty */
    for (int64_t i = 0; i < m; i++) {
        uint32_t rw[QMRV_SLOTS];
        uint32_t nrows = 0u, imm = 0u;
        uint64_t v = 0;
        unsigned char outb[8];
        const uint32_t root_a = free_a[i] & bm;
        int searched = 0;
        for (int s = 0; s < QMRV_SLOTS; s++) rw[s] = 0u;
        if (root_a != 0u) {
            const uint32_t rc = qmrv_rows(ld_a[i], rd_a[i], col_a[i], root_a, ctrl0_a[i], markctrl_a[i], META_NEXT, bm, n4, rw, &nrows, &imm);
            if (rc == 2u) { fprintf(stderr, "[MRV-ROWS-OVERFLOW] census idx=%lld rows=%u\n", (long long)i, nrows); return 1; }
            if (rc == 1u) {
                uint32_t alive = 0u;
                int cc = 0;
                for (uint32_t dd = 0u; dd < nrows; dd++) alive |= 1u << QMRV_SLOT((int)dd);
                cs_rw = rw;
                const census_sub_t s = census_node(0, 0, bm & ~col_a[i], alive, -1, 0, 0, &cc);
                if (s.sol == 0u) { cs_barren_roots[nrows]++; cs_barren_scans[nrows] += s.scans; cs_barren_trips[nrows] += s.trips; }
                v = s.sol;
                searched = 1;
            } else {
                v = (uint64_t)imm;
            }
        }
        if (!searched) other_trips++;                                /* a refill trip that starts no scan */
        v *= (uint64_t)wlo_a[i];
        total_sum += v;
        for (int b = 0; b < 8; b++) outb[b] = (unsigned char)((v >> (8 * b)) & 0xFF);
        if (fwrite(outb, 1, 8, fout) != 8) { fprintf(stderr, "ERROR: short write\n"); return 1; }
    }
    fclose(fout);
    uint64_t S = 0, CM = 0, C1 = 0, DR = 0, DC = 0, L0 = 0, LP = 0, BR = 0, BS = 0, BT = 0;
    for (int n = 0; n < CENSUS_NA; n++) { S += cs_scans[n]; CM += cs_commit[n]; C1 += cs_kids[n][1]; DR += cs_dead_row[n]; DC += cs_dead_cover[n]; L0 += cs_leaf0[n]; LP += cs_leafp[n];
        BR += cs_barren_roots[n]; BS += cs_barren_scans[n]; BT += cs_barren_trips[n]; }
    const uint64_t trips = cs_scan_trips + cs_idle + other_trips;
    printf("[census] N=%lld records=%lld order=%d order_c=%d trips=%llu scan_trips=%llu idle=%llu scans=%llu commit=%llu commit_one_child=%llu dead_row=%llu dead_cover=%llu leaf0=%llu leaf_pos=%llu barren_roots=%llu barren_scans=%llu barren_trips=%llu\n",
           (long long)N, (long long)m, QMRV_ORDER, (QMRV_ORDER == 1) ? QMRV_ORDER_C : -1, (unsigned long long)trips, (unsigned long long)cs_scan_trips, (unsigned long long)cs_idle, (unsigned long long)S,
           (unsigned long long)CM, (unsigned long long)C1, (unsigned long long)DR, (unsigned long long)DC, (unsigned long long)L0, (unsigned long long)LP,
           (unsigned long long)BR, (unsigned long long)BS, (unsigned long long)BT);
    for (int n = CENSUS_NA - 1; n >= 2; n--) {
        if (cs_scans[n] == 0u && cs_barren_roots[n] == 0u) continue;
        printf("[census-rows] rows_left=%d scans=%llu commit=%llu kids1=%llu kids2=%llu kids3=%llu kids4plus=%llu dead_row=%llu dead_cover=%llu leaf0=%llu leaf_pos=%llu barren_roots=%llu barren_scans=%llu\n",
               n, (unsigned long long)cs_scans[n], (unsigned long long)cs_commit[n], (unsigned long long)cs_kids[n][1], (unsigned long long)cs_kids[n][2], (unsigned long long)cs_kids[n][3],
               (unsigned long long)cs_kids[n][4], (unsigned long long)cs_dead_row[n], (unsigned long long)cs_dead_cover[n], (unsigned long long)cs_leaf0[n], (unsigned long long)cs_leafp[n],
               (unsigned long long)cs_barren_roots[n], (unsigned long long)cs_barren_scans[n]);
    }
    printf("[kernel-cputest-done] N=%lld records=%lld out=%s total_sum=%llu census=1\n", (long long)N, (long long)m, out_path, (unsigned long long)total_sum);
    return 0;
#endif
}
#endif /* !__CUDACC__ : census */

/* 423 / 424: which search runs. NQ_LOGIC unset / "dfs" = process_one_task (419, the production path, untouched);
 * "mrv" = process_one_task_mrv (423); "refill" = process_stream_refill (424); "queue" = process_queue_refill (425);
 * "qmrv" = process_queue_mrv (427); "rowscan" (CPU harness only, 427) = the row / cover check of an input.
 * Returns 0 / 1 / 2 / 3 / 4 / 5, or -1 with a message. */
/* 460: the six switches as the logic line prints them (0 where the build has no QMRV_PB function and they are not defined) */
#if defined(QMRV_SLM)
#define QMRV_SLM_V QMRV_SLM
#else
#define QMRV_SLM_V 0
#endif
#if defined(QMRV_DX)
#define QMRV_DX_V QMRV_DX
#else
#define QMRV_DX_V 0
#endif
#if defined(QMRV_OT)
#define QMRV_OT_V QMRV_OT
#else
#define QMRV_OT_V 0
#endif
#if defined(QMRV_RB1)
#define QMRV_RB1_V QMRV_RB1
#else
#define QMRV_RB1_V 0
#endif
#if defined(QMRV_T2S)
#define QMRV_T2S_V QMRV_T2S
#else
#define QMRV_T2S_V 0
#endif
#if defined(QMRV_POP2M)
#define QMRV_POP2M_V QMRV_POP2M
#else
#define QMRV_POP2M_V 0
#endif
#if defined(QMRV_T2R)
#define QMRV_T2R_V QMRV_T2R
#else
#define QMRV_T2R_V 0
#endif
#if defined(QMRV_SPP)
#define QMRV_SPP_V QMRV_SPP
#else
#define QMRV_SPP_V 0
#endif
#if defined(QMRV_FB)
#define QMRV_FB_V QMRV_FB
#else
#define QMRV_FB_V 0
#endif
#if defined(QMRV_RZ)
#define QMRV_RZ_V QMRV_RZ
#else
#define QMRV_RZ_V 0
#endif
#if defined(QMRV_VN)
#define QMRV_VN_V QMRV_VN
#else
#define QMRV_VN_V 0
#endif
#if defined(QMRV_HQ)
#define QMRV_HQ_V QMRV_HQ
#else
#define QMRV_HQ_V 0
#endif
#if defined(QMRV_PZ)
#define QMRV_PZ_V QMRV_PZ
#else
#define QMRV_PZ_V 0
#endif
#if defined(QMRV_PV)
#define QMRV_PV_V QMRV_PV
#else
#define QMRV_PV_V 0
#endif
#if defined(QMRV_ONE)
#define QMRV_ONE_V QMRV_ONE
#else
#define QMRV_ONE_V 0
#endif
#if defined(QMRV_MK)
#define QMRV_MK_V QMRV_MK
#else
#define QMRV_MK_V 0
#endif
#if defined(QMRV_KP)
#define QMRV_KP_V QMRV_KP
#else
#define QMRV_KP_V 0
#endif
/* 469: records of the functions 8 .. 11 (SQBjl...) are refused. Such a record is one whose last-row queen's second diagonal did not fit
 * the 32-bit rd when the record was made; the functions were to set it at its row and, as they stand in the .py and in every kernel
 * made from it, never do: the record counts boards that queen attacks (N = 26: 740,521,988 counted for 313,328,936). No input of
 * N <= 25 has one; 469's .py makes none for N = 26 either (preset_queens_for_sc). This is the gate for whatever comes later.
 * NQ_ALLOW_P5=1 lets them through (for looking at the fault only). Host code: the kernels are untouched. */
static int refuse_p5_records(const uint32_t *ctrl0, int64_t m, const char *tag) {
    int64_t n = 0, first = -1;
    for (int64_t i = 0; i < m; i++) {
        const uint32_t fid = ctrl0[i] & 31u;
        if (fid >= 8u && fid <= 11u) { if (n == 0) first = i; n++; }
    }
    if (n == 0) return 0;
    const char *e = getenv("NQ_ALLOW_P5");
    if (e != NULL && e[0] == '1') {
        fprintf(stderr, "[%s-p5] WARNING: %lld record(s) of the functions 8..11 let through by NQ_ALLOW_P5=1 (first at %lld): their counts are too large\n", tag, (long long)n, (long long)first);
        return 0;
    }
    fprintf(stderr, "[%s-p5] ERROR: %lld record(s) of the functions 8..11 in the input (first at %lld). They count too many boards (469); "
                    "build the input with 469's .py or later.\n", tag, (long long)n, (long long)first);
    return 1;
}

static int select_logic(int64_t N, const char *tag) {
    const char *env_g = getenv("NQ_LOGIC");
    const char *req = (env_g != NULL && env_g[0] != '\0') ? env_g : "dfs";
    int logic;
    if (strcmp(req, "dfs") == 0) {
        logic = 0;
    } else if (strcmp(req, "mrv") == 0) {
        logic = 1;
    } else if (strcmp(req, "refill") == 0) {
        logic = 2;
    } else if (strcmp(req, "queue") == 0) {
        logic = 3;
    } else if (strcmp(req, "qmrv") == 0) {
        logic = 4;
#ifndef __CUDACC__
    } else if (strcmp(req, "rowscan") == 0) {
        logic = 5;
    } else if (strcmp(req, "census") == 0) {
        logic = 6;                                                   /* 435: CPU harness only */
#endif
    } else {
        fprintf(stderr, "ERROR: NQ_LOGIC='%s' must be dfs, mrv, refill, queue or qmrv\n", req);
        return -1;
    }
    if ((logic == 2 || logic == 3) && N > PACK425_MAXN) {
        fprintf(stderr, "[424-logic] N=%lld unsupported with NQ_LOGIC=%s (layout 425 frames, N <= %d only)\n", (long long)N, req, PACK425_MAXN);
        return -1;
    }
    if (logic == 0 && N > PACK425_MAXN) {
        fprintf(stderr, "[469-logic] N=%lld needs NQ_LOGIC=qmrv (the dfs frames hold N <= %d)\n", (long long)N, PACK425_MAXN);
        return -1;
    }
    if ((logic == 1 || logic >= 4) && N > MRV_MAXN) {
        fprintf(stderr, "[423-logic] N=%lld unsupported with NQ_LOGIC=%s (%d row slots, N <= %d only)\n", (long long)N, req, MRV_MAXROWS, MRV_MAXN);
        return -1;
    }
    fprintf(stderr, "[%s-logic] N=%lld requested=%s logic=%s mrv_switch=%d mrv_forced=%d mrv_rows=%d qmrv_k=%d qmrv_forced=%d qmrv_ckpt=%d qmrv_poploop=%d qmrv_cover=%d qmrv_two=%d qmrv_kav=%d qmrv_singles=%d qmrv_scancap=%d qmrv_order=%d qmrv_order_c=%d qmrv_idem=%d qmrv_noundo=%d qmrv_twocf=%d qmrv_runpop=%d qmrv_flat=%d qmrv_low=%d qmrv_mulpos=%d qmrv_mult=%d qmrv_posb=%d qmrv_slk=%d qmrv_pb=%d qmrv_fsc=%d qmrv_slm=%d qmrv_dx=%d qmrv_ot=%d qmrv_rb1=%d qmrv_t2s=%d qmrv_pop2m=%d qmrv_t2r=%d qmrv_spp=%d qmrv_fb=%d qmrv_rz=%d qmrv_vn=%d qmrv_hq=%d qmrv_pz=%d qmrv_pv=%d qmrv_one=%d qmrv_mk=%d qmrv_kp=%d qmrv_ocr=%d qmrv_ocd=%d qmrv_jmp=%d\n",
            tag, (long long)N, req, (logic == 6) ? "census" : (logic == 5) ? "rowscan" : (logic == 4) ? "qmrv" : (logic == 3) ? "queue" : (logic == 2) ? "refill" : logic ? "mrv" : "dfs",
            MRV_SWITCH, MRV_FORCED, MRV_MAXROWS, QMRV_K, QMRV_FORCED, QMRV_CKPT, QMRV_POPLOOP, QMRV_COVER, QMRV_TWO, QMRV_KAV, QMRV_SINGLES, QMRV_SCANCAP, QMRV_ORDER, (QMRV_ORDER == 1) ? QMRV_ORDER_C : -1, QMRV_IDEM, QMRV_NOUNDO, QMRV_TWOCF, QMRV_RUNPOP, QMRV_FLAT, QMRV_LOW, QMRV_MULPOS, QMRV_MULT, QMRV_POSB, QMRV_SLK, QMRV_PB, QMRV_FSC, QMRV_SLM_V, QMRV_DX_V, QMRV_OT_V, QMRV_RB1_V, QMRV_T2S_V, QMRV_POP2M_V, QMRV_T2R_V, QMRV_SPP_V, QMRV_FB_V, QMRV_RZ_V, QMRV_VN_V, QMRV_HQ_V, QMRV_PZ_V, QMRV_PV_V, QMRV_ONE_V, QMRV_MK_V, QMRV_KP_V, QMRV_ORDER_CR, QMRV_ORDER_CD, QMRV_JMP);
    return logic;
}

/* ---------------------------------------------------------------------
 * process_one_task -- the per-constellation body (720-1028 of the
 * Codon source), factored out so it is callable from both the real
 * __global__ kernel (device) and a CPU test harness (host). Returns
 * the task's contribution to thread_total, i.e. total*w_lo, exactly
 * matching what the Codon kernel accumulates per idx before idx+=stride.
 * ------------------------------------------------------------------- */
POT_TEMPLATE
HOSTDEV POT_FORCEINLINE
static uint64_t process_one_task(
    uint32_t root_ld, uint32_t root_rd, uint32_t root_col,
    uint32_t root_a_in, uint32_t ctrl0, uint32_t markctrl, uint32_t w_lo,
    const uint8_t* __restrict__ meta_next,
    uint32_t bm, uint32_t n3, uint32_t n4
    POT_LAYOUT_PARAM   /* 403-r2d: template parameter (C++/CUDA) or runtime int (plain C) */
#ifndef __CUDACC__
    , int64_t debug_idx
#endif
) {
    uint32_t jmark = markctrl & 31u;
    uint32_t endm  = (markctrl >> 5) & 31u;
    uint32_t mark1 = (markctrl >> 10) & 31u;
    uint32_t mark2 = (markctrl >> 15) & 31u;
    uint64_t total = 0;

    uint32_t root_a = root_a_in & bm;
    if (root_a == 0u) {
        return 0;
    }

    /* --- schedule precomputation phase (362 spec section 5) --- */
    uint32_t schedule_raw = ctrl0;
    int      schedule_depth = 0;
    uint32_t schedule_lo = 0, schedule_hi = 0;
    uint32_t child_jmark_mask = 0;
    uint32_t future_check_mask = 0;
    int      terminal_parent_depth = 0;
    uint32_t terminal_is_base14 = 0;
    uint32_t root_action = 0;

    for (;;) {
#ifndef __CUDACC__
        if (schedule_depth > 1000000) {
            fprintf(stderr, "[SCHEDULE-PRECOMPUTE-RUNAWAY] debug_idx=%lld schedule_depth=%d schedule_raw=%u "
                    "ctrl0=%u markctrl=%u jmark=%u endm=%u mark1=%u mark2=%u -- this record's schedule "
                    "never reaches a terminal (IS_BASE_MASK) state within 1,000,000 steps. The original "
                    "Codon kernel has no bound here either -- it relies entirely on upstream dispatch "
                    "routing only required_maxd<=14 records to this kernel. This almost certainly means "
                    "the input record does not belong in a maxd14-only test set (see "
                    "363_filter_maxd14_only.py).\n",
                    (long long)debug_idx, schedule_depth, schedule_raw, ctrl0, markctrl, jmark, endm, mark1, mark2);
            fflush(stderr);
            abort();
        }
#endif
        uint32_t schedule_fu   = schedule_raw & 31u;
        uint32_t schedule_rowv = (schedule_raw >> 5) & 31u;

        if (((IS_P5_MASK >> schedule_fu) & 1u) != 0u) {
            if (schedule_rowv == mark1) {
                schedule_fu = (uint32_t)meta_next[schedule_fu];
            }
        }

        uint32_t frame_action = 0;
        uint32_t frame_nibble = 0;
        uint32_t frame_raw = 0;
        uint32_t schedule_fcvu = 0; /* set inside the else branch below when applicable */
        uint32_t schedule_isbu = (IS_BASE_MASK >> schedule_fu) & 1u;

        if (schedule_isbu != 0u && schedule_rowv == endm) {
            frame_action = (schedule_fu == 14u) ? 3u : 2u;
        } else {
            uint32_t schedule_ismu = (IS_MARK_MASK >> schedule_fu) & 1u;
            uint32_t schedule_block_code = 0;
            uint32_t schedule_stepv = 1;
            uint32_t schedule_use_futureu = 1u - schedule_ismu;
            uint32_t schedule_nextfidu = schedule_fu;

            if (schedule_ismu != 0u) {
                uint32_t schedule_markv =
                    (((SEL2_MASK >> schedule_fu) & 1u) != 0u) ? mark2 : mark1;
                if (schedule_rowv == schedule_markv) {
                    schedule_block_code =
                        ((BLOCK_CODE_B0_MASK >> schedule_fu) & 1u)
                        | (((BLOCK_CODE_B1_MASK >> schedule_fu) & 1u) << 1)
                        | (((BLOCK_CODE_B2_MASK >> schedule_fu) & 1u) << 2);
                    schedule_stepv = 2u + ((OP_STEP3_MASK >> schedule_block_code) & 1u);
                    schedule_use_futureu = 0;
                    schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                }
            }

            uint32_t schedule_isju = (IS_JMARK_MASK >> schedule_fu) & 1u;
            if (schedule_isju != 0u) {
                if (schedule_rowv == jmark) {
                    frame_action = 1u;
                    schedule_nextfidu = (uint32_t)meta_next[schedule_fu];
                }
            }

            uint32_t schedule_child_rowu = schedule_rowv + schedule_stepv;
            if (schedule_use_futureu != 0u && schedule_child_rowu < endm) {
                schedule_fcvu = 1u;
            }
            frame_nibble = schedule_block_code | (schedule_fcvu << 3);
            frame_raw = schedule_nextfidu | (schedule_child_rowu << 5);
        }

        if (schedule_depth == 0) {
            root_action = frame_action;
        } else {
            int parent_depth = schedule_depth - 1;
            if (frame_action == 1u) {
                child_jmark_mask |= (1u << parent_depth);
            } else if (frame_action >= 2u) {
                terminal_parent_depth = parent_depth;
                terminal_is_base14 = (frame_action == 3u) ? 1u : 0u;
            }
        }

        if (frame_action >= 2u) {
            break;
        }

        if (schedule_fcvu != 0u) {
            future_check_mask |= (1u << schedule_depth);
        }

#ifndef __CUDACC__
        /* 419: the word that 417 overflowed. 4-bit nibbles hold depths 0..15 (N <= 24); N = 25 schedules
         * reach depth 16. The CPU harness aborts instead of shifting past the word (undefined, and what
         * made 417 and 417_ref_dfs agree on a wrong count). */
        if ((layout == PACK_LAYOUT_425 && schedule_depth > 20) || (layout != PACK_LAYOUT_425 && schedule_depth > 15)) {
            fprintf(stderr, "[SCHEDULE-WORD-OVERFLOW] debug_idx=%lld layout=%d schedule_depth=%d (4-bit nibbles hold depths 0..15, "
                    "the 425 3-bit word holds 0..20) ctrl0=%u markctrl=%u\n", (long long)debug_idx, layout, schedule_depth, ctrl0, markctrl);
            fflush(stderr);
            abort();
        }
#endif
        LAYOUT_IF (layout == PACK_LAYOUT_425) {
            /* 419 (425): the fc flag already lives in future_check_mask (404-r3), so the word only needs the 3-bit
             * block code per depth: 21 depths in the same 64 bits (schedule_hi:schedule_lo), N = 25 needs 17.
             * A field at bit 30 straddles the two words (depth 10: bits 30..32). */
            const int sh425 = schedule_depth * 3;
            if (sh425 < 32) {
                schedule_lo |= (frame_nibble & 7u) << sh425;
                if (sh425 > 29) {
                    schedule_hi |= (frame_nibble & 7u) >> (32 - sh425);
                }
            } else {
                schedule_hi |= (frame_nibble & 7u) << (sh425 - 32);
            }
        } else {
            if (schedule_depth < 8) {
                schedule_lo |= frame_nibble << (schedule_depth * 4);
            } else {
                schedule_hi |= frame_nibble << ((schedule_depth - 8) * 4);
            }
        }
        schedule_raw = frame_raw;
        schedule_depth += 1;
    }

    if (root_action == 2u) {
        return (uint64_t)w_lo;
    }
    if (root_action == 3u) {
        total += ((root_a & ~1u) != 0u) ? 1u : 0u;
        return total * (uint64_t)w_lo;
    }
    if (root_action == 1u) {
        root_a &= ~1u;
        if (root_a == 0u) {
            return 0;
        }
        root_ld |= 1u;
    }

    int      terminal_depth  = terminal_parent_depth;
    uint32_t terminal_base14 = terminal_is_base14;

    /* 395a r2: the schedule as ONE loop-invariant 64-bit value. The main
     * loop below extracts its nibble with a single funnel shift instead of
     * a cur_depth<8 test, two shifts and a select (schedule_depth <= 14,
     * so cur_depth*4 <= 52 < 64 -- the shift is always defined). */
    const uint64_t schedule64 = ((uint64_t)schedule_hi << 32) | (uint64_t)schedule_lo;

    int      stack_ptr = 0;   /* 402: frame index (one frame = one entry in each array) */
    int      cur_depth = 0;
    uint32_t cur_ld = root_ld;
    uint32_t cur_rd = root_rd;
    /* 405 (F): col carries the off-board bits; nf then needs no `bm &`. */
    const uint32_t nbm = ~bm;
    uint32_t cur_col = root_col | nbm;
    uint32_t cur_avail = root_a;

    /* 402: 12-byte frame. Word A packs ld | col<<21 | avail<<42 (3 x 21 bits;
     * ld's bits above the board are dead -- every use shifts them further
     * up and masks with bm -- so they are dropped, exactly as 398 showed).
     * rd keeps its full 32 bits in word B: its high bits come DOWN and act
     * as constraints (the 397 mistake). depth leaves local memory entirely:
     * 4 bits per frame in ONE register, LIFO (13 x 4 = 52 bits). Frame
     * 16 B -> 12 B; local accesses stay 2 per push and 2 per pop. */
    uint64_t stack_a[POT_ANC];
    uint32_t stack_b[POT_ANC];
    const int depth_base = (int)__builtin_popcount((root_col | nbm) & LAYOUT_MASK(layout));

    uint32_t root_rest = cur_avail & (cur_avail - 1u);
    uint32_t root_second = root_rest & (0u - root_rest);
    uint32_t root_after_second = root_rest ^ root_second;

    /* --- root 1-or-2-candidate fast path (362 spec section 6) --- */
    if (root_after_second == 0u) {
        uint32_t root_first = cur_avail & (0u - cur_avail);
        /* 419 (425): block code from the 3-bit word, depth 0's fc flag from the mask (the bit 404-r3 reads). */
        uint32_t pr_nibble_op = (layout == PACK_LAYOUT_425) ? ((schedule_lo & 7u) | ((future_check_mask & 1u) << 3)) : (schedule_lo & 15u);
        uint32_t pr_block_code = pr_nibble_op & 7u;
        uint32_t pr_bit = root_first;

        uint32_t pr_nld, pr_nrd;
        if (pr_block_code != 0u) {
            uint32_t pr_stepu = 2u + ((OP_STEP3_MASK >> pr_block_code) & 1u);
            uint32_t pr_addvu = (OP_ADD1_MASK >> pr_block_code) & 1u;
            uint32_t pr_bLiu =
                ((OP_BL1_MASK >> pr_block_code) & 1u)
                | (((OP_BL2_MASK >> pr_block_code) & 1u) << 1);
            uint32_t pr_ktu =
                ((OP_KN3_MASK >> pr_block_code) & 1u)
                | (((OP_KN4_MASK >> pr_block_code) & 1u) << 1);
            uint32_t pr_bKu =
                (n3 & (0u - (pr_ktu & 1u))) | (n4 & (0u - (pr_ktu >> 1)));
            pr_nld = ((cur_ld | pr_bit) << pr_stepu) | pr_addvu | pr_bLiu;
            pr_nrd = ((cur_rd | pr_bit) >> pr_stepu) | pr_bKu;
        } else {
            pr_nld = (cur_ld | pr_bit) << 1;
            pr_nrd = (cur_rd | pr_bit) >> 1;
        }
        uint32_t pr_ncol = cur_col | pr_bit;
        uint32_t pr_nf = bm & ~(pr_nld | pr_nrd | pr_ncol);
        uint32_t pr_descend = 1u;
        if (pr_nf == 0u) {
            pr_descend = 0u;
        }
        if (pr_descend != 0u) {
            if (future_check_mask != 0u) {
                if ((pr_nibble_op & 8u) != 0u) {
                    if ((bm & ~((pr_nld << 1) | (pr_nrd >> 1) | pr_ncol)) == 0u) {
                        pr_descend = 0u;
                    }
                }
            }
        }
        if (pr_descend != 0u) {
            if (terminal_depth == 0) {
                if (terminal_base14 == 0u) {
                    total += 1u;
                } else {
                    total += ((pr_nf & ~1u) != 0u) ? 1u : 0u;
                }
                pr_descend = 0u;
            }
        }
        if (pr_descend != 0u) {
            uint32_t pr_child_jmark = child_jmark_mask & 1u;
            if (pr_child_jmark != 0u) {
                pr_nf &= ~1u;
                if (pr_nf == 0u) {
                    pr_descend = 0u;
                } else {
                    pr_nld |= 1u;
                }
            }
        }

        cur_avail = root_rest;
        if (pr_descend != 0u) {
            if (cur_avail != 0u) {
                /* RISK NOTE: literal 1:1 push-guard translation, see file header. */
#ifndef __CUDACC__
                if (stack_ptr >= LAYOUT_ANC(layout)) {
                    fprintf(stderr, "[STACK-OVERFLOW] debug_idx=%lld stack_ptr=%d cur_depth=%d "
                            "(root fast path) ld=%u rd=%u col=%u ctrl0=%u markctrl=%u\n",
                            (long long)debug_idx, stack_ptr, cur_depth, root_ld, root_rd, root_col, ctrl0, markctrl);
                    fflush(stderr);
                    abort();
                }
#endif
                LAYOUT_IF (layout == PACK_LAYOUT_402) {
                    stack_a[stack_ptr] = (uint64_t)(cur_ld & PACK402_MASK)
                                        | ((uint64_t)(cur_col & PACK402_MASK) << 21) | ((uint64_t)cur_avail << 42);
                    stack_b[stack_ptr] = cur_rd;
                } else LAYOUT_IF (layout == PACK_LAYOUT_403) {
                    stack_a[stack_ptr] = (uint64_t)(cur_col & PACK403_MASK) | ((uint64_t)cur_avail << 22)
                                        | ((uint64_t)((cur_ld << 11) & 0xFFFFF000u) << 32);
                    /* 403-r7: B in one LOP3 (0xD8 = c ? b : a, c = 1); A's ld part as shl + masked OR. */
                    { uint32_t pb403;
#ifdef __CUDACC__
                      asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb403) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                      pb403 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                      stack_b[stack_ptr] = pb403; }
                } else LAYOUT_IF (layout == PACK_LAYOUT_423) {
                    /* 413 (423): col[0..20] | avail[0..20] << 21 | ld[1..22] << 42; B as in 403-r7. */
                    stack_a[stack_ptr] = (uint64_t)(cur_col & PACK423_MASK) | ((uint64_t)cur_avail << 21)
                                        | ((uint64_t)((cur_ld << 9) & 0xFFFFFC00u) << 32);
                    { uint32_t pb423;
#ifdef __CUDACC__
                      asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb423) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                      pb423 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                      stack_b[stack_ptr] = pb423; }
                } else LAYOUT_IF (layout == PACK_LAYOUT_424) {
                    /* 415 (424): col[0..21] | avail[0..21] << 22 | ld[1..20] << 44; B as in 403-r7. */
                    stack_a[stack_ptr] = (uint64_t)(cur_col & PACK424_MASK) | ((uint64_t)cur_avail << 22)
                                        | ((uint64_t)((cur_ld << 11) & 0xFFFFF000u) << 32);
                    { uint32_t pb424;
#ifdef __CUDACC__
                      asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb424) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                      pb424 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                      stack_b[stack_ptr] = pb424; }
                } else {
                    /* 416 (425): col[0..26] | idx(bit) << 27 | (ld >> 1) << 32; no avail field; B as in 403-r7. */
                    { uint32_t pidx425;
#ifdef __CUDACC__
                      asm("bfind.u32 %0, %1;" : "=r"(pidx425) : "r"(pr_bit));
#else
                      pidx425 = 31u - (uint32_t)__builtin_clz(pr_bit);
#endif
                      stack_a[stack_ptr] = (uint64_t)((cur_col & PACK425_MASK) | (pidx425 << PACK425_IDXSHIFT))
                                          | ((uint64_t)(cur_ld >> 1) << 32); }
                    { uint32_t pb425;
#ifdef __CUDACC__
                      asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb425) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                      pb425 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                      stack_b[stack_ptr] = pb425; }
                }
                stack_ptr += 1;
            }
            cur_ld = pr_nld;
            cur_rd = pr_nrd;
            cur_col = pr_ncol;
            cur_avail = pr_nf;
            cur_depth = 1;
        }
    }

    /* --- main explicit-stack DFS loop (362 spec section 7) --- */
    /* 406 (H1): carried (ld << 1) | (rd >> 1) | col; rebuilt on descent and on pop. */
    uint32_t cur_x = (cur_ld << 1) | (cur_rd >> 1) | cur_col;
#ifndef __CUDACC__
    uint64_t debug_iter_count = 0;
    const uint64_t DEBUG_ITER_CAP = 50000000ULL;
#endif
    for (;;) {
#ifndef __CUDACC__
        debug_iter_count++;
        if (debug_iter_count > DEBUG_ITER_CAP) {
            fprintf(stderr, "[ITER-CAP-HIT] debug_idx=%lld stack_ptr=%d save_sp=%u cur_depth=%d "
                    "cur_avail=%u terminal_depth=%d schedule_lo=%u schedule_hi=%u "
                    "ld=%u rd=%u col=%u ctrl0=%u markctrl=%u\n",
                    (long long)debug_idx, stack_ptr, (unsigned)stack_ptr, cur_depth, cur_avail, terminal_depth,
                    schedule_lo, schedule_hi, root_ld, root_rd, root_col, ctrl0, markctrl);
            fflush(stderr);
            abort();
        }
#endif
        if (cur_avail == 0u) {
            /* 404 (A): save_sp was always == stack_ptr; one counter is enough. */
            if (stack_ptr == 0) {
                break;
            }
            stack_ptr -= 1;
            uint64_t packed_a = stack_a[stack_ptr];
            LAYOUT_IF (layout == PACK_LAYOUT_402) {
                cur_ld  = (uint32_t)packed_a & PACK402_MASK;
                { const uint32_t colm = (uint32_t)(packed_a >> 21) & PACK402_MASK; cur_col = colm | nbm; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
                cur_avail = (uint32_t)(packed_a >> 42) & bm;
                cur_rd  = stack_b[stack_ptr];
            } else LAYOUT_IF (layout == PACK_LAYOUT_403) {
                uint32_t packed_b = stack_b[stack_ptr];
                { const uint32_t colm = (uint32_t)packed_a & PACK403_MASK; cur_col = colm | nbm; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
                cur_avail = (uint32_t)(packed_a >> 22) & bm;
                { const uint32_t a43 = (uint32_t)(packed_a >> 43);
#ifdef __CUDACC__
                  /* 403-r6: one 3-input LOP3 (immLut 0xD8 = c ? b : a with c = 1):
                   * ptxas does not fold the C spelling (a & ~1) | (b & 1) -- all six
                   * C spellings tried in 403-r6's compile search gave the same two
                   * LOP3s (mask 0x1ffffe, then merge). The asm pins it to one. */
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(cur_ld) : "r"(a43), "r"(packed_b), "r"(1u));
#else
                  cur_ld  = (a43 & ~1u) | (packed_b & 1u);
#endif
                }
                cur_rd  = packed_b;
            } else LAYOUT_IF (layout == PACK_LAYOUT_423) {
                /* 413 (423): the two constant col bits (N-2, N-1) come back with the off-board bits. */
                uint32_t packed_b = stack_b[stack_ptr];
                const uint32_t nbm2 = nbm | (bm & ~(bm >> 2));
                { const uint32_t colm = (uint32_t)packed_a & PACK423_MASK; cur_col = colm | nbm2; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
                cur_avail = (uint32_t)(packed_a >> 21) & PACK423_MASK;
                { const uint32_t a41 = (uint32_t)(packed_a >> 41);
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(cur_ld) : "r"(a41), "r"(packed_b), "r"(1u));
#else
                  cur_ld  = (a41 & ~1u) | (packed_b & 1u);
#endif
                }
                cur_rd  = packed_b;
            } else LAYOUT_IF (layout == PACK_LAYOUT_424) {
                /* 415 (424): 403's fields (22 / 22 / ld[1..20] at 44), constant col bits as in 423. */
                uint32_t packed_b = stack_b[stack_ptr];
                const uint32_t nbm2 = nbm | (bm & ~(bm >> 2));
                { const uint32_t colm = (uint32_t)packed_a & PACK424_MASK; cur_col = colm | nbm2; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
                cur_avail = (uint32_t)(packed_a >> 22) & PACK424_MASK;
                { const uint32_t a43 = (uint32_t)(packed_a >> 43);
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(cur_ld) : "r"(a43), "r"(packed_b), "r"(1u));
#else
                  cur_ld  = (a43 & ~1u) | (packed_b & 1u);
#endif
                }
                cur_rd  = packed_b;
            } else {
                /* 416 (425): col and the index of the last taken bit in the low word, ld >> 1 in the
                 * high word; avail is recomputed from the restored state: the frame's candidate set
                 * is ~(ld|rd|col) (col carries ~bm and the two constant bits), and the bits still to
                 * visit are those above the last taken bit. */
                uint32_t packed_b = stack_b[stack_ptr];
                const uint32_t nbm2 = nbm | (bm & ~(bm >> 2));
                const uint32_t a_lo = (uint32_t)packed_a;
                { const uint32_t colm = a_lo & PACK425_MASK; cur_col = colm | nbm2; cur_depth = (int)__builtin_popcount(colm) - depth_base; }
                { const uint32_t a_hi1 = (uint32_t)(packed_a >> 32) << 1;
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(cur_ld) : "r"(a_hi1), "r"(packed_b), "r"(1u));
#else
                  cur_ld  = (a_hi1 & ~1u) | (packed_b & 1u);
#endif
                }
                cur_rd  = packed_b;
                { uint32_t nf425;
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf425) : "r"(cur_ld), "r"(cur_rd), "r"(cur_col));
#else
                  nf425 = ~(cur_ld | cur_rd | cur_col);
#endif
                  cur_avail = nf425 & (0xFFFFFFFEu << (a_lo >> PACK425_IDXSHIFT)); }
            }
            /* 404 (B): depth is the number of queens placed since the root.
             * 405 (F): taken from the masked field inside each layout branch above. */
            cur_x = (cur_ld << 1) | (cur_rd >> 1) | cur_col;
            continue;
        }

        /* 395a r1 (hoist only, kept): 394a's -lineinfo SourceCounters showed
         * nvcc rematerialising the nibble extraction (cur_depth<8 test,
         * shift, select: 5 SASS at 2899xx) for the future-check test,
         * because the first extraction's register was overwritten by
         * `nibble_op & 7u`. That duplicate carried 4.09% of all samples.
         * r1 split the nibble into block_code / fc_flag once, here -- and
         * measured +0.07%: the compiler still rematerialised.
         * 395a r2: make the extraction itself branchless and cheap -- one
         * funnel shift of the loop-invariant schedule64 plus an AND -- so
         * that whether or not the compiler chooses to recompute it, the
         * cur_depth<8 predication and the second shift are gone. */
        /* 419 (425): 3-bit fields -- cur_depth * 3 and & 7 (constants fold per instantiation; <402>..<424> unchanged). */
        const uint32_t nibble_op  = (uint32_t)(schedule64 >> (cur_depth * ((layout == PACK_LAYOUT_425) ? 3 : 4))) & ((layout == PACK_LAYOUT_425) ? 7u : 15u);
        const uint32_t block_code = nibble_op & 7u;
        const uint32_t fc_flag    = nibble_op & 8u;
        uint32_t bit = cur_avail & (0u - cur_avail);
        cur_avail = cur_avail ^ bit;

        uint32_t nld = (cur_ld | bit) << 1;
        uint32_t nrd = (cur_rd | bit) >> 1;
        uint32_t ncol = cur_col | bit;
        if (block_code != 0u) {
            /* 408 (T2): one table indexed by block_code; bK = kt * n4 (n3 == 2 * n4 on both hosts). */
            const uint32_t mt = (uint32_t)(MARK_T64 >> (block_code * 8u));
            const uint32_t stepu = mt & 3u;
            const uint32_t bKu = ((mt >> 4) & 3u) * n4;
            nld = ((cur_ld | bit) << stepu) | ((mt >> 2) & 3u);
            nrd = ((cur_rd | bit) >> stepu) | bKu;
        }
        /* 405 (F): 0x01 = ~(a | b | c). ncol holds ~bm, so this IS bm & ~(nld | nrd | ncol):
         * one LOP3 instead of OR3 / NOT / AND. ptxas does not fuse the C spelling (405 search, Fc). */
        uint32_t nf;
        if (block_code != 0u) {
#ifdef __CUDACC__
            asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf) : "r"(nld), "r"(nrd), "r"(ncol));
#else
            nf = ~(nld | nrd | ncol);
#endif
        } else {
            /* 406 (H1): ~((cur_x | bit) | (bit << 1) | (bit >> 1)) == ~(nld | nrd | ncol) when there is no mark:
             * nf is two stages after bit (OR / shifts, LOP3) instead of three (OR, shift, LOP3). */
            const uint32_t xb = cur_x | bit, b1 = bit << 1, b2 = bit >> 1;
#ifdef __CUDACC__
            asm("lop3.b32 %0, %1, %2, %3, 0x01;" : "=r"(nf) : "r"(xb), "r"(b1), "r"(b2));
#else
            nf = ~(xb | b1 | b2);
#endif
        }
        if (nf == 0u) {
            continue;
        }
        {
            /* 404-r3 (C): the mask already has one bit per depth; no nibble flag, no separate != 0 test. */
            if (((future_check_mask >> cur_depth) & 1u) != 0u) {
                if ((bm & ~((nld << 1) | (nrd >> 1) | ncol)) == 0u) {
                    continue;
                }
            }
        }

        if (cur_depth == terminal_depth) {
            if (terminal_base14 == 0u) {
                total += 1u;
            } else {
                total += ((nf & ~1u) != 0u) ? 1u : 0u;
            }
            continue;
        }

        /* 407 (J): no branch region for the j-mark; jm = 0 leaves nf and nld as they are. */
        uint32_t child_jmark = (child_jmark_mask >> cur_depth) & 1u;
        nf &= ~child_jmark;
        if (nf == 0u) {
            continue;
        }
        nld |= child_jmark;

        int next_depth = cur_depth + 1;
        if (cur_avail != 0u) {
            /* RISK NOTE: literal 1:1 push-guard translation, see file header. */
#ifndef __CUDACC__
            if (stack_ptr >= LAYOUT_ANC(layout)) {
                fprintf(stderr, "[STACK-OVERFLOW] debug_idx=%lld stack_ptr=%d cur_depth=%d "
                        "(main loop) ld=%u rd=%u col=%u ctrl0=%u markctrl=%u\n",
                        (long long)debug_idx, stack_ptr, cur_depth, root_ld, root_rd, root_col, ctrl0, markctrl);
                fflush(stderr);
                abort();
            }
#endif
            LAYOUT_IF (layout == PACK_LAYOUT_402) {
                stack_a[stack_ptr] = (uint64_t)(cur_ld & PACK402_MASK)
                                    | ((uint64_t)(cur_col & PACK402_MASK) << 21) | ((uint64_t)cur_avail << 42);
                stack_b[stack_ptr] = cur_rd;
            } else LAYOUT_IF (layout == PACK_LAYOUT_403) {
                stack_a[stack_ptr] = (uint64_t)(cur_col & PACK403_MASK) | ((uint64_t)cur_avail << 22)
                                    | ((uint64_t)((cur_ld << 11) & 0xFFFFF000u) << 32);
                /* 403-r7: B in one LOP3 (0xD8 = c ? b : a, c = 1); A's ld part as shl + masked OR. */
                { uint32_t pb403;
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb403) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                  pb403 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                  stack_b[stack_ptr] = pb403; }
            } else LAYOUT_IF (layout == PACK_LAYOUT_423) {
                /* 413 (423): col[0..20] | avail[0..20] << 21 | ld[1..22] << 42; B as in 403-r7. */
                stack_a[stack_ptr] = (uint64_t)(cur_col & PACK423_MASK) | ((uint64_t)cur_avail << 21)
                                    | ((uint64_t)((cur_ld << 9) & 0xFFFFFC00u) << 32);
                { uint32_t pb423;
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb423) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                  pb423 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                  stack_b[stack_ptr] = pb423; }
            } else LAYOUT_IF (layout == PACK_LAYOUT_424) {
                /* 415 (424): col[0..21] | avail[0..21] << 22 | ld[1..20] << 44; B as in 403-r7. */
                stack_a[stack_ptr] = (uint64_t)(cur_col & PACK424_MASK) | ((uint64_t)cur_avail << 22)
                                    | ((uint64_t)((cur_ld << 11) & 0xFFFFF000u) << 32);
                { uint32_t pb424;
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb424) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                  pb424 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                  stack_b[stack_ptr] = pb424; }
            } else {
                /* 416 (425): col[0..26] | idx(bit) << 27 | (ld >> 1) << 32; no avail field; B as in 403-r7. */
                { uint32_t pidx425;
#ifdef __CUDACC__
                  asm("bfind.u32 %0, %1;" : "=r"(pidx425) : "r"(bit));
#else
                  pidx425 = 31u - (uint32_t)__builtin_clz(bit);
#endif
                  stack_a[stack_ptr] = (uint64_t)((cur_col & PACK425_MASK) | (pidx425 << PACK425_IDXSHIFT))
                                      | ((uint64_t)(cur_ld >> 1) << 32); }
                { uint32_t pb425;
#ifdef __CUDACC__
                  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(pb425) : "r"(cur_rd), "r"(cur_ld), "r"(1u));
#else
                  pb425 = (cur_rd & ~1u) | (cur_ld & 1u);
#endif
                  stack_b[stack_ptr] = pb425; }
            }
            stack_ptr += 1;
        }
        cur_ld = nld;
        cur_rd = nrd;
        cur_col = ncol;
        cur_x = (nld << 1) | (nrd >> 1) | ncol;
        cur_avail = nf;
        cur_depth = next_depth;
    }

    return total * (uint64_t)w_lo;
}

/* 403-r2: host-side layout selection, shared by the GPU runner and the CPU
 * harness. Returns PACK_LAYOUT_402 / PACK_LAYOUT_403, or -1 with a message
 * on stderr when the request cannot be honoured. Printed as
 * "[layout] N=.. requested=.. layout=.." so every log records which
 * layout ran. */
static int select_pack_layout(int64_t N, const char *tag) {
    const char *env_l = getenv("NQ_LAYOUT");
    const char *req = (env_l != NULL && env_l[0] != '\0') ? env_l : "auto";
    int layout;
    if (strcmp(req, "auto") == 0) {
        /* 404-r2: with the popc depth the 403 layout is the faster one at every N
         * (col comes out of the pop one op earlier); 402 stays reachable via NQ_LAYOUT=402.
         * 413: N = 23 takes the 423 layout (403 holds N <= 22 only). */
        /* 417: N = 25 takes the 425 layout (424 holds N <= 24 only). */
        layout = (N > PACK424_MAXN) ? PACK_LAYOUT_425 : (N > PACK423_MAXN) ? PACK_LAYOUT_424 : (N > PACK403_WIDTH) ? PACK_LAYOUT_423 : PACK_LAYOUT_403;
    } else if (strcmp(req, "402") == 0) {
        layout = PACK_LAYOUT_402;
    } else if (strcmp(req, "403") == 0) {
        layout = PACK_LAYOUT_403;
    } else if (strcmp(req, "423") == 0) {
        layout = PACK_LAYOUT_423;
    } else if (strcmp(req, "424") == 0) {
        layout = PACK_LAYOUT_424;
    } else if (strcmp(req, "425") == 0) {
        layout = PACK_LAYOUT_425;   /* 417: auto at N = 25; accepted for any N <= PACK425_MAXN */
    } else {
        fprintf(stderr, "ERROR: NQ_LAYOUT='%s' must be auto, 402, 403, 423, 424 or 425\n", req);
        return -1;
    }
    if (layout == PACK_LAYOUT_402 && N > PACK402_WIDTH) {
        fprintf(stderr, "[403-r2-layout] N=%lld unsupported with NQ_LAYOUT=402 (3 x 21 bits, N <= %d only)\n",
                (long long)N, PACK402_WIDTH);
        return -1;
    }
    if (layout == PACK_LAYOUT_403 && N > PACK403_WIDTH) {
        fprintf(stderr, "[413-layout] N=%lld unsupported with NQ_LAYOUT=403 (col 22 + avail 22 + ld 21 + rd 31, N <= %d only)\n",
                (long long)N, PACK403_WIDTH);
        return -1;
    }
    if (layout == PACK_LAYOUT_423 && N > PACK423_MAXN) {
        fprintf(stderr, "[415-layout] N=%lld unsupported with NQ_LAYOUT=423 (col 21 + avail 21 + ld 22 + rd 30, N <= %d only)\n",
                (long long)N, PACK423_MAXN);
        return -1;
    }
    if (layout == PACK_LAYOUT_424 && N > PACK424_MAXN) {
        fprintf(stderr, "[417-layout] N=%lld unsupported with NQ_LAYOUT=424 (col 22 + avail 22 + ld 20 + rd 30, 3N-8 <= 64: N <= %d only)\n",
                (long long)N, PACK424_MAXN);
        return -1;
    }
    fprintf(stderr, "[%s-layout] N=%lld requested=%s layout=%d\n", tag, (long long)N, req, layout);
    return layout;
}

#ifdef __CUDACC__
/* ---------------------------------------------------------------------
 * The real GPU kernel. Signature matches 362 spec section 1 exactly.
 * Grid-stride loop over K=ceil(m/stride) constellations per thread,
 * unchanged from the Codon source (292's design).
 * ------------------------------------------------------------------- */
template <int LAYOUT>
__global__ void kernel_dfs_iter_gpu_maxd16(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ results,
    int64_t m, uint32_t board_mask,
    uint32_t n3, uint32_t n4,
    int64_t stride
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;

    uint64_t thread_total = 0;
    int64_t idx = tid;
    while (idx < m) {
        uint32_t root_a = free_arr[idx] & board_mask;
        if (root_a == 0u) {
            idx += stride;
            continue;
        }
        thread_total += process_one_task POT_TARGS(LAYOUT) (
            ld_arr[idx], rd_arr[idx], col_arr[idx], root_a,
            ctrl0_arr[idx], markctrl_arr[idx], w_lo_arr[idx],
            meta_next, board_mask, n3, n4 POT_LAYOUT_ARG(LAYOUT)
        );
        idx += stride;
    }
    results[tid] = thread_total;
}

/* 423: the same grid-stride loop around process_one_task_mrv (NQ_LOGIC=mrv). Same arguments as the
 * template kernel so the host passes one argument list; n3 is unused. */
__global__ void kernel_mrv_gpu(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ results,
    int64_t m, uint32_t board_mask,
    uint32_t n3, uint32_t n4,
    int64_t stride
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;

    uint64_t mrv_thread_total = 0;
    int64_t idx = tid;
    while (idx < m) {
        uint32_t root_a = free_arr[idx] & board_mask;
        if (root_a == 0u) {
            idx += stride;
            continue;
        }
        mrv_thread_total += process_one_task_mrv(
            ld_arr[idx], rd_arr[idx], col_arr[idx], root_a,
            ctrl0_arr[idx], markctrl_arr[idx], w_lo_arr[idx],
            meta_next, board_mask, n4
        );
        idx += stride;
    }
    results[tid] = mrv_thread_total;
}

/* 424: one call per thread -- the record loop is inside process_stream_refill (NQ_LOGIC=refill). Same arguments
 * as the template kernel; n3 is unused (no root fast path). */
__global__ void kernel_refill_gpu(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ results,
    int64_t m, uint32_t board_mask,
    uint32_t n3, uint32_t n4,
    int64_t stride
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    results[tid] = process_stream_refill(
        ld_arr, rd_arr, col_arr, ctrl0_arr, free_arr, markctrl_arr, w_lo_arr,
        meta_next, tid, m, stride, board_mask, n4
    );
}

/* 425: every thread drains the shared queue (NQ_LOGIC=queue). rec_results holds one u64 per record (zeroed by
 * the host), next_idx is the grid-wide counter (zeroed by the host). */
__global__ void kernel_queue_gpu(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ rec_results,
    uint32_t* next_idx,
    int64_t m, uint32_t board_mask, uint32_t n4,
    int64_t stride
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    (void)process_queue_refill(
        ld_arr, rd_arr, col_arr, ctrl0_arr, free_arr, markctrl_arr, w_lo_arr,
        meta_next, rec_results, next_idx, m, board_mask, n4
    );
}

/* 427: every thread drains the shared queue with the flat mrv search (NQ_LOGIC=qmrv). Arguments as
 * kernel_queue_gpu: one u64 per record in rec_results, the grid-wide counter in next_idx. */
__global__ void kernel_qmrv_gpu(
    const uint32_t* __restrict__ ld_arr,
    const uint32_t* __restrict__ rd_arr,
    const uint32_t* __restrict__ col_arr,
    const uint32_t* __restrict__ ctrl0_arr,
    const uint32_t* __restrict__ free_arr,
    const uint32_t* __restrict__ markctrl_arr,
    const uint32_t* __restrict__ w_lo_arr,
    const uint8_t*  __restrict__ meta_next,
    uint64_t* __restrict__ rec_results,
    uint32_t* next_idx,
    int64_t m, uint32_t board_mask, uint32_t n4,
    int64_t stride
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= stride) return;
    (void)process_queue_mrv(
        ld_arr, rd_arr, col_arr, ctrl0_arr, free_arr, markctrl_arr, w_lo_arr,
        meta_next, rec_results, next_idx, m, board_mask, n4
    );
}

/* ---------------------------------------------------------------------
 * 364: host-side runner (real nvcc build only). Reads the same 7-field
 * SoA input format the CPU test harness uses (ld, rd, col, ctrl0, free,
 * markctrl, w_lo -- produced by 363_filter_maxd14_only.py from 361's
 * dump), uploads it plus META_NEXT to device memory, launches
 * kernel_dfs_iter_gpu_maxd14 with the unchanged production 32x484
 * grid/block config (stride = 484*32 = 15488, matching 292's K-batching
 * design), downloads the per-thread results, sums them on the host,
 * and reports both the total (for correctness) and elapsed time (for
 * later comparison against the 356 anchor once this is wired into the
 * same 3-chunk measure2 protocol -- 364 itself is a single-shot,
 * non-chunked run: correctness first, timing protocol parity later).
 * ------------------------------------------------------------------- */
/* 395c-r4: driver API, needed only for NQ_EXTRA_CTX (cuCtxCreate). This
 * include sits inside the #ifdef __CUDACC__ host-runner section, so the
 * plain-gcc CPU test build never sees it. Requires -lcuda at link time. */
#include <cuda.h>
/* 402-r4: helper-context child processes (fork/pipe/prctl). Host-runner only. */
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#include <pthread.h>        /* 471: the snapshot thread */
#define CU_CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char *_s = NULL; cuGetErrorString(_r, &_s); \
        fprintf(stderr, "[CU-ERROR] %s:%d: %s failed: %s\n", \
                __FILE__, __LINE__, #call, _s ? _s : "?"); \
        exit(1); \
    } \
} while (0)

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA-ERROR] %s:%d: %s failed: %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

/* ===================================================================================================================
 * 471: snapshots of the per-record results while the kernel runs, and a start from a snapshot.
 * The two functions between the PURE marks touch no CUDA: 471_validate.sh compiles them alone with gcc and tests them. */
/* 471-PURE-BEGIN */
/* The records still to run: those whose saved value is 0. *map_out gets their record numbers in rising order; the return value
 * is their count. When every record is done, record 0 is run again (a launch needs one record; it gets the same count). */
static int64_t snap471_build_map(const uint64_t *base, int64_t m_full, int64_t **map_out) {
    int64_t n = 0;
    for (int64_t i = 0; i < m_full; i++) n += (base[i] == 0);
    int64_t *map = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (!map) { *map_out = NULL; return -1; }
    int64_t w = 0;
    for (int64_t i = 0; i < m_full; i++) if (base[i] == 0) map[w++] = i;
    if (n == 0) { map[0] = 0; n = 1; }
    *map_out = map;
    return n;
}
/* out[i] = base[i] for every record, then out[map[j]] = run[j] for the m_run records of this run. */
static void snap471_merge_into(uint64_t *out, const uint64_t *base, const int64_t *map, const uint64_t *run, int64_t m_run, int64_t m_full) {
    memcpy(out, base, (size_t)m_full * sizeof(uint64_t));
    for (int64_t j = 0; j < m_run; j++) out[map[j]] = run[j];
}
/* A hash of the whole input (FNV-1a over its 32-bit words, column by column): which input a snapshot belongs to. */
static uint64_t snap471_hash_words(uint64_t h, const uint32_t *a, int64_t m) {
    for (int64_t i = 0; i < m; i++) { h ^= (uint64_t)a[i]; h *= 0x100000001b3ULL; }
    return h;
}
/* 471-PURE-END */

static volatile sig_atomic_t snap471_signal = 0;        /* SIGTERM / SIGINT arrived (only with NQ_SNAP_OUT) */
static void snap471_on_signal(int sig) { snap471_signal = sig; }

typedef struct {
    uint64_t *d_rec; uint32_t *d_next;          /* the device's per-record results and its claim counter */
    int64_t m_run, m_full;                      /* records of this launch; records of the input */
    const int64_t *map; const uint64_t *base;   /* a start from a snapshot: run index -> record number, and the values already known (else NULL) */
    const char *path; int sec; int dev;
    volatile int stop;
    cudaStream_t stream;
    void *d_pad; void *h_pad; size_t pad_bytes;  /* NQ_SNAP_TEST_MB: a spare copy of a long run's size (a test's switch) */
    uint64_t *h_pin; uint32_t *h_next_pin; uint64_t *h_full;
    struct timespec t0; int count;
} snap471_t;

static double snap471_elapsed(const snap471_t *s) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)(t.tv_sec - s->t0.tv_sec) + 1e-9 * (double)(t.tv_nsec - s->t0.tv_nsec);
}

/* One snapshot. Returns 0 when the file was written. An error ends the snapshots, never the run. */
static int snap471_take(snap471_t *s) {
    const double ta = snap471_elapsed(s);
    cudaError_t e = cudaMemcpyAsync(s->h_pin, s->d_rec, (size_t)s->m_run * sizeof(uint64_t), cudaMemcpyDeviceToHost, s->stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(s->h_next_pin, s->d_next, sizeof(uint32_t), cudaMemcpyDeviceToHost, s->stream);
    if (e == cudaSuccess && s->pad_bytes) e = cudaMemcpyAsync(s->h_pad, s->d_pad, s->pad_bytes, cudaMemcpyDeviceToHost, s->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s->stream);
    if (e != cudaSuccess) { fprintf(stderr, "[gpu-snap] ERROR: the copy failed (%s): no more snapshots in this run\n", cudaGetErrorString(e)); return 1; }
    const double tb = snap471_elapsed(s);
    const uint64_t *out = s->h_pin; int64_t n_out = s->m_run;
    if (s->base) { snap471_merge_into(s->h_full, s->base, s->map, s->h_pin, s->m_run, s->m_full); out = s->h_full; n_out = s->m_full; }
    int64_t nz = 0; for (int64_t i = 0; i < n_out; i++) nz += (out[i] != 0);
    char tmp[4096]; snprintf(tmp, sizeof tmp, "%s.tmp", s->path);
    FILE *f = fopen(tmp, "wb");
    if (!f || fwrite(out, sizeof(uint64_t), (size_t)n_out, f) != (size_t)n_out || fflush(f) != 0 || fsync(fileno(f)) != 0) {
        fprintf(stderr, "[gpu-snap] ERROR: cannot write %s (%s): no more snapshots in this run\n", tmp, strerror(errno)); if (f) fclose(f); return 1;
    }
    fclose(f);
    if (rename(tmp, s->path) != 0) { fprintf(stderr, "[gpu-snap] ERROR: cannot rename %s (%s): no more snapshots in this run\n", tmp, strerror(errno)); return 1; }
    s->count++;
    fprintf(stderr, "[gpu-snap] n=%d at_s=%.3f copy_s=%.3f write_s=%.3f claims=%u nonzero=%lld of=%lld file=%s\n",
            s->count, ta, tb - ta, snap471_elapsed(s) - tb, *s->h_next_pin, (long long)nz, (long long)n_out, s->path);
    return 0;
}

static void *snap471_thread(void *arg) {
    snap471_t *s = (snap471_t *)arg;
    if (cudaSetDevice(s->dev) != cudaSuccess) { fprintf(stderr, "[gpu-snap] ERROR: cudaSetDevice failed in the snapshot thread: no snapshots\n"); return NULL; }
    int failed = 0;
    for (;;) {
        for (int i = 0; i < s->sec * 10 && !s->stop && !snap471_signal; i++) usleep(100000);
        if (s->stop) break;                                 /* the kernel has ended: the program writes the results itself */
        if (snap471_signal) {                               /* a stop: one more snapshot, then the program ends here */
            const int sig = (int)snap471_signal;
            const int bad = failed ? 1 : snap471_take(s);
            fprintf(stderr, "[gpu-snap-stop] signal=%d last_snapshot=%s snapshots=%d at_s=%.3f -- the program ends with return code 5\n",
                    sig, bad ? "FAILED" : "written", s->count, snap471_elapsed(s));
            fflush(stderr); fflush(stdout);
            _exit(5);
        }
        if (!failed && snap471_take(s)) failed = 1;         /* no more snapshots, but a signal still ends the program */
    }
    return NULL;
}

static uint32_t gpu_read_u32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "Usage: %s <N> <in_soa7_bin> <out_results_bin> [expected_total]\n", argv[0]);
        return 1;
    }
    int64_t N = atoll(argv[1]);
#if QMRV_N26 || QMRV_N27
    if (N > MRV_MAXN) {
        fprintf(stderr, "[469-n26] N=%lld unsupported: %d row slots hold N <= %d\n", (long long)N, MRV_MAXROWS, MRV_MAXN);
        return 3;
    }
#else
    if (N > PACK425_MAXN) {
        fprintf(stderr, "[425-pack] N=%lld unsupported: %d ancestor frames hold N <= %d (417; N = 26 needs 17 frames and its own histogram)\n",
                (long long)N, PACK425_ANCESTOR, PACK425_MAXN);
        return 3;
    }
#endif
    const int layout = select_pack_layout(N, "gpu");   /* 403-r2 */
    if (layout < 0) return 3;
    const int logic_mrv = select_logic(N, "gpu");      /* 423 */
    if (logic_mrv < 0) return 3;
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    int have_expected = (argc == 5);
    unsigned long long expected_total = have_expected ? strtoull(argv[4], NULL, 10) : 0ULL;

    /* 402-r4 HELPER CONTEXTS -- the ONE new treatment in this revision.
     * NQ_HELPER_CTX=<n> forks n child processes, each of which creates its
     * own CUDA context (cudaFree(0)), optionally touches NQ_HELPER_MB MiB of
     * device memory, and then blocks until this process exits. This is the
     * in-binary form of 395c_ctx_holder: 401-r4 showed that a context made
     * IN this process (NQ_EXTRA_CTX) no longer counts while another process's
     * context does (H1 -0.001% vs H2 -0.288%), and 402-r3 measured the value
     * at MB=960: a third context is -1.78%, and any further occupancy (a
     * fourth context, or +128/+384 MB) is a flat -2.2%.
     * The fork happens BEFORE any CUDA call in the parent, so each child
     * initialises the runtime fresh. Each child signals readiness through a
     * pipe (the parent waits for it, so the context exists before anything
     * below runs) and blocks on a second pipe whose write end only the parent
     * holds: when the parent exits, read() returns 0 and the child exits;
     * PR_SET_PDEATHSIG is the belt to that braces. Children _exit(), never
     * return into main(). With NQ_HELPER_CTX unset or 0 nothing is forked and
     * the code path is identical to 402-r3 -- gated statically and at runtime
     * ([gpu-helper] helpers=0). */
    int   helper_n = 0;
    long  helper_mb = 0;
    pid_t helper_pid[8];
    int   helper_keep_fd = -1;
    {
        long want = 0;
        const char *env_h = getenv("NQ_HELPER_CTX");
        if (env_h != NULL && env_h[0] != '\0') {
            long v = strtol(env_h, NULL, 10);
            if (v < 0 || v > 8) { fprintf(stderr, "ERROR: NQ_HELPER_CTX='%s' out of range [0,8]\n", env_h); return 1; }
            want = v;
        }
        const char *env_hm = getenv("NQ_HELPER_MB");
        if (env_hm != NULL && env_hm[0] != '\0') {
            long v = strtol(env_hm, NULL, 10);
            if (v < 0 || v > 20000) { fprintf(stderr, "ERROR: NQ_HELPER_MB='%s' out of range [0,20000]\n", env_hm); return 1; }
            helper_mb = v;
        }
        if (want > 0) {
            int keep[2];
            if (pipe(keep) != 0) { perror("pipe(keep)"); return 1; }
            for (long i = 0; i < want; i++) {
                int ready[2];
                if (pipe(ready) != 0) { perror("pipe(ready)"); return 1; }
                pid_t pid = fork();
                if (pid < 0) { perror("fork"); return 1; }
                if (pid == 0) {
                    /* child: own context, optional touched allocation, then wait for EOF */
                    close(keep[1]); close(ready[0]);
                    prctl(PR_SET_PDEATHSIG, SIGKILL);
                    char st = 1;
                    void *hp = NULL;
                    if (cudaFree(0) != cudaSuccess) st = 0;
                    if (st && helper_mb > 0) {
                        if (cudaMalloc(&hp, (size_t)helper_mb << 20) != cudaSuccess) st = 0;
                        else if (cudaMemset(hp, 0, (size_t)helper_mb << 20) != cudaSuccess) st = 0;
                        else if (cudaDeviceSynchronize() != cudaSuccess) st = 0;
                    }
                    if (write(ready[1], &st, 1) != 1) st = 0;
                    close(ready[1]);
                    if (st) { char c; ssize_t r; do { r = read(keep[0], &c, 1); } while (r < 0 && errno == EINTR); }
                    if (hp) cudaFree(hp);
                    _exit(st ? 0 : 1);
                }
                close(ready[1]);
                char st = 0; ssize_t r; do { r = read(ready[0], &st, 1); } while (r < 0 && errno == EINTR);
                close(ready[0]);
                if (r != 1 || st != 1) { fprintf(stderr, "ERROR: helper %ld (pid %d) failed to create its context\n", i, (int)pid); return 1; }
                helper_pid[helper_n++] = pid;
            }
            close(keep[0]);
            helper_keep_fd = keep[1];
        }
        fprintf(stderr, "[gpu-helper] helpers=%d helper_mb=%ld pids=", helper_n, helper_mb);
        for (int i = 0; i < helper_n; i++) fprintf(stderr, "%s%d", i ? "," : "", (int)helper_pid[i]);
        fprintf(stderr, "%s\n", helper_n ? "" : "-");
    }

    FILE *fin = fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "ERROR: cannot open input '%s'\n", in_path);
        return 1;
    }
    fseek(fin, 0, SEEK_END);
    long fsize = ftell(fin);
    if (fsize < 0 || fsize % 28 != 0) {
        fprintf(stderr, "ERROR: input size %ld not a multiple of 28\n", fsize);
        return 1;
    }
    rewind(fin);
    int64_t m = fsize / 28;
    fprintf(stderr, "[gpu-run] N=%lld records=%lld src=%s\n", (long long)N, (long long)m, in_path);

    uint32_t *h_ld = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *h_rd = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *h_col = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *h_ctrl0 = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *h_free = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *h_markctrl = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *h_wlo = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    if (!h_ld || !h_rd || !h_col || !h_ctrl0 || !h_free || !h_markctrl || !h_wlo) {
        fprintf(stderr, "ERROR: host allocation failed for %lld records\n", (long long)m);
        return 1;
    }

    unsigned char buf[28];
    for (int64_t idx = 0; idx < m; idx++) {
        if (fread(buf, 1, 28, fin) != 28) {
            fprintf(stderr, "ERROR: short read at record %lld\n", (long long)idx);
            return 1;
        }
        h_ld[idx]       = gpu_read_u32_le(buf + 0);
        h_rd[idx]       = gpu_read_u32_le(buf + 4);
        h_col[idx]      = gpu_read_u32_le(buf + 8);
        h_ctrl0[idx]    = gpu_read_u32_le(buf + 12);
        h_free[idx]     = gpu_read_u32_le(buf + 16);
        h_markctrl[idx] = gpu_read_u32_le(buf + 20);
        h_wlo[idx]      = gpu_read_u32_le(buf + 24);
    }
    fclose(fin);
    if (refuse_p5_records(h_ctrl0, m, "gpu")) return 4;   /* 469 */

    /* 471: NQ_SNAP_IN -- the records that a snapshot has (value != 0) are done; the kernel gets the others, packed. */
    const int64_t m_full = m;
    uint64_t *snap_base = NULL; int64_t *snap_map = NULL;
    uint64_t snap_hash = 0;
    {
        const char *env_si = getenv("NQ_SNAP_IN"); const char *env_so0 = getenv("NQ_SNAP_OUT");
        if ((env_si != NULL && env_si[0] != '\0') || (env_so0 != NULL && env_so0[0] != '\0')) {
            uint64_t h = 0xcbf29ce484222325ULL;
            h = snap471_hash_words(h, h_ld, m_full); h = snap471_hash_words(h, h_rd, m_full); h = snap471_hash_words(h, h_col, m_full);
            h = snap471_hash_words(h, h_ctrl0, m_full); h = snap471_hash_words(h, h_free, m_full); h = snap471_hash_words(h, h_markctrl, m_full);
            h = snap471_hash_words(h, h_wlo, m_full);
            snap_hash = h;
            fprintf(stderr, "[gpu-snap-input] records=%lld input_hash=%016llx\n", (long long)m_full, (unsigned long long)snap_hash);
        }
        if (env_si != NULL && env_si[0] != '\0') {
            if (logic_mrv != 4) { fprintf(stderr, "ERROR: NQ_SNAP_IN needs NQ_LOGIC=qmrv\n"); return 1; }
            {
                char ip[4096]; snprintf(ip, sizeof ip, "%s.info", env_si);
                FILE *fi = fopen(ip, "r");
                if (!fi) { fprintf(stderr, "ERROR: NQ_SNAP_IN '%s' has no note beside it (%s): which input it belongs to is not known\n", env_si, ip); return 1; }
                long long ir = -1; unsigned long long ih = 0;
                const int got = fscanf(fi, "records=%lld input_hash=%llx", &ir, &ih); fclose(fi);
                if (got != 2 || ir != (long long)m_full || ih != (unsigned long long)snap_hash) {
                    fprintf(stderr, "ERROR: NQ_SNAP_IN '%s' belongs to another input: its note says records=%lld input_hash=%016llx, this input is records=%lld input_hash=%016llx\n",
                            env_si, ir, ih, (long long)m_full, (unsigned long long)snap_hash);
                    return 1;
                }
            }
            FILE *fs = fopen(env_si, "rb");
            if (!fs) { fprintf(stderr, "ERROR: cannot open NQ_SNAP_IN '%s'\n", env_si); return 1; }
            fseek(fs, 0, SEEK_END); const long ssz = ftell(fs); rewind(fs);
            if (ssz != (long)(m_full * 8)) { fprintf(stderr, "ERROR: NQ_SNAP_IN '%s' has %ld bytes, the input has %lld records (x 8)\n", env_si, ssz, (long long)m_full); return 1; }
            snap_base = (uint64_t*)malloc((size_t)m_full * sizeof(uint64_t));
            if (!snap_base || fread(snap_base, sizeof(uint64_t), (size_t)m_full, fs) != (size_t)m_full) { fprintf(stderr, "ERROR: cannot read NQ_SNAP_IN '%s'\n", env_si); return 1; }
            fclose(fs);
            const int64_t m_run = snap471_build_map(snap_base, m_full, &snap_map);
            if (m_run < 1) { fprintf(stderr, "ERROR: host allocation failed for the snapshot's map\n"); return 1; }
            for (int64_t j = 0; j < m_run; j++) {               /* pack: map[j] >= j, so the copy runs forward in place */
                const int64_t i = snap_map[j];
                h_ld[j] = h_ld[i]; h_rd[j] = h_rd[i]; h_col[j] = h_col[i]; h_ctrl0[j] = h_ctrl0[i];
                h_free[j] = h_free[i]; h_markctrl[j] = h_markctrl[i]; h_wlo[j] = h_wlo[i];
            }
            int64_t n_done = 0; for (int64_t i = 0; i < m_full; i++) n_done += (snap_base[i] != 0);
            fprintf(stderr, "[gpu-snap-in] file=%s records=%lld done=%lld to_run=%lld%s\n", env_si, (long long)m_full, (long long)n_done, (long long)m_run,
                    n_done == m_full ? " (every record is done: record 0 is run again, a launch needs one)" : "");
            m = m_run;
        }
    }

    /* 394b: MAX_BLOCKS is now overridable at RUN time via the environment
     * variable NQ_MAX_BLOCKS (default 800 since 395b -- was 484 = the 389
     * value -- a plain invocation now runs the confirmed config). This is a
     * pure launch-configuration knob: stride is already a kernel ARGUMENT,
     * so the compiled kernel (process_one_task + __global__) is identical
     * for every value -- only grid.x, stride and the results buffer size
     * change on the host. See 394b_README_append.md for why this axis is
     * being swept (393-9: Active Warps/Scheduler=1.51 of a hardware 12). */
    /* 400: was `const int BLOCK = 32;`. Now an env knob, exactly like
     * NQ_MAX_BLOCKS above it and for the same reason -- it is a pure launch
     * configuration. stride is already a kernel ARGUMENT and the kernel
     * reads blockDim.x, so the compiled kernel is identical for every value:
     * the kernel-region sha256 stays ebd7f523..., which the harness gates.
     * WHY IT MATTERS: on sm_86 an SM holds at most 16 blocks and 48 warps.
     * With BLOCK=32 a block IS one warp, so 16 blocks/SM caps theoretical
     * occupancy at 16/48 = 33.3% no matter how large the grid gets -- and
     * the production grid of 800 blocks over 80 SMs only reaches 10 of
     * those 16. 399-r2 measured 2.43 active warps per scheduler out of 12
     * and found `wait` (fixed-latency dependency) to be 45% of stall
     * cycles, against 14% for memory. Too few warps to hide short
     * latencies is exactly what that pattern looks like.
     *   BLOCK=64  -> 16 blocks x 2 warps = 32/48 = 66.7%
     *   BLOCK=128 -> 12 blocks x 4 warps = 48/48 = 100%  (registers allow
     *                52 warps at 37 regs/thread, so they are not the cap)
     */
    int BLOCK = 32;
    {
        const char *env_bk = getenv("NQ_BLOCK");
        if (env_bk != NULL && env_bk[0] != '\0') {
            long v = strtol(env_bk, NULL, 10);
            if (v == 32 || v == 64 || v == 128 || v == 256 || v == 512 || v == 1024) {
                BLOCK = (int)v;
            } else {
                fprintf(stderr, "ERROR: NQ_BLOCK='%s' must be one of 32/64/128/256/512/1024\n", env_bk);
                return 1;
            }
        }
    }
    int MAX_BLOCKS = 800;   /* 395b: was 484. Standing policy: every entry point
                             * defaults to the CONFIRMED parameters (394g: 800).
                             * NQ_MAX_BLOCKS still overrides; the Codon dispatcher
                             * always passes it explicitly. */
    {
        const char *env_mb = getenv("NQ_MAX_BLOCKS");
        if (env_mb != NULL && env_mb[0] != '\0') {
            long v = strtol(env_mb, NULL, 10);
            if (v >= 1 && v <= 65535) {
                MAX_BLOCKS = (int)v;
            } else {
                fprintf(stderr, "ERROR: NQ_MAX_BLOCKS='%s' out of range [1,65535]\n", env_mb);
                return 1;
            }
        }
    }
    /* 400-r3: the L1 / shared-memory carveout.
     * On sm_86 one 128 KB unified cache is split between L1 and shared
     * memory, and cudaFuncAttributePreferredSharedMemoryCarveout asks for a
     * percentage to go to shared. This kernel uses NO shared memory and no
     * barriers (ptxas: "used 0 barriers"), so every byte given to shared is
     * a byte L1 cannot use -- and L1 is where the 208-byte-per-thread DFS
     * stack lives.
     * WHY THIS IS SUSPECTED: 400-r2 swept stride at N=19 and found
     *     10 warps/SM   320 thr x 208 B =  66.6 KB    2,120 ms
     *     16 warps/SM   512 thr x 208 B = 106.5 KB    3,849 ms  (+82%)
     *     32 warps/SM  1024 thr x 208 B = 213.0 KB   10,699 ms (+405%)
     *     48 warps/SM  1536 thr x 208 B = 319.5 KB   16,242 ms (+666%)
     *   and at each stride the BLOCK variants agreed to within 1%, so the
     *   driver is stride, not block shape. A 128 KB L1 would still hold the
     *   106.5 KB case comfortably, yet it is already 82% slower; a 64 KB L1
     *   would not, which fits the curve. Hence: find out what the carveout
     *   actually is, and try setting it to 0.
     * NQ_CARVEOUT unset means the attribute is never touched, so the run is
     * bit-identical to 400-r2. This is host-side only: the kernel-region
     * sha256 stays ebd7f523..., which the harness gates.
     * The cudaFuncGetAttributes call below reports the effective carveout,
     * the per-thread local size and the register count on every run, so the
     * default is visible in the log before any timing is interpreted. */
    {
        const char *env_co = getenv("NQ_CARVEOUT");
        int co_req = -1;
        if (env_co != NULL && env_co[0] != '\0') {
            long v = strtol(env_co, NULL, 10);
            if (v < 0 || v > 100) {
                fprintf(stderr, "ERROR: NQ_CARVEOUT='%s' out of range [0,100]\n", env_co);
                return 1;
            }
            co_req = (int)v;
            if (logic_mrv == 4) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_qmrv_gpu,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (logic_mrv == 3) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_queue_gpu,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (logic_mrv == 2) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_refill_gpu,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (logic_mrv == 1) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_mrv_gpu,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (layout == PACK_LAYOUT_402) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_402>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (layout == PACK_LAYOUT_403) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_403>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (layout == PACK_LAYOUT_423) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_423>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else if (layout == PACK_LAYOUT_424) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_424>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            } else {
                CUDA_CHECK(cudaFuncSetAttribute(kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_425>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                co_req));
            }
        }
        struct cudaFuncAttributes fa;
        if (logic_mrv == 4) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_qmrv_gpu));
        } else if (logic_mrv == 3) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_queue_gpu));
        } else if (logic_mrv == 2) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_refill_gpu));
        } else if (logic_mrv == 1) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_mrv_gpu));
        } else if (layout == PACK_LAYOUT_402) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_402>));
        } else if (layout == PACK_LAYOUT_403) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_403>));
        } else if (layout == PACK_LAYOUT_423) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_423>));
        } else if (layout == PACK_LAYOUT_424) {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_424>));
        } else {
            CUDA_CHECK(cudaFuncGetAttributes(&fa, kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_425>));
        }
        fprintf(stderr,
                "[gpu-carveout] requested=%d effective_pref=%d local_bytes_per_thread=%lld "
                "static_shared_bytes=%lld registers=%d\n",
                co_req, fa.preferredShmemCarveout,
                (long long)fa.localSizeBytes, (long long)fa.sharedSizeBytes, fa.numRegs);
    }

    const int64_t stride = (int64_t)BLOCK * MAX_BLOCKS; /* 15488 by default, matches 292's K-batching */
    fprintf(stderr, "[gpu-config] BLOCK=%d MAX_BLOCKS=%d stride=%lld threads=%lld k_per_thread_max=%lld\n",
            BLOCK, MAX_BLOCKS, (long long)stride, (long long)stride,
            (long long)((m + stride - 1) / stride));

    uint32_t board_mask = (uint32_t)((1ULL << N) - 1);
    uint32_t n3 = (uint32_t)(1ULL << (N - 3));
    uint32_t n4 = (uint32_t)(1ULL << (N - 4));

    /* 395c-r4 EXTRA CONTEXTS -- the ONE new treatment in this revision.
     * NQ_EXTRA_CTX=<n> makes THIS process create n additional CUDA contexts
     * on the device and hold them, idle, until the end. Each is popped off
     * the thread immediately, so every runtime API call below still runs on
     * the primary context exactly as before -- the extra contexts only exist.
     * They are created before the primary context (the first cudaMalloc) and
     * before any buffer, mirroring a holder process that was already running.
     * r3 showed that the CONTEXT COUNT is a real axis (1 -> 2 -> 3 contexts:
     * 139,185 -> 133,561 -> 133,172). This asks whether the extra context has
     * to live in ANOTHER PROCESS, or whether ours will do -- which decides
     * whether production needs a helper process at all.
     * With NQ_EXTRA_CTX unset or 0, nothing is created and the code path is
     * identical to 395c-r3. */
    CUcontext extra_ctx[16];
    int extra_n = 0;
    {
        long want = 0;
        const char *env_ctx = getenv("NQ_EXTRA_CTX");
        if (env_ctx != NULL && env_ctx[0] != '\0') {
            long v = strtol(env_ctx, NULL, 10);
            if (v < 0 || v > 16) {
                fprintf(stderr, "ERROR: NQ_EXTRA_CTX='%s' out of range [0,16]\n", env_ctx);
                return 1;
            }
            want = v;
        }
        if (want > 0) {
            CUdevice cu_dev;
            CU_CHECK(cuInit(0));
            CU_CHECK(cuDeviceGet(&cu_dev, 0));
            for (long i = 0; i < want; i++) {
                CUcontext c = NULL, popped = NULL;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
                /* CUDA 13 promoted cuCtxCreate to _v4: (pctx, params, flags, dev).
                 * NULL params = the default context, i.e. exactly what _v2 made. */
                CU_CHECK(cuCtxCreate(&c, NULL, 0, cu_dev));
#else
                CU_CHECK(cuCtxCreate(&c, 0, cu_dev));
#endif
                CU_CHECK(cuCtxPopCurrent(&popped));  /* leave the runtime on the primary context */
                extra_ctx[extra_n++] = c;
            }
        }
        fprintf(stderr, "[gpu-ctx] extra_ctx=%d\n", extra_n);
    }

    /* 395c-r3 SELF-PAD -- the ONE new treatment in this revision.
     * NQ_PAD_MB=<n> makes THIS process occupy n MiB of device memory, touched,
     * before any working buffer is allocated, and hold it until after the
     * kernel. It exists to separate the two factors 395c/r2 could not:
     *   "device memory is occupied"  vs  "a second CUDA context exists".
     * A foreign holder changes both at once; this changes only the first.
     * With NQ_PAD_MB unset or 0 NOTHING is allocated and the code path is
     * identical to 395c-r2 -- the harness gates that both statically (the
     * cudaMalloc is inside if (pad_mb > 0)) and at runtime ([gpu-pad]
     * pad_mb=0 in the default-config probe). */
    void *d_pad = NULL;
    long pad_mb = 0;
    {
        const char *env_pad = getenv("NQ_PAD_MB");
        if (env_pad != NULL && env_pad[0] != '\0') {
            long v = strtol(env_pad, NULL, 10);
            if (v < 0 || v > 20000) {
                fprintf(stderr, "ERROR: NQ_PAD_MB='%s' out of range [0,20000]\n", env_pad);
                return 1;
            }
            pad_mb = v;
        }
        if (pad_mb > 0) {
            CUDA_CHECK(cudaMalloc(&d_pad, (size_t)pad_mb << 20));
            CUDA_CHECK(cudaMemset(d_pad, 0, (size_t)pad_mb << 20));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        fprintf(stderr, "[gpu-pad] pad_mb=%ld ptr=%p\n", pad_mb, d_pad);
    }

    uint32_t *d_ld, *d_rd, *d_col, *d_ctrl0, *d_free, *d_markctrl, *d_wlo;
    uint8_t *d_meta_next;
    uint64_t *d_results;

    CUDA_CHECK(cudaMalloc(&d_ld,       (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_rd,       (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_col,      (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctrl0,    (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_free,     (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_markctrl, (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_wlo,      (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta_next, 28 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_results,  (size_t)stride * sizeof(uint64_t)));
    /* 425: the queue mode's per-record results and its counter. Allocated AFTER everything the other modes
     * allocate (their addresses do not move) and only in this mode. */
    uint64_t *d_rec = NULL;
    uint32_t *d_next = NULL;
    if (logic_mrv >= 3) {
        CUDA_CHECK(cudaMalloc(&d_rec,  (size_t)m * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_next, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_rec, 0, (size_t)m * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_next, 0, sizeof(uint32_t)));
        fprintf(stderr, "[gpu-queue] per-record results %lld MB, shared counter at %p\n",
                (long long)(((size_t)m * sizeof(uint64_t)) >> 20), (void*)d_next);
    }

    /* 395c-r2 PLACEMENT PROBE -- diagnostic only, provably non-perturbing.
     * It runs AFTER every cudaMalloc (so it cannot change where anything
     * lands) and BEFORE ev_h2d_start (so it is outside every timed region).
     * It allocates nothing: cudaMemGetInfo is a pure query. Its whole job is
     * to record, per cell, WHERE our buffers landed, so that D0/D1/D2 can be
     * told apart by address and not only by wall time. */
    {
        size_t mem_free = 0, mem_total = 0;
        CUDA_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
        fprintf(stderr, "[gpu-mem] ld=%p rd=%p col=%p ctrl0=%p free=%p markctrl=%p wlo=%p meta=%p results=%p\n",
                (void*)d_ld, (void*)d_rd, (void*)d_col, (void*)d_ctrl0,
                (void*)d_free, (void*)d_markctrl, (void*)d_wlo,
                (void*)d_meta_next, (void*)d_results);
        fprintf(stderr, "[gpu-mem-base] ld=0x%llx ld_off2m=0x%llx span=%lld free_mb=%lld total_mb=%lld\n",
                (unsigned long long)(uintptr_t)d_ld,
                (unsigned long long)((uintptr_t)d_ld & 0x1FFFFFULL),
                (long long)((uintptr_t)d_results - (uintptr_t)d_ld),
                (long long)(mem_free >> 20), (long long)(mem_total >> 20));
    }

    cudaEvent_t ev_h2d_start, ev_h2d_end, ev_kernel_start, ev_kernel_end, ev_d2h_end;
    CUDA_CHECK(cudaEventCreate(&ev_h2d_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_end));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_start));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_end));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_end));

    CUDA_CHECK(cudaEventRecord(ev_h2d_start));
    CUDA_CHECK(cudaMemcpy(d_ld, h_ld, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rd, h_rd, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, h_col, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctrl0, h_ctrl0, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_free, h_free, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_markctrl, h_markctrl, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wlo, h_wlo, (size_t)m * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_meta_next, META_NEXT, 28 * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_h2d_end));

    dim3 grid(MAX_BLOCKS);
    dim3 block(BLOCK);
    /* 471: NQ_SNAP_OUT / NQ_SNAP_SEC -- snapshots while the kernel runs. Without them snap_kstream is 0 = the default stream:
     * the launch below is then the launch 470 made. */
    cudaStream_t snap_kstream = 0;
    snap471_t snap; memset(&snap, 0, sizeof snap); int snap_on = 0; pthread_t snap_tid;
    {
        const char *env_so = getenv("NQ_SNAP_OUT"); const char *env_ss = getenv("NQ_SNAP_SEC");
        if (env_so != NULL && env_so[0] != '\0') {
            const int sec = (env_ss != NULL && env_ss[0] != '\0') ? atoi(env_ss) : 1800;
            if (logic_mrv != 4) { fprintf(stderr, "ERROR: NQ_SNAP_OUT needs NQ_LOGIC=qmrv\n"); return 1; }
            if (sec < 1 || sec > 864000) { fprintf(stderr, "ERROR: NQ_SNAP_SEC='%s' out of range [1,864000]\n", env_ss ? env_ss : ""); return 1; }
            CUDA_CHECK(cudaStreamCreateWithFlags(&snap_kstream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithFlags(&snap.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaHostAlloc((void**)&snap.h_pin, (size_t)m * sizeof(uint64_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc((void**)&snap.h_next_pin, sizeof(uint32_t), cudaHostAllocDefault));
            *snap.h_next_pin = 0;
            if (snap_base) { snap.h_full = (uint64_t*)malloc((size_t)m_full * sizeof(uint64_t)); if (!snap.h_full) { fprintf(stderr, "ERROR: host allocation failed for the snapshot buffer\n"); return 1; } }
            snap.d_rec = d_rec; snap.d_next = d_next; snap.m_run = m; snap.m_full = m_full; snap.map = snap_map; snap.base = snap_base;
            snap.path = env_so; snap.sec = sec;
            {                                               /* the note beside the snapshot: which input it belongs to */
                char ip[4096], it[4200]; snprintf(ip, sizeof ip, "%s.info", env_so); snprintf(it, sizeof it, "%s.tmp", ip);
                FILE *fi = fopen(it, "w");
                if (!fi || fprintf(fi, "records=%lld input_hash=%016llx\n", (long long)m_full, (unsigned long long)snap_hash) < 0 || fclose(fi) != 0 || rename(it, ip) != 0) {
                    fprintf(stderr, "ERROR: cannot write the snapshot's note %s (%s)\n", ip, strerror(errno)); return 1;
                }
            }
            {
                const char *env_tm = getenv("NQ_SNAP_TEST_MB");
                const long tm = (env_tm != NULL && env_tm[0] != '\0') ? atol(env_tm) : 0;
                if (tm < 0 || tm > 8192) { fprintf(stderr, "ERROR: NQ_SNAP_TEST_MB='%s' out of range [0,8192]\n", env_tm); return 1; }
                if (tm > 0) {
                    snap.pad_bytes = (size_t)tm << 20;
                    CUDA_CHECK(cudaMalloc(&snap.d_pad, snap.pad_bytes));
                    CUDA_CHECK(cudaMemset(snap.d_pad, 0, snap.pad_bytes));
                    CUDA_CHECK(cudaHostAlloc(&snap.h_pad, snap.pad_bytes, cudaHostAllocDefault));
                    fprintf(stderr, "[gpu-snap-config] test: every snapshot also copies %ld MB of a spare buffer\n", tm);
                }
            }
            CUDA_CHECK(cudaGetDevice(&snap.dev));
            snap_on = 1;
            fprintf(stderr, "[gpu-snap-config] file=%s every_s=%d pinned_mb=%lld (the kernel on its own stream, the copies on another)\n", env_so, sec, (long long)(((size_t)m * sizeof(uint64_t)) >> 20));
        }
    }
    CUDA_CHECK(cudaEventRecord(ev_kernel_start, snap_kstream));
    if (logic_mrv == 4) {
        kernel_qmrv_gpu<<<grid, block, 0, snap_kstream>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_rec, d_next,
            m, board_mask, n4, stride
        );
    } else if (logic_mrv == 3) {
        kernel_queue_gpu<<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_rec, d_next,
            m, board_mask, n4, stride
        );
    } else if (logic_mrv == 2) {
        kernel_refill_gpu<<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    } else if (logic_mrv == 1) {
        kernel_mrv_gpu<<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    } else if (layout == PACK_LAYOUT_402) {
        kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_402><<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    } else if (layout == PACK_LAYOUT_403) {
        kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_403><<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    } else if (layout == PACK_LAYOUT_423) {
        kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_423><<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    } else if (layout == PACK_LAYOUT_424) {
        kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_424><<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    } else {
        kernel_dfs_iter_gpu_maxd16<PACK_LAYOUT_425><<<grid, block>>>(
            d_ld, d_rd, d_col, d_ctrl0, d_free, d_markctrl, d_wlo,
            d_meta_next, d_results,
            m, board_mask, n3, n4, stride
        );
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_kernel_end, snap_kstream));
    if (snap_on) {                                          /* 471: the kernel is running now; the thread saves until it ends */
        clock_gettime(CLOCK_MONOTONIC, &snap.t0);
        if (pthread_create(&snap_tid, NULL, snap471_thread, &snap) != 0) { fprintf(stderr, "[gpu-snap] ERROR: pthread_create failed: no snapshots in this run\n"); snap_on = 0; }
        else { signal(SIGTERM, snap471_on_signal); signal(SIGINT, snap471_on_signal); }
    }
    CUDA_CHECK(cudaEventSynchronize(ev_kernel_end));
    if (snap_on) {
        const double t_end = snap471_elapsed(&snap);
        snap.stop = 1; pthread_join(snap_tid, NULL);
        signal(SIGTERM, SIG_DFL); signal(SIGINT, SIG_DFL);
        fprintf(stderr, "[gpu-snap-done] snapshots=%d kernel_wall_s=%.3f\n", snap.count, t_end);
    }

    uint64_t *h_results = (uint64_t*)malloc((size_t)stride * sizeof(uint64_t));
    if (!h_results) {
        fprintf(stderr, "ERROR: host allocation failed for results (%lld)\n", (long long)stride);
        return 1;
    }
    if (logic_mrv >= 3) {
        /* 425: fold the per-record results into the per-thread sums of the launch stride (thread t = records
         * t, t + stride, ...), i.e. into exactly what the other kernels write. */
        uint64_t *h_rec = (uint64_t*)malloc((size_t)m * sizeof(uint64_t));
        uint32_t h_next = 0;
        if (!h_rec) {
            fprintf(stderr, "ERROR: host allocation failed for per-record results (%lld)\n", (long long)m);
            return 1;
        }
        CUDA_CHECK(cudaMemcpy(h_rec, d_rec, (size_t)m * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_next, d_next, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int64_t m_out = m;
        if (snap_base) {                                    /* 471: this run's records back to their places among the ones that were done */
            uint64_t *h_all = (uint64_t*)malloc((size_t)m_full * sizeof(uint64_t));
            if (!h_all) { fprintf(stderr, "ERROR: host allocation failed for the merged results (%lld)\n", (long long)m_full); return 1; }
            snap471_merge_into(h_all, snap_base, snap_map, h_rec, m, m_full);
            free(h_rec); h_rec = h_all; m_out = m_full;
        }
        for (int64_t t = 0; t < stride; t++) h_results[t] = 0;
        for (int64_t i = 0; i < m_out; i++) h_results[i % stride] += h_rec[i];
        fprintf(stderr, "[gpu-queue] claims=%u records=%lld (claims - records = threads that found the queue empty: %lld)\n",
                h_next, (long long)m, (long long)h_next - (long long)m);
        const char *env_ro = getenv("NQ_REC_OUT");
        if (env_ro != NULL && env_ro[0] != '\0') {
            FILE *fr = fopen(env_ro, "wb");
            if (fr) { fwrite(h_rec, sizeof(uint64_t), (size_t)m_out, fr); fclose(fr); fprintf(stderr, "[gpu-queue] per-record results written to %s\n", env_ro); }
        }
        free(h_rec);
    } else {
    CUDA_CHECK(cudaMemcpy(h_results, d_results, (size_t)stride * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(ev_d2h_end));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_end));

    float ms_h2d = 0, ms_kernel = 0, ms_d2h = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_h2d, ev_h2d_start, ev_h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&ms_kernel, ev_kernel_start, ev_kernel_end));
    CUDA_CHECK(cudaEventElapsedTime(&ms_d2h, ev_kernel_end, ev_d2h_end));

    unsigned long long total_sum = 0;
    for (int64_t t = 0; t < stride; t++) {
        total_sum += h_results[t];
    }

    FILE *fout = fopen(out_path, "wb");
    if (fout) {
        for (int64_t t = 0; t < stride; t++) {
            unsigned char outb[8];
            for (int b = 0; b < 8; b++) {
                outb[b] = (unsigned char)((h_results[t] >> (8*b)) & 0xFF);
            }
            fwrite(outb, 1, 8, fout);
        }
        fclose(fout);
    }

    printf("[gpu-run-done] N=%lld records=%lld total_sum=%llu "
           "h2d_ms=%.3f kernel_ms=%.3f d2h_ms=%.3f total_ms=%.3f "
           "block=%d max_blocks=%d stride=%lld\n",
           (long long)N, (long long)m_full, total_sum,
           ms_h2d, ms_kernel, ms_d2h, (double)ms_h2d + ms_kernel + ms_d2h,
           BLOCK, MAX_BLOCKS, (long long)stride);

    if (have_expected) {
        if (total_sum == expected_total) {
            printf("[gpu-run-correctness] MATCH expected=%llu\n", expected_total);
        } else {
            printf("[gpu-run-correctness] MISMATCH expected=%llu got=%llu\n", expected_total, total_sum);
        }
    }

    cudaFree(d_ld); cudaFree(d_rd); cudaFree(d_col); cudaFree(d_ctrl0);
    cudaFree(d_free); cudaFree(d_markctrl); cudaFree(d_wlo);
    cudaFree(d_meta_next); cudaFree(d_results);
    if (d_rec) cudaFree(d_rec);
    if (d_next) cudaFree(d_next);
    if (d_pad) cudaFree(d_pad);
    for (int _i = 0; _i < extra_n; _i++) cuCtxDestroy(extra_ctx[_i]);
    free(h_ld); free(h_rd); free(h_col); free(h_ctrl0);
    free(h_free); free(h_markctrl); free(h_wlo); free(h_results);

    /* 402-r4: release the helpers (EOF on the keep pipe) and reap them, so no
     * compute process outlives this one on the GPU. */
    if (helper_keep_fd >= 0) close(helper_keep_fd);
    for (int _i = 0; _i < helper_n; _i++) { int _st = 0; waitpid(helper_pid[_i], &_st, 0); }

    return (have_expected && total_sum != expected_total) ? 1 : 0;
}
#endif /* __CUDACC__ */

#ifndef __CUDACC__
/* ---------------------------------------------------------------------
 * CPU-only test harness (no CUDA toolkit required). Reads a flat
 * binary dump of SoA input arrays (produced by the companion Python
 * simulation of the literal Codon kernel source) and computes
 * per-task contributions via process_one_task(), then a total sum,
 * for cross-validation. Input record layout, one record per
 * constellation, 7 x uint32_t fields in this exact order:
 *   ld  rd  col  ctrl0  free  markctrl  w_lo
 * ------------------------------------------------------------------- */
static uint32_t read_u32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "Usage: %s <N> <in_soa7_bin> <out_results_bin> [max_records]\n", argv[0]);
        return 1;
    }
    int64_t N = atoll(argv[1]);
#if QMRV_N26 || QMRV_N27
    if (N > MRV_MAXN) {
        fprintf(stderr, "[469-n26] N=%lld unsupported: %d row slots hold N <= %d\n", (long long)N, MRV_MAXROWS, MRV_MAXN);
        return 3;
    }
#else
    if (N > PACK425_MAXN) {
        fprintf(stderr, "[425-pack] N=%lld unsupported: %d ancestor frames hold N <= %d (417; N = 26 needs 17 frames and its own histogram)\n",
                (long long)N, PACK425_ANCESTOR, PACK425_MAXN);
        return 3;
    }
#endif
    const int layout = select_pack_layout(N, "cpu");   /* 403-r2 */
    if (layout < 0) return 3;
    const int logic_mrv = select_logic(N, "cpu");      /* 423 */
    if (logic_mrv < 0) return 3;
#if QMRV_ORDER_TAB
    qmrv_otab_init();                                  /* 467 */
#endif
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    int64_t max_records = (argc == 5) ? atoll(argv[4]) : -1;

    FILE *fin = fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "ERROR: cannot open input '%s'\n", in_path);
        return 1;
    }
    fseek(fin, 0, SEEK_END);
    long fsize = ftell(fin);
    if (fsize < 0 || fsize % 28 != 0) { /* 7 x u32 = 28 bytes/record */
        fprintf(stderr, "ERROR: input size %ld not a multiple of 28\n", fsize);
        return 1;
    }
    rewind(fin);
    int64_t m = fsize / 28;
    if (max_records >= 0 && max_records < m) {
        m = max_records;
        fprintf(stderr, "[limited-run] processing only the first %lld of %ld records\n",
                (long long)m, fsize / 28);
    }

    /* Load all needed records into memory upfront so the per-record work
     * below can be split across threads with OpenMP (when built with
     * -fopenmp; falls back to an ordinary serial loop otherwise). This
     * only restructures the test harness's I/O, not process_one_task()'s
     * logic, and each record is fully independent (no shared state),
     * so this is a safe, embarrassingly-parallel speedup for validation
     * purposes on real data, where a single CPU thread is far slower
     * than the 15,488-way GPU parallelism the kernel is designed for. */
    uint32_t *ld_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *rd_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *col_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *ctrl0_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *free_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *markctrl_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint32_t *wlo_a = (uint32_t*)malloc((size_t)m * sizeof(uint32_t));
    uint64_t *contrib_a = (uint64_t*)malloc((size_t)m * sizeof(uint64_t));
    if (!ld_a || !rd_a || !col_a || !ctrl0_a || !free_a || !markctrl_a || !wlo_a || !contrib_a) {
        fprintf(stderr, "ERROR: out of memory allocating %lld records\n", (long long)m);
        return 1;
    }

    unsigned char buf[28];
    for (int64_t idx = 0; idx < m; idx++) {
        if (fread(buf, 1, 28, fin) != 28) {
            fprintf(stderr, "ERROR: short read at record %lld\n", (long long)idx);
            return 1;
        }
        ld_a[idx]       = read_u32_le(buf + 0);
        rd_a[idx]       = read_u32_le(buf + 4);
        col_a[idx]      = read_u32_le(buf + 8);
        ctrl0_a[idx]    = read_u32_le(buf + 12);
        free_a[idx]     = read_u32_le(buf + 16);
        markctrl_a[idx] = read_u32_le(buf + 20);
        wlo_a[idx]      = read_u32_le(buf + 24);
    }
    fclose(fin);
    if (refuse_p5_records(ctrl0_a, m, "cpu")) return 4;   /* 469 */

    FILE *fout = fopen(out_path, "wb");
    if (!fout) {
        fprintf(stderr, "ERROR: cannot open output '%s'\n", out_path);
        return 1;
    }

    uint32_t board_mask = (uint32_t)((1ULL << N) - 1);
    uint32_t n3 = (uint32_t)(1ULL << (N - 3));
    uint32_t n4 = (uint32_t)(1ULL << (N - 4));

    uint64_t total_sum = 0;
    clock_t t_start = clock();
    if (logic_mrv == 5) {
        /* 427: no search. Walk every record's schedule with qmrv_rows (what process_queue_mrv runs per record) and
         * check what the mrv counting rests on: at most MRV_MAXROWS rows, pos <= 31, at least two rows, and the
         * rows' static candidates covering at most as many columns as there are rows. */
        uint64_t n_search = 0, n_imm = 0, n_over = 0, n_cover = 0, n_few = 0, n_tab = 0;
        uint32_t max_rows = 0, min_rows = 99, max_pos = 0;
        fclose(fout);
        for (int64_t i = 0; i < m; i++) {
            uint32_t rwt[QMRV_SLOTS];
            uint32_t nrows = 0, imm = 0;
            const uint32_t root_a = free_a[i] & board_mask;
            if (root_a == 0u) { n_imm++; continue; }
            const uint32_t rc = qmrv_rows(ld_a[i], rd_a[i], col_a[i], root_a, ctrl0_a[i], markctrl_a[i], META_NEXT, board_mask, n4, rwt, &nrows, &imm);
            if (rc == 2u) { n_over++; if (n_over <= 5) fprintf(stderr, "[rowscan] rows overflow at record %lld (rows >= %u)\n", (long long)i, nrows); continue; }
            if (rc == 0u) { n_imm++; continue; }
            uint32_t cover = 0u;
            n_search++;
            for (uint32_t s0 = 0u; s0 < nrows; s0++) { const uint32_t s = (uint32_t)QMRV_SLOT((int)s0); cover |= rwt[s] & 0x07FFFFFFu; if ((rwt[s] >> 27) > max_pos) max_pos = rwt[s] >> 27; }
            {   /* 446: is the table what the two diagonal masks give? (what QMRV_POSB rests on) */
                const uint32_t F = board_mask & ~col_a[i]; uint64_t fA = 0, fB = 0; int ne = 0;
                for (uint32_t s0 = 0u; s0 < nrows; s0++) { const uint32_t w = rwt[QMRV_SLOT((int)s0)], q = w >> 27, c = w & F; fA |= (uint64_t)c << q; fB |= (uint64_t)c << (32u - q); if ((w & 0x07FFFFFFu) & ~F) ne = 1; }
                for (uint32_t s0 = 0u; s0 < nrows; s0++) { const uint32_t w = rwt[QMRV_SLOT((int)s0)]; if (qmrv_cand_pos(w >> 27, ~fA, ~fB, F) != (w & 0x07FFFFFFu)) ne = 1; }
                if (ne) { n_tab++; if (n_tab <= 5) fprintf(stderr, "[rowscan] table != masks at record %lld\n", (long long)i); }
            }
            if (nrows > max_rows) max_rows = nrows;
            if (nrows < min_rows) min_rows = nrows;
            if (nrows < 2u) { n_few++; if (n_few <= 5) fprintf(stderr, "[rowscan] fewer than two rows at record %lld\n", (long long)i); }
            if ((uint32_t)__builtin_popcount(cover) > nrows) { n_cover++; if (n_cover <= 5) fprintf(stderr, "[rowscan] cover exceeds rows at record %lld rows=%u cover=0x%x\n", (long long)i, nrows, cover); }
        }
        const int bad = (n_over != 0 || n_cover != 0 || n_few != 0 || (QMRV_POSB && n_tab != 0));
        printf("[rowscan-done] N=%lld records=%lld searched=%llu immediate=%llu min_rows=%u max_rows=%u max_pos=%u rows_overflow=%llu cover_exceeds_rows=%llu rows_lt_2=%llu table_ne_masks=%llu verdict=%s\n",
               (long long)N, (long long)m, (unsigned long long)n_search, (unsigned long long)n_imm, min_rows, max_rows, max_pos,
               (unsigned long long)n_over, (unsigned long long)n_cover, (unsigned long long)n_few, (unsigned long long)n_tab, bad ? "FAIL" : "OK");
        return bad ? 1 : 0;
    }
    if (logic_mrv == 6) {
        /* 435: the bookkeeping recursion of the qmrv search (one thread; one u64 per record, as NQ_LOGIC=qmrv writes) */
        return census_main(N, m, ld_a, rd_a, col_a, ctrl0_a, free_a, markctrl_a, wlo_a, board_mask, n4, fout, out_path);
    }
    if (logic_mrv == 3 || logic_mrv == 4) {
        /* 425: the queue search. Every OpenMP thread drains one shared counter; the output is one u64 per RECORD,
         * as in the default mode, so it compares directly with 419_ref_dfs. 427: NQ_LOGIC=qmrv the same way. */
        uint64_t *rec_a = (uint64_t*)calloc((size_t)m, sizeof(uint64_t));
        uint32_t next_shared = 0;
        if (!rec_a) { fprintf(stderr, "ERROR: out of memory\n"); return 1; }
#if QMRV_ORDER_TAB && defined(QMRV_STATS)
        const char *env_rt = getenv("NQ_QMRV_TRIPS_OUT");       /* 467, counting: one line a record, its trips */
        if (logic_mrv == 4 && env_rt != NULL && env_rt[0] != '\0') {
            qmrv_rtrips = (uint64_t*)calloc((size_t)m + 1, sizeof(uint64_t));
            if (!qmrv_rtrips) { fprintf(stderr, "ERROR: out of memory\n"); return 1; }
        }
#endif
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            if (logic_mrv == 4) {
                (void)process_queue_mrv(ld_a, rd_a, col_a, ctrl0_a, free_a, markctrl_a, wlo_a, META_NEXT, rec_a, &next_shared, m, board_mask, n4);
            } else {
            (void)process_queue_refill(ld_a, rd_a, col_a, ctrl0_a, free_a, markctrl_a, wlo_a, META_NEXT, rec_a, &next_shared, m, board_mask, n4);
            }
        }
#if defined(QMRV_STATS)
        if (logic_mrv == 4) {
            fprintf(stderr, "[qmrv-stats] k=%d forced=%d trips=%llu t=%llu rows=%llu scans=%llu dead=%llu forced_pass=%llu two=%llu commit=%llu undo=%llu pop=%llu popf=%llu push=%llu place=%llu records=%llu idle_t=%llu maxsp=%d ckpt=%d poploop=%d two3=%llu\n",
                    QMRV_K, QMRV_FORCED, (unsigned long long)qm_trips, (unsigned long long)qm_t, (unsigned long long)qm_rows, (unsigned long long)qm_scans,
                    (unsigned long long)qm_dead, (unsigned long long)qm_forced, (unsigned long long)qm_two, (unsigned long long)qm_commit,
                    (unsigned long long)qm_undo, (unsigned long long)qm_pop, (unsigned long long)qm_popf, (unsigned long long)qm_push, (unsigned long long)qm_place, (unsigned long long)qm_refill, (unsigned long long)qm_idle_t, qm_maxsp, QMRV_CKPT, QMRV_POPLOOP, (unsigned long long)qm_two3);
        }
#endif
#if QMRV_ORDER_TAB && defined(QMRV_STATS)
        if (qmrv_rtrips != NULL) {
            FILE *frt = fopen(env_rt, "w");
            if (!frt) { fprintf(stderr, "ERROR: cannot open NQ_QMRV_TRIPS_OUT '%s'\n", env_rt); return 1; }
            for (int64_t i = 0; i < m; i++) fprintf(frt, "%llu\n", (unsigned long long)(qmrv_rtrips[i + 1] - qmrv_rtrips[i]));
            fclose(frt);
        }
#endif
        for (int64_t i = 0; i < m; i++) {
            unsigned char outb[8];
            total_sum += rec_a[i];
            for (int b = 0; b < 8; b++) outb[b] = (unsigned char)((rec_a[i] >> (8*b)) & 0xFF);
            if (fwrite(outb, 1, 8, fout) != 8) { fprintf(stderr, "ERROR: short write\n"); return 1; }
        }
        fclose(fout);
        printf("[kernel-cputest-done] N=%lld records=%lld out=%s total_sum=%llu claims=%u\n",
               (long long)N, (long long)m, out_path, (unsigned long long)total_sum, next_shared);
        return 0;
    }
    if (logic_mrv == 2) {
        /* 424: the refill search is a per-THREAD stream, so this mode writes what the GPU's results.bin holds:
         * NQ_CPU_STRIDE u64 sums (thread tid = records tid, tid + stride, ...). A stride >= the record count
         * makes them per-record values. */
        const char *env_st = getenv("NQ_CPU_STRIDE");
        const int64_t cpu_stride = (env_st != NULL && env_st[0] != '\0') ? atoll(env_st) : 30720;
        if (cpu_stride < 1 || cpu_stride > 100000000) { fprintf(stderr, "ERROR: NQ_CPU_STRIDE=%lld out of range\n", (long long)cpu_stride); return 1; }
        uint64_t *thr_a = (uint64_t*)calloc((size_t)cpu_stride, sizeof(uint64_t));
        if (!thr_a) { fprintf(stderr, "ERROR: out of memory\n"); return 1; }
        fprintf(stderr, "[cpu-refill] stride=%lld records=%lld\n", (long long)cpu_stride, (long long)m);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:total_sum)
#endif
        for (int64_t tid = 0; tid < cpu_stride; tid++) {
            uint64_t v = 0;
            if (tid < m) {
                v = process_stream_refill(ld_a, rd_a, col_a, ctrl0_a, free_a, markctrl_a, wlo_a, META_NEXT, tid, m, cpu_stride, board_mask, n4);
            }
            thr_a[tid] = v;
            total_sum += v;
        }
        for (int64_t tid = 0; tid < cpu_stride; tid++) {
            unsigned char outb[8];
            for (int b = 0; b < 8; b++) outb[b] = (unsigned char)((thr_a[tid] >> (8*b)) & 0xFF);
            if (fwrite(outb, 1, 8, fout) != 8) { fprintf(stderr, "ERROR: short write\n"); return 1; }
        }
        fclose(fout);
        printf("[kernel-cputest-done] N=%lld records=%lld out=%s total_sum=%llu threads=%lld\n",
               (long long)N, (long long)m, out_path, (unsigned long long)total_sum, (long long)cpu_stride);
        return 0;
    }

#ifdef _OPENMP
    fprintf(stderr, "[openmp] running with %d threads\n", omp_get_max_threads());
    int64_t completed = 0;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:total_sum)
    for (int64_t idx = 0; idx < m; idx++) {
        uint32_t root_a = free_a[idx] & board_mask;
        uint64_t contribution;
        if (root_a == 0u) {
            contribution = 0;
        } else {
            if (logic_mrv) {
                contribution = process_one_task_mrv(
                    ld_a[idx], rd_a[idx], col_a[idx], root_a, ctrl0_a[idx], markctrl_a[idx], wlo_a[idx],
                    META_NEXT, board_mask, n4,
                    idx
                );
            } else
            contribution = process_one_task(
                ld_a[idx], rd_a[idx], col_a[idx], root_a, ctrl0_a[idx], markctrl_a[idx], wlo_a[idx],
                META_NEXT, board_mask, n3, n4 POT_LAYOUT_ARG(layout),
                idx
            );
        }
        contrib_a[idx] = contribution;
        total_sum += contribution;
        #pragma omp atomic
        completed++;
        if (idx % 20000 == 0) {
            double elapsed = (double)(clock() - t_start) / CLOCKS_PER_SEC;
            fprintf(stderr, "[progress] completed~%lld/%lld elapsed=%.1fs (wall, /thread count not shown)\n",
                    (long long)completed, (long long)m, elapsed);
            fflush(stderr);
        }
    }
#else
    for (int64_t idx = 0; idx < m; idx++) {
        uint32_t root_a = free_a[idx] & board_mask;
        uint64_t contribution;
        clock_t t_rec_start = clock();
        if (root_a == 0u) {
            contribution = 0;
        } else {
            if (logic_mrv) {
                contribution = process_one_task_mrv(
                    ld_a[idx], rd_a[idx], col_a[idx], root_a, ctrl0_a[idx], markctrl_a[idx], wlo_a[idx],
                    META_NEXT, board_mask, n4,
                    idx
                );
            } else
            contribution = process_one_task(
                ld_a[idx], rd_a[idx], col_a[idx], root_a, ctrl0_a[idx], markctrl_a[idx], wlo_a[idx],
                META_NEXT, board_mask, n3, n4 POT_LAYOUT_ARG(layout),
                idx
            );
        }
        double rec_seconds = (double)(clock() - t_rec_start) / CLOCKS_PER_SEC;
        if (rec_seconds > 2.0) {
            fprintf(stderr, "[SLOW-RECORD] idx=%lld took %.2fs alone -- ld=%u rd=%u col=%u ctrl0=%u markctrl=%u w_lo=%u\n",
                    (long long)idx, rec_seconds, ld_a[idx], rd_a[idx], col_a[idx], ctrl0_a[idx], markctrl_a[idx], wlo_a[idx]);
            fflush(stderr);
        }
        contrib_a[idx] = contribution;
        total_sum += contribution;
        if (idx % 1000 == 0) {
            double elapsed = (double)(clock() - t_start) / CLOCKS_PER_SEC;
            double rate = (idx > 0) ? (double)idx / elapsed : 0.0;
            fprintf(stderr, "[progress] idx=%lld/%lld total_sum_so_far=%llu elapsed=%.1fs rate=%.0f rec/s\n",
                    (long long)idx, (long long)m, (unsigned long long)total_sum, elapsed, rate);
            fflush(stderr);
        }
    }
#endif

    for (int64_t idx = 0; idx < m; idx++) {
        uint64_t contribution = contrib_a[idx];
        unsigned char outb[8];
        for (int b = 0; b < 8; b++) {
            outb[b] = (unsigned char)((contribution >> (8*b)) & 0xFF);
        }
        if (fwrite(outb, 1, 8, fout) != 8) {
            fprintf(stderr, "ERROR: short write at record %lld\n", (long long)idx);
            return 1;
        }
    }

    fclose(fout);
    free(ld_a); free(rd_a); free(col_a); free(ctrl0_a);
    free(free_a); free(markctrl_a); free(wlo_a); free(contrib_a);

#if defined(MRV_STATS)
    fprintf(stderr, "[mrv-stats] rows=%llu force_rows=%llu children=%llu commits=%llu leaves=%llu leaf_multi=%llu pops=%llu repops=%llu\n",
            (unsigned long long)mrv_st_rows, (unsigned long long)mrv_st_force_rows, (unsigned long long)mrv_st_children,
            (unsigned long long)mrv_st_commits, (unsigned long long)mrv_st_leaves, (unsigned long long)mrv_st_leaf_multi,
            (unsigned long long)mrv_st_pops, (unsigned long long)mrv_st_repops);
#endif
    printf("[kernel-cputest-done] N=%lld records=%lld out=%s total_sum=%llu\n",
           (long long)N, (long long)m, out_path, (unsigned long long)total_sum);
    return 0;
}
#endif /* !__CUDACC__ */
