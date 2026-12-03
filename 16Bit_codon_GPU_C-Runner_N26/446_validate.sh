#!/usr/bin/env bash
# 446_validate.sh -- TRIAL: two switches that take instructions OUT of a row evaluation (nothing is put in their place), built,
#   counted with the ruler (its second version), then measured at N=21 (the best once at N=22 when it passes).
#   Production stays 441; the default build is 441's kernel.
#
# WHY: 445 -- moving work to the multiplier pipe does not pay; only removing work does. A row evaluation of R is 11.75 ALU
#   instructions, eight a trip (R is 45 % of a trip's weight).
#     posb  -DQMRV_POSB=1  the row table holds a row's pos only; its candidates come from the two diagonal masks (which start at
#                          the record's blocked diagonals, not at 0): the AND with the row word and the shift for the pos go
#     slk   -DQMRV_SLK=1   the walk over the rows keeps sl's bit in a: bfind(a) without the OR
#     ps    both
#   CPU: every variant == default per record AND in every -DQMRV_STATS counter (7,013 records of N=21): the same trips.
#   What posb rests on (table == masks) holds for all 2,025,282 records of N=21; this harness checks N=21 .. 25 where found.
#
#   S0 static: the .py's 446 note, tags, table entry, 3/3 vs 445Py (when found); .cu kernel region sha == 419's, the code
#      region's fingerprint vs 445's .cu (when found), the qmrv defaults are 441's and the new switches default to 0        HARD
#   S1 ptxas / S2-S8 SASS of the 426 kernels / S9 default kernel_qmrv_gpu == 441's (2621c6f0, 798)                          HARD
#   V  the variant builds: frame 112 B, no spill (HARD); registers, instructions, kinds (INFO)
#   RS rowscan (CPU, gcc build with -DQMRV_POSB=1): every record of the N=21 and N=22 inputs has table == masks             HARD
#      (N=23 / 24 / 25 inputs too when they are found: HARD when found)
#   RULER v2 (needs 442's ncu table): weight = ALU + multiplies + 0.6 x IMAD arithmetic + 0.25 x register copies + 0.1 x branch /
#      sync. Per variant the predicted weight against the default, printed BEFORE any GPU cell = the registered statement
#      (P1 .. P3: measured / A21 within 0.015 of it; refuted when off by 0.025 or more). Without the table: the hand-made bands.
#   A21   the default build, 64 x 1120, all of N=21: oracle, claims, results.bin sha == production's                        HARD
#   B21 S21 PS21   the variants, same shape: oracle, claims, results.bin sha, the log's switches                            HARD
#   A21b, and the fastest variant once more                                                                                 INFO
#   N22   the fastest variant at N=22, when it is <= ADOPT x A21 and the N=22 input is here: oracle                         HARD
#   ADOPTION: fastest <= 0.97 x A21 and N22 <= 0.97 x 292,162.938 ms.
#
# USAGE: bash 446_validate.sh 2>&1 | tee 446_validate_stdout.log   (inside screen). About 7 min, 13 with N22.
#   GPU=0 builds, scans and counts only. STATIC_ONLY=1; SKIP_BUILD=1; B22=0; ADOPT=0.97; SCAN_BIG=0 (no rowscan of N=23 .. 25);
#   VARIANTS="posb slk ps" (a subset); N1CSV=<path of 442's N1_source.csv>.

set -u
REV="446"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-446Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-445Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-445_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-446_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-446_kernel_maxd16}"
BK="${BK:-64}"; MB="${MB:-1120}"
GPU="${GPU:-1}"; N1CSV="${N1CSV:-}"
VARIANTS="${VARIANTS:-posb slk ps}"; SCAN_BIG="${SCAN_BIG:-1}"; B22="${B22:-1}"; ADOPT="${ADOPT:-0.97}"
CU_DIFF_REMOVED="${CU_DIFF_REMOVED:-9}"; CU_DIFF_ADDED="${CU_DIFF_ADDED:-95}"
declare -A VFLAGS=([posb]="-DQMRV_POSB=1" [slk]="-DQMRV_SLK=1" [ps]="-DQMRV_POSB=1 -DQMRV_SLK=1")
declare -A VSW1=([posb]="qmrv_k=8 " [slk]="qmrv_k=8 " [ps]="qmrv_k=8 ")
declare -A VSW2=([posb]="qmrv_poploop=2 " [slk]="qmrv_poploop=2 " [ps]="qmrv_poploop=2 ")
declare -A VSW3=([posb]="qmrv_mult=0 qmrv_posb=1 qmrv_slk=0" [slk]="qmrv_mult=0 qmrv_posb=0 qmrv_slk=1" [ps]="qmrv_mult=0 qmrv_posb=1 qmrv_slk=1")
declare -A VCELL=([posb]="B21" [slk]="S21" [ps]="PS21")
# the hand-made bands (used only when the ruler has no table): 2026-12-03, by hand posb -22, slk -6 of 232
declare -A VLO=([posb]=0.880 [slk]=0.950 [ps]=0.850) VHI=([posb]=0.950 [slk]=0.995 [ps]=0.930)
declare -A VP=([posb]=P1 [slk]=P2 [ps]=P3)
declare -A VPRED=()
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_441:-2621c6f06d703018}"; QMRV_REAL_427="${QMRV_REAL_441:-798}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; SASS_CHECK="${SASS_CHECK:-1}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}")
declare -A PROD=([21]=34062.910 [22]=292162.938)                           # 441 (qmrv p2, centre-first slots, idem / noundo / twocf, 64 x 1120)
declare -A BINSHA=([21]="${BINSHA21:-aaee8e8926b718e2}")                   # stride 71,680 (431)
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_validate_${TS}}"; TSV="$LOGDIR/${REV}_results.tsv"
PASS=0; FAIL=0; HARDFAIL=0; declare -a FAILED_CHECKS=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
# a registered refutation (P*_REFUTED*) is listed as a FAIL but is not a HARD failure
fail() { FAIL=$((FAIL+1)); [[ "$1" == P*_REFUTED* ]] || HARDFAIL=$((HARDFAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
banner() { echo; echo "======================================================"; echo "$*"; echo "======================================================"; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
band() { awk -v x="$1" -v lo="$2" -v hi="$3" 'BEGIN{exit !(x>=lo && x<=hi)}'; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
summary_exit() {
  if [[ -d "$LOGDIR" ]]; then
    { echo "=== $REV env (post) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post.txt" 2>&1
    rm -f "$LOGDIR"/bins/*_results.bin 2>/dev/null
    TARBALL="${LOGDIR}.tar.gz"; tar czf "$TARBALL" "$LOGDIR" 2>/dev/null && echo "tarball: $TARBALL"
  fi
  echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL  (HARD failures: $HARDFAIL)"
  if [[ "$FAIL" -gt 0 ]]; then echo "FAILED CHECKS (registered refutations are listed here too -- read the label):"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
  exit 0
}
# locate <glob>: here first (newest), then anywhere under SEARCH_ROOT; prints an absolute path or nothing
locate() {
  local f; f="$(ls -t $1 2>/dev/null | head -1)"
  if [[ -n "$f" && -s "$f" ]]; then echo "$PWD/$f"; return; fi
  f="$(find "$SEARCH_ROOT" \( -type f -o -type l \) -name "$1" 2>/dev/null | while read -r x; do [[ -s "$x" ]] && { echo "$x"; break; }; done)"
  [[ -n "$f" ]] && echo "$f"
}
nrec() { echo $(( $(stat -L -c %s "$1" 2>/dev/null || echo 0) / 28 )); }

# ---------------------------------------------------------------------
# 1. Static (S0)
# ---------------------------------------------------------------------
for f in "$PY_SRC" "$CU_SRC"; do [[ -f "$f" ]] && pass "file_present[$f]" || fail "file_present[$f]" "missing"; done
[[ "$FAIL" -gt 0 ]] && { echo "OK=$PASS FAIL=$FAIL"; exit 1; }
# the PRODUCTION input, by its preset count and its record count (438 r2)
EXPIN21="${EXPIN21:-2025282}"
INP21="$(locate "constellations_N21_6.bin.soa_ref_361.bin.*sched394f.bin")"
if [[ -n "$INP21" && -s "$INP21" && "$(nrec "$INP21")" != "$EXPIN21" ]]; then fail "input_records[N=21]" "$INP21 has $(nrec "$INP21") records, the production input has $EXPIN21"
elif [[ -n "$INP21" && -s "$INP21" ]]; then pass "input_located[N=21] $INP21 ($(nrec "$INP21") records, 6 preset queens: the production input)"
else fail "input_located[N=21]" "no constellations_N21_6.bin.*.sched394f.bin here or under $SEARCH_ROOT"; fi
EXPIN22="${EXPIN22:-28719035}"; INP22=""
if [[ "$B22" == "1" ]]; then INP22="$(locate "constellations_N22_7.bin.soa_ref_361.bin.*sched394f.bin")"
  if [[ -n "$INP22" && -s "$INP22" && "$(nrec "$INP22")" == "$EXPIN22" ]]; then pass "input_located[N=22] $INP22 ($(nrec "$INP22") records)"
  else info "input_located[N=22]" "no constellations_N22_7.bin.*.sched394f.bin with $EXPIN22 records here or under $SEARCH_ROOT (found: ${INP22:-nothing}): N22 will be left out"; INP22=""; fi
fi
py_code_region() { python3 -c "
import sys
lines=open(sys.argv[1],encoding='utf-8').read().split('\n')
i=next(i for i,l in enumerate(lines) if l.startswith('import '))
sys.stdout.write('\n'.join(l for l in lines[i:] if not l.lstrip().startswith('#')))
" "$1"; }
py_code_region "$PY_SRC" > "/tmp/${REV}_code_only.py"; CODE="/tmp/${REV}_code_only.py"
grep -q "^## ${REV} " "$PY_SRC" && pass "py_revision_note_present (the '## ${REV} ...' block in the docstring)" || fail "py_revision_note_present" "no '## ${REV} ...' note block in the .py"
grep -qE "^REV_TAG:str=\"${REV}\"" "$CODE" && pass "source_rev_tag_is_${REV}" || fail "source_rev_tag_is_${REV}" "wrong REV_TAG"
grep -qF "CRunnerEntry(17,\"./${CU_BIN}\",\"NQ_BLOCK=${BK} NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \"" "$CODE" && pass "source_table_entry_maxd17_${REV}_binary_NQ_BLOCK_${BK}_NQ_LOGIC_qmrv_helper_prefix" || fail "source_table_entry" "table entry wrong"
grep -qE "^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=${MB}\b" "$CODE" && grep -qE "^A10G_FINAL_DEFAULT_BLOCK:int=32\b" "$CODE" && pass "source_default_max_blocks_is_${MB} (the .py own BLOCK stays 32; the runner gets NQ_BLOCK=${BK} from the table)" || fail "source_default_max_blocks_is_${MB}" "default not ${MB}"
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 445Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_445Py (removed=3 added=3 EXECUTABLE lines: the two tags and the binary name; $PREV_PY)" || fail "py_diff_fingerprint_vs_445Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_445Py" "skipped (445Py not found)"; fi
cu_code_region() { python3 - "$1" <<'PYEOF'
import sys
def strip(src):
    out=[]; i=0; n=len(src); in_str=None
    while i<n:
        c=src[i]
        if in_str:
            out.append(c)
            if c=='\\' and i+1<n: out.append(src[i+1]); i+=2; continue
            if c==in_str: in_str=None
            i+=1; continue
        if c in ('"',"'"): in_str=c; out.append(c); i+=1; continue
        if src.startswith('/*',i):
            j=src.find('*/',i+2); j=n if j<0 else j+2
            out.append('\n'*src[i:j].count('\n')); i=j; continue
        if src.startswith('//',i):
            j=src.find('\n',i); j=n if j<0 else j
            i=j; continue
        out.append(c); i+=1
    return ''.join(out)
lines=strip(open(sys.argv[1],encoding='utf-8').read()).split('\n')
try: k=next(i for i,l in enumerate(lines) if l.startswith('#include'))
except StopIteration: k=0
sys.stdout.write('\n'.join(l.rstrip() for l in lines[k:] if l.strip())+'\n')
PYEOF
}
extract_kernel() { awk '/^static uint64_t process_one_task\(/{f=1} f{print} /^    results\[tid\] = thread_total;/{g=1} g&&/^}/{exit}' "$1"; }
cu_code_region "$CU_SRC" > "/tmp/${REV}_cur_code.cu"
KB="$(extract_kernel "/tmp/${REV}_cur_code.cu" | sha256sum | cut -d' ' -f1)"
[[ "$KB" == "$KERNEL_SHA_419"* ]] && pass "cu_kernel_region_sha_is_419s (${KB:0:16})" || fail "cu_kernel_region_sha" "sha ${KB:0:16} != $KERNEL_SHA_419"
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 445_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "$CU_DIFF_REMOVED" && "$CA_" == "$CU_DIFF_ADDED" ]] && pass "cu_diff_fingerprint_vs_445 (removed=$CR_ added=$CA_ code lines, comments aside; $PREV_CU)" || fail "cu_diff_fingerprint_vs_445" "removed=$CR_ added=$CA_, expected $CU_DIFF_REMOVED/$CU_DIFF_ADDED"
else info "cu_diff_fingerprint_vs_445" "skipped (445 .cu not found)"; fi
grep -qE '^#define QMRV_IDEM 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_NOUNDO 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_TWOCF 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_RUNPOP 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_FLAT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_LOW 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_MULPOS 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_MULT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POSB 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_SLK 0\b' "/tmp/${REV}_cur_code.cu" && pass "cu_switch_defaults_are_441s (IDEM 1, NOUNDO 1, TWOCF 1, RUNPOP 0, FLAT 0, LOW 0, MULPOS 0, MULT 0; the new QMRV_POSB / QMRV_SLK 0)" || fail "cu_switch_defaults_are_441s" "IDEM / NOUNDO / TWOCF must be 1; RUNPOP, FLAT, LOW, MULPOS, MULT, POSB, SLK 0 by default"
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 2\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_COVER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER_C 8\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults_are_436s (K 8, FORCED 0, CKPT 0, POPLOOP 2, COVER 1, ORDER 1, ORDER_C 8)" || fail "cu_qmrv_defaults" "the defaults are not 436's"
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
[[ "$STATIC_ONLY" == "1" ]] && { info "STATIC_ONLY" "stopping before the build"; summary_exit; }

# ---------------------------------------------------------------------
# 2. Build, ptxas (S1), SASS (S2-S9)
# ---------------------------------------------------------------------
[[ ! -x "$NVCC" ]] && NVCC="nvcc"; [[ ! -x "$CUOBJDUMP" ]] && CUOBJDUMP="cuobjdump"
ptx_stats() { FR="$(grep -A3 "$1" "$2" | grep -o '[0-9]* bytes stack frame' | head -1 | cut -d' ' -f1)"; SP="$(grep -A3 "$1" "$2" | grep -o '[0-9]* bytes spill stores, [0-9]* bytes spill loads' | head -1)"; RG="$(grep -A3 "$1" "$2" | grep -o 'Used [0-9]* registers' | head -1 | grep -o '[0-9]*')"; }
# sass_stat <dump> <function substring> [load mnemonic prefix]: sha16 / real instructions / shortest backward loop holding that load / all lines
sass_stat() { python3 - "$1" "$2" "${3:-LDL}" <<'PYEOF'
import sys,re,hashlib
out={};cur=None
for line in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*Function\s*:\s*(\S+)',line)
    if m: cur=m.group(1); out[cur]=[]; continue
    if cur is None: continue
    m=re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);\s*(/\*.*\*/)?\s*$',line)
    if m: out[cur].append((int(m.group(1),16),m.group(2).strip()))
k=[k for k in out if sys.argv[2] in k]
if len(k)!=1: print("CANNOT_LOCATE -1 -1 -1"); sys.exit(0)
I=out[k[0]]
real=sum(1 for _,s in I if not s.startswith('NOP'))
best=None
for a,s in I:
    m=re.match(r'(@!?P\d\s+)?BRA\s+(0x[0-9a-f]+)$',s)
    if not m: continue
    t=int(m.group(2),16)
    if t>=a: continue
    b=[x for x in I if t<=x[0]<=a]
    if any(x[1].startswith(sys.argv[3]) for x in b) and (best is None or len(b)<len(best)): best=b
print(hashlib.sha256('\n'.join(s for _,s in I).encode()).hexdigest()[:16], real, len(best) if best else -1, len(I))
PYEOF
}
# sass_fn <dump> <function substring> : that function's listing only
sass_fn() { python3 - "$1" "$2" <<'PYEOF'
import sys,re
cur=None; on=False
for line in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*Function\s*:\s*(\S+)',line)
    if m: on=(sys.argv[2] in m.group(1))
    if on: sys.stdout.write(line)
PYEOF
}
# sass_R <listing of kernel_qmrv_gpu>: the rows of a trip (from the WARPSYNC to the loop's back branch), counted directly
sass_R() { python3 - "$1" <<'PYEOF'
import sys,re,collections
I=[m.group(2).strip() for m in (re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);', l) for l in open(sys.argv[1],errors='replace')) if m]
ws=[i for i,s in enumerate(I) if s.startswith('WARPSYNC')]
if not ws: print("R: no WARPSYNC found"); sys.exit(0)
w=ws[-1]; e=[i for i,s in enumerate(I) if re.match(r'BRA',s) and w<i<w+220]
R=I[w+1:(max(e)+1 if e else w+1)]
c=collections.Counter(re.sub(r'^@!?P\d\s+','',s).split()[0].split('.')[0] for s in R)
alu=sum(n for k,n in c.items() if k not in ('IMAD','LDL','STL','BRA','BSSY','BSYNC'))
print("R: %d instructions, ALU %d, IMAD %d, LDL %d | %s" % (len(R),alu,c['IMAD'],c['LDL'],' '.join('%s %d'%(k,n) for k,n in sorted(c.items()))))
PYEOF
}
# sass_kinds <listing of one function>: what the kernel is made of (conditional BRA / BRA / BSSY / BSYNC / IMAD.MOV / SEL / predicated)
sass_kinds() { python3 - "$1" <<'PYEOF'
import sys,re
I=[m.group(2).strip() for m in (re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);', l) for l in open(sys.argv[1],errors='replace')) if m]
c=lambda p: sum(1 for s in I if re.match(p,s))
print("cond_BRA=%d BRA=%d BSSY=%d BSYNC=%d IMAD.MOV=%d SEL=%d predicated=%d LDL=%d STL=%d" % (c(r'@!?P\d\s+BRA'), c(r'(@!?P\d\s+)?BRA'), c(r'BSSY'), c(r'BSYNC'), c(r'(@!?P\d\s+)?IMAD\.MOV'), c(r'(@!?P\d\s+)?SEL'), c(r'@!?P\d'), c(r'(@!?P\d\s+)?LDL'), c(r'(@!?P\d\s+)?STL')))
PYEOF
}
# ruler <default listing> <variant listing> <442's N1_source.csv>: the instructions of a warp trip by kind, and the weight
#   (v2, 445)  ALU + MUL + 0.6 x IMAD arithmetic (negate, add, index) + 0.25 x register copies (IMAD.MOV) + 0.1 x branch / sync
#   against the default's. Twelve measured points (443's six, 444's FLAT, 445's five) are within 1.1 % of it; it was fitted to them. The default listing is 441's kernel: instruction k of it is row k of
#   the ncu table (808 of each). A variant's instruction that matches one of the default takes its count; an added one takes its
#   neighbour's (the previous instruction's; the next one's after a branch).
#   Good for LOCAL edits (443's variants: 74 .. 97 % matched, within 1 %). Under 70 % matched it gives no prediction.
ruler() { python3 - "$1" "$2" "$3" <<'PYEOF'
import sys,re,csv,difflib,collections
def lst(p): return [m.group(2).strip() for m in (re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);', l) for l in open(p,errors='replace')) if m]
def key(s):
    s=re.sub(r'\.reuse','',s); s=re.sub(r'\bU?R\d+\b','R',s); s=re.sub(r'\bP\d\b','P',s); s=re.sub(r'\bB\d\b','B',s)
    return re.sub(r'0x[0-9a-f]{3,}','ADDR',s) if re.match(r'(@!?P\s+)?(BRA|BSSY)',s) else s
def cls(s):
    b=re.sub(r'^@!?P\d\s+','',s); op=b.split()[0]
    if op.startswith('IMAD.MOV'): return 'IMA' if re.search(r',\s*-R\d+',b) else 'MOV'
    if op.startswith(('IMAD.WIDE','IMAD.HI')): return 'MUL'
    if op.startswith('IMAD'): return 'IMA'
    if op.startswith(('LD','ST','ATOM')): return 'MEM'
    if op.startswith(('BRA','BSSY','BSYNC','WARPSYNC','EXIT','NOP','RET','BREAK','BMOV','CALL')): return 'CTRL'
    return 'ALU'
ref=lst(sys.argv[1]); var=lst(sys.argv[2])
rows=list(csv.reader(open(sys.argv[3]))); h=rows[1]; I=h.index('Instructions Executed')
nc=[(r[1].strip(),int(r[I])) for r in rows[2:] if r and r[0].startswith('0x')]
if len(nc)!=len(ref): print("NA table_rows=%d listing=%d" % (len(nc),len(ref))); sys.exit(0)
trip=[f for s,f in nc if s.startswith('WARPSYNC')][0]; rf=[f/trip for s,f in nc]
def count(v):
    sm=difflib.SequenceMatcher(None,[key(s) for s in ref],[key(s) for s in v],autojunk=False); f=[None]*len(v); m=0
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag=='equal':
            for k in range(i2-i1): f[j1+k]=rf[i1+k]; m+=1
    nxt=[None]*len(v); last=None
    for j in range(len(v)-1,-1,-1):
        if f[j] is not None: last=f[j]
        nxt[j]=last
    prev=None
    for j in range(len(v)):
        if f[j] is None:
            pc=(cls(v[j-1])=='CTRL') if j>0 else True
            f[j]=nxt[j] if (pc or prev is None) and nxt[j] is not None else (prev if prev is not None else 0.0)
        prev=f[j]
    c=collections.Counter()
    for s,x in zip(v,f): c[cls(s)]+=x
    return c,m
w=lambda c: c['ALU']+c['MUL']+0.6*c['IMA']+0.25*c['MOV']+0.1*c['CTRL']
cr,_=count(ref); cv,m=count(var)
if m < 0.70*len(var): print("NA weak_alignment matched=%d/%d: the variant is not a local edit of the default (444's FLAT matched 478/752 and was misread as 1.01)" % (m,len(var))); sys.exit(0)
f=lambda c: "ALU=%.1f MUL=%.1f IMAD_arith=%.1f copies=%.1f CTRL=%.1f MEM=%.1f all=%.1f weight=%.1f" % (c['ALU'],c['MUL'],c['IMA'],c['MOV'],c['CTRL'],c['MEM'],sum(c.values()),w(c))
print("%.4f %s matched=%d/%d (default: %s)" % (w(cv)/w(cr),f(cv),m,len(var),f(cr)))
PYEOF
}
banner "Building"
if [[ "$SKIP_BUILD" == "1" ]]; then
  [[ -x "$CU_BIN" ]] && pass "existing_binary_used[$CU_BIN] (SKIP_BUILD=1)" || { fail "binaries_missing" "$CU_BIN absent and SKIP_BUILD=1"; summary_exit; }
else
  rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
  [[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
  L="$LOGDIR/05_nvcc_${REV}.log"
  for pair in 402:160 403:160 423:176 424:184 425:192; do IFS=: read -r LY want <<< "$pair"; ptx_stats "kernel_dfs_iter_gpu_maxd16ILi${LY}E" "$L"
    [[ "$FR" == "$want" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" && "${RG:-99}" -le 44 ]] && pass "S1_ptxas_L${LY}_frame${want}_spill0_regs${RG}" || fail "S1_ptxas_L${LY}" "frame=${FR}B regs=${RG} ${SP} (expected $want / 0 / <= 44)"; done
  ptx_stats "kernel_queue_gpu" "$L"
  [[ "$FR" == "192" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_queue_frame192_spill0_regs${RG}" || fail "S1_ptxas_queue" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"
  ptx_stats "kernel_qmrv_gpu" "$L"
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (441: 112 / 56)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_441s (sha $N_SHA, real $N_REAL: the production kernel)" || { fail "S9_qmrv_sass_differs_from_441" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427: stop"; summary_exit; }
for trip in "kernel_refill_gpu:1fa851e7544fbab9:S7_refill" "kernel_mrv_gpu:500eb8a37ec40f49:S7_mrv"; do IFS=: read -r fn want tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL)"; [[ "$N_SHA" == "$want" ]] && pass "${tag}_sass_is_426s (sha $N_SHA)" || info "${tag}_sass" "sha $N_SHA, recorded $want (not on the -g path)"; done
fi
if [[ "$SKIP_BUILD" != "1" && -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -3 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
else info "CB_codon_build" "skipped (rev386_validation_helpers.py is not in this directory, or SKIP_BUILD=1); the .py differs from 445Py in two tags and the binary name"; fi
power_of() { python3 - "$1" <<'PYEOF'
import sys
p=[]
for l in open(sys.argv[1]).read().split('\n')[1:]:
    c=l.split(',')
    try:
        if len(c)>=6 and float(c[5])>50: p.append((float(c[3]),float(c[1])))
    except ValueError: pass
if len(p)<4: print("0 0 0 0")
else:
    lo=sum(1 for w,_ in p if w<200); print("%.0f %d %.0f %d"%(sum(w for w,_ in p)/len(p), lo*5, sum(c for _,c in p)/len(p), len(p)*5))
PYEOF
}

[[ "$HARDFAIL" -gt 0 ]] && summary_exit
# ---------------------------------------------------------------------
# 2b. The variant builds (V)
# ---------------------------------------------------------------------
banner "Variant builds: $VARIANTS"
declare -A VREAL=() VREGS=() VLDL=()
for v in $VARIANTS; do
  [[ -n "${VFLAGS[$v]:-}" ]] || { fail "variant_known[$v]" "VARIANTS holds '$v'; known: posb slk ps"; summary_exit; }
  VB="${CU_BIN}_${v}"; VL="$LOGDIR/05_nvcc_${REV}_${v}.log"
  if [[ "$SKIP_BUILD" == "1" ]]; then
    [[ -x "$VB" ]] && pass "V_existing_binary_used[$VB] (SKIP_BUILD=1)" || { fail "V_binary_missing[$VB]" "absent and SKIP_BUILD=1"; summary_exit; }
  else
    rm -f "$VB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${VFLAGS[$v]} -o "$VB" "$CU_SRC" -lcuda > "$VL" 2>&1
    [[ -x "$VB" ]] || { fail "V_nvcc_build[$VB]" "$(grep -i error "$VL" | head -3)"; summary_exit; }
    ptx_stats "kernel_qmrv_gpu" "$VL"; VREGS[$v]="${RG:-?}"
    [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "V_build[$VB] ${VFLAGS[$v]} : frame ${FR} B, no spill, ${RG} registers (441: 112 / 56)" || { fail "V_ptxas[$v]" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line} (the local memory must stay 112 B, no spill)"; summary_exit; }
  fi
  "$CUOBJDUMP" -sass "./$VB" > "$LOGDIR/sass/${VB}.txt" 2>&1
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" "kernel_qmrv_gpu" LDL)"
  sass_fn "$LOGDIR/sass/${VB}.txt" "kernel_qmrv_gpu" > "$LOGDIR/sass/qmrv_${v}.txt"
  VREAL[$v]="$N_REAL"; VLDL[$v]="$(grep -c 'LDL' "$LOGDIR/sass/qmrv_${v}.txt" || true)"
  info "V_sass[$v]" "kernel_qmrv_gpu: $N_REAL real instructions (441: $QMRV_REAL_427), ${VLDL[$v]} LDL (441: 15), ${VREGS[$v]:-?} registers, sha $N_SHA"
  info "V_sass_kinds[$v]" "$(sass_kinds "$LOGDIR/sass/qmrv_${v}.txt") (the whole kernel, the fetch of a record included)"
  info "V_sass_R[$v]" "$(sass_R "$LOGDIR/sass/qmrv_${v}.txt") (R, counted directly; 441: 122 = ALU 95, IMAD 17, LDL 8, 2 branches: LOP3 36, SHF 32, FLO 8, POPC 8, IMNMX 8)"
  # every other kernel of the binary is untouched: the queue kernel's SASS again
  read -r Q_SHA Q_REAL Q_L Q_T <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" "kernel_queue_gpu" LDL.64)"
  [[ "$SASS_CHECK" != "1" ]] || [[ "$Q_SHA" == "66d7b91957692186" ]] && pass "V_other_kernels_untouched[$v] (kernel_queue_gpu sha $Q_SHA)" || fail "V_other_kernels_untouched[$v]" "kernel_queue_gpu sha $Q_SHA, recorded 66d7b91957692186"
done
sass_fn "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" > "$LOGDIR/sass/qmrv_default.txt"
info "V_sass_kinds[default]" "$(sass_kinds "$LOGDIR/sass/qmrv_default.txt")"
banner "RS: rowscan with -DQMRV_POSB=1 (CPU): is every record's row table what the two diagonal masks give?"
GCC="${GCC:-gcc}"; CPU_POSB="${REV}_cpu_posb"
if [[ "$SKIP_BUILD" != "1" || ! -x "$CPU_POSB" ]]; then rm -f "$CPU_POSB"; "$GCC" -O2 -x c -DQMRV_POSB=1 -o "$CPU_POSB" "$CU_SRC" -lm > "$LOGDIR/07_gcc_posb.log" 2>&1; fi
if [[ -x "$CPU_POSB" ]]; then pass "RS_gcc_build[$CPU_POSB]"; else fail "RS_gcc_build" "$(grep -i error "$LOGDIR/07_gcc_posb.log" | head -3)"; summary_exit; fi
rowscan_one() { # N INPUT HARD(1/0)
  local n="$1" in="$2" lg="$LOGDIR/rowscan_N$1.log"
  NQ_LOGIC=rowscan "./$CPU_POSB" "$n" "$in" /dev/null > "$lg" 2>&1; local rc=$?
  local ln; ln="$(grep -m1 '^\[rowscan-done\]' "$lg")"
  if [[ "$rc" == "0" && "$ln" == *"table_ne_masks=0 verdict=OK"* ]]; then pass "RS_N${n}_table_is_the_masks ($(echo "$ln" | grep -o 'records=[0-9]*') $(echo "$ln" | grep -o 'max_rows=[0-9]*') table_ne_masks=0; $(basename "$in"))"
  else fail "RS_N${n}_table_is_the_masks" "rc=$rc ${ln:-$(tail -1 "$lg" | cut -c1-160)}"; fi
}
rowscan_one 21 "$INP21"
[[ -n "$INP22" ]] && rowscan_one 22 "$INP22" || info "RS_N22" "the N=22 input was not located: not scanned"
if [[ "$SCAN_BIG" == "1" ]]; then
  for pair in "23:constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" "24:constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" "25:constellations_N25_*sched394f.bin"; do
    IFS=: read -r BN BG <<< "$pair"; BI="$(locate "$BG")"
    if [[ -n "$BI" && -s "$BI" ]]; then rowscan_one "$BN" "$BI"; else info "RS_N${BN}" "input not found here or under $SEARCH_ROOT: not scanned (needed before posb runs at N=$BN)"; fi
  done
fi
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
banner "The ruler (v2): a warp trip by kind, and the predicted weight against the default"
[[ -n "$N1CSV" && -s "$N1CSV" ]] || N1CSV="$(find "$PWD" "$SEARCH_ROOT" -path '*442_validate_*' -name N1_source.csv 2>/dev/null | head -1)"
if [[ -n "$N1CSV" && -s "$N1CSV" ]]; then
  info "ruler_table" "$N1CSV"
  for v in $VARIANTS; do
    RL="$(ruler "$LOGDIR/sass/qmrv_default.txt" "$LOGDIR/sass/qmrv_${v}.txt" "$N1CSV" 2>&1 | tail -1)"
    if [[ "$RL" =~ ^[0-9]+\.[0-9]+\  ]]; then VPRED[$v]="${RL%% *}"; info "RULER[$v] ${VFLAGS[$v]}" "predicted ${VPRED[$v]} x the default | ${RL#* }"
    else info "RULER[$v]" "no prediction ($RL)"; fi
  done
else info "ruler_table" "442's ncu table (442_validate_*/ncu/N1_source.csv) was not found here or under $SEARCH_ROOT: no prediction; the hand-made bands are used. Give it with N1CSV=<path>"; fi
echo "ruler" > "$LOGDIR/8_ruler_done.txt"
[[ "$GPU" == "1" ]] || { info "GPU=0" "built and counted only: no GPU cell"; summary_exit; }
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
# ---------------------------------------------------------------------
# 3. Cells (direct runs, NQ_LOGIC=qmrv, 64 x 1120)
# ---------------------------------------------------------------------
printf 'cell\tN\tbinary\tshape\trecords\tkernel_ms\ttotal_sum\tresults_sha\twall_s\tstart\n' > "$TSV"
gpu_empty() { local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "$1_gpu_empty_before" "compute process(es) present: $apps"; return 1; }; }
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
run_cell() { # TAG N INPUT EXPECT('' = none) BLOCK MB TIMEOUT [BINARY]
  local tag="$1" n="$2" in="$3" exp="$4" bk="$5" mb="$6" to="$7" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin" bin="${8:-$CU_BIN}"
  C_MS=""; C_TOT=""; gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start t0; start="$(date -Is)"; t0=$(date +%s)
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK="$bk" NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$to" "./$bin" "$n" "$in" "$out" $exp > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot recs pw lo mhz secs wall=$(( $(date +%s) - t0 ))
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; recs="$(field "$lg" records)"
  read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  C_SHA="$(sha256sum "$out" 2>/dev/null | cut -c1-16)"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "$bin" "${bk}x${mb}" "${recs:-?}" "${kms:-?}" "${tot:-?}" "$C_SHA" "$wall" "$start" >> "$TSV"
  rm -f "$out"
  if [[ "$rc" == "0" && -n "$kms" && -n "$tot" ]] && grep -q "\[gpu-config\] BLOCK=${bk} MAX_BLOCKS=${mb} " "$lg" && grep -q "claims=$(( ${recs:-0} + bk * mb )) " "$lg" && { [[ -z "$exp" ]] || { [[ "$tot" == "$exp" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg"; }; }; then
    pass "${tag} [N=$n, ${bk}x${mb}, ${recs} records] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot$([[ -n "$exp" ]] && echo " MATCH") | ${pw} W mean, SM ${mhz} MHz"; C_MS="$kms"; C_TOT="$tot"
  else fail "${tag}" "rc=$rc total_sum=${tot:-?} expected ${exp:-any} ($(tail -1 "$lg" | cut -c1-160))"; return 1; fi
}
banner "GPU: A21 (production, ${BK}x${MB}, all of N=21)"
run_cell A21 21 "$INP21" "${ORACLE[21]}" "$BK" "$MB" 20m || summary_exit
[[ "$C_SHA" == "${BINSHA[21]}" ]] && pass "A21_results_sha_is_productions (${C_SHA:0:8})" || { fail "A21_results_sha" "$C_SHA, production's is ${BINSHA[21]}"; summary_exit; }
grep -m1 '\[gpu-logic\]' "$LOGDIR/cell_A21.log" | grep -q 'qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 qmrv_runpop=0 qmrv_flat=0 qmrv_low=0 qmrv_mulpos=0 qmrv_mult=0 qmrv_posb=0 qmrv_slk=0' && pass "A21_ran_the_default (qmrv_posb=0 qmrv_slk=0)" || { fail "A21_ran_the_default" "the log's [gpu-logic] line does not end in qmrv_mult=0 qmrv_posb=0 qmrv_slk=0"; summary_exit; }
A_MS="$C_MS"; RA="$(ratio "$C_MS" "${PROD[21]}")"
if band "$RA" 0.97 1.03; then pass "A21_within_3pct_of_441 ($RA x ${PROD[21]} ms)"; else info "A21_not_within_3pct_of_441" "$RA: the machine is not in its usual state (the profile is still valid as a profile)"; fi

declare -A CMS=()
for v in $VARIANTS; do
  T="${VCELL[$v]}"; banner "GPU: $T (${VFLAGS[$v]}, ${BK}x${MB}, all of N=21)"
  run_cell "$T" 21 "$INP21" "${ORACLE[21]}" "$BK" "$MB" 20m "${CU_BIN}_${v}" || summary_exit
  [[ "$C_SHA" == "${BINSHA[21]}" ]] && pass "${T}_results_sha_is_productions (${C_SHA:0:8}: every thread's sum of record results is 441's)" || { fail "${T}_results_sha" "$C_SHA, production's is ${BINSHA[21]}"; summary_exit; }
  GL="$(grep -m1 '\[gpu-logic\]' "$LOGDIR/cell_${T}.log")"
  [[ "$GL" == *"${VSW1[$v]}"* && "$GL" == *"${VSW2[$v]}"* && "$GL " == *"${VSW3[$v]} "* && "$GL" == *"qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1"* ]] && pass "${T}_ran_the_variant (${VSW1[$v]}${VSW2[$v]}${VSW3[$v]})" || { fail "${T}_ran_the_variant" "the log's [gpu-logic] line does not say ${VSW1[$v]}${VSW2[$v]}${VSW3[$v]}"; summary_exit; }
  CMS[$v]="$C_MS"
done
banner "GPU: A21b (the default build once more)"
if run_cell A21b 21 "$INP21" "${ORACLE[21]}" "$BK" "$MB" 20m; then info "A21b_over_A21" "$(ratio "$C_MS" "$A_MS") (two runs of the same binary)"; fi

banner "Ratios against A21 ($A_MS ms)"
BEST=""; BEST_R="9"
for v in $VARIANTS; do
  T="${VCELL[$v]}"; R="$(ratio "${CMS[$v]}" "$A_MS")"; P="${VP[$v]}"
  if [[ -n "${VPRED[$v]:-}" ]]; then
    D="$(awk -v r="$R" -v p="${VPRED[$v]}" 'BEGIN{d=r-p; if (d<0) d=-d; printf "%.4f", d}')"
    if band "$D" 0 0.015; then pass "${P}_${T}_over_A21_within_0.015_of_the_ruler ($R measured, ${VPRED[$v]} predicted; ${CMS[$v]} ms; ${VREAL[$v]:-?} instructions, ${VREGS[$v]:-?} registers)"
    elif band "$D" 0.025 9; then fail "${P}_REFUTED_${T}_over_A21" "$R measured, ${VPRED[$v]} predicted by the ruler: off by $D (refuted at 0.025 or more; ${CMS[$v]} ms; ${VREAL[$v]:-?} instructions)"
    else info "${P}_outside_statement" "$T / A21 = $R, the ruler said ${VPRED[$v]} (off by $D; ${CMS[$v]} ms; ${VREAL[$v]:-?} instructions, ${VREGS[$v]:-?} registers)"; fi
  elif band "$R" "${VLO[$v]}" "${VHI[$v]}"; then pass "${P}_${T}_over_A21_in_${VLO[$v]}_${VHI[$v]} ($R; ${CMS[$v]} ms; ${VREAL[$v]:-?} instructions, ${VREGS[$v]:-?} registers; hand-made band)"
  elif awk -v r="$R" -v lo="${VLO[$v]}" -v hi="${VHI[$v]}" 'BEGIN{exit !(r <= lo - 0.02 || r >= hi + 0.02)}'; then fail "${P}_REFUTED_${T}_over_A21" "$R (stated ${VLO[$v]} .. ${VHI[$v]} by hand, refuted when off by 0.02 or more; ${CMS[$v]} ms; ${VREAL[$v]:-?} instructions)"
  else info "${P}_outside_statement" "$T / A21 = $R (stated ${VLO[$v]} .. ${VHI[$v]} by hand; ${CMS[$v]} ms; ${VREAL[$v]:-?} instructions, ${VREGS[$v]:-?} registers)"; fi
  awk -v a="$R" -v b="$BEST_R" 'BEGIN{exit !(a<b)}' && { BEST="$v"; BEST_R="$R"; }
done
info "fastest_variant" "${VCELL[$BEST]} (${VFLAGS[$BEST]}): $BEST_R x A21"
banner "GPU: ${VCELL[$BEST]}b (the fastest variant once more)"
if run_cell "${VCELL[$BEST]}b" 21 "$INP21" "${ORACLE[21]}" "$BK" "$MB" 20m "${CU_BIN}_${BEST}"; then info "${VCELL[$BEST]}b_over_A21" "$(ratio "$C_MS" "$A_MS") (the first run: $BEST_R)"; fi
ADOPTED=0; R22="-"
if band "$BEST_R" 0 "$ADOPT"; then
  pass "N21_fastest_variant_le_${ADOPT}_x_A21 (${VCELL[$BEST]}: $BEST_R)"
  if [[ "$B22" == "1" && -n "$INP22" ]]; then
    banner "GPU: N22 (${VFLAGS[$BEST]}, ${BK}x${MB}, all of N=22; 441: ${PROD[22]} ms)"
    if run_cell N22 22 "$INP22" "${ORACLE[22]}" "$BK" "$MB" 30m "${CU_BIN}_${BEST}"; then
      R22="$(ratio "$C_MS" "${PROD[22]}")"
      if band "$R22" 0 "$ADOPT"; then pass "N22_le_${ADOPT}_x_441 ($R22 x ${PROD[22]} ms)"; ADOPTED=1; else info "N22_not_le_${ADOPT}_x_441" "$R22 x ${PROD[22]} ms"; fi
    fi
  else info "N22" "left out (B22=$B22, N=22 input: ${INP22:-not found}): the adoption rule needs it -- run it with B22=1"; fi
else info "N21_no_variant_le_${ADOPT}_x_A21" "fastest: ${VCELL[$BEST]} at $BEST_R"; fi
if [[ "$ADOPTED" == "1" ]]; then info "ADOPTION_RULE_MET" "${VFLAGS[$BEST]}: N=21 $BEST_R x A21, N=22 $R22 x 441 -> 447 makes it the default and runs -g 21 23"
else info "ADOPTION_RULE_NOT_MET" "production stays 441 (fastest at N=21: ${VCELL[$BEST]} $BEST_R)"; fi
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
