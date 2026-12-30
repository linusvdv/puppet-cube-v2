# edge_coverage

GPU prototype that measures the **edge state distribution after 31-move
walks** from the solved cube to one fixed corner state **X** (the task
description: `../edge_coverage_job.md`). It is statistics only: it does not
connect to the exact solver during sampling and does not try to cover all
edge states. Rarely hit states are the candidates for hard positions - a
missing bit proves nothing, but the skew of the distribution vs. the
uniform baseline says how concentrated the 31-path mass is.

## What it does

- Runs `k` random walks of **exactly 31 moves** from solved, conditioned to
  end at X = (corner_slot, corner_sym) at corner distance 27
  (31 = 27 corner moves + 4 slack; the slack `s` starts at 4 and each move
  costs `1 + dist[u] - dist[v]`).
- Each walk samples **paths uniformly**: a move is picked with probability
  proportional to the number of ways to finish (`C[u][t]`, the forward
  filtering / backward sampling construction - choosing uniformly among
  moves would NOT sample paths uniformly). "Path" = any legal 31-move
  sequence, including redundant ones, no duplicate-move filtering.
- The end edge state (piece -> slot permutation + orientation markers) is
  encoded into a dense id in `[0, N)` with
  `N = 12! * 2^12 / 4 = 490,497,638,400` (the dropped factor 4 = the last
  edge orientation, implied by the even marker sum, and the edge
  permutation parity, which always equals the corner parity of X).
- The lowest `1/region_div` of the index range is stored as a **bitmap**
  (1/8 default = 7.14 GiB in VRAM); a sample with `idx < M` sets its bit.
- When a walk passes X **before** the final move (possible from move 27
  on), the current edge state is already a valid `<= 31`-move witness and
  gets marked for free (default on, `--no_early_marks` to disable). These
  early marks set bits but are counted separately (`early_marks`); the
  `hits`/`region`/`distinct` Poisson diagnostics stay end-of-walk only.
- Checkpoints (k = 1, 2, 4, ... x 10^6) print: k, hits, distinct bits,
  the uniform expectation for distinct, samples per eighth of the full
  index range, walks/s, the violation counters (all must stay 0) and the
  early-mark count.

For uniform edges, `hits ~ k/8` and `distinct ~ M * (1 - exp(-hits/M))`.
Measured on the default X: the hit rate is ~0.956 and distinct runs ~2%
below the uniform expectation at k = 5*10^8 - the distribution is real and
skewed (see the run log below).

## The default X

`X = (slot 1922819, sym 0)`: among the 33 origin depth-31 positions of the
`-m 27` marathon (`analysis/results/depth31.log_depth31_neighbors.json`)
four corner slots appear 3x each (the mode; no single slot outweighs the
others); the default is the smallest of them with sym 0 (all syms of a slot
are equivalent - the C values are literally identical across the 6 syms).
1922819 is also the corner slot of the showcase hardest position
(`web/hardest.json`, run_offset 6023). `--check_x` verifies a slot/sym
before a run; all 48 corner slots at distance 27 have all 6 syms live.

## Build & run

```bash
cmake -B build_edge -S edge_coverage && cmake --build build_edge -j
./build_edge/bin/edge_cov --k 20000000000          # the full run, ~2.5 min
./build_edge/bin/edge_cov --check_x                # the per-sym X diagnostic
./build_edge/bin/edge_cov --self_test              # the small case validation
```

Options (see `-h`): `--k --seed --x_slot --x_sym --walk_len --s_max
--region_div --sampling alias|fused|rows|naive --interleave 1|2|4|8
--row_bits 16|32 --no_early_marks --permute_index --filter_dup
--checkpoint_base --sync_period --solve_tail --out
--solve_bitmap <file> --n --skip --dump_walks <n> <file> --dump_bitmap <file>
--dump_descent <file> --prep_cache <file|none> --root_path -l`.
Unknown options pass through to the solver's Settings (they configure the
tail solve: `--tb_depth`, `--tt_size`, `-t`, ...).

## The four sampling modes

The alias and fused modes run in the **renumbered usable-combo space**:
a 31-move walk can only ever visit corner states with
`dist(solved,v) + dist(v,X) <= 31` — 137,536 of the 11.5M combos
(1.2%), 198,193 of the 57.7M (combo, slack) rows (0.34%). Their tables
are built over contiguous new ids and are therefore **~56 MiB total
instead of ~5 GiB — L2-resident** (the live subset is ~23 MiB, under
the 4070's 32 MB L2). The renumbering is pure relabeling: checkpoint
counts are bit-identical to the pre-renumbering binaries (validated
over 4e9 walks in both modes).

### The duplicate-rotation filtered measure (`--filter_dup`, alias mode)

Samples uniformly from the paths with **no adjacent
DuplicateRotations pair** (the "clean" measure) instead of all paths.
Rationale (measured, Dec 2026): 95.4% of the unfiltered walks contain
such a pair (mean 2.74/walk — same-axis commuting reorderings like
R L' <-> L' R and slice compositions like R M' = L), and the inflation
concentrates on "free" end states — states seen 2x+ in a 20M-walk dump
are ~99.8% duplicate-inflated. The clean measure reallocates mass
monotonically toward deep states (per-depth clean fractions 0% d27,
0.27% d28, 3.6% d29, 8.9% d30 → mass multipliers 0.06x / 0.78x /
**1.90x at d30**, the bulk of the coverage tail) - flatter coverage
per walk, fewer walks for the same tail coverage (the d30/d31 states
are the unhit ones at high k).

Implementation: the DP tracks the LAST move —
`F[v][s][L] = # clean paths whose first move is not a dup pair with L`
(L = 18: the walk start, no restriction) over the usable combos only
(~99 MB doubles — cheaper than the unfiltered DP). The row weights
`w[rot] = F[u][t][rot]` do not depend on L, so one weight vector per
(v, s) serves all 19 masked cum-rows (`rows16_f`, new space, 446 MB).
The kernel carries ONE extra byte (`last`) and reads the pre-masked
alias row `[(combo,s,last)]` — **no dup logic on device, and the walk
can never enter a zero-total row** (it only steps into rows whose F was
a positive sampled weight). The exact sampler cannot get stuck; states
whose 31-paths are all dirty (the shallow classes) simply never get
witnessed and end up as solvable unhit candidates instead.

**The level-2 rule (Dec 2026)**: the clean measure additionally excludes
the self-pair `(m,m)` — m an unprimed FACE move — whenever the equivalent
`(m',m')` is legal from where the pair starts (only one of 2xR / 2xR'
counts; the two sequences have the same net effect since quarter turns
have order 4; the slices M/E/S already kill `(m,m)` via the dup table).
Implemented as a per-combo kill bit folded into the same row masks — the
kernel is UNCHANGED. Measured exactly on the 48 distance-27 slots
(`statistics/corner27_paths.cpp`): the "extra-clean" universe is 31.2%
of the clean paths (1.42% of all paths vs 4.56%), i.e. the clean measure
still triple-counts 180-degree turns. Validated: the filtered self test
enumerates 92 extra-clean walks of length 5 to X' (was 107) and the DP
matches; `F[solved][s_max]` reproduces the exact integers (e.g. slot
1922819: 552,986,430,112,808). CAVEAT: unlike the dup table this rule is
NOT a proven witness scheme — a run like R,R,R dies without a clean
same-length replacement (R'R'R contains the inverse pair), so the unhit
floor may grow beyond the shallow all-dirty classes; watch the unhit
trajectory on a known slot (1922808/1922819 reached 0 unhit under the
old measure) before committing campaign runs.

Costs: the alias rows grow 19x (~891 MB device) and leave L2 —
measured **8.2-9.1e8 walks/s** on the 4070 (1.6-1.8x slower than the
unfiltered 1.5e9; the A100's 2 TB/s HBM should suffer less). The
`fused`/`rows`/`naive` modes stay unfiltered. The prep cache version
bumped to 3 (old caches regenerate in ~3 s).

**Local A/B (k=1e12, region 1/8, equal seed, 4070)**: unhit
11.12e9 filtered vs 21.90e9 unfiltered — **half the unhit at equal
k** (λ≈2, the mid-tail; the extreme tail gains more, see the depth
probe). The filtered run's distinct sits 5.1% below the uniform
expectation where the unfiltered one sits 25.0% below — the measure
is dramatically flatter.

Validation: the self test enumerates all CLEAN paths of the small case
exactly (107 of 373) and checks `F[solved][2] == 107` + the sampled
distribution (all buckets < 1 sigma); at production scale
`F[solved][4]/C[solved][4] = 4.563%` matches the empirically measured
clean rate (4.65% over 20M dumped walks); a 20M filtered dump has 0
dup-pair walks, 0 bad ends; run-twice determinism incl. the cache
round-trip; and the end-state depth profile of a fresh filtered dump
(d29 36.8%, d30 60.8%) reproduces the depth probe's clean-measure
column (36.7% / 62.3%).

- **alias** (default): Walker alias sampling - the rows16 weights
  repackaged on device at startup (~0.016 s) into ONE 4-byte entry per
  rotation `{threshold u16 | alias u8}` (plus a per-combo successor
  table `[combo][rot] -> {combo', dist', legal}`, 9 MiB). A move is:
  draw column c from the draw's high bits, load the entry AND the
  successor of column c IN PARALLEL (both addresses known before the
  compare), accept c iff the draw's low 16 bits < threshold, else use
  the alias. **No scan, no cumulative chain** - the old modes' per-move
  serial load->compare->branch scan over 18 cums (which also touched
  new cache sectors as it deepened) is gone. Tables: 56 MiB total.
  Measured **~1.5*10^9 walks/s** on an RTX 4070 = **9.9x** the original
  rows16 rate. The distribution is exact to ~1e-5 (the integer Vose
  construction over the same u16 weights - BELOW the u16 quantization
  rows16 already carries), but walks are NOT bit-identical to the old
  modes (different selection rule, same distribution - validated by
  the self test's exact enumeration and 4e9-walk statistical
  equivalence runs vs fused at seeds 0 and 7: all buckets within
  1.6 sigma).
- **fused**: the rows16 rows repackaged into 108-byte rows interleaving
  each rotation's cumulative weight with its packed successor - one row
  read per move serves sampling AND successor AND slack update
  (~5.6*10^8 walks/s). The bit-identical fast mode: same cums, same
  rng, same selection rule as rows - use it to reproduce old runs
  exactly.
- **rows**: the per-(corner state, slack) cumulative u16 rows + the
  corner transition tables (~3.1*10^8 walks/s, interleave 4). The
  raw-combo-space fallback (its tables are NOT renumbered - it needs
  the full 1.93 GiB rows16 + 176 MiB corner tables on device). fp32
  rows via `--row_bits 32`.
- **naive**: the doc's walk verbatim (C float + dist + 18 weight lookups
  per move). ~23x slower than alias, kept as the independent
  cross-check.

`--interleave <1|2|4|8>` (default 4, 8 only with alias): walks processed
simultaneously per thread. Every walk stays a pure function of (seed,
walk index) - the interleave only changes which thread runs it, so the
counters are bit-identical at any setting. It overlaps the per-walk
dependent load chains, which matters because the kernel is
memory-LATENCY bound. alias wants interleave 4 (~100 registers -> 2
blocks/SM = 16 warps x 4 chains); fused wants 4 as well (its interleave
2 hits a pathological spot and is ~3.5x slower); alias interleave 8 (172
registers -> 8 warps) is slightly worse than 4.

Device memory (region 1/8, alias): 7.14 GiB bitmap + 56 MiB tables
(+ ~2.2 GiB transient during the on-device generation, freed before
the bitmap is allocated) ~ 7.2 GiB steady - **fits a 12 GB card at
region 1/8** and an 80 GB A100 even at region 1 (the full 57 GiB
bitmap). Host prep (BFS + DP + rows + the renumbering BFS, ~3 s, the
tables cached in `cache/` keyed by X/s_max/mode; the renumbering is
NOT cached - a 0.24 s BFS rebuilt on every load): ~2.5 GB.

## Performance (the Dec 2026 rewrite)

The original kernel ran at ~1.5*10^8 walks/s on a 4070 and ~2*10^8 per
A100 - at the SAME moves/clk/SM on both despite the A100's 4x bandwidth,
i.e. latency/issue bound, not bandwidth bound. Five fixes:

1. **The tiny tables moved from constant to shared memory.** The 12
   per-move em updates read `c_em[e[i]]` with per-thread divergent
   addresses - constant-cache reads replay once per unique address in a
   warp, and that serialization was THE per-SM bottleneck (1.55x alone on
   the 4070). A 732-byte shared copy at block start removes it entirely.
2. **Walk interleaving** (`--interleave`, default 4): each thread runs 4
   walks of its grid-stride share step-locked, so their dependent load
   chains overlap - the memory system sees 4 outstanding reads per warp
   instead of 1.
3. **The fused rows**: the successor transition and its distance folded
   into the sampling row - one row read per move instead of
   row -> conj -> slot_move -> sym_change -> dist. 3.6x total. BUT the
   SASS showed the 18-cum scan is a SERIAL load->compare->branch chain
   with early exit that touches new cache sectors as it deepens - the
   scan, not the memory round trip, remained the per-move cost.
4. **The alias mode**: Walker alias sampling replaces the whole scan
   with one 4-byte entry read + one compare; the successor of the drawn
   column loads in PARALLEL with the entry (both addresses known before
   the compare). 6.4x total.
5. **The usable-state renumbering**: a 31-move walk can only visit
   corner states with `dist(solved,v) + dist(v,X) <= 31` - 137,536 of
   the 11.5M combos. The alias/fused tables are indexed by contiguous
   new ids over that subset: 56 MiB instead of 4.75 GiB, and the LIVE
   subset (~23 MiB) fits the 4070's L2 - the DRAM latency story is
   simply gone. 9.9x total. The renumbering is pure relabeling:
   bit-identical checkpoint counts (validated over 4e9 walks in both
   alias and fused mode).

Measured (RTX 4070, region 1/16, steady-state segment rate):

| configuration                       | walks/s       | vs old |
|-------------------------------------|---------------|--------|
| old binary (rows16, constant em)    | 1.49 * 10^8   | 1.0x   |
| rows16 + shared tables              | 2.30 * 10^8   | 1.55x  |
| rows16 + interleave 4               | 3.46 * 10^8   | 2.3x   |
| fused + interleave 4                | 5.3 * 10^8    | 3.6x   |
| alias + interleave 4                | 9.5 * 10^8    | 6.4x   |
| **+ renumbered tables (default)**   | **1.47 * 10^9** | **9.9x** |

The alias kernel's per-move critical path is a single L2-resident load
pair; the 4070 runs it at ~0.36 moves/clk/SM. The A100 has 2.3x the
SMs at ~half the clock, 4x the bandwidth and a 40 MB L2 that also
swallows the live table set - expect roughly 1.8-3*10^9 walks/s per
A100. Confirm with a 1e10-walk A/B (`--k 10000000000`, alias vs fused)
before a big job; the counts differ (alias is not walk-identical) but
the region buckets should agree within ~2 sigma.

The alias construction detail that matters: the integer Vose fill must
set the acceptance threshold from the CURRENT height when an overfull
donor drops below capacity and is re-queued as a consumer (a stale
threshold double counts its window - the self test catches this at 33
sigma, which is exactly what it is for).

## The auto-finish tail (`--solve_tail`, the single-executable mode)

`--sync_period <s>` (default 300) restructures the sampling loop: the
multi-gpu bitmaps MERGE and the unhit count is checked every ~s seconds of
walking (the segment size follows the measured rate; the geometric
doubling checkpoints stay in the log while they are denser than the
period). With `--solve_tail <n>`, the run STOPS at the first sync where
the unhit count drops to <= n, collects the unhit idxs from the merged
bitmap (a device-side scan), frees the gpu, and solves them EXACTLY
in-process - edge_cov links the full solver, so the whole close-a-slot
workflow is one executable and **no bitmap file is written** (pass
`--dump_bitmap` only when you want the cross-validation artifact).

- **Direct runs** (X at corner distance 27): the unhit are X-slot states,
  solved as-is.
- **Hub runs** (X at distance < 27, e.g. the 26-hubs with `--walk_len 30`):
  every unhit hub state is derived through each legal corner path of
  length <= 31-walk_len to the distance-27 targets (the edge_search
  `--hub` machinery, ported into `src/solve_tail.cpp`) and the candidates
  are solved, deduped by (target, idx). The candidate set is a SUPERSET of
  edge_search's bitmap-filtered set (extra solves are cheaper at tail
  scale than keeping the bitmap alive) - complete for the proof.
- **`--solve_tail_self`** (hub runs): solve the unhit at X ITSELF instead
  of deriving - this PROVES X's own corner state (every compatible state
  is then witnessed <= walk_len or solved exactly; a depth-32 anywhere
  would surface here). Closure semantics: a solved unhit state with depth
  d' closes the images at corner states within L <= 31-d' moves of X
  (image = path + solution, length L + d'); the report prints the d27
  combos per level around X and up to which level the images are closed -
  the L > 31-d' targets keep those images open (the default derivation is
  the complete variant for them). The solved depths also diagnose the
  floor's true composition. The offline `--solve_bitmap` path accepts the
  flag too (with `--n` capping, the report says SUBSET - the "slot is
  closed" claim needs ALL the unhit, which the in-run trigger guarantees).
- The unhit count hitting 0 stops the run early too ("FULL COVERAGE", no
  solves needed). Every sync prints a full `checkpoint:` line (with the
  `unhit` count appended - the floor watch reads it directly); with the
  unhit still ABOVE the threshold the run simply keeps walking (the
  trigger is `unhit <= n`, never "solve everything remaining"), and if k
  is exhausted first the run exits cleanly with the exact remaining
  count in a warning (the floor diagnosis: raise --k or the count has
  saturated).
- `--out <file>` appends the per-position results (the same line format
  as edge_search) + a depth histogram; the solver profile comes from the
  passthrough options (`--tt_size` defaults to 2000, the deep-solve
  profile).
- `--solve_bitmap <file> [--n <count>] [--skip <count>]` runs the SAME
  tail machinery OFFLINE on an existing bitmap (no walking) - the local
  validation vehicle and the resume tool.
- Timing note: WHICH sync point triggers is timing-dependent (the segment
  boundaries follow the measured rate), so the exact set of solved-vs-
  witnessed stragglers varies run to run - the union is a valid proof
  either way (same class as the gpu work-splitting noise).

Validated: the final counters at fixed k are bit-identical to the
pre-change binary (the walks are index-pure; only the checkpoint cadence
changed); `--solve_bitmap` reproduces edge_search's ground truths exactly
(the 1922819 100runs bitmap's first unhit: idx 409025 depth 30 / idx
441545 depth 31; the 26-hub test bitmap's derived targets 1922808,4 and
1922809,0 with identical solutions).


Each walk is a pure function of `(seed, walk index)`: a SplitMix64 stream
seeded per walk index, exactly one draw per move. Checkpoints launch
exact-k kernels; all counters are order-independent (bit sets and sums).
The same seed reproduces the checkpoint counters bit-exactly across runs,
thread counts and gpus. `--permute_index` applies
`idx' = idx * 15485863 % N` (a bijection - 15485863 is prime and coprime
with N) before the region test, decorrelating the stored region from the
index structure (piece 0's slot dominates the leading Lehmer digits).

## Validation (doc section 7)

1. **All walks end in X**: kernel-side counter (`bad_end`), 0 in every run.
2. **Edge permutation parity == parity(X)**: kernel-side counter
   (`bad_parity`) using the Lehmer digit sum parity, 0 in every run.
3. **em vs. the solver**: `tools/check_vs_solver.py` replays dumped walks
   through `puppetpy.state_after_moves` and compares the corner state, the
   edges (decoded from the solver's pair cfgs), the encoded id and the
   parity - 0 mismatches over 20k-walk dumps of all modes (incl. fused),
   and the
   27-move descent path ends at X.
4. **Small case vs. full enumeration**: `--self_test` picks X' at corner
   distance 3 with slack 2 (5-move walks), enumerates ALL 373 paths on the
   cpu (76 distinct end states), checks the integer identity
   `C[solved][2] == #paths` exactly, then samples 2*10^6 walks through the
   same gpu code and compares the distributions bucketed by exact path
   count - all buckets within 1.6 sigma, 0 foreign states. Passes in all
   four modes (`--sampling <mode> --self_test`; the early marks are
   forced off there - the exact gate is about end states).
5. **Same seed -> same counts**: run twice, diff the checkpoint lines
   (the counts are identical; only wall-clock rates differ).
6. **The renumbering is pure relabeling**: full checkpoint-line diffs
   vs the pre-renumbering binary over 4e9 walks, seed 0, in both alias
   and fused mode - bit-identical (the walk state's id changes, the
   sampled walks do not).
7. **Early marks leave the diagnostics untouched**: end-of-walk `hits`
   bit-exact vs `--no_early_marks` at k=4e9 (the marks only add bitmap
   bits, +49,221 distinct); the self test runs with marks off since its
   exact gate is about end states. Prep-side: the u16 quantization
   drops no positive weight (zero-rounded moves counted, measured 0).

## Multi-GPU

`--devices <n>` (default 0 = all gpus). Each gpu gets its own copy of the
read-only tables and its own bitmap; every checkpoint segment is split
into contiguous walk-index chunks, one per device. The counters sum and
the bitmaps merge into device 0 (chunkwise `cudaMemcpyPeer` + an OR kernel
that counts the newly covered bits), so `distinct` stays exact at every
checkpoint and **the checkpoint values are bit-identical to a single-gpu
run with the same seed and k**. A final cross check popcounts every
device's bitmap against its incremental counter and the merged bitmap
against the last reported distinct.

- Near-linear speedup expected (~3.7-4x on 4 gpus; the merge costs ~1-2 s
  per checkpoint through the host, less with p2p).
- **Merge correctness is guarded**: every run ends with a merge self test
  (the chunked OR path applied to device 0's own bitmap must flip 0 bits)
  plus per-device popcount vs counter checks. A wrong destination offset
  in the merge once silently inflated the multi-gpu `distinct` (hits and
  region were always correct) - caught by diffing checkpoint values
  against a single-gpu run, which is the recommended smoke test:
  `--k 200000000 --devices 1` vs `--devices 4` must give IDENTICAL
  hits/distinct/region at every checkpoint.
- With multiple gpus raise `--checkpoint_base` (e.g. 1e9) - the early
  doubling checkpoints are otherwise merge-dominated.
- Per gpu memory: ~56 MiB tables + the bitmap (7.14 GiB at region 1/8) +
  ~2.2 GiB transient during generation + 256 MiB merge scratch on
  device 0. On 80 GB cards `--region_div 1` (57 GiB bitmap, the whole
  index space - no region bias at all, no need for `--permute_index`)
  fits; 40 GB cards can do `--region_div 2`.
- Default cuda archs are 80 and 89 (A100 + RTX 40); override with
  `-DCUDA_ARCH=<list>`. The rows16 mode is all-integer, so runs are
  reproducible across gpu models (same seed = same counters).

## Searching the unhit positions (edge_search)

`edge_search` links the full solver and optimally solves the first n
**unhit** positions of a bitmap — the depth-32 candidates (a position with
optimal depth >= 32 has no <= 31 move path and can only ever appear as an
unset bit):

```bash
./build_edge/bin/edge_search --bitmap bitmap_all_once.bin --n 10000 \
    --out results.txt -l error
```

- `--n -1` = all of them; `--skip <s>` skips the first s unhit positions
  (resume aid; `--out` appends).
- `--random <n>` solves a uniform RANDOM sample of n unhit positions
  instead of the first n (deterministic reservoir sampling) - the low
  index range is structurally special (piece 0's slot dominates the
  leading Lehmer digits), so a depth histogram of the lowest indices
  is not representative.
- `--count_only` verifies a bitmap in seconds WITHOUT the solver init:
  counts the unhit positions and prints first/last/idx-sum - cross
  check against the sampling run's `M - distinct` before a long search.
- `--hub --hub_walk_len <n>` switches to HUB-DERIVATION mode: the bitmap
  is a HUB run's dump (edge_cov `--x_slot <hub> --walk_len <d+4>`). Every
  unhit hub edge state maps through each legal corner path of length
  <= 31-walk_len to a CANDIDATE of the distance-27 state the path reaches
  (the witnessed states map to <= 31-move witnesses the same way - solving
  the candidates closes the reached slots). Candidates already witnessed
  through another path to the same target are filtered via the bitmap.
  `--x_slot/--x_sym` select the HUB; `--n` caps the solves PER TARGET;
  `--hub_max_unhit` processes only the first n unhit (a test aid for
  low-coverage bitmaps). Validated three ways: the empty path reproduces
  the direct mode's candidate list exactly, the em-based mapping matches
  the solver's own joint::RotateState on full states, and the path
  composition round-trips. **Full proofs need the hub run at --region_div 1**
  (a 1/8 bitmap only derives the image of that region - same walk cost,
  61 GB bitmap). Batch covers: 24 runs of 26-hubs (2 slots each, ~96% of
  the direct coverage efficiency), 12 runs of 24-hubs or 8 runs of
  23-hubs (~6-10 slots each, 72-77% efficiency, deeper hubs risk a floor
  of unwitnessable deep states - measure the unhit with --count_only
  first).
- **Scanner bug (Dec 2026, found on a 100x-coverage bitmap)**: the old
  `Next()` tested `word_ & mask_` - ALL remaining bits of the word at
  once - so it only yielded unhit positions lying ABOVE their word's
  highest set bit. Harmless on sparse bitmaps, but on a 99.99993%-full
  bitmap it hid 39,691 of 40,253 candidates (a run solved only 562 -
  valid solves, but a biased 1.4% subset). Fixed and gated: the idx
  list is now sum-identical to an independent popcount scan of the
  file; fully-set words skip in O(1) (the old bit-by-bit walk also
  dominated the search runtime - ~380 of 448 s).
- Solver options pass through (`--tb_depth`, `-t`, `-l`, `--use_cuda`,
  `--root_path`); `--tt_size` defaults to 2000 MB here (the deep-marathon
  profile - the 64 MB default can evict the solution path and OOM the
  reconstruction).
- Output line: `idx <n> depth <d> state <slot,sym,pairs...> moves <names>`
  plus a depth histogram at the end. A depth >= 32 line is flagged
  `*** NEW DEPTH RECORD ***`.
- The decode (idx -> edge arrangement) is the exact inverse of the
  sampler's encode and self-tests 1.1M round trips at startup. Note the
  solved edge arrangement is NOT in the idx space when parity_x = 1 (the
  identity permutation is even) - decode(0) is the (10 11) swap.
- Validated end to end: solutions replay to solved through puppetpy, and
  the solver's own replay check (run with `-l extra`) reports no failures.
- Measured (4070, tb 7): ~2.5 positions/s; ~8/s on an A100 (depth-30/31
  candidates). The first true unhit of the 100x bitmap: idx 409,025
  (depth 30), the second idx 441,545 (depth 31).
- 4-way parallel on a multi-gpu box: run 4 processes with
  `CUDA_VISIBLE_DEVICES=<g> --skip <g*10100> --n 10100` each (one solver per
  gpu; every process needs its own ~6.5 GB host tables + ~4 GiB VRAM).

## The depth distribution per corner heuristic (depth_dist)

`depth_dist` links the full solver and answers a different question than the
walk machinery: **how does the optimal depth distribute over the corner
heuristic value h?** For every corner distance h (0..27) it picks ONE
representative corner combo — the smallest slot at distance h with its
smallest live sym, deterministic across runs — and solves n positions of
that combo with UNIFORMLY random edge arrangements (the same idx space the
walker samples: parity-matched permutations, even marker sum, every such
position is solvable). Every solution is replay-verified in-tool.

```bash
./build_edge/bin/depth_dist --n 2000            # the full run
./build_edge/bin/depth_dist --n 100             # a quick test
python3 edge_coverage/tools/depth_dist_plot.py  # table + png from the tsv
```

- The point: the empirical shape of `max(depth | h)` — the god's-number
  argument. If the total maximum is driven by the corner antipodes (h=27),
  `max(depth | h)` falls with h; if low-h states also reach deep (corners
  solved, edges scrambled), the corner bound alone can never close the
  proof.
- The startup runs a BFS over all 11.5M corner combos from solved and
  hard-checks that the BFS distance IS the production corner heuristic on
  every live combo, that exactly 11,382,336 combos are reachable, and that
  the campaign reference combo (1922819, 0) has distance 27 and parity 1.
  The representatives and per-h combo counts go to
  `<out>.meta.tsv` (derived, rewritten every run).
- Results APPEND to `edge_coverage/depth_dist/results.tsv` and the run
  RESUMES: the per-h sample sequence is a pure function of `--seed`, a
  restarted run regenerates it and skips the done prefix — a `--n 100`
  test run is a strict prefix of the later `--n 2000` full run (the
  TSV records sample indices; the plot script dedupes).
- Solver defaults: `-l warning`, `--tt_size 256` (4x the marathon default -
  enough headroom for the deep-solve reconstruction, keeps the per-solve
  TT clear at ~20 ms), `--tb_depth` = the deepest tablebase on disk (8
  when tablebase_8.bin exists). All overridable via passthrough.
- Costs are INVERTED vs the campaign: deep-h rows are cheap (the joint
  heuristic is tight at the antipode), LOW-h rows are expensive (corner
  h ~ 0-8 means true depths of 15-20 with a weak heuristic bound - single
  solves can take seconds). Budget accordingly.

Results (Dec 30: h 0 and 20-27 at 4k samples, h 1-19 at 2k, 74000 solves,
~4.4 h, 0 replay failures): overall max depth **30** (at h=26 and h=27);
the overhead `max - h` falls from **18 at h=0** (corners solved, random
edges -> depth ~16, min 11) through 5 at h 18-21 to **h+4 at h 22-26**
(h=27: max 30 in 4k samples, no d31 - consistent with the known
~33/200k rate; the true h=27 max is 31). Median depth rises smoothly
16 -> 30. The >= 29 tail exists only at h >= 25: the deep tail - and
therefore god's number - is a corner-antipode phenomenon, which is what
makes the per-slot coverage campaign at h=27 the right closing argument.
See `depth_dist.md` / `depth_dist.png` next to the results tsv.

## Files



- `src/main.cpp` - cli, prep/cache orchestration, `--check_x`
- `src/prep.cpp/.hpp` - the em port (joint.cpp's piece level edge model),
  the BFS distance to X, the C DP (+ rows), parity/descent, the prep cache
- `src/walk.cu/.hpp` - the device tables, the walk kernel (both modes),
  the checkpoint loop, the dumps
- `src/self_test.cpp/.hpp` - the enumerated small case
- `src/common.hpp` - shared host/device code: the edge encode (+ parity),
  N, the rng, the default X
- `tools/check_vs_solver.py` - the puppetpy replay validation
- `cache/` - prep caches and self-test dumps (gitignored)

`WalkRecord` (the `--dump_walks` binary format, 72 bytes):
`moves[34] e[12] (pad2) slot(u32) sym s parity reserved (u32 pad) (pad4)
idx(u64)` - little endian; `idx` is the permuted id when `--permute_index`
is on; only `walk_len` moves of `moves` are valid.

## Solver integration notes

- Links `../src/{logger,rotation,corner}.cpp` (not `settings.cpp` - the
  tool defines `Settings::root_path` itself and calls
  `Settings::SetRootPath`, added for this purpose). Needs the existing
  `precomputation/corner_*.bin`.
- `em` is a verbatim port of `joint.cpp BuildPairModel::edge_trans`
  (piece level `(slot, marker)` transitions, markers over the slot's 2
  orientation vectors; a slice move turns the two outer layers - the
  solver's bookkeeping convention). Validated end-to-end by check 3.
- `corner::conj_state` (`EnsureConjState`) provides the live/phantom
  (slot, sym) test: a live combo is a fixed point.

## Findings so far (default X, region 1/8, no permutation)

Full run k = 2*10^10 (135 s, 148M walks/s sustained,
log at ~/tmp/puppet-cube-runs/edge_cov_2e10_default.log):

- hits = 2,389,883,296 = 0.956 * k/8 - the lowest eighth receives ~4.4%
  fewer samples than a uniform edge distribution would give.
- **distinct = 2,023,032,929 vs 2,343,905,094 expected under uniform
  (-13.7%)** - the walk mass concentrates on far fewer edge states than
  uniform; the deficit grows steadily with k (-0.02% at 4*10^6,
  -1.9% at 5*10^8, -6.8% at 8.2*10^9, -13.7% at 2*10^10). Rarely hit
  states (depth-32 candidates by the doc's reasoning) are plentiful.
- per-eighth sample counts are non-uniform by +-7% (the index structure
  mixes permutation and orientation bits; `--permute_index` flattens the
  eighths to +-0.2% and the hit rate to 0.1250).
- the C table: `C[solved][0..4] = 8.3e8, 1.4e11, 1.2e13, 7.8e14, 3.9e16`
  (identical for all 6 syms of the slot), max C = 5.4e21 (float-safe).
- eccentricity of X within the corner graph: 40 (vs. distance to solved
  27) - X is far from central, which the DP handles (levels to 40).
