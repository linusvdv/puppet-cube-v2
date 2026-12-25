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
- Checkpoints (k = 1, 2, 4, ... x 10^6) print: k, hits, distinct bits,
  the uniform expectation for distinct, samples per eighth of the full
  index range, walks/s, and the violation counters (all must stay 0).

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
--region_div --sampling rows|naive --row_bits 16|32 --permute_index
--checkpoint_base --dump_walks <n> <file> --dump_bitmap <file>
--dump_descent <file> --prep_cache <file|none> --root_path -l`.

## The two sampling modes

- **rows** (default): the per-(corner state, slack) cumulative move weights
  precomputed as u16 rows (`(combo*(s_max+1)+s)*18` entries, standard
  rotation order = the entry index, quantized to the row total; fp32 via
  `--row_bits 32`). ~2 random reads per move -> measured **~1.5*10^8
  walks/s** on an RTX 4070. The quantization skews individual path
  probabilities by <10^-4 relative.
- **naive**: the doc's walk verbatim (C float + dist + 18 weight lookups
  per move). ~4x slower, kept as the independent cross-check. On the same
  seed both modes produce identical walks except for ~0.15% of moves
  (quantization flips) - and the same counters within 0.1%.

Device memory (region 1/8, rows16): 7.14 GiB bitmap + 1.93 GiB rows + 0.18
GiB corner tables ~ 9.3 GiB. Host prep (BFS + DP + rows, ~3 s, cached in
`cache/` keyed by X/s_max/mode): ~2.5 GB.

## Determinism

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
   parity - 0 mismatches over 1000-walk dumps of both modes, and the
   27-move descent path ends at X.
4. **Small case vs. full enumeration**: `--self_test` picks X' at corner
   distance 3 with slack 2 (5-move walks), enumerates ALL 373 paths on the
   cpu (76 distinct end states), checks the integer identity
   `C[solved][2] == #paths` exactly, then samples 2*10^6 walks through the
   same gpu code and compares the distributions bucketed by exact path
   count - all buckets within 1.6 sigma, 0 foreign states. Passes in all
   three modes.
5. **Same seed -> same counts**: run twice, diff the checkpoint lines
   (the counts are identical; only wall-clock rates differ).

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
- Per gpu memory: ~2.2 GiB tables + the bitmap (7.14 GiB at region 1/8) +
  256 MiB merge scratch on device 0. On 80 GB cards `--region_div 1`
  (57 GiB bitmap, the whole index space - no region bias at all, no need
  for `--permute_index`) fits; 40 GB cards can do `--region_div 2`.
- Default cuda archs are 80 and 89 (A100 + RTX 40); override with
  `-DCUDA_ARCH=<list>`. The rows16 mode is all-integer, so runs are
  reproducible across gpu models (same seed = same counters).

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
