# Hand-Off Guide: Scaling Game of Life Search on 2× AMD EPYC 9965

> **Audience:** Incoming AI agent or engineer continuing discovery and solver optimization on a **2× AMD EPYC 9965** server.
> **Repository root:** `/home/jonas/github/GameOfLife` (adjust path if cloned elsewhere).
> **Companion docs:** [IMPROVEMENT_PROPOSAL.md](file:///home/jonas/github/GameOfLife/IMPROVEMENT_PROPOSAL.md) (algorithmic roadmap) · [GPU_PROPOSAL.md](file:///home/jonas/github/GameOfLife/GPU_PROPOSAL.md) (GPU architecture reference only — do **not** implement CUDA on this CPU server).

---

## 1. Mission, Priorities & Non-Negotiable Invariants

### Research Priority Order
1. **Priority #1 — Spaceships** *(highest interest)*: Translating periodic patterns (`dx ≠ 0` or `dy ≠ 0`) beyond `8×8` — arbitrary speeds (`c/2`, `c/3`, `c/4`, `c/5`, `2c/5`, `2c/7`, `c/10`, diagonal `c/4`/`c/5`/`c/6`, oblique knightships), both symmetric and asymmetric.
2. **Priority #2 — Oscillators** *(high interest)*: Stationary repeating patterns (`p ≥ 2`, especially `p ≥ 3` and high-period `p ≥ 8`) beyond `7×7`.
3. **Priority #3 — Static still lifes** *(deprioritized)*: Already solved/pruned through `7×7` (and countable to `12×12+`). Do **not** spend heavy compute enumerating more `p=1` still lifes unless explicitly asked.

### Mathematical & Data Invariants
Every pattern added to `data/` and registered in `data/manifest.json` **must** satisfy:
- **True Conway infinite-plane boundary (B3/S23):** No edge walls, no toroidal wrap artifacts. Every pattern must evolve identically on the unbounded $\mathbb{Z}^2$ plane.
- **Strictly elementary (`elementary: true`, `components: 1`):** No composite flotillas or independent multi-part patterns. Always verify via exact behavioral subset decomposition (`decompose.hpp`), **not** naive spatial connected-component heuristics (note: patterns like Twin OWSS `20P4H2V0` / `22P4H2V0` are spatially separated by 1 dead row yet genuinely elementary because neither half survives alone).
- **Strictly pruned against smaller boards & existing atlas:** Zero duplicates, zero patterns already covered by `≤ 8×8` spaceships or `≤ 7×7` oscillators.
- **Canonical orientation:**
  - **Spaceships:** Horizontal-first velocity sector `dx >= dy >= 0` (`dx > 0`). Orthogonal ships always move **rightward** (`+dx, 0`).
  - **Oscillators:** Landscape minimal bounding box `minBoard = [w, h]` with `w >= h`.
- **Independent verification:** Before committing new JSON datasets, independently simulate `φ0 → φ1 → ... → φP` on the unbounded plane to confirm exact minimal period `P` and offset `(dx, dy)`.
- **Lossless bitmasks:** Use `phaseHex` string arrays whenever `width * height > 53` (JavaScript `Number` loses precision above $2^{53}$). `app.js` transparently reads `phaseHex` via `BigInt`.

### Operational Safety Rules
- **Hard memory caps are mandatory:** An earlier uncapped `--beam 0` `ship_search` run on `p=10` exhausted 30 GB RAM and crashed VS Code. Always pass `--max-mem-mb` explicitly on `ship_search` (budget so `sum(parallel_jobs * max_mem_mb) <= 70%` of physical RAM).
- **Web viewer aesthetic:** Preserve the minimalist archival Swiss specimen-sheet design in `index.html`, `style.css`, and `app.js` (`#f6f4ef`, `#1c1b18`, `#bf4326`; no drop shadows, gradients, blur, emojis, or external JS frameworks).

---

## 2. Repository Map & Current Baseline

### Codebase
| File | Role | Status |
|---|---|---|
| `decompose.hpp` | Exact behavioral subset decomposition (`elementary`, `components`, `componentPeriods`), canonical `D4`/phase keys, `minBoard`, and `PatternLibrary` smaller-board pruning | Stable, header-only |
| `life_cycles.cpp` | Exhaustive $2^{WH}$ bitboard/AVX2/BMI2 solver (`--infinite`, `--up-to`, `--spaceships`, `--static-only`, `--cycles-only`) | Complete through `7×7` |
| `life_search.cpp` | Fixed-period spacetime propagation solver (`W·H ≤ 256` via 256-bit `BoardMask`), sound in-search detached-prefix pruning, `--sym=...` subgroup collapse, `--export-cnf FILE` DIMACS exporter | Ready; candidate for Cube-and-Conquer SAT |
| `ship_search.cpp` | Unlimited-length orthogonal De Bruijn spaceship solver (`1 ≤ dx ≤ P/2`), `none\|even\|odd\|glide` symmetry, row-automaton column matcher (any width ≤ 16 stored bits), in-expansion lookahead, OpenMP + hash-partitioned dedup, sampled score cutoff, `--beam`, `--lookahead`, `--time-limit`, `--max-mem-mb` | v2 (see §7) |
| `hunt_ships.py` | Runs a (speed × symmetry × width) grid of `ship_search` jobs in parallel, keeps raw outputs in `runs/`, re-verifies and **merges** new ships into `data/spaceships_frontier.json` + manifest | New (see §7) |
| `soup_mine.cpp` | `128×128` L1-resident SWAR bitboard soup miner (`C1/C2/C4/D2/D4/D4_diag/D8`), Chebyshev-2 active island peeling, unbounded verification + `decompose.hpp` extraction | **#2 optimization target** (AVX-512 `VPTERNLOGQ`) |
| `hunt_beyond_8x8.py` | Orchestrator running `ship_search`, `soup_mine`, and `life_search --sym=...`, verifying/pruning hits, exporting `data/spaceships_frontier.json` & `data/oscillators_frontier.json`, and updating `data/manifest.json` | Working baseline |
| `Makefile` | Builds all 4 C++20 binaries (`-O3 -march=native -Wall -Wextra -Wpedantic -pthread`) + full `make test` suite | 0 warnings, all tests pass |
| `index.html`, `style.css`, `app.js` | Standalone HTML/JS atlas viewer with board-size bar (`≤ 8×8 ships`, `> 8×8 ships`, `> 7×7 oscs`), world-coordinate spaceship drift + fixed-grid `φ0 → φP` filmstrip, cropped oscillator rendering, ASCII/RLE export | Verified (51 DOM IDs, lossless `BigInt`) |

### Already Discovered & Verified in `data/`
- **36 canonical boards (`2×2` through `7×7`):** Pruned `data/static_*.json` and `data/oscillators_*.json` (plus per-board spaceship files `3×3`, `5×4`, `6×5`, `7×5`).
- **`≤ 8×8` spaceships (`data/spaceships_8x8.json`):** Exhaustive across `p ≤ 8` — 4 elementary ships (**Glider**, **LWSS**, **MWSS**, **HWSS**; 44 flotillas pruned).
- **`> 8×8` frontier spaceships (`data/spaceships_frontier.json`):** 6 elementary ships discovered on a 14-core laptop in 2 min:
  - `c/3 orth` (`p=3, +1,0`): **`34P3H1V0`** (`10×15`), **`44P3H1V0`** (`13×12`), **`60P3H1V0`** (`13×16`)
  - `c/2 orth` (`p=4, +2,0`): **`Turtle`** (`10×11`, 34c), **`20P4H2V0`** (Twin 6-OWSS, `6×13`), **`22P4H2V0`** (Twin 7-OWSS, `7×13`)
- **`> 7×7` frontier oscillators (`data/oscillators_frontier.json`):** 87 elementary oscillators including **Pentadecathlon** (`p=15`, `16×9`), **Figure Eight** (`p=8`, `10×10`), three `p=6`s (`9×9`, `10×10`, `12×12`), **Octagon 2** (`p=5`, `8×8`), three `p=4`s (`8×8`, `16×16`), **Pulsar** (`p=3`, `15×15`) + 59 other `p=3`s, and 18 `p=2`s.

---

## 3. Target Hardware Profile & Bring-Up Checklist

### Expected Node Specs: 2× AMD EPYC 9965 (Turin Dense / Zen 5c)
- **Cores / Threads:** **384 physical cores / 768 hardware threads** (192C/384T per socket)
- **SIMD:** Full native **512-bit AVX-512** (`avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, `avx512vpopcntdq`, `vpternlogq`)
- **Caches:** **768 MB L3** (384 MB/socket) + **384 MB L2** (~1.15 GB total on-chip SRAM)
- **Memory:** 24-channel DDR5-6400 (~1.23 TB/s aggregate), typically **512 GB – 3+ TB RAM**
- **NUMA:** 2 sockets; check NPS setting (NPS1 = 2 NUMA nodes, NPS4 = 8 NUMA nodes)

### Step 0: First-Boot Bring-Up Commands
Run these immediately on the EPYC node before starting work:

```bash
# 1. Inspect topology, NUMA domains, AVX-512 flags, and available RAM
lscpu | grep -E "Model name|CPU\(s\)|Socket|Thread|Core|NUMA|Flags"
numactl --hardware || true
free -h

# 2. Clean native rebuild (ensures Zen 5c / AVX-512 codegen via -march=native) & verify all tests pass
make clean && make -j 64 all && make test

# 3. Check available SAT solvers / build tools (for Phase 2C Cube-and-Conquer)
which g++ clang++ python3 node numactl cadical kissat glucose march_cu 2>&1 || true
```

> **Note on thread scaling:** For memory-bound or contended workloads (`ship_search`, `life_search`), benchmark `--threads 192` vs `384` vs `768` (SMT often helps `soup_mine` and independent SAT cubes, while physical cores `384`—or one process per NUMA domain via `numactl --cpunodebind=N --membind=N`—often wins on L2/L3-heavy De Bruijn searches).

---

## 4. Prioritized Execution Plan

### Phase 1: Immediate High-ROI Sweeps (Day 0, Existing Binaries)
Before refactoring any C++, use the 384-core node to push the existing engines immediately (run independent jobs per NUMA domain with `numactl` so each job stays socket-local):

1. **Wide-Beam Spaceship Sweep (`ship_search`):**
   - Raise `--beam` from `50,000` to `1,000,000–10,000,000` and `--max-mem-mb` to `32768–131072` (depending on node RAM and concurrent job count).
   - **High-value targets** (known famous spaceships & uncharted widths):
     - **`c/10` Copperhead (`8×12` in phase 0, 28c):** it is 10 cells wide in phase 7, so it needs `-w 10`, not `-w 8`. **Found** (§7.3) by exact BFS: `-p 10 --dx 1 -w 10 --sym=even --max-len 16 --beam 0 --max-mem-mb 600000 --threads 384` (6 min); the popcount beam misses it.
     - **`2c/7` Weekender (`16×9`, 34c):** `-p 7 --dx 2 -w 16 --sym=even --max-len 12 --beam 2000000 --max-mem-mb 65536`
     - **`c/3` asymmetric (`25P3H1V0.1`, `11×13`):** `-p 3 --dx 1 -w 10 --sym=none --max-len 18` and `-w 11 --sym=none --max-len 18` (`--beam 2000000`)
     - **`c/3` wider symmetric & glide:** `-p 3 --dx 1 -w 13..22 --sym=odd|even --max-len 28` and `-p 6 --dx 2 -w 9..13 --sym=glide --max-len 20`
     - **`c/4` orthogonal:** `-p 4 --dx 1 -w 13..20 --sym=odd|even --max-len 26 --beam 2000000`
     - **`2c/5` orthogonal:** `-p 5 --dx 2 -w 11..20 --sym=odd|even --max-len 24 --beam 2000000`
     - **`c/2` asymmetric (Coe ship `9×10`, Pushalong, etc.):** `-p 4 --dx 2 -w 9..12 --sym=none --max-len 16 --beam 2000000`
2. **Massive Symmetric Soup Mining (`soup_mine`):**
   - Run **50M–200M soups** (`--threads 768` or 8× NUMA-pinned instances with distinct `--seed` values):
     ```bash
     ./soup_mine -n 50000000 --sym=all --max-gens 2000 --max-period 128 --max-box 32 \
       --output-osc /tmp/epyc_soup_oscs.json --output-ships /tmp/epyc_soup_ships.json --summary
     ```
   - Expected catches: **Kok's Galaxy (`p=8`)**, **Tumbler (`p=14`)**, **Queen Bee Shuttle (`p=30`)**, rare `p=4/5/6/7/8/10/12/16+` oscillators, and potentially natural `c/2` / `c/3` ships.
3. **Symmetry-Collapsed Oscillators & Diagonal Ships (`life_search --sym=...`):**
   - `11×11`–`17×17` `c/4` & `c/5` diagonal spaceships (`--offset 1,1 --sym=diag --no-prune --elementary`).
   - `10×10`–`16×16` `p=3, 4, 5, 6, 7, 8` oscillators with `--sym=d4`, `c4`, `rot90`, `mirror-xy`, `c2`.

---

### Phase 2: High-Leverage EPYC Optimizations (Core Engineering)

Implement these in priority order—each directly unlocks patterns that brute scaling alone cannot reach.

#### 2A. `ship_search.cpp` — Scalable De Bruijn + Bidirectional Meet-in-the-Middle + Diversity Beam
Current bottlenecks in `ship_search.cpp` at 384 cores / 10M+ beam:
1. **Single-threaded `level_seen` deduplication merge:** Worker threads build local vectors, then one thread merges them into a single `std::unordered_set`. At `K = 10M`, this serializes all 384 cores and uses ~80 bytes/entry pointer-chasing heap nodes.
   - **Fix:** Replace `std::unordered_set` with **256–1024 radix-partitioned open-addressed hash tables** (linear probing, flat `std::vector` per partition, hashed by top bits of `DBStateHash`). Workers scatter candidates into per-partition buckets, then each thread deduplicates its own shards in parallel—zero lock contention, 4× lower RAM, NUMA-local.
2. **Pure popcount beam scoring crowds out wide ships:** Keeping only lowest-popcount fronts favors sparse LWSS flotillas (which then get pruned as composites at closure), starving wider elementary fronts like **Schick engine (`20×11`)**, **`c/4`**, and **`2c/5`**!
   - **Fix:** Add **stratified / diversity beam selection** (e.g., reserve beam slots across buckets of `(active_popcount, active_row_span, nonzero_phase_count)` + penalize repeated sub-ship front signatures) and expose `--beam-mode=pop|stratified`.
3. **64-bit `HistoryNode` parent arena:** Change `uint32_t parent` to `uint64_t` (or 40-bit packed index + chunked slabs) so >4B historical nodes can safely live in multi-TB RAM when `--max-mem-mb` permits.
4. **Bidirectional Meet-in-the-Middle (`--mitm`):**
   - Expand front-to-back from `(0, 0)` for `L/2` slices **and** back-to-front from `(0, 0)` for `L/2` slices (reversing the De Bruijn transition graph—still exact Pass-A/Pass-B!), then intersect both frontiers on exact matching 2-slice `(col[s-1], col[s])` states!
   - **Why it's huge:** Cuts search complexity from $O(b^L)$ to $O(b^{L/2})$. With 512 GB+ RAM on EPYC, this makes **Copperhead (`c/10`)**, **Weekender (`2c/7`)**, **`c/4`**, **`c/5`**, and **`2c/5`** ships dramatically easier to find!
5. **Diagonal De Bruijn extension (optional):** Extend slice recurrence along diagonal anti-strips (`r + c = const`) for unlimited-length `c/4`, `c/5`, `c/6`, `c/12` diagonal spaceships.

#### 2B. `soup_mine.cpp` — Native AVX-512 `VPTERNLOGQ` Kernel + Expanded Catagolue Symmetries
Current `soup_mine.cpp` steps `128×128` boards with scalar `uint64_t` half/full-adders (~45k soups/s on 20 threads).
1. **AVX-512 `VPTERNLOGQ` kernel (`#ifdef __AVX512F__`):**
   - Process **8 consecutive 64-bit half-rows** (or **8 independent `64×64` / `128×128` soups in lockstep** across the 8 `uint64_t` lanes of a `__m512i`) using `_mm512_ternarylogic_epi64` (`VPTERNLOGQ`) for 3-input sum/carry/Life-rule gates and `_mm512_popcnt_epi64` (`VPOPCNTQ`) for population signatures.
   - Note: processing **8 rows of one `128×128` soup** avoids divergence across soups of different stabilization lengths while still giving full 512-bit SIMD utilization (16 vector iterations per `128×128` generation!). Target throughput: **2M–4M soups/s** across 384–768 threads.
2. **NUMA-local thread pinning:** Pin workers evenly across sockets/CCDs so each `2 KB` board stays strictly in L1d cache.
3. **Full Catagolue symmetry suite:** Add odd/even center variants (`D2_+1`, `D2_+2`, `D2_x`, `D4_+1`, `D4_+2`, `D4_+4`, `D4_x1`, `D4_x4`, `C2_1`, `C2_2`, `C2_4`, `C4_1`, `C4_4`, `D8_1`, `D8_4`) — different center parities unlock completely disjoint families of natural oscillators and symmetric spaceships (e.g., even vs odd width `c/2` / `c/3` ships and oscillators).
4. **Raise detection ceiling:** Support `--max-period 256` and `--max-box 48` (watch `decompose.hpp` bitmask bounds: for patterns with `W·H > 256`, handle bounding-box packing cleanly or keep `max-box <= 24` for standard atlas JSON while logging larger discoveries separately).

#### 2C. `life_search.cpp` + External CDCL Cube-and-Conquer SAT Pipeline (`sat_conquer.py`)
`life_search --export-cnf FILE` already exports exact prime-implicant B3/S23 spacetime clauses + halo-dead + symmetry + non-static + strict-period-divisor constraints!
1. **Install or build CaDiCaL / Kissat** (from GitHub source if not installed; builds in <10 s with `g++`).
2. **Build `sat_conquer.py` (384–768-way Cube-and-Conquer):**
   - Generate CNF with `./life_search WxH -p P [--offset DX,DY] [--sym=...] --export-cnf problem.cnf`.
   - Split into 1,000–8,000 balanced cubes (via `march_cu` or a fast unit-propagation variable-branching splitter on phase-0 middle-row cells).
   - Solve all cubes in parallel across 384–768 cores (`cadical` / `kissat`), adding blocking clauses (or D4-orbit blocking clauses) when enumerating multiple solutions.
   - Decode satisfying assignments back to phase-0 grids, verify on the unbounded plane, filter through `decompose.hpp` for `elementary == true`, and merge into the frontier atlas!
   - **Prime targets:**
     - **Oblique spaceships (knightships):** `(2,1)c/6`, `(3,1)c/8` (with partial-symmetry or narrow-box framing).
     - **Diagonal spaceships:** `c/4` (`13×13`–`17×17`), `c/5` (`13×13`–`19×19`), `c/6` (`11×11`–`17×17`).
     - **Unconstrained oscillators beyond `8×8`:** `9×9 p=3, 4, 5`, `10×10 p=4, 5, 6`.
3. **Optional upgrade:** Add **connectedness / no-detached-prefix clauses** or embed CaDiCaL directly via **IPASIR-UP** using `life_search`'s `PropEngine` as a native Life theory propagator.

#### 2D. Phase 3 (Optional): Catalyst / Hassler Miner (`hassler_mine.cpp`)
- Place 2–4 small still-life catalysts (Blocks, Tubs, Boats, Eaters, Snakes, Spark Coils) symmetrically around classic active methuselah seeds (R-pentomino, Pi-heptomino, B-heptomino, Century, Herschel, Traffic light precursor) and simulate forward on the AVX-512 `128×128` engine.
- Unlocks `p=20..100+` oscillators (`16×16`–`36×36`) that neither fixed-period SAT nor random soups ever find.

---

## 5. Dataset Integration & Verification Protocol

Whenever adding new discoveries to the viewer:
1. **Export format** (match `hunt_beyond_8x8.py` / `data/spaceships_frontier.json` / `data/oscillators_frontier.json`):
   - Top-level fields: `width`, `height`, `boundary: "infinite"`, `torus: false`, `mode` (`"spaceship"` or `"cycle"`), `patternFilter` (`"spaceships"` or `"oscillators"`), `symmetryDedup: true`, `pruned: true`, `hasBasins: false`, `patternCount`, `elementaryCycles`, `cycles`.
   - Per-cycle fields: `id`, `period`, `alive`, `cycleMinAlive`, `cycleMaxAlive`, `minBoard: [w, h]`, `maskHex`, `cycleMaskHex`, `elementary: true`, `components: 1`, `componentPeriods: [period]`, `name`, `source`, `grids`, plus `phaseHex` (if `width * height > 53`) or `phases` (if `≤ 53`).
   - Spaceships additionally require: `dx`, `dy` (`dx >= dy >= 0`, `dx > 0`), `speed`, `bboxWidth`, `bboxHeight`.
   - Update `data/manifest.json` (`frontier-ships` and `frontier-oscs` entries, updating `width`, `height`, `cells`, `elementaryCycles`, `maxPeriod`, `runtimeMs`, `fileBytes`, `generatedAt`).
2. **Mandatory verification before finishing any change:**
   ```bash
   # Clean zero-warning C++20 build + full solver test suite
   make clean && make -j 64 all && make test

   # Web viewer JS syntax & DOM integrity
   node --check app.js

   # Independent unbounded infinite-plane verification of EVERY frontier ship & oscillator
   # (verify exact period P, exact offset (dx,dy), dx>=dy>=0, elementary===true, zero duplicates,
   #  and bboxWidth<=W && bboxHeight<=H for ships / minBoard[0]<=W && minBoard[1]<=H for oscs)
   ```

---

## 6. Hard-Won Lessons & Pitfalls to Avoid

1. **Never deduplicate `ship_search` globally across depths:** A single global `visited` set causes shorter ships (e.g. LWSS closing at depth 5) to block longer ships sharing the same closing tail state (MWSS at depth 6, HWSS at depth 7). Always deduplicate **per depth** (`level_seen`), or include depth in the key.
2. **Never prune `life_search` on a single dead strip alone:** That is **unsound**—stator blocks routinely suppress oscillator sparks across a 1-cell dead gap (e.g. `7×7 p=3` oscillators). Keep the proven sound rule in `should_prune_stationary_prefix` (strip 0 dead, OR two consecutive dead strips, OR one dead strip with no adjacent `111` birth triplets).
3. **Lex-leader symmetry breaking inside `--sym=...` subgroups:** A symmetry `(g, dt)` is only sound for lex-leader pruning inside forced subgroup $K$ if $(g, dt)$ **normalizes** $K$. `PropEngine::init` already checks this automatically—preserve that check when adding new subgroups.
4. **Spaceship `minBoard` vs `bboxWidth × bboxHeight`:** Horizontal-flight ships store `grids`/`phaseHex` in flight orientation (`bboxWidth` along flight axis, `bboxHeight` perpendicular—e.g. `34P3H1V0` is `10×15`), while `minBoard` is canonical landscape `[max(w,h), min(w,h)]` (`[15, 10]`). `app.js` intentionally uses `bboxWidth × bboxHeight` for ships and `minBoard` for oscillators.
5. **Memory budgeting with multiple parallel `ship_search` processes:** On a 384-core machine it is easy to accidentally spawn 16 `ship_search` jobs each with `--max-mem-mb 65536` (= 1 TB). Always check `free -h` first and budget `concurrency × max_mem_mb` safely below physical RAM.
6. **`BoardMask` capacity in `life_search.cpp`:** Currently 256 bits (`W·H ≤ 256`). If pushing `life_search` to `17×17` (`289` bits) or `20×20` (`400` bits), widen `BoardMask` to `uint64_t w[8]` (512 bits) and check `sym_pos` (`uint16_t`, safe up to 65,535).
7. **Check the width of a target ship in every phase, not just phase 0.** The Copperhead is 8 wide in phase 0 but 10 wide in phase 7, so `-w 8` can never find it.
8. **Old label error:** a 34-cell c/2 ship was named "Turtle (c/2)". The Turtle is a c/3 ship; the entry is now `34P4H2V0`, and the rule was removed from `hunt_beyond_8x8.py`.

---

## 7. Session 2026-12-21: `ship_search` v2 and the first full hunt on this node

### 7.1 Changes to `ship_search.cpp`
- **Column matcher.** The lookup table (`bits ≤ 7`) and the slow recursive matcher (`bits ≥ 8`) are replaced by a row automaton: after fixing rows `0..b` of the new column, only the pair `(r2[b-1], r2[b])` matters, so valid columns are paths in a graph with 4 states per row. A backward pass marks states that can still finish, so enumeration never meets a dead end. Works for any width up to 16 stored bits (symmetric widths up to 32). `--self-test` checks it against brute-force evolution for all four symmetries.
- **Earlier pruning inside a slice.** (a) Each new slice must admit a next column for every Pass A phase (1-step lookahead). (b) A Pass B phase is checked as soon as its target column is chosen, not after all Pass A phases. (c) Candidate lists are sorted by population, and the loop stops at the first candidate that breaks the population bound.
- **Parallelism.** OpenMP thread pool; candidates are scattered into 256 hash partitions and deduplicated in parallel; a small frontier (the root) is split into several work items per node.
- **Beam.** Before expanding, a sample of the frontier (every 32nd node) is expanded to estimate how many children each score has. The full expansion then skips children above the score cutoff that leaves about 2× the pool the beam needs. Without this, a 200K beam generated up to the memory cap (150M+ candidates) per depth.
- **`--lookahead k`.** Before the beam cuts, states are tested in score order and kept only if they extend `k` more slices. The pool size adapts to the measured survival rate. Each test has a work budget (20,000 candidates); a state whose test runs out of budget is kept.
- **Robustness.** `--time-limit` is enforced by a watchdog thread that raises a stop flag polled in every enumeration loop. Ships are written to `-o` each time new ones are found, so a killed job keeps its results. `--verbose` prints a per-depth time profile. `--no-gaps` forbids an all-empty slice inside a ship.
- **Exactness check.** In exact mode (`--beam 0`) the new and old binaries return identical canonical ship sets (glide w7, none w6/w7/w8 at c/2).

Speed versus the old binary (32 threads, same configuration):

| Config | Old | New |
|---|---|---|
| `-p 4 --dx 1 -w 14 --sym=even --beam 200000` | 2.33 s | 0.05 s |
| `-p 5 --dx 2 -w 15 --sym=odd --beam 100000` | 13.2 s | 0.30 s |
| `-p 4 --dx 2 -w 9 --sym=none --beam 200000` | 6.2 s (2 ships) | 0.17 s (3 ships) |
| `-p 10 --dx 1 -w 8 --sym=even --beam 0` | > 300 s, unfinished | 4.0 s, exhausted |

### 7.2 Thread configuration on this node (2× EPYC 9965, 384 cores, 1.5 TB)
- **One process** (c/6 odd w15, beam 200K, depth 12): 4 threads 283 s, 8: 154 s, 16: 74 s, 32: 45 s, 64: 30 s, 128: 24 s, 384: 22 s. Little gain beyond 64 threads (serial beam selection, load imbalance).
- **Whole node, N jobs × T threads = 384** (same job, beam 50K): 12×32: 42 jobs/min, 24×16: 52, 48×8: 41, 96×4: 47. Throughput is nearly flat; with few threads per job, jobs slow each other down (memory bandwidth, shared L3).
- **Recommendation:** 24–32 concurrent jobs × 12–16 threads. The hunt used 30 × 12.
- `numactl` is not installed; `nproc` reports 16 because `OMP_NUM_THREADS=16` is set in the login environment, but all 384 cores are usable. `ship_search` without `--threads` uses `OMP_NUM_THREADS`.

### 7.3 Hunt results (`hunt_ships.py`, 20.5 min wall clock)
- 368 jobs: 14 speeds (c/2, c/3, c/4, 2c/5, c/5, c/6, c/7, 2c/7, 3c/7, c/8, 3c/8, c/10, 3c/10, c/12) × even/odd widths 8–32 plus asymmetric and glide widths 6–11. Beam 200K, lookahead 1, 240 s per job, 20 GB per job.
- Frontier grew from **6 to 1,742** elementary ships: 1,298 c/3, 346 c/2, 94 c/4, 4 2c/5 (including the classic 44P5H2V0). A separate exact c/10 run (below) added the **Copperhead**, for **1,743** in total. Every ship passes an independent unbounded-plane re-simulation (period, offset, orientation, bounding box, population, no duplicate under the 8 symmetries and all phases).
- Copperhead run: `-p 10 --dx 1 -w 10 --sym=even --max-len 16 --beam 0 --max-mem-mb 600000 --threads 384`, 358 s, found at depth 15 (raw output in `runs/special/`).
- Most ships come from c/3 odd widths 17–21 and c/2 even width 20. Many large ships are a base ship with tagalongs; they count as elementary because no part survives alone.
- No ships at c/5 or slower. These jobs reach only depth 5–30 in 240 s.

### 7.4 Known limits and next steps
1. **Slow speeds and wide asymmetric searches are expensive.** A slice holds all `K` phases at once, so expanding a node enumerates a product of `K` candidate lists. For `K ≥ 7` or asymmetric widths ≥ 9 most of that work is spent on combinations that fail late. The natural next step is a row-by-row search (one phase per step, as in gfind/qfind), so states are deduplicated and pruned after every phase.
2. **The popcount beam misses some ships.** Even a 1M beam with `--lookahead 2` did not find the Copperhead; exact BFS did. Better scoring (e.g. diversity across population and span buckets, or penalising restarts) is open.
3. **Exact mode is only exact below the cap.** When `--beam 0` hits the candidate cap (`max_mem_mb·2^20 / 8 / 88` candidates), each depth keeps an arbitrary subset. The c/10 w10 search has more than 890M states at depths 2–16, so even 600 GB is capped there; the Copperhead was found at 600 GB (and once at 200 GB) but missed at 150 GB.
4. `data/spaceships_frontier.json` is now 16 MB (all ships share one 60×29 frame, and `grids` are stored). If the viewer gets slow, drop `grids` or store each ship in its own frame.

### 7.5 How to run
```bash
make ship_search && ./ship_search --self-test
# Full hunt (raw outputs in runs/<stamp>/, merged into data/ at the end)
python3 hunt_ships.py --minutes 25 --job-seconds 240 --concurrency 30 --threads-per-job 12 --mem-mb 20000
# Merge raw outputs of an earlier run (or of a single hand-run job written into a folder)
python3 hunt_ships.py --merge-only runs/special
```
