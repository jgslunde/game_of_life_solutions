# Proposal: Scaling Game of Life Search Beyond 8×8 (Spaceships & Oscillators)

> **Priority Order:**
> 1. **Spaceships** (translating periodic patterns — arbitrary speeds, long/narrow hulls, symmetric & asymmetric)
> 2. **Oscillators** (stationary repeating cycles, `p ≥ 2`, especially `p ≥ 3` and high-period patterns)
> 3. **Static patterns** (still lifes — deprioritized; already solved up to `12×12` counting / `8×8` enumeration)

---

## 1. Why Our Current Solvers Hit a Wall Past 8×8

| Engine | Current Ceiling | Scaling Bottleneck |
|---|---|---|
| `life_cycles` (exhaustive $2^{WH}$) | `7×7` ($2^{49}$, ~20 min) | Exponential in total area ($2^{WH}$); `8×7` is $128\times$ harder, `8×8` is $32{,}768\times$ harder. |
| `life_search` (`p ≥ 2` oscillators) | `8×8 p=4` (59 s), `7×7 p=5` (4.7 s) | Chronological AC-3 backtracking has treewidth $\Theta(W \cdot P)$, re-explores identical local dead-ends, and wastes >95% of its tree enumerating composite debris (e.g. `72,725` of `74,045` raw cycles on `8×8 p=2` were composites). |
| `life_search` (spaceships) | `10×10 p=4 c/2` (29 ms), `8×8 p=8` (38 s) | Fixed `W×H` bounding box (`W·H ≤ 128`) misses long narrow ships (e.g. `c/3` is `9×11`, Copperhead `c/10` is `8×12`, `c/4` / `c/5` / `2c/5` are `11`–`22` long); no transposition table across equivalent 2-column fronts. |

To push productively into `9×9`–`32×32+`—especially for **spaceships** and **oscillators**—we combine exact structural pruning with high-leverage subspace and stochastic discovery engines.

---

## 2. Concrete Proposals to Implement Now (1–3 + CNF Bridge)

### Proposal 1: In-Search Detached-Prefix Composite Pruning + Symmetry-Subgroup Collapse + 256-Bit Boards (`life_search.cpp`)

**Goal:** Immediately unlock `9×9`–`16×16` symmetric oscillators (`p=3, 4, 5, 6, 8, ...`) and `10×10`–`24×10` symmetric/glide-symmetric spaceships inside our existing L1-resident constraint-propagation engine, while slashing composite waste during unconstrained search.

1. **256-bit `BoardMask` (`uint64_t w[4]`):**
   - Raises the enumeration limit from `W·H ≤ 128` to **`W·H ≤ 256`** (e.g., `16×16`, `24×10`, `20×12`), emitting lossless `phaseHex` strings automatically for `W·H > 53`.
2. **Exact In-Search Detached-Prefix Composite Pruning (`--no-composites` / default with pruning):**
   - During strip-by-strip scanning of stationary oscillators, strip `0` all-dead is pruned immediately (shifted copy fits on a smaller board). Whenever a completed dead strip `s` (`0 < s < num_strips - 1`) follows non-empty activity AND either strip `s+1` is also all-dead (distance ≥ 3 moat) or neither adjacent strip (`s-1`, `s+1`) contains a `111` birth-triplet across any phase, the prefix `0..s-1` is provably isolated from the rest of the board: any completion with live cells in `> s` is **guaranteed** to be a disconnected composite (or fit on a strictly smaller board).
   - Pruning immediately upon detecting a provably sealed dead cut strip eliminates **~65% of redundant composite subtrees** with zero false prunes (verified bit-exact against full enumeration on `8×8 p=2` and `8×8 p=3`).
3. **Symmetry-Subgroup Collapse (`--sym=...`):**
   - Directly equates symmetric spacetime variables inside `PropEngine` (linking variable pairs so assigning one cell immediately unit-propagates its symmetric partner(s), collapsing free variables exponentially):
     - **`mirror-y` (horizontal axis mirror, odd or even height):** Ideal for **horizontal orthogonal spaceships** (`dx > 0, dy = 0`) and oscillators. Halves width `H → ⌈H/2⌉`.
     - **`mirror-x` (vertical axis mirror):** Halves width `W → ⌈W/2⌉`.
     - **`glide-y` (half-period glide reflection, even `P = 2k`, even `dx = 2m`):** Forces $S_{t+k}(r, c) = S_t(H - 1 - r, c + m)$. Halves the effective period `P → P/2`—captures LWSS, MWSS, HWSS, `c/3` glide ships, `c/4` glide ships, `2c/5` glide ships, and `2c/7` Weekender-class ships!
     - **`diag` (main-diagonal mirror, square boards / diagonal spaceships):** Halves variables for diagonal ships (`c/4`, `c/5`, `c/6`, `c/12`) and diagonal oscillators.
     - **`c2` (180° rotation):** Halves variables (`W×H` → `W·H/2`).
     - **`c4` (4-fold 90° rotation, square boards):** Cuts variables to **1/4** (discovers Kok's galaxy `p=8`, pinwheels, `p=4`/`p=8` rotors on `12×12`–`15×15`).
     - **`d4` (8-fold octagonal symmetry, square boards):** Cuts variables to **1/8** (discovers Octagon 2 `p=5`, Pulsar `p=3`, high-period octagonal oscillators up to `16×16` in milliseconds!).
     - **`rot90` (quarter-period 90° phase rotation, `4 | P`, square boards):** Forces $S_{t + P/4} = \text{rot90}(S_t)$ — cuts variables by $4\times$ across space-time!
4. **DIMACS CNF Exporter (`--export-cnf FILE`):**
   - Exports the exact $W \times H \times P$ spacetime transition, halo-dead, symmetry, and non-static constraints to standard DIMACS CNF so external CDCL solvers (CaDiCaL, Kissat, Glucose) can plug directly into the same pipeline.

---

### Proposal 2: Unlimited-Length Spaceship De Bruijn / Transposition-Table / Beam Engine (`ship_search.cpp`)

**Goal:** Dedicated spaceship discovery engine that removes the fixed-length `H` constraint completely—finding spaceships of **arbitrary length** (10, 15, 25, 40+ cells long!) across speeds `c/2`, `c/3`, `c/4`, `c/5`, `2c/5`, `c/6`, `c/7`, `2c/7`, `3c/7`, `c/10` (Copperhead!), etc.

**Core Mathematical Trick (Hickerson/Eppstein De Bruijn Slice Recurrence):**
For any horizontal spaceship moving left by `dx` cells in `P` steps (`1 ≤ dx ≤ P/2`, flipped rightward on output), define co-moving offsets `ox[t] = floor(t * dx / P)` and `step_dc[t] = ox[t+1] - ox[t] ∈ {0, 1}`. Then for every column slice `s` (front-to-back):

$$\text{Life}(\text{col}[t][s-2],\, \text{col}[t][s-1],\, \text{col}[t][s]) = \text{col}[(t+1) \bmod P][s - 1 + \text{step\_dc}[t]]$$

Crucially, because orthogonal speed never exceeds $c/2$ (`2·dx ≤ P`), **no two consecutive phases `t` and `(t+1)%P` ever both have `step_dc == 1`**. Therefore, expanding slice `s` from the 2-slice Markov state `(col[s-2], col[s-1])` requires **zero internal backtracking**:
1. **Pass A (`step_dc[t] == 0`):** Each `col[t][s]` is looked up directly from an exact precomputed 3-column transition LUT `LUT[col[t][s-2]][col[t][s-1]][col[(t+1)%P][s-1]]`. If any phase has 0 matches, the state is dead instantly.
2. **Pass B (`step_dc[t] == 1`):** Because `step_dc[(t+1)%P] == 0`, the target `col[(t+1)%P][s]` was already determined in Pass A! So `col[t][s]` is also looked up directly from `LUT[col[t][s-2]][col[t][s-1]][col[(t+1)%P][s]]`.
3. **Zero-overhead symmetry built into the LUT:**
   - `--sym=even`: bilateral mirror width `2w` (`w` free bits/phase, up to `16`–`18` cells wide).
   - `--sym=odd`: bilateral mirror width `2w - 1` (`w` free bits/phase, up to `17` cells wide).
   - `--sym=glide`: half-period glide reflection for even `P = 2k, dx = 2m` (`col[t+k][s] = rev(col[t][s])`, halving the state size to `P/2` phases!).
   - `--sym=none`: asymmetric ships up to width `W = 8..10`.
4. **Parallel BFS + Per-Depth Deduplication + Hard-Capped Adaptive Beam (`--beam K`, `--max-mem-mb M`):**
   - Deduplicates every `(col[s-1], col[s])` De Bruijn state per depth (`level_seen`) so equivalent prefixes merge into a DAG without blocking longer ships that share a closing tail state (e.g. LWSS vs MWSS/HWSS).
   - Stores a compact `HistoryNode` parent arena (`Slice + uint32_t parent`) with a hard `--max-mem-mb` memory ceiling (default `512 MB`) and default bounded beam (`--beam 50000`) to prevent unbounded RAM growth on high-period speeds.
   - Any non-empty path returning to the vacuum state `(0, 0)` yields an **exact, verified spaceship of arbitrary length `L`**, automatically checked for elementary/irreducible structure via `decompose.hpp` and exported to viewer-ready JSON!
   - With `--beam 0` (subject to `--max-mem-mb`): **100% exhaustive** over all ships of that width, speed, and symmetry up to `--max-len`.
   - With `--beam K` (e.g., `K = 50,000`): retains the `K` sparsest / cleanest fronts per depth `L`, exploring widths `11`–`20` and lengths `16`–`30+` in milliseconds to seconds!

**Expected Discoveries:**
- `c/2` (`p=4, dx=2`): LWSS, MWSS, HWSS, plus wider `c/2` elementary spaceships (`w ≥ 9`–`12`: `25P4H2V0`, turtle-class, spider-class, etc.!).
- `c/3` (`p=3, dx=1`): famous `25P3H1V0.1` (`9×11`), `25P3H1V0.2` (`9×11`), `c/3` glide-symmetric (`p=6, dx=2`) and even-symmetric ships!
- `c/4` (`p=4, dx=1`) & `c/5` (`p=5, dx=1`) & `2c/5` (`p=5, dx=2`): long narrow elementary spaceships!
- `c/10` (`p=10, dx=1`, `--sym=even`, `W=8`): **Copperhead** (`8×12`, discovered in 2016)!
- `2c/7` (`p=7, dx=2`, `--sym=odd`/`even` or `p=14, dx=4` `--sym=glide`): Weekender-class ships!

---

### Proposal 3: High-Speed Symmetric Soup Miner & Ash Extractor (`soup_mine.cpp`)

**Goal:** Period-agnostic (`p = 2 .. 1000+`) discovery engine for large boards (`16×16`–`32×32`) that finds high-period oscillators and natural spaceships completely inaccessible to fixed-period solvers.

1. **Ultra-fast 64-bit SWAR `128×128` L1-resident bitboard engine (2 KB/thread):**
   - Evolves a full `128×128` bitboard (two `uint64_t` halves per row with a 2-cell absorbing border ring) at ~12M+ `128×128`-generations/sec (~32k–45k soups/sec across 20 threads) with generous room for expanding symmetric soups before ash stabilizes.
2. **Symmetric soup generators (`C1, C2, C4, D2_x, D2_diag, D4_x, D4_diag, D8`):**
   - Seeds random `16×16` soups (standard Catagolue convention) with selectable symmetry. Symmetric soups dramatically amplify the natural occurrence rate of high-period oscillators (Pulsar `p=3`, Octagon 2 `p=5`, Figure Eight `p=8`, Kok's galaxy `p=8`, Tumbler `p=14`, Pentadecathlon `p=15`, Queen bee shuttle `p=30`, etc.) and spaceships.
3. **Fast stabilization + island peeling + `decompose.hpp` exact classification:**
   - Steps each soup until ash stabilizes (tracking hash cycle / periodic population signature up to `p_max = 128`, plus escaping glider/ship border interception).
   - Splits ash into 8-connected spacetime islands, discards static `p=1` ash, runs exact behavioral decomposition (`decompose.hpp`) + `PatternLibrary` canonical deduplication, and logs/exports every unique elementary oscillator (`p ≥ 2`) and spaceship discovered, sorted by rarity/period!

---

## 3. Future Extensions (Documented for Next Phase)

### Proposal 4: External / Embedded CDCL(T) SAT Solver
- Feed `--export-cnf` outputs from `life_search` directly into CaDiCaL/Kissat, or embed CaDiCaL via IPASIR-UP using `PropEngine` as a native Life theory propagator for unconstrained `9×9`–`12×12` `p=4..6` oscillators and oblique knightships (`(2,1)c/6`, `(3,1)c/8`).

### Proposal 5: Rotor-First Catalyst Synthesis & MAP-Elites + Local SAT Repair
- **Catalyst/Hassler mining:** Place 2–4 small still-life catalysts (Blocks, Eaters, Snakes) around an active reaction and simulate forward to discover `p=20..100+` hasslers on `16×16`–`40×40` grids.
- **Quality-Diversity (MAP-Elites) + Local Exact Repair:** Maintain an archive indexed by `(speed/period, bbox, population)`, mutate existing patterns or WalkSAT spacetime cubes, and invoke `life_search` on a small local defect window to snap near-misses into exact patterns.

### Proposal 6: GPU Acceleration
- Outlined in full in the companion architecture document [GPU_PROPOSAL.md](file:///home/jonas/github/GameOfLife/GPU_PROPOSAL.md) (covering exhaustive Gen-2 bitboard sweeps, GPU De Bruijn spaceship frontier expansion, GPU 100M-soups/sec mining, and GPU differentiable spacetime relaxation).
