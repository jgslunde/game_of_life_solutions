#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <omp.h>

#include "decompose.hpp"

// ============================================================================
// ship_search — Unlimited-length De Bruijn / beam spaceship search for Conway's Game of Life
//
// Searches for orthogonal spaceships of speed dx*c/P (1 <= dx <= P/2, dy = 0) and arbitrary
// length by growing the ship one column slice (all P phases of one column) at a time,
// front to back. The search state is the last two slices; a ship is found when the state
// returns to the vacuum (two empty slices).
//   - Row-automaton column matcher (any width up to 16 stored bits, no lookup tables)
//   - Symmetries: none, even mirror, odd mirror, half-period glide reflection
//   - Pass A (step_dc == 0) + Pass B (step_dc == 1) backtracking-free slice expansion
//   - In-expansion lookahead: every new slice must admit a next column for each Pass A phase
//   - OpenMP breadth-first expansion with hash-partitioned parallel deduplication per depth
//   - Popcount beam (--beam K), optional depth-k dead-end filter (--lookahead k), time limit
//   - Independent unbounded-plane verification + decompose.hpp composite pruning
// ============================================================================

namespace ship {

constexpr int MAX_K = 16; // Max stored phases per slice (P <= 16 for none/even/odd, P <= 32 for glide)

enum class SymMode : int {
    None  = 0, // Asymmetric, full height H
    Even  = 1, // Even bilateral mirror, H = 2 * bits
    Odd   = 2, // Odd bilateral mirror,  H = 2 * bits - 1
    Glide = 3  // Half-period glide reflection (P even, dx even), K = P/2, full height H
};

const char* sym_name(SymMode m) {
    switch (m) {
        case SymMode::None:  return "none";
        case SymMode::Even:  return "even";
        case SymMode::Odd:   return "odd";
        case SymMode::Glide: return "glide";
    }
    return "none";
}

constexpr uint16_t rev_bits16(uint16_t x, int bits) {
    uint16_t r = 0;
    for (int i = 0; i < bits; ++i) r = static_cast<uint16_t>((r << 1) | ((x >> i) & 1u));
    return r;
}

constexpr int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

struct Config {
    int period = 3;
    int dx = 1;
    int width = 9;           // Transverse width (height H of a horizontal ship!)
    SymMode sym = SymMode::Odd;
    int max_len = 24;        // Max spaceship length (columns)
    size_t beam = 50000;     // Max states kept per depth (0 = exact BFS up to --max-mem-mb)
    size_t max_mem_mb = 512; // Hard memory safety ceiling in MB (prevents OOM!)
    size_t max_ships = 50;   // Stop once this many unique elementary ships are collected (0 = unlimited)
    int lookahead = 0;       // Depth of the dead-end filter applied before beam truncation (0 = off)
    bool no_gaps = false;    // Forbid an all-empty slice inside the ship (it must then close)
    double time_limit_s = 0; // Stop at the next safe point after this many seconds (0 = no limit)
    int threads = 0;
    bool prune_composites = true;
    bool strict_period = true;
    bool self_test = false;
    bool summary_only = false;
    bool compact_json = false;
    bool verbose = false;
    int print_limit = 15;
    std::string output_path;
};

// ============================================================================
// Column matcher: given columns r0, r1 at phase t and the column `target` that r1 must turn
// into one generation later, enumerate every right-hand neighbour column r2.
//
// Cell b of the next generation depends on rows b-1..b+1 of r0, r1 and r2. After fixing r2
// rows 0..b, only the pair (r2[b-1], r2[b]) matters for the remaining rows, so the valid r2
// form paths through a layered graph with 4 states per layer. A backward pass marks the
// states that can still be completed, so the forward enumeration never meets a dead end.
// Row 0 is the outer edge of the ship; row bits-1 is the mirror axis for even/odd symmetry.
// ============================================================================
struct ColRules {
    int H = 0;       // Full transverse height
    int bits = 0;    // Stored bits per column
    SymMode sym = SymMode::None;

    uint8_t row_ok[128];   // (r0 rows b-1..b+1, r1 rows b-1..b+1, target bit) -> valid (r2[b-1], r2[b], r2[b+1])
    uint8_t back[256][16]; // (row_ok mask of layer b, live states of layer b+1) -> live states of layer b
    uint8_t last[256];     // row_ok mask of the last layer -> live states, with r2[bits] set by the boundary

    void init(int h, SymMode s) {
        H = h;
        sym = s;
        if (s == SymMode::Even) bits = h / 2;
        else if (s == SymMode::Odd) bits = (h + 1) / 2;
        else bits = h;

        for (int ctx = 0; ctx < 128; ++ctx) {
            const int a = ctx & 7, m = (ctx >> 3) & 7, tb = ctx >> 6;
            uint8_t mask = 0;
            for (int x = 0; x < 8; ++x) {
                const int n = std::popcount(static_cast<unsigned>(a)) +
                              std::popcount(static_cast<unsigned>(m & 5)) +
                              std::popcount(static_cast<unsigned>(x));
                const int life = (n == 3 || (((m >> 1) & 1) && n == 2)) ? 1 : 0;
                if (life == tb) mask |= static_cast<uint8_t>(1u << x);
            }
            row_ok[ctx] = mask;
        }
        // A layer state is (r2[b-1], r2[b]) encoded as bit0 | bit1 << 1; a triple adds r2[b+1] as bit 2
        for (int ok = 0; ok < 256; ++ok) {
            for (int live_next = 0; live_next < 16; ++live_next) {
                uint8_t res = 0;
                for (int st = 0; st < 4; ++st) {
                    for (int x = 0; x < 2; ++x) {
                        const int tri = st | (x << 2);
                        if (((ok >> tri) & 1) && ((live_next >> (tri >> 1)) & 1)) res |= static_cast<uint8_t>(1u << st);
                    }
                }
                back[ok][live_next] = res;
            }
            uint8_t fin = 0;
            for (int st = 0; st < 4; ++st) {
                // r2 row `bits` mirrors row bits-1 (even), mirrors row bits-2 (odd), or is dead
                const int xn = (sym == SymMode::Even) ? (st >> 1) : (sym == SymMode::Odd ? (st & 1) : 0);
                if ((ok >> (st | (xn << 2))) & 1) fin |= static_cast<uint8_t>(1u << st);
            }
            last[ok] = fin;
        }
    }

    // Column with a guard row on each side: bit 0 = row -1 (dead), bits 1..bits = rows 0..bits-1,
    // bit bits+1 = row `bits` (mirror image for even/odd symmetry, dead otherwise).
    uint32_t extend(uint16_t r) const {
        uint32_t edge = 0;
        if (sym == SymMode::Even) edge = (r >> (bits - 1)) & 1u;
        else if (sym == SymMode::Odd && bits >= 2) edge = (r >> (bits - 2)) & 1u;
        return (static_cast<uint32_t>(r) << 1) | (edge << (bits + 1));
    }

    // Fills the per-layer masks and returns the live start states (state 0: r2[0]=0, state 2: r2[0]=1).
    int solve(uint16_t r0, uint16_t r1, uint16_t target, uint8_t* ok, uint8_t* live) const {
        const uint32_t e0 = extend(r0), e1 = extend(r1);
        for (int b = 0; b < bits; ++b) {
            ok[b] = row_ok[((e0 >> b) & 7u) | (((e1 >> b) & 7u) << 3) | (((target >> b) & 1u) << 6)];
        }
        uint8_t a = last[ok[bits - 1]];
        // Asymmetric/glide: row `bits` lies outside the ship, so no birth there (r0, r1, r2 all alive)
        if ((sym == SymMode::None || sym == SymMode::Glide) && (((r0 & r1) >> (bits - 1)) & 1u)) a &= 0b0011;
        live[bits - 1] = a;
        for (int b = bits - 2; b >= 0 && a; --b) {
            a = back[ok[b]][a];
            live[b] = a;
        }
        // Row -1 is outside the ship: r2[0] = 1 would give a birth there when r0[0] = r1[0] = 1
        return a & (((r0 & r1) & 1u) ? 0b0001 : 0b0101);
    }

    bool exists(uint16_t r0, uint16_t r1, uint16_t target) const {
        uint8_t ok[16], live[16];
        return solve(r0, r1, target, ok, live) != 0;
    }

    // Writes all valid r2 to `out`; returns false if there are none.
    bool match(uint16_t r0, uint16_t r1, uint16_t target, std::vector<uint16_t>& out) const {
        out.clear();
        uint8_t ok[16], live[16];
        const int start = solve(r0, r1, target, ok, live);
        if (!start) return false;
        auto walk = [&](auto&& self, int b, int st, uint32_t val) -> void {
            if (b == bits - 1) {
                out.push_back(static_cast<uint16_t>(val));
                return;
            }
            for (int x = 0; x < 2; ++x) {
                const int tri = st | (x << 2);
                if (((ok[b] >> tri) & 1) && ((live[b + 1] >> (tri >> 1)) & 1)) {
                    self(self, b + 1, tri >> 1, val | (static_cast<uint32_t>(x) << (b + 1)));
                }
            }
        };
        if (start & 1) walk(walk, 0, 0, 0u);
        if (start & 4) walk(walk, 0, 2, 1u);
        return true;
    }

    // Reference implementation (self-test only): evolve middle column r1 given neighbours r0, r2.
    // Returns -1 if a cell is born outside the top/bottom edge.
    int evolve_col(uint16_t r0, uint16_t r1, uint16_t r2) const {
        const uint32_t e0 = extend(r0), e1 = extend(r1), e2 = extend(r2);
        if ((r0 & r1 & r2) & 1u) return -1;
        if ((sym == SymMode::None || sym == SymMode::Glide) && (((r0 & r1 & r2) >> (bits - 1)) & 1u)) return -1;
        int out = 0;
        for (int b = 0; b < bits; ++b) {
            const int n = std::popcount((e0 >> b) & 7u) + std::popcount((e1 >> b) & 5u) + std::popcount((e2 >> b) & 7u);
            if (n == 3 || (((e1 >> (b + 1)) & 1u) && n == 2)) out |= 1 << b;
        }
        return out;
    }

    // Expand stored `bits`-bit column to full `H`-row bitmask
    uint32_t expand_full_col(uint16_t col) const {
        uint32_t full = 0;
        for (int b = 0; b < bits; ++b) {
            if ((col >> b) & 1u) {
                full |= (1u << b);
                if (sym == SymMode::Even) {
                    full |= (1u << (H - 1 - b));
                } else if (sym == SymMode::Odd && b < bits - 1) {
                    full |= (1u << (H - 1 - b));
                }
            }
        }
        return full;
    }
};

struct Slice {
    std::array<uint16_t, MAX_K> c{};
    bool operator==(const Slice& o) const = default;
};

struct DBState {
    Slice prev2;
    Slice prev1;
    bool operator==(const DBState& o) const = default;
};

struct Scratch {
    std::array<std::vector<uint16_t>, MAX_K> cand;
};

// ============================================================================
// Slice recurrence for one (P, dx, width, sym) search.
// Co-moving offsets ox[t] = floor(t*dx/P) give step_dc[t] = ox[t+1] - ox[t] in {0, 1}, and
//   Life(col[t][s-2], col[t][s-1], col[t][s]) = col[t+1][s-1+step_dc[t]].
// Pass A phases (step_dc == 0) take their target from the previous slice; Pass B phases
// (step_dc == 1) take it from the new slice's next phase, which is always a Pass A phase.
// ============================================================================
struct Recurrence {
    ColRules rules;
    int K = 0;
    bool glide = false;
    int nA = 0;                                    // Number of Pass A phases
    std::array<int, MAX_K> order{};                // Phase enumeration order: Pass A, then Pass B
    std::array<std::vector<int>, MAX_K> checks_at; // Lookahead checks decidable at enumeration position i
    std::array<std::vector<int>, MAX_K> b_checks_at; // Pass B phases whose target is fixed at position i
    const std::atomic<bool>* stop = nullptr;       // When set, every enumeration stops at once (time limit)

    void init(const Config& cfg) {
        rules.init(cfg.width, cfg.sym);
        glide = (cfg.sym == SymMode::Glide);
        K = glide ? cfg.period / 2 : cfg.period;
        std::array<int, MAX_K> step_dc{}, pos{};
        int n = 0;
        for (int t = 0; t < K; ++t) {
            step_dc[t] = floor_div((t + 1) * cfg.dx, cfg.period) - floor_div(t * cfg.dx, cfg.period);
            if (step_dc[t] == 0) order[n++] = t;
        }
        nA = n;
        for (int t = 0; t < K; ++t) if (step_dc[t] == 1) order[n++] = t;
        for (int i = 0; i < K; ++i) pos[order[i]] = i;
        // In the next step, Pass A phase t needs a column r2 with Life(prev1[t], cur[t], r2) = target(t, cur)
        for (int t = 0; t < K; ++t) {
            if (step_dc[t] == 0) checks_at[std::max(pos[t], pos[(t + 1) % K])].push_back(t);
        }
        // Pass B phase t needs some cur[t] with Life(p2[t], p1[t], cur[t]) = target(t, cur); its target
        // is a Pass A column, so this can be checked as soon as that column is chosen
        for (int t = 0; t < K; ++t) {
            if (step_dc[t] == 1) b_checks_at[pos[(t + 1) % K]].push_back(t);
        }
    }

    // Column of phase t+1 that phase t must evolve into (glide: phase K is phase 0 mirrored).
    uint16_t target(int t, const Slice& s) const {
        return (glide && t == K - 1) ? rev_bits16(s.c[0], rules.bits) : s.c[(t + 1) % K];
    }

    // Calls on_child(cur) for every slice `cur` that may follow (p2, p1) and has at most `max_pop`
    // live cells. Stops and returns true as soon as on_child returns true.
    // With nsplit > 1, the enumeration is cut into nsplit disjoint shares and only share `split`
    // is visited, so one node with many children can be expanded by several threads.
    // With a `budget`, every candidate tried costs one unit; when it runs out, expand stops and
    // returns true. It also stops and returns true once the `stop` flag is set.
    template <class F>
    bool expand(const Slice& p2, const Slice& p1, Scratch& sc, F&& on_child,
                int max_pop = 1 << 30, int split = 0, int nsplit = 1, size_t* budget = nullptr) const {
        // Candidate lists are sorted by population, so the loops below can stop at the first
        // candidate that no longer fits in max_pop
        auto by_pop = [](uint16_t a, uint16_t b) { return std::popcount(a) < std::popcount(b); };
        for (int i = 0; i < nA; ++i) {
            const int t = order[i];
            if (!rules.match(p2.c[t], p1.c[t], target(t, p1), sc.cand[t])) return false;
            std::sort(sc.cand[t].begin(), sc.cand[t].end(), by_pop);
        }
        // min_rest[i] = fewest live cells the Pass A positions after i can add
        std::array<int, MAX_K + 1> min_rest{};
        for (int i = nA - 1; i >= 0; --i) min_rest[i] = min_rest[i + 1] + std::popcount(sc.cand[order[i]][0]);
        if (min_rest[0] > max_pop) return false;
        // Shares are assigned round-robin at the first position whose number of partial
        // assignments reaches 4 * nsplit, so that every share gets work
        int split_pos = 0;
        if (nsplit > 1) {
            size_t prod = 1;
            for (; split_pos < nA - 1; ++split_pos) {
                prod *= sc.cand[order[split_pos]].size();
                if (prod >= 4 * static_cast<size_t>(nsplit)) break;
            }
        }
        size_t counter = 0;
        Slice cur{};
        auto rec = [&](auto&& self, int i, int pop) -> bool {
            if (i == nA) {
                for (int j = nA; j < K; ++j) {
                    const int t = order[j];
                    if (!rules.match(p2.c[t], p1.c[t], target(t, cur), sc.cand[t])) return false;
                    std::sort(sc.cand[t].begin(), sc.cand[t].end(), by_pop);
                }
            }
            if (i == K) return on_child(cur);
            const int t = order[i];
            for (uint16_t v : sc.cand[t]) {
                if (budget && (*budget)-- == 0) return true;
                if (stop && stop->load(std::memory_order_relaxed)) return true;
                const int new_pop = pop + std::popcount(v);
                if (new_pop + min_rest[i + 1] > max_pop) break;
                if (nsplit > 1 && i == split_pos && (counter++ % static_cast<size_t>(nsplit)) != static_cast<size_t>(split)) continue;
                cur.c[t] = v;
                bool ok = true;
                for (int u : b_checks_at[i]) {
                    if (!rules.exists(p2.c[u], p1.c[u], target(u, cur))) {
                        ok = false;
                        break;
                    }
                }
                for (int u : checks_at[i]) {
                    if (!ok) break;
                    if (!rules.exists(p1.c[u], cur.c[u], target(u, cur))) ok = false;
                }
                if (ok && self(self, i + 1, new_pop)) return true;
            }
            return false;
        };
        return rec(rec, 0, 0);
    }
};

bool is_zero(const Slice& s) { return s == Slice{}; }

uint32_t slice_pop(const Slice& s, int K) {
    uint32_t p = 0;
    for (int t = 0; t < K; ++t) p += static_cast<uint32_t>(std::popcount(s.c[t]));
    return p;
}

uint64_t hash_state(const Slice& a, const Slice& b, int K) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int t = 0; t < K; ++t) {
        h ^= (static_cast<uint64_t>(a.c[t]) << 16) | b.c[t];
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 29;
    }
    h ^= h >> 32;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

// True if (p2, p1) can be extended by k more slices, or returns to the vacuum within them.
// Also true if the check runs out of `budget` (candidates tried), so a hard case is kept.
bool extendable(const Recurrence& rec, const Slice& p2, const Slice& p1, int k, bool no_gaps, Scratch* sc,
                size_t& budget) {
    if (k == 0) return true;
    const bool p1_zero = is_zero(p1);
    return rec.expand(p2, p1, sc[0], [&](const Slice& cur) {
        if (p1_zero && is_zero(cur)) return true;
        if (p1_zero && no_gaps) return false;
        return extendable(rec, p1, cur, k - 1, no_gaps, sc + 1, budget);
    }, 1 << 30, 0, 1, &budget);
}

struct FrontierNode {
    DBState st;
    uint64_t parent = 0;
    uint64_t hash = 0;
    uint32_t score = 0;
};

struct HistoryNode {
    Slice cur;
    uint64_t parent = 0;
};

struct DiscoveredShip {
    int period = 0;
    int dx = 0;
    int dy = 0;
    int width = 0;      // Tight world bounding box width across all phases (horizontal length!)
    int height = 0;     // Tight world bounding box height across all phases
    int min_w = 0;
    int min_h = 0;
    int min_pop = 0;
    int max_pop = 0;
    int components = 1;
    bool elementary = true;
    std::string canon_key;
    std::vector<int> component_periods;
    std::vector<gol_decomp::CellList> phases; // Normalized phase 0..P-1 inside width x height
};

std::string velocity_label(int dx, int dy, int period) {
    int adx = std::abs(dx), ady = std::abs(dy);
    int speed_num = std::max(adx, ady);
    int g = std::gcd(speed_num, period);
    std::ostringstream oss;
    if (adx == 0 || ady == 0) {
        if (speed_num / g == 1) oss << "c/" << (period / g) << " orth";
        else oss << (speed_num / g) << "c/" << (period / g) << " orth";
    } else if (adx == ady) {
        if (speed_num / g == 1) oss << "c/" << (period / g) << " diag";
        else oss << (speed_num / g) << "c/" << (period / g) << " diag";
    } else {
        oss << "(" << adx << "," << ady << ")c/" << period << " oblique";
    }
    return oss.str();
}

std::string cells_to_hex(const gol_decomp::CellList& pts, int W, int H) {
    const int nbits = W * H;
    const int nwords = (nbits + 63) / 64;
    std::vector<uint64_t> words(nwords, 0);
    for (const auto& [r, c] : pts) {
        if (r >= 0 && r < H && c >= 0 && c < W) {
            int idx = r * W + c;
            words[idx >> 6] |= (1ULL << (idx & 63));
        }
    }
    int top = nwords - 1;
    while (top > 0 && words[top] == 0) --top;
    std::ostringstream oss;
    oss << "0x" << std::hex << words[top];
    for (int i = top - 1; i >= 0; --i) {
        oss << std::setw(16) << std::setfill('0') << words[i];
    }
    return oss.str();
}

void write_ship_json(const Config& cfg,
                     const std::vector<DiscoveredShip>& ships,
                     double elapsed_ms,
                     std::ostream& os) {
    const bool pretty = !cfg.compact_json;
    const char* nl = pretty ? "\n" : "";
    const char* sp = pretty ? " " : "";
    const char* i1 = pretty ? "  " : "";
    const char* i2 = pretty ? "    " : "";
    const char* i3 = pretty ? "      " : "";

    int max_w = 1, max_h = 1;
    for (const auto& s : ships) {
        max_w = std::max(max_w, s.width);
        max_h = std::max(max_h, s.height);
    }
    const bool fit_u53 = (max_w * max_h <= 53);

    os << "{" << nl;
    os << i1 << "\"width\":" << sp << max_w << "," << nl;
    os << i1 << "\"height\":" << sp << max_h << "," << nl;
    os << i1 << "\"boundary\":" << sp << "\"infinite\"," << nl;
    os << i1 << "\"torus\":" << sp << "false," << nl;
    os << i1 << "\"mode\":" << sp << "\"spaceship\"," << nl;
    os << i1 << "\"patternFilter\":" << sp << "\"spaceships\"," << nl;
    os << i1 << "\"searchEngine\":" << sp << "\"ship_search_debruijn\"," << nl;
    os << i1 << "\"searchWidth\":" << sp << cfg.width << "," << nl;
    os << i1 << "\"searchMaxLen\":" << sp << cfg.max_len << "," << nl;
    os << i1 << "\"searchSym\":" << sp << "\"" << sym_name(cfg.sym) << "\"," << nl;
    os << i1 << "\"beamWidth\":" << sp << cfg.beam << "," << nl;
    os << i1 << "\"symmetryDedup\":" << sp << "true," << nl;
    os << i1 << "\"pruned\":" << sp << (cfg.prune_composites ? "true" : "false") << "," << nl;
    os << i1 << "\"hasBasins\":" << sp << "false," << nl;
    os << i1 << "\"bitOrder\":" << sp << "\"row-major: bit (row * width + col) is cell (row, col)\"," << nl;
    os << i1 << "\"patternCount\":" << sp << ships.size() << "," << nl;
    os << i1 << "\"elementaryCycles\":" << sp << ships.size() << "," << nl;
    os << std::fixed << std::setprecision(2);
    os << i1 << "\"runtimeMs\":" << sp << elapsed_ms << "," << nl;
    os << i1 << "\"cycles\":" << sp << "[" << nl;

    for (size_t i = 0; i < ships.size(); ++i) {
        const auto& s = ships[i];
        std::string hex0 = cells_to_hex(s.phases[0], max_w, max_h);
        os << i2 << "{" << nl;
        os << i3 << "\"id\":" << sp << (i + 1) << "," << nl;
        os << i3 << "\"period\":" << sp << s.period << "," << nl;
        os << i3 << "\"dx\":" << sp << s.dx << "," << nl;
        os << i3 << "\"dy\":" << sp << s.dy << "," << nl;
        os << i3 << "\"speed\":" << sp << "\"" << velocity_label(s.dx, s.dy, s.period) << "\"," << nl;
        os << i3 << "\"bboxWidth\":" << sp << s.width << "," << nl;
        os << i3 << "\"bboxHeight\":" << sp << s.height << "," << nl;
        os << i3 << "\"minBoard\":" << sp << "[" << s.min_w << "," << sp << s.min_h << "]," << nl;
        os << i3 << "\"alive\":" << sp << s.min_pop << "," << nl;
        os << i3 << "\"cycleMinAlive\":" << sp << s.min_pop << "," << nl;
        os << i3 << "\"cycleMaxAlive\":" << sp << s.max_pop << "," << nl;
        if (fit_u53) {
            uint64_t m0 = std::stoull(hex0, nullptr, 16);
            os << i3 << "\"mask\":" << sp << m0 << "," << nl;
            os << i3 << "\"cycleMask\":" << sp << m0 << "," << nl;
        }
        os << i3 << "\"maskHex\":" << sp << "\"" << hex0 << "\"," << nl;
        os << i3 << "\"cycleMaskHex\":" << sp << "\"" << hex0 << "\"," << nl;
        os << i3 << "\"elementary\":" << sp << (s.elementary ? "true" : "false") << "," << nl;
        os << i3 << "\"components\":" << sp << s.components << "," << nl;
        os << i3 << "\"componentPeriods\":" << sp << "[";
        for (size_t k = 0; k < s.component_periods.size(); ++k) {
            if (k > 0) os << "," << sp;
            os << s.component_periods[k];
        }
        os << "]," << nl;
        if (fit_u53) {
            os << i3 << "\"phases\":" << sp << "[";
            for (size_t p = 0; p < s.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                os << std::stoull(cells_to_hex(s.phases[p], max_w, max_h), nullptr, 16);
            }
            os << "]";
        } else {
            os << i3 << "\"phaseHex\":" << sp << "[";
            for (size_t p = 0; p < s.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                os << "\"" << cells_to_hex(s.phases[p], max_w, max_h) << "\"";
            }
            os << "]";
        }
        if (!cfg.compact_json || !fit_u53) {
            os << "," << nl << i3 << "\"grids\":" << sp << "[";
            for (size_t p = 0; p < s.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                std::vector<std::string> g(max_h, std::string(max_w, '.'));
                for (const auto& [r, c] : s.phases[p]) {
                    if (r >= 0 && r < max_h && c >= 0 && c < max_w) g[r][c] = '#';
                }
                os << "[";
                for (int r = 0; r < max_h; ++r) {
                    if (r > 0) os << ",";
                    os << "\"" << g[r] << "\"";
                }
                os << "]";
            }
            os << "]";
        }
        os << nl << i2 << "}" << (i + 1 < ships.size() ? "," : "") << nl;
    }
    os << i1 << "]" << nl << "}" << nl;
}

// Checks the row-automaton matcher against brute-force column evolution for every symmetry.
bool self_test() {
    for (SymMode sm : {SymMode::None, SymMode::Even, SymMode::Odd, SymMode::Glide}) {
        for (int h : {1, 2, 3, 4, 5, 6, 7, 10, 11, 12}) {
            if ((sm == SymMode::Even && h % 2 != 0) || (sm == SymMode::Odd && (h % 2 == 0 || h < 3))) continue;
            ColRules cr;
            cr.init(h, sm);
            if (cr.bits > 7) continue;
            const uint32_t M = 1u << cr.bits;
            std::vector<std::vector<uint16_t>> brute(static_cast<size_t>(M) * M * M);
            for (uint32_t r0 = 0; r0 < M; ++r0) {
                for (uint32_t r1 = 0; r1 < M; ++r1) {
                    for (uint32_t r2 = 0; r2 < M; ++r2) {
                        const int tgt = cr.evolve_col(static_cast<uint16_t>(r0), static_cast<uint16_t>(r1),
                                                      static_cast<uint16_t>(r2));
                        if (tgt >= 0) brute[(r0 * M + r1) * M + static_cast<uint32_t>(tgt)].push_back(static_cast<uint16_t>(r2));
                    }
                }
            }
            std::vector<uint16_t> got;
            for (uint32_t r0 = 0; r0 < M; ++r0) {
                for (uint32_t r1 = 0; r1 < M; ++r1) {
                    for (uint32_t tgt = 0; tgt < M; ++tgt) {
                        const auto& want = brute[(r0 * M + r1) * M + tgt];
                        const bool any = cr.match(static_cast<uint16_t>(r0), static_cast<uint16_t>(r1),
                                                  static_cast<uint16_t>(tgt), got);
                        std::sort(got.begin(), got.end());
                        const bool ex = cr.exists(static_cast<uint16_t>(r0), static_cast<uint16_t>(r1),
                                                  static_cast<uint16_t>(tgt));
                        if (got != want || any != !want.empty() || ex != !want.empty()) {
                            std::cerr << "[self-test] mismatch sym=" << sym_name(sm) << " h=" << h << " r0=" << r0
                                      << " r1=" << r1 << " tgt=" << tgt << "\n";
                            return false;
                        }
                    }
                }
            }
        }
    }
    std::cout << "[self-test] PASS: row-automaton matcher agrees with brute-force evolution across None/Even/Odd/Glide!\n";
    return true;
}

// Rebuilds the ship from its front-to-back slices, flips it to fly rightward, and independently
// simulates it on the unbounded plane. Returns nothing if it does not repeat with the requested
// period and offset.
std::optional<DiscoveredShip> verify_ship(std::vector<Slice> cols, const Config& cfg, const ColRules& rules) {
    while (!cols.empty() && is_zero(cols.back())) cols.pop_back();
    size_t first_nz = 0;
    while (first_nz < cols.size() && is_zero(cols[first_nz])) ++first_nz;
    if (first_nz >= cols.size()) return std::nullopt;
    const int L = static_cast<int>(cols.size() - first_nz);
    const int P = cfg.period;

    // Phase 0 cells, mirrored horizontally so the ship flies RIGHTWARD (+DX, 0)
    gol_decomp::CellList s0;
    for (int c = 0; c < L; ++c) {
        const uint32_t col_mask = rules.expand_full_col(cols[first_nz + c].c[0]);
        for (int r = 0; r < cfg.width; ++r) {
            if ((col_mask >> r) & 1u) s0.push_back({r, L - 1 - c});
        }
    }
    if (s0.empty()) return std::nullopt;
    std::sort(s0.begin(), s0.end());

    auto norm_box = [](const gol_decomp::CellList& pts, int& mr, int& mc, int& bw, int& bh) {
        mr = pts[0].first; int xr = mr;
        mc = pts[0].second; int xc = mc;
        for (const auto& [r, c] : pts) {
            mr = std::min(mr, r); xr = std::max(xr, r);
            mc = std::min(mc, c); xc = std::max(xc, c);
        }
        bw = xc - mc + 1;
        bh = xr - mr + 1;
        gol_decomp::CellList out;
        out.reserve(pts.size());
        for (const auto& [r, c] : pts) out.push_back({r - mr, c - mc});
        return out;
    };

    int r0, c0, w0, h0;
    auto n0 = norm_box(s0, r0, c0, w0, h0);
    std::vector<gol_decomp::CellList> world_phases{s0};
    gol_decomp::CellList cur = s0;
    int true_p = 0, true_dx = 0, true_dy = 0;
    int max_pw = w0, max_ph = h0;
    int min_pop = static_cast<int>(s0.size()), max_pop = min_pop;
    for (int step = 1; step <= P; ++step) {
        cur = gol_decomp::detail::step_cells(cur, gol_decomp::BoundaryMode::Infinite, 0, 0);
        if (cur.empty()) return std::nullopt;
        int rr, cc, ww, hh;
        auto nc = norm_box(cur, rr, cc, ww, hh);
        if (nc == n0) {
            true_p = step;
            true_dx = cc - c0;
            true_dy = rr - r0;
            break;
        }
        if (step < P) {
            world_phases.push_back(cur);
            max_pw = std::max(max_pw, ww);
            max_ph = std::max(max_ph, hh);
            const int pop = static_cast<int>(cur.size());
            min_pop = std::min(min_pop, pop);
            max_pop = std::max(max_pop, pop);
        }
    }
    if (true_p == 0 || true_dx != cfg.dx || true_dy != 0) return std::nullopt;
    if (cfg.strict_period && true_p != P) return std::nullopt;

    const auto dec = gol_decomp::decompose_from_phase0(s0, true_p, true_dx, true_dy, gol_decomp::BoundaryMode::Infinite);

    // Canonical phase 0 = phase with the fewest live cells
    int best_t = 0;
    for (int t = 1; t < true_p; ++t) {
        if (world_phases[t].size() < world_phases[best_t].size()) best_t = t;
    }
    DiscoveredShip ship;
    ship.period = true_p;
    ship.dx = true_dx;
    ship.dy = true_dy;
    ship.width = max_pw;
    ship.height = max_ph;
    ship.min_w = dec.min_w;
    ship.min_h = dec.min_h;
    ship.min_pop = min_pop;
    ship.max_pop = max_pop;
    ship.components = dec.components;
    ship.elementary = dec.elementary;
    ship.canon_key = dec.canon_key;
    ship.component_periods = dec.component_periods;
    for (int k = 0; k < true_p; ++k) {
        int mr, mc, bw, bh;
        ship.phases.push_back(norm_box(world_phases[(best_t + k) % true_p], mr, mc, bw, bh));
    }
    return ship;
}

// Merges per-thread candidate lists into one list without duplicate states. Candidates are
// scattered into hash partitions; each partition is then sorted and deduplicated in parallel.
// Of several candidates with the same state, the one with the smallest parent index is kept.
std::vector<FrontierNode> dedup_candidates(std::vector<std::vector<FrontierNode>>& t_next) {
    constexpr int NP = 256;
    const int nt = static_cast<int>(t_next.size());
    // part_off[p * nt + tid] = start of thread tid's share of partition p
    std::vector<size_t> part_off(static_cast<size_t>(NP) * nt + 1, 0);
    #pragma omp parallel for schedule(static)
    for (int tid = 0; tid < nt; ++tid) {
        for (const auto& fn : t_next[tid]) ++part_off[1 + (fn.hash >> 56) * nt + tid];
    }
    std::partial_sum(part_off.begin(), part_off.end(), part_off.begin());

    std::vector<FrontierNode> cand(part_off.back());
    #pragma omp parallel for schedule(static)
    for (int tid = 0; tid < nt; ++tid) {
        std::vector<size_t> pos(NP);
        for (int p = 0; p < NP; ++p) pos[p] = part_off[static_cast<size_t>(p) * nt + tid];
        for (const auto& fn : t_next[tid]) cand[pos[fn.hash >> 56]++] = fn;
        std::vector<FrontierNode>().swap(t_next[tid]);
    }

    std::vector<size_t> kept(NP + 1, 0);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < NP; ++p) {
        auto b = cand.begin() + static_cast<std::ptrdiff_t>(part_off[static_cast<size_t>(p) * nt]);
        auto e = cand.begin() + static_cast<std::ptrdiff_t>(part_off[static_cast<size_t>(p + 1) * nt]);
        std::sort(b, e, [](const FrontierNode& x, const FrontierNode& y) {
            if (x.hash != y.hash) return x.hash < y.hash;
            const int c = std::memcmp(&x.st, &y.st, sizeof(DBState));
            if (c != 0) return c < 0;
            return x.parent < y.parent;
        });
        kept[p + 1] = static_cast<size_t>(
            std::unique(b, e, [](const FrontierNode& x, const FrontierNode& y) { return x.st == y.st; }) - b);
    }
    std::partial_sum(kept.begin(), kept.end(), kept.begin());

    std::vector<FrontierNode> out(kept.back());
    #pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < NP; ++p) {
        std::copy_n(cand.begin() + static_cast<std::ptrdiff_t>(part_off[static_cast<size_t>(p) * nt]),
                    kept[p + 1] - kept[p], out.begin() + static_cast<std::ptrdiff_t>(kept[p]));
    }
    return out;
}

struct SearchResult {
    std::vector<DiscoveredShip> ships;
    size_t states_explored = 0;
    size_t raw_closures = 0;
    size_t pruned_composites = 0;
    size_t pruned_duplicates = 0;
    int depth_reached = 0;
    bool hit_mem_cap = false;
    bool timed_out = false;
    double elapsed_ms = 0.0;
};

SearchResult run_debruijn_search(const Config& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto elapsed_s = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    SearchResult res;

    const int P = cfg.period;
    const int DX = cfg.dx;
    if (DX <= 0 || 2 * DX > P) {
        std::cerr << "Invalid orthogonal spaceship speed: require 1 <= dx <= period / 2.\n";
        return res;
    }
    if (cfg.sym == SymMode::Even && cfg.width % 2 != 0) {
        std::cerr << "--sym=even requires even --width.\n";
        return res;
    }
    if (cfg.sym == SymMode::Odd && (cfg.width % 2 == 0 || cfg.width < 3)) {
        std::cerr << "--sym=odd requires odd --width >= 3.\n";
        return res;
    }
    if (cfg.sym == SymMode::Glide && (P % 2 != 0 || DX % 2 != 0)) {
        std::cerr << "--sym=glide requires even --period and even --dx.\n";
        return res;
    }
    Recurrence rec;
    rec.init(cfg);
    const int K = rec.K;
    if (K > MAX_K || rec.rules.bits > 16) {
        std::cerr << "Stored phase count K=" << K << " (max " << MAX_K << ") or column bits=" << rec.rules.bits
                  << " (max 16) too large.\n";
        return res;
    }
    const int nt = cfg.threads > 0 ? cfg.threads : omp_get_max_threads();
    omp_set_num_threads(nt);

    // Time limit: a watchdog thread raises `stop`, which every enumeration loop polls
    std::atomic<bool> stop{false}, finished{false};
    rec.stop = &stop;
    std::thread watchdog([&] {
        while (!finished.load() && !(cfg.time_limit_s > 0 && elapsed_s() > cfg.time_limit_s)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!finished.load()) stop.store(true);
    });

    // Memory budget: history <= 1/2, candidate lists (stored twice while deduplicating) <= 1/4
    const size_t max_mem_bytes = std::max<size_t>(64, cfg.max_mem_mb) * 1024ULL * 1024ULL;
    const size_t max_cands_per_depth = std::max<size_t>(100000, max_mem_bytes / 8 / sizeof(FrontierNode));
    const size_t max_frontier_by_mem = std::max<size_t>(50000, max_mem_bytes / 4 / (sizeof(FrontierNode) + sizeof(HistoryNode)));
    const size_t effective_beam = (cfg.beam > 0) ? std::min(cfg.beam, max_frontier_by_mem) : max_frontier_by_mem;

    // history[d][i] = slice at depth d of frontier node i, plus its parent index at depth d-1
    std::vector<std::vector<HistoryNode>> history;
    history.push_back({HistoryNode{}});
    std::vector<FrontierNode> curr_level(1);
    size_t total_history_bytes = sizeof(HistoryNode);

    std::unordered_set<std::string> seen_canon;
    std::vector<Scratch> scratch(static_cast<size_t>(nt) * (cfg.lookahead + 1));
    // Candidates generated per beam slot: enough that ~1.5x the beam survives the dead-end filter
    // (the survival rate measured at the previous depth sets it)
    double pool_factor = cfg.lookahead > 0 ? 4.0 : 1.0;
    int prev_cut = 0; // Score cutoff used at the previous depth (first trial cutoff for the next one)

    const int max_depth = cfg.max_len + 2;
    for (int depth = 1; depth <= max_depth; ++depth) {
        if (curr_level.empty()) break;
        if (cfg.max_ships > 0 && res.ships.size() >= cfg.max_ships) break;
        if (total_history_bytes >= max_mem_bytes / 2) {
            res.hit_mem_cap = true;
            break;
        }
        res.depth_reached = depth;
        const size_t n_prev = curr_level.size();

        // A small frontier (e.g. the root) is split into nsplit work items per node
        const size_t nsplit = std::max<size_t>(1, 4 * static_cast<size_t>(nt) / n_prev);
        const size_t n_items = n_prev * nsplit;
        std::atomic<bool> capped{false};
        const auto t_depth = Clock::now();

        // 1. Score cutoff. Child score = 3 * pop(cur) + 2 * pop(prev1). If the beam will truncate,
        //    count the children of every 32nd work item by score, and choose the smallest cutoff
        //    that leaves about twice the pool the beam selects from (duplicates are not counted).
        //    The count itself is bounded by a trial cutoff, raised in small steps (one cell = 3 points
        //    near zero) until enough children are seen, because a sparse node (e.g. the root) can have
        //    astronomically many children and their number grows steeply with the cutoff.
        constexpr int MAX_SCORE = 5 * MAX_K * 16;
        int max_score = 1 << 30;
        if (cfg.beam > 0 && n_items >= 16) {
            const size_t stride = std::clamp<size_t>(n_items / 16, 1, 32);
            const size_t pool = static_cast<size_t>(static_cast<double>(effective_beam) * pool_factor);
            for (int trial = std::max(0, prev_cut - 12); trial < MAX_SCORE && max_score > MAX_SCORE; trial += 3 + trial / 8) {
                std::vector<std::vector<uint64_t>> t_hist(nt, std::vector<uint64_t>(MAX_SCORE + 1, 0));
                #pragma omp parallel
                {
                    auto& hist = t_hist[omp_get_thread_num()];
                    Scratch& sc = scratch[static_cast<size_t>(omp_get_thread_num()) * (cfg.lookahead + 1)];
                    #pragma omp for schedule(dynamic, 1)
                    for (size_t item = stride / 2; item < n_items; item += stride) {
                        const DBState& st = curr_level[item / nsplit].st;
                        const uint32_t prev_pop = slice_pop(st.prev1, K);
                        rec.expand(st.prev2, st.prev1, sc, [&](const Slice& cur) {
                            ++hist[slice_pop(cur, K) * 3u + prev_pop * 2u];
                            return false;
                        }, floor_div(trial - 2 * static_cast<int>(prev_pop), 3), static_cast<int>(item % nsplit),
                           static_cast<int>(nsplit));
                    }
                }
                if (stop.load()) break;
                uint64_t cum = 0;
                for (int s = 0; s <= trial; ++s) {
                    for (const auto& h : t_hist) cum += h[s];
                    if (cum * stride >= 2 * pool) {
                        max_score = s;
                        break;
                    }
                }
            }
            if (max_score <= MAX_SCORE) prev_cut = max_score;
        }
        const double t_cut = std::chrono::duration<double>(Clock::now() - t_depth).count();

        // 2. Expand every frontier node into its children below the cutoff (closures are recorded separately)
        std::vector<std::vector<FrontierNode>> t_next(nt);
        std::vector<std::vector<uint64_t>> t_hits(nt);
        std::atomic<size_t> produced{0};
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& out = t_next[tid];
            auto& hits = t_hits[tid];
            Scratch& sc = scratch[static_cast<size_t>(tid) * (cfg.lookahead + 1)];
            #pragma omp for schedule(dynamic, 16)
            for (size_t item = 0; item < n_items; ++item) {
                if (stop.load(std::memory_order_relaxed)) continue;
                const size_t idx = item / nsplit;
                const DBState& st = curr_level[idx].st;
                const bool prev_zero = is_zero(st.prev1);
                if (prev_zero && depth > 1 && item % nsplit == 0) {
                    // Back to the vacuum: a spaceship closes here if a second empty slice may follow,
                    // i.e. if no column of prev2 gives birth in the empty column next to it
                    bool closes = true;
                    for (int t = 0; t < K && closes; ++t) closes = rec.rules.evolve_col(st.prev2.c[t], 0, 0) == 0;
                    if (closes) hits.push_back(idx);
                }
                // After an empty slice, the rest of the search restarts almost from scratch
                if (prev_zero && depth > 1 && cfg.no_gaps) continue;
                const uint32_t prev_pop = slice_pop(st.prev1, K);
                const int max_pop = floor_div(max_score - 2 * static_cast<int>(prev_pop), 3);
                rec.expand(st.prev2, st.prev1, sc, [&](const Slice& cur) {
                    if (prev_zero && is_zero(cur)) return false; // Closure, handled above
                    if (capped.load(std::memory_order_relaxed)) return true;
                    out.push_back(FrontierNode{DBState{st.prev1, cur}, idx, hash_state(st.prev1, cur, K),
                                               slice_pop(cur, K) * 3u + prev_pop * 2u});
                    if ((out.size() & 1023u) == 0u &&
                        produced.fetch_add(1024, std::memory_order_relaxed) + 1024 >= max_cands_per_depth) {
                        capped.store(true, std::memory_order_relaxed);
                    }
                    return false;
                }, max_pop, static_cast<int>(item % nsplit), static_cast<int>(nsplit));
            }
        }
        if (capped.load()) res.hit_mem_cap = true;
        const double t_expand = std::chrono::duration<double>(Clock::now() - t_depth).count();

        // 3. Verify the spaceships that closed at this depth (in parallel), then deduplicate them
        std::vector<std::vector<Slice>> paths;
        for (const auto& hits : t_hits) {
            for (uint64_t idx : hits) {
                std::vector<Slice> cols;
                for (int d = depth - 1; d >= 1; --d) {
                    cols.push_back(history[d][idx].cur);
                    idx = history[d][idx].parent;
                }
                std::reverse(cols.begin(), cols.end());
                paths.push_back(std::move(cols));
            }
        }
        std::vector<std::optional<DiscoveredShip>> verified(paths.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < paths.size(); ++i) verified[i] = verify_ship(paths[i], cfg, rec.rules);
        const size_t n_ships_before = res.ships.size();
        for (auto& v : verified) {
            ++res.raw_closures;
            if (!v) continue;
            if (cfg.prune_composites && !v->elementary) {
                ++res.pruned_composites;
            } else if (!seen_canon.insert(v->canon_key).second) {
                ++res.pruned_duplicates;
            } else if (cfg.max_ships == 0 || res.ships.size() < cfg.max_ships) {
                res.ships.push_back(std::move(*v));
            }
        }
        // Save the ships found so far, so they survive if the run is killed
        if (res.ships.size() > n_ships_before && !cfg.output_path.empty() && cfg.output_path != "-") {
            const std::string tmp = cfg.output_path + ".tmp";
            {
                std::ofstream ofs(tmp, std::ios::binary);
                write_ship_json(cfg, res.ships, elapsed_s() * 1000.0, ofs);
            }
            std::rename(tmp.c_str(), cfg.output_path.c_str());
        }
        if (stop.load()) {
            res.timed_out = true;
            break;
        }

        // 4. Per-depth deduplication (never across depths: a longer ship may share a tail state with a
        //    shorter one, e.g. MWSS/HWSS vs LWSS)
        size_t n_cands = 0;
        for (const auto& v : t_next) n_cands += v.size();
        std::vector<FrontierNode> next_level = dedup_candidates(t_next);
        res.states_explored += next_level.size();
        const size_t n_unique = next_level.size();
        const double t_dedup = std::chrono::duration<double>(Clock::now() - t_depth).count();

        // 5. Beam: keep the sparsest states (ties broken by hash, so the choice is deterministic).
        //    With --lookahead, states are tested in order of score, in chunks, and only states that
        //    can be extended by `lookahead` more slices are kept, until the beam is full.
        auto by_score = [](const FrontierNode& a, const FrontierNode& b) {
            return a.score != b.score ? a.score < b.score : a.hash < b.hash;
        };
        if (next_level.size() > effective_beam) {
            if (cfg.beam == 0) res.hit_mem_cap = true;
            if (cfg.lookahead > 0) {
                size_t done = 0, kept = 0;
                while (kept < effective_beam && done < next_level.size() && !stop.load()) {
                    const size_t want = static_cast<size_t>(static_cast<double>(effective_beam - kept) * pool_factor);
                    const size_t chunk = std::min(next_level.size() - done, std::max<size_t>(want, 4096));
                    const auto b = next_level.begin() + static_cast<std::ptrdiff_t>(done);
                    std::nth_element(b, b + static_cast<std::ptrdiff_t>(chunk) - 1, next_level.end(), by_score);
                    std::vector<uint8_t> keep(chunk, 0);
                    #pragma omp parallel
                    {
                        Scratch* sc = &scratch[static_cast<size_t>(omp_get_thread_num()) * (cfg.lookahead + 1)];
                        #pragma omp for schedule(dynamic, 64)
                        for (size_t i = 0; i < chunk; ++i) {
                            if (stop.load(std::memory_order_relaxed)) continue;
                            const DBState& st = next_level[done + i].st;
                            size_t budget = 20000;
                            keep[i] = extendable(rec, st.prev2, st.prev1, cfg.lookahead, cfg.no_gaps, sc, budget);
                        }
                    }
                    for (size_t i = 0; i < chunk; ++i) {
                        if (keep[i]) next_level[kept++] = next_level[done + i];
                    }
                    done += chunk;
                }
                if (stop.load()) {
                    res.timed_out = true;
                    break;
                }
                const double survival = std::max(1e-4, static_cast<double>(kept) / static_cast<double>(done));
                pool_factor = std::clamp(1.5 / survival, 1.0, 64.0);
                next_level.resize(kept);
            }
            if (next_level.size() > effective_beam) {
                std::nth_element(next_level.begin(), next_level.begin() + static_cast<std::ptrdiff_t>(effective_beam),
                                 next_level.end(), by_score);
                next_level.resize(effective_beam);
            }
        }

        std::vector<HistoryNode> h_level(next_level.size());
        for (size_t i = 0; i < next_level.size(); ++i) h_level[i] = HistoryNode{next_level[i].st.prev1, next_level[i].parent};
        total_history_bytes += h_level.size() * sizeof(HistoryNode);
        history.push_back(std::move(h_level));
        curr_level = std::move(next_level);

        if (cfg.verbose) {
            const double t_all = std::chrono::duration<double>(Clock::now() - t_depth).count();
            std::cerr << "[depth " << std::setw(3) << depth << "] expanded=" << n_prev << " cut=" << max_score
                      << " cands=" << n_cands << " unique=" << n_unique << " kept=" << curr_level.size()
                      << " closures=" << paths.size() << " ships=" << res.ships.size() << std::fixed
                      << std::setprecision(2) << " t=" << elapsed_s() << "s (cut " << t_cut << " expand "
                      << t_expand - t_cut << " dedup " << t_dedup - t_expand << " beam " << t_all - t_dedup << ")\n";
        }
    }

    std::sort(res.ships.begin(), res.ships.end(), [](const DiscoveredShip& a, const DiscoveredShip& b) {
        if (a.min_pop != b.min_pop) return a.min_pop < b.min_pop;
        int aa = a.width * a.height, ba = b.width * b.height;
        if (aa != ba) return aa < ba;
        return a.canon_key < b.canon_key;
    });

    finished.store(true);
    watchdog.join();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " -p PERIOD --dx DX --width H [options]\n\n"
        << "Unlimited-length De Bruijn / beam spaceship search.\n\n"
        << "Options:\n"
        << "  -p, --period P       Spaceship period P (e.g. 3 for c/3, 4 for c/2 or c/4, 10 for c/10)\n"
        << "  --dx N               Orthogonal displacement per period (1 <= dx <= P/2)\n"
        << "  -w, --width H        Transverse ship width / height H (up to 16 stored bits per column)\n"
        << "  --sym=TYPE           Symmetry: none | even | odd | glide (default: odd)\n"
        << "  --max-len L          Maximum ship length in columns (default: 24)\n"
        << "  --beam K             Max states kept per depth (default: 50000; 0 = exact up to mem cap)\n"
        << "  --lookahead D        Drop states with no D-slice continuation before beam truncation (default: 0)\n"
        << "  --no-gaps            Forbid an all-empty column slice inside the ship (avoids restart blow-up)\n"
        << "  --max-mem-mb M       Hard memory safety cap in MB (default: 512)\n"
        << "  --time-limit S       Stop after S seconds and report the ships found so far\n"
        << "  --max-ships M        Stop after finding M unique elementary ships (0 = all, default: 50)\n"
        << "  --no-prune           Keep composite flotillas too\n"
        << "  -o, --output FILE    Export viewer-compatible JSON\n"
        << "  --compact-json       Minify JSON\n"
        << "  --threads N          Worker threads (default: OMP_NUM_THREADS or all cores)\n"
        << "  --limit N            Max ships to print (default: 15)\n"
        << "  --summary            Print summary only\n"
        << "  --verbose            Print per-depth progress to stderr\n"
        << "  --self-test          Verify the column matcher against brute-force evolution\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if ((a == "-p" || a == "--period") && i + 1 < argc) {
            cfg.period = std::stoi(argv[++i]);
        } else if (a.rfind("--period=", 0) == 0) {
            cfg.period = std::stoi(a.substr(9));
        } else if (a == "--dx" && i + 1 < argc) {
            cfg.dx = std::stoi(argv[++i]);
        } else if (a.rfind("--dx=", 0) == 0) {
            cfg.dx = std::stoi(a.substr(5));
        } else if ((a == "-w" || a == "--width" || a == "--height") && i + 1 < argc) {
            cfg.width = std::stoi(argv[++i]);
        } else if (a.rfind("--width=", 0) == 0) {
            cfg.width = std::stoi(a.substr(8));
        } else if ((a == "--sym" && i + 1 < argc) || a.rfind("--sym=", 0) == 0) {
            std::string sv = (a == "--sym") ? argv[++i] : a.substr(6);
            if (sv == "none") cfg.sym = SymMode::None;
            else if (sv == "even") cfg.sym = SymMode::Even;
            else if (sv == "odd") cfg.sym = SymMode::Odd;
            else if (sv == "glide") cfg.sym = SymMode::Glide;
            else { std::cerr << "Unknown --sym: " << sv << "\n"; return false; }
        } else if ((a == "--max-len" || a == "-l") && i + 1 < argc) {
            cfg.max_len = std::stoi(argv[++i]);
        } else if (a.rfind("--max-len=", 0) == 0) {
            cfg.max_len = std::stoi(a.substr(10));
        } else if (a == "--beam" && i + 1 < argc) {
            cfg.beam = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (a.rfind("--beam=", 0) == 0) {
            cfg.beam = static_cast<size_t>(std::stoull(a.substr(7)));
        } else if (a == "--lookahead" && i + 1 < argc) {
            cfg.lookahead = std::stoi(argv[++i]);
        } else if (a == "--no-gaps") {
            cfg.no_gaps = true;
        } else if (a == "--max-mem-mb" && i + 1 < argc) {
            cfg.max_mem_mb = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (a.rfind("--max-mem-mb=", 0) == 0) {
            cfg.max_mem_mb = static_cast<size_t>(std::stoull(a.substr(13)));
        } else if (a == "--time-limit" && i + 1 < argc) {
            cfg.time_limit_s = std::stod(argv[++i]);
        } else if (a == "--max-ships" && i + 1 < argc) {
            cfg.max_ships = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (a.rfind("--max-ships=", 0) == 0) {
            cfg.max_ships = static_cast<size_t>(std::stoull(a.substr(12)));
        } else if (a == "--no-prune") {
            cfg.prune_composites = false;
        } else if ((a == "-o" || a == "--output") && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (a == "--compact-json") {
            cfg.compact_json = true;
        } else if (a == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if (a == "--limit" && i + 1 < argc) {
            cfg.print_limit = std::stoi(argv[++i]);
        } else if (a == "--summary") {
            cfg.summary_only = true;
        } else if (a == "--verbose") {
            cfg.verbose = true;
        } else if (a == "--self-test") {
            cfg.self_test = true;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return false;
        }
    }
    return true;
}

} // namespace ship

int main(int argc, char** argv) {
    ship::Config cfg;
    if (!ship::parse_args(argc, argv, cfg)) {
        ship::print_usage(argv[0]);
        return 1;
    }
    if (cfg.self_test) {
        if (!ship::self_test()) {
            std::cerr << "[self-test] FAIL!\n";
            return 2;
        }
        if (argc == 2) return 0;
    }

    auto res = ship::run_debruijn_search(cfg);
    if (cfg.output_path == "-") {
        ship::write_ship_json(cfg, res.ships, res.elapsed_ms, std::cout);
        return 0;
    }

    std::cout << "====================================================================\n";
    std::cout << "De Bruijn Spaceship Search (" << ship::velocity_label(cfg.dx, 0, cfg.period)
              << ", p=" << cfg.period << ", dx=+" << cfg.dx
              << ", width=" << cfg.width << ", sym=" << ship::sym_name(cfg.sym)
              << ", max_len=" << cfg.max_len;
    if (cfg.beam > 0) std::cout << ", beam=" << cfg.beam;
    else std::cout << ", exact BFS";
    if (cfg.lookahead > 0) std::cout << ", lookahead=" << cfg.lookahead;
    std::cout << ")\n";
    std::cout << "====================================================================\n";
    std::cout << "De Bruijn states explored   : " << res.states_explored
              << (res.hit_mem_cap ? " [capped by --max-mem-mb / beam]" : "") << "\n";
    std::cout << "Depth reached               : " << res.depth_reached
              << (res.timed_out ? " [stopped by --time-limit]" : "") << "\n";
    std::cout << "Raw vacuum closures         : " << res.raw_closures << "\n";
    std::cout << "Pruned (composite / dup)    : " << res.pruned_composites << " / " << res.pruned_duplicates << "\n";
    std::cout << "Unique elementary ships     : " << res.ships.size() << "\n";
    std::cout << std::fixed << std::setprecision(2)
              << "Runtime                     : " << res.elapsed_ms << " ms\n";

    if (!cfg.output_path.empty()) {
        std::ofstream ofs(cfg.output_path, std::ios::binary);
        ship::write_ship_json(cfg, res.ships, res.elapsed_ms, ofs);
        std::cout << "Exported JSON (" << res.ships.size() << " ships) -> " << cfg.output_path << "\n";
    } else if (!cfg.summary_only && !res.ships.empty()) {
        size_t lim = (cfg.print_limit < 0) ? res.ships.size() : std::min(res.ships.size(), static_cast<size_t>(cfg.print_limit));
        std::cout << "\nShowing " << lim << " of " << res.ships.size() << " spaceships:\n";
        for (size_t i = 0; i < lim; ++i) {
            const auto& s = res.ships[i];
            std::cout << "\n#" << (i + 1) << "  alive=" << s.min_pop;
            if (s.max_pop != s.min_pop) std::cout << ".." << s.max_pop;
            std::cout << "  period=" << s.period << "  offset=(+" << s.dx << ",0) ["
                      << ship::velocity_label(s.dx, 0, s.period) << "]  bbox=" << s.width << "x" << s.height << "\n";
            std::vector<std::string> g(s.height, std::string(s.width, '.'));
            for (const auto& [r, c] : s.phases[0]) g[r][c] = '#';
            for (const auto& row : g) std::cout << "    " << row << "\n";
        }
    }
    return 0;
}
