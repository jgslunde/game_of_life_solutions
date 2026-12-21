#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "decompose.hpp"

namespace gol {

enum class Boundary {
    Infinite, // Infinite Conway plane: any state that births a cell outside WxH is disqualified
    Bounded,  // Hard dead borders outside WxH (clipped)
    Torus     // Wrap-around toroidal borders
};

const char* boundary_name(Boundary b) {
    switch (b) {
        case Boundary::Infinite: return "infinite";
        case Boundary::Bounded:  return "bounded";
        case Boundary::Torus:    return "torus";
    }
    return "infinite";
}

const char* boundary_desc(Boundary b) {
    switch (b) {
        case Boundary::Infinite: return "infinite-plane/no-escape";
        case Boundary::Bounded:  return "bounded/dead-edges";
        case Boundary::Torus:    return "toroidal/wrap-around";
    }
    return "infinite-plane/no-escape";
}

enum class RepMode {
    Cycle, // Canonical state on the repeating cycle (fewest alive cells, smallest bitmask)
    Basin  // Minimal starting state in the entire basin (fewest alive cells, fewest steps to cycle, smallest bitmask)
};

enum class PatternFilter {
    All,         // Both static still lifes (p=1) and oscillating cycles (p>=2)
    Static,      // Static patterns / still lifes only (p == 1)
    Oscillators  // Oscillating cycles only (p >= 2)
};

const char* pattern_filter_name(PatternFilter f) {
    switch (f) {
        case PatternFilter::Static:      return "static";
        case PatternFilter::Oscillators: return "oscillators";
        case PatternFilter::All:         return "all";
    }
    return "all";
}

struct Config {
    int width = 4;
    int height = 3;
    Boundary boundary = Boundary::Infinite;
    bool symmetry_dedup = false; // Deduplicate spatial rotations/reflections in final output
    bool compute_basins = true;  // Compute exact basin sizes and minimal seeds (Pass 2)
    RepMode mode = RepMode::Cycle;
    PatternFilter filter = PatternFilter::All; // Output all, static (p=1), or oscillators (p>=2)
    int threads = 0; // 0 = auto (hardware_concurrency)
    int print_limit = 50;
    bool show_boards = true;
    bool verify = false;
    bool summary_only = false;
    std::string output_path;         // Combined or filtered JSON output path ("-" for stdout)
    std::string output_static_path;  // Optional separate static-only (p=1) JSON output path
    std::string output_cycles_path;  // Optional separate oscillators-only (p>=2) JSON output path
    std::string output_dir;          // Directory for --up-to per-board JSON exports
    bool compact_json = false; // Minified JSON without redundant ASCII grids
    bool force_streaming = false; // Force zero-RAM AVX2 streaming engine (cycles only)
    bool sliding_spaceships = false; // Exhaustive period-agnostic sliding-box spaceship search
    bool elementary_only = false; // Filter output to elementary (irreducible, components == 1) patterns
    bool prune_smaller = true;    // Prune composites, duplicates, and patterns from smaller boards (ON by default for infinite)
    bool prune_explicit = false;  // True if user explicitly passed --prune or --no-prune
    bool up_to = false;           // Run all canonical board sizes up to WxH, pruning later boards from earlier ones
    const gol_decomp::PatternLibrary* prior_library = nullptr; // Optional prior-boards library (used by --up-to)
    std::unordered_set<std::string>* kept_keys_out = nullptr;  // Optional output of kept canonical keys
};

struct SpaceshipHit {
    uint64_t rep_mask = 0;
    uint32_t period = 0;
    int dx = 0;
    int dy = 0;
    int bbox_w = 0;
    int bbox_h = 0;
    int min_w = 0;
    int min_h = 0;
    uint8_t min_pop = 0;
    uint8_t max_pop = 0;
    uint8_t components = 1;
    bool elementary = true;
    std::string canon_key;
    std::vector<int> component_periods;
    std::vector<uint64_t> phases;
};

struct SpaceshipSolveOutput {
    int width = 0;
    int height = 0;
    bool pruned = false;
    size_t raw_unique_ships = 0;
    size_t elementary_ships = 0;
    size_t pruned_from_smaller = 0;
    size_t pruned_composite = 0;
    size_t pruned_duplicate = 0;
    size_t library_misses = 0; // Cross-check counter in --up-to mode (must be 0!)
    double elapsed_ms = 0.0;
    std::vector<SpaceshipHit> ships;
};

struct CycleResult {
    uint64_t cycle_rep = 0;        // Canonical state on the repeating cycle
    uint32_t period = 0;           // Cycle length (1 = still life, >=2 = oscillator)
    uint8_t cycle_min_pop = 0;     // Fewest live cells on the cycle
    uint8_t cycle_max_pop = 0;     // Most live cells on the cycle
    uint64_t basin_size = 0;       // Total starting positions converging to this cycle
    uint64_t basin_rep = 0;        // Fewest-live-cell starting position in this basin
    uint8_t basin_min_pop = 0;     // Live cells in basin_rep
    uint32_t basin_steps = 0;      // Steps from basin_rep to enter the cycle
    uint32_t sym_multiplicity = 1; // Number of concrete cycles in this spatial symmetry orbit
    uint8_t components = 1;        // Exact behavioral decomposition component count (1 = elementary)
    bool elementary = true;        // True iff irreducible (cannot split into independent sub-patterns)
    int min_w = 0;                 // Minimal canonical enclosing board width (min_w >= min_h)
    int min_h = 0;                 // Minimal canonical enclosing board height
    std::string canon_key;         // Translation + D4 + phase invariant key
    std::vector<int> component_periods;
};

struct SolveOutput {
    int width = 0;
    int height = 0;
    Boundary boundary = Boundary::Infinite;
    bool has_basins = false;
    bool pruned = false;
    bool sym_dedup_applied = false;
    uint64_t total_states = 0;
    uint64_t dying_states = 0;
    uint64_t escaped_states = 0;
    uint64_t repeating_states = 0;
    size_t unique_concrete_cycles = 0;
    size_t unique_symmetry_cycles = 0;
    size_t elementary_cycles = 0;
    size_t pruned_from_smaller = 0;
    size_t pruned_composite = 0;
    size_t pruned_duplicate = 0;
    size_t library_misses = 0; // Cross-check counter in --up-to mode (must be 0 on infinite!)
    double pass1_ms = 0.0;
    double pass2_ms = 0.0;
    double decomp_ms = 0.0;
    double total_ms = 0.0;
    std::vector<CycleResult> cycles;
};

// Reverse the low W bits of x.
constexpr uint32_t rev_bits(uint32_t x, int w) {
    uint32_t r = 0;
    for (int i = 0; i < w; ++i) {
        r = (r << 1) | ((x >> i) & 1u);
    }
    return r;
}

// True iff x contains 3 consecutive 1-bits (which births a cell outside a row/col border).
constexpr bool has_111(uint32_t x) {
    return (x & (x >> 1) & (x >> 2)) != 0;
}

// Next-generation state of an outer border row/col r0 given its adjacent interior row/col r1
// (on the infinite plane with all cells outside the box dead).
constexpr uint32_t evolve_border_row(uint32_t r0, uint32_t r1, int len) {
    uint32_t nxt = 0;
    for (int c = 0; c < len; ++c) {
        int n = static_cast<int>((r1 >> c) & 1u);
        if (c > 0) {
            n += static_cast<int>((r0 >> (c - 1)) & 1u) + static_cast<int>((r1 >> (c - 1)) & 1u);
        }
        if (c + 1 < len) {
            n += static_cast<int>((r0 >> (c + 1)) & 1u) + static_cast<int>((r1 >> (c + 1)) & 1u);
        }
        bool alive = ((r0 >> c) & 1u) != 0;
        if (n == 3 || (alive && n == 2)) {
            nxt |= (1u << c);
        }
    }
    return nxt;
}

// Fast thread-local path membership detector:
// Linear scan for small paths (<= 32), switching lazily to a generation-stamped
// open-addressed hash table for longer trajectories (O(1) clear).
template <typename State>
struct PathTracker {
    static constexpr size_t kLinearThreshold = 32;

    std::vector<State> path;
    std::vector<State> ht_keys;
    std::vector<uint32_t> ht_gen;
    uint32_t gen = 1;
    uint32_t mask = 0;
    bool using_ht = false;

    PathTracker() {
        path.reserve(256);
        init_table(1024);
    }

    void init_table(size_t cap) {
        ht_keys.assign(cap, 0);
        ht_gen.assign(cap, 0);
        mask = static_cast<uint32_t>(cap - 1);
        gen = 1;
    }

    void clear() {
        path.clear();
        if (using_ht) {
            using_ht = false;
            ++gen;
            if (gen == 0) {
                std::fill(ht_gen.begin(), ht_gen.end(), 0);
                gen = 1;
            }
        }
    }

    static inline uint32_t hash_key(State x) {
        if constexpr (sizeof(State) <= 4) {
            uint32_t h = static_cast<uint32_t>(x);
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            return h;
        } else {
            uint64_t h = static_cast<uint64_t>(x);
            h ^= h >> 30;
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
            return static_cast<uint32_t>(h);
        }
    }

    void grow_table() {
        size_t new_cap = ht_keys.size() * 2;
        ht_keys.assign(new_cap, 0);
        ht_gen.assign(new_cap, 0);
        mask = static_cast<uint32_t>(new_cap - 1);
        gen = 1;
        for (State k : path) {
            uint32_t idx = hash_key(k) & mask;
            while (ht_gen[idx] == gen) idx = (idx + 1) & mask;
            ht_keys[idx] = k;
            ht_gen[idx] = gen;
        }
    }

    inline bool insert_or_detect(State x) {
        size_t n = path.size();
        if (!using_ht) {
            const State* p = path.data();
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == x) return true;
            }
            path.push_back(x);
            if (n + 1 == kLinearThreshold) {
                using_ht = true;
                for (State k : path) {
                    uint32_t idx = hash_key(k) & mask;
                    while (ht_gen[idx] == gen) idx = (idx + 1) & mask;
                    ht_keys[idx] = k;
                    ht_gen[idx] = gen;
                }
            }
            return false;
        }
        if ((n + 1) * 2 > ht_keys.size()) {
            grow_table();
        }
        uint32_t idx = hash_key(x) & mask;
        while (ht_gen[idx] == gen) {
            if (ht_keys[idx] == x) return true;
            idx = (idx + 1) & mask;
        }
        ht_keys[idx] = x;
        ht_gen[idx] = gen;
        path.push_back(x);
        return false;
    }
};

// ============================================================================
// Compile-Time Specialized Bitboard Engine for fixed (W, H, Boundary)
// Uses uint32_t for W*H <= 32 and uint64_t for 33 <= W*H <= 64.
// ============================================================================
template <int W, int H, Boundary B>
struct StaticBoard {
    static constexpr int N = W * H;
    using State = std::conditional_t<(N <= 32), uint32_t, uint64_t>;
    static constexpr bool kTorus = (B == Boundary::Torus);
    static constexpr bool kStrictInfinite = (B == Boundary::Infinite);
    static constexpr bool kSquare = (W == H);
    static constexpr int kGroupSize = kSquare ? 8 : 4;
    static constexpr State kFullMask =
        (N == static_cast<int>(sizeof(State) * 8)) ? ~State(0) : ((State(1) << N) - State(1));

    static constexpr State make_col_mask(int c) {
        State m = 0;
        for (int r = 0; r < H; ++r) m |= (State(1) << (r * W + c));
        return m;
    }

    static constexpr State make_row_mask(int r) {
        State row = (W == static_cast<int>(sizeof(State) * 8)) ? ~State(0) : ((State(1) << W) - State(1));
        return row << (r * W);
    }

    // Starting positions of 3-consecutive-cell runs along top (r=0) and bottom (r=H-1) borders
    static constexpr State make_row3_mask() {
        if constexpr (W < 3) return State(0);
        State m = 0;
        for (int c = 0; c <= W - 3; ++c) {
            m |= (State(1) << c);
            m |= (State(1) << ((H - 1) * W + c));
        }
        return m;
    }

    // Starting positions of 3-consecutive-cell runs along left (c=0) and right (c=W-1) borders
    static constexpr State make_col3_mask() {
        if constexpr (H < 3) return State(0);
        State m = 0;
        for (int r = 0; r <= H - 3; ++r) {
            m |= (State(1) << (r * W));
            m |= (State(1) << (r * W + (W - 1)));
        }
        return m;
    }

    static constexpr State kLeftCol = make_col_mask(0);
    static constexpr State kRightCol = make_col_mask(W - 1);
    static constexpr State kNotLeft = kFullMask & ~kLeftCol;
    static constexpr State kNotRight = kFullMask & ~kRightCol;
    static constexpr State kRow3Mask = make_row3_mask();
    static constexpr State kCol3Mask = make_col3_mask();
    static constexpr bool kPop3Dies = (!kTorus || (W >= 3 && H >= 3));

    // True iff left or right border has 3 consecutive live cells (births cell outside box).
    static inline bool col_escapes(State s) noexcept {
        if constexpr (!kStrictInfinite || H < 3) return false;
        return (s & (s >> W) & (s >> (2 * W)) & kCol3Mask) != 0;
    }

    // Exact infinite-plane escape check (~8 ALU ops, zero loops):
    // A dead halo cell outside WxH has 3 live neighbors inside WxH iff
    // at least one of the 4 outer edges contains 3 consecutive live cells.
    static inline bool escapes(State s) noexcept {
        if constexpr (!kStrictInfinite) return false;
        bool row_esc = false;
        if constexpr (W >= 3) {
            row_esc = (s & (s >> 1) & (s >> 2) & kRow3Mask) != 0;
        }
        bool col_esc = false;
        if constexpr (H >= 3) {
            col_esc = (s & (s >> W) & (s >> (2 * W)) & kCol3Mask) != 0;
        }
        return row_esc || col_esc;
    }

    // Branchless SWAR single step of Conway's Game of Life (~28 ALU ops).
    static inline State step(State b) noexcept {
        State w, e;
        if constexpr (W == 1) {
            w = kTorus ? b : State(0);
            e = kTorus ? b : State(0);
        } else if constexpr (kTorus) {
            w = ((b << 1) & kNotLeft) | ((b >> (W - 1)) & kLeftCol);
            e = ((b >> 1) & kNotRight) | ((b << (W - 1)) & kRightCol);
        } else {
            w = (b << 1) & kNotLeft;
            e = (b >> 1) & kNotRight;
        }

        const State c0 = w ^ e;
        const State c1 = w & e;
        const State h0 = c0 ^ b;
        const State h1 = c1 | (c0 & b);

        State n0, n1, s0, s1;
        if constexpr (H == 1) {
            n0 = kTorus ? h0 : State(0);
            n1 = kTorus ? h1 : State(0);
            s0 = kTorus ? h0 : State(0);
            s1 = kTorus ? h1 : State(0);
        } else if constexpr (kTorus) {
            n0 = ((h0 << W) & kFullMask) | (h0 >> (N - W));
            n1 = ((h1 << W) & kFullMask) | (h1 >> (N - W));
            s0 = (h0 >> W) | ((h0 << (N - W)) & kFullMask);
            s1 = (h1 >> W) | ((h1 << (N - W)) & kFullMask);
        } else {
            n0 = (h0 << W) & kFullMask;
            n1 = (h1 << W) & kFullMask;
            s0 = h0 >> W;
            s1 = h1 >> W;
        }

        const State ns0 = n0 ^ s0;
        const State sum0 = ns0 ^ c0;
        const State carry0 = (n0 & s0) | (ns0 & c0);

        const State exactly_one =
            ((n1 ^ s1) & ~(c1 | carry0)) | ((c1 ^ carry0) & ~(n1 | s1));
        return exactly_one & (sum0 | b);
    }

    template <int C = 0>
    static inline State flip_h_impl(State s) noexcept {
        if constexpr (C >= W / 2) {
            if constexpr (W % 2 == 1) {
                return s & make_col_mask(W / 2);
            } else {
                return State(0);
            }
        } else {
            constexpr int shift = W - 1 - 2 * C;
            constexpr State m_lo = make_col_mask(C);
            constexpr State m_hi = make_col_mask(W - 1 - C);
            return ((s & m_lo) << shift) | ((s & m_hi) >> shift) | flip_h_impl<C + 1>(s);
        }
    }

    static inline State flip_h(State s) noexcept {
        if constexpr (W == 1) return s;
        return flip_h_impl<0>(s);
    }

    template <int R = 0>
    static inline State flip_v_impl(State s) noexcept {
        if constexpr (R >= H / 2) {
            if constexpr (H % 2 == 1) {
                return s & make_row_mask(H / 2);
            } else {
                return State(0);
            }
        } else {
            constexpr int shift = (H - 1 - 2 * R) * W;
            constexpr State m_lo = make_row_mask(R);
            constexpr State m_hi = make_row_mask(H - 1 - R);
            return ((s & m_lo) << shift) | ((s & m_hi) >> shift) | flip_v_impl<R + 1>(s);
        }
    }

    static inline State flip_v(State s) noexcept {
        if constexpr (H == 1) return s;
        return flip_v_impl<0>(s);
    }

    template <int D>
    static constexpr State make_diag_mask() {
        State m = 0;
        for (int r = 0; r + D < W; ++r) {
            m |= (State(1) << (r * W + (r + D)));
        }
        return m;
    }

    template <int D = 1>
    static inline State transpose_impl(State s) noexcept {
        if constexpr (D >= W) {
            return s;
        } else {
            constexpr int shift = D * (W - 1);
            constexpr State mask = make_diag_mask<D>();
            State t = ((s >> shift) ^ s) & mask;
            s ^= t ^ (t << shift);
            return transpose_impl<D + 1>(s);
        }
    }

    static inline State transpose(State s) noexcept {
        if constexpr (!kSquare || W == 1) return s;
        return transpose_impl<1>(s);
    }

    static inline State apply_sym(State s, int g) noexcept {
        State x = s;
        if constexpr (kSquare) {
            if (g & 4) x = transpose(x);
        }
        if (g & 1) x = flip_h(x);
        if (g & 2) x = flip_v(x);
        return x;
    }

    static inline State canon(State s) noexcept {
        const State fh = flip_h(s);
        const State fv = flip_v(s);
        const State r180 = flip_v(fh);
        State best = std::min(std::min(s, fh), std::min(fv, r180));
        if constexpr (kSquare) {
            const State tr = transpose(s);
            const State tr_fh = flip_h(tr);
            const State tr_fv = flip_v(tr);
            const State tr_r180 = flip_v(tr_fh);
            State best2 = std::min(std::min(tr, tr_fh), std::min(tr_fv, tr_r180));
            best = std::min(best, best2);
        }
        return best;
    }

    static inline std::pair<bool, uint32_t> canon_and_orbit(State s) noexcept {
        const State fh = flip_h(s);
        const State fv = flip_v(s);
        const State r180 = flip_v(fh);
        if (fh < s || fv < s || r180 < s) return {false, 0};
        uint32_t stab = 1u + (fh == s) + (fv == s) + (r180 == s);
        if constexpr (kSquare) {
            const State tr = transpose(s);
            const State tr_fh = flip_h(tr);
            const State tr_fv = flip_v(tr);
            const State tr_r180 = flip_v(tr_fh);
            if (tr < s || tr_fh < s || tr_fv < s || tr_r180 < s) return {false, 0};
            stab += (tr == s) + (tr_fh == s) + (tr_fv == s) + (tr_r180 == s);
            static constexpr uint8_t kOrbit8[9] = {0, 8, 4, 0, 2, 0, 0, 0, 1};
            return {true, kOrbit8[stab]};
        } else {
            static constexpr uint8_t kOrbit4[5] = {0, 4, 2, 0, 1};
            return {true, kOrbit4[stab]};
        }
    }
};

// ============================================================================
// Runtime Generic Bitboard Engine (64-bit, supports any W*H <= 64)
// ============================================================================
struct DynamicBoard {
    using State = uint64_t;

    int W, H, N;
    Boundary boundary;
    bool kTorus;
    bool kStrictInfinite;
    bool kSquare;
    int kGroupSize;
    bool kPop3Dies;
    uint64_t kFullMask;
    uint64_t kLeftCol, kRightCol, kNotLeft, kNotRight;
    uint64_t kRow3Mask, kCol3Mask;
    std::vector<uint64_t> col_masks;
    std::vector<uint64_t> row_masks;

    DynamicBoard(int w, int h, Boundary b)
        : W(w), H(h), N(w * h), boundary(b),
          kTorus(b == Boundary::Torus),
          kStrictInfinite(b == Boundary::Infinite),
          kSquare(w == h), kGroupSize(w == h ? 8 : 4),
          kPop3Dies(!kTorus || (w >= 3 && h >= 3)) {
        kFullMask = (N == 64) ? ~uint64_t(0) : ((uint64_t(1) << N) - 1ULL);
        col_masks.resize(W, 0);
        for (int c = 0; c < W; ++c) {
            uint64_t m = 0;
            for (int r = 0; r < H; ++r) m |= (uint64_t(1) << (r * W + c));
            col_masks[c] = m;
        }
        row_masks.resize(H, 0);
        uint64_t row0 = (W == 64) ? ~uint64_t(0) : ((uint64_t(1) << W) - 1ULL);
        for (int r = 0; r < H; ++r) row_masks[r] = row0 << (r * W);
        kLeftCol = col_masks[0];
        kRightCol = col_masks[W - 1];
        kNotLeft = kFullMask & ~kLeftCol;
        kNotRight = kFullMask & ~kRightCol;

        kRow3Mask = 0;
        if (W >= 3) {
            for (int c = 0; c <= W - 3; ++c) {
                kRow3Mask |= (uint64_t(1) << c);
                kRow3Mask |= (uint64_t(1) << ((H - 1) * W + c));
            }
        }
        kCol3Mask = 0;
        if (H >= 3) {
            for (int r = 0; r <= H - 3; ++r) {
                kCol3Mask |= (uint64_t(1) << (r * W));
                kCol3Mask |= (uint64_t(1) << (r * W + (W - 1)));
            }
        }
    }

    inline bool col_escapes(uint64_t s) const noexcept {
        if (!kStrictInfinite || H < 3) return false;
        return (s & (s >> W) & (s >> (2 * W)) & kCol3Mask) != 0;
    }

    inline bool escapes(uint64_t s) const noexcept {
        if (!kStrictInfinite) return false;
        bool re = (W >= 3) && ((s & (s >> 1) & (s >> 2) & kRow3Mask) != 0);
        bool ce = (H >= 3) && ((s & (s >> W) & (s >> (2 * W)) & kCol3Mask) != 0);
        return re || ce;
    }

    inline uint64_t step(uint64_t b) const noexcept {
        uint64_t w, e;
        if (W == 1) {
            w = kTorus ? b : 0ULL;
            e = kTorus ? b : 0ULL;
        } else if (kTorus) {
            w = ((b << 1) & kNotLeft) | ((b >> (W - 1)) & kLeftCol);
            e = ((b >> 1) & kNotRight) | ((b << (W - 1)) & kRightCol);
        } else {
            w = (b << 1) & kNotLeft;
            e = (b >> 1) & kNotRight;
        }
        const uint64_t c0 = w ^ e;
        const uint64_t c1 = w & e;
        const uint64_t h0 = c0 ^ b;
        const uint64_t h1 = c1 | (c0 & b);

        uint64_t n0, n1, s0, s1;
        if (H == 1) {
            n0 = kTorus ? h0 : 0ULL;
            n1 = kTorus ? h1 : 0ULL;
            s0 = kTorus ? h0 : 0ULL;
            s1 = kTorus ? h1 : 0ULL;
        } else if (kTorus) {
            n0 = ((h0 << W) & kFullMask) | (h0 >> (N - W));
            n1 = ((h1 << W) & kFullMask) | (h1 >> (N - W));
            s0 = (h0 >> W) | ((h0 << (N - W)) & kFullMask);
            s1 = (h1 >> W) | ((h1 << (N - W)) & kFullMask);
        } else {
            n0 = (h0 << W) & kFullMask;
            n1 = (h1 << W) & kFullMask;
            s0 = h0 >> W;
            s1 = h1 >> W;
        }

        const uint64_t ns0 = n0 ^ s0;
        const uint64_t sum0 = ns0 ^ c0;
        const uint64_t carry0 = (n0 & s0) | (ns0 & c0);
        const uint64_t exactly_one =
            ((n1 ^ s1) & ~(c1 | carry0)) | ((c1 ^ carry0) & ~(n1 | s1));
        return exactly_one & (sum0 | b);
    }

    inline uint64_t flip_h(uint64_t s) const noexcept {
        if (W == 1) return s;
        uint64_t out = (W % 2 == 1) ? (s & col_masks[W / 2]) : 0ULL;
        for (int c = 0; c < W / 2; ++c) {
            int shift = W - 1 - 2 * c;
            out |= ((s & col_masks[c]) << shift) | ((s & col_masks[W - 1 - c]) >> shift);
        }
        return out;
    }

    inline uint64_t flip_v(uint64_t s) const noexcept {
        if (H == 1) return s;
        uint64_t out = (H % 2 == 1) ? (s & row_masks[H / 2]) : 0ULL;
        for (int r = 0; r < H / 2; ++r) {
            int shift = (H - 1 - 2 * r) * W;
            out |= ((s & row_masks[r]) << shift) | ((s & row_masks[H - 1 - r]) >> shift);
        }
        return out;
    }

    inline uint64_t transpose(uint64_t s) const noexcept {
        if (!kSquare || W == 1) return s;
        uint64_t out = 0;
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                if ((s >> (r * W + c)) & 1ULL) out |= (uint64_t(1) << (c * W + r));
            }
        }
        return out;
    }

    inline uint64_t apply_sym(uint64_t s, int g) const noexcept {
        uint64_t x = s;
        if (kSquare && (g & 4)) x = transpose(x);
        if (g & 1) x = flip_h(x);
        if (g & 2) x = flip_v(x);
        return x;
    }

    inline uint64_t canon(uint64_t s) const noexcept {
        const uint64_t fh = flip_h(s);
        const uint64_t fv = flip_v(s);
        const uint64_t r180 = flip_v(fh);
        uint64_t best = std::min(std::min(s, fh), std::min(fv, r180));
        if (kSquare) {
            const uint64_t tr = transpose(s);
            const uint64_t tr_fh = flip_h(tr);
            const uint64_t tr_fv = flip_v(tr);
            const uint64_t tr_r180 = flip_v(tr_fh);
            best = std::min(best, std::min(std::min(tr, tr_fh), std::min(tr_fv, tr_r180)));
        }
        return best;
    }

    inline std::pair<bool, uint32_t> canon_and_orbit(uint64_t s) const noexcept {
        const uint64_t fh = flip_h(s);
        const uint64_t fv = flip_v(s);
        const uint64_t r180 = flip_v(fh);
        if (fh < s || fv < s || r180 < s) return {false, 0};
        uint32_t stab = 1u + (fh == s) + (fv == s) + (r180 == s);
        if (kSquare) {
            const uint64_t tr = transpose(s);
            const uint64_t tr_fh = flip_h(tr);
            const uint64_t tr_fv = flip_v(tr);
            const uint64_t tr_r180 = flip_v(tr_fh);
            if (tr < s || tr_fh < s || tr_fv < s || tr_r180 < s) return {false, 0};
            stab += (tr == s) + (tr_fh == s) + (tr_fv == s) + (tr_r180 == s);
            static constexpr uint8_t kOrbit8[9] = {0, 8, 4, 0, 2, 0, 0, 0, 1};
            return {true, kOrbit8[stab]};
        } else {
            static constexpr uint8_t kOrbit4[5] = {0, 4, 2, 0, 1};
            return {true, kOrbit4[stab]};
        }
    }
};

// ============================================================================
// Non-Template Cycle Expansion & Result Assembly (keeps compile times fast)
// ============================================================================
struct ConcreteCycleInfo {
    uint64_t cycle_rep = 0;
    uint32_t period = 0;
    uint8_t min_pop = 255;
    uint8_t max_pop = 0;
    uint32_t sym_orbit_id = 0;
};

struct SymOrbitInfo {
    uint32_t orbit_id = 0;
    std::vector<uint64_t> q_states;
    std::vector<ConcreteCycleInfo> concrete_cycles;
    uint64_t total_basin_states = 0;
    uint8_t best_seed_pop = 255;
    std::vector<uint64_t> best_seed_cands;
};

std::vector<SymOrbitInfo> expand_discovered_cycles(
    const DynamicBoard& board,
    const std::vector<std::vector<uint64_t>>& thread_seeds,
    size_t& out_unique_concrete) {
    std::vector<SymOrbitInfo> sym_orbits;
    std::unordered_set<uint64_t> seen_q_state;
    std::unordered_set<uint64_t> seen_concrete_rep;

    auto trace_concrete_cycle = [&](uint64_t start) -> ConcreteCycleInfo {
        ConcreteCycleInfo info;
        uint64_t curr = start;
        uint64_t best_state = curr;
        uint8_t best_pop = static_cast<uint8_t>(std::popcount(curr));
        uint8_t max_pop = best_pop;
        uint32_t period = 0;
        do {
            uint8_t p = static_cast<uint8_t>(std::popcount(curr));
            if (p < best_pop || (p == best_pop && curr < best_state)) {
                best_pop = p;
                best_state = curr;
            }
            if (p > max_pop) max_pop = p;
            curr = board.step(curr);
            ++period;
        } while (curr != start);
        info.cycle_rep = best_state;
        info.period = period;
        info.min_pop = best_pop;
        info.max_pop = max_pop;
        return info;
    };

    for (const auto& seeds : thread_seeds) {
        for (uint64_t seed : seeds) {
            if (seed == 0 || seen_q_state.count(seed)) continue;

            SymOrbitInfo orbit;
            orbit.orbit_id = static_cast<uint32_t>(sym_orbits.size() + 1);
            uint64_t curr = seed;
            do {
                seen_q_state.insert(curr);
                orbit.q_states.push_back(curr);
                curr = board.canon(board.step(curr));
            } while (curr != seed);

            for (int g = 0; g < board.kGroupSize; ++g) {
                uint64_t img = board.apply_sym(seed, g);
                ConcreteCycleInfo cc = trace_concrete_cycle(img);
                if (seen_concrete_rep.insert(cc.cycle_rep).second) {
                    cc.sym_orbit_id = orbit.orbit_id;
                    orbit.concrete_cycles.push_back(cc);
                }
            }

            std::sort(orbit.concrete_cycles.begin(), orbit.concrete_cycles.end(),
                      [](const ConcreteCycleInfo& a, const ConcreteCycleInfo& b) {
                          return a.cycle_rep < b.cycle_rep;
                      });

            sym_orbits.push_back(std::move(orbit));
        }
    }

    out_unique_concrete = seen_concrete_rep.size();
    return sym_orbits;
}

void assemble_results(const DynamicBoard& board,
                      const std::vector<SymOrbitInfo>& sym_orbits,
                      const Config& cfg,
                      bool has_basins,
                      SolveOutput& result) {
    // Exact behavioral decomposition ONCE per symmetry orbit (parallelized across threads!)
    using Clock = std::chrono::steady_clock;
    const auto t_dec0 = Clock::now();
    std::vector<gol_decomp::DecompResult> orbit_decomp(sym_orbits.size());
    const gol_decomp::BoundaryMode dmode =
        (board.boundary == Boundary::Infinite) ? gol_decomp::BoundaryMode::Infinite :
        (board.boundary == Boundary::Torus)    ? gol_decomp::BoundaryMode::Torus :
                                                 gol_decomp::BoundaryMode::Bounded;
    {
        const int num_threads = std::max(
            1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));
        const int nt = (sym_orbits.size() >= 64) ? num_threads : 1;
        std::atomic<size_t> next_i{0};
        std::vector<std::thread> ws;
        ws.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            ws.emplace_back([&]() {
                while (true) {
                    size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= sym_orbits.size()) break;
                    if (!sym_orbits[i].concrete_cycles.empty()) {
                        const auto& rep = sym_orbits[i].concrete_cycles[0];
                        orbit_decomp[i] = gol_decomp::decompose_u64(
                            rep.cycle_rep, board.W, board.H, static_cast<int>(rep.period), 0, 0, dmode);
                    }
                }
            });
        }
        for (auto& th : ws) th.join();
    }
    result.decomp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();

    const bool effective_prune = cfg.prune_smaller && (board.boundary == Boundary::Infinite || cfg.prune_explicit);
    const bool effective_sym = cfg.symmetry_dedup || effective_prune;
    const bool check_intrinsic_bbox = (board.boundary == Boundary::Infinite);
    result.pruned = effective_prune;
    result.sym_dedup_applied = effective_sym;

    gol_decomp::PatternLibrary empty_lib;
    const gol_decomp::PatternLibrary& lib = cfg.prior_library ? *cfg.prior_library : empty_lib;
    std::unordered_set<std::string> board_seen;

    size_t elem_count = 0;
    for (size_t oi = 0; oi < sym_orbits.size(); ++oi) {
        const auto& orb = sym_orbits[oi];
        const auto& dec = orbit_decomp[oi];
        const uint32_t mult = static_cast<uint32_t>(orb.concrete_cycles.size());
        const uint64_t per_cycle_basin = has_basins ? (orb.total_basin_states / mult) : 0;

        if (effective_prune) {
            if (dec.elementary) ++elem_count;
            auto decision = lib.evaluate(dec, board.W, board.H, board_seen, check_intrinsic_bbox);
            if (cfg.prior_library && check_intrinsic_bbox &&
                decision.reason == gol_decomp::PruneReason::FromSmallerBoard &&
                !cfg.prior_library->contains(dec.canon_key)) {
                ++result.library_misses;
            }
            if (decision.reason == gol_decomp::PruneReason::FromSmallerBoard) {
                ++result.pruned_from_smaller;
                continue;
            }
            if (decision.reason == gol_decomp::PruneReason::Composite) {
                ++result.pruned_composite;
                continue;
            }
            if (decision.reason == gol_decomp::PruneReason::DuplicateOnBoard) {
                ++result.pruned_duplicate;
                continue;
            }
        }

        std::unordered_map<uint64_t, size_t> state_to_cc_idx;
        if (has_basins && !orb.concrete_cycles.empty()) {
            for (size_t idx = 0; idx < orb.concrete_cycles.size(); ++idx) {
                uint64_t start = orb.concrete_cycles[idx].cycle_rep;
                uint64_t curr = start;
                do {
                    state_to_cc_idx[curr] = idx;
                    curr = board.step(curr);
                } while (curr != start);
            }
        }

        std::vector<CycleResult> orbit_results;
        orbit_results.reserve(orb.concrete_cycles.size());
        for (const auto& cc : orb.concrete_cycles) {
            CycleResult cr;
            cr.cycle_rep = cc.cycle_rep;
            cr.period = cc.period;
            cr.cycle_min_pop = cc.min_pop;
            cr.cycle_max_pop = cc.max_pop;
            cr.basin_size = effective_sym ? orb.total_basin_states : per_cycle_basin;
            cr.basin_rep = cc.cycle_rep;
            cr.basin_min_pop = cc.min_pop;
            cr.basin_steps = 0;
            cr.sym_multiplicity = mult;
            cr.components = static_cast<uint8_t>(dec.components);
            cr.elementary = dec.elementary;
            cr.min_w = dec.min_w;
            cr.min_h = dec.min_h;
            cr.canon_key = dec.canon_key;
            cr.component_periods = dec.component_periods;
            orbit_results.push_back(std::move(cr));
        }

        if (has_basins && orb.best_seed_pop < orb.concrete_cycles[0].min_pop) {
            for (auto& cr : orbit_results) {
                cr.basin_min_pop = orb.best_seed_pop;
                cr.basin_steps = std::numeric_limits<uint32_t>::max();
                cr.basin_rep = std::numeric_limits<uint64_t>::max();
            }
            for (uint64_t cand : orb.best_seed_cands) {
                for (int g = 0; g < board.kGroupSize; ++g) {
                    uint64_t img = board.apply_sym(cand, g);
                    uint64_t curr = img;
                    uint32_t steps = 0;
                    auto it = state_to_cc_idx.find(curr);
                    while (it == state_to_cc_idx.end()) {
                        curr = board.step(curr);
                        ++steps;
                        it = state_to_cc_idx.find(curr);
                    }
                    auto& cr = orbit_results[it->second];
                    if (steps < cr.basin_steps || (steps == cr.basin_steps && img < cr.basin_rep)) {
                        cr.basin_steps = steps;
                        cr.basin_rep = img;
                    }
                }
            }
        }

        if (effective_sym) {
            auto best_it = std::min_element(
                orbit_results.begin(), orbit_results.end(),
                [&](const CycleResult& a, const CycleResult& b) {
                    if (cfg.mode == RepMode::Basin && has_basins) {
                        if (a.basin_min_pop != b.basin_min_pop) return a.basin_min_pop < b.basin_min_pop;
                        if (a.basin_steps != b.basin_steps) return a.basin_steps < b.basin_steps;
                        return a.basin_rep < b.basin_rep;
                    }
                    if (a.cycle_min_pop != b.cycle_min_pop) return a.cycle_min_pop < b.cycle_min_pop;
                    return a.cycle_rep < b.cycle_rep;
                });
            if (!effective_prune && best_it->elementary) ++elem_count;
            if (!cfg.elementary_only || best_it->elementary) {
                result.cycles.push_back(std::move(*best_it));
            }
        } else {
            for (auto& cr : orbit_results) {
                if (cr.elementary) ++elem_count;
                if (!cfg.elementary_only || cr.elementary) {
                    result.cycles.push_back(std::move(cr));
                }
            }
        }
    }
    if (cfg.kept_keys_out) {
        *cfg.kept_keys_out = std::move(board_seen);
    }
    result.elementary_cycles = effective_prune ? result.cycles.size() : elem_count;

    std::sort(result.cycles.begin(), result.cycles.end(), [&](const CycleResult& a, const CycleResult& b) {
        if (cfg.mode == RepMode::Basin && has_basins) {
            if (a.basin_min_pop != b.basin_min_pop) return a.basin_min_pop < b.basin_min_pop;
            if (a.period != b.period) return a.period < b.period;
            if (a.basin_steps != b.basin_steps) return a.basin_steps < b.basin_steps;
            return a.basin_rep < b.basin_rep;
        }
        if (a.cycle_min_pop != b.cycle_min_pop) return a.cycle_min_pop < b.cycle_min_pop;
        if (a.period != b.period) return a.period < b.period;
        return a.cycle_rep < b.cycle_rep;
    });
}

// ============================================================================
// Compaction Tables (Pair Compaction for H>=3, W<=10; MSB Compaction fallback)
// ============================================================================
enum class CompactMode { Flat, MsbOnly, Pair };

struct CompactIndex {
    CompactMode mode = CompactMode::Flat;
    int W = 0;
    int N = 0;
    int msb_shift = 0;
    int mid_bits = 0;
    uint32_t row_mask = 0;
    uint64_t low_mask = 0;
    uint64_t mid_mask = 0;
    uint64_t compact_states = 0;
    uint64_t words_per_block = 0;

    // Pair mode tables (compacts both top and bottom rows together: ~8-15% of 2^N!)
    size_t num_valid_lsb = 0;
    std::vector<uint16_t> msb_to_idx;
    std::vector<uint16_t> lsb_to_idx;
    std::vector<uint32_t> pair_to_compact;
    std::vector<uint32_t> pair_msb;
    std::vector<uint32_t> pair_lsb;
    std::vector<uint8_t> pair_strict_d2;

    // MSB-only mode tables (for W in 11..13 or H==2)
    std::vector<uint16_t> msb_to_compact;
    std::vector<uint32_t> compact_to_msb;
    std::vector<uint8_t> msb_strict_d2;
    uint64_t chunks_per_mid = 1;
    std::vector<uint64_t> valid_lsb_masks;

    void init(int w, int h, Boundary b) {
        W = w;
        N = w * h;
        const bool strict_inf = (b == Boundary::Infinite);
        const uint64_t total_states = 1ULL << N;
        row_mask = (W == 32) ? 0xFFFFFFFFu : ((1u << W) - 1u);
        msb_shift = N - W;

        if (h >= 3 && w <= 10 && (N - 2 * w) >= 6) {
            mode = CompactMode::Pair;
            mid_bits = N - 2 * w;
            mid_mask = (1ULL << mid_bits) - 1ULL;
            const uint32_t row_count = 1u << w;

            msb_to_idx.assign(row_count, 0xFFFFu);
            lsb_to_idx.assign(row_count, 0xFFFFu);
            std::vector<uint32_t> valid_msbs;
            std::vector<uint32_t> valid_lsbs;

            for (uint32_t r = 0; r < row_count; ++r) {
                if (strict_inf && w >= 3 && has_111(r)) continue;
                lsb_to_idx[r] = static_cast<uint16_t>(valid_lsbs.size());
                valid_lsbs.push_back(r);
                if (r <= rev_bits(r, w)) {
                    msb_to_idx[r] = static_cast<uint16_t>(valid_msbs.size());
                    valid_msbs.push_back(r);
                }
            }
            num_valid_lsb = valid_lsbs.size();
            pair_to_compact.assign(valid_msbs.size() * num_valid_lsb, 0xFFFFFFFFu);

            for (size_t mi = 0; mi < valid_msbs.size(); ++mi) {
                uint32_t msb = valid_msbs[mi];
                uint32_t rmsb = rev_bits(msb, w);
                bool msb_strict = (msb < rmsb);
                for (size_t li = 0; li < valid_lsbs.size(); ++li) {
                    uint32_t lsb = valid_lsbs[li];
                    if (lsb < msb) continue;
                    uint32_t rlsb = rev_bits(lsb, w);
                    if (rlsb < msb) continue;
                    uint32_t pid = static_cast<uint32_t>(pair_msb.size());
                    pair_to_compact[mi * num_valid_lsb + li] = pid;
                    pair_msb.push_back(msb);
                    pair_lsb.push_back(lsb);
                    pair_strict_d2.push_back((msb_strict && msb < lsb && msb < rlsb) ? 1 : 0);
                }
            }

            compact_states = static_cast<uint64_t>(pair_msb.size()) << mid_bits;
            words_per_block = 1ULL << (mid_bits - 6);
        } else if (h >= 2 && w <= 13 && (N - w) >= 6) {
            mode = CompactMode::MsbOnly;
            low_mask = (1ULL << msb_shift) - 1ULL;
            chunks_per_mid = (w <= 6) ? 1ULL : (1ULL << (w - 6));
            const uint32_t row_count = 1u << w;
            msb_to_compact.assign(row_count, 0xFFFFu);

            for (uint32_t r = 0; r < row_count; ++r) {
                if (strict_inf && w >= 3 && has_111(r)) continue;
                uint32_t rr = rev_bits(r, w);
                if (r <= rr) {
                    msb_to_compact[r] = static_cast<uint16_t>(compact_to_msb.size());
                    compact_to_msb.push_back(r);
                    msb_strict_d2.push_back(r < rr ? 1 : 0);
                }
            }
            compact_states = static_cast<uint64_t>(compact_to_msb.size()) << msb_shift;
            words_per_block = 1ULL << (msb_shift - 6);

            valid_lsb_masks.assign(compact_to_msb.size() * chunks_per_mid, 0ULL);
            for (size_t ci = 0; ci < compact_to_msb.size(); ++ci) {
                uint32_t msb = compact_to_msb[ci];
                if (w <= 6) {
                    uint64_t pat = 0;
                    for (uint32_t lsb = msb; lsb < row_count; ++lsb) {
                        if (strict_inf && w >= 3 && has_111(lsb)) continue;
                        if (msb <= rev_bits(lsb, w)) pat |= (1ULL << lsb);
                    }
                    uint64_t tiled = 0;
                    for (uint32_t off = 0; off < 64; off += row_count) tiled |= (pat << off);
                    valid_lsb_masks[ci] = tiled;
                } else {
                    for (uint32_t lsb = msb; lsb < row_count; ++lsb) {
                        if (strict_inf && w >= 3 && has_111(lsb)) continue;
                        if (msb <= rev_bits(lsb, w)) {
                            valid_lsb_masks[ci * chunks_per_mid + (lsb >> 6)] |= (1ULL << (lsb & 63u));
                        }
                    }
                }
            }
        } else {
            mode = CompactMode::Flat;
            compact_states = total_states;
            words_per_block = (total_states + 63ULL) / 64ULL;
        }
    }

    inline uint64_t to_compact(uint64_t s) const noexcept {
        if (mode == CompactMode::Pair) {
            const uint32_t msb = static_cast<uint32_t>(s >> msb_shift);
            const uint32_t lsb = static_cast<uint32_t>(s) & row_mask;
            const uint64_t mid = (s >> W) & mid_mask;
            const uint32_t pid = pair_to_compact[static_cast<size_t>(msb_to_idx[msb]) * num_valid_lsb + lsb_to_idx[lsb]];
            return (static_cast<uint64_t>(pid) << mid_bits) | mid;
        } else if (mode == CompactMode::MsbOnly) {
            return (static_cast<uint64_t>(msb_to_compact[s >> msb_shift]) << msb_shift) | (s & low_mask);
        }
        return s;
    }
};

// ============================================================================
// Core High-Performance Parallel Solver (works with StaticBoard or DynamicBoard)
// ============================================================================
template <typename Board>
SolveOutput run_solver(const Board& board, int W, int H, Boundary boundary, const Config& cfg) {
    using State = typename Board::State;
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    const int N = W * H;
    const uint64_t total_states = 1ULL << N;
    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    SolveOutput result;
    result.width = W;
    result.height = H;
    result.boundary = boundary;
    result.total_states = total_states;

    CompactIndex cidx_map;
    cidx_map.init(W, H, boundary);
    const uint64_t compact_states = cidx_map.compact_states;

    // ========================================================================
    // PASS 1: Lock-Free Multi-Threaded Cycle Discovery (1 bit per compact state)
    // ========================================================================
    const uint64_t num_words = (compact_states + 63ULL) / 64ULL;
    auto visited = std::unique_ptr<std::atomic<uint64_t>[]>(new std::atomic<uint64_t>[num_words]);

    {
        std::vector<std::thread> init_threads;
        int init_t = (num_words >= 65536) ? num_threads : 1;
        init_threads.reserve(init_t);
        for (int t = 0; t < init_t; ++t) {
            uint64_t begin = (num_words * t) / init_t;
            uint64_t end = (num_words * (t + 1)) / init_t;
            init_threads.emplace_back([&, begin, end]() {
                for (uint64_t i = begin; i < end; ++i) {
                    visited[i].store(0ULL, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : init_threads) th.join();
    }
    visited[0].store(1ULL, std::memory_order_relaxed);

    auto mark_path_visited = [&](const std::vector<State>& path) {
        for (State u : path) {
            uint64_t idx = cidx_map.to_compact(static_cast<uint64_t>(u));
            uint64_t w = idx >> 6;
            uint64_t bit = 1ULL << (idx & 63u);
            if ((visited[w].load(std::memory_order_relaxed) & bit) == 0) {
                visited[w].fetch_or(bit, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::vector<uint64_t>> thread_seeds(num_threads);

    auto walk_state = [&](State s, PathTracker<State>& tracker, std::vector<uint64_t>& seeds) {
        tracker.clear();
        State curr = s;
        while (true) {
            const uint64_t ci = cidx_map.to_compact(static_cast<uint64_t>(curr));
            if ((visited[ci >> 6].load(std::memory_order_relaxed) >> (ci & 63u)) & 1ULL) {
                break;
            }
            if (tracker.insert_or_detect(curr)) {
                seeds.push_back(static_cast<uint64_t>(curr));
                break;
            }
            const State nxt = board.step(curr);
            if (nxt == 0 || board.escapes(nxt)) break;
            curr = board.canon(nxt);
        }
        mark_path_visited(tracker.path);
    };

    if (cidx_map.mode == CompactMode::Flat) {
        std::atomic<uint64_t> next_s{1};
        const uint64_t chunk_sz = std::max<uint64_t>(256, total_states / (num_threads * 64ULL));
        const int actual_t = (total_states >= 4096) ? num_threads : 1;
        std::vector<std::thread> workers;
        workers.reserve(actual_t);
        for (int t = 0; t < actual_t; ++t) {
            workers.emplace_back([&, t]() {
                PathTracker<State> tracker;
                auto& seeds = thread_seeds[t];
                while (true) {
                    uint64_t start = next_s.fetch_add(chunk_sz, std::memory_order_relaxed);
                    if (start >= total_states) break;
                    uint64_t end = std::min(start + chunk_sz, total_states);
                    for (uint64_t si = start; si < end; ++si) {
                        State s = static_cast<State>(si);
                        if ((visited[si >> 6].load(std::memory_order_relaxed) >> (si & 63u)) & 1ULL) continue;
                        if (board.kPop3Dies && std::popcount(s) < 3) continue;
                        if (board.escapes(s)) continue;
                        if (board.canon(s) != s) continue;
                        walk_state(s, tracker, seeds);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    } else if (cidx_map.mode == CompactMode::Pair) {
        struct Task {
            uint32_t pid;
            uint64_t w_begin;
            uint64_t w_end;
        };
        std::vector<Task> tasks;
        const uint64_t wpb = cidx_map.words_per_block;
        const uint64_t block_words = std::clamp<uint64_t>(
            num_words / (static_cast<uint64_t>(num_threads) * 32ULL), 16ULL, 65536ULL);
        for (uint32_t pid = 0; pid < cidx_map.pair_msb.size(); ++pid) {
            for (uint64_t wb = 0; wb < wpb; wb += block_words) {
                tasks.push_back({pid, wb, std::min(wb + block_words, wpb)});
            }
        }

        std::atomic<size_t> next_task{0};
        const int actual_t = (num_words >= 64) ? num_threads : 1;
        std::vector<std::thread> workers;
        workers.reserve(actual_t);

        for (int t = 0; t < actual_t; ++t) {
            workers.emplace_back([&, t]() {
                PathTracker<State> tracker;
                auto& seeds = thread_seeds[t];
                const int msb_shift = cidx_map.msb_shift;

                while (true) {
                    size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (tid >= tasks.size()) break;
                    const Task& task = tasks[tid];
                    const uint32_t pid = task.pid;
                    const State tb_bits = (static_cast<State>(cidx_map.pair_msb[pid]) << msb_shift) |
                                          static_cast<State>(cidx_map.pair_lsb[pid]);
                    const bool strict_d2 = (cidx_map.pair_strict_d2[pid] != 0);
                    const uint64_t base_word = static_cast<uint64_t>(pid) * wpb;

                    for (uint64_t rel_w = task.w_begin; rel_w < task.w_end; ++rel_w) {
                        const uint64_t w_idx = base_word + rel_w;
                        uint64_t todo = ~visited[w_idx].load(std::memory_order_relaxed);
                        if (!todo) continue;

                        const uint64_t mid_base = rel_w << 6;
                        while (todo) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(todo));
                            todo &= todo - 1;
                            const State s = tb_bits | (static_cast<State>(mid_base | bit) << W);

                            if (board.col_escapes(s)) continue;
                            if (board.kPop3Dies && std::popcount(s) < 3) continue;
                            if (board.kSquare || !strict_d2) {
                                if (board.canon(s) != s) continue;
                            }
                            if ((visited[w_idx].load(std::memory_order_relaxed) >> bit) & 1ULL) continue;

                            walk_state(s, tracker, seeds);
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    } else {
        // CompactMode::MsbOnly
        struct Task {
            uint32_t compact_msb;
            uint64_t w_begin;
            uint64_t w_end;
        };
        std::vector<Task> tasks;
        const uint64_t wpb = cidx_map.words_per_block;
        const uint64_t block_words = std::clamp<uint64_t>(
            num_words / (static_cast<uint64_t>(num_threads) * 32ULL), 16ULL, 65536ULL);
        for (uint32_t ci = 0; ci < cidx_map.compact_to_msb.size(); ++ci) {
            for (uint64_t wb = 0; wb < wpb; wb += block_words) {
                tasks.push_back({ci, wb, std::min(wb + block_words, wpb)});
            }
        }

        std::atomic<size_t> next_task{0};
        const int actual_t = (num_words >= 64) ? num_threads : 1;
        std::vector<std::thread> workers;
        workers.reserve(actual_t);

        for (int t = 0; t < actual_t; ++t) {
            workers.emplace_back([&, t]() {
                PathTracker<State> tracker;
                auto& seeds = thread_seeds[t];
                const uint32_t row_mask = cidx_map.row_mask;
                const int msb_shift = cidx_map.msb_shift;
                const uint64_t cpm = cidx_map.chunks_per_mid;

                while (true) {
                    size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (tid >= tasks.size()) break;
                    const Task& task = tasks[tid];
                    const uint32_t ci = task.compact_msb;
                    const uint32_t msb_val = cidx_map.compact_to_msb[ci];
                    const State msb_bits = static_cast<State>(msb_val) << msb_shift;
                    const bool msb_strict = (cidx_map.msb_strict_d2[ci] != 0);
                    const uint64_t base_word = static_cast<uint64_t>(ci) * wpb;

                    for (uint64_t rel_w = task.w_begin; rel_w < task.w_end; ++rel_w) {
                        const uint64_t w_idx = base_word + rel_w;
                        const uint64_t vmask = (W <= 6)
                            ? cidx_map.valid_lsb_masks[ci]
                            : cidx_map.valid_lsb_masks[ci * cpm + (rel_w & (cpm - 1))];
                        uint64_t todo = (~visited[w_idx].load(std::memory_order_relaxed)) & vmask;
                        if (!todo) continue;

                        const State low_base = static_cast<State>(rel_w << 6);
                        while (todo) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(todo));
                            todo &= todo - 1;
                            const State s = msb_bits | (low_base | static_cast<State>(bit));

                            if (board.col_escapes(s)) continue;
                            if (board.kPop3Dies && std::popcount(s) < 3) continue;

                            const uint32_t lsb = static_cast<uint32_t>(s) & row_mask;
                            const bool guaranteed_d2 =
                                msb_strict && (msb_val < lsb) && (msb_val < rev_bits(lsb, W));
                            if (board.kSquare || !guaranteed_d2) {
                                if (board.canon(s) != s) continue;
                            }
                            if ((visited[w_idx].load(std::memory_order_relaxed) >> bit) & 1ULL) continue;

                            walk_state(s, tracker, seeds);
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
    }

    const auto t_pass1_end = Clock::now();
    result.pass1_ms = std::chrono::duration<double, std::milli>(t_pass1_end - t_start).count();

    visited.reset();

    // ========================================================================
    // Deduplicate & Expand Discovered Cycles (Symmetry Orbits + Concrete Cycles)
    // ========================================================================
    DynamicBoard dyn_board(W, H, boundary);
    size_t unique_concrete = 0;
    std::vector<SymOrbitInfo> sym_orbits =
        expand_discovered_cycles(dyn_board, thread_seeds, unique_concrete);

    const size_t num_sym_orbits = sym_orbits.size();
    result.unique_symmetry_cycles = num_sym_orbits;
    result.unique_concrete_cycles = unique_concrete;

    // ========================================================================
    // PASS 2 (Optional): Exact Basin Sizes & Minimal Starting Seeds
    // Component IDs: 0 = dies, 1..K = repeating orbits, K+1 = escaped
    // ========================================================================
    const size_t comp_elem_bytes =
        (num_sym_orbits < static_cast<size_t>(std::numeric_limits<uint16_t>::max()) - 2) ? 2 : 4;
    const uint64_t pass2_bytes = compact_states * comp_elem_bytes;
    constexpr uint64_t kMaxPass2Bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL; // 8 GiB safety cap

    bool do_basins = cfg.compute_basins;
    if (do_basins && pass2_bytes > kMaxPass2Bytes) {
        std::cerr << "[info] Skipping Pass 2 basins (" << (pass2_bytes / (1024ULL * 1024ULL * 1024ULL))
                  << " GiB needed exceeds 8 GiB safety cap; cycles are still 100% exact).\n";
        do_basins = false;
    }
    result.has_basins = do_basins;

    if (do_basins) {
        auto run_pass2 = [&]<typename CompT>() {
            constexpr CompT kUnassigned = std::numeric_limits<CompT>::max();
            const CompT kEscaped = static_cast<CompT>(num_sym_orbits + 1);
            auto comp = std::unique_ptr<std::atomic<CompT>[]>(new std::atomic<CompT>[compact_states]);

            {
                int init_t = (compact_states >= 65536) ? num_threads : 1;
                std::vector<std::thread> init_threads;
                init_threads.reserve(init_t);
                for (int t = 0; t < init_t; ++t) {
                    uint64_t begin = (compact_states * t) / init_t;
                    uint64_t end = (compact_states * (t + 1)) / init_t;
                    init_threads.emplace_back([&, begin, end]() {
                        for (uint64_t i = begin; i < end; ++i) {
                            comp[i].store(kUnassigned, std::memory_order_relaxed);
                        }
                    });
                }
                for (auto& th : init_threads) th.join();
            }

            comp[0].store(0, std::memory_order_relaxed);
            for (const auto& orbit : sym_orbits) {
                CompT cid = static_cast<CompT>(orbit.orbit_id);
                for (uint64_t qs : orbit.q_states) {
                    comp[cidx_map.to_compact(qs)].store(cid, std::memory_order_relaxed);
                }
            }

            const size_t num_comps = num_sym_orbits + 1; // 0 = dies, 1..K = repeating orbits
            static constexpr size_t kMaxTiedCands = 64;

            struct ThreadStats {
                std::vector<uint64_t> counts;
                std::vector<uint8_t> best_pop;
                std::vector<std::vector<uint64_t>> best_cands;

                explicit ThreadStats(size_t n)
                    : counts(n, 0), best_pop(n, 255), best_cands(n) {}

                inline void record(uint32_t cid, uint64_t s, uint32_t orbit_weight, uint8_t pop) {
                    if (cid >= counts.size()) return; // escaped (counted by subtraction from total_states)
                    counts[cid] += orbit_weight;
                    if (cid == 0) return;
                    if (pop < best_pop[cid]) {
                        best_pop[cid] = pop;
                        best_cands[cid].clear();
                        best_cands[cid].push_back(s);
                    } else if (pop == best_pop[cid] && best_cands[cid].size() < kMaxTiedCands) {
                        best_cands[cid].push_back(s);
                    }
                }
            };

            std::vector<ThreadStats> tstats;
            tstats.reserve(num_threads);
            for (int t = 0; t < num_threads; ++t) tstats.emplace_back(num_comps);

            auto resolve_comp = [&](State s, std::vector<State>& path) -> uint32_t {
                const uint64_t sidx = cidx_map.to_compact(static_cast<uint64_t>(s));
                CompT c = comp[sidx].load(std::memory_order_relaxed);
                if (c != kUnassigned) return static_cast<uint32_t>(c);

                path.clear();
                State curr = s;
                uint64_t ci = sidx;
                while ((c = comp[ci].load(std::memory_order_relaxed)) == kUnassigned) {
                    path.push_back(curr);
                    State nxt = board.step(curr);
                    if (nxt == 0) {
                        c = 0;
                        break;
                    }
                    if (board.escapes(nxt)) {
                        c = kEscaped;
                        break;
                    }
                    curr = board.canon(nxt);
                    ci = cidx_map.to_compact(static_cast<uint64_t>(curr));
                }
                for (State u : path) {
                    comp[cidx_map.to_compact(static_cast<uint64_t>(u))].store(c, std::memory_order_relaxed);
                }
                return static_cast<uint32_t>(c);
            };

            if (cidx_map.mode == CompactMode::Flat) {
                std::atomic<uint64_t> next_s{0};
                const uint64_t chunk_sz = std::max<uint64_t>(256, total_states / (num_threads * 64ULL));
                const int actual_t = (total_states >= 4096) ? num_threads : 1;
                std::vector<std::thread> workers;
                workers.reserve(actual_t);
                for (int t = 0; t < actual_t; ++t) {
                    workers.emplace_back([&, t]() {
                        std::vector<State> path;
                        path.reserve(128);
                        auto& st = tstats[t];
                        while (true) {
                            uint64_t start = next_s.fetch_add(chunk_sz, std::memory_order_relaxed);
                            if (start >= total_states) break;
                            uint64_t end = std::min(start + chunk_sz, total_states);
                            for (uint64_t si = start; si < end; ++si) {
                                State s = static_cast<State>(si);
                                if (board.escapes(s)) continue;
                                auto [is_c, w] = board.canon_and_orbit(s);
                                if (!is_c) continue;
                                uint8_t pop = static_cast<uint8_t>(std::popcount(s));
                                if (board.kPop3Dies && pop < 3) {
                                    st.counts[0] += w;
                                    continue;
                                }
                                uint32_t cid = resolve_comp(s, path);
                                st.record(cid, static_cast<uint64_t>(s), w, pop);
                            }
                        }
                    });
                }
                for (auto& th : workers) th.join();
            } else if (cidx_map.mode == CompactMode::Pair) {
                struct Task {
                    uint32_t pid;
                    uint64_t m_begin;
                    uint64_t m_end;
                };
                std::vector<Task> tasks;
                const uint64_t mids_per_pair = 1ULL << cidx_map.mid_bits;
                const uint64_t block_mids = std::clamp<uint64_t>(
                    compact_states / (static_cast<uint64_t>(num_threads) * 32ULL), 1024ULL, 1ULL << 20);
                for (uint32_t pid = 0; pid < cidx_map.pair_msb.size(); ++pid) {
                    for (uint64_t mb = 0; mb < mids_per_pair; mb += block_mids) {
                        tasks.push_back({pid, mb, std::min(mb + block_mids, mids_per_pair)});
                    }
                }

                std::atomic<size_t> next_task{0};
                const int actual_t = (compact_states >= 4096) ? num_threads : 1;
                std::vector<std::thread> workers;
                workers.reserve(actual_t);

                for (int t = 0; t < actual_t; ++t) {
                    workers.emplace_back([&, t]() {
                        std::vector<State> path;
                        path.reserve(128);
                        auto& st = tstats[t];
                        const int msb_shift = cidx_map.msb_shift;

                        while (true) {
                            size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                            if (tid >= tasks.size()) break;
                            const Task& task = tasks[tid];
                            const uint32_t pid = task.pid;
                            const State tb_bits = (static_cast<State>(cidx_map.pair_msb[pid]) << msb_shift) |
                                                  static_cast<State>(cidx_map.pair_lsb[pid]);
                            const bool strict_d2 = (cidx_map.pair_strict_d2[pid] != 0);

                            for (uint64_t mid = task.m_begin; mid < task.m_end; ++mid) {
                                const State s = tb_bits | (static_cast<State>(mid) << W);
                                if (board.col_escapes(s)) continue;

                                uint32_t w;
                                if (!board.kSquare && strict_d2) {
                                    w = 4;
                                } else {
                                    auto [is_c, ow] = board.canon_and_orbit(s);
                                    if (!is_c) continue;
                                    w = ow;
                                }

                                const uint8_t pop = static_cast<uint8_t>(std::popcount(s));
                                if (board.kPop3Dies && pop < 3) {
                                    st.counts[0] += w;
                                    continue;
                                }

                                const uint32_t cid = resolve_comp(s, path);
                                st.record(cid, static_cast<uint64_t>(s), w, pop);
                            }
                        }
                    });
                }
                for (auto& th : workers) th.join();
            } else {
                // CompactMode::MsbOnly
                struct Task {
                    uint32_t compact_msb;
                    uint64_t w_begin;
                    uint64_t w_end;
                };
                std::vector<Task> tasks;
                const uint64_t wpb = cidx_map.words_per_block;
                const uint64_t block_words = std::clamp<uint64_t>(
                    num_words / (static_cast<uint64_t>(num_threads) * 32ULL), 16ULL, 65536ULL);
                for (uint32_t ci = 0; ci < cidx_map.compact_to_msb.size(); ++ci) {
                    for (uint64_t wb = 0; wb < wpb; wb += block_words) {
                        tasks.push_back({ci, wb, std::min(wb + block_words, wpb)});
                    }
                }

                std::atomic<size_t> next_task{0};
                const int actual_t = (num_words >= 64) ? num_threads : 1;
                std::vector<std::thread> workers;
                workers.reserve(actual_t);

                for (int t = 0; t < actual_t; ++t) {
                    workers.emplace_back([&, t]() {
                        std::vector<State> path;
                        path.reserve(128);
                        auto& st = tstats[t];
                        const uint32_t row_mask = cidx_map.row_mask;
                        const int msb_shift = cidx_map.msb_shift;
                        const uint64_t cpm = cidx_map.chunks_per_mid;

                        while (true) {
                            size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                            if (tid >= tasks.size()) break;
                            const Task& task = tasks[tid];
                            const uint32_t ci = task.compact_msb;
                            const uint32_t msb_val = cidx_map.compact_to_msb[ci];
                            const State msb_bits = static_cast<State>(msb_val) << msb_shift;
                            const bool msb_strict = (cidx_map.msb_strict_d2[ci] != 0);

                            for (uint64_t rel_w = task.w_begin; rel_w < task.w_end; ++rel_w) {
                                uint64_t vmask = (W <= 6)
                                    ? cidx_map.valid_lsb_masks[ci]
                                    : cidx_map.valid_lsb_masks[ci * cpm + (rel_w & (cpm - 1))];
                                if (!vmask) continue;

                                const State low_base = static_cast<State>(rel_w << 6);
                                while (vmask) {
                                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(vmask));
                                    vmask &= vmask - 1;
                                    const State s = msb_bits | (low_base | static_cast<State>(bit));

                                    if (board.col_escapes(s)) continue;

                                    const uint32_t lsb = static_cast<uint32_t>(s) & row_mask;
                                    const bool guaranteed_d2 =
                                        msb_strict && (msb_val < lsb) && (msb_val < rev_bits(lsb, W));

                                    uint32_t w;
                                    if (!board.kSquare && guaranteed_d2) {
                                        w = 4;
                                    } else {
                                        auto [is_c, ow] = board.canon_and_orbit(s);
                                        if (!is_c) continue;
                                        w = ow;
                                    }

                                    const uint8_t pop = static_cast<uint8_t>(std::popcount(s));
                                    if (board.kPop3Dies && pop < 3) {
                                        st.counts[0] += w;
                                        continue;
                                    }

                                    const uint32_t cid = resolve_comp(s, path);
                                    st.record(cid, static_cast<uint64_t>(s), w, pop);
                                }
                            }
                        }
                    });
                }
                for (auto& th : workers) th.join();
            }

            uint64_t dying = 0;
            for (int t = 0; t < num_threads; ++t) dying += tstats[t].counts[0];
            uint64_t repeating = 0;

            for (size_t i = 0; i < num_sym_orbits; ++i) {
                uint32_t cid = static_cast<uint32_t>(i + 1);
                auto& orb = sym_orbits[i];
                uint64_t sum = 0;
                uint8_t min_p = 255;
                for (int t = 0; t < num_threads; ++t) {
                    sum += tstats[t].counts[cid];
                    if (tstats[t].best_pop[cid] < min_p) {
                        min_p = tstats[t].best_pop[cid];
                    }
                }
                orb.total_basin_states = sum;
                repeating += sum;
                orb.best_seed_pop = min_p;
                for (int t = 0; t < num_threads; ++t) {
                    if (tstats[t].best_pop[cid] == min_p) {
                        for (uint64_t cand : tstats[t].best_cands[cid]) {
                            orb.best_seed_cands.push_back(cand);
                        }
                    }
                }
                std::sort(orb.best_seed_cands.begin(), orb.best_seed_cands.end());
                orb.best_seed_cands.erase(
                    std::unique(orb.best_seed_cands.begin(), orb.best_seed_cands.end()),
                    orb.best_seed_cands.end());
            }

            result.dying_states = dying;
            result.repeating_states = repeating;
            result.escaped_states = total_states - dying - repeating;
        };

        if (comp_elem_bytes == 2) {
            run_pass2.template operator()<uint16_t>();
        } else {
            run_pass2.template operator()<uint32_t>();
        }

        const auto t_pass2_end = Clock::now();
        result.pass2_ms = std::chrono::duration<double, std::milli>(t_pass2_end - t_pass1_end).count();
    }

    // ========================================================================
    // Assemble Final Results (Concrete or Symmetry-Deduplicated)
    // ========================================================================
    assemble_results(dyn_board, sym_orbits, cfg, do_basins, result);

    const auto t_end = Clock::now();
    result.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

// ============================================================================
// Zero-RAM AVX2 + BMI2 Streaming Cycle Engine (Boundary::Infinite, W>=4, H>=3)
//
// Exploits:
//  1) 4-border no-111 shell enumeration with exact D_2 / D_4 border ordering
//  2) BMI2 _pdep_u64 interior scatter + 4-wide AVX2 step/escape/popcount filter
//  3) Exact (popcount, bitmask) cycle-minimum pruning + register Brent detection
// Uses ~0 bytes of state RAM (L1/register resident -> zero DRAM cache misses!).
// ============================================================================
#if defined(__AVX2__) && defined(__BMI2__)
template <int W, int H>
SolveOutput run_streaming_avx2(const Config& cfg) {
    using Board = StaticBoard<W, H, Boundary::Infinite>;
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    static_assert(W >= 4 && H >= 3 && W * H <= 52, "AVX2 streaming requires W>=4, H>=3, W*H<=52");
    constexpr int N = W * H;
    constexpr int kIntW = W - 2;
    constexpr int kIntH = H - 2;
    constexpr int kIntBits = kIntW * kIntH;
    constexpr uint64_t kIntCount = 1ULL << kIntBits;
    constexpr bool kSquare = (W == H);

    constexpr uint64_t kInteriorMask = []() {
        uint64_t m = 0;
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                m |= (1ULL << (r * W + c));
            }
        }
        return m;
    }();

    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    SolveOutput result;
    result.width = W;
    result.height = H;
    result.boundary = Boundary::Infinite;
    result.has_basins = false;
    result.total_states = 1ULL << N;

    // Precompute all no-111 W-bit rows and valid msb rows (r <= rev(r))
    const uint32_t row_count = 1u << W;
    std::vector<uint32_t> valid_rows;
    std::vector<uint32_t> valid_msbs;
    valid_rows.reserve(row_count);
    for (uint32_t r = 0; r < row_count; ++r) {
        if (has_111(r)) continue;
        valid_rows.push_back(r);
        if (r <= rev_bits(r, W)) valid_msbs.push_back(r);
    }

    // Precompute valid interior column bit-masks (H-2 bits) for each of the 4 corner pairs (bot_corner, top_corner)
    struct ColEntry {
        uint64_t left_bits;   // placed in col 0, rows 1..H-2
        uint64_t right_bits;  // placed in col W-1, rows 1..H-2
        uint32_t full_col;    // H-bit column value (for square D_4 comparison)
        uint32_t rev_col;     // rev_bits(full_col, H)
    };
    std::vector<ColEntry> col_entries[4]; // index = (top_bit << 1) | bot_bit
    const uint32_t col_mid_count = 1u << (H - 2);
    for (uint32_t tb = 0; tb < 4; ++tb) {
        uint32_t bot_b = tb & 1u;
        uint32_t top_b = (tb >> 1) & 1u;
        for (uint32_t cm = 0; cm < col_mid_count; ++cm) {
            uint32_t full_c = bot_b | (cm << 1) | (top_b << (H - 1));
            if (has_111(full_c)) continue;
            uint64_t lbits = 0, rbits = 0;
            for (int r = 1; r < H - 1; ++r) {
                if ((cm >> (r - 1)) & 1u) {
                    lbits |= (1ULL << (r * W));
                    rbits |= (1ULL << (r * W + (W - 1)));
                }
            }
            col_entries[tb].push_back({lbits, rbits, full_c, rev_bits(full_c, H)});
        }
    }

    // Build dynamic work tasks: each task is (msb, lsb_idx_begin, lsb_idx_end)
    struct Task {
        uint32_t msb;
        uint32_t lsb_begin;
        uint32_t lsb_end;
    };
    std::vector<Task> tasks;
    // Target ~2,000-10,000 well-sized tasks for near-perfect 20-thread load balancing
    const uint32_t lsb_chunk = (kIntBits >= 20) ? 1u
                             : (kIntBits >= 16) ? 16u
                             : 256u;
    for (uint32_t msb : valid_msbs) {
        // Find first valid_row >= msb
        auto it = std::lower_bound(valid_rows.begin(), valid_rows.end(), msb);
        uint32_t start_idx = static_cast<uint32_t>(it - valid_rows.begin());
        uint32_t total_lsb = static_cast<uint32_t>(valid_rows.size());
        for (uint32_t b = start_idx; b < total_lsb; b += lsb_chunk) {
            tasks.push_back({msb, b, std::min(b + lsb_chunk, total_lsb)});
        }
    }

    std::atomic<size_t> next_task{0};
    std::atomic<size_t> completed_tasks{0};
    std::atomic<uint64_t> scanned_states{0};
    std::atomic<uint64_t> total_seeds_found{0};
    std::mutex progress_mu;
    auto last_progress = t_start;
    const bool report_progress = (N >= 40);

    std::vector<std::vector<uint64_t>> thread_seeds(num_threads);
    const int actual_t = (tasks.size() >= 2) ? num_threads : 1;
    std::vector<std::thread> workers;
    workers.reserve(actual_t);

    constexpr uint64_t kLaneBitOffsets[4] = {
        0ULL,
        1ULL << (W + 1),
        2ULL << (W + 1),
        3ULL << (W + 1)
    };
    constexpr int kLanePopOffsets[4] = {0, 1, 1, 2};

    for (int t = 0; t < actual_t; ++t) {
        workers.emplace_back([&, t]() {
            auto& seeds = thread_seeds[t];
            const __m256i vNotLeft  = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kNotLeft)));
            const __m256i vNotRight = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kNotRight)));
            const __m256i vFullMask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kFullMask)));
            const __m256i vRow3Mask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kRow3Mask)));
            const __m256i vCol3Mask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kCol3Mask)));
            const __m256i vLaneBits = _mm256_setr_epi64x(
                static_cast<long long>(kLaneBitOffsets[0]),
                static_cast<long long>(kLaneBitOffsets[1]),
                static_cast<long long>(kLaneBitOffsets[2]),
                static_cast<long long>(kLaneBitOffsets[3]));
            const __m256i vLanePops = _mm256_setr_epi64x(0, 1, 1, 2);
            const __m256i vPopLut = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
            const __m256i vLowNibble = _mm256_set1_epi8(0x0f);
            const __m256i vZero = _mm256_setzero_si256();

            while (true) {
                size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                if (tid >= tasks.size()) break;
                const Task& task = tasks[tid];
                const uint32_t msb = task.msb;
                const uint32_t rmsb = rev_bits(msb, W);
                const bool msb_strict = (msb < rmsb);
                const uint64_t msb_bits = static_cast<uint64_t>(msb) << ((H - 1) * W);
                const uint32_t top_l = msb & 1u;
                const uint32_t top_r = (msb >> (W - 1)) & 1u;

                uint64_t local_scanned = 0;
                const size_t seeds_before = seeds.size();

                for (uint32_t li = task.lsb_begin; li < task.lsb_end; ++li) {
                    const uint32_t lsb = valid_rows[li];
                    const uint32_t rlsb = rev_bits(lsb, W);
                    if (rlsb < msb) continue;

                    const bool tb_strict = msb_strict && (msb < lsb) && (msb < rlsb);
                    const uint64_t tb_bits = msb_bits | static_cast<uint64_t>(lsb);
                    const uint32_t bot_l = lsb & 1u;
                    const uint32_t bot_r = (lsb >> (W - 1)) & 1u;

                    const auto& l_list = col_entries[(top_l << 1) | bot_l];
                    const auto& r_list = col_entries[(top_r << 1) | bot_r];

                    for (const auto& lc : l_list) {
                        if constexpr (kSquare) {
                            if (lc.full_col < msb || lc.rev_col < msb) continue;
                        }
                        const bool l_strict = !kSquare || (tb_strict && msb < lc.full_col && msb < lc.rev_col);
                        const uint64_t tbl_bits = tb_bits | lc.left_bits;

                        for (const auto& rc : r_list) {
                            if constexpr (kSquare) {
                                if (rc.full_col < msb || rc.rev_col < msb) continue;
                            }
                            const bool strict_sym = kSquare
                                ? (l_strict && msb < rc.full_col && msb < rc.rev_col)
                                : tb_strict;
                            const uint64_t border_bits = tbl_bits | rc.right_bits;

                            local_scanned += kIntCount;

                            for (uint64_t k = 0; k < kIntCount; k += 4) {
                                const uint64_t base = border_bits | _pdep_u64(k, kInteriorMask);
                                const int pop_base = std::popcount(base);

                                const __m256i b = _mm256_or_si256(_mm256_set1_epi64x(static_cast<long long>(base)), vLaneBits);
                                const __m256i pop_s = _mm256_add_epi64(_mm256_set1_epi64x(pop_base), vLanePops);

                                // 4-wide SWAR Game of Life step
                                const __m256i w = _mm256_and_si256(_mm256_slli_epi64(b, 1), vNotLeft);
                                const __m256i e = _mm256_and_si256(_mm256_srli_epi64(b, 1), vNotRight);
                                const __m256i c0 = _mm256_xor_si256(w, e);
                                const __m256i c1 = _mm256_and_si256(w, e);
                                const __m256i h0 = _mm256_xor_si256(c0, b);
                                const __m256i h1 = _mm256_or_si256(c1, _mm256_and_si256(c0, b));

                                const __m256i n0 = _mm256_and_si256(_mm256_slli_epi64(h0, W), vFullMask);
                                const __m256i n1 = _mm256_and_si256(_mm256_slli_epi64(h1, W), vFullMask);
                                const __m256i s0 = _mm256_srli_epi64(h0, W);
                                const __m256i s1 = _mm256_srli_epi64(h1, W);

                                const __m256i ns0 = _mm256_xor_si256(n0, s0);
                                const __m256i sum0 = _mm256_xor_si256(ns0, c0);
                                const __m256i carry0 = _mm256_or_si256(_mm256_and_si256(n0, s0), _mm256_and_si256(ns0, c0));

                                const __m256i a_or_d = _mm256_or_si256(n1, s1);
                                const __m256i e_or_f = _mm256_or_si256(c1, carry0);
                                const __m256i ex1 = _mm256_or_si256(
                                    _mm256_andnot_si256(e_or_f, _mm256_xor_si256(n1, s1)),
                                    _mm256_andnot_si256(a_or_d, _mm256_xor_si256(c1, carry0)));
                                const __m256i nxt = _mm256_and_si256(ex1, _mm256_or_si256(sum0, b));

                                // 4-wide escape check (row3 | col3)
                                const __m256i r_esc = _mm256_and_si256(
                                    _mm256_and_si256(nxt, _mm256_srli_epi64(nxt, 1)),
                                    _mm256_and_si256(_mm256_srli_epi64(nxt, 2), vRow3Mask));
                                const __m256i c_esc = _mm256_and_si256(
                                    _mm256_and_si256(nxt, _mm256_srli_epi64(nxt, W)),
                                    _mm256_and_si256(_mm256_srli_epi64(nxt, 2 * W), vCol3Mask));
                                const __m256i esc = _mm256_or_si256(r_esc, c_esc);

                                // 4-wide popcount of nxt
                                const __m256i lo_n = _mm256_shuffle_epi8(vPopLut, _mm256_and_si256(nxt, vLowNibble));
                                const __m256i hi_n = _mm256_shuffle_epi8(vPopLut, _mm256_and_si256(_mm256_srli_epi16(nxt, 4), vLowNibble));
                                const __m256i pop_nxt = _mm256_sad_epu8(_mm256_add_epi8(lo_n, hi_n), vZero);

                                // Keep lanes with nxt != 0 && esc == 0 && pop_nxt >= pop_s
                                const __m256i bad = _mm256_or_si256(
                                    _mm256_cmpeq_epi64(nxt, vZero),
                                    _mm256_cmpgt_epi64(pop_s, pop_nxt));
                                const __m256i keep = _mm256_andnot_si256(bad, _mm256_cmpeq_epi64(esc, vZero));
                                int survivors = _mm256_movemask_pd(_mm256_castsi256_pd(keep));

                                if (__builtin_expect(survivors != 0, 0)) {
                                    alignas(32) uint64_t nxt_arr[4];
                                    _mm256_store_si256(reinterpret_cast<__m256i*>(nxt_arr), nxt);
                                    while (survivors) {
                                        const int lane = std::countr_zero(static_cast<unsigned>(survivors));
                                        survivors &= survivors - 1;
                                        const typename Board::State s =
                                            static_cast<typename Board::State>(base | kLaneBitOffsets[lane]);
                                        const int pop_lane = pop_base + kLanePopOffsets[lane];
                                        const typename Board::State nxt1 =
                                            static_cast<typename Board::State>(nxt_arr[lane]);

                                        // Fast still-life shortcut (no extra step needed)
                                        if (nxt1 == s) {
                                            if (strict_sym || Board::canon(s) == s) {
                                                seeds.push_back(static_cast<uint64_t>(s));
                                            }
                                            continue;
                                        }

                                        // Exact Step-2 and Step-3 pre-filter BEFORE expensive canon() calls:
                                        // Any true cycle minimum must stay non-zero, non-escaping, and pop >= pop(s) on every step!
                                        const typename Board::State nxt2 = Board::step(nxt1);
                                        if (nxt2 == 0 || Board::escapes(nxt2) || std::popcount(nxt2) < pop_lane) continue;
                                        if (nxt2 != s) {
                                            const typename Board::State nxt3 = Board::step(nxt2);
                                            if (nxt3 == 0 || Board::escapes(nxt3) || std::popcount(nxt3) < pop_lane) continue;
                                        }

                                        if (!strict_sym && Board::canon(s) != s) continue;

                                        const int pop1 = std::popcount(nxt1);
                                        typename Board::State curr = Board::canon(nxt1);
                                        if (pop1 == pop_lane && curr < s) continue;
                                        if (curr == s) {
                                            seeds.push_back(static_cast<uint64_t>(s));
                                            continue;
                                        }

                                        // Register-only Brent cycle detection (zero RAM!)
                                        typename Board::State tortoise = curr;
                                        uint32_t power = 2;
                                        uint32_t lam = 0;
                                        while (true) {
                                            const typename Board::State nx = Board::step(curr);
                                            if (nx == 0 || Board::escapes(nx)) break;
                                            const int pn = std::popcount(nx);
                                            if (pn < pop_lane) break;
                                            curr = Board::canon(nx);
                                            if (pn == pop_lane && curr < s) break;
                                            if (curr == s) {
                                                seeds.push_back(static_cast<uint64_t>(s));
                                                break;
                                            }
                                            if (curr == tortoise) break;
                                            if (++lam == power) {
                                                tortoise = curr;
                                                power <<= 1;
                                                lam = 0;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                size_t done = completed_tasks.fetch_add(1, std::memory_order_relaxed) + 1;
                uint64_t sc = scanned_states.fetch_add(local_scanned, std::memory_order_relaxed) + local_scanned;
                uint64_t sf = total_seeds_found.fetch_add(seeds.size() - seeds_before, std::memory_order_relaxed) +
                              (seeds.size() - seeds_before);

                if (report_progress && (done % 16 == 0 || done == tasks.size())) {
                    std::unique_lock<std::mutex> lk(progress_mu, std::try_to_lock);
                    if (lk.owns_lock()) {
                        auto now = Clock::now();
                        double since = std::chrono::duration<double>(now - last_progress).count();
                        if (since >= 10.0 || done == tasks.size()) {
                            last_progress = now;
                            double elapsed = std::chrono::duration<double>(now - t_start).count();
                            double pct = 100.0 * static_cast<double>(done) / static_cast<double>(tasks.size());
                            double eta = (done > 0 && done < tasks.size())
                                ? elapsed * static_cast<double>(tasks.size() - done) / static_cast<double>(done)
                                : 0.0;
                            double rate_b = (elapsed > 0.0) ? (static_cast<double>(sc) / elapsed / 1e9) : 0.0;
                            std::cerr << std::fixed << std::setprecision(1)
                                      << "[" << W << "x" << H << "] " << pct << "% (" << done << "/" << tasks.size()
                                      << ")  elapsed=" << elapsed << "s  eta=" << eta << "s"
                                      << "  4-border-rate=" << rate_b << "B/s  sym-cycles=" << sf << "\n";
                        }
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    const auto t_pass1_end = Clock::now();
    result.pass1_ms = std::chrono::duration<double, std::milli>(t_pass1_end - t_start).count();

    DynamicBoard dyn_board(W, H, Boundary::Infinite);
    size_t unique_concrete = 0;
    std::vector<SymOrbitInfo> sym_orbits =
        expand_discovered_cycles(dyn_board, thread_seeds, unique_concrete);

    result.unique_symmetry_cycles = sym_orbits.size();
    result.unique_concrete_cycles = unique_concrete;
    assemble_results(dyn_board, sym_orbits, cfg, false, result);

    const auto t_end = Clock::now();
    result.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}
// ============================================================================
// Generation-2 2-Cell Ring + Dual-Unrolled 8-Board AVX2 Streaming Engine
// (Boundary::Infinite, W >= 6, H >= 5, W*H <= 56)
//
// Pre-prunes ALL 4 outer 2-cell border strips for BOTH Gen-1 and Gen-2 escapes:
//   - Cuts valid states by ~3.2x-4.5x before entering the inner core loop
//   - Guarantees !escapes(step(s)) for every core state -> deletes the entire
//     escape check & 2 YMM constants from the hot AVX2 inner loop!
//   - Dual-unrolls 8 boards per _pdep_u64 (for kCoreBits >= 3), halving
//     scalar->YMM domain-crossing overhead.
// ============================================================================
template <int W, int H>
SolveOutput run_streaming_gen2_avx2(const Config& cfg) {
    using Board = StaticBoard<W, H, Boundary::Infinite>;
    using State = typename Board::State;
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    static_assert(W >= 6 && H >= 5 && W * H <= 56, "Gen-2 AVX2 requires W>=6, H>=5, W*H<=56");
    constexpr int N = W * H;
    constexpr int kCoreW = W - 4;
    constexpr int kCoreH = H - 4;
    constexpr int kCoreBits = kCoreW * kCoreH;
    constexpr uint64_t kCoreCount = 1ULL << kCoreBits;
    constexpr bool kSquare = (W == H);

    [[maybe_unused]] constexpr uint64_t kCoreMask = []() {
        uint64_t m = 0;
        for (int r = 2; r < H - 2; ++r) {
            for (int c = 2; c < W - 2; ++c) {
                m |= (1ULL << (r * W + c));
            }
        }
        return m;
    }();

    constexpr int kBit0Pos = 2 * W + 2;
    constexpr int kBit2Pos = (W >= 7) ? (2 * W + 4) : (3 * W + 2);
    constexpr uint64_t kLaneBitOffsets[4] = {
        0ULL,
        1ULL << kBit0Pos,
        2ULL << kBit0Pos,
        3ULL << kBit0Pos
    };
    constexpr int kLanePopOffsets[4] = {0, 1, 1, 2};

    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    SolveOutput result;
    result.width = W;
    result.height = H;
    result.boundary = Boundary::Infinite;
    result.has_basins = false;
    result.total_states = 1ULL << N;

    // 1. Precompute Gen-1 valid rows and Gen-2 valid adjacent row lists (r0 -> list of valid r1)
    const uint32_t row_count = 1u << W;
    std::vector<uint32_t> valid_rows;
    std::vector<uint32_t> valid_msbs;
    std::vector<std::vector<uint32_t>> valid_adj_rows(row_count);
    for (uint32_t r0 = 0; r0 < row_count; ++r0) {
        if (has_111(r0)) continue;
        valid_rows.push_back(r0);
        if (r0 <= rev_bits(r0, W)) valid_msbs.push_back(r0);
        auto& adj = valid_adj_rows[r0];
        for (uint32_t r1 = 0; r1 < row_count; ++r1) {
            if (!has_111(evolve_border_row(r0, r1, W))) {
                adj.push_back(r1);
            }
        }
    }

    // 2. Precompute Gen-2 valid 2-column middle strips indexed by 8 fixed corner bits:
    //    key8 = c0_0 | (c0_1<<1) | (c0_{H-2}<<2) | (c0_{H-1}<<3)
    //         | (c1_0<<4) | (c1_1<<5) | (c1_{H-2}<<6) | (c1_{H-1}<<7)
    struct Col2Entry {
        uint64_t left_bits;   // col 0 & col 1 at rows 2..H-3
        uint64_t right_bits;  // col W-1 (outer) & col W-2 (inner) at rows 2..H-3
        uint32_t full_c0;     // H-bit outer column (for square D_4 comparison)
        uint32_t rev_c0;      // rev_bits(full_c0, H)
    };
    std::vector<Col2Entry> col2_table[256];
    const uint32_t mid_col_cnt = 1u << kCoreH;
    for (uint32_t key = 0; key < 256; ++key) {
        const uint32_t c0_base = (key & 1u) | (((key >> 1) & 1u) << 1) |
                                 (((key >> 2) & 1u) << (H - 2)) | (((key >> 3) & 1u) << (H - 1));
        const uint32_t c1_base = ((key >> 4) & 1u) | (((key >> 5) & 1u) << 1) |
                                 (((key >> 6) & 1u) << (H - 2)) | (((key >> 7) & 1u) << (H - 1));
        auto& vec = col2_table[key];
        for (uint32_t cm0 = 0; cm0 < mid_col_cnt; ++cm0) {
            const uint32_t full_c0 = c0_base | (cm0 << 2);
            if (has_111(full_c0)) continue;
            const uint32_t rc0 = rev_bits(full_c0, H);
            for (uint32_t cm1 = 0; cm1 < mid_col_cnt; ++cm1) {
                const uint32_t full_c1 = c1_base | (cm1 << 2);
                if (has_111(evolve_border_row(full_c0, full_c1, H))) continue;
                uint64_t lb = 0, rb = 0;
                for (int r = 2; r < H - 2; ++r) {
                    const uint32_t b0 = (cm0 >> (r - 2)) & 1u;
                    const uint32_t b1 = (cm1 >> (r - 2)) & 1u;
                    if (b0) {
                        lb |= (1ULL << (r * W));
                        rb |= (1ULL << (r * W + (W - 1)));
                    }
                    if (b1) {
                        lb |= (1ULL << (r * W + 1));
                        rb |= (1ULL << (r * W + (W - 2)));
                    }
                }
                vec.push_back({lb, rb, full_c0, rc0});
            }
        }
    }

    // 3. Build fine-grained dynamic tasks: (msb, lsb_idx_begin, lsb_idx_end)
    struct Task {
        uint32_t msb;
        uint32_t lsb_begin;
        uint32_t lsb_end;
    };
    std::vector<Task> tasks;
    const uint32_t lsb_chunk = (N >= 42) ? 1u : 4u;
    for (uint32_t msb : valid_msbs) {
        auto it = std::lower_bound(valid_rows.begin(), valid_rows.end(), msb);
        uint32_t start_idx = static_cast<uint32_t>(it - valid_rows.begin());
        uint32_t total_lsb = static_cast<uint32_t>(valid_rows.size());
        for (uint32_t b = start_idx; b < total_lsb; b += lsb_chunk) {
            tasks.push_back({msb, b, std::min(b + lsb_chunk, total_lsb)});
        }
    }

    std::atomic<size_t> next_task{0};
    std::atomic<size_t> completed_tasks{0};
    std::atomic<uint64_t> scanned_states{0};
    std::atomic<uint64_t> total_seeds_found{0};
    std::mutex progress_mu;
    auto last_progress = t_start;
    const bool report_progress = (N >= 42);

    std::vector<std::vector<uint64_t>> thread_seeds(num_threads);
    const int actual_t = (tasks.size() >= 2) ? num_threads : 1;
    std::vector<std::thread> workers;
    workers.reserve(actual_t);

    for (int t = 0; t < actual_t; ++t) {
        workers.emplace_back([&, t]() {
            auto& seeds = thread_seeds[t];
            const __m256i vNotLeft  = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kNotLeft)));
            const __m256i vNotRight = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kNotRight)));
            const __m256i vFullMask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kFullMask)));
            const __m256i vRow3Mask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kRow3Mask)));
            const __m256i vCol3Mask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kCol3Mask)));
            const __m256i vLaneBits = _mm256_setr_epi64x(
                static_cast<long long>(kLaneBitOffsets[0]),
                static_cast<long long>(kLaneBitOffsets[1]),
                static_cast<long long>(kLaneBitOffsets[2]),
                static_cast<long long>(kLaneBitOffsets[3]));
            const __m256i vLanePops = _mm256_setr_epi64x(0, 1, 1, 2);
            const __m256i vBit2Mask = _mm256_set1_epi64x(static_cast<long long>(1ULL << kBit2Pos));
            const __m256i vOne64    = _mm256_set1_epi64x(1);
            const __m256i vPopLut   = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
            const __m256i vLowNibble = _mm256_set1_epi8(0x0f);
            const __m256i vZero      = _mm256_setzero_si256();

            auto step_vec4 = [&](__m256i b) -> __m256i {
                const __m256i w = _mm256_and_si256(_mm256_slli_epi64(b, 1), vNotLeft);
                const __m256i e = _mm256_and_si256(_mm256_srli_epi64(b, 1), vNotRight);
                const __m256i c0 = _mm256_xor_si256(w, e);
                const __m256i c1 = _mm256_and_si256(w, e);
                const __m256i h0 = _mm256_xor_si256(c0, b);
                const __m256i h1 = _mm256_or_si256(c1, _mm256_and_si256(c0, b));

                // Defer vFullMask to a single final AND (bits >= N cannot shift downward!)
                const __m256i n0 = _mm256_slli_epi64(h0, W);
                const __m256i n1 = _mm256_slli_epi64(h1, W);
                const __m256i s0 = _mm256_srli_epi64(h0, W);
                const __m256i s1 = _mm256_srli_epi64(h1, W);

                const __m256i ns0 = _mm256_xor_si256(n0, s0);
                const __m256i sum0 = _mm256_xor_si256(ns0, c0);
                const __m256i carry0 = _mm256_or_si256(_mm256_and_si256(n0, s0), _mm256_and_si256(ns0, c0));

                const __m256i a_or_d = _mm256_or_si256(n1, s1);
                const __m256i e_or_f = _mm256_or_si256(c1, carry0);
                const __m256i ex1 = _mm256_or_si256(
                    _mm256_andnot_si256(e_or_f, _mm256_xor_si256(n1, s1)),
                    _mm256_andnot_si256(a_or_d, _mm256_xor_si256(c1, carry0)));
                return _mm256_and_si256(_mm256_and_si256(ex1, _mm256_or_si256(sum0, b)), vFullMask);
            };

            auto popcnt_vec4 = [&](__m256i v) -> __m256i {
                const __m256i lo_n = _mm256_shuffle_epi8(vPopLut, _mm256_and_si256(v, vLowNibble));
                const __m256i hi_n = _mm256_shuffle_epi8(vPopLut, _mm256_and_si256(_mm256_srli_epi16(v, 4), vLowNibble));
                return _mm256_sad_epu8(_mm256_add_epi8(lo_n, hi_n), vZero);
            };

            // Vectorized Step 2 (only entered when at least 1 lane survives Step 1!)
            auto eval_step2 = [&](__m256i nxt1, __m256i pop_s, __m256i bad1, __m256i& out_nxt2) -> int {
                const __m256i nxt2 = step_vec4(nxt1);
                out_nxt2 = nxt2;
                const __m256i r_esc = _mm256_and_si256(
                    _mm256_and_si256(nxt2, _mm256_srli_epi64(nxt2, 1)),
                    _mm256_and_si256(_mm256_srli_epi64(nxt2, 2), vRow3Mask));
                const __m256i c_esc = _mm256_and_si256(
                    _mm256_and_si256(nxt2, _mm256_srli_epi64(nxt2, W)),
                    _mm256_and_si256(_mm256_srli_epi64(nxt2, 2 * W), vCol3Mask));
                const __m256i esc2 = _mm256_or_si256(r_esc, c_esc);
                const __m256i pop2 = popcnt_vec4(nxt2);
                const __m256i bad2 = _mm256_or_si256(bad1, _mm256_cmpgt_epi64(pop_s, pop2));
                const __m256i keep2 = _mm256_andnot_si256(bad2, _mm256_cmpeq_epi64(esc2, vZero));
                return _mm256_movemask_pd(_mm256_castsi256_pd(keep2));
            };

            auto check_survivors = [&](int survivors, uint64_t base_vec, int pop_vec,
                                       __m256i nxt1_vec, __m256i nxt2_vec, bool strict_sym) {
                alignas(32) uint64_t nxt1_arr[4];
                alignas(32) uint64_t nxt2_arr[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(nxt1_arr), nxt1_vec);
                _mm256_store_si256(reinterpret_cast<__m256i*>(nxt2_arr), nxt2_vec);
                while (survivors) {
                    const int lane = std::countr_zero(static_cast<unsigned>(survivors));
                    survivors &= survivors - 1;
                    const State s = static_cast<State>(base_vec | kLaneBitOffsets[lane]);
                    if (__builtin_expect(s == 0, 0)) continue;
                    const int pop_lane = pop_vec + kLanePopOffsets[lane];
                    const State nxt1 = static_cast<State>(nxt1_arr[lane]);

                    if (nxt1 == s) {
                        if (strict_sym || Board::canon(s) == s) {
                            seeds.push_back(static_cast<uint64_t>(s));
                        }
                        continue;
                    }

                    // nxt2 already verified non-zero, non-escaping, pop >= pop_lane in AVX2!
                    const State nxt2 = static_cast<State>(nxt2_arr[lane]);
                    if (nxt2 != s) {
                        const State nxt3 = Board::step(nxt2);
                        if (nxt3 == 0 || Board::escapes(nxt3) || std::popcount(nxt3) < pop_lane) continue;
                    }

                    if (!strict_sym && Board::canon(s) != s) continue;

                    const int pop1 = std::popcount(nxt1);
                    State curr = Board::canon(nxt1);
                    if (pop1 == pop_lane && curr < s) continue;
                    if (curr == s) {
                        seeds.push_back(static_cast<uint64_t>(s));
                        continue;
                    }

                    State tortoise = curr;
                    uint32_t power = 2;
                    uint32_t lam = 0;
                    while (true) {
                        const State nx = Board::step(curr);
                        if (nx == 0 || Board::escapes(nx)) break;
                        const int pn = std::popcount(nx);
                        if (pn < pop_lane) break;
                        curr = Board::canon(nx);
                        if (pn == pop_lane && curr < s) break;
                        if (curr == s) {
                            seeds.push_back(static_cast<uint64_t>(s));
                            break;
                        }
                        if (curr == tortoise) break;
                        if (++lam == power) {
                            tortoise = curr;
                            power <<= 1;
                            lam = 0;
                        }
                    }
                }
            };

            while (true) {
                size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                if (tid >= tasks.size()) break;
                const Task& task = tasks[tid];
                const uint32_t msb = task.msb;
                const uint32_t rmsb = rev_bits(msb, W);
                const bool msb_strict = (msb < rmsb);
                const uint64_t msb_bits = static_cast<uint64_t>(msb) << ((H - 1) * W);
                const uint32_t top_l0 = (msb & 1u) << 3;
                const uint32_t top_l1 = ((msb >> 1) & 1u) << 7;
                const uint32_t top_r0 = ((msb >> (W - 1)) & 1u) << 3;
                const uint32_t top_r1 = ((msb >> (W - 2)) & 1u) << 7;
                const auto& rH2_list = valid_adj_rows[msb];

                uint64_t local_scanned = 0;
                const size_t seeds_before = seeds.size();

                for (uint32_t li = task.lsb_begin; li < task.lsb_end; ++li) {
                    const uint32_t lsb = valid_rows[li];
                    const uint32_t rlsb = rev_bits(lsb, W);
                    if (rlsb < msb) continue;

                    const bool tb_strict = msb_strict && (msb < lsb) && (msb < rlsb);
                    const uint64_t tb_bits = msb_bits | static_cast<uint64_t>(lsb);
                    const uint32_t bot_l0 = lsb & 1u;
                    const uint32_t bot_l1 = ((lsb >> 1) & 1u) << 4;
                    const uint32_t bot_r0 = (lsb >> (W - 1)) & 1u;
                    const uint32_t bot_r1 = ((lsb >> (W - 2)) & 1u) << 4;
                    const auto& r1_list = valid_adj_rows[lsb];

                    for (uint32_t rH2 : rH2_list) {
                        const uint64_t top2_bits = tb_bits | (static_cast<uint64_t>(rH2) << ((H - 2) * W));
                        const uint32_t lkey_top = top_l0 | top_l1 | ((rH2 & 1u) << 2) | (((rH2 >> 1) & 1u) << 6);
                        const uint32_t rkey_top = top_r0 | top_r1 | (((rH2 >> (W - 1)) & 1u) << 2) | (((rH2 >> (W - 2)) & 1u) << 6);

                        for (uint32_t r1 : r1_list) {
                            const uint32_t lkey = lkey_top | bot_l0 | bot_l1 | ((r1 & 1u) << 1) | (((r1 >> 1) & 1u) << 5);
                            const auto& l_list = col2_table[lkey];
                            if (l_list.empty()) continue;

                            const uint32_t rkey = rkey_top | bot_r0 | bot_r1 | (((r1 >> (W - 1)) & 1u) << 1) | (((r1 >> (W - 2)) & 1u) << 5);
                            const auto& r_list = col2_table[rkey];
                            if (r_list.empty()) continue;

                            const uint64_t row4_bits = top2_bits | (static_cast<uint64_t>(r1) << W);

                            for (const auto& lc : l_list) {
                                if constexpr (kSquare) {
                                    if (lc.full_c0 < msb || lc.rev_c0 < msb) continue;
                                }
                                const bool l_strict = !kSquare || (tb_strict && msb < lc.full_c0 && msb < lc.rev_c0);
                                const uint64_t row4l_bits = row4_bits | lc.left_bits;

                                for (const auto& rc : r_list) {
                                    if constexpr (kSquare) {
                                        if (rc.full_c0 < msb || rc.rev_c0 < msb) continue;
                                    }
                                    const bool strict_sym = kSquare
                                        ? (l_strict && msb < rc.full_c0 && msb < rc.rev_c0)
                                        : tb_strict;
                                    const uint64_t ring_bits = row4l_bits | rc.right_bits;

                                    local_scanned += kCoreCount;

                                    if constexpr (kCoreBits == 2) {
                                        const int pop_base = std::popcount(ring_bits);
                                        const __m256i b = _mm256_or_si256(_mm256_set1_epi64x(static_cast<long long>(ring_bits)), vLaneBits);
                                        const __m256i pop_s = _mm256_add_epi64(_mm256_set1_epi64x(pop_base), vLanePops);
                                        const __m256i nxt1 = step_vec4(b);
                                        const __m256i bad1 = _mm256_cmpgt_epi64(pop_s, popcnt_vec4(nxt1));
                                        if ((~_mm256_movemask_pd(_mm256_castsi256_pd(bad1))) & 0xF) {
                                            __m256i nxt2;
                                            int surv = eval_step2(nxt1, pop_s, bad1, nxt2);
                                            if (__builtin_expect(surv != 0, 0)) {
                                                check_survivors(surv, ring_bits, pop_base, nxt1, nxt2, strict_sym);
                                            }
                                        }
                                    } else {
                                        for (uint64_t k = 0; k < kCoreCount; k += 8) {
                                            const uint64_t base = ring_bits | _pdep_u64(k, kCoreMask);
                                            const int pop_base = std::popcount(base);

                                            const __m256i bA = _mm256_or_si256(_mm256_set1_epi64x(static_cast<long long>(base)), vLaneBits);
                                            const __m256i popA = _mm256_add_epi64(_mm256_set1_epi64x(pop_base), vLanePops);
                                            const __m256i bB = _mm256_or_si256(bA, vBit2Mask);
                                            const __m256i popB = _mm256_add_epi64(popA, vOne64);

                                            // Interleave both 4-wide Step 1 chains with ZERO branch between them (2x SIMD ILP!)
                                            const __m256i nxt1A = step_vec4(bA);
                                            const __m256i nxt1B = step_vec4(bB);
                                            const __m256i bad1A = _mm256_cmpgt_epi64(popA, popcnt_vec4(nxt1A));
                                            const __m256i bad1B = _mm256_cmpgt_epi64(popB, popcnt_vec4(nxt1B));

                                            const int surv1A = (~_mm256_movemask_pd(_mm256_castsi256_pd(bad1A))) & 0xF;
                                            const int surv1B = (~_mm256_movemask_pd(_mm256_castsi256_pd(bad1B))) & 0xF;
                                            if (__builtin_expect((surv1A | surv1B) != 0, 0)) {
                                                if (surv1A) {
                                                    __m256i nxt2A;
                                                    int survA = eval_step2(nxt1A, popA, bad1A, nxt2A);
                                                    if (survA) check_survivors(survA, base, pop_base, nxt1A, nxt2A, strict_sym);
                                                }
                                                if (surv1B) {
                                                    __m256i nxt2B;
                                                    int survB = eval_step2(nxt1B, popB, bad1B, nxt2B);
                                                    if (survB) check_survivors(survB, base | (1ULL << kBit2Pos), pop_base + 1, nxt1B, nxt2B, strict_sym);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                size_t done = completed_tasks.fetch_add(1, std::memory_order_relaxed) + 1;
                uint64_t sc = scanned_states.fetch_add(local_scanned, std::memory_order_relaxed) + local_scanned;
                uint64_t sf = total_seeds_found.fetch_add(seeds.size() - seeds_before, std::memory_order_relaxed) +
                              (seeds.size() - seeds_before);

                if (report_progress && (done % 16 == 0 || done == tasks.size())) {
                    std::unique_lock<std::mutex> lk(progress_mu, std::try_to_lock);
                    if (lk.owns_lock()) {
                        auto now = Clock::now();
                        double since = std::chrono::duration<double>(now - last_progress).count();
                        if (since >= 10.0 || done == tasks.size()) {
                            last_progress = now;
                            double elapsed = std::chrono::duration<double>(now - t_start).count();
                            double pct = 100.0 * static_cast<double>(done) / static_cast<double>(tasks.size());
                            double eta = (done > 0 && done < tasks.size())
                                ? elapsed * static_cast<double>(tasks.size() - done) / static_cast<double>(done)
                                : 0.0;
                            double rate_b = (elapsed > 0.0) ? (static_cast<double>(sc) / elapsed / 1e9) : 0.0;
                            std::cerr << std::fixed << std::setprecision(1)
                                      << "[" << W << "x" << H << " Gen2] " << pct << "% (" << done << "/" << tasks.size()
                                      << ")  elapsed=" << elapsed << "s  eta=" << eta << "s"
                                      << "  gen2-rate=" << rate_b << "B/s  sym-cycles=" << sf << "\n";
                        }
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    const auto t_pass1_end = Clock::now();
    result.pass1_ms = std::chrono::duration<double, std::milli>(t_pass1_end - t_start).count();

    DynamicBoard dyn_board(W, H, Boundary::Infinite);
    size_t unique_concrete = 0;
    std::vector<SymOrbitInfo> sym_orbits =
        expand_discovered_cycles(dyn_board, thread_seeds, unique_concrete);

    result.unique_symmetry_cycles = sym_orbits.size();
    result.unique_concrete_cycles = unique_concrete;
    assemble_results(dyn_board, sym_orbits, cfg, false, result);

    const auto t_end = Clock::now();
    result.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}
// ============================================================================
// Generation-2 4-Row AVX2 Streaming Engine (Boundary::Infinite, H == 4, W >= 6)
//
// Pre-prunes top (r3, r2), bottom (r0, r1), left (col 0, col 1), and right
// (col W-1, col W-2) strips for BOTH Gen-1 and Gen-2 escapes, then packs 4
// valid `r1` rows per AVX2 vector with ZERO Step-1 escape checks!
// Speeds up 9x4, 10x4, 11x4, 12x4 by ~4x over Gen-1 AVX2!
// ============================================================================
template <int W>
SolveOutput run_streaming_gen2_h4_avx2(const Config& cfg) {
    constexpr int H = 4;
    constexpr int N = W * H;
    using Board = StaticBoard<W, H, Boundary::Infinite>;
    using State = typename Board::State;
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    static_assert(W >= 6 && N <= 56, "Gen-2 H=4 AVX2 requires W>=6 and 4*W<=56");

    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    SolveOutput result;
    result.width = W;
    result.height = H;
    result.boundary = Boundary::Infinite;
    result.has_basins = false;
    result.total_states = 1ULL << N;

    auto row_l2 = [](uint32_t r) -> uint32_t { return r & 3u; };
    auto row_r2 = [](uint32_t r) -> uint32_t {
        return ((r >> (W - 1)) & 1u) | (((r >> (W - 2)) & 1u) << 1);
    };

    // Precompute 256-entry valid 2-column (H=4) Gen-1 + Gen-2 lookup table:
    // key = p0 | (p1 << 2) | (p2 << 4) | (p3 << 6), where pr = outer_r | (inner_r << 1)
    uint8_t valid_col2[256];
    for (uint32_t k = 0; k < 256; ++k) {
        uint32_t outer = (k & 1u) | (((k >> 2) & 1u) << 1) | (((k >> 4) & 1u) << 2) | (((k >> 6) & 1u) << 3);
        uint32_t inner = ((k >> 1) & 1u) | (((k >> 3) & 1u) << 1) | (((k >> 5) & 1u) << 2) | (((k >> 7) & 1u) << 3);
        valid_col2[k] = (!has_111(outer) && !has_111(evolve_border_row(outer, inner, 4))) ? 1 : 0;
    }

    // For fixed (p0, p2, p3), precompute 4-bit mask of valid p1 values in {0..3}
    uint8_t valid_p1_mask[64];
    for (uint32_t p0 = 0; p0 < 4; ++p0) {
        for (uint32_t p2 = 0; p2 < 4; ++p2) {
            for (uint32_t p3 = 0; p3 < 4; ++p3) {
                uint8_t mask = 0;
                for (uint32_t p1 = 0; p1 < 4; ++p1) {
                    if (valid_col2[p0 | (p1 << 2) | (p2 << 4) | (p3 << 6)]) mask |= static_cast<uint8_t>(1u << p1);
                }
                valid_p1_mask[(p3 << 4) | (p2 << 2) | p0] = mask;
            }
        }
    }

    const uint32_t row_count = 1u << W;
    std::vector<uint32_t> valid_rows;
    std::vector<uint32_t> valid_msbs;
    std::vector<std::vector<uint32_t>> valid_adj_rows(row_count);

    // Pre-bucket valid r1 rows for each r0 by 4-bit ends key = (r1_r2 << 2) | r1_l2
    // Store pre-shifted r1 bits (r1 << W) and popcount(r1) padded to multiple of 4!
    struct R1Bucket {
        std::vector<uint64_t> bits;
        std::vector<uint64_t> pops;
        size_t real_count = 0;
    };
    std::vector<std::array<R1Bucket, 16>> r1_buckets(row_count);

    for (uint32_t r0 = 0; r0 < row_count; ++r0) {
        if (has_111(r0)) continue;
        valid_rows.push_back(r0);
        if (r0 <= rev_bits(r0, W)) valid_msbs.push_back(r0);
        auto& adj = valid_adj_rows[r0];
        auto& bkts = r1_buckets[r0];
        for (uint32_t r1 = 0; r1 < row_count; ++r1) {
            if (!has_111(evolve_border_row(r0, r1, W))) {
                adj.push_back(r1);
                uint32_t ek = (row_r2(r1) << 2) | row_l2(r1);
                bkts[ek].bits.push_back(static_cast<uint64_t>(r1) << W);
                bkts[ek].pops.push_back(static_cast<uint64_t>(std::popcount(r1)));
            }
        }
        for (int ek = 0; ek < 16; ++ek) {
            auto& b = bkts[ek];
            b.real_count = b.bits.size();
            if (!b.bits.empty()) {
                while ((b.bits.size() & 3u) != 0) {
                    b.bits.push_back(b.bits.back());
                    b.pops.push_back(b.pops.back());
                }
            }
        }
    }

    struct Task {
        uint32_t msb;
        uint32_t lsb_begin;
        uint32_t lsb_end;
    };
    std::vector<Task> tasks;
    const uint32_t lsb_chunk = (N >= 40) ? 1u : 8u;
    for (uint32_t msb : valid_msbs) {
        auto it = std::lower_bound(valid_rows.begin(), valid_rows.end(), msb);
        uint32_t start_idx = static_cast<uint32_t>(it - valid_rows.begin());
        uint32_t total_lsb = static_cast<uint32_t>(valid_rows.size());
        for (uint32_t b = start_idx; b < total_lsb; b += lsb_chunk) {
            tasks.push_back({msb, b, std::min(b + lsb_chunk, total_lsb)});
        }
    }

    std::atomic<size_t> next_task{0};
    std::atomic<size_t> completed_tasks{0};
    std::atomic<uint64_t> scanned_states{0};
    std::atomic<uint64_t> total_seeds_found{0};
    std::mutex progress_mu;
    auto last_progress = t_start;
    const bool report_progress = (N >= 40);

    std::vector<std::vector<uint64_t>> thread_seeds(num_threads);
    const int actual_t = (tasks.size() >= 2) ? num_threads : 1;
    std::vector<std::thread> workers;
    workers.reserve(actual_t);

    for (int t = 0; t < actual_t; ++t) {
        workers.emplace_back([&, t]() {
            auto& seeds = thread_seeds[t];
            const __m256i vNotLeft  = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kNotLeft)));
            const __m256i vNotRight = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kNotRight)));
            const __m256i vFullMask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kFullMask)));
            const __m256i vRow3Mask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kRow3Mask)));
            const __m256i vCol3Mask = _mm256_set1_epi64x(static_cast<long long>(static_cast<uint64_t>(Board::kCol3Mask)));
            const __m256i vPopLut   = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
            const __m256i vLowNibble = _mm256_set1_epi8(0x0f);
            const __m256i vZero      = _mm256_setzero_si256();

            auto step_vec4 = [&](__m256i b) -> __m256i {
                const __m256i w = _mm256_and_si256(_mm256_slli_epi64(b, 1), vNotLeft);
                const __m256i e = _mm256_and_si256(_mm256_srli_epi64(b, 1), vNotRight);
                const __m256i c0 = _mm256_xor_si256(w, e);
                const __m256i c1 = _mm256_and_si256(w, e);
                const __m256i h0 = _mm256_xor_si256(c0, b);
                const __m256i h1 = _mm256_or_si256(c1, _mm256_and_si256(c0, b));

                const __m256i n0 = _mm256_slli_epi64(h0, W);
                const __m256i n1 = _mm256_slli_epi64(h1, W);
                const __m256i s0 = _mm256_srli_epi64(h0, W);
                const __m256i s1 = _mm256_srli_epi64(h1, W);

                const __m256i ns0 = _mm256_xor_si256(n0, s0);
                const __m256i sum0 = _mm256_xor_si256(ns0, c0);
                const __m256i carry0 = _mm256_or_si256(_mm256_and_si256(n0, s0), _mm256_and_si256(ns0, c0));

                const __m256i a_or_d = _mm256_or_si256(n1, s1);
                const __m256i e_or_f = _mm256_or_si256(c1, carry0);
                const __m256i ex1 = _mm256_or_si256(
                    _mm256_andnot_si256(e_or_f, _mm256_xor_si256(n1, s1)),
                    _mm256_andnot_si256(a_or_d, _mm256_xor_si256(c1, carry0)));
                return _mm256_and_si256(_mm256_and_si256(ex1, _mm256_or_si256(sum0, b)), vFullMask);
            };

            auto popcnt_vec4 = [&](__m256i v) -> __m256i {
                const __m256i lo_n = _mm256_shuffle_epi8(vPopLut, _mm256_and_si256(v, vLowNibble));
                const __m256i hi_n = _mm256_shuffle_epi8(vPopLut, _mm256_and_si256(_mm256_srli_epi16(v, 4), vLowNibble));
                return _mm256_sad_epu8(_mm256_add_epi8(lo_n, hi_n), vZero);
            };

            auto eval_step2 = [&](__m256i nxt1, __m256i pop_s, __m256i bad1, __m256i& out_nxt2) -> int {
                const __m256i nxt2 = step_vec4(nxt1);
                out_nxt2 = nxt2;
                const __m256i r_esc = _mm256_and_si256(
                    _mm256_and_si256(nxt2, _mm256_srli_epi64(nxt2, 1)),
                    _mm256_and_si256(_mm256_srli_epi64(nxt2, 2), vRow3Mask));
                const __m256i c_esc = _mm256_and_si256(
                    _mm256_and_si256(nxt2, _mm256_srli_epi64(nxt2, W)),
                    _mm256_and_si256(_mm256_srli_epi64(nxt2, 2 * W), vCol3Mask));
                const __m256i esc2 = _mm256_or_si256(r_esc, c_esc);
                const __m256i pop2 = popcnt_vec4(nxt2);
                const __m256i bad2 = _mm256_or_si256(bad1, _mm256_cmpgt_epi64(pop_s, pop2));
                const __m256i keep2 = _mm256_andnot_si256(bad2, _mm256_cmpeq_epi64(esc2, vZero));
                return _mm256_movemask_pd(_mm256_castsi256_pd(keep2));
            };

            auto check_survivors = [&](int survivors, uint64_t base_r320, int pop_r320,
                                       const uint64_t* r1_bits_p, const uint64_t* r1_pops_p,
                                       __m256i nxt1_vec, __m256i nxt2_vec, bool strict_sym) {
                alignas(32) uint64_t nxt1_arr[4];
                alignas(32) uint64_t nxt2_arr[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(nxt1_arr), nxt1_vec);
                _mm256_store_si256(reinterpret_cast<__m256i*>(nxt2_arr), nxt2_vec);
                while (survivors) {
                    const int lane = std::countr_zero(static_cast<unsigned>(survivors));
                    survivors &= survivors - 1;
                    const State s = static_cast<State>(base_r320 | r1_bits_p[lane]);
                    if (__builtin_expect(s == 0, 0)) continue;
                    const int pop_lane = pop_r320 + static_cast<int>(r1_pops_p[lane]);
                    const State nxt1 = static_cast<State>(nxt1_arr[lane]);

                    if (nxt1 == s) {
                        if (strict_sym || Board::canon(s) == s) {
                            seeds.push_back(static_cast<uint64_t>(s));
                        }
                        continue;
                    }
                    const State nxt2 = static_cast<State>(nxt2_arr[lane]);
                    if (nxt2 != s) {
                        const State nxt3 = Board::step(nxt2);
                        if (nxt3 == 0 || Board::escapes(nxt3) || std::popcount(nxt3) < pop_lane) continue;
                    }
                    if (!strict_sym && Board::canon(s) != s) continue;

                    const int pop1 = std::popcount(nxt1);
                    State curr = Board::canon(nxt1);
                    if (pop1 == pop_lane && curr < s) continue;
                    if (curr == s) {
                        seeds.push_back(static_cast<uint64_t>(s));
                        continue;
                    }

                    State tortoise = curr;
                    uint32_t power = 2;
                    uint32_t lam = 0;
                    while (true) {
                        const State nx = Board::step(curr);
                        if (nx == 0 || Board::escapes(nx)) break;
                        const int pn = std::popcount(nx);
                        if (pn < pop_lane) break;
                        curr = Board::canon(nx);
                        if (pn == pop_lane && curr < s) break;
                        if (curr == s) {
                            seeds.push_back(static_cast<uint64_t>(s));
                            break;
                        }
                        if (curr == tortoise) break;
                        if (++lam == power) {
                            tortoise = curr;
                            power <<= 1;
                            lam = 0;
                        }
                    }
                }
            };

            while (true) {
                size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                if (tid >= tasks.size()) break;
                const Task& task = tasks[tid];
                const uint32_t r3 = task.msb;
                const uint32_t rr3 = rev_bits(r3, W);
                const bool r3_strict = (r3 < rr3);
                const uint64_t r3_bits = static_cast<uint64_t>(r3) << (3 * W);
                const int pop_r3 = std::popcount(r3);
                const uint32_t l3 = row_l2(r3) << 4;
                const uint32_t rt3 = row_r2(r3) << 4;
                const auto& r2_list = valid_adj_rows[r3];

                uint64_t local_scanned = 0;
                const size_t seeds_before = seeds.size();

                for (uint32_t li = task.lsb_begin; li < task.lsb_end; ++li) {
                    const uint32_t r0 = valid_rows[li];
                    const uint32_t rr0 = rev_bits(r0, W);
                    if (rr0 < r3) continue;
                    const bool strict_sym = r3_strict && (r3 < r0) && (r3 < rr0);
                    const uint64_t r30_bits = r3_bits | static_cast<uint64_t>(r0);
                    const int pop_r30 = pop_r3 + std::popcount(r0);
                    const uint32_t l30 = l3 | row_l2(r0);
                    const uint32_t rt30 = rt3 | row_r2(r0);
                    const auto& bkts = r1_buckets[r0];

                    for (uint32_t r2 : r2_list) {
                        const uint8_t lm = valid_p1_mask[l30 | (row_l2(r2) << 2)];
                        if (!lm) continue;
                        const uint8_t rm = valid_p1_mask[rt30 | (row_r2(r2) << 2)];
                        if (!rm) continue;

                        const uint64_t base_r320 = r30_bits | (static_cast<uint64_t>(r2) << (2 * W));
                        const int pop_r320 = pop_r30 + std::popcount(r2);
                        const __m256i vBase = _mm256_set1_epi64x(static_cast<long long>(base_r320));
                        const __m256i vPopBase = _mm256_set1_epi64x(pop_r320);

                        for (uint8_t rm_iter = rm; rm_iter; rm_iter &= static_cast<uint8_t>(rm_iter - 1)) {
                            const int rp1 = std::countr_zero(static_cast<unsigned>(rm_iter));
                            for (uint8_t lm_iter = lm; lm_iter; lm_iter &= static_cast<uint8_t>(lm_iter - 1)) {
                                const int lp1 = std::countr_zero(static_cast<unsigned>(lm_iter));
                                const auto& bkt = bkts[(rp1 << 2) | lp1];
                                const size_t cnt = bkt.real_count;
                                if (!cnt) continue;
                                local_scanned += cnt;
                                const uint64_t* bits_ptr = bkt.bits.data();
                                const uint64_t* pops_ptr = bkt.pops.data();

                                size_t i = 0;
                                // Interleaved 8-wide loop when >= 8 elements remain
                                for (; i + 8 <= cnt; i += 8) {
                                    const __m256i bA = _mm256_or_si256(vBase, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bits_ptr + i)));
                                    const __m256i pA = _mm256_add_epi64(vPopBase, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pops_ptr + i)));
                                    const __m256i bB = _mm256_or_si256(vBase, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bits_ptr + i + 4)));
                                    const __m256i pB = _mm256_add_epi64(vPopBase, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pops_ptr + i + 4)));

                                    const __m256i nxt1A = step_vec4(bA);
                                    const __m256i nxt1B = step_vec4(bB);
                                    const __m256i bad1A = _mm256_cmpgt_epi64(pA, popcnt_vec4(nxt1A));
                                    const __m256i bad1B = _mm256_cmpgt_epi64(pB, popcnt_vec4(nxt1B));

                                    const int surv1A = (~_mm256_movemask_pd(_mm256_castsi256_pd(bad1A))) & 0xF;
                                    const int surv1B = (~_mm256_movemask_pd(_mm256_castsi256_pd(bad1B))) & 0xF;
                                    if (__builtin_expect((surv1A | surv1B) != 0, 0)) {
                                        if (surv1A) {
                                            __m256i nxt2A;
                                            int sA = eval_step2(nxt1A, pA, bad1A, nxt2A);
                                            if (sA) check_survivors(sA, base_r320, pop_r320, bits_ptr + i, pops_ptr + i, nxt1A, nxt2A, strict_sym);
                                        }
                                        if (surv1B) {
                                            __m256i nxt2B;
                                            int sB = eval_step2(nxt1B, pB, bad1B, nxt2B);
                                            if (sB) check_survivors(sB, base_r320, pop_r320, bits_ptr + i + 4, pops_ptr + i + 4, nxt1B, nxt2B, strict_sym);
                                        }
                                    }
                                }
                                for (; i < cnt; i += 4) {
                                    const int valid_lanes = (i + 4 <= cnt) ? 0xF : ((1 << (cnt - i)) - 1);
                                    const __m256i bA = _mm256_or_si256(vBase, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bits_ptr + i)));
                                    const __m256i pA = _mm256_add_epi64(vPopBase, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pops_ptr + i)));
                                    const __m256i nxt1A = step_vec4(bA);
                                    const __m256i bad1A = _mm256_cmpgt_epi64(pA, popcnt_vec4(nxt1A));
                                    const int surv1A = (~_mm256_movemask_pd(_mm256_castsi256_pd(bad1A))) & valid_lanes;
                                    if (__builtin_expect(surv1A != 0, 0)) {
                                        __m256i nxt2A;
                                        int sA = eval_step2(nxt1A, pA, bad1A, nxt2A) & valid_lanes;
                                        if (sA) check_survivors(sA, base_r320, pop_r320, bits_ptr + i, pops_ptr + i, nxt1A, nxt2A, strict_sym);
                                    }
                                }
                            }
                        }
                    }
                }

                size_t done = completed_tasks.fetch_add(1, std::memory_order_relaxed) + 1;
                uint64_t sc = scanned_states.fetch_add(local_scanned, std::memory_order_relaxed) + local_scanned;
                uint64_t sf = total_seeds_found.fetch_add(seeds.size() - seeds_before, std::memory_order_relaxed) +
                              (seeds.size() - seeds_before);

                if (report_progress && (done % 16 == 0 || done == tasks.size())) {
                    std::unique_lock<std::mutex> lk(progress_mu, std::try_to_lock);
                    if (lk.owns_lock()) {
                        auto now = Clock::now();
                        double since = std::chrono::duration<double>(now - last_progress).count();
                        if (since >= 10.0 || done == tasks.size()) {
                            last_progress = now;
                            double elapsed = std::chrono::duration<double>(now - t_start).count();
                            double pct = 100.0 * static_cast<double>(done) / static_cast<double>(tasks.size());
                            double eta = (done > 0 && done < tasks.size())
                                ? elapsed * static_cast<double>(tasks.size() - done) / static_cast<double>(done)
                                : 0.0;
                            double rate_b = (elapsed > 0.0) ? (static_cast<double>(sc) / elapsed / 1e9) : 0.0;
                            std::cerr << std::fixed << std::setprecision(1)
                                      << "[" << W << "x4 Gen2] " << pct << "% (" << done << "/" << tasks.size()
                                      << ")  elapsed=" << elapsed << "s  eta=" << eta << "s"
                                      << "  gen2-rate=" << rate_b << "B/s  sym-cycles=" << sf << "\n";
                        }
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    const auto t_pass1_end = Clock::now();
    result.pass1_ms = std::chrono::duration<double, std::milli>(t_pass1_end - t_start).count();

    DynamicBoard dyn_board(W, H, Boundary::Infinite);
    size_t unique_concrete = 0;
    std::vector<SymOrbitInfo> sym_orbits =
        expand_discovered_cycles(dyn_board, thread_seeds, unique_concrete);

    result.unique_symmetry_cycles = sym_orbits.size();
    result.unique_concrete_cycles = unique_concrete;
    assemble_results(dyn_board, sym_orbits, cfg, false, result);

    const auto t_end = Clock::now();
    result.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}
#endif

// ============================================================================
// Exhaustive Period-Agnostic Sliding-Box Spaceship Engine (--spaceships)
// Finds ALL translating spaceships of ANY period P >= 2 and ANY offset (dx,dy)
// whose every individual phase fits inside a sliding W x H box on the infinite
// plane. Uses 64-bit padded (W+2)x(H+2) SWAR + BMI2 _pdep/_pext + Brent.
// ============================================================================
template <int W, int H>
SpaceshipSolveOutput run_sliding_spaceships_static(const Config& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    constexpr int PW = W + 2;
    constexpr int PH = H + 2;
    constexpr int N = W * H;
    static_assert(PW * PH <= 64, "Sliding spaceship engine requires (W+2)*(H+2) <= 64");

    using PaddedBoard = StaticBoard<PW, PH, Boundary::Bounded>;

    constexpr uint64_t kEmbedMask = []() {
        uint64_t m = 0;
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c)
                m |= (1ULL << ((r + 1) * PW + (c + 1)));
        return m;
    }();
    constexpr uint64_t kExtractMask = []() {
        uint64_t m = 0;
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c)
                m |= (1ULL << (r * PW + c));
        return m;
    }();
    constexpr uint64_t kCol0Mask = []() {
        uint64_t m = 0;
        for (int r = 0; r < H; ++r) m |= (1ULL << (r * W));
        return m;
    }();
    constexpr uint32_t kPaddedRowMask = (1u << PW) - 1u;

    auto step_norm = [](uint64_t s, int& out_dr, int& out_dc) -> uint64_t {
#if defined(__BMI2__)
        const uint64_t padded = _pdep_u64(s, kEmbedMask);
#else
        uint64_t padded = 0;
        for (int r = 0; r < H; ++r) {
            padded |= (((s >> (r * W)) & ((1ULL << W) - 1ULL)) << ((r + 1) * PW + 1));
        }
#endif
        const uint64_t nxt = static_cast<uint64_t>(PaddedBoard::step(static_cast<typename PaddedBoard::State>(padded)));
        if (nxt == 0) return 0;

        const int min_r = std::countr_zero(nxt) / PW;
        const int max_r = (63 - std::countl_zero(nxt)) / PW;
        if (max_r - min_r + 1 > H) return 0;

        uint64_t col_or = nxt;
        if constexpr (PH > 1) col_or |= col_or >> PW;
        if constexpr (PH > 2) col_or |= col_or >> (2 * PW);
        if constexpr (PH > 4) col_or |= col_or >> (4 * PW);
        if constexpr (PH > 8) col_or |= col_or >> (8 * PW);
        const uint32_t cmask = static_cast<uint32_t>(col_or) & kPaddedRowMask;
        const int min_c = std::countr_zero(cmask);
        const int max_c = 31 - std::countl_zero(cmask);
        if (max_c - min_c + 1 > W) return 0;

        out_dr = min_r - 1;
        out_dc = min_c - 1;
        const uint64_t shifted = nxt >> (min_r * PW + min_c);
#if defined(__BMI2__)
        return _pext_u64(shifted, kExtractMask);
#else
        uint64_t out = 0;
        for (int r = 0; r < H; ++r) {
            out |= (((shifted >> (r * PW)) & ((1ULL << W) - 1ULL)) << (r * W));
        }
        return out;
#endif
    };

    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));
    const uint32_t row_cnt = 1u << W;
    const int mid_bits = (H >= 2) ? (N - 2 * W) : 0;
    const uint64_t mid_cnt = 1ULL << mid_bits;

    // Tasks: (r_bot in 1..row_cnt-1, r_top in 0..row_cnt-1)
    struct Task { uint32_t r_bot; uint32_t r_top; };
    std::vector<Task> tasks;
    if (H >= 2) {
        tasks.reserve(static_cast<size_t>(row_cnt - 1) * row_cnt);
        for (uint32_t rb = 1; rb < row_cnt; ++rb) {
            for (uint32_t rt = 0; rt < row_cnt; ++rt) {
                tasks.push_back({rb, rt});
            }
        }
    }

    struct RawShip {
        uint64_t seed;
        uint32_t period;
        int dx;
        int dy;
    };
    std::vector<std::vector<RawShip>> thread_hits(num_threads);
    std::atomic<size_t> next_task{0};
    const int nt = (tasks.size() >= 4) ? num_threads : 1;
    std::vector<std::thread> workers;
    workers.reserve(nt);

    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            auto& hits = thread_hits[t];
            while (true) {
                size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                if (tid >= tasks.size()) break;
                const uint64_t tb = static_cast<uint64_t>(tasks[tid].r_bot) |
                                    (static_cast<uint64_t>(tasks[tid].r_top) << ((H - 1) * W));
                for (uint64_t mid = 0; mid < mid_cnt; ++mid) {
                    const uint64_t s = tb | (mid << W);
                    if ((s & kCol0Mask) == 0) continue;
                    const int pop_s = std::popcount(s);
                    if (pop_s < 4) continue;

                    int dr1 = 0, dc1 = 0;
                    const uint64_t nxt1 = step_norm(s, dr1, dc1);
                    if (nxt1 == 0) continue;
                    const int pop1 = std::popcount(nxt1);
                    if (pop1 < pop_s || (pop1 == pop_s && nxt1 < s)) continue;
                    if (nxt1 == s) {
                        if (dr1 != 0 || dc1 != 0) hits.push_back({s, 1, dc1, dr1});
                        continue;
                    }

                    int dr2 = 0, dc2 = 0;
                    const uint64_t nxt2 = step_norm(nxt1, dr2, dc2);
                    if (nxt2 == 0) continue;
                    const int pop2 = std::popcount(nxt2);
                    if (pop2 < pop_s || (pop2 == pop_s && nxt2 < s)) continue;
                    if (nxt2 == s) {
                        if (dr1 + dr2 != 0 || dc1 + dc2 != 0) hits.push_back({s, 2, dc1 + dc2, dr1 + dr2});
                        continue;
                    }

                    // Register-only Brent cycle detection (finds ANY period P = 3 .. infinity!)
                    uint64_t curr = nxt2;
                    uint64_t tortoise = nxt1;
                    uint32_t power = 2, lam = 1;
                    bool closed = false;
                    while (true) {
                        int dr = 0, dc = 0;
                        curr = step_norm(curr, dr, dc);
                        if (curr == 0) break;
                        const int pc = std::popcount(curr);
                        if (pc < pop_s || (pc == pop_s && curr < s)) break;
                        if (curr == s) {
                            closed = true;
                            break;
                        }
                        if (curr == tortoise) break;
                        if (++lam == power) {
                            tortoise = curr;
                            power <<= 1;
                            lam = 0;
                        }
                    }

                    if (closed) {
                        uint64_t cur = s;
                        uint32_t per = 0;
                        int net_r = 0, net_c = 0;
                        do {
                            int dr = 0, dc = 0;
                            cur = step_norm(cur, dr, dc);
                            net_r += dr;
                            net_c += dc;
                            ++per;
                        } while (cur != s && cur != 0 && per < 100000);
                        if (cur == s && (net_r != 0 || net_c != 0)) {
                            hits.push_back({s, per, net_c, net_r});
                        }
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    // Canonicalize discovered spaceships across D4 + translation + phase (velocity sector dx >= dy >= 0)
    using Cells = std::vector<std::pair<int, int>>;
    auto mask_to_cells = [](uint64_t m) -> Cells {
        Cells c;
        while (m) {
            int bit = std::countr_zero(m);
            m &= m - 1;
            c.push_back({bit / W, bit % W});
        }
        return c;
    };
    auto apply_d4 = [](int r, int c, int g) -> std::pair<int, int> {
        if (g & 4) std::swap(r, c);
        if (g & 1) c = -c;
        if (g & 2) r = -r;
        return {r, c};
    };
    auto norm_cells = [](const Cells& in, int& ow, int& oh) -> Cells {
        int min_r = in[0].first, max_r = in[0].first, min_c = in[0].second, max_c = in[0].second;
        for (const auto& [r, c] : in) {
            min_r = std::min(min_r, r); max_r = std::max(max_r, r);
            min_c = std::min(min_c, c); max_c = std::max(max_c, c);
        }
        ow = max_c - min_c + 1;
        oh = max_r - min_r + 1;
        Cells out;
        out.reserve(in.size());
        for (const auto& [r, c] : in) out.push_back({r - min_r, c - min_c});
        std::sort(out.begin(), out.end());
        return out;
    };

    std::unordered_set<std::string> seen_sym;
    SpaceshipSolveOutput out;
    out.width = W;
    out.height = H;
    out.pruned = cfg.prune_smaller;

    gol_decomp::PatternLibrary empty_lib;
    const gol_decomp::PatternLibrary& lib = cfg.prior_library ? *cfg.prior_library : empty_lib;
    std::unordered_set<std::string> board_seen;

    for (const auto& vec : thread_hits) {
        for (const auto& rh : vec) {
            // Collect all normalized phases
            std::vector<uint64_t> raw_p;
            uint64_t cur = rh.seed;
            uint8_t min_pop = 255, max_pop = 0;
            int max_bw = 0, max_bh = 0;
            for (uint32_t k = 0; k < rh.period; ++k) {
                raw_p.push_back(cur);
                uint8_t p = static_cast<uint8_t>(std::popcount(cur));
                min_pop = std::min(min_pop, p);
                max_pop = std::max(max_pop, p);
                int pw = 0, ph = 0;
                norm_cells(mask_to_cells(cur), pw, ph);
                max_bw = std::max(max_bw, pw);
                max_bh = std::max(max_bh, ph);
                int dr = 0, dc = 0;
                cur = step_norm(cur, dr, dc);
            }

            // Canonical key across D4 + phases in velocity sector dx >= dy >= 0
            bool has_best = false;
            uint8_t best_pop = 255;
            int best_area = 1e9, best_h = 1e9;
            Cells best_cells;
            int best_g = 0, best_t = 0, best_dx = 0, best_dy = 0;
            for (int g = 0; g < 8; ++g) {
                auto [gdy, gdx] = apply_d4(rh.dy, rh.dx, g);
                if (gdx < gdy || gdy < 0) continue;
                for (uint32_t k = 0; k < rh.period; ++k) {
                    Cells img;
                    for (const auto& [r, c] : mask_to_cells(raw_p[k])) img.push_back(apply_d4(r, c, g));
                    int pw = 0, ph = 0;
                    Cells nc = norm_cells(img, pw, ph);
                    uint8_t pop = static_cast<uint8_t>(nc.size());
                    int area = pw * ph;
                    if (!has_best || pop < best_pop ||
                        (pop == best_pop && area < best_area) ||
                        (pop == best_pop && area == best_area && ph < best_h) ||
                        (pop == best_pop && area == best_area && ph == best_h && nc < best_cells)) {
                        has_best = true;
                        best_pop = pop;
                        best_area = area;
                        best_h = ph;
                        best_cells = std::move(nc);
                        best_g = g;
                        best_t = static_cast<int>(k);
                        best_dx = gdx;
                        best_dy = gdy;
                    }
                }
            }
            if (!has_best) continue;

            std::ostringstream oss;
            oss << rh.period << ":" << best_dx << "," << best_dy << ":";
            for (const auto& [r, c] : best_cells) oss << r << "," << c << ";";
            if (!seen_sym.insert(oss.str()).second) continue;

            SpaceshipHit hit;
            hit.period = rh.period;
            hit.dx = best_dx;
            hit.dy = best_dy;
            hit.bbox_w = (best_g & 4) ? max_bh : max_bw;
            hit.bbox_h = (best_g & 4) ? max_bw : max_bh;
            hit.min_pop = min_pop;
            hit.max_pop = max_pop;
            // Store phases normalized to (0,0) inside W x H (using original g=0 if transposed exceeds WxH)
            int use_g = (hit.bbox_w <= W && hit.bbox_h <= H) ? best_g : 0;
            if (use_g == 0) {
                hit.dx = rh.dx;
                hit.dy = rh.dy;
                hit.bbox_w = max_bw;
                hit.bbox_h = max_bh;
            }
            hit.phases.reserve(rh.period);
            for (uint32_t k = 0; k < rh.period; ++k) {
                Cells img;
                for (const auto& [r, c] : mask_to_cells(raw_p[(best_t + k) % rh.period])) {
                    img.push_back(apply_d4(r, c, use_g));
                }
                int pw = 0, ph = 0;
                Cells nc = norm_cells(img, pw, ph);
                uint64_t pm = 0;
                for (const auto& [r, c] : nc) pm |= (1ULL << (r * W + c));
                hit.phases.push_back(pm);
            }
            hit.rep_mask = hit.phases[0];
            auto dec = gol_decomp::decompose_u64(
                hit.rep_mask, W, H, static_cast<int>(hit.period), hit.dx, hit.dy,
                gol_decomp::BoundaryMode::Infinite);
            hit.components = static_cast<uint8_t>(dec.components);
            hit.elementary = dec.elementary;
            hit.min_w = dec.min_w;
            hit.min_h = dec.min_h;
            hit.canon_key = dec.canon_key;
            hit.component_periods = std::move(dec.component_periods);

            ++out.raw_unique_ships;
            if (hit.elementary) ++out.elementary_ships;

            if (cfg.prune_smaller) {
                auto decision = lib.evaluate(dec, W, H, board_seen, true);
                if (cfg.prior_library &&
                    decision.reason == gol_decomp::PruneReason::FromSmallerBoard &&
                    !cfg.prior_library->contains(dec.canon_key)) {
                    ++out.library_misses;
                }
                if (decision.reason == gol_decomp::PruneReason::FromSmallerBoard) {
                    ++out.pruned_from_smaller;
                    continue;
                }
                if (decision.reason == gol_decomp::PruneReason::Composite) {
                    ++out.pruned_composite;
                    continue;
                }
                if (decision.reason == gol_decomp::PruneReason::DuplicateOnBoard) {
                    ++out.pruned_duplicate;
                    continue;
                }
                out.ships.push_back(std::move(hit));
            } else if (!cfg.elementary_only || hit.elementary) {
                out.ships.push_back(std::move(hit));
            }
        }
    }

    if (cfg.kept_keys_out) {
        *cfg.kept_keys_out = std::move(board_seen);
    }

    std::sort(out.ships.begin(), out.ships.end(), [](const SpaceshipHit& a, const SpaceshipHit& b) {
        if (a.min_pop != b.min_pop) return a.min_pop < b.min_pop;
        if (a.period != b.period) return a.period < b.period;
        return a.rep_mask < b.rep_mask;
    });

    out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return out;
}

SpaceshipSolveOutput solve_sliding_spaceships(const Config& cfg) {
    const int W = cfg.width;
    const int H = cfg.height;
    switch (W * 32 + H) {
        case 2 * 32 + 2: return run_sliding_spaceships_static<2, 2>(cfg);
        case 3 * 32 + 2: return run_sliding_spaceships_static<3, 2>(cfg);
        case 4 * 32 + 2: return run_sliding_spaceships_static<4, 2>(cfg);
        case 5 * 32 + 2: return run_sliding_spaceships_static<5, 2>(cfg);
        case 6 * 32 + 2: return run_sliding_spaceships_static<6, 2>(cfg);
        case 7 * 32 + 2: return run_sliding_spaceships_static<7, 2>(cfg);
        case 3 * 32 + 3: return run_sliding_spaceships_static<3, 3>(cfg);
        case 4 * 32 + 3: return run_sliding_spaceships_static<4, 3>(cfg);
        case 4 * 32 + 4: return run_sliding_spaceships_static<4, 4>(cfg);
        case 5 * 32 + 3: return run_sliding_spaceships_static<5, 3>(cfg);
        case 5 * 32 + 4: return run_sliding_spaceships_static<5, 4>(cfg);
        case 5 * 32 + 5: return run_sliding_spaceships_static<5, 5>(cfg);
        case 6 * 32 + 3: return run_sliding_spaceships_static<6, 3>(cfg);
        case 6 * 32 + 4: return run_sliding_spaceships_static<6, 4>(cfg);
        case 6 * 32 + 5: return run_sliding_spaceships_static<6, 5>(cfg);
        case 6 * 32 + 6: return run_sliding_spaceships_static<6, 6>(cfg);
        case 7 * 32 + 3: return run_sliding_spaceships_static<7, 3>(cfg);
        case 7 * 32 + 4: return run_sliding_spaceships_static<7, 4>(cfg);
        case 7 * 32 + 5: return run_sliding_spaceships_static<7, 5>(cfg);
        default:
            std::cerr << "Sliding-box spaceship mode supports WxH up to 6x6 and 7x5 ((W+2)*(H+2) <= 64); "
                      << "for larger boards (up to 8x8+), use ./life_search WxH -p P --offset DX,DY.\n";
            std::exit(1);
    }
}

std::string spaceship_velocity_label(int dx, int dy, uint32_t period) {
    int adx = std::abs(dx), ady = std::abs(dy);
    if (adx == 0 && ady == 0) return "still/osc";
    int speed_num = std::max(adx, ady);
    int g = std::gcd(speed_num, static_cast<int>(period));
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

void print_spaceship_report(const Config& cfg, const SpaceshipSolveOutput& out) {
    std::cout << "====================================================================\n";
    std::cout << "Exhaustive Period-Agnostic Spaceship Search (" << out.width << "x" << out.height
              << " sliding box, ALL periods P >= 1)\n";
    std::cout << "====================================================================\n";
    std::cout << "Total board states          : " << (1ULL << (out.width * out.height))
              << " (2^" << (out.width * out.height) << ")\n";
    std::cout << "Raw unique spaceships found : " << out.raw_unique_ships
              << " (" << out.elementary_ships << " elementary)\n";
    if (out.pruned) {
        std::cout << "Pruned (smaller board)      : " << out.pruned_from_smaller << "\n";
        std::cout << "Pruned (composite flotilla) : " << out.pruned_composite << "\n";
        std::cout << "Unique novel spaceships     : " << out.ships.size() << "\n";
    } else {
        std::cout << "Listed spaceships           : " << out.ships.size() << "\n";
    }
    std::cout << std::fixed << std::setprecision(2)
              << "Runtime                     : " << out.elapsed_ms << " ms\n";
    if (cfg.summary_only || out.ships.empty()) return;

    size_t lim = (cfg.print_limit < 0) ? out.ships.size() : std::min(out.ships.size(), static_cast<size_t>(cfg.print_limit));
    std::cout << "\nShowing " << lim << " of " << out.ships.size() << " spaceships:\n";
    for (size_t i = 0; i < lim; ++i) {
        const auto& s = out.ships[i];
        std::cout << "\n#" << (i + 1) << "  alive=" << static_cast<int>(s.min_pop);
        if (s.max_pop != s.min_pop) std::cout << ".." << static_cast<int>(s.max_pop);
        std::cout << "  period=" << s.period << "  offset=("
                  << (s.dx >= 0 ? "+" : "") << s.dx << "," << (s.dy >= 0 ? "+" : "") << s.dy
                  << ") [" << spaceship_velocity_label(s.dx, s.dy, s.period)
                  << "]  minBoard=" << s.min_w << "x" << s.min_h
                  << (s.elementary ? "  [elementary]" : ("  [composite: " + std::to_string(s.components) + " parts]"))
                  << "  mask=0x" << std::hex << s.rep_mask << std::dec << "\n";
        size_t show_p = std::min<size_t>(s.phases.size(), 6);
        int sh = std::min(out.height, std::max(1, s.bbox_h));
        int sw = std::min(out.width, std::max(1, s.bbox_w));
        for (int r = 0; r < sh; ++r) {
            std::cout << "    ";
            for (size_t p = 0; p < show_p; ++p) {
                if (p > 0) std::cout << (r == sh / 2 ? "  ->  " : "      ");
                for (int c = 0; c < sw; ++c) {
                    std::cout << (((s.phases[p] >> (r * out.width + c)) & 1ULL) ? '#' : '.');
                }
            }
            std::cout << "\n";
        }
    }
}

void write_spaceship_json(const Config& cfg, const SpaceshipSolveOutput& out, std::ostream& os) {
    const bool pretty = !cfg.compact_json;
    const char* nl = pretty ? "\n" : "";
    const char* sp = pretty ? " " : "";
    const char* i1 = pretty ? "  " : "";
    const char* i2 = pretty ? "    " : "";
    const char* i3 = pretty ? "      " : "";

    auto hex_str = [](uint64_t m) {
        std::ostringstream oss;
        oss << "0x" << std::hex << m;
        return oss.str();
    };
    auto grid_out = [&](uint64_t mask) {
        os << "[";
        for (int r = 0; r < out.height; ++r) {
            if (r > 0) os << ",";
            os << "\"";
            for (int c = 0; c < out.width; ++c) {
                os << (((mask >> (r * out.width + c)) & 1ULL) ? '#' : '.');
            }
            os << "\"";
        }
        os << "]";
    };

    os << "{" << nl;
    os << i1 << "\"width\":" << sp << out.width << "," << nl;
    os << i1 << "\"height\":" << sp << out.height << "," << nl;
    os << i1 << "\"boundary\":" << sp << "\"infinite\"," << nl;
    os << i1 << "\"torus\":" << sp << "false," << nl;
    os << i1 << "\"mode\":" << sp << "\"spaceship\"," << nl;
    os << i1 << "\"patternFilter\":" << sp << "\"spaceships\"," << nl;
    os << i1 << "\"symmetryDedup\":" << sp << "true," << nl;
    os << i1 << "\"pruned\":" << sp << (out.pruned ? "true" : "false") << "," << nl;
    os << i1 << "\"hasBasins\":" << sp << "false," << nl;
    os << i1 << "\"bitOrder\":" << sp << "\"row-major: bit (row * width + col) is cell (row, col)\"," << nl;
    os << i1 << "\"totalStates\":" << sp << (1ULL << (out.width * out.height)) << "," << nl;
    os << i1 << "\"uniqueConcreteCycles\":" << sp << out.raw_unique_ships << "," << nl;
    os << i1 << "\"uniqueSymmetryCycles\":" << sp << out.raw_unique_ships << "," << nl;
    os << i1 << "\"prunedFromSmaller\":" << sp << out.pruned_from_smaller << "," << nl;
    os << i1 << "\"prunedComposite\":" << sp << out.pruned_composite << "," << nl;
    os << i1 << "\"prunedDuplicate\":" << sp << out.pruned_duplicate << "," << nl;
    os << i1 << "\"patternCount\":" << sp << out.ships.size() << "," << nl;
    size_t sel_elem = 0;
    for (const auto& s : out.ships) if (s.elementary) ++sel_elem;
    os << i1 << "\"elementaryCycles\":" << sp << sel_elem << "," << nl;
    os << std::fixed << std::setprecision(2);
    os << i1 << "\"runtimeMs\":" << sp << out.elapsed_ms << "," << nl;
    os << i1 << "\"cycles\":" << sp << "[" << nl;

    for (size_t i = 0; i < out.ships.size(); ++i) {
        const auto& s = out.ships[i];
        os << i2 << "{" << nl;
        os << i3 << "\"id\":" << sp << (i + 1) << "," << nl;
        os << i3 << "\"period\":" << sp << s.period << "," << nl;
        os << i3 << "\"dx\":" << sp << s.dx << "," << nl;
        os << i3 << "\"dy\":" << sp << s.dy << "," << nl;
        os << i3 << "\"speed\":" << sp << "\"" << spaceship_velocity_label(s.dx, s.dy, s.period) << "\"," << nl;
        os << i3 << "\"bboxWidth\":" << sp << s.bbox_w << "," << nl;
        os << i3 << "\"bboxHeight\":" << sp << s.bbox_h << "," << nl;
        os << i3 << "\"minBoard\":" << sp << "[" << s.min_w << "," << sp << s.min_h << "]," << nl;
        os << i3 << "\"alive\":" << sp << static_cast<int>(s.min_pop) << "," << nl;
        os << i3 << "\"cycleMinAlive\":" << sp << static_cast<int>(s.min_pop) << "," << nl;
        os << i3 << "\"cycleMaxAlive\":" << sp << static_cast<int>(s.max_pop) << "," << nl;
        os << i3 << "\"mask\":" << sp << s.rep_mask << "," << nl;
        os << i3 << "\"maskHex\":" << sp << "\"" << hex_str(s.rep_mask) << "\"," << nl;
        os << i3 << "\"cycleMask\":" << sp << s.rep_mask << "," << nl;
        os << i3 << "\"cycleMaskHex\":" << sp << "\"" << hex_str(s.rep_mask) << "\"," << nl;
        os << i3 << "\"elementary\":" << sp << (s.elementary ? "true" : "false") << "," << nl;
        os << i3 << "\"components\":" << sp << static_cast<int>(s.components) << "," << nl;
        if (!s.component_periods.empty()) {
            os << i3 << "\"componentPeriods\":" << sp << "[";
            for (size_t k = 0; k < s.component_periods.size(); ++k) {
                if (k > 0) os << "," << sp;
                os << s.component_periods[k];
            }
            os << "]," << nl;
        }
        os << i3 << "\"phases\":" << sp << "[";
        for (size_t p = 0; p < s.phases.size(); ++p) {
            if (p > 0) os << "," << sp;
            os << s.phases[p];
        }
        os << "]";
        if (!cfg.compact_json) {
            os << "," << nl << i3 << "\"grids\":" << sp << "[";
            for (size_t p = 0; p < s.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                grid_out(s.phases[p]);
            }
            os << "]";
        }
        os << nl << i2 << "}" << (i + 1 < out.ships.size() ? "," : "") << nl;
    }
    os << i1 << "]" << nl << "}" << nl;
}

// Compile-time dispatcher for hot large board dimensions
template <int W, int H, Boundary B>
SolveOutput dispatch_wh(const Config& cfg) {
    StaticBoard<W, H, B> b;
    return run_solver(b, W, H, B, cfg);
}

template <int W, int H>
SolveOutput dispatch_infinite_smart(const Config& cfg) {
#if defined(__AVX2__) && defined(__BMI2__)
    if constexpr (W >= 6 && H >= 5 && W * H >= 36 && W * H <= 56) {
        return run_streaming_gen2_avx2<W, H>(cfg);
    } else if constexpr (W >= 6 && H >= 5 && W * H <= 56) {
        if (cfg.force_streaming || !cfg.compute_basins) {
            return run_streaming_gen2_avx2<W, H>(cfg);
        }
    } else if constexpr (W >= 6 && H == 4 && W * H >= 36 && W * H <= 56) {
        return run_streaming_gen2_h4_avx2<W>(cfg);
    } else if constexpr (W >= 6 && H == 4 && W * H <= 56) {
        if (cfg.force_streaming || !cfg.compute_basins) {
            return run_streaming_gen2_h4_avx2<W>(cfg);
        }
    } else if constexpr (W >= 4 && H >= 3 && W * H >= 36 && W * H <= 52) {
        return run_streaming_avx2<W, H>(cfg);
    } else if constexpr (W >= 4 && H >= 3 && W * H <= 52) {
        if (cfg.force_streaming || !cfg.compute_basins) {
            return run_streaming_avx2<W, H>(cfg);
        }
    }
#endif
    return dispatch_wh<W, H, Boundary::Infinite>(cfg);
}

SolveOutput solve(const Config& cfg) {
    const int W = cfg.width;
    const int H = cfg.height;
    if (cfg.boundary == Boundary::Infinite) {
        switch (W * 32 + H) {
            case 4 * 32 + 4:  return dispatch_infinite_smart<4, 4>(cfg);
            case 5 * 32 + 4:  return dispatch_infinite_smart<5, 4>(cfg);
            case 5 * 32 + 5:  return dispatch_infinite_smart<5, 5>(cfg);
            case 6 * 32 + 3:  return dispatch_infinite_smart<6, 3>(cfg);
            case 6 * 32 + 4:  return dispatch_infinite_smart<6, 4>(cfg);
            case 6 * 32 + 5:  return dispatch_infinite_smart<6, 5>(cfg);
            case 6 * 32 + 6:  return dispatch_infinite_smart<6, 6>(cfg);
            case 7 * 32 + 3:  return dispatch_infinite_smart<7, 3>(cfg);
            case 7 * 32 + 4:  return dispatch_infinite_smart<7, 4>(cfg);
            case 7 * 32 + 5:  return dispatch_infinite_smart<7, 5>(cfg);
            case 7 * 32 + 6:  return dispatch_infinite_smart<7, 6>(cfg);
            case 7 * 32 + 7:  return dispatch_infinite_smart<7, 7>(cfg);
            case 8 * 32 + 3:  return dispatch_infinite_smart<8, 3>(cfg);
            case 8 * 32 + 4:  return dispatch_infinite_smart<8, 4>(cfg);
            case 8 * 32 + 5:  return dispatch_infinite_smart<8, 5>(cfg);
            case 8 * 32 + 6:  return dispatch_infinite_smart<8, 6>(cfg);
            case 8 * 32 + 7:  return dispatch_infinite_smart<8, 7>(cfg);
            case 9 * 32 + 3:  return dispatch_infinite_smart<9, 3>(cfg);
            case 9 * 32 + 4:  return dispatch_infinite_smart<9, 4>(cfg);
            case 9 * 32 + 5:  return dispatch_infinite_smart<9, 5>(cfg);
            case 9 * 32 + 6:  return dispatch_infinite_smart<9, 6>(cfg);
            case 10 * 32 + 3: return dispatch_infinite_smart<10, 3>(cfg);
            case 10 * 32 + 4: return dispatch_infinite_smart<10, 4>(cfg);
            case 11 * 32 + 3: return dispatch_infinite_smart<11, 3>(cfg);
            case 11 * 32 + 4: return dispatch_infinite_smart<11, 4>(cfg);
            case 12 * 32 + 3: return dispatch_infinite_smart<12, 3>(cfg);
            case 12 * 32 + 4: return dispatch_infinite_smart<12, 4>(cfg);
            case 13 * 32 + 3: return dispatch_infinite_smart<13, 3>(cfg);
            case 14 * 32 + 3: return dispatch_infinite_smart<14, 3>(cfg);
            case 15 * 32 + 3: return dispatch_infinite_smart<15, 3>(cfg);
            default: break;
        }
    } else if (cfg.boundary == Boundary::Bounded) {
        switch (W * 32 + H) {
            case 5 * 32 + 4: return dispatch_wh<5, 4, Boundary::Bounded>(cfg);
            case 5 * 32 + 5: return dispatch_wh<5, 5, Boundary::Bounded>(cfg);
            case 6 * 32 + 4: return dispatch_wh<6, 4, Boundary::Bounded>(cfg);
            case 6 * 32 + 5: return dispatch_wh<6, 5, Boundary::Bounded>(cfg);
            case 7 * 32 + 4: return dispatch_wh<7, 4, Boundary::Bounded>(cfg);
            case 8 * 32 + 4: return dispatch_wh<8, 4, Boundary::Bounded>(cfg);
            default: break;
        }
    }
    DynamicBoard b(W, H, cfg.boundary);
    return run_solver(b, W, H, cfg.boundary, cfg);
}

// ============================================================================
// Naive 2D Textbook Reference Implementation (for --verify correctness proofs)
// For Boundary::Infinite, embeds WxH inside a (W+2)x(H+2) padded plane and
// explicitly checks if ANY cell in the outer ring becomes alive!
// ============================================================================
struct NaiveStepResult {
    uint32_t next = 0;
    bool escaped = false;
};

NaiveStepResult naive_step(uint32_t b, int W, int H, Boundary boundary) {
    NaiveStepResult res;
    if (boundary == Boundary::Infinite) {
        const int PW = W + 2;
        const int PH = H + 2;
        std::vector<uint8_t> grid(PW * PH, 0);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                grid[(r + 1) * PW + (c + 1)] = static_cast<uint8_t>((b >> (r * W + c)) & 1u);
            }
        }
        for (int pr = 0; pr < PH; ++pr) {
            for (int pc = 0; pc < PW; ++pc) {
                int nbrs = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int nr = pr + dr;
                        int nc = pc + dc;
                        if (nr < 0 || nr >= PH || nc < 0 || nc >= PW) continue;
                        nbrs += grid[nr * PW + nc];
                    }
                }
                bool alive = grid[pr * PW + pc] != 0;
                bool next_alive = (nbrs == 3) || (alive && nbrs == 2);
                if (next_alive) {
                    if (pr == 0 || pr == PH - 1 || pc == 0 || pc == PW - 1) {
                        res.escaped = true;
                    } else {
                        res.next |= (1u << ((pr - 1) * W + (pc - 1)));
                    }
                }
            }
        }
        return res;
    }

    const bool torus = (boundary == Boundary::Torus);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int nbrs = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = r + dr;
                    int nc = c + dc;
                    if (torus) {
                        nr = (nr + H) % H;
                        nc = (nc + W) % W;
                    } else if (nr < 0 || nr >= H || nc < 0 || nc >= W) {
                        continue;
                    }
                    nbrs += static_cast<int>((b >> (nr * W + nc)) & 1u);
                }
            }
            bool alive = ((b >> (r * W + c)) & 1u) != 0;
            if (nbrs == 3 || (alive && nbrs == 2)) {
                res.next |= (1u << (r * W + c));
            }
        }
    }
    return res;
}

bool verify_against_naive(const Config& cfg, const SolveOutput& fast_out) {
    const int W = cfg.width;
    const int H = cfg.height;
    const int N = W * H;
    if (N > 20) {
        std::cerr << "[verify] Skipping brute-force reference check for N > 20 (" << N << " cells).\n";
        return true;
    }

    const uint32_t M = 1u << N;
    DynamicBoard dyn(W, H, cfg.boundary);

    // 1. Verify SWAR step() and 8-op escapes() against padded (W+2)x(H+2) naive 2D step on ALL 2^N states
    for (uint32_t s = 0; s < M; ++s) {
        NaiveStepResult ref = naive_step(s, W, H, cfg.boundary);
        bool fast_esc = dyn.escapes(s);
        if (ref.escaped != fast_esc) {
            std::cerr << "[verify] FAIL: escape mismatch at state 0x" << std::hex << s
                      << " ref_escaped=" << ref.escaped << " fast_escaped=" << fast_esc << std::dec << "\n";
            return false;
        }
        uint32_t swar = static_cast<uint32_t>(dyn.step(s));
        if (ref.next != swar) {
            std::cerr << "[verify] FAIL: step mismatch at state 0x" << std::hex << s
                      << " ref=0x" << ref.next << " swar=0x" << swar << std::dec << "\n";
            return false;
        }
    }

    // 2. Full un-quotiented functional graph traversal using naive_step
    // state_comp: -1 = unvisited, -2 = escaped, 0 = dies, >= 1 = cycle id
    constexpr int32_t kRefEscaped = -2;
    std::vector<int32_t> state_comp(M, -1);
    std::vector<uint32_t> state_dist(M, 0);
    std::vector<CycleResult> ref_cycles;
    state_comp[0] = 0;

    std::vector<uint32_t> path;
    std::unordered_map<uint32_t, size_t> pos;

    for (uint32_t s = 0; s < M; ++s) {
        if (state_comp[s] != -1) continue;
        path.clear();
        pos.clear();
        uint32_t curr = s;
        while (state_comp[curr] == -1) {
            auto it = pos.find(curr);
            if (it != pos.end()) {
                size_t cyc_start = it->second;
                uint32_t best = curr;
                uint8_t min_p = 255, max_p = 0;
                for (size_t i = cyc_start; i < path.size(); ++i) {
                    uint32_t u = path[i];
                    uint8_t p = static_cast<uint8_t>(std::popcount(u));
                    if (p < min_p || (p == min_p && u < best)) {
                        min_p = p;
                        best = u;
                    }
                    if (p > max_p) max_p = p;
                }
                int32_t cid = static_cast<int32_t>(ref_cycles.size() + 1);
                CycleResult cr;
                cr.cycle_rep = best;
                cr.period = static_cast<uint32_t>(path.size() - cyc_start);
                cr.cycle_min_pop = min_p;
                cr.cycle_max_pop = max_p;
                cr.basin_min_pop = 255;
                cr.basin_steps = std::numeric_limits<uint32_t>::max();
                cr.basin_rep = std::numeric_limits<uint64_t>::max();
                ref_cycles.push_back(cr);
                for (size_t i = cyc_start; i < path.size(); ++i) {
                    state_comp[path[i]] = cid;
                    state_dist[path[i]] = 0;
                }
                for (size_t i = cyc_start; i > 0; --i) {
                    state_comp[path[i - 1]] = cid;
                    state_dist[path[i - 1]] = static_cast<uint32_t>(cyc_start - (i - 1));
                }
                path.clear();
                break;
            }
            pos[curr] = path.size();
            path.push_back(curr);
            NaiveStepResult step_res = naive_step(curr, W, H, cfg.boundary);
            if (step_res.escaped) {
                for (uint32_t u : path) state_comp[u] = kRefEscaped;
                path.clear();
                break;
            }
            curr = step_res.next;
        }
        if (!path.empty()) {
            int32_t cid = state_comp[curr];
            uint32_t base_d = state_dist[curr];
            for (size_t i = path.size(); i > 0; --i) {
                state_comp[path[i - 1]] = cid;
                state_dist[path[i - 1]] = (cid > 0) ? (base_d + static_cast<uint32_t>(path.size() - (i - 1))) : 0;
            }
        }
    }

    uint64_t ref_dying = 0;
    uint64_t ref_escaped = 0;
    for (uint32_t s = 0; s < M; ++s) {
        int32_t cid = state_comp[s];
        if (cid == 0) {
            ++ref_dying;
            continue;
        }
        if (cid == kRefEscaped) {
            ++ref_escaped;
            continue;
        }
        auto& cr = ref_cycles[cid - 1];
        ++cr.basin_size;
        uint8_t p = static_cast<uint8_t>(std::popcount(s));
        uint32_t d = state_dist[s];
        if (p < cr.basin_min_pop ||
            (p == cr.basin_min_pop && (d < cr.basin_steps || (d == cr.basin_steps && s < cr.basin_rep)))) {
            cr.basin_min_pop = p;
            cr.basin_steps = d;
            cr.basin_rep = s;
        }
    }

    if (fast_out.pruned) {
        if (fast_out.unique_concrete_cycles != ref_cycles.size()) {
            std::cerr << "[verify] FAIL: concrete cycle count mismatch: fast="
                      << fast_out.unique_concrete_cycles << " ref=" << ref_cycles.size() << "\n";
            return false;
        }
        if (fast_out.has_basins && (fast_out.dying_states != ref_dying || fast_out.escaped_states != ref_escaped)) {
            std::cerr << "[verify] FAIL: dying/escaped mismatch: fast=(" << fast_out.dying_states << ","
                      << fast_out.escaped_states << ") ref=(" << ref_dying << "," << ref_escaped << ")\n";
            return false;
        }
        const gol_decomp::BoundaryMode dmode =
            (cfg.boundary == Boundary::Infinite) ? gol_decomp::BoundaryMode::Infinite :
            (cfg.boundary == Boundary::Torus)    ? gol_decomp::BoundaryMode::Torus :
                                                   gol_decomp::BoundaryMode::Bounded;
        gol_decomp::PatternLibrary ref_lib;
        std::unordered_set<std::string> ref_kept;
        for (const auto& rc : ref_cycles) {
            auto dec = gol_decomp::decompose_u64(
                rc.cycle_rep, W, H, static_cast<int>(rc.period), 0, 0, dmode);
            ref_lib.evaluate(dec, W, H, ref_kept, cfg.boundary == Boundary::Infinite);
        }
        std::unordered_set<std::string> fast_kept;
        for (const auto& fc : fast_out.cycles) fast_kept.insert(fc.canon_key);
        if (fast_kept != ref_kept) {
            std::cerr << "[verify] FAIL: pruned canonical set mismatch: fast=" << fast_kept.size()
                      << " ref=" << ref_kept.size() << "\n";
            return false;
        }
        std::cout << "[verify] PASS (" << W << "x" << H << " " << boundary_name(cfg.boundary)
                  << ", pruned): step+escape bit-exact on all " << M << " states, " << ref_cycles.size()
                  << " concrete cycles -> " << ref_kept.size() << " unique novel patterns verified!\n";
        return true;
    }

    if (fast_out.sym_dedup_applied) {
        if (fast_out.unique_concrete_cycles != ref_cycles.size()) {
            std::cerr << "[verify] FAIL: concrete cycle count mismatch: fast="
                      << fast_out.unique_concrete_cycles << " ref=" << ref_cycles.size() << "\n";
            return false;
        }
        if (fast_out.has_basins && (fast_out.dying_states != ref_dying || fast_out.escaped_states != ref_escaped)) {
            std::cerr << "[verify] FAIL: dying/escaped mismatch: fast=(" << fast_out.dying_states << ","
                      << fast_out.escaped_states << ") ref=(" << ref_dying << "," << ref_escaped << ")\n";
            return false;
        }
        std::cout << "[verify] PASS (" << W << "x" << H << " " << boundary_name(cfg.boundary)
                  << "): step+escape bit-exact on all " << M << " states, " << ref_cycles.size()
                  << " concrete cycles, " << ref_dying << " dying, " << ref_escaped << " escaped match.\n";
        return true;
    }

    std::unordered_map<uint64_t, CycleResult> ref_map;
    for (const auto& cr : ref_cycles) ref_map[cr.cycle_rep] = cr;

    if (fast_out.cycles.size() != ref_map.size()) {
        std::cerr << "[verify] FAIL: cycle count mismatch fast=" << fast_out.cycles.size()
                  << " ref=" << ref_map.size() << "\n";
        return false;
    }
    if (fast_out.has_basins && (fast_out.dying_states != ref_dying || fast_out.escaped_states != ref_escaped)) {
        std::cerr << "[verify] FAIL: dying/escaped mismatch fast=(" << fast_out.dying_states << ","
                  << fast_out.escaped_states << ") ref=(" << ref_dying << "," << ref_escaped << ")\n";
        return false;
    }
    for (const auto& fc : fast_out.cycles) {
        auto it = ref_map.find(fc.cycle_rep);
        if (it == ref_map.end()) {
            std::cerr << "[verify] FAIL: unexpected cycle_rep 0x" << std::hex << fc.cycle_rep << std::dec << "\n";
            return false;
        }
        const auto& rc = it->second;
        if (fc.period != rc.period || fc.cycle_min_pop != rc.cycle_min_pop || fc.cycle_max_pop != rc.cycle_max_pop) {
            std::cerr << "[verify] FAIL: cycle attributes mismatch for 0x" << std::hex << fc.cycle_rep << std::dec << "\n";
            return false;
        }
        if (fast_out.has_basins) {
            if (fc.basin_size != rc.basin_size || fc.basin_min_pop != rc.basin_min_pop ||
                fc.basin_steps != rc.basin_steps) {
                std::cerr << "[verify] FAIL: basin stats mismatch for 0x" << std::hex << fc.cycle_rep << std::dec
                          << " fast_size=" << fc.basin_size << " ref_size=" << rc.basin_size
                          << " fast_pop=" << int(fc.basin_min_pop) << " ref_pop=" << int(rc.basin_min_pop)
                          << " fast_steps=" << fc.basin_steps << " ref_steps=" << rc.basin_steps << "\n";
                return false;
            }
        }
    }

    std::cout << "[verify] PASS (" << W << "x" << H << " " << boundary_name(cfg.boundary)
              << "): step+escape bit-exact on all " << M << " states; all " << ref_cycles.size()
              << " unique cycles, periods, min/max pop, and exact basin/escaped stats verified!\n";
    return true;
}

// ============================================================================
// Formatting, Pretty-Printing & JS-Friendly JSON Export
// ============================================================================
std::vector<std::string> render_board_rows(uint64_t s, int W, int H) {
    std::vector<std::string> lines;
    lines.reserve(H);
    for (int r = 0; r < H; ++r) {
        std::string row;
        row.reserve(W);
        for (int c = 0; c < W; ++c) {
            row.push_back(((s >> (r * W + c)) & 1ULL) ? '#' : '.');
        }
        lines.push_back(std::move(row));
    }
    return lines;
}

void print_report(const Config& cfg, const SolveOutput& out) {
    std::cout << "====================================================================\n";
    std::cout << "Game of Life Repeating Positions Finder (" << out.width << "x" << out.height
              << ", " << boundary_desc(out.boundary) << ")\n";
    std::cout << "====================================================================\n";
    std::cout << "Total board states          : " << out.total_states << " (2^" << (out.width * out.height) << ")\n";
    if (out.has_basins) {
        double rep_pct = 100.0 * static_cast<double>(out.repeating_states) / static_cast<double>(out.total_states);
        double die_pct = 100.0 * static_cast<double>(out.dying_states) / static_cast<double>(out.total_states);
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Ending in repeating pattern : " << out.repeating_states << " (" << rep_pct << "%)\n";
        std::cout << "Ending in all-dead (dies)   : " << out.dying_states << " (" << die_pct << "%)\n";
        if (out.boundary == Boundary::Infinite) {
            double esc_pct = 100.0 * static_cast<double>(out.escaped_states) / static_cast<double>(out.total_states);
            std::cout << "Escaped outside box (disq.) : " << out.escaped_states << " (" << esc_pct << "%)\n";
        }
    }
    std::cout << "Unique repeating cycles     : " << out.unique_concrete_cycles
              << " (" << out.unique_symmetry_cycles << " up to rotation/reflection)\n";
    if (out.pruned) {
        std::cout << "Pruned (smaller board)      : " << out.pruned_from_smaller << "\n";
        std::cout << "Pruned (composite)          : " << out.pruned_composite << "\n";
        if (out.pruned_duplicate > 0) {
            std::cout << "Pruned (same-board dup)     : " << out.pruned_duplicate << "\n";
        }
        std::cout << "Unique novel patterns       : " << out.cycles.size() << "\n";
    } else {
        const size_t total_listed = out.sym_dedup_applied ? out.unique_symmetry_cycles : out.unique_concrete_cycles;
        std::cout << "Elementary (irreducible)    : " << out.elementary_cycles << " of " << total_listed
                  << " (" << (total_listed - out.elementary_cycles) << " composite)\n";
    }

    std::unordered_map<uint32_t, size_t> period_counts;
    for (const auto& c : out.cycles) ++period_counts[c.period];
    std::vector<std::pair<uint32_t, size_t>> pvec(period_counts.begin(), period_counts.end());
    std::sort(pvec.begin(), pvec.end());
    if (!pvec.empty()) {
        std::cout << "Period distribution         : ";
        for (size_t i = 0; i < pvec.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << "p=" << pvec[i].first << " (" << pvec[i].second
                      << (pvec[i].first == 1 ? " still life" : " osc") << ")";
        }
        std::cout << "\n";
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Runtime                     : " << out.total_ms << " ms"
              << " (cycles: " << out.pass1_ms << " ms";
    if (out.has_basins) std::cout << ", basins: " << out.pass2_ms << " ms";
    std::cout << ", decomp: " << out.decomp_ms << " ms)\n";

    if (cfg.summary_only || out.cycles.empty()) return;

    std::cout << "\nSelection criteria:\n";
    if (cfg.mode == RepMode::Cycle) {
        std::cout << "  - Mode: cycle (1 canonical state per repeating cycle, avoiding other iterations)\n";
        std::cout << "  - Chosen by: fewest alive cells on the cycle, tie-broken by lowest bitmask\n";
    } else {
        std::cout << "  - Mode: basin (1 minimal starting seed per repeating basin of attraction)\n";
        std::cout << "  - Chosen by: fewest alive cells in basin, then fewest steps to cycle, then lowest bitmask\n";
    }
    std::cout << "  - Spatial symmetry deduplication: "
              << (out.sym_dedup_applied ? "ON (rotations & reflections merged)\n"
                                        : "OFF (all distinct board placements listed)\n");
    if (out.pruned) {
        std::cout << "  - Smaller-board & composite pruning: ON (only unique novel elementary patterns)\n";
    }

    size_t to_print = (cfg.print_limit < 0)
        ? out.cycles.size()
        : std::min(out.cycles.size(), static_cast<size_t>(cfg.print_limit));

    std::cout << "\nShowing " << to_print << " of " << out.cycles.size() << " unique positions:\n";

    DynamicBoard dyn(out.width, out.height, out.boundary);
    for (size_t i = 0; i < to_print; ++i) {
        const auto& c = out.cycles[i];
        uint64_t primary_state = (cfg.mode == RepMode::Basin && out.has_basins) ? c.basin_rep : c.cycle_rep;
        uint8_t primary_pop = (cfg.mode == RepMode::Basin && out.has_basins) ? c.basin_min_pop : c.cycle_min_pop;

        std::cout << "\n#" << (i + 1)
                  << "  alive=" << static_cast<int>(primary_pop)
                  << "  period=" << c.period << (c.period == 1 ? " (still life)" : " (oscillator)");
        if (c.cycle_min_pop != c.cycle_max_pop) {
            std::cout << "  cycle_alive=" << static_cast<int>(c.cycle_min_pop)
                      << ".." << static_cast<int>(c.cycle_max_pop);
        }
        if (out.has_basins) {
            std::cout << "  basin=" << c.basin_size;
            if (cfg.mode == RepMode::Cycle && c.basin_min_pop < c.cycle_min_pop) {
                std::cout << "  (min seed: " << static_cast<int>(c.basin_min_pop)
                          << " alive, " << c.basin_steps << " step" << (c.basin_steps == 1 ? "" : "s") << " to cycle)";
            } else if (cfg.mode == RepMode::Basin && c.basin_steps > 0) {
                std::cout << "  (enters p=" << c.period << " cycle in " << c.basin_steps
                          << " step" << (c.basin_steps == 1 ? "" : "s") << ", cycle_alive="
                          << static_cast<int>(c.cycle_min_pop) << ")";
            }
        }
        if (cfg.symmetry_dedup && c.sym_multiplicity > 1) {
            std::cout << "  [x" << c.sym_multiplicity << " placements]";
        }
        if (!c.elementary) {
            std::cout << "  [composite: " << static_cast<int>(c.components) << " parts]";
        }
        std::cout << "  mask=0x" << std::hex << primary_state << std::dec << "\n";

        if (cfg.show_boards) {
            std::vector<uint64_t> frames;
            if (cfg.mode == RepMode::Basin && out.has_basins && c.basin_steps > 0) {
                frames.push_back(c.basin_rep);
                frames.push_back(c.cycle_rep);
            } else {
                uint32_t show_phases = std::min<uint32_t>(c.period, 6u);
                uint64_t curr = primary_state;
                for (uint32_t p = 0; p < show_phases; ++p) {
                    frames.push_back(curr);
                    curr = dyn.step(curr);
                }
            }

            std::vector<std::vector<std::string>> rendered;
            for (uint64_t f : frames) rendered.push_back(render_board_rows(f, out.width, out.height));

            for (int r = 0; r < out.height; ++r) {
                std::cout << "    ";
                for (size_t f = 0; f < rendered.size(); ++f) {
                    if (f > 0) {
                        if (r == out.height / 2) {
                            if (cfg.mode == RepMode::Basin && out.has_basins && c.basin_steps > 0) {
                                std::cout << "  --(" << c.basin_steps << ")-->  ";
                            } else {
                                std::cout << "  ->  ";
                            }
                        } else {
                            if (cfg.mode == RepMode::Basin && out.has_basins && c.basin_steps > 0) {
                                std::string sp(11 + std::to_string(c.basin_steps).size(), ' ');
                                std::cout << sp;
                            } else {
                                std::cout << "      ";
                            }
                        }
                    }
                    std::cout << rendered[f][r];
                }
                if (cfg.mode == RepMode::Cycle && c.period > 1 && r == out.height / 2) {
                    if (c.period <= 6) {
                        std::cout << "  -> (repeats)";
                    } else {
                        std::cout << "  -> ... (p=" << c.period << ")";
                    }
                }
                std::cout << "\n";
            }
        }
    }

    if (to_print < out.cycles.size()) {
        std::cout << "\n... (" << (out.cycles.size() - to_print)
                  << " more omitted; pass --limit -1 to show all)\n";
    }
}

std::string mask_to_hex(uint64_t m) {
    std::ostringstream oss;
    oss << "0x" << std::hex << m;
    return oss.str();
}

void write_grid_json(std::ostream& os, uint64_t mask, int W, int H) {
    os << "[";
    for (int r = 0; r < H; ++r) {
        if (r > 0) os << ",";
        os << "\"";
        for (int c = 0; c < W; ++c) {
            os << (((mask >> (r * W + c)) & 1ULL) ? '#' : '.');
        }
        os << "\"";
    }
    os << "]";
}

void write_json(const Config& cfg, const SolveOutput& out, std::ostream& os,
                PatternFilter filter_override = PatternFilter::All, bool use_override = false) {
    const PatternFilter active_filter = use_override ? filter_override : cfg.filter;
    const bool pretty = !cfg.compact_json;
    const char* nl = pretty ? "\n" : "";
    const char* sp = pretty ? " " : "";
    const char* i1 = pretty ? "  " : "";
    const char* i2 = pretty ? "    " : "";
    const char* i3 = pretty ? "      " : "";

    DynamicBoard dyn(out.width, out.height, out.boundary);

    std::vector<const CycleResult*> selected;
    selected.reserve(out.cycles.size());
    size_t sel_elem = 0;
    for (const auto& c : out.cycles) {
        if (active_filter == PatternFilter::Static && c.period != 1) continue;
        if (active_filter == PatternFilter::Oscillators && c.period < 2) continue;
        selected.push_back(&c);
        if (c.elementary) ++sel_elem;
    }

    os << "{" << nl;
    os << i1 << "\"width\":" << sp << out.width << "," << nl;
    os << i1 << "\"height\":" << sp << out.height << "," << nl;
    os << i1 << "\"boundary\":" << sp << "\"" << boundary_name(out.boundary) << "\"," << nl;
    os << i1 << "\"torus\":" << sp << (out.boundary == Boundary::Torus ? "true" : "false") << "," << nl;
    os << i1 << "\"mode\":" << sp << (cfg.mode == RepMode::Cycle ? "\"cycle\"" : "\"basin\"") << "," << nl;
    os << i1 << "\"patternFilter\":" << sp << "\"" << pattern_filter_name(active_filter) << "\"," << nl;
    os << i1 << "\"symmetryDedup\":" << sp << (out.sym_dedup_applied ? "true" : "false") << "," << nl;
    os << i1 << "\"pruned\":" << sp << (out.pruned ? "true" : "false") << "," << nl;
    os << i1 << "\"hasBasins\":" << sp << (out.has_basins ? "true" : "false") << "," << nl;
    os << i1 << "\"bitOrder\":" << sp << "\"row-major: bit (row * width + col) is cell (row, col)\"," << nl;
    os << i1 << "\"totalStates\":" << sp << out.total_states << "," << nl;
    if (out.has_basins) {
        os << i1 << "\"repeatingStates\":" << sp << out.repeating_states << "," << nl;
        os << i1 << "\"dyingStates\":" << sp << out.dying_states << "," << nl;
        if (out.boundary == Boundary::Infinite) {
            os << i1 << "\"escapedStates\":" << sp << out.escaped_states << "," << nl;
        }
    }
    os << i1 << "\"uniqueConcreteCycles\":" << sp << out.unique_concrete_cycles << "," << nl;
    os << i1 << "\"uniqueSymmetryCycles\":" << sp << out.unique_symmetry_cycles << "," << nl;
    if (out.pruned) {
        os << i1 << "\"prunedFromSmaller\":" << sp << out.pruned_from_smaller << "," << nl;
        os << i1 << "\"prunedComposite\":" << sp << out.pruned_composite << "," << nl;
        os << i1 << "\"prunedDuplicate\":" << sp << out.pruned_duplicate << "," << nl;
    }
    os << i1 << "\"patternCount\":" << sp << selected.size() << "," << nl;
    os << i1 << "\"elementaryCycles\":" << sp << sel_elem << "," << nl;
    os << std::fixed << std::setprecision(2);
    os << i1 << "\"runtimeMs\":" << sp << out.total_ms << "," << nl;
    os << i1 << "\"decompMs\":" << sp << out.decomp_ms << "," << nl;
    os << i1 << "\"cycles\":" << sp << "[" << nl;

    std::vector<uint64_t> phases;
    std::vector<uint64_t> transient_phases;

    for (size_t i = 0; i < selected.size(); ++i) {
        const auto& c = *selected[i];
        const uint64_t primary_mask = (cfg.mode == RepMode::Basin && out.has_basins) ? c.basin_rep : c.cycle_rep;
        const uint8_t primary_alive = (cfg.mode == RepMode::Basin && out.has_basins) ? c.basin_min_pop : c.cycle_min_pop;

        phases.clear();
        phases.reserve(c.period);
        uint64_t curr = c.cycle_rep;
        for (uint32_t p = 0; p < c.period; ++p) {
            phases.push_back(curr);
            curr = dyn.step(curr);
        }

        os << i2 << "{" << nl;
        os << i3 << "\"id\":" << sp << (i + 1) << "," << nl;
        os << i3 << "\"period\":" << sp << c.period << "," << nl;
        os << i3 << "\"alive\":" << sp << static_cast<int>(primary_alive) << "," << nl;
        os << i3 << "\"cycleMinAlive\":" << sp << static_cast<int>(c.cycle_min_pop) << "," << nl;
        os << i3 << "\"cycleMaxAlive\":" << sp << static_cast<int>(c.cycle_max_pop) << "," << nl;
        os << i3 << "\"mask\":" << sp << primary_mask << "," << nl;
        os << i3 << "\"maskHex\":" << sp << "\"" << mask_to_hex(primary_mask) << "\"," << nl;
        os << i3 << "\"cycleMask\":" << sp << c.cycle_rep << "," << nl;
        os << i3 << "\"cycleMaskHex\":" << sp << "\"" << mask_to_hex(c.cycle_rep) << "\"," << nl;
        os << i3 << "\"placements\":" << sp << c.sym_multiplicity << "," << nl;
        if (c.min_w > 0 && c.min_h > 0) {
            os << i3 << "\"minBoard\":" << sp << "[" << c.min_w << "," << sp << c.min_h << "]," << nl;
        }
        os << i3 << "\"elementary\":" << sp << (c.elementary ? "true" : "false") << "," << nl;
        os << i3 << "\"components\":" << sp << static_cast<int>(c.components) << "," << nl;
        if (!c.component_periods.empty()) {
            os << i3 << "\"componentPeriods\":" << sp << "[";
            for (size_t k = 0; k < c.component_periods.size(); ++k) {
                if (k > 0) os << "," << sp;
                os << c.component_periods[k];
            }
            os << "]," << nl;
        }

        if (out.has_basins) {
            os << i3 << "\"basinSize\":" << sp << c.basin_size << "," << nl;
        }

        os << i3 << "\"phases\":" << sp << "[";
        for (size_t p = 0; p < phases.size(); ++p) {
            if (p > 0) os << "," << sp;
            os << phases[p];
        }
        os << "]";

        if (!cfg.compact_json) {
            os << "," << nl << i3 << "\"grids\":" << sp << "[";
            for (size_t p = 0; p < phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                write_grid_json(os, phases[p], out.width, out.height);
            }
            os << "]";
        }

        if (out.has_basins) {
            os << "," << nl << i3 << "\"minSeed\":" << sp << "{";
            os << "\"mask\":" << sp << c.basin_rep << "," << sp;
            os << "\"maskHex\":" << sp << "\"" << mask_to_hex(c.basin_rep) << "\"," << sp;
            os << "\"alive\":" << sp << static_cast<int>(c.basin_min_pop) << "," << sp;
            os << "\"stepsToCycle\":" << sp << c.basin_steps;
            if (c.basin_steps > 0) {
                transient_phases.clear();
                uint64_t s = c.basin_rep;
                for (uint32_t step = 0; step < c.basin_steps; ++step) {
                    transient_phases.push_back(s);
                    s = dyn.step(s);
                }
                os << "," << sp << "\"transientPhases\":" << sp << "[";
                for (size_t t = 0; t < transient_phases.size(); ++t) {
                    if (t > 0) os << "," << sp;
                    os << transient_phases[t];
                }
                os << "]";
            }
            if (!cfg.compact_json) {
                os << "," << sp << "\"grid\":" << sp;
                write_grid_json(os, c.basin_rep, out.width, out.height);
            }
            os << "}";
        }

        os << nl << i2 << "}" << (i + 1 < selected.size() ? "," : "") << nl;
    }

    os << i1 << "]" << nl;
    os << "}" << nl;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [WxH | W H] [options]\n\n"
        << "Finds all unique Game of Life starting positions that repeat instead of die.\n\n"
        << "Options:\n"
        << "  --edges=infinite|bounded|torus  Boundary rule (default: infinite)\n"
        << "                       'infinite': true Conway infinite plane; disqualifies any state\n"
        << "                                   that births a cell outside WxH (no border artifacts)\n"
        << "                       'bounded' : hard dead walls outside WxH\n"
        << "                       'torus'   : wrap-around toroidal grid\n"
        << "  --infinite, --bounded, --torus  Shorthand for --edges=...\n"
        << "  -o, --output FILE    Export patterns as JS-friendly JSON ('-' for stdout)\n"
        << "  --output-static FILE Export ONLY static still lifes (p=1) to FILE\n"
        << "  --output-cycles FILE Export ONLY oscillating cycles (p>=2) to FILE\n"
        << "  --only=all|static|oscillators  Filter output/preview to static (p=1) or cycles (p>=2)\n"
        << "  --static-only, --cycles-only   Shorthand for --only=static / --only=oscillators\n"
        << "  --json FILE          Alias for --output FILE\n"
        << "  --compact-json       Minify JSON and omit ASCII grid arrays (keeps bitmask phases)\n"
        << "  --mode=cycle|basin   Choose canonical representative per repeating cycle (default: cycle)\n"
        << "  --symmetry           Also deduplicate spatial rotations and reflections\n"
        << "  --elementary         Keep only elementary/irreducible patterns (components == 1)\n"
        << "  --prune              Prune duplicates, composites & smaller-board patterns (default ON for infinite)\n"
        << "  --no-prune, --raw    Disable smaller-board & composite pruning (keep all cycles on WxH)\n"
        << "  --up-to, --atlas     Run ALL canonical board sizes up to WxH, pruning later boards against earlier ones\n"
        << "  --output-dir DIR     In --up-to mode, export separated per-board JSON files into DIR\n"
        << "  --no-basins          Skip Pass 2 basin counting (uses zero-RAM AVX2 engine when possible)\n"
        << "  --streaming          Force zero-RAM AVX2+BMI2 streaming engine (cycles only)\n"
        << "  --spaceships         Exhaustive period-agnostic sliding-box spaceship search (up to 6x6 / 7x5)\n"
        << "  --threads N          Number of worker threads (default: all hardware threads)\n"
        << "  --limit N            Max patterns to display (-1 for all, default: 50)\n"
        << "  --no-boards          Print metadata only without ASCII board diagrams\n"
        << "  --summary            Print summary statistics only\n"
        << "  --verify             Cross-check against a naive 2D brute-force reference (N <= 20)\n"
        << "  -h, --help           Show this help\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--edges=infinite" || arg == "--infinite" || arg == "--strict") {
            cfg.boundary = Boundary::Infinite;
        } else if (arg == "--edges=bounded" || arg == "--bounded") {
            cfg.boundary = Boundary::Bounded;
        } else if (arg == "--edges=torus" || arg == "--torus" || arg == "--wrap") {
            cfg.boundary = Boundary::Torus;
        } else if ((arg == "-o" || arg == "--output" || arg == "--json") && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (arg.rfind("--output=", 0) == 0) {
            cfg.output_path = arg.substr(9);
        } else if (arg.rfind("--json=", 0) == 0) {
            cfg.output_path = arg.substr(7);
        } else if ((arg == "--output-static" || arg == "--static-out") && i + 1 < argc) {
            cfg.output_static_path = argv[++i];
        } else if (arg.rfind("--output-static=", 0) == 0) {
            cfg.output_static_path = arg.substr(16);
        } else if ((arg == "--output-cycles" || arg == "--output-oscillators" || arg == "--cycles-out") && i + 1 < argc) {
            cfg.output_cycles_path = argv[++i];
        } else if (arg.rfind("--output-cycles=", 0) == 0) {
            cfg.output_cycles_path = arg.substr(16);
        } else if (arg.rfind("--output-oscillators=", 0) == 0) {
            cfg.output_cycles_path = arg.substr(21);
        } else if (arg == "--only=all") {
            cfg.filter = PatternFilter::All;
        } else if (arg == "--only=static" || arg == "--only=still" || arg == "--static-only" || arg == "--still-lifes-only") {
            cfg.filter = PatternFilter::Static;
        } else if (arg == "--only=oscillators" || arg == "--only=cycles" || arg == "--oscillators-only" || arg == "--cycles-only") {
            cfg.filter = PatternFilter::Oscillators;
        } else if (arg == "--compact-json" || arg == "--compact") {
            cfg.compact_json = true;
        } else if (arg == "--symmetry" || arg == "--sym") {
            cfg.symmetry_dedup = true;
        } else if (arg == "--elementary" || arg == "--strict-only") {
            cfg.elementary_only = true;
        } else if (arg == "--prune") {
            cfg.prune_smaller = true;
            cfg.prune_explicit = true;
        } else if (arg == "--no-prune" || arg == "--raw") {
            cfg.prune_smaller = false;
            cfg.prune_explicit = true;
        } else if (arg == "--up-to" || arg == "--all-up-to" || arg == "--atlas") {
            cfg.up_to = true;
        } else if ((arg == "--output-dir" || arg == "--out-dir") && i + 1 < argc) {
            cfg.output_dir = argv[++i];
        } else if (arg.rfind("--output-dir=", 0) == 0) {
            cfg.output_dir = arg.substr(13);
        } else if (arg == "--no-basins") {
            cfg.compute_basins = false;
        } else if (arg == "--streaming" || arg == "--zero-ram") {
            cfg.force_streaming = true;
            cfg.compute_basins = false;
        } else if (arg == "--spaceships" || arg == "--sliding") {
            cfg.sliding_spaceships = true;
            cfg.compute_basins = false;
        } else if (arg == "--no-boards") {
            cfg.show_boards = false;
        } else if (arg == "--summary") {
            cfg.summary_only = true;
        } else if (arg == "--verify") {
            cfg.verify = true;
        } else if (arg == "--mode=cycle") {
            cfg.mode = RepMode::Cycle;
        } else if (arg == "--mode=basin") {
            cfg.mode = RepMode::Basin;
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if (arg.rfind("--threads=", 0) == 0) {
            cfg.threads = std::stoi(arg.substr(10));
        } else if (arg == "--limit" && i + 1 < argc) {
            cfg.print_limit = std::stoi(argv[++i]);
        } else if (arg.rfind("--limit=", 0) == 0) {
            cfg.print_limit = std::stoi(arg.substr(8));
        } else if (!arg.empty() && arg[0] != '-') {
            pos.push_back(arg);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return false;
        }
    }

    if (pos.size() == 1) {
        auto x_pos = pos[0].find_first_of("xX");
        if (x_pos == std::string::npos) {
            std::cerr << "Invalid board size '" << pos[0] << "'. Use WxH (e.g. 4x3) or W H.\n";
            return false;
        }
        cfg.width = std::stoi(pos[0].substr(0, x_pos));
        cfg.height = std::stoi(pos[0].substr(x_pos + 1));
    } else if (pos.size() == 2) {
        cfg.width = std::stoi(pos[0]);
        cfg.height = std::stoi(pos[1]);
    } else if (pos.size() > 2) {
        std::cerr << "Too many positional arguments.\n";
        return false;
    }

    if (cfg.width <= 0 || cfg.height <= 0 || cfg.width * cfg.height > 56) {
        std::cerr << "Board dimensions must satisfy W >= 1, H >= 1, and W*H <= 56 (got "
                  << cfg.width << "x" << cfg.height << ").\n";
        return false;
    }
    return true;
}

} // namespace gol

int main(int argc, char** argv) {
    gol::Config cfg;
    if (!gol::parse_args(argc, argv, cfg)) {
        gol::print_usage(argv[0]);
        return 1;
    }

    if (cfg.up_to) {
        auto boards = gol_decomp::PatternLibrary::enumerate_boards_up_to(cfg.width, cfg.height);
        if (!cfg.output_dir.empty()) {
            std::filesystem::create_directories(cfg.output_dir);
        }
        gol_decomp::PatternLibrary lib;
        if (cfg.sliding_spaceships) {
            std::cout << "====================================================================\n";
            std::cout << "Hierarchical Spaceship Sweep up to " << std::max(cfg.width, cfg.height)
                      << "x" << std::min(cfg.width, cfg.height)
                      << " (" << boards.size() << " board sizes, pruned against earlier boards)\n";
            std::cout << "====================================================================\n";
            std::cout << std::setw(7) << "Board" << std::setw(8) << "Raw"
                      << std::setw(9) << "Smaller" << std::setw(11) << "Composite"
                      << std::setw(9) << "NewShip" << std::setw(12) << "Time(ms)" << "\n";
            std::cout << "--------------------------------------------------------\n";
            size_t total_new = 0;
            double total_ms = 0.0;
            for (const auto& [bw, bh] : boards) {
                if ((bw + 2) * (bh + 2) > 64) continue;
                gol::Config sub = cfg;
                sub.width = bw;
                sub.height = bh;
                sub.up_to = false;
                sub.prior_library = &lib;
                std::unordered_set<std::string> board_kept;
                sub.kept_keys_out = &board_kept;
                auto res = gol::solve_sliding_spaceships(sub);
                if (res.library_misses > 0) {
                    std::cerr << "[ERROR] Library cross-check failed on " << bw << "x" << bh
                              << " (" << res.library_misses << " misses)\n";
                    return 4;
                }
                lib.commit_board(board_kept, bw, bh);
                total_new += res.ships.size();
                total_ms += res.elapsed_ms;
                std::cout << std::setw(7) << (std::to_string(bw) + "x" + std::to_string(bh))
                          << std::setw(8) << res.raw_unique_ships
                          << std::setw(9) << res.pruned_from_smaller
                          << std::setw(11) << res.pruned_composite
                          << std::setw(9) << res.ships.size()
                          << std::setw(12) << std::fixed << std::setprecision(2) << res.elapsed_ms << "\n";
                if (!cfg.output_dir.empty() && !res.ships.empty()) {
                    std::string p = cfg.output_dir + "/spaceships_" + std::to_string(bw) + "x" + std::to_string(bh) + ".json";
                    std::ofstream ofs(p, std::ios::binary);
                    gol::write_spaceship_json(sub, res, ofs);
                }
            }
            std::cout << "--------------------------------------------------------\n";
            std::cout << "Total unique novel spaceships up to " << std::max(cfg.width, cfg.height)
                      << "x" << std::min(cfg.width, cfg.height) << ": " << total_new
                      << " (library size: " << lib.size() << ", total time: "
                      << std::fixed << std::setprecision(2) << total_ms << " ms)\n";
            return 0;
        }

        std::cout << "====================================================================\n";
        std::cout << "Hierarchical Repeating Pattern Sweep up to " << std::max(cfg.width, cfg.height)
                  << "x" << std::min(cfg.width, cfg.height)
                  << " (" << boards.size() << " board sizes, " << gol::boundary_desc(cfg.boundary) << ")\n";
        std::cout << "====================================================================\n";
        std::cout << std::setw(7) << "Board" << std::setw(8) << "RawSym"
                  << std::setw(9) << "Smaller" << std::setw(11) << "Composite"
                  << std::setw(9) << "NewStat" << std::setw(8) << "NewOsc"
                  << std::setw(12) << "Time(ms)" << "\n";
        std::cout << "----------------------------------------------------------------\n";
        size_t tot_stat = 0, tot_osc = 0;
        double tot_ms = 0.0;
        for (const auto& [bw, bh] : boards) {
            gol::Config sub = cfg;
            sub.width = bw;
            sub.height = bh;
            sub.up_to = false;
            sub.prior_library = &lib;
            std::unordered_set<std::string> board_kept;
            sub.kept_keys_out = &board_kept;
            auto out = gol::solve(sub);
            if (out.library_misses > 0) {
                std::cerr << "[ERROR] Library cross-check failed on " << bw << "x" << bh
                          << " (" << out.library_misses << " misses)\n";
                return 4;
            }
            lib.commit_board(board_kept, bw, bh);
            size_t n_stat = 0, n_osc = 0;
            for (const auto& c : out.cycles) {
                if (c.period == 1) ++n_stat;
                else ++n_osc;
            }
            tot_stat += n_stat;
            tot_osc += n_osc;
            tot_ms += out.total_ms;
            std::cout << std::setw(7) << (std::to_string(bw) + "x" + std::to_string(bh))
                      << std::setw(8) << out.unique_symmetry_cycles
                      << std::setw(9) << out.pruned_from_smaller
                      << std::setw(11) << out.pruned_composite
                      << std::setw(9) << n_stat
                      << std::setw(8) << n_osc
                      << std::setw(12) << std::fixed << std::setprecision(2) << out.total_ms << "\n";
            if (!cfg.output_dir.empty()) {
                std::string label = std::to_string(bw) + "x" + std::to_string(bh);
                if (cfg.filter == gol::PatternFilter::All || cfg.filter == gol::PatternFilter::Static) {
                    std::ofstream ofs(cfg.output_dir + "/static_" + label + ".json", std::ios::binary);
                    gol::write_json(sub, out, ofs, gol::PatternFilter::Static, true);
                }
                if (cfg.filter == gol::PatternFilter::All || cfg.filter == gol::PatternFilter::Oscillators) {
                    std::ofstream ofs(cfg.output_dir + "/oscillators_" + label + ".json", std::ios::binary);
                    gol::write_json(sub, out, ofs, gol::PatternFilter::Oscillators, true);
                }
            }
        }
        std::cout << "----------------------------------------------------------------\n";
        std::cout << "Total unique novel patterns up to " << std::max(cfg.width, cfg.height)
                  << "x" << std::min(cfg.width, cfg.height) << ": "
                  << tot_stat << " static, " << tot_osc << " oscillators"
                  << " (library size: " << lib.size() << ", total time: "
                  << std::fixed << std::setprecision(2) << tot_ms << " ms)\n";
        return 0;
    }

    if (cfg.sliding_spaceships) {
        auto out = gol::solve_sliding_spaceships(cfg);
        if (cfg.output_path == "-") {
            gol::write_spaceship_json(cfg, out, std::cout);
            return 0;
        }
        gol::print_spaceship_report(cfg, out);
        if (!cfg.output_path.empty()) {
            std::ofstream ofs(cfg.output_path, std::ios::binary);
            if (!ofs) {
                std::cerr << "Error: could not open output file '" << cfg.output_path << "' for writing.\n";
                return 3;
            }
            gol::write_spaceship_json(cfg, out, ofs);
            std::cout << "Exported spaceships JSON (" << out.ships.size() << " patterns) -> " << cfg.output_path << "\n";
        }
        return 0;
    }

    auto out = gol::solve(cfg);

    auto write_to_file = [&](const std::string& path, gol::PatternFilter pf, bool use_ov, const char* label) -> bool {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) {
            std::cerr << "Error: could not open output file '" << path << "' for writing.\n";
            return false;
        }
        gol::write_json(cfg, out, ofs, pf, use_ov);
        const auto bytes = ofs.tellp();
        ofs.close();
        if (!ofs) {
            std::cerr << "Error: failed while writing '" << path << "'.\n";
            return false;
        }
        size_t cnt = 0;
        const gol::PatternFilter af = use_ov ? pf : cfg.filter;
        for (const auto& c : out.cycles) {
            if (af == gol::PatternFilter::Static && c.period != 1) continue;
            if (af == gol::PatternFilter::Oscillators && c.period < 2) continue;
            ++cnt;
        }
        std::cout << "Exported " << label << " JSON (" << cnt << " patterns, "
                  << bytes << " bytes) -> " << path << "\n";
        return true;
    };

    const bool has_any_file = !cfg.output_path.empty() || !cfg.output_static_path.empty() || !cfg.output_cycles_path.empty();
    if (cfg.output_path == "-") {
        gol::write_json(cfg, out, std::cout);
    } else if (has_any_file) {
        gol::Config summary_cfg = cfg;
        summary_cfg.summary_only = true;
        gol::print_report(summary_cfg, out);
        std::cout << "\n";
        if (!cfg.output_path.empty()) {
            if (!write_to_file(cfg.output_path, cfg.filter, false, gol::pattern_filter_name(cfg.filter))) return 3;
        }
        if (!cfg.output_static_path.empty()) {
            if (!write_to_file(cfg.output_static_path, gol::PatternFilter::Static, true, "static")) return 3;
        }
        if (!cfg.output_cycles_path.empty()) {
            if (!write_to_file(cfg.output_cycles_path, gol::PatternFilter::Oscillators, true, "oscillators")) return 3;
        }
    } else {
        if (cfg.filter != gol::PatternFilter::All) {
            out.cycles.erase(
                std::remove_if(out.cycles.begin(), out.cycles.end(), [&](const gol::CycleResult& c) {
                    if (cfg.filter == gol::PatternFilter::Static) return c.period != 1;
                    return c.period < 2;
                }),
                out.cycles.end());
        }
        gol::print_report(cfg, out);
    }

    if (cfg.verify) {
        if (!gol::verify_against_naive(cfg, out)) {
            return 2;
        }
    }
    return 0;
}
