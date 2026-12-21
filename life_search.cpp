#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "decompose.hpp"

// ============================================================================
// life_search — High-Performance Fixed-Period Infinite-Plane Game of Life Solver
//
// Finds ALL self-contained Conway's Game of Life still lifes (period 1) or
// oscillators (period P >= 2) inside a W x H bounding box on the infinite plane:
//   - Period 1: Dedicated row-by-row transition table + parallel 128-bit
//               transfer-matrix DP (counts 10x10..12x12 still lifes in ms!)
//               and parallel MSB-down enumeration.
//   - Period P >= 2: L1-resident packed 3-state arc-consistent constraint-
//                    propagation backtracker with:
//                      * Packed 1-byte (alive_n << 4 | unk_n) counters &
//                        multiplication-free 3 KB flat propagation LUT
//                      * Full D4 x Z_P (square) / D2 x Z_P (rect) lex-leader
//                        bidirectional symmetry propagation with O(1) trail
//                      * Early strict-period divisor pruning
//                      * Shorter-axis treewidth scan + dynamic work-stealing
// Outputs the exact same JS-friendly JSON format as life_cycles.
// ============================================================================

namespace search {

constexpr uint8_t DEAD  = 0;
constexpr uint8_t ALIVE = 1;
constexpr uint8_t UNK   = 2;
constexpr int MAX_SYMS  = 64;

constexpr uint32_t rev_bits(uint32_t x, int w) {
    uint32_t r = 0;
    for (int i = 0; i < w; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

constexpr bool has_111(uint32_t x) {
    return (x & (x >> 1) & (x >> 2)) != 0;
}

__extension__ using u128 = unsigned __int128;

std::string u128_to_string(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s.push_back(static_cast<char>('0' + static_cast<int>(v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

enum class ForcedSym : int {
    None = 0,
    MirrorY,   // Horizontal mirror: (r, c, t) <-> (H-1-r, c, t)
    MirrorX,   // Vertical mirror:   (r, c, t) <-> (r, W-1-c, t)
    MirrorXY,  // Both mirrors (D2): MirrorX + MirrorY
    Diag,      // Main diagonal:     (r, c, t) <-> (c, r, t) [square]
    C2,        // 180-deg rotation:  (r, c, t) <-> (H-1-r, W-1-c, t)
    C4,        // 90-deg rotation:   (r, c, t) ->  (c, W-1-r, t) [square]
    D4,        // 8-fold octagonal:  C4 + MirrorY [square]
    GlideY,    // Half-period horizontal glide/flip: (r, c, t) <-> (H-1-r, c, (t + P/2) % P)
    Rot90      // Quarter-period 90-deg rotation:    (r, c, t) ->  (c, W-1-r, (t + P/4) % P) [square, 4|P]
};

const char* forced_sym_name(ForcedSym s) {
    switch (s) {
        case ForcedSym::None:     return "none";
        case ForcedSym::MirrorY:  return "mirror-y";
        case ForcedSym::MirrorX:  return "mirror-x";
        case ForcedSym::MirrorXY: return "mirror-xy";
        case ForcedSym::Diag:     return "diag";
        case ForcedSym::C2:       return "c2";
        case ForcedSym::C4:       return "c4";
        case ForcedSym::D4:       return "d4";
        case ForcedSym::GlideY:   return "glide-y";
        case ForcedSym::Rot90:    return "rot90";
    }
    return "none";
}

struct Config {
    int width = 7;
    int height = 7;
    int period = 3;
    int dx = 0;                   // Horizontal translation after P generations (+ = right)
    int dy = 0;                   // Vertical translation after P generations (+ = down)
    bool strict_period = true;    // Exclude proper divisors (e.g. p=1 still lifes when searching p=3)
    bool symmetry_dedup = true;   // Merge spatial rotations/reflections (and translations for spaceships)
    ForcedSym forced_sym = ForcedSym::None; // Optional forced symmetry subgroup collapse
    bool count_only = false;      // Period-1 DP count only (or oscillator count without JSON)
    int threads = 0;              // 0 = auto
    int scan_override = 0;        // 0 = auto, 1 = row-major, 2 = col-major
    std::string output_path;
    std::string export_cnf_path;  // Optional DIMACS CNF export for external CDCL solvers
    bool compact_json = false;
    bool self_test = false;
    bool elementary_only = false; // Keep only elementary/irreducible patterns (components == 1)
    bool prune_smaller = true;    // Prune duplicates, composites & patterns from smaller boards (default ON)
    bool up_to = false;           // Sweep all board sizes up to WxH, pruning later boards against earlier ones
    std::string output_dir;       // Optional directory for --up-to per-board JSON exports
    const gol_decomp::PatternLibrary* prior_library = nullptr;
    std::unordered_set<std::string>* kept_keys_out = nullptr;
    int print_limit = 20;
    bool summary_only = false;

    bool is_spaceship() const { return dx != 0 || dy != 0; }
};

constexpr int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

// ============================================================================
// Bitboard representation supporting arbitrary W*H <= 256 via four uint64_t's
// (For W*H <= 64, w[1..3] == 0 and w[0] matches life_cycles bitmasks identically!)
// ============================================================================
struct BoardMask {
    uint64_t w[4] = {0, 0, 0, 0};

    inline void set(int idx) {
        w[idx >> 6] |= (1ULL << (idx & 63));
    }
    inline bool get(int idx) const {
        return ((w[idx >> 6] >> (idx & 63)) & 1ULL) != 0;
    }
    inline int popcount() const {
        return std::popcount(w[0]) + std::popcount(w[1]) + std::popcount(w[2]) + std::popcount(w[3]);
    }
    inline bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    inline bool operator==(const BoardMask& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    inline bool operator!=(const BoardMask& o) const { return !(*this == o); }
    inline bool operator<(const BoardMask& o) const {
        for (int i = 3; i >= 0; --i) {
            if (w[i] != o.w[i]) return w[i] < o.w[i];
        }
        return false;
    }
};

struct BoardMaskHash {
    size_t operator()(const BoardMask& m) const noexcept {
        uint64_t h = m.w[0] ^ (m.w[1] * 0x9e3779b97f4a7c15ULL) ^
                     (m.w[2] * 0xbf58476d1ce4e5b9ULL) ^ (m.w[3] * 0x94d049bb133111ebULL);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct BoardOps {
    int W, H, N;
    bool square;
    int group_size;

    BoardOps(int w, int h) : W(w), H(h), N(w * h), square(w == h), group_size(w == h ? 8 : 4) {}

    BoardMask apply_sym(const BoardMask& s, int g) const {
        BoardMask out;
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                if (!s.get(r * W + c)) continue;
                int nr = r, nc = c;
                if (square && (g & 4)) std::swap(nr, nc);
                if (g & 1) nc = W - 1 - nc;
                if (g & 2) nr = H - 1 - nr;
                out.set(nr * W + nc);
            }
        }
        return out;
    }

    // Exact infinite-plane step on padded (W+2)x(H+2); sets escaped=true if any outer halo cell is born
    BoardMask step(const BoardMask& s, bool& escaped) const {
        escaped = false;
        BoardMask nxt;
        for (int r = -1; r <= H; ++r) {
            for (int c = -1; c <= W; ++c) {
                int n = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int nr = r + dr, nc = c + dc;
                        if (nr >= 0 && nr < H && nc >= 0 && nc < W && s.get(nr * W + nc)) ++n;
                    }
                }
                bool alive = (r >= 0 && r < H && c >= 0 && c < W) && s.get(r * W + c);
                if (n == 3 || (alive && n == 2)) {
                    if (r < 0 || r >= H || c < 0 || c >= W) {
                        escaped = true;
                    } else {
                        nxt.set(r * W + c);
                    }
                }
            }
        }
        return nxt;
    }
};

struct FoundCycle {
    BoardMask cycle_rep;
    std::vector<BoardMask> phases;
    uint32_t period = 0;
    int dx = 0;
    int dy = 0;
    int bbox_w = 0;     // Max tight single-phase width across all phases
    int bbox_h = 0;     // Max tight single-phase height across all phases
    int env_w = 0;      // Co-moving frame envelope width across all phases
    int env_h = 0;      // Co-moving frame envelope height across all phases
    int min_env_w = 0;  // Minimum co-moving envelope width across starting phases
    int min_env_h = 0;  // Minimum co-moving envelope height across starting phases
    int min_w = 0;      // Minimal canonical board width (min_w >= min_h)
    int min_h = 0;      // Minimal canonical board height
    uint8_t min_pop = 255;
    uint8_t max_pop = 0;
    uint32_t placements = 1;
    int components = 1;
    bool elementary = true;
    std::string canon_key;
    std::vector<int> component_periods;
};

struct PruneStats {
    bool pruned = false;
    size_t elementary_count = 0;
    size_t pruned_from_smaller = 0;
    size_t pruned_composite = 0;
    size_t pruned_duplicate = 0;
    size_t library_misses = 0;
    double decomp_ms = 0.0;
};

// Parallel exact behavioral decomposition + optional smaller-board & composite pruning
// shared identically across still lifes, oscillators & spaceships.
PruneStats classify_and_prune_parallel(std::vector<FoundCycle>& cycles,
                                       const Config& cfg,
                                       int num_threads) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const int W = cfg.width;
    const int H = cfg.height;
    const bool is_ship = cfg.is_spaceship();
    const int nt = (cycles.size() >= 64) ? std::max(1, num_threads) : 1;

    std::vector<gol_decomp::DecompResult> decomps(cycles.size());
    std::atomic<size_t> next_i{0};
    std::vector<std::thread> ws;
    ws.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        ws.emplace_back([&]() {
            while (true) {
                size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= cycles.size()) break;
                auto& c = cycles[i];
                gol_decomp::CellList s0;
                for (int r = 0; r < H; ++r) {
                    for (int col = 0; col < W; ++col) {
                        if (c.cycle_rep.get(r * W + col)) s0.push_back({r, col});
                    }
                }
                auto dec = gol_decomp::decompose_from_phase0(
                    s0, static_cast<int>(c.period), c.dx, c.dy, gol_decomp::BoundaryMode::Infinite);
                c.components = dec.components;
                c.elementary = dec.elementary;
                c.min_w = dec.min_w;
                c.min_h = dec.min_h;
                c.canon_key = dec.canon_key;
                c.component_periods = dec.component_periods;
                decomps[i] = std::move(dec);
            }
        });
    }
    for (auto& th : ws) th.join();

    PruneStats st;
    st.pruned = cfg.prune_smaller;
    for (const auto& c : cycles) {
        if (c.elementary) ++st.elementary_count;
    }

    if (cfg.prune_smaller) {
        gol_decomp::PatternLibrary empty_lib;
        const gol_decomp::PatternLibrary& lib = cfg.prior_library ? *cfg.prior_library : empty_lib;
        std::unordered_set<std::string> board_seen;
        std::vector<FoundCycle> kept;
        kept.reserve(cycles.size());

        const bool use_prior = (cfg.prior_library != nullptr);
        const bool diag_vel = (std::abs(cfg.dx) == std::abs(cfg.dy));

        for (size_t i = 0; i < cycles.size(); ++i) {
            auto& c = cycles[i];
            const auto& dec = decomps[i];

            // For stationary patterns, intrinsic bbox == exact minimal board (checked both standalone & up-to).
            // For spaceships, co-moving envelope can exceed per-phase tight bbox:
            //   - In --up-to mode (use_prior), prune strictly via prior_library (earlier co-moving boards)!
            //   - In standalone single-board mode, check minimum co-moving envelope fits strictly smaller board.
            const bool check_bbox = !is_ship;
            auto decision = lib.evaluate(dec, W, H, board_seen, check_bbox);

            if (use_prior && check_bbox &&
                decision.reason == gol_decomp::PruneReason::FromSmallerBoard &&
                !cfg.prior_library->contains(dec.canon_key)) {
                ++st.library_misses;
            }

            if (decision.reason == gol_decomp::PruneReason::Keep && is_ship && !use_prior) {
                const int ew = (c.min_env_w > 0) ? c.min_env_w : c.env_w;
                const int eh = (c.min_env_h > 0) ? c.min_env_h : c.env_h;
                bool fits_smaller_env = false;
                if (diag_vel) {
                    fits_smaller_env = (std::max(ew, eh) < std::max(W, H)) ||
                                       (std::min(ew, eh) < std::min(W, H));
                } else {
                    fits_smaller_env = (ew < W || eh < H);
                }
                if (fits_smaller_env) {
                    board_seen.erase(dec.canon_key);
                    decision.reason = gol_decomp::PruneReason::FromSmallerBoard;
                }
            }

            if (decision.reason == gol_decomp::PruneReason::FromSmallerBoard) {
                ++st.pruned_from_smaller;
                continue;
            }
            if (decision.reason == gol_decomp::PruneReason::Composite) {
                ++st.pruned_composite;
                continue;
            }
            if (decision.reason == gol_decomp::PruneReason::DuplicateOnBoard) {
                ++st.pruned_duplicate;
                continue;
            }
            kept.push_back(std::move(c));
        }

        if (cfg.kept_keys_out) {
            *cfg.kept_keys_out = std::move(board_seen);
        }
        cycles = std::move(kept);
        st.elementary_count = cycles.size();
    } else if (cfg.elementary_only) {
        cycles.erase(
            std::remove_if(cycles.begin(), cycles.end(), [](const FoundCycle& c) { return !c.elementary; }),
            cycles.end());
    }

    st.decomp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return st;
}

// ============================================================================
// Exact Multiplication-Free Arc-Consistency Propagation Table (3 KB flat LUT)
// Indexed by: (val[u] << 10) | (val[v] << 8) | ((alive_n << 4) | unk_n)
// ============================================================================
enum PropFlags : uint8_t {
    PF_NONE     = 0,
    PF_CONFLICT = 1 << 0,
    PF_U_0      = 1 << 1,
    PF_U_1      = 1 << 2,
    PF_V_0      = 1 << 3,
    PF_V_1      = 1 << 4,
    PF_NBRS_0   = 1 << 5, // All unknown neighbors must be DEAD
    PF_NBRS_1   = 1 << 6, // All unknown neighbors must be ALIVE
};

alignas(64) static uint8_t g_prop_flat[3072];

void init_prop_table() {
    std::memset(g_prop_flat, PF_CONFLICT, sizeof(g_prop_flat));
    for (int su = 0; su < 3; ++su) {
        for (int sv = 0; sv < 3; ++sv) {
            for (int an = 0; an <= 8; ++an) {
                for (int un = 0; un <= 8; ++un) {
                    const int idx = (su << 10) | (sv << 8) | (an << 4) | un;
                    if (an + un > 8) {
                        g_prop_flat[idx] = PF_CONFLICT;
                        continue;
                    }
                    int u_lo = (su == UNK) ? 0 : su;
                    int u_hi = (su == UNK) ? 1 : su;
                    int v_lo = (sv == UNK) ? 0 : sv;
                    int v_hi = (sv == UNK) ? 1 : sv;

                    int u_mask = 0;
                    int v_mask = 0;
                    int min_valid_n = 99;
                    int max_valid_n = -1;

                    for (int u = u_lo; u <= u_hi; ++u) {
                        for (int v = v_lo; v <= v_hi; ++v) {
                            for (int n = an; n <= an + un; ++n) {
                                bool life_v = (n == 3) || (u == 1 && n == 2);
                                if (static_cast<int>(life_v) == v) {
                                    u_mask |= (1 << u);
                                    v_mask |= (1 << v);
                                    if (n < min_valid_n) min_valid_n = n;
                                    if (n > max_valid_n) max_valid_n = n;
                                }
                            }
                        }
                    }

                    if (u_mask == 0) {
                        g_prop_flat[idx] = PF_CONFLICT;
                        continue;
                    }
                    uint8_t flags = PF_NONE;
                    if (su == UNK) {
                        if (u_mask == 1) flags |= PF_U_0;
                        else if (u_mask == 2) flags |= PF_U_1;
                    }
                    if (sv == UNK) {
                        if (v_mask == 1) flags |= PF_V_0;
                        else if (v_mask == 2) flags |= PF_V_1;
                    }
                    if (un > 0) {
                        if (max_valid_n == an) flags |= PF_NBRS_0;
                        else if (min_valid_n == an + un) flags |= PF_NBRS_1;
                    }
                    g_prop_flat[idx] = flags;
                }
            }
        }
    }
}

// Exhaustive mathematical verification of g_prop_flat across all 405 reachable states
bool self_test_prop_table() {
    init_prop_table();
    int checked = 0;
    for (int su = 0; su < 3; ++su) {
        for (int sv = 0; sv < 3; ++sv) {
            for (int an = 0; an <= 8; ++an) {
                for (int un = 0; un <= 8 - an; ++un) {
                    const uint8_t f = g_prop_flat[(su << 10) | (sv << 8) | (an << 4) | un];
                    int total_unk = (su == UNK) + (sv == UNK) + un;
                    int valid = 0;
                    int u_seen = 0, v_seen = 0, nbr_zero = 0, nbr_one = 0;
                    for (int m = 0; m < (1 << total_unk); ++m) {
                        int bit = 0;
                        int u = (su == UNK) ? ((m >> bit++) & 1) : su;
                        int v = (sv == UNK) ? ((m >> bit++) & 1) : sv;
                        int extra = 0;
                        for (int k = 0; k < un; ++k) extra += (m >> (bit + k)) & 1;
                        int n = an + extra;
                        if (static_cast<int>((n == 3) || (u == 1 && n == 2)) == v) {
                            ++valid;
                            u_seen |= (1 << u);
                            v_seen |= (1 << v);
                            if (extra < un) nbr_zero = 1;
                            if (extra > 0) nbr_one = 1;
                        }
                    }
                    bool exp_conflict = (valid == 0);
                    if (exp_conflict != ((f & PF_CONFLICT) != 0)) return false;
                    if (!exp_conflict) {
                        if ((su == UNK && u_seen == 1) != ((f & PF_U_0) != 0)) return false;
                        if ((su == UNK && u_seen == 2) != ((f & PF_U_1) != 0)) return false;
                        if ((sv == UNK && v_seen == 1) != ((f & PF_V_0) != 0)) return false;
                        if ((sv == UNK && v_seen == 2) != ((f & PF_V_1) != 0)) return false;
                        if ((un > 0 && !nbr_one) != ((f & PF_NBRS_0) != 0)) return false;
                        if ((un > 0 && !nbr_zero) != ((f & PF_NBRS_1) != 0)) return false;
                    }
                    ++checked;
                }
            }
        }
    }
    std::cout << "[self-test] PASS: g_prop_flat verified 100% sound & arc-complete across all "
              << checked << " (u, v, alive_n, unk_n) states.\n";
    if (!gol_decomp::self_test_decomposer()) {
        std::cerr << "[self-test] FAIL: gol_decomp::self_test_decomposer() failed!\n";
        return false;
    }
    std::cout << "[self-test] PASS: gol_decomp exact behavioral decomposer verified across still lifes, "
              << "touching pseudo-still-lifes, Beacon, composite oscillators, and spaceships.\n";
    return true;
}

// ============================================================================
// PART A: Ultra-Fast Dedicated Still-Life Solver (Period 1)
// Uses 3-row CSR transition table + parallel 128-bit transfer-matrix DP +
// automatic shorter-axis transposition + parallel MSB-down enumeration.
// ============================================================================
struct StillLifeResult {
    u128 total_concrete = 0;
    size_t unique_symmetry = 0;
    PruneStats prune;
    std::vector<FoundCycle> cycles;
    double elapsed_ms = 0.0;
};

StillLifeResult solve_still_lifes(const Config& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const bool transposed = (cfg.height < cfg.width);
    const int W = transposed ? cfg.height : cfg.width;
    const int H = transposed ? cfg.width : cfg.height;
    const uint32_t R = 1u << W;
    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    const size_t num_pairs = static_cast<size_t>(R) * R;
    std::vector<uint32_t> row_offsets(num_pairs + 1, 0);
    std::vector<uint16_t> transitions;
    std::vector<uint8_t> can_end(num_pairs, 0);

    auto gen_valid_rnext = [&](uint32_t rp, uint32_t rc, std::vector<uint16_t>& out) {
        out.clear();
        auto dfs_col = [&](auto&& self, int c, uint32_t rn, int prev_rn_bit) -> void {
            if (c == W) {
                int col = W - 1;
                int n = ((rp >> col) & 1u) + prev_rn_bit + ((rn >> col) & 1u);
                if (col > 0) {
                    n += ((rp >> (col - 1)) & 1u) + ((rc >> (col - 1)) & 1u);
                }
                bool alive = ((rc >> col) & 1u) != 0;
                bool stays = (n == 3) || (alive && n == 2);
                if (stays != alive) return;
                if (((rp >> col) & 1u) && ((rc >> col) & 1u) && ((rn >> col) & 1u)) return;
                out.push_back(static_cast<uint16_t>(rn));
                return;
            }
            for (int b = 0; b <= 1; ++b) {
                if (c == 0) {
                    if ((rp & 1u) && (rc & 1u) && b) continue;
                    self(self, 1, static_cast<uint32_t>(b), 0);
                } else {
                    int col = c - 1;
                    int cur_rn_bit = (rn >> col) & 1u;
                    int n = ((rp >> col) & 1u) + prev_rn_bit + cur_rn_bit + b;
                    if (col > 0) n += ((rp >> (col - 1)) & 1u) + ((rc >> (col - 1)) & 1u);
                    n += ((rp >> c) & 1u) + ((rc >> c) & 1u);
                    bool alive = ((rc >> col) & 1u) != 0;
                    bool stays = (n == 3) || (alive && n == 2);
                    if (stays != alive) continue;
                    self(self, c + 1, rn | (static_cast<uint32_t>(b) << c), cur_rn_bit);
                }
            }
        };
        dfs_col(dfs_col, 0, 0u, 0);
    };

    // Build CSR transitions grouped by (rc, rp) so DP updates to dp_next[rc * R + rn]
    // are completely disjoint across rc — enabling lock-free multi-threaded DP!
    std::vector<std::vector<uint16_t>> per_pair(num_pairs);
    {
        std::atomic<uint32_t> next_rp{0};
        int nt = (W >= 7) ? num_threads : 1;
        std::vector<std::thread> ws;
        ws.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            ws.emplace_back([&]() {
                std::vector<uint16_t> local;
                local.reserve(64);
                while (true) {
                    uint32_t rp = next_rp.fetch_add(1, std::memory_order_relaxed);
                    if (rp >= R) break;
                    for (uint32_t rc = 0; rc < R; ++rc) {
                        gen_valid_rnext(rp, rc, local);
                        size_t idx = static_cast<size_t>(rc) * R + rp; // indexed by (rc, rp)!
                        if (!local.empty() && local[0] == 0 && !has_111(rc)) {
                            can_end[idx] = 1;
                        }
                        per_pair[idx] = local;
                    }
                }
            });
        }
        for (auto& th : ws) th.join();
    }

    size_t total_edges = 0;
    for (size_t i = 0; i < num_pairs; ++i) {
        row_offsets[i] = static_cast<uint32_t>(total_edges);
        total_edges += per_pair[i].size();
    }
    row_offsets[num_pairs] = static_cast<uint32_t>(total_edges);
    transitions.reserve(total_edges);
    for (size_t i = 0; i < num_pairs; ++i) {
        transitions.insert(transitions.end(), per_pair[i].begin(), per_pair[i].end());
    }
    per_pair.clear();
    per_pair.shrink_to_fit();

    // Exact parallel 128-bit transfer-matrix DP count of all non-empty W x H still lifes!
    // dp[rc * R + rp] = number of valid prefixes ending with (r_prev = rp, r_curr = rc).
    // Transition: dp[rc * R + rp] -> dp_next[rn * R + rc].
    // Wait: to keep writes disjoint per thread, partition by rc and accumulate into local
    // or transpose indexing! Even simpler: index dp[rp * R + rc] so writes dp_next[rc * R + rn]
    // are contiguous and disjoint across rc!
    std::vector<u128> dp(num_pairs, 0), dp_next(num_pairs, 0);
    for (uint32_t r0 = 0; r0 < R; ++r0) {
        if (has_111(r0)) continue;
        dp[static_cast<size_t>(r0) * R + 0] = 1; // (rc = r0, rp = 0)
    }

    const int dp_threads = (W >= 8) ? num_threads : 1;
    for (int row = 1; row < H; ++row) {
        if (dp_threads == 1) {
            std::fill(dp_next.begin(), dp_next.end(), static_cast<u128>(0));
            for (uint32_t rc = 0; rc < R; ++rc) {
                const size_t base = static_cast<size_t>(rc) * R;
                for (uint32_t rp = 0; rp < R; ++rp) {
                    const u128 ways = dp[base + rp];
                    if (!ways) continue;
                    const uint32_t b = row_offsets[base + rp];
                    const uint32_t e = row_offsets[base + rp + 1];
                    for (uint32_t k = b; k < e; ++k) {
                        dp_next[static_cast<size_t>(transitions[k]) * R + rc] += ways;
                    }
                }
            }
        } else {
            // Each thread owns a disjoint range of `rc`, accumulating into a small local
            // vector `out_col[rn]` and scattering `dp_next[rn * R + rc] = out_col[rn]`!
            // Notice `dp_next[rn * R + rc]` has a UNIQUE `rc` per thread -> 100% LOCK-FREE!
            std::atomic<uint32_t> next_rc{0};
            std::vector<std::thread> ws;
            ws.reserve(dp_threads);
            for (int t = 0; t < dp_threads; ++t) {
                ws.emplace_back([&]() {
                    std::vector<u128> acc(R, 0);
                    while (true) {
                        uint32_t rc = next_rc.fetch_add(1, std::memory_order_relaxed);
                        if (rc >= R) break;
                        std::fill(acc.begin(), acc.end(), static_cast<u128>(0));
                        const size_t base = static_cast<size_t>(rc) * R;
                        for (uint32_t rp = 0; rp < R; ++rp) {
                            const u128 ways = dp[base + rp];
                            if (!ways) continue;
                            const uint32_t b = row_offsets[base + rp];
                            const uint32_t e = row_offsets[base + rp + 1];
                            for (uint32_t k = b; k < e; ++k) {
                                acc[transitions[k]] += ways;
                            }
                        }
                        for (uint32_t rn = 0; rn < R; ++rn) {
                            dp_next[static_cast<size_t>(rn) * R + rc] = acc[rn];
                        }
                    }
                });
            }
            for (auto& th : ws) th.join();
        }
        dp.swap(dp_next);
    }

    u128 total_concrete = 0;
    for (size_t idx = 0; idx < num_pairs; ++idx) {
        if (can_end[idx]) total_concrete += dp[idx];
    }
    if (total_concrete > 0) total_concrete -= 1; // Exclude all-dead state 0

    StillLifeResult res;
    res.total_concrete = total_concrete;

    if (cfg.count_only) {
        res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    // Parallel enumeration of all still lifes (building MSB row down to LSB row).
    BoardOps ops(cfg.width, cfg.height);
    struct RootTask {
        uint32_t r_top;   // rows[H-1] (MSB)
        uint32_t r_next;  // rows[H-2]
    };
    std::vector<RootTask> roots;
    if (H >= 2) {
        for (uint32_t r_top = 0; r_top < R; ++r_top) {
            if (has_111(r_top)) continue;
            if (cfg.symmetry_dedup && !transposed && r_top > rev_bits(r_top, W)) continue;
            size_t idx = static_cast<size_t>(r_top) * R + 0;
            uint32_t b = row_offsets[idx], e = row_offsets[idx + 1];
            for (uint32_t k = b; k < e; ++k) {
                roots.push_back({r_top, transitions[k]});
            }
        }
    }

    std::atomic<size_t> next_root{0};
    std::vector<std::vector<BoardMask>> thread_masks(num_threads);
    const int nt = (roots.size() >= 4) ? num_threads : 1;
    std::vector<std::thread> workers;
    workers.reserve(nt);

    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            auto& out = thread_masks[t];
            uint32_t seq[32];
            auto dfs = [&](auto&& self, int depth) -> void {
                if (depth == H) {
                    size_t idx = static_cast<size_t>(seq[H - 1]) * R + seq[H - 2];
                    if (!can_end[idx]) return;
                    if (cfg.symmetry_dedup && !transposed) {
                        if (seq[0] > seq[H - 1] || seq[0] > rev_bits(seq[H - 1], W)) return;
                    }
                    BoardMask m;
                    for (int d = 0; d < H; ++d) {
                        int rr = H - 1 - d;
                        uint32_t rbits = seq[d];
                        for (int cc = 0; cc < W; ++cc) {
                            if ((rbits >> cc) & 1u) {
                                if (transposed) m.set(cc * cfg.width + rr);
                                else m.set(rr * cfg.width + cc);
                            }
                        }
                    }
                    if (m.is_zero()) return;
                    if (cfg.symmetry_dedup) {
                        for (int g = 1; g < ops.group_size; ++g) {
                            if (ops.apply_sym(m, g) < m) return;
                        }
                    }
                    out.push_back(m);
                    return;
                }
                size_t idx = static_cast<size_t>(seq[depth - 1]) * R + seq[depth - 2];
                uint32_t b = row_offsets[idx], e = row_offsets[idx + 1];
                for (uint32_t k = b; k < e; ++k) {
                    seq[depth] = transitions[k];
                    self(self, depth + 1);
                }
            };

            while (true) {
                size_t tid = next_root.fetch_add(1, std::memory_order_relaxed);
                if (tid >= roots.size()) break;
                seq[0] = roots[tid].r_top;
                seq[1] = roots[tid].r_next;
                dfs(dfs, 2);
            }
        });
    }
    for (auto& th : workers) th.join();

    std::unordered_set<BoardMask, BoardMaskHash> seen;
    for (const auto& vec : thread_masks) {
        for (const auto& m : vec) {
            if (!seen.insert(m).second) continue;
            FoundCycle fc;
            fc.cycle_rep = m;
            fc.phases.push_back(m);
            fc.period = 1;
            uint8_t pop = static_cast<uint8_t>(m.popcount());
            fc.min_pop = pop;
            fc.max_pop = pop;
            if (cfg.symmetry_dedup) {
                std::unordered_set<BoardMask, BoardMaskHash> orb;
                for (int g = 0; g < ops.group_size; ++g) orb.insert(ops.apply_sym(m, g));
                fc.placements = static_cast<uint32_t>(orb.size());
            } else {
                fc.placements = 1;
            }
            res.cycles.push_back(std::move(fc));
        }
    }

    std::sort(res.cycles.begin(), res.cycles.end(), [](const FoundCycle& a, const FoundCycle& b) {
        if (a.min_pop != b.min_pop) return a.min_pop < b.min_pop;
        return a.cycle_rep < b.cycle_rep;
    });

    res.unique_symmetry = res.cycles.size();
    res.prune = classify_and_prune_parallel(res.cycles, cfg, num_threads);

    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

// ============================================================================
// PART B: L1-Resident Arc-Consistent Constraint-Propagation Oscillator Solver
//
// Key optimizations:
//   1. Packed 1-byte counts[u] = (alive_n << 4) | unk_n (1 add/sub per nbr!)
//   2. Merged 1-byte qstate[u] (0=active, 1=queued, 2=inactive corner halo)
//   3. uint16_t topology tables (< 10 KB total working set -> 100% L1d!)
//   4. Full D4 x Z_P (square) / D2 x Z_P (rect) Lex-Leader Symmetry Propagator
//      with bidirectional unit propagation (forces DEAD borders & ALIVE leads)
//      and O(1) incremental sym_pos trail
//   5. Immediate strict-period divisor conflict detection
//   6. Uncapped BFS frontier + dynamic lock-free-hinted work stealing
// ============================================================================
struct SymTrailEntry {
    uint8_t sym_id;
    uint16_t old_pos;
};

struct PropEngine {
    int W = 0, H = 0, N = 0, P = 0;
    int DX = 0, DY = 0;
    int PW = 0, PH = 0;
    int slice_size = 0;
    int total_cells = 0;       // slice_size * P + 1 (last slot is const_dead_id)
    uint16_t const_dead_id = 0;
    bool col_major_scan = false;
    bool anchor_strip1 = false; // If true, strip 1 must have >= 1 ALIVE cell in some phase
    bool has_forced_sym = false;
    ForcedSym forced_sym = ForcedSym::None;
    bool root_ok = true;
    int strip_len = 0;
    int num_strips = 0;
    int num_syms = 0;
    uint64_t init_sym_mask = 0;
    uint64_t divisor_sym_mask = 0; // Pure temporal shifts (g=0, t=d) for maximal divisors d|P

    // Co-moving frame offsets ox[0..P], oy[0..P] and per-step deltas step_dc/step_dr[0..P-1]
    std::vector<int> ox, oy, step_dc, step_dr;

    // Compact L1-resident mutable state
    std::vector<uint8_t> val;
    std::vector<uint8_t> counts;   // (alive_n << 4) | unk_n
    std::vector<uint8_t> qstate;   // 0 = active idle, 1 = queued, 2 = inactive corner/const
    std::array<uint16_t, MAX_SYMS> sym_pos{};

    // Compact L1-resident static topology (uint16_t)
    std::vector<uint16_t> next_id;
    std::vector<uint16_t> prev_id;
    std::vector<uint16_t> nbrs;    // 8 * total_cells, packed valid neighbors at [id*8 .. id*8+deg-1]
    std::vector<uint8_t> deg;      // 8 for every interior cell; <= 3 for halo edge cells

    // Forced-symmetry equivalence partners (populated only when forced_sym != None)
    std::vector<uint16_t> sym_equiv;     // 8 * total_cells: distinct other interior IDs forced equal to id
    std::vector<uint8_t> sym_equiv_deg;  // number of partners (0..7)
    std::vector<uint16_t> equiv_rep;     // canonical representative ID of each cell's forced-sym orbit

    // Strip layout for exact in-search detached-prefix & non-empty border pruning
    std::vector<int> strip_end_idx;      // strip_end_idx[s] = first dec_vars index after strip s
    std::vector<uint16_t> strip_cells;   // strip_cells[(s * P + t) * strip_len + j] = cell ID

    // Trails & power-of-2 circular propagation queue
    std::vector<uint16_t> trail;
    int trail_top = 0;
    std::vector<SymTrailEntry> sym_trail;
    int sym_trail_top = 0;
    std::vector<uint16_t> queue;
    int q_mask = 0;

    // Ordered decision cells (phase 0) and variables (all P phases)
    std::vector<uint16_t> dec_cells;
    std::vector<uint16_t> dec_vars;
    // sym_cells[s * N + j] = cell ID of bit j under symmetry s = (g, t)
    std::vector<uint16_t> sym_cells;
    std::vector<int> max_divisors;

    void init(int w, int h, int p, int dx = 0, int dy = 0, bool allow_strip1_anchor = false,
              int scan_override = 0, ForcedSym fsym = ForcedSym::None) {
        W = w;
        H = h;
        N = w * h;
        P = p;
        DX = dx;
        DY = dy;
        PW = w + 2;
        PH = h + 2;
        slice_size = PW * PH;
        const_dead_id = static_cast<uint16_t>(slice_size * P);
        total_cells = slice_size * P + 1;
        forced_sym = fsym;
        has_forced_sym = (fsym != ForcedSym::None);
        root_ok = true;

        // Validate forced symmetry compatibility with (W, H, P, DX, DY)
        if ((fsym == ForcedSym::Diag || fsym == ForcedSym::C4 || fsym == ForcedSym::D4 || fsym == ForcedSym::Rot90) && W != H) {
            root_ok = false;
        }
        if (fsym == ForcedSym::GlideY && (P % 2 != 0 || DY != 0 || DX % 2 != 0)) {
            root_ok = false;
        }
        if (fsym == ForcedSym::Rot90 && (P % 4 != 0 || DX != 0 || DY != 0)) {
            root_ok = false;
        }
        if (fsym == ForcedSym::MirrorY && DY != 0) root_ok = false;
        if (fsym == ForcedSym::MirrorX && DX != 0) root_ok = false;
        if (fsym == ForcedSym::MirrorXY && (DX != 0 || DY != 0)) root_ok = false;
        if (fsym == ForcedSym::Diag && DX != DY) root_ok = false;
        if ((fsym == ForcedSym::C2 || fsym == ForcedSym::C4 || fsym == ForcedSym::D4) && (DX != 0 || DY != 0)) {
            root_ok = false;
        }

        // Choose scan axis:
        //   - Oscillators: shorter axis min(W, H) to minimize treewidth.
        //   - Spaceships: perpendicular to travel (front-to-back!), or shorter axis if much narrower.
        if (scan_override == 1) col_major_scan = false;
        else if (scan_override == 2) col_major_scan = true;
        else if (dx != 0 || dy != 0) {
            if (std::abs(dx) > std::abs(dy)) col_major_scan = true;
            else if (std::abs(dy) > std::abs(dx)) col_major_scan = false;
            else col_major_scan = (h < w);
        } else {
            col_major_scan = (h < w);
        }

        strip_len = col_major_scan ? h : w;
        num_strips = col_major_scan ? w : h;

        // Build smooth co-moving frame offsets ox[t], oy[t] (|step_dc| <= 1, |step_dr| <= 1 when |dx|,|dy| <= P)
        ox.assign(P + 1, 0);
        oy.assign(P + 1, 0);
        step_dc.assign(P, 0);
        step_dr.assign(P, 0);
        for (int t = 0; t <= P; ++t) {
            ox[t] = floor_div(t * dx, P);
            oy[t] = floor_div(t * dy, P);
        }
        for (int t = 0; t < P; ++t) {
            step_dc[t] = ox[t + 1] - ox[t];
            step_dr[t] = oy[t + 1] - oy[t];
            if (std::abs(step_dc[t]) > 1 || std::abs(step_dr[t]) > 1) {
                root_ok = false; // Exceeds speed of light c!
            }
        }

        val.assign(total_cells, UNK);
        counts.assign(total_cells, 0);
        qstate.assign(total_cells, 2);
        next_id.assign(total_cells, const_dead_id);
        prev_id.assign(total_cells, const_dead_id);
        nbrs.assign(total_cells * 8, 0);
        deg.assign(total_cells, 0);

        val[const_dead_id] = DEAD;
        qstate[const_dead_id] = 2;

        trail.assign(total_cells + 8, 0);
        trail_top = 0;
        sym_trail.assign(MAX_SYMS * (N + 2) + 16, {0, 0});
        sym_trail_top = 0;
        int q_cap = 1;
        while (q_cap <= total_cells) q_cap <<= 1;
        queue.assign(q_cap, 0);
        q_mask = q_cap - 1;

        auto cid = [&](int r, int c, int t) -> uint16_t {
            return static_cast<uint16_t>(t * slice_size + r * PW + c);
        };
        auto is_interior_rc = [&](int r, int c) { return r >= 1 && r <= H && c >= 1 && c <= W; };

        if (!root_ok) return;

        for (int t = 0; t < P; ++t) {
            const int tn = (t + 1) % P;
            const int tp = (t + P - 1) % P;
            const int dr_fwd = step_dr[t];
            const int dc_fwd = step_dc[t];
            const int dr_bwd = step_dr[tp];
            const int dc_bwd = step_dc[tp];

            for (int r = 0; r < PH; ++r) {
                for (int c = 0; c < PW; ++c) {
                    const uint16_t id = cid(r, c, t);
                    const int nr = r - dr_fwd;
                    const int nc = c - dc_fwd;
                    if (is_interior_rc(nr, nc)) {
                        next_id[id] = cid(nr, nc, tn);
                    } else {
                        next_id[id] = const_dead_id;
                    }

                    const int pr = r + dr_bwd;
                    const int pc = c + dc_bwd;
                    if (pr >= 0 && pr < PH && pc >= 0 && pc < PW) {
                        prev_id[id] = cid(pr, pc, tp);
                    } else {
                        prev_id[id] = const_dead_id;
                    }

                    const bool is_halo = !is_interior_rc(r, c);
                    const bool is_corner = (r == 0 || r == PH - 1) && (c == 0 || c == PW - 1);
                    if (is_halo) val[id] = DEAD;
                    // Active if non-corner OR if a shifted transition maps this corner into the interior!
                    qstate[id] = (!is_corner || next_id[id] != const_dead_id) ? 0 : 2;

                    uint8_t d = 0;
                    uint8_t int_unk = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            int rr = r + dr, cc = c + dc;
                            if (rr >= 0 && rr < PH && cc >= 0 && cc < PW) {
                                nbrs[id * 8 + d++] = cid(rr, cc, t);
                                if (is_interior_rc(rr, cc)) ++int_unk;
                            }
                        }
                    }
                    deg[id] = d;
                    counts[id] = int_unk; // alive_n = 0, unk_n = int_unk
                }
            }
        }

        // Build forced-symmetry equivalence classes before ordering dec_vars
        equiv_rep.resize(total_cells);
        std::iota(equiv_rep.begin(), equiv_rep.end(), static_cast<uint16_t>(0));
        sym_equiv_deg.assign(total_cells, 0);
        if (has_forced_sym) {
            sym_equiv.assign(total_cells * 8, 0);
            std::vector<uint16_t> uf(total_cells);
            std::iota(uf.begin(), uf.end(), static_cast<uint16_t>(0));
            auto uf_find = [&](uint16_t x) {
                while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
                return x;
            };
            auto uf_unite = [&](uint16_t a, uint16_t b) {
                a = uf_find(a); b = uf_find(b);
                if (a != b) { if (a < b) uf[b] = a; else uf[a] = b; }
            };
            for (int t = 0; t < P; ++t) {
                for (int r = 1; r <= H; ++r) {
                    for (int c = 1; c <= W; ++c) {
                        uint16_t u = cid(r, c, t);
                        int r0 = r - 1, c0 = c - 1;
                        switch (fsym) {
                            case ForcedSym::MirrorY:
                                uf_unite(u, cid(H - r0, c, t));
                                break;
                            case ForcedSym::MirrorX:
                                uf_unite(u, cid(r, W - c0, t));
                                break;
                            case ForcedSym::MirrorXY:
                                uf_unite(u, cid(H - r0, c, t));
                                uf_unite(u, cid(r, W - c0, t));
                                break;
                            case ForcedSym::Diag:
                                uf_unite(u, cid(c0 + 1, r0 + 1, t));
                                break;
                            case ForcedSym::C2:
                                uf_unite(u, cid(H - r0, W - c0, t));
                                break;
                            case ForcedSym::C4:
                                uf_unite(u, cid(c0 + 1, W - r0, t));
                                break;
                            case ForcedSym::D4:
                                uf_unite(u, cid(c0 + 1, W - r0, t));
                                uf_unite(u, cid(H - r0, c, t));
                                break;
                            case ForcedSym::GlideY:
                                uf_unite(u, cid(H - r0, c, (t + P / 2) % P));
                                break;
                            case ForcedSym::Rot90:
                                uf_unite(u, cid(c0 + 1, W - r0, (t + P / 4) % P));
                                break;
                            case ForcedSym::None:
                                break;
                        }
                    }
                }
            }
            std::unordered_map<uint16_t, std::vector<uint16_t>> orbits;
            for (int t = 0; t < P; ++t) {
                for (int r = 1; r <= H; ++r) {
                    for (int c = 1; c <= W; ++c) {
                        uint16_t u = cid(r, c, t);
                        uint16_t rep = uf_find(u);
                        equiv_rep[u] = rep;
                        orbits[rep].push_back(u);
                    }
                }
            }
            for (const auto& [rep, members] : orbits) {
                if (members.size() <= 1) continue;
                for (uint16_t u : members) {
                    uint8_t d = 0;
                    for (uint16_t v : members) {
                        if (v != u && d < 8) sym_equiv[u * 8 + d++] = v;
                    }
                    sym_equiv_deg[u] = d;
                }
            }
        }

        // Decision order: for spaceships, ALWAYS scan FRONT-TO-BACK along travel direction!
        // (Advancing into empty space at the leading edge is exponentially more constrained than the tail.)
        struct RC { int r, c; };
        std::vector<RC> dec_rc;
        dec_rc.reserve(N);
        dec_cells.clear();
        dec_cells.reserve(N);
        dec_vars.clear();
        dec_vars.reserve(N * P);

        strip_end_idx.assign(num_strips, 0);
        strip_cells.assign(num_strips * P * strip_len, 0);
        std::vector<uint8_t> rep_added(total_cells, 0);

        const bool rev_c = (dx > 0);
        const bool rev_r = (dy > 0);

        if (col_major_scan) {
            for (int ci = 0; ci < W; ++ci) {
                int c = rev_c ? (W - ci) : (ci + 1);
                for (int ri = 0; ri < H; ++ri) {
                    int r = rev_r ? (H - ri) : (ri + 1);
                    dec_rc.push_back({r, c});
                    dec_cells.push_back(cid(r, c, 0));
                    for (int t = 0; t < P; ++t) {
                        uint16_t u = cid(r, c, t);
                        strip_cells[(ci * P + t) * strip_len + ri] = u;
                        uint16_t rep = equiv_rep[u];
                        if (!has_forced_sym || !rep_added[rep]) {
                            rep_added[rep] = 1;
                            dec_vars.push_back(u);
                        }
                    }
                }
                strip_end_idx[ci] = static_cast<int>(dec_vars.size());
            }
        } else {
            for (int ri = 0; ri < H; ++ri) {
                int r = rev_r ? (H - ri) : (ri + 1);
                for (int ci = 0; ci < W; ++ci) {
                    int c = rev_c ? (W - ci) : (ci + 1);
                    dec_rc.push_back({r, c});
                    dec_cells.push_back(cid(r, c, 0));
                    for (int t = 0; t < P; ++t) {
                        uint16_t u = cid(r, c, t);
                        strip_cells[(ri * P + t) * strip_len + ci] = u;
                        uint16_t rep = equiv_rep[u];
                        if (!has_forced_sym || !rep_added[rep]) {
                            rep_added[rep] = 1;
                            dec_vars.push_back(u);
                        }
                    }
                }
                strip_end_idx[ri] = static_cast<int>(dec_vars.size());
            }
        }

        // Maximal proper divisors of P that ALSO divide (dx, dy) cleanly
        max_divisors.clear();
        int tmp = P;
        for (int q = 2; q <= tmp; ++q) {
            if (tmp % q == 0) {
                int d = P / q;
                int k = P / d; // == q
                if (dx % k == 0 && dy % k == 0) {
                    max_divisors.push_back(d);
                }
                while (tmp % q == 0) tmp /= q;
            }
        }

        // Exact stabilizer symmetry group for (W, H, P, dx, dy):
        //   - Spatial g in D4 (square) or D2 (rect) that preserves (dx, dy)
        //   - Temporal shift dt in 0..P-1 that preserves the co-moving step schedule (step_dc, step_dr)
        const bool square = (W == H);
        const int group_size = square ? 8 : 4;
        std::vector<int> valid_g;
        bool sym_flips_strip1 = false;
        for (int g = 0; g < group_size; ++g) {
            int ndx = dx, ndy = dy;
            if (square && (g & 4)) std::swap(ndx, ndy);
            if (g & 1) ndx = -ndx;
            if (g & 2) ndy = -ndy;
            if (ndx == dx && ndy == dy) {
                valid_g.push_back(g);
                if (g != 0) {
                    if (square && (g & 4)) sym_flips_strip1 = true;
                    if (col_major_scan && (g & 1)) sym_flips_strip1 = true;
                    if (!col_major_scan && (g & 2)) sym_flips_strip1 = true;
                }
            }
        }

        // Safe strip-1 translation anchoring for spaceships when NO stabilizer symmetry moves strip 1!
        anchor_strip1 = allow_strip1_anchor && (dx != 0 || dy != 0) && !sym_flips_strip1;

        std::vector<int> valid_dt;
        for (int dt = 0; dt < P; ++dt) {
            bool ok = true;
            for (int k = 0; k < P; ++k) {
                if (step_dc[(k + dt) % P] != step_dc[k] || step_dr[(k + dt) % P] != step_dr[k]) {
                    ok = false;
                    break;
                }
            }
            if (ok) valid_dt.push_back(dt);
        }

        auto apply_g_dt_id = [&](uint16_t u, int g, int dt) -> uint16_t {
            int t = u / slice_size;
            int rem = u % slice_size;
            int r0 = (rem / PW) - 1;
            int c0 = (rem % PW) - 1;
            if (square && (g & 4)) std::swap(r0, c0);
            if (g & 1) c0 = W - 1 - c0;
            if (g & 2) r0 = H - 1 - r0;
            return cid(r0 + 1, c0 + 1, (t + dt) % P);
        };

        // Keep only symmetries (g, dt) that NORMALIZE the forced symmetry subgroup (mapping
        // every K-symmetric pattern to another K-symmetric pattern!).
        auto normalizes_forced = [&](int g, int dt) -> bool {
            if (!has_forced_sym) return true;
            for (int t = 0; t < P; ++t) {
                for (int r = 1; r <= H; ++r) {
                    for (int c = 1; c <= W; ++c) {
                        uint16_t u = cid(r, c, t);
                        uint8_t d = sym_equiv_deg[u];
                        if (d == 0) continue;
                        uint16_t su_rep = equiv_rep[apply_g_dt_id(u, g, dt)];
                        for (uint8_t k = 0; k < d; ++k) {
                            uint16_t sv_rep = equiv_rep[apply_g_dt_id(sym_equiv[u * 8 + k], g, dt)];
                            if (sv_rep != su_rep) return false;
                        }
                    }
                }
            }
            return true;
        };

        std::vector<std::pair<int, int>> syms;
        for (int dt : valid_dt) {
            if (dt > 0 && normalizes_forced(0, dt)) syms.push_back({0, dt});
        }
        for (int g : valid_g) {
            if (g == 0) continue;
            for (int dt : valid_dt) {
                if (normalizes_forced(g, dt)) syms.push_back({g, dt});
            }
        }
        if (static_cast<int>(syms.size()) > MAX_SYMS) syms.resize(MAX_SYMS);

        num_syms = static_cast<int>(syms.size());
        init_sym_mask = (num_syms == 64) ? ~0ULL : ((1ULL << num_syms) - 1ULL);
        divisor_sym_mask = 0;
        sym_pos.fill(0);
        sym_cells.assign(num_syms * N, 0);

        for (int s = 0; s < num_syms; ++s) {
            const int g = syms[s].first;
            const int t = syms[s].second;
            if (g == 0) {
                for (int d : max_divisors) {
                    if (t == d) divisor_sym_mask |= (1ULL << s);
                }
            }
            for (int j = 0; j < N; ++j) {
                int r0 = dec_rc[j].r - 1;
                int c0 = dec_rc[j].c - 1;
                if (square && (g & 4)) std::swap(r0, c0);
                if (g & 1) c0 = W - 1 - c0;
                if (g & 2) r0 = H - 1 - r0;
                sym_cells[s * N + j] = cid(r0 + 1, c0 + 1, t);
            }
        }

        // Initial root arc-consistency propagation for shifted spaceship borders:
        // Any halo cell (e.g. corner with unk_n<=2) mapping into an interior cell forces it DEAD!
        if (dx != 0 || dy != 0) {
            int q_head = 0, q_tail = 0;
            for (int id = 0; id < slice_size * P; ++id) {
                if (val[id] == DEAD && next_id[id] != const_dead_id && qstate[id] == 0) {
                    qstate[id] = 1;
                    queue[q_tail++ & q_mask] = static_cast<uint16_t>(id);
                }
            }
            while (q_head != q_tail) {
                const uint16_t u = queue[q_head++ & q_mask];
                qstate[u] = 0;
                const uint16_t v = next_id[u];
                const uint8_t f = g_prop_flat[(val[u] << 10) | (val[v] << 8) | counts[u]];
                if (f == PF_NONE) continue;
                if (f & PF_CONFLICT) {
                    clear_queue(q_head, q_tail);
                    root_ok = false;
                    break;
                }
                bool ok = true;
                if (f & PF_U_0) ok = assign_one(u, DEAD, q_tail);
                else if (f & PF_U_1) ok = assign_one(u, ALIVE, q_tail);
                if (ok && (f & PF_V_0)) ok = assign_one(v, DEAD, q_tail);
                else if (ok && (f & PF_V_1)) ok = assign_one(v, ALIVE, q_tail);
                if (ok && (f & (PF_NBRS_0 | PF_NBRS_1))) {
                    const uint8_t nv = (f & PF_NBRS_1) ? ALIVE : DEAD;
                    const uint16_t* nb_ptr = &nbrs[u * 8];
                    const int d = deg[u];
                    for (int k = 0; k < d; ++k) {
                        const uint16_t nb = nb_ptr[k];
                        if (val[nb] == UNK && !assign_one(nb, nv, q_tail)) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) {
                    clear_queue(q_head, q_tail);
                    root_ok = false;
                    break;
                }
            }
            // Root deductions are permanent across the entire search tree
            trail_top = 0;
            sym_trail_top = 0;
        }
    }

    inline bool strip_all_dead(int s) const {
        const uint16_t* ptr = &strip_cells[s * P * strip_len];
        const int total = P * strip_len;
        for (int i = 0; i < total; ++i) {
            if (val[ptr[i]] != DEAD) return false;
        }
        return true;
    }

    inline bool strip_no_111(int s) const {
        if (strip_len < 3) return true;
        for (int t = 0; t < P; ++t) {
            const uint16_t* row = &strip_cells[(s * P + t) * strip_len];
            int run = 0;
            for (int j = 0; j < strip_len; ++j) {
                if (val[row[j]] != DEAD) {
                    if (++run >= 3) return false;
                } else {
                    run = 0;
                }
            }
        }
        return true;
    }

    inline bool strip1_all_dead() const {
        return strip_all_dead(0);
    }

    // Exact in-search pruning for stationary oscillators when pruning smaller boards & composites:
    //   1. Strip 0 must contain >= 1 ALIVE cell in some phase (otherwise fits on strictly smaller board!).
    //   2. Once strips 0..k are decided, if strip s = k-1 is all-DEAD across all phases AND
    //      (either strip s+1 is all-DEAD [distance >= 3 moat], OR neither s-1 nor s+1 has 111
    //      [neither half can birth into s]), then strips 0..s-1 and s+1..end are 100% behaviorally
    //      independent -> guaranteed composite or strictly smaller board -> PRUNE!
    inline bool should_prune_stationary_prefix(int idx) const {
        if (idx >= strip_end_idx[0] && strip_all_dead(0)) return true;
        for (int s = 1; s + 1 < num_strips; ++s) {
            if (idx < strip_end_idx[s + 1]) break;
            if (strip_all_dead(s)) {
                if (strip_all_dead(s + 1) || (strip_no_111(s - 1) && strip_no_111(s + 1))) {
                    return true;
                }
            }
        }
        return false;
    }

    inline void enqueue(uint16_t id, int& q_tail) {
        if (qstate[id] == 0) {
            qstate[id] = 1;
            queue[q_tail++ & q_mask] = id;
        }
    }

    inline bool assign_single_cell(uint16_t id, uint8_t new_val, int& q_tail) {
        const uint8_t cur = val[id];
        if (cur != UNK) return cur == new_val;
        val[id] = new_val;
        trail[trail_top++] = id;
        enqueue(id, q_tail);
        enqueue(prev_id[id], q_tail);
        const uint8_t delta = static_cast<uint8_t>((new_val << 4) - 1);
        const uint16_t* nb_ptr = &nbrs[id * 8];
        for (int k = 0; k < 8; ++k) {
            const uint16_t nb = nb_ptr[k];
            counts[nb] += delta;
            if (qstate[nb] == 0) {
                qstate[nb] = 1;
                queue[q_tail++ & q_mask] = nb;
            }
        }
        return true;
    }

    // id is ALWAYS an interior cell -> deg[id] == 8 unconditionally!
    inline bool assign_one(uint16_t id, uint8_t new_val, int& q_tail) {
        if (!assign_single_cell(id, new_val, q_tail)) return false;
        if (__builtin_expect(has_forced_sym, 0)) {
            const uint8_t ed = sym_equiv_deg[id];
            if (ed > 0) {
                const uint16_t* ep = &sym_equiv[id * 8];
                for (uint8_t k = 0; k < ed; ++k) {
                    if (!assign_single_cell(ep[k], new_val, q_tail)) return false;
                }
            }
        }
        return true;
    }

    inline void undo_to(int saved_top, int saved_sym_top) {
        while (trail_top > saved_top) {
            const uint16_t id = trail[--trail_top];
            const uint8_t delta = static_cast<uint8_t>((val[id] << 4) - 1);
            val[id] = UNK;
            const uint16_t* nb_ptr = &nbrs[id * 8];
            for (int k = 0; k < 8; ++k) {
                counts[nb_ptr[k]] -= delta;
            }
        }
        while (sym_trail_top > saved_sym_top) {
            const auto e = sym_trail[--sym_trail_top];
            sym_pos[e.sym_id] = e.old_pos;
        }
    }

    inline void clear_queue(int q_head, int q_tail) {
        while (q_head != q_tail) {
            qstate[queue[q_head++ & q_mask]] = 0;
        }
    }

    // Combined Life arc-consistency + full D4 x Z_P lex-leader symmetry fixpoint!
    bool assign_and_propagate(uint16_t root_id, uint8_t root_val,
                              int saved_top, int saved_sym_top,
                              uint64_t& active_mask, bool strict_period) {
        int q_head = 0, q_tail = 0;
        if (!assign_one(root_id, root_val, q_tail)) {
            clear_queue(q_head, q_tail);
            undo_to(saved_top, saved_sym_top);
            return false;
        }

        while (true) {
            // 1. Exhaust Life propagation queue
            while (q_head != q_tail) {
                const uint16_t u = queue[q_head++ & q_mask];
                qstate[u] = 0;
                const uint16_t v = next_id[u];
                const uint8_t f = g_prop_flat[(val[u] << 10) | (val[v] << 8) | counts[u]];
                if (f == PF_NONE) continue;
                if (f & PF_CONFLICT) {
                    clear_queue(q_head, q_tail);
                    undo_to(saved_top, saved_sym_top);
                    return false;
                }
                bool ok = true;
                if (f & PF_U_0) ok = assign_one(u, DEAD, q_tail);
                else if (f & PF_U_1) ok = assign_one(u, ALIVE, q_tail);
                if (ok && (f & PF_V_0)) ok = assign_one(v, DEAD, q_tail);
                else if (ok && (f & PF_V_1)) ok = assign_one(v, ALIVE, q_tail);
                if (ok && (f & (PF_NBRS_0 | PF_NBRS_1))) {
                    const uint8_t nv = (f & PF_NBRS_1) ? ALIVE : DEAD;
                    const uint16_t* nb_ptr = &nbrs[u * 8];
                    const int d = deg[u];
                    for (int k = 0; k < d; ++k) {
                        const uint16_t nb = nb_ptr[k];
                        if (val[nb] == UNK) {
                            if (!assign_one(nb, nv, q_tail)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if (!ok) {
                    clear_queue(q_head, q_tail);
                    undo_to(saved_top, saved_sym_top);
                    return false;
                }
            }

            // 2. Full D4 x Z_P (or D2 x Z_P) lex-leader symmetry propagation
            if (active_mask == 0) return true;
            bool pushed_any = false;
            uint64_t m = active_mask;
            while (m) {
                const int s = std::countr_zero(m);
                m &= m - 1;
                uint16_t pos = sym_pos[s];
                const uint16_t start_pos = pos;
                const uint16_t* sc = &sym_cells[s * N];
                bool conflict = false;

                while (pos < N) {
                    const uint16_t c0 = dec_cells[pos];
                    const uint16_t cs = sc[pos];
                    const uint8_t v0 = val[c0];
                    const uint8_t vs = val[cs];
                    if (v0 == vs) {
                        if (v0 == UNK) break;
                        ++pos;
                    } else if (v0 == ALIVE) {
                        if (vs == DEAD) {
                            active_mask &= ~(1ULL << s);
                            break;
                        }
                        break; // v0 == ALIVE, vs == UNK
                    } else if (v0 == DEAD) {
                        if (vs == ALIVE) {
                            conflict = true;
                            break;
                        }
                        // v0 == DEAD, vs == UNK -> force vs = DEAD!
                        if (!assign_one(cs, DEAD, q_tail)) {
                            conflict = true;
                            break;
                        }
                        pushed_any = true;
                        ++pos;
                    } else {
                        // v0 == UNK
                        if (vs == ALIVE) {
                            // vs == ALIVE, v0 == UNK -> force v0 = ALIVE!
                            if (!assign_one(c0, ALIVE, q_tail)) {
                                conflict = true;
                                break;
                            }
                            pushed_any = true;
                            ++pos;
                        } else {
                            break; // v0 == UNK, vs == DEAD
                        }
                    }
                }

                // Early strict-period conflict: if S_0 == S_d across all N cells, prune!
                if (!conflict && strict_period && pos == N && ((divisor_sym_mask >> s) & 1ULL)) {
                    conflict = true;
                }

                if (conflict) {
                    clear_queue(q_head, q_tail);
                    undo_to(saved_top, saved_sym_top);
                    return false;
                }

                if (pos != start_pos) {
                    sym_trail[sym_trail_top++] = {static_cast<uint8_t>(s), start_pos};
                    sym_pos[s] = pos;
                }
            }
            if (!pushed_any) return true;
        }
    }

    BoardMask extract_phase(int t) const {
        BoardMask m;
        int off = t * slice_size;
        for (int r = 0; r < H; ++r) {
            int row_off = off + (r + 1) * PW + 1;
            for (int c = 0; c < W; ++c) {
                if (val[row_off + c] == ALIVE) m.set(r * W + c);
            }
        }
        return m;
    }

    bool is_strict_period() const {
        for (int d : max_divisors) {
            bool same = true;
            for (int r = 1; r <= H && same; ++r) {
                for (int c = 1; c <= W; ++c) {
                    if (val[r * PW + c] != val[d * slice_size + r * PW + c]) {
                        same = false;
                        break;
                    }
                }
            }
            if (same) return false;
        }
        return true;
    }
};

struct OscSearchResult {
    size_t unique_concrete = 0;
    size_t unique_symmetry = 0;
    PruneStats prune;
    uint64_t nodes_visited = 0;
    double elapsed_ms = 0.0;
    std::vector<FoundCycle> cycles;
};

OscSearchResult solve_oscillators(const Config& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    init_prop_table();

    const int W = cfg.width;
    const int H = cfg.height;
    const int P = cfg.period;
    const int DX = cfg.dx;
    const int DY = cfg.dy;
    const bool is_ship = cfg.is_spaceship();
    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    PropEngine root;
    root.init(W, H, P, DX, DY, cfg.symmetry_dedup, cfg.scan_override, cfg.forced_sym);
    if (!root.root_ok) {
        OscSearchResult empty;
        empty.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return empty;
    }

    struct Subtree {
        int next_idx;
        uint64_t active_mask;
        std::array<uint16_t, MAX_SYMS> sym_pos;
        std::vector<uint8_t> val;
        std::vector<uint8_t> counts;
    };

    // Step 1: Uncapped BFS frontier expansion to generate rich initial work pool
    std::vector<Subtree> frontier;
    std::vector<BoardMask> early_hits;
    const size_t target_frontier = static_cast<size_t>(num_threads) * 16;
    const int total_vars = static_cast<int>(root.dec_vars.size());
    const int strip1_end = root.strip_end_idx.empty() ? 0 : root.strip_end_idx[0];
    const bool anchor_s1 = root.anchor_strip1;
    const bool prune_prefix = cfg.prune_smaller && !is_ship;

    frontier.push_back({0, root.init_sym_mask, root.sym_pos, root.val, root.counts});
    std::vector<Subtree> next_frontier;

    PropEngine bfs_eng;
    bfs_eng.init(W, H, P, DX, DY, cfg.symmetry_dedup, cfg.scan_override, cfg.forced_sym);

    while (!frontier.empty() && frontier.size() < target_frontier) {
        next_frontier.clear();
        bool split_any = false;
        for (auto& st : frontier) {
            bfs_eng.val = st.val;
            bfs_eng.counts = st.counts;
            bfs_eng.sym_pos = st.sym_pos;
            bfs_eng.trail_top = 0;
            bfs_eng.sym_trail_top = 0;

            int idx = st.next_idx;
            while (idx < total_vars && bfs_eng.val[bfs_eng.dec_vars[idx]] != UNK) ++idx;
            if (anchor_s1 && idx >= strip1_end && bfs_eng.strip1_all_dead()) continue;
            if (prune_prefix && bfs_eng.should_prune_stationary_prefix(idx)) continue;
            if (idx >= total_vars) {
                if (!cfg.strict_period || bfs_eng.is_strict_period()) {
                    BoardMask p0 = bfs_eng.extract_phase(0);
                    if (!p0.is_zero()) early_hits.push_back(p0);
                }
                continue;
            }

            split_any = true;
            const uint16_t var_id = bfs_eng.dec_vars[idx];
            for (uint8_t b = 0; b <= 1; ++b) {
                uint64_t am = st.active_mask;
                if (bfs_eng.assign_and_propagate(var_id, b, 0, 0, am, cfg.strict_period)) {
                    int nidx = idx + 1;
                    while (nidx < total_vars && bfs_eng.val[bfs_eng.dec_vars[nidx]] != UNK) ++nidx;
                    bool bad = (anchor_s1 && nidx >= strip1_end && bfs_eng.strip1_all_dead()) ||
                               (prune_prefix && bfs_eng.should_prune_stationary_prefix(nidx));
                    if (!bad) {
                        if (nidx >= total_vars) {
                            if (!cfg.strict_period || bfs_eng.is_strict_period()) {
                                BoardMask p0 = bfs_eng.extract_phase(0);
                                if (!p0.is_zero()) early_hits.push_back(p0);
                            }
                        } else {
                            next_frontier.push_back({nidx, am, bfs_eng.sym_pos, bfs_eng.val, bfs_eng.counts});
                        }
                    }
                    bfs_eng.undo_to(0, 0);
                }
            }
        }
        frontier.swap(next_frontier);
        if (!split_any) break;
    }

    // Step 2: Parallel DFS with Dynamic Work-Stealing Donation (zero straggler tail!)
    std::mutex work_mu;
    std::condition_variable work_cv;
    std::vector<Subtree> work_stack = std::move(frontier);
    int busy_workers = 0;
    bool done_all = false;
    std::atomic<int> idle_workers{0};
    std::atomic<uint64_t> total_nodes{0};
    std::vector<std::vector<BoardMask>> thread_hits(num_threads);

    const int nt = (work_stack.size() >= 2) ? num_threads : 1;
    const int donate_limit = std::max(0, total_vars - std::max(1, strip1_end));
    std::vector<std::thread> workers;
    workers.reserve(nt);

    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            PropEngine eng;
            eng.init(W, H, P, DX, DY, cfg.symmetry_dedup, cfg.scan_override, cfg.forced_sym);
            auto& hits = thread_hits[t];
            uint64_t local_nodes = 0;

            auto dfs = [&](auto&& self, int idx, uint64_t active_mask) -> void {
                ++local_nodes;
                while (idx < total_vars && eng.val[eng.dec_vars[idx]] != UNK) ++idx;
                if (anchor_s1 && idx >= strip1_end && eng.strip1_all_dead()) return;
                if (prune_prefix && eng.should_prune_stationary_prefix(idx)) return;
                if (idx >= total_vars) {
                    if (!cfg.strict_period || eng.is_strict_period()) {
                        BoardMask p0 = eng.extract_phase(0);
                        if (!p0.is_zero()) hits.push_back(p0);
                    }
                    return;
                }

                const uint16_t var_id = eng.dec_vars[idx];
                const int saved_top = eng.trail_top;
                const int saved_sym_top = eng.sym_trail_top;

                // Dynamic work donation: if any worker is idle and we have substantial depth left,
                // donate the b=1 subtree to the shared stack and continue b=0 locally!
                bool donated_one = false;
                if (__builtin_expect(idle_workers.load(std::memory_order_relaxed) > 0 && idx < donate_limit, 0)) {
                    uint64_t am1 = active_mask;
                    if (eng.assign_and_propagate(var_id, ALIVE, saved_top, saved_sym_top, am1, cfg.strict_period)) {
                        int nidx = idx + 1;
                        while (nidx < total_vars && eng.val[eng.dec_vars[nidx]] != UNK) ++nidx;
                        bool bad = (anchor_s1 && nidx >= strip1_end && eng.strip1_all_dead()) ||
                                   (prune_prefix && eng.should_prune_stationary_prefix(nidx));
                        if (!bad) {
                            if (nidx >= total_vars) {
                                if (!cfg.strict_period || eng.is_strict_period()) {
                                    BoardMask p0 = eng.extract_phase(0);
                                    if (!p0.is_zero()) hits.push_back(p0);
                                }
                            } else {
                                Subtree sub{nidx, am1, eng.sym_pos, eng.val, eng.counts};
                                {
                                    std::lock_guard<std::mutex> lk(work_mu);
                                    work_stack.push_back(std::move(sub));
                                }
                                work_cv.notify_one();
                            }
                        }
                        eng.undo_to(saved_top, saved_sym_top);
                    }
                    donated_one = true;
                }

                // Branch b = 0 (DEAD)
                {
                    uint64_t am0 = active_mask;
                    if (eng.assign_and_propagate(var_id, DEAD, saved_top, saved_sym_top, am0, cfg.strict_period)) {
                        self(self, idx + 1, am0);
                        eng.undo_to(saved_top, saved_sym_top);
                    }
                }
                // Branch b = 1 (ALIVE), unless already donated above
                if (!donated_one) {
                    uint64_t am1 = active_mask;
                    if (eng.assign_and_propagate(var_id, ALIVE, saved_top, saved_sym_top, am1, cfg.strict_period)) {
                        self(self, idx + 1, am1);
                        eng.undo_to(saved_top, saved_sym_top);
                    }
                }
            };

            while (true) {
                Subtree task;
                {
                    std::unique_lock<std::mutex> lk(work_mu);
                    if (work_stack.empty()) {
                        if (busy_workers == 0) {
                            done_all = true;
                            work_cv.notify_all();
                            break;
                        }
                        idle_workers.fetch_add(1, std::memory_order_relaxed);
                        work_cv.wait(lk, [&] { return !work_stack.empty() || done_all; });
                        idle_workers.fetch_sub(1, std::memory_order_relaxed);
                        if (done_all) break;
                    }
                    task = std::move(work_stack.back());
                    work_stack.pop_back();
                    ++busy_workers;
                }

                eng.val = std::move(task.val);
                eng.counts = std::move(task.counts);
                eng.sym_pos = task.sym_pos;
                eng.trail_top = 0;
                eng.sym_trail_top = 0;
                dfs(dfs, task.next_idx, task.active_mask);

                {
                    std::lock_guard<std::mutex> lk(work_mu);
                    --busy_workers;
                    if (work_stack.empty() && busy_workers == 0) {
                        done_all = true;
                        work_cv.notify_all();
                    }
                }
            }
            total_nodes.fetch_add(local_nodes, std::memory_order_relaxed);
        });
    }
    for (auto& th : workers) th.join();

    // Step 3: Canonicalize, expand symmetry orbits, verify on true infinite plane, and deduplicate
    BoardOps ops(W, H);
    std::unordered_set<BoardMask, BoardMaskHash> seen_concrete;
    std::unordered_set<BoardMask, BoardMaskHash> seen_sym_orbit;
    std::vector<FoundCycle> out_cycles;

    if (!is_ship) {
        auto process_hit = [&](const BoardMask& start_m) {
            auto trace_concrete = [&](const BoardMask& s0) -> FoundCycle {
                FoundCycle fc;
                BoardMask curr = s0;
                BoardMask best = curr;
                uint8_t min_p = static_cast<uint8_t>(curr.popcount());
                uint8_t max_p = min_p;
                std::vector<BoardMask> raw;
                do {
                    raw.push_back(curr);
                    uint8_t pop = static_cast<uint8_t>(curr.popcount());
                    if (pop < min_p || (pop == min_p && curr < best)) {
                        min_p = pop;
                        best = curr;
                    }
                    if (pop > max_p) max_p = pop;
                    bool esc = false;
                    curr = ops.step(curr, esc);
                    if (esc) {
                        fc.period = 0;
                        return fc;
                    }
                } while (curr != s0 && raw.size() <= static_cast<size_t>(P));

                if (curr != s0) {
                    fc.period = 0;
                    return fc;
                }
                size_t bidx = 0;
                for (size_t i = 0; i < raw.size(); ++i) {
                    if (raw[i] == best) {
                        bidx = i;
                        break;
                    }
                }
                fc.cycle_rep = best;
                fc.period = static_cast<uint32_t>(raw.size());
                fc.min_pop = min_p;
                fc.max_pop = max_p;
                fc.phases.reserve(raw.size());
                for (size_t i = 0; i < raw.size(); ++i) {
                    fc.phases.push_back(raw[(bidx + i) % raw.size()]);
                }
                return fc;
            };

            FoundCycle base_fc = trace_concrete(start_m);
            if (base_fc.period == 0) return;
            if (cfg.strict_period && static_cast<int>(base_fc.period) != P) return;
            if (seen_concrete.count(base_fc.cycle_rep)) return;

            std::vector<FoundCycle> orbit;
            std::unordered_set<BoardMask, BoardMaskHash> orb_reps;
            for (int g = 0; g < ops.group_size; ++g) {
                BoardMask img = ops.apply_sym(base_fc.cycle_rep, g);
                FoundCycle cc = trace_concrete(img);
                if (cc.period > 0 && orb_reps.insert(cc.cycle_rep).second) {
                    seen_concrete.insert(cc.cycle_rep);
                    orbit.push_back(std::move(cc));
                }
            }
            if (orbit.empty()) return;

            std::sort(orbit.begin(), orbit.end(), [](const FoundCycle& a, const FoundCycle& b) {
                return a.cycle_rep < b.cycle_rep;
            });
            uint32_t mult = static_cast<uint32_t>(orbit.size());
            for (auto& cc : orbit) cc.placements = mult;

            seen_sym_orbit.insert(orbit[0].cycle_rep);
            if (cfg.symmetry_dedup) {
                out_cycles.push_back(std::move(orbit[0]));
            } else {
                for (auto& cc : orbit) out_cycles.push_back(std::move(cc));
            }
        };

        for (const auto& m : early_hits) process_hit(m);
        for (const auto& vec : thread_hits) {
            for (const auto& m : vec) process_hit(m);
        }
    } else {
        // Exact infinite-plane spaceship verification, canonicalization & deduplication
        using Cells = std::vector<std::pair<int, int>>;

        auto inf_step = [](const Cells& cells) -> Cells {
            std::map<std::pair<int, int>, int> cnt;
            for (const auto& [r, c] : cells) {
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        ++cnt[{r + dr, c + dc}];
                    }
                }
            }
            Cells nxt;
            nxt.reserve(cells.size() + 8);
            for (const auto& [pt, n] : cnt) {
                if (n == 3 || (n == 2 && std::binary_search(cells.begin(), cells.end(), pt))) {
                    nxt.push_back(pt);
                }
            }
            return nxt;
        };

        struct NormRes {
            Cells cells;
            int min_r = 0, min_c = 0, w = 0, h = 0;
        };
        auto normalize_cells = [](const Cells& in) -> NormRes {
            NormRes nr;
            if (in.empty()) return nr;
            int min_r = in[0].first, max_r = in[0].first;
            int min_c = in[0].second, max_c = in[0].second;
            for (const auto& [r, c] : in) {
                if (r < min_r) min_r = r;
                if (r > max_r) max_r = r;
                if (c < min_c) min_c = c;
                if (c > max_c) max_c = c;
            }
            nr.min_r = min_r;
            nr.min_c = min_c;
            nr.w = max_c - min_c + 1;
            nr.h = max_r - min_r + 1;
            nr.cells.reserve(in.size());
            for (const auto& [r, c] : in) nr.cells.push_back({r - min_r, c - min_c});
            std::sort(nr.cells.begin(), nr.cells.end());
            return nr;
        };

        auto apply_d4_pt = [](int r, int c, int g) -> std::pair<int, int> {
            if (g & 4) std::swap(r, c);
            if (g & 1) c = -c;
            if (g & 2) r = -r;
            return {r, c};
        };

        auto serialize_key = [](int per, int cdx, int cdy, const Cells& nc) -> std::string {
            std::ostringstream oss;
            oss << per << ":" << cdx << "," << cdy << ":";
            for (const auto& [r, c] : nc) oss << r << "," << c << ";";
            return oss.str();
        };

        std::unordered_set<std::string> seen_ship_sym;
        std::unordered_set<BoardMask, BoardMaskHash> seen_ship_concrete;

        auto process_ship = [&](const BoardMask& start_m) {
            Cells s0;
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    if (start_m.get(r * W + c)) s0.push_back({r, c});
                }
            }
            if (s0.empty()) return;
            std::sort(s0.begin(), s0.end());
            NormRes n0 = normalize_cells(s0);

            std::vector<Cells> world_phases;
            world_phases.push_back(s0);
            int true_p = 0, true_dx = 0, true_dy = 0;
            int max_pw = n0.w, max_ph = n0.h;
            uint8_t min_pop = static_cast<uint8_t>(s0.size());
            uint8_t max_pop = min_pop;

            Cells curr = s0;
            for (int step = 1; step <= P; ++step) {
                curr = inf_step(curr);
                if (curr.empty()) return;
                NormRes nc = normalize_cells(curr);
                if (nc.cells == n0.cells) {
                    true_p = step;
                    true_dx = nc.min_c - n0.min_c;
                    true_dy = nc.min_r - n0.min_r;
                    break;
                }
                if (step < P) {
                    world_phases.push_back(curr);
                    if (nc.w > max_pw) max_pw = nc.w;
                    if (nc.h > max_ph) max_ph = nc.h;
                    uint8_t pop = static_cast<uint8_t>(curr.size());
                    if (pop < min_pop) min_pop = pop;
                    if (pop > max_pop) max_pop = pop;
                }
            }

            if (true_p == 0 || (true_dx == 0 && true_dy == 0)) return;
            if (cfg.strict_period) {
                if (true_p != P || true_dx != DX || true_dy != DY) return;
            } else {
                if (P % true_p != 0) return;
                int mult_k = P / true_p;
                if (true_dx * mult_k != DX || true_dy * mult_k != DY) return;
            }

            // Compute exact D4 + translation + phase canonical key in velocity sector (cdx >= cdy >= 0)
            struct BestRep {
                bool valid = false;
                uint8_t pop = 255;
                int area = 1e9;
                int h = 1e9;
                Cells norm_cells;
                int g = 0;
                int t = 0;
                int cdx = 0, cdy = 0;
            };
            BestRep best_all;
            for (int g = 0; g < 8; ++g) {
                auto [gdy, gdx] = apply_d4_pt(true_dy, true_dx, g);
                if (gdx < gdy || gdy < 0) continue;
                for (int t = 0; t < true_p; ++t) {
                    Cells img;
                    img.reserve(world_phases[t].size());
                    for (const auto& [r, c] : world_phases[t]) img.push_back(apply_d4_pt(r, c, g));
                    NormRes ni = normalize_cells(img);
                    uint8_t pop = static_cast<uint8_t>(ni.cells.size());
                    int area = ni.w * ni.h;
                    if (!best_all.valid || pop < best_all.pop ||
                        (pop == best_all.pop && area < best_all.area) ||
                        (pop == best_all.pop && area == best_all.area && ni.h < best_all.h) ||
                        (pop == best_all.pop && area == best_all.area && ni.h == best_all.h && ni.cells < best_all.norm_cells)) {
                        best_all = {true, pop, area, ni.h, std::move(ni.cells), g, t, gdx, gdy};
                    }
                }
            }
            if (!best_all.valid) return;

            std::string sym_key = serialize_key(true_p, best_all.cdx, best_all.cdy, best_all.norm_cells);

            // Helper: build co-moving BoardMask phases for a chosen (g, t0) if they fit in W x H
            auto build_comoving_cycle = [&](int g, int t0, FoundCycle& out_fc) -> bool {
                auto [gdy, gdx] = apply_d4_pt(true_dy, true_dx, g);
                std::vector<Cells> local(true_p);
                int min_lr = 1e9, max_lr = -1e9, min_lc = 1e9, max_lc = -1e9;
                for (int k = 0; k < true_p; ++k) {
                    int idx = t0 + k;
                    int wrap = idx / true_p;
                    int src_t = idx % true_p;
                    int cx = floor_div(k * gdx, true_p);
                    int cy = floor_div(k * gdy, true_p);
                    local[k].reserve(world_phases[src_t].size());
                    for (const auto& [r, c] : world_phases[src_t]) {
                        auto [tr, tc] = apply_d4_pt(r + wrap * true_dy, c + wrap * true_dx, g);
                        int lr = tr - cy;
                        int lc = tc - cx;
                        if (lr < min_lr) min_lr = lr;
                        if (lr > max_lr) max_lr = lr;
                        if (lc < min_lc) min_lc = lc;
                        if (lc > max_lc) max_lc = lc;
                        local[k].push_back({lr, lc});
                    }
                }
                int ew = max_lc - min_lc + 1;
                int eh = max_lr - min_lr + 1;
                if (ew > W || eh > H) return false;

                out_fc.phases.clear();
                out_fc.phases.reserve(true_p);
                for (int k = 0; k < true_p; ++k) {
                    BoardMask m;
                    for (const auto& [lr, lc] : local[k]) {
                        m.set((lr - min_lr) * W + (lc - min_lc));
                    }
                    out_fc.phases.push_back(m);
                }
                out_fc.cycle_rep = out_fc.phases[0];
                out_fc.period = static_cast<uint32_t>(true_p);
                out_fc.dx = gdx;
                out_fc.dy = gdy;
                out_fc.bbox_w = (g & 4) ? max_ph : max_pw;
                out_fc.bbox_h = (g & 4) ? max_pw : max_ph;
                out_fc.env_w = ew;
                out_fc.env_h = eh;
                out_fc.min_pop = min_pop;
                out_fc.max_pop = max_pop;
                return true;
            };

            if (cfg.symmetry_dedup) {
                if (!seen_ship_sym.insert(sym_key).second) return;
                FoundCycle fc;
                // Prefer canonical (best_all.g, best_all.t) if its co-moving envelope fits in W x H;
                // otherwise fall back to original discovered (g=0, t=0) which is guaranteed to fit.
                if (!build_comoving_cycle(best_all.g, best_all.t, fc)) {
                    if (!build_comoving_cycle(best_all.g, 0, fc)) {
                        if (!build_comoving_cycle(0, 0, fc)) return;
                    }
                }
                // Compute phase-independent minimal co-moving envelope across all phases & velocity-preserving transforms
                int best_ew = fc.env_w, best_eh = fc.env_h;
                int best_earea = best_ew * best_eh;
                for (int g = 0; g < 8; ++g) {
                    auto [gdy, gdx] = apply_d4_pt(true_dy, true_dx, g);
                    if (gdx != fc.dx || gdy != fc.dy) continue;
                    for (int t0 = 0; t0 < true_p; ++t0) {
                        int min_lr = 1e9, max_lr = -1e9, min_lc = 1e9, max_lc = -1e9;
                        for (int k = 0; k < true_p; ++k) {
                            int idx = t0 + k;
                            int wrap = idx / true_p;
                            int src_t = idx % true_p;
                            int cx = floor_div(k * gdx, true_p);
                            int cy = floor_div(k * gdy, true_p);
                            for (const auto& [r, c] : world_phases[src_t]) {
                                auto [tr, tc] = apply_d4_pt(r + wrap * true_dy, c + wrap * true_dx, g);
                                int lr = tr - cy, lc = tc - cx;
                                if (lr < min_lr) min_lr = lr;
                                if (lr > max_lr) max_lr = lr;
                                if (lc < min_lc) min_lc = lc;
                                if (lc > max_lc) max_lc = lc;
                            }
                        }
                        int ew = max_lc - min_lc + 1, eh = max_lr - min_lr + 1;
                        if (ew * eh < best_earea) {
                            best_earea = ew * eh;
                            best_ew = ew;
                            best_eh = eh;
                        }
                    }
                }
                fc.min_env_w = best_ew;
                fc.min_env_h = best_eh;
                // Count concrete stabilizer placements (orientations preserving (DX, DY) + shifts in W x H)
                int stab_orientations = 0;
                for (int g = 0; g < ops.group_size; ++g) {
                    auto [gdy, gdx] = apply_d4_pt(true_dy, true_dx, g);
                    if (gdx == true_dx && gdy == true_dy) ++stab_orientations;
                }
                int shift_places = std::max(1, W - fc.env_w + 1) * std::max(1, H - fc.env_h + 1);
                fc.placements = static_cast<uint32_t>(shift_places * std::max(1, stab_orientations));
                seen_sym_orbit.insert(fc.cycle_rep);
                seen_concrete.insert(fc.cycle_rep);
                out_cycles.push_back(std::move(fc));
            } else {
                // Concrete mode: keep every distinct trajectory discovered in the W x H co-moving box
                // (expanding stabilizer reflections that were symmetry-broken during search)
                for (int g = 0; g < ops.group_size; ++g) {
                    auto [gdy, gdx] = apply_d4_pt(true_dy, true_dx, g);
                    if (gdx != true_dx || gdy != true_dy) continue;
                    BoardMask img = ops.apply_sym(start_m, g);
                    if (!seen_ship_concrete.insert(img).second) continue;
                    FoundCycle fc;
                    fc.period = static_cast<uint32_t>(true_p);
                    fc.dx = true_dx;
                    fc.dy = true_dy;
                    fc.bbox_w = max_pw;
                    fc.bbox_h = max_ph;
                    fc.min_pop = min_pop;
                    fc.max_pop = max_pop;
                    fc.placements = 1;
                    // Reconstruct exact local co-moving masks for img
                    Cells cur_c;
                    for (int r = 0; r < H; ++r)
                        for (int c = 0; c < W; ++c)
                            if (img.get(r * W + c)) cur_c.push_back({r, c});
                    std::sort(cur_c.begin(), cur_c.end());
                    int min_lr = H, max_lr = -1, min_lc = W, max_lc = -1;
                    bool fits = true;
                    for (int k = 0; k < true_p; ++k) {
                        int cx = floor_div(k * true_dx, true_p);
                        int cy = floor_div(k * true_dy, true_p);
                        BoardMask m;
                        for (const auto& [r, c] : cur_c) {
                            int lr = r - cy, lc = c - cx;
                            if (lr < 0 || lr >= H || lc < 0 || lc >= W) { fits = false; break; }
                            if (lr < min_lr) min_lr = lr;
                            if (lr > max_lr) max_lr = lr;
                            if (lc < min_lc) min_lc = lc;
                            if (lc > max_lc) max_lc = lc;
                            m.set(lr * W + lc);
                        }
                        if (!fits) break;
                        fc.phases.push_back(m);
                        cur_c = inf_step(cur_c);
                    }
                    if (!fits) continue;
                    fc.env_w = max_lc - min_lc + 1;
                    fc.env_h = max_lr - min_lr + 1;
                    fc.cycle_rep = fc.phases[0];
                    seen_concrete.insert(fc.cycle_rep);
                    seen_ship_sym.insert(sym_key);
                    out_cycles.push_back(std::move(fc));
                }
            }
        };

        for (const auto& m : early_hits) process_ship(m);
        for (const auto& vec : thread_hits) {
            for (const auto& m : vec) process_ship(m);
        }
        if (is_ship) {
            OscSearchResult res;
            res.unique_concrete = cfg.symmetry_dedup ? seen_ship_sym.size() : seen_concrete.size();
            res.unique_symmetry = seen_ship_sym.size();
            res.nodes_visited = total_nodes.load();
            res.prune = classify_and_prune_parallel(out_cycles, cfg, num_threads);
            std::sort(out_cycles.begin(), out_cycles.end(), [](const FoundCycle& a, const FoundCycle& b) {
                if (a.elementary != b.elementary) return a.elementary > b.elementary;
                if (a.min_pop != b.min_pop) return a.min_pop < b.min_pop;
                int aa = a.bbox_w * a.bbox_h, ba = b.bbox_w * b.bbox_h;
                if (aa != ba) return aa < ba;
                return a.cycle_rep < b.cycle_rep;
            });
            res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            res.cycles = std::move(out_cycles);
            return res;
        }
    }

    OscSearchResult res;
    res.unique_concrete = seen_concrete.size();
    res.unique_symmetry = seen_sym_orbit.size();
    res.nodes_visited = total_nodes.load();
    res.prune = classify_and_prune_parallel(out_cycles, cfg, num_threads);
    std::sort(out_cycles.begin(), out_cycles.end(), [](const FoundCycle& a, const FoundCycle& b) {
        if (a.min_pop != b.min_pop) return a.min_pop < b.min_pop;
        if (a.period != b.period) return a.period < b.period;
        return a.cycle_rep < b.cycle_rep;
    });
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    res.cycles = std::move(out_cycles);
    return res;
}

// ============================================================================
// DIMACS CNF Exporter (for external CDCL solvers: CaDiCaL / Kissat / Glucose)
// Emits minimal prime-implicant clauses for every active spacetime cell's
// Conway B3/S23 transition, forced symmetry equivalences, non-empty constraint,
// and strict-period divisor-breaking clauses.
// ============================================================================
bool export_dimacs_cnf(const Config& cfg, const std::string& path) {
    init_prop_table();
    PropEngine eng;
    eng.init(cfg.width, cfg.height, cfg.period, cfg.dx, cfg.dy, cfg.symmetry_dedup, cfg.scan_override, cfg.forced_sym);
    if (!eng.root_ok) {
        std::cerr << "[cnf] Root propagation already proved UNSAT!\n";
        return false;
    }

    // Assign SAT variable IDs 1..num_vars to each UNK forced-symmetry equivalence class
    std::vector<int> cell_var(eng.total_cells, 0);
    int next_var = 1;
    for (int t = 0; t < cfg.period; ++t) {
        for (int r = 1; r <= cfg.height; ++r) {
            for (int c = 1; c <= cfg.width; ++c) {
                uint16_t u = static_cast<uint16_t>(t * eng.slice_size + r * eng.PW + c);
                if (eng.val[u] != UNK) continue;
                uint16_t rep = eng.equiv_rep[u];
                if (cell_var[rep] == 0) cell_var[rep] = next_var++;
                cell_var[u] = cell_var[rep];
            }
        }
    }

    std::vector<std::vector<int>> clauses;
    clauses.reserve(eng.total_cells * 32);

    // Emit exact CNF clauses for each active cell transition Life(u, nbrs[u]) == v
    for (int u = 0; u < eng.slice_size * cfg.period; ++u) {
        if (eng.qstate[u] == 2) continue;
        const uint16_t v = eng.next_id[u];
        const int u_var = (eng.val[u] == UNK) ? cell_var[u] : 0;
        const int v_var = (eng.val[v] == UNK) ? cell_var[v] : 0;

        // Collect unknown neighbors (preserving multiplicity if symmetry ties two neighbors!)
        std::vector<int> unk_n;
        int fixed_alive = 0;
        for (int k = 0; k < eng.deg[u]; ++k) {
            uint16_t nb = eng.nbrs[u * 8 + k];
            if (eng.val[nb] == ALIVE) ++fixed_alive;
            else if (eng.val[nb] == UNK) unk_n.push_back(cell_var[nb]);
        }

        // Deduplicate SAT variables inside this neighborhood (max 10 vars -> <= 1024 truth rows)
        std::vector<int> vars;
        auto add_var = [&](int vid) {
            if (vid == 0) return -1;
            for (size_t i = 0; i < vars.size(); ++i) if (vars[i] == vid) return static_cast<int>(i);
            vars.push_back(vid);
            return static_cast<int>(vars.size() - 1);
        };
        int u_idx = add_var(u_var);
        int v_idx = add_var(v_var);
        std::vector<int> n_idx;
        n_idx.reserve(unk_n.size());
        for (int nv : unk_n) n_idx.push_back(add_var(nv));

        const int nv = static_cast<int>(vars.size());
        if (nv == 0) continue;
        // Enumerate all invalid assignments & emit blocking clauses (compactly reduced by 1-literal merging)
        const int total_m = 1 << nv;
        std::vector<uint8_t> bad(total_m, 0);
        for (int m = 0; m < total_m; ++m) {
            int uv = (u_idx >= 0) ? ((m >> u_idx) & 1) : eng.val[u];
            int vv = (v_idx >= 0) ? ((m >> v_idx) & 1) : eng.val[v];
            int al = fixed_alive;
            for (int ni : n_idx) al += (m >> ni) & 1;
            int life = (al == 3 || (uv == 1 && al == 2)) ? 1 : 0;
            if (life != vv) bad[m] = 1;
        }
        // Simple greedy implicant covering (each bad cube greedily drops don't-care literals)
        std::vector<uint8_t> covered(total_m, 0);
        for (int m = 0; m < total_m; ++m) {
            if (!bad[m] || covered[m]) continue;
            int care = (1 << nv) - 1;
            for (int b = 0; b < nv; ++b) {
                int test_care = care & ~(1 << b);
                bool all_bad = true;
                int free_mask = ((1 << nv) - 1) ^ test_care;
                for (int sub = free_mask; ; sub = (sub - 1) & free_mask) {
                    int pt = (m & test_care) | sub;
                    if (!bad[pt]) { all_bad = false; break; }
                    if (sub == 0) break;
                }
                if (all_bad) care = test_care;
            }
            std::vector<int> cl;
            for (int b = 0; b < nv; ++b) {
                if ((care >> b) & 1) {
                    cl.push_back(((m >> b) & 1) ? -vars[b] : vars[b]);
                }
            }
            clauses.push_back(std::move(cl));
            int free_mask = ((1 << nv) - 1) ^ care;
            for (int sub = free_mask; ; sub = (sub - 1) & free_mask) {
                covered[(m & care) | sub] = 1;
                if (sub == 0) break;
            }
        }
    }

    // Non-empty phase 0 clause
    {
        std::vector<int> non_empty;
        for (int r = 1; r <= cfg.height; ++r) {
            for (int c = 1; c <= cfg.width; ++c) {
                int vid = cell_var[r * eng.PW + c];
                if (vid > 0) non_empty.push_back(vid);
            }
        }
        std::sort(non_empty.begin(), non_empty.end());
        non_empty.erase(std::unique(non_empty.begin(), non_empty.end()), non_empty.end());
        if (!non_empty.empty()) clauses.push_back(std::move(non_empty));
    }

    // Strict-period divisor breaking: for each maximal divisor d, require at least one cell differs between t=0 and t=d
    if (cfg.strict_period) {
        for (int d : eng.max_divisors) {
            std::vector<int> diff_lits;
            for (int r = 1; r <= cfg.height; ++r) {
                for (int c = 1; c <= cfg.width; ++c) {
                    int a = cell_var[r * eng.PW + c];
                    int b = cell_var[d * eng.slice_size + r * eng.PW + c];
                    if (a == b) continue;
                    if (a == 0 && b > 0) { diff_lits.push_back(b); continue; }
                    if (b == 0 && a > 0) { diff_lits.push_back(a); continue; }
                    int z = next_var++;
                    clauses.push_back({-z, a, b});
                    clauses.push_back({-z, -a, -b});
                    diff_lits.push_back(z);
                }
            }
            if (!diff_lits.empty()) clauses.push_back(std::move(diff_lits));
        }
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        std::cerr << "[cnf] Could not open '" << path << "' for writing.\n";
        return false;
    }
    ofs << "c life_search DIMACS CNF: " << cfg.width << "x" << cfg.height
        << " p=" << cfg.period << " offset=(" << cfg.dx << "," << cfg.dy << ")"
        << " sym=" << forced_sym_name(cfg.forced_sym) << "\n";
    ofs << "p cnf " << (next_var - 1) << " " << clauses.size() << "\n";
    for (const auto& cl : clauses) {
        for (int lit : cl) ofs << lit << " ";
        ofs << "0\n";
    }
    std::cout << "Exported DIMACS CNF (" << (next_var - 1) << " vars, "
              << clauses.size() << " clauses) -> " << path << "\n";
    return true;
}

// ============================================================================
// Formatting & Compatible JS-Friendly JSON Export
// ============================================================================
std::string mask_to_hex(const BoardMask& m) {
    std::ostringstream oss;
    oss << "0x" << std::hex;
    int top = 3;
    while (top > 0 && m.w[top] == 0) --top;
    oss << m.w[top];
    for (int i = top - 1; i >= 0; --i) {
        oss << std::setw(16) << std::setfill('0') << m.w[i];
    }
    return oss.str();
}

void write_grid_json(std::ostream& os, const BoardMask& m, int W, int H) {
    os << "[";
    for (int r = 0; r < H; ++r) {
        if (r > 0) os << ",";
        os << "\"";
        for (int c = 0; c < W; ++c) os << (m.get(r * W + c) ? '#' : '.');
        os << "\"";
    }
    os << "]";
}

std::string velocity_label(int dx, int dy, uint32_t period) {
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

void write_json(const Config& cfg,
                const std::vector<FoundCycle>& cycles,
                u128 unique_concrete,
                uint64_t unique_sym,
                const PruneStats& prune,
                double elapsed_ms,
                std::ostream& os) {
    const bool pretty = !cfg.compact_json;
    const char* nl = pretty ? "\n" : "";
    const char* sp = pretty ? " " : "";
    const char* i1 = pretty ? "  " : "";
    const char* i2 = pretty ? "    " : "";
    const char* i3 = pretty ? "      " : "";
    const bool fit_u53 = (cfg.width * cfg.height <= 53);

    os << "{" << nl;
    os << i1 << "\"width\":" << sp << cfg.width << "," << nl;
    os << i1 << "\"height\":" << sp << cfg.height << "," << nl;
    os << i1 << "\"boundary\":" << sp << "\"infinite\"," << nl;
    os << i1 << "\"torus\":" << sp << "false," << nl;
    os << i1 << "\"mode\":" << sp << (cfg.is_spaceship() ? "\"spaceship\"" : "\"cycle\"") << "," << nl;
    os << i1 << "\"patternFilter\":" << sp << "\""
       << (cfg.is_spaceship() ? "spaceships" : (cfg.period == 1 ? "static" : "oscillators")) << "\"," << nl;
    os << i1 << "\"fixedPeriod\":" << sp << cfg.period << "," << nl;
    if (cfg.is_spaceship()) {
        os << i1 << "\"dx\":" << sp << cfg.dx << "," << nl;
        os << i1 << "\"dy\":" << sp << cfg.dy << "," << nl;
        os << i1 << "\"speed\":" << sp << "\"" << velocity_label(cfg.dx, cfg.dy, cfg.period) << "\"," << nl;
    }
    os << i1 << "\"strictPeriod\":" << sp << (cfg.strict_period ? "true" : "false") << "," << nl;
    os << i1 << "\"symmetryDedup\":" << sp << ((cfg.symmetry_dedup || prune.pruned) ? "true" : "false") << "," << nl;
    if (cfg.forced_sym != ForcedSym::None) {
        os << i1 << "\"forcedSym\":" << sp << "\"" << forced_sym_name(cfg.forced_sym) << "\"," << nl;
    }
    os << i1 << "\"pruned\":" << sp << (prune.pruned ? "true" : "false") << "," << nl;
    os << i1 << "\"hasBasins\":" << sp << "false," << nl;
    os << i1 << "\"bitOrder\":" << sp << "\"row-major: bit (row * width + col) is cell (row, col)\"," << nl;
    if (cfg.width * cfg.height <= 63) {
        os << i1 << "\"totalStates\":" << sp << (1ULL << (cfg.width * cfg.height)) << "," << nl;
    }
    os << i1 << "\"uniqueConcreteCycles\":" << sp << u128_to_string(unique_concrete) << "," << nl;
    os << i1 << "\"uniqueSymmetryCycles\":" << sp << unique_sym << "," << nl;
    if (prune.pruned) {
        os << i1 << "\"prunedFromSmaller\":" << sp << prune.pruned_from_smaller << "," << nl;
        os << i1 << "\"prunedComposite\":" << sp << prune.pruned_composite << "," << nl;
        os << i1 << "\"prunedDuplicate\":" << sp << prune.pruned_duplicate << "," << nl;
    }
    os << i1 << "\"patternCount\":" << sp << cycles.size() << "," << nl;
    os << i1 << "\"elementaryCycles\":" << sp << prune.elementary_count << "," << nl;
    os << std::fixed << std::setprecision(2);
    os << i1 << "\"runtimeMs\":" << sp << elapsed_ms << "," << nl;
    os << i1 << "\"decompMs\":" << sp << prune.decomp_ms << "," << nl;
    os << i1 << "\"cycles\":" << sp << "[" << nl;

    for (size_t i = 0; i < cycles.size(); ++i) {
        const auto& c = cycles[i];
        os << i2 << "{" << nl;
        os << i3 << "\"id\":" << sp << (i + 1) << "," << nl;
        os << i3 << "\"period\":" << sp << c.period << "," << nl;
        if (c.dx != 0 || c.dy != 0) {
            os << i3 << "\"dx\":" << sp << c.dx << "," << nl;
            os << i3 << "\"dy\":" << sp << c.dy << "," << nl;
            os << i3 << "\"speed\":" << sp << "\"" << velocity_label(c.dx, c.dy, c.period) << "\"," << nl;
            os << i3 << "\"bboxWidth\":" << sp << c.bbox_w << "," << nl;
            os << i3 << "\"bboxHeight\":" << sp << c.bbox_h << "," << nl;
            os << i3 << "\"envelopeWidth\":" << sp << c.env_w << "," << nl;
            os << i3 << "\"envelopeHeight\":" << sp << c.env_h << "," << nl;
        }
        if (c.min_w > 0 && c.min_h > 0) {
            os << i3 << "\"minBoard\":" << sp << "[" << c.min_w << "," << sp << c.min_h << "]," << nl;
        }
        os << i3 << "\"alive\":" << sp << static_cast<int>(c.min_pop) << "," << nl;
        os << i3 << "\"cycleMinAlive\":" << sp << static_cast<int>(c.min_pop) << "," << nl;
        os << i3 << "\"cycleMaxAlive\":" << sp << static_cast<int>(c.max_pop) << "," << nl;
        if (fit_u53) {
            os << i3 << "\"mask\":" << sp << c.cycle_rep.w[0] << "," << nl;
            os << i3 << "\"cycleMask\":" << sp << c.cycle_rep.w[0] << "," << nl;
        }
        os << i3 << "\"maskHex\":" << sp << "\"" << mask_to_hex(c.cycle_rep) << "\"," << nl;
        os << i3 << "\"cycleMaskHex\":" << sp << "\"" << mask_to_hex(c.cycle_rep) << "\"," << nl;
        os << i3 << "\"placements\":" << sp << c.placements << "," << nl;
        os << i3 << "\"elementary\":" << sp << (c.elementary ? "true" : "false") << "," << nl;
        os << i3 << "\"components\":" << sp << c.components << "," << nl;
        if (!c.component_periods.empty()) {
            os << i3 << "\"componentPeriods\":" << sp << "[";
            for (size_t k = 0; k < c.component_periods.size(); ++k) {
                if (k > 0) os << "," << sp;
                os << c.component_periods[k];
            }
            os << "]," << nl;
        }

        if (fit_u53) {
            os << i3 << "\"phases\":" << sp << "[";
            for (size_t p = 0; p < c.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                os << c.phases[p].w[0];
            }
            os << "]";
        } else {
            os << i3 << "\"phaseHex\":" << sp << "[";
            for (size_t p = 0; p < c.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                os << "\"" << mask_to_hex(c.phases[p]) << "\"";
            }
            os << "]";
        }

        if (!cfg.compact_json || !fit_u53) {
            os << "," << nl << i3 << "\"grids\":" << sp << "[";
            for (size_t p = 0; p < c.phases.size(); ++p) {
                if (p > 0) os << "," << sp;
                write_grid_json(os, c.phases[p], cfg.width, cfg.height);
            }
            os << "]";
        }
        os << nl << i2 << "}" << (i + 1 < cycles.size() ? "," : "") << nl;
    }
    os << i1 << "]" << nl << "}" << nl;
}

void print_cycles_preview(const Config& cfg, const std::vector<FoundCycle>& cycles) {
    if (cfg.summary_only || cycles.empty()) return;
    size_t lim = (cfg.print_limit < 0) ? cycles.size() : std::min(cycles.size(), static_cast<size_t>(cfg.print_limit));
    std::cout << "\nShowing " << lim << " of " << cycles.size()
              << (cfg.is_spaceship() ? " spaceships:\n" : " cycles:\n");
    for (size_t i = 0; i < lim; ++i) {
        const auto& c = cycles[i];
        std::cout << "\n#" << (i + 1) << "  alive=" << static_cast<int>(c.min_pop);
        if (c.max_pop != c.min_pop) std::cout << ".." << static_cast<int>(c.max_pop);
        std::cout << "  period=" << c.period;
        if (c.dx != 0 || c.dy != 0) {
            std::cout << "  offset=(" << (c.dx >= 0 ? "+" : "") << c.dx << ","
                      << (c.dy >= 0 ? "+" : "") << c.dy << ") [" << velocity_label(c.dx, c.dy, c.period)
                      << "]  bbox=" << c.bbox_w << "x" << c.bbox_h
                      << " (env " << c.env_w << "x" << c.env_h << ")";
        } else {
            std::cout << "  placements=" << c.placements << "x";
        }
        if (!c.elementary) {
            std::cout << "  [composite: " << c.components << " parts]";
        } else if (c.dx != 0 || c.dy != 0) {
            std::cout << "  [elementary]";
        }
        std::cout << "  mask=" << mask_to_hex(c.cycle_rep) << "\n";
        size_t show_p = std::min<size_t>(c.phases.size(), 6);
        int show_h = (c.dx != 0 || c.dy != 0) ? std::min(cfg.height, std::max(1, c.env_h)) : cfg.height;
        int show_w = (c.dx != 0 || c.dy != 0) ? std::min(cfg.width, std::max(1, c.env_w)) : cfg.width;
        for (int r = 0; r < show_h; ++r) {
            std::cout << "    ";
            for (size_t p = 0; p < show_p; ++p) {
                if (p > 0) std::cout << (r == show_h / 2 ? "  ->  " : "      ");
                for (int col = 0; col < show_w; ++col) {
                    std::cout << (c.phases[p].get(r * cfg.width + col) ? '#' : '.');
                }
            }
            std::cout << "\n";
        }
    }
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " WxH --period P [options]\n\n"
        << "Fixed-period infinite-plane Game of Life solver for still lifes (p=1),\n"
        << "oscillators (p>=2, dx=dy=0), and spaceships (p>=2, arbitrary offset dx,dy).\n\n"
        << "Options:\n"
        << "  -p, --period P       Target period to search (1 = still lifes, 2, 3, 4, 5, ...)\n"
        << "  --dx N               Horizontal displacement after P generations (+ right, - left)\n"
        << "  --dy N               Vertical displacement after P generations (+ down, - up)\n"
        << "  --offset DX,DY       Combined displacement (e.g. 2,0 for orth c/2, 1,1 for diag c/4)\n"
        << "  --all-divisors       Include proper sub-periods dividing (P, dx, dy)\n"
        << "  --concrete           Do not merge spatial rotations/reflections/translations\n"
        << "  --sym=TYPE           Force symmetry subgroup collapse to scale to 10x10-16x16:\n"
        << "                       mirror-y | mirror-x | mirror-xy | diag | c2 | c4 | d4 | glide-y | rot90\n"
        << "  --elementary         Keep only elementary/irreducible patterns (components == 1)\n"
        << "  --prune              Prune duplicates, composites & smaller-board patterns (default ON)\n"
        << "  --no-prune, --raw    Disable smaller-board & composite pruning (keep all cycles on WxH)\n"
        << "  --up-to, --atlas     Sweep ALL board sizes up to WxH, pruning later boards from earlier ones\n"
        << "  --output-dir DIR     In --up-to mode, export per-board JSON files into DIR\n"
        << "  --export-cnf FILE    Export exact spacetime transition constraints to DIMACS CNF\n"
        << "  --count-only         Period-1 transfer-matrix DP count only (ultra-fast up to 12x12+)\n"
        << "  -o, --output FILE    Export JS-friendly JSON ('-' for stdout)\n"
        << "  --compact-json       Minify JSON\n"
        << "  --threads N          Worker threads (default: auto)\n"
        << "  --limit N            Max patterns to preview (-1 for all, default: 20)\n"
        << "  --summary            Summary only\n"
        << "  --self-test          Exhaustively verify propagation table soundness & completeness\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    std::vector<std::string> pos;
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
        } else if (a == "--dy" && i + 1 < argc) {
            cfg.dy = std::stoi(argv[++i]);
        } else if (a.rfind("--dy=", 0) == 0) {
            cfg.dy = std::stoi(a.substr(5));
        } else if (a == "--offset" && i + 1 < argc) {
            std::string v = argv[++i];
            auto cp = v.find(',');
            if (cp == std::string::npos) return false;
            cfg.dx = std::stoi(v.substr(0, cp));
            cfg.dy = std::stoi(v.substr(cp + 1));
        } else if (a.rfind("--offset=", 0) == 0) {
            std::string v = a.substr(9);
            auto cp = v.find(',');
            if (cp == std::string::npos) return false;
            cfg.dx = std::stoi(v.substr(0, cp));
            cfg.dy = std::stoi(v.substr(cp + 1));
        } else if (a == "--all-divisors") {
            cfg.strict_period = false;
        } else if (a == "--static-only" || a == "--still-lifes-only" || a == "--only=static") {
            cfg.period = 1;
            cfg.dx = 0;
            cfg.dy = 0;
        } else if (a == "--concrete" || a == "--no-symmetry") {
            cfg.symmetry_dedup = false;
        } else if (a == "--symmetry") {
            cfg.symmetry_dedup = true;
        } else if ((a == "--sym" && i + 1 < argc) || a.rfind("--sym=", 0) == 0) {
            std::string sv = (a == "--sym") ? argv[++i] : a.substr(6);
            if (sv == "none") cfg.forced_sym = ForcedSym::None;
            else if (sv == "mirror-y" || sv == "horiz") cfg.forced_sym = ForcedSym::MirrorY;
            else if (sv == "mirror-x" || sv == "vert") cfg.forced_sym = ForcedSym::MirrorX;
            else if (sv == "mirror-xy" || sv == "d2") cfg.forced_sym = ForcedSym::MirrorXY;
            else if (sv == "diag") cfg.forced_sym = ForcedSym::Diag;
            else if (sv == "c2") cfg.forced_sym = ForcedSym::C2;
            else if (sv == "c4") cfg.forced_sym = ForcedSym::C4;
            else if (sv == "d4") cfg.forced_sym = ForcedSym::D4;
            else if (sv == "glide-y" || sv == "glide") cfg.forced_sym = ForcedSym::GlideY;
            else if (sv == "rot90" || sv == "phase-rot90") cfg.forced_sym = ForcedSym::Rot90;
            else {
                std::cerr << "Unknown --sym value: " << sv << "\n";
                return false;
            }
        } else if ((a == "--export-cnf" && i + 1 < argc) || a.rfind("--export-cnf=", 0) == 0) {
            cfg.export_cnf_path = (a == "--export-cnf") ? argv[++i] : a.substr(13);
        } else if (a == "--elementary" || a == "--strict-only") {
            cfg.elementary_only = true;
        } else if (a == "--prune") {
            cfg.prune_smaller = true;
        } else if (a == "--no-prune" || a == "--raw") {
            cfg.prune_smaller = false;
        } else if (a == "--up-to" || a == "--all-up-to" || a == "--atlas") {
            cfg.up_to = true;
        } else if ((a == "--output-dir" || a == "--out-dir") && i + 1 < argc) {
            cfg.output_dir = argv[++i];
        } else if (a.rfind("--output-dir=", 0) == 0) {
            cfg.output_dir = a.substr(13);
        } else if (a == "--count-only") {
            cfg.count_only = true;
        } else if ((a == "-o" || a == "--output" || a == "--json") && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (a == "--compact-json" || a == "--compact") {
            cfg.compact_json = true;
        } else if (a == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if (a == "--limit" && i + 1 < argc) {
            cfg.print_limit = std::stoi(argv[++i]);
        } else if (a == "--summary") {
            cfg.summary_only = true;
        } else if (a == "--row-scan") {
            cfg.scan_override = 1;
        } else if (a == "--col-scan") {
            cfg.scan_override = 2;
        } else if (a == "--self-test") {
            cfg.self_test = true;
        } else if (!a.empty() && a[0] != '-') {
            pos.push_back(a);
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return false;
        }
    }
    if (cfg.self_test && pos.empty()) return true;
    if (pos.size() == 1) {
        auto xp = pos[0].find_first_of("xX");
        if (xp == std::string::npos) return false;
        cfg.width = std::stoi(pos[0].substr(0, xp));
        cfg.height = std::stoi(pos[0].substr(xp + 1));
    } else if (pos.size() == 2) {
        cfg.width = std::stoi(pos[0]);
        cfg.height = std::stoi(pos[1]);
    }
    if (cfg.width <= 0 || cfg.height <= 0 || cfg.period < 1) {
        std::cerr << "Invalid dimensions or period.\n";
        return false;
    }
    if (!cfg.count_only && cfg.width * cfg.height > 256) {
        std::cerr << "Enumeration supports W * H <= 256 (use --count-only for larger period-1 DP counts).\n";
        return false;
    }
    if (cfg.period == 1 && !cfg.is_spaceship() && std::min(cfg.width, cfg.height) > 12) {
        std::cerr << "Period-1 row-table solver supports min(W, H) <= 12.\n";
        return false;
    }
    return true;
}

} // namespace search

int main(int argc, char** argv) {
    search::Config cfg;
    if (!search::parse_args(argc, argv, cfg)) {
        search::print_usage(argv[0]);
        return 1;
    }
    if (cfg.self_test) {
        if (!search::self_test_prop_table()) {
            std::cerr << "[self-test] FAIL!\n";
            return 2;
        }
        if (argc == 2) return 0;
    }

    if (!cfg.export_cnf_path.empty()) {
        return search::export_dimacs_cnf(cfg, cfg.export_cnf_path) ? 0 : 3;
    }

    if (cfg.up_to) {
        std::vector<std::pair<int, int>> boards;
        if (cfg.is_spaceship() && std::abs(cfg.dx) != std::abs(cfg.dy)) {
            for (int h = 2; h <= cfg.height; ++h) {
                for (int w = 2; w <= cfg.width; ++w) {
                    boards.push_back({w, h});
                }
            }
            std::sort(boards.begin(), boards.end(), [](const auto& a, const auto& b) {
                int aa = a.first * a.second, ba = b.first * b.second;
                if (aa != ba) return aa < ba;
                if (a.second != b.second) return a.second < b.second;
                return a.first < b.first;
            });
        } else {
            boards = gol_decomp::PatternLibrary::enumerate_boards_up_to(cfg.width, cfg.height);
        }
        if (!cfg.output_dir.empty()) {
            std::filesystem::create_directories(cfg.output_dir);
        }

        gol_decomp::PatternLibrary lib;
        std::cout << "====================================================================\n";
        std::cout << "Hierarchical Fixed-Period Search up to " << cfg.width << "x" << cfg.height
                  << " (period=" << cfg.period;
        if (cfg.is_spaceship()) {
            std::cout << ", offset=(" << (cfg.dx >= 0 ? "+" : "") << cfg.dx << ","
                      << (cfg.dy >= 0 ? "+" : "") << cfg.dy << ") ["
                      << search::velocity_label(cfg.dx, cfg.dy, cfg.period) << "]";
        }
        std::cout << ", " << boards.size() << " boards, pruned against earlier boards)\n";
        std::cout << "====================================================================\n";
        std::cout << std::setw(7) << "Board" << std::setw(10) << "RawSym"
                  << std::setw(10) << "Smaller" << std::setw(11) << "Composite"
                  << std::setw(10) << "UniqueNew" << std::setw(12) << "Time(ms)" << "\n";
        std::cout << "------------------------------------------------------------\n";

        size_t total_new = 0;
        double total_ms = 0.0;
        for (const auto& [bw, bh] : boards) {
            search::Config sub = cfg;
            sub.width = bw;
            sub.height = bh;
            sub.up_to = false;
            sub.prior_library = &lib;
            std::unordered_set<std::string> board_kept;
            sub.kept_keys_out = &board_kept;

            if (sub.period == 1 && !sub.is_spaceship()) {
                auto res = search::solve_still_lifes(sub);
                if (res.prune.library_misses > 0) {
                    std::cerr << "[ERROR] Library cross-check failed on " << bw << "x" << bh
                              << " (" << res.prune.library_misses << " misses)\n";
                    return 4;
                }
                lib.commit_board(board_kept, bw, bh);
                total_new += res.cycles.size();
                total_ms += res.elapsed_ms;
                std::cout << std::setw(7) << (std::to_string(bw) + "x" + std::to_string(bh))
                          << std::setw(10) << res.unique_symmetry
                          << std::setw(10) << res.prune.pruned_from_smaller
                          << std::setw(11) << res.prune.pruned_composite
                          << std::setw(10) << res.cycles.size()
                          << std::setw(12) << std::fixed << std::setprecision(2) << res.elapsed_ms << "\n";
                if (!cfg.output_dir.empty()) {
                    std::string p = cfg.output_dir + "/static_" + std::to_string(bw) + "x" + std::to_string(bh) + ".json";
                    std::ofstream ofs(p, std::ios::binary);
                    search::write_json(sub, res.cycles, res.total_concrete, res.unique_symmetry,
                                       res.prune, res.elapsed_ms, ofs);
                }
            } else {
                auto res = search::solve_oscillators(sub);
                if (res.prune.library_misses > 0) {
                    std::cerr << "[ERROR] Library cross-check failed on " << bw << "x" << bh
                              << " (" << res.prune.library_misses << " misses)\n";
                    return 4;
                }
                lib.commit_board(board_kept, bw, bh);
                total_new += res.cycles.size();
                total_ms += res.elapsed_ms;
                std::cout << std::setw(7) << (std::to_string(bw) + "x" + std::to_string(bh))
                          << std::setw(10) << res.unique_symmetry
                          << std::setw(10) << res.prune.pruned_from_smaller
                          << std::setw(11) << res.prune.pruned_composite
                          << std::setw(10) << res.cycles.size()
                          << std::setw(12) << std::fixed << std::setprecision(2) << res.elapsed_ms << "\n";
                if (!cfg.output_dir.empty() && !res.cycles.empty()) {
                    std::string prefix = sub.is_spaceship() ? "/spaceships_" : ("/oscillators_p" + std::to_string(sub.period) + "_");
                    std::string p = cfg.output_dir + prefix + std::to_string(bw) + "x" + std::to_string(bh) + ".json";
                    std::ofstream ofs(p, std::ios::binary);
                    search::write_json(sub, res.cycles, res.unique_concrete, res.unique_symmetry,
                                       res.prune, res.elapsed_ms, ofs);
                }
            }
        }
        std::cout << "------------------------------------------------------------\n";
        std::cout << "Total unique novel patterns up to " << cfg.width << "x" << cfg.height
                  << ": " << total_new << " (library size: " << lib.size()
                  << ", total time: " << std::fixed << std::setprecision(2) << total_ms << " ms)\n";
        return 0;
    }

    if (cfg.period == 1 && !cfg.is_spaceship()) {
        auto res = search::solve_still_lifes(cfg);
        if (cfg.output_path == "-") {
            search::write_json(cfg, res.cycles, res.total_concrete, res.unique_symmetry,
                               res.prune, res.elapsed_ms, std::cout);
            return 0;
        }
        std::cout << "====================================================================\n";
        std::cout << "Fixed-Period Life Search (" << cfg.width << "x" << cfg.height
                  << ", infinite-plane, period=1 still lifes)\n";
        std::cout << "====================================================================\n";
        std::cout << "Total concrete still lifes  : " << search::u128_to_string(res.total_concrete) << "\n";
        if (!cfg.count_only) {
            std::cout << (cfg.symmetry_dedup ? "Symmetry-unique still lifes : " : "Enumerated still lifes      : ")
                      << res.unique_symmetry << "\n";
            if (res.prune.pruned) {
                std::cout << "Pruned (smaller board)      : " << res.prune.pruned_from_smaller << "\n";
                std::cout << "Pruned (composite)          : " << res.prune.pruned_composite << "\n";
                if (res.prune.pruned_duplicate > 0) {
                    std::cout << "Pruned (same-board dup)     : " << res.prune.pruned_duplicate << "\n";
                }
                std::cout << "Unique novel still lifes    : " << res.cycles.size() << "\n";
            } else {
                std::cout << "Elementary (irreducible)    : " << res.prune.elementary_count << " of "
                          << (cfg.elementary_only ? res.prune.elementary_count : res.cycles.size()) << "\n";
            }
        }
        std::cout << std::fixed << std::setprecision(2) << "Runtime                     : " << res.elapsed_ms << " ms";
        if (!cfg.count_only) std::cout << " (decomp: " << res.prune.decomp_ms << " ms)";
        std::cout << "\n";
        if (!cfg.output_path.empty()) {
            std::ofstream ofs(cfg.output_path, std::ios::binary);
            search::write_json(cfg, res.cycles, res.total_concrete, res.unique_symmetry,
                               res.prune, res.elapsed_ms, ofs);
            std::cout << "Exported JSON (" << res.cycles.size() << " cycles) -> " << cfg.output_path << "\n";
        } else {
            search::print_cycles_preview(cfg, res.cycles);
        }
    } else {
        auto res = search::solve_oscillators(cfg);
        if (cfg.output_path == "-") {
            search::write_json(cfg, res.cycles, res.unique_concrete, res.unique_symmetry,
                               res.prune, res.elapsed_ms, std::cout);
            return 0;
        }
        std::cout << "====================================================================\n";
        if (cfg.is_spaceship()) {
            std::cout << "Fixed-Period Spaceship Search (" << cfg.width << "x" << cfg.height
                      << " co-moving, infinite-plane, period=" << cfg.period
                      << ", offset=(" << (cfg.dx >= 0 ? "+" : "") << cfg.dx << ","
                      << (cfg.dy >= 0 ? "+" : "") << cfg.dy << ") ["
                      << search::velocity_label(cfg.dx, cfg.dy, cfg.period) << "]"
                      << (cfg.forced_sym != search::ForcedSym::None ? (std::string(", sym=") + search::forced_sym_name(cfg.forced_sym)) : "")
                      << (cfg.strict_period ? " strict" : " all-divisors") << ")\n";
        } else {
            std::cout << "Fixed-Period Life Search (" << cfg.width << "x" << cfg.height
                      << ", infinite-plane, period=" << cfg.period
                      << (cfg.forced_sym != search::ForcedSym::None ? (std::string(", sym=") + search::forced_sym_name(cfg.forced_sym)) : "")
                      << (cfg.strict_period ? " strict" : " all-divisors") << ")\n";
        }
        std::cout << "====================================================================\n";
        if (cfg.is_spaceship()) {
            if (cfg.symmetry_dedup) {
                std::cout << "Raw unique spaceships found : " << res.unique_symmetry
                          << " (up to translation/rotation/reflection)\n";
            } else {
                std::cout << "Concrete spaceship tracks   : " << res.unique_concrete
                          << " (" << res.unique_symmetry << " unique up to sym/translation)\n";
            }
        } else {
            std::cout << "Raw unique cycles found     : " << res.unique_concrete
                      << " (" << res.unique_symmetry << " up to rotation/reflection)\n";
        }
        if (res.prune.pruned) {
            std::cout << "Pruned (smaller board)      : " << res.prune.pruned_from_smaller << "\n";
            std::cout << "Pruned (composite)          : " << res.prune.pruned_composite << "\n";
            if (res.prune.pruned_duplicate > 0) {
                std::cout << "Pruned (same-board dup)     : " << res.prune.pruned_duplicate << "\n";
            }
            std::cout << "Unique novel patterns       : " << res.cycles.size() << "\n";
        } else {
            const size_t total_listed = cfg.symmetry_dedup ? res.unique_symmetry : res.unique_concrete;
            std::cout << "Elementary (irreducible)    : " << res.prune.elementary_count << " of " << total_listed
                      << " (" << (total_listed - res.prune.elementary_count) << " composite)\n";
        }
        std::cout << "Search tree nodes           : " << res.nodes_visited << "\n";
        std::cout << std::fixed << std::setprecision(2) << "Runtime                     : " << res.elapsed_ms
                  << " ms (decomp: " << res.prune.decomp_ms << " ms)\n";
        if (!cfg.output_path.empty()) {
            std::ofstream ofs(cfg.output_path, std::ios::binary);
            search::write_json(cfg, res.cycles, res.unique_concrete, res.unique_symmetry,
                               res.prune, res.elapsed_ms, ofs);
            std::cout << "Exported JSON (" << res.cycles.size() << " cycles) -> " << cfg.output_path << "\n";
        } else {
            search::print_cycles_preview(cfg, res.cycles);
        }
    }
    return 0;
}
