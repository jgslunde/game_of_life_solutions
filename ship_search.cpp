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
// ship_search — Unlimited-Length De Bruijn / Transposition-Table / Beam
//               Spaceship Search Engine for Conway's Game of Life
//
// Searches for orthogonal spaceships of speed dx*c/P (1 <= dx <= P/2, dy = 0)
// and arbitrary length L (no fixed length box!) by expanding the exact 2-column
// De Bruijn graph front-to-back with:
//   - Precomputed 3-column transition LUT (bits <= 7) or bit-by-bit matcher (bits >= 8)
//   - Built-in zero-overhead symmetries: none, even mirror, odd mirror, half-period glide
//   - Pass-A (step_dc==0) + Pass-B (step_dc==1) backtracking-free slice expansion
//   - Parallel multi-threaded BFS with exact visited-state transposition table
//   - Optional adaptive sparsity beam (--beam K) for wide/long explorations
//   - Independent unbounded infinite-plane verification + decompose.hpp pruning
//   - Viewer-compatible horizontal-flight JSON export (any W x H size!)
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
    int width = 9;         // Transverse width (height H of a horizontal ship!)
    SymMode sym = SymMode::Odd;
    int max_len = 24;      // Max spaceship length (columns)
    size_t beam = 50000;   // Max states kept per depth (0 = exact BFS up to --max-mem-mb)
    size_t max_mem_mb = 512; // Hard memory safety ceiling in MB (prevents OOM!)
    size_t max_ships = 50; // Stop once this many unique elementary ships are collected (0 = unlimited)
    int threads = 0;
    bool prune_composites = true;
    bool strict_period = true;
    bool self_test = false;
    bool summary_only = false;
    bool compact_json = false;
    int print_limit = 15;
    std::string output_path;
};

// ============================================================================
// Exact 3-Column Conway Life Transition Engine with Mirror/Infinite Edges
// ============================================================================
struct ColRules {
    int H = 0;       // Full transverse height
    int bits = 0;    // Stored bits per column
    SymMode sym = SymMode::None;
    bool use_lut = false;

    // Flat CSR LUT for bits <= 7: idx = (((r0 << bits) | r1) << bits) | target
    std::vector<uint32_t> lut_off;
    std::vector<uint16_t> lut_vals;

    void init(int h, SymMode s) {
        H = h;
        sym = s;
        if (s == SymMode::Even) bits = h / 2;
        else if (s == SymMode::Odd) bits = (h + 1) / 2;
        else bits = h;

        use_lut = (bits <= 7);
        if (use_lut) build_lut();
    }

    // Evolve middle column r1 given left r0 and right r2.
    // Returns -1 if any cell escapes outside the top/bottom infinite-plane borders.
    inline int evolve_col(uint16_t r0, uint16_t r1, uint16_t r2) const noexcept {
        // Top infinite-plane escape (row -1 has 3 neighbors: row 0 of r0, r1, r2)
        if ((r0 & r1 & r2) & 1u) return -1;
        // Bottom infinite-plane escape for asymmetric/glide modes
        if (sym == SymMode::None || sym == SymMode::Glide) {
            if (((r0 & r1 & r2) >> (bits - 1)) & 1u) return -1;
        }

        uint16_t out = 0;
        for (int b = 0; b < bits; ++b) {
            const int m0 = (r0 >> b) & 1;
            const int m1 = (r1 >> b) & 1;
            const int m2 = (r2 >> b) & 1;

            int t0 = 0, t1 = 0, t2 = 0;
            if (b > 0) {
                t0 = (r0 >> (b - 1)) & 1;
                t1 = (r1 >> (b - 1)) & 1;
                t2 = (r2 >> (b - 1)) & 1;
            }

            int d0 = 0, d1 = 0, d2 = 0;
            if (b + 1 < bits) {
                d0 = (r0 >> (b + 1)) & 1;
                d1 = (r1 >> (b + 1)) & 1;
                d2 = (r2 >> (b + 1)) & 1;
            } else if (sym == SymMode::Even) {
                // Mirror copy of row (bits - 1) is row (bits - 1) itself
                d0 = m0; d1 = m1; d2 = m2;
            } else if (sym == SymMode::Odd && bits >= 2) {
                // Mirror copy of row (bits) is row (bits - 2)
                d0 = t0; d1 = t1; d2 = t2;
            }

            const int nbrs = t0 + t1 + t2 + m0 + m2 + d0 + d1 + d2;
            if (nbrs == 3 || (m1 && nbrs == 2)) {
                out |= static_cast<uint16_t>(1u << b);
            }
        }
        return static_cast<int>(out);
    }

    void build_lut() {
        const uint32_t M = 1u << bits;
        const size_t total_keys = static_cast<size_t>(M) * M * M;
        lut_off.assign(total_keys + 1, 0);

        // Pass 1: count valid r2 per (r0, r1, target)
        for (uint32_t r0 = 0; r0 < M; ++r0) {
            for (uint32_t r1 = 0; r1 < M; ++r1) {
                const size_t base = ((static_cast<size_t>(r0) << bits) | r1) << bits;
                for (uint32_t r2 = 0; r2 < M; ++r2) {
                    int tgt = evolve_col(static_cast<uint16_t>(r0),
                                         static_cast<uint16_t>(r1),
                                         static_cast<uint16_t>(r2));
                    if (tgt >= 0) ++lut_off[base + static_cast<size_t>(tgt) + 1];
                }
            }
        }
        for (size_t i = 1; i <= total_keys; ++i) lut_off[i] += lut_off[i - 1];
        lut_vals.resize(lut_off[total_keys]);

        std::vector<uint32_t> cur = lut_off;
        for (uint32_t r0 = 0; r0 < M; ++r0) {
            for (uint32_t r1 = 0; r1 < M; ++r1) {
                const size_t base = ((static_cast<size_t>(r0) << bits) | r1) << bits;
                for (uint32_t r2 = 0; r2 < M; ++r2) {
                    int tgt = evolve_col(static_cast<uint16_t>(r0),
                                         static_cast<uint16_t>(r1),
                                         static_cast<uint16_t>(r2));
                    if (tgt >= 0) {
                        lut_vals[cur[base + static_cast<size_t>(tgt)]++] = static_cast<uint16_t>(r2);
                    }
                }
            }
        }
    }

    // Exact bit-by-bit r2 matcher for arbitrary bits (zero RAM, ~15-50ns per call)
    void match_r2_on_the_fly(uint16_t r0, uint16_t r1, uint16_t target,
                             std::vector<uint16_t>& out) const {
        out.clear();
        auto dfs = [&](auto&& self, int b, uint16_t r2, int prev_r2, int prev_prev_r2) -> void {
            if (b == bits) {
                // Check final row (bits - 1)
                const int row = bits - 1;
                if ((sym == SymMode::None || sym == SymMode::Glide) &&
                    (((r0 >> row) & 1) && ((r1 >> row) & 1) && prev_r2)) {
                    return;
                }
                const int m0 = (r0 >> row) & 1;
                const int m1 = (r1 >> row) & 1;
                const int m2 = prev_r2;
                int t0 = 0, t1 = 0, t2 = 0;
                if (row > 0) {
                    t0 = (r0 >> (row - 1)) & 1;
                    t1 = (r1 >> (row - 1)) & 1;
                    t2 = prev_prev_r2;
                }
                int d0 = 0, d1 = 0, d2 = 0;
                if (sym == SymMode::Even) {
                    d0 = m0; d1 = m1; d2 = m2;
                } else if (sym == SymMode::Odd && bits >= 2) {
                    d0 = t0; d1 = t1; d2 = t2;
                }
                const int nbrs = t0 + t1 + t2 + m0 + m2 + d0 + d1 + d2;
                const int life = (nbrs == 3 || (m1 && nbrs == 2)) ? 1 : 0;
                if (life == ((target >> row) & 1)) {
                    out.push_back(r2);
                }
                return;
            }
            for (int bit = 0; bit <= 1; ++bit) {
                if (b == 0) {
                    if ((r0 & 1) && (r1 & 1) && bit) continue; // Top escape
                    self(self, 1, static_cast<uint16_t>(bit), bit, 0);
                } else {
                    // Check row (b - 1) whose bottom neighbor is bit!
                    const int row = b - 1;
                    const int m0 = (r0 >> row) & 1;
                    const int m1 = (r1 >> row) & 1;
                    const int m2 = prev_r2;
                    int t0 = 0, t1 = 0, t2 = 0;
                    if (row > 0) {
                        t0 = (r0 >> (row - 1)) & 1;
                        t1 = (r1 >> (row - 1)) & 1;
                        t2 = prev_prev_r2;
                    }
                    const int d0 = (r0 >> b) & 1;
                    const int d1 = (r1 >> b) & 1;
                    const int d2 = bit;
                    const int nbrs = t0 + t1 + t2 + m0 + m2 + d0 + d1 + d2;
                    const int life = (nbrs == 3 || (m1 && nbrs == 2)) ? 1 : 0;
                    if (life != ((target >> row) & 1)) continue;
                    self(self, b + 1, static_cast<uint16_t>(r2 | (bit << b)), bit, prev_r2);
                }
            }
        };
        dfs(dfs, 0, 0, 0, 0);
    }

    inline void get_valid_r2(uint16_t r0, uint16_t r1, uint16_t target,
                             const uint16_t*& ptr, uint32_t& cnt,
                             std::vector<uint16_t>& scratch) const {
        if (use_lut) {
            const size_t key = (((static_cast<size_t>(r0) << bits) | r1) << bits) | target;
            const uint32_t b = lut_off[key];
            const uint32_t e = lut_off[key + 1];
            ptr = lut_vals.data() + b;
            cnt = e - b;
        } else {
            match_r2_on_the_fly(r0, r1, target, scratch);
            ptr = scratch.data();
            cnt = static_cast<uint32_t>(scratch.size());
        }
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

struct DBStateHash {
    size_t operator()(const DBState& s) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < MAX_K; ++i) {
            uint64_t v = (static_cast<uint64_t>(s.prev2.c[i]) << 16) | s.prev1.c[i];
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct FrontierNode {
    DBState st;
    uint32_t parent_idx = 0;
    uint32_t score = 0;
};

struct HistoryNode {
    Slice cur;
    uint32_t parent_idx = 0;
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

bool self_test() {
    for (SymMode sm : {SymMode::None, SymMode::Even, SymMode::Odd, SymMode::Glide}) {
        int h = (sm == SymMode::Even) ? 8 : (sm == SymMode::Odd ? 7 : 4);
        ColRules cr;
        cr.init(h, sm);
        const uint32_t M = 1u << cr.bits;
        std::vector<uint16_t> scratch;
        for (uint32_t r0 = 0; r0 < M; ++r0) {
            for (uint32_t r1 = 0; r1 < M; ++r1) {
                for (uint32_t tgt = 0; tgt < M; ++tgt) {
                    const uint16_t* lut_p = nullptr;
                    uint32_t lut_n = 0;
                    cr.get_valid_r2(static_cast<uint16_t>(r0), static_cast<uint16_t>(r1),
                                    static_cast<uint16_t>(tgt), lut_p, lut_n, scratch);
                    cr.match_r2_on_the_fly(static_cast<uint16_t>(r0), static_cast<uint16_t>(r1),
                                           static_cast<uint16_t>(tgt), scratch);
                    std::sort(scratch.begin(), scratch.end());
                    if (scratch.size() != lut_n) return false;
                    for (uint32_t k = 0; k < lut_n; ++k) {
                        if (scratch[k] != lut_p[k]) return false;
                    }
                }
            }
        }
    }
    std::cout << "[self-test] PASS: ColRules LUT & bit-by-bit matcher agree 100% across None/Even/Odd/Glide!\n";
    return true;
}

struct SearchResult {
    std::vector<DiscoveredShip> ships;
    size_t states_explored = 0;
    size_t raw_closures = 0;
    size_t pruned_composites = 0;
    size_t pruned_duplicates = 0;
    bool hit_mem_cap = false;
    double elapsed_ms = 0.0;
};

SearchResult run_debruijn_search(const Config& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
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
    if (cfg.sym == SymMode::Odd && cfg.width % 2 == 0) {
        std::cerr << "--sym=odd requires odd --width.\n";
        return res;
    }
    if (cfg.sym == SymMode::Glide && (P % 2 != 0 || DX % 2 != 0)) {
        std::cerr << "--sym=glide requires even --period and even --dx.\n";
        return res;
    }

    const int K = (cfg.sym == SymMode::Glide) ? (P / 2) : P;
    if (K > MAX_K) {
        std::cerr << "Stored phase count K=" << K << " exceeds MAX_K=" << MAX_K << ".\n";
        return res;
    }

    // Co-moving step schedule for leftward travel (step_dc[t] in {0, 1}, never two adjacent 1s!)
    std::array<int, MAX_K> step_dc{};
    std::vector<int> passA_t, passB_t;
    for (int t = 0; t < K; ++t) {
        int sdc = floor_div((t + 1) * DX, P) - floor_div(t * DX, P);
        step_dc[t] = sdc;
        if (sdc == 0) passA_t.push_back(t);
        else passB_t.push_back(t);
    }

    ColRules rules;
    rules.init(cfg.width, cfg.sym);
    const int bits = rules.bits;
    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    // Hard memory safety budget (bytes): covers history + current frontier + per-depth dedup set
    const size_t max_mem_bytes = std::max<size_t>(64, cfg.max_mem_mb) * 1024ULL * 1024ULL;
    // Cap per-depth candidate buffer across all threads (~1/3 of budget) so no single depth can spike RAM
    const size_t max_cands_per_depth = std::max<size_t>(100000, (max_mem_bytes / 3) / sizeof(FrontierNode));
    const size_t max_frontier_by_mem = std::max<size_t>(50000, (max_mem_bytes / 4) / (sizeof(FrontierNode) + sizeof(DBState) * 2));
    const size_t effective_beam = (cfg.beam > 0) ? std::min(cfg.beam, max_frontier_by_mem) : max_frontier_by_mem;

    // Compact parent-pointer history per depth (only stores current slice + parent_idx!)
    std::vector<std::vector<HistoryNode>> history;
    history.reserve(cfg.max_len + 4);
    history.push_back({HistoryNode{Slice{}, 0}});

    std::vector<FrontierNode> curr_level;
    curr_level.push_back(FrontierNode{});

    std::unordered_set<std::string> seen_canon;

    auto is_zero_slice = [&](const Slice& sl) -> bool {
        for (int t = 0; t < K; ++t) if (sl.c[t] != 0) return false;
        return true;
    };

    auto slice_pop = [&](const Slice& sl) -> uint32_t {
        uint32_t p = 0;
        for (int t = 0; t < K; ++t) p += static_cast<uint32_t>(std::popcount(sl.c[t]));
        return p;
    };

    auto verify_and_add_closure = [&](int depth, uint32_t parent_idx) {
        ++res.raw_closures;
        std::vector<Slice> cols;
        uint32_t idx = parent_idx;
        for (int d = depth - 1; d >= 1; --d) {
            const auto& node = history[d][idx];
            cols.push_back(node.cur);
            idx = node.parent_idx;
        }
        std::reverse(cols.begin(), cols.end());
        // Trim any leading/trailing all-zero columns
        while (!cols.empty() && is_zero_slice(cols.back())) cols.pop_back();
        size_t first_nz = 0;
        while (first_nz < cols.size() && is_zero_slice(cols[first_nz])) ++first_nz;
        if (first_nz >= cols.size()) return;
        const int L = static_cast<int>(cols.size() - first_nz);

        // Extract phase 0 cells, mirrored horizontally so the ship flies RIGHTWARD (+DX, 0)!
        gol_decomp::CellList s0;
        for (int c = 0; c < L; ++c) {
            uint32_t col_mask = rules.expand_full_col(cols[first_nz + c].c[0]);
            int rc_col = L - 1 - c; // Flip left-moving to right-moving (+DX, 0)
            for (int r = 0; r < cfg.width; ++r) {
                if ((col_mask >> r) & 1u) s0.push_back({r, rc_col});
            }
        }
        if (s0.empty()) return;
        std::sort(s0.begin(), s0.end());

        // Independent unbounded infinite-plane verification!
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

        std::vector<gol_decomp::CellList> world_phases;
        world_phases.push_back(s0);
        gol_decomp::CellList cur = s0;
        int true_p = 0, true_dx = 0, true_dy = 0;
        int max_pw = w0, max_ph = h0;
        int min_pop = static_cast<int>(s0.size()), max_pop = min_pop;

        for (int step = 1; step <= P; ++step) {
            cur = gol_decomp::detail::step_cells(cur, gol_decomp::BoundaryMode::Infinite, 0, 0);
            if (cur.empty()) return;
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
                int pop = static_cast<int>(cur.size());
                min_pop = std::min(min_pop, pop);
                max_pop = std::max(max_pop, pop);
            }
        }
        if (true_p == 0 || true_dx != DX || true_dy != 0) return;
        if (cfg.strict_period && true_p != P) return;

        // Exact behavioral decomposition + canonical key deduplication!
        auto dec = gol_decomp::decompose_from_phase0(
            s0, true_p, true_dx, true_dy, gol_decomp::BoundaryMode::Infinite);
        if (cfg.prune_composites && !dec.elementary) {
            ++res.pruned_composites;
            return;
        }
        if (!seen_canon.insert(dec.canon_key).second) {
            ++res.pruned_duplicates;
            return;
        }

        // Choose canonical phase with fewest live cells as phase 0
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
        ship.phases.reserve(true_p);
        for (int k = 0; k < true_p; ++k) {
            int mr, mc, bw, bh;
            ship.phases.push_back(norm_box(world_phases[(best_t + k) % true_p], mr, mc, bw, bh));
        }
        res.ships.push_back(std::move(ship));
    };

    const int max_depth = cfg.max_len + 2;
    size_t total_history_bytes = sizeof(HistoryNode);

    for (int depth = 1; depth <= max_depth; ++depth) {
        if (curr_level.empty()) break;
        if (cfg.max_ships > 0 && res.ships.size() >= cfg.max_ships) break;
        if (total_history_bytes >= max_mem_bytes / 2) {
            res.hit_mem_cap = true;
            break;
        }

        const size_t n_prev = curr_level.size();
        const int nt = (n_prev >= 64) ? num_threads : 1;

        std::vector<std::vector<FrontierNode>> t_next(nt);
        std::vector<std::vector<uint32_t>> t_closures(nt);
        std::atomic<size_t> next_i{0};
        std::atomic<size_t> produced_cands{0};
        std::atomic<bool> depth_capped{false};

        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (int tid = 0; tid < nt; ++tid) {
            workers.emplace_back([&, tid]() {
                auto& out_nodes = t_next[tid];
                auto& out_hits = t_closures[tid];

                std::array<std::vector<uint16_t>, MAX_K> scratch;
                std::array<const uint16_t*, MAX_K> cand_ptr{};
                std::array<uint32_t, MAX_K> cand_cnt{};
                Slice cur_slice;

                while (true) {
                    const size_t begin = next_i.fetch_add(64, std::memory_order_relaxed);
                    if (begin >= n_prev) break;
                    const size_t end = std::min(n_prev, begin + 64);

                    for (size_t idx = begin; idx < end; ++idx) {
                        const auto& st = curr_level[idx].st;
                        const bool hit_cap = depth_capped.load(std::memory_order_relaxed);

                        // Pass A: phases with step_dc == 0 (independent lookups from prev1!)
                        bool dead_a = false;
                        for (int t : passA_t) {
                            const int tn = (t + 1) % K;
                            uint16_t tgt = st.prev1.c[tn];
                            if (cfg.sym == SymMode::Glide && t == K - 1) {
                                tgt = rev_bits16(st.prev1.c[0], bits);
                            }
                            rules.get_valid_r2(st.prev2.c[t], st.prev1.c[t], tgt,
                                               cand_ptr[t], cand_cnt[t], scratch[t]);
                            if (cand_cnt[t] == 0) {
                                dead_a = true;
                                break;
                            }
                        }
                        if (dead_a) continue;

                        // Enumerate Cartesian product of Pass A, then Pass B
                        auto enum_B = [&](auto&& selfB, size_t bi) -> void {
                            if (bi == passB_t.size()) {
                                const bool cur_zero = is_zero_slice(cur_slice);
                                if (depth == 1 && cur_zero) return; // Skip leading vacuum self-loop
                                if (cur_zero && is_zero_slice(st.prev1)) {
                                    // Returned to (0, 0) vacuum -> exact spaceship closure!
                                    out_hits.push_back(static_cast<uint32_t>(idx));
                                    return;
                                }
                                if (hit_cap) return; // Still allow closures above, but stop growing candidates!
                                uint32_t p_cur = slice_pop(cur_slice);
                                uint32_t p_prev = slice_pop(st.prev1);
                                FrontierNode fn;
                                fn.st.prev2 = st.prev1;
                                fn.st.prev1 = cur_slice;
                                fn.parent_idx = static_cast<uint32_t>(idx);
                                fn.score = p_cur * 3u + p_prev * 2u;
                                out_nodes.push_back(fn);
                                if ((out_nodes.size() & 1023u) == 0u) {
                                    if (produced_cands.fetch_add(1024, std::memory_order_relaxed) + 1024 >= max_cands_per_depth) {
                                        depth_capped.store(true, std::memory_order_relaxed);
                                    }
                                }
                                return;
                            }
                            const int t = passB_t[bi];
                            const uint16_t* p = cand_ptr[t];
                            const uint32_t n = cand_cnt[t];
                            for (uint32_t k = 0; k < n; ++k) {
                                cur_slice.c[t] = p[k];
                                selfB(selfB, bi + 1);
                            }
                        };

                        auto enum_A = [&](auto&& selfA, size_t ai) -> void {
                            if (ai == passA_t.size()) {
                                // Pass B: phases with step_dc == 1 (targets just chosen in Pass A!)
                                for (int t : passB_t) {
                                    const int tn = (t + 1) % K;
                                    uint16_t tgt = cur_slice.c[tn];
                                    if (cfg.sym == SymMode::Glide && t == K - 1) {
                                        tgt = rev_bits16(cur_slice.c[0], bits);
                                    }
                                    rules.get_valid_r2(st.prev2.c[t], st.prev1.c[t], tgt,
                                                       cand_ptr[t], cand_cnt[t], scratch[t]);
                                    if (cand_cnt[t] == 0) return;
                                }
                                enum_B(enum_B, 0);
                                return;
                            }
                            const int t = passA_t[ai];
                            const uint16_t* p = cand_ptr[t];
                            const uint32_t n = cand_cnt[t];
                            for (uint32_t k = 0; k < n; ++k) {
                                cur_slice.c[t] = p[k];
                                selfA(selfA, ai + 1);
                            }
                        };

                        enum_A(enum_A, 0);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        if (depth_capped.load()) res.hit_mem_cap = true;

        // Process exact spaceship closures found at this depth
        for (const auto& hits : t_closures) {
            for (uint32_t pidx : hits) {
                verify_and_add_closure(depth, pidx);
                if (cfg.max_ships > 0 && res.ships.size() >= cfg.max_ships) break;
            }
            if (cfg.max_ships > 0 && res.ships.size() >= cfg.max_ships) break;
        }
        if (cfg.max_ships > 0 && res.ships.size() >= cfg.max_ships) break;

        // Per-depth deduplication (allows longer ships like MWSS/HWSS to share tail states with LWSS
        // at later depths, AND keeps hash table memory strictly bounded per depth!)
        std::vector<FrontierNode> next_level;
        {
            size_t est = 0;
            for (const auto& v : t_next) est += v.size();
            std::unordered_set<DBState, DBStateHash> level_seen;
            level_seen.reserve(std::min(est, effective_beam * 2));
            next_level.reserve(std::min(est, effective_beam * 2));

            for (auto& v : t_next) {
                for (auto& fn : v) {
                    if (level_seen.insert(fn.st).second) {
                        next_level.push_back(fn);
                    }
                }
                v.clear();
                v.shrink_to_fit();
            }
        }
        res.states_explored += next_level.size();

        // Adaptive sparsity beam pruning (or memory-ceiling trim)
        if (next_level.size() > effective_beam) {
            if (cfg.beam == 0) res.hit_mem_cap = true;
            std::nth_element(next_level.begin(), next_level.begin() + effective_beam, next_level.end(),
                             [](const FrontierNode& a, const FrontierNode& b) {
                                 return a.score < b.score;
                             });
            next_level.resize(effective_beam);
        }

        // Append compact history slice for parent backtracking
        std::vector<HistoryNode> h_level;
        h_level.reserve(next_level.size());
        for (const auto& fn : next_level) {
            h_level.push_back(HistoryNode{fn.st.prev1, fn.parent_idx});
        }
        total_history_bytes += h_level.size() * sizeof(HistoryNode);
        history.push_back(std::move(h_level));
        curr_level = std::move(next_level);
    }

    std::sort(res.ships.begin(), res.ships.end(), [](const DiscoveredShip& a, const DiscoveredShip& b) {
        if (a.min_pop != b.min_pop) return a.min_pop < b.min_pop;
        int aa = a.width * a.height, ba = b.width * b.height;
        if (aa != ba) return aa < ba;
        return a.canon_key < b.canon_key;
    });

    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " -p PERIOD --dx DX --width H [options]\n\n"
        << "Unlimited-length De Bruijn / Transposition-Table / Beam spaceship search.\n\n"
        << "Options:\n"
        << "  -p, --period P       Spaceship period P (e.g. 3 for c/3, 4 for c/2 or c/4, 10 for c/10)\n"
        << "  --dx N               Orthogonal displacement per period (1 <= dx <= P/2)\n"
        << "  -w, --width H        Transverse ship width / height H (e.g. 8, 9, 11, 12)\n"
        << "  --sym=TYPE           Symmetry: none | even | odd | glide (default: odd)\n"
        << "  --max-len L          Maximum ship length in columns (default: 24)\n"
        << "  --beam K             Adaptive beam width per slice depth (default: 50000; 0 = exact up to mem cap)\n"
        << "  --max-mem-mb M       Hard memory safety cap in MB (default: 512)\n"
        << "  --max-ships M        Stop after finding M unique elementary ships (0 = all, default: 50)\n"
        << "  --no-prune           Keep composite flotillas too\n"
        << "  -o, --output FILE    Export viewer-compatible JSON\n"
        << "  --compact-json       Minify JSON\n"
        << "  --threads N          Worker threads (default: auto)\n"
        << "  --limit N            Max ships to print (default: 15)\n"
        << "  --summary            Print summary only\n"
        << "  --self-test          Verify LUT and bit-by-bit matcher agreement\n";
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
        } else if (a == "--max-mem-mb" && i + 1 < argc) {
            cfg.max_mem_mb = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (a.rfind("--max-mem-mb=", 0) == 0) {
            cfg.max_mem_mb = static_cast<size_t>(std::stoull(a.substr(13)));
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
    std::cout << ")\n";
    std::cout << "====================================================================\n";
    std::cout << "De Bruijn states explored   : " << res.states_explored
              << (res.hit_mem_cap ? " [capped by --max-mem-mb]" : "") << "\n";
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
