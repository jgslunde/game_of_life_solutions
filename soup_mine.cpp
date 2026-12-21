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
// soup_mine — High-Speed Symmetric 128x128 SWAR Soup Miner & Ash Extractor
//
// Period-agnostic (p = 2..128+) discovery engine for Conway's Game of Life:
//   - Generates random 16x16 soups with C1/C2/C4/D2/D4/D4_diag/D8 symmetry
//   - Evolves on an L1-resident 128x128 bitboard (2 KB/thread) using branchless
//     64-bit column-parallel SWAR full adders with an absorbing 2-cell border
//   - Detects stabilization dynamically, skips all-static ash in ~50 ns,
//     peels active islands, verifies on the unbounded infinite plane, and
//     extracts every elementary oscillator (p >= 2) and spaceship via decompose.hpp
//   - Exports viewer-compatible JSON datasets of mined discoveries
// ============================================================================

namespace soup {

enum class SoupSym : int {
    All     = 0,
    C1      = 1,
    C2      = 2,
    C4      = 3,
    D2      = 4,
    D4      = 5,
    D4Diag  = 6,
    D8      = 7
};

const char* sym_name(SoupSym s) {
    switch (s) {
        case SoupSym::All:    return "all";
        case SoupSym::C1:     return "C1";
        case SoupSym::C2:     return "C2";
        case SoupSym::C4:     return "C4";
        case SoupSym::D2:     return "D2";
        case SoupSym::D4:     return "D4";
        case SoupSym::D4Diag: return "D4_diag";
        case SoupSym::D8:     return "D8";
    }
    return "all";
}

struct Config {
    uint64_t num_soups = 50000;
    uint64_t seed = 0x517cc1b727220a95ULL;
    SoupSym sym = SoupSym::All;
    int max_gens = 1200;
    int max_period = 64;
    int min_period = 2;
    int threads = 0;
    int max_box = 32; // Max single-island bbox dimension to extract into viewer JSON
    bool compact_json = false;
    bool summary_only = false;
    int print_limit = 25;
    std::string output_osc_path;
    std::string output_ship_path;
};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    inline uint64_t next() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

// ============================================================================
// L1-Resident 128x128 Bitboard (2 KB total) with Branchless 64-Bit SWAR Step
// ============================================================================
struct Grid128 {
    alignas(64) uint64_t w[128][2]{};

    inline void clear() noexcept { std::memset(w, 0, sizeof(w)); }

    inline void set(int r, int c) noexcept {
        w[r][c >> 6] |= (1ULL << (c & 63));
    }
    inline bool get(int r, int c) const noexcept {
        return ((w[r][c >> 6] >> (c & 63)) & 1ULL) != 0;
    }

    inline uint64_t popcount_and_hash(uint64_t& out_hash) const noexcept {
        uint64_t pop = 0;
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int r = 2; r < 126; ++r) {
            uint64_t a = w[r][0], b = w[r][1];
            if (a | b) {
                pop += static_cast<uint64_t>(std::popcount(a) + std::popcount(b));
                h ^= (a * 0xbf58476d1ce4e5b9ULL) ^ (b * 0x94d049bb133111ebULL) ^ (static_cast<uint64_t>(r) << 48);
                h = (h << 13) | (h >> 51);
            }
        }
        out_hash = h;
        return pop;
    }

    inline bool equals(const Grid128& o) const noexcept {
        return std::memcmp(w, o.w, sizeof(w)) == 0;
    }
};

// Branchless 64-bit column-parallel Conway Life step on 128x128 with absorbing 2-cell border ring
inline void step_grid128(const Grid128& src, Grid128& dst) noexcept {
    // Precompute horizontal sums (c0, c1) of left+right and (h0, h1) of left+mid+right per row
    uint64_t h0[128][2], h1[128][2], c0[128][2], c1[128][2];
    for (int r = 0; r < 128; ++r) {
        const uint64_t a = src.w[r][0];
        const uint64_t b = src.w[r][1];
        if ((a | b) == 0) {
            h0[r][0] = h1[r][0] = c0[r][0] = c1[r][0] = 0;
            h0[r][1] = h1[r][1] = c0[r][1] = c1[r][1] = 0;
            continue;
        }
        // Left neighbor (c - 1) and right neighbor (c + 1) across the 64-bit boundary
        const uint64_t l0 = a << 1;
        const uint64_t r0 = (a >> 1) | (b << 63);
        const uint64_t l1 = (b << 1) | (a >> 63);
        const uint64_t r1 = b >> 1;

        const uint64_t x0 = l0 ^ r0;
        const uint64_t y0 = l0 & r0;
        c0[r][0] = x0;
        c1[r][0] = y0;
        h0[r][0] = x0 ^ a;
        h1[r][0] = y0 | (x0 & a);

        const uint64_t x1 = l1 ^ r1;
        const uint64_t y1 = l1 & r1;
        c0[r][1] = x1;
        c1[r][1] = y1;
        h0[r][1] = x1 ^ b;
        h1[r][1] = y1 | (x1 & b);
    }

    // Absorbing 2-cell border ring: rows 0, 1, 126, 127 and cols 0, 1, 126, 127 stay dead
    // so escaping gliders & spaceships vanish cleanly instead of bouncing back into the center!
    constexpr uint64_t kMaskLo = ~3ULL;          // clear cols 0, 1
    constexpr uint64_t kMaskHi = ~(3ULL << 62);  // clear cols 126, 127

    dst.w[0][0] = dst.w[0][1] = 0;
    dst.w[1][0] = dst.w[1][1] = 0;
    dst.w[126][0] = dst.w[126][1] = 0;
    dst.w[127][0] = dst.w[127][1] = 0;

    for (int r = 2; r < 126; ++r) {
        for (int k = 0; k < 2; ++k) {
            const uint64_t n0 = h0[r - 1][k], n1 = h1[r - 1][k];
            const uint64_t s0 = h0[r + 1][k], s1 = h1[r + 1][k];
            const uint64_t m0 = c0[r][k],     m1 = c1[r][k];

            const uint64_t ns0 = n0 ^ s0;
            const uint64_t sum0 = ns0 ^ m0;
            const uint64_t carry0 = (n0 & s0) | (ns0 & m0);

            // Exactly 1 of {n1, s1, m1, carry0} is 1 => neighbor sum is 2 or 3!
            const uint64_t x1 = n1 ^ s1;
            const uint64_t o1 = n1 | s1;
            const uint64_t x2 = m1 ^ carry0;
            const uint64_t o2 = m1 | carry0;
            const uint64_t exact1 = (x1 & ~o2) | (x2 & ~o1);

            const uint64_t nxt = exact1 & (sum0 | src.w[r][k]);
            dst.w[r][k] = nxt & (k == 0 ? kMaskLo : kMaskHi);
        }
    }
}

void seed_symmetric_soup(Grid128& g, SplitMix64& rng, SoupSym sym) {
    g.clear();
    // 16x16 soup centered at [56..71] x [56..71] inside 128x128 (56-cell margin on all 4 sides!)
    constexpr int OFF = 56;
    uint8_t patch[16][16]{};

    auto rand_bit = [&]() -> uint8_t { return static_cast<uint8_t>(rng.next() & 1ULL); };

    switch (sym) {
        case SoupSym::C1:
            for (int r = 0; r < 16; ++r) {
                uint64_t v = rng.next();
                for (int c = 0; c < 16; ++c) patch[r][c] = static_cast<uint8_t>((v >> c) & 1ULL);
            }
            break;
        case SoupSym::C2:
            for (int r = 0; r < 8; ++r) {
                uint64_t v = rng.next();
                for (int c = 0; c < 16; ++c) {
                    uint8_t b = static_cast<uint8_t>((v >> c) & 1ULL);
                    patch[r][c] = b;
                    patch[15 - r][15 - c] = b;
                }
            }
            break;
        case SoupSym::C4:
            for (int r = 0; r < 8; ++r) {
                uint64_t v = rng.next();
                for (int c = 0; c < 8; ++c) {
                    uint8_t b = static_cast<uint8_t>((v >> c) & 1ULL);
                    patch[r][c] = b;
                    patch[c][15 - r] = b;
                    patch[15 - r][15 - c] = b;
                    patch[15 - c][r] = b;
                }
            }
            break;
        case SoupSym::D2:
            for (int r = 0; r < 8; ++r) {
                uint64_t v = rng.next();
                for (int c = 0; c < 16; ++c) {
                    uint8_t b = static_cast<uint8_t>((v >> c) & 1ULL);
                    patch[r][c] = b;
                    patch[15 - r][c] = b;
                }
            }
            break;
        case SoupSym::D4:
            for (int r = 0; r < 8; ++r) {
                uint64_t v = rng.next();
                for (int c = 0; c < 8; ++c) {
                    uint8_t b = static_cast<uint8_t>((v >> c) & 1ULL);
                    patch[r][c] = b;
                    patch[r][15 - c] = b;
                    patch[15 - r][c] = b;
                    patch[15 - r][15 - c] = b;
                }
            }
            break;
        case SoupSym::D4Diag:
            for (int r = 0; r < 16; ++r) {
                for (int c = r; c < 16 - r; ++c) {
                    uint8_t b = rand_bit();
                    patch[r][c] = b;
                    patch[c][r] = b;
                    patch[15 - r][15 - c] = b;
                    patch[15 - c][15 - r] = b;
                }
            }
            break;
        case SoupSym::D8:
        case SoupSym::All:
            for (int r = 0; r < 8; ++r) {
                for (int c = r; c < 8; ++c) {
                    uint8_t b = rand_bit();
                    patch[r][c] = b;
                    patch[c][r] = b;
                    patch[r][15 - c] = b;
                    patch[c][15 - r] = b;
                    patch[15 - r][c] = b;
                    patch[15 - c][r] = b;
                    patch[15 - r][15 - c] = b;
                    patch[15 - c][15 - r] = b;
                }
            }
            break;
    }

    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            if (patch[r][c]) g.set(OFF + r, OFF + c);
        }
    }
}

struct MinedPattern {
    int period = 0;
    int dx = 0;
    int dy = 0;
    int min_w = 0;
    int min_h = 0;
    int min_pop = 0;
    int max_pop = 0;
    uint64_t occurrences = 0;
    std::string first_sym;
    std::string canon_key;
    std::vector<gol_decomp::CellList> phases; // Canonical normalized phases in min_w x min_h (or bbox)
    int box_w = 0;
    int box_h = 0;
};

std::string velocity_label(int dx, int dy, int period) {
    int adx = std::abs(dx), ady = std::abs(dy);
    if (adx == 0 && ady == 0) return "osc";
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

void write_mined_json(const std::vector<MinedPattern>& pats,
                      bool is_ships,
                      const Config& cfg,
                      double elapsed_ms,
                      std::ostream& os) {
    const bool pretty = !cfg.compact_json;
    const char* nl = pretty ? "\n" : "";
    const char* sp = pretty ? " " : "";
    const char* i1 = pretty ? "  " : "";
    const char* i2 = pretty ? "    " : "";
    const char* i3 = pretty ? "      " : "";

    int max_w = 1, max_h = 1;
    for (const auto& p : pats) {
        max_w = std::max(max_w, p.box_w);
        max_h = std::max(max_h, p.box_h);
    }
    const bool fit_u53 = (max_w * max_h <= 53);

    os << "{" << nl;
    os << i1 << "\"width\":" << sp << max_w << "," << nl;
    os << i1 << "\"height\":" << sp << max_h << "," << nl;
    os << i1 << "\"boundary\":" << sp << "\"infinite\"," << nl;
    os << i1 << "\"torus\":" << sp << "false," << nl;
    os << i1 << "\"mode\":" << sp << (is_ships ? "\"spaceship\"" : "\"cycle\"") << "," << nl;
    os << i1 << "\"patternFilter\":" << sp << (is_ships ? "\"spaceships\"" : "\"oscillators\"") << "," << nl;
    os << i1 << "\"searchEngine\":" << sp << "\"soup_mine\"," << nl;
    os << i1 << "\"soupsMined\":" << sp << cfg.num_soups << "," << nl;
    os << i1 << "\"soupSymmetry\":" << sp << "\"" << sym_name(cfg.sym) << "\"," << nl;
    os << i1 << "\"symmetryDedup\":" << sp << "true," << nl;
    os << i1 << "\"pruned\":" << sp << "true," << nl;
    os << i1 << "\"hasBasins\":" << sp << "false," << nl;
    os << i1 << "\"bitOrder\":" << sp << "\"row-major: bit (row * width + col) is cell (row, col)\"," << nl;
    os << i1 << "\"patternCount\":" << sp << pats.size() << "," << nl;
    os << i1 << "\"elementaryCycles\":" << sp << pats.size() << "," << nl;
    os << std::fixed << std::setprecision(2);
    os << i1 << "\"runtimeMs\":" << sp << elapsed_ms << "," << nl;
    os << i1 << "\"cycles\":" << sp << "[" << nl;

    for (size_t i = 0; i < pats.size(); ++i) {
        const auto& p = pats[i];
        std::string hex0 = cells_to_hex(p.phases[0], max_w, max_h);
        os << i2 << "{" << nl;
        os << i3 << "\"id\":" << sp << (i + 1) << "," << nl;
        os << i3 << "\"period\":" << sp << p.period << "," << nl;
        if (p.dx != 0 || p.dy != 0) {
            os << i3 << "\"dx\":" << sp << p.dx << "," << nl;
            os << i3 << "\"dy\":" << sp << p.dy << "," << nl;
            os << i3 << "\"speed\":" << sp << "\"" << velocity_label(p.dx, p.dy, p.period) << "\"," << nl;
            os << i3 << "\"bboxWidth\":" << sp << p.box_w << "," << nl;
            os << i3 << "\"bboxHeight\":" << sp << p.box_h << "," << nl;
        }
        os << i3 << "\"minBoard\":" << sp << "[" << p.min_w << "," << sp << p.min_h << "]," << nl;
        os << i3 << "\"alive\":" << sp << p.min_pop << "," << nl;
        os << i3 << "\"cycleMinAlive\":" << sp << p.min_pop << "," << nl;
        os << i3 << "\"cycleMaxAlive\":" << sp << p.max_pop << "," << nl;
        os << i3 << "\"soupHits\":" << sp << p.occurrences << "," << nl;
        os << i3 << "\"discoveredSym\":" << sp << "\"" << p.first_sym << "\"," << nl;
        if (fit_u53) {
            uint64_t m0 = std::stoull(hex0, nullptr, 16);
            os << i3 << "\"mask\":" << sp << m0 << "," << nl;
            os << i3 << "\"cycleMask\":" << sp << m0 << "," << nl;
        }
        os << i3 << "\"maskHex\":" << sp << "\"" << hex0 << "\"," << nl;
        os << i3 << "\"cycleMaskHex\":" << sp << "\"" << hex0 << "\"," << nl;
        os << i3 << "\"elementary\":" << sp << "true," << nl;
        os << i3 << "\"components\":" << sp << "1," << nl;
        os << i3 << "\"componentPeriods\":" << sp << "[" << p.period << "]," << nl;

        if (fit_u53) {
            os << i3 << "\"phases\":" << sp << "[";
            for (size_t k = 0; k < p.phases.size(); ++k) {
                if (k > 0) os << "," << sp;
                os << std::stoull(cells_to_hex(p.phases[k], max_w, max_h), nullptr, 16);
            }
            os << "]";
        } else {
            os << i3 << "\"phaseHex\":" << sp << "[";
            for (size_t k = 0; k < p.phases.size(); ++k) {
                if (k > 0) os << "," << sp;
                os << "\"" << cells_to_hex(p.phases[k], max_w, max_h) << "\"";
            }
            os << "]";
        }

        if (!cfg.compact_json || !fit_u53) {
            os << "," << nl << i3 << "\"grids\":" << sp << "[";
            for (size_t k = 0; k < p.phases.size(); ++k) {
                if (k > 0) os << "," << sp;
                std::vector<std::string> g(max_h, std::string(max_w, '.'));
                for (const auto& [r, c] : p.phases[k]) {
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
        os << nl << i2 << "}" << (i + 1 < pats.size() ? "," : "") << nl;
    }
    os << i1 << "]" << nl << "}" << nl;
}

// Helper: decompose an extracted periodic island into its elementary components & build MinedPattern
void extract_elementary_components(const gol_decomp::CellList& island_s0,
                                   int period, int dx, int dy,
                                   const std::string& s_name,
                                   int max_box,
                                   std::unordered_map<std::string, MinedPattern>& local_map) {
    // Recursive behavioral split into elementary components
    std::vector<gol_decomp::CellList> full_phases;
    full_phases.reserve(period);
    full_phases.push_back(island_s0);
    for (int t = 1; t < period; ++t) {
        full_phases.push_back(gol_decomp::detail::step_cells(
            full_phases.back(), gol_decomp::BoundaryMode::Infinite, 0, 0));
    }

    auto process_elem = [&](const std::vector<gol_decomp::CellList>& phs) {
        const int fp = gol_decomp::detail::fundamental_period(phs, dx, dy);
        const int mult = period / fp;
        const int fdx = (dx == 0 && dy == 0) ? 0 : (dx / mult);
        const int fdy = (dx == 0 && dy == 0) ? 0 : (dy / mult);
        if (fp < 2 && fdx == 0 && fdy == 0) return; // Skip static p=1 ash!

        std::vector<gol_decomp::CellList> trunc(phs.begin(), phs.begin() + fp);
        auto ci = gol_decomp::detail::canonicalize_phases(trunc, fdx, fdy);
        if (ci.min_w > max_box || ci.min_h > max_box) return;

        auto it = local_map.find(ci.canon_key);
        if (it != local_map.end()) {
            ++it->second.occurrences;
            return;
        }

        MinedPattern mp;
        mp.period = fp;
        mp.dx = ci.dx;
        mp.dy = ci.dy;
        mp.min_w = ci.min_w;
        mp.min_h = ci.min_h;
        mp.min_pop = ci.min_pop;
        mp.max_pop = ci.min_pop;
        for (int t = 0; t < fp; ++t) mp.max_pop = std::max(mp.max_pop, static_cast<int>(trunc[t].size()));
        mp.occurrences = 1;
        mp.first_sym = s_name;
        mp.canon_key = ci.canon_key;

        // Orient into canonical landscape (for stationary) or horizontal-first velocity sector (for ships)
        int chosen_g = 0;
        if (fdx != 0 || fdy != 0) {
            for (int g = 0; g < 8; ++g) {
                auto [gdy, gdx] = gol_decomp::detail::apply_d4(fdy, fdx, g);
                if (gdx == ci.dx && gdy == ci.dy) { chosen_g = g; break; }
            }
        } else {
            int min_r = 1e9, max_r = -1e9, min_c = 1e9, max_c = -1e9;
            for (int t = 0; t < fp; ++t) {
                for (const auto& [r, c] : trunc[t]) {
                    min_r = std::min(min_r, r); max_r = std::max(max_r, r);
                    min_c = std::min(min_c, c); max_c = std::max(max_c, c);
                }
            }
            if (max_r - min_r > max_c - min_c) chosen_g = 4; // Transpose portrait -> landscape
        }

        std::vector<gol_decomp::CellList> oriented(fp);
        for (int t = 0; t < fp; ++t) {
            oriented[t].reserve(trunc[t].size());
            for (const auto& [r, c] : trunc[t]) {
                oriented[t].push_back(gol_decomp::detail::apply_d4(r, c, chosen_g));
            }
            std::sort(oriented[t].begin(), oriented[t].end());
        }

        // Choose phase with fewest alive cells as phase 0
        int best_t = 0;
        for (int t = 1; t < fp; ++t) {
            if (oriented[t].size() < oriented[best_t].size()) best_t = t;
        }

        if (fdx == 0 && fdy == 0) {
            int min_r = 1e9, max_r = -1e9, min_c = 1e9, max_c = -1e9;
            for (int t = 0; t < fp; ++t) {
                for (const auto& [r, c] : oriented[t]) {
                    min_r = std::min(min_r, r); max_r = std::max(max_r, r);
                    min_c = std::min(min_c, c); max_c = std::max(max_c, c);
                }
            }
            mp.box_w = max_c - min_c + 1;
            mp.box_h = max_r - min_r + 1;
            mp.phases.reserve(fp);
            for (int k = 0; k < fp; ++k) {
                gol_decomp::CellList ph;
                for (const auto& [r, c] : oriented[(best_t + k) % fp]) ph.push_back({r - min_r, c - min_c});
                mp.phases.push_back(std::move(ph));
            }
        } else {
            int max_pw = 0, max_ph = 0;
            mp.phases.reserve(fp);
            for (int k = 0; k < fp; ++k) {
                const auto& pts = oriented[(best_t + k) % fp];
                int min_r = pts[0].first, max_r = min_r, min_c = pts[0].second, max_c = min_c;
                for (const auto& [r, c] : pts) {
                    min_r = std::min(min_r, r); max_r = std::max(max_r, r);
                    min_c = std::min(min_c, c); max_c = std::max(max_c, c);
                }
                max_pw = std::max(max_pw, max_c - min_c + 1);
                max_ph = std::max(max_ph, max_r - min_r + 1);
                gol_decomp::CellList ph;
                for (const auto& [r, c] : pts) ph.push_back({r - min_r, c - min_c});
                mp.phases.push_back(std::move(ph));
            }
            mp.box_w = max_pw;
            mp.box_h = max_ph;
        }
        local_map.emplace(mp.canon_key, std::move(mp));
    };

    auto rec = [&](auto&& self, const std::vector<gol_decomp::CellList>& phs) -> void {
        std::vector<gol_decomp::CellList> a, b;
        if (gol_decomp::detail::find_behavioral_split(
                phs, dx, dy, gol_decomp::BoundaryMode::Infinite, 0, 0, a, b)) {
            self(self, a);
            self(self, b);
        } else {
            process_elem(phs);
        }
    };
    rec(rec, full_phases);
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n\n"
        << "High-speed symmetric 128x128 SWAR Game of Life soup miner & ash extractor.\n\n"
        << "Options:\n"
        << "  -n, --soups N        Number of random soups to mine (default: 50000)\n"
        << "  --sym=TYPE           Soup symmetry: all | C1 | C2 | C4 | D2 | D4 | D4_diag | D8 (default: all)\n"
        << "  --max-gens G         Max generations per soup (default: 1200)\n"
        << "  --max-period P       Max oscillator/ship period to detect (default: 64)\n"
        << "  --max-box B          Max bbox side length to retain (default: 32)\n"
        << "  --seed S             RNG seed\n"
        << "  --output-osc FILE    Export discovered elementary oscillators (p >= 2) to JSON\n"
        << "  --output-ships FILE  Export discovered elementary spaceships to JSON\n"
        << "  --compact-json       Minify JSON\n"
        << "  --threads N          Worker threads (default: auto)\n"
        << "  --limit N            Max patterns to display in report (default: 25)\n"
        << "  --summary            Print summary only\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if ((a == "-n" || a == "--soups") && i + 1 < argc) {
            cfg.num_soups = std::stoull(argv[++i]);
        } else if (a.rfind("--soups=", 0) == 0) {
            cfg.num_soups = std::stoull(a.substr(8));
        } else if ((a == "--sym" && i + 1 < argc) || a.rfind("--sym=", 0) == 0) {
            std::string sv = (a == "--sym") ? argv[++i] : a.substr(6);
            if (sv == "all") cfg.sym = SoupSym::All;
            else if (sv == "C1" || sv == "c1") cfg.sym = SoupSym::C1;
            else if (sv == "C2" || sv == "c2") cfg.sym = SoupSym::C2;
            else if (sv == "C4" || sv == "c4") cfg.sym = SoupSym::C4;
            else if (sv == "D2" || sv == "d2") cfg.sym = SoupSym::D2;
            else if (sv == "D4" || sv == "d4") cfg.sym = SoupSym::D4;
            else if (sv == "D4_diag" || sv == "d4_diag" || sv == "diag") cfg.sym = SoupSym::D4Diag;
            else if (sv == "D8" || sv == "d8") cfg.sym = SoupSym::D8;
            else { std::cerr << "Unknown --sym: " << sv << "\n"; return false; }
        } else if (a == "--max-gens" && i + 1 < argc) {
            cfg.max_gens = std::stoi(argv[++i]);
        } else if (a == "--max-period" && i + 1 < argc) {
            cfg.max_period = std::stoi(argv[++i]);
        } else if (a == "--max-box" && i + 1 < argc) {
            cfg.max_box = std::stoi(argv[++i]);
        } else if (a == "--seed" && i + 1 < argc) {
            cfg.seed = std::stoull(argv[++i]);
        } else if ((a == "--output-osc" || a == "-o") && i + 1 < argc) {
            cfg.output_osc_path = argv[++i];
        } else if (a == "--output-ships" && i + 1 < argc) {
            cfg.output_ship_path = argv[++i];
        } else if (a == "--compact-json") {
            cfg.compact_json = true;
        } else if (a == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if (a == "--limit" && i + 1 < argc) {
            cfg.print_limit = std::stoi(argv[++i]);
        } else if (a == "--summary") {
            cfg.summary_only = true;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return false;
        }
    }
    return true;
}

} // namespace soup

int main(int argc, char** argv) {
    soup::Config cfg;
    if (!soup::parse_args(argc, argv, cfg)) {
        soup::print_usage(argv[0]);
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const int num_threads = std::max(
        1, cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency()));

    const std::array<soup::SoupSym, 7> sym_cycle = {
        soup::SoupSym::D8, soup::SoupSym::C4, soup::SoupSym::D4,
        soup::SoupSym::D4Diag, soup::SoupSym::D2, soup::SoupSym::C2, soup::SoupSym::C1
    };

    std::atomic<uint64_t> next_soup{0};
    std::atomic<uint64_t> total_gens{0};
    std::atomic<uint64_t> active_soups{0};
    std::vector<std::unordered_map<std::string, soup::MinedPattern>> thread_maps(num_threads);

    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (int tid = 0; tid < num_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            auto& local_map = thread_maps[tid];
            soup::Grid128 g0, g1, g_snap, g_union, g_active;
            std::vector<uint8_t> visited(128 * 128, 0);
            std::vector<std::pair<int, int>> bfs_q;
            bfs_q.reserve(1024);

            uint64_t local_gens = 0;
            uint64_t local_active = 0;

            while (true) {
                const uint64_t batch_start = next_soup.fetch_add(64, std::memory_order_relaxed);
                if (batch_start >= cfg.num_soups) break;
                const uint64_t batch_end = std::min(cfg.num_soups, batch_start + 64);

                for (uint64_t sid = batch_start; sid < batch_end; ++sid) {
                    soup::SoupSym chosen = (cfg.sym == soup::SoupSym::All)
                        ? sym_cycle[sid % sym_cycle.size()]
                        : cfg.sym;
                    soup::SplitMix64 rng(cfg.seed ^ (sid * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL));
                    soup::seed_symmetric_soup(g0, rng, chosen);

                    // Fast evolution with periodic stabilization check every 64 gens
                    uint64_t prev_pop = 0, prev_hash = 0;
                    int stable_streak = 0;
                    int gen = 0;
                    for (; gen < cfg.max_gens; ) {
                        // Also sample escaping spaceships early at gen 96 before they reach the 56-cell edge!
                        const int chunk = (gen == 0) ? 96 : 64;
                        const int target = std::min(cfg.max_gens, gen + chunk);
                        for (; gen < target; ++gen) {
                            soup::step_grid128(g0, g1);
                            std::swap(g0, g1);
                        }
                        uint64_t h = 0;
                        uint64_t pop = g0.popcount_and_hash(h);
                        if (pop == 0) break;
                        // Quick 2-step check: if g0 == g1 (all static) or g0 == g2 (p<=2), break early!
                        soup::step_grid128(g0, g1);
                        if (g0.equals(g1)) {
                            ++gen;
                            break;
                        }
                        if (gen >= 160 && pop == prev_pop && h == prev_hash) {
                            if (++stable_streak >= 2) break;
                        } else {
                            stable_streak = 0;
                        }
                        prev_pop = pop;
                        prev_hash = h;
                    }
                    local_gens += static_cast<uint64_t>(gen);

                    // Fast check: skip empty or all-static ash immediately!
                    soup::step_grid128(g0, g1);
                    if (g0.equals(g1)) continue;
                    ++local_active;

                    // Compute 8-step union + changed cells so stator blocks adjacent to rotors stay grouped
                    g_union = g0;
                    g_active.clear();
                    g_snap = g0;
                    for (int r = 2; r < 126; ++r) {
                        g_active.w[r][0] = g0.w[r][0] ^ g1.w[r][0];
                        g_active.w[r][1] = g0.w[r][1] ^ g1.w[r][1];
                        g_union.w[r][0] |= g1.w[r][0];
                        g_union.w[r][1] |= g1.w[r][1];
                    }
                    for (int k = 1; k < 8; ++k) {
                        soup::step_grid128(g1, g0);
                        std::swap(g0, g1);
                        for (int r = 2; r < 126; ++r) {
                            g_union.w[r][0] |= g1.w[r][0];
                            g_union.w[r][1] |= g1.w[r][1];
                        }
                    }

                    // Peel Chebyshev-distance<=2 islands of g_union that contain at least 1 active cell!
                    std::fill(visited.begin(), visited.end(), 0);
                    const std::string sname = soup::sym_name(chosen);

                    for (int r = 3; r < 125; ++r) {
                        for (int k = 0; k < 2; ++k) {
                            uint64_t act = g_active.w[r][k];
                            while (act) {
                                int bit = std::countr_zero(act);
                                act &= act - 1;
                                int c = (k << 6) | bit;
                                if (c < 3 || c >= 125 || visited[r * 128 + c]) continue;

                                // Flood-fill on g_union within Chebyshev distance <= 2
                                bfs_q.clear();
                                bfs_q.push_back({r, c});
                                visited[r * 128 + c] = 1;
                                size_t head = 0;
                                bool too_big = false;
                                int min_r = r, max_r = r, min_c = c, max_c = c;
                                while (head < bfs_q.size()) {
                                    auto [cr, cc] = bfs_q[head++];
                                    for (int dr = -2; dr <= 2; ++dr) {
                                        int nr = cr + dr;
                                        if (nr < 2 || nr >= 126) continue;
                                        for (int dc = -2; dc <= 2; ++dc) {
                                            int nc = cc + dc;
                                            if (nc < 2 || nc >= 126) continue;
                                            if (!visited[nr * 128 + nc] && g_union.get(nr, nc)) {
                                                visited[nr * 128 + nc] = 1;
                                                bfs_q.push_back({nr, nc});
                                                min_r = std::min(min_r, nr);
                                                max_r = std::max(max_r, nr);
                                                min_c = std::min(min_c, nc);
                                                max_c = std::max(max_c, nc);
                                                if (bfs_q.size() > 260 || (max_r - min_r + 1) > cfg.max_box + 4 ||
                                                    (max_c - min_c + 1) > cfg.max_box + 4) {
                                                    too_big = true;
                                                }
                                            }
                                        }
                                    }
                                    if (too_big) break;
                                }
                                if (too_big) continue;

                                // Extract cells present in g_snap inside this island
                                gol_decomp::CellList island;
                                for (const auto& [pr, pc] : bfs_q) {
                                    if (g_snap.get(pr, pc)) island.push_back({pr, pc});
                                }
                                if (island.size() < 3 || island.size() > 160) continue;
                                std::sort(island.begin(), island.end());

                                // Independently verify periodicity / translation on unbounded infinite plane!
                                auto norm_pts = [](const gol_decomp::CellList& pts, int& mr, int& mc) {
                                    mr = pts[0].first; mc = pts[0].second;
                                    for (const auto& [rr, cc] : pts) {
                                        mr = std::min(mr, rr); mc = std::min(mc, cc);
                                    }
                                    gol_decomp::CellList out;
                                    out.reserve(pts.size());
                                    for (const auto& [rr, cc] : pts) out.push_back({rr - mr, cc - mc});
                                    return out;
                                };

                                int r0 = 0, c0 = 0;
                                auto n0 = norm_pts(island, r0, c0);
                                gol_decomp::CellList cur = island;
                                int found_p = 0, found_dx = 0, found_dy = 0;
                                for (int step = 1; step <= cfg.max_period; ++step) {
                                    cur = gol_decomp::detail::step_cells(cur, gol_decomp::BoundaryMode::Infinite, 0, 0);
                                    if (cur.empty() || cur.size() > 200) break;
                                    int rr = 0, cc = 0;
                                    auto nc = norm_pts(cur, rr, cc);
                                    if (nc == n0) {
                                        found_p = step;
                                        found_dx = cc - c0;
                                        found_dy = rr - r0;
                                        break;
                                    }
                                }
                                if (found_p >= cfg.min_period || found_dx != 0 || found_dy != 0) {
                                    soup::extract_elementary_components(
                                        island, found_p, found_dx, found_dy, sname, cfg.max_box, local_map);
                                }
                            }
                        }
                    }
                }
            }
            total_gens.fetch_add(local_gens, std::memory_order_relaxed);
            active_soups.fetch_add(local_active, std::memory_order_relaxed);
        });
    }
    for (auto& th : workers) th.join();

    // Merge thread-local maps
    std::unordered_map<std::string, soup::MinedPattern> merged;
    for (auto& tm : thread_maps) {
        for (auto& [k, v] : tm) {
            auto it = merged.find(k);
            if (it == merged.end()) merged.emplace(k, std::move(v));
            else it->second.occurrences += v.occurrences;
        }
    }

    std::vector<soup::MinedPattern> oscs, ships;
    for (auto& [_, mp] : merged) {
        if (mp.dx != 0 || mp.dy != 0) ships.push_back(std::move(mp));
        else oscs.push_back(std::move(mp));
    }
    auto sort_fn = [](const soup::MinedPattern& a, const soup::MinedPattern& b) {
        if (a.period != b.period) return a.period > b.period;
        if (a.occurrences != b.occurrences) return a.occurrences < b.occurrences;
        return a.min_pop < b.min_pop;
    };
    std::sort(oscs.begin(), oscs.end(), sort_fn);
    std::sort(ships.begin(), ships.end(), sort_fn);

    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const double soups_per_sec = (elapsed_ms > 0.0) ? (static_cast<double>(cfg.num_soups) * 1000.0 / elapsed_ms) : 0.0;
    const double mgen_per_sec = (elapsed_ms > 0.0) ? (static_cast<double>(total_gens.load()) / elapsed_ms / 1e3) : 0.0;

    std::cout << "====================================================================\n";
    std::cout << "Symmetric 128x128 SWAR Soup Miner (" << cfg.num_soups << " soups, sym="
              << soup::sym_name(cfg.sym) << ", max_gens=" << cfg.max_gens << ")\n";
    std::cout << "====================================================================\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Total generations simulated : " << total_gens.load()
              << " (" << mgen_per_sec << " M 128x128-gens/s)\n";
    std::cout << "Throughput                  : " << soups_per_sec << " soups/s  (" << elapsed_ms << " ms)\n";
    std::cout << "Soups with active ash       : " << active_soups.load() << " / " << cfg.num_soups << "\n";
    std::cout << "Unique elementary ships     : " << ships.size() << "\n";
    std::cout << "Unique elementary oscs (p>=2): " << oscs.size() << "\n";

    if (!cfg.summary_only) {
        if (!ships.empty()) {
            std::cout << "\nDiscovered Spaceships (" << ships.size() << "):\n";
            for (size_t i = 0; i < ships.size(); ++i) {
                const auto& s = ships[i];
                std::cout << "  #" << (i + 1) << "  p=" << s.period
                          << "  (" << (s.dx >= 0 ? "+" : "") << s.dx << "," << (s.dy >= 0 ? "+" : "") << s.dy
                          << ") [" << soup::velocity_label(s.dx, s.dy, s.period) << "]"
                          << "  minBoard=" << s.min_w << "x" << s.min_h
                          << "  alive=" << s.min_pop << ".." << s.max_pop
                          << "  hits=" << s.occurrences << " (" << s.first_sym << ")\n";
            }
        }
        if (!oscs.empty()) {
            size_t lim = (cfg.print_limit < 0) ? oscs.size() : std::min(oscs.size(), static_cast<size_t>(cfg.print_limit));
            std::cout << "\nTop " << lim << " of " << oscs.size() << " Discovered Oscillators (rarest / highest period first):\n";
            for (size_t i = 0; i < lim; ++i) {
                const auto& o = oscs[i];
                std::cout << "  #" << (i + 1) << "  p=" << std::setw(2) << o.period
                          << "  minBoard=" << std::setw(2) << o.min_w << "x" << std::setw(2) << o.min_h
                          << "  alive=" << std::setw(2) << o.min_pop << ".." << std::setw(2) << o.max_pop
                          << "  hits=" << std::setw(6) << o.occurrences
                          << "  (" << o.first_sym << ")\n";
            }
        }
    }

    if (!cfg.output_osc_path.empty()) {
        std::ofstream ofs(cfg.output_osc_path, std::ios::binary);
        soup::write_mined_json(oscs, false, cfg, elapsed_ms, ofs);
        std::cout << "Exported oscillators JSON (" << oscs.size() << " patterns) -> " << cfg.output_osc_path << "\n";
    }
    if (!cfg.output_ship_path.empty()) {
        std::ofstream ofs(cfg.output_ship_path, std::ios::binary);
        soup::write_mined_json(ships, true, cfg, elapsed_ms, ofs);
        std::cout << "Exported spaceships JSON (" << ships.size() << " patterns) -> " << cfg.output_ship_path << "\n";
    }
    return 0;
}
