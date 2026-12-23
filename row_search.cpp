// row_search.cpp - spaceship search that places one row of one phase per step (B3/S23).
//
// The ship moves "up" by `shift` rows every `period` generations. Let row(y, t) be row y at
// generation t. Because the ship repeats itself, only t = 0..period-1 is needed. We put all these
// rows in one long sequence s[0], s[1], s[2], ... with
//
//     N(y, t) = period*y + shift*t + t div (period/g),      g = gcd(period, shift)
//
// This numbering has two useful properties:
//   * The rows above and below row N in the same generation are s[N - period] and s[N + period].
//   * The same row one generation later is s[N + later], with 0 < later < period.
// The Game of Life rule therefore reads
//
//     life(above = s[N-period], middle = s[N], below = s[N+period]) = s[N + later]
//
// When rows are placed in order, everything except `below` is known, so each step only has to find
// the rows `below` that satisfy the rule. The last 2*period rows are all that matters for the
// future (the "window"). A ship is complete when the window contains only dead rows.
//
// There are two search methods:
//   * Depth first (the default, see struct DepthFirst): every thread extends one partial ship at a
//     time. It is fast and needs little memory. The computer needs AVX-512 (VBMI2) instructions.
//   * Breadth first (--breadth-first, see Search::run): all partial ships of N rows are extended to
//     N+1 rows, and partial ships with equal windows are merged. When there are many, those that
//     cannot be continued for some more rows (the lookahead) are dropped. If there are still more
//     than `--beam` partial ships, only those with the fewest live cells are kept, and the search
//     is reported as incomplete.
// Partial ships that can only become a group of independent smaller ships are dropped (see
// "Connected parts" below).
//
// Diagonal ships (--shear 1) use a strip that follows the direction of travel: each row of the
// strip starts one cell further right than the row above it. With --shear -1 each row starts one
// cell further left. That strip lies across the direction of travel and moves with the ship,
// 2*shift cells per period. It is meant for diagonal ships that are short but wide. A third way is
// an upright strip that moves `drift` cells along the rows per period (--drift). It is best for
// ships in a small box.
//
// Sideways searches (--sideways) are for ships that are short but can be very wide. Here the ship
// moves along the rows, to the left, and the strip moves with it. The strip only needs to be as
// wide as the ship is long. All generations of one row are placed before the next row: N(y, t) =
// period*y + t. The row after the last generation is then the first one again, period-1 places
// back, so that `later` is negative there.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>

#include "decompose.hpp"

#if defined(__AVX512VBMI2__) && defined(__AVX512VBMI__) && defined(__AVX512BW__)                   \
    && defined(__AVX512DQ__) && defined(__AVX512VL__)
#define DEPTH_FIRST
#endif

using Row = uint32_t;  // One row of the strip, bit i = cell i. Symmetric strips store half of it.
// Mirror symmetry around a cell (odd) or an edge (even), and glide symmetry. Gutter is odd symmetry
// with a middle cell that is always dead: nothing can be born there, because its number of live
// neighbours is always even.
enum class Sym { None, Odd, Even, Glide, Gutter };

struct Config {
    int period = 3, shift = 1, width = 10, shear = 0, drift = 0;
    bool sideways = false;
    Sym sym = Sym::None;
    size_t beam = 1'000'000;    // Breadth first: largest number of partial ships kept per step
    double step_time = 10;      // Breadth first: seconds that one step may spend on looking ahead
    // Breadth first: work limit of one lookahead test; undecided cases are kept
    int budget = 500;
    int max_cells = 60;         // Largest mean number of live cells per generation
    int max_rows = 100;         // Longest ship, in rows of one generation
    size_t max_ships = 200'000;
    double time_limit = 1e9;    // Seconds
    int threads = 0;
    bool verbose = false, breadth_first = false;
    double table_gb = 4;        // Depth first: memory for the table of windows
    // Depth first: the first `front_rows` rows of the ship have this shorter period (0: no such
    // limit)
    int front_period = 0;
    int front_rows = 4;
    std::string score = "total", output;

    // See struct DiagonalRows. Glide symmetry: sym = Glide
    bool diagonal_rows = false, diagonal_mirror = false;

    bool stores_half() const {
        return sym == Sym::Odd || sym == Sym::Even || sym == Sym::Gutter || diagonal_mirror;
    }
    int stored_cells() const {
        if (diagonal_rows) return diagonal_mirror ? (width + 1) / 4 : width / 2;
        return sym == Sym::Odd ? (width + 1) / 2 : stores_half() ? width / 2 : width;
    }
    // How many rows the ship moves in `period` generations. A diagonal row has a constant sum of
    // row and column
    int rows_moved() const { return diagonal_rows && sym != Sym::Glide ? 2 * shift : shift; }
};

// ------------------------------------------------------------------------------------------------
// Finding all rows `below` with life(above, middle, below) = next
// ------------------------------------------------------------------------------------------------
struct RowSolver {
    // The strip is handled in chunks of 4 cells. Bit (16*left + x) of an entry of `chunk_ok` tells
    // whether the 4 cells x of `below` are allowed, given the 2 cells `left` just before them.
    std::vector<uint64_t> chunk_ok = std::vector<uint64_t>(1 << 16);
    std::vector<uint64_t> allowed;  // Per chunk: no live cells outside the strip, and mirror symmetry
    uint64_t ends_in[16];           // Entries whose last 2 cells are in the given set
    int middle_start = 0, below_start = 0;  // Where the strip starts in these rows, relative to `above`
    int above_start = 0;                    // Not 0 if `next` or `below` can start before `above`
    int last_cell = 0;                      // Where the strip ends in `below`
    // Only for a gutter: like chunk_ok, but for the first chunk
    std::vector<uint64_t> gutter_ok;
    Sym sym = Sym::None;

    void init(const Config& cfg, int stored_bits) {
        above_start = cfg.sideways || cfg.drift ? 1 : cfg.shear < 0 ? 2 : 0;
        middle_start = above_start + cfg.shear;
        below_start = above_start + 2 * cfg.shear;
        sym = cfg.sym;
        // Index: the 4 cells of `next` whose neighbourhood ends inside the chunk, then 6 cells of
        // `above` and
        // 6 cells of `middle` (from 2 before the chunk to its end).
        for (int index = 0; index < (1 << 16); ++index) {
            const int next = index & 15, above = (index >> 4) & 63, middle = index >> 10;
            for (int below = 0; below < 64; ++below) {
                bool ok = true;
                for (int i = 0; i < 4 && ok; ++i) {
                    const int alive = (middle >> (i + 1)) & 1;
                    const int n = std::popcount(unsigned((above >> i) & 7)) + std::popcount(unsigned((middle >> i) & 7))
                                + std::popcount(unsigned((below >> i) & 7)) - alive;
                    ok = (n == 3 || (n == 2 && alive)) == ((next >> i) & 1);
                }
                if (ok) chunk_ok[index] |= 1ULL << (16 * (below & 3) + (below >> 2));
            }
        }
        // Bit 0 of `next` belongs to the gutter. It does not matter what is born there
        if (sym == Sym::Gutter)
            for (int index = 0; index < (1 << 16); ++index)
                gutter_ok.push_back(chunk_ok[index] | chunk_ok[index ^ 1]);
        for (int set = 0; set < 16; ++set) {
            ends_in[set] = 0;
            for (int bit = 0; bit < 64; ++bit) if ((set >> ((bit & 15) >> 2)) & 1) ends_in[set] |= 1ULL << bit;
        }
        const int first = below_start, last = first + stored_bits - 1;
        last_cell = last + 1;
        // Two extra cells after the strip make sure that nothing is born outside it
        allowed.assign((std::max(above_start, below_start) + stored_bits + 5) / 4, 0);
        for (size_t q = 0; q < allowed.size(); ++q) {
            for (int bit = 0; bit < 64; ++bit) {
                const int x = bit & 15, left = bit >> 4;
                bool ok = true;
                for (int i = 0; i < 4; ++i) if ((x >> i) & 1) ok &= int(4 * q) + i >= first && int(4 * q) + i <= last;
                if (q == 0 && sym == Sym::Odd) ok &= left == (((x >> 2) & 1) | (((x >> 1) & 1) << 1));
                else if (q == 0 && sym == Sym::Even) ok &= left == (((x >> 1) & 1) | ((x & 1) << 1));
                else if (q == 0) ok &= left == 0;
                if (ok) allowed[q] |= 1ULL << bit;
            }
        }
    }

    // Adds the two cells before the strip: dead, or the mirror image
    uint64_t pad(uint64_t row) const {
        if (sym == Sym::Odd) return (row << 2) | (row & 2) | ((row >> 2) & 1);
        if (sym == Sym::Even) return (row << 2) | ((row & 1) << 1) | ((row >> 1) & 1);
        return row << 2;
    }

    // Fills `choices` with the entries that lead to a full solution. Returns false if there is
    // none. `next` must already be moved to its place in the strip (see Search::as_next).
    bool solve(Row above, Row middle, Row next, uint64_t* choices) const {
        const uint64_t a = pad(uint64_t(above) << above_start), m = pad(uint64_t(middle) << middle_start), n = pad(next) >> 1;
        int reachable = 15;  // Set of `left` values from which the rest of the row can be completed
        for (int q = int(allowed.size()) - 1; q >= 0; --q) {
            const std::vector<uint64_t>& table = q == 0 && sym == Sym::Gutter ? gutter_ok
                                                                              : chunk_ok;
            const uint64_t ok = table[((n >> 4 * q) & 15) | (((a >> 4 * q) & 63) << 4)
                                      | (((m >> 4 * q) & 63) << 10)]
                                & allowed[q] & ends_in[reachable];
            choices[q] = ok;
            reachable = int((ok & 0xFFFF) != 0) | int((ok & 0xFFFF0000) != 0) << 1
                      | int((ok & 0xFFFF00000000) != 0) << 2 | int((ok >> 48) != 0) << 3;
            if (!reachable) return false;
        }
        return true;
    }

    bool solvable(Row above, Row middle, Row next) const {
        uint64_t choices[12];
        return solve(above, middle, next, choices);
    }

    // Calls visit(below) for every solution with at most max_bits live bits until visit returns
    // true
    template <class Visit>
    bool walk(const uint64_t* choices, size_t q, int left, uint64_t below, int max_bits, Visit& visit) const {
        if (max_bits < 0) return false;
        if (q == allowed.size()) return visit(Row(below >> below_start));
        for (uint32_t left_ok = (choices[q] >> (16 * left)) & 0xFFFF; left_ok; left_ok &= left_ok - 1) {
            const uint64_t x = std::countr_zero(left_ok);
            if (walk(choices, q + 1, int(x >> 2), below | (x << (4 * q)), max_bits - std::popcount(x), visit)) return true;
        }
        return false;
    }

    template <class Visit>
    bool for_each(Row above, Row middle, Row next, int max_bits, Visit&& visit) const {
        uint64_t choices[12];
        if (!solve(above, middle, next, choices)) return false;
        for (int left = 0; left < 4; ++left) if (walk(choices, 0, left, 0, max_bits, visit)) return true;
        return false;
    }

#ifdef DEPTH_FIRST
    // The part of the table that belongs to the rows `above` and `middle`, for list() and
    // list_all()
    struct Lines { const uint64_t* chunk[8]; };
    Lines lines(Row above, Row middle) const {
        Lines result;
        const uint64_t a = pad(uint64_t(above) << above_start),
                       m = pad(uint64_t(middle) << middle_start);
        for (size_t q = 0; q < allowed.size(); ++q) {
            const std::vector<uint64_t>& table = q == 0 && sym == Sym::Gutter ? gutter_ok
                                                                              : chunk_ok;
            result.chunk[q] = &table[(((a >> 4 * q) & 63) << 4) | (((m >> 4 * q) & 63) << 10)];
        }
        return result;
    }

    // Writes all solutions with at most max_bits live cells to `out`. Returns their number, or a
    // number above `limit` if there are more. `out` needs space for limit + 16 values, and `work`
    // for twice as many.
    int list(const Lines& lines, Row next, int max_bits, Row* out, int limit, Row* work) const {
        uint64_t choices[8];
        const uint64_t n = pad(next) >> 1;
        int reachable = 15;
        for (int q = int(allowed.size()) - 1; q >= 0; --q) {
            choices[q] = lines.chunk[q][(n >> 4 * q) & 15] & allowed[q] & ends_in[reachable];
            const __m128i groups = _mm_cvtsi64_si128(int64_t(choices[q]));
            reachable = int(_cvtmask8_u32(_mm_test_epi16_mask(groups, groups)));
        }
        if (!reachable || max_bits < 0) return 0;
        const __m512i cells = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                                                15);
        const int n_chunks = (last_cell + 3) / 4;
        Row *from = work, *to = n_chunks == 1 ? out : work + limit + 16;
        int found = 0;
        // Cells before the strip: dead, or the mirror image
        for (uint64_t left = choices[0]; left; left >>= 16) {
            const uint32_t ok = uint32_t(left & 0xFFFF);
            const __m512i value = n_chunks == 1 ? _mm512_srli_epi32(cells, below_start) : cells;
            _mm512_storeu_si512(to + found, _mm512_maskz_compress_epi32(_cvtu32_mask16(ok), value));
            found += std::popcount(ok);
        }
        for (int q = 1; q < n_chunks; ++q) {
            std::swap(from, to);
            if (q == n_chunks - 1) to = out;
            const __m512i here = _mm512_slli_epi32(cells, 4 * q);
            const int move = q == n_chunks - 1 ? below_start : 0;
            int n_new = 0;
            for (int i = 0; i < found; ++i) {
                const uint32_t ok = uint32_t(choices[q] >> (16 * (from[i] >> (4 * q - 2))))
                                    & 0xFFFF;
                const __m512i value = _mm512_srli_epi32(
                    _mm512_or_si512(here, _mm512_set1_epi32(int(from[i]))), move);
                _mm512_storeu_si512(to + n_new,
                                    _mm512_maskz_compress_epi32(_cvtu32_mask16(ok), value));
                n_new += std::popcount(ok);
                if (n_new > limit) return n_new;
            }
            found = n_new;
        }
        if (max_bits < last_cell && found <= limit) {
            int kept = 0;
            for (int i = 0; i < found; ++i)
                if (std::popcount(out[i]) <= max_bits) out[kept++] = out[i];
            found = kept;
        }
        return found;
    }

    // The same for several rows `next` at once, without a limit on the live cells. The solutions
    // for next[c] are out[end[c-1]] to out[end[c]-1]. Returns their total number, or -1 if there
    // are more than 64 (then `end` and `out` are not complete).
    int list_all(const Lines& lines, const Row* next, int n_next, Row* out, uint8_t* end) const {
        const int n_all = int(allowed.size()), n_chunks = (last_cell + 3) / 4;
        uint64_t choices[64][8];
        for (int c = 0; c < n_next; ++c) {
            const uint64_t n = pad(next[c]) >> 1;
            uint64_t ends = ~0ULL;
            for (int q = n_all - 1; q >= 0; --q) {
                const uint64_t ok = lines.chunk[q][(n >> 4 * q) & 15] & allowed[q] & ends;
                choices[c][q] = ok;
                constexpr uint64_t low = 0x7FFF7FFF7FFF7FFFULL;
                // Which of the 4 groups of 16 bits are not 0?
                ends = ends_in[_pext_u64(((ok & low) + low) | ok, ~low)];
            }
        }
        const __m512i cells = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                                                15);
        alignas(64) Row value[2][64 + 16], owner[2][64 + 16];
        int found = 0;
        for (int c = 0; c < n_next; ++c) {
            for (uint64_t left = choices[c][0]; left; left >>= 16) {
                const uint32_t ok = uint32_t(left & 0xFFFF);
                _mm512_storeu_si512(value[0] + found,
                                    _mm512_maskz_compress_epi32(_cvtu32_mask16(ok), cells));
                _mm512_storeu_si512(owner[0] + found, _mm512_set1_epi32(c));
                found += std::popcount(ok);
            }
            if (found > 64) return -1;
            end[c] = uint8_t(found);
        }
        for (int q = 1; q < n_chunks; ++q) {
            const Row *from = value[(q - 1) % 2], *from_owner = owner[(q - 1) % 2];
            Row *to = value[q % 2], *to_owner = owner[q % 2];
            const __m512i here = _mm512_slli_epi32(cells, 4 * q);
            int n_new = 0;
            for (int i = 0; i < found; ++i) {
                const Row c = from_owner[i];
                const uint32_t ok = uint32_t(choices[c][q] >> (16 * (from[i] >> (4 * q - 2))))
                                    & 0xFFFF;
                _mm512_storeu_si512(to + n_new,
                                    _mm512_maskz_compress_epi32(
                                        _cvtu32_mask16(ok),
                                        _mm512_or_si512(here, _mm512_set1_epi32(int(from[i])))));
                _mm512_storeu_si512(to_owner + n_new, _mm512_set1_epi32(int(c)));
                n_new += std::popcount(ok);
                if (n_new > 64) return -1;
                end[c] = uint8_t(n_new);
            }
            found = n_new;
        }
        const Row* last = value[(n_chunks - 1) % 2];
        for (int b = 0; b < found; b += 16)
            _mm512_store_si512(out + b,
                               _mm512_srli_epi32(_mm512_load_si512(last + b), below_start));
        return found;
    }
#endif
};

// ------------------------------------------------------------------------------------------------
// The row sequence of one (period, shift)
// ------------------------------------------------------------------------------------------------
struct Search {
    Config cfg;
    RowSolver solver;
    int P, bits;
    std::vector<int> later;     // later[N mod P]: distance to the same row one generation later
    std::vector<char> flipped;  // flipped[N mod P]: that row is stored mirrored (glide symmetry)
    std::vector<int> next_start;  // next_start[N mod P]: where the strip starts one generation later
    std::vector<std::vector<int>> known_checks;  // Distances d for which row N completes the rule at N-d
    // chain[N mod P]: distances from row N to the same row 1, 2, ... generations later, as long as
    // the rows that determine them are known before row N is placed
    std::vector<std::vector<int>> chain;

    explicit Search(const Config& c) : cfg(c), P(c.period) {
        bits = cfg.stored_cells();
        solver.init(cfg, bits);
        reversed16.assign(1 << 16, 0);
        for (int i = 0; i < (1 << 16); ++i) for (int b = 0; b < 16; ++b) reversed16[i] |= ((i >> b) & 1) << (15 - b);
        const int shift = cfg.rows_moved(), g = std::gcd(P, shift);
        later.resize(P); flipped.assign(P, 0); known_checks.resize(P);
        next_start.resize(P);
        // The strip moves `drift` cells in P generations, at most one at a time
        const int drift = cfg.sideways ? cfg.shift : cfg.shear < 0 ? 2 * cfg.shift : cfg.drift;
        for (int t = 0; t < P; ++t) {
            const int tie = t / (P / g), here = cfg.sideways ? t : shift * t + tie;
            const int there = t + 1 < P ? shift * (t + 1) + (t + 1) / (P / g) : P * shift;
            later[here % P] = !cfg.sideways ? there - here : t + 1 < P ? 1 : -(P - 1);
            flipped[here % P] = cfg.sym == Sym::Glide && t + 1 == P;
            next_start[here % P] = solver.middle_start - (drift * (t + 1) / P - drift * t / P);
        }
        chain.resize(P);
        for (int n = 0; n < P; ++n) {
            int d = later[n];
            if (d < 0) continue;  // Row N+later is already there when row N is placed, see is_closed()
            known_checks[(n + d) % P].push_back(d);
            while (d > 0 && d + later[(n + d) % P] < P) {  // Row d is determined by rows d-2P, d-P and d-P+later
                chain[n].push_back(d);
                d += later[(n + d) % P];
            }
        }
    }

    std::vector<uint16_t> reversed16;  // All 16-bit numbers with their bits in reverse order
    Row mirrored(Row row) const {
        return ((Row(reversed16[row & 0xFFFF]) << 16) | reversed16[row >> 16]) >> (32 - bits);
    }

    int cells(Row row) const {
        if (cfg.sym == Sym::Odd) return 2 * std::popcount(row) - int(row & 1);
        return cfg.stores_half() ? 2 * std::popcount(row) : std::popcount(row);
    }

    // Without mirror symmetry, every partial ship has a mirror image with the same future. Only one
    // is tried.
    bool use_mirror() const {
        return cfg.shear == 0 && cfg.drift == 0 && !cfg.sideways && !cfg.diagonal_rows
               && (cfg.sym == Sym::None || cfg.sym == Sym::Glide);
    }

    // A row as the result of the rule for row number n (mod P)
    Row as_next(Row row, int n) const { return (flipped[n] ? mirrored(row) : row) << next_start[n]; }

    // Sideways: does the last generation of a row fit the first generation, one period later?
    bool is_closed(const Row* w, int n, Row row, int here) const {
        if (later[(n + here) % P] > 0 || here == P - 1) return true;  // here = P-1: row N itself is the first one
        return solver.solvable(w[P + here], row, as_next(w[P + here + 1], (n + here) % P));
    }

    // Possible values of the next few generations of one row. Each generation only has to fit the
    // one before it, so for every value we can remember whether the generations after it can be
    // completed. The values do not depend on row N, so this work is shared by all candidates for
    // row N.
    struct Future {
        static constexpr int max_values = 1000;  // With more values the test is skipped (it rarely fails)
        struct Generation { int n; Row value[max_values]; char state[max_values]; } generation[20];
        Future() { for (Generation& g : generation) g.n = -1; }  // Leaves the large arrays untouched
    };

    // Can `row`, at distance `here` from row N, be followed by generations g, g+1, ... of the
    // chain?
    bool has_future(Future& future, const Row* w, int n, Row row, int here, size_t g) const {
        const std::vector<int>& links = chain[n];
        if (g == links.size()) return is_closed(w, n, row, here);
        auto& next = future.generation[g];
        const int d = links[g];
        if (next.n < 0) {
            next.n = 0;
            solver.for_each(w[d], w[P + d], as_next(w[P + d + later[(n + d) % P]], (n + d) % P), 32, [&](Row r) {
                if (next.n == Future::max_values) { ++next.n; return true; }
                next.value[next.n] = r;
                next.state[next.n++] = 0;
                return false;
            });
        }
        if (next.n > Future::max_values) return true;
        for (int i = 0; i < next.n; ++i) {
            if (next.state[i] == 2) continue;  // 0: not tested yet, 1: can be completed, 2: cannot
            if (!solver.solvable(w[P + here], row, as_next(next.value[i], (n + here) % P))) continue;
            if (!next.state[i]) next.state[i] = has_future(future, w, n, next.value[i], d, g + 1) ? 1 : 2;
            if (next.state[i] == 1) return true;
        }
        return false;
    }

    // w[0..2P-1] is the window before row N. Calls visit(x) for every possible row N with at most
    // max_bits live bits, with w[2P] = x.
    template <class Visit>
    bool next_rows(Row* w, int N, int max_bits, Visit&& visit) const {
        const int n = N % P;  // Row N is `below` for row N-P, which has the same n
        const int L = later[n], after = P + L + later[(n + L + P) % P];
        Future future;
        return solver.for_each(w[0], w[P], as_next(w[P + L], n), max_bits, [&](Row x) {
            w[2 * P] = x;
            for (int d : known_checks[n]) {
                const int c = ((n - d) % P + P) % P;
                if (!solver.solvable(w[P - d], w[2 * P - d], as_next(x, c))) return false;
            }
            if (after == 2 * P) {  // Row N itself decides which values the next generation can have
                const bool fits = solver.for_each(w[L], w[P + L], as_next(w[after], (n + L) % P), 32, [&](Row r) {
                    return solver.solvable(w[P], x, as_next(r, n));
                });
                if (!fits) return false;
            } else if (!has_future(future, w, n, x, 0, 0)) return false;
            return visit(x);
        });
    }

    // True if the window can be continued for `depth` more rows (or if the work budget runs out)
    bool can_continue(Row* w, int N, int depth, int& budget) const {
        if (depth == 0 || --budget < 0) return true;
        return next_rows(w, N, 32, [&](Row) { return can_continue(w + 1, N + 1, depth - 1, budget); });
    }

    void run();
#ifdef DEPTH_FIRST
    void run_depth_first();
#endif
    void report(const std::vector<Row>& rows, std::ofstream& out);

    struct LiveCells { int x[2500], row_start[50]; };  // Live cells of at most 2P+1 = 49 rows
    void join_next(const LiveCells& c, int* group, int N, int low, int from, int to) const;
    int next_links(const Row* w, int N, uint32_t links, bool mirror) const;

    std::unordered_set<std::string> seen;  // Canonical keys of the ships found so far
    std::atomic<size_t> n_ships{0};
};

// Connected parts. A pattern can consist of parts that do not influence each other, such as two
// gliders side by side. These are separate ships. The search is for single ships, so it drops a
// partial ship when one part is finished and another one is not. Parts are connected
//   1. if a cell of one part is alive and has a live cell of the other part in its neighbourhood
//   one
//      generation earlier, or
//   2. if they have cells in the same neighbourhood, and its centre is dead one generation later
//   because
//      it has 4 or more live neighbours.
// In all other cases every part develops in the same way without the others.

// `group` holds linked lists: following it from any cell ends at the cell that stands for its group
static int find_group(int* group, int i) {
    while (group[i] != i) i = group[i] = group[group[i]];
    return i;
}

// Rule 1 for all pairs of rows where the first one is at least `low` and the second one is in
// from..to. Row 0 of the list is row N of the sequence, or any other row with the same N mod P.
void Search::join_next(const LiveCells& c, int* group, int N, int low, int from, int to) const {
    for (int row = low; row <= to; ++row) {
        const int n = (N + row) % P;
        for (int down = -1; down <= 1; ++down) {
            const int next = row + later[n] + down * P, second = std::max(row, next);
            if (next < low || second < from || second > to) continue;
            const int moved = solver.middle_start - next_start[n] - down * cfg.shear;
            for (int i = c.row_start[row]; i < c.row_start[row + 1]; ++i) {
                const int x = (flipped[n] ? bits - 1 - c.x[i] : c.x[i]) + moved;
                for (int j = c.row_start[next]; j < c.row_start[next + 1]; ++j)
                    if (std::abs(c.x[j] - x) <= 1) group[find_group(group, i)] = find_group(group, j);
            }
        }
    }
}

// Connections through rows that have left the window are stored in `links`: number the parts that
// are connected by rule 1 inside the window in the order of their first cells, then 4 bits of
// `links` per part give the group it belongs to. 0 means that everything is connected. w[0..2P-1]
// is the window before row N, `links` belongs to it, and w[2P] is row N. Returns the links of the
// next window (or of its mirror image), or -1 if one part is finished and others are not.
int Search::next_links(const Row* w, int N, uint32_t links, bool mirror) const {
    LiveCells c;
    int n_cells = 0;
    for (int row = 0; row <= 2 * P; ++row) {
        c.row_start[row] = n_cells;
        for (Row left = w[row]; left; left &= left - 1) {
            const int i = std::countr_zero(left);
            c.x[n_cells++] = i;
            if (cfg.sym == Sym::Odd && i > 0) c.x[n_cells++] = -i;
            if (cfg.sym == Sym::Even) c.x[n_cells++] = -1 - i;
            if (cfg.sym == Sym::Gutter) c.x[n_cells++] = -2 - i;
        }
    }
    c.row_start[2 * P + 1] = n_cells;
    const int n_old = c.row_start[2 * P];

    int group[2500], part[2500], number[2500];
    for (int i = 0; i < n_cells; ++i) group[i] = links == 0 && i < n_old ? 0 : i;
    if (links != 0) {
        join_next(c, group, N, 0, 0, 2 * P - 1);
        for (int i = 0; i < n_old; ++i) { part[i] = find_group(group, i); number[i] = -1; }
        int n_parts = 0, first_cell[16];
        std::fill(first_cell, first_cell + 16, -1);
        for (int i = 0; i < n_old; ++i) {
            if (number[part[i]] >= 0) continue;
            number[part[i]] = n_parts;
            int& first = first_cell[(links >> (4 * n_parts++)) & 15];
            if (first < 0) first = i;
            else group[find_group(group, i)] = find_group(group, first);
        }
    }
    join_next(c, group, N, 0, 2 * P, 2 * P);

    // Rule 2 for the neighbourhoods in rows 0, P and 2P (above, middle, below)
    int count[80] = {};  // Live neighbours of the cells of the middle row, count[i] is for column i - 35
    for (int down = -1; down <= 1; ++down) {
        for (int i = c.row_start[P + down * P]; i < c.row_start[P + down * P + 1]; ++i) {
            const int x = c.x[i] + down * cfg.shear + 35;
            ++count[x - 1]; ++count[x + 1];
            if (down) ++count[x];
        }
    }
    for (int x = 0; x < 80; ++x) {
        if (count[x] < 4) continue;
        int first = -1;
        for (int down = -1; down <= 1; ++down) {
            for (int i = c.row_start[P + down * P]; i < c.row_start[P + down * P + 1]; ++i) {
                if (std::abs(c.x[i] + down * cfg.shear + 35 - x) > 1) continue;
                if (first < 0) first = i;
                group[find_group(group, i)] = find_group(group, first);
            }
        }
    }

    // A group without cells after row 0 is finished
    for (int i = 0; i < n_cells; ++i) number[i] = 0;
    for (int i = c.row_start[1]; i < n_cells; ++i) number[find_group(group, i)] = 1;
    int n_groups = 0, n_finished = 0;
    for (int i = 0; i < n_cells; ++i) if (group[i] == i) { ++n_groups; n_finished += !number[i]; }
    if (n_groups <= 1) return 0;
    if (n_finished) return -1;

    int group_number[2500], n_parts = 0, n_numbers = 0, next = 0;
    for (int i = 0; i < n_cells; ++i) { part[i] = i; number[i] = group_number[i] = -1; }
    join_next(c, part, N, 1, 1, 2 * P);
    for (int row = 1; row <= 2 * P; ++row) {
        for (int k = c.row_start[row]; k < c.row_start[row + 1]; ++k) {
            const int i = mirror ? c.row_start[row] + c.row_start[row + 1] - 1 - k : k;
            const int p = find_group(part, i), g = find_group(group, i);
            if (number[p] >= 0) continue;
            if (n_parts == 8) return 0;  // Too many parts to store. Treating them as connected loses nothing
            number[p] = n_parts;
            if (group_number[g] < 0) group_number[g] = n_numbers++;
            next |= group_number[g] << (4 * n_parts++);
        }
    }
    return next;
}

// Rebuild the ship from its rows. If it is one connected object, verify it by plain simulation and
// write one JSON line.
void Search::report(const std::vector<Row>& rows, std::ofstream& out) {
    using namespace gol_decomp;
    using detail::step_cells, detail::translate_cells;
    CellList start;
    for (int N = 0; N < int(rows.size()); N += P) {  // Generation 0 is rows 0, P, 2P, ...
        const int y = N / P;
        for (int i = 0; i < bits; ++i) {
            if (!((rows[N] >> i) & 1)) continue;
            if (cfg.diagonal_rows) {
                const int d = 2 * i + y % 2;
                start.push_back({(y + d) / 2, (y - d) / 2});
                if (cfg.diagonal_mirror && d > 0) start.push_back({(y - d) / 2, (y + d) / 2});
                continue;
            }
            start.push_back({y, i + cfg.shear * y});
            if (cfg.sym == Sym::Odd && i > 0) start.push_back({y, -i});
            if (cfg.sym == Sym::Even) start.push_back({y, -1 - i});
            if (cfg.sym == Sym::Gutter) start.push_back({y, -2 - i});
        }
    }
    std::sort(start.begin(), start.end());  // step_cells() needs sorted cells
    if (start.empty()) return;
    auto corner = [](const CellList& c) {
        Cell lo = c[0];
        for (const auto& [y, x] : c) lo = {std::min(lo.first, y), std::min(lo.second, x)};
        return lo;
    };
    auto shape = [&](const CellList& c) {
        CellList s = translate_cells(c, -corner(c).first, -corner(c).second);
        std::sort(s.begin(), s.end());
        return s;
    };
    const CellList start_shape = shape(start);
    CellList now = start, smallest = start;
    int period = 0, dy = 0, dx = 0;
    size_t total = 0;
    for (int t = 1; t <= 2 * P && !period; ++t) {
        total += now.size();
        now = step_cells(now, BoundaryMode::Infinite, 0, 0);
        if (now.empty()) break;
        if (now.size() < smallest.size()) smallest = now;
        if (now.size() == start.size() && shape(now) == start_shape) {
            period = t; dy = corner(now).first - corner(start).first; dx = corner(now).second - corner(start).second;
        }
    }
    const int full = cfg.sym == Sym::Glide ? 2 * P : P;
    const int moved = cfg.diagonal_rows ? cfg.shift : cfg.shift * (full / P);
    if (!period || full % period || dy * (full / period) != (cfg.sideways ? 0 : -moved)
        || dx * (full / period)
               != (cfg.sideways || cfg.shear || cfg.diagonal_rows ? -moved : -cfg.drift)) {
#pragma omp critical(report)
        std::cerr << "WARNING: a result failed verification\n";
        return;
    }
    const DecompResult parts = decompose_from_phase0(start, period, dx, dy, BoundaryMode::Infinite);
    if (parts.components != 1) return;
    #pragma omp critical(report)
    if (seen.insert(parts.canon_key).second) {
        ++n_ships;
        out << "{\"period\": " << period << ", \"dx\": " << dx << ", \"dy\": " << dy << ", \"alive\": " << smallest.size()
            << ", \"mean\": " << double(total) / period << ", \"cells\": [";
        const CellList s = shape(smallest);
        for (size_t i = 0; i < s.size(); ++i) out << (i ? "," : "") << "[" << s[i].first << "," << s[i].second << "]";
        out << "]}\n" << std::flush;
    }
}

void Search::run() {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    // A partial ship: window and links (together the key), parent, total number of cells
    const int W = 2 * P, K = W + 1, stride = K + 2;
    const uint32_t cell_limit = uint32_t(cfg.max_cells * P), no_parent = UINT32_MAX;
    const int n_threads = omp_get_max_threads(), n_parts = 1024;
    // Fine-grained score, so that the beam limit can be hit closely: 16 steps per live cell
    const int n_scores = 16 * (cell_limit + 2);
    const bool score_total = cfg.score == "total";
    std::ofstream out(cfg.output.empty() ? "/dev/null" : cfg.output);

    // Of a partial ship and its mirror image, only the one with the smaller numbers is kept. The
    // top bit of `parent` tells that the child was mirrored.
    const bool use_mirror = this->use_mirror();
    const uint32_t mirror_bit = 1u << 31;

    // History of every step, used to rebuild finished ships. Merged partial ships keep all their
    // parents, so that every combination of a front and a back is found.
    struct Step {
        std::vector<uint32_t> parent, cells;           // Per partial ship
        std::vector<Row> row;
        std::vector<std::pair<uint32_t, uint32_t>> other_parents;  // (partial ship, parent), sorted
    };
    std::vector<Step> steps;
    std::vector<uint32_t> front;  // Current partial ships, `stride` numbers each
    bool complete = true, out_of_time = false;
    std::atomic<bool> too_many_combinations{false};
    size_t peak = 0;
    int N = 0;

    auto score_of = [&](const Row* window, uint32_t total) {
        uint32_t cells_now = total, hash = 2166136261u;
        if (!score_total) { cells_now = 0; for (int i = 0; i < W; ++i) cells_now += cells(window[i]); }
        for (int i = 0; i < W; ++i) hash = (hash ^ window[i]) * 16777619u;
        return int(std::min(cells_now, cell_limit) * 16 + ((hash >> 13) & 15));
    };

    for (; N < cfg.max_rows * P; ++N) {
        // The first live row can be any of the g rows that share a position in the sequence
        const bool add_start = N < (cfg.sideways ? 1 : std::gcd(P, cfg.shift));
        if (add_start) {
            front.insert(front.end(), K, 0);
            front.push_back(no_parent);
            front.push_back(0);
        }
        const size_t n_front = front.size() / stride;
        if (n_front == 0) break;
        const size_t start_node = add_start ? n_front - 1 : SIZE_MAX;

        std::vector<std::vector<std::vector<uint32_t>>> pool(n_threads, std::vector<std::vector<uint32_t>>(n_parts));
        std::vector<std::vector<uint32_t>> closing(n_threads);
        std::atomic<bool> stop{false};
        std::atomic<size_t> n_undecided{0};

        // Extends one partial ship; keep(child) is called for each surviving child
        int lookahead = 0;
        auto extend = [&](size_t i, int max_score, auto&& keep) {
            Row w[128], mirror_window[64];
            const uint32_t* node = &front[i * stride];
            std::memcpy(w, node, W * sizeof(Row));
            // Rows with too many cells for the limit (or for the beam) need not be tried
            int cells_left = int(cell_limit) - int(node[K + 1]);
            if (score_total) cells_left = std::min(cells_left, max_score / 16 - int(node[K + 1]));
            const bool half = cfg.stores_half();
            next_rows(w, N, half ? (cells_left + 1) >> 1 : cells_left, [&](Row x) {
                const uint32_t total = node[K + 1] + cells(x);
                if (total > cell_limit || (i == start_node && x == 0)) return false;
                const int score = score_of(w + 1, total);
                if (score > max_score) return false;
                bool mirror = false;
                if (use_mirror) {
                    for (int k = 0; k < W; ++k) mirror_window[k] = mirrored(w[k + 1]);
                    mirror = std::lexicographical_compare(mirror_window, mirror_window + W, w + 1, w + W + 1);
                }
                const int links = next_links(w, N, node[W], mirror);
                if (links < 0) return false;
                Row* window = mirror ? mirror_window : w + 1;
                if (std::all_of(w + 1, w + W + 1, [](Row r) { return r == 0; })) {
                    if (i != start_node) keep(window, 0, mirror, total, 0, true);
                    return false;
                }
                int budget = cfg.budget;
                if (!can_continue(w + 1, N + 1, lookahead, budget)) return false;
                if (budget < 0) n_undecided.fetch_add(1, std::memory_order_relaxed);
                keep(window, uint32_t(links), mirror, total, score, false);
                return stop.load(std::memory_order_relaxed);
            });
        };

        // If there may be too many children, use a sample to choose how far to look ahead (the
        // shortest distance that leaves few enough, if time allows) and which scores will fit in
        // the beam
        int max_score = n_scores;
        if (n_front > cfg.beam / 100) {
            const size_t n_sample = std::min<size_t>(n_front, 50 * n_threads);
            const double scale = double(n_front) / n_sample;
            double fewest = 1e300;
            int best_lookahead = 0;
            for (int depth = 0; depth <= 2 * P + 2; depth += std::max(2, P / 3)) {
                lookahead = depth;
                std::vector<double> count(n_scores + 1, 0);
                const double start = seconds();
                #pragma omp parallel
                {
                    std::vector<double> mine(n_scores + 1, 0);
                    #pragma omp for schedule(dynamic, 1)
                    for (size_t k = 0; k < n_sample; ++k) {
                        if (seconds() - start > 2 * cfg.step_time) continue;
                        extend(k * (n_front / n_sample), n_scores, [&](const Row*, uint32_t, bool, uint32_t, int score, bool closed) {
                            if (!closed) mine[score] += scale;
                        });
                    }
                    #pragma omp critical
                    for (int s = 0; s <= n_scores; ++s) count[s] += mine[s];
                }
                const double step_seconds = (seconds() - start) * scale;
                const double total = std::accumulate(count.begin(), count.end(), 0.0);
                if (depth > 0 && step_seconds > cfg.step_time) break;
                if (total < 0.9 * fewest) {
                    fewest = total;
                    best_lookahead = depth;
                    max_score = n_scores;
                    double sum = 0;
                    for (int s = 0; s <= n_scores && total > 2.5 * cfg.beam; ++s) {
                        sum += count[s];
                        if (sum > 2.5 * cfg.beam) { max_score = s; break; }
                    }
                }
                if (total < 0.8 * cfg.beam) break;
            }
            lookahead = best_lookahead;
            if (max_score < n_scores) complete = false;
        }

        #pragma omp parallel
        {
            auto& mine = pool[omp_get_thread_num()];
            auto& my_closing = closing[omp_get_thread_num()];
            #pragma omp for schedule(dynamic, 64)
            for (size_t i = 0; i < n_front; ++i) {
                if (stop.load(std::memory_order_relaxed)) continue;
                if ((i & 63) == 0 && seconds() > cfg.time_limit) stop = true;
                extend(i, max_score, [&](const Row* window, uint32_t links, bool mirror, uint32_t total, int, bool closed) {
                    if (closed) { my_closing.push_back(uint32_t(i)); return; }
                    uint64_t hash = 0x9E3779B97F4A7C15ULL;
                    for (int k = 0; k < W; ++k) { hash = (hash ^ window[k]) * 0xD6E8FEB86659FD93ULL; hash ^= hash >> 32; }
                    auto& part = mine[hash % n_parts];
                    part.insert(part.end(), window, window + W);
                    part.push_back(links);
                    part.push_back(uint32_t(i) | (mirror ? mirror_bit : 0));
                    part.push_back(total);
                });
            }
        }
        if (stop) { out_of_time = true; complete = false; }

        // Finished ships: walk back through all combinations of parents
        std::vector<uint32_t> ends;
        for (auto& c : closing) ends.insert(ends.end(), c.begin(), c.end());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t e = 0; e < ends.size(); ++e) {
            std::vector<Row> rows(N + 1, 0);
            size_t n_tried = 0;
            const size_t max_combinations = 1000;
            auto back = [&](auto&& self, int step, uint32_t node, uint32_t cells_after, bool mirror) -> void {
                if (n_tried >= max_combinations || n_ships >= cfg.max_ships) return;
                if (node == no_parent) {
                    std::fill(rows.begin(), rows.begin() + step + 1, 0);
                    ++n_tried;
                    report(rows, out);
                    return;
                }
                if (node & mirror_bit) { mirror = !mirror; node ^= mirror_bit; }
                const Step& s = steps[step];
                if (s.cells[node] + cells_after > cell_limit) return;  // cells[] holds the smallest total
                const Row row = mirror ? mirrored(s.row[node]) : s.row[node];
                const uint32_t after = cells_after + cells(row);
                rows[step] = row;
                self(self, step - 1, s.parent[node], after, mirror);
                auto it = std::lower_bound(s.other_parents.begin(), s.other_parents.end(), std::pair{node, 0u});
                for (; it != s.other_parents.end() && it->first == node; ++it) {
                    rows[step] = row;
                    self(self, step - 1, it->second, after, mirror);
                }
            };
            back(back, N - 1, ends[e], 0, false);
            if (n_tried >= max_combinations) too_many_combinations = true;
        }
        out.flush();
        if (out_of_time) break;

        // Merge children with equal windows
        struct Merged { std::vector<uint32_t> nodes; std::vector<std::pair<uint32_t, uint32_t>> others; };
        std::vector<Merged> merged(n_parts);
        std::vector<std::vector<size_t>> counts(n_threads, std::vector<size_t>(n_scores + 1, 0));
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < n_parts; ++p) {
            size_t n = 0;
            for (auto& t : pool) n += t[p].size() / stride;
            if (!n) continue;
            auto& nodes = merged[p].nodes;
            std::vector<uint32_t> table(std::bit_ceil(2 * n), UINT32_MAX);
            for (auto& t : pool) {
                for (size_t c = 0; c < t[p].size(); c += stride) {
                    const uint32_t* child = &t[p][c];
                    uint64_t hash = 0;
                    for (int k = 0; k < K; ++k) { hash = (hash ^ child[k]) * 0x9FB21C651E98DF25ULL; hash ^= hash >> 29; }
                    size_t slot = hash & (table.size() - 1);
                    while (table[slot] != UINT32_MAX && std::memcmp(&nodes[size_t(table[slot]) * stride], child, K * sizeof(Row)))
                        slot = (slot + 1) & (table.size() - 1);
                    if (table[slot] == UINT32_MAX) {
                        table[slot] = uint32_t(nodes.size() / stride);
                        nodes.insert(nodes.end(), child, child + stride);
                    } else {  // Keep the parent with the fewest cells first
                        uint32_t* node = &nodes[size_t(table[slot]) * stride];
                        uint32_t other = child[K];
                        if (child[K + 1] < node[K + 1]) { other = node[K]; node[K] = child[K]; node[K + 1] = child[K + 1]; }
                        merged[p].others.push_back({table[slot], other});
                    }
                }
                std::vector<uint32_t>().swap(t[p]);
            }
            for (size_t c = 0; c < nodes.size(); c += stride) ++counts[omp_get_thread_num()][score_of(&nodes[c], nodes[c + K + 1])];
        }

        // Keep the best `beam` partial ships
        size_t n_merged = 0, n_kept = 0;
        max_score = n_scores;
        for (int s = 0; s <= n_scores; ++s) {
            size_t here = 0;
            for (auto& c : counts) here += c[s];
            n_merged += here;
            if (n_kept + here <= cfg.beam && max_score == n_scores) n_kept += here;
            else if (max_score == n_scores) { max_score = s - 1; complete = false; }
        }
        std::vector<size_t> first_node(n_parts + 1, 0), first_other(n_parts + 1, 0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < n_parts; ++p) {
            auto& m = merged[p];
            std::vector<uint32_t> new_index(m.nodes.size() / stride, UINT32_MAX);
            size_t kept = 0;
            for (size_t c = 0; c < new_index.size(); ++c) {
                const uint32_t* node = &m.nodes[c * stride];
                if (max_score < n_scores && score_of(node, node[K + 1]) > max_score) continue;
                if (kept != c) std::memmove(&m.nodes[kept * stride], node, stride * sizeof(uint32_t));
                new_index[c] = uint32_t(kept++);
            }
            m.nodes.resize(kept * stride);
            size_t n_others = 0;
            for (auto& [node, parent] : m.others) if (new_index[node] != UINT32_MAX) m.others[n_others++] = {new_index[node], parent};
            m.others.resize(n_others);
            std::sort(m.others.begin(), m.others.end());
            first_node[p + 1] = kept;
            first_other[p + 1] = n_others;
        }
        std::partial_sum(first_node.begin(), first_node.end(), first_node.begin());
        std::partial_sum(first_other.begin(), first_other.end(), first_other.begin());

        Step& step = steps.emplace_back();
        const size_t n_new = first_node[n_parts];
        step.parent.resize(n_new); step.cells.resize(n_new); step.row.resize(n_new);
        step.other_parents.resize(first_other[n_parts]);
        front.resize(n_new * stride);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < n_parts; ++p) {
            auto& m = merged[p];
            for (size_t c = 0; c < m.nodes.size() / stride; ++c) {
                const uint32_t* node = &m.nodes[c * stride];
                const size_t to = first_node[p] + c;
                std::memcpy(&front[to * stride], node, stride * sizeof(uint32_t));
                step.row[to] = node[W - 1]; step.parent[to] = node[K]; step.cells[to] = node[K + 1];
            }
            for (size_t c = 0; c < m.others.size(); ++c)
                step.other_parents[first_other[p] + c] = {uint32_t(m.others[c].first + first_node[p]), m.others[c].second};
            Merged().nodes.swap(m.nodes);
        }
        // Children of the start window have no parent
        if (add_start) {
            #pragma omp parallel for
            for (size_t c = 0; c < n_new; ++c) if ((step.parent[c] & ~mirror_bit) == start_node) step.parent[c] = no_parent;
            for (auto& [node, parent] : step.other_parents) if ((parent & ~mirror_bit) == start_node) parent = no_parent;
        }
        peak = std::max(peak, n_new);
        if (cfg.verbose) {
            std::fprintf(stderr, "row %3d.%-2d kept %11zu of %11zu  score limit %.2f  lookahead %d  undecided %9zu  other parents %10zu  ships %zu  %.1f s%s\n",
                         N / P, N % P, n_new, n_merged, max_score / 16.0, lookahead, n_undecided.load(), step.other_parents.size(), n_ships.load(), seconds(),
                         complete ? "" : "  [incomplete]");
        }
        if (n_ships >= cfg.max_ships) { complete = false; break; }
    }
    if (N >= cfg.max_rows * P) complete = false;
    static const char* names[] = {"none", "odd", "even", "glide", "gutter"};
    std::printf("P=%d shift=%d shear=%d drift=%d sym=%s width=%d max_cells=%d: %zu ships, %s%s, last row %d.%d, peak %zu, %.1f s\n",
                P, cfg.shift, cfg.shear, cfg.drift, cfg.sideways ? "sideways" : names[int(cfg.sym)], cfg.width, cfg.max_cells, n_ships.load(),
                complete ? "COMPLETE" : out_of_time ? "out of time" : "incomplete",
                too_many_combinations ? " (not all combinations of parts tried)" : "", N / P, N % P, peak, seconds());
}

// ------------------------------------------------------------------------------------------------
// Diagonal rows (--diagonal)
// ------------------------------------------------------------------------------------------------
// Here the rows of the search run across the direction of travel of a diagonal ship. Then the ship
// can be mirror symmetric in the strip, or glide symmetric. Cell (r, c) is in row s = r + c of the
// search, at the place d = r - c. Both are even or both are odd. Cell number i of a row has d = 2i
// + e, with e = 0 for even s and e = 1 for odd s. Its 8 neighbours are the cells
//     i of row s-2,    i-1+e and i+e of row s-1,    i-1 and i+1 of row s,    i-1+e and i+e of row
//     s+1,    i of row s+2.
// So the rule needs 5 rows instead of 3, and the window has 4*P rows. Row y = s+2 is the last one
// of a rule: for each of its cells, the rule allows 0, 1, both or none. The rule around row s+1
// limits pairs of cells that are next to each other in row y, because its own last row is still
// free.
#ifdef DEPTH_FIRST
struct DiagonalRows {
    int P = 0, bits = 0;
    bool mirror = false;  // Only cells with d >= 0 are stored
    Row full = 0;
    // Index: e, 7 bits of what is known around a cell, 3 cells of row `middle`. See find_fits
    alignas(64) uint8_t codes[2][128][8];

    // fitting[i][k]: the set of all bytes (8 cells) in which cell i agrees with k. The bits of k
    // tell whether cell i can be dead, whether it can be alive, and whether the cells i-1 and i can
    // have
    // 0, 1, 2 live cells together (not used for i = 0). See list()
    alignas(32) uint64_t fitting[8][32][4];

    void init(int period, int n_bits, bool is_mirror) {
        P = period; bits = n_bits; mirror = is_mirror; full = (Row(1) << bits) - 1;
        std::memset(fitting, 0, sizeof fitting);
        for (int i = 0; i < 8; ++i) for (int k = 0; k < 32; ++k) for (int x = 0; x < 256; ++x) {
            const int here = x >> i & 1, together = here + (i ? x >> (i - 1) & 1 : 0);
            if (k >> here & 1 && (i == 0 || k >> (2 + together) & 1))
                fitting[i][k][x / 64] |= 1ULL << (x % 64);
        }
        for (int e = 0; e < 2; ++e)
            for (int known = 0; known < 128; ++known)
                for (int cells = 0; cells < 8; ++cells) {
                    const int before = cells & 1, here = (cells >> 1) & 1, after = cells >> 2;
                    const auto alive = [](int n, int self) { return n == 3 || (n == 2 && self); };
                    // The rule around the row before `middle`: is y allowed to be 0 or 1?
                    const int n = (known & 7) + (e ? before + here : here + after),
                              self = (known >> 3) & 1, next = (known >> 4) & 1;
                    int code = (alive(n, self) == next) << 6 | (alive(n + 1, self) == next) << 7;
                    // The rule around `middle` for q live cells in row y: can its next generation
                    // be 1, can it be 0?
                    for (int q = 0; q < 3; ++q) {
                        const int total = (known >> 5) + before + after + q;
                        code |= (alive(total, here) || alive(total + 1, here)) << q
                                | !(alive(total, here) && alive(total + 1, here)) << (q + 3);
                    }
                    codes[e][known][cells] = uint8_t(code);
                }
    }

    // The neighbours of all cells of a row with parity e, moved to the place of the cell itself
    // Cell i-1+e of a row s-1 or s+1
    Row low(Row x, int e) const { return e ? x : (x << 1 | (mirror ? x & 1 : 0)) & full; }
    // Cell i+e
    Row high(Row x, int e) const { return e ? x >> 1 : x; }
    // Cell i-1 of the same row
    Row left(Row x, int e) const {
        return (x << 1 | (mirror ? (e ? x & 1 : (x >> 1) & 1) : 0)) & full;
    }

    struct Digits {  // Adds up to 7 cells at each place, as binary numbers a + 2b + 4c
        Row a = 0, b = 0, c = 0;
        void add(Row x) { const Row t = a & x; a ^= x; c |= b & t; b ^= t; }
        Row equal(int n) const {
            return n < 0 ? 0 : (n & 1 ? a : ~a) & (n & 2 ? b : ~b) & (n & 4 ? c : ~c);
        }
    };

    // What the known rows tell about the values of a row. `row` points to it, so that row[-P] is
    // the row before it in the same generation. e is its parity, and next_a is row[-2P] one
    // generation later.
    struct Known {
        Row can0, can1;          // Cells that can be 0 or 1, from the rule around row[-2P]
        // Cells of row[-P] that may have q = 0, 1, 2 live neighbours in this row, if they are
        Row on[3], off[3];
        // alive (on) or dead (off) one generation later. e_b is the parity of row[-P]
        int e_b;
    };
    Known look_at(const Row* row, int e, Row next_a) const {
        Digits n;
        for (const Row x :
             {row[-4 * P], low(row[-3 * P], e), high(row[-3 * P], e), left(row[-2 * P], e),
              row[-2 * P] >> 1, low(row[-P], e), high(row[-P], e)})
            n.add(x);
        const Row self_a = row[-2 * P], top = Row(1) << (bits - 1);
        Known known;
        known.can0 = ~((n.equal(3) | (n.equal(2) & self_a)) ^ next_a) & full;
        known.can1 = ~((n.equal(2) | (n.equal(1) & self_a)) ^ next_a) & full;
        known.e_b = 1 - e;
        Digits k;
        for (const Row x : {row[-3 * P], low(row[-2 * P], 1 - e), high(row[-2 * P], 1 - e),
                            left(row[-P], 1 - e), row[-P] >> 1})
            k.add(x);
        for (int q = 0; q < 3; ++q) {
            known.on[q] = k.equal(2 - q) | k.equal(3 - q) | (row[-P] & k.equal(1 - q));
            known.off[q] = ~(row[-P] & k.equal(2 - q));
        }
        // Nothing may be born outside of the strip
        if (known.e_b == 0 && (row[-2 * P] & row[-P] & top)) known.can1 &= ~top;
        if (known.e_b == 1 && !mirror && (row[-2 * P] & row[-P] & 1)) known.can1 &= ~Row(1);
        return known;
    }

    // Finds all possible values of a row and writes them to `out`. next_b is row[-P] one generation
    // later. Returns their number. `work` needs as much space as `out`.
    int list(const Known& known, Row next_b, Row* out, Row* work) const {
        // Bit i of allowed[q]: may the cells i-1 and i of this row have q live cells, because of
        // the rule around row[-P]? The first or the last cell has a neighbour that is dead, or its
        // mirror image, so that the rule limits this cell alone
        Row can0 = known.can0, can1 = known.can1, allowed[3];
        for (int q = 0; q < 3; ++q) allowed[q] = (next_b & known.on[q]) | (~next_b & known.off[q]);
        const Row edge = known.e_b == 0 ? Row(1) : Row(1) << (bits - 1);
        can0 &= allowed[0] | ~edge;
        can1 &= allowed[known.e_b == 0 && mirror ? 2 : 1] | ~edge;
        for (Row& a : allowed) a = known.e_b == 0 ? a | 1 : a << 1 | 1;
        if ((can0 | can1) != full) return 0;
        for (Row& a : allowed) a |= ~full;  // The cells after the end of the row are dead
        can0 |= ~full;
        // 8 cells at a time. `first` has the values of the first 8 cells
        Row first[256 + 16], next[2][256 + 16];
        const Row* values = first;
        int n = 0;
        for (int at = 0; at < bits; at += 8) {
            // Bytes with the limits for these 8 cells. Transposed, there is one number for each
            // cell
            uint64_t limits = 0;
            int place = 0;
            for (const Row x : {can0, can1, allowed[0], allowed[1], allowed[2]})
                limits |= uint64_t(x >> at & 255) << 8 * place++;
            limits = transposed(limits);
            __m256i fit = _mm256_set1_epi64x(-1);  // The bytes that fit all limits
            for (int i = 0; i < 8; ++i) {
                const uint64_t* set = fitting[i][limits >> 8 * i & 31];
                fit = _mm256_and_si256(fit,
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(set)));
            }
            alignas(32) uint64_t fits[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(fits), fit);
            // The bytes that can follow a dead cell, and those that can follow a live cell
            int count[2] = {0, 0};
            for (int last = 0; last < (at ? 2 : 1); ++last) {
                const uint64_t starts_dead = allowed[last] >> at & 1 ? 0x5555555555555555ULL : 0,
                               starts_alive = allowed[last + 1] >> at & 1 ? 0xAAAAAAAAAAAAAAAAULL
                                                                          : 0;
                Row* const to = at ? next[last] : first;
                for (int w = 0; w < 4; ++w)
                    for (uint64_t left = fits[w] & (at ? starts_dead | starts_alive : ~0ULL); left;
                         left &= left - 1)
                        to[count[last]++] = Row(64 * w + std::countr_zero(left)) << at;
            }
            if (at == 0) { n = count[0]; continue; }
            Row* const to = at + 8 < bits ? work : out;
            int n_new = 0;
            for (int k = 0; k < n; ++k) {  // Join them with the cells before
                const int last = values[k] >> (at - 1) & 1;
                const __m512i before = _mm512_set1_epi32(int(values[k]));
                for (int j = 0; j < count[last]; j += 16)
                    _mm512_storeu_si512(
                        to + n_new + j,
                        _mm512_or_si512(before, _mm512_loadu_si512(next[last] + j)));
                n_new += count[last];
            }
            values = to;
            n = n_new;
        }
        if (values == first) std::copy(first, first + n, out);
        return n;
    }

    static uint64_t transposed(uint64_t x) {  // 8 x 8 bits: bit j of byte i becomes bit i of byte j
        uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL; x ^= t ^ (t << 7);
        t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL; x ^= t ^ (t << 14);
        t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL; return x ^ t ^ (t << 28);
    }

    // For 8 values of the row `row` (`middle`): what each of them means for the cells of the row
    // after it, row[P]. `next` is row[-P] one generation later. Byte number i mod 8 of code[i / 8]
    // is for cell i. Its bits 0-2 tell whether cell i of `row` can be alive in the next generation
    // with 0, 1, 2 live neighbours in row[P], bits 3-5 whether it can be dead. Bits 6 and 7 tell
    // whether cell i of row[P] can be 0 or 1, because of the rule around row[-P].
    void find_codes(const Row* row, int e, Row next, __m512i middle, __m512i* code) const {
        const int e_a = 1 - e;
        Digits a, b;
        for (const Row x : {row[-3 * P], low(row[-2 * P], e_a), high(row[-2 * P], e_a),
                            left(row[-P], e_a), row[-P] >> 1})
            a.add(x);
        for (const Row x : {row[-2 * P], low(row[-P], e), high(row[-P], e)}) b.add(x);
        const __m512i one = _mm512_set1_epi64(1);
        // Cell -1
        const __m512i before = !mirror ? _mm512_setzero_si512()
                                       : _mm512_and_si512(e ? middle : _mm512_srli_epi64(middle, 1),
                                                          one);
        const __m512i m = _mm512_or_si512(_mm512_slli_epi64(middle, 1), before);
        for (int g = 0; g <= (bits - 1) / 8; ++g) {  // 8 cells at a time
            uint64_t known = 0;
            int place = 0;
            for (const Row x : {a.a, a.b, a.c, row[-P], next, b.a, b.b})
                known |= uint64_t((x >> (8 * g)) & 255) << (8 * place++);
            __m512i table = _mm512_i64gather_epi64(
                _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(int64_t(transposed(known)))), codes[e], 8);
            // Nothing may be born outside of the strip: the cell at the border must be dead if it
            // is alive in `middle` and row[-P]
            const int border = e == 0 ? bits - 1 : mirror ? -1 : 0;
            if (border >= 0 && border / 8 == g && ((row[-P] >> border) & 1))
                table = _mm512_mask_and_epi64(table, _cvtu32_mask8(1u << (border % 8)), table,
                                              _mm512_set1_epi64(0x7F7FFFFF7F7FFFFFLL));
            const __m512i from_bit = _mm512_set1_epi64(0x0706050403020100LL
                                                       + 0x0808080808080808LL * g);
            // (a & 7) | c
            const __m512i index = _mm512_ternarylogic_epi64(
                _mm512_multishift_epi64_epi8(from_bit, m), _mm512_set1_epi8(7),
                _mm512_set1_epi64(0x3830282018100800LL), 0xEA);
            code[g] = _mm512_permutexvar_epi8(index, table);
        }
    }
    // All ones in the lanes where bit k is set for this cell
    static __m512i has(const __m512i* code, int cell, int k) {
        return _mm512_movm_epi64(
            _mm512_test_epi64_mask(code[cell / 8], _mm512_set1_epi64(1LL << (8 * (cell % 8) + k))));
    }

    // The same as DepthFirst::find_fits: for 8 values of the row `row` (`middle`) and all values of
    // this row one generation later (`column`): is there a row after it, row[P], that agrees with
    // the rules around row[-P] and `row`?
    __m512i find_fits(const Row* row, int e, Row next, __m512i middle,
                      const uint64_t* column) const {
        __m512i code[4];
        find_codes(row, e, next, middle, code);
        // s0, s1: values of the next generation that are possible if the last cell of the new row
        // is 0 or 1
        auto ok = [&](int cell, int q) {
            return _mm512_ternarylogic_epi64(_mm512_set1_epi64(int64_t(column[cell])),
                                             has(code, cell, q), has(code, cell, q + 3), 0xCA);
        };
        __m512i s0 = has(code, 0, 6), s1 = has(code, 0, 7);
        if (e == 0) {
            s0 = _mm512_and_si512(s0, ok(0, 0));
            s1 = _mm512_and_si512(s1, ok(0, mirror ? 2 : 1));
        }
        for (int i = 1; i < bits; ++i) {
            // The cell of `middle` between cells i-1 and i of the new row
            const int cell = e == 0 ? i : i - 1;
            const __m512i ok0 = ok(cell, 0), ok1 = ok(cell, 1), ok2 = ok(cell, 2);
            // a | (b & c)
            const __m512i t0 = _mm512_and_si512(
                has(code, i, 6),
                _mm512_ternarylogic_epi64(_mm512_and_si512(s0, ok0), s1, ok1, 0xF8));
            s1 = _mm512_and_si512(has(code, i, 7), _mm512_ternarylogic_epi64(
                                                       _mm512_and_si512(s0, ok1), s1, ok2, 0xF8));
            s0 = t0;
        }
        if (e == 1) {
            s0 = _mm512_and_si512(s0, ok(bits - 1, 0));
            s1 = _mm512_and_si512(s1, ok(bits - 1, 1));
        }
        return _mm512_or_si512(s0, s1);
    }

    // Which of the values of row N can work at all? We look at three later rows together:
    //     u: a row whose values are listed (`u`, n_u of them), with number u_row
    //     y: the same row one generation later. It has no list yet. row[-P] of y turns into row N
    //     one generation later w: the row after u in the same generation, which decides whether u
    //     turns into y
    // `known` is for row y (see look_at). `flipped` tells whether u is mirrored when it turns into
    // y. Bit c of x[i] is cell i of choice c for row N, as the next generation of the row before y.
    // Returns the set of choices for which y and w exist for at least one u.
    uint64_t find_viable(const Row* u_row, int e, Row next, const Row* u, int n_u,
                         const Known& known, bool flipped, const uint64_t* x) const {
        auto turned = [&](Row row) {
            if (!flipped) return row;
            Row result = 0;
            for (int i = 0; i < bits; ++i) result |= ((row >> i) & 1) << (bits - 1 - i);
            return result;
        };
        const Row can[2] = {turned(known.can0), turned(known.can1)};
        // pairs[q][i]: choices for which cell i of the row before y may have q live neighbours in
        // row y
        alignas(64) uint64_t x_turned[32] = {}, pairs[3][32];
        for (int i = 0; i < bits; ++i) x_turned[i] = x[flipped ? bits - 1 - i : i];
        for (int q = 0; q < 3; ++q) {
            const Row on = turned(known.on[q] & full), off = turned(known.off[q] & full);
            for (int g = 0; g <= (bits - 1) / 8; ++g) {
                const __m512i xs = _mm512_load_si512(x_turned + 8 * g);
                _mm512_store_si512(
                    pairs[q] + 8 * g,
                    _mm512_or_si512(_mm512_maskz_mov_epi64(_cvtu32_mask8(on >> (8 * g) & 255), xs),
                                    _mm512_maskz_andnot_epi64(_cvtu32_mask8(off >> (8 * g) & 255),
                                                              xs, _mm512_set1_epi64(-1))));
            }
        }
        auto pair = [&](int cell, int q) { return _mm512_set1_epi64(int64_t(pairs[q][cell])); };
        const __m512i zero = _mm512_setzero_si512();
        __m512i any = zero;
        for (int k = 0; k < n_u; k += 8) {
            __m512i code[4];
            find_codes(
                u_row, e, next,
                _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + k))),
                code);
            // s[w][y]: choices that are possible if the last cells of these two rows are w and y.
            // If e = 0, cell i of u lies between the cells i-1 and i of row w, and cell i of the
            // row before y between the cells i and i+1 of row y. If e = 1, it is the other way
            // round
            __m512i s[2][2];
            for (int w = 0; w < 2; ++w) for (int y = 0; y < 2; ++y) {
                    s[w][y] = !(can[y] & 1) ? zero
                              : e == 0      ? _mm512_and_si512(
                                                  has(code, 0, 6 + w),
                                                  has(code, 0, (y ? 0 : 3) + (w && mirror ? 2 : w)))
                                            : _mm512_and_si512(has(code, 0, 6 + w),
                                                               pair(0, y && mirror ? 2 : y));
            }
            for (int i = 1; i < bits; ++i) {
                const int cell_u = e == 0 ? i : i - 1, cell_x = e == 0 ? i - 1 : i;
                const __m512i p0 = pair(cell_x, 0), p1 = pair(cell_x, 1), p2 = pair(cell_x, 2);
                // ok[a][q]: u turns into a here if q of the two cells of w are alive
                const __m512i ok[2][3] = {
                    {has(code, cell_u, 3), has(code, cell_u, 4), has(code, cell_u, 5)},
                    {has(code, cell_u, 0), has(code, cell_u, 1), has(code, cell_u, 2)}};
                __m512i t[2][2];
                for (int w = 0; w < 2; ++w) {
                    const __m512i may = has(code, i, 6 + w);
                    for (int y = 0; y < 2; ++y) {
                        if (!((can[y] >> i) & 1)) { t[w][y] = zero; continue; }
                        // First over the last cell of w, for both values of the last cell of y.
                        // 0xF8 is a | (b & c)
                        const __m512i from0 = _mm512_ternarylogic_epi64(
                            _mm512_and_si512(s[0][0], ok[e == 0 ? y : 0][w]), s[1][0],
                            ok[e == 0 ? y : 0][w + 1], 0xF8);
                        const __m512i from1 = _mm512_ternarylogic_epi64(
                            _mm512_and_si512(s[0][1], ok[e == 0 ? y : 1][w]), s[1][1],
                            ok[e == 0 ? y : 1][w + 1], 0xF8);
                        t[w][y] = _mm512_and_si512(
                            may, _mm512_ternarylogic_epi64(_mm512_and_si512(from0, y ? p1 : p0),
                                                           from1, y ? p2 : p1, 0xF8));
                    }
                }
                for (int w = 0; w < 2; ++w) for (int y = 0; y < 2; ++y) s[w][y] = t[w][y];
            }
            const int top = bits - 1;
            for (int w = 0; w < 2; ++w) for (int y = 0; y < 2; ++y)
                    any = _mm512_ternarylogic_epi64(
                        any, s[w][y], e == 0 ? pair(top, y) : has(code, top, (y ? 0 : 3) + w),
                        0xF8);
        }
        return uint64_t(_mm512_reduce_or_epi64(any));
    }
};
#endif

// ------------------------------------------------------------------------------------------------
// Depth-first search
// ------------------------------------------------------------------------------------------------
// Hardly any two partial ships have equal windows (less than 1 in 1000 at c/4 and slower), so that
// storing them all gains little. Here each thread holds a single partial ship. It adds rows until
// there is no way to continue, and then goes back to the last row that has another possible value.
//
// Lists of values. Every row r whose value is limited by known rows has a list of its possible
// values. A row q = r + later (the same row, one generation later) also limits r: there must be a
// row below r that turns r into q. A table (`fits`) stores this for all pairs of values. It is made
// once, when both lists are there. After that, choosing a row only means removing values from the
// lists. A set of values is one
// 64-bit number. Rows with more than 64 possible values get no list. They are not used to find dead
// ends early, and their values are found when it is their turn. This does not change the result.
//
// Two passes. The same window can be reached in several ways, for example when a ship has a part
// that can be repeated. Pass 1 stores the windows after every P-th row in a large table and
// continues only from new ones. Its result is the set of all windows from which a ship can be
// finished (`alive`). Pass 2 repeats the search with only these windows, and finds all ships with
// all combinations of fronts and backs. If the table is full, further windows are not stored. The
// search is then slower, but still complete.
#ifdef DEPTH_FIRST
struct DepthFirst {
    // Space for the cells of one row, with some dead cells before and after them
    static constexpr int columns = 40;
    struct ValueList {                      // Possible values of one row
        // Bit v of fits[k]: the k-th value in the table fits value v of the row one generation
        // later
        alignas(64) uint64_t fits[64];
        alignas(64) Row value[64 + 16];
        uint64_t column[columns];                // Bit v of column[i+2]: cell i of value v
        uint64_t in_table;                  // The set of values that are in the table
        int n = -1;                         // Number of values, or -1 if there is no list
        bool has_table = false;
        uint64_t* mirrored = nullptr;       // Columns of the mirror images, only for glide symmetry
    };
    // A value to try, and its place in the list (-1: no list)
    struct Choice { Row value; int place; };
    // First rows, and values to try for the next row (empty: all)
    struct Task { std::vector<Row> rows, choices; double weight; };
    struct Level {                          // State before row N is chosen
        alignas(64) uint64_t alive[32];     // alive[j]: possible values of row N + j that are left
        const Choice* choices;              // Values of row N that must be tried
        int n_choices, at;                  // `at` is the next one
        // Pass 2: the window at the start of this place, and the rows after it
        uint64_t state;
        // Where the values that belong to each choice start in the new lists
        uint8_t first_value[2][66];
        // Values of the new lists that fit at least one value of the generation before
        uint64_t reachable[2];
        double weight;                      // Estimated part of the search
    };
    // Row N + from, and the same row one generation later, N + to
    struct Link { int from, to; bool always; };
    // What can be done when row N is chosen, for one value of N mod P
    struct Plan {
        int n_new = 0, new_list[2];         // Rows N + j that get their list
        std::vector<Link> known[2];         // Links of these rows with rows that are chosen already
        std::vector<Link> tables, checks;   // Tables to make, and links to check (in this order)
        std::vector<Link> own;              // Links of row N itself with rows before it
        // The rows linked to row N that have a list before row N is chosen (0: none)
        int link_out = 0, link_in = 0;
        // later[N mod P], and where the strip starts one generation later
        int next = 0, start = 0;
        bool flipped = false;
    };

    // Set of windows, shared by all threads. An entry has 51 bits of the hash of the window, one
    // bit that tells that no ship can be finished from it, and the number of live cells from the
    // first row on (12 bits).
    struct WindowTable {
        using Entry = std::atomic<uint64_t>;
        static constexpr uint64_t dead_end = 1 << 12, cell_mask = dead_end - 1,
                                  hash_mask = ~(2 * dead_end - 1);
        Entry* entries = nullptr;
        size_t size = 0;
        void allocate(double gb) {
            size = size_t(gb * 1e9 / 8);
            void* memory = mmap(nullptr, size * 8, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (memory == MAP_FAILED) {
                std::cerr << "Not enough memory for the table of windows\n";
                std::exit(1);
            }
            madvise(memory, size * 8, MADV_HUGEPAGE);
            entries = static_cast<Entry*>(memory);
        }
        ~WindowTable() { if (entries) munmap(static_cast<void*>(entries), size * 8); }

        size_t first_place(uint64_t hash) const {  // hash * size / 2^64
            unsigned long long high;
            _mulx_u64(hash, size, &high);
            return size_t(high);
        }

        // Adds a window. `is_new` is false if it was there already with at most this number of
        // cells. Returns its entry, or nullptr if there is no space.
        Entry* add(uint64_t hash, uint64_t cells, bool& is_new) {
            const uint64_t wanted = (hash << 13) | std::min(cells, cell_mask);
            size_t place = first_place(hash);
            is_new = true;
            for (int k = 0; k < 32; ++k, place = place + 1 == size ? 0 : place + 1) {
                Entry& entry = entries[place];
                uint64_t old = entry.load(std::memory_order_relaxed);
                while (old == 0 || ((old ^ wanted) & hash_mask) == 0) {
                    if (old != 0 && (old & cell_mask) <= (wanted & cell_mask)) {
                        is_new = false;
                        return &entry;
                    }
                    if (entry.compare_exchange_weak(old, wanted, std::memory_order_relaxed))
                        return &entry;
                }
            }
            return nullptr;
        }
        // The number of cells that is stored with a window, or `not_there`
        static constexpr uint64_t not_there = ~0ULL;
        uint64_t cells(uint64_t hash) const {
            size_t place = first_place(hash);
            for (int k = 0; k < 32; ++k, place = place + 1 == size ? 0 : place + 1) {
                const uint64_t old = entries[place].load(std::memory_order_relaxed);
                if (old == 0) return not_there;
                if (((old ^ (hash << 13)) & hash_mask) == 0) return old & cell_mask;
            }
            return not_there;
        }
        bool contains(uint64_t hash) const { return cells(hash) != not_there; }
    };

    struct Shared {                         // Used by all threads
        std::mutex lock;
        std::vector<Task> tasks;
        std::atomic<int> n_tasks{0}, n_idle{0};
        std::atomic<bool> stop{false}, too_long{false};
        std::atomic<uint64_t> n_nodes{0};
        double done = 0;                    // Estimated part of the search that is finished
        int pass = 1;
        WindowTable visited;                // Pass 1: windows that need not be tried again
        WindowTable alive;                  // Windows from which a ship can be finished
        // Pass 2: values of Level::state from which no ship within the cell limit can be finished,
        // if the partial ship has at least this number of cells
        WindowTable failed;
        std::atomic<size_t> n_alive{0};     // Size of `alive`
        // Partial ships that led to a window that was not new, when it was not known yet whether a
        // ship can be finished from there. Each has the number of its windows, and then these
        // windows
        std::vector<std::vector<uint64_t>> merges;
        void set_alive(const uint64_t* window, int n) {
            for (int i = 0; i < n; ++i) {
                bool is_new;
                if (!alive.add(window[i], 1, is_new)) {
                    std::cerr << "Too many windows, use a larger --table-gb\n";
                    std::exit(1);
                }
                n_alive += is_new;
            }
        }
    };

    Search& search;
    const RowSolver& solver;
    Shared& shared;
    std::ofstream& out;
    const int P, bits, cell_limit, last_row;
    // Before row front_end, row N is equal to row N - front_step if N % group >= front_step
    const int front_end, group, front_step;
    // Rows of a window: 2*P, or 4*P if the rows are diagonal
    const int window;
    const bool half;                        // Only half of a symmetric row is stored
    const bool use_mirror;                  // The mirror image of a partial ship is not tried
    // c/2 and c/4 diagonal: small ships beside a partial ship are common only at these speeds. At
    // other speeds, pass 1 does not look for independent parts, because it takes longer
    const bool parts_common;
    const int before, n_rows;               // Dead rows before the ship are needed as well
    std::vector<Row> row_memory;
    // Memory for the values of rows without a list. It is not touched before it is needed
    const int max_values;
    const size_t max_choices;               // For all rows of a partial ship together
    const std::unique_ptr<Row[]> value_memory, work_memory;
    const std::unique_ptr<Choice[]> choice_memory;
    std::vector<int> cell_memory, residue_memory;
    std::vector<ValueList> list_memory;
    std::vector<Level> level_memory;
    std::vector<Plan> plan_memory;
    std::vector<uint64_t> mirrored_memory;
    std::vector<char> parity_memory;
    DiagonalRows diagonal;
    // Only for diagonal rows: parity[N] is e in struct DiagonalRows
    char* parity = nullptr;
    static constexpr int max_parts = 8;
    // Number of independent parts of the partial ship after row (k+1)*P - 1
    std::vector<int> n_parts;
    // Their cells in the window, max_parts*window rows for each k. Only used if there are at least
    // 2 parts
    std::vector<Row> part_cells;
    std::vector<uint64_t> path, merges;     // path[k]: window after row (k+1)*P - 1
    // shared_rows[N]: other threads got a part of the work after row N - 1
    std::vector<char> shared_rows;
    // Number of times that a ship was finished or that this is not known yet
    uint64_t n_open = 0;
    ValueList trial;
    Row* rows;                              // rows[N] is row N; the rows before the ship are dead
    int* cells_before;                      // Live cells in all rows before row N
    const Plan* plans;                      // plans[N mod P]
    int* residue;                           // N mod P
    ValueList* lists;                       // lists[N]: possible values of row N
    Level* levels;
    Choice* free_choices;                   // Unused part of choice_memory
    uint64_t n_nodes = 0;
    double done = 0;
    int first_level = 0;
    uint64_t bit_at[columns][4];                 // bit_at[x][k]: bit k of byte x mod 8
    __m512i dead_code;                      // Used by find_fits

    DepthFirst(Search& s, Shared& sh, std::ofstream& o)
            : search(s), solver(s.solver), shared(sh), out(o), P(s.P), bits(s.bits),
              cell_limit(s.cfg.max_cells * s.P),
              last_row((sh.pass == 1 ? 1000 : s.cfg.max_rows) * s.P),
              front_end(s.cfg.front_period ? s.cfg.front_rows * s.P : 0),
              group(std::gcd(s.P, s.cfg.rows_moved())),
              front_step(s.cfg.front_period * group / s.P),
              window((s.cfg.diagonal_rows ? 4 : 2) * s.P), half(s.cfg.stores_half()),
              use_mirror(s.use_mirror()),
              parts_common((s.cfg.diagonal_rows || s.cfg.shear || s.cfg.drift
                                ? s.cfg.sym == Sym::Glide ? 2 : 4
                                : 2)
                               * s.cfg.shift
                           == P),
              before(6 * P), n_rows(before + last_row + 2 * P + 5),
              max_values(1 << std::clamp(bits, 6, 24)),
              max_choices(size_t(64) * n_rows + std::max(size_t(1) << 20, 4 * size_t(max_values))),
              value_memory(new Row[max_values + 16]), work_memory(new Row[2 * (max_values + 16)]),
              choice_memory(new Choice[max_choices]) {
        row_memory.assign(n_rows, 0);
        cell_memory.assign(n_rows, 0);
        list_memory.resize(n_rows);
        level_memory.resize(n_rows);
        for (int N = 0; N < n_rows; ++N) residue_memory.push_back(N % P);
        rows = row_memory.data() + before;
        cells_before = cell_memory.data() + before;
        residue = residue_memory.data() + before;
        levels = level_memory.data() + before;
        path.resize(n_rows / P + 2); shared_rows.assign(n_rows, 0);
        n_parts.assign(n_rows / P + 2, 1); part_cells.resize(n_parts.size() * max_parts * window);
        list_memory.push_back(trial);
        mirrored_memory.assign(columns * list_memory.size(), 0);
        for (size_t i = 0; i < list_memory.size(); ++i) {
            std::fill(list_memory[i].column, list_memory[i].column + columns, 0);
            list_memory[i].mirrored = &mirrored_memory[columns * i];
        }
        trial = list_memory.back();
        lists = list_memory.data() + before;
        if (s.cfg.diagonal_rows) {
            diagonal.init(P, bits, s.cfg.diagonal_mirror);
            // Row N belongs to generation t and place s = (N - number of row s = 0 in generation t)
            // / P
            const int shift = s.cfg.rows_moved(), g = std::gcd(P, shift);
            parity_memory.resize(n_rows);
            parity = parity_memory.data() + before;
            for (int t = 0; t < P; ++t)
                for (int N = shift * t + t / (P / g) - 10 * P * shift, place = 10 * shift;
                     N < n_rows - before; N += P, ++place)
                    if (N >= -before) parity[N] = char(place % 2);
        }

        plan_memory.resize(P);
        plans = plan_memory.data();
        // The list of row r can be made when row r-P (middle) and the row one generation later are
        // chosen
        auto later = [&](int r) { return s.later[residue[r]]; };
        auto made_at = [&](int r) { return r - P + std::max(0, later(r - P)); };
        for (int N = 0; N < P; ++N) {
            Plan& plan = plan_memory[N];
            plan.next = later(N); plan.start = s.next_start[N]; plan.flipped = s.flipped[N];
            std::vector<int> changed;  // Later rows that lose values when row N is chosen
            for (int r = N + P; r > N; --r) {
                if (made_at(r) != N) continue;
                if (r + later(r) <= N)
                    plan.known[plan.n_new].push_back({r - N, r + later(r) - N, false});
                for (int p = N - P; p <= N; ++p)
                    if (p + later(p) == r) plan.known[plan.n_new].push_back({p - N, r - N, false});
                plan.new_list[plan.n_new++] = r - N;
                changed.push_back(r);
            }
            if (later(N) > 0 && made_at(N + later(N)) < N) plan.link_out = later(N);
            for (int r = N + 1; r < N + P; ++r)
                if (r + later(r) == N && made_at(r) < N) {
                    plan.link_in = r - N;
                    changed.push_back(r);
                }
            if (later(N) < 0) plan.own.push_back({0, later(N), false});
            for (int p = N - P; p < N; ++p)
                if (p + later(p) == N) plan.own.push_back({p - N, 0, false});

            auto usable = [&](int r) { return r > N && made_at(r) <= N; };
            for (int r = N + P; r > N; --r) {
                const int q = r + later(r);
                if (usable(r) && usable(q) && std::max(made_at(r), made_at(q)) == N)
                    plan.tables.push_back({r - N, q - N, false});
            }
            // Go from every changed row to the generation before it, and so on. In sideways
            // searches the last generation of a row comes just before the first one, so that these
            // rows form a circle.
            std::vector<int> visited;
            for (int r : changed) {
                const int q = r + later(r);
                if (later(r) < 0 && usable(q)) plan.checks.push_back({r - N, q - N, true});
                while (std::find(visited.begin(), visited.end(), r) == visited.end()) {
                    visited.push_back(r);
                    int p = N + 1;
                    while (p <= N + P && !(usable(p) && p + later(p) == r)) ++p;
                    if (p > N + P || later(p) < 0) break;
                    plan.checks.push_back(
                        {p - N, r - N,
                         std::find(changed.begin(), changed.end(), r) != changed.end()});
                    r = p;
                }
            }
        }
        for (int x = 0; x < columns; ++x)
            for (int k = 0; k < 4; ++k) bit_at[x][k] = 1ULL << (8 * (x % 8) + k);
        // Bit k: a cell dies if k cells of the row below are alive. Index: 3 cells above, 3 middle
        // cells
        alignas(64) uint8_t code[64];
        for (int index = 0; index < 64; ++index) {
            code[index] = 0;
            for (int k = 0; k < 4; ++k) {
                const int n = std::popcount(unsigned(index)) + k;  // Including the cell itself
                if (!(n == 3 || (n == 4 && ((index >> 4) & 1)))) code[index] |= 1 << k;
            }
        }
        dead_code = _mm512_load_si512(code);
    }
    DepthFirst(const DepthFirst&) = delete;

    int cells(int N, Row row) const {  // Number of live cells of row N, including the mirror image
        if (!search.cfg.diagonal_mirror) return search.cells(row);
        return 2 * std::popcount(row) - (parity[N] ? 0 : int(row & 1));
    }

    // For 8 values of row p and all values of the same row one generation later (`next`): bit v of
    // number i of the result tells whether a row below middle[i] exists that turns it into value v
    __m512i find_fits(int p, __m512i middle, const ValueList& next) const {
        const Plan& plan = plans[residue[p]];
        if (!search.cfg.diagonal_rows)
            return find_fits(_mm512_set1_epi64(rows[p - P]), middle, next, plan);
        const Plan& before = plans[residue[p - P]];
        return diagonal.find_fits(rows + p, parity[p], as_next(rows[p - P + before.next], before),
                                  middle, (plan.flipped ? next.mirrored : next.column) + 2);
    }

    // The same for rows that are not diagonal, where row `above` can be different for each value of
    // the middle row
    __m512i find_fits(__m512i above, __m512i middle, const ValueList& next,
                      const Plan& plan) const {
        const __m512i one = _mm512_set1_epi64(1), ones = _mm512_set1_epi64(-1),
                      zero = _mm512_setzero_si512();
        // Adds the two cells before the strip, see RowSolver::pad
        auto padded = [&](__m512i row, int start) {
            const __m512i moved = _mm512_slli_epi64(row, start + 2);
            if (!half || solver.sym == Sym::Gutter) return moved;
            if (solver.sym == Sym::Odd)
                return _mm512_or_si512(
                    moved, _mm512_or_si512(_mm512_and_si512(row, _mm512_set1_epi64(2)),
                                           _mm512_and_si512(_mm512_srli_epi64(row, 2), one)));
            return _mm512_or_si512(
                moved, _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(row, one), 1),
                                       _mm512_and_si512(_mm512_srli_epi64(row, 1), one)));
        };
        const __m512i a = padded(above, solver.above_start),
                      m = _mm512_slli_epi64(padded(middle, solver.middle_start), 3);
        // Byte x of codes[x / 8]: dead_code for the 3 cells above and the 3 middle cells around
        // cell x-1, 8 cells at a time
        const int first = half, last = std::max(solver.above_start, solver.below_start) + bits + 1;
        __m512i codes[5];
        for (int g = 0; g <= last / 8; ++g) {
            const __m512i from_bit = _mm512_set1_epi64(0x0706050403020100LL
                                                       + 0x0808080808080808LL * g);
            const __m512i index = _mm512_ternarylogic_epi64(
                _mm512_set1_epi8(7), _mm512_multishift_epi64_epi8(from_bit, a),
                // 3 bits of a, the others of m
                _mm512_multishift_epi64_epi8(from_bit, m), 0xCA);
            codes[g] = _mm512_permutexvar_epi8(index, dead_code);
        }
        // Cells x-2, x-1 and x of the row below decide about cell x-1 of the next generation. We go
        // through the strip cell by cell. spq is the set of values that are still possible with
        // cells x-2 = p and x-1 = q. column[x] is cell x-1
        const uint64_t* column = (plan.flipped ? next.mirrored : next.column) + 1 - plan.start;
        // With mirror symmetry the first step is x = 1: cell -1 is the same as cell 0 (even) or 1
        // (odd), or dead (gutter)
        __m512i s00 = ones, s01 = solver.sym == Sym::Gutter ? ones : zero, s10 = zero,
                s11 = solver.sym == Sym::Even ? ones : zero;
        for (int x = first; x <= last; ++x) {
            // Values in which cell x-1 is alive. dead<k> is all ones where the cell dies if k of
            // the 3 cells below are alive. So the values that agree with the rule are born ^
            // dead<k>. 0x60 stands for a & (b ^ c)
            const __m512i born = _mm512_set1_epi64(column[x]), code = codes[x / 8];
            const __m512i dead0 = _mm512_movm_epi64(
                _mm512_test_epi64_mask(code, _mm512_set1_epi64(bit_at[x][0])));
            const __m512i dead1 = _mm512_movm_epi64(
                _mm512_test_epi64_mask(code, _mm512_set1_epi64(bit_at[x][1])));
            const __m512i dead2 = _mm512_movm_epi64(
                _mm512_test_epi64_mask(code, _mm512_set1_epi64(bit_at[x][2])));
            if (x >= solver.last_cell || x < solver.below_start) {  // Cell x is outside the strip
                s00 = _mm512_or_si512(_mm512_ternarylogic_epi64(s00, born, dead0, 0x60),
                                      _mm512_ternarylogic_epi64(s10, born, dead1, 0x60));
                s10 = _mm512_or_si512(_mm512_ternarylogic_epi64(s01, born, dead1, 0x60),
                                      _mm512_ternarylogic_epi64(s11, born, dead2, 0x60));
                s01 = s11 = zero;
                continue;
            }
            const __m512i dead3 = _mm512_movm_epi64(
                _mm512_test_epi64_mask(code, _mm512_set1_epi64(bit_at[x][3])));
            if (solver.sym == Sym::Odd && x == first) {  // Cell -1 is the same as cell 1
                s00 = _mm512_xor_si512(born, dead0); s10 = _mm512_xor_si512(born, dead1);
                s01 = _mm512_xor_si512(born, dead2); s11 = _mm512_xor_si512(born, dead3);
                continue;
            }
            const __m512i t00 = _mm512_or_si512(_mm512_ternarylogic_epi64(s00, born, dead0, 0x60),
                                                _mm512_ternarylogic_epi64(s10, born, dead1, 0x60));
            const __m512i t10 = _mm512_or_si512(_mm512_ternarylogic_epi64(s01, born, dead1, 0x60),
                                                _mm512_ternarylogic_epi64(s11, born, dead2, 0x60));
            const __m512i t01 = _mm512_or_si512(_mm512_ternarylogic_epi64(s00, born, dead1, 0x60),
                                                _mm512_ternarylogic_epi64(s10, born, dead2, 0x60));
            s11 = _mm512_or_si512(_mm512_ternarylogic_epi64(s01, born, dead2, 0x60),
                                  _mm512_ternarylogic_epi64(s11, born, dead3, 0x60));
            s00 = t00; s10 = t10; s01 = t01;
        }
        return _mm512_or_si512(s00, s10);
    }

    void fill_columns(ValueList& list) const {
        // Unused places must be 0
        _mm512_storeu_si512(list.value + list.n, _mm512_setzero_si512());
        for (int k = 0; k < std::max(1, list.n); k += 16) {
            const __m512i values = _mm512_load_si512(list.value + k);
            for (int i = 0; i < bits; ++i) {
                const uint64_t alive = _cvtmask16_u32(
                    _mm512_test_epi32_mask(values, _mm512_set1_epi32(1 << i)));
                list.column[i + 2] = k ? list.column[i + 2] | alive << k : alive;
            }
        }
        if (search.cfg.sym == Sym::Glide)
            for (int i = 0; i < bits; ++i) list.mirrored[i + 2] = list.column[bits + 1 - i];
    }

    // A row as the result of the rule for the row that `plan` belongs to
    Row as_next(Row row, const Plan& plan) const {
        return (plan.flipped ? search.mirrored(row) : row) << plan.start;
    }

    // Removes values of row N + j (n values from `value` on) that do not fit known rows. Returns
    // how many are left.
    int remove_unfit(int N, int j, const std::vector<Link>& known, Row* value, int n) {
        for (const Link& link : known) {
            int kept = 0;
            if (link.to == j) {
                for (int from = 0; from < n; from += 64) {
                    trial.n = std::min(64, n - from);
                    std::copy(value + from, value + from + trial.n, trial.value);
                    fill_columns(trial);
                    const __m512i fits = find_fits(N + link.from,
                                                   _mm512_set1_epi64(rows[N + link.from]), trial);
                    uint64_t ok = _mm512_reduce_or_epi64(fits) & (~0ULL >> (64 - trial.n));
                    for (; ok; ok &= ok - 1) value[kept++] = trial.value[std::countr_zero(ok)];
                }
            } else {
                const Row next = as_next(rows[N + link.to], plans[residue[N + link.from]]);
                for (int i = 0; i < n; ++i)
                    if (solver.solvable(rows[N + link.from - P], value[i], next))
                        value[kept++] = value[i];
            }
            n = kept;
        }
        return n;
    }

    DiagonalRows::Known look_at_diagonal(int r) const {
        const Plan& plan = plans[residue[r - 2 * P]];
        return diagonal.look_at(rows + r, parity[r], as_next(rows[r - 2 * P + plan.next], plan));
    }

    // make_lists() for diagonal rows, which have one new list per row or none. `size` becomes the
    // number of values
    int make_diagonal_list(int N, const Plan& plan, int from, int& size) {
        Level& here = levels[N];
        const int r = N + plan.new_list[0], end = std::min(here.n_choices, from + 64);
        // Row r-P is the middle row of the rule, and row N is the same row one generation later
        const Plan& middle = plans[residue[r - P]];
        const DiagonalRows::Known known = look_at_diagonal(r);
        // Most choices can be ruled out together, before their values are listed
        uint64_t viable = ~0ULL;
        for (const Link& link : plan.tables) {
            const ValueList& p = lists[N + link.from];
            if (link.to != plan.new_list[0] || p.n < 0) continue;
            alignas(64) Row u[64 + 8];
            int n_u = 0;
            for (uint64_t left = here.alive[link.from]; left; left &= left - 1)
                u[n_u++] = p.value[std::countr_zero(left)];
            for (int k = n_u; k % 8; ++k) u[k] = u[0];
            trial.n = end - from;
            for (int c = from; c < end; ++c) trial.value[c - from] = here.choices[c].value;
            fill_columns(trial);
            const int row = N + link.from;
            const Plan &u_plan = plans[residue[row]], &before = plans[residue[row - P]];
            viable = diagonal.find_viable(
                rows + row, parity[row], as_next(rows[row - P + before.next], before), u, n_u,
                known, u_plan.flipped, (middle.flipped ? trial.mirrored : trial.column) + 2);
        }
        const int cells_left = cell_limit - cells_before[N];
        Row* const value = value_memory.get();
        size = 0;
        int to = from;
        for (; to < end; ++to) {
            here.first_value[0][to - from] = uint8_t(size);
            if (!((viable >> (to - from)) & 1)) continue;
            const Row x = rows[N] = here.choices[to].value;
            int n = diagonal.list(known, as_next(x, middle), value, work_memory.get());
            const int most = cells_left - cells(N, x);
            if (most < (half ? 2 : 1) * bits)
                n = int(std::remove_if(value, value + n, [&](Row y) { return cells(r, y) > most; })
                        - value);
            n = remove_unfit(N, plan.new_list[0], plan.known[0], value, n);
            // The list is full. This choice goes to the next list, unless it is too long for any
            // list
            if (size + n > 64) {
                if (to == from) { size = -1; ++to; }
                break;
            }
            for (int v = 0; v < n; v += 16)
                _mm512_storeu_si512(lists[r].value + size + v, _mm512_loadu_si512(value + v));
            size += n;
        }
        return to;
    }

    // Makes the new lists for the choices of row N from number `from` on, until a list is full.
    // Returns the number of the first choice that is not included.
    int make_lists(int N, const Plan& plan, int from) {
        Level& here = levels[N];
        const Choice* const choices = here.choices;
        int size[2] = {0, 0}, to = from, cells_left[2];
        RowSolver::Lines lines[2];
        const Plan* middle[2];
        for (int k = 0; k < plan.n_new && !search.cfg.diagonal_rows; ++k) {
            const int r = N + plan.new_list[k];
            middle[k] = &plans[residue[r - P]];
            cells_left[k] = cell_limit - cells_before[N];
            if (r < N + P) lines[k] = solver.lines(rows[r - 2 * P], rows[r - P]);
        }
        if (search.cfg.diagonal_rows)
            to = plan.n_new ? make_diagonal_list(N, plan, from, size[0])
                            : std::min(here.n_choices, from + 64);
        // The usual case: all choices together
        else if (plan.n_new == 1 && plan.new_list[0] < P && plan.known[0].empty()
                 && cells_left[0] >= (half ? 2 : 1) * 2 * bits && here.n_choices - from <= 64) {
            Row next[64];
            for (int c = from; c < here.n_choices; ++c)
                next[c - from] = as_next(choices[c].value, *middle[0]);
            here.first_value[0][0] = 0;
            size[0] = solver.list_all(lines[0], next, here.n_choices - from,
                                      lists[N + plan.new_list[0]].value, here.first_value[0] + 1);
            if (size[0] >= 0) to = here.n_choices;
            else size[0] = 0;
        }
        here.reachable[0] = here.reachable[1] = ~0ULL;
        for (bool full = to > from; to < here.n_choices && to - from < 64 && !full; ++to) {
            const Row x = rows[N] = choices[to].value;
            const int with_x = cells(N, x);
            int found[2] = {0, 0};
            for (int k = 0; k < plan.n_new; ++k) here.first_value[k][to - from] = uint8_t(size[k]);
            for (int k = 0; k < plan.n_new; ++k) {
                const int r = N + plan.new_list[k], space = 64 - size[k];
                if (r == N + P) lines[k] = solver.lines(rows[N - P], x);
                const int most = half ? (cells_left[k] - with_x + 1) >> 1 : cells_left[k] - with_x;
                Row* value = lists[r].value + size[k];
                found[k] = solver.list(lines[k], as_next(rows[r - P + middle[k]->next], *middle[k]),
                                       most, value, space, work_memory.get());
                if (found[k] > space) full = true;
                else if (!plan.known[k].empty())
                    found[k] = remove_unfit(N, plan.new_list[k], plan.known[k], value, found[k]);
            }
            if (full && to > from) break;  // This choice goes to the next lists
            for (int k = 0; k < plan.n_new; ++k)
                size[k] = found[k] > 64 - size[k] ? -1 : size[k] + found[k];
        }
        for (int k = 0; k < plan.n_new; ++k) {
            ValueList& list = lists[N + plan.new_list[k]];
            list.n = size[k];
            if (list.n < 0) continue;
            here.first_value[k][to - from] = uint8_t(list.n);
            fill_columns(list);
        }
        for (const Link& link : plan.tables) {
            ValueList &p = lists[N + link.from], &q = lists[N + link.to];
            p.has_table = p.n > 0 && q.n > 0;
            if (!p.has_table) continue;
            int k_new = 0;  // Number of p among the new lists
            while (k_new < plan.n_new && plan.new_list[k_new] != link.from) ++k_new;
            p.in_table = k_new < plan.n_new ? ~0ULL >> (64 - p.n) : here.alive[link.from];
            alignas(64) Row values[64 + 16], above[64 + 16];
            int n_table = 0;
            for (int k = 0; k < p.n; k += 16) {
                const uint32_t used = uint32_t(p.in_table >> k) & 0xFFFF;
                _mm512_storeu_si512(values + n_table,
                                    _mm512_maskz_compress_epi32(_cvtu32_mask16(used),
                                                                _mm512_load_si512(p.value + k)));
                n_table += std::popcount(used);
            }
            // The row above is row N itself, which differs between the choices
            const bool own_above = link.from == P;
            if (own_above) for (int c = from; c < to; ++c)
                    for (int v = here.first_value[k_new][c - from];
                         v < here.first_value[k_new][c - from + 1]; ++v)
                        above[v] = choices[c].value;
            __m512i a = _mm512_setzero_si512();
            __m512i any = _mm512_setzero_si512();
            for (int k = 0; k < n_table; k += 8) {
                if (own_above)
                    a = _mm512_cvtepu32_epi64(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(above + k)));
                const __m512i m = _mm512_cvtepu32_epi64(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(values + k)));
                const int unused = std::max(0, k + 8 - n_table);
                const __m512i fits = _mm512_maskz_mov_epi64(
                    _cvtu32_mask8(0xFFu >> unused),
                    own_above ? find_fits(a, m, q, plans[residue[N + link.from]])
                              : find_fits(N + link.from, m, q));
                _mm512_store_si512(p.fits + k, fits);
                any = _mm512_or_si512(any, fits);
            }
            for (int k = 0; k < plan.n_new; ++k)
                if (plan.new_list[k] == link.to)
                    here.reachable[k] = uint64_t(_mm512_reduce_or_epi64(any));
        }
        return to;
    }

    // Chooses a value for row N (number c of the choices that share the new lists) and removes all
    // values of later rows that do not fit any more. Returns false if a row has no possible value
    // left.
    bool choose(int N, const Plan& plan, Choice choice, int c) {
        const Level& here = levels[N];
        uint64_t* alive = levels[N + 1].alive - 1;  // alive[j] is the set for row N + j
        _mm512_storeu_si512(alive + 1, _mm512_loadu_si512(here.alive + 1));
        if (P > 9) {
            _mm512_storeu_si512(alive + 9, _mm512_loadu_si512(here.alive + 9));
            _mm512_storeu_si512(alive + 17, _mm512_loadu_si512(here.alive + 17));
        }
        // The part of the new list that belongs to this choice
        for (int k = 0; k < plan.n_new; ++k) {
            const int j = plan.new_list[k], start = here.first_value[k][c],
                      count = here.first_value[k][c + 1] - start;
            if (lists[N + j].n < 0) continue;
            if (count == 0) return false;
            alive[j] = (~0ULL >> (64 - count)) << start & here.reachable[k];
            if (!alive[j]) return false;
        }
        if (plan.link_out && lists[N + plan.link_out].n >= 0) {
            const ValueList& p = lists[N];
            const uint64_t fits =
                choice.place >= 0 && p.has_table
                    ? p.fits[std::popcount(p.in_table & ((1ULL << choice.place) - 1))]
                    : uint64_t(_mm512_reduce_or_epi64(
                          find_fits(N, _mm512_set1_epi64(choice.value), lists[N + plan.link_out])));
            if (!(alive[plan.link_out] &= fits)) return false;
        }
        if (plan.link_in && lists[N + plan.link_in].n >= 0) {
            const int j = plan.link_in;
            const Plan& earlier = plans[residue[N + j]];
            for (uint64_t left = alive[j]; left; left &= left - 1)
                if (!solver.solvable(rows[N + j - P], lists[N + j].value[std::countr_zero(left)],
                                     as_next(choice.value, earlier)))
                    alive[j] &= ~(left & -left);
            if (!alive[j]) return false;
        }
        bool changed = true;
        for (const Link& link : plan.checks) {
            if (!changed && !link.always) continue;
            const ValueList& p = lists[N + link.from];
            if (p.n < 0 || !p.has_table) { changed = false; continue; }
            const __m512i later = _mm512_set1_epi64(alive[link.to]);
            uint64_t fit = _cvtmask8_u32(_mm512_test_epi64_mask(_mm512_load_si512(p.fits), later));
            if (p.in_table >> 8) for (int k = 8; k < std::popcount(p.in_table); k += 8)
                    fit |= uint64_t(_cvtmask8_u32(
                               _mm512_test_epi64_mask(_mm512_load_si512(p.fits + k), later)))
                           << k;
            const uint64_t before = alive[link.from], left = before & _pdep_u64(fit, p.in_table);
            if (!left) return false;
            changed = left != before;
            alive[link.from] = left;
        }
        rows[N] = choice.value;
        cells_before[N + 1] = cells_before[N] + cells(N, choice.value);
        return true;
    }

    // Collects all values of row N that are left. If it has no list, they are found here.
    void find_choices(int N, const Plan& plan) {
        Level& here = levels[N];
        const ValueList& list = lists[N];
        Choice* choice = free_choices;
        here.choices = choice;
        here.at = 0;
        if (list.n >= 0) {
            for (uint64_t left = here.alive[0]; left; left &= left - 1) {
                const int place = std::countr_zero(left);
                *choice++ = {list.value[place], place};
            }
        } else {
            Row* const value = value_memory.get();
            const int found = search.cfg.diagonal_rows
                                  ? diagonal.list(look_at_diagonal(N),
                                                  as_next(rows[N - P + plan.next], plan), value,
                                                  work_memory.get())
                                  : solver.list(solver.lines(rows[N - 2 * P], rows[N - P]),
                                                as_next(rows[N - P + plan.next], plan), 32, value,
                                                max_values, work_memory.get());
            if (found > max_values
                || size_t(free_choices - choice_memory.get() + found) > max_choices) {
                std::cerr << "Too many possible rows. This strip is too wide for the depth-first "
                             "search\n";
                std::exit(1);
            }
            const int n = remove_unfit(N, 0, plan.own, value, found);
            for (int i = 0; i < n; ++i) *choice++ = {value[i], -1};
        }
        // The front has a shorter period, so that only one choice is left
        if (N < front_end && N % group >= front_step) {
            const Choice* const same = std::find_if(free_choices, choice, [&](const Choice& c) {
                return c.value == rows[N - front_step];
            });
            const bool found = same != choice;
            if (found) *free_choices = *same;
            choice = free_choices + found;
        }
        here.n_choices = int(choice - free_choices);
        free_choices = choice;
    }

    // The window before row N, with or without its independent parts. A window and its mirror image
    // have the same hash. In the front with a shorter period, the place in the ship matters as well
    uint64_t window_hash(int N, bool with_parts) const {
        const auto add = [](uint64_t& hash, Row row) {
            hash = (hash ^ row) * 0xD6E8FEB86659FD93ULL;
            hash ^= hash >> 32;
        };
        uint64_t hash = 0x9E3779B97F4A7C15ULL + (parity ? parity[N] : 0)
                        + 2 * uint64_t(std::max(0, front_end - N)),
                 mirror = hash;
        for (const Row* row = rows + N - window; row < rows + N; ++row) add(hash, *row);
        if (use_mirror)
            for (const Row* row = rows + N - window; row < rows + N; ++row)
                add(mirror, search.mirrored(*row));
        const int place = N / P - 1, n = with_parts && place >= 0 ? n_parts[place] : 1;
        for (int g = 0; g < n && n > 1; ++g) {  // Independent parts, in any order
            const Row* const cells = part_cells.data() + (size_t(place) * max_parts + g) * window;
            uint64_t part = 1, part_mirror = 1;
            for (int k = 0; k < window; ++k) {
                add(part, cells[k]);
                if (use_mirror) add(part_mirror, search.mirrored(cells[k]));
            }
            hash += part * part; mirror += part_mirror * part_mirror;
        }
        return use_mirror ? std::min(hash, mirror) : hash;
    }

    // Level::state after one more row
    static uint64_t next_state(uint64_t state, Row row) {
        const uint64_t mixed = (state ^ (row + 1)) * 0xD6E8FEB86659FD93ULL;
        return mixed ^ mixed >> 32;
    }

    // Pass 1: is the window before row N new? `entry` is its place in the table.
    bool is_new(int N, WindowTable::Entry*& entry) {
        const int k = N / P - 1;
        path[k] = window_hash(N, parts_common);
        bool result;
        entry = shared.visited.add(path[k], uint64_t(cells_before[N]), result);
        if (result || (entry->load(std::memory_order_relaxed) & WindowTable::dead_end))
            return result;
        ++n_open;
        if (shared.alive.contains(path[k])) shared.set_alive(path.data(), k);
        else {
            merges.push_back(uint64_t(k + 1));
            merges.insert(merges.end(), path.begin(), path.begin() + k + 1);
        }
        return false;
    }

    // Finds the independent parts of a partial ship (see "Connected parts" above) after row N, the
    // last row of a place. Returns false if a part is finished, which means that all of its cells
    // have left the window, while there are other parts. The parts of the window are stored in
    // part_cells, for use in the next call and in window_hash. This works on whole rows: `set` is a
    // set of cells that grows until nothing else is connected to it.
    bool find_parts(int N) {
        // The rule needs `reach` rows before and after a row
        const int n_rows = window + P, first = N + 1 - n_rows,
                  reach = search.cfg.diagonal_rows ? 2 : 1;
        const Row* const live = rows + first;
        const int place = (N + 1) / P - 1;
        const bool gutter = search.cfg.sym == Sym::Gutter,
                   odd = search.cfg.sym == Sym::Odd || gutter, even = search.cfg.sym == Sym::Even;
        // Rows as they are used in the rule around row k. The gutter becomes cell 0 of the strip,
        // and `side` adds up the cells next to each cell
        auto moved = [&](Row row, int down) {
            return uint64_t(row) << (gutter
                                     + (down < 0 ? solver.above_start
                                        : down   ? solver.below_start
                                                 : solver.middle_start));
        };
        auto before = [&](uint64_t row) {
            return row << 1 | (odd ? row >> 1 & 1 : even ? row & 1 : 0);
        };
        auto around = [&](uint64_t row) { return row | before(row) | row >> 1; };

        // centre[k]: the cells of row first + k where the rule connects all live cells around it:
        // cells that are alive in the next generation, or that are dead then because of 4 or more
        // live neighbours
        uint64_t centre[5 * 24];
        const int k_first = n_rows - (reach + 1) * P;
        for (int k = k_first; k < n_rows; ++k) {
            const Plan& plan = plans[residue[first + k]];
            const int next = k + plan.next;
            centre[k] = next < n_rows ? uint64_t(as_next(live[next], plan)) << gutter : 0;
            if (k + reach * P >= n_rows) continue;
            DiagonalRows::Digits n;
            if (search.cfg.diagonal_rows) {
                const int e = parity[first + k];
                for (const Row x :
                     {live[k - 2 * P], diagonal.low(live[k - P], e), diagonal.high(live[k - P], e),
                      diagonal.left(live[k], e), live[k] >> 1, diagonal.low(live[k + P], e),
                      diagonal.high(live[k + P], e), live[k + 2 * P]})
                    n.add(x);
            } else {
                for (int down = -1; down <= 1; ++down) {
                    const uint64_t row = moved(live[k + down * P], down);
                    n.add(before(row)); n.add(row >> 1);
                    if (down) n.add(row);
                }
            }
            centre[k] |= n.c;
        }
        // Adds everything that is connected with the cells in `set`
        auto grow = [&](Row* set) {
            for (bool changed = true; changed && !std::equal(set, set + n_rows, live);) {
                changed = false;
                for (int k = k_first; k < n_rows; ++k) {
                    const Plan& plan = plans[residue[first + k]];
                    const int next = k + plan.next, last = std::min(reach, (n_rows - 1 - k) / P);
                    if (next >= n_rows || !centre[k]) continue;
                    if (search.cfg.diagonal_rows) {
                        const int e = parity[first + k];
                        Row near = set[k - 2 * P] | diagonal.low(set[k - P], e)
                                   | diagonal.high(set[k - P], e) | diagonal.left(set[k], e)
                                   | set[k] >> 1 | set[k];
                        if (last >= 1)
                            near |= diagonal.low(set[k + P], e) | diagonal.high(set[k + P], e);
                        if (last >= 2) near |= set[k + 2 * P];
                        const Row hits = Row(centre[k]) & (near | as_next(set[next], plan));
                        if (!hits) continue;
                        const Row beside = e ? hits | hits << 1 : hits | hits >> 1,
                                  same = hits | diagonal.left(hits, e) | hits >> 1;
                        const auto add = [&](int row, Row cells) {
                            const Row more = live[row] & cells & ~set[row];
                            set[row] |= more;
                            changed |= more != 0;
                        };
                        add(k - 2 * P, hits); add(k - P, beside); add(k, same);
                        if (last >= 1) add(k + P, beside);
                        if (last >= 2) add(k + 2 * P, hits);
                        add(next, as_next(hits, plan));
                    } else {
                        uint64_t near = moved(set[k - P], -1) | moved(set[k], 0);
                        if (last >= 1) near |= moved(set[k + P], 1);
                        const uint64_t hits = centre[k]
                                              & (around(near)
                                                 | uint64_t(as_next(set[next], plan)) << gutter);
                        if (!hits) continue;
                        const uint64_t cells = around(hits);
                        const auto add = [&](int row, Row x) {
                            const Row more = live[row] & x & ~set[row];
                            set[row] |= more;
                            changed |= more != 0;
                        };
                        add(k - P, Row(cells >> (gutter + solver.above_start)));
                        add(k, Row(cells >> (gutter + solver.middle_start)));
                        if (last >= 1) add(k + P, Row(cells >> (gutter + solver.below_start)));
                        const Row there = Row(hits >> (gutter + plan.start));
                        add(next, plan.flipped ? search.mirrored(there) : there);
                    }
                }
            }
        };

        // Cells that do not belong to a part yet, and the present part
        Row left[5 * 24], set[5 * 24];
        std::copy(live, live + n_rows, left);
        const int n_before = place > 0 ? n_parts[place - 1] : 1;
        const Row* const parts_before = part_cells.data()
                                        + size_t(std::max(0, place - 1)) * max_parts * window;
        Row* const parts_now = part_cells.data() + size_t(place) * max_parts * window;
        std::vector<char> used(size_t(n_before), 0);
        int n = 0;
        bool too_many = false;
        // Start with a part of the last window, or with any cell that is left
        for (int from = 0;;) {
            std::fill(set, set + n_rows, 0);
            while (from < n_before && used[size_t(from)]) ++from;
            if (from < n_before) {
                used[size_t(from)] = 1;
                if (n_before == 1) std::copy(live, live + window, set);
                else
                    std::copy(parts_before + from * window, parts_before + (from + 1) * window,
                              set);
            } else {
                int k = 0;
                while (k < n_rows && !left[k]) ++k;
                if (k == n_rows) break;
                set[k] = left[k] & -left[k];
            }
            for (bool merged = true; merged;) {
                grow(set);
                merged = false;
                // Other parts of the last window that are connected with this one now
                for (int g = from; g < n_before && n_before > 1; ++g) {
                    if (used[size_t(g)]) continue;
                    bool touches = false;
                    for (int k = 0; k < window; ++k)
                        touches |= (set[k] & parts_before[g * window + k]) != 0;
                    if (!touches) continue;
                    used[size_t(g)] = 1; merged = true;
                    for (int k = 0; k < window; ++k) set[k] |= parts_before[g * window + k];
                }
            }
            Row in_window = 0, any = 0;
            for (int k = 0; k < n_rows; ++k) {
                left[k] &= ~set[k];
                any |= set[k];
                if (k >= P) in_window |= set[k];
            }
            if (!any) continue;
            if (!in_window) {  // Finished. This is only allowed if it is the only part
                for (int k = 0; k < n_rows; ++k) if (live[k] & ~set[k]) return false;
                n = 1;
                break;
            }
            if (n < max_parts) std::copy(set + P, set + n_rows, parts_now + n * window);
            else too_many = true;
            ++n;
        }
        n_parts[place] = too_many ? 1 : std::max(1, n);  // Treating them as connected loses nothing
        return true;
    }

    // Tries all choices of row N
    void visit(int N) {
        if (N >= last_row) { shared.too_long = true; ++n_open; return; }
        Level& here = levels[N];
        const Plan& plan = plans[residue[N]];
        Choice* const free_before = free_choices;
        const double weight = here.weight / std::max(1, here.n_choices);
        const bool count_done = N < 3 * P, last_generation = residue[N] == P - 1;
        while (here.at < here.n_choices) {
            const int from = here.at, to = make_lists(N, plan, from);
            while (here.at < std::min(to, here.n_choices)) {
                const int c = here.at++;
                if (count_done) done += weight;
                // Quick test, more than half of the choices fail here
                if (plan.n_new && lists[N + plan.new_list[0]].n >= 0) {
                    const int start = here.first_value[0][c - from],
                              count = here.first_value[0][c - from + 1] - start;
                    if (count == 0 || !(here.reachable[0] >> start & (~0ULL >> (64 - count))))
                        continue;
                }
                if (!choose(N, plan, here.choices[c], c - from)) continue;
                const int total = cells_before[N + 1],
                          in_window = total - cells_before[N + 1 - window];
                if (total > cell_limit) continue;
                if (in_window == 0) {  // Only dead rows in the window: a complete ship
                    // Pass 1 finds only some ships, but it is good to know them early
                    search.report(std::vector<Row>(rows, rows + N + 1), out);
                    if (shared.pass == 1)
                        shared.set_alive(path.data(), (N + 1) / P - (last_generation ? 1 : 0));
                    ++n_open;
                    continue;
                }
                if (last_generation && (parts_common || shared.pass == 2) && !find_parts(N))
                    continue;
                WindowTable::Entry* entry = nullptr;
                if (last_generation && shared.pass == 1 && !is_new(N + 1, entry)) continue;
                const bool remember = last_generation || shared.pass == 2;
                uint64_t& state = levels[N + 1].state;
                if (shared.pass == 2) {
                    if (last_generation && !shared.alive.contains(window_hash(N + 1, parts_common)))
                        continue;
                    state = last_generation ? window_hash(N + 1, true)
                                            : next_state(here.state, rows[N]);
                    if (shared.failed.cells(state) <= uint64_t(total)) continue;
                }
                const uint64_t open_before = n_open,
                               stored = entry ? entry->load(std::memory_order_relaxed) : 0;
                if (remember) shared_rows[N + 1] = 0;
                // Partial ships take longer in pass 2
                if ((++n_nodes & (shared.pass == 1 ? 1023 : 7)) == 0) {
                    if (shared.stop.load(std::memory_order_relaxed)) return;
                    if (shared.n_idle.load(std::memory_order_relaxed) > 0
                        && shared.n_tasks.load(std::memory_order_relaxed) < omp_get_num_threads())
                        give_work(N);
                }
                if (count_done && N + 1 < 3 * P) done -= weight;
                levels[N + 1].weight = weight;
                find_choices(N + 1, plans[residue[N + 1]]);
                visit(N + 1);
                free_choices = free_before;
                if (shared.stop.load(std::memory_order_relaxed)) return;
                // No ship can be finished from this window
                if (remember && n_open == open_before && !shared_rows[N + 1]) {
                    uint64_t old = stored;
                    bool is_new;
                    if (shared.pass == 2) shared.failed.add(state, uint64_t(total), is_new);
                    else if (entry)
                        entry->compare_exchange_strong(old, stored | WindowTable::dead_end,
                                                       std::memory_order_relaxed);
                }
            }
        }
    }

    // Gives the untried choices of the earliest possible row to other threads
    void give_work(int N) {
        for (int k = first_level; k <= N; ++k) {
            Level& level = levels[k];
            if (level.at >= level.n_choices) continue;
            std::lock_guard<std::mutex> guard(shared.lock);
            const int per_task = 1 + (level.n_choices - level.at) / 20000;
            for (int c = level.at; c < level.n_choices; c += per_task) {
                Task task{std::vector<Row>(rows, rows + k),
                          {},
                          level.weight / level.n_choices * per_task};
                for (int i = c; i < std::min(c + per_task, level.n_choices); ++i)
                    task.choices.push_back(level.choices[i].value);
                shared.tasks.push_back(task);
            }
            shared.n_tasks = int(shared.tasks.size());
            level.n_choices = level.at;
            std::fill(shared_rows.begin(), shared_rows.begin() + k + 1, 1);
            return;
        }
    }

    // Rebuilds the lists by choosing the last P rows of the task again, and searches from there
    void run_task(const Task& task) {
        const int N = int(task.rows.size());
        std::copy(task.rows.begin(), task.rows.end(), rows);
        for (int r = 0; r < N; ++r) cells_before[r + 1] = cells_before[r] + cells(r, rows[r]);
        for (int k = 0; (k + 1) * P <= N; ++k) {
            if (parts_common || shared.pass == 2) find_parts((k + 1) * P - 1);
            path[k] = window_hash((k + 1) * P, parts_common);
        }
        levels[N].state = window_hash(N / P * P, true);
        for (int r = N / P * P; r < N; ++r)
            levels[N].state = next_state(levels[N].state, rows[r]);
        for (int r = N - P; r <= N + P; ++r) lists[r].n = -1;
        for (int k = N - P; k < N; ++k) {
            const Choice only = {k < 0 ? 0 : task.rows[k], -1};
            levels[k].choices = &only;
            levels[k].n_choices = 1;
            make_lists(k, plans[residue[k]], 0);
            choose(k, plans[residue[k]], only, 0);
        }
        free_choices = choice_memory.get();
        int n = 0;
        if (task.choices.empty() || lists[N].n >= 0) {
            find_choices(N, plans[residue[N]]);
            for (int i = 0; i < levels[N].n_choices; ++i) {
                // The first row of a ship: not empty, and only one of two mirror images. Later
                // rows: only the values of this task
                const Row x = choice_memory[i].value;
                if (task.choices.empty()
                        ? x != 0 && !(use_mirror && !parity && search.mirrored(x) < x)
                        : std::find(task.choices.begin(), task.choices.end(), x)
                              != task.choices.end())
                    choice_memory[n++] = choice_memory[i];
            }
        } else for (Row x : task.choices) choice_memory[n++] = {x, -1};
        free_choices = choice_memory.get() + n;
        levels[N].choices = choice_memory.get();
        levels[N].at = 0;
        levels[N].n_choices = n;
        levels[N].weight = task.weight;
        first_level = N;
        visit(N);
    }

    void work() {
        while (true) {
            Task task;
            bool found = false;
            ++shared.n_idle;
            while (!found) {
                if (shared.n_tasks > 0) {
                    std::lock_guard<std::mutex> guard(shared.lock);
                    if (shared.tasks.empty()) continue;
                    task = std::move(shared.tasks.back());
                    shared.tasks.pop_back();
                    shared.n_tasks = int(shared.tasks.size());
                    --shared.n_idle;
                    found = true;
                } else {
                    if (shared.stop || shared.n_idle == omp_get_num_threads()) break;
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
            }
            if (!found) break;
            const uint64_t before = n_nodes;
            run_task(task);
            shared.n_nodes += n_nodes - before;
            std::lock_guard<std::mutex> guard(shared.lock);
            shared.done += done;
            done = 0;
        }
        std::lock_guard<std::mutex> guard(shared.lock);
        shared.merges.push_back(std::move(merges));
    }
};

void Search::run_depth_first() {
    const auto t0 = std::chrono::steady_clock::now();
    auto seconds = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    std::ofstream out(cfg.output.empty() ? "/dev/null" : cfg.output);
    DepthFirst::Shared shared;
    shared.visited.allocate(cfg.table_gb);
    // Memory is only used when it is needed
    shared.alive.allocate(std::max(1.0, cfg.table_gb / 4));
    std::atomic<bool> finished{false};
    std::thread clock([&] {
        double next_line = 10;
        while (!finished) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (seconds() > cfg.time_limit || n_ships >= cfg.max_ships) shared.stop = true;
            if (cfg.verbose && seconds() > next_line) {
                next_line *= 1.5;
                std::fprintf(stderr,
                             "%.0f s: pass %d, %.4g partial ships, about %.3g %% done, %zu ships\n",
                             seconds(), shared.pass, double(shared.n_nodes), 100 * shared.done,
                             n_ships.load());
            }
        }
    });
    auto run_pass = [&] {
        // The first live row can be any of the g rows that share a position in the sequence
        const int n_starts = cfg.sideways ? 1 : std::gcd(P, cfg.rows_moved());
        std::vector<int> starts;
        for (int N = 0; N < n_starts; ++N) starts.push_back(N);
        // The first diagonal row can be even or odd. With glide symmetry, half a period changes one
        // into the other
        if (cfg.diagonal_rows && cfg.sym != Sym::Glide)
            for (int N = 0; N < n_starts; ++N) starts.push_back(P + N);
        // No choices: all first rows
        for (int N : starts)
            shared.tasks.push_back({std::vector<Row>(N, 0), {}, 1.0 / double(starts.size())});
        shared.n_tasks = int(shared.tasks.size());
        shared.n_idle = 0;
        shared.done = 0;
        #pragma omp parallel
        {
            DepthFirst thread(*this, shared, out);
            thread.work();
        }
    };
    run_pass();
    // If a partial ship led to a window from which a ship can be finished, all its windows are
    // useful as well
    for (bool found = true; found && !shared.stop;) {
        std::atomic<bool> any{false};
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < shared.merges.size(); ++i) {
            std::vector<uint64_t>& m = shared.merges[i];
            size_t kept = 0;
            for (size_t k = 0, n; k < m.size(); k += n + 1) {
                n = size_t(m[k]);
                if (shared.alive.contains(m[k + n])) {
                    shared.set_alive(&m[k + 1], int(n));
                    any = true;
                } else {
                    std::copy(m.begin() + k, m.begin() + k + n + 1, m.begin() + kept);
                    kept += n + 1;
                }
            }
            m.resize(kept);
        }
        found = any;
    }
    const uint64_t n_nodes = shared.n_nodes;
    const bool out_of_time = shared.stop, too_long = shared.too_long;
    if (shared.n_alive > 0) {  // Also after a stop: the ships found until then
        shared.pass = 2;
        shared.failed.allocate(std::max(1.0, cfg.table_gb / 4));
        shared.stop = false;
        shared.tasks.clear();
        const double limit = cfg.time_limit;
        cfg.time_limit = seconds() + std::max(60.0, limit);
        run_pass();
        cfg.time_limit = limit;
    }
    finished = true;
    clock.join();
    static const char* names[] = {"none", "odd", "even", "glide", "gutter"};
    std::printf("P=%d shift=%d shear=%d drift=%d sym=%s width=%d max_cells=%d%s: %zu ships, %s, "
                "depth first, %.6g partial ships, %.1f s\n",
                P, cfg.shift, cfg.shear, cfg.drift,
                cfg.sideways          ? "sideways"
                : cfg.diagonal_mirror ? "dmirror"
                : cfg.diagonal_rows   ? cfg.sym == Sym::Glide ? "dglide" : "dnone"
                                      : names[int(cfg.sym)],
                cfg.width, cfg.max_cells,
                cfg.front_period ? (" front_period=" + std::to_string(cfg.front_period)
                                    + " front_rows=" + std::to_string(cfg.front_rows))
                                       .c_str()
                                 : "",
                n_ships.load(),
                out_of_time || shared.stop ? "out of time"
                : too_long                 ? "incomplete"
                                           : "COMPLETE",
                double(n_nodes), seconds());
}
#endif

#ifdef DEPTH_FIRST
// Compares DiagonalRows with a direct evaluation of the rule for random rows
bool self_test_diagonal() {
    std::mt19937 rng(2);
    size_t n_values = 0, n_long = 0, n_pairs = 0;
    for (bool mirror : {false, true})
        for (int bits : {2, 3, 4, 5, 6, 7, 9, 10, 17})  // list() handles 8 cells at a time
            for (int e : {0, 1})
                for (int trial = 0; trial < (bits < 8 ? 150 : bits < 16 ? 40 : 3); ++trial) {
                    DiagonalRows solver;
                    solver.init(1, bits, mirror);
                    // row[-4] to row[2] are rows s-4 to s+2 of one generation. Row s has parity e
                    Row memory[7], *row = memory + 4;
                    for (Row& x : memory) x = rng() & rng() & solver.full;
                    auto alive = [&](Row x, int parity, int d) {  // Is the cell at place d alive?
                        if (mirror) d = std::abs(d);
                        return d >= 0 && (d - parity) / 2 < bits && (d - parity) % 2 == 0
                               && ((x >> ((d - parity) / 2)) & 1);
                    };
                    // Can the row k rows after row[0] turn into `next`? The last of its 5 rows is
                    // `last`, or anything (free_last)
                    auto rule = [&](int k, Row next, bool free_last, Row last) {
                        const int p = (e + k + 100) % 2, q = 1 - p;
                        for (int d = (mirror ? 0 : -6) + p; d <= 2 * bits + 6; d += 2) {
                            const int self = alive(row[k], p, d),
                                      n = alive(row[k - 2], p, d) + alive(row[k - 1], q, d - 1)
                                          + alive(row[k - 1], q, d + 1) + alive(row[k], p, d - 2)
                                          + alive(row[k], p, d + 2) + alive(row[k + 1], q, d - 1)
                                          + alive(row[k + 1], q, d + 1);
                            bool ok = false;
                            for (int z = 0; z < 2; ++z) {
                                const bool possible = free_last
                                                          ? z == 0 || (d >= 0 && (d - p) / 2 < bits)
                                                          : z == int(alive(last, p, d));
                                ok |= possible
                                      && (n + z == 3 || (n + z == 2 && self))
                                             == bool(alive(next, p, d));
                            }
                            if (!ok) return false;
                        }
                        return true;
                    };
                    // All values of row[0]: the rule around row[-2] is complete, the one around
                    // row[-1] is not. The border of the strip next to row[-2] has to be right
                    // already, which is the case if there is any solution for row[-1]
                    Row next_a = rng() & rng() & solver.full,
                        next_b = rng() & rng() & rng() & solver.full;
                    if (trial % 2) {  // Take the real next generation, so that there is a solution
                        next_a = next_b = 0;
                        for (int i = 0; i < bits; ++i) {
                            // Only the cells that are possible in the strip are tested by rule()
                            for (Row* next : {&next_a, &next_b}) {
                                const int k = next == &next_a ? -2 : -1, p = (e + k + 100) % 2;
                                const int q = 1 - p, d = 2 * i + p, self = alive(row[k], p, d);
                                const int n = alive(row[k - 2], p, d) + alive(row[k - 1], q, d - 1)
                                              + alive(row[k - 1], q, d + 1)
                                              + alive(row[k], p, d - 2) + alive(row[k], p, d + 2)
                                              + alive(row[k + 1], q, d - 1)
                                              + alive(row[k + 1], q, d + 1)
                                              + alive(row[k + 2], p, d);
                                if (n == 3 || (n == 2 && self)) *next |= Row(1) << i;
                            }
                        }
                    }
                    const auto border_ok = [&](int k) {
                        const int p = (e + k + 100) % 2, q = 1 - p;
                        for (int d : {-1, 2 * bits})
                            if ((d + 2) % 2 == p && !(mirror && d < 0)
                                && alive(row[k - 1], q, d - 1) + alive(row[k - 1], q, d + 1)
                                           + alive(row[k], p, d - 2) + alive(row[k], p, d + 2)
                                           + alive(row[k + 1], q, d - 1)
                                           + alive(row[k + 1], q, d + 1)
                                       == 3)
                                return false;
                        return true;
                    };
                    if (!border_ok(-2)) continue;
                    std::vector<Row> found(size_t(solver.full) + 65), work(found.size()), expected;
                    const DiagonalRows::Known known = solver.look_at(row, e, next_a);
                    found.resize(size_t(solver.list(known, next_b, found.data(), work.data())));
                    for (Row y = 0; y <= solver.full; ++y) {
                        row[0] = y;
                        if (rule(-2, next_a, false, y) && rule(-1, next_b, true, 0))
                            expected.push_back(y);
                    }
                    std::sort(found.begin(), found.end());
                    if (found != expected) {
                        std::printf(
                            "self-test FAILED: values of diagonal rows, mirror %d bits %d e %d\n",
                            mirror, bits, e);
                        return false;
                    }
                    n_values += found.size();
                    if (bits > 8) n_long += found.size();
                    // Pairs of a value of row[0] and its next generation: is there a row[1]? The
                    // border of row[-1] must be right for this value
                    const Row value = rng() & rng() & solver.full,
                              next = rng() & rng() & solver.full;
                    row[0] = value;
                    if (!border_ok(-1)) continue;
                    uint64_t column[24];
                    for (int i = 0; i < bits; ++i) column[i] = (next >> i) & 1;
                    const bool fits = _mm512_reduce_or_epi64(solver.find_fits(
                                          row, e, next_b, _mm512_set1_epi64(value), column))
                                      & 1;
                    bool possible = false;
                    for (Row y = 0; y <= solver.full; ++y) {
                        row[1] = y;
                        possible |= rule(-1, next_b, false, y) && rule(0, next, true, 0);
                    }
                    if (fits != possible) {
                        std::printf(
                            "self-test FAILED: pairs of diagonal rows, mirror %d bits %d e %d\n",
                            mirror, bits, e);
                        return false;
                    }
                    n_pairs += fits;
                }
    std::printf("self-test of diagonal rows PASSED (%zu values, %zu of them in long rows, %zu "
                "possible pairs)\n", n_values, n_long, n_pairs);
    return true;
}
#endif

// Compares RowSolver with a direct evaluation of the rule for all possible rows `below`
bool self_test() {
    std::mt19937 rng(1);
    size_t n_solutions = 0;
    // Strips across the direction of travel (sideways, shear -1) are also tested with moved = 1:
    // the strip starts one cell earlier in the next generation
    for (Sym sym : {Sym::None, Sym::Odd, Sym::Even, Sym::Gutter})
        for (int shear : {0, 1, -1})
            for (int moved : {0, 1})
                for (int bits = 2; bits <= 9; ++bits) {
                    if ((sym != Sym::None && (shear || moved)) || (shear == 1 && moved)) continue;
                    Config cfg;
                    cfg.sym = sym;
                    cfg.shear = shear;
                    cfg.sideways = shear == 0 && moved;
                    RowSolver solver;
                    solver.init(cfg, bits);
                    const int next_start = solver.middle_start - moved;
                    // Live cells of a stored row; `start` is where the strip begins in this row
                    auto alive = [&](Row row, int start, int i) {
                        i -= start;
                        if (i < 0 && sym == Sym::Odd) i = -i;
                        if (i < 0 && sym == Sym::Even) i = -1 - i;
                        if (i < -1 && sym == Sym::Gutter) i = -2 - i;
                        return i >= 0 && i < bits ? int((row >> i) & 1) : 0;
                    };
                    for (int trial = 0; trial < 300; ++trial) {
                        const Row full = (1u << bits) - 1, above = rng() & rng() & full,
                                  middle = rng() & rng() & full, next = rng() & rng() & full;
                        std::vector<Row> found, expected;
                        solver.for_each(above, middle, next << next_start, 32, [&](Row r) {
                            found.push_back(r);
                            return false;
                        });
                        for (Row below = 0; below <= full; ++below) {
                            bool ok = true;
                            for (int i = -4; i < bits + 4 && ok; ++i) {
                                int n = -alive(middle, 0, i);
                                for (int j = i - 1; j <= i + 1; ++j)
                                    n += alive(above, -shear, j) + alive(middle, 0, j)
                                         + alive(below, shear, j);
                                ok = (n == 3 || (n == 2 && alive(middle, 0, i)))
                                     == alive(next, -moved, i);
                            }
                            if (ok) expected.push_back(below);
                        }
                        std::sort(found.begin(), found.end());
                        if (found != expected
                            || solver.solvable(above, middle, next << next_start)
                                   != !expected.empty()) {
                            std::printf("self-test FAILED: sym %d shear %d moved %d bits %d\n",
                                        int(sym), shear, moved, bits);
                            return false;
                        }
                        n_solutions += found.size();
                    }
                }
    std::printf("self-test PASSED (%zu solutions compared)\n", n_solutions);
    return true;
}

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verbose") { cfg.verbose = true; continue; }
        if (a == "--sideways") { cfg.sideways = true; continue; }
        if (a == "--breadth-first") { cfg.breadth_first = true; continue; }
        if (a == "--self-test") {
#ifdef DEPTH_FIRST
            if (!self_test_diagonal()) return 1;
#endif
            return self_test() ? 0 : 1;
        }
        if (i + 1 >= argc || a == "--help") {
            std::cout
                << "Usage: row_search -p PERIOD -k SHIFT -w WIDTH [options]\n"
                   "  -p, -k        the ship moves SHIFT rows in PERIOD generations (glide: the "
                   "half-period step)\n"
                   "  -w            width of the strip that contains the ship in all generations\n"
                   "  --sym         none | odd | even | glide | gutter (default none)\n"
                   "  --shear       1: diagonal ships, -1: diagonal ships in a strip across the "
                   "direction of travel\n"
                   "  --drift       cells that the ship also moves along the rows per PERIOD. "
                   "DRIFT = SHIFT: diagonal\n"
                   "                ships in an upright strip that moves with the ship\n"
                   "  --diagonal    none | mirror | glide: diagonal ships in a strip along the "
                   "direction of travel, with rows across\n"
                   "                it. WIDTH is measured in diagonals (even; mirror: 4n - 1). "
                   "glide: PERIOD is half of the period\n"
                   "  --sideways    search across the direction of travel; WIDTH is then the "
                   "length of the ship\n"
                   "  --max-cells   largest mean number of live cells per generation (default 60)\n"
                   "  --max-rows    longest ship in rows (default 100)\n"
                   "  --front-period  only ships whose first rows have this period, a divisor of "
                   "PERIOD (default: no such limit).\n"
                   "                Most ships with long periods are like this, and they are found "
                   "much faster\n"
                   "  --front-rows  number of these rows (default 4)\n"
                   "  --table-gb    memory for windows that were already tried (default 4). More "
                   "is faster for large searches\n"
                   "  --breadth-first  the older search method, for computers without AVX-512 "
                   "instructions. Its options are\n"
                   "    --beam        partial ships kept per step (default 1000000)\n"
                   "    --step-time   seconds that one step may spend on looking ahead (default "
                   "10)\n"
                   "    --budget      work limit per lookahead test (default 500)\n"
                   "    --score       total | window: which live cells the beam ranks by (default "
                   "total)\n"
                   "  --time-limit  seconds\n  --max-ships   stop after this many ships\n  "
                   "--threads     default: all\n"
                   "  -o            output file, one JSON object per ship and line\n  --verbose\n  "
                   "--self-test\n";
            return a == "--help" ? 0 : 1;
        }
        const std::string v = argv[++i];
        if (a == "-p") cfg.period = std::stoi(v);
        else if (a == "-k") cfg.shift = std::stoi(v);
        else if (a == "-w") cfg.width = std::stoi(v);
        else if (a == "--shear") cfg.shear = std::stoi(v);
        else if (a == "--drift") cfg.drift = std::stoi(v);
        else if (a == "--diagonal") {
            cfg.diagonal_rows = true;
            cfg.diagonal_mirror = v == "mirror";
            if (v == "glide") cfg.sym = Sym::Glide;
        } else if (a == "--sym")
            cfg.sym = v == "odd"      ? Sym::Odd
                      : v == "even"   ? Sym::Even
                      : v == "glide"  ? Sym::Glide
                      : v == "gutter" ? Sym::Gutter
                                      : Sym::None;
        else if (a == "--max-cells") cfg.max_cells = std::stoi(v);
        else if (a == "--max-rows") cfg.max_rows = std::stoi(v);
        else if (a == "--front-period") cfg.front_period = std::stoi(v);
        else if (a == "--front-rows") cfg.front_rows = std::stoi(v);
        else if (a == "--table-gb") cfg.table_gb = std::stod(v);
        else if (a == "--beam") cfg.beam = size_t(std::stod(v));
        else if (a == "--step-time") cfg.step_time = std::stod(v);
        else if (a == "--budget") cfg.budget = std::stoi(v);
        else if (a == "--score") cfg.score = v;
        else if (a == "--time-limit") cfg.time_limit = std::stod(v);
        else if (a == "--max-ships") cfg.max_ships = size_t(std::stod(v));
        else if (a == "--threads") cfg.threads = std::stoi(v);
        else if (a == "-o") cfg.output = v;
        else { std::cerr << "Unknown option " << a << "\n"; return 1; }
    }
#ifndef DEPTH_FIRST
    cfg.breadth_first = true;
#endif
    const int stored = cfg.stored_cells();
    if (cfg.period < 2 || cfg.shift < 1 || 2 * cfg.rows_moved() > cfg.period || stored < 1
        || stored > (cfg.diagonal_rows ? 24 : 30) || cfg.period > (cfg.breadth_first ? 20 : 24)) {
        std::cerr << "Need PERIOD <= 24 (breadth first: 20), 1 <= SHIFT <= PERIOD/2 and at most 30 "
                     "stored cells per row (diagonal rows: 24)\n";
        return 1;
    }
    if (!cfg.breadth_first && cfg.max_cells * cfg.period > 4095) {
        std::cerr << "MAX_CELLS can be at most 4095 / PERIOD\n";
        return 1;
    }
    if ((cfg.sym != Sym::None) + (cfg.shear != 0) + (cfg.drift != 0) + cfg.sideways > 1 || cfg.drift < 0 || cfg.drift > cfg.period) {
        std::cerr << "--sym, --shear, --drift and --sideways cannot be combined; DRIFT must be 0 to PERIOD\n";
        return 1;
    }
    if (cfg.diagonal_rows
        && (cfg.breadth_first || cfg.shear || cfg.drift || cfg.sideways
            || (cfg.sym != Sym::None && cfg.sym != Sym::Glide)
            || (cfg.sym == Sym::Glide && cfg.shift % 2 == 0)
            || cfg.width % 4 != (cfg.diagonal_mirror ? 3 : cfg.width % 4 & 2))) {
        std::cerr << "--diagonal cannot be combined with --sym, --shear, --drift, --sideways or "
                     "--breadth-first. WIDTH must be even (mirror: 4n - 1),\n"
                     "and SHIFT must be odd for glide symmetry\n";
        return 1;
    }
    if (cfg.front_period
        && (cfg.period % cfg.front_period || cfg.shift * cfg.front_period % cfg.period
            || cfg.breadth_first || cfg.sym == Sym::Glide || cfg.shear || cfg.drift
            || cfg.sideways)) {
        std::cerr << "--front-period must be a divisor of PERIOD in which the ship moves by whole "
                     "rows. It cannot be combined with\n"
                     "glide symmetry, --shear, --drift, --sideways or --breadth-first\n";
        return 1;
    }
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    Search search(cfg);
#ifdef DEPTH_FIRST
    if (!cfg.breadth_first) { search.run_depth_first(); return 0; }
#endif
    search.run();
}
