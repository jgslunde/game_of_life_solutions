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
// The search is breadth first: all partial ships of N rows are extended to N+1 rows, partial ships
// with equal windows are merged. Partial ships that can only become a group of independent smaller
// ships are dropped (see next_links). When there are many, those that cannot be continued for some more
// rows (the lookahead) are dropped. If there are still more than `--beam` partial ships, only those
// with the fewest live cells are kept, and the search is reported as incomplete.
//
// Diagonal ships (--shear 1) use a strip that follows the direction of travel: each row of the
// strip starts one cell further right than the row above it. With --shear -1 each row starts one cell
// further left. That strip lies across the direction of travel and moves with the ship, 2*shift cells
// per period. It is meant for diagonal ships that are short but wide. A third way is an upright strip
// that moves `drift` cells along the rows per period (--drift). It is best for ships in a small box.
//
// Sideways searches (--sideways) are for ships that are short but can be very wide. Here the ship
// moves along the rows, to the left, and the strip moves with it. The strip only needs to be as wide
// as the ship is long. All generations of one row are placed before the next row: N(y, t) = period*y + t.
// The row after the last generation is then the first one again, period-1 places back, so that
// `later` is negative there.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include "decompose.hpp"

using Row = uint32_t;  // One row of the strip, bit i = cell i. Symmetric strips store half of it.
enum class Sym { None, Odd, Even, Glide };

struct Config {
    int period = 3, shift = 1, width = 10, shear = 0, drift = 0;
    bool sideways = false;
    Sym sym = Sym::None;
    size_t beam = 1'000'000;    // Largest number of partial ships kept per step
    double step_time = 10;      // Seconds that one step may spend on looking ahead
    int budget = 500;           // Work limit of one lookahead test; undecided cases are kept
    int max_cells = 60;         // Largest mean number of live cells per generation
    int max_rows = 100;         // Longest ship, in rows of one generation
    size_t max_ships = 200'000;
    double time_limit = 1e9;    // Seconds
    int threads = 0;
    bool verbose = false;
    std::string score = "total", output;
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
    Sym sym = Sym::None;

    void init(const Config& cfg, int stored_bits) {
        above_start = cfg.sideways || cfg.drift ? 1 : cfg.shear < 0 ? 2 : 0;
        middle_start = above_start + cfg.shear;
        below_start = above_start + 2 * cfg.shear;
        sym = cfg.sym;
        // Index: 6 cells of `above`, 6 cells of `middle` (from 2 before the chunk to its end) and
        // the 4 cells of `next` whose neighbourhood ends inside the chunk.
        for (int index = 0; index < (1 << 16); ++index) {
            const int above = index & 63, middle = (index >> 6) & 63, next = index >> 12;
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
        for (int set = 0; set < 16; ++set) {
            ends_in[set] = 0;
            for (int bit = 0; bit < 64; ++bit) if ((set >> ((bit & 15) >> 2)) & 1) ends_in[set] |= 1ULL << bit;
        }
        const int first = below_start, last = first + stored_bits - 1;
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

    // Fills `choices` with the entries that lead to a full solution. Returns false if there is none.
    // `next` must already be moved to its place in the strip (see Search::as_next).
    bool solve(Row above, Row middle, Row next, uint64_t* choices) const {
        const uint64_t a = pad(uint64_t(above) << above_start), m = pad(uint64_t(middle) << middle_start), n = pad(next) >> 1;
        int reachable = 15;  // Set of `left` values from which the rest of the row can be completed
        for (int q = int(allowed.size()) - 1; q >= 0; --q) {
            const uint64_t ok = chunk_ok[((a >> 4 * q) & 63) | (((m >> 4 * q) & 63) << 6) | (((n >> 4 * q) & 15) << 12)]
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

    // Calls visit(below) for every solution with at most max_bits live bits until visit returns true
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
    // chain[N mod P]: distances from row N to the same row 1, 2, ... generations later, as long as the
    // rows that determine them are known before row N is placed
    std::vector<std::vector<int>> chain;

    explicit Search(const Config& c) : cfg(c), P(c.period) {
        bits = cfg.sym == Sym::Odd ? (cfg.width + 1) / 2 : cfg.sym == Sym::Even ? cfg.width / 2 : cfg.width;
        solver.init(cfg, bits);
        reversed16.assign(1 << 16, 0);
        for (int i = 0; i < (1 << 16); ++i) for (int b = 0; b < 16; ++b) reversed16[i] |= ((i >> b) & 1) << (15 - b);
        const int g = std::gcd(P, cfg.shift);
        later.resize(P); flipped.assign(P, 0); known_checks.resize(P);
        next_start.resize(P);
        // The strip moves `drift` cells in P generations, at most one at a time
        const int drift = cfg.sideways ? cfg.shift : cfg.shear < 0 ? 2 * cfg.shift : cfg.drift;
        for (int t = 0; t < P; ++t) {
            const int tie = t / (P / g), here = cfg.sideways ? t : cfg.shift * t + tie;
            const int there = t + 1 < P ? cfg.shift * (t + 1) + (t + 1) / (P / g) : P * cfg.shift;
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
        return cfg.sym == Sym::Even ? 2 * std::popcount(row) : std::popcount(row);
    }

    // A row as the result of the rule for row number n (mod P)
    Row as_next(Row row, int n) const { return (flipped[n] ? mirrored(row) : row) << next_start[n]; }

    // Sideways: does the last generation of a row fit the first generation, one period later?
    bool is_closed(const Row* w, int n, Row row, int here) const {
        if (later[(n + here) % P] > 0 || here == P - 1) return true;  // here = P-1: row N itself is the first one
        return solver.solvable(w[P + here], row, as_next(w[P + here + 1], (n + here) % P));
    }

    // Possible values of the next few generations of one row. Each generation only has to fit the one
    // before it, so for every value we can remember whether the generations after it can be completed.
    // The values do not depend on row N, so this work is shared by all candidates for row N.
    struct Future {
        static constexpr int max_values = 1000;  // With more values the test is skipped (it rarely fails)
        struct Generation { int n; Row value[max_values]; char state[max_values]; } generation[20];
        Future() { for (Generation& g : generation) g.n = -1; }  // Leaves the large arrays untouched
    };

    // Can `row`, at distance `here` from row N, be followed by generations g, g+1, ... of the chain?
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
    void report(const std::vector<Row>& rows, std::ofstream& out);

    struct LiveCells { int x[2500], row_start[50]; };  // Live cells of at most 2P+1 = 41 rows
    void join_next(const LiveCells& c, int* group, int N, int low, int from, int to) const;
    int next_links(const Row* w, int N, uint32_t links, bool mirror) const;

    std::unordered_set<std::string> seen;  // Canonical keys of the ships found so far
    std::atomic<size_t> n_ships{0};
};

// Connected parts. A pattern can consist of parts that do not influence each other, such as two gliders
// side by side. These are separate ships. The search is for single ships, so it drops a partial ship when
// one part is finished and another one is not. Parts are connected
//   1. if a cell of one part is alive and has a live cell of the other part in its neighbourhood one
//      generation earlier, or
//   2. if they have cells in the same neighbourhood, and its centre is dead one generation later because
//      it has 4 or more live neighbours.
// In all other cases every part develops in the same way without the others.

// `group` holds linked lists: following it from any cell ends at the cell that stands for its group
static int find_group(int* group, int i) {
    while (group[i] != i) i = group[i] = group[group[i]];
    return i;
}

// Rule 1 for all pairs of rows where the first one is at least `low` and the second one is in from..to.
// Row 0 of the list is row N of the sequence, or any other row with the same N mod P.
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

// Connections through rows that have left the window are stored in `links`: number the parts that are
// connected by rule 1 inside the window in the order of their first cells, then 4 bits of `links` per
// part give the group it belongs to. 0 means that everything is connected.
// w[0..2P-1] is the window before row N, `links` belongs to it, and w[2P] is row N. Returns the links
// of the next window (or of its mirror image), or -1 if one part is finished and others are not.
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
            start.push_back({y, i + cfg.shear * y});
            if (cfg.sym == Sym::Odd && i > 0) start.push_back({y, -i});
            if (cfg.sym == Sym::Even) start.push_back({y, -1 - i});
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
    const int moved = cfg.shift * (full / P);
    if (!period || full % period || dy * (full / period) != (cfg.sideways ? 0 : -moved)
        || dx * (full / period) != (cfg.sideways || cfg.shear ? -moved : -cfg.drift)) {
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
        out << "]}\n";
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

    // Without mirror symmetry, every partial ship has a mirror image with the same future. Only the one
    // with the smaller numbers is kept. The top bit of `parent` tells that the child was mirrored.
    const bool use_mirror = cfg.shear == 0 && cfg.drift == 0 && !cfg.sideways && (cfg.sym == Sym::None || cfg.sym == Sym::Glide);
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
            const bool half = cfg.sym == Sym::Odd || cfg.sym == Sym::Even;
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

        // If there may be too many children, use a sample to choose how far to look ahead (the shortest
        // distance that leaves few enough, if time allows) and which scores will fit in the beam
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
    static const char* names[] = {"none", "odd", "even", "glide"};
    std::printf("P=%d shift=%d shear=%d drift=%d sym=%s width=%d max_cells=%d: %zu ships, %s%s, last row %d.%d, peak %zu, %.1f s\n",
                P, cfg.shift, cfg.shear, cfg.drift, cfg.sideways ? "sideways" : names[int(cfg.sym)], cfg.width, cfg.max_cells, n_ships.load(),
                complete ? "COMPLETE" : out_of_time ? "out of time" : "incomplete",
                too_many_combinations ? " (not all combinations of parts tried)" : "", N / P, N % P, peak, seconds());
}

// Compares RowSolver with a direct evaluation of the rule for all possible rows `below`
bool self_test() {
    std::mt19937 rng(1);
    size_t n_solutions = 0;
    // Strips across the direction of travel (sideways, shear -1) are also tested with moved = 1: the
    // strip starts one cell earlier in the next generation
    for (Sym sym : {Sym::None, Sym::Odd, Sym::Even}) for (int shear : {0, 1, -1}) for (int moved : {0, 1})
    for (int bits = 2; bits <= 9; ++bits) {
        if ((sym != Sym::None && (shear || moved)) || (shear == 1 && moved)) continue;
        Config cfg;
        cfg.sym = sym; cfg.shear = shear; cfg.sideways = shear == 0 && moved;
        RowSolver solver;
        solver.init(cfg, bits);
        const int next_start = solver.middle_start - moved;
        // Live cells of a stored row; `start` is where the strip begins in this row
        auto alive = [&](Row row, int start, int i) {
            i -= start;
            if (i < 0 && sym == Sym::Odd) i = -i;
            if (i < 0 && sym == Sym::Even) i = -1 - i;
            return i >= 0 && i < bits ? int((row >> i) & 1) : 0;
        };
        for (int trial = 0; trial < 300; ++trial) {
            const Row full = (1u << bits) - 1, above = rng() & rng() & full, middle = rng() & rng() & full, next = rng() & rng() & full;
            std::vector<Row> found, expected;
            solver.for_each(above, middle, next << next_start, 32, [&](Row r) { found.push_back(r); return false; });
            for (Row below = 0; below <= full; ++below) {
                bool ok = true;
                for (int i = -4; i < bits + 4 && ok; ++i) {
                    int n = -alive(middle, 0, i);
                    for (int j = i - 1; j <= i + 1; ++j) n += alive(above, -shear, j) + alive(middle, 0, j) + alive(below, shear, j);
                    ok = (n == 3 || (n == 2 && alive(middle, 0, i))) == alive(next, -moved, i);
                }
                if (ok) expected.push_back(below);
            }
            std::sort(found.begin(), found.end());
            if (found != expected || solver.solvable(above, middle, next << next_start) != !expected.empty()) {
                std::printf("self-test FAILED: sym %d shear %d moved %d bits %d\n", int(sym), shear, moved, bits);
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
        if (a == "--self-test") return self_test() ? 0 : 1;
        if (i + 1 >= argc || a == "--help") {
            std::cout << "Usage: row_search -p PERIOD -k SHIFT -w WIDTH [options]\n"
                         "  -p, -k        the ship moves SHIFT rows in PERIOD generations (glide: the half-period step)\n"
                         "  -w            width of the strip that contains the ship in all generations\n"
                         "  --sym         none | odd | even | glide (default none)\n"
                         "  --shear       1: diagonal ships, -1: diagonal ships in a strip across the direction of travel\n"
                         "  --drift       cells that the ship also moves along the rows per PERIOD. DRIFT = SHIFT: diagonal\n"
                         "                ships in an upright strip that moves with the ship\n"
                         "  --sideways    search across the direction of travel; WIDTH is then the length of the ship\n"
                         "  --max-cells   largest mean number of live cells per generation (default 60)\n"
                         "  --max-rows    longest ship in rows (default 100)\n"
                         "  --beam        partial ships kept per step (default 1000000)\n"
                         "  --step-time   seconds that one step may spend on looking ahead (default 10)\n"
                         "  --budget      work limit per lookahead test (default 500)\n"
                         "  --score       total | window: which live cells the beam ranks by (default total)\n"
                         "  --time-limit  seconds\n  --max-ships   stop after this many ships\n  --threads     default: all\n"
                         "  -o            output file, one JSON object per ship and line\n  --verbose\n  --self-test\n";
            return a == "--help" ? 0 : 1;
        }
        const std::string v = argv[++i];
        if (a == "-p") cfg.period = std::stoi(v);
        else if (a == "-k") cfg.shift = std::stoi(v);
        else if (a == "-w") cfg.width = std::stoi(v);
        else if (a == "--shear") cfg.shear = std::stoi(v);
        else if (a == "--drift") cfg.drift = std::stoi(v);
        else if (a == "--sym") cfg.sym = v == "odd" ? Sym::Odd : v == "even" ? Sym::Even : v == "glide" ? Sym::Glide : Sym::None;
        else if (a == "--max-cells") cfg.max_cells = std::stoi(v);
        else if (a == "--max-rows") cfg.max_rows = std::stoi(v);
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
    const int stored = cfg.sym == Sym::Odd ? (cfg.width + 1) / 2 : cfg.sym == Sym::Even ? cfg.width / 2 : cfg.width;
    if (cfg.period < 2 || cfg.shift < 1 || 2 * cfg.shift > cfg.period || stored < 1 || stored > 30 || 3 * cfg.period > 60) {
        std::cerr << "Need PERIOD <= 20, 1 <= SHIFT <= PERIOD/2 and at most 30 stored cells per row\n";
        return 1;
    }
    if ((cfg.sym != Sym::None) + (cfg.shear != 0) + (cfg.drift != 0) + cfg.sideways > 1 || cfg.drift < 0 || cfg.drift > cfg.period) {
        std::cerr << "--sym, --shear, --drift and --sideways cannot be combined; DRIFT must be 0 to PERIOD\n";
        return 1;
    }
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    Search(cfg).run();
}
