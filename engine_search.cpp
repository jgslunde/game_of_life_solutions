// engine_search.cpp - spaceships that form around small moving ships (B3/S23).
//
// Some patterns move steadily but leave debris behind. We call them engines. If other moving
// patterns around them remove all of the debris, the whole is a spaceship. Such ships are often
// large and have long periods, so that row_search cannot find them. This program finds them by
// simulation:
//   1. Put a few small ships ("escorts") at random places, with random cells between them.
//   2. Simulate this in a frame that moves along. Debris falls behind and leaves the frame at its
//      end. After some time, all is dead, or only the escorts are left, or something moves on that
//      leaves debris, or something moves on that leaves nothing behind. The last case is a new
//      spaceship.
//   3. Keep the arrangements that leave debris (the "pool"). Add one or two more escorts at random
//      places to one of them and simulate again. If there is less debris than before, keep the new
//      arrangement as well. New ships are also kept, because more escorts and random cells can turn
//      them into something else.
//
// The speed is given by the escorts:
//   --speed c2    c/2, with the light, middle and heavy weight spaceship. New ships have periods
//                 8, 12, 16, 20, ...
//   --speed c12   c/12 diagonal, with the switch engine. It has period 96 and leaves debris itself,
//                 so all ships that are found are new. Ships of this kind are called Corderships.
//   --speed FILE  the ships in this file, one per line, all with the same period and speed:
//                 {"period": 4, "dx": 1, "dy": 0, "cells": [[r,c],...]}
//
// The board is a ring in both directions, 128 x 128 cells. The frame uses 80 cells in the direction
// of travel. The other 48 are always cleared, which removes everything that has left the frame.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include "decompose.hpp"

using Cells = gol_decomp::CellList;  // Sorted list of (row, column)
constexpr int frame_length = 80;

Cells next_generation(const Cells& cells) {
    return gol_decomp::detail::step_cells(cells, gol_decomp::BoundaryMode::Infinite, 0, 0);
}

// 128 x 128 cells. Row r has the index ((r + 64) mod 128) + 1, so that the rows -48 to 47 of
// orthogonal ships are next to each other. Columns 0-63 are in lo, 64-127 in hi, and column c is
// bit c mod 64.
struct Board {
    // Index 0 and 129 are copies of the opposite rows
    alignas(64) uint64_t lo[130] = {}, hi[130] = {};
    // All live cells are in rows with an index in top..bottom
    int top = 129, bottom = 0;

    static int row(int r) { return ((r + 64) & 127) + 1; }
    bool get(int r, int c) const { c &= 127; return ((c < 64 ? lo : hi)[row(r)] >> (c & 63)) & 1; }
    void set(int r, int c, bool alive) {
        const int i = row(r);
        c &= 127;
        uint64_t& word = (c < 64 ? lo : hi)[i];
        word = alive ? word | 1ULL << (c & 63) : word & ~(1ULL << (c & 63));
        if (alive) { top = std::min(top, i); bottom = std::max(bottom, i); }
    }

    // One generation. The 64 cells of a word are handled together: numbers are stored as separate
    // binary digits
    void step() {
        if (top <= 2 || bottom >= 127) {  // The pattern can cross the edge of the ring
            lo[0] = lo[128]; hi[0] = hi[128]; lo[129] = lo[1]; hi[129] = hi[1];
            top = 1; bottom = 128;
        } else { --top; ++bottom; }
        const int first = top, last = bottom;
        // Number of live cells among 3 neighbours in a row
        alignas(64) uint64_t ones[2][130], twos[2][130];
        for (int half = 0; half < 2; ++half) {
            const uint64_t *x = half ? hi : lo, *other = half ? lo : hi;
            for (int i = first - 1; i <= last + 1; ++i) {
                const uint64_t left = x[i] << 1 | other[i] >> 63,
                               right = x[i] >> 1 | other[i] << 63;
                ones[half][i] = left ^ x[i] ^ right;
                twos[half][i] = (left & x[i]) | ((left ^ x[i]) & right);
            }
        }
        for (int half = 0; half < 2; ++half) {
            uint64_t* x = half ? hi : lo;
            const uint64_t *a = ones[half], *b = twos[half];
            for (int i = first; i <= last; ++i) {
                const uint64_t one = a[i - 1] ^ a[i] ^ a[i + 1],
                               carry1 = (a[i - 1] & a[i]) | ((a[i - 1] ^ a[i]) & a[i + 1]);
                const uint64_t sum = b[i - 1] ^ b[i] ^ b[i + 1],
                               carry2 = (b[i - 1] & b[i]) | ((b[i - 1] ^ b[i]) & b[i + 1]);
                const uint64_t two = carry1 ^ sum, carry3 = carry1 & sum, four = carry2 ^ carry3,
                               eight = carry2 & carry3;
                // A cell is alive next if there are 3 live cells in the 3x3 square around it, or 4
                // and it is alive itself
                x[i] = ~eight & ((one & two & ~four) | (~one & ~two & four & x[i]));
            }
        }
    }
    void find_edges() {  // Makes top..bottom as small as possible
        while (top <= bottom && !(lo[top] | hi[top])) ++top;
        while (top <= bottom && !(lo[bottom] | hi[bottom])) --bottom;
    }

    // Both return the number of cells removed
    int clear_rows(int first, int n) {
        int removed = 0;
        for (int k = 0; k < n; ++k) {
            const int i = row(first + k);
            removed += __builtin_popcountll(lo[i]) + __builtin_popcountll(hi[i]);
            lo[i] = hi[i] = 0;
        }
        return removed;
    }
    int clear_columns(int first, int n) {
        uint64_t mask_lo = 0, mask_hi = 0;
        for (int k = 0; k < n; ++k) {
            const int c = (first + k) & 127;
            (c < 64 ? mask_lo : mask_hi) |= 1ULL << (c & 63);
        }
        int removed = 0;
        for (int i = top; i <= bottom; ++i) {
            removed += __builtin_popcountll(lo[i] & mask_lo)
                       + __builtin_popcountll(hi[i] & mask_hi);
            lo[i] &= ~mask_lo; hi[i] &= ~mask_hi;
        }
        return removed;
    }

    // Is `later` this board, moved?
    bool equals_moved(const Board& later, int rows, int columns) const {
        const bool swap = columns & 64;
        columns &= 63;
        for (int i = 1; i <= 128; ++i) {
            const uint64_t a = swap ? hi[i] : lo[i], b = swap ? lo[i] : hi[i];
            const uint64_t new_lo = columns ? a << columns | b >> (64 - columns) : a,
                           new_hi = columns ? b << columns | a >> (64 - columns) : b;
            const int to = ((i - 1 + rows) & 127) + 1;
            if (later.lo[to] != new_lo || later.hi[to] != new_hi) return false;
        }
        return true;
    }
};

struct Ship { int period, dx, dy; Cells cells; };

// One ship per line: {"period": 4, "dx": 1, "dy": 0, "cells": [[r,c],...]}
std::vector<Ship> read_ships(const std::string& path) {
    std::vector<Ship> ships;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        auto number = [&](const std::string& name) {
            return std::stoi(line.substr(line.find("\"" + name + "\": ") + name.size() + 4));
        };
        Ship ship{number("period"), number("dx"), number("dy"), {}};
        const char* text = line.c_str() + line.find("\"cells\"");
        for (int r, c, n; (text = std::strchr(text, '[')) != nullptr; text += n) {
            while (*text == '[') ++text;
            if (std::sscanf(text, "%d,%d%n", &r, &c, &n) != 2) break;
            ship.cells.push_back({r, c});
        }
        ships.push_back(ship);
    }
    return ships;
}

struct Placed { int kind, r, c; };  // An escort: its number in Search::escorts, and its place

struct Arrangement {
    Board board;
    std::vector<Placed> escorts;  // Only used for c12
    int edge = 64;                // First column (diagonal: and row) ahead of the frame
    double debris = 1e9;          // Live cells that leave the frame per generation
    bool symmetric = false;       // Mirror symmetric
    bool glide = false;           // c12: it looks like its mirror image, but 48 generations later
    // The mirror image of row r is axis - r. c12: of (r, c) it is (c + axis, r - axis)
    int axis = 0;
};

struct Search {
    // The escorts move dx columns (diagonal: and rows) in `period` generations
    int period = 4, dx = 2;
    bool diagonal = false, switch_engine = false;
    // Every ship in all phases, each followed by its mirror image. c12: 96 phases of the switch
    // engine
    std::vector<Cells> escorts;
    // c12: the leading cells. As long as they are alive, the engine is intact
    std::vector<Cells> front;

    int moved(int generations) const { return generations * dx / period; }

    // Simulates a number of generations (a multiple of `period`). Returns how many live cells left
    // the frame during the last `measured` generations, or -1 as soon as nothing interesting can
    // happen any more: only escorts are left, or nothing, or (c12) one of the engines is destroyed.
    int run(Arrangement& a, int generations, int measured) const {
        int removed = 0;
        const int check_every = switch_engine ? 96 : 160 / period * period;
        for (int t = 1; t <= generations; ++t) {
            a.board.step();
            a.edge += moved(t) - moved(t - 1);
            if (t % 2) continue;  // Nothing can cross the cleared cells in 2 generations
            if (t % 8 == 0) a.board.find_edges();
            const int now = a.board.clear_columns(a.edge, 128 - frame_length)
                            + (diagonal ? a.board.clear_rows(a.edge, 128 - frame_length)
                                        : a.board.clear_rows(48, 32));
            if (t > generations - measured) removed += now;
            // A ship at the end of the frame can be cut there again and again and grow back. This
            // is not debris
            if (t == generations - measured) a.board.clear_columns(a.edge - frame_length, 14);
            if (t % check_every) continue;
            if (switch_engine) {
                for (const Placed& p : a.escorts) for (const auto& [r, c] : front[p.kind])
                    if (!a.board.get(p.r + r + moved(t), p.c + c + moved(t))) return -1;
            } else {
                Board later = a.board;
                for (int k = 0; k < period; ++k) later.step();
                if (a.board.equals_moved(later, diagonal ? dx : 0, dx)) return -1;
            }
        }
        for (Placed& p : a.escorts) { p.c += moved(generations); p.r += moved(generations); }
        return removed;
    }

    // Smallest number of generations after which everything in the frame looks the same, or 0.
    // `lost` tells whether live cells leave the frame all the time: during this period or, if there
    // is none, in the second half of `longest`
    int find_period(const Arrangement& a, int longest, bool& lost) const {
        Arrangement later = a;
        lost = false;
        for (int t = 1; t <= longest; ++t) {
            later.board.step();
            later.edge += moved(t) - moved(t - 1);
            if (t == longest / 2) lost = false;
            if (t % 8 == 0) later.board.find_edges();
            if (t % 2 == 0)
                lost |= later.board.clear_columns(later.edge, 128 - frame_length)
                            + (diagonal ? later.board.clear_rows(later.edge, 128 - frame_length)
                                        : later.board.clear_rows(48, 32))
                        > 0;
            if (t % period == 0
                && a.board.equals_moved(later.board, diagonal ? moved(t) : 0, moved(t)))
                return t;
        }
        return 0;
    }

    void add(Arrangement& a, int kind, int r0, int c0) const {
        if (switch_engine) { r0 += kind / 96 * 8; c0 += kind / 96 * 8; kind %= 96; }
        for (const auto& [r, c] : escorts[kind])
            for (int i = -2; i <= 2; ++i)
                for (int j = -2; j <= 2; ++j) a.board.set(r + r0 + i, c + c0 + j, false);
        for (const auto& [r, c] : escorts[kind]) a.board.set(r + r0, c + c0, true);
        if (switch_engine) a.escorts.push_back({kind, r0, c0});
    }

    // Turns a ship so that it moves to larger columns (diagonal: and larger rows). Empty if it does
    // not have this speed
    Cells turned(const Cells& ship, int ship_period) const {
        for (int turn = 0; turn < 8; ++turn) {
            Cells start;
            for (const auto& [r, c] : ship) {
                const int a = turn & 1 ? -r : r, b = turn & 2 ? -c : c;
                start.push_back(turn & 4 ? gol_decomp::Cell{b, a} : gol_decomp::Cell{a, b});
            }
            std::sort(start.begin(), start.end());
            Cells end = start;
            for (int t = 0; t < ship_period; ++t) end = next_generation(end);
            for (auto& [r, c] : end) {
                r -= diagonal ? moved(ship_period) : 0;
                c -= moved(ship_period);
            }
            if (end == start) return start;
        }
        return {};
    }

    void add_escort(const Cells& ship) {  // Adds all phases and their mirror images
        Cells now = turned(ship, period);
        if (now.empty()) {
            std::cerr << "One of the ships does not have the expected period and speed\n";
            std::exit(1);
        }
        for (int t = 0; t < period; ++t) {
            Cells mirrored;
            for (const auto& [r, c] : now)
                mirrored.push_back(diagonal ? gol_decomp::Cell{c, r} : gol_decomp::Cell{-r, c});
            std::sort(mirrored.begin(), mirrored.end());
            escorts.push_back(now);
            escorts.push_back(mirrored);
            now = next_generation(now);
        }
    }

    void use_c2() {
        const std::vector<std::vector<std::string>> pictures = {
            {".OOOO", "O...O", "....O", "O..O."},
            {".OOOOO", "O....O", ".....O", "O...O.", "..O..."},
            {".OOOOOO", "O.....O", "......O", "O....O.", "..OO..."}};
        for (const auto& picture : pictures) {
            Cells ship;
            for (int r = 0; r < int(picture.size()); ++r)
                for (int c = 0; c < int(picture[r].size()); ++c)
                    if (picture[r][c] == 'O') ship.push_back({r, c});
            add_escort(ship);
        }
    }

    void use_switch_engine() {
        period = 96; dx = 8; diagonal = switch_engine = true;
        Cells engine = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 4}, {2, 5}, {3, 2}, {3, 4}};
        std::vector<Cells> history;
        for (int t = 0; t < 96 * 6; ++t) {
            history.push_back(engine);
            engine = next_generation(engine);
        }
        for (int t = 0; t < 96; ++t) {
            // Only cells that are alive in every period belong to the engine. The others are debris
            Cells always;
            for (const auto& [r, c] : history[96 + t]) {
                bool all = true;
                for (int k = 2; k <= 5; ++k)
                    all &= std::binary_search(history[96 * k + t].begin(),
                                              history[96 * k + t].end(),
                                              gol_decomp::Cell{r + 8 * (k - 1), c + 8 * (k - 1)});
                if (all) always.push_back({r, c});
            }
            int first = -1000;
            for (const auto& [r, c] : always) first = std::max(first, r + c);
            escorts.push_back(always);
            front.push_back({});
            for (const auto& [r, c] : always)
                if (r + c > first - 14) front.back().push_back({r, c});
        }
    }

    void use_file(const std::string& path) {
        for (const Ship& ship : read_ships(path)) {
            period = ship.period; dx = ship.dx; diagonal = ship.dy != 0;
            add_escort(ship.cells);
        }
        if (escorts.empty()) { std::cerr << "No ships in " << path << "\n"; std::exit(1); }
    }

    // Puts a ship into an empty frame. Returns false if it does not fit
    bool place(const Ship& ship, Arrangement& a) const {
        const Cells cells = turned(ship.cells, ship.period);
        if (cells.empty()) return false;
        int left = 1000, right = -1000;
        for (const auto& [r, c] : cells) { left = std::min(left, c); right = std::max(right, c); }
        const int top = cells.front().first, bottom = cells.back().first, margin = 6;
        if (right - left > frame_length - 2 * margin
            || bottom - top > (diagonal ? frame_length : 96) - 2 * margin)
            return false;
        const int c0 = a.edge - margin - right,
                  r0 = diagonal ? a.edge - margin - bottom : -(top + bottom) / 2;
        for (const auto& [r, c] : cells) a.board.set(r + r0, c + c0, true);
        if (!switch_engine) return true;
        // Find one of its engines
        for (int kind = 0; kind < 96; ++kind)
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) {
                    bool found = true;
                    for (const auto& [i, j] : front[kind])
                        if (!a.board.get(r + i, c + j)) {
                            found = false;
                            break;
                        }
                    if (found) {
                        a.escorts.push_back({kind, r, c});
                        return true;
                    }
                }
        return false;
    }
};

struct Results {  // The ships found so far, each only once
    std::unordered_set<std::string> known;
    std::map<int, int> count;  // Period -> number of ships
    std::ofstream out;

    // `key` is the canonical form "M:period:dx,dy:WxH:r,c;r,c;..." from decompose.hpp. Returns true
    // for a new ship
    bool add(const std::string& key, int shortest_period) {
        int period = 0, dx = 0, dy = 0, r, c, n = 0;
        if (std::sscanf(key.c_str(), "M:%d:%d,%d:", &period, &dx, &dy) != 3
            || period < shortest_period || !known.insert(key).second)
            return false;
        ++count[period];
        std::istringstream text(key.substr(key.rfind(':') + 1));
        std::ostringstream cells;
        for (char mark; text >> r >> mark >> c; text >> mark)
            cells << (n++ ? ",[" : "[") << r << "," << c << "]";
        out << "{\"period\": " << period << ", \"dx\": " << dx << ", \"dy\": " << dy
            << ", \"alive\": " << n << ", \"cells\": [" << cells.str() << "]}" << std::endl;
        return true;
    }
};

// Reads the cells of a clean arrangement, checks them without the frame, and splits them into
// independent ships. Throws SplitTooHard if that would take too long
std::vector<std::string> split_ships(const Search& search, const Arrangement& a, int period) {
    Cells cells;
    const int low = search.diagonal ? a.edge - frame_length : -48,
              high = search.diagonal ? a.edge : 48;
    for (int r = low; r < high; ++r)
        for (int c = a.edge - frame_length; c < a.edge; ++c)
            if (a.board.get(r, c)) cells.push_back({r, c});
    const int columns = search.moved(period), rows = search.diagonal ? columns : 0;
    Cells end = cells;
    for (int t = 0; t < period; ++t) end = next_generation(end);
    for (auto& [r, c] : end) { r -= rows; c -= columns; }
    if (end != cells) return {};
    const auto result = gol_decomp::decompose_from_phase0(cells, period, columns, rows,
                                                          gol_decomp::BoundaryMode::Infinite);
    if (result.components == 1) return {result.canon_key};
    std::vector<std::string> keys;
    for (const auto& part : result.parts) keys.push_back(part.canon_key);
    return keys;
}

// Compares Board::step with the plain simulation, and checks that a known ship is recognised
bool self_test() {
    std::mt19937 rng(1);
    for (int trial = 0; trial < 50; ++trial) {
        Board board;
        Cells cells;
        const int r0 = trial % 2 ? 54 : -10;  // Across the edge of the ring, or in the middle
        for (int r = r0; r < r0 + 20; ++r)
            for (int c = 54; c < 74; ++c)
                if (rng() % 3 == 0) {
                    board.set(r, c, true);
                    cells.push_back({r, c});
                }
        for (int t = 0; t < 40; ++t) {
            board.step();
            if (t % 8 == 0) board.find_edges();
            cells = next_generation(cells);
            size_t n = 0;
            for (int r = 0; r < 128; ++r) for (int c = 0; c < 128; ++c) n += board.get(r, c);
            bool same = n == cells.size();
            for (const auto& [r, c] : cells) same &= board.get(r, c);
            if (!same) {
                std::printf("self-test FAILED: simulation differs in generation %d\n", t + 1);
                return false;
            }
        }
    }
    // The smallest c/2 ship with period 16, with a light weight spaceship beside it
    const char* ship[] = {"....OOOOOO", "..OO.....O", "OO.O.....O", "....O...O.", "......O...",
                          "......OO..", ".....OOOO.", ".....OO.OO", ".......OO."};
    Search search;
    search.use_c2();
    Arrangement a;
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 10; ++c)
            if (ship[r][c] == 'O') a.board.set(r - 5, c + 40, true);
    search.add(a, 0, 20, 45);
    bool lost;
    const int removed = search.run(a, 320, 160), period = search.find_period(a, 100, lost);
    const std::vector<std::string> keys = split_ships(search, a, 16);
    const bool ok = removed == 0 && period == 16 && !lost && keys.size() == 2;
    std::printf("self-test %s (period %d, %zu independent ships)\n", ok ? "PASSED" : "FAILED",
                period, keys.size());
    return ok;
}

int main(int argc, char** argv) {
    std::string speed = "c2", output, start;
    double seconds = 60;
    size_t pool_size = 2000;  // Arrangements kept per period
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "--self-test") return self_test() ? 0 : 1;
        if (a == "--speed") speed = v;
        else if (a == "--seconds") seconds = std::stod(v);
        else if (a == "--threads") omp_set_num_threads(std::stoi(v));
        else if (a == "--pool") pool_size = std::stoul(v);
        else if (a == "--start") start = v;
        else if (a == "-o") output = v;
        else {
            std::cout
                << "Usage: engine_search [--speed c2 | c12 | FILE] [--seconds S] [--threads N] "
                   "[--pool N] [--start FILE] [-o OUTPUT] [--self-test]\n"
                   "  --speed    speed and escorts, see the top of engine_search.cpp (default c2)\n"
                   "  --seconds  length of the search (default 60). Several short searches give "
                   "more variety than a long one\n"
                   "  --pool     arrangements with debris that are kept for every period (default "
                   "2000)\n"
                   "  --start    file with ships of this speed that are put into the pool at the "
                   "start\n"
                   "  -o         output file, one JSON object per ship and line\n";
            return a == "--help" ? 0 : 1;
        }
    }
    Search search;
    if (speed == "c2") search.use_c2();
    else if (speed == "c12") search.use_switch_engine();
    else search.use_file(speed);

    // Grouped by period, so that rare engines are used as often as others. New ships are kept as
    // well (group -period), because more escorts and random cells can turn them into something else
    std::map<int, std::vector<Arrangement>> pool;
    Results results;
    results.out.open(output.empty() ? "/dev/null" : output);
    // Ships with the period of the escorts are only of interest if they are not the escorts
    // themselves. At c/2, there are too many of them
    const int shortest_period = speed == "c2" ? 5 : 1;
    if (!search.switch_engine) for (size_t k = 0; k < search.escorts.size(); k += 2 * search.period)
            results.known.insert(
                gol_decomp::decompose_from_phase0(search.escorts[k], search.period, search.dx,
                                                  search.diagonal ? search.dx : 0,
                                                  gol_decomp::BoundaryMode::Infinite)
                    .canon_key);
    if (!start.empty()) for (const Ship& ship : read_ships(start)) {
        Arrangement a;
        if (search.place(ship, a)) pool[-ship.period].push_back(a);
    }
    std::mutex lock;  // For the pool and the results
    std::atomic<long> n_tried{0}, n_clean{0}, n_too_hard{0};
    // About 100 seconds. Real ships with periods up to 240 can need 2.6 billion steps
    gol_decomp::detail::max_split_steps = 3'000'000'000;
    const int measured = search.switch_engine ? 288 : 480 / search.period * search.period;
    // The frame passes debris in half of the time `longest`. A glider, with its speed of c/4, needs
    // longer to leave a diagonal frame that has almost the same speed
    int leaving_time = frame_length * search.period / search.dx;
    if (search.diagonal && 4 * search.dx < search.period)
        leaving_time = std::max(leaving_time,
                                4 * frame_length * search.period / (search.period - 4 * search.dx));
    const int longest = std::max(1200, 2 * leaving_time + 400) / search.period * search.period;
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

#pragma omp parallel
    {
        std::mt19937_64 rng(std::random_device{}() + 77ULL * omp_get_thread_num());
        // Random whole number
        auto pick = [&](int low, int high) { return low + int(rng() % uint64_t(high - low + 1)); };

        // Adds an escort up to `behind` cells behind the front, and its mirror image if the
        // arrangement is symmetric
        auto add_random_escort = [&](Arrangement& a, int behind) {
            if (search.switch_engine) {  // The place is relative to the first engine at phase 0
                const Placed first = a.escorts.empty() ? Placed{pick(0, 95), 34, 34} : a.escorts[0];
                const int phase = a.escorts.empty() ? 0 : pick(0, 95);
                const int r = a.escorts.empty() ? 0 : pick(-behind, 24),
                          c = a.escorts.empty() ? 0 : pick(-behind, 24);
                search.add(a, first.kind + phase, first.r + r, first.c + c);
                // After 48 generations, an engine looks like its mirror image, 9 rows and -1
                // columns further. So with glide symmetry both partners have the same phase. If the
                // axis is 0, the first engine is its own partner.
                if (a.glide && (a.axis != 0 || a.escorts.size() > 1))
                    search.add(a, first.kind + phase, first.r + c + a.axis, first.c + r - a.axis);
                if (a.symmetric)
                    search.add(a, first.kind + phase + 48, first.r + c - 9 + a.axis,
                               first.c + r + 1 - a.axis);
                return;
            }
            // kind ^ 1 is the mirror image
            const int kind = pick(0, int(search.escorts.size()) - 1);
            const Cells& ship = search.escorts[kind];  // Sorted by row
            const int top = ship.front().first, bottom = ship.back().first;
            int left = 1000, right = -1000;
            for (const auto& [r, c] : ship) {
                left = std::min(left, c);
                right = std::max(right, c);
            }
            // It must fit into the frame in all phases. For orthogonal ships, the frame has rows
            // -48 to 47
            constexpr int margin = 5;
            const int columns_free = std::min(behind, frame_length - 2 * margin - (right - left)),
                      rows_free = std::min(behind, frame_length - 2 * margin - (bottom - top));
            const int sideways = std::min(24, 48 - margin - (bottom - top) / 2);
            if (columns_free < 0 || rows_free < 0 || sideways < 0) return;
            const int c0 = a.edge - margin - right - pick(0, columns_free);
            const int r0 = search.diagonal ? a.edge - margin - bottom - pick(0, rows_free)
                                           : pick(-sideways, sideways) - (top + bottom) / 2;
            search.add(a, kind, r0, c0);
            if (a.symmetric)
                search.add(a, kind ^ 1, search.diagonal ? c0 : a.axis - r0,
                           search.diagonal ? r0 : c0);
        };
        auto add_random_cells = [&](Arrangement& a) {
            const int height = pick(3, 24), width = pick(3, 24), tenths = pick(1, 5);
            // In a symmetric arrangement, the cells are near the axis in half of the cases
            const int c0 = a.edge - pick(10, 60), sideways = a.symmetric && pick(0, 1) ? 5 : 24;
            const int r0 = search.diagonal ? a.edge - pick(10, 60) : pick(-sideways, sideways);
            for (int r = r0 - height / 2; r < r0 - height / 2 + height; ++r)
                for (int c = c0 - width; c < c0; ++c) {
                    if (pick(0, 9) >= tenths) continue;
                    a.board.set(r, c, true);
                    if (a.symmetric && !search.diagonal) a.board.set(a.axis - r, c, true);
                }
        };

        while (elapsed() < seconds) {
            // Take an arrangement from the pool (the best of a few random ones), or start a new one
            Arrangement a;
            // c12: changes of old arrangements rarely lead to a ship
            bool is_new = pick(0, 9) < (search.switch_engine ? 8 : 3);
            if (!is_new) {
                std::lock_guard<std::mutex> guard(lock);
                if (pool.empty()) is_new = true;
                else {
                    const std::vector<Arrangement>& group =
                        std::next(pool.begin(), rng() % pool.size())->second;
                    size_t best = rng() % group.size();
                    for (int k = pick(0, 4); k > 0; --k) {
                        const size_t other = rng() % group.size();
                        if (group[other].debris < group[best].debris) best = other;
                    }
                    a = group[best];
                }
            }
            const double debris_before = a.debris;
            if (is_new) {
                a.symmetric = pick(0, search.switch_engine ? 5 : 2) == 0;
                a.axis = pick(0, 1);
                if (search.switch_engine) {
                    a.glide = !a.symmetric && pick(0, 5) > 0;
                    a.axis = a.glide && pick(0, 2) ? 0 : pick(-50, 50);
                    add_random_escort(a, 50);
                    add_random_escort(a, 50);
                } else for (int k = pick(0, 3); k > 0; --k) add_random_escort(a, 30);
                add_random_cells(a);
            } else {
                for (int k = pick(1, 2); k > 0; --k) add_random_escort(a, 56);
                if (pick(0, 3) == 0) add_random_cells(a);
            }
            ++n_tried;

            // Long enough for all debris from the start to leave the frame
            const int needed = (frame_length + (is_new ? 60 : 0)) * search.period / search.dx
                               + measured + 200;
            int removed = search.run(a, needed / search.period * search.period, measured);
            if (removed < 0) continue;
            bool lost, near_front = false;
            for (int k = 1; k <= 24; ++k)
                for (int r = 0; r < 128; ++r) near_front |= a.board.get(r, a.edge - k);
            if (!near_front) continue;
            int period = 0;
            bool clean = false, dirty = false;
            for (int attempt = 0; attempt < 2 && !clean && !dirty && removed >= 0; ++attempt) {
                period = search.find_period(a, longest, lost);
                clean = period > 0 && !lost;
                dirty = lost && removed > 0;
                // Leftovers from the start have to leave the frame first
                if (!clean && !dirty) removed = search.run(a, longest, measured);
            }
            if (!clean && !dirty) continue;
            bool new_ship = false;
            if (clean) {
                ++n_clean;
                std::vector<std::string> keys;
                try {
                    keys = split_ships(search, a, period);
                } catch (const gol_decomp::detail::SplitTooHard&) {
                    ++n_too_hard;  // We cannot tell whether this is one ship or several
                    continue;
                }
                std::lock_guard<std::mutex> guard(lock);
                for (const std::string& key : keys) new_ship |= results.add(key, shortest_period);
                if (!new_ship) continue;
                a.debris = 1e9;
                period = -period;
            } else {
                a.debris = double(removed) / measured;
                if (a.debris > std::min(60.0, 0.95 * debris_before)) continue;
            }
            std::lock_guard<std::mutex> guard(lock);
            std::vector<Arrangement>& group = pool[period];
            if (group.size() < pool_size) group.push_back(a);
            else {  // Replace the worst of a few random ones
                size_t worst = rng() % group.size();
                for (int k = 0; k < 4; ++k) {
                    const size_t other = rng() % group.size();
                    if (group[other].debris > group[worst].debris) worst = other;
                }
                group[worst] = a;
            }
        }
    }
    std::printf("speed %s: %ld arrangements tried, %ld without debris (%ld of them skipped because "
                "they are too hard to split). New ships by period:",
                speed.c_str(), n_tried.load(), n_clean.load(), n_too_hard.load());
    for (const auto& [period, n] : results.count) std::printf(" p%d: %d", period, n);
    std::printf(". Arrangements with debris by period:");
    for (const auto& [period, group] : pool) std::printf(" p%d: %zu", period, group.size());
    std::printf("\n");
}
