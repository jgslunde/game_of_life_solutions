// find_combinations.cpp - removes spaceships that can be made from two smaller ones (B3/S23).
//
// Input: one ship per line, "period dx dy RLE". Output: the ships that are not combinations.
//
// Cut two ships in two, and join one part of the first to the other part of the second. If this
// gives a larger ship that flies, the larger ship is a combination. The cut is a straight line
// through the whole ship, either along the direction of travel (it stays where it is) or across it
// (it moves along with the ship). A cell only feels its direct neighbours. So the joined ship flies
// if the cells next to the cut, on both sides, are the same in both ships in all generations.
//
// All ships must have the same period, dx and dy. The two smaller ships can be mirrored and can
// start in another generation. "Smaller" means fewer live cells in total in one period. If two
// ships have the same number, the one with the shorter RLE is smaller, then the first one in
// alphabetical order.
//
// Every ship in the input can be made again from the ships in the output, in one or more steps.
//
// Method: a part of a ship, together with the cells next to its cut, is described by one number (a
// hash) that does not depend on its place and on the first generation. For every part, the program
// looks for the smallest ship that has the same part.

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <numeric>
#include <parallel/algorithm>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <omp.h>

#include "decompose.hpp"

struct Ship {
    int period, dx, dy;
    std::string rle;
};

// All generations of one period
std::vector<gol_decomp::CellList> simulate(const Ship& ship) {
    gol_decomp::CellList cells;  // Sorted list of (row, column)
    int row = 0, column = 0, n = 0;
    for (char ch : ship.rle) {
        if (ch >= '0' && ch <= '9') {
            n = 10 * n + ch - '0';
            continue;
        }
        n = std::max(n, 1);
        if (ch == '$') {
            row += n;
            column = 0;
        } else {
            for (int k = 0; k < n && ch == 'o'; ++k) cells.push_back({row, column + k});
            column += n;
        }
        n = 0;
    }
    std::vector<gol_decomp::CellList> generations{cells};
    while (int(generations.size()) < ship.period)
        generations.push_back(gol_decomp::detail::step_cells(
            generations.back(), gol_decomp::BoundaryMode::Infinite, 0, 0));
    return generations;
}

// The hash of a part is the sum of A^place * B^line * C^generation over its live cells, modulo the
// prime 2^61 - 1. Moving the part multiplies this sum by a power of A or B
const uint64_t PRIME = (uint64_t(1) << 61) - 1;
const int ZERO = 1 << 13;  // Added to all lines and places, so that they are positive

__extension__ typedef unsigned __int128 uint128;
uint64_t multiply(uint64_t a, uint64_t b) { return uint128(a) * b % PRIME; }

std::vector<uint64_t> powers(uint64_t base) {
    std::vector<uint64_t> table{1};
    while (int(table.size()) < 4 * ZERO) table.push_back(multiply(table.back(), base));
    return table;
}
const std::vector<uint64_t> A = powers(1234567890123456789), B = powers(987654321987654321),
                            C = powers(1122334455667788991);

struct Parts {
    uint64_t before, after;  // Hashes of the parts before and after a cut
};

// The two parts for every possible cut of a ship. Both have the cells next to the cut on both sides
std::vector<Parts> cut_everywhere(const Ship& ship, bool mirrored) {
    const int period = ship.period;
    const bool diagonal = ship.dy > 0;
    const int moved = diagonal ? 2 * ship.dx : ship.dx;  // In one period
    const std::vector<gol_decomp::CellList> generations = simulate(ship);
    std::vector<Parts> cuts;
    for (bool length : {false, true}) {
        // Coordinates of a cell: its line, counted across the cut, and its place in this line. The
        // cut for `length` is across the direction of travel, so that the lines move with the ship
        const auto coordinates = [&](const gol_decomp::Cell& c) -> std::pair<int, int> {
            const int along = diagonal ? c.second + c.first : c.second;
            const int across = (diagonal ? c.second - c.first : c.first) * (mirrored ? -1 : 1);
            return length ? std::pair{along, across} : std::pair{across, along};
        };
        int first_line = INT_MAX, last_line = INT_MIN;
        for (const auto& cells : generations)
            for (const auto& c : cells) {
                first_line = std::min(first_line, coordinates(c).first);
                last_line = std::max(last_line, coordinates(c).first);
            }

        // Sum and smallest place of all live cells before line first_line + k ([t][0][k]), and in
        // this line and after it ([t][1][k])
        struct Sum { uint64_t hash = 0; int smallest = INT_MAX; };
        const int n_lines = last_line - first_line + 1;
        std::vector<std::array<std::vector<Sum>, 2>> sums(period);
        for (int t = 0; t < period; ++t) {
            std::vector<Sum> lines(n_lines);
            for (const auto& c : generations[t]) {
                const auto [line, place] = coordinates(c);
                Sum& sum = lines[line - first_line];
                sum.hash = (sum.hash + multiply(A[place + ZERO], B[line + ZERO])) % PRIME;
                sum.smallest = std::min(sum.smallest, place);
            }
            sums[t][0].resize(n_lines + 1);
            sums[t][1].resize(n_lines + 1);
            const auto add = [](const Sum& a, const Sum& b) {
                return Sum{(a.hash + b.hash) % PRIME, std::min(a.smallest, b.smallest)};
            };
            for (int k = 0; k < n_lines; ++k) sums[t][0][k + 1] = add(sums[t][0][k], lines[k]);
            for (int k = n_lines - 1; k >= 0; --k) sums[t][1][k] = add(sums[t][1][k + 1], lines[k]);
        }

        // A cut that moves is between two lines in generation 0, or a fraction of a line further
        const int step = length ? std::gcd(moved, period) : period;
        for (int line = first_line - moved - 3; line <= last_line; ++line)
            for (int fraction = 0; fraction < period; fraction += step) {
                const auto last_before = [&](int t) {  // Last line before the cut
                    return length ? line + (moved * t + fraction) / period : line;
                };
                uint64_t hashes[2];
                for (int side : {0, 1}) {
                    // Lines that both sides need to know: those next to the cut in the following
                    // generation. A cell feels one row or column, or two diagonals
                    std::vector<Sum> part(period);
                    std::vector<uint64_t> until(period + 1, 0);  // Sum of all generations before t
                    for (int t = 0; t < period; ++t) {
                        const int border = last_before(t + 1) + (side == 0 ? (diagonal ? 3 : 2)
                                                                           : (diagonal ? -1 : 0));
                        part[t] = sums[t][side][std::clamp(border - first_line, 0, n_lines)];
                        until[t + 1] = (until[t] + multiply(part[t].hash, C[t])) % PRIME;
                    }
                    // Start with every generation. The place of the cut and the smallest place in
                    // this generation are the origin. The smallest result is the standard form
                    uint64_t smallest = UINT64_MAX;
                    const uint64_t next_period = multiply(C[period], (length ? B : A)[moved]);
                    for (int start = 0; start < period; ++start) {
                        if (part[start].smallest == INT_MAX) continue;  // No live cells
                        uint64_t hash = (until[period] + PRIME - until[start]
                                         + multiply(next_period, until[start])) % PRIME;
                        hash = multiply(hash, C[period - start]);
                        hash = multiply(hash, A[2 * ZERO - part[start].smallest]);
                        hash = multiply(hash, B[2 * ZERO - last_before(start)]);
                        // Cuts can only be joined if they move to the next line at the same time
                        if (length) hash = (hash + A[(moved * start + fraction) % period]) % PRIME;
                        smallest = std::min(smallest, hash);
                    }
                    if (smallest != UINT64_MAX) smallest = 4 * smallest + 2 * length + side;
                    hashes[side] = smallest;
                }
                if (hashes[0] != UINT64_MAX && hashes[1] != UINT64_MAX)
                    cuts.push_back({hashes[0], hashes[1]});
            }
    }
    return cuts;
}

int main() {
    std::map<std::tuple<int, int, int>, std::vector<Ship>> speeds;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream text(line);
        Ship ship;
        text >> ship.period >> ship.dx >> ship.dy >> ship.rle;
        speeds[{ship.period, ship.dx, ship.dy}].push_back(ship);
    }

    for (auto& [speed, ships] : speeds) {
        const int n_ships = int(ships.size());
        // Sort from the smallest to the largest ship
        std::vector<std::tuple<size_t, size_t, std::string>> order(n_ships);
#pragma omp parallel for schedule(dynamic, 10)
        for (int s = 0; s < n_ships; ++s) {
            size_t n_cells = 0;
            for (const auto& cells : simulate(ships[s])) n_cells += cells.size();
            order[s] = {n_cells, ships[s].rle.size(), ships[s].rle};
        }
        std::sort(order.begin(), order.end());
        for (int s = 0; s < n_ships; ++s) ships[s].rle = std::get<2>(order[s]);

        // All parts of all ships
        std::vector<uint64_t> parts;
#pragma omp parallel
        {
            std::vector<uint64_t> mine;
#pragma omp for schedule(dynamic, 10)
            for (int s = 0; s < n_ships; ++s)
                for (const Parts& cut : cut_everywhere(ships[s], false))
                    mine.insert(mine.end(), {cut.before, cut.after});
            std::sort(mine.begin(), mine.end());
            mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
#pragma omp critical
            parts.insert(parts.end(), mine.begin(), mine.end());
        }
        __gnu_parallel::sort(parts.begin(), parts.end());
        parts.erase(std::unique(parts.begin(), parts.end()), parts.end());

        // The smallest ship that has each part
        std::vector<std::atomic<int>> smallest(parts.size());
#pragma omp parallel for
        for (size_t k = 0; k < parts.size(); ++k) smallest[k] = INT_MAX;
#pragma omp parallel for schedule(dynamic, 10)
        for (int s = 0; s < n_ships; ++s)
            for (bool mirrored : {false, true})
                for (const Parts& cut : cut_everywhere(ships[s], mirrored))
                    for (uint64_t part : {cut.before, cut.after}) {
                        const auto found = std::lower_bound(parts.begin(), parts.end(), part);
                        if (found == parts.end() || *found != part) continue;
                        std::atomic<int>& best = smallest[found - parts.begin()];
                        for (int old = best; s < old && !best.compare_exchange_weak(old, s);) {}
                    }

        std::vector<char> kept(n_ships);
#pragma omp parallel for schedule(dynamic, 10)
        for (int s = 0; s < n_ships; ++s) {
            const auto in_smaller_ship = [&](uint64_t part) {
                const auto found = std::lower_bound(parts.begin(), parts.end(), part);
                return smallest[found - parts.begin()] < s;
            };
            const std::vector<Parts> cuts = cut_everywhere(ships[s], false);
            kept[s] = std::none_of(cuts.begin(), cuts.end(), [&](const Parts& cut) {
                return in_smaller_ship(cut.before) && in_smaller_ship(cut.after);
            });
        }
        const auto [period, dx, dy] = speed;
        for (int s = 0; s < n_ships; ++s)
            if (kept[s])
                std::cout << period << " " << dx << " " << dy << " " << ships[s].rle << "\n";
        std::fprintf(stderr, "Period %3d, moves by (%d, %d): %7d ships, %7ld kept\n",
                     period, dx, dy, n_ships, std::count(kept.begin(), kept.end(), true));
    }
}
