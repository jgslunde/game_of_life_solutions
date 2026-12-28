// find_cores.cpp - cuts repeatable parts out of spaceships until nothing can be cut out (B3/S23).
//
// Input: one ship per line, "period dx dy RLE". Output: all cores in the same format.
//
// A cell only feels its direct neighbours. So if a ship looks the same at two places, the part
// between them can be removed and the rest pushed together, and it still flies. The same part can
// also be inserted again and again. Such a ship is called extensible. A core is a ship that is not.
//
// There are two kinds of cuts, both straight lines through the whole ship:
//   width:   the line is parallel to the direction of travel, so that the ship becomes narrower
//   length:  the line is across the direction of travel and moves along with the ship, so that the
//            ship becomes shorter
// The joint of a cut are the cells next to the line that both sides need to know, in all
// generations of one period. Two joints are the same if one looks like the other after a shift
// along the line and some generations.
//
// The program follows all possible cuts: every shorter ship that it finds is cut again. If a core
// falls apart into independent ships, it goes on with each of them. It is enough to remove parts in
// which no joint occurs twice, because all others can be removed in several steps. If a joint looks
// the same several times within one period, the two sides could also be joined some generations
// earlier or later. The program uses only one of these possibilities.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include "decompose.hpp"

using Cells = gol_decomp::CellList;  // Sorted list of (row, column)

struct Ship {
    int period, dx, dy;
    Cells cells;
};

Ship read_ship(const std::string& line) {
    std::istringstream text(line);
    Ship ship;
    std::string rle;
    text >> ship.period >> ship.dx >> ship.dy >> rle;
    int row = 0, column = 0, n = 0;
    for (char ch : rle) {
        if (ch >= '0' && ch <= '9') {
            n = 10 * n + ch - '0';
            continue;
        }
        n = std::max(n, 1);
        if (ch == '$') {
            row += n;
            column = 0;
        } else {
            for (int k = 0; k < n && ch == 'o'; ++k) ship.cells.push_back({row, column + k});
            column += n;
        }
        n = 0;
    }
    return ship;
}

// The line for a ship in its standard form, from the key "M:period:dx,dy:WxH:r,c;r,c;..." of
// decompose.hpp
std::string write_ship(const std::string& key) {
    int period, dx, dy;
    std::sscanf(key.c_str(), "M:%d:%d,%d:", &period, &dx, &dy);
    std::vector<std::string> rows;
    std::istringstream text(key.substr(key.rfind(':') + 1));
    size_t r, c;
    for (char mark; text >> r >> mark >> c; text >> mark) {
        if (rows.size() <= r) rows.resize(r + 1);
        rows[r].resize(std::max(rows[r].size(), c + 1), 'b');
        rows[r][c] = 'o';
    }
    std::string all;
    for (const std::string& row : rows) all += (all.empty() ? "" : "$") + row;
    std::string line;
    for (int number : {period, dx, dy}) line += std::to_string(number) + " ";
    for (size_t i = 0, j; i < all.size(); i = j) {
        for (j = i; j < all.size() && all[j] == all[i];) ++j;
        if (j - i > 1) line += std::to_string(j - i);
        line += all[i];
    }
    return line + "!";
}

// One cut. In generation `start`, the joint is in its standard form. The cut is then between the
// lines number `last` and last + 1, and the first cell of the joint is at the place `along`
struct Cut {
    std::string joint;
    int start, last, along;
};

// All generations of one period, and the first one of the next period
std::vector<Cells> simulate(const Cells& cells, int period) {
    std::vector<Cells> generations{cells};
    for (int t = 0; t < period; ++t)
        generations.push_back(gol_decomp::detail::step_cells(
            generations.back(), gol_decomp::BoundaryMode::Infinite, 0, 0));
    return generations;
}

// All ships that are left after one part has been cut out. No joint occurs twice inside this part
std::vector<Cells> cut_out_parts(const Ship& ship) {
    const int period = ship.period;
    const bool diagonal = ship.dy > 0;
    std::vector<Cells> generations = simulate(ship.cells, period);
    generations.pop_back();
    std::set<Cells> results;
    for (bool length : {false, true}) {
        // Coordinates of a cell: number of its line, counted across the cut, and place in this line
        const auto line_of = [&](const gol_decomp::Cell& c) {
            if (diagonal) return length ? c.second + c.first : c.second - c.first;
            return length ? c.second : c.first;
        };
        const auto place_of = [&](const gol_decomp::Cell& c) {
            if (diagonal) return length ? c.second - c.first : c.second + c.first;
            return length ? c.first : c.second;
        };
        const int moved = diagonal ? 2 * ship.dx : ship.dx;  // In one period
        // Lines that both sides need to know, relative to the last line before the cut in the next
        // generation. A cell feels one row or column, or two diagonals
        const int from = diagonal ? -1 : 0, to = diagonal ? 2 : 1;

        // lines[t][k]: places of the live cells in line first_line + k
        int first_line = 1 << 20, last_line = -(1 << 20);
        for (const Cells& cells : generations)
            for (const auto& c : cells) {
                first_line = std::min(first_line, line_of(c));
                last_line = std::max(last_line, line_of(c));
            }
        std::vector<std::vector<std::vector<int>>> lines(
            period, std::vector<std::vector<int>>(last_line - first_line + 1));
        for (int t = 0; t < period; ++t) {
            for (const auto& c : generations[t])
                lines[t][line_of(c) - first_line].push_back(place_of(c));
            for (std::vector<int>& line : lines[t]) std::sort(line.begin(), line.end());
        }

        // All cuts, ordered by their place. A cut that moves is between two lines in generation 0,
        // or a fraction of a line further
        std::vector<Cut> cuts;
        const int step = length ? std::gcd(moved, period) : period;
        for (int line = first_line - moved - 3; line <= last_line; ++line)
            for (int fraction = 0; fraction < period; fraction += step) {
                const auto last_before = [&](int t) {
                    return length ? line + (moved * t + fraction) / period : line;
                };
                // The joint as one text per generation. Places are relative to the first live cell
                std::vector<std::string> joint(period);
                std::vector<int> along(period);
                int previous = 0, first_alive = -1;
                for (int t = 0; t < period; ++t) {
                    int smallest = 1 << 20;
                    std::string text;
                    for (int k = from; k <= to; ++k) {
                        const int number = last_before(t + 1) + k - first_line;
                        if (number < 0 || number > last_line - first_line) continue;
                        const std::vector<int>& places = lines[t][number];
                        if (!places.empty()) smallest = std::min(smallest, places[0]);
                    }
                    for (int k = from; k <= to && smallest < 1 << 20; ++k) {
                        text += char(-1);
                        const int number = last_before(t + 1) + k - first_line;
                        if (number < 0 || number > last_line - first_line) continue;
                        for (int place : lines[t][number]) text += char(place - smallest);
                    }
                    joint[t] = text + char(-2) + char(last_before(t + 1) - last_before(t));
                    along[t] = smallest;
                    if (smallest == 1 << 20) continue;
                    if (first_alive < 0) first_alive = t;
                    else joint[t] += std::to_string(smallest - previous);
                    previous = smallest;
                }
                if (first_alive < 0) continue;  // Outside of the ship
                // After one period, a joint along the direction of travel has moved
                joint[first_alive] += std::to_string(along[first_alive] - previous
                                                     + (length ? 0 : moved));

                // Standard form: start with the generation that gives the smallest text
                int a = 0, b = 1, same = 0;
                while (a < period && b < period && same < period) {
                    const std::string &one = joint[(a + same) % period],
                                      &other = joint[(b + same) % period];
                    const int order = one.compare(other);
                    if (order == 0) {
                        ++same;
                        continue;
                    }
                    (order > 0 ? a : b) += same + 1;
                    if (a == b) ++b;
                    same = 0;
                }
                int start = std::min(a, b);
                std::string text;
                for (int t = 0; t < period; ++t) text += joint[(start + t) % period] + char(-3);
                while (along[start % period] == 1 << 20) ++start;  // No live cells at the joint
                const int further = moved * (start / period);
                cuts.push_back({text, start, last_before(start % period) + (length ? further : 0),
                                along[start % period] + (length ? 0 : further)});
            }

        std::unordered_map<std::string, int> last_seen;
        int first_allowed = 0;
        for (int j = 0; j < int(cuts.size()); ++j) {
            const auto seen = last_seen.find(cuts[j].joint);
            if (seen != last_seen.end() && seen->second >= first_allowed) {
                const Cut &a = cuts[seen->second], &b = cuts[j];
                first_allowed = seen->second + 1;
                // Everything before cut a and after cut b. Both joints are in their standard form
                Cells rest;
                const auto add = [&](const Cut& cut, bool before) {
                    const int periods = cut.start / period;
                    for (const auto& cell : generations[cut.start % period]) {
                        const gol_decomp::Cell c{cell.first + periods * ship.dy,
                                                 cell.second + periods * ship.dx};
                        if ((line_of(c) <= cut.last) != before) continue;
                        const int k = line_of(c) - cut.last + a.last;
                        const int m = place_of(c) - cut.along + a.along;
                        if (diagonal) rest.push_back({(length ? k - m : m - k) / 2, (k + m) / 2});
                        else rest.push_back({length ? m : k, length ? k : m});
                    }
                };
                add(a, true);
                add(b, false);
                std::sort(rest.begin(), rest.end());
                if (!rest.empty()) results.insert(rest);
            }
            last_seen[cuts[j].joint] = j;
        }
    }
    return {results.begin(), results.end()};
}

int main() {
    // Ships that must be tested, and all ships that have been found
    std::vector<std::string> to_do;
    std::unordered_set<std::string> known;
    for (std::string line; std::getline(std::cin, line);)
        if (known.insert(line).second) to_do.push_back(line);
    const std::unordered_set<std::string> input = known;

    // About 15 minutes. Some cores with period 160 need 14 billion steps
    gol_decomp::detail::max_split_steps = 30'000'000'000;
    std::vector<std::string> cores;
    std::atomic<long> n_wrong{0}, n_too_hard{0};
    for (int round = 1; !to_do.empty(); ++round) {
        std::unordered_set<std::string> found;
#pragma omp parallel
        {
            std::vector<std::string> my_cores;
            std::unordered_set<std::string> my_found;
#pragma omp for schedule(dynamic, 10)
            for (size_t i = 0; i < to_do.size(); ++i) {
                const Ship ship = read_ship(to_do[i]);
                const std::vector<Cells> rests = cut_out_parts(ship);
                for (const Cells& rest : rests) {
                    std::vector<Cells> generations = simulate(rest, ship.period);
                    if (generations.back()
                        != gol_decomp::detail::translate_cells(rest, ship.dy, ship.dx)) {
                        ++n_wrong;
                        continue;
                    }
                    generations.pop_back();
                    my_found.insert(write_ship(gol_decomp::detail::canonicalize_phases(
                        generations, ship.dx, ship.dy).canon_key));
                }
                if (!rests.empty()) continue;
                if (input.contains(to_do[i])) {
                    my_cores.push_back(to_do[i]);
                    continue;
                }
                try {  // Is a new core one ship or several?
                    const auto parts = gol_decomp::decompose_from_phase0(
                        ship.cells, ship.period, ship.dx, ship.dy).parts;
                    if (parts.size() == 1) my_cores.push_back(to_do[i]);
                    else for (const auto& part : parts) my_found.insert(write_ship(part.canon_key));
                } catch (const gol_decomp::detail::SplitTooHard&) {
                    ++n_too_hard;
#pragma omp critical
                    std::fprintf(stderr, "Too hard to split: %s\n", to_do[i].c_str());
                }
            }
#pragma omp critical
            {
                cores.insert(cores.end(), my_cores.begin(), my_cores.end());
                found.merge(my_found);
            }
        }
        std::fprintf(stderr, "Round %d: %zu ships tested, %zu cores so far\n", round, to_do.size(),
                     cores.size());
        to_do.clear();
        for (const std::string& line : found)
            if (known.insert(line).second) to_do.push_back(line);
    }
    std::fprintf(stderr, "%zu cores. Rests that do not fly (must be 0): %ld, left out because they "
                 "are too hard to split: %ld\n", cores.size(), n_wrong.load(), n_too_hard.load());
    std::sort(cores.begin(), cores.end());
    for (const std::string& line : cores) std::cout << line << "\n";
}
