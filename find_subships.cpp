// find_subships.cpp - finds the smaller spaceships inside larger ones (B3/S23).
//
// Input: one ship per line, "period dx dy RLE". Output: one line per ship with the line numbers
// (from 0) of the largest smaller ships inside it. An empty line means that there is none.
//
// A smaller ship is inside a larger one if all its live cells are live cells of the larger one, in
// all generations. Then both have the same speed and direction. "Largest" leaves out ships that are
// inside another smaller ship. A ship that is inside twice, at different places, is listed twice.
//
// Method: an island is a group of cells that touch each other, also diagonally. All islands of all
// generations of all ships are counted. The three rarest islands of each generation are the anchors
// of a ship. The larger ship is searched for these anchors, and every hit is checked cell by cell
// in all generations. A smaller ship is only missed if other cells touch all its anchors in all
// generations.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <omp.h>

struct Cell {
    int16_t x, y;  // Column and row
    bool operator<(const Cell& o) const { return y != o.y ? y < o.y : x < o.x; }
};
using Cells = std::vector<Cell>;  // Sorted by row, then column

// A grid that is just large enough for the cells
struct Grid {
    int left, top, width, height;
    std::vector<uint8_t> alive;

    Grid(const Cells& cells, int margin) {
        int right = -30000, bottom = -30000;
        left = top = 30000;
        for (const Cell& c : cells) {
            left = std::min<int>(left, c.x);
            right = std::max<int>(right, c.x);
            top = std::min<int>(top, c.y);
            bottom = std::max<int>(bottom, c.y);
        }
        left -= margin;
        top -= margin;
        width = right + margin + 1 - left;
        height = bottom + margin + 1 - top;
        alive.assign(size_t(width) * height, 0);
        for (const Cell& c : cells) alive[(c.y - top) * width + c.x - left] = 1;
    }
    bool get(int x, int y) const {
        x -= left;
        y -= top;
        return x >= 0 && x < width && y >= 0 && y < height && alive[y * width + x];
    }
};

struct Ship {
    int period, dx, dy;
    std::vector<Cells> generations;  // One period
};

Cells next_generation(const Cells& cells) {
    const Grid grid(cells, 2);
    Cells next;
    for (int y = 1; y < grid.height - 1; ++y)
        for (int x = 1; x < grid.width - 1; ++x) {
            const uint8_t* c = &grid.alive[y * grid.width + x];
            const int w = grid.width;
            const int n = c[-w - 1] + c[-w] + c[-w + 1] + c[-1] + c[1] + c[w - 1] + c[w] + c[w + 1];
            if (n == 3 || (n == 2 && *c))
                next.push_back({int16_t(x + grid.left), int16_t(y + grid.top)});
        }
    return next;
}

Cells read_rle(const std::string& text) {
    Cells cells;
    int x = 0, y = 0, n = 0;
    for (char ch : text) {
        if (ch >= '0' && ch <= '9') {
            n = 10 * n + ch - '0';
            continue;
        }
        n = std::max(n, 1);
        if (ch == '$') {
            y += n;
            x = 0;
        } else if (ch == 'b') {
            x += n;
        } else if (ch == 'o') {
            for (; n > 0; --n) cells.push_back({int16_t(x++), int16_t(y)});
        }
        n = 0;
    }
    return cells;
}

// The mirror image that keeps the direction of travel: turned upside down, or for diagonal ships
// with rows and columns exchanged
Cell mirror(const Cell& c, const Ship& ship) {
    return ship.dy ? Cell{c.y, c.x} : Cell{c.x, int16_t(-c.y)};
}

struct Island {
    uint64_t shape;  // Hash of the cells relative to (x, y), and of the speed and direction
    int x, y;        // Smallest column and row
};

Island describe_island(Cells cells, const Ship& ship) {
    int x = 30000, y = 30000;
    for (const Cell& c : cells) {
        x = std::min<int>(x, c.x);
        y = std::min<int>(y, c.y);
    }
    std::sort(cells.begin(), cells.end());
    const int common = std::gcd(ship.period, ship.dx);
    uint64_t hash = 1000003ULL * (ship.period / common) + 1009 * (ship.dx / common) + (ship.dy > 0);
    for (const Cell& c : cells) {
        hash = (hash ^ (uint64_t(c.y - y) * 65536 + (c.x - x))) * 0x9E3779B97F4A7C15ULL;
        hash ^= hash >> 29;
    }
    return {hash, x, y};
}

std::vector<Cells> find_islands(const Cells& cells) {
    Grid grid(cells, 1);
    std::vector<Cells> islands;
    for (const Cell& first : cells) {
        uint8_t* start = &grid.alive[(first.y - grid.top) * grid.width + first.x - grid.left];
        if (!*start) continue;
        *start = 0;
        Cells island{first};
        for (size_t k = 0; k < island.size(); ++k)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = island[k].x + dx, y = island[k].y + dy;
                    uint8_t& alive = grid.alive[(y - grid.top) * grid.width + x - grid.left];
                    if (!alive) continue;
                    alive = 0;
                    island.push_back({int16_t(x), int16_t(y)});
                }
        islands.push_back(std::move(island));
    }
    return islands;
}

struct Anchor {
    int ship;
    int16_t generation, x, y;
    bool mirrored;
};

// A smaller ship at a certain place. In generation t of the larger ship, it is in its own
// generation start + t (after its period, it goes on from its new place), shifted by (x, y)
struct Place {
    int ship, start, x, y;
    bool mirrored;
};

// Calls action(x, y) for the cells of the smaller ship in generation t of the larger one, until the
// action returns false. Returns whether all calls returned true
template <class Action>
bool all_cells(const std::vector<Ship>& ships, const Place& place, int t, Action action) {
    const Ship& ship = ships[place.ship];
    const int periods = (place.start + t) / ship.period;
    const int x = place.x + periods * ship.dx, y = place.y + periods * ship.dy;
    for (const Cell& cell : ship.generations[(place.start + t) % ship.period]) {
        const Cell c = place.mirrored ? mirror(cell, ship) : cell;
        if (!action(c.x + x, c.y + y)) return false;
    }
    return true;
}

int main() {
    std::vector<Ship> ships;
    std::vector<std::string> shapes;
    for (std::string line, rle; std::getline(std::cin, line);) {
        std::istringstream text(line);
        Ship ship;
        text >> ship.period >> ship.dx >> ship.dy >> rle;
        ships.push_back(ship);
        shapes.push_back(rle);
    }
    const int n_ships = int(ships.size());

    // Islands of all ships in all generations, also mirrored
    std::vector<std::vector<Island>> islands(n_ships);  // Of all generations, one after the other
    std::vector<std::vector<int>> first_island(n_ships);  // Of each generation
    std::vector<std::vector<Island>> mirrored_islands(n_ships);
#pragma omp parallel for schedule(dynamic, 100)
    for (int s = 0; s < n_ships; ++s) {
        Ship& ship = ships[s];
        ship.generations.push_back(read_rle(shapes[s]));
        for (int t = 1; t < ship.period; ++t)
            ship.generations.push_back(next_generation(ship.generations.back()));
        for (const Cells& cells : ship.generations) {
            first_island[s].push_back(int(islands[s].size()));
            for (const Cells& island : find_islands(cells)) {
                islands[s].push_back(describe_island(island, ship));
                Cells image;
                for (const Cell& c : island) image.push_back(mirror(c, ship));
                mirrored_islands[s].push_back(describe_island(image, ship));
            }
        }
        first_island[s].push_back(int(islands[s].size()));
    }
    std::unordered_map<uint64_t, int> how_often;
    for (int s = 0; s < n_ships; ++s) {
        for (const Island& island : islands[s]) ++how_often[island.shape];
        for (const Island& island : mirrored_islands[s]) ++how_often[island.shape];
    }

    // The three rarest islands of each generation are the anchors
    std::unordered_map<uint64_t, std::vector<Anchor>> anchors;
    for (int s = 0; s < n_ships; ++s)
        for (int t = 0; t < ships[s].period; ++t)
            for (bool mirrored : {false, true}) {
                const std::vector<Island>& all = mirrored ? mirrored_islands[s] : islands[s];
                std::vector<Island> rarest(all.begin() + first_island[s][t],
                                           all.begin() + first_island[s][t + 1]);
                std::sort(rarest.begin(), rarest.end(), [&](const Island& a, const Island& b) {
                    return how_often.at(a.shape) < how_often.at(b.shape);
                });
                for (size_t k = 0; k < std::min<size_t>(3, rarest.size()); ++k)
                    anchors[rarest[k].shape].push_back(
                        {s, int16_t(t), int16_t(rarest[k].x), int16_t(rarest[k].y), mirrored});
            }
    std::fprintf(stderr, "%d ships, %zu different islands\n", n_ships, how_often.size());

    std::vector<std::string> output(n_ships);
#pragma omp parallel for schedule(dynamic, 20)
    for (int s = 0; s < n_ships; ++s) {
        const Ship& large = ships[s];
        std::vector<Grid> grids;
        for (const Cells& cells : large.generations) grids.emplace_back(cells, 0);
        const auto alive = [&](int t, int x, int y) {
            const int periods = t / large.period;
            return grids[t % large.period].get(x - periods * large.dx, y - periods * large.dy);
        };

        std::vector<Place> inside;
        std::unordered_set<std::string> tested, known;  // Places, and sets of cells
        for (int t = 0; t < large.period; ++t)
            for (int k = first_island[s][t]; k < first_island[s][t + 1]; ++k) {
                const Island& island = islands[s][k];
                const auto found = anchors.find(island.shape);
                if (found == anchors.end()) continue;
                for (const Anchor& anchor : found->second) {
                    const Ship& small = ships[anchor.ship];
                    const size_t n_cells = small.generations[anchor.generation].size();
                    if (anchor.ship == s || n_cells >= large.generations[t].size()) continue;
                    // Go back to generation 0 of the larger ship
                    int start = anchor.generation - t;
                    int x = island.x - anchor.x, y = island.y - anchor.y;
                    for (; start < 0; start += small.period) {
                        x -= small.dx;
                        y -= small.dy;
                    }
                    const Place place{anchor.ship, start, x, y, anchor.mirrored};
                    const auto is_alive_at = [&](int time) {
                        return all_cells(ships, place, time,
                                         [&](int cx, int cy) { return alive(time, cx, cy); });
                    };
                    if (!is_alive_at(t)) continue;
                    std::ostringstream key;
                    for (int number : {anchor.ship, start, x, y, int(anchor.mirrored)})
                        key << number << ' ';
                    if (!tested.insert(key.str()).second) continue;
                    bool ok = true;
                    // After this time, both are in the same generation again
                    const int all_generations = std::lcm(large.period, small.period);
                    for (int time = 0; ok && time < all_generations; ++time) ok = is_alive_at(time);
                    if (!ok) continue;
                    // A symmetric ship and its mirror image are the same. Compare the cells
                    Cells cells;
                    all_cells(ships, place, 0, [&](int cx, int cy) {
                        cells.push_back({int16_t(cx), int16_t(cy)});
                        return true;
                    });
                    std::sort(cells.begin(), cells.end());
                    if (known.insert(std::string(reinterpret_cast<const char*>(cells.data()),
                                                 cells.size() * sizeof(Cell))).second)
                        inside.push_back(place);
                }
            }

        // Leave out ships that are inside another one of these ships in all generations
        std::vector<int> largest;
        for (const Place& a : inside) {
            bool is_largest = true;
            for (const Place& b : inside) {
                if (&a == &b || !is_largest) continue;
                bool a_in_b = true, same = true;
                const int all_generations = std::lcm(ships[a.ship].period, ships[b.ship].period);
                for (int time = 0; a_in_b && time < all_generations; ++time) {
                    Cells cells;
                    all_cells(ships, b, time, [&](int cx, int cy) {
                        cells.push_back({int16_t(cx), int16_t(cy)});
                        return true;
                    });
                    const Grid grid(cells, 0);
                    size_t n = 0;
                    a_in_b = all_cells(ships, a, time, [&](int cx, int cy) {
                        ++n;
                        return grid.get(cx, cy);
                    });
                    same &= n == cells.size();
                }
                if (a_in_b && !same) is_largest = false;
            }
            if (is_largest) largest.push_back(a.ship);
        }
        std::sort(largest.begin(), largest.end());
        for (int ship : largest) output[s] += (output[s].empty() ? "" : " ") + std::to_string(ship);
    }
    for (const std::string& line : output) std::cout << line << "\n";
}
