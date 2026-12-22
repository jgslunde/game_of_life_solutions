// Counts the independent parts of each spaceship, using the same rules as the atlas.
// Input: one ship per line as "period dx dy n row1 col1 ... rown coln". Output: one count per line.
#include <iostream>
#include "../decompose.hpp"

int main() {
    int period, dx, dy, n;
    while (std::cin >> period >> dx >> dy >> n) {
        gol_decomp::CellList cells(n);
        for (auto& cell : cells) std::cin >> cell.first >> cell.second;
        std::cout << gol_decomp::decompose_from_phase0(cells, period, dx, dy).components << "\n";
    }
}
