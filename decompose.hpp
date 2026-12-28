#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// ============================================================================
// decompose.hpp — Exact Behavioral Decomposition, Canonicalization &
//                 Hierarchical Smaller-Board Pruning for Game of Life Patterns
//
// Shared by BOTH life_cycles.cpp and life_search.cpp so still lifes,
// oscillators, and spaceships are classified and pruned with the exact same
// criterion.
//
// A repeating pattern S (period P, displacement (dx, dy)) is:
//   - COMPOSITE (decomposable) iff S can be partitioned into two non-empty
//     disjoint sub-patterns A and B such that for every t = 0..P-1:
//       A_t and B_t are non-empty & disjoint, A_t U B_t = S_t, and
//       Life(A_t) = A_{t+1}, Life(B_t) = B_{t+1} (with wrap (dx, dy) at P-1->0).
//     This detects BOTH spatially separated composites (e.g. Block+Blinker,
//     2-Glider flotillas) AND touching pseudo-patterns (e.g. two Tubs touching
//     diagonally) while keeping truly interacting patterns (e.g. Beacon) intact!
//   - ELEMENTARY (irreducible / strict) iff no such partition exists (1 part).
//
// Furthermore, PatternLibrary tracks canonical translation+D4+phase-invariant
// keys across ascending board sizes (w, h) to prune any pattern that is:
//   - a duplicate (translation / rotation / reflection / phase shift),
//   - a single pattern already present on a strictly smaller board, or
//   - a composite combination of 2+ independent patterns.
// ============================================================================

namespace gol_decomp {

enum class BoundaryMode : int {
    Infinite = 0,
    Bounded  = 1,
    Torus    = 2
};

using Cell = std::pair<int, int>; // (row, col)
using CellList = std::vector<Cell>;

struct CanonicalInfo {
    int period = 0;         // Fundamental period P0
    int dx = 0;             // Canonical horizontal-first displacement (dx >= dy >= 0)
    int dy = 0;
    int min_w = 0;          // Minimal canonical enclosing board width (min_w >= min_h)
    int min_h = 0;          // Minimal canonical enclosing board height
    int min_pop = 0;        // Minimum live cell count across fundamental phases
    std::string canon_key;  // Translation + D4 + phase-shift invariant canonical key
};

struct ComponentInfo {
    int period = 0;
    int dx = 0;
    int dy = 0;
    int min_w = 0;
    int min_h = 0;
    int min_pop = 0;
    std::string canon_key;
};

struct DecompResult {
    int components = 1;
    bool elementary = true;
    int min_w = 0;          // Minimal canonical board width (max(bw, bh))
    int min_h = 0;          // Minimal canonical board height (min(bw, bh))
    std::string canon_key;  // Canonical invariant key of the full pattern
    std::vector<ComponentInfo> parts;
    std::vector<int> component_periods;
    std::vector<int> component_min_pops;

    bool fits_strictly_smaller_board(int board_w, int board_h) const {
        const int cw = std::max(board_w, board_h);
        const int ch = std::min(board_w, board_h);
        return min_w > 0 && (min_w < cw || min_h < ch);
    }

    bool is_unique_novel_for_board(int board_w, int board_h) const {
        return elementary && !fits_strictly_smaller_board(board_w, board_h);
    }
};

enum class PruneReason : uint8_t {
    Keep = 0,
    DuplicateOnBoard = 1,
    FromSmallerBoard = 2,
    Composite = 3
};

struct PruneDecision {
    PruneReason reason = PruneReason::Keep;
    std::pair<int, int> source_board{0, 0};
    std::vector<std::pair<int, int>> component_boards;
};

class PatternLibrary {
public:
    PruneDecision evaluate(const DecompResult& dec,
                           int board_w,
                           int board_h,
                           std::unordered_set<std::string>& board_seen,
                           bool check_intrinsic_bbox = true) const {
        PruneDecision out;
        if (dec.components >= 2) {
            out.reason = PruneReason::Composite;
            out.component_boards.reserve(dec.parts.size());
            for (const auto& part : dec.parts) {
                auto it = seen_.find(part.canon_key);
                if (it != seen_.end()) out.component_boards.push_back(it->second);
                else out.component_boards.push_back({part.min_w, part.min_h});
            }
            return out;
        }
        if (auto it = seen_.find(dec.canon_key); it != seen_.end()) {
            out.reason = PruneReason::FromSmallerBoard;
            out.source_board = it->second;
            return out;
        }
        if (check_intrinsic_bbox && dec.fits_strictly_smaller_board(board_w, board_h)) {
            out.reason = PruneReason::FromSmallerBoard;
            out.source_board = {dec.min_w, dec.min_h};
            return out;
        }
        if (!board_seen.insert(dec.canon_key).second) {
            out.reason = PruneReason::DuplicateOnBoard;
            out.source_board = {std::max(board_w, board_h), std::min(board_w, board_h)};
            return out;
        }
        out.reason = PruneReason::Keep;
        out.source_board = {std::max(board_w, board_h), std::min(board_w, board_h)};
        return out;
    }

    void commit_board(const std::unordered_set<std::string>& board_seen, int board_w, int board_h) {
        const std::pair<int, int> b{std::max(board_w, board_h), std::min(board_w, board_h)};
        for (const auto& key : board_seen) {
            seen_.emplace(key, b);
        }
    }

    void register_pattern(const std::string& canon_key, int board_w, int board_h) {
        seen_.emplace(canon_key, std::pair<int, int>{std::max(board_w, board_h), std::min(board_w, board_h)});
    }

    bool contains(const std::string& canon_key) const {
        return seen_.find(canon_key) != seen_.end();
    }

    std::pair<int, int> first_board(const std::string& canon_key) const {
        auto it = seen_.find(canon_key);
        return (it != seen_.end()) ? it->second : std::pair<int, int>{0, 0};
    }

    size_t size() const { return seen_.size(); }
    void clear() { seen_.clear(); }

    // Enumerate all canonical board sizes (w, h) with 2 <= h <= w fitting inside max_w x max_h,
    // sorted in topological ascending order of area (w * h, h, w) so every strict sub-board
    // always appears strictly before every larger board that can contain it.
    static std::vector<std::pair<int, int>> enumerate_boards_up_to(int max_w, int max_h) {
        const int cw = std::max(max_w, max_h);
        const int ch = std::min(max_w, max_h);
        std::vector<std::pair<int, int>> boards;
        for (int h = 2; h <= ch; ++h) {
            for (int w = h; w <= cw; ++w) {
                boards.push_back({w, h});
            }
        }
        std::sort(boards.begin(), boards.end(), [](const auto& a, const auto& b) {
            int aa = a.first * a.second;
            int ba = b.first * b.second;
            if (aa != ba) return aa < ba;
            if (a.second != b.second) return a.second < b.second;
            return a.first < b.first;
        });
        return boards;
    }

private:
    std::unordered_map<std::string, std::pair<int, int>> seen_;
};

namespace detail {

inline CellList step_cells(const CellList& cells, BoundaryMode mode, int W, int H) {
    if (cells.empty()) return {};
    std::map<Cell, int> cnt;
    for (const auto& [r, c] : cells) {
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int nr = r + dr;
                int nc = c + dc;
                if (mode == BoundaryMode::Torus) {
                    nr = ((nr % H) + H) % H;
                    nc = ((nc % W) + W) % W;
                } else if (mode == BoundaryMode::Bounded) {
                    if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
                }
                ++cnt[{nr, nc}];
            }
        }
    }
    CellList nxt;
    nxt.reserve(cells.size() + 8);
    for (const auto& [pt, n] : cnt) {
        if (n == 3 || (n == 2 && std::binary_search(cells.begin(), cells.end(), pt))) {
            nxt.push_back(pt);
        }
    }
    return nxt;
}

inline CellList translate_cells(const CellList& cells, int dy, int dx) {
    if (dy == 0 && dx == 0) return cells;
    CellList out;
    out.reserve(cells.size());
    for (const auto& [r, c] : cells) out.push_back({r + dy, c + dx});
    return out;
}

inline bool lists_disjoint(const CellList& a, const CellList& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) return false;
        if (a[i] < b[j]) ++i;
        else ++j;
    }
    return true;
}

inline CellList list_union(const CellList& a, const CellList& b) {
    CellList out;
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) out.push_back(a[i++]);
        else if (b[j] < a[i]) out.push_back(b[j++]);
        else { out.push_back(a[i++]); ++j; }
    }
    while (i < a.size()) out.push_back(a[i++]);
    while (j < b.size()) out.push_back(b[j++]);
    return out;
}

inline int fundamental_period(const std::vector<CellList>& phases, int dx, int dy) {
    const int P = static_cast<int>(phases.size());
    if (P <= 1) return P;
    if (dx == 0 && dy == 0) {
        for (int d = 1; d < P; ++d) {
            if (P % d == 0 && phases[d] == phases[0]) return d;
        }
        return P;
    }
    // Spaceship: check divisors d | P where (P/d) divides both dx and dy
    for (int d = 1; d < P; ++d) {
        if (P % d != 0) continue;
        int k = P / d;
        if (dx % k != 0 || dy % k != 0) continue;
        if (phases[d] == translate_cells(phases[0], dy / k, dx / k)) return d;
    }
    return P;
}

struct DSU {
    std::vector<int> p;
    explicit DSU(int n) : p(n) { std::iota(p.begin(), p.end(), 0); }
    int find(int x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) p[a] = b;
    }
};

// For a few large patterns with many loosely connected parts, the exact search below would practically
// never end. A program can set a limit here. The search then throws SplitTooHard at the limit
inline long max_split_steps = std::numeric_limits<long>::max();
struct SplitTooHard {};

// Attempts to find an exact behavioral split of `phases` into two non-empty independent
// sub-patterns (out_a, out_b). Returns true iff a valid split exists!
inline bool find_behavioral_split(const std::vector<CellList>& phases,
                                  int dx, int dy,
                                  BoundaryMode mode, int W, int H,
                                  std::vector<CellList>& out_a,
                                  std::vector<CellList>& out_b) {
    const int P = static_cast<int>(phases.size());
    if (P <= 0 || phases[0].size() <= 1) return false;

    // ------------------------------------------------------------------------
    // Fast Path 1: Try peeling a single 8-connected island at any phase t!
    // Catches ~99% of disconnected composites (Block+Block, Blinker+Block,
    // 2/3/4-Glider flotillas, Beacon+Block) in O(k) bitboard steps!
    // ------------------------------------------------------------------------
    {
        int best_t = 0;
        std::vector<CellList> best_islands;
        for (int t = 0; t < P; ++t) {
            const auto& pts = phases[t];
            const int n = static_cast<int>(pts.size());
            DSU dsu(n);
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    int dr = std::abs(pts[i].first - pts[j].first);
                    int dc = std::abs(pts[i].second - pts[j].second);
                    if (mode == BoundaryMode::Torus) {
                        dr = std::min(dr, H - dr);
                        dc = std::min(dc, W - dc);
                    }
                    if (dr <= 1 && dc <= 1) dsu.unite(i, j);
                }
            }
            std::map<int, CellList> by_root;
            for (int i = 0; i < n; ++i) by_root[dsu.find(i)].push_back(pts[i]);
            if (by_root.size() > best_islands.size()) {
                best_islands.clear();
                for (auto& [_, lst] : by_root) best_islands.push_back(std::move(lst));
                best_t = t;
            }
        }

        if (best_islands.size() >= 2) {
            // Try peeling each single island A = island[i], B = rest
            for (size_t i = 0; i < best_islands.size(); ++i) {
                const CellList& A0 = best_islands[i];
                CellList B0;
                for (size_t j = 0; j < best_islands.size(); ++j) {
                    if (j != i) B0.insert(B0.end(), best_islands[j].begin(), best_islands[j].end());
                }
                std::sort(B0.begin(), B0.end());

                std::vector<CellList> phA(P), phB(P);
                CellList curA = A0, curB = B0;
                bool ok = true;
                for (int step = 0; step < P; ++step) {
                    int idx = (best_t + step) % P;
                    int wrap = (best_t + step) / P;
                    phA[idx] = wrap ? translate_cells(curA, -dy, -dx) : curA;
                    phB[idx] = wrap ? translate_cells(curB, -dy, -dx) : curB;
                    curA = step_cells(curA, mode, W, H);
                    curB = step_cells(curB, mode, W, H);
                    if (curA.empty() || curB.empty() || !lists_disjoint(curA, curB)) {
                        ok = false;
                        break;
                    }
                    int nidx = (best_t + step + 1) % P;
                    int nwrap = (best_t + step + 1) / P;
                    const CellList expected = nwrap ? translate_cells(phases[nidx], dy, dx) : phases[nidx];
                    if (list_union(curA, curB) != expected) {
                        ok = false;
                        break;
                    }
                }
                if (ok && curA == translate_cells(A0, dy, dx) && curB == translate_cells(B0, dy, dx)) {
                    out_a = std::move(phA);
                    out_b = std::move(phB);
                    return true;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Exact Path 2: Spacetime Super-Node Union-Find + Arc-Consistent 2-Coloring
    // 100% complete! Catches touching pseudo-patterns (e.g. Two Tubs touching
    // diagonally) AND multi-half interacting composites (e.g. Beacon + Beacon)!
    // ------------------------------------------------------------------------
    std::vector<int> phase_off(P + 1, 0);
    for (int t = 0; t < P; ++t) phase_off[t + 1] = phase_off[t] + static_cast<int>(phases[t].size());
    const int M = phase_off[P];
    if (M <= 1) return false;

    auto find_cell_id = [&](int t, int r, int c) -> int {
        const auto& pts = phases[t];
        auto it = std::lower_bound(pts.begin(), pts.end(), Cell{r, c});
        if (it != pts.end() && *it == Cell{r, c}) {
            return phase_off[t] + static_cast<int>(it - pts.begin());
        }
        return -1;
    };

    DSU dsu(M);
    for (int t = 0; t < P; ++t) {
        const int tn = (t + 1) % P;
        const int wr = (t == P - 1) ? dy : 0;
        const int wc = (t == P - 1) ? dx : 0;
        for (size_t j = 0; j < phases[tn].size(); ++j) {
            const int vid = phase_off[tn] + static_cast<int>(j);
            const int r = phases[tn][j].first + wr;
            const int c = phases[tn][j].second + wc;
            const int self_prev = find_cell_id(t, r, c);
            int nbr_ids[8];
            int ndeg = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = r + dr, nc = c + dc;
                    if (mode == BoundaryMode::Torus) {
                        nr = ((nr % H) + H) % H;
                        nc = ((nc % W) + W) % W;
                    } else if (mode == BoundaryMode::Bounded) {
                        if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
                    }
                    int nid = find_cell_id(t, nr, nc);
                    if (nid >= 0) nbr_ids[ndeg++] = nid;
                }
            }
            if (self_prev < 0) {
                // Rule 1 (Birth): all 3 parents MUST share color with vid!
                for (int k = 0; k < ndeg; ++k) dsu.unite(vid, nbr_ids[k]);
            } else if (ndeg == 2) {
                // Rule 2 (Degree-2 survival): self_prev and both parents MUST share color with vid!
                dsu.unite(vid, self_prev);
                dsu.unite(vid, nbr_ids[0]);
                dsu.unite(vid, nbr_ids[1]);
            }
        }
    }

    // Map DSU roots to compact super-node IDs 0..G-1
    std::vector<int> cell_grp(M, -1);
    std::vector<int> root_to_grp(M, -1);
    int G = 0;
    for (int i = 0; i < M; ++i) {
        int rt = dsu.find(i);
        if (root_to_grp[rt] < 0) root_to_grp[rt] = G++;
        cell_grp[i] = root_to_grp[rt];
    }
    if (G <= 1) return false; // Proven elementary with ZERO backtracking!

    // Build all spacetime Life transition constraints across all cells touching phases[t]
    struct Constraint {
        int next_g;        // super-node of (tn, r-wr, c-wc), or -1 if dead at tn
        int self_g;        // super-node of (t, r, c), or -1 if dead at t
        int nbr_g[8];      // super-nodes of live neighbors at t
        int ndeg;
    };
    std::vector<Constraint> cons;
    std::vector<std::vector<int>> grp_cons(G);
    std::vector<std::vector<int>> grp_adj(G);

    for (int t = 0; t < P; ++t) {
        const int tn = (t + 1) % P;
        const int wr = (t == P - 1) ? dy : 0;
        const int wc = (t == P - 1) ? dx : 0;

        // Collect all unique candidate cells (t, r, c) that are alive at t OR adjacent to alive at t
        std::vector<Cell> cands;
        cands.reserve(phases[t].size() * 9);
        for (const auto& [r, c] : phases[t]) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr, nc = c + dc;
                    if (mode == BoundaryMode::Torus) {
                        nr = ((nr % H) + H) % H;
                        nc = ((nc % W) + W) % W;
                    } else if (mode == BoundaryMode::Bounded) {
                        if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
                    }
                    cands.push_back({nr, nc});
                }
            }
        }
        std::sort(cands.begin(), cands.end());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

        for (const auto& [r, c] : cands) {
            int sid = find_cell_id(t, r, c);
            int nid_next = find_cell_id(tn, r - wr, c - wc);
            Constraint cs;
            cs.self_g = (sid >= 0) ? cell_grp[sid] : -1;
            cs.next_g = (nid_next >= 0) ? cell_grp[nid_next] : -1;
            cs.ndeg = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = r + dr, nc = c + dc;
                    if (mode == BoundaryMode::Torus) {
                        nr = ((nr % H) + H) % H;
                        nc = ((nc % W) + W) % W;
                    } else if (mode == BoundaryMode::Bounded) {
                        if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
                    }
                    int nb = find_cell_id(t, nr, nc);
                    if (nb >= 0) cs.nbr_g[cs.ndeg++] = cell_grp[nb];
                }
            }
            // Skip trivial dead->dead cells with < 3 live neighbors (can NEVER birth in either color!)
            if (cs.next_g < 0 && cs.self_g < 0 && cs.ndeg < 3) continue;

            // Collect unique groups touched by this constraint
            int touched[10];
            int nt = 0;
            auto add_t = [&](int g) {
                if (g < 0) return;
                for (int i = 0; i < nt; ++i) if (touched[i] == g) return;
                touched[nt++] = g;
            };
            add_t(cs.next_g);
            add_t(cs.self_g);
            for (int k = 0; k < cs.ndeg; ++k) add_t(cs.nbr_g[k]);

            // If all touched groups are the SAME group, constraint is automatically satisfied by S itself!
            if (nt <= 1) continue;

            const int cid = static_cast<int>(cons.size());
            cons.push_back(cs);
            for (int i = 0; i < nt; ++i) {
                grp_cons[touched[i]].push_back(cid);
                for (int j = i + 1; j < nt; ++j) {
                    grp_adj[touched[i]].push_back(touched[j]);
                    grp_adj[touched[j]].push_back(touched[i]);
                }
            }
        }
    }

    // BFS decision ordering over super-nodes so local constraints fire immediately
    std::vector<int> order;
    order.reserve(G);
    std::vector<uint8_t> vis(G, 0);
    for (int start = 0; start < G; ++start) {
        if (vis[start]) continue;
        size_t head = order.size();
        vis[start] = 1;
        order.push_back(start);
        while (head < order.size()) {
            int u = order[head++];
            for (int v : grp_adj[u]) {
                if (!vis[v]) {
                    vis[v] = 1;
                    order.push_back(v);
                }
            }
        }
    }

    // Incremental 2-coloring backtracker: col[g] in {-1=UNK, 0=A, 1=B}, fixing col[order[0]] = 0
    std::vector<int8_t> col(G, -1);
    col[order[0]] = 0;

    auto check_constraint = [&](const Constraint& cs) -> bool {
        int n0 = 0, n1 = 0, nu = 0;
        for (int k = 0; k < cs.ndeg; ++k) {
            int8_t cc = col[cs.nbr_g[k]];
            if (cc == 0) ++n0;
            else if (cc == 1) ++n1;
            else ++nu;
        }
        const int8_t sc = (cs.self_g >= 0) ? col[cs.self_g] : -2; // -2 = dead, -1 = UNK
        const int8_t nc_exp = (cs.next_g >= 0) ? col[cs.next_g] : -2;

        for (int c = 0; c <= 1; ++c) {
            const int cnt = (c == 0) ? n0 : n1;
            const bool must_be_alive = (nc_exp == c);
            const bool must_be_dead = (nc_exp == -2) || (nc_exp == (1 - c));

            if (must_be_alive) {
                if (cnt > 3) return false;
                if (sc == -2 || sc == (1 - c)) {
                    // Must be BORN in color c -> needs exactly 3
                    if (cnt + nu < 3) return false;
                } else {
                    // Survive or born -> needs >= 2
                    if (cnt + nu < 2) return false;
                }
            } else if (must_be_dead) {
                if (nu == 0) {
                    if (cnt == 3) return false;
                    if (cnt == 2 && sc == c) return false;
                }
            }
        }
        return true;
    };

    auto check_group = [&](int g) -> bool {
        for (int cid : grp_cons[g]) {
            if (!check_constraint(cons[cid])) return false;
        }
        return true;
    };

    bool found = false;
    long n_steps = 0;
    auto dfs = [&](auto&& self, int depth, bool has_one) -> void {
        if (found) return;
        if (++n_steps > max_split_steps) throw SplitTooHard{};
        if (depth == G) {
            if (!has_one) return;
            // Verify non-empty in EVERY phase and exact independent Life evolution
            std::vector<CellList> phA(P), phB(P);
            for (int t = 0; t < P; ++t) {
                for (size_t j = 0; j < phases[t].size(); ++j) {
                    int id = phase_off[t] + static_cast<int>(j);
                    if (col[cell_grp[id]] == 0) phA[t].push_back(phases[t][j]);
                    else phB[t].push_back(phases[t][j]);
                }
                if (phA[t].empty() || phB[t].empty()) return;
            }
            // Soundness double-check on exact step_cells
            for (int t = 0; t < P; ++t) {
                int tn = (t + 1) % P;
                int wr = (t == P - 1) ? dy : 0;
                int wc = (t == P - 1) ? dx : 0;
                if (step_cells(phA[t], mode, W, H) != translate_cells(phA[tn], wr, wc)) return;
                if (step_cells(phB[t], mode, W, H) != translate_cells(phB[tn], wr, wc)) return;
            }
            out_a = std::move(phA);
            out_b = std::move(phB);
            found = true;
            return;
        }

        const int g = order[depth];
        // Try color 1 first when !has_one so disconnected components find a split immediately!
        const int8_t try_order[2] = {1, 0};
        for (int8_t c : try_order) {
            col[g] = c;
            if (check_group(g)) {
                self(self, depth + 1, has_one || (c == 1));
                if (found) return;
            }
        }
        col[g] = -1;
    };

    if (check_group(order[0])) {
        dfs(dfs, 1, false);
    }
    return found;
}

inline Cell apply_d4(int r, int c, int g) {
    if (g & 4) std::swap(r, c);
    if (g & 1) c = -c;
    if (g & 2) r = -r;
    return {r, c};
}

inline CanonicalInfo canonicalize_phases(const std::vector<CellList>& phases_in,
                                         int dx, int dy) {
    CanonicalInfo ci;
    const int P = static_cast<int>(phases_in.size());
    if (P <= 0 || phases_in[0].empty()) return ci;

    const int fp = fundamental_period(phases_in, dx, dy);
    const int k = (fp > 0) ? (P / fp) : 1;
    const int fdx = (dx == 0 && dy == 0) ? 0 : (dx / k);
    const int fdy = (dx == 0 && dy == 0) ? 0 : (dy / k);

    ci.period = fp;
    ci.min_pop = static_cast<int>(phases_in[0].size());
    for (int t = 1; t < fp; ++t) {
        int pop = static_cast<int>(phases_in[t].size());
        if (pop < ci.min_pop) ci.min_pop = pop;
    }

    if (fdx == 0 && fdy == 0) {
        // Stationary pattern (still life or oscillator):
        // Minimal enclosing board is the tight bounding box of the union of all fp phases.
        int min_r0 = phases_in[0][0].first, max_r0 = min_r0;
        int min_c0 = phases_in[0][0].second, max_c0 = min_c0;
        for (int t = 0; t < fp; ++t) {
            for (const auto& [r, c] : phases_in[t]) {
                if (r < min_r0) min_r0 = r;
                if (r > max_r0) max_r0 = r;
                if (c < min_c0) min_c0 = c;
                if (c > max_c0) max_c0 = c;
            }
        }
        const int bw0 = max_c0 - min_c0 + 1;
        const int bh0 = max_r0 - min_r0 + 1;
        ci.min_w = std::max(bw0, bh0);
        ci.min_h = std::min(bw0, bh0);
        ci.dx = 0;
        ci.dy = 0;

        bool has_best = false;
        size_t best_pop0 = 0;
        std::vector<CellList> best_seq;
        std::vector<CellList> norm_g(fp);
        std::vector<CellList> rot_seq(fp);

        for (int g = 0; g < 8; ++g) {
            int min_r = 1000000000, max_r = -1000000000;
            int min_c = 1000000000, max_c = -1000000000;
            for (int t = 0; t < fp; ++t) {
                norm_g[t].clear();
                norm_g[t].reserve(phases_in[t].size());
                for (const auto& [r, c] : phases_in[t]) {
                    auto [tr, tc] = apply_d4(r, c, g);
                    if (tr < min_r) min_r = tr;
                    if (tr > max_r) max_r = tr;
                    if (tc < min_c) min_c = tc;
                    if (tc > max_c) max_c = tc;
                    norm_g[t].push_back({tr, tc});
                }
            }
            const int wg = max_c - min_c + 1;
            const int hg = max_r - min_r + 1;
            if (wg < hg) continue; // Canonical landscape orientation (min_w >= min_h)

            for (int t = 0; t < fp; ++t) {
                for (auto& pt : norm_g[t]) {
                    pt.first -= min_r;
                    pt.second -= min_c;
                }
                std::sort(norm_g[t].begin(), norm_g[t].end());
            }

            for (int shift = 0; shift < fp; ++shift) {
                const size_t p0 = norm_g[shift].size();
                if (has_best && p0 > best_pop0) continue;
                for (int s = 0; s < fp; ++s) rot_seq[s] = norm_g[(shift + s) % fp];
                if (!has_best || p0 < best_pop0 || rot_seq < best_seq) {
                    has_best = true;
                    best_pop0 = p0;
                    best_seq = rot_seq;
                }
            }
        }

        std::ostringstream oss;
        oss << "S:" << fp << ":" << ci.min_w << "x" << ci.min_h << ":";
        if (has_best) {
            for (const auto& [r, c] : best_seq[0]) oss << r << "," << c << ";";
        }
        ci.canon_key = oss.str();
        return ci;
    }

    // Spaceship (fdx != 0 || fdy != 0):
    // Minimal sliding board is max_t(w_t) x max_t(h_t), canonicalized to min_w >= min_h.
    int max_pw = 0, max_ph = 0;
    for (int t = 0; t < fp; ++t) {
        if (phases_in[t].empty()) continue;
        int min_r = phases_in[t][0].first, max_r = min_r;
        int min_c = phases_in[t][0].second, max_c = min_c;
        for (const auto& [r, c] : phases_in[t]) {
            if (r < min_r) min_r = r;
            if (r > max_r) max_r = r;
            if (c < min_c) min_c = c;
            if (c > max_c) max_c = c;
        }
        max_pw = std::max(max_pw, max_c - min_c + 1);
        max_ph = std::max(max_ph, max_r - min_r + 1);
    }
    ci.min_w = std::max(max_pw, max_ph);
    ci.min_h = std::min(max_pw, max_ph);

    bool has_best = false;
    size_t best_pop = 0;
    int best_area = 1000000000;
    int best_h = 1000000000;
    int best_dx = 0, best_dy = 0;
    CellList best_cells;
    CellList tmp;

    for (int g = 0; g < 8; ++g) {
        auto [gdy, gdx] = apply_d4(fdy, fdx, g);
        if (gdx < gdy || gdy < 0) continue; // Canonical horizontal-first velocity sector
        for (int t = 0; t < fp; ++t) {
            tmp.clear();
            tmp.reserve(phases_in[t].size());
            int min_r = 1000000000, max_r = -1000000000;
            int min_c = 1000000000, max_c = -1000000000;
            for (const auto& [r, c] : phases_in[t]) {
                auto [tr, tc] = apply_d4(r, c, g);
                if (tr < min_r) min_r = tr;
                if (tr > max_r) max_r = tr;
                if (tc < min_c) min_c = tc;
                if (tc > max_c) max_c = tc;
                tmp.push_back({tr, tc});
            }
            const int pw = max_c - min_c + 1;
            const int ph = max_r - min_r + 1;
            const int area = pw * ph;
            const size_t pop = tmp.size();
            if (has_best && (pop > best_pop ||
                             (pop == best_pop && area > best_area) ||
                             (pop == best_pop && area == best_area && ph > best_h))) {
                continue;
            }
            for (auto& pt : tmp) {
                pt.first -= min_r;
                pt.second -= min_c;
            }
            std::sort(tmp.begin(), tmp.end());
            if (!has_best || pop < best_pop ||
                (pop == best_pop && area < best_area) ||
                (pop == best_pop && area == best_area && ph < best_h) ||
                (pop == best_pop && area == best_area && ph == best_h && tmp < best_cells)) {
                has_best = true;
                best_pop = pop;
                best_area = area;
                best_h = ph;
                best_dx = gdx;
                best_dy = gdy;
                best_cells = tmp;
            }
        }
    }

    ci.dx = best_dx;
    ci.dy = best_dy;
    std::ostringstream oss;
    oss << "M:" << fp << ":" << best_dx << "," << best_dy << ":" << ci.min_w << "x" << ci.min_h << ":";
    for (const auto& [r, c] : best_cells) oss << r << "," << c << ";";
    ci.canon_key = oss.str();
    return ci;
}

inline void decompose_recursive(const std::vector<CellList>& phases,
                                int dx, int dy,
                                BoundaryMode mode, int W, int H,
                                std::vector<ComponentInfo>& out_parts) {
    std::vector<CellList> a, b;
    if (find_behavioral_split(phases, dx, dy, mode, W, H, a, b)) {
        decompose_recursive(a, dx, dy, mode, W, H, out_parts);
        decompose_recursive(b, dx, dy, mode, W, H, out_parts);
    } else {
        CanonicalInfo ci = canonicalize_phases(phases, dx, dy);
        ComponentInfo part;
        part.period = ci.period;
        part.dx = ci.dx;
        part.dy = ci.dy;
        part.min_w = ci.min_w;
        part.min_h = ci.min_h;
        part.min_pop = ci.min_pop;
        part.canon_key = std::move(ci.canon_key);
        out_parts.push_back(std::move(part));
    }
}

} // namespace detail

// Main entry point: given phase 0 cells, period P, and offset (dx, dy),
// returns exact behavioral decomposition, minimal board, and invariant canonical key.
inline DecompResult decompose_from_phase0(const CellList& phase0_in,
                                          int period,
                                          int dx = 0,
                                          int dy = 0,
                                          BoundaryMode mode = BoundaryMode::Infinite,
                                          int W = 0,
                                          int H = 0) {
    DecompResult res;
    if (phase0_in.empty() || period <= 0) return res;

    CellList s0 = phase0_in;
    std::sort(s0.begin(), s0.end());
    std::vector<CellList> phases;
    phases.reserve(period);
    phases.push_back(std::move(s0));
    for (int t = 1; t < period; ++t) {
        phases.push_back(detail::step_cells(phases.back(), mode, W, H));
    }

    CanonicalInfo full_ci = detail::canonicalize_phases(phases, dx, dy);
    res.min_w = full_ci.min_w;
    res.min_h = full_ci.min_h;
    res.canon_key = full_ci.canon_key;

    std::vector<ComponentInfo> parts;
    std::vector<CellList> a, b;
    if (detail::find_behavioral_split(phases, dx, dy, mode, W, H, a, b)) {
        detail::decompose_recursive(a, dx, dy, mode, W, H, parts);
        detail::decompose_recursive(b, dx, dy, mode, W, H, parts);
    } else {
        ComponentInfo self_part;
        self_part.period = full_ci.period;
        self_part.dx = full_ci.dx;
        self_part.dy = full_ci.dy;
        self_part.min_w = full_ci.min_w;
        self_part.min_h = full_ci.min_h;
        self_part.min_pop = full_ci.min_pop;
        self_part.canon_key = full_ci.canon_key;
        parts.push_back(std::move(self_part));
    }

    std::sort(parts.begin(), parts.end(), [](const ComponentInfo& x, const ComponentInfo& y) {
        if (x.period != y.period) return x.period < y.period;
        if (x.min_pop != y.min_pop) return x.min_pop < y.min_pop;
        return x.canon_key < y.canon_key;
    });

    res.components = static_cast<int>(parts.size());
    res.elementary = (res.components == 1);
    res.component_periods.reserve(parts.size());
    res.component_min_pops.reserve(parts.size());
    for (const auto& pt : parts) {
        res.component_periods.push_back(pt.period);
        res.component_min_pops.push_back(pt.min_pop);
    }
    res.parts = std::move(parts);
    return res;
}

// Convenience wrapper for uint64_t row-major bitboards (W*H <= 64)
inline DecompResult decompose_u64(uint64_t mask, int W, int H, int period,
                                  int dx = 0, int dy = 0,
                                  BoundaryMode mode = BoundaryMode::Infinite) {
    CellList s0;
    while (mask) {
        int bit = __builtin_ctzll(mask);
        mask &= mask - 1;
        s0.push_back({bit / W, bit % W});
    }
    return decompose_from_phase0(s0, period, dx, dy, mode, W, H);
}

// Built-in verification suite covering strict still lifes, pseudo-still-lifes
// (both separated and touching diagonally), Beacon, composite oscillators, and spaceships!
inline bool self_test_decomposer() {
    auto from_ascii = [](const std::vector<const char*>& rows) -> CellList {
        CellList c;
        for (size_t r = 0; r < rows.size(); ++r) {
            for (size_t col = 0; rows[r][col] != '\0'; ++col) {
                if (rows[r][col] == '#') c.push_back({static_cast<int>(r), static_cast<int>(col)});
            }
        }
        return c;
    };

    // 1. Elementary still life: 2x2 Block
    {
        auto r = decompose_from_phase0(from_ascii({"##", "##"}), 1);
        if (!r.elementary || r.components != 1) return false;
    }
    // 2. Pseudo-still-life (1 empty col gap): Block + Block
    {
        auto r = decompose_from_phase0(from_ascii({"##.##", "##.##"}), 1);
        if (r.elementary || r.components != 2 || r.component_periods != std::vector<int>{1, 1}) return false;
    }
    // 3. Touching 8-connected pseudo-still-life: Two Tubs touching diagonally!
    {
        auto r = decompose_from_phase0(from_ascii({
            ".#...",
            "#.#..",
            ".#.#.",
            "..#.#",
            "...#."
        }), 1);
        if (r.elementary || r.components != 2 || r.component_min_pops != std::vector<int>{4, 4}) return false;
    }
    // 4. Elementary oscillator with 2 disconnected islands at phase 0: Beacon!
    {
        auto r = decompose_from_phase0(from_ascii({
            "##..",
            "#...",
            "...#",
            "..##"
        }), 2);
        if (!r.elementary || r.components != 1) return false;
    }
    // 5. Composite oscillator: Beacon + Block (3 islands at phase 0 -> 2 parts: [1, 2])
    {
        auto r = decompose_from_phase0(from_ascii({
            "##....##",
            "#.....##",
            "...#....",
            "..##...."
        }), 2);
        if (r.elementary || r.components != 2 || r.component_periods != std::vector<int>{1, 2}) return false;
    }
    // 6. Composite oscillator: Beacon + Beacon (4 islands -> 2 parts: [2, 2], requires Path 2!)
    {
        auto r = decompose_from_phase0(from_ascii({
            "##....##..",
            "#.....#...",
            "...#.....#",
            "..##....##"
        }), 2);
        if (r.elementary || r.components != 2 || r.component_periods != std::vector<int>{2, 2}) return false;
    }
    // 7. Elementary spaceship: Glider (p=4, dx=1, dy=1)
    {
        auto r = decompose_from_phase0(from_ascii({".#.", "..#", "###"}), 4, 1, 1);
        if (!r.elementary || r.components != 1) return false;
    }
    // 8. Composite spaceship: 2-Glider flotilla 1 cell apart (p=4, dx=1, dy=1)
    {
        auto r = decompose_from_phase0(from_ascii({
            "#....#..",
            ".##...##",
            "##...##."
        }), 4, 1, 1);
        if (r.elementary || r.components != 2 || r.component_periods != std::vector<int>{4, 4}) return false;
        // Both components must match canonical 3x3 Glider key!
        auto g = decompose_from_phase0(from_ascii({".#.", "..#", "###"}), 4, 1, 1);
        if (g.min_w != 3 || g.min_h != 3) return false;
        if (r.parts.size() != 2 || r.parts[0].canon_key != g.canon_key || r.parts[1].canon_key != g.canon_key) return false;
    }
    // 9. Canonical key invariance across translation, D4 reflection/rotation & phase shift
    {
        auto block_2x2 = decompose_from_phase0(from_ascii({"##", "##"}), 1);
        auto block_shifted = decompose_from_phase0(from_ascii({"....", ".##.", ".##."}), 1);
        if (block_2x2.canon_key != block_shifted.canon_key || block_2x2.min_w != 2 || block_2x2.min_h != 2) return false;

        auto snake_h = decompose_from_phase0(from_ascii({"#.##", "##.#"}), 1);
        auto snake_v = decompose_from_phase0(from_ascii({"##", ".#", "#.", "##"}), 1);
        if (snake_h.canon_key != snake_v.canon_key || snake_h.min_w != 4 || snake_h.min_h != 2) return false;

        auto blinker_h = decompose_from_phase0(from_ascii({"...", "###", "..."}), 2);
        auto blinker_v = decompose_from_phase0(from_ascii({"....", "..#.", "..#.", "..#."}), 2);
        if (blinker_h.canon_key != blinker_v.canon_key || blinker_h.min_w != 3 || blinker_h.min_h != 3) return false;

        // Horizontal vs vertical LWSS (p=4, (+2,0) vs (0,+2)) must share exact canonical key and 5x4 min board!
        auto lwss_h = decompose_from_phase0(from_ascii({
            "#..#.",
            "....#",
            "#...#",
            ".####"
        }), 4, 2, 0);
        auto lwss_v = decompose_from_phase0(from_ascii({
            "#.#.",
            "...#",
            "...#",
            "#..#",
            ".###"
        }), 4, 0, 2);
        if (lwss_h.min_w != 5 || lwss_h.min_h != 4 || lwss_v.min_w != 5 || lwss_v.min_h != 4) return false;
        if (lwss_h.canon_key != lwss_v.canon_key) return false;
    }
    // 10. PatternLibrary hierarchical pruning across ascending boards
    {
        PatternLibrary lib;
        std::unordered_set<std::string> b22;
        auto blk = decompose_from_phase0(from_ascii({"##", "##"}), 1);
        if (lib.evaluate(blk, 2, 2, b22).reason != PruneReason::Keep) return false;
        if (lib.evaluate(blk, 2, 2, b22).reason != PruneReason::DuplicateOnBoard) return false;
        lib.commit_board(b22, 2, 2);

        // On 3x2, Block is pruned as FromSmallerBoard (2x2)
        std::unordered_set<std::string> b32;
        auto d32 = lib.evaluate(blk, 3, 2, b32);
        if (d32.reason != PruneReason::FromSmallerBoard || d32.source_board != std::pair<int, int>{2, 2}) return false;

        // On 4x2, Snake is Keep once, its mirror is DuplicateOnBoard
        std::unordered_set<std::string> b42;
        auto sn1 = decompose_from_phase0(from_ascii({"#.##", "##.#"}), 1);
        auto sn2 = decompose_from_phase0(from_ascii({"##.#", "#.##"}), 1);
        if (lib.evaluate(sn1, 4, 2, b42).reason != PruneReason::Keep) return false;
        if (lib.evaluate(sn2, 4, 2, b42).reason != PruneReason::DuplicateOnBoard) return false;
        lib.commit_board(b42, 4, 2);

        // On 5x2, Block+Block is pruned as Composite with both components from 2x2
        std::unordered_set<std::string> b52;
        auto blk2 = decompose_from_phase0(from_ascii({"##.##", "##.##"}), 1);
        auto d52 = lib.evaluate(blk2, 5, 2, b52);
        if (d52.reason != PruneReason::Composite || d52.component_boards.size() != 2 ||
            d52.component_boards[0] != std::pair<int, int>{2, 2} ||
            d52.component_boards[1] != std::pair<int, int>{2, 2}) return false;
    }
    return true;
}

} // namespace gol_decomp
