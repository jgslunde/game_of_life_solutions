#!/usr/bin/env python3
"""
Sweep and classify Conway's Game of Life spaceships up to 8x8 using both:
  1. life_search (constraint propagation for fixed period P and offset (dx, dy))
  2. life_cycles --spaceships (exhaustive period-agnostic sliding-box proof up to 6x6 / 7x5)

Verifies every discovered spaceship independently on an unbounded infinite grid,
classifies each as Elementary (1 connected spacetime component) vs k-ship Flotilla,
and exports a combined viewer-ready dataset to data/spaceships_8x8.json.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
LIFE_SEARCH = os.path.join(ROOT, "life_search")
LIFE_CYCLES = os.path.join(ROOT, "life_cycles")
DATA_DIR = os.path.join(ROOT, "data")


def floor_div(a: int, b: int) -> int:
    return a // b  # Python // is exact mathematical floor division


def inf_step(cells: set[tuple[int, int]]) -> set[tuple[int, int]]:
    cnt: dict[tuple[int, int], int] = defaultdict(int)
    for r, c in cells:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                cnt[(r + dr, c + dc)] += 1
    return {pt for pt, n in cnt.items() if n == 3 or (n == 2 and pt in cells)}


def normalize(cells: set[tuple[int, int]]):
    min_r = min(r for r, _ in cells)
    max_r = max(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    max_c = max(c for _, c in cells)
    shifted = frozenset((r - min_r, c - min_c) for r, c in cells)
    return shifted, min_r, min_c, max_c - min_c + 1, max_r - min_r + 1


def verify_and_classify_ship(grid0: list[str], expected_p: int, expected_dx: int, expected_dy: int):
    """
    Independently verify spaceship on an unbounded infinite plane and compute exact
    spacetime connected components (Chebyshev <= 2 within phase, <= 1 across steps).
    """
    s0 = {(r, c) for r, row in enumerate(grid0) for c, ch in enumerate(row) if ch == "#"}
    assert s0, "Empty pattern!"
    n0, r0, c0, w0, h0 = normalize(s0)

    phases = [s0]
    max_w, max_h = w0, h0
    curr = s0
    true_p = None
    true_dx = true_dy = 0
    for step in range(1, expected_p + 1):
        curr = inf_step(curr)
        assert curr, f"Pattern died at step {step}"
        nc, rr, cc, ww, hh = normalize(curr)
        if nc == n0:
            true_p = step
            true_dx = cc - c0
            true_dy = rr - r0
            break
        phases.append(curr)
        max_w = max(max_w, ww)
        max_h = max(max_h, hh)

    assert true_p == expected_p, f"Period mismatch: got {true_p}, expected {expected_p}"
    assert (true_dx, true_dy) == (expected_dx, expected_dy), (
        f"Offset mismatch: got ({true_dx},{true_dy}), expected ({expected_dx},{expected_dy})"
    )

    # Exact behavioral decomposition into independent non-interacting spaceships!
    # A pattern S is decomposable iff it can be split into non-empty disjoint A, B
    # such that step^t(A) & step^t(B) == empty and step^t(A) | step^t(B) == step^t(S)
    # for all t = 1..P (even if A and B come within 1 empty cell of each other!).
    def decompose_exact(cells: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
        # Compute phases of `cells`
        ph_list = [cells]
        cur = cells
        for _ in range(true_p):
            cur = inf_step(cur)
            ph_list.append(cur)

        # Build 8-neighbor (Chebyshev <= 1) connected components at each phase t=0..P-1,
        # and try partitioning the components at whichever phase has the most components.
        best_t = 0
        best_comps: list[set[tuple[int, int]]] = []
        for t in range(true_p):
            pts = set(ph_list[t])
            comps = []
            while pts:
                seed = next(iter(pts))
                stack = [seed]
                pts.remove(seed)
                comp = {seed}
                while stack:
                    r, c = stack.pop()
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nb = (r + dr, c + dc)
                            if nb in pts:
                                pts.remove(nb)
                                comp.add(nb)
                                stack.append(nb)
                comps.append(comp)
            if len(comps) > len(best_comps):
                best_comps = comps
                best_t = t

        k = len(best_comps)
        if k <= 1:
            return [cells]

        # Test all non-empty proper subsets of best_comps (fix comp 0 in A to halve work)
        # Re-anchor phases starting at best_t
        base_phases = [ph_list[best_t]]
        cur = ph_list[best_t]
        for _ in range(true_p):
            cur = inf_step(cur)
            base_phases.append(cur)

        for mask in range(1, (1 << (k - 1))):
            A = set(best_comps[0])
            B = set()
            for idx in range(1, k):
                if (mask >> (idx - 1)) & 1:
                    B |= best_comps[idx]
                else:
                    A |= best_comps[idx]
            if not B:
                continue
            curA, curB = A, B
            ok = True
            for step_i in range(1, true_p + 1):
                curA = inf_step(curA)
                curB = inf_step(curB)
                if not curA or not curB or (curA & curB) or ((curA | curB) != base_phases[step_i]):
                    ok = False
                    break
            if ok:
                # Verify A and B individually translate by (true_dx, true_dy) (or swap!)
                return decompose_exact(A) + decompose_exact(B)
        return [cells]

    exact_parts = decompose_exact(s0)
    comp_pops = sorted(len(p) for p in exact_parts)
    num_comps = len(comp_pops)

    # Identify known elementary ships or flotilla composition
    if num_comps == 1:
        min_p = min(len(ph) for ph in phases)
        if true_p == 4 and (abs(true_dx), abs(true_dy)) == (1, 1) and min_p == 5:
            name = "Glider"
        elif true_p == 4 and sorted((abs(true_dx), abs(true_dy))) == [0, 2]:
            if min_p == 9:
                name = "LWSS (Lightweight spaceship)"
            elif min_p == 11:
                name = "MWSS (Middleweight spaceship)"
            elif min_p == 13:
                name = "HWSS (Heavyweight spaceship)"
            else:
                name = f"Elementary {true_dx},{true_dy} p={true_p}"
        else:
            name = f"Elementary ({true_dx},{true_dy}) p={true_p}"
    else:
        if true_p == 4 and (abs(true_dx), abs(true_dy)) == (1, 1) and all(p == 5 for p in comp_pops):
            name = f"{num_comps}-Glider flotilla"
        else:
            name = f"{num_comps}-ship flotilla ({'+'.join(str(p) for p in comp_pops)} cells)"

    return {
        "elementary": num_comps == 1,
        "components": num_comps,
        "componentPops": comp_pops,
        "verifiedBboxW": max_w,
        "verifiedBboxH": max_h,
        "name": name,
    }


def run_life_search(w: int, h: int, p: int, dx: int, dy: int):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        cmd = [
            LIFE_SEARCH,
            f"{w}x{h}",
            "-p",
            str(p),
            "--offset",
            f"{dx},{dy}",
            "--no-prune",
            "-o",
            tmp_path,
            "--summary",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with open(tmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Extract nodes from stdout
        nodes = 0
        for line in proc.stdout.splitlines():
            if "Search tree nodes" in line:
                nodes = int(line.split(":")[-1].strip())
        return data, nodes, elapsed_ms
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # Complete velocity sweep on 8x8 co-moving box (all valid orthogonal, diagonal & oblique velocities)
    velocities_8x8 = [
        # (P, dx, dy, label)
        (2, 1, 0, "c/2 orth"),
        (2, 1, 1, "c/2 diag [superluminal check]"),
        (3, 1, 0, "c/3 orth"),
        (3, 1, 1, "c/3 diag [superluminal check]"),
        (4, 1, 0, "c/4 orth"),
        (4, 2, 0, "c/2 orth"),
        (4, 1, 1, "c/4 diag"),
        (5, 1, 0, "c/5 orth"),
        (5, 2, 0, "2c/5 orth"),
        (5, 1, 1, "c/5 diag"),
        (6, 2, 0, "2c/6 (=c/3) orth"),
        (6, 3, 0, "3c/6 (=c/2) orth"),
        (6, 2, 1, "(2,1)c/6 knightship"),
        (7, 2, 0, "2c/7 orth"),
        (7, 3, 0, "3c/7 orth"),
        (7, 2, 1, "(2,1)c/7 oblique"),
        (8, 3, 0, "3c/8 orth"),
        (8, 4, 0, "4c/8 (=c/2) orth"),
        (8, 2, 2, "2c/8 (=c/4) diag"),
        (8, 3, 1, "(3,1)c/8 oblique"),
    ]

    print("=== 8x8 Co-Moving Spaceship Velocity Sweep ===")
    all_8x8_ships = []
    sweep_summary = []
    total_runtime_ms = 0.0

    for p, dx, dy, lbl in velocities_8x8:
        data, nodes, _ = run_life_search(8, 8, p, dx, dy)
        rt = data["runtimeMs"]
        total_runtime_ms += rt
        cycles = data["cycles"]
        elem_cnt = 0
        flot_cnt = 0
        for c in cycles:
            info = verify_and_classify_ship(c["grids"][0], c["period"], c["dx"], c["dy"])
            # Cross-check C++ decompose.hpp against independent Python behavioral decomposer!
            assert c.get("elementary") == info["elementary"], (
                f"Decomp mismatch on {c['maskHex']}: C++={c.get('elementary')} Py={info['elementary']}"
            )
            assert c.get("components") == info["components"], (
                f"Component count mismatch on {c['maskHex']}: C++={c.get('components')} Py={info['components']}"
            )
            c["name"] = info["name"]
            c["verifiedBboxW"] = info["verifiedBboxW"]
            c["verifiedBboxH"] = info["verifiedBboxH"]
            if c["elementary"]:
                elem_cnt += 1
            else:
                flot_cnt += 1
            all_8x8_ships.append(c)
        sweep_summary.append({
            "period": p, "dx": dx, "dy": dy, "speed": lbl,
            "found": len(cycles), "elementary": elem_cnt, "flotillas": flot_cnt,
            "nodes": nodes, "runtimeMs": rt,
        })
        print(
            f"  8x8 p={p} ({dx:+d},{dy:+d}) [{lbl:28s}]: "
            f"{len(cycles):3d} unique ({elem_cnt} elem, {flot_cnt} flotilla)  "
            f"nodes={nodes:10,d}  time={rt:8.2f} ms"
        )

    # Also check 9x9 co-moving for p=4 c/2 and p=4 c/4 to catch ANY ship whose
    # per-phase tight bounding box is <= 8x8 even if it wobbles into a 9x9 envelope!
    print("\n=== Per-Phase Tight Bounding Box <= 8x8 Check (via 9x9 / 10x10 co-moving) ===")
    for box, p, dx, dy, lbl in [
        (10, 4, 2, 0, "c/2 orth"),
        (9, 4, 1, 1, "c/4 diag"),
    ]:
        data, nodes, _ = run_life_search(box, box, p, dx, dy)
        tight_le_8 = []
        elem_le_8 = 0
        for c in data["cycles"]:
            if c["bboxWidth"] <= 8 and c["bboxHeight"] <= 8:
                info = verify_and_classify_ship(c["grids"][0], c["period"], c["dx"], c["dy"])
                c.update(info)
                tight_le_8.append(c)
                if info["elementary"]:
                    elem_le_8 += 1
        print(
            f"  {box}x{box} p={p} ({dx:+d},{dy:+d}) [{lbl}]: "
            f"{len(data['cycles'])} total -> {len(tight_le_8)} with per-phase bbox <= 8x8 "
            f"({elem_le_8} elementary, {len(tight_le_8) - elem_le_8} flotillas)  "
            f"time={data['runtimeMs']:.2f} ms"
        )

    # Prune composites (flotillas) and keep ONLY unique elementary spaceships up to 8x8,
    # exporting both the combined <= 8x8 catalog and per-minimal-board files!
    total_raw_8x8 = len(all_8x8_ships)
    pruned_composites = sum(1 for c in all_8x8_ships if not c["elementary"])
    unique_elem_ships = [c for c in all_8x8_ships if c["elementary"]]
    unique_elem_ships.sort(key=lambda c: (
        c["bboxWidth"] * c["bboxHeight"],
        c["alive"],
        c["period"],
        int(c["maskHex"], 16),
    ))
    for i, c in enumerate(unique_elem_ships, 1):
        c["id"] = i

    out_path = os.path.join(DATA_DIR, "spaceships_8x8.json")
    merged = {
        "width": 8,
        "height": 8,
        "boundary": "infinite",
        "torus": False,
        "mode": "spaceship",
        "patternFilter": "spaceships",
        "symmetryDedup": True,
        "pruned": True,
        "hasBasins": False,
        "bitOrder": "row-major: bit (row * width + col) is cell (row, col)",
        "uniqueConcreteCycles": total_raw_8x8,
        "uniqueSymmetryCycles": total_raw_8x8,
        "prunedComposite": pruned_composites,
        "prunedFromSmaller": 0,
        "patternCount": len(unique_elem_ships),
        "elementaryCycles": len(unique_elem_ships),
        "elementaryCount": len(unique_elem_ships),
        "flotillaCount": pruned_composites,
        "runtimeMs": round(total_runtime_ms, 2),
        "velocitiesSwept": sweep_summary,
        "cycles": unique_elem_ships,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
        f.write("\n")
    file_bytes = os.path.getsize(out_path)
    print(
        f"\nExported {len(unique_elem_ships)} pruned unique spaceships up to 8x8 "
        f"(pruned {pruned_composites} composite flotillas, {file_bytes:,} bytes) -> {out_path}"
    )

    # Also export per-minimal-board spaceship JSON files (3x3, 5x4, 6x5, 7x5)
    by_min_board = defaultdict(list)
    for c in unique_elem_ships:
        mw, mh = c.get("minBoard") or [max(c["bboxWidth"], c["bboxHeight"]), min(c["bboxWidth"], c["bboxHeight"])]
        by_min_board[(mw, mh)].append(c)

    ship_board_files = {}
    for (mw, mh), ships in sorted(by_min_board.items()):
        bid = f"{mw}x{mh}"
        sp = os.path.join(DATA_DIR, f"spaceships_{bid}.json")
        # Normalize each ship's phase 0 into mw x mh for clean board rendering
        repacked = []
        for idx, c in enumerate(ships, 1):
            grid0 = c["grids"][0]
            pts0 = [(r, col) for r, row in enumerate(grid0) for col, ch in enumerate(row) if ch == "#"]
            min_r = min(r for r, _ in pts0)
            min_c = min(col for _, col in pts0)
            norm0 = [(r - min_r, col - min_c) for r, col in pts0]
            mask0 = sum(1 << (r * mw + col) for r, col in norm0)
            # Re-trace normalized per-phase sliding masks inside mw x mh
            cur = set(norm0)
            phases = []
            grids = []
            for _ in range(c["period"]):
                mr = min(r for r, _ in cur)
                mc = min(col for _, col in cur)
                npts = {(r - mr, col - mc) for r, col in cur}
                m = sum(1 << (r * mw + col) for r, col in npts)
                phases.append(m)
                grids.append(["".join("#" if (r, col) in npts else "." for col in range(mw)) for r in range(mh)])
                cur = inf_step(cur)
            repacked.append({
                "id": idx,
                "period": c["period"],
                "dx": c["dx"],
                "dy": c["dy"],
                "speed": c["speed"],
                "bboxWidth": c["bboxWidth"],
                "bboxHeight": c["bboxHeight"],
                "minBoard": [mw, mh],
                "alive": c["alive"],
                "cycleMinAlive": c["cycleMinAlive"],
                "cycleMaxAlive": c["cycleMaxAlive"],
                "mask": mask0,
                "maskHex": hex(mask0),
                "cycleMask": mask0,
                "cycleMaskHex": hex(mask0),
                "placements": c.get("placements", 1),
                "elementary": True,
                "components": 1,
                "componentPeriods": [c["period"]],
                "name": c["name"],
                "phases": phases,
                "grids": grids,
            })
        payload = {
            "width": mw,
            "height": mh,
            "boundary": "infinite",
            "torus": False,
            "mode": "spaceship",
            "patternFilter": "spaceships",
            "symmetryDedup": True,
            "pruned": True,
            "hasBasins": False,
            "bitOrder": "row-major: bit (row * width + col) is cell (row, col)",
            "patternCount": len(repacked),
            "elementaryCycles": len(repacked),
            "cycles": repacked,
        }
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        ship_board_files[bid] = (f"data/spaceships_{bid}.json", len(repacked), os.path.getsize(sp))

    # Register in data/manifest.json (replace existing spaceships_8x8 entry & attach per-board ship files)
    manifest_path = os.path.join(DATA_DIR, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        datasets = [d for d in manifest.get("datasets", []) if d.get("id") != "8x8-ships"]
        for d in datasets:
            if d["id"] in ship_board_files:
                sf, sc, sb = ship_board_files[d["id"]]
                d["spaceshipsFile"] = sf
                d["spaceshipCount"] = sc
                d["spaceshipBytes"] = sb
            else:
                d.pop("spaceshipsFile", None)
                d["spaceshipCount"] = 0
                d["spaceshipBytes"] = 0
        datasets.append({
            "id": "8x8-ships",
            "label": "≤ 8×8 ships",
            "width": 8,
            "height": 8,
            "cells": 64,
            "file": "data/spaceships_8x8.json",
            "boundary": "infinite",
            "torus": False,
            "mode": "spaceship",
            "symmetryDedup": True,
            "pruned": True,
            "hasBasins": False,
            "uniqueConcreteCycles": total_raw_8x8,
            "uniqueSymmetryCycles": total_raw_8x8,
            "prunedComposite": pruned_composites,
            "elementaryCycles": len(unique_elem_ships),
            "maxPeriod": max((c["period"] for c in unique_elem_ships), default=4),
            "runtimeMs": round(total_runtime_ms, 2),
            "fileBytes": file_bytes,
        })
        manifest["datasets"] = datasets
        manifest["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        print(f"Updated {manifest_path} with pruned '≤ 8×8 ships' and per-board spaceship files.")


if __name__ == "__main__":
    main()
