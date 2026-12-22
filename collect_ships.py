"""Collects the results of hunt_rows.py into found_ships/found_ships.json and tests them.

Every ship is simulated again here, independently of the C++ code, and duplicates are removed. Then the
searches are tested: a ship from known_ships/ that lies inside the limits of a complete search must have
been found by us as well.

With --atlas, the smallest ships of every speed and period are also added to the viewer's list of
ships larger than 8x8 (data/spaceships_frontier.json).

Usage:  python3 collect_ships.py [--atlas] runs/rows-*
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "known_ships"))
from hunt_beyond_8x8 import (inf_step, normalize_pts, pack_to_json_cycles, read_atlas_ships, speed_label,
                             verify_and_canonicalize)
from import_known_ships import parse_rle, to_rle

Cells = list[tuple[int, int]]


def describe(job: tuple[Cells, int]) -> dict | None:
    """Simulate a ship for the given period and measure it. Return None if it does not repeat."""
    cells, period = job
    generations = [set(map(tuple, cells))]
    for _ in range(period):
        generations.append(inf_step(generations[-1]))
    start, r0, c0, w, h = normalize_pts(generations[0])
    end, r1, c1, _, _ = normalize_pts(generations[period])
    grid = [["."] * w for _ in range(h)]
    for r, c in start:
        grid[r][c] = "#"
    ship = verify_and_canonicalize(["".join(row) for row in grid], period, c1 - c0, r1 - r0) if start == end else None
    if ship is None:
        return None

    # Strip that contains the ship in all generations, along the direction of travel (dx, dy)
    generations = [set(ship["phasesPts"][0])]
    for _ in range(period - 1):
        generations.append(inf_step(generations[-1]))
    dx, dy = ship["dx"], ship["dy"]
    if dy == 0 or dx == dy:
        across = [c - r if dy else r for g in generations for r, c in g]
        low, high = min(across), max(across)
        ship["strip"] = high - low + 1
        ship["symmetry"] = "none"
        if dy == 0 and {(low + high - r, c) for r, c in generations[0]} == generations[0]:
            ship["symmetry"] = "odd" if ship["strip"] % 2 else "even"
        elif dy == 0 and period % 2 == 0 and {(low + high - r, c + dx / 2) for r, c in generations[0]} == generations[period // 2]:
            ship["symmetry"] = "glide"
        # Width of a strip that moves along with the ship, for the worst choice of generation 0. It is
        # measured along (r, c) = (0, 1), and for diagonal ships also along (1, 0) and (1, 1).
        ahead = generations + [{(r + dy, c + dx) for r, c in g} for g in generations]
        moving_width = {}
        for r_step, c_step in [(0, 1), (1, 0), (1, 1)] if dy else [(0, 1)]:
            widths = []
            for start in range(period):
                places = [r * r_step + c * c_step - (dy * r_step + dx * c_step) * t // period
                          for t in range(period) for r, c in ahead[start + t]]
                widths.append(max(places) - min(places) + 1)
            moving_width[r_step, c_step] = max(widths)
        ship["movingLength"] = moving_width[1, 1] if dy else moving_width[0, 1]
        ship["movingBox"] = min(moving_width[0, 1], moving_width[1, 0]) if dy else None
    ship["mean"] = sum(map(len, generations)) / period
    ship["length"] = max(ship["bboxWidth"], ship["bboxHeight"])
    ship["rle"] = to_rle(ship["phasesPts"][0])
    return ship


def covers(search: dict, ship: dict) -> bool:
    """True if a complete search with these limits must find the ship."""
    halves = 2 if search["sym"] == "glide" else 1
    repeats = search["P"] * halves / ship["period"]
    if "strip" not in ship or repeats != int(repeats) or ship["dx"] * repeats != search["shift"] * halves:
        return False
    diagonal = search["shear"] != 0 or search["drift"] > 0
    if (ship["dy"] > 0) != diagonal or ship["mean"] > search["max_cells"] or ship["length"] > 95:
        return False
    if search["drift"] > 0:
        return ship["movingBox"] <= search["width"]
    if search["shear"] == -1:
        return ship["movingLength"] <= search["width"]
    if search["sym"] == "none":
        return ship["strip"] <= search["width"]
    if search["sym"] == "sideways":
        return ship["movingLength"] <= search["width"] and ship["strip"] <= 95
    # Symmetric strips are centred on the ship. For glide, the half period must occur an odd number of times.
    same_symmetry = ship["symmetry"] == search["sym"] and (search["sym"] != "glide" or repeats % 2 == 1)
    return same_symmetry and ship["strip"] <= search["width"] and (search["width"] - ship["strip"]) % 2 == 0


def add_to_atlas(found: list[dict], per_speed: int) -> None:
    """Add the `per_speed` smallest new ships of every speed and period to the viewer's list."""
    path = f"{ROOT}/data/spaceships_frontier.json"
    atlas = json.load(open(path, encoding="utf-8"))
    ships = read_atlas_ships(atlas)
    n_old = len(ships)

    n_added = Counter()
    names = {ship["name"].split(" (")[0] for ship in ships.values()}
    for ship in sorted(found, key=lambda s: (s["alive"], s["mean"], s["bboxWidth"] * s["bboxHeight"], s["rle"])):
        kind = (ship["period"], ship["dx"], ship["dy"])
        w, h = ship["bboxWidth"], ship["bboxHeight"]
        if ship["canonKey"] in ships or n_added[kind] >= per_speed or max(w, h) <= 8 or max(w, h) > 60:
            continue
        n_added[kind] += 1
        base = name = f"{ship['alive']}P{ship['period']}H{ship['dx']}V{ship['dy']}"
        k = 1
        while name in names:
            k += 1
            name = f"{base}.{k}"
        names.add(name)
        ships[ship["canonKey"]] = ship | {"source": "row_search",
                                          "name": f"{name} ({speed_label(ship['dx'], ship['dy'], ship['period'])})"}

    ordered = sorted(ships.values(), key=lambda s: (s["period"], s["dx"], s["dy"], s["alive"], s["bboxWidth"] * s["bboxHeight"]))
    width, height = max(s["bboxWidth"] for s in ordered), max(s["bboxHeight"] for s in ordered)
    cycles = pack_to_json_cycles(ordered, width, height, is_ship=True)
    for cycle in cycles:
        del cycle["grids"]  # The viewer reads phaseHex; the text pictures would make the file many times larger
    counts = {"uniqueConcreteCycles": len(ordered), "uniqueSymmetryCycles": len(ordered), "elementaryCycles": len(ordered)}
    # The viewer shows this note below its table of ship counts
    note = (f"This is a selection: for each speed and period, only the {per_speed} smallest new ships up to 60 cells long were "
            f"added. found_ships/found_ships.json has all {len(found):,} ships found by row_search.")
    del atlas["cycles"]
    atlas.update({"width": width, "height": height, "patternCount": len(ordered), "note": note} | counts)
    with open(path, "w", encoding="utf-8") as f:  # One ship per line
        f.write(json.dumps(atlas)[:-1] + ', "cycles": [\n' + ",\n".join(json.dumps(c) for c in cycles) + "\n]}\n")

    manifest_path = f"{ROOT}/data/manifest.json"
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    for dataset in manifest["datasets"]:
        if dataset["id"] == "frontier-ships":
            dataset.update({"width": width, "height": height, "cells": width * height, "fileBytes": os.path.getsize(path),
                            "maxPeriod": max(s["period"] for s in ordered)} | counts)
    manifest["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"\nAtlas: {n_old} -> {len(ordered)} ships, frame {width}x{height}, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--atlas", action="store_true", help="add the smallest ships to the viewer data")
    ap.add_argument("--per-speed", type=int, default=300, help="with --atlas: new ships per speed and period")
    args = ap.parse_args()
    run_dirs = args.run_dirs
    raw, searches = [], []
    for run_dir in run_dirs:
        for path in glob.glob(f"{run_dir}/*.jsonl"):
            for line in open(path, encoding="utf-8"):
                if line.endswith("]}\n"):  # The last line of a stopped search can be cut off
                    entry = json.loads(line)
                    raw.append((entry["cells"], entry["period"]))
        for line in open(f"{run_dir}/searches.log", encoding="utf-8"):
            m = re.search(r"P=(\d+) shift=(\d+) shear=(-?\d+)(?: drift=(\d+))? sym=(\w+) width=(\d+) max_cells=(\d+): "
                          r"\d+ ships, COMPLETE,", line)
            if m:
                searches.append({"P": int(m[1]), "shift": int(m[2]), "shear": int(m[3]), "drift": int(m[4] or 0),
                                 "sym": m[5], "width": int(m[6]), "max_cells": int(m[7])})
    # For each kind of search, keep those that are not contained in a wider one with a higher cell limit
    kind = lambda s: (s["P"], s["shift"], s["shear"], s["drift"], s["sym"], s["width"] % 2 if s["sym"] == "glide" else 0)
    complete = [s for s in searches if not any(
        kind(o) == kind(s) and o["width"] >= s["width"] and o["max_cells"] >= s["max_cells"]
        and (o["width"], o["max_cells"]) != (s["width"], s["max_cells"]) for o in searches)]
    complete = [dict(t) for t in sorted({tuple(s.items()) for s in complete})]

    known = json.load(open(f"{ROOT}/known_ships/known_ships.json", encoding="utf-8"))["ships"]
    known = [s for s in known if s["elementary"] and s["period"] <= 40 and s["alive"] < 500]
    with Pool(min(128, os.cpu_count())) as pool:
        results = pool.map(describe, raw, chunksize=50)
        known = pool.map(describe, [(parse_rle(s["rle"]), s["period"]) for s in known], chunksize=5)
    n_bad = results.count(None)
    ships = {s["canonKey"]: s for s in results if s}
    known_keys = {s["canonKey"] for s in known}

    expected = [s for s in known if any(covers(search, s) for search in complete)]
    missed = [s for s in expected if s["canonKey"] not in ships]
    print(f"{len(raw)} raw results, {n_bad} failed the simulation, {len(ships)} different ships, "
          f"{len(known_keys & ships.keys())} of them in the public collections")
    print(f"Test: {len(expected)} known ships lie inside our complete searches, {len(missed)} of them were missed")
    for s in missed[:10]:
        print("  MISSED:", s["period"], s["dx"], s["dy"], s["symmetry"], "strip", s["strip"], "cells", s["alive"], s["rle"])

    order = sorted(ships.values(), key=lambda s: (s["period"] / s["dx"], s["dy"], s["period"], s["alive"], s["rle"]))
    header = {"count": len(order), "completeSearches": complete}
    os.makedirs(f"{ROOT}/found_ships", exist_ok=True)
    with open(f"{ROOT}/found_ships/found_ships.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(header)[:-1] + ',\n "ships": [\n')
        f.write(",\n".join("  " + json.dumps({
            "speed": speed_label(s["dx"], s["dy"], s["period"]), "period": s["period"], "dx": s["dx"], "dy": s["dy"],
            "alive": s["alive"], "mean": round(s["mean"], 1), "strip": s.get("strip"), "symmetry": s.get("symmetry"),
            "bboxWidth": s["bboxWidth"], "bboxHeight": s["bboxHeight"],
            "inPublicCollection": s["canonKey"] in known_keys, "rle": s["rle"]}) for s in order) + "\n ]\n}\n")

    print(f"\n{'speed':>16} {'period':>6} {'ships':>7} {'known':>6}  fewest cells")
    count = Counter((s["period"] / s["dx"], s["dy"] > 0, s["period"], speed_label(s["dx"], s["dy"], s["period"])) for s in order)
    for (ratio, diagonal, period, speed), n in sorted(count.items()):
        same = [s for s in order if s["period"] == period and speed_label(s["dx"], s["dy"], s["period"]) == speed]
        print(f"{speed:>16} {period:6d} {n:7d} {sum(s['canonKey'] in known_keys for s in same):6d}  {[s['alive'] for s in same[:6]]}")

    if args.atlas:
        add_to_atlas(order, args.per_speed)


if __name__ == "__main__":
    main()
