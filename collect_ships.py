"""Tests the results of hunt_rows.py and hunt_engines.py and adds them to the database found_ships/.

The database has all ships that our programs have found, also those that are only in the viewer's
lists. It has one text file per speed and one line per ship: period, dx, dy and the cells of the
first generation as run-length encoded text (RLE). A ship moves by dx columns and dy rows in one
period. Speeds with very many ships have several files, split by the number of live cells. Ships are
only added, never removed, so it is enough to give the folders of new runs.
data/found_ships_index.json lists the files and the limits of all complete searches.

Every new ship is simulated here, independently of the C++ code, and duplicates are removed. Then
the complete searches of row_search are tested: a ship from known_ships/ that lies inside their
limits must be in the database.

With --atlas, the smallest ships of every speed and period are also added to the viewer's list of
ships larger than 8x8 (data/spaceships_frontier.json).

Usage:  python3 collect_ships.py [--atlas] runs/rows-* runs/engines-*
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import islice
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "known_ships"))
from hunt_beyond_8x8 import (inf_step, normalize_pts, pack_to_json_cycles, read_atlas_ships,
                             speed_label, verify_and_canonicalize)
from import_known_ships import parse_rle, to_rle

Cells = list[tuple[int, int]]
Ship = tuple[int, int, int, str]  # Period, dx, dy, RLE: one line of the database

# Speeds with more ships are split into several files, because GitHub refuses files over 100 MB
SHIPS_PER_FILE = 100_000


def simulate(cells: Cells, period: int) -> dict | None:
    """Simulate a ship. Return it in its standard direction and generation, or None if it does not
    repeat after the period."""
    generations = [set(map(tuple, cells))]
    for _ in range(period):
        generations.append(inf_step(generations[-1]))
    start, r0, c0, w, h = normalize_pts(generations[0])
    end, r1, c1, _, _ = normalize_pts(generations[period])
    grid = [["."] * w for _ in range(h)]
    for r, c in start:
        grid[r][c] = "#"
    if start != end:
        return None
    return verify_and_canonicalize(["".join(row) for row in grid], period, c1 - c0, r1 - r0)


def check_result(line: str) -> Ship | None:
    """Simulate the ship in one line of a result file. Return None if it is not a ship."""
    result = json.loads(line)
    ship = simulate(result["cells"], result["period"])
    return ship and (ship["period"], ship["dx"], ship["dy"], to_rle(ship["phasesPts"][0]))


def measure(job: tuple[str, int]) -> dict:
    """Simulate a known ship (RLE, period) and measure what `covers` needs."""
    rle, period = job
    ship = simulate(parse_rle(rle), period)
    generations = [set(ship["phasesPts"][0])]
    ship["mean"] = sum(map(len, ship["phasesPts"])) / period
    ship["length"] = max(ship["bboxWidth"], ship["bboxHeight"])
    ship["rle"] = to_rle(ship["phasesPts"][0])
    if period > 24:  # Too long for row_search, so that the strip is not needed
        return ship

    # Strip that contains the ship in all generations, along the direction of travel (dx, dy)
    for _ in range(period - 1):
        generations.append(inf_step(generations[-1]))
    dx, dy = ship["dx"], ship["dy"]
    if dy == 0 or dx == dy:
        across = [c - r if dy else r for g in generations for r, c in g]
        low, high = min(across), max(across)
        ship["strip"] = high - low + 1
        ship["symmetry"] = "none"
        # Mirror image around the direction of travel. In half a period it moves by (dx/2, dy/2)
        if dy > 0:  # Column + row stays the same, column - row changes
            mirrored = {((r + c - (low + high - (c - r))) / 2, (r + c + (low + high - (c - r))) / 2)
                        for r, c in generations[0]}
        else:
            mirrored = {(low + high - r, c) for r, c in generations[0]}
        glide = {(r + dy / 2, c + dx / 2) for r, c in mirrored}
        if mirrored == generations[0] and dy > 0:
            ship["symmetry"] = "mirror"
        elif mirrored == generations[0]:
            ship["symmetry"] = "odd" if ship["strip"] % 2 else "even"
            # Are the middle cells always dead?
            ship["gutter"] = ship["strip"] % 2 == 1 and (low + high) // 2 not in across
        elif period % 2 == 0 and glide == generations[period // 2]:
            ship["symmetry"] = "glide"
        # Width of a strip that moves along with the ship, for the worst choice of generation 0. It
        # is measured along (r, c) = (0, 1), and for diagonal ships also along (1, 0) and (1, 1).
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
        # How many rows at the front repeat after a shorter period already?
        # {shorter period: rows in the worst generation}
        ship["front"] = {}
        for short in [p for p in range(2, period) if period % p == 0 and dx * p % period == 0]:
            rows, columns = dy * short // period, dx * short // period
            moved = [{(r + rows, c + columns) for r, c in g} for g in generations]
            place = lambda cells: max(r + c if dy else c for r, c in cells)
            ship["front"][short] = min(place(ahead[t + short]) - place(moved[t] ^ ahead[t + short])
                                       for t in range(period) if moved[t] != ahead[t + short])
    return ship


def covers(search: dict, ship: dict) -> bool:
    """True if a complete search with these limits must find the ship."""
    halves = 2 if "glide" in search["sym"] else 1
    repeats = search["P"] * halves / ship["period"]
    # Cells that the ship moves in all generations of one period of the search
    moved = search["shift"] * (2 if search["sym"] == "glide" else 1)
    if "strip" not in ship or repeats != int(repeats) or ship["dx"] * repeats != moved:
        return False
    if search["front_period"] % ship["period"] != 0:  # The ship needs a front with a shorter period
        if ship["front"].get(search["front_period"], 0) < search["front_rows"]:
            return False
    diagonal_rows = search["sym"] in ("dnone", "dmirror", "dglide")
    diagonal = search["shear"] != 0 or search["drift"] > 0 or diagonal_rows
    if (ship["dy"] > 0) != diagonal or ship["mean"] > search["max_cells"] or ship["length"] > 95:
        return False
    if search["drift"] > 0:
        return ship["movingBox"] <= search["width"]
    if search["shear"] == -1:
        return ship["movingLength"] <= search["width"]
    if search["sym"] in ("none", "dnone"):
        return ship["strip"] <= search["width"]
    if search["sym"] == "dmirror":
        return ship["symmetry"] == "mirror" and ship["strip"] <= search["width"]
    if search["sym"] == "dglide":
        return ship["symmetry"] == "glide" and repeats % 2 == 1 and ship["strip"] <= search["width"]
    if search["sym"] == "sideways":
        return ship["movingLength"] <= search["width"] and ship["strip"] <= 95
    if search["sym"] == "gutter":
        return ship["symmetry"] == "odd" and ship["gutter"] and ship["strip"] <= search["width"]
    # Symmetric strips are centred on the ship. For glide, the half period must occur an odd number
    # of times.
    if ship["symmetry"] != search["sym"] or search["sym"] == "glide" and repeats % 2 == 0:
        return False
    return ship["strip"] <= search["width"] and (search["width"] - ship["strip"]) % 2 == 0


def add_to_atlas(groups: dict[tuple, list[Ship]], per_speed: int) -> None:
    """Add the `per_speed` smallest new ships of every speed and period to the viewer's list.
    `groups` has the ships of each speed and period, small ones first."""
    path = f"{ROOT}/data/spaceships_frontier.json"
    atlas = json.load(open(path, encoding="utf-8"))
    ships = read_atlas_ships(atlas)
    n_old = len(ships)
    stored = {(s["period"], s["dx"], s["dy"], to_rle(s["phasesPts"][0])) for s in ships.values()}

    # The box of a ship in all generations is only known after the simulation. So a few more ships
    # than needed are simulated, and those with a wrong length are left out in the loop below
    jobs = []
    for group in groups.values():
        new = ((parse_rle(ship[3]), ship[0]) for ship in group if ship not in stored)
        jobs += islice((job for job in new if max(map(max, job[0])) < 70), per_speed + 100)
    with Pool(min(128, os.cpu_count())) as pool:
        found = pool.starmap(simulate, jobs, chunksize=20)

    n_added = Counter()
    names = {ship["name"].split(" (")[0] for ship in ships.values()}
    area = lambda s: s["bboxWidth"] * s["bboxHeight"]
    for ship in sorted(found, key=lambda s: (s["alive"], area(s), s["canonKey"])):
        kind = (ship["period"], ship["dx"], ship["dy"])
        length = max(ship["bboxWidth"], ship["bboxHeight"])
        if n_added[kind] >= per_speed or length <= 8 or length > 70:
            continue
        n_added[kind] += 1
        base = name = f"{ship['alive']}P{ship['period']}H{ship['dx']}V{ship['dy']}"
        k = 1
        while name in names:
            k += 1
            name = f"{base}.{k}"
        names.add(name)
        speed = speed_label(ship["dx"], ship["dy"], ship["period"])
        ships[ship["canonKey"]] = ship | {"source": "row_search or engine_search",
                                          "name": f"{name} ({speed})"}

    ordered = sorted(ships.values(),
                     key=lambda s: (s["period"], s["dx"], s["dy"], s["alive"], area(s)))
    width, height = max(s["bboxWidth"] for s in ordered), max(s["bboxHeight"] for s in ordered)
    cycles = pack_to_json_cycles(ordered, width, height, is_ship=True)
    n = len(ordered)
    counts = {"uniqueConcreteCycles": n, "uniqueSymmetryCycles": n, "elementaryCycles": n}
    # The viewer shows this note below its table of ship counts
    note = (f"This is a selection of all {sum(map(len, groups.values())):,} ships in found_ships/: "
            f"for each speed and period, only the {per_speed} smallest new ships up to 70 cells "
            f"long were added.")
    del atlas["cycles"]
    atlas.update({"width": width, "height": height, "patternCount": n, "note": note} | counts)
    with open(path, "w", encoding="utf-8") as f:  # One ship per line
        lines = ",\n".join(json.dumps(c) for c in cycles)
        f.write(json.dumps(atlas)[:-1] + ', "cycles": [\n' + lines + "\n]}\n")

    manifest_path = f"{ROOT}/data/manifest.json"
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    for dataset in manifest["datasets"]:
        if dataset["id"] == "frontier-ships":
            dataset.update({"width": width, "height": height, "cells": width * height,
                            "fileBytes": os.path.getsize(path),
                            "maxPeriod": max(s["period"] for s in ordered)} | counts)
    manifest["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"\nAtlas: {n_old} -> {n} ships, frame {width}x{height}, "
          f"{os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--atlas", action="store_true", help="add the smallest ships to the viewer")
    ap.add_argument("--per-speed", type=int, default=300,
                    help="with --atlas: new ships per speed and period")
    args = ap.parse_args()

    # What we have already
    index_path = f"{ROOT}/data/found_ships_index.json"
    old_paths = glob.glob(f"{ROOT}/found_ships/*.txt")
    old, searches = set(), []
    for path in old_paths:
        for line in open(path, encoding="utf-8"):
            period, dx, dy, rle = line.split()
            old.add((int(period), int(dx), int(dy), rle))
    if os.path.exists(index_path):
        searches = json.load(open(index_path, encoding="utf-8"))["completeSearches"]

    # New results, and the viewer's ships from other programs, all as lines of a result file
    results = []
    for path in [path for run_dir in args.run_dirs for path in glob.glob(f"{run_dir}/*.jsonl")]:
        # The last line of a stopped search can be cut off
        results += [line for line in open(path, encoding="utf-8") if line.endswith("]}\n")]
    for name in ["spaceships_8x8", "spaceships_frontier"]:
        atlas = json.load(open(f"{ROOT}/data/{name}.json", encoding="utf-8"))
        for s in atlas["cycles"]:
            # Bit (row*width + col) of maskHex is cell (row, col)
            bits = enumerate(bin(int(s["maskHex"], 16))[:1:-1])
            cells = normalize_pts([divmod(i, atlas["width"]) for i, bit in bits if bit == "1"])[0]
            if (s["period"], s["dx"], s["dy"], to_rle(cells)) not in old:
                results.append(json.dumps({"cells": cells, "period": s["period"]}))

    for path in [f"{run_dir}/searches.log" for run_dir in args.run_dirs]:
        for line in open(path, encoding="utf-8") if os.path.exists(path) else []:
            m = re.search(r"P=(\d+) shift=(\d+) shear=(-?\d+)(?: drift=(\d+))? sym=(\w+) "
                          r"width=(\d+) max_cells=(\d+)(?: front_period=(\d+) front_rows=(\d+))?: "
                          r"\d+ ships, COMPLETE,", line)
            if m:
                searches.append({"P": int(m[1]), "shift": int(m[2]), "shear": int(m[3]),
                                 "drift": int(m[4] or 0), "sym": m[5], "width": int(m[6]),
                                 "max_cells": int(m[7]), "front_period": int(m[8] or 0),
                                 "front_rows": int(m[9] or 0)})
    # For each kind of search, keep those that are not contained in a wider one with a higher cell
    # limit. A glide symmetric strip contains only those whose width is also even, or also odd
    kind = lambda s: (s["P"], s["shift"], s["shear"], s["drift"], s["sym"], s["front_period"],
                      s["front_rows"], s["width"] % 2 if s["sym"] == "glide" else 0)
    complete = [s for s in searches if not any(
        kind(o) == kind(s) and o["width"] >= s["width"] and o["max_cells"] >= s["max_cells"]
        and (o["width"], o["max_cells"]) != (s["width"], s["max_cells"]) for o in searches)]
    complete = [dict(t) for t in sorted({tuple(s.items()) for s in complete})]

    known = json.load(open(f"{ROOT}/known_ships/known_ships.json", encoding="utf-8"))["ships"]
    known = [s for s in known if s["elementary"] and s["period"] <= 40 and s["alive"] < 500]
    with Pool(min(128, os.cpu_count())) as pool:
        tested = pool.map(check_result, results, chunksize=100)
        known = pool.map(measure, [(s["rle"], s["period"]) for s in known], chunksize=5)
    new = set(tested) - old - {None}
    ships = old | new
    known_ships = {(s["period"], s["dx"], s["dy"], s["rle"]) for s in known}

    expected = [s for s in known if any(covers(search, s) for search in complete)]
    missed = [s for s in expected if (s["period"], s["dx"], s["dy"], s["rle"]) not in ships]
    print(f"{len(results)} results, {tested.count(None)} failed the simulation, {len(new)} new "
          f"ships\nDatabase: {len(old)} -> {len(ships)} ships, {len(known_ships & ships)} of them "
          f"in the public collections")
    print(f"Test: {len(expected)} known ships lie inside our complete searches, "
          f"{len(missed)} of them were missed")
    for s in missed[:10]:
        print("  MISSED:", s["period"], s["dx"], s["dy"], s["symmetry"], "strip", s["strip"],
              "cells", s["alive"], s["rle"])

    # The first generation has the fewest cells. "12o" are 12 live cells
    n_cells = {ship: sum(int(n or 1) for n in re.findall(r"(\d*)o", ship[3])) for ship in ships}
    by_speed = defaultdict(list)
    for ship in sorted(ships):
        by_speed[speed_label(ship[1], ship[2], ship[0])].append(ship)
    os.makedirs(f"{ROOT}/found_ships", exist_ok=True)
    files = []
    for speed, group in by_speed.items():
        name = speed.replace("/", "").replace(" orth", "_orthogonal").replace(" diag", "_diagonal")
        # Lowest and highest number of live cells in each file. If a file would have too many ships,
        # its two halves are added to the list instead. The limits are always at the same places, so
        # that new ships change only a few lines
        parts = [(1, 1024)]
        for low, high in parts:
            part = [ship for ship in group if low <= n_cells[ship] <= high]
            if len(part) > SHIPS_PER_FILE and low < high:
                middle = (low + high) // 2
                parts += [(low, middle), (middle + 1, high)]
            elif part:
                cells = "" if len(part) == len(group) else f"_{low}-{high}_cells"
                files.append({"file": f"{name}{cells}.txt", "speed": speed, "ships": len(part)})
                path = f"{ROOT}/found_ships/{name}{cells}.txt"
                with open(f"{path}.tmp", "w", encoding="utf-8") as f:
                    f.writelines(f"{period} {dx} {dy} {rle}\n" for period, dx, dy, rle in part)
                os.replace(f"{path}.tmp", path)  # The old file is kept until the new one is ready
    # Files that have been split
    for path in set(old_paths) - {f"{ROOT}/found_ships/{file['file']}" for file in files}:
        os.remove(path)
    files.sort(key=lambda file: file["ships"])
    lines = lambda entries: ",\n".join(json.dumps(entry) for entry in entries)
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(f'{{"ships": {len(ships)},\n"files": [\n{lines(files)}\n],\n'
                f'"completeSearches": [\n{lines(complete)}\n]}}\n')

    groups = defaultdict(list)
    for ship in sorted(ships, key=lambda s: (s[0] / s[1], s[2], s[0], n_cells[s], s[3])):
        groups[ship[:3]].append(ship)
    print(f"\n{'speed':>16} {'period':>6} {'ships':>7} {'new':>7} {'known':>6}  fewest cells")
    for (period, dx, dy), group in groups.items():
        print(f"{speed_label(dx, dy, period):>16} {period:6d} {len(group):7d} "
              f"{len(new.intersection(group)):7d} {len(known_ships.intersection(group)):6d}  "
              f"{[n_cells[ship] for ship in group[:6]]}")

    if args.atlas:
        add_to_atlas(groups, args.per_speed)


if __name__ == "__main__":
    main()
