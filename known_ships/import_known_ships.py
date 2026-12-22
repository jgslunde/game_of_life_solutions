"""Collects spaceships found by other people into known_ships.json, separate from our own atlas.

Usage, from the repo root (downloads go anywhere outside the repo):
    git clone https://github.com/Matthias-Merzenich/jslife-moving.git DIR/jslife-moving
    curl -L -o DIR/glider.db https://ics.uci.edu/~eppstein/ca/glider.db
    python3 known_ships/import_known_ships.py DIR
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import label

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from hunt_beyond_8x8 import inf_step, normalize_pts, speed_label, verify_and_canonicalize

GROUPING_GENERATIONS = 8  # Cells that influence each other within this time are one object
MAX_PERIOD = 400
MAX_CELLS = 3000


def parse_rle(text: str) -> list[tuple[int, int]]:
    """Return the live cells (row, col) of a run-length encoded pattern."""
    cells, row, col = [], 0, 0
    for count, symbol in re.findall(r"(\d*)([bo$!])", re.sub(r"\s", "", text)):
        n = int(count or 1)
        if symbol == "!":
            break
        if symbol == "$":
            row, col = row + n, 0
        else:
            if symbol == "o":
                cells += [(row, col + i) for i in range(n)]
            col += n
    return cells


def to_rle(cells: list[tuple[int, int]]) -> str:
    """Encode cells (with smallest row and column 0) as run-length encoded text."""
    rows = [["b"] * (1 + max(c for _, c in cells)) for _ in range(1 + max(r for r, _ in cells))]
    for r, c in cells:
        rows[r][c] = "o"
    text = "$".join("".join(row).rstrip("b") for row in rows) + "!"
    return re.sub(r"(.)\1+", lambda m: f"{len(m[0])}{m[1]}", text)


def split_objects(cells: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Split a pattern into groups of cells that do not influence each other."""
    if not cells:
        return []
    pts = np.array(cells)
    pts = pts - pts.min(axis=0) + GROUPING_GENERATIONS + 2  # Margin for growth
    grid = np.zeros(pts.max(axis=0) + GROUPING_GENERATIONS + 3, np.uint8)
    grid[pts[:, 0], pts[:, 1]] = 1
    history = np.zeros((GROUPING_GENERATIONS, *grid.shape), bool)
    for t in range(GROUPING_GENERATIONS):
        # Two cells share a neighbour if they are at most 2 apart. Growing every cell into a 2x2
        # block makes exactly those pairs touch, so label() puts them in the same group.
        history[t] = grid | np.roll(grid, 1, 0) | np.roll(grid, 1, 1) | np.roll(grid, (1, 1), (0, 1))
        neighbours = sum(np.roll(grid, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) - grid
        grid = ((neighbours == 3) | ((grid == 1) & (neighbours == 2))).astype(np.uint8)
    group_of = label(history, np.ones((3, 3, 3)))[0][0]
    groups: dict[int, list[tuple[int, int]]] = {}
    for r, c in pts.tolist():
        groups.setdefault(int(group_of[r, c]), []).append((r, c))
    return list(groups.values())


def describe_ship(cells: list[tuple[int, int]]) -> dict | None:
    """Simulate the cells on an infinite plane. Return the ship, or None if it is not a spaceship."""
    if not 5 <= len(cells) <= MAX_CELLS:
        return None
    start, r0, c0, w, h = normalize_pts(set(cells))
    current = set(cells)
    for period in range(1, MAX_PERIOD + 1):
        current = inf_step(current)
        if not current or len(current) > 4 * len(cells) + 60:  # Died, or keeps growing
            return None
        shape, r, c, _, _ = normalize_pts(current)
        if shape == start:
            break
    else:
        return None
    if (r, c) == (r0, c0):  # Still life or oscillator
        return None
    grid = [["."] * w for _ in range(h)]
    for y, x in start:
        grid[y][x] = "#"
    return verify_and_canonicalize(["".join(row) for row in grid], period, c - c0, r - r0)


def read_collection_file(path: str) -> tuple[str, str, list[tuple[str, dict]]]:
    """Return the path, its credit comments, and (name, ship) for every spaceship in the file."""
    with open(path, encoding="latin1") as f:
        lines = f.read().splitlines()
    comments = "\n".join(line for line in lines if line.startswith("#"))
    found = []
    if path.endswith("glider.db"):
        for line in lines:
            # name:discoverer:minrule:maxrule:period:dx:dy:width:height:rle
            fields = line.split(":")
            if not line.startswith("#") and "B3/S23" in fields[2:4] and "http" not in line:
                name = " by ".join(text for text in fields[:2] if text)
                found.append((name, describe_ship(parse_rle(fields[9]))))
    else:
        body = "".join(line for line in lines if not line.startswith(("#", "x")))
        found = [("", describe_ship(cells)) for cells in split_objects(parse_rle(body))]
    return path, comments, [(name, ship) for name, ship in found if ship]


def count_parts(job: tuple[str, dict]) -> int | None:
    """Number of independent parts of a ship, or None if the test takes over 20 s."""
    program, ship = job
    cells = ship["phasesPts"][0]
    line = f"{ship['period']} {ship['dx']} {ship['dy']} {len(cells)} " + " ".join(f"{r} {c}" for r, c in cells)
    try:
        return int(subprocess.run([program], input=line, capture_output=True, text=True, timeout=20, check=True).stdout)
    except subprocess.TimeoutExpired:
        return None


def main():
    root = os.path.abspath(sys.argv[1])
    paths = sorted(glob.glob(f"{root}/jslife-moving/**/*.rle", recursive=True)) + [f"{root}/glider.db"]
    commit = subprocess.run(["git", "-C", f"{root}/jslife-moving", "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()

    ships, credits = {}, {}  # Keyed by canonical key, and by source file
    with Pool(min(64, os.cpu_count())) as pool, tempfile.TemporaryDirectory() as tmp:
        for path, comments, found in pool.imap(read_collection_file, paths, chunksize=1):
            source = os.path.relpath(path, root)
            if found:
                credits[source] = comments
            for name, ship in found:
                entry = ships.setdefault(ship["canonKey"], ship | {"name": "", "sources": []})
                entry["name"] = entry["name"] or name
                if source not in entry["sources"]:
                    entry["sources"].append(source)

        program = f"{tmp}/count_components"
        subprocess.run(["g++", "-std=c++20", "-O2", "-o", program, f"{HERE}/count_components.cpp"], check=True)
        parts = pool.map(count_parts, [(program, ship) for ship in ships.values()], chunksize=1)

    out = []
    for ship, n_parts in zip(ships.values(), parts):
        out.append({
            "name": ship["name"], "speed": speed_label(ship["dx"], ship["dy"], ship["period"]),
            "period": ship["period"], "dx": ship["dx"], "dy": ship["dy"],
            "alive": ship["alive"], "bboxWidth": ship["bboxWidth"], "bboxHeight": ship["bboxHeight"],
            "components": n_parts, "elementary": None if n_parts is None else n_parts == 1,
            "sources": ship["sources"], "rle": to_rle(ship["phasesPts"][0]),
        })
    out.sort(key=lambda s: (s["period"] / max(s["dx"], s["dy"]), s["dy"], s["period"], s["alive"], s["rle"]))

    # One ship per line keeps the file small and gives readable diffs
    header = {"collections": {"jslife-moving": f"https://github.com/Matthias-Merzenich/jslife-moving (commit {commit})",
                              "glider.db": "https://ics.uci.edu/~eppstein/ca/glider.db"},
              "count": len(out), "credits": credits}
    with open(f"{HERE}/known_ships.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(header, indent=1, ensure_ascii=False)[:-2] + ',\n "ships": [\n')
        f.write(",\n".join("  " + json.dumps(ship, ensure_ascii=False) for ship in out) + "\n ]\n}\n")
    print(f"{len(out)} ships from {len(credits)} files; {sum(s['elementary'] is True for s in out)} elementary, "
          f"{sum(s['elementary'] is None for s in out)} undetermined")


if __name__ == "__main__":
    main()
