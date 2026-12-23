#!/usr/bin/env python3
"""
Frontier Discovery Sweep Beyond 8x8 (Priority #1: Spaceships, #2: High-Period Oscillators).

Uses all three new engines:
  1. ./ship_search (unlimited-length De Bruijn / Beam spaceship engine)
  2. ./life_search --sym=... (256-bit symmetry-subgroup collapse solver)
  3. ./soup_mine (128x128 symmetric SWAR soup miner + decompose.hpp extractor)

Independently verifies every discovered pattern on the unbounded infinite plane,
prunes composites, duplicates, and patterns already in the <= 7x7 / <= 8x8 atlas,
and exports two viewer-ready collections:
  - data/spaceships_frontier.json  (elementary spaceships beyond 8x8; new ships are added to the list)
  - data/oscillators_frontier.json (elementary high-period / beyond-7x7 oscillators; written anew)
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
DATA_DIR = os.path.join(ROOT, "data")
SHIP_SEARCH = os.path.join(ROOT, "ship_search")
LIFE_SEARCH = os.path.join(ROOT, "life_search")
SOUP_MINE = os.path.join(ROOT, "soup_mine")


def inf_step(cells: set[tuple[int, int]]) -> set[tuple[int, int]]:
    cnt: dict[tuple[int, int], int] = defaultdict(int)
    for r, c in cells:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                cnt[(r + dr, c + dc)] += 1
    return {pt for pt, n in cnt.items() if n == 3 or (n == 2 and pt in cells)}


def apply_d4(r: int, c: int, g: int) -> tuple[int, int]:
    if g & 4:
        r, c = c, r
    if g & 1:
        c = -c
    if g & 2:
        r = -r
    return r, c


def normalize_pts(pts: set[tuple[int, int]]):
    min_r = min(r for r, _ in pts)
    max_r = max(r for r, _ in pts)
    min_c = min(c for _, c in pts)
    max_c = max(c for _, c in pts)
    norm = tuple(sorted((r - min_r, c - min_c) for r, c in pts))
    return norm, min_r, min_c, max_c - min_c + 1, max_r - min_r + 1


def verify_and_canonicalize(grid0: list[str], expected_p: int, expected_dx: int, expected_dy: int):
    """Independently simulate phase 0 on unbounded plane and compute canonical key + oriented phases."""
    s0 = {(r, c) for r, row in enumerate(grid0) for c, ch in enumerate(row) if ch == "#"}
    if not s0:
        return None
    n0, r0, c0, w0, h0 = normalize_pts(s0)
    world_phases = [s0]
    cur = s0
    true_p = 0
    true_dx = true_dy = 0
    for step in range(1, expected_p + 1):
        cur = inf_step(cur)
        if not cur:
            return None
        nc, rr, cc, _, _ = normalize_pts(cur)
        if nc == n0:
            true_p = step
            true_dx = cc - c0
            true_dy = rr - r0
            break
        if step < expected_p:
            world_phases.append(cur)

    if true_p != expected_p or (true_dx, true_dy) != (expected_dx, expected_dy):
        return None

    is_ship = (true_dx != 0 or true_dy != 0)
    if is_ship:
        # Canonical horizontal-first velocity sector (gdx >= gdy >= 0)
        best = None
        best_g = 0
        best_t = 0
        best_dx = best_dy = 0
        for g in range(8):
            gdy, gdx = apply_d4(true_dy, true_dx, g)
            if gdx < gdy or gdy < 0:
                continue
            for t in range(true_p):
                img = {apply_d4(r, c, g) for r, c in world_phases[t]}
                ni, _, _, pw, ph = normalize_pts(img)
                cand = (len(ni), pw * ph, ph, ni)
                if best is None or cand < best:
                    best = cand
                    best_g = g
                    best_t = t
                    best_dx, best_dy = gdx, gdy
        # Orient phases using best_g, starting at best_t
        oriented_phases = []
        max_pw = max_ph = 0
        min_pop = 10**9
        max_pop = 0
        for k in range(true_p):
            img = {apply_d4(r, c, best_g) for r, c in world_phases[(best_t + k) % true_p]}
            ni, _, _, pw, ph = normalize_pts(img)
            max_pw = max(max_pw, pw)
            max_ph = max(max_ph, ph)
            min_pop = min(min_pop, len(ni))
            max_pop = max(max_pop, len(ni))
            oriented_phases.append(ni)
        min_w, min_h = max(max_pw, max_ph), min(max_pw, max_ph)
        ck = f"M:{true_p}:{best_dx},{best_dy}:{min_w}x{min_h}:{best[3]}"
        return {
            "canonKey": ck,
            "period": true_p,
            "dx": best_dx,
            "dy": best_dy,
            "bboxWidth": max_pw,
            "bboxHeight": max_ph,
            "minBoard": [min_w, min_h],
            "alive": min_pop,
            "cycleMinAlive": min_pop,
            "cycleMaxAlive": max_pop,
            "phasesPts": oriented_phases,
        }
    else:
        # Stationary oscillator: canonical landscape union bounding box
        best = None
        best_norm_seq = None
        best_wh = (0, 0)
        for g in range(8):
            trans = [[apply_d4(r, c, g) for r, c in ph] for ph in world_phases]
            min_r = min(r for ph in trans for r, _ in ph)
            max_r = max(r for ph in trans for r, _ in ph)
            min_c = min(c for ph in trans for _, c in ph)
            max_c = max(c for ph in trans for _, c in ph)
            wg, hg = max_c - min_c + 1, max_r - min_r + 1
            if wg < hg:
                continue
            norm_seq = [tuple(sorted((r - min_r, c - min_c) for r, c in ph)) for ph in trans]
            for sh in range(true_p):
                rot = tuple(norm_seq[(sh + k) % true_p] for k in range(true_p))
                cand = (len(rot[0]), rot)
                if best is None or cand < best:
                    best = cand
                    best_norm_seq = rot
                    best_wh = (wg, hg)
        min_w, min_h = best_wh
        pops = [len(ph) for ph in best_norm_seq]
        ck = f"S:{true_p}:{min_w}x{min_h}:{best_norm_seq[0]}"
        return {
            "canonKey": ck,
            "period": true_p,
            "dx": 0,
            "dy": 0,
            "bboxWidth": min_w,
            "bboxHeight": min_h,
            "minBoard": [min_w, min_h],
            "alive": min(pops),
            "cycleMinAlive": min(pops),
            "cycleMaxAlive": max(pops),
            "phasesPts": list(best_norm_seq),
        }


def speed_label(dx: int, dy: int, period: int) -> str:
    adx, ady = abs(dx), abs(dy)
    sn = max(adx, ady)
    g = math.gcd(sn, period)
    if adx == 0 or ady == 0:
        return f"c/{period // g} orth" if sn // g == 1 else f"{sn // g}c/{period // g} orth"
    if adx == ady:
        return f"c/{period // g} diag" if sn // g == 1 else f"{sn // g}c/{period // g} diag"
    return f"({adx},{ady})c/{period} oblique"


def classify_known_ship(info: dict) -> str:
    p, dx, dy = info["period"], info["dx"], info["dy"]
    a = info["alive"]
    bw, bh = info["bboxWidth"], info["bboxHeight"]
    sp = speed_label(dx, dy, p)
    if p == 4 and (dx, dy) == (1, 1) and a == 5:
        return "Glider"
    if p == 4 and (dx, dy) == (2, 0):
        if a == 9 and (bw, bh) == (5, 4):
            return "LWSS"
        if a == 11 and (bw, bh) == (6, 5):
            return "MWSS"
        if a == 13 and (bw, bh) == (7, 5):
            return "HWSS"
    if p == 10 and (dx, dy) == (1, 0) and a == 28:
        return "Copperhead (c/10)"
    if p == 7 and (dx, dy) == (2, 0) and a == 34:
        return "Weekender (2c/7)"
    return f"{a}P{p}H{dx}V{dy} ({sp})"


def classify_known_osc(info: dict) -> str:
    p, a = info["period"], info["alive"]
    mw, mh = info["minBoard"]
    if p == 15 and mw == 16 and mh == 9 and a == 12:
        return "Pentadecathlon"
    if p == 8 and mw == 10 and mh == 10 and a == 12:
        return "Figure Eight"
    if p == 8 and mw == 9 and mh == 9 and a == 28:
        return "Kok's Galaxy"
    if p == 5 and mw == 8 and mh == 8 and a == 16:
        return "Octagon 2"
    if p == 3 and mw == 15 and mh == 15 and a == 48:
        return "Pulsar"
    if p == 14 and a == 14:
        return "Tumbler"
    if p == 30 and a == 22:
        return "Queen Bee Shuttle"
    return f"p={p} oscillator ({mw}×{mh})"


def pack_to_json_cycles(items: list[dict], max_w: int, max_h: int, is_ship: bool):
    """Describe oscillators or ships for the viewer. Ships are stored with their first generation
    only, because the viewer can calculate the others. With long periods, the file would become very
    large otherwise."""
    out = []
    fit_u53 = (max_w * max_h <= 53)
    for idx, it in enumerate(items, 1):
        phase_ints = []
        grids = []
        for pts in it["phasesPts"][:1] if is_ship else it["phasesPts"]:
            m = 0
            g = [["." for _ in range(max_w)] for _ in range(max_h)]
            for r, c in pts:
                if 0 <= r < max_h and 0 <= c < max_w:
                    m |= (1 << (r * max_w + c))
                    g[r][c] = "#"
            phase_ints.append(m)
            grids.append(["".join(row) for row in g])
        obj = {
            "id": idx,
            "period": it["period"],
            "alive": it["alive"],
            "cycleMinAlive": it["cycleMinAlive"],
            "cycleMaxAlive": it["cycleMaxAlive"],
            "minBoard": it["minBoard"],
            "maskHex": hex(phase_ints[0]),
            "cycleMaskHex": hex(phase_ints[0]),
            "elementary": True,
            "components": 1,
            "componentPeriods": [it["period"]],
            "name": it["name"],
            "source": it["source"],
        }
        if is_ship:
            obj["dx"] = it["dx"]
            obj["dy"] = it["dy"]
            obj["speed"] = speed_label(it["dx"], it["dy"], it["period"])
            obj["bboxWidth"] = it["bboxWidth"]
            obj["bboxHeight"] = it["bboxHeight"]
            del obj["cycleMaskHex"]  # The same as maskHex
            out.append(obj)
            continue
        if fit_u53:
            obj["mask"] = phase_ints[0]
            obj["cycleMask"] = phase_ints[0]
            obj["phases"] = phase_ints
        else:
            obj["phaseHex"] = [hex(m) for m in phase_ints]
        obj["grids"] = grids
        out.append(obj)
    return out


def read_atlas_ships(atlas: dict) -> dict[str, dict]:
    """Return the ships of data/spaceships_frontier.json by canonical key, with their names and sources."""
    ships = {}
    for c in atlas["cycles"]:
        # Bit (row*width + col) of maskHex is cell (row, col)
        bits = bin(int(c["maskHex"], 16))[2:].zfill(atlas["width"] * atlas["height"])[::-1]
        bits = bits.translate(str.maketrans("01", ".#"))
        grid = [bits[i:i + atlas["width"]] for i in range(0, len(bits), atlas["width"])]
        ship = verify_and_canonicalize(grid, c["period"], c["dx"], c["dy"])
        ships[ship["canonKey"]] = ship | {"name": c["name"], "source": c["source"]}
    return ships


def run_job(cmd, timeout_s=15):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp = tf.name
    try:
        full_cmd = cmd + ["-o", tmp]
        p = subprocess.run(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
        if p.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            return None, p.stderr.strip()[:120]
        return json.load(open(tmp, encoding="utf-8")), None
    except subprocess.TimeoutExpired:
        return None, f"TIMEOUT (>{timeout_s}s)"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    t_all = time.monotonic()

    # =========================================================================
    # PART 1: SPACESHIP FRONTIER HUNT BEYOND 8x8 (Priority #1!)
    # =========================================================================
    print("=== PART 1: Spaceship Frontier Hunt (ship_search + life_search --sym) ===")
    known_8x8_keys = set()
    s8_path = os.path.join(DATA_DIR, "spaceships_8x8.json")
    if os.path.exists(s8_path):
        s8 = json.load(open(s8_path, encoding="utf-8"))
        for c in s8["cycles"]:
            info = verify_and_canonicalize(c["grids"][0], c["period"], c["dx"], c["dy"])
            if info:
                known_8x8_keys.add(info["canonKey"])

    ship_jobs = [
        # c/2 orthogonal beyond 8x8 (mirror-odd, mirror-even, glide!)
        ("c/2 w=11 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "11", "--sym=odd",   "--max-len", "16", "--beam", "50000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=13 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "13", "--sym=odd",   "--max-len", "16", "--beam", "50000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=14 even",  [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "14", "--sym=even",  "--max-len", "16", "--beam", "50000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=15 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "15", "--sym=odd",   "--max-len", "14", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=16 even",  [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "16", "--sym=even",  "--max-len", "14", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=17 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "17", "--sym=odd",   "--max-len", "13", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=18 even",  [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "18", "--sym=even",  "--max-len", "13", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/2 w=19 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "2", "-w", "19", "--sym=odd",   "--max-len", "12", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        # c/3 orthogonal
        ("c/3 w=12 even",  [SHIP_SEARCH, "-p", "3", "--dx", "1", "-w", "12", "--sym=even",  "--max-len", "20", "--beam", "50000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/3 w=14 even",  [SHIP_SEARCH, "-p", "3", "--dx", "1", "-w", "14", "--sym=even",  "--max-len", "20", "--beam", "50000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/3 w=15 odd",   [SHIP_SEARCH, "-p", "3", "--dx", "1", "-w", "15", "--sym=odd",   "--max-len", "20", "--beam", "50000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/3 w=16 even",  [SHIP_SEARCH, "-p", "3", "--dx", "1", "-w", "16", "--sym=even",  "--max-len", "18", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/3 w=17 odd",   [SHIP_SEARCH, "-p", "3", "--dx", "1", "-w", "17", "--sym=odd",   "--max-len", "18", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "12"], 12),
        ("c/3 w=9 glide",  [SHIP_SEARCH, "-p", "6", "--dx", "2", "-w", "9",  "--sym=glide", "--max-len", "16", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        # c/4 orthogonal
        ("c/4 w=13 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "1", "-w", "13", "--sym=odd",   "--max-len", "22", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("c/4 w=14 even",  [SHIP_SEARCH, "-p", "4", "--dx", "1", "-w", "14", "--sym=even",  "--max-len", "22", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("c/4 w=15 odd",   [SHIP_SEARCH, "-p", "4", "--dx", "1", "-w", "15", "--sym=odd",   "--max-len", "22", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("c/4 w=16 even",  [SHIP_SEARCH, "-p", "4", "--dx", "1", "-w", "16", "--sym=even",  "--max-len", "22", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        # 2c/5 orthogonal
        ("2c/5 w=13 odd",  [SHIP_SEARCH, "-p", "5", "--dx", "2", "-w", "13", "--sym=odd",   "--max-len", "20", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("2c/5 w=14 even", [SHIP_SEARCH, "-p", "5", "--dx", "2", "-w", "14", "--sym=even",  "--max-len", "20", "--beam", "40000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("2c/5 w=15 odd",  [SHIP_SEARCH, "-p", "5", "--dx", "2", "-w", "15", "--sym=odd",   "--max-len", "18", "--beam", "30000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("2c/5 w=16 even", [SHIP_SEARCH, "-p", "5", "--dx", "2", "-w", "16", "--sym=even",  "--max-len", "18", "--beam", "30000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        # 2c/7 Weekender & c/10 Copperhead (lean beam + life_search mirror-y!)
        ("2c/7 w=16 even", [SHIP_SEARCH, "-p", "7", "--dx", "2", "-w", "16", "--sym=even",  "--max-len", "10", "--beam", "12000", "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("c/10 w=8 even",  [SHIP_SEARCH, "-p", "10","--dx", "1", "-w", "8",  "--sym=even",  "--max-len", "14", "--beam", "8000",  "--max-mem-mb", "384", "--max-ships", "10"], 12),
        ("2c/7 9x16 miry", [LIFE_SEARCH, "9x16",  "-p", "7", "--offset", "2,0", "--sym=mirror-y", "--no-prune", "--elementary", "--summary"], 12),
        ("c/10 13x8 miry", [LIFE_SEARCH, "13x8",  "-p", "10","--offset", "1,0", "--sym=mirror-y", "--no-prune", "--elementary", "--summary"], 12),
        # Diagonal c/4 & c/5 via life_search --sym=diag
        ("c/4 diag 11x11", [LIFE_SEARCH, "11x11", "-p", "4", "--offset", "1,1", "--sym=diag", "--no-prune", "--elementary", "--summary"], 12),
        ("c/4 diag 13x13", [LIFE_SEARCH, "13x13", "-p", "4", "--offset", "1,1", "--sym=diag", "--no-prune", "--elementary", "--summary"], 12),
        ("c/4 diag 15x15", [LIFE_SEARCH, "15x15", "-p", "4", "--offset", "1,1", "--sym=diag", "--no-prune", "--elementary", "--summary"], 12),
    ]

    # Start from the ships that are already in the atlas, so that new ones are added to them
    ship_out_path = os.path.join(DATA_DIR, "spaceships_frontier.json")
    atlas = json.load(open(ship_out_path, encoding="utf-8")) if os.path.exists(ship_out_path) else {"cycles": []}
    found_ships = read_atlas_ships(atlas)
    old_keys = set(found_ships)
    ship_total_ms = atlas.get("runtimeMs", 0.0)
    for lbl, cmd, tlim in ship_jobs:
        data, err = run_job(cmd, timeout_s=tlim)
        if err:
            print(f"  {lbl:16s} {err}", flush=True)
            continue
        rt = data.get("runtimeMs", 0.0)
        ship_total_ms += rt
        new_in_job = 0
        for c in data.get("cycles", []):
            if not c.get("elementary", True):
                continue
            info = verify_and_canonicalize(c["grids"][0], c["period"], c["dx"], c["dy"])
            if not info:
                continue
            if info["canonKey"] in known_8x8_keys:
                continue
            if info["canonKey"] not in found_ships:
                info["name"] = classify_known_ship(info)
                info["source"] = lbl
                found_ships[info["canonKey"]] = info
                new_in_job += 1
        print(
            f"  {lbl:16s} raw={len(data.get('cycles', [])):2d}  new_beyond_8x8={new_in_job:2d}  time={rt:7.1f}ms",
            flush=True,
        )

    # =========================================================================
    # PART 2: HIGH-PERIOD & BEYOND-7x7 OSCILLATOR FRONTIER HUNT (Priority #2!)
    # =========================================================================
    print("\n=== PART 2: Oscillator Frontier Hunt (soup_mine + life_search --sym) ===")
    # Load all <= 7x7 oscillators from manifest to prune anything already in <= 7x7
    known_osc_keys = set()
    manifest_path = os.path.join(DATA_DIR, "manifest.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    for d in manifest["datasets"]:
        if d.get("mode") == "spaceship" or d["id"].endswith("-frontier"):
            continue
        ofp = d.get("oscillatorsFile")
        if not ofp:
            continue
        full_ofp = os.path.join(ROOT, ofp)
        if not os.path.exists(full_ofp):
            continue
        odata = json.load(open(full_ofp, encoding="utf-8"))
        W, H = odata["width"], odata["height"]
        for c in odata["cycles"]:
            m = c["phases"][0] if "phases" in c else int(c["phaseHex"][0], 16)
            g0 = ["".join("#" if (m >> (r * W + col)) & 1 else "." for col in range(W)) for r in range(H)]
            info = verify_and_canonicalize(g0, c["period"], 0, 0)
            if info:
                known_osc_keys.add(info["canonKey"])

    found_oscs: dict[str, dict] = {}
    osc_total_ms = 0.0

    # 2A. Mine 500,000 symmetric soups with soup_mine!
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf_o, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf_s:
        tmp_o, tmp_s = tf_o.name, tf_s.name
    try:
        t0 = time.monotonic()
        subprocess.run(
            [SOUP_MINE, "-n", "500000", "--sym=all", "--max-gens", "1200", "--max-period", "64",
             "--max-box", "24", "--output-osc", tmp_o, "--output-ships", tmp_s, "--summary"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
        )
        soup_ms = (time.monotonic() - t0) * 1000.0
        osc_total_ms += soup_ms
        s_oscs = json.load(open(tmp_o, encoding="utf-8"))
        s_ships = json.load(open(tmp_s, encoding="utf-8"))
        soup_new_osc = 0
        for c in s_oscs.get("cycles", []):
            info = verify_and_canonicalize(c["grids"][0], c["period"], 0, 0)
            if not info or info["canonKey"] in known_osc_keys:
                continue
            if info["canonKey"] not in found_oscs:
                info["name"] = classify_known_osc(info)
                info["source"] = f"soup_mine ({c.get('discoveredSym', 'sym')}, {c.get('soupHits', 1)} hits)"
                found_oscs[info["canonKey"]] = info
                soup_new_osc += 1
        soup_new_ship = 0
        for c in s_ships.get("cycles", []):
            info = verify_and_canonicalize(c["grids"][0], c["period"], c["dx"], c["dy"])
            if not info or info["canonKey"] in known_8x8_keys:
                continue
            if info["canonKey"] not in found_ships:
                info["name"] = classify_known_ship(info)
                info["source"] = f"soup_mine ({c.get('discoveredSym', 'sym')})"
                found_ships[info["canonKey"]] = info
                soup_new_ship += 1
        print(
            f"  soup_mine 500k   raw_osc={len(s_oscs.get('cycles', [])):2d}  new_beyond_7x7={soup_new_osc:2d}  "
            f"new_ships={soup_new_ship}  time={soup_ms:7.1f}ms",
            flush=True,
        )
    finally:
        for p in (tmp_o, tmp_s):
            if os.path.exists(p):
                os.remove(p)

    # 2B. Exact symmetry-collapsed oscillator searches via life_search --sym=...
    osc_jobs = [
        ("8x8 p=5 d4",      [LIFE_SEARCH, "8x8",   "-p", "5", "--sym=d4", "--summary"], 10),
        ("10x10 p=5 d4",    [LIFE_SEARCH, "10x10", "-p", "5", "--sym=d4", "--summary"], 10),
        ("11x11 p=5 d4",    [LIFE_SEARCH, "11x11", "-p", "5", "--sym=d4", "--summary"], 10),
        ("12x12 p=5 d4",    [LIFE_SEARCH, "12x12", "-p", "5", "--sym=d4", "--summary"], 10),
        ("10x10 p=4 d4",    [LIFE_SEARCH, "10x10", "-p", "4", "--sym=d4", "--summary"], 10),
        ("11x11 p=4 d4",    [LIFE_SEARCH, "11x11", "-p", "4", "--sym=d4", "--summary"], 10),
        ("12x12 p=4 d4",    [LIFE_SEARCH, "12x12", "-p", "4", "--sym=d4", "--summary"], 10),
        ("13x13 p=3 d4",    [LIFE_SEARCH, "13x13", "-p", "3", "--sym=d4", "--summary"], 10),
        ("15x15 p=3 d4",    [LIFE_SEARCH, "15x15", "-p", "3", "--sym=d4", "--summary"], 10),
        ("10x10 p=6 d4",    [LIFE_SEARCH, "10x10", "-p", "6", "--sym=d4", "--summary"], 10),
        ("12x12 p=6 d4",    [LIFE_SEARCH, "12x12", "-p", "6", "--sym=d4", "--summary"], 10),
        ("9x9 p=4 rot90",   [LIFE_SEARCH, "9x9",   "-p", "4", "--sym=rot90", "--summary"], 10),
        ("10x10 p=4 rot90", [LIFE_SEARCH, "10x10", "-p", "4", "--sym=rot90", "--summary"], 10),
        ("8x8 p=4 c4",      [LIFE_SEARCH, "8x8",   "-p", "4", "--sym=c4", "--summary"], 10),
        ("9x9 p=4 c4",      [LIFE_SEARCH, "9x9",   "-p", "4", "--sym=c4", "--summary"], 10),
        ("10x10 p=4 c4",    [LIFE_SEARCH, "10x10", "-p", "4", "--sym=c4", "--summary"], 10),
        ("9x9 p=3 c4",      [LIFE_SEARCH, "9x9",   "-p", "3", "--sym=c4", "--summary"], 10),
        ("10x10 p=3 c4",    [LIFE_SEARCH, "10x10", "-p", "3", "--sym=c4", "--summary"], 10),
        ("11x11 p=3 c4",    [LIFE_SEARCH, "11x11", "-p", "3", "--sym=c4", "--summary"], 10),
    ]

    for lbl, cmd, tlim in osc_jobs:
        data, err = run_job(cmd, timeout_s=tlim)
        if err:
            print(f"  {lbl:16s} {err}", flush=True)
            continue
        rt = data.get("runtimeMs", 0.0)
        osc_total_ms += rt
        new_in_job = 0
        for c in data.get("cycles", []):
            if not c.get("elementary", True):
                continue
            info = verify_and_canonicalize(c["grids"][0], c["period"], 0, 0)
            if not info or info["canonKey"] in known_osc_keys:
                continue
            if info["canonKey"] not in found_oscs:
                info["name"] = classify_known_osc(info)
                info["source"] = f"life_search ({lbl})"
                found_oscs[info["canonKey"]] = info
                new_in_job += 1
        print(
            f"  {lbl:16s} raw={len(data.get('cycles', [])):2d}  new_beyond_7x7={new_in_job:2d}  time={rt:7.1f}ms",
            flush=True,
        )

    # =========================================================================
    # EXPORT BOTH FRONTIER DATASETS & UPDATE manifest.json
    # =========================================================================
    # A new ship gets the ending .2, .3, ... if its name is already taken
    names = {found_ships[key]["name"] for key in old_keys}
    new_ships = [s for key, s in found_ships.items() if key not in old_keys]
    for s in new_ships:
        base, _, label = s["name"].partition(" (")
        k = 1
        while s["name"] in names:
            k += 1
            s["name"] = f"{base}.{k} ({label}" if label else f"{base}.{k}"
        names.add(s["name"])

    ship_list = sorted(
        found_ships.values(),
        key=lambda x: (x["period"], x["dx"], x["alive"], x["bboxWidth"] * x["bboxHeight"]),
    )
    osc_list = sorted(
        found_oscs.values(),
        key=lambda x: (-x["period"], x["minBoard"][0] * x["minBoard"][1], x["alive"]),
    )

    # 1. Export data/spaceships_frontier.json
    s_max_w = max((x["bboxWidth"] for x in ship_list), default=1)
    s_max_h = max((x["bboxHeight"] for x in ship_list), default=1)
    ship_cycles = pack_to_json_cycles(ship_list, s_max_w, s_max_h, is_ship=True)
    ship_payload = {
        "width": s_max_w,
        "height": s_max_h,
        "boundary": "infinite",
        "torus": False,
        "mode": "spaceship",
        "patternFilter": "spaceships",
        "symmetryDedup": True,
        "pruned": True,
        "hasBasins": False,
        "bitOrder": "row-major: bit (row * width + col) is cell (row, col)",
        "patternCount": len(ship_list),
        "elementaryCycles": len(ship_list),
        "uniqueConcreteCycles": len(ship_list),
        "uniqueSymmetryCycles": len(ship_list),
        "runtimeMs": round(ship_total_ms, 2),
        "note": atlas.get("note", ""),
        "cycles": [],
    }
    with open(ship_out_path, "w", encoding="utf-8") as f:  # One ship per line
        f.write(json.dumps(ship_payload)[:-3] + "[\n" + ",\n".join(json.dumps(c) for c in ship_cycles) + "\n]}\n")

    # 2. Export data/oscillators_frontier.json
    osc_out_path = os.path.join(DATA_DIR, "oscillators_frontier.json")
    o_max_w = max((x["bboxWidth"] for x in osc_list), default=1)
    o_max_h = max((x["bboxHeight"] for x in osc_list), default=1)
    osc_payload = {
        "width": o_max_w,
        "height": o_max_h,
        "boundary": "infinite",
        "torus": False,
        "mode": "cycle",
        "patternFilter": "oscillators",
        "symmetryDedup": True,
        "pruned": True,
        "hasBasins": False,
        "bitOrder": "row-major: bit (row * width + col) is cell (row, col)",
        "patternCount": len(osc_list),
        "elementaryCycles": len(osc_list),
        "uniqueConcreteCycles": len(osc_list),
        "uniqueSymmetryCycles": len(osc_list),
        "runtimeMs": round(osc_total_ms, 2),
        "cycles": pack_to_json_cycles(osc_list, o_max_w, o_max_h, is_ship=False),
    }
    with open(osc_out_path, "w", encoding="utf-8") as f:
        json.dump(osc_payload, f, indent=2)
        f.write("\n")

    # 3. Register in data/manifest.json
    datasets = [d for d in manifest["datasets"] if d["id"] not in ("frontier-ships", "frontier-oscs")]
    if ship_list:
        datasets.append({
            "id": "frontier-ships",
            "label": "> 8×8 ships",
            "width": s_max_w,
            "height": s_max_h,
            "cells": s_max_w * s_max_h,
            "file": "data/spaceships_frontier.json",
            "boundary": "infinite",
            "torus": False,
            "mode": "spaceship",
            "frontier": True,
            "symmetryDedup": True,
            "pruned": True,
            "hasBasins": False,
            "uniqueConcreteCycles": len(ship_list),
            "uniqueSymmetryCycles": len(ship_list),
            "elementaryCycles": len(ship_list),
            "maxPeriod": max(x["period"] for x in ship_list),
            "runtimeMs": round(ship_total_ms, 2),
            "fileBytes": os.path.getsize(ship_out_path),
        })
    if osc_list:
        datasets.append({
            "id": "frontier-oscs",
            "label": "> 7×7 oscs",
            "width": o_max_w,
            "height": o_max_h,
            "cells": o_max_w * o_max_h,
            "file": "data/oscillators_frontier.json",
            "boundary": "infinite",
            "torus": False,
            "mode": "cycle",
            "frontier": True,
            "symmetryDedup": True,
            "pruned": True,
            "hasBasins": False,
            "oscillatorCount": len(osc_list),
            "staticCount": 0,
            "uniqueConcreteCycles": len(osc_list),
            "uniqueSymmetryCycles": len(osc_list),
            "elementaryCycles": len(osc_list),
            "maxPeriod": max(x["period"] for x in osc_list),
            "runtimeMs": round(osc_total_ms, 2),
            "fileBytes": os.path.getsize(osc_out_path),
        })
    manifest["datasets"] = datasets
    manifest["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"\n=== SUMMARY ({time.monotonic() - t_all:.1f}s total) ===")
    print(f"Spaceships beyond 8x8 : {len(old_keys)} -> {len(ship_list)}")
    for s in new_ships[:20]:
        print(f"  - {s['name']:26s} p={s['period']:2d} ({s['dx']:+d},{s['dy']:+d}) {s['bboxWidth']:2d}x{s['bboxHeight']:<2d} alive={s['alive']:2d}..{s['cycleMaxAlive']:<2d} [{s['source']}]")
    print(f"\nOscillators beyond 7x7 discovered: {len(osc_list)}")
    for o in osc_list[:20]:
        print(f"  - {o['name']:26s} p={o['period']:2d} {o['minBoard'][0]:2d}x{o['minBoard'][1]:<2d} alive={o['alive']:2d}..{o['cycleMaxAlive']:<2d} [{o['source']}]")


if __name__ == "__main__":
    main()
