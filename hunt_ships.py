#!/usr/bin/env python3
"""Run a large grid of ship_search jobs in parallel and merge the new spaceships into the atlas.

Each job searches one (period, dx, symmetry, width) combination with a beam and a time limit.
Jobs run concurrently on the local node, and their raw JSON outputs are kept in runs/<stamp>/.
Every ship found is re-simulated independently on the infinite plane, canonicalized, checked
against the atlas (<= 8x8 ships and the current frontier), and appended to
data/spaceships_frontier.json. data/manifest.json is updated to match.

Usage:
    python3 hunt_ships.py --minutes 25 --concurrency 64 --threads-per-job 6
    python3 hunt_ships.py --merge-only runs/20261221-150000   # merge the outputs of an earlier run
"""

import argparse
import glob
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from hunt_beyond_8x8 import inf_step, normalize_pts, pack_to_json_cycles, speed_label, verify_and_canonicalize

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
SHIP_SEARCH = os.path.join(ROOT, "ship_search")

# Ships with a well-known name: (period, phase-0 grid). They are matched by canonical key.
KNOWN_SHIPS = {
    "Copperhead (c/10)": (10, [".##..##.", "...##...", "...##...", "#.#..#.#", "#......#", "........",
                               "#......#", ".##..##.", "..####..", "........", "...##...", "...##..."]),
    "Loafer (c/7)": (7, [".##..#.##", "#..#..##.", ".#.#.....", "..#......", "........#",
                         "......###", ".....#...", "......#..", ".......##"]),
}


def build_jobs(beam: int, lookahead: int) -> list[tuple[str, list[str]]]:
    """Job grid over speeds, symmetries and widths, ordered so every speed is covered early."""
    # (period, dx, glide-form (period, dx) or None, asymmetric widths, max symmetric width)
    speeds = [
        (4, 2, (4, 2), range(6, 12), 32),    # c/2
        (3, 1, (6, 2), range(6, 12), 32),    # c/3
        (4, 1, (8, 2), range(6, 11), 32),    # c/4
        (5, 2, (10, 4), range(6, 10), 30),   # 2c/5
        (5, 1, (10, 2), range(6, 10), 30),   # c/5
        (6, 1, (12, 2), range(6, 10), 28),   # c/6
        (7, 1, (14, 2), range(6, 10), 26),   # c/7
        (7, 2, (14, 4), range(6, 10), 26),   # 2c/7
        (7, 3, None, range(6, 9), 24),       # 3c/7
        (8, 1, (16, 2), range(6, 9), 24),    # c/8
        (8, 3, None, range(6, 9), 24),       # 3c/8
        (10, 1, None, range(6, 9), 22),      # c/10
        (10, 3, None, range(6, 9), 22),      # 3c/10
        (12, 1, None, range(6, 8), 20),      # c/12
    ]
    per_speed = []
    for p, dx, glide, asym_widths, max_sym in speeds:
        jobs = []
        for w in range(8, max_sym + 1):
            jobs.append((p, dx, "even" if w % 2 == 0 else "odd", w))
        for w in asym_widths:
            jobs.append((p, dx, "none", w))
            if glide:
                jobs.append((glide[0], glide[1], "glide", w))
        jobs.sort(key=lambda j: (j[3], j[2]))  # Narrow (cheap) widths first
        per_speed.append(jobs)

    out = []
    for i in range(max(len(j) for j in per_speed)):
        for jobs in per_speed:
            if i < len(jobs):
                p, dx, sym, w = jobs[i]
                label = f"p{p}_dx{dx}_{sym}_w{w}"
                args = ["-p", str(p), "--dx", str(dx), "-w", str(w), f"--sym={sym}", "--max-len", "60",
                        "--beam", str(beam), "--lookahead", str(lookahead), "--max-ships", "0"]
                out.append((label, args))
    return out


def run_jobs(jobs, out_dir: str, minutes: float, job_seconds: float, concurrency: int, threads: int, mem_mb: int):
    """Runs the jobs concurrently until the wall-clock budget is used up."""
    deadline = time.monotonic() + 60 * minutes
    log = open(os.path.join(out_dir, "jobs.log"), "a", encoding="utf-8")

    def run_one(label, args):
        remaining = deadline - time.monotonic()
        if remaining < 30:
            return label, None, "skipped (budget used up)"
        limit = min(job_seconds, remaining - 15)
        out_path = os.path.join(out_dir, f"{label}.json")
        cmd = [SHIP_SEARCH, *args, "--threads", str(threads), "--max-mem-mb", str(mem_mb),
               "--time-limit", f"{limit:.1f}", "-o", out_path]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=limit + 120)
        except subprocess.TimeoutExpired:
            return label, None, "killed (no response after time limit)"
        summary = " ".join(line.split(":", 1)[1].strip() for line in p.stdout.splitlines()
                           if line.startswith(("Unique elementary", "Depth reached")))
        return label, out_path if p.returncode == 0 else None, f"{time.monotonic() - t0:6.1f}s  {summary}"

    n_done = 0
    with ThreadPoolExecutor(concurrency) as ex:
        futures = [ex.submit(run_one, label, args) for label, args in jobs]
        for fut in as_completed(futures):
            label, path, msg = fut.result()
            n_done += 1
            line = f"[{n_done:4d}/{len(jobs)}] {label:28s} {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()


def canonical_key_of(grid: list[str], period: int) -> str:
    """Canonical key of a ship given as a phase-0 grid in any orientation."""
    s0 = {(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "#"}
    n0, r0, c0, _, _ = normalize_pts(s0)
    cur = s0
    for _ in range(period):
        cur = inf_step(cur)
    n, r, c, _, _ = normalize_pts(cur)
    assert n == n0, "pattern does not repeat after the given period"
    return verify_and_canonicalize(grid, period, c - c0, r - r0)["canonKey"]


def merge(raw_files: list[str]) -> None:
    """Verifies the ships in raw ship_search outputs and appends the new ones to the frontier atlas."""
    known = set()
    for c in json.load(open(os.path.join(DATA_DIR, "spaceships_8x8.json"), encoding="utf-8"))["cycles"]:
        known.add(verify_and_canonicalize(c["grids"][0], c["period"], c["dx"], c["dy"])["canonKey"])

    frontier_path = os.path.join(DATA_DIR, "spaceships_frontier.json")
    frontier = json.load(open(frontier_path, encoding="utf-8"))
    ships = {}
    for c in frontier["cycles"]:
        info = verify_and_canonicalize(c["grids"][0], c["period"], c["dx"], c["dy"])
        # Earlier runs labelled a 34-cell c/2 ship "Turtle"; the Turtle is a c/3 ship
        info["name"] = c["name"] if not c["name"].startswith("Turtle") else None
        info["source"] = c["source"]
        ships[info["canonKey"]] = info
    n_before = len(ships)
    runtime_ms = frontier.get("runtimeMs", 0.0)

    n_raw = n_bad = 0
    for path in raw_files:
        try:
            data = json.load(open(path, encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"  skipping unreadable output {path}")
            continue
        runtime_ms += data.get("runtimeMs", 0.0)
        label = os.path.splitext(os.path.basename(path))[0]
        for c in data["cycles"]:
            n_raw += 1
            if not c.get("elementary", False):
                continue
            info = verify_and_canonicalize(c["grids"][0], c["period"], c["dx"], c["dy"])
            if info is None:
                n_bad += 1
                continue
            if info["canonKey"] in known or info["canonKey"] in ships:
                continue
            info["name"] = None
            info["source"] = f"ship_search {label}"
            ships[info["canonKey"]] = info

    # Names: well-known name if the pattern matches, otherwise <cells>P<period>H<dx>V<dy> (+ .2, .3, ...)
    known_names = {canonical_key_of(g, p): name for name, (p, g) in KNOWN_SHIPS.items()}
    ship_list = sorted(ships.values(), key=lambda x: (x["period"], x["dx"], x["alive"], x["bboxWidth"] * x["bboxHeight"]))
    used = {s["name"] for s in ship_list if s["name"]}
    for s in ship_list:
        if s["canonKey"] in known_names:
            s["name"] = known_names[s["canonKey"]]
        if s["name"]:
            continue
        base = f"{s['alive']}P{s['period']}H{s['dx']}V{s['dy']}"
        name, k = f"{base} ({speed_label(s['dx'], s['dy'], s['period'])})", 1
        while name in used:
            k += 1
            name = f"{base}.{k} ({speed_label(s['dx'], s['dy'], s['period'])})"
        s["name"] = name
        used.add(name)

    max_w = max(x["bboxWidth"] for x in ship_list)
    max_h = max(x["bboxHeight"] for x in ship_list)
    payload = {
        "width": max_w, "height": max_h, "boundary": "infinite", "torus": False, "mode": "spaceship",
        "patternFilter": "spaceships", "symmetryDedup": True, "pruned": True, "hasBasins": False,
        "bitOrder": "row-major: bit (row * width + col) is cell (row, col)",
        "patternCount": len(ship_list), "elementaryCycles": len(ship_list),
        "uniqueConcreteCycles": len(ship_list), "uniqueSymmetryCycles": len(ship_list),
        "runtimeMs": round(runtime_ms, 2),
        "cycles": pack_to_json_cycles(ship_list, max_w, max_h, is_ship=True),
    }
    with open(frontier_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    manifest_path = os.path.join(DATA_DIR, "manifest.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    for d in manifest["datasets"]:
        if d["id"] == "frontier-ships":
            d.update({"width": max_w, "height": max_h, "cells": max_w * max_h,
                      "uniqueConcreteCycles": len(ship_list), "uniqueSymmetryCycles": len(ship_list),
                      "elementaryCycles": len(ship_list), "maxPeriod": max(x["period"] for x in ship_list),
                      "runtimeMs": round(runtime_ms, 2), "fileBytes": os.path.getsize(frontier_path)})
    manifest["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"Merged {len(raw_files)} job outputs: {n_raw} raw ships, {n_bad} failed re-verification, "
          f"frontier {n_before} -> {len(ship_list)} ships")
    by_speed = {}
    for s in ship_list:
        sp = speed_label(s["dx"], s["dy"], s["period"])
        by_speed[sp] = by_speed.get(sp, 0) + 1
    for sp, n in sorted(by_speed.items(), key=lambda kv: -kv[1]):
        print(f"  {sp:14s} {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=25, help="wall-clock budget for the whole hunt")
    ap.add_argument("--job-seconds", type=float, default=300, help="time limit of one search job")
    ap.add_argument("--concurrency", type=int, default=64, help="number of jobs run at the same time")
    ap.add_argument("--threads-per-job", type=int, default=6)
    ap.add_argument("--mem-mb", type=int, default=12000, help="memory cap of one job")
    ap.add_argument("--beam", type=int, default=300000)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--merge-only", metavar="RUN_DIR", help="skip searching; merge the outputs in RUN_DIR")
    args = ap.parse_args()

    if args.merge_only:
        out_dir = args.merge_only
    else:
        out_dir = os.path.join(ROOT, "runs", datetime.now().strftime("%Y%m%d-%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        jobs = build_jobs(args.beam, args.lookahead)
        print(f"{len(jobs)} jobs, {args.concurrency} at a time x {args.threads_per_job} threads, "
              f"{args.minutes} min budget, outputs in {out_dir}", flush=True)
        run_jobs(jobs, out_dir, args.minutes, args.job_seconds, args.concurrency, args.threads_per_job, args.mem_mb)
    merge(sorted(glob.glob(os.path.join(out_dir, "*.json"))))


if __name__ == "__main__":
    main()
