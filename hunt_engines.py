"""Runs engine_search for all speeds for which we know small ships, one after the other, for several
rounds.

The escorts are the smallest ships of each speed in the database found_ships/. Every search also
gets a few random ships of this speed with longer periods as a start. So all searches are different,
and they find different engines.

Usage:  python3 hunt_engines.py --hours 1
Outputs go to runs/engines-<date>/. Collect them with collect_ships.py.
"""
import argparse
import glob
import itertools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from fractions import Fraction

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "known_ships"))
from import_known_ships import parse_rle


def write_ships(path: str, ships: list[tuple[int, int, int, str]]) -> None:
    """Write ships (period, dx, dy, RLE) in the format that engine_search reads."""
    with open(path, "w", encoding="utf-8") as f:
        for period, dx, dy, rle in ships:
            ship = {"period": period, "dx": dx, "dy": dy, "cells": parse_rle(rle)}
            f.write(json.dumps(ship) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=1)
    ap.add_argument("--seconds", type=float, default=240, help="length of one search")
    ap.add_argument("--slots", type=int, default=4, help="searches at the same time")
    ap.add_argument("--threads", type=int, default=os.cpu_count() // 4,
                    help="threads of one search")
    ap.add_argument("--speeds", default="", help="names like c2,c12,p4_dx1_dy0 (default: all)")
    ap.add_argument("--escorts", type=int, default=40, help="number of different escorts per speed")
    ap.add_argument("--max-length", type=int, default=45, help="longest side of an escort")
    ap.add_argument("--start-ships", type=int, default=12,
                    help="number of ships with longer periods at the start of a search")
    ap.add_argument("--engine", default=f"{ROOT}/engine_search")
    args = ap.parse_args()

    # With the process number, so that two hunts that start at the same time have different folders
    out_dir = f"{ROOT}/runs/engines-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    os.makedirs(out_dir)

    found = defaultdict(list)  # {(period, dx, dy): the 3,000 ships with the fewest cells}
    for path in glob.glob(f"{ROOT}/found_ships/*.txt"):
        for line in open(path, encoding="utf-8"):
            period, dx, dy, rle = line.split()
            found[int(period), int(dx), int(dy)].append((int(period), int(dx), int(dy), rle))
    # "12o" are 12 live cells
    n_cells = lambda ship: sum(int(n or 1) for n in re.findall(r"(\d*)o", ship[3]))
    found = {kind: sorted(ships, key=n_cells)[:3000] for kind, ships in found.items()}
    # Name of the speed: (what to give to --speed, period and movement of the escorts)
    speeds = {"c2": ("c2", 4, 2, 0), "c12": ("c12", 48, 4, 4)}
    for (period, dx, dy), ships in sorted(found.items()):
        # Only ships with short periods can be escorts
        ships = [s for s in ships if max(map(max, parse_rle(s[3]))) < args.max_length]
        if not 3 <= period <= 10 or not ships:
            continue
        name = f"p{period}_dx{dx}_dy{dy}"
        speeds[name] = (f"{out_dir}/{name}.escorts", period, dx, dy)
        write_ships(speeds[name][0], ships[:args.escorts])
    if args.speeds:
        speeds = {name: speeds[name] for name in args.speeds.split(",")}
    print("Speeds:", *speeds, flush=True)
    jobs = itertools.count()
    deadline = time.monotonic() + 3600 * args.hours
    log = open(f"{out_dir}/engines.log", "w", encoding="utf-8")

    def worker():
        while time.monotonic() < deadline:
            k = next(jobs)
            name = list(speeds)[k % len(speeds)]
            speed, period, dx, dy = speeds[name]
            longer = [ship for (p, x, y), ships in found.items()
                      if p > period and p % period == 0 and (y > 0) == (dy > 0)
                      and Fraction(x, p) == Fraction(dx, period) for ship in ships]
            start = f"{out_dir}/{name}_{k:05d}.start"
            write_ships(start, random.sample(longer, min(args.start_ships, len(longer))))
            cmd = [args.engine, "--speed", speed, "--seconds", str(args.seconds),
                   "--threads", str(args.threads), "--start", start,
                   "-o", f"{out_dir}/{name}_{k:05d}.jsonl"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            message = result.stdout.strip().split(": ", 1)[-1] or result.stderr.strip()[-200:]
            line = f"{name:12s} {message}"
            print(line[:250], flush=True)
            log.write(line + "\n")
            log.flush()

    threads = [threading.Thread(target=worker) for _ in range(args.slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Done. Outputs are in {out_dir}")


if __name__ == "__main__":
    main()
