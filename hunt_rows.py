"""Runs many row_search jobs on the whole machine, to get complete lists of small ships at all
speeds.

A family is one speed and one kind of search. The kinds are the symmetries (none, odd, even, gutter,
glide), short and wide ships (sideways), diagonal ships in a strip along the direction of travel
(dnone, dmirror, dglide: without symmetry, mirror and glide symmetric), and other diagonal ships
that are short and wide (widediag) or in a small box (boxdiag). The strip is made wider step by step
for as long as the searches are complete. The cheapest search of all families always runs next. Its
cost is estimated from the growth of the last two steps.

With --front, the script searches for ships with long periods. Nearly all known ones have a front
with the shortest period of their speed, and only their rear part has the long period. Searches for
such ships are up to 1000 times faster than those for all ships with a long period.

The script can be stopped at any time. The next run reads the logs of all earlier runs and goes on
where they stopped.

Usage:  python3 hunt_rows.py --hours 3
        python3 hunt_rows.py --hours 3 --front
Outputs go to runs/rows-<date>/. Collect them with collect_ships.py.
"""
import argparse
import glob
import heapq
import os
import re
import resource
import subprocess
import threading
import time
from datetime import datetime
from fractions import Fraction

ROOT = os.path.dirname(os.path.abspath(__file__))
# Largest mean number of live cells per generation, for speeds with very many ships. In sideways
# searches, small ships side by side form endless chains, so that the limit must be lower
CELL_LIMIT = {Fraction(1, 2): 60, Fraction(1, 3): 150, Fraction(1, 4): 150, Fraction(2, 5): 150}
SIDEWAYS_LIMIT = {Fraction(1, 2): 45, Fraction(1, 3): 50}
# Kind: (options, first width, step, largest width). In wider strips there are too many possible
# first rows
KINDS = {
    "none": (["--sym", "none"], 5, 1, 26), "odd": (["--sym", "odd"], 5, 2, 51),
    "even": (["--sym", "even"], 6, 2, 52), "gutter": (["--sym", "gutter"], 5, 2, 53),
    "glide": (["--sym", "glide"], 5, 1, 26), "sideways": (["--sideways"], 5, 1, 26),
    "widediag": (["--shear", "-1"], 5, 1, 26), "boxdiag": (["--drift", "SHIFT"], 5, 1, 26),
    # These have two rows of the search for each cell along the ship
    "dnone": (["--diagonal", "none", "--max-rows", "200"], 6, 2, 48),
    "dmirror": (["--diagonal", "mirror", "--max-rows", "200"], 7, 4, 95),
    "dglide": (["--diagonal", "glide", "--max-rows", "200"], 6, 2, 48),
}
DIAGONAL_KINDS = ("dnone", "dmirror", "dglide", "widediag", "boxdiag")
FRONT_KINDS = ("none", "odd", "even", "gutter", "dnone", "dmirror")  # Can be combined with --front


def read_logs() -> dict[tuple, dict[int, tuple[float, float]]]:
    """Read all complete searches of earlier runs.

    Return: {(period, shift, kind, cell limit, front period): {width: (partial ships, seconds)}}
    """
    done = {}
    for path in glob.glob(f"{ROOT}/runs/*/searches.log"):
        for line in open(path, encoding="utf-8"):
            m = re.search(r"P=(\d+) shift=(\d+) shear=(-?\d+) drift=(\d+) sym=(\w+) width=(\d+) "
                          r"max_cells=(\d+)(?: front_period=(\d+) \S+)?: \d+ ships, COMPLETE, "
                          r"depth.first, ([\d.e+]+) .*?([\d.]+) s$", line.strip())
            if not m:
                continue
            kind = "boxdiag" if m[4] != "0" else {"1": "shear", "-1": "widediag"}.get(m[3], m[5])
            family = (int(m[1]), int(m[2]), kind, int(m[7]), int(m[8] or 0))
            done.setdefault(family, {})[int(m[6])] = (float(m[9]), float(m[10]))
    return done


def next_search(known: dict[int, tuple[float, float]], period: int, kind: str,
                threads: int) -> tuple[float, float, int]:
    """Return the estimated seconds and partial ships of the next search of a family, and its
    width."""
    _, first, step, _ = KINDS[kind]
    if not known:
        return 0, 0, first
    width = max(known)
    partial_ships, seconds = known[width]
    before = known.get(width - step, (0, 0))[0]
    growth = min(150, max(3, partial_ships / before)) if before > 1000 else 6 * period
    per_second = partial_ships / seconds if seconds > 3 else 2.5e6 * threads
    return partial_ships * growth / per_second, partial_ships * growth, width + step


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--job-seconds", type=float, default=1200, help="time limit of one search")
    ap.add_argument("--slots", type=int, default=4, help="searches at the same time")
    ap.add_argument("--threads", type=int, default=os.cpu_count() // 4,
                    help="threads of one search")
    ap.add_argument("--table-gb", type=float, default=100,
                    help="most memory for the table of windows of one search")
    ap.add_argument("--mem-gb", type=int, default=300, help="memory limit of one search")
    ap.add_argument("--speeds", default="",
                    help="PERIOD/SHIFT,... (default: all periods from 2 to 12, --front: to 24)")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--front", action="store_true",
                    help="only ships with a long period, but the front has the shortest period")
    ap.add_argument("--max-cells", type=int, default=0,
                    help="largest mean number of live cells per generation (default: see "
                         "CELL_LIMIT and SIDEWAYS_LIMIT, 250 for the other speeds)")
    ap.add_argument("--engine", default=os.path.join(ROOT, "row_search"))
    args = ap.parse_args()

    speeds = [tuple(map(int, s.split("/"))) for s in args.speeds.split(",") if s]
    if not speeds:
        longest = 24 if args.front else 12
        speeds = [(p, k) for p in range(2, longest + 1) for k in range(1, p // 2 + 1)]
    done = read_logs()
    # Entries: (estimated seconds, estimated partial ships, period, shift, kind, width, cell limit,
    # front period)
    queue = []
    for p, k in speeds:
        front = 0
        # The shortest period that is possible at this speed. At c/2, many more ships have period 4
        # than period 2
        if args.front:
            front = Fraction(k, p).denominator
            front = 4 if front == 2 and p % 4 == 0 and p > 4 else front
        for kind in args.kinds.split(","):
            # No diagonal ship is faster than c/4. With glide symmetry, PERIOD is half a period.
            # dglide: SHIFT cells in a full period, only odd numbers are possible
            speed = Fraction(k, 2 * p if kind == "dglide" else p)
            if kind in DIAGONAL_KINDS and speed > Fraction(1, 4) or kind == "dglide" and k % 2 == 0:
                continue
            if kind == "glide" and p > 10 or args.front and (kind not in FRONT_KINDS or front == p):
                continue
            limit = CELL_LIMIT.get(speed, 250)
            if kind == "sideways":
                limit = SIDEWAYS_LIMIT.get(speed, limit)
            # row_search cannot count more than 4095 cells in all generations together
            cells = min(args.max_cells or limit, 4095 // p)
            known = done.get((p, k, kind, cells, front), {})
            seconds, partial_ships, width = next_search(known, p, kind, args.threads)
            if width <= KINDS[kind][3]:
                queue.append((seconds, partial_ships, p, k, kind, width, cells, front))
    heapq.heapify(queue)

    # With the process number, so that two hunts that start at the same time have different folders
    name = f"rows-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    out_dir = os.path.join(ROOT, "runs", name)
    os.makedirs(out_dir)
    log = open(os.path.join(out_dir, "searches.log"), "w", encoding="utf-8")
    deadline = time.monotonic() + 3600 * args.hours
    lock = threading.Lock()
    n_running = 0

    def limit_memory():
        resource.setrlimit(resource.RLIMIT_AS, (args.mem_gb * 2**30, args.mem_gb * 2**30))

    def worker():
        nonlocal n_running
        while time.monotonic() < deadline:
            with lock:
                if not queue and n_running == 0:
                    return
                job = heapq.heappop(queue) if queue else None
                n_running += job is not None
            if job is None:
                time.sleep(1)
                continue
            estimate, partial_ships, p, k, kind, width, cells, front = job
            label = f"p{p}_k{k}_{kind}_c{cells}_w{width}" + (f"_front{front}" if front else "")
            # 8 bytes for every P-th partial ship, and some space
            table_gb = min(args.table_gb, max(2, 24e-9 * partial_ships / p))
            time_limit = min(args.job_seconds, max(10, deadline - time.monotonic()))
            cmd = [args.engine, "-p", str(p), "-k", str(k), "-w", str(width),
                   "--max-cells", str(cells), "--threads", str(args.threads),
                   "--time-limit", str(time_limit), "--table-gb", f"{table_gb:.2f}",
                   "--max-ships", "1e6", "-o", os.path.join(out_dir, label + ".jsonl")]
            cmd += [str(k) if option == "SHIFT" else option for option in KINDS[kind][0]]
            cmd += ["--front-period", str(front), "--front-rows", "5"] if front else []
            start = time.monotonic()
            result = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=limit_memory)
            seconds = time.monotonic() - start
            lines = result.stdout.strip().splitlines()
            line = f"stopped (exit code {result.returncode}) {result.stderr[-100:].strip()}"
            if result.returncode == 0 and lines:
                line = lines[-1]
            with lock:
                n_running -= 1
                print(datetime.now().strftime("%H:%M"),
                      f"{label:28s} expected {estimate:.0f} s: {line}", flush=True)
                log.write(f"{label:28s} {line}\n")
                log.flush()
                m = re.search(r"COMPLETE, depth first, ([\d.e+]+)", line)
                if m:
                    family = done.setdefault((p, k, kind, cells, front), {})
                    family[width] = (float(m[1]), seconds)
                    seconds, partial_ships, wider = next_search(family, p, kind, args.threads)
                    if wider <= KINDS[kind][3]:
                        heapq.heappush(queue, (seconds, partial_ships, p, k, kind, wider, cells,
                                               front))

    threads = [threading.Thread(target=worker) for _ in range(args.slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Done. Outputs are in {out_dir}")


if __name__ == "__main__":
    main()
