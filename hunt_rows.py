"""Runs many row_search jobs on the whole machine, to get complete lists of small ships at all speeds.

A family is one speed and one kind of search. The kinds are the symmetries (none, odd, even, glide),
diagonal ships that are long (diag), wide (widediag) or in a small box (boxdiag), and other wide ships
(sideways). The strip is made wider step by step for as long as the searches are complete. When one is
not, it is repeated with a lower limit on the number of live cells. The cheapest search in the queue
always runs first.

Usage:  python3 hunt_rows.py --hours 3
Outputs go to runs/rows-<date>/. Collect them with collect_ships.py.
"""
import argparse
import heapq
import os
import resource
import subprocess
import threading
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
CELL_LIMITS = [250, 100, 60, 40, 30]  # Largest mean number of live cells per generation
FIRST_WIDTH = {"none": 4, "odd": 5, "even": 6, "glide": 4, "diag": 4, "widediag": 5, "boxdiag": 5, "sideways": 5}


def run_search(period: int, shift: int, kind: str, width: int, cells: int, slot: int, args, out_dir: str) -> tuple[str, float]:
    """Run one search on the cores of one slot. Return its result line and the time it took."""
    label = f"p{period}_k{shift}_{kind}_c{cells}_w{width}"
    cores = os.cpu_count() // args.slots
    beam = int(args.beam * min(1, 12 / (period + 1)))  # Long periods need more memory per partial ship
    cmd = ["taskset", "-c", f"{slot * cores}-{(slot + 1) * cores - 1}", args.engine,
           "-p", str(period), "-k", str(shift), "-w", str(width), "--max-cells", str(cells), "--beam", str(beam),
           "--time-limit", str(args.job_seconds), "--threads", str(cores), "-o", os.path.join(out_dir, label + ".jsonl")]
    cmd += {"diag": ["--shear", "1"], "widediag": ["--shear", "-1"], "boxdiag": ["--drift", str(shift)],
            "sideways": ["--sideways"]}.get(kind, ["--sym", kind])

    def limit_memory():
        resource.setrlimit(resource.RLIMIT_AS, (args.mem_gb * 2**30, args.mem_gb * 2**30))

    start = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=2 * args.job_seconds + 60, preexec_fn=limit_memory)
        lines = p.stdout.strip().splitlines()
        result = lines[-1] if p.returncode == 0 and lines else f"stopped (exit code {p.returncode}) {p.stderr[-100:].strip()}"
    except subprocess.TimeoutExpired:
        result = "stopped (killed after the time limit)"
    return f"{label:28s} {result}", time.monotonic() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--job-seconds", type=float, default=600, help="time limit of one search")
    ap.add_argument("--slots", type=int, default=4, help="searches at the same time")
    ap.add_argument("--beam", type=float, default=2e8, help="partial ships kept per step")
    ap.add_argument("--mem-gb", type=int, default=260, help="memory limit of one search")
    ap.add_argument("--speeds", default="", help="PERIOD/SHIFT,... (default: all with periods 2 to 16)")
    ap.add_argument("--kinds", default="none,odd,even,glide,diag,widediag,boxdiag,sideways")
    ap.add_argument("--max-cells", type=int, default=250, choices=CELL_LIMITS, help="cell limit to start with")
    ap.add_argument("--engine", default=os.path.join(ROOT, "row_search"))
    args = ap.parse_args()

    if args.speeds:
        speeds = [tuple(map(int, s.split("/"))) for s in args.speeds.split(",")]
    else:
        speeds = [(p, k) for p in range(2, 17) for k in range(1, p // 2 + 1)]

    # Queue entries: (estimated seconds, period, shift, kind, width, cell limit, seconds of the previous search)
    queue = []
    for p, k in speeds:
        for kind in args.kinds.split(","):
            if ("diag" in kind and 4 * k > p) or (kind == "glide" and p > 10):  # No diagonal ship is faster than c/4
                continue
            # Fast ships are so numerous that only the smaller ones are listed
            cells = min(args.max_cells, 100 if 4 * k >= p else 250)
            queue.append(((0.001 if p <= 10 else 30) * p, p, k, kind, FIRST_WIDTH[kind], cells, 0.05))
    heapq.heapify(queue)

    out_dir = os.path.join(ROOT, "runs", "rows-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir)
    log = open(os.path.join(out_dir, "searches.log"), "w", encoding="utf-8")
    deadline = time.monotonic() + 3600 * args.hours
    lock = threading.Lock()
    n_running = 0

    def worker(slot: int):
        nonlocal n_running
        while True:
            with lock:
                if (not queue and n_running == 0) or time.monotonic() > deadline:
                    return
                job = heapq.heappop(queue) if queue else None
                n_running += job is not None
            if job is None:
                time.sleep(1)
                continue
            _, p, k, kind, width, cells, last_seconds = job
            line, seconds = run_search(p, k, kind, width, cells, slot, args, out_dir)
            with lock:
                n_running -= 1
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if "COMPLETE" in line:
                    growth = min(20, max(1.5, seconds / last_seconds))
                    wider = width + (2 if kind in ("odd", "even") else 1)
                    if wider <= (56 if kind in ("odd", "even") else 28):  # The engine stores at most 30 cells per row
                        heapq.heappush(queue, (seconds * growth, p, k, kind, wider, cells, seconds))
                elif cells > CELL_LIMITS[-1]:
                    lower = CELL_LIMITS[CELL_LIMITS.index(cells) + 1]
                    heapq.heappush(queue, (seconds, p, k, kind, width, lower, seconds))

    threads = [threading.Thread(target=worker, args=(slot,)) for slot in range(args.slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"Done. Outputs are in {out_dir}")


if __name__ == "__main__":
    main()
