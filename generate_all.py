#!/usr/bin/env python3
"""
Run ./life_cycles (infinite-plane strict containment, pruned of duplicates,
composites, and smaller-board patterns) across board sizes (W >= H) in ascending
order of total cells until a board size takes > 60 seconds, saving SEPARATE JSON
files for static patterns (data/static_WxH.json) and oscillating cycles
(data/oscillators_WxH.json), and writing data/manifest.json.

Options:
  --only=all|static|oscillators   Generate both (default) or only one category.
  --up-to WxH                     Sweep ALL canonical boards up to WxH (pruning
                                  later boards using earlier boards).
  --no-prune                      Keep raw unpruned patterns (disables pruning).
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

DATA_DIR = "data"
BINARY = "./life_cycles"
BOUNDARY = "infinite"
STOP_AFTER_SECONDS = 60.0
HARD_TIMEOUT_SECONDS = 180.0

DEFAULT_CANDIDATES = []
for w in range(2, 9):
    DEFAULT_CANDIDATES.append((w, 2))
for h in range(3, 7):
    for w in range(h, 14):
        if w * h <= 40:
            DEFAULT_CANDIDATES.append((w, h))
DEFAULT_CANDIDATES.sort(key=lambda wh: (wh[0] * wh[1], -wh[1]))


def boards_up_to(max_w: int, max_h: int):
    cw, ch = max(max_w, max_h), min(max_w, max_h)
    boards = [(w, h) for h in range(2, ch + 1) for w in range(h, cw + 1)]
    boards.sort(key=lambda wh: (wh[0] * wh[1], wh[1], wh[0]))
    return boards


def write_manifest(entries, stopped_at=None, pruned=True):
    manifest = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "boundary": BOUNDARY,
        "pruned": pruned,
        "stopThresholdSeconds": STOP_AFTER_SECONDS,
        "stoppedAt": stopped_at,
        "datasets": entries,
    }
    with open(os.path.join(DATA_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Generate separated static and oscillator Game of Life datasets.")
    parser.add_argument(
        "--only",
        choices=["all", "static", "oscillators"],
        default="all",
        help="Output both separate files (all), only static still lifes, or only oscillating cycles.",
    )
    parser.add_argument(
        "--up-to",
        type=str,
        default=None,
        help="Run all canonical board sizes up to WxH (e.g. 6x6 or 7x6).",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Disable smaller-board & composite pruning (export raw cycles).",
    )
    args = parser.parse_args()

    if args.up_to:
        w_s, h_s = args.up_to.lower().split("x")
        candidates = boards_up_to(int(w_s), int(h_s))
    else:
        candidates = DEFAULT_CANDIDATES

    os.makedirs(DATA_DIR, exist_ok=True)
    if args.only in ("all", "static"):
        for old in glob.glob(os.path.join(DATA_DIR, "static_*.json")):
            os.remove(old)
    if args.only in ("all", "oscillators"):
        for old in glob.glob(os.path.join(DATA_DIR, "oscillators_*.json")):
            os.remove(old)

    entries = []
    stopped_at = None
    pruned = not args.no_prune

    print(f"{'Board':>6} {'Cells':>5} {'RawSym':>7} {'Static':>7} {'Osc':>5} {'MaxP':>5} {'Time':>9}")
    print("-" * 52)

    for w, h in candidates:
        n = w * h
        label = f"{w}x{h}"
        static_path = f"{DATA_DIR}/static_{label}.json"
        osc_path = f"{DATA_DIR}/oscillators_{label}.json"

        cmd = [BINARY, label, f"--edges={BOUNDARY}"]
        if args.no_prune:
            cmd.append("--no-prune")
        if args.only in ("all", "static"):
            cmd += ["--output-static", static_path]
        if args.only in ("all", "oscillators"):
            cmd += ["--output-cycles", osc_path]
        if n >= 27:
            cmd.append("--compact-json")

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=HARD_TIMEOUT_SECONDS
            )
            elapsed = time.monotonic() - t0
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - t0
            stopped_at = {"board": label, "cells": n, "reason": f"exceeded {HARD_TIMEOUT_SECONDS:.0f}s timeout"}
            write_manifest(entries, stopped_at, pruned=pruned)
            break

        if proc.returncode != 0:
            print(f"ERROR running {label}: {proc.stderr}", file=sys.stderr)
            sys.exit(proc.returncode)

        static_data = json.load(open(static_path, encoding="utf-8")) if os.path.exists(static_path) else None
        osc_data = json.load(open(osc_path, encoding="utf-8")) if os.path.exists(osc_path) else None
        meta_src = static_data or osc_data

        static_cnt = len(static_data["cycles"]) if static_data else 0
        osc_cnt = len(osc_data["cycles"]) if osc_data else 0
        max_p = max((c["period"] for c in (osc_data["cycles"] if osc_data else [])), default=(1 if static_cnt else 0))

        entry = {
            "id": label,
            "label": f"{w}×{h}",
            "width": w,
            "height": h,
            "cells": n,
            "staticFile": static_path if static_data else None,
            "oscillatorsFile": osc_path if osc_data else None,
            "staticCount": static_cnt,
            "oscillatorCount": osc_cnt,
            "boundary": meta_src.get("boundary", BOUNDARY),
            "torus": meta_src.get("torus", False),
            "symmetryDedup": meta_src.get("symmetryDedup", pruned),
            "pruned": meta_src.get("pruned", pruned),
            "hasBasins": meta_src.get("hasBasins", False),
            "totalStates": meta_src["totalStates"],
            "repeatingStates": meta_src.get("repeatingStates"),
            "dyingStates": meta_src.get("dyingStates"),
            "escapedStates": meta_src.get("escapedStates"),
            "uniqueConcreteCycles": meta_src["uniqueConcreteCycles"],
            "uniqueSymmetryCycles": meta_src["uniqueSymmetryCycles"],
            "prunedFromSmaller": meta_src.get("prunedFromSmaller", 0),
            "prunedComposite": meta_src.get("prunedComposite", 0),
            "elementaryCycles": (static_data["elementaryCycles"] if static_data else 0)
            + (osc_data["elementaryCycles"] if osc_data else 0),
            "maxPeriod": max_p,
            "runtimeMs": round(elapsed * 1000.0, 2),
            "fileBytes": (os.path.getsize(static_path) if static_data else 0)
            + (os.path.getsize(osc_path) if osc_data else 0),
        }
        entries.append(entry)
        write_manifest(entries, stopped_at, pruned=pruned)

        time_str = f"{elapsed * 1000:.1f}ms" if elapsed < 1.0 else f"{elapsed:.2f}s"
        print(
            f"{label:>6} {n:>5} {entry['uniqueSymmetryCycles']:>7} {static_cnt:>7} {osc_cnt:>5} {max_p:>5} {time_str:>9}",
            flush=True,
        )

        if not args.up_to and elapsed > STOP_AFTER_SECONDS:
            stopped_at = {"board": label, "cells": n, "runtimeSeconds": round(elapsed, 2)}
            write_manifest(entries, stopped_at, pruned=pruned)
            break

    print(f"\nGenerated {len(entries)} split datasets in {DATA_DIR}/manifest.json.")


if __name__ == "__main__":
    main()
