#!/usr/bin/env python3
"""
Run additional large infinite-plane board sizes using the zero-RAM AVX2 streaming
engine and merge them into data/manifest.json incrementally after each board.
"""

import json
import os
import subprocess
import sys
import time

DATA_DIR = "data"
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.json")
BINARY = "./life_cycles"

# Boards where concrete cycle count exceeds ~40k export with --symmetry --compact-json
# to keep browser JSON files compact (~2-5 MB) while preserving exact concrete counts.
SYMMETRY_BOARDS = {"14x3", "11x4", "15x3", "9x5", "12x4", "8x6", "7x7"}


def load_manifest():
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"boundary": "infinite", "datasets": []}


def save_manifest(manifest):
    manifest["generatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["datasets"].sort(key=lambda d: (d["cells"], -d["height"], d["width"]))
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def run_board(label):
    w_s, h_s = label.lower().split("x")
    w, h = int(w_s), int(h_s)
    n = w * h
    static_path = f"{DATA_DIR}/static_{label}.json"
    osc_path = f"{DATA_DIR}/oscillators_{label}.json"

    cmd = [
        BINARY,
        label,
        "--edges=infinite",
        "--streaming",
        "--compact-json",
        "--output-static",
        static_path,
        "--output-cycles",
        osc_path,
    ]

    print(f"\n>>> Starting {label} (2^{n} = {1<<n:,} states, pruned)...", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"ERROR running {label} (exit {proc.returncode})", file=sys.stderr)
        sys.exit(proc.returncode)

    static_bytes = os.path.getsize(static_path)
    osc_bytes = os.path.getsize(osc_path)
    file_bytes = static_bytes + osc_bytes
    with open(static_path, "r", encoding="utf-8") as f:
        static_data = json.load(f)
    with open(osc_path, "r", encoding="utf-8") as f:
        osc_data = json.load(f)

    periods = {}
    for c in static_data["cycles"]:
        periods[1] = periods.get(1, 0) + 1
    for c in osc_data["cycles"]:
        p = c["period"]
        periods[p] = periods.get(p, 0) + 1
    max_p = max(periods.keys(), default=0)

    entry = {
        "id": label,
        "label": f"{w}×{h}",
        "width": w,
        "height": h,
        "cells": n,
        "staticFile": static_path,
        "oscillatorsFile": osc_path,
        "staticCount": len(static_data["cycles"]),
        "oscillatorCount": len(osc_data["cycles"]),
        "staticBytes": static_bytes,
        "oscillatorBytes": osc_bytes,
        "boundary": static_data.get("boundary", "infinite"),
        "torus": False,
        "symmetryDedup": True,
        "pruned": True,
        "hasBasins": False,
        "totalStates": static_data["totalStates"],
        "uniqueConcreteCycles": static_data["uniqueConcreteCycles"],
        "uniqueSymmetryCycles": static_data["uniqueSymmetryCycles"],
        "prunedFromSmaller": static_data.get("prunedFromSmaller", 0),
        "prunedComposite": static_data.get("prunedComposite", 0),
        "elementaryCycles": len(static_data["cycles"]) + len(osc_data["cycles"]),
        "maxPeriod": max_p,
        "runtimeMs": round(elapsed * 1000.0, 2),
        "fileBytes": file_bytes,
    }

    manifest = load_manifest()
    manifest["datasets"] = [d for d in manifest["datasets"] if d["id"] != label]
    manifest["datasets"].append(entry)
    manifest["stoppedAt"] = None
    save_manifest(manifest)

    size_str = f"{file_bytes / (1024 * 1024):.2f}MB" if file_bytes >= 1024 * 1024 else f"{file_bytes / 1024:.1f}KB"
    time_str = f"{elapsed:.1f}s" if elapsed < 120 else f"{elapsed / 60:.2f}m"
    p_summary = ", ".join(f"p={p}:{cnt}" for p, cnt in sorted(periods.items()))
    print(
        f"<<< Finished {label} in {time_str}: concrete={entry['uniqueConcreteCycles']:,}, "
        f"sym={entry['uniqueSymmetryCycles']:,}, novel={entry['elementaryCycles']:,}, "
        f"maxP={max_p} [{p_summary}], file={size_str}",
        flush=True,
    )


def main():
    boards = sys.argv[1:]
    if not boards:
        print("Usage: run_extended_sweep.py 10x4 14x3 7x6 ...", file=sys.stderr)
        sys.exit(1)
    t_all = time.monotonic()
    for b in boards:
        run_board(b)
    print(f"\nBatch complete ({len(boards)} boards) in {(time.monotonic() - t_all) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
