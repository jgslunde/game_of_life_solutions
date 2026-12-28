"""Gives every ship a name and writes the ship database, with one file for each speed and class.

An extended ship has a smaller ship of our database inside it, with the same cells in all
generations. A unique ship has none. The README explains which ships are in the database.

A name like 58P5H1V0-2 means: 58 live cells in the first generation, period 5, moves by 1 column and
0 rows in one period, number 2 of the ships for which all this is the same. Names never change. New
ships get the next free numbers. data/ship_name_numbers.json has the highest number of each kind, so
that the names of ships that have been removed are not used again.

Each line of the files is one ship:
    unique:    name RLE
    extended:  name RLE names of the largest smaller ships inside (twice if a ship is inside twice)

Usage:  xzcat data/all_found_ships.txt.xz > all.txt              # 800,000 ships
        ./find_cores < all.txt > cores.txt                       # 6 core hours
        ./find_combinations < cores.txt > kept.txt               # 1 core hour
        ./find_subships < kept.txt > inside.txt                  # 1 core hour
        python3 name_ships.py kept.txt inside.txt found_ships_newformat
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

from hunt_beyond_8x8 import ROOT, speed_label
from known_ships.import_known_ships import parse_rle

NUMBERS = f"{ROOT}/data/ship_name_numbers.json"


def main():
    ships_path, inside_path, folder = sys.argv[1:]
    ships = [line.split() for line in open(ships_path, encoding="utf-8")]
    inside = [[int(k) for k in line.split()] for line in open(inside_path, encoding="utf-8")]
    if len(ships) != len(inside):
        sys.exit("The two files do not have the same number of lines")

    # Names that were given before
    names = {}  # {(name without number, RLE): name}
    last_number = Counter(json.load(open(NUMBERS)) if os.path.exists(NUMBERS) else {})
    old_paths = glob.glob(f"{folder}/*.txt")
    for path in old_paths:
        for line in open(path, encoding="utf-8"):
            name, rle = line.split()[:2]
            kind, number = name.split("-")
            names[kind, rle] = name
            last_number[kind] = max(last_number[kind], int(number))

    # New names, starting with the ships that have the shortest RLE
    cells = [parse_rle(rle) for _, _, _, rle in ships]
    kinds = [f"{len(c)}P{period}H{dx}V{dy}" for c, (period, dx, dy, _) in zip(cells, ships)]
    for kind, (_, _, _, rle) in sorted(zip(kinds, ships), key=lambda s: (len(s[1][3]), s[1][3])):
        if (kind, rle) not in names:
            last_number[kind] += 1
            names[kind, rle] = f"{kind}-{last_number[kind]}"

    files = defaultdict(list)  # {file name: [(period, RLE, line), ...]}
    for k, (period, dx, dy, rle) in enumerate(ships):
        smaller = " ".join(names[kinds[i], ships[i][3]] for i in inside[k])
        file = speed_label(int(dx), int(dy), int(period)).replace("/", "")
        file = file.replace(" orth", "_orthogonal").replace(" diag", "_diagonal")
        file += "_extended" if smaller else "_unique"
        line = f"{names[kinds[k], rle]} {rle} {smaller}".strip() + "\n"
        files[f"{folder}/{file}.txt"].append((int(period), rle, line))

    os.makedirs(folder, exist_ok=True)
    for path, group in sorted(files.items()):
        with open(f"{path}.tmp", "w", encoding="utf-8") as f:
            # Similar ships are close together, so that git can store them in less space
            f.writelines(line for _, _, line in sorted(group))
        os.replace(f"{path}.tmp", path)  # The old file is kept until the new one is ready
        size = os.path.getsize(path) / 1e6
        print(f"{len(group):7d} ships  {size:6.1f} MB  {path}"
              + "  WARNING: GitHub refuses files over 100 MB" * (size > 90))
    for path in set(old_paths) - files.keys():  # Files without any ships now
        os.remove(path)
    with open(NUMBERS, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(last_number.items())), f, indent=0)


if __name__ == "__main__":
    main()
