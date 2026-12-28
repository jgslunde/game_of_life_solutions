# game_of_life_solutions
Finding game of life "solutions" (repeating patterns) by brute force.

## Searching for spaceships
A spaceship is a pattern that repeats itself after some generations (its period) at another place.
Speeds are given in units of c, which is one cell per generation. For example, 2c/5 means 2 cells per
5 generations.

There are two programs. They find different kinds of ships:
- `row_search` finds **all** ships within given limits. It builds a ship row by row inside a strip of a given
  width. It drops every partial ship that breaks the rules or cannot be continued. It is best for ships that
  are small or narrow and have short periods (up to about 10; with `--front-period` up to 24).
- `engine_search` tries random combinations of small moving ships and random cells, and simulates them. If
  something new moves on and leaves nothing behind, it is a ship. It finds large ships with long periods, but
  never all of them.

```bash
make                                             # build all programs
make test                                        # run all tests

# One search: ships that move 2 cells in 5 generations, with mirror symmetry, in a strip of 15 cells
./row_search -p 5 -k 2 -w 15 --sym odd -o ships.jsonl
# One minute of simulations at c/2
./engine_search --speed c2 --seconds 60 -o ships.jsonl

# Many searches on the whole machine. The results go to runs/rows-<date>/ and runs/engines-<date>/
python3 hunt_rows.py --hours 3                   # goes on where the last run stopped
python3 hunt_rows.py --hours 3 --front           # ships with longer periods, see --front-period below
python3 hunt_engines.py --hours 1

# Test all results and add the new ships to the database in found_ships/
python3 collect_ships.py runs/rows-* runs/engines-*
# The same, and also add the smallest ships of every speed to the viewer
python3 collect_ships.py --atlas runs/rows-* runs/engines-*
```

### Options of `row_search`
`./row_search --help` lists all options. The options that select the kind of ship are:

| Option | Ships |
|---|---|
| `--sym none`, `odd`, `even` | horizontal or vertical ships; `odd` and `even` are mirror symmetric around a cell or an edge |
| `--sym gutter` | like `odd`, but the middle column is always empty. Much faster, so that wider strips are possible |
| `--sym glide` | ships that become their own mirror image after half a period (`-p` is the half period) |
| `--sideways` | short ships that can be very wide; `-w` is the length of the ship |
| `--diagonal none`, `mirror`, `glide` | diagonal ships without symmetry, mirror symmetric around the direction of travel, or glide symmetric (`-p` is half of the period). `-w` is the width across the direction of travel, counted in diagonals |
| `--shear -1` | diagonal ships that are short but can be wide; `-w` is the length, counted in steps of column + row |
| `--shear 1` | the same ships as `--diagonal none`, but slower. Also possible with `--breadth-first` |
| `--drift K` | diagonal ships in a small upright box (`K` is the same number as for `-k`); `-w` is the width of the box |
| `--front-period Q` | ships with the long period `-p` whose first rows repeat after `Q` generations already. Most known ships with long periods are like this: only their rear part needs the long period. These searches are often 10 to 1000 times faster |

The normal search method needs a computer with AVX-512 instructions. On other computers, the program uses an
older method (`--breadth-first`), which is slower and needs much more memory.

### What "COMPLETE" means
Each search ends with one line. `COMPLETE` means that the search found every ship within its limits: the
kind of ship, the strip width (`-w`), the mean number of live cells per generation (`--max-cells`), the
length (`--max-rows`) and the front (`--front-period`). `out of time` or `incomplete` means that ships can
be missing.

### Speeds of `engine_search`
| Option | Ships that are combined |
|---|---|
| `--speed c2` | the light, middle and heavy weight spaceship (c/2) |
| `--speed c12` | the switch engine, a small pattern that moves diagonally at c/12 and leaves debris behind |
| `--speed FILE` | the ships in a file, all with the same speed and period |

Several short searches give more variety than one long search, because each one follows other ideas.

### Where the ships are
- `data/spaceships_frontier.json`: the ships larger than 8x8 that the viewer shows. Only the first generation
  of each ship is stored; the viewer calculates the others.
- `found_ships/`: the database of all ships that our programs have found, see below.
- `data/found_ships_index.json`: the files of the database, the number of ships in each, and
  `completeSearches`, the limits inside which all ships were found.
- `known_ships/`: ships from public collections, with credits. They are only used to test our searches
  and are not shown in the viewer.

`collect_ships.py --atlas`, `hunt_ships.py` and `hunt_beyond_8x8.py` all add their new ships to
`data/spaceships_frontier.json` and keep the ships that are already there. `collect_ships.py` also adds
ships from this file to the database, if they are missing there.

### The database `found_ships/`
The folder has one text file per speed and nothing else. Speeds with more than 100,000 ships are split into
several files by the number of live cells, because GitHub refuses files over 100 MB. For example,
`c3_orthogonal_129-136_cells.txt` has the c/3 ships with 129 to 136 cells. `collect_ships.py` does this
automatically.

Each line is one ship: its period, its movement in one period (dx columns to the right and dy rows down) and
the cells of its first generation. For example, the glider is `4 1 1 obo$b2o$bo!`. The cells are in the usual
text format for the Game of Life (RLE): `b` is a dead cell, `o` a live cell, `$` ends a row, `!` ends the
ship, and `3o` means `ooo`.

Everything else can be calculated from this. Ships are turned so that they move right, or right and down, and
the first generation is the one with the fewest live cells. To read all ships in Python:
```python
import glob

for path in glob.glob("found_ships/*.txt"):
    for line in open(path):
        period, dx, dy, rle = line.split()
```
About 390,000 of the ships are from a single search at c/3. They are different combinations of about 6,000
small pieces side by side.

### Which ships count as different
Turned or mirrored copies of a ship, and its other generations, count as the same ship. Several ships that
only fly next to each other are not a new ship. For a pattern with two parts A and B:

| Parts | Counted as a new ship? |
|---|---|
| A and B both fly alone, and look the same alone as together | no |
| A flies alone, B only works next to A | yes, also if A is a known ship |
| Neither flies alone, they need each other | yes |
| Both fly alone, but look different together | yes |

The test uses the exact cells in all generations, so two ships may even touch and still be rejected.
`engine_search` skips the few patterns for which this test would take more than about 100 seconds.

## Viewer
```bash
python3 -m http.server 8000                      # then open http://localhost:8000
```
The buttons "≤ 8×8 ships" and "> 8×8 ships" show the spaceships. Above the ships, a table gives the number
of ships per size, speed and direction. Size is either the number of live cells or the longest side of the
box around the ship. The list can be sorted by both: "Fewest alive", "Most alive", "Smallest box" and
"Largest box" (by area).
