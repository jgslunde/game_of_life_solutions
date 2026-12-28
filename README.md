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
About 390,000 of the ships are from a single search at c/3. They are different combinations of about 2,800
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

### Extensible ships and their cores
Some ships are chains of small pieces side by side. New ones can be made without end, by repeating a part of
them. We call a ship **extensible** if a part can be cut out so that the rest, pushed together, still flies.
What is left when nothing can be cut out any more is a **core**. Example at c/3 (both ships fly to the right):
```
36 cells      core: 25 cells
#........     #....
.##......     .##..
.##......     .##..
#........     #....
..#......     ..#..
.###.....     .###.
...#.....     ...#.
...##....     ...##
.#...#...     ..#..
..#......     .#.#.
....#.#..     .#.#.
.....###.     ...#.
.......#.     .#...
.......##     ..##.
......#..     ..##.
.....#.#.     .#...
.....#.#.
.......#.
.....#...
......##.
......##.
.....#...
```
**Why this works:** a cell feels only its direct neighbours. If a ship looks the same at two places, the part
between them can be removed, and neither side notices. For the same reason, the part can also be inserted
again and again.

**How `find_cores` does it:**
1. Simulate one period of the ship.
2. Describe every possible straight cut through the ship by its **joint**: the cells next to the cut that both
   sides need to know, in all generations. For a cut along the direction of flight, these are two rows. A cut
   across the direction of flight moves along with the ship. Its joint has two columns in each generation: those
   next to the cut in the following generation. For diagonal ships, it is four diagonals.
3. Find joints that occur twice. They may be shifted along the cut, or be some generations apart. The outer
   edges of the ship count as cuts, too.
4. Remove the part between the two places and push the rest together.
5. Do the same with every shorter ship, for all possible cuts, until nothing can be cut out.
6. If a core consists of several independent ships, go on with each of them.

**What is special about a core:** no joint occurs twice. So there is no infinite family among the cores: for a
given period and length, only a finite number of ships has no joint twice. This depends only on the ship
itself, and not on the other ships that we know.

A core can still be a chain of pieces, if all its joints are different. It can also have a smaller ship inside.
One extensible ship can have several cores, if it can be cut in different ways.

### Combinations of two smaller ships
Cut two cores in two, and join one part of the first to the other part of the second. If this gives a larger
core, the larger one is a **combination**. Example at c/3 (all three ships fly up):
```
30 cells: a combination   29 cells                  26 cells
.........|..o.......      .........|....o.....      .........|..o.......
.........|.oooo.....      .........|..ooo.ooo.      .........|.oooo.....
.........|o...oo.oo.      .........|.oo......o      .....o...|o...oo.oo.
.......o.|....o..oo.      .........|o..o...oo.      ....oooo.|....o..oo.
.....ooo.|......o..o      .......o.|..........      ...o...o.|......o..o
.oo.oo...|o.........      .....ooo.|..........      ....o.o..|o.........
.oo..o..o|..........      .oo.oo...|o.........      ........o|..........
o..o.....|..........      .oo..o..o|..........
                          o..o.....|..........
```
The exact rule:
- The cut is a straight line through the whole ship, along the direction of flight or across it. A cut across
  the direction of flight moves along with the ship. The cut can be at a different place in each ship.
- The joint must be the same in both smaller ships: the cells next to the cut, on both sides, in all
  generations. Then neither side notices the change, and the joined ship flies.
- All three ships have the same speed and period. The two smaller ones can be mirrored or start in another
  generation. They can also be the same ship.
- "Smaller" means fewer live cells, summed over one period. If two ships have the same number, the one with the
  shorter RLE counts as smaller, then the first one in alphabetical order.

**What is special about the cores that are left:** none of them can be made from two smaller cores that we know.
All other cores can be made again from them, in one or more steps.

This depends on the ships that we know. If we find new small ships, a larger ship can become a combination
later. The rule also keeps ships that can only be made from three or more smaller ones.

### The new database `found_ships_newformat/`
This will replace `found_ships/`. This folder and `data/all_found_ships.txt.xz` are not in the repository yet:
they will be added when the current search is finished.

The folder has all cores that are not combinations. Each speed has up to two files:

| File | Ships |
|---|---|
| `c3_orthogonal_unique.txt` | no smaller ship of the database is inside |
| `c3_orthogonal_extended.txt` | a smaller ship is inside, with the same cells in all generations |

Each line has the name of the ship and its cells (RLE). For extended ships, the names of the largest smaller
ships inside follow. A name is there twice if the ship is inside twice.

The name `58P5H1V0-2` means: 58 live cells, period 5, 1 column to the right and 0 rows down per period, and
number 2 of the ships for which all this is the same. Names never change. The numbers have gaps, because many
ships were removed.

`data/all_found_ships.txt.xz` has all ships that we have found, also the extensible ones and the combinations.
Each line is `period dx dy RLE`, without a name. With this file, the database can be made again if we change
the rules:
```bash
xzcat data/all_found_ships.txt.xz > all.txt
./find_cores < all.txt > cores.txt                                    # cut out all repeatable parts
./find_combinations < cores.txt > kept.txt                            # remove the combinations
./find_subships < kept.txt > inside.txt                               # find the smaller ships inside
python3 name_ships.py kept.txt inside.txt found_ships_newformat       # give names and write the files
```

## Viewer
```bash
python3 -m http.server 8000                      # then open http://localhost:8000
```
The buttons "≤ 8×8 ships" and "> 8×8 ships" show the spaceships. Above the ships, a table gives the number
of ships per size, speed and direction. Size is either the number of live cells or the longest side of the
box around the ship. The list can be sorted by both: "Fewest alive", "Most alive", "Smallest box" and
"Largest box" (by area).
