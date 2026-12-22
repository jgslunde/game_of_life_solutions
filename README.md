# game_of_life_solutions
Finding game of life "solutions" (repeating patterns) by brute force.

## Searching for spaceships
A spaceship is a pattern that repeats itself after some generations (its period) at another place.
Speeds are given in units of c, which is one cell per generation. For example, 2c/5 means 2 cells per
5 generations.

`row_search` builds a ship row by row inside a strip of a given width. It drops every partial ship that
breaks the rules or cannot be continued.

```bash
make                                             # build all programs
make test                                        # run all tests

# One search: ships that move 2 cells in 5 generations, with mirror symmetry, in a strip of 15 cells
./row_search -p 5 -k 2 -w 15 --sym odd -o ships.jsonl

# Many searches on the whole machine, for 3 hours. The results go to runs/rows-<date>/
python3 hunt_rows.py --hours 3

# Test all results, remove duplicates and write found_ships/found_ships.json
python3 collect_ships.py runs/rows-*
# The same, and also add the smallest ships of every speed to the viewer
python3 collect_ships.py --atlas runs/rows-*
```

`./row_search --help` lists all options. The options that select the kind of ship are:

| Option | Ships |
|---|---|
| `--sym none`, `odd`, `even` | horizontal or vertical ships; `odd` and `even` are mirror symmetric around a cell or an edge |
| `--sym glide` | ships that become their own mirror image after half a period (`-p` is the half period) |
| `--sideways` | short ships that can be very wide; `-w` is the length of the ship |
| `--shear 1` | diagonal ships that are narrow; `-w` is the width across the direction of travel |
| `--shear -1` | diagonal ships that are short but can be wide; `-w` is the length, counted in steps of column + row |
| `--drift K` | diagonal ships in a small upright box (`K` is the same number as for `-k`); `-w` is the width of the box |

### What "COMPLETE" means
Each search ends with one line. `COMPLETE` means that the search found every ship within its limits: the
kind of ship, the strip width (`-w`), the mean number of live cells per generation (`--max-cells`) and
the length (`--max-rows`). `incomplete` means that there were too many partial ships and some were
dropped, so ships can be missing. `COMPLETE (not all combinations of parts tried)` means that no partial
ship was dropped, but that some finished ships were not written out, because they can be put together in
too many ways.

### Where the ships are
- `data/spaceships_frontier.json`: the ships larger than 8x8 that the viewer shows.
- `found_ships/found_ships.json`: all ships found with `row_search`, one per line. `completeSearches`
  lists the limits inside which this list has all ships.
- `known_ships/`: ships from public collections, with credits. They are only used to test our searches
  and are not shown in the viewer.

`collect_ships.py --atlas`, `hunt_ships.py` and `hunt_beyond_8x8.py` all add their new ships to
`data/spaceships_frontier.json` and keep the ships that are already there.

## Viewer
```bash
python3 -m http.server 8000                      # then open http://localhost:8000
```
The buttons "≤ 8×8 ships" and "> 8×8 ships" show the spaceships. Above the ships, a table gives the number
of ships per size, speed and direction. Size is either the number of live cells or the longest side of the
box around the ship. The list can be sorted by both: "Fewest alive", "Most alive", "Smallest box" and
"Largest box" (by area).
