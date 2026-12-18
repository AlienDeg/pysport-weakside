# report

One game as a report a coach or an analyst can read, and the same tables as JSON.

```bash
python -m report.table 188630       # score every read of the game (10-17 min)  -> report/data/moves_188630.parquet
python -m report.build 188630       # -> report/out/188630.html and 188630.json
python -m report.markings           # what each SkillCorner marking buys        -> report/out/markings.csv
```

| File | Role |
|---|---|
| `table.py` | The scoring table: one row per read and off-ball attacker (columns in its docstring). Everything else reads it. |
| `context.py` | SkillCorner's markings (screens, picks, handoffs, drives, closeouts) as boolean columns on that table. |
| `sections.py` | The report's sections, one function each, listed in `SECTIONS`. |
| `build.py` | Runs the sections and writes the HTML page and the JSON. |
| `markings.py` | The table of what each marking adds over tracking alone. |

## Extending

* **A section:** a function `(table, game) -> DataFrame or None` in `sections.py`, plus a line in `SECTIONS`.
* **A marking:** a line in `context.MARKINGS` (event table, player field, whose role, start and end frame).
* **A row of the markings table:** a function in `markings.py` returning the score with and without it.

## Not built yet

* `sections.cut_timing` needs `python -m analysis.when` to have run; until then the report leaves it out.
* `markings.passes` returns nothing, so its row reads "not measured". A possible extension: fit the pass model on
  passes found in the tracking as a change of ball holder, and compare it with the one fitted on marked passes.
* Players are named as in SkillCorner's game file. Values are expected points per read, from models fitted on 10
  Liga ACB games; the best move is the best of about 75, so gains are upper bounds.
