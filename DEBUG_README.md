# COMP 424:  Dev testing toolkit

## Setup

Run commands from the repository root in PowerShell with the existing Python environment (`env`). On Linux, use the corresponding virtual environment Python executable instead.

## Benchmarking (existing team tool)

```powershell
.\env\Scripts\python.exe agent_lab.py agents/bitboard_agent.py agents/baseline_alphabeta.py --quick
.\env\Scripts\python.exe agent_lab.py agents/bitboard_agent.py agents/student_agent.py --games 4 --probes 12 --seed 1000
```

Quick mode runs two seat-swapped games and six probes. Reports contain `games.jsonl`, `data.json` and `report.html`. Small samples are exploratory and not reliable strength rankings. Fresh search probes do not reproduce persistent ingame caches. Windows strict mode does not reproduce Linux sandbox enforcement.

## Game debugger (`agent_debug.py`)

Replace the example report path with your own run directory.

```powershell
.\env\Scripts\python.exe agent_debug.py reports\20261126_114313\games.jsonl --game 1
.\env\Scripts\python.exe agent_debug.py reports\20261126_114313\games.jsonl --game 1 --audit
.\env\Scripts\python.exe agent_debug.py reports\20261126_114313\games.jsonl --game 1 --ply 26 --audit --save repeated_position.json
```

Game numbers are one-based and plies are zero-based. `--player 1` or `--player 2` filters the inspected moves. Replay checks legal moves, passes, initial seeded setup and board-based outcomes. Custom initial setups are not supported. Nonboard endings cannot be independently verified by replay. Audit counts describe recorded moves (including replacements) and not agent intentions. Unsafe means immediate loss or an opponent winning reply and forced means no safe alternative at this two ply horizon. The audit is not a proof of optimal play. Repetition counts include the final state. Exported json stores the premove position.

## Bitboard correctness and performance (`test_bitboard.py`)

```powershell
.\env\Scripts\python.exe test_bitboard.py
git show 9644f17:agents/bitboard_agent.py | Out-File -Encoding ascii bitboard_previous.py
.\env\Scripts\python.exe test_bitboard.py --previous bitboard_previous.py
```

Default: 250 positions per configuration, 1,000 total. Optional `--positions` and `--seed` control sampling. All four rule combinations are tested in separate processes. Microbenchmarks exclude conversion overhead and do not measure overall playing strength.

## Search regression (`test_search.py`)

```powershell
.\env\Scripts\python.exe test_search.py
```


Constructed fixtures do not preserve standard starting inventory and are not evidence of tournament reachable failures. Synthetic clock and mocked scores isolate policies and not observed games.

## Memory diagnostics (`test_memory.py`)

```powershell
.\env\Scripts\python.exe test_memory.py
.\env\Scripts\python.exe test_memory.py --turns 50
```

Default maximum 12 agent turns but games may end earlier. Stress and gameplay use fresh processes. Optional `--seed` changes game setup. Early game endings limit long-game evidence.


## Unified Agent Lab interface

Run from the repository root:

```powershell
.\env\Scripts\python.exe agent_lab.py --diagnostics-only
.\env\Scripts\python.exe agent_lab.py agents/bitboard_agent.py agents/baseline_alphabeta.py --quick --diagnostics
.\env\Scripts\python.exe agent_lab.py --diagnostics-only --tests search
```

Optional `--diagnostic-positions` (default 250 per rule) and `--diagnostic-turns` (default 12) control the diagnostic workloads. Diagnostics target `agents/bitboard_agent.py` regardless of benchmark participants. Combined runs audit every recorded game; diagnostics-only has no game log. The report includes escaped raw diagnostic output, exit status and json records in `diagnostics.json` and `data.json`. A nonzero exit is displayed rather than aborting report generation. Existing benchmark reports can be rebuilt with `--from RUN_DIR` and saved diagnostics are retained. Diagnostic-only reports do not support benchmark rebuild. The existing standalone scripts remain usable. No competition agent changes.
