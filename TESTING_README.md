# COMP424 development toolkit
Use Python 3.11 and the existing requirements.txt. Commands below use the Windows virtual environment.

```powershell
.\env\Scripts\python.exe benchmark.py --agent1 greedy_agent --agent2 random_agent --games 10
.\env\Scripts\python.exe benchmark.py --agent1 student_agent --agent2 greedy_agent --games 100 --all-rules
.\env\Scripts\python.exe benchmark.py --agent1 student_agent --agent2 greedy_agent --games 10 --strict
.\env\Scripts\python.exe debug_agent.py --seed 1000 --plies 4 --save position.json
.\env\Scripts\python.exe debug_agent.py --position position.json
.\env\Scripts\python.exe test_agent.py --win-length 4
.\env\Scripts\python.exe test_agent.py --win-length 3 --no-allow-moves
.\env\Scripts\python.exe profile_agent.py --seed 1000 --python-profile
.\env\Scripts\python.exe profile_agent.py --seed 1000 --allocations
.\env\Scripts\python.exe optimize_weights.py --small 5 10 --medium 20 --large 30 40 --games 10
.\env\Scripts\python.exe analyze_results.py benchmarks/results benchmarks/weight_trials
```

