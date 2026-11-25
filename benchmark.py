"""Reproducible Goblet Gobblers benchmark. Runs from the starter repo root"""
import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path
from datetime import datetime

FORFEITS = {'hard_timeout', 'crash', 'too_many_strikes', 'init_failed', 'init_timeout'}

def percentile(values, p):
    if not values:
        return None
    x = sorted(values)
    i = (len(x)-1)*p
    lo, hi = math.floor(i), math.ceil(i)
    return x[lo] + (i-lo)*(x[hi]-x[lo])

def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

def summarize(rows, moves):
    n = len(rows)
    times = [m['agent_time'] for m in moves]
    rss = [r['peak_rss_mb'] for r in rows if r['peak_rss_mb'] is not None]
    scores = [r['score'] for r in rows]
    pairs = {}
    for r in rows:
        pairs.setdefault((r['allow_moves'], r['win_length'], r['seed']), []).append(r['score'])
    blocks = [statistics.mean(v) for v in pairs.values()]
    rng = random.Random(12345)
    # Resample complete seat-swapped pairs, not individual games.
    boot = [statistics.mean(rng.choices(blocks, k=len(blocks))) for _ in range(2000)] if blocks else []
    return dict(games=n, wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                win_rate=scores.count(1)/n, score=statistics.mean(scores),
                score_ci_low=percentile(boot,.025), score_ci_high=percentile(boot,.975),
                p1_wins=sum(r['score']==1 and r['seat']==1 for r in rows),
                p2_wins=sum(r['score']==1 and r['seat']==2 for r in rows),
                strikes=sum(r['strikes'] for r in rows), forfeits=sum(r['forfeit'] for r in rows),
                recorded_moves=len(times), mean_move_s=statistics.mean(times) if times else None,
                median_move_s=percentile(times,.5), p95_move_s=percentile(times,.95),
                p99_move_s=percentile(times,.99), max_move_s=max(times,default=None),
                peak_rss_mb=max(rss,default=None))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--agent1', required=True); p.add_argument('--agent2', required=True)
    p.add_argument('--games',type=int,default=100,help='Even number of games per configuration')
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--win-length',type=int,choices=[3,4],default=4)
    p.add_argument('--allow-moves',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--all-rules',action='store_true'); p.add_argument('--strict',action='store_true')
    p.add_argument('--output',type=Path,default=Path('benchmarks/results'))
    a=p.parse_args()
    if a.games<2 or a.games%2: p.error('--games must be positive and even')
    root=Path(__file__).resolve().parent
    if not (root/'simulator.py').exists(): p.error('Place benchmark.py beside simulator.py')
    dest=a.output.resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); dest.mkdir(parents=True)
    configs=[(m,w) for m in (False,True) for w in (3,4)] if a.all_rules else [(a.allow_moves,a.win_length)]
    games=[]; moves=[]; summaries=[]
    for allow, length in configs:
        raw=dest/f'moves{int(allow)}_win{length}.jsonl'
        cmd=[sys.executable,str(root/'simulator.py'),'--player_1',a.agent1,'--player_2',a.agent2,
             '--autoplay','--autoplay_runs',str(a.games),'--seed',str(a.seed),'--win_length',str(length),
             '--allow_moves' if allow else '--no-allow_moves','--json',str(raw)]
        if a.strict: cmd.append('--strict')
        subprocess.run(cmd,cwd=root,check=True)
        records=[json.loads(line) for line in raw.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(records)!=a.games: raise RuntimeError('Incomplete simulator output')
        for i,r in enumerate(records):
            if r['seed']!=a.seed+i//2 or r['winner'] not in (0,1,2) or r.get('load_error'):
                raise RuntimeError('Unexpected game record')
            for j,spec in enumerate((a.agent1,a.agent2)):
                seat=1+(j+i%2)%2
                common=dict(allow_moves=allow,win_length=length,seed=r['seed'],game=i+1,agent_slot=j+1,agent=spec,seat=seat)
                score=.5 if r['winner']==0 else int(r['winner']==seat)
                games.append(dict(**common,score=score,reason=r['reason'],plies=r['plies'],strikes=r['strikes'][str(seat)],
                                  forfeit=int(score==0 and r['reason'] in FORFEITS),peak_rss_mb=r['max_rss_mb'][str(seat)],duration_s=r['duration_s']))
                for m in r['moves']:
                    if m['player']==seat and 'agent_time' in m:
                        moves.append(dict(**common,ply=m['ply'],agent_time=m['agent_time'],wall_time=m['wall_time'],flags=';'.join(m['flags'])))
        for j,spec in enumerate((a.agent1,a.agent2),1):
            filt=lambda r: r['agent_slot']==j and r['allow_moves']==allow and r['win_length']==length
            s=summarize([r for r in games if filt(r)],[r for r in moves if filt(r)])
            summaries.append(dict(agent_slot=j,agent=spec,allow_moves=allow,win_length=length,**s))
    write_csv(dest/'games.csv',games); write_csv(dest/'moves.csv',moves); write_csv(dest/'summary.csv',summaries)
    (dest/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2),encoding='utf-8')
    print('\nBenchmark results:',dest)
    for s in summaries:
        print(f"{s['agent']} | moves={s['allow_moves']} win={s['win_length']} | W/D/L {s['wins']}/{s['draws']}/{s['losses']} | score {s['score']:.1%} | strikes {s['strikes']}")

if __name__=='__main__': main()
