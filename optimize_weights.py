"""Generates isolated agent variants and benchmarks each against a fixed opponent"""
import argparse, ast, itertools, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path,default=Path('agents/student_agent.py')); p.add_argument('--opponent',default='greedy_agent'); p.add_argument('--games',type=int,default=10); p.add_argument('--seed',type=int,default=1000); p.add_argument('--small',type=int,nargs='+',default=[10]); p.add_argument('--medium',type=int,nargs='+',default=[20]); p.add_argument('--large',type=int,nargs='+',default=[30]); p.add_argument('--all-rules',action='store_true'); p.add_argument('--strict',action='store_true'); a=p.parse_args()
    if a.games<2 or a.games%2: p.error('games must be positive and even')
    source=a.source.read_text(encoding='utf-8'); needle='(line_sizes[i] + 1) * 10'
    if source.count(needle)!=1: p.error('Current evaluation expression not found exactly once. Please update variant generator for changed agent')
    root=Path('benchmarks/weight_trials'); root.mkdir(parents=True,exist_ok=True)
    for w in itertools.product(a.small,a.medium,a.large):
        if not 0<w[0]<=w[1]<=w[2]: continue
        name='weights_'+'_'.join(map(str,w)); path=root/(name+'.py'); code=source.replace(needle,f'{w!r}[line_sizes[i]]'); ast.parse(code); path.write_text(code,encoding='utf-8')
        cmd=[sys.executable,'benchmark.py','--agent1',str(path),'--agent2',a.opponent,'--games',str(a.games),'--seed',str(a.seed),'--output',str(root/name)]
        if a.all_rules: cmd.append('--all-rules')
        if a.strict: cmd.append('--strict')
        subprocess.run(cmd,check=True)
    print('Compare summaries with analyze_results.py then validate finalists on fresh seeds and opponents.')
if __name__=='__main__': main()
