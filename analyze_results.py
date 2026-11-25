"""Compares benchmark summaries and generate plots"""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('paths',nargs='+',type=Path); p.add_argument('--output',type=Path,default=Path('benchmarks/analysis')); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    files=sorted(set(f for path in a.paths for f in ([path] if path.is_file() else path.rglob('summary.csv')))); rows=[]
    for f in files:
        with f.open(newline='',encoding='utf-8') as stream:
            for row in csv.DictReader(stream): rows.append(dict(experiment=str(f.parent),**row))
    if not rows: p.error('No summary.csv files found')
    with (a.output/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for metric,label in [('score','Tournament score'),('mean_move_s','Mean recorded move time (s)')]:
        selected=[r for r in rows if r.get(metric) not in ('',None)]; fig,ax=plt.subplots(figsize=(10,max(3,len(selected)*.45)))
        labels=[f"{i+1}: {Path(r['agent']).stem} | moves={r['allow_moves']} | win={r['win_length']}" for i,r in enumerate(selected)]; vals=[float(r[metric]) for r in selected]; ax.barh(range(len(vals)),vals); ax.set_yticks(range(len(vals)),labels); ax.invert_yaxis(); ax.set_xlabel(label)
        if metric=='score':
            ax.set_xlim(0,1); ax.errorbar(vals,range(len(vals)),xerr=[[max(0,v-float(r['score_ci_low'])) for v,r in zip(vals,selected)],[max(0,float(r['score_ci_high'])-v) for v,r in zip(vals,selected)]],fmt='none',ecolor='black',capsize=3)
        fig.tight_layout(); fig.savefig(a.output/(metric+'.png'),dpi=180); plt.close(fig)
    print('Results:',a.output)
if __name__=='__main__': main()
