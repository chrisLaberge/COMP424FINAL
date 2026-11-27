"""Optional development diagnostics for agent_lab. It isolated subprocesses"""
import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(out, tests, seed=1000, positions=250, turns=12):
    results = []
    commands = {'bitboard': ['test_bitboard.py','--positions',str(positions),'--seed',str(seed)],
                'search': ['test_search.py'], 'memory': ['test_memory.py','--turns',str(turns),'--seed',str(seed)]}
    for name in tests:
        jobs = [commands[name]] if name != 'debug' else []
        if name == 'debug' and (out/'games.jsonl').exists():
            jobs = [['agent_debug.py',str(out/'games.jsonl'),'--game',str(i+1),'--audit'] for i,line in enumerate((out/'games.jsonl').read_text(encoding='utf-8').splitlines()) if line.strip()]
        if not jobs:
            results.append(dict(test=name,status='SKIPPED',output='No game log available.',returncode=None)); continue
        for job in jobs:
            print('Diagnostics:', ' '.join(job),flush=True)
            try:
                p = subprocess.run([sys.executable,*job],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',timeout=900)
                status = 'COMPLETED' if p.returncode==0 else 'NONZERO EXIT — inspect checks or errors'
                results.append(dict(test=name,command=job,status=status,returncode=p.returncode,output=p.stdout))
            except (OSError,subprocess.TimeoutExpired) as exc:
                results.append(dict(test=name,command=job,status='ERROR',returncode=None,output=str(exc)))
    (out/'diagnostics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    return results

def section(results):
    e=html.escape
    cards=[]
    for r in results:
        cls='ok' if r['returncode']==0 else 'bad' if r['status']!='SKIPPED' else 'muted'
        cards.append(f'<div class="card"><h3>{e(r["test"])}</h3><p class="{cls}">{e(r["status"])}</p><pre style="white-space:pre-wrap;overflow-wrap:anywhere">{e(r["output"])}</pre></div>')
    return '<h2>Development diagnostics</h2><p class="muted">Bitboard, search and memory tests target agents/bitboard_agent.py, independently of benchmark participants. Completed does not certify tournament compliance. See individual checks below.</p>'+''.join(cards)

def attach(out, report):
    path=out/'diagnostics.json'
    if not path.exists(): return
    results=json.loads(path.read_text(encoding='utf-8'))
    report.write_text(report.read_text(encoding='utf-8').replace('</main>',section(results)+'</main>',1),encoding='utf-8')
    data=out/'data.json'
    if data.exists():
        obj=json.loads(data.read_text(encoding='utf-8')); obj['diagnostics']=results; data.write_text(json.dumps(obj,indent=2),encoding='utf-8')

def standalone(out):
    report=out/'report.html'
    report.write_text('<!doctype html><html><head><meta charset="utf-8"><title>Agent Lab diagnostics</title><style>body{font:14px system-ui;background:#f6f7f9;color:#111}main{max-width:1100px;margin:auto;padding:24px}.card{background:white;padding:16px;margin:12px 0;border:1px solid #ddd;border-radius:10px}.ok{color:#15803d}.bad{color:#b91c1c}.muted{color:#666}</style></head><body><main><h1>Agent Lab diagnostics</h1></main></body></html>',encoding='utf-8')
    (out/'data.json').write_text('{}',encoding='utf-8'); attach(out,report); return report
