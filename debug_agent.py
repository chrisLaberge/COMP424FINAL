"""Inspects legal candidates and the selected move on a reproducible position"""
import json
from pathlib import Path
from toolkit_common import *

def main():
    parser=arguments(__doc__); parser.add_argument('--top',type=int,default=15); parser.add_argument('--save',type=Path)
    a=parser.parse_args(); cls,mod=setup(a); b,r,p=position(a)
    print(H.render_text(b,r)); print('Player:',p)
    if a.save: a.save.write_text(json.dumps(dict(board=b.tolist(),reserves=r.tolist(),player=p),indent=2))
    over,w,reason=H.check_endgame(b,r,p,0)
    if over or H.must_pass(b,r,p): print('Terminal/pass:',over,w,reason); return
    rows=[]
    for m in H.get_valid_moves(b,r,p):
        nb,nr=child(b,r,p,m); w=H.check_winner(nb,p)
        score=mod.evaluate(nb,nr,p) if hasattr(mod,'evaluate') else None
        threats=len(wins(nb,nr,3-p)) if not w else 0
        rows.append((m,w,score,threats))
    rows.sort(key=lambda x:(x[1]==p,x[1]!=3-p,-x[3],x[2] or 0),reverse=True)
    print('Legal moves:',len(rows)); print('move | winner | static evaluation | opponent immediate wins')
    for row in rows[:a.top]: print(*row,sep=' | ')
    m,t,valid=run_step(cls,b,r,p); print(f'Selected: {m} | {t:.6f}s | legal={valid}')
    if valid: print(H.render_text(*child(b,r,p,m)))
    if not valid or t>C.STEP_TIME_LIMIT: raise SystemExit(1)
if __name__=='__main__': main()
