"""Search regression tests. The failures are reported and not patched"""
import argparse
import importlib.util
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def worker(args):
    import constants as C
    C.configure_rules(allow_moves=bool(args.worker[0]), win_length=args.worker[1])
    import helpers as H
    import agents
    from store import AGENT_REGISTRY
    AGENT_REGISTRY.pop('student_agent', None)
    spec = importlib.util.spec_from_file_location('tested_search', Path('agents/bitboard_agent.py'))
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    failures = 0
    passed = 0
    skipped = 0
    def report(name, actual, expected):
        nonlocal failures, passed
        ok = actual == expected
        failures += not ok
        passed += ok
        print(f'{"PASS" if ok else "FAIL"} {name}: actual={actual}, expected={expected}', flush=True)
    def setup(board, me):
        p,o = B.to_bitboards(board)
        a = B.BitboardAgent(); a.me=me; a.obstacle=o; a.win_lines=B.get_winnable_lines(o)
        a.deadline=time.perf_counter()+30; a.nodes=0; a.killers={}; a.history=defaultdict(int)
        return a,p
    def reference(b,r,side,me,depth,ply):
        over,w,_=H.check_endgame(b,r,side,ply)
        if over: return 0 if not w else B.WIN_SCORE if w==me else -B.WIN_SCORE
        if depth==0:
            p,o=B.to_bitboards(b); return B.bitboard_evaluate(p,r.tolist(),B.get_winnable_lines(o),me)
        moves=H.get_valid_moves(b,r,side)
        if not moves: return reference(b,r,3-side,me,depth-1,ply+1)
        scores=[]
        for m in moves:
            bb,rr=b.copy(),r.copy(); H.execute_move(bb,rr,side,m)
            scores.append(reference(bb,rr,3-side,me,depth-1,ply+1))
        return (max if side==me else min)(scores)
    def search(b,r,side,depth,ply,me=None):
        me=side if me is None else me
        a,p=setup(b,me)
        a.turns_played=ply//2+1
        return a.minimax(p,r.tolist(),depth,-float('inf'),float('inf'),side)
    rng=random.Random(424); cases={}; samples=[]
    for seed in range(1000,1300):
        b,r,_,_=H.new_game(seed); side=1
        for ply in range(C.MAX_PLIES+1):
            over,w,reason=H.check_endgame(b,r,side,ply)
            if reason in ('exhausted','no_moves'): cases.setdefault(reason,(b.copy(),r.copy(),side,ply))
            if over: break
            moves=H.get_valid_moves(b,r,side)
            if not moves: cases.setdefault('pass',(b.copy(),r.copy(),side,ply))
            if len(samples)<6 and ply in (4,8,12): samples.append((b.copy(),r.copy(),side,ply))
            if moves: H.execute_move(b,r,side,rng.choice(moves))
            side=3-side
        if len(samples)>=6 and (C.ALLOW_MOVES or 'exhausted' in cases): break
    # Constructed referee fixtures: deliberately not claimed reachable from a standard start.
    b,r,_,_=H.new_game(1000)
    r[:]=0
    if not C.ALLOW_MOVES:
        r[2,0]=1
        assert H.must_pass(b,r,1)
        assert H.check_endgame(b,r,1,0)==(False,0,'')
        for depth in (0,1,2):
            report(f'constructed mandatory pass depth={depth}',search(b,r,1,depth,0),reference(b,r,1,1,depth,0))
        r[:]=0
        assert H.check_endgame(b,r,1,0)==(True,0,'exhausted')
        for depth in (0,1):
            report(f'constructed exhaustion depth={depth}',search(b,r,1,depth,0),0)
    else:
        r[2,0]=1
        assert H.check_endgame(b,r,1,0)==(True,2,'no_moves')
        for depth in (0,1):
            report(f'constructed no-move loss depth={depth}',search(b,r,1,depth,0),-B.WIN_SCORE)
    if 'exhausted' in cases:
        b,r,s,ply=cases['exhausted']
        for depth in (0,1):
            report(f'reachable exhaustion depth={depth}',search(b,r,s,depth,ply),reference(b,r,s,s,depth,ply))
    elif not C.ALLOW_MOVES:
        skipped += 1
        print('SKIP reachable exhaustion: no fixture found')
    for i,(b,r,s,ply) in enumerate(samples):
        a,p=setup(b,s); rr=r.tolist(); expected=reference(b,r,s,s,2,ply)
        actual=a.minimax(p,rr,2,-float('inf'),float('inf'),s)
        report(f'alpha-beta sample {i+1}',actual,expected)
        report(f'TT repeat sample {i+1}',a.minimax(p,rr,2,-float('inf'),float('inf'),s),expected)
        for lo,hi in [(expected-2,expected-1),(expected+1,expected+2)]:
            a,p=setup(b,s); score=a.minimax(p,rr,2,lo,hi,s)
            report(f'TT bound sample {i+1} window {lo}:{hi}',score>=hi if expected>=hi else score<=lo,True)
            report(f'TT full-window recovery {i+1}',a.minimax(p,rr,2,-float('inf'),float('inf'),s),expected)
    # A reachable nonterminal board, with the clock set to the last ply.
    b,r,s,_=samples[0]; a,p=setup(b,s); a.turns_played=(C.MAX_PLIES-1)//2
    children=[(m,*B.bitboard_play(p,r.tolist(),s,m)) for m in B.bitboard_moves(p,a.obstacle,r.tolist(),s)]
    expected=reference(b,r,s,s,1,C.MAX_PLIES-1)
    report('last-ply root score (synthetic clock)',a.search_root(children,1)[1],expected)
    # Isolate root score policy with controlled minimax returns, not a real forced-win proof.
    if hasattr(B,'REP_PENALTY') and len(children)>=2:
        a,p=setup(b,s); first,second=children[:2]
        key=B.position_key(first[1],first[2],3-s); a.history_seen[key]=11
        a.minimax=lambda pieces,reserves,*unused: B.WIN_SCORE if B.position_key(pieces,reserves,3-s)==key else 0
        report('root repetition policy (mock forced win vs draw)',a.search_root([first,second],2)[0]==first[0],True)
    print(f'RULES {args.worker}: {passed} passed, {failures} failed, {skipped} skipped',flush=True)
    return int(bool(failures))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--worker',nargs=2,type=int)
    args=parser.parse_args()
    if args.worker: sys.exit(worker(args))
    codes=[subprocess.run([sys.executable,__file__,'--worker',str(m),str(w)]).returncode for m in (0,1) for w in (3,4)]
    print(f'Configurations with failures: {sum(c!=0 for c in codes)}/4'); sys.exit(int(any(codes)))
