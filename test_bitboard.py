"""Differential tests"""
import argparse
import importlib.util
import itertools
import random
import subprocess
import sys
import time
from pathlib import Path


def worker(args):
    import constants as C
    C.configure_rules(allow_moves=bool(args.worker[0]), win_length=args.worker[1])
    import helpers as H
    import numpy as np
    import agents
    from store import AGENT_REGISTRY
    def load(path, name):
        saved = AGENT_REGISTRY.copy()
        try:
            AGENT_REGISTRY.pop('student_agent', None)
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        finally:
            AGENT_REGISTRY.clear(); AGENT_REGISTRY.update(saved)
    B = load(Path('agents/bitboard_agent.py'), 'tested_bitboard')
    old = load(args.previous, 'previous_bitboard') if args.previous else None
    def cover(sizes, reserve):
        available = list(reserve)
        for s in sorted(sizes, reverse=True):
            for t in range(2, s, -1):
                if available[t]:
                    available[t] -= 1; break
            else:
                return False
        return True
    def require(ok, label, context):
        if not ok:
            raise AssertionError(f'{label}: {context}')
    if args.worker == [0, 3]:
        for mask in range(65536):
            require(tuple(B.occupied_squares(mask)) == tuple(i for i in range(16) if mask & (1<<i)), 'lookup', mask)
        n = 0
        for k in range(5):
            for sizes in itertools.product(range(3), repeat=k):
                masks = [sum(1<<i for i,s in enumerate(sizes) if s==t) for t in range(3)]
                for reserve in itertools.product(range(4), repeat=3):
                    require(B.can_cover_line((1<<k)-1,*masks,reserve)==cover(sizes,reserve),'cover',(sizes,reserve)); n+=1
        print(f'PASS lookup: 65536 masks; cover: {n} cases',flush=True)
    def reference_eval(board,reserves,player):
        owners,sizes=H.top_view(board)
        def score(p):
            total=0
            for line in H.LINES[C.WIN_LENGTH]:
                if any(owners[r,c]==C.OBSTACLE for r,c in line): continue
                mine=[int(sizes[r,c]) for r,c in line if owners[r,c]==p]
                blockers=[int(sizes[r,c]) for r,c in line if owners[r,c]==3-p]
                if mine and cover(blockers,reserves[p]):
                    total += __import__('math').prod(10*(s+1) for s in mine)
            return total
        return score(player)-score(3-player)
    rng=random.Random(args.seed); count=0; game=0; transitions=0; samples=[]
    while count<args.positions:
        seed=args.seed+game; game+=1
        board,res,_,_=H.new_game(seed); player=1
        for ply in range(C.MAX_PLIES):
            if H.check_endgame(board,res,player,ply)[0]: break
            p,o=B.to_bitboards(board); r=res.tolist(); lines=B.get_winnable_lines(o)
            ctx=f'seed={seed}, ply={ply}, rules={args.worker}'
            expected=[0]*6; obstacle=0
            for i,j,s in itertools.product(range(4),range(4),range(3)):
                owner=int(board[i,j,s]); bit=1<<(4*i+j)
                if owner==C.OBSTACLE: obstacle|=bit
                elif owner in (1,2): expected[(owner-1)*3+s]|=bit
            require(p==expected and o==obstacle,'conversion',ctx)
            for side in (1,2):
                legal=H.get_valid_moves(board,res,side); moves=B.bitboard_moves(p,o,r,side)
                require(len(moves)==len(legal) and set(map(B.to_move,moves))==set(legal),'moves',ctx)
                require(B.bitboard_winner(p,lines,side)==H.check_winner(board,side),'winner',ctx)
                require(B.bitboard_evaluate(p,r,lines,side)==reference_eval(board,res,side),'evaluation',ctx)
                if old: require(B.bitboard_evaluate(p,r,lines,side)==old.bitboard_evaluate(p,r,lines,side),'old evaluation',ctx)
                for m in moves:
                    b2,r2=board.copy(),res.copy(); H.execute_move(b2,r2,side,B.to_move(m))
                    p2,rr=B.bitboard_play(p,r,side,m)
                    require((p2,o)==B.to_bitboards(b2) and rr==r2.tolist(),'transition', (ctx,m))
                    require(B.bitboard_winner(p2,lines,side)==H.check_winner(b2,side),'child winner',(ctx,m)); transitions+=1
            if len(samples)<100: samples.append((board.copy(),res.copy(),p,o,r,lines,player))
            count+=1
            if count>=args.positions: break
            legal=H.get_valid_moves(board,res,player)
            if legal: H.execute_move(board,res,player,rng.choice(legal))
            player=3-player
    print(f'PASS rules={args.worker}: {count} positions, {transitions} transitions',flush=True)
    def bench(fn):
        times=[]
        for _ in range(3):
            start=time.perf_counter()
            for _ in range(10):
                for sample in samples: fn(*sample)
            times.append(time.perf_counter()-start)
        return sorted(times)[1]
    for name,ref,new in [
        ('moves',lambda b,r,p,o,rr,l,s:H.get_valid_moves(b,r,s),lambda b,r,p,o,rr,l,s:B.bitboard_moves(p,o,rr,s)),
        ('winner',lambda b,r,p,o,rr,l,s:H.check_winner(b,s),lambda b,r,p,o,rr,l,s:B.bitboard_winner(p,l,s)),
        ('evaluation',lambda b,r,p,o,rr,l,s:reference_eval(b,r,s),lambda b,r,p,o,rr,l,s:B.bitboard_evaluate(p,rr,l,s))]:
        t=bench(ref); u=bench(new); print(f'{name}: reference {t:.4f}s, bitboard {u:.4f}s, {t/u:.2f}x',flush=True)
    if old:
        t=bench(lambda b,r,p,o,rr,l,s:old.bitboard_evaluate(p,rr,l,s)); u=bench(lambda b,r,p,o,rr,l,s:B.bitboard_evaluate(p,rr,l,s)); print(f'Old/new bitboard evaluation: {t/u:.2f}x',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--positions',type=int,default=250,help='positions per rule configuration')
    parser.add_argument('--seed',type=int,default=1000)
    parser.add_argument('--previous',type=Path,help='optional previous bitboard source file')
    parser.add_argument('--worker',nargs=2,type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.positions<1: parser.error('positions must be positive')
    if args.worker: worker(args)
    else:
        for am,wl in itertools.product((0,1),(3,4)):
            cmd=[sys.executable,__file__,'--positions',str(args.positions),'--seed',str(args.seed),'--worker',str(am),str(wl)]
            if args.previous: cmd+=['--previous',str(args.previous.resolve())]
            subprocess.run(cmd,check=True)
        print('All Rule Configurations Passed')
