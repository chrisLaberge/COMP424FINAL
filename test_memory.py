"""Memory diagnostics"""
import argparse
import gc
import importlib.util
import os
import random
import subprocess
import sys
import time
from pathlib import Path


def rss():
    if sys.platform == 'win32':
        import ctypes as c
        from ctypes import wintypes as w
        class Counters(c.Structure):
            _fields_ = [('cb', w.DWORD), ('PageFaultCount', w.DWORD)] + [(n,c.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        k=c.WinDLL('kernel32'); p=c.WinDLL('psapi')
        k.GetCurrentProcess.restype=w.HANDLE
        p.GetProcessMemoryInfo.argtypes=[w.HANDLE,c.POINTER(Counters),w.DWORD]
        v=Counters(); v.cb=c.sizeof(v)
        if not p.GetProcessMemoryInfo(k.GetCurrentProcess(),c.byref(v),v.cb): raise OSError('GetProcessMemoryInfo failed')
        return v.WorkingSetSize,v.PeakWorkingSetSize
    if sys.platform.startswith('linux'):
        with open('/proc/self/status') as f:
            d={line.split(':')[0]:line.split(':')[1].strip() for line in f if ':' in line}
        return int(d['VmRSS'].split()[0])*1024,int(d['VmHWM'].split()[0])*1024
    raise RuntimeError('Memory measurement supported on Windows and Linux only')


def report(label):
    current,peak=rss(); print(f'{label}: RSS={current/1e6:.2f} MB, peak={peak/1e6:.2f} MB',flush=True); return current


def load():
    import constants as C
    C.configure_rules(allow_moves=True,win_length=4)
    import helpers as H
    import agents
    from store import AGENT_REGISTRY
    AGENT_REGISTRY.pop('student_agent',None)
    report('Framework baseline')
    spec=importlib.util.spec_from_file_location('memory_agent',Path('agents/bitboard_agent.py'))
    B=importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
    report('After bitboard import')
    print(f'Lookup table list + tuple storage: {(sys.getsizeof(B.SQUARES_IN)+sum(map(sys.getsizeof,B.SQUARES_IN)))/1e6:.2f} MB (excludes shared integers)')
    return C,H,B


def worker(args):
    C,H,B=load(); a=B.BitboardAgent(); baseline=report('Empty agent')
    print(f'Configured TT threshold: {B.TT_MAX_ENTRIES:,}; nominal limit: {C.MEMORY_LIMIT_MB} MB')
    if args.worker=='stress':
        rng=random.Random(424); target=B.TT_MAX_ENTRIES+1
        checkpoints=sorted(set([target//4,target//2,3*target//4,target-1,target]))
        for n in checkpoints:
            while len(a.tt)<n:
                pieces=[rng.randrange(65536) for _ in range(6)]
                reserves=[[0]*3,[rng.randrange(4) for _ in range(3)],[rng.randrange(4) for _ in range(3)]]
                key=B.position_key(pieces,reserves,rng.randrange(1,3))
                a.tt[key]=(rng.randrange(1,21),rng.randrange(-10000000,10000001),rng.randrange(3),(rng.randrange(-1,16),rng.randrange(16),rng.randrange(3)))
            current=report(f'TT {len(a.tt):,} entries'); print(f'  RSS delta: {(current-baseline)/1e6:.2f} MB')
        # Real step on a fresh board: no immediate win, so threshold check runs.
        b,r,_,_=H.new_game(args.seed); a.step(b,r,1,2)
        print(f'Entries after real step from over-threshold table: {len(a.tt):,}')
        report('After threshold-triggering step'); a.tt.clear(); gc.collect(); report('After explicit clear + GC')
        print('Synthetic keys are not legal positions; this measures allocation, not game correctness.')
    else:
        rng=random.Random(args.seed); b,r,_,_=H.new_game(args.seed); max_tt=0
        for ply in range(min(args.turns*2,C.MAX_PLIES)):
            side=1+ply%2; over,w,reason=H.check_endgame(b,r,side,ply)
            if over: print(f'Game ended: {reason}, winner={w}'); break
            moves=H.get_valid_moves(b,r,side)
            if not moves: continue
            if side==1:
                start=time.perf_counter(); move=a.step(b.copy(),r.copy(),1,2)
                if move not in moves: raise RuntimeError(f'Illegal move at ply {ply}')
                max_tt=max(max_tt,len(a.tt)); report(f'Ply {ply}: TT={len(a.tt):,}, step={time.perf_counter()-start:.3f}s')
            else: move=rng.choice(moves)
            H.execute_move(b,r,side,move)
        print(f'Maximum observed post-step TT entries: {max_tt:,}')
    _,peak=rss(); print(f'Peak RSS vs nominal limit: {peak/1e6:.2f}/{C.MEMORY_LIMIT_MB} MB; '+('BELOW' if peak/1e6<C.MEMORY_LIMIT_MB else 'AT/ABOVE'))
    print('Diagnostic only: RSS is not the Linux sandbox enforcement metric since TT threshold is not a hard cap.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--turns',type=int,default=12); p.add_argument('--seed',type=int,default=1000); p.add_argument('--worker',choices=['stress','game']); args=p.parse_args()
    if args.turns<1: p.error('--turns must be positive')
    if args.worker: worker(args); return
    for mode in ('stress','game'):
        print(f'\n=== {mode.upper()} (fresh process) ===',flush=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',mode,'--turns',str(args.turns),'--seed',str(args.seed)],check=True)

if __name__=='__main__': main()
