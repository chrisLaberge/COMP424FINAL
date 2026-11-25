"""Profiles the current minimax agent using temporary module wrappers"""
import cProfile
import pstats
import tracemalloc
from toolkit_common import *

def main():
    parser=arguments(__doc__); parser.add_argument('--python-profile',action='store_true'); parser.add_argument('--allocations',action='store_true'); a=parser.parse_args()
    cls,mod=setup(a); b,r,p=position(a)
    if H.check_endgame(b,r,p,0)[0] or H.must_pass(b,r,p): raise SystemExit('Position is terminal or pass')
    counts={'minimax_calls':0,'evaluate_calls':0,'completed_depth':0,'attempted_depth':0}; originals={}
    def wrap(name):
        original=getattr(mod,name); originals[name]=original
        def counted(*args,**kwargs):
            if name=='search_root': counts['attempted_depth']=args[1]
            else: counts[name+'_calls']+=1
            result=original(*args,**kwargs)
            if name=='search_root': counts['completed_depth']=args[1]
            return result
        setattr(mod,name,counted)
    for name in ('minimax','evaluate','search_root'):
        if hasattr(mod,name): wrap(name)
    profiler=cProfile.Profile()
    try:
        if a.allocations: tracemalloc.start()
        if a.python_profile: profiler.enable()
        m,t,valid=run_step(cls,b,r,p)
    finally:
        if a.python_profile: profiler.disable()
        if a.allocations:
            _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); print('Peak traced Python allocations MiB:',peak/2**20)
        for name,fn in originals.items(): setattr(mod,name,fn)
    print('Move:',m,'legal:',valid,'seconds:',t); print(json.dumps(counts,indent=2))
    if a.python_profile: pstats.Stats(profiler).strip_dirs().sort_stats('cumulative').print_stats(20)
    print('Instrumentation adds overhead and allocation peak is not process RSS. Zero depth may mean immediate win or unsupported agent.')
if __name__=='__main__': main()
