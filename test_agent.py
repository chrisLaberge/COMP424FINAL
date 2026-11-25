"""Tactical regression tests. Failures are reported and not hidden"""
from toolkit_common import *

def fixture(pieces):
    b=np.zeros((4,4,3),dtype=np.int8); b[3,3,:]=C.OBSTACLE
    r=np.zeros((3,3),dtype=np.int8); r[1:]=[3,3,2]
    for row,col,size,p in pieces:
        b[row,col,size]=p; r[p,size]-=1
    assert np.all(r>=0)
    return b,r

def main():
    a=arguments(__doc__).parse_args(); cls,mod=setup(a); n=a.win_length
    tests=[]
    b,r=fixture([(0,i,0,1) for i in range(n-1)])
    tests.append(('immediate win',b,r,lambda nb,nr:H.check_winner(nb,1)==1))
    b,r=fixture([(0,i,0,2) for i in range(n-1)])
    tests.append(('block immediate threat',b,r,lambda nb,nr:H.check_winner(nb,1)==1 or (H.check_winner(nb,1)==0 and not wins(nb,nr,2))))
    if a.allow_moves:
        b,r=fixture([(0,i,0,2) for i in range(n-1)]+[(0,n-1,1,2),(0,n-1,2,1)])
        m=H.Move((0,n-1),(2,2),2)
        assert H.check_move_validity(b,r,1,m) and H.check_winner(child(b,r,1,m)[0],1)==2
        tests.append(('avoid revealed loss',b,r,lambda nb,nr:H.check_winner(nb,1)!=2))
    b,r=fixture([]); r[1]=0
    expected=(True,2,'no_moves') if a.allow_moves else (False,0,'')
    assert H.check_endgame(b,r,1,0)==expected
    assert H.must_pass(b,r,1)==(not a.allow_moves)
    r[2]=0
    assert H.check_endgame(b,r,1,0)==((True,2,'no_moves') if a.allow_moves else (True,0,'exhausted'))
    print('PASS: referee no-move/pass/exhaustion checks')
    failed=0
    for name,b,r,predicate in tests:
        try:
            m,t,valid=run_step(cls,b,r,1)
            ok=valid and t<=C.STEP_TIME_LIMIT and predicate(*child(b,r,1,m))
            print(f'{"PASS" if ok else "FAIL"}: {name}: {m}, {t:.3f}s')
        except Exception as e: ok=False; print('FAIL:',name,repr(e))
        failed+=not ok
    print(f'{len(tests)-failed}/{len(tests)} agent tests passed')
    raise SystemExit(bool(failed))
if __name__=='__main__': main()
