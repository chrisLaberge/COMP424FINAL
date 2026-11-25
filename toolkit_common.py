"""Development only utilities. Runs from the repo root."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import constants as C
import helpers as H


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--agent', default='student_agent')
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--player', type=int, choices=[1,2], default=1)
    p.add_argument('--win-length', type=int, choices=[3,4], default=4)
    p.add_argument('--allow-moves', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--position', type=Path, help='JSON with board, reserves, player')
    p.add_argument('--plies', type=int, default=0, help='Random legal opening plies')
    return p


def setup(a):
    C.configure_rules(allow_moves=a.allow_moves, win_length=a.win_length)
    from runners import load_agent_class
    cls = load_agent_class(a.agent)
    return cls, sys.modules[cls.__module__]


def position(a):
    if a.position:
        d = json.loads(a.position.read_text())
        b, r = np.array(d['board'], dtype=np.int8), np.array(d['reserves'], dtype=np.int8)
        if b.shape != (4,4,3) or r.shape != (3,3): raise ValueError('Invalid array shapes')
        return b, r, int(d.get('player', a.player))
    b,r,_,_ = H.new_game(a.seed)
    rng = np.random.default_rng(a.seed)
    p = a.player
    for i in range(a.plies):
        if H.check_endgame(b,r,p,i)[0]: break
        moves = H.get_valid_moves(b,r,p)
        if moves: H.execute_move(b,r,p,moves[int(rng.integers(len(moves)))])
        p = 3-p
    return b,r,p


def child(b,r,p,m):
    b,r = H.copy_state(b,r)
    H.execute_move(b,r,p,m)
    return b,r


def wins(b,r,p):
    return [m for m in H.get_valid_moves(b,r,p) if H.check_winner(child(b,r,p,m)[0],p)==p]


def run_step(cls,b,r,p):
    agent=cls(); bc,rc=H.copy_state(b,r)
    t=time.perf_counter(); m=agent.step(bc,rc,p,3-p); elapsed=time.perf_counter()-t
    return m,elapsed,H.check_move_validity(b,r,p,m)
