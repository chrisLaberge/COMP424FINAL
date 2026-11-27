"""Replays and two ply tactical audit of agent_lab game logs"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import constants as C
import helpers as H


def audit(b, r, p, ply, move):
    results = []
    for candidate in H.get_valid_moves(b, r, p):
        bb, rr = b.copy(), r.copy()
        H.execute_move(bb, rr, p, candidate)
        over, winner, reason = H.check_endgame(bb, rr, 3-p, ply+1)
        replies = []
        if not over:
            for reply in H.get_valid_moves(bb, rr, 3-p):
                b2, r2 = bb.copy(), rr.copy()
                H.execute_move(b2, r2, 3-p, reply)
                end, w, _ = H.check_endgame(b2, r2, p, ply+2)
                if end and w == 3-p:
                    replies.append(reply)
        results.append((candidate, over and winner == p,
                        (over and winner == 3-p) or bool(replies), replies, reason))
    chosen = next(x for x in results if x[0] == move)
    wins = [x[0] for x in results if x[1]]
    safe = [x[0] for x in results if not x[2]]
    return chosen, wins, safe, len(results)


def replay(rec):
    C.configure_rules(**rec['rules'])
    b, r, obstacle, removed = H.new_game(rec['seed'])
    if list(obstacle) != rec['obstacle'] or removed != rec['removed_size']:
        raise ValueError('Initial setup mismatch (custom setup not supported)')
    frames = []
    seen = defaultdict(list)
    for i, m in enumerate(rec['moves']):
        p = 1+i%2
        if m['ply'] != i or m['player'] != p:
            raise ValueError(f'Invalid turn at ply {i}')
        if H.check_endgame(b,r,p,i)[0]:
            raise ValueError(f'Move after game ended at ply {i}')
        seen[H.state_key(b,r,p)].append(i)
        move = None
        if m.get('pass'):
            if not H.must_pass(b,r,p):
                raise ValueError(f'Invalid pass at ply {i}')
        else:
            move = H.Move(tuple(m['src']) if m['src'] is not None else None,
                          tuple(m['dest']),m['size'])
            if not H.check_move_validity(b,r,p,move):
                raise ValueError(f'Illegal recorded move at ply {i}')
        frames.append((m,b.copy(),r.copy(),move))
        if move is not None:
            H.execute_move(b,r,p,move)
    n = len(frames)
    if n != rec['plies']:
        raise ValueError('Recorded ply count mismatch')
    seen[H.state_key(b,r,1+n%2)].append(n)
    if rec['reason'] in ('line','revealed','ply_cap','no_moves','exhausted'):
        if H.check_endgame(b,r,1+n%2,n) != (True,rec['winner'],rec['reason']):
            raise ValueError('Recorded outcome mismatch')
    else:
        print('Non-board ending: outcome not independently verified.')
    return frames, seen


def format_board(b, r):
    lines = H.render_text(b, r).splitlines()
    # Official renderer uses eight-character cells and a two-character row prefix.
    for i in range(4):
        lines[i] = lines[i][:2] + ' | '.join(lines[i][2+j*8:2+(j+1)*8] for j in range(4))
    lines[4] = '  ' + '   '.join(f'{c:>8}' for c in range(4))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    parser.add_argument('--game',type=int,default=1,help='One-based game number')
    parser.add_argument('--ply',type=int,help='Zero-based ply to inspect')
    parser.add_argument('--player',type=int,choices=[1,2])
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--save',type=Path,help='Export pre-move position; requires --ply')
    a = parser.parse_args()
    records = [json.loads(s) for s in a.log.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not 1 <= a.game <= len(records): parser.error('Game out of range')
    if a.save and a.ply is None: parser.error('--save requires --ply')
    rec = records[a.game-1]
    frames, seen = replay(rec)
    print(f"Game {a.game}: {rec['players']} | winner={rec['winner']} reason={rec['reason']}")
    print(f'Replay validation passed: {len(frames)} plies')
    repeated = sorted((v for v in seen.values() if len(v)>1),key=lambda v:(-len(v),v[0]))
    print(f'Repeated positions: {len(repeated)} distinct; {sum(len(v)-1 for v in repeated)} revisits')
    for v in repeated[:5]: print(f'  {len(v)} occurrences at plies {v}')
    if a.ply is not None and not 0 <= a.ply < len(frames): parser.error('Ply out of range')
    if a.ply is not None and a.player and frames[a.ply][0]['player'] != a.player:
        parser.error('--player does not match selected ply')
    stats = {p: dict(audited=0, passes=0, missed=0, avoidable=0, unsafe=0, forced=0, flagged=0) for p in (1,2)}
    for m,b,r,move in frames:
        i,p = m['ply'],m['player']
        if a.ply is not None and i != a.ply: continue
        if a.player and p != a.player: continue
        if a.ply is not None:
            print(format_board(b,r)); print(f'Ply {i}, P{p}: {move or "PASS"}; flags={m.get("flags",[])}')
        if a.audit:
            st = stats[p]
            st['flagged'] += bool(m.get('flags'))
            st['passes'] += move is None
        if a.audit and move is not None:
            chosen,wins,safe,total = audit(b,r,p,i,move)
            missed = bool(wins) and not chosen[1]
            avoidable = chosen[2] and bool(safe)
            st['audited'] += 1
            st['missed'] += missed
            st['avoidable'] += avoidable
            st['unsafe'] += chosen[2]
            st['forced'] += chosen[2] and not safe
            if a.ply is not None or missed or avoidable:
                print(f'Ply {i} P{p}: missed win={missed}, avoidable immediate loss={avoidable}, safe={len(safe)}/{total}, selected safe={not chosen[2]}')
                if m.get('flags'): print('  Recorded move flags:',m['flags'])
                if a.ply is not None:
                    print('  Winning moves:',wins); print('  Safe moves:',safe)
                    print('  Winning opponent replies:',chosen[3]); print('  Immediate terminal reason:',chosen[4])
        if a.save:
            a.save.write_text(json.dumps({'board':b.tolist(),'reserves':r.tolist(),'player':p,'ply':i,'rules':rec['rules'],'recorded_move':m},indent=2),encoding='utf-8')
            print('Saved',a.save)

    if a.audit:
        print('\nAudit summary (selected plies; recorded moves, not agent intentions):')
        for p, st in stats.items():
            if a.player and p != a.player: continue
            print(f"P{p}: " + ', '.join(f'{k}={v}' for k,v in st.items()))
        print('Unsafe = immediate loss or opponent winning reply. Forced = no safe alternative at this horizon.')
        print('Two ply audit only. Does not prove optimal play or detect deeper tactics.')

if __name__ == '__main__':
    main()
