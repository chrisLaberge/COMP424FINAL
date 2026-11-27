"""agent_lab.py: compare two agents and get one HTML report.

    python agent_lab.py agents/bitboard_agent.py agents/baseline_alphabeta.py
    python agent_lab.py student_agent greedy_agent --games 10
    python agent_lab.py agents/student_agent.py old_agent.py --quick

What it does in order:
  1. Tactical tests  - win now / block / don't uncover a loss, from both seats, for each agent.
  2. Games           - A vs B in seat-swapped pairs through simulator.py --strict, i.e. under the
                       tournament's time and memory limits: results, strikes, step times, peak RAM.
  3. Search probes   - positions taken from those games are given to each agent in this process,
                       to measure search depth, nodes, nodes/s and transposition-table size.
  4. Report          - reports/<time>/report.html (opens in your browser) + the raw data as JSON.

Agents are registered names (greedy_agent) or file paths (agents/x.py, old_agent.py).
Search vs search is slow: each game can last ~100 plies x ~1.7 s = ~3 min.
"""
import argparse
import base64
import functools
import html
import inspect
import io
import json
import platform
import statistics
import subprocess
import sys
import time
import warnings
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
warnings.filterwarnings('ignore', category=matplotlib.MatplotlibDeprecationWarning)   # boxplot vert= across 3.8-3.11
import matplotlib.pyplot as plt

import constants as C
import helpers as H

ROOT = Path(__file__).resolve().parent
COLORS = ('#2563eb', '#ea580c')           # agent A, agent B
# Search functions recognised on the module or the agent class (the usual names; add yours here).
NODE_FUNCS = ('minimax', 'alphabeta', 'alpha_beta', 'negamax', 'search')   # one call = one node
ROOT_FUNCS = ('search_root', 'root', 'root_search')                    # takes the depth being searched


# --------------------------------------------------------------------------- loading agents
def load(spec):
    from runners import load_agent_class
    cls = load_agent_class(spec)
    return cls, sys.modules[cls.__module__]


def short(spec):
    return Path(spec).stem if spec.endswith('.py') else spec


# --------------------------------------------------------------------------- instrumented step
def instrumented_step(cls, mod, board, reserves, player):
    """Run one fresh step() and return the move plus everything we can learn about the search."""
    stats = {'nodes': 0, 'depth': 0}
    patched = []

    def wrap(owner, name):
        original = owner.__dict__[name]
        sig = inspect.signature(original)

        @functools.wraps(original)
        def counted(*args, **kwargs):
            if name in ROOT_FUNCS:
                d = sig.bind(*args, **kwargs).arguments.get('depth', 0)
                result = original(*args, **kwargs)
                stats['depth'] = d                    # only reached when depth d finished in time
                return result
            stats['nodes'] += 1
            return original(*args, **kwargs)
        setattr(owner, name, counted); patched.append((owner, name, original))

    for owner in (mod, cls):
        for name in NODE_FUNCS + ROOT_FUNCS:
            if callable(owner.__dict__.get(name)) and (name not in ROOT_FUNCS or 'depth' in inspect.signature(owner.__dict__[name]).parameters):
                wrap(owner, name)
    try:
        agent = cls()
        b, r = H.copy_state(board, reserves)
        t = time.perf_counter()
        move = agent.step(b, r, player, 3 - player)
        stats['time'] = time.perf_counter() - t
    finally:
        for owner, name, fn in patched: setattr(owner, name, fn)
    # Prefer what the agent reports about itself (no wrapper overhead).
    stats['depth'] = getattr(agent, 'last_depth', stats['depth'])
    stats['nodes'] = getattr(agent, 'last_nodes', stats['nodes'])
    stats['tt'] = len(agent.tt) if isinstance(getattr(agent, 'tt', None), dict) else None
    stats['legal'] = H.check_move_validity(board, reserves, player, move)
    stats['instrumented'] = bool(patched) or hasattr(agent, 'last_depth')
    stats['searched'] = stats['instrumented'] and stats['nodes'] > 0   # False: played a win in one without searching
    return move, stats


# --------------------------------------------------------------------------- 1. tactical tests
def fixture(pieces):
    b = np.zeros((4, 4, 3), dtype=np.int8); b[3, 3, :] = C.OBSTACLE
    r = np.zeros((3, 3), dtype=np.int8); r[1:] = [3, 3, 2]
    for row, col, size, p in pieces:
        b[row, col, size] = p; r[p, size] -= 1
    return b, r


def swap_colors(b, r):
    b, r = b.copy(), r.copy()
    ones, twos = b == C.PLAYER_1, b == C.PLAYER_2
    b[ones], b[twos] = C.PLAYER_2, C.PLAYER_1
    r[[1, 2]] = r[[2, 1]]
    return b, r


def after(b, r, p, m):
    b, r = H.copy_state(b, r); H.execute_move(b, r, p, m); return b, r


def opponent_can_win(b, r, p):
    return any(H.check_winner(after(b, r, p, m)[0], p) == p for m in H.get_valid_moves(b, r, p))


def tactical_tests():
    n = C.WIN_LENGTH
    tests = []
    b, r = fixture([(0, i, 0, 1) for i in range(n - 1)])
    tests.append(('Win in one', b, r, lambda nb, nr: H.check_winner(nb, 1) == 1))
    b, r = fixture([(0, i, 0, 2) for i in range(n - 1)])
    tests.append(('Block a win in one', b, r,
                  lambda nb, nr: H.check_winner(nb, 1) == 1 or (H.check_winner(nb, 1) == 0 and not opponent_can_win(nb, nr, 2))))
    if C.ALLOW_MOVES:
        b, r = fixture([(0, i, 0, 2) for i in range(n - 1)] + [(0, n - 1, 1, 2), (0, n - 1, 2, 1)])
        tests.append(("Don't lift the piece hiding their line", b, r, lambda nb, nr: H.check_winner(nb, 1) != 2))
    return tests


def run_tests(cls, mod):
    rows = []
    for name, b, r, ok_for_p1 in tactical_tests():
        for seat in (1, 2):
            bs, rs = (b, r) if seat == 1 else swap_colors(b, r)
            try:
                move, st = instrumented_step(cls, mod, bs, rs, seat)
                nb, nr = after(bs, rs, seat, move) if st['legal'] else (bs, rs)
                if seat == 2: nb, nr = swap_colors(nb, nr)
                ok = st['legal'] and st['time'] < C.STEP_TIME_LIMIT and ok_for_p1(nb, nr)
                rows.append(dict(test=name, seat=seat, ok=ok, move=str(move), time=st['time']))
            except Exception as e:
                rows.append(dict(test=name, seat=seat, ok=False, move=f'exception: {e!r}', time=None))
    return rows


# --------------------------------------------------------------------------- 2. games
def play_games(a, b, games, seed, strict, out):
    jsonl = out / 'games.jsonl'
    cmd = [sys.executable, str(ROOT / 'simulator.py'), '--player_1', a, '--player_2', b, '--autoplay',
           '--autoplay_runs', str(games), '--seed', str(seed), '--json', str(jsonl)]
    if strict: cmd.append('--strict')
    subprocess.run(cmd, cwd=ROOT, check=True)
    return [json.loads(l) for l in jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]


def seat_of(game, which):
    """Seat of agent A (which=0) or B (which=1): autoplay puts A in seat 1 on even games."""
    return 1 + (which + game['_index'] % 2) % 2


# --------------------------------------------------------------------------- 3. search probes
def probe_positions(records, count):
    """Positions evenly spread over all recorded games: (ply, board, reserves, player to move)."""
    candidates = []
    for g in records:
        b, r, _, _ = H.new_game(g['seed'])
        for mv in g['moves']:
            candidates.append((mv['ply'], b.copy(), r.copy(), mv['player']))
            m = H.Move(tuple(mv['src']) if mv['src'] else None, tuple(mv['dest']), mv['size'])
            if not H.check_move_validity(b, r, mv['player'], m): break      # e.g. a replaced strike move
            H.execute_move(b, r, mv['player'], m)
    candidates = [c for c in candidates if not H.check_endgame(c[1], c[2], c[3], c[0])[0]]
    if not candidates: return []
    idx = np.unique(np.linspace(0, len(candidates) - 1, min(count, len(candidates))).round().astype(int))
    return [candidates[i] for i in idx]


def run_probes(agents, positions):
    rows = []
    for k, (ply, b, r, p) in enumerate(positions):
        for which, (spec, cls, mod) in enumerate(agents):
            _, st = instrumented_step(cls, mod, b, r, p)
            rows.append(dict(agent=which, ply=ply, **st))
        print(f'  probe {k + 1}/{len(positions)} (ply {ply})', flush=True)
    return rows


# --------------------------------------------------------------------------- stats
def pct(v, q):
    return float(np.percentile(v, q)) if v else None


def bootstrap_ci(pair_scores, n=4000):
    if not pair_scores: return (None, None)
    rng = np.random.default_rng(0)
    means = rng.choice(pair_scores, size=(n, len(pair_scores))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(which, records, probes, tests):
    games, times, rss, pairs = [], [], [], {}
    for g in records:
        seat = seat_of(g, which)
        score = 0.5 if g['winner'] == 0 else float(g['winner'] == seat)
        games.append(dict(seat=seat, score=score, strikes=g['strikes'][str(seat)], reason=g['reason']))
        pairs.setdefault(g['seed'], []).append(score)
        times += [m['agent_time'] for m in g['moves'] if m['player'] == seat and m.get('agent_time') is not None]
        if g['max_rss_mb'][str(seat)] is not None: rss.append(g['max_rss_mb'][str(seat)])
    pr = [p for p in probes if p['agent'] == which]
    depth = [p['depth'] for p in pr if p.get('searched')]
    nps = [p['nodes'] / p['time'] for p in pr if p.get('searched') and p['time'] > 0.05]
    scores = [x['score'] for x in games]
    lo, hi = bootstrap_ci([statistics.mean(v) for v in pairs.values()])
    return dict(
        games=len(games), score=statistics.mean(scores) if scores else None, ci_low=lo, ci_high=hi,
        wins=scores.count(1.0), draws=scores.count(0.5), losses=scores.count(0.0),
        wins_p1=sum(x['score'] == 1 and x['seat'] == 1 for x in games),
        wins_p2=sum(x['score'] == 1 and x['seat'] == 2 for x in games),
        strikes=sum(x['strikes'] for x in games),
        forfeits=sum(x['score'] == 0 and x['reason'] not in ('line', 'revealed', 'ply_cap', 'no_moves') for x in games),
        step_mean=statistics.mean(times) if times else None, step_p95=pct(times, 95), step_max=max(times, default=None),
        rss_max=max(rss, default=None),
        depth_mean=statistics.mean(depth) if depth else None, depth_min=min(depth, default=None), depth_max=max(depth, default=None),
        nps=statistics.median(nps) if nps else None,
        tt_max=max((p['tt'] for p in pr if p['tt'] is not None), default=None),
        tests_passed=sum(t['ok'] for t in tests), tests_total=len(tests),
        instrumented=any(p['instrumented'] for p in pr))


def warnings_for(name, s):
    w = []
    if s['tests_passed'] < s['tests_total']: w.append(f'{name} failed {s["tests_total"] - s["tests_passed"]} tactical test(s).')
    if s['strikes']: w.append(f'{name} got {s["strikes"]} strike(s) (late, illegal or exception).')
    if s['forfeits']: w.append(f'{name} forfeited {s["forfeits"]} game(s).')
    if s['step_max'] and s['step_max'] > C.STEP_TIME_LIMIT - 0.2:
        w.append(f'{name} slowest step {s["step_max"]:.2f}s is within 0.2s of the {C.STEP_TIME_LIMIT}s limit; the grading machine may be slower.')
    if s['rss_max'] and s['rss_max'] > 0.8 * C.MEMORY_LIMIT_MB:
        w.append(f'{name} peak memory {s["rss_max"]:.0f} MB is above 80% of the limit.')
    if not s['instrumented']: w.append(f'{name}: no search functions found, depth and nodes not measured.')
    return w


# --------------------------------------------------------------------------- charts
def fig_to_img(fig):
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=130, bbox_inches='tight'); plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold')
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.25)


def charts(names, sums, records, probes):
    out = []
    # Results by seat
    fig, ax = plt.subplots(figsize=(6, 3.2))
    cats = ['Wins as P1', 'Wins as P2', 'Draws', 'Losses']
    x = np.arange(len(cats)); w = .38
    for i, s in enumerate(sums):
        vals = [s['wins_p1'], s['wins_p2'], s['draws'], s['losses']]
        bars = ax.bar(x + (i - .5) * w, vals, w, color=COLORS[i], label=names[i]); ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x, cats); ax.set_ylim(0, max(1, max(max(s['wins_p1'], s['wins_p2'], s['draws'], s['losses']) for s in sums)) * 1.35)
    ax.legend(frameon=False, ncol=2, loc='upper left'); style(ax, 'Results', ylabel='games')
    ax.yaxis.get_major_locator().set_params(integer=True)
    out.append(fig_to_img(fig))

    # Step time per ply (games)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i in range(2):
        pts = [(m['ply'], m['agent_time']) for g in records for m in g['moves']
               if m['player'] == seat_of(g, i) and m.get('agent_time') is not None]
        if pts: ax.scatter(*zip(*pts), s=8, alpha=.5, color=COLORS[i], label=names[i])
    ax.axhline(C.STEP_TIME_LIMIT, color='#dc2626', ls='--', lw=1, label=f'limit {C.STEP_TIME_LIMIT}s')
    ax.legend(frameon=False, fontsize=8); style(ax, 'Step time in games', 'ply', 'seconds')
    out.append(fig_to_img(fig))

    # Depth per ply (probes)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i in range(2):
        pts = sorted((p['ply'], p['depth']) for p in probes if p['agent'] == i and p.get('searched'))
        if pts: ax.plot(*zip(*pts), marker='o', ms=4, color=COLORS[i], label=names[i])
    ax.legend(frameon=False); style(ax, 'Search depth completed', 'ply of the position', 'depth (plies)')
    ax.yaxis.get_major_locator().set_params(integer=True)
    out.append(fig_to_img(fig))

    # Nodes per second (probes)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i in range(2):
        pts = sorted((p['ply'], p['nodes'] / p['time']) for p in probes
                     if p['agent'] == i and p.get('searched') and p['time'] > .05)
        if pts: ax.plot(*zip(*pts), marker='o', ms=4, color=COLORS[i], label=names[i])
    ax.legend(frameon=False); style(ax, 'Search speed', 'ply of the position', 'nodes / second')
    out.append(fig_to_img(fig))

    # Peak memory per game
    fig, ax = plt.subplots(figsize=(6, 3.2))
    have = False
    for i in range(2):
        v = [g['max_rss_mb'][str(seat_of(g, i))] for g in records]
        if any(x is not None for x in v):
            have = True; ax.plot(range(1, len(v) + 1), [x or np.nan for x in v], marker='o', color=COLORS[i], label=names[i])
    ax.axhline(C.MEMORY_LIMIT_MB, color='#dc2626', ls='--', lw=1, label=f'limit {C.MEMORY_LIMIT_MB} MB')
    if not have: ax.text(.5, .5, 'not measured\n(needs --strict on Linux/macOS)', ha='center', va='center', transform=ax.transAxes)
    ax.xaxis.get_major_locator().set_params(integer=True); ax.set_ylim(0, C.MEMORY_LIMIT_MB * 1.1); ax.legend(frameon=False, fontsize=8); style(ax, 'Peak memory per game', 'game', 'MB')
    out.append(fig_to_img(fig))

    # Step time distribution
    fig, ax = plt.subplots(figsize=(6, 3.2))
    data = [[m['agent_time'] for g in records for m in g['moves']
             if m['player'] == seat_of(g, i) and m.get('agent_time') is not None] for i in range(2)]
    if any(data):
        bp = ax.boxplot([d or [0] for d in data], vert=False, patch_artist=True, widths=.5)
        for patch, c in zip(bp['boxes'], COLORS): patch.set_facecolor(c); patch.set_alpha(.5)
        ax.set_yticks([1, 2], names)
    ax.axvline(C.STEP_TIME_LIMIT, color='#dc2626', ls='--', lw=1); style(ax, 'Step time distribution', 'seconds')
    out.append(fig_to_img(fig))
    return out


# --------------------------------------------------------------------------- report
def fmt(v, spec='{:.2f}', none='–'):
    return none if v is None else spec.format(v)


def build_html(a, b, names, sums, records, probes, tests, images, settings, warns):
    e = html.escape
    rows = [
        ('Score (win 1, draw ½)', lambda s: f"{fmt(s['score'], '{:.0%}')} <span class=muted>[{fmt(s['ci_low'], '{:.0%}')}–{fmt(s['ci_high'], '{:.0%}')}]</span>"),
        ('Wins / draws / losses', lambda s: f"{s['wins']} / {s['draws']} / {s['losses']}"),
        ('Wins as P1 / as P2', lambda s: f"{s['wins_p1']} / {s['wins_p2']}"),
        ('Strikes / forfeits', lambda s: f"{s['strikes']} / {s['forfeits']}"),
        ('Tactical tests', lambda s: f"{s['tests_passed']}/{s['tests_total']}"),
        ('Step time mean / p95 / max', lambda s: f"{fmt(s['step_mean'])} / {fmt(s['step_p95'])} / {fmt(s['step_max'])} s"),
        ('Peak memory', lambda s: fmt(s['rss_max'], '{:.0f} MB', 'not measured')),
        ('Search depth avg (min–max)', lambda s: f"{fmt(s['depth_mean'], '{:.1f}')} ({fmt(s['depth_min'], '{}')}–{fmt(s['depth_max'], '{}')})"),
        ('Nodes / second (median)', lambda s: fmt(s['nps'], '{:,.0f}')),
        ('Transposition table (max entries)', lambda s: fmt(s['tt_max'], '{:,}')),
    ]
    kpi = ''.join(f'<tr><th>{e(label)}</th><td>{f(sums[0])}</td><td>{f(sums[1])}</td></tr>' for label, f in rows)
    test_rows = ''.join(
        f"<tr><td>{e(names[i])}</td><td>{e(t['test'])}</td><td>P{t['seat']}</td>"
        f"<td class={'ok' if t['ok'] else 'bad'}>{'pass' if t['ok'] else 'FAIL'}</td><td><code>{e(t['move'])}</code></td><td>{fmt(t['time'])}</td></tr>"
        for i, ts in enumerate(tests) for t in ts)
    game_rows = ''.join(
        f"<tr><td>{k + 1}</td><td>{g['seed']}</td><td>{g['obstacle']}</td><td>{'SML'[g['removed_size']]}</td>"
        f"<td>{e(names[0] if seat_of(g, 0) == 1 else names[1])}</td><td>{e(names[0] if seat_of(g, 0) == 2 else names[1])}</td>"
        f"<td>{e('draw' if g['winner'] == 0 else names[0] if g['winner'] == seat_of(g, 0) else names[1])}</td>"
        f"<td>{e(g['reason'])}</td><td>{g['plies']}</td><td>{g['strikes']['1']}/{g['strikes']['2']}</td><td>{g['duration_s']:.0f}s</td></tr>"
        for k, g in enumerate(records))
    s0 = sums[0]
    pairs = s0['games'] // 2
    if s0['score'] is None: verdict = 'No games played.'
    elif pairs < 3: verdict = (f'{e(names[0])} scored {s0["score"]:.0%} over {s0["games"]} games. That is too few to call: '
                               f'use --games 10 or more for a verdict.')
    elif s0['ci_low'] is not None and s0['ci_low'] > .5: verdict = f'<b>{e(names[0])}</b> is stronger (score {s0["score"]:.0%}, interval above 50%).'
    elif s0['ci_high'] is not None and s0['ci_high'] < .5: verdict = f'<b>{e(names[1])}</b> is stronger ({names[0]} scores {s0["score"]:.0%}, interval below 50%).'
    else: verdict = f'No clear winner yet: {e(names[0])} scores {s0["score"]:.0%}, but the interval includes 50%. Play more games.'
    warn_html = ''.join(f'<li>{e(w)}</li>' for w in warns) or '<li class=ok>No problems found.</li>'
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Agent lab: {e(names[0])} vs {e(names[1])}</title>
<style>
body{{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#111}}
main{{max-width:1240px;margin:auto;padding:28px}} h1{{margin:0 0 4px;font-size:24px}} h2{{font-size:16px;margin:28px 0 10px}}
.muted{{color:#6b7280}} .card{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:16px;margin-bottom:16px}}
table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid #eee;font-size:13px}}
.kpi th{{width:34%;color:#374151;font-weight:500}} .kpi td{{font-variant-numeric:tabular-nums}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:16px}} .grid img{{width:100%}}
.ok{{color:#15803d}} .bad{{color:#dc2626;font-weight:600}} .verdict{{font-size:16px}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}} code{{font-size:12px}}
</style></head><body><main>
<h1>{e(names[0])} vs {e(names[1])}</h1>
<div class=muted>{e(settings['when'])} · {settings['games']} games {'under tournament limits (--strict)' if settings['strict'] else '(not strict: no memory numbers)'} · seeds {settings['seed']}–{settings['seed'] + settings['games'] // 2 - 1} · {settings['probes']} search probes · win length {C.WIN_LENGTH}, moves {'on' if C.ALLOW_MOVES else 'off'} · {e(settings['platform'])}</div>
<div class="card verdict" style="margin-top:16px">{verdict}</div>
<div class=card><b>Checks</b><ul>{warn_html}</ul></div>
<div class=card><table class=kpi><tr><th></th><th><span class=dot style="background:{COLORS[0]}"></span>{e(names[0])}<div class=muted style="font-weight:400">{e(a)}</div></th><th><span class=dot style="background:{COLORS[1]}"></span>{e(names[1])}<div class=muted style="font-weight:400">{e(b)}</div></th></tr>{kpi}</table>
<p class=muted>Score interval: 95% bootstrap over seat-swapped pairs. Depth, nodes and table size come from probes: positions from these games searched by a fresh agent in this process, so the table starts empty.</p></div>
<h2>Charts</h2><div class=grid>{''.join(f'<div class=card>{img}</div>' for img in images)}</div>
<h2>Tactical tests</h2><div class=card><table><tr><th>Agent</th><th>Test</th><th>Seat</th><th>Result</th><th>Move</th><th>Time (s)</th></tr>{test_rows}</table></div>
<h2>Games</h2><div class=card><table><tr><th>#</th><th>Seed</th><th>Obstacle</th><th>Removed</th><th>P1</th><th>P2</th><th>Winner</th><th>End</th><th>Plies</th><th>Strikes P1/P2</th><th>Time</th></tr>{game_rows}</table></div>
</main></body></html>"""


# --------------------------------------------------------------------------- main
def write_report(out, specs, names, records, probes, tests, settings, strict):
    sums = [summarize(i, records, probes, tests[i]) for i in range(2)]
    warns = [w for i in range(2) for w in warnings_for(names[i], sums[i])]
    if strict and all(s['rss_max'] is None for s in sums):
        warns.append(f'Memory was not measured on {platform.system()}; the tournament machine (Linux) measures it.')
    report = out / 'report.html'
    report.write_text(build_html(specs[0], specs[1], names, sums, records, probes, tests,
                                 charts(names, sums, records, probes), settings, warns), encoding='utf-8')
    (out / 'data.json').write_text(json.dumps(dict(settings=settings, agents=specs, names=names, summary=sums,
                                                   tests=tests, probes=probes, warnings=warns), indent=1, default=str), encoding='utf-8')
    return report, sums, warns


def rebuild(run_dir, open_it):
    data = json.loads((run_dir / 'data.json').read_text(encoding='utf-8'))
    records = [json.loads(l) for l in (run_dir / 'games.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    for i, g in enumerate(records): g['_index'] = i
    names = data.get('names') or [short(x) for x in data['agents']]
    for pr in data['probes']: pr.setdefault('searched', pr['instrumented'] and pr['nodes'] > 0)
    report, sums, warns = write_report(run_dir, data['agents'], names, records, data['probes'], data['tests'],
                                       data['settings'], data['settings']['strict'])
    if (run_dir / "diagnostics.json").exists():
        import lab_diagnostics as D
        D.attach(run_dir, report)
    finish(report, names, sums, warns, open_it)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('agent_a', nargs='?'); p.add_argument('agent_b', nargs='?')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--diagnostics-only', action='store_true')
    p.add_argument('--tests', nargs='+', choices=['bitboard','search','memory','debug'])
    p.add_argument('--diagnostic-positions', type=int, default=250)
    p.add_argument('--diagnostic-turns', type=int, default=12)
    p.add_argument('--games', type=int, default=4, help='even; seat-swapped pairs (default 4)')
    p.add_argument('--probes', type=int, default=12, help='positions searched by each agent (default 12)')
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--quick', action='store_true', help='2 games, 6 probes')
    p.add_argument('--no-strict', dest='strict', action='store_false', help='faster startup, but no memory numbers')
    p.add_argument('--no-open', dest='open', action='store_false', help="don't open the report in the browser")
    p.add_argument('--out', type=Path, default=Path('reports'))
    p.add_argument('--from', dest='from_dir', type=Path, metavar='RUN_DIR',
                   help='rebuild the report of a saved run (reports/<time>) without playing again; agent names are ignored')
    a = p.parse_args()
    if a.from_dir: return rebuild(a.from_dir, a.open)
    if a.diagnostic_positions < 1 or a.diagnostic_turns < 1: p.error('diagnostic counts must be positive')
    if a.tests and not (a.diagnostics or a.diagnostics_only): p.error('--tests requires diagnostics mode')
    if a.diagnostics_only:
        import lab_diagnostics as D
        out = (ROOT / a.out / datetime.now().strftime('%Y%m%d_%H%M%S')).resolve(); out.mkdir(parents=True)
        D.run(out, a.tests or ['bitboard','search','memory'], a.seed, a.diagnostic_positions, a.diagnostic_turns)
        report = D.standalone(out); print(f'Report: {report}')
        if a.open: webbrowser.open(report.as_uri())
        return
    if not a.agent_a or not a.agent_b: p.error('two agents required for benchmarking')
    if a.quick: a.games, a.probes = 2, 6
    if a.games < 2 or a.games % 2: p.error('--games must be even and at least 2')
    if not (ROOT / 'simulator.py').exists(): p.error('put agent_lab.py beside simulator.py')

    names = [short(a.agent_a), short(a.agent_b)]
    if names[0] == names[1]: names = [names[0] + ' (A)', names[1] + ' (B)']
    agents = [(spec, *load(spec)) for spec in (a.agent_a, a.agent_b)]
    out = (ROOT / a.out / datetime.now().strftime('%Y%m%d_%H%M%S')).resolve(); out.mkdir(parents=True)
    est = a.games * 3 + (len(tactical_tests()) * 4 + a.probes * 2) * C.STEP_TIME_LIMIT / 60
    print(f'Output: {out}\nWorst case about {est:.0f} min (search-vs-search games are the slow part).')

    print('\n[1/3] Tactical tests')
    tests = []
    for spec, cls, mod in agents:
        tests.append(run_tests(cls, mod))
        print(f'  {short(spec)}: {sum(t["ok"] for t in tests[-1])}/{len(tests[-1])} passed')

    print(f'\n[2/3] {a.games} games' + (' (--strict)' if a.strict else ''))
    records = play_games(a.agent_a, a.agent_b, a.games, a.seed, a.strict, out)
    for i, g in enumerate(records): g['_index'] = i

    print(f'\n[3/3] Search probes')
    probes = run_probes(agents, probe_positions(records, a.probes))

    settings = dict(when=datetime.now().strftime('%Y-%m-%d %H:%M'), games=a.games, seed=a.seed, probes=a.probes,
                    strict=a.strict, platform=f'{platform.system()} · Python {platform.python_version()}')
    report, sums, warns = write_report(out, [a.agent_a, a.agent_b], names, records, probes, tests, settings, a.strict)
    if a.diagnostics:
        import lab_diagnostics as D
        D.run(out, a.tests or ["bitboard","search","memory","debug"], a.seed, a.diagnostic_positions, a.diagnostic_turns)
        D.attach(out, report)
    finish(report, names, sums, warns, a.open)


def finish(report, names, sums, warns, open_it):
    print(f'Report: {report}')
    for i in range(2):
        s = sums[i]
        print(f"  {names[i]:>20}: score {fmt(s['score'], '{:.0%}')}  depth {fmt(s['depth_mean'], '{:.1f}')}  "
              f"max step {fmt(s['step_max'])}s  peak {fmt(s['rss_max'], '{:.0f}MB')}  tests {s['tests_passed']}/{s['tests_total']}")
    for w in warns: print('  !', w)
    if open_it:
        try: webbrowser.open(report.as_uri())
        except Exception: pass


if __name__ == '__main__': main()
