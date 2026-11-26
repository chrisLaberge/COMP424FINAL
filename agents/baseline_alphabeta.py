"""Baseline opponent: a simple alpha-beta agent with a heuristic evaluation.

Our best guess at the course's "simple alpha-beta baseline": textbook minimax with
alpha-beta pruning, iterative deepening within the time limit, the provided helpers,
and a basic line-counting heuristic. Written independently of student_agent.py so
the comparison is fair.

Run it by FILE PATH (it is not listed in agents/__init__.py, so it cannot be run by name):
    python simulator.py --player_1 student_agent --player_2 agents/baseline_alphabeta.py --autoplay --autoplay_runs 10
"""
from agents.agent import Agent
from store import register_agent
from helpers import get_valid_moves, execute_move, check_winner, copy_state, top_view, LINES
from constants import *
import time

TIME_LIMIT = 1.7
WIN = 1_000_000
LINE_WEIGHT = (0, 1, 10, 100, 0)       # value of an uncontested line holding 1, 2 or 3 of my top pieces


class OutOfTime(Exception):
    pass


@register_agent("student_agent")        # name required when loaded by file path
class BaselineAlphaBeta(Agent):
    def __init__(self):
        super().__init__()
        self.name = "BaselineAlphaBeta"

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + TIME_LIMIT
        self.player = player
        moves = get_valid_moves(board, reserves, player)
        best = moves[0]
        depth = 1
        try:
            while depth <= 20:
                best = self.root(board, reserves, moves, depth)
                depth += 1
        except OutOfTime:
            pass
        return best

    def root(self, board, reserves, moves, depth):
        best_move, alpha = moves[0], -float("inf")
        for mv in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, self.player, mv)
            score = self.alphabeta(b, r, depth - 1, alpha, float("inf"), 3 - self.player)
            if score > alpha:
                alpha, best_move = score, mv
        return best_move

    def alphabeta(self, board, reserves, depth, alpha, beta, to_move):
        if time.perf_counter() > self.deadline:
            raise OutOfTime
        winner = check_winner(board, 3 - to_move)
        if winner:
            return (WIN + depth) if winner == self.player else -(WIN + depth)
        if depth == 0:
            return self.heuristic(board)
        moves = get_valid_moves(board, reserves, to_move)
        if not moves:
            return -WIN if to_move == self.player else WIN
        maximizing = to_move == self.player
        value = -float("inf") if maximizing else float("inf")
        for mv in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, to_move, mv)
            score = self.alphabeta(b, r, depth - 1, alpha, beta, 3 - to_move)
            if maximizing:
                value = max(value, score)
                alpha = max(alpha, value)
            else:
                value = min(value, score)
                beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def heuristic(self, board):
        """Sum over lines: uncontested lines score by how many top pieces a player holds,
        plus a small bonus for piece size (big pieces are hard to cover)."""
        owners, sizes = top_view(board)
        owners, sizes = owners.tolist(), sizes.tolist()
        me, opp = self.player, 3 - self.player
        score = 0
        for line in LINES[WIN_LENGTH]:
            mine = theirs = size_bonus_me = size_bonus_opp = 0
            blocked = False
            for (r, c) in line:
                o = owners[r][c]
                if o == OBSTACLE:
                    blocked = True
                    break
                if o == me:
                    mine += 1
                    size_bonus_me += sizes[r][c]
                elif o == opp:
                    theirs += 1
                    size_bonus_opp += sizes[r][c]
            if blocked or (mine and theirs):
                continue
            if mine:
                score += LINE_WEIGHT[mine] * (1 + size_bonus_me)
            elif theirs:
                score -= LINE_WEIGHT[theirs] * (1 + size_bonus_opp)
        return score
