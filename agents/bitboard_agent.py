"""Bitboard agent: iterative-deepening alpha-beta search on bitboards.

Search      alpha-beta with principal variation search (PVS), a transposition table and
            move ordering (table move, 2 killer moves per depth, history), deepened one ply
            at a time until TIME_LIMIT.
Scores      always from our point of view. A win found sooner scores higher and a loss found
            later scores higher. At the search horizon, a win-in-one for the player to move
            counts as that win (threat check). Moves back into an earlier position are
            penalised so the agent does not shuffle pieces back and forth.
Evaluation  for every line we could still win: LINE_BASE ** pieces, times MEDIUM_FACTOR per
            medium and LARGE_FACTOR per large; our lines minus the opponent's.

Run it with the file path (it is not in agents/__init__.py):
    python simulator.py --player_1 agents/bitboard_agent.py --player_2 student_agent --autoplay --autoplay_runs 10
To submit it, copy it over agents/student_agent.py.
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, get_valid_moves, LINES
from constants import *
from collections import defaultdict
import time


# ------------------------------------------------------------------ settings
TIME_LIMIT = 1.7              # seconds per move (the limit is 2.0, keep a safety margin)
MAX_DEPTH = 20
TT_MAX_ENTRIES = 400_000      # transposition table size, about 180 MB (limit is 500 MB)
REP_PENALTY = 1_000_000       # score lost per earlier visit when a move repeats a position
DEBUG = False                 # print depth / nodes / time for every move

WIN_SCORE = 10_000_000
WIN_THRESHOLD = WIN_SCORE - 1000     # above this (or below minus this): a forced win (or loss)

# Evaluation weights (see bitboard_evaluate). OPPONENT_WEIGHT above 1 plays more defensively.
LINE_BASE = 10
MEDIUM_FACTOR = 2
LARGE_FACTOR = 3
OPPONENT_WEIGHT = 1.0
PIN_VALUE = 150

# What kind of score is stored in the transposition table
EXACT = 0       # the real score
LOWER = 1       # search was cut off because the score was too good: real score is at least this
UPPER = 2       # no move beat alpha: real score is at most this

INF = float("inf")
ALL_SQUARES = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1      # all 16 bits on


class SearchTimeout(Exception):
    """Raised inside the search when the deadline has passed."""


@register_agent("student_agent")          # do not change this string
class BitboardAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "BitboardAgent"
        self.win_lines = None     # lines we can win on (the obstacle never moves: computed once)
        self.tt = {}              # transposition table: position -> (depth, score, kind, best move)
        self.turns_played = 0     # how many times step() was called, to know the ply
        self.visits = {}          # position after one of our moves -> times it happened

    # ------------------------------------------------------------------ one move
    def step(self, board, reserves, player, opponent):
        """Return the best move found by iterative deepening before the deadline."""
        start = time.perf_counter()
        pieces, obstacle = to_bitboards(board)
        counts = reserves.tolist()                      # reserves as plain lists: faster
        if self.win_lines is None:
            self.win_lines = get_winnable_lines(obstacle)

        moves = bitboard_moves(pieces, obstacle, counts, player)
        if not moves:
            return get_valid_moves(board, reserves, player)[0]   # never happens, just in case

        # Play every move once: take an immediate win, keep the rest for the search
        children = []
        for move in moves:
            new_pieces, new_reserves = bitboard_play(pieces, counts, player, move)
            if bitboard_winner(new_pieces, self.win_lines, player) == player:
                return to_move(move)
            children.append((move, new_pieces, new_reserves))

        # Set up this turn's search
        current_ply = 2 * self.turns_played + player - 1     # README: k-th call is ply 2k + player - 1
        self.turns_played += 1
        self.plies_left = MAX_PLIES - current_ply           # the game is a draw after MAX_PLIES
        if len(self.tt) > TT_MAX_ENTRIES:
            self.tt.clear()                                  # stay under the memory limit
        self.me = player
        self.obstacle = obstacle
        self.deadline = start + TIME_LIMIT
        self.killers = {}                 # depth -> last 2 moves that caused a cutoff there
        self.history = defaultdict(int)   # move -> cutoffs it caused (deeper counts more)
        self.nodes = 0

        # Iterative deepening: depth 1, 2, 3, ... until time runs out
        best_move = moves[0]
        self.last_depth = 0
        try:
            for depth in range(1, min(MAX_DEPTH, self.plies_left) + 1):
                best_move, score = self.search_root(children, depth)
                self.last_depth = depth
                if abs(score) >= WIN_THRESHOLD:
                    break                              # forced win or loss: deeper changes nothing
                put_first(children, best_move)         # next depth starts with this move
        except SearchTimeout:
            pass                                       # keep the move of the last finished depth

        self.last_nodes = self.nodes
        if DEBUG:
            print(f"[P{player}] depth {self.last_depth} | {len(moves)} moves | {self.nodes} nodes"
                  f" | tt {len(self.tt)} | {time.perf_counter() - start:.2f} s")

        # Remember the position our move creates, for the repetition penalty
        for move, new_pieces, new_reserves in children:
            if move == best_move:
                key = position_key(new_pieces, new_reserves, opponent)
                self.visits[key] = self.visits.get(key, 0) + 1
        return to_move(best_move)

    # ------------------------------------------------------------------ search
    def search_root(self, children, depth):
        """Best move and its score at this depth. Uses PVS like minimax, plus the repetition
        penalty: a move into a position we already created loses REP_PENALTY per visit."""
        opponent = 3 - self.me
        best_move, best_score = children[0][0], -INF
        for move, pieces, reserves in children:
            penalty = REP_PENALTY * self.visits.get(position_key(pieces, reserves, opponent), 0)
            alpha = best_score + penalty               # the score this move must beat
            if best_score == -INF:
                value = self.minimax(pieces, reserves, depth - 1, alpha, INF, opponent, 1)
            else:
                value = self.minimax(pieces, reserves, depth - 1, alpha, alpha + 1, opponent, 1)
                if value > alpha:                      # it is better: find out by how much
                    value = self.minimax(pieces, reserves, depth - 1, alpha, INF, opponent, 1)
            if value - penalty > best_score:
                best_move, best_score = move, value - penalty
        return best_move, best_score

    def minimax(self, pieces, reserves, depth, alpha, beta, player_to_move, ply):
        """Alpha-beta score of a position, from our point of view.
        ply = moves below the root, so that sooner wins and later losses score higher."""
        self.nodes += 1
        if time.perf_counter() > self.deadline:
            raise SearchTimeout
        me = self.me

        # 1. Game over? (the uncovering rule is inside bitboard_winner)
        winner = bitboard_winner(pieces, self.win_lines, 3 - player_to_move)
        if winner:
            return WIN_SCORE - ply if winner == me else -WIN_SCORE + ply
        if ply == self.plies_left:
            return 0                                   # move limit reached: draw

        # 2. Horizon: a player who can win in one move will; otherwise use the evaluation
        if depth == 0:
            if can_win_now(pieces, reserves, self.win_lines, player_to_move):
                return WIN_SCORE - ply - 1 if player_to_move == me else -WIN_SCORE + ply + 1
            return bitboard_evaluate(pieces, reserves, self.win_lines, me)

        # 3. Transposition table: reuse a result searched at least this deep
        key = position_key(pieces, reserves, player_to_move)
        tt_move = None
        saved = self.tt.get(key)
        if saved is not None:
            saved_depth, saved_score, kind, tt_move = saved
            saved_score = score_from_table(saved_score, ply)
            if saved_depth >= depth and (kind == EXACT
                                         or (kind == LOWER and saved_score >= beta)
                                         or (kind == UPPER and saved_score <= alpha)):
                return saved_score

        moves = bitboard_moves(pieces, self.obstacle, reserves, player_to_move)
        if not moves:                                  # no legal move: that player loses
            return -WIN_SCORE + ply if player_to_move == me else WIN_SCORE - ply
        moves = self.order_moves(moves, tt_move, depth)

        # 4. Alpha-beta with PVS: the first move gets the full window (alpha, beta). Every
        #    other move first gets a null window, which only asks "can it beat the best so
        #    far?" and is much cheaper; only if the answer is yes is it searched again fully.
        alpha_start, beta_start = alpha, beta
        best_move = moves[0]
        opponent = 3 - player_to_move
        first = True
        if player_to_move == me:                       # we pick the highest score
            best = -INF
            for move in moves:
                new_pieces, new_reserves = bitboard_play(pieces, reserves, player_to_move, move)
                if first or alpha == -INF:
                    score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, beta, opponent, ply + 1)
                    first = False
                else:
                    score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, alpha + 1, opponent, ply + 1)
                    if alpha < score < beta:
                        score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, beta, opponent, ply + 1)
                if score > best:
                    best, best_move = score, move
                    alpha = max(alpha, best)
                    if alpha >= beta:
                        self.remember_cutoff(move, depth)
                        break                          # the opponent will not allow this line
        else:                                          # the opponent picks the lowest score
            best = INF
            for move in moves:
                new_pieces, new_reserves = bitboard_play(pieces, reserves, player_to_move, move)
                if first or beta == INF:
                    score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, beta, opponent, ply + 1)
                    first = False
                else:
                    score = self.minimax(new_pieces, new_reserves, depth - 1, beta - 1, beta, opponent, ply + 1)
                    if alpha < score < beta:
                        score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, beta, opponent, ply + 1)
                if score < best:
                    best, best_move = score, move
                    beta = min(beta, best)
                    if alpha >= beta:
                        self.remember_cutoff(move, depth)
                        break                          # we already have something better

        # 5. Store the result: exact, or only a bound if the search was cut off
        if best <= alpha_start:
            kind = UPPER
        elif best >= beta_start:
            kind = LOWER
        else:
            kind = EXACT
        self.tt[key] = (depth, score_to_table(best, ply), kind, best_move)
        return best

    # ------------------------------------------------------------------ move ordering
    def order_moves(self, moves, tt_move, depth):
        """Likely best moves first, so alpha-beta cuts more:
        the table's best move, then the killer moves, then the rest by history."""
        if self.history:
            moves.sort(key=self.history.__getitem__, reverse=True)
        first = [tt_move] if tt_move in moves else []
        first += [k for k in self.killers.get(depth, ()) if k != tt_move and k in moves]
        if first:
            moves = first + [m for m in moves if m not in first]
        return moves

    def remember_cutoff(self, move, depth):
        """A move that caused a cutoff is probably good in similar positions too."""
        killers = self.killers.setdefault(depth, [])
        if move not in killers:
            killers.insert(0, move)
            del killers[2:]                            # keep the 2 most recent
        self.history[move] += depth * depth


# ---------------------------------------------------------------------- helpers
def put_first(children, move):
    """Move the child of `move` to the front of the list."""
    for i, child in enumerate(children):
        if child[0] == move:
            children.insert(0, children.pop(i))
            return


def score_to_table(score, ply):
    """Win/loss scores depend on how deep they were found, but the table is shared by every
    depth and every turn: store them as "win in N moves from this position" instead."""
    if score >= WIN_THRESHOLD:
        return score + ply
    if score <= -WIN_THRESHOLD:
        return score - ply
    return score


def score_from_table(score, ply):
    """Undo score_to_table for a position reached at this ply."""
    if score >= WIN_THRESHOLD:
        return score - ply
    if score <= -WIN_THRESHOLD:
        return score + ply
    return score


def position_key(pieces, reserves, player_to_move):
    """Transposition table key: the 6 bitboards, both reserves and whose turn it is."""
    return (*pieces, *reserves[1], *reserves[2], player_to_move)


def to_move(move):
    """Our (src, dest, size) tuple -> the referee's Move. src == -1 means from the reserve."""
    src, dest, size = move
    return Move(None if src == -1 else divmod(src, BOARD_SIZE), divmod(dest, BOARD_SIZE), size)


# ---------------------------------------------------------------------- bitboards
# Square (r, c) is bit 4*r + c.  pieces[(player - 1) * 3 + size] = squares holding that piece.

def bit(r, c):
    """The bit of square (r, c)."""
    return 1 << (BOARD_SIZE * r + c)


def to_bitboards(board):
    """The numpy board -> 6 bitboards (one per player and size) and the obstacle bitboard."""
    pieces = [0] * 6
    obstacle = 0
    cells = board.tolist()                       # plain lists are faster to read
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            for s in range(NUM_SIZES):
                owner = cells[r][c][s]
                if owner == OBSTACLE:
                    obstacle |= bit(r, c)
                elif owner != EMPTY:
                    pieces[(owner - 1) * NUM_SIZES + s] |= bit(r, c)
    return pieces, obstacle


def get_top_pieces(pieces):
    """Squares where each player has the top piece: (player 1, player 2)."""
    medium = pieces[1] | pieces[4]
    large = pieces[2] | pieces[5]
    p1 = pieces[2] | (pieces[1] & ~large) | (pieces[0] & ~large & ~medium)
    p2 = pieces[5] | (pieces[4] & ~large) | (pieces[3] & ~large & ~medium)
    return p1, p2


def get_winnable_lines(obstacle):
    """Every line as a bitmask, leaving out lines through the obstacle."""
    masks = []
    for line in LINES[WIN_LENGTH]:
        mask = 0
        for r, c in line:
            mask |= bit(r, c)
        if not mask & obstacle:
            masks.append(mask)
    return masks


def bitboard_winner(pieces, win_lines, last_mover):
    """Like helpers.check_winner: the opponent's line counts first (uncovering rule)."""
    p1_top, p2_top = get_top_pieces(pieces)
    mover_top, opponent_top = (p1_top, p2_top) if last_mover == 1 else (p2_top, p1_top)
    for line in win_lines:
        if opponent_top & line == line:
            return 3 - last_mover
    for line in win_lines:
        if mover_top & line == line:
            return last_mover
    return 0


def _squares_of(mask):
    squares = []
    while mask:
        lowest = mask & -mask                    # lowest bit that is on
        squares.append(lowest.bit_length() - 1)
        mask ^= lowest
    return tuple(squares)


# SQUARES_IN[mask] = the squares whose bit is on, for all 65,536 masks (built once, ~0.06 s)
SQUARES_IN = [_squares_of(mask) for mask in range(1 << (BOARD_SIZE * BOARD_SIZE))]


def bitboard_moves(pieces, obstacle, reserves, player):
    """All legal moves of `player` as (src, dest, size) tuples; src == -1 for the reserve."""
    small = pieces[0] | pieces[3]
    medium = pieces[1] | pieces[4]
    large = pieces[2] | pieces[5]
    open_squares = ALL_SQUARES & ~obstacle
    # fits[s] = squares a piece of size s can go to (nothing of size s or bigger there)
    fits = (open_squares & ~(small | medium | large),
            open_squares & ~(medium | large),
            open_squares & ~large)

    moves = []
    for s in range(NUM_SIZES):                   # from the reserve
        if reserves[player][s] > 0:
            moves += [(-1, dest, s) for dest in SQUARES_IN[fits[s]]]
    if ALLOW_MOVES:                              # top pieces already on the board
        base = (player - 1) * NUM_SIZES
        my_tops = (pieces[base] & ~medium & ~large, pieces[base + 1] & ~large, pieces[base + 2])
        for s, tops in enumerate(my_tops):
            for src in SQUARES_IN[tops]:
                moves += [(src, dest, s) for dest in SQUARES_IN[fits[s]]]
    return moves


def bitboard_play(pieces, reserves, player, move):
    """New (pieces, reserves) after the move. The inputs are not changed."""
    src, dest, size = move
    index = (player - 1) * NUM_SIZES + size
    new_pieces = pieces.copy()
    new_pieces[index] |= 1 << dest
    if src == -1:                                # from the reserve: one fewer of that size
        new_reserves = list(reserves)
        new_reserves[player] = reserves[player].copy()
        new_reserves[player][size] -= 1
    else:                                        # on the board: lift it from src
        new_pieces[index] &= ~(1 << src)
        new_reserves = reserves                  # unchanged, so share it
    return new_pieces, new_reserves


def can_win_now(pieces, reserves, win_lines, player):
    """True if `player`, to move, can complete a line in one move.
    Only lines where they already have all but one top piece are checked, so it is cheap.
    The missing square needs a bigger piece than its top: from the reserve (always wins), or
    moved from outside the line (checked with bitboard_winner: lifting it could uncover an
    opponent line). Moving one of the line's own pieces is not tried (very rare)."""
    small = pieces[0] | pieces[3]
    medium = pieces[1] | pieces[4]
    large = pieces[2] | pieces[5]
    base = (player - 1) * NUM_SIZES
    my_tops = (pieces[base] & ~medium & ~large, pieces[base + 1] & ~large, pieces[base + 2])
    mine_all = my_tops[0] | my_tops[1] | my_tops[2]
    for line in win_lines:
        mine = mine_all & line
        if mine.bit_count() != WIN_LENGTH - 1:
            continue
        target = line & ~mine                    # the one missing square
        if target & large:
            continue                             # a large can never be covered
        need = 2 if target & medium else 1 if target & small else 0   # smallest size that fits
        if any(reserves[player][s] for s in range(need, NUM_SIZES)):
            return True
        dest = target.bit_length() - 1
        for s in range(need, NUM_SIZES):
            for src in SQUARES_IN[my_tops[s] & ~line]:
                new_pieces, _ = bitboard_play(pieces, reserves, player, (src, dest, s))
                if bitboard_winner(new_pieces, win_lines, player) == player:
                    return True
    return False


# ---------------------------------------------------------------------- evaluation
def _line_points_table(weight):
    """table[smalls][mediums][larges] = points of a line with those top pieces."""
    n = WIN_LENGTH + 1
    return [[[round(weight * LINE_BASE ** (s + m + l) * MEDIUM_FACTOR ** m * LARGE_FACTOR ** l)
              for l in range(n)] for m in range(n)] for s in range(n)]


MY_LINE_POINTS = _line_points_table(1.0)
OPPONENT_LINE_POINTS = _line_points_table(OPPONENT_WEIGHT)


def bitboard_evaluate(pieces, reserves, win_lines, player):
    """Our line points minus the opponent's, in one pass over the lines.
    A line counts for a side if it has their pieces on it and is still winnable for them:
    either the other side has nothing on it, or their reserve can cover everything in the way."""
    opponent = 3 - player
    medium = pieces[1] | pieces[4]
    large = pieces[2] | pieces[5]
    my_base, op_base = (player - 1) * NUM_SIZES, (opponent - 1) * NUM_SIZES
    # top pieces per size: a small is on top if no medium or large covers it, a medium if no large
    my_s, my_m, my_l = pieces[my_base] & ~medium & ~large, pieces[my_base + 1] & ~large, pieces[my_base + 2]
    op_s, op_m, op_l = pieces[op_base] & ~medium & ~large, pieces[op_base + 1] & ~large, pieces[op_base + 2]
    my_all = my_s | my_m | my_l
    op_all = op_s | op_m | op_l

    score = 0
    pinned_op = pinned_me = 0     # larges that cannot move without giving the other side a line
    for line in win_lines:
        mine = my_all & line
        theirs = op_all & line
        if theirs & op_l and mine.bit_count() == WIN_LENGTH - 1:
            pinned_op |= theirs                      # their large is the only thing blocking our line
        elif mine & my_l and theirs.bit_count() == WIN_LENGTH - 1:
            pinned_me |= mine
        if mine and (not theirs or can_cover_line(line, op_s, op_m, op_l, reserves[player])):
            score += MY_LINE_POINTS[(my_s & line).bit_count()][(my_m & line).bit_count()][(my_l & line).bit_count()]
        if theirs and (not mine or can_cover_line(line, my_s, my_m, my_l, reserves[opponent])):
            score -= OPPONENT_LINE_POINTS[(op_s & line).bit_count()][(op_m & line).bit_count()][(op_l & line).bit_count()]
    score += PIN_VALUE * (pinned_op.bit_count() - pinned_me.bit_count())
    return score


def can_cover_line(line, small, medium, large, reserve):
    """Can `reserve` cover every one of these pieces on the line?
    Larges cannot be covered, mediums need a large, smalls need any medium or large left."""
    if large & line:
        return False
    mediums = (medium & line).bit_count()
    smalls = (small & line).bit_count()
    return mediums <= reserve[2] and smalls <= reserve[1] + reserve[2] - mediums
