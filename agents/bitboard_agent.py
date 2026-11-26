"""Bitboard agent: same idea as student_agent but on bitboards, with a transposition table
and move ordering so it searches a lot deeper.

Run it with the file path (it is not in agents/__init__.py):
    python simulator.py --player_1 agents/bitboard_agent.py --player_2 student_agent --autoplay --autoplay_runs 10
To submit it, copy it over agents/student_agent.py.
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, get_valid_moves, LINES
from constants import *
from collections import defaultdict
import numpy as np
import time


REP_PENALTY = 1_000_000   # This is a penalty if we go into a position we have before (avoid repetition)
MAX_DEPTH = 20
TIME_LIMIT = 1.7
WIN_SCORE = 10_000_000
DEBUG = False
ALL_SQUARES = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1      # all 16 bits on
TT_MAX_ENTRIES = 400_000     # about 180 MB max for the whole agent, limit is 500 MB

# what kind of score is saved in the table
EXACT = 0       # we searched everything, real score
LOWER = 1       # we got cut off because it was too good, real score is at least this
UPPER = 2       # nothing beat alpha, real score is at most this


class SearchTimeout(Exception):
    """Raised inside the search when we pass the deadline."""


@register_agent("student_agent")          # do not change this string
class BitboardAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "BitboardAgent"
        self.win_lines = None     # lines we can win on, obstacle never moves so only compute once
        self.tt = {}              # transposition table: position -> (depth, score, kind, best move)
        self.turns_played = 0     # how many times step was called, to know what ply we are at
        self.history_seen = {}   #how many times have we seen this position

    def step(self, board, reserves, player, opponent):
        """Return the best move with iterative deepening alpha beta on bitboards"""
        start = time.perf_counter()

        # 0. convert the board to bitboards once, the search only uses ints after this
        pieces, obstacle = to_bitboards(board)
        reserves_list = reserves.tolist()
        if self.win_lines is None:
            self.win_lines = get_winnable_lines(obstacle)

        here = position_key(pieces, reserves_list, player)        # remember position
        self.history_seen[here] = self.history_seen.get(here, 0) + 1

        legal_moves = bitboard_moves(pieces, obstacle, reserves_list, player)
        if not legal_moves:
            return get_valid_moves(board, reserves, player)[0]   # should never happen, just in case

        # 1. check for immediate wins then save the states for the search
        newState = []
        for move in legal_moves:
            new_pieces, new_reserves = bitboard_play(pieces, reserves_list, player, move)
            if bitboard_winner(new_pieces, self.win_lines, player) == player:
                return to_move(move)                  # immediate win: no search needed
            newState.append((move, new_pieces, new_reserves))

        # 2. set up the search for this turn
        current_ply = 2 * self.turns_played + player - 1    # README: our k-th call is ply 2k + player - 1
        self.turns_played += 1
        plies_left = MAX_PLIES - current_ply                # no point searching past the 100 ply draw
        if len(self.tt) > TT_MAX_ENTRIES:
            self.tt.clear()                                 # dont go over the memory limit

        self.me = player
        self.deadline = start + TIME_LIMIT
        self.obstacle = obstacle
        self.killers = {}         # depth -> the last 2 moves that caused a cutoff at that depth
        self.history = defaultdict(int)
        self.nodes = 0

        # 3. iterative deepening until we run out of time
        best_move = legal_moves[0]
        depth = 1
        depth_reached = 0
        try:
            while depth <= min(MAX_DEPTH, plies_left):
                move, score = self.search_root(newState, depth)
                best_move = move
                depth_reached = depth
                if score >= WIN_SCORE:
                    break  # forced win found
                put_best_first(newState, best_move)   # search last depth's best move first
                depth += 1
        except SearchTimeout:
            pass  # no more time, keep the best move from the last finished depth

        # DEBUG
        self.last_depth = depth_reached
        self.last_nodes = self.nodes
        if DEBUG:
            elapsed = time.perf_counter() - start
            print(f"[P{player}] depth {depth_reached} | {len(legal_moves)} moves | "
                  f"{self.nodes} nodes | tt {len(self.tt)} | {elapsed:.2f} s")

        #remember the positon our move creates
        for move, new_pieces, new_reserves in newState:
            if move == best_move:
                key = position_key(new_pieces, new_reserves, opponent)
                self.history_seen[key] = self.history_seen.get(key, 0) + 1

        return to_move(best_move)

    def search_root(self, children, depth):
        """Gives best move and score for depth x, for iterative deepening"""
        best_move = children[0][0]
        best_score = -float("inf")
        for move, new_pieces, new_reserves in children:
            # step 4: moves back into a position we already had lose REP_PENALTY per earlier time
            seen = self.history_seen.get(position_key(new_pieces, new_reserves, 3 - self.me), 0)
            penalty = REP_PENALTY * seen
            score = self.minimax(new_pieces, new_reserves, depth - 1,
                                 best_score + penalty, float("inf"), 3 - self.me) - penalty
            if score > best_score:
                best_score = score
                best_move = move
        return best_move, best_score

    def minimax(self, pieces, reserves, depth, alpha, beta, player_to_move):
        """Return score for this position with depth x (alpha beta + transposition table)
        Scores are always from our point of view so the table stays good between turns."""
        self.nodes += 1
        if time.perf_counter() > self.deadline:
            raise SearchTimeout
        me = self.me
        last_mover = 3 - player_to_move

        # 1. Check if winner
        winner = bitboard_winner(pieces, self.win_lines, last_mover)
        if winner == me:
            return WIN_SCORE
        if winner != 0:
            return -WIN_SCORE

        # 2. If depth == 0 we can not search further so use the eval
        if depth == 0:
            return bitboard_evaluate(pieces, reserves, self.win_lines, me)

        # 3. Check the transposition table, maybe we already searched this position
        key = position_key(pieces, reserves, player_to_move)
        saved = self.tt.get(key)
        tt_move = None
        if saved is not None:
            saved_depth, saved_score, saved_kind, tt_move = saved
            if saved_depth >= depth:              # searched at least as deep, we can reuse it
                if saved_kind == EXACT:
                    return saved_score
                if saved_kind == LOWER and saved_score >= beta:
                    return saved_score
                if saved_kind == UPPER and saved_score <= alpha:
                    return saved_score

        # 4. Get the moves and put the best looking ones first
        moves = bitboard_moves(pieces, self.obstacle, reserves, player_to_move)

        # Rare case no moves
        if not moves:
            if player_to_move == me:
                return -WIN_SCORE
            return WIN_SCORE
        moves = self.order_moves(moves, tt_move, depth)

        # 5. minimax with alpha beta
        alpha_start = alpha
        beta_start = beta
        best_move = moves[0]
        if player_to_move == me:
            best = -float("inf")
            for move in moves:
                new_pieces, new_reserves = bitboard_play(pieces, reserves, player_to_move, move)
                score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, beta, 3 - player_to_move)
                if score > best:
                    best = score
                    best_move = move
                alpha = max(alpha, best)
                if alpha >= beta:
                    self.remember_cutoff(move, depth)
                    break  # the opponent wont let this happen
        else:
            best = float("inf")
            for move in moves:
                new_pieces, new_reserves = bitboard_play(pieces, reserves, player_to_move, move)
                score = self.minimax(new_pieces, new_reserves, depth - 1, alpha, beta, 3 - player_to_move)
                if score < best:
                    best = score
                    best_move = move
                beta = min(beta, best)
                if alpha >= beta:
                    self.remember_cutoff(move, depth)
                    break  # I already have something better elsewhere

        # 6. Save the result in the table (exact score, or only a bound if we got cut off)
        if best <= alpha_start:
            kind = UPPER
        elif best >= beta_start:
            kind = LOWER
        else:
            kind = EXACT
        self.tt[key] = (depth, best, kind, best_move)
        return best

    def order_moves(self, moves, tt_move, depth):
        """Put the moves most likely to be good first so alpha beta cuts more:
        1. the table's best move  2. killer moves  3. the rest sorted by history"""
        if self.history:
            moves.sort(key=self.history.__getitem__, reverse=True)

        first = []
        if tt_move is not None and tt_move in moves:
            first.append(tt_move)
        for killer in self.killers.get(depth, []):
            if killer != tt_move and killer in moves:
                first.append(killer)

        if first:
            rest = [move for move in moves if move not in first]
            moves = first + rest
        return moves

    def remember_cutoff(self, move, depth):
        """A move that caused a cutoff is probably good in similar positions too, remember it"""
        killers = self.killers.setdefault(depth, [])
        if move not in killers:
            killers.insert(0, move)
            del killers[2:]   # only keep the 2 most recent
        self.history[move] += depth * depth


def put_best_first(children, best_move):
    """This is a function to get us the best move from last depth"""
    for i, child in enumerate(children):
        if child[0] == best_move:
            children.insert(0, children.pop(i))   # take it out, put it at the front
            return


def position_key(pieces, reserves, player_to_move):
    """Key for the transposition table: the 6 boards, both reserves and whose turn it is"""
    return (*pieces, *reserves[1], *reserves[2], player_to_move)


def to_move(move):
    """Turn our (src, dest, size) tuple back into a Move for the referee"""
    src, dest, size = move
    if src == -1:
        src_cell = None
    else:
        src_cell = divmod(src, BOARD_SIZE)       # square number -> (row, col)
    return Move(src_cell, divmod(dest, BOARD_SIZE), size)


# ---------------------------------------------------------------- bitboards
# Square (r, c) is bit 4*r + c.  pieces[(player - 1) * 3 + size] = squares holding that piece.

def bit(r, c):
    """ returns the square in bit form? Basically we go from (r, c) format to 16bit which is much faster"""
    return 1 << (BOARD_SIZE * r + c)


def to_bitboards(board):
    """Convert the numpy board into bit board
    basically 6 boards (16bits) (1 for each square) and

    6 boards since 6 possible pieces: small medium large p1, small medium large p2
    """
    pieces = [0] * 6
    obstacle = 0 #default obstacle position
    cells = board.tolist()                       # plain lists: fast to read
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            for s in range(NUM_SIZES):
                owner = cells[r][c][s]
                if owner == OBSTACLE:
                    obstacle |= bit(r, c)
                elif owner != EMPTY:
                    player_offset = (owner - 1) * NUM_SIZES  # P1's numbers start at index 0, P2's at index 3.
                    index = player_offset + s  # + size: 0 small, 1 medium, 2 large
                    pieces[index] |= bit(r, c)  # turn this square on in that number
    return pieces, obstacle


def get_top_pieces(pieces):
    """Helper function to tell us which squares have pieces for a team)"""
    large = pieces[2] | pieces[5]          # squares with any large
    medium = pieces[1] | pieces[4]         # squares with any medium

    p1_top = pieces[2] | (pieces[1] & ~large) | (pieces[0] & ~large & ~medium) #checks for large, then checks medium and makes sure no large, then checks for small make sure no large or medium
    p2_top = pieces[5] | (pieces[4] & ~large) | (pieces[3] & ~large & ~medium)
    return p1_top, p2_top


def get_winnable_lines(obstacle):
    """Every winnable line as one bitmask. Lines through the obstacle are left out."""
    masks = []
    for line in LINES[WIN_LENGTH]:
        mask = 0
        for (r, c) in line:
            mask |= bit(r, c)  #add all lines to mask
        if (mask & obstacle) == 0:         # line doesn't touch the obstacle
            masks.append(mask)
    return masks


def bitboard_winner(pieces, win_lines, last_mover):
    """Same as check_winner but almost 30x faster"""
    p1_top, p2_top = get_top_pieces(pieces)
    tops = (0, p1_top, p2_top)   #Lookup table tops[0] = 0, tops[1] = p1_top, tops[2] = p2_top


    opponent = 3 - last_mover
    opp_top = tops[opponent]
    my_top = tops[last_mover]

    for line in win_lines:                      # 1. opponent first (reveal rule)
        if (opp_top & line) == line:
            return opponent

    for line in win_lines:                      # 2. then the player who just moved
        if (my_top & line) == line:
            return last_mover

    return 0                                # nobody has a line


def _squares_of(mask):
    squares = []
    while mask:
        lowest = mask & -mask
        squares.append(lowest.bit_length() - 1)
        mask ^= lowest
    return tuple(squares)


# SQUARES_IN[mask] = the squares whose bit is on, for all 65,536 masks (built once, ~0.06 s)
SQUARES_IN = [_squares_of(mask) for mask in range(1 << (BOARD_SIZE * BOARD_SIZE))]


def occupied_squares(mask):
    """List the square numbers (0-15) whose bit is on in `mask`."""
    return SQUARES_IN[mask]


def bitboard_moves(pieces, obstacle, reserves, player):
    """Like get_valid_moves but 7x faster """
    small = pieces[0] | pieces[3]
    medium = pieces[1] | pieces[4]
    large = pieces[2] | pieces[5]
    open_squares = ALL_SQUARES & ~obstacle

    # fits[s] = squares where a piece of size s can go (nothing of size s or bigger there)
    fits = (open_squares & ~(small | medium | large),
            open_squares & ~(medium | large),
            open_squares & ~large)

    moves = []
    # Add moves that play from the reserve
    for s in range(NUM_SIZES):
        if reserves[player][s] > 0:
            for dest in occupied_squares(fits[s]):
                moves.append((-1, dest, s))

    # 2. Add moves that play from the board
    if ALLOW_MOVES:
        base = (player - 1) * NUM_SIZES
        my_tops = (pieces[base] & ~medium & ~large,     # my smalls that are on top
                   pieces[base + 1] & ~large,           # my mediums that are on top
                   pieces[base + 2])                    # my larges (always on top)
        for s in range(NUM_SIZES):
            for src in occupied_squares(my_tops[s]):
                for dest in occupied_squares(fits[s]):
                    moves.append((src, dest, s))
    return moves


def bitboard_play(pieces, reserves, player, move):
    """bitboard version of simulate move"""
    src, dest, size = move                       #split the tuple
    index = (player - 1) * NUM_SIZES + size      # which of the 6 boards this piece lives in

    new_pieces = pieces.copy()                   # 6 ints: very cheap to copy
    new_pieces[index] |= 1 << dest               # piece appears on dest

    if src == -1:                                # reserve move
        new_reserves = list(reserves)            # copy the outer list
        new_reserves[player] = reserves[player].copy()
        new_reserves[player][size] -= 1
    else:                                        # board move
        new_pieces[index] &= ~(1 << src)
        new_reserves = reserves                  # reserves unchanged: reuse them
    return new_pieces, new_reserves


def bitboard_evaluate(pieces, reserves, win_lines, player):
    """My line score minus the opponent's, in ONE pass over the lines (same scores as before)."""
    large = pieces[2] | pieces[5]
    medium = pieces[1] | pieces[4]
    opponent = 3 - player
    my_base = (player - 1) * NUM_SIZES
    opp_base = (opponent - 1) * NUM_SIZES

    # top pieces by size: smalls on top, mediums on top, larges
    my_s, my_m, my_l = pieces[my_base] & ~medium & ~large, pieces[my_base + 1] & ~large, pieces[my_base + 2]
    op_s, op_m, op_l = pieces[opp_base] & ~medium & ~large, pieces[opp_base + 1] & ~large, pieces[opp_base + 2]
    my_all = my_s | my_m | my_l
    op_all = op_s | op_m | op_l
    my_res = reserves[player]
    op_res = reserves[opponent]

    score = 0
    for line in win_lines:
        mine = my_all & line
        theirs = op_all & line

        # my side of the line
        if mine and not (theirs and not can_cover_line(line, op_s, op_m, op_l, my_res)):
            score += line_points(line, my_s, my_m, my_l)

        # the opponent's side of the line
        if theirs and not (mine and not can_cover_line(line, my_s, my_m, my_l, op_res)):
            score -= line_points(line, op_s, op_m, op_l)
    return score


def can_cover_line(line, blocker_s, blocker_m, blocker_l, reserve):
    """Can this reserve cover every blocking piece on the line?
    Larges can't be covered, mediums need a large, smalls need whatever is left."""
    if blocker_l & line:
        return False
    mediums = (blocker_m & line).bit_count()
    smalls = (blocker_s & line).bit_count()
    return mediums <= reserve[2] and smalls <= reserve[1] + reserve[2] - mediums


def line_points(line, s, m, l):
    """Product of the pieces on the line: small 10, medium 20, large 30."""
    smalls = (s & line).bit_count()
    mediums = (m & line).bit_count()
    larges = (l & line).bit_count()
    return 10 ** (smalls + mediums + larges) * 2 ** mediums * 3 ** larges
