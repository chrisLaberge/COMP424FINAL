"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

MAX_DEPTH = 20
TIME_LIMIT = 1.7
WIN_SCORE = 10_000_000
DEBUG = False            #for testing


class SearchTimeout(Exception):   # right: inherits from Exception, so it can be raised
    """Raised inside the search when we pass the deadline."""

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"





    def step(self, board, reserves, player, opponent):
        """Return the Best minmax Move with set depth"""

        start = time.perf_counter()
        legal_moves = get_valid_moves(board, reserves, player)
        children = [] # children is a list of all the possible next game states

        # 1. Check for immediate wins then add states to children
        for move in legal_moves:
            new_board, new_reserves = simulate_move(board, reserves, player, move)
            if check_winner(new_board, player) == player:
                return move                             # immediate win: no search needed
            children.append((move, new_board, new_reserves))

        # 2. Iterative deepening, try going deeper until time runs out
        deadline = start + TIME_LIMIT
        best_move = legal_moves[0]
        depth = 1

        # DEBUG
        depth_reached = 0

        try:
            while depth <= MAX_DEPTH:
                move, score = search_root(children, depth, player, opponent, deadline)
                best_move = move

                # DEBUG
                depth_reached = depth

                if score >= WIN_SCORE:
                    break  # forced win found

                # search last depth's best move first next time (better pruning)
                put_best_first(children, best_move)
                depth += 1
        except SearchTimeout:
            pass  #no more time keep best

        if DEBUG:
            elapsed = time.perf_counter() - start
            print(f"[P{player}] depth {depth_reached} | {len(legal_moves)} moves | {elapsed:.2f} s")


        return best_move




def simulate_move(board, reserves, player, move):
    """
    Returns (new_board, new_reserves) after applying move to board and reserves,
    Doesn't change the given board and reserves.
    """
    new_board, new_reserves = copy_state(board, reserves)  # copy board and reserves
    execute_move(new_board, new_reserves, player, move)  # simulate the move on the copy
    return new_board, new_reserves  # the position after the move


def minimax(board, reserves, depth, alpha, beta, player_to_move, root_player, deadline):
    """Return score for this move with depth x"""

    if time.perf_counter() > deadline:
        raise SearchTimeout

    last_mover = 3 - player_to_move


    # BASE CASE: 
    # we win with this move or 
    # we've reached a desired depth and evaluate the state

    # 1. Terminal check: did the move that led to this state win? (last_mover produced this state)
    winner = check_winner(board, last_mover)
    if winner == root_player:
        return WIN_SCORE
    if winner != 0:
        return -WIN_SCORE


    # 2. Reached desired depth: evaluate with heuristic
    if depth == 0:
        return evaluate(board, reserves, root_player)


    # RECURSIVE CASE:

    moves = get_valid_moves(board, reserves, player_to_move)
   # edge case: no moves
    if not moves:
        if player_to_move == root_player:
            return -WIN_SCORE
        return WIN_SCORE

    # 4. Minimax with alpha beta

    if player_to_move == root_player:
        # MAX node: we choose the highest-scoring move
        best = -float("inf")
        for move in moves:
            new_board, new_reserves = simulate_move(board, reserves, player_to_move, move)
            score = minimax(new_board, new_reserves, depth - 1, alpha, beta, 3 - player_to_move, root_player, deadline)
            best = max(best, score)
            alpha = max(alpha, best)    # raise our guaranteed floor
            if alpha >= beta:
                break                   # opponent won't allow this -> prune
        return best
    else:
        # MIN node: opponent chooses the lowest scoring move for us
        best = float("inf")
        for move in moves:
            new_board, new_reserves = simulate_move(board, reserves, player_to_move, move)
            score = minimax(new_board, new_reserves, depth - 1, alpha, beta, 3 - player_to_move, root_player, deadline)
            best = min(best, score)
            beta = min(beta, best)      # lower the opponent's guaranteed ceiling
            if alpha >= beta:
                break                   # we already have a better option -> prune
        return best

def search_root(children, depth, player, opponent, deadline):
    """Return (best_move, best_score) for a given depth search over children
    """
    best_move = children[0][0]
    best_score = -float("inf")
    for move, new_board, new_reserves in children:
        score = minimax(new_board, new_reserves, depth - 1,
                        best_score, float("inf"), opponent, player, deadline)
        if score > best_score:
            best_score = score
            best_move = move
    return best_move, best_score


def put_best_first(children, best_move):
    """Move the child matching best_move to the front of children (in place)
    idea: trying the previously best move first improves alpha-beta
    pruning on the next, deeper iteration of iterative deepening
    """
    for i, child in enumerate(children):
        if child[0] == best_move:
            children.insert(0, children.pop(i))   # take it out, put it at the front
            return


# ------------ Evaluation heuristic for minimax ---------------

def can_cover(opponent_sizes, reserves, player):
    available = list(reserves[player])

    # cover the largest opposing pieces first
    for opponent_size in sorted(opponent_sizes, reverse=True):
        found = False

        for size in range(NUM_SIZES - 1, opponent_size, -1):
            if available[size] > 0:
                available[size] -= 1
                found = True
                break

        if not found:
            return False

    return True


def eval_helper(owners, sizes, reserves, player):

    opponent = 3 - player
    score = 0

    # for every winnable line (4-horizontal, 4-vertical, 2-diagonal)
    for line in LINES[WIN_LENGTH]:
        line_owners = [owners[r][c] for r, c in line]# extract who owns what on that line in a size-4 arr
        line_sizes = [sizes[r][c] for r, c in line]# extract what is placed where in a size-4 arr

        if OBSTACLE in line_owners:
            continue  # skip this line if there is an obstacle, nobody can win here

        # For now, eval_helper is called twice for player and opponent,
        # maybe we can speed it up by calling it once and returning a tuple

        own_count = line_owners.count(player)  # how many pieces player has active on that line

        if own_count == 0:
            continue  # skip this line if there are no relevant pieces to count

        # if a line contains pieces from both players, check if our available reserve pieces can cover them
        opponent_sizes = []
        for i in range(len(line)):
            if line_owners[i] == opponent:
                opponent_sizes.append(line_sizes[i])

        if opponent_sizes:
            if not can_cover(opponent_sizes, reserves, player):
                continue

        # Assign the scores: Empty=1, Small=10, Medium=20, Large=30
        line_score = 1
        for i in range(len(line)):
            if line_owners[i] == player:
                line_score *= (line_sizes[i] + 1) * 10

        score += line_score

    return score


def evaluate(board, reserves, player):
    """Evaluate the board from the given player's pov.
    Positions evaluating high/low should point towards a win/loss, results around zero -> draw
    """

    owners, sizes = top_view(board)
    owners, sizes = owners.tolist(), sizes.tolist()   # plain lists are ~6x faster to read so I converted them


    opponent = 3 - player  # if player = 1, opp = 2 (3-1), else if player = 2, opp = 1 (3-2)

    player_score = eval_helper(owners, sizes, reserves, player)
    opponent_score = eval_helper(owners, sizes, reserves, opponent)

    return player_score - opponent_score