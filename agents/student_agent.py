"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

MAX_DEPTH = 20
TIME_LIMIT = 1.7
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

        # 1.Check for immidiate wins then add states to children
        children = []
        for move in legal_moves:
            new_board, new_reserves = simulate_move(board, reserves, player, move)
            if check_winner(new_board, player) == player:
                return move                             # immediate win: no search needed
            children.append((move, new_board, new_reserves))

        # 2. Iterative deepening try all depths until no time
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

                if score >= 1000:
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
    """simulates 1 move"""
    new_board, new_reserves = copy_state(board, reserves)  # copy board and reserves
    execute_move(new_board, new_reserves, player, move)  # simulate the move on the copy
    return new_board, new_reserves  # the position after the move


def minimax(board, reserves, depth, alpha, beta, player_to_move, me, deadline):
    """Return score for this move with depth x"""
    if time.perf_counter() > deadline:
        raise SearchTimeout
    last_mover = 3 - player_to_move

    # 1. Check if Winner
    winner = check_winner(board, last_mover)
    if winner == me:
        return 1000
    if winner != 0:
        return -1000


    # 2. If depth == 0 then we can not search further return 0 since inconclusive
    if depth == 0:
        return 0


    # 3. Tries every move and appends the score
    moves = get_valid_moves(board, reserves, player_to_move)

   #Rare case no moves
    if not moves:
        if player_to_move == me:
            return -1000
        return 1000



    # 4. minimax return with alpha beta
    if player_to_move == me:
        best = -float("inf")
        for move in moves:
            new_board, new_reserves = simulate_move(board, reserves, player_to_move, move)
            score = minimax(new_board, new_reserves, depth - 1, alpha, beta, 3 - player_to_move, me, deadline)
            best = max(best, score)
            alpha = max(alpha, best)
            if alpha >= beta:
                break           #the opponent wont let this happpen
        return best
    else:
        best = float("inf")
        for move in moves:
            new_board, new_reserves = simulate_move(board, reserves, player_to_move, move)
            score = minimax(new_board, new_reserves, depth - 1, alpha, beta, 3 - player_to_move, me, deadline)
            best = min(best, score)
            beta = min(beta, best)
            if alpha >= beta:
                break  # I already have something better elsewhere
        return best

def search_root(children, depth, player, opponent, deadline):
    """Gives best move and score for depth x, for itterative deepening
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
    """This is a function to get us the best move from last depth"""
    for i, child in enumerate(children):
        if child[0] == best_move:
            children.insert(0, children.pop(i))   # take it out, put it at the front
            return
