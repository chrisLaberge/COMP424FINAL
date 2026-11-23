"""Student agent: edit ONLY this file."""
from Tools.scripts.generate_re_casefix import alpha

from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

SEARCH_DEPTH = 3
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

        # 2. Minimax on the positions we already have (no second simulate_move)
        best_move = legal_moves[0]
        best_score = -float("inf")
        for move, new_board, new_reserves in children:
            score = minimax(new_board, new_reserves, SEARCH_DEPTH - 1, best_score, float("inf"), opponent, player)
            if score > best_score:
                best_score = score
                best_move = move

        return best_move




def simulate_move(board, reserves, player, move):
    """simulates 1 move"""
    new_board, new_reserves = copy_state(board, reserves)  # copy board and reserves
    execute_move(new_board, new_reserves, player, move)  # simulate the move on the copy
    return new_board, new_reserves  # the position after the move


def minimax(board, reserves, depth, alpha, beta, player_to_move, me):
    """Return score for this move with depth x"""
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
            score = minimax(new_board, new_reserves, depth - 1, alpha, beta, 3 - player_to_move, me)
            best = max(best, score)
            alpha = max(alpha, best)
            if alpha >= beta:
                break           #the opponent wont let this happpen
        return best
    else:
        best = float("inf")
        for move in moves:
            new_board, new_reserves = simulate_move(board, reserves, player_to_move, move)
            score = minimax(new_board, new_reserves, depth - 1, alpha, beta, 3 - player_to_move, me)
            best = min(best, score)
            beta = min(beta, best)
            if alpha >= beta:
                break  # I already have something better elsewhere
        return best