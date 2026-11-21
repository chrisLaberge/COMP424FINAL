"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time



def can_cover(opponent_sizes, reserves, player):
    available = reserves[player].copy()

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
    """
    Empty worth: 1
    Small worth: 10
    Medium worth: 20
    Large worth: 30 
    """


    opponent = 3 - player
    score = 0

    # for every winnable line (4-horizontal, 4-vertical, 2-diagonal)
    for line in LINES[WIN_LENGTH]: 
        line_owners = [owners[r, c] for r, c in line] # extract who owns what on that line in a size-4 arr
        line_sizes = [sizes[r, c] for r, c in line] # extract what is placed where in a size-4 arr

        if OBSTACLE in line_owners:
            continue # skip this line if there is an obstacle, nobody can win here


        # For now, eval_helper is called twice for player and opponent, 
        # maybe we can speed it up by calling it once and returning a tuple

        own_count = line_owners.count(player) # how many pieces player has active on that line

        if own_count == 0:
            continue # skip this line if there are no relevant pieces to count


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
        
        



def eval(board, reserves, player):
    """Evaluate the board from the given player's pov"""

    owners, sizes = top_view(board)

    opponent = 3 - player # if player = 1, opp = 2 (3-1), else if player = 2, opp = 1 (3-2)

    player_score = eval_helper(owners, sizes, reserves, player)
    opponent_score = eval_helper(owners, sizes, reserves, opponent)

    return player_score - opponent_score
    



# TODO: def min_max(board, reserve, to_move, depth, a, b, player, deadline):



@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.






        return random_move(board, reserves, player)
