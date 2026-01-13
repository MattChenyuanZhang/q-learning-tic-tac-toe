from collections import defaultdict
import numpy as np
import random

################# Step1: Create and Initialize the Q Table to 0s ##############

# Initialize a default dictionary which has a default 9 * 1 0s value
Q_Table_X = defaultdict(lambda: np.zeros(9)) # Initialize Q Table for player X 
Q_Table_O = defaultdict(lambda: np.zeros(9)) # Initialize Q Table for player O

################# Step2: Define the Reward Policy Function ##############

WIN_LINES = [
    (0, 1, 2),  # rows
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),  # columns
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),  # diagonals
    (2, 4, 6)
]

# Two purposes: 1). Define the reward value 
#               2). Determine when the game ends, so I returned a boolean value
#                   which is true when the terminal condition is satisfied
def Reward_Value_X(state):
    for a, b, c in WIN_LINES:
        line_sum = state[a] + state[b] + state[c]
        if line_sum == 3:
            return 1, True     # X wins
        elif line_sum == -3:
            return -1, True    # O wins

    if 0 not in state:
        return 0, True         # draw

    return 0, False         # game not finished

def Reward_Value_O(state):
    for a, b, c in WIN_LINES:
        line_sum = state[a] + state[b] + state[c]
        if line_sum == 3:
            return -1, True     # X wins
        elif line_sum == -3:
            return 1, True      # O wins

    if 0 not in state:
        return 0, True         # draw

    return 0, False         # game not finished


##################### Step3: Define the E-greedy Function #####################

def epsilon_greedy(Q, state, epsilon):
    """
    Q: defaultdict(lambda: np.zeros(9))
    state: length-9 tuple
    epsilon: exploration rate in [0, 1]
    return: an action index 0..8 that is legal
    """
    legal_actions = [i for i in range(9) if state[i] == 0]

    # if no legal moves, game is over
    if not legal_actions:
        return None

    # Explore: with probability epsilon
    if random.random() < epsilon:
        return random.choice(legal_actions)

    # Exploit: choose best legal action (break ties randomly)
    q_values = Q[state] 
    best_value = max(q_values[a] for a in legal_actions)
    best_actions = [a for a in legal_actions if q_values[a] == best_value]
    return random.choice(best_actions)

################### Step4: Define the Next State function ###################

def Next_State(state, action, next_player):
    s = list(state)          # convert to list so we can modify
    s[action] = next_player  # place mark
    return tuple(s)          # convert back to tuple (hashable)

################## Step5: Define the Q-Value update function ##################

# Function Purpose: update the Q_Value after entering into the next state
#                   The core part of the Q Learning algorithm
def Q_Value_X_after(state, action, next_state, reward, done):
    legal_next = [i for i in range(9) if next_state[i] == 0]
    if done == True:
        Q_Table_X[state][action] = (Q_Table_X[state][action] 
                    + alpha * (reward - Q_Table_X[state][action]))
    else:
        Q_Table_X[state][action] = (Q_Table_X[state][action] 
                    + alpha * (reward
                    - gamma * max(Q_Table_O[next_state][a] for a in legal_next)
                    - Q_Table_X[state][action]))
        
def Q_Value_O_after(state, action, next_state, reward, done):
    legal_next = [i for i in range(9) if next_state[i] == 0]
    if done == True:
        Q_Table_O[state][action] = (Q_Table_O[state][action] 
                    + alpha * (reward - Q_Table_O[state][action]))
    else:
        Q_Table_O[state][action] = (Q_Table_O[state][action] 
                    + alpha * (reward
                    - gamma * max(Q_Table_X[next_state][a] for a in legal_next)
                    - Q_Table_O[state][action]))

######################### The Main Training Part #########################

# Initialize the epsilon value to 0.5 (i.e. 50% chance it explores)
epsilon = 0.5

# Initialize the alpha value to 0.5 
alpha = 0.5

# Initialize the gamma value to 0.5 
gamma = 0.5

X_win = 0
O_win = 0
draw = 0

for epsiode in range(100000):
    next_player = 1 # First action comes from player (X)
    done = False 
    # Initialize the initial state of the agent
    state = (0, 0, 0,
             0, 0, 0,
             0, 0, 0)
    while not done:
         if next_player == 1: # Player (X)'s turn
             # E policy
             action = epsilon_greedy(Q_Table_X, state, epsilon)
             # Next State
             next_state = Next_State(state, action, next_player)
             # Update Q Table
             reward, done = Reward_Value_X(next_state)
             if reward == 0 and done == True:
                 draw += 1
             if reward == 1:
                 X_win += 1
             Q_Value_X_after(state, action, next_state, reward, done)
             state = next_state
         elif next_player == -1: # Player (O)'s turn
             # E policy
             action = epsilon_greedy(Q_Table_O, state, epsilon)
             # Next State
             next_state = Next_State(state, action, next_player)
             # Update Q Table
             reward, done = Reward_Value_O(next_state)
             if reward == 0 and done == True:
                 draw += 1
             if reward == 1:
                 O_win += 1
             Q_Value_O_after(state, action, next_state, reward, done)
             state = next_state
         next_player *= -1 # Switch the player
    epsilon *= 0.99 # Converge the epsilon value as epsiode goes

print("Times player X wins: ", X_win)
print("Times player O wins: ", O_win)
print("Times draw: ", draw)

################## Test1: trained player X VS random player O #################

# Initialize an all-zero Q Table for random player O
Q_Table_O_random = defaultdict(lambda: np.zeros(9)) 

# Initialize the alpha value to 0.5 
alpha = 0.5

# Initialize the gamma value to 0.5 
gamma = 0.5

X_win = 0
O_win = 0
draw = 0

for epsiode in range(100000):
    next_player = 1 # First action comes from trained player (X)
    done = False 
    # Initialize the initial state of the agent
    state = (0, 0, 0,
             0, 0, 0,
             0, 0, 0)
    while not done:
         if next_player == 1: # Player (X)'s turn
             # E policy, no need to explore here since it's already trained
             action = epsilon_greedy(Q_Table_X, state, 0)
             # Next State
             next_state = Next_State(state, action, next_player)
             reward, done = Reward_Value_X(next_state)
             if reward == 0 and done == True:
                 draw += 1             
             if reward == 1:
                 X_win += 1
             state = next_state
         elif next_player == -1: # Player (O)'s turn
             # E policy, 100% explore since the table are all zeros
             action = epsilon_greedy(Q_Table_O_random, state, 1)
             # Next State
             next_state = Next_State(state, action, next_player)
             reward, done = Reward_Value_O(next_state)
             if reward == 0 and done == True:
                 draw += 1
             if reward == 1:
                 O_win += 1
             state = next_state
         next_player *= -1 # Switch the player

print(X_win)
print(O_win)
print(draw)

################## Test2: trained player O VS random player X #################

# Initialize an all-zero Q Table for random player X
Q_Table_X_random = defaultdict(lambda: np.zeros(9)) 

# Initialize the alpha value to 0.5 
alpha = 0.5

# Initialize the gamma value to 0.5 
gamma = 0.5

X_win = 0
O_win = 0
draw = 0

for epsiode in range(100000):
    next_player = 1 # First action comes from random player (X)
    done = False 
    # Initialize the initial state of the agent
    state = (0, 0, 0,
             0, 0, 0,
             0, 0, 0)
    while not done:
         if next_player == 1: # Player (X)'s turn
             # E policy, 100% explore since the table are all zeros
             action = epsilon_greedy(Q_Table_X_random, state, 1)
             # Next State
             next_state = Next_State(state, action, next_player)
             reward, done = Reward_Value_X(next_state)
             if reward == 0 and done == True:
                 draw += 1             
             if reward == 1:
                 X_win += 1
             state = next_state
         elif next_player == -1: # Player (O)'s turn
             # E policy, no need to explore here since it's already trained
             action = epsilon_greedy(Q_Table_O, state, 0)
             # Next State
             next_state = Next_State(state, action, next_player)
             reward, done = Reward_Value_O(next_state)
             if reward == 0 and done == True:
                 draw += 1
             if reward == 1:
                 O_win += 1
             state = next_state
         next_player *= -1 # Switch the player

print(X_win)
print(O_win)
print(draw)

#################### Import Trained Q Table to JSON file ###################

import json
import numpy as np

def export_qtable_to_json(Q_table, path):
    # Convert tuple-keys to a compact string "0,0,1,..."
    out = {}
    for state, qvals in Q_table.items():
        key = ",".join(map(str, state))
        out[key] = [float(x) for x in qvals.tolist()]  # ensure JSON serializable
    with open(path, "w") as f:
        json.dump(out, f)

export_qtable_to_json(Q_Table_X, "Q_Table_X.json")
export_qtable_to_json(Q_Table_O, "Q_Table_O.json")
print("Exported to Q_Table_X.json and Q_Table_O.json")

# def render(state):
#     sym = {1: "X", -1: "O", 0: " "}
#     rows = []
#     for r in range(3):
#         rows.append(" | ".join(sym[state[3*r + c]] for c in range(3)))
#     print("\n" + "\n---------\n".join(rows) + "\n")

# def legal_actions(state):
#     return [i for i,v in enumerate(state) if v == 0]

# def greedy_action(Q, state):
#     acts = legal_actions(state)
#     if not acts:
#         return None
#     q = Q[state]
#     best = max(float(q[a]) for a in acts)
#     best_acts = [a for a in acts if float(q[a]) == best]
#     return random.choice(best_acts)

# def human_action(state):
#     acts = legal_actions(state)
#     while True:
#         try:
#             a = int(input(f"Your move (0-8). Legal: {acts}: "))
#             if a in acts:
#                 return a
#         except ValueError:
#             pass
#         print("Invalid move. Try again.")

# def outcome_text(reward):
#     if reward == 1: return "X wins!"
#     if reward == -1: return "O wins!"
#     return "Draw!"

# def play_human_X_vs_agent_O():
#     state = (0,) * 9
#     player = 1  # X starts
#     done = False
#     reward = 0

#     print("Index map:")
#     print("0 | 1 | 2\n---------\n3 | 4 | 5\n---------\n6 | 7 | 8\n")

#     while not done:
#         render(state)

#         if player == 1:
#             # Human is X
#             a = human_action(state)
#         else:
#             # Agent is O: use Q_Table_O
#             a = greedy_action(Q_Table_O, state)
#             if a is None:
#                 break
#             print(f"Agent (O) plays: {a}")

#         state = Next_State(state, a, player)
#         reward, done = Reward_Value_X(state)  # end check (X perspective is fine)
#         player *= -1

#     render(state)
#     print("Game over:", outcome_text(reward))

# # run it
# play_human_X_vs_agent_O()
