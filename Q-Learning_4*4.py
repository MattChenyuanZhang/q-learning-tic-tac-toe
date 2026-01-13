import numpy as np
import random

################# Step1: Create and Initialize the Q Table to 0s ##############
#     Each row represents a state;
#     Each column represents an action.
# --------------------- Q Table ---------------------
#                 Up     Down     Left    Right
#     (1, 1)       0        0        0        0
#     (1, 2)       0        0        0        0
#     (1, 3)       0        0        0        0
#     (1, 4)       0        0        0        0
#     (2, 1)       0        0        0        0
#     (2, 2)       0        0        0        0
#     (2, 3)       0        0        0        0
#     (2, 4)       0        0        0        0
#     (3, 1)       0        0        0        0
#     (3, 2)       0        0        0        0
#     (3, 3)       0        0        0        0
#     (3, 4)       0        0        0        0
#     (4, 1)       0        0        0        0
#     (4, 2)       0        0        0        0
#     (4, 3)       0        0        0        0
#     (4, 4)       0        0        0        0
# ---------------------------------------------------

Q_Table = np.zeros((16, 4)) 
print("Q Table initialized value =", Q_Table)

############### Step2: Create and Initialize the 3*3 Reward Table #############
# --------------------- R Table ---------------------
#              col 0   col 1   col 2   col 3
#            +-------+-------+-------+-------+
# row 0      |   0   |   0   |   0   |  +10  |  ← Goal at (0, 2)
#            +-------+-------+-------+-------+
# row 1      |   0   |  -10  |   0   |   0   |  ← Obstacle at (1, 1)
#            +-------+-------+-------+-------+
# row 2      |   0   |  -10  |  -10  |   0   |  ← Penalty at (2, 2)
#            +-------+-------+-------+-------+
# row 3      |   0   |   0   |   0   |   0   |  
#            +-------+-------+-------+-------+
# -----------------------------------------------------------------
R_Table = np.zeros((4, 4)) 
R_Table[1, 1] = -10 # Set the obstacle's reward as -10
R_Table[2, 1] = -10 
R_Table[2, 2] = -10 
R_Table[0, 3] =  10 # Set the goal's reward as 10
print("R Table =", R_Table)

##################### Step3: Define the E-greedy function #####################

# Function Purpose: to make sure it can explore other possible actions
# Q_Table: Q Value Table
# state: current position
# epsilon: exploration rate (0 <= epsilon <= 1)
# Return: the action number the agent will choose
def epsilon_greedy(state, epsilon):
    if random.random() < epsilon: # Explore
        return random.randint(0, 3)
    else: # Exploit
        # Convert state position into the row number in the Q-table
        row = 4 * state[0] + state[1] 
        return np.argmax(Q_Table[row])
    
################### Step4: Define the Next State function ###################

def Next_State(state, action):
    row, col = state
    if   action == 0: # Move up
        row = min(3, row + 1)
    elif action == 1: # Move down
        row = max(0, row - 1)    
    elif action == 2: # Move left
        col = max(0, col - 1)
    elif action == 3: # Move right
        col = min(3, col + 1)
    return (row, col)

################## Step5: Define the Q-Value update function ##################

# Function Purpose: update the Q_Value after entering into the next state
#                   The core part of the Q Learning algorithm
def Q_Value_after(state, action, next_state):
    row = 4 * state[0] + state[1] # Compute the according row number 
    row_next = 4 * next_state[0] + next_state[1] 
    Q_Table[row, action] = (Q_Table[row, action] 
                            + alpha * (R_Table[next_state[0], next_state[1]] 
                                       + gamma * Q_Table[row_next, 
                                                np.argmax(Q_Table[row_next])]
                                       - Q_Table[row, action]))

######################### The Main Training Part #########################

# Initialize the initial state of the agent
state = (3, 1)

# Initialize the epsilon value to 0.5 (i.e. 50% chance it explores)
epsilon = 0.5

# Initialize the alpha value to 0.5 
alpha = 0.5

# Initialize the gamma value to 0.5 
gamma = 0.5

# Main iteration part
for i in range(100000):
    action = epsilon_greedy(state, epsilon)
    next_state = Next_State(state, action)
    Q_Value_after(state, action, next_state)
    state = next_state

# Print the updated Q Table
print("Q Table =", Q_Table)

################# Choose the final route based on the Q Table #################

# Initialize the initial state again of the agent
state = (3, 1)

while True:
    row = 4 * state[0] + state[1] 
    action = np.argmax(Q_Table[row])
    next_state = Next_State(state, action)
    state = next_state
    print(state)
    if state == (0, 3):
        break







