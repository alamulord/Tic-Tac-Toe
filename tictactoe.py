"""
Tic Tac Toe Player
"""

import copy
import math

X = "X"
O = "O"
EMPTY = None


def initial_state():
    """
    Returns starting state of the board.
    """
    return [[EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY]]


def player(board):
    """
    Returns player who has the next turn on a board.
    """
    # Count the total number of X and O marks currently on the board
    x_count = sum(row.count(X) for row in board)
    o_count = sum(row.count(O) for row in board)

    # X always moves first, so X goes next whenever X has no more moves than O
    if x_count <= o_count:
        return X
    # Otherwise, O has fewer moves and gets the next turn
    return O


def actions(board):
    """
    Returns set of all possible actions (i, j) available on the board.
    """
    # Initialize an empty set to store valid (row, col) coordinates
    possible_actions = set()

    # Iterate through all 3 rows and 3 columns of the board
    for i in range(3):
        for j in range(3):
            # Add the cell coordinate if it is still empty
            if board[i][j] == EMPTY:
                possible_actions.add((i, j))

    # Return the set of all available moves
    return possible_actions


def result(board, action):
    """
    Returns the board that results from making move (i, j) on the board.
    """
    # Validate that action is a 2-tuple/sequence of coordinates (row, col)
    if not isinstance(action, tuple) or len(action) != 2:
        raise ValueError("Invalid action format; expected (i, j) tuple.")

    # Unpack the row and column indices from the action
    i, j = action

    # Ensure the coordinates are within the 3x3 board boundaries and the cell is empty
    if not (0 <= i < 3 and 0 <= j < 3) or board[i][j] != EMPTY:
        raise ValueError("Invalid move: cell is out of bounds or already occupied.")

    # Deep-copy the board so the original game state is not mutated
    new_board = copy.deepcopy(board)
    # Place the current player's mark (X or O) onto the copied board
    new_board[i][j] = player(board)

    # Return the updated board state
    return new_board


def winner(board):
    """
    Returns the winner of the game, if there is one.
    """
    # Check each of the 3 rows for three matching non-empty marks
    for i in range(3):
        if board[i][0] == board[i][1] == board[i][2] and board[i][0] is not EMPTY:
            return board[i][0]

    # Check each of the 3 columns for three matching non-empty marks
    for j in range(3):
        if board[0][j] == board[1][j] == board[2][j] and board[0][j] is not EMPTY:
            return board[0][j]

    # Check the main diagonal (top-left to bottom-right)
    if board[0][0] == board[1][1] == board[2][2] and board[0][0] is not EMPTY:
        return board[0][0]

    # Check the anti-diagonal (top-right to bottom-left)
    if board[0][2] == board[1][1] == board[2][0] and board[0][2] is not EMPTY:
        return board[0][2]

    # Return None if neither player has won yet
    return None


def terminal(board):
    """
    Returns True if game is over, False otherwise.
    """
    # Game is over if a player has already won
    if winner(board) is not None:
        return True

    # Check if any empty cell remains; if none remain, the game is a tie (terminal)
    for row in board:
        if EMPTY in row:
            return False

    # All cells are filled with no winner, so the game is over
    return True


def utility(board):
    """
    Returns 1 if X has won the game, -1 if O has won, 0 otherwise.
    """
    # Determine the winner of the terminal board
    game_winner = winner(board)

    # X winning yields +1, O winning yields -1, and a tie yields 0
    if game_winner == X:
        return 1
    elif game_winner == O:
        return -1
    return 0


def _max_value(board, alpha, beta):
    """
    Returns the maximum achievable utility value for X from the given board using alpha-beta pruning.
    """
    # Base case: return the board's final utility if the game has ended
    if terminal(board):
        return utility(board)

    # Start with the worst possible score for the maximizing player
    value = -math.inf

    # Evaluate every legal move by assuming O plays optimally next
    for action in actions(board):
        value = max(value, _min_value(result(board, action), alpha, beta))
        # Update alpha (best guaranteed score for X so far)
        alpha = max(alpha, value)
        # Prune remaining branches if O would never allow reaching this state
        if alpha >= beta:
            break

    # Return the highest guaranteed utility for X
    return value


def _min_value(board, alpha, beta):
    """
    Returns the minimum achievable utility value for O from the given board using alpha-beta pruning.
    """
    # Base case: return the board's final utility if the game has ended
    if terminal(board):
        return utility(board)

    # Start with the worst possible score for the minimizing player
    value = math.inf

    # Evaluate every legal move by assuming X plays optimally next
    for action in actions(board):
        value = min(value, _max_value(result(board, action), alpha, beta))
        # Update beta (best guaranteed score for O so far)
        beta = min(beta, value)
        # Prune remaining branches if X would never allow reaching this state
        if alpha >= beta:
            break

    # Return the lowest guaranteed utility for O
    return value


def minimax(board):
    """
    Returns the optimal action for the current player on the board.
    """
    # No move is possible if the game is already over
    if terminal(board):
        return None

    # Determine whose turn it is and initialize alpha-beta bounds
    current_player = player(board)
    alpha = -math.inf
    beta = math.inf
    best_action = None

    # X aims to maximize the resulting utility
    if current_player == X:
        best_value = -math.inf
        for action in actions(board):
            # Evaluate the resulting state when O responds optimally
            move_value = _min_value(result(board, action), alpha, beta)
            # Track the action that yields the highest score
            if move_value > best_value:
                best_value = move_value
                best_action = action
            # Tighten the lower bound for alpha-beta pruning
            alpha = max(alpha, best_value)
    # O aims to minimize the resulting utility
    else:
        best_value = math.inf
        for action in actions(board):
            # Evaluate the resulting state when X responds optimally
            move_value = _max_value(result(board, action), alpha, beta)
            # Track the action that yields the lowest score
            if move_value < best_value:
                best_value = move_value
                best_action = action
            # Tighten the upper bound for alpha-beta pruning
            beta = min(beta, best_value)

    # Return the optimal (i, j) move for the current player
    return best_action
