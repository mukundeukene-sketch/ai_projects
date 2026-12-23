
# AI-Based Tic-Tac-Toe
# Using Minimax Algorithm


# 1. Game Statistics
stats = {
    "player_wins": 0,
    "computer_wins": 0,
    "draws": 0
}


# 2. Display Game Board
def display_board(board):

    print("\n")
    print(f" {board[0]} | {board[1]} | {board[2]} ")
    print("---+---+---")
    print(f" {board[3]} | {board[4]} | {board[5]} ")
    print("---+---+---")
    print(f" {board[6]} | {board[7]} | {board[8]} ")
    print("\n")


# 3. Player Move
def player_move(board):

    while True:

        try:
            position = int(input("Enter your position (1-9): "))

            if position < 1 or position > 9:
                print("Please enter a number between 1 and 9.")
                continue

            if board[position - 1] != " ":
                print("That position is already occupied!")
                continue

            board[position - 1] = "X"
            break

        except ValueError:
            print("Invalid input! Please enter a number.")


# 4. Check Winner
def check_winner(board):

    winning_combinations = [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],

        [0, 3, 6],
        [1, 4, 7],
        [2, 5, 8],

        [0, 4, 8],
        [2, 4, 6]
    ]

    for combination in winning_combinations:

        a, b, c = combination

        if board[a] == board[b] == board[c] != " ":
            return board[a]

    return None


# 5. Check Draw
def check_draw(board):

    if " " not in board:
        return True

    return False


# 6. Minimax Algorithm
def minimax(board, is_maximizing):

    winner = check_winner(board)

    if winner == "O":
        return 1

    elif winner == "X":
        return -1

    elif check_draw(board):
        return 0

    if is_maximizing:

        best_score = -float("inf")

        for i in range(9):

            if board[i] == " ":

                board[i] = "O"

                score = minimax(board, False)

                board[i] = " "

                best_score = max(score, best_score)

        return best_score

    else:

        best_score = float("inf")

        for i in range(9):

            if board[i] == " ":

                board[i] = "X"

                score = minimax(board, True)

                board[i] = " "

                best_score = min(score, best_score)

        return best_score


# 7. Computer AI Move
def computer_move(board):

    best_score = -float("inf")
    best_move = None

    for i in range(9):

        if board[i] == " ":

            board[i] = "O"

            score = minimax(board, False)

            board[i] = " "

            if score > best_score:
                best_score = score
                best_move = i

    if best_move is not None:
        board[best_move] = "O"

    print("Computer played its move!")


# 8. Display Game Statistics
def display_stats():

    print("\n========== GAME STATISTICS ==========")

    print("Player Wins:", stats["player_wins"])
    print("Computer Wins:", stats["computer_wins"])
    print("Draws:", stats["draws"])

    print("=====================================")


# 9. Main Game Function
def play_game():

    board = [" " for _ in range(9)]

    print("================================")
    print("      AI TIC-TAC-TOE GAME")
    print("================================")
    print("You are X | Computer is O")
    print("Select positions from 1 to 9.")

    while True:

        # Display board
        display_board(board)

        # Player turn
        player_move(board)

        # Check player winner
        winner = check_winner(board)

        if winner == "X":

            display_board(board)
            print("Congratulations! You won!")

            stats["player_wins"] += 1
            break

        # Check draw
        if check_draw(board):

            display_board(board)
            print("Game Draw!")

            stats["draws"] += 1
            break

        # AI turn
        computer_move(board)

        # Check computer winner
        winner = check_winner(board)

        if winner == "O":

            display_board(board)
            print("Computer wins! Better luck next time.")

            stats["computer_wins"] += 1
            break

        # Check draw
        if check_draw(board):

            display_board(board)
            print("Game Draw!")

            stats["draws"] += 1
            break


# 10. Start Game
if __name__ == "__main__":

    play_game()

    # Display final statistics
    display_stats()
