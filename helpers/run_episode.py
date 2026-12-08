from helpers.board import Board

from helpers.helpers import place_goat, move_goat, move_tiger


def run_episode(size, max_number_of_turns, tiger_reward_scheme, tiger_agent=None, goat_agent=None, verbose=True):
    board = Board(size)
    turn = 1
    num_goats_placed = 0
    states = []
    goat_actions = []
    goat_rewards = []
    tiger_rewards = []
    victor = None

    while turn <= max_number_of_turns:
        # -------------------------
        # GOAT TURN
        # -------------------------
        if turn % 2 != 0:
            all_goats_placed_flag = num_goats_placed >= board.max_number_of_goats

            if goat_agent is None:
                # Random placement or movement
                if not all_goats_placed_flag:
                    board = place_goat(board, None)
                    num_goats_placed += 1
                    goat_actions.append("random_placement")
                    if verbose:
                        print("Goats placed\n", board.state, "move number:", turn)
                else:
                    board = move_goat(board, None)
                    goat_actions.append("random_move")
                    if verbose:
                        print("Goats moved\n", board.state, "move number:", turn)
            else:
                # Neural network policy
                action_probs, _ = goat_agent.policy_and_value(board.state, all_goats_placed_flag)

                if len(action_probs) == 0:
                    # No legal moves → goats lose
                    if verbose:
                        print("No legal goat moves. Tigers win.")
                    victor = "tigers"
                    break

                # Greedy selection (deterministic)
                best_action = max(action_probs, key=action_probs.get)

                if not all_goats_placed_flag:
                    # Placement phase
                    board = place_goat(board, best_action[0])
                    num_goats_placed += 1
                    goat_actions.append(best_action[0])
                    if verbose:
                        print("Goats placed\n", board.state, "move number:", turn)
                else:
                    # Movement phase
                    board = move_goat(board, best_action)
                    goat_actions.append(best_action)
                    if verbose:
                        print("Goats moved\n", board.state, "move number:", turn)

            # Check for goat win
            if board.check_goat_win():
                victor = "goats"
                goat_rewards.append(3)
                tiger_rewards.append(tiger_reward_scheme["losing"])
                if verbose:
                    print("Goats won!")
                break

        # -------------------------
        # TIGER TURN
        # -------------------------
        else:
            # Neural network tiger or random
            if tiger_agent:
                tiger_action, move_action, _, _ = tiger_agent.predict_action(board.state)
                tiger_move = (tiger_action.item(), move_action.item())
            else:
                tiger_move = None

            board, rewards = move_tiger(board, tiger_move, tiger_reward_scheme)
            states.append(board.state)
            tiger_rewards.append(rewards[0])
            goat_rewards.append(rewards[1])

            if board.check_tiger_win(turn):
                victor = "tigers"
                goat_rewards[-1] = -3
                tiger_rewards[-1] = tiger_reward_scheme["winning"]
                if verbose:
                    print("Tigers won!")
                break

            if verbose:
                print("Tiger moved\n", board.state, "move number:", turn)

        # Increment turn at end of loop
        turn += 1

    return states, goat_actions, goat_rewards, tiger_rewards, victor
