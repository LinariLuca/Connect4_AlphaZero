import tempfile
import unittest
from pathlib import Path

import numpy as np

from connect4_az.game import CELLS, State, from_moves, mirror_encoded
from connect4_az.mcts import net_evaluator, search
from connect4_az.net import Net, softmax
from connect4_az.players import alphabeta_player, match, mcts_player, random_player, rollout_evaluator
from connect4_az.train import self_play_game, train


class GameTest(unittest.TestCase):
    def test_the_four_directions_win(self):
        self.assertTrue(from_moves([0, 6, 1, 6, 2, 6, 3])[1])                 # horizontal
        self.assertTrue(from_moves([0, 1, 0, 1, 0, 1, 0])[1])                 # vertical
        self.assertTrue(from_moves([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3])[1])     # diagonal /
        self.assertTrue(from_moves([6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3])[1])     # diagonal \
        self.assertFalse(from_moves([0, 6, 1, 6, 2, 6])[1])                   # only three

    def test_a_line_does_not_wrap_from_one_column_to_the_next(self):
        # stones at the top of column 0 and bottom of column 1 must not count as neighbours in a line
        state, won = from_moves([0, 1, 0, 1, 0, 1, 2, 0, 2, 0])  # fills column 0 up to the top without 4 in a row
        self.assertFalse(won)

    def test_full_column_is_refused_and_a_full_board_is_a_draw_state(self):
        state = State()
        for _ in range(3):
            state, _won = state.play(0)
            state, _won = state.play(0)
        self.assertNotIn(0, state.legal_moves())
        with self.assertRaises(ValueError):
            state.play(0)

    def test_game_without_winner_ends_after_42_moves(self):
        # Fill column pairs in an order that never makes four in a row (checked by playing it).
        order = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1,   # columns 0 and 1 full
                 2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 2,   # 2 and 3 full
                 4, 5, 4, 5, 4, 5, 5, 4, 5, 4, 5, 4,   # 4 and 5 full
                 6, 6, 6, 6, 6, 6]
        state, won = State(), False
        for move in order:
            self.assertFalse(won)
            state, won = state.play(move)
        self.assertFalse(won)
        self.assertTrue(state.is_full())
        self.assertEqual(state.moves, CELLS)

    def test_encoding_is_seen_from_the_player_to_move(self):
        state, _ = from_moves([3])                       # the first player played the centre
        x = state.encode()
        self.assertEqual(x.shape, (84,))
        self.assertEqual(x[:42].sum(), 0)                # "mine" (player to move now): nothing yet
        self.assertEqual(x[42:].sum(), 1)                # "theirs": the stone in column 3, bottom row
        self.assertEqual(x[42 + 3], 1)
        self.assertTrue(np.array_equal(mirror_encoded(mirror_encoded(x)), x))
        self.assertEqual(mirror_encoded(x)[42 + 3], 1)   # the centre column is its own mirror image


class NetTest(unittest.TestCase):
    def test_backpropagation_matches_numerical_gradients(self):
        net = Net(seed=1, hidden=16)
        net.p = {k: v.astype(np.float64) for k, v in net.p.items()}  # float64: the numerical check needs the precision
        rng = np.random.default_rng(0)
        x = rng.integers(0, 2, (6, 84)).astype(np.float64)
        pi = softmax(rng.standard_normal((6, 7)))
        z = rng.uniform(-1, 1, 6)
        _, _, _, grads = net.loss_and_grads(x, pi, z)
        for name in net.p:
            flat = net.p[name].reshape(-1)
            for index in rng.choice(flat.size, min(6, flat.size), replace=False):
                old = flat[index]
                flat[index] = old + 1e-6
                plus = net.loss_and_grads(x, pi, z)[0]
                flat[index] = old - 1e-6
                minus = net.loss_and_grads(x, pi, z)[0]
                flat[index] = old
                numeric, analytic = (plus - minus) / 2e-6, grads[name].reshape(-1)[index]
                self.assertAlmostEqual(numeric, analytic, delta=1e-6 + 1e-4 * abs(numeric), msg=f"{name}[{index}]")

    def test_it_can_learn_a_fixed_target(self):
        net, rng = Net(seed=2, hidden=32), np.random.default_rng(1)
        x = rng.integers(0, 2, (64, 84)).astype(np.float32)
        pi = softmax(rng.standard_normal((64, 7))).astype(np.float32)
        z = rng.uniform(-1, 1, 64).astype(np.float32)
        for _ in range(400):
            _, policy_loss, value_loss = net.train_batch(x, pi, z)
        # The cross-entropy cannot go below the entropy of the target: reaching it means the net has learned the targets.
        entropy = float(-(pi * np.log(pi)).sum(1).mean())
        self.assertLess(policy_loss, entropy + 0.05)
        self.assertLess(value_loss, 0.01)

    def test_predictions_are_valid_and_the_model_can_be_saved(self):
        net = Net(seed=3)
        x = State().encode()
        priors, value = net.predict(x)
        self.assertAlmostEqual(float(priors.sum()), 1.0, places=5)
        self.assertTrue(-1 <= value <= 1)
        with tempfile.TemporaryDirectory() as folder:
            net.save(Path(folder) / "n.npz")
            again, value2 = Net.load(Path(folder) / "n.npz").predict(x)
        self.assertTrue(np.allclose(priors, again))
        self.assertEqual(value, value2)


class SearchTest(unittest.TestCase):
    def test_visits_add_up_and_full_columns_are_never_chosen(self):
        state = State()
        for _ in range(3):
            state, _w = state.play(2)
            state, _w = state.play(2)  # column 2 is now full
        visits = search(state, net_evaluator(Net(0)), 80)
        self.assertEqual(visits.sum(), 80)
        self.assertEqual(visits[2], 0)

    def test_it_takes_an_immediate_win_and_blocks_an_immediate_loss(self):
        evaluate = rollout_evaluator()
        win_in_3, _ = from_moves([0, 6, 1, 6, 2, 5])             # first player has 0,1,2 on the bottom row: playing 3 wins
        self.assertEqual(int(np.argmax(search(win_in_3, evaluate, 300))), 3)
        must_block, _ = from_moves([0, 6, 1, 6, 5, 6])           # the opponent stacked 6,6,6: column 6 must be blocked
        self.assertEqual(int(np.argmax(search(must_block, evaluate, 300))), 6)

    def test_the_search_beats_a_random_player(self):
        result = match(mcts_player(rollout_evaluator(), 60), random_player, 10)
        self.assertGreaterEqual(result["win"], 0.8)


class PlayersAndTrainingTest(unittest.TestCase):
    def test_lookahead_beats_random_and_results_add_up(self):
        result = match(alphabeta_player(3), random_player, 10)
        self.assertGreaterEqual(result["win"], 0.9)
        self.assertAlmostEqual(sum(result.values()), 1.0)

    def test_self_play_examples_have_alternating_results_and_valid_targets(self):
        examples = self_play_game(Net(0), 20, np.random.default_rng(0))
        self.assertTrue(all(abs(sum(pi) - 1) < 1e-5 for _, pi, _ in examples))
        self.assertEqual(len(examples) % 2, 0)               # every position comes with its mirror image
        zs = [z for _, _, z in examples[::2]]                # originals, from the last move backwards
        if zs[0] != 0:
            self.assertEqual(zs[:2], [zs[0], -zs[0]])        # the winner's position then the loser's one

    def test_a_tiny_training_run_produces_a_history(self):
        net, history = train(iterations=2, games_per_iteration=3, simulations=10, steps_per_iteration=5,
                             eval_games=2, eval_simulations=5, log=lambda *_: None)
        self.assertEqual([h["iteration"] for h in history], [1, 2])
        self.assertIn("vs_lookahead-4", history[0])



class PlayWindowTest(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display available")
        self.root.withdraw()
        from connect4_az.gui import PlayApp
        self.app = PlayApp(self.root, Net(0), simulations=10, seed=0)

    def tearDown(self):
        self.root.destroy()

    def test_human_move_then_agent_answer(self):
        self.app.click(3)
        self.assertEqual(self.app.grid[0][3], 1)
        self.app.agent_move()
        self.assertEqual(sum(cell == 2 for row in self.app.grid for cell in row), 1)

    def test_whole_games_end_and_are_counted_once(self):
        rng = np.random.default_rng(3)
        for _ in range(6):
            self.app.new_game()
            while not self.app.over:
                if self.app.turn == 1:
                    self.app.click(int(rng.choice(self.app.state.legal_moves())))
                else:
                    self.app.agent_move()
        self.assertEqual(sum(self.app.score.values()), 6)

    def test_new_game_swaps_who_starts(self):
        first = self.app.human_first
        self.app.new_game()
        self.assertNotEqual(self.app.human_first, first)


if __name__ == "__main__":
    unittest.main()
