"""Self-play training loop: play against yourself with the search, learn from the games, repeat."""

import time
from collections import deque
from typing import List

import numpy as np

from .game import State, mirror_encoded, WIDTH
from .mcts import net_evaluator, search
from .net import Net
from .players import alphabeta_player, match, net_player, random_player

TEMPERATURE_MOVES = 10  # in the first moves we SAMPLE from the search result (variety); later we pick the best


def self_play_game(net: Net, simulations: int, rng: np.random.Generator):
    """One game of the net against itself. Returns training examples [(input, search probabilities, result)]."""
    evaluate, state, history = net_evaluator(net), State(), []
    result_for_last_mover = 0.0
    while True:
        visits = search(state, evaluate, simulations, noise=0.25, rng=rng)
        pi = visits / visits.sum()
        history.append((state.encode(), pi))
        move = int(rng.choice(WIDTH, p=pi)) if len(history) <= TEMPERATURE_MOVES else int(np.argmax(visits))
        state, won = state.play(move)
        if won:
            result_for_last_mover = 1.0
            break
        if state.is_full():
            break
    examples = []
    for age, (x, pi) in enumerate(reversed(history)):  # age 0 = the position where the winner moved
        z = result_for_last_mover * (1 if age % 2 == 0 else -1)
        examples.append((x, pi, z))
        examples.append((mirror_encoded(x), pi[::-1].copy(), z))  # the mirrored position is just as good a lesson
    return examples


def train(iterations: int = 30, games_per_iteration: int = 40, simulations: int = 100, seed: int = 0,
          batch_size: int = 128, steps_per_iteration: int = 150, lr: float = 1e-3, buffer_size: int = 40_000,
          eval_games: int = 20, eval_simulations: int = 50, log=print):
    """Returns (trained net, history). Every iteration the net is tested against three fixed opponents."""
    rng, net = np.random.default_rng(seed), Net(seed)
    buffer: deque = deque(maxlen=buffer_size)  # only recent games: old ones were played by a much weaker version
    opponents = {"random": random_player, "lookahead-2": alphabeta_player(2), "lookahead-4": alphabeta_player(4)}
    history: List[dict] = []
    start = time.time()
    for it in range(1, iterations + 1):
        for _ in range(games_per_iteration):
            buffer.extend(self_play_game(net, simulations, rng))
        data_x, data_pi, data_z = (np.array(c, dtype=np.float32) for c in zip(*buffer))
        losses = []
        for _ in range(steps_per_iteration):
            pick = rng.integers(0, len(data_x), batch_size)
            losses.append(net.train_batch(data_x[pick], data_pi[pick], data_z[pick], lr))
        record = {"iteration": it, "games": it * games_per_iteration, "loss": float(np.mean([l[0] for l in losses])),
                  "policy_loss": float(np.mean([l[1] for l in losses])), "value_loss": float(np.mean([l[2] for l in losses]))}
        agent = net_player(net, eval_simulations)
        for name, opponent in opponents.items():
            record[f"vs_{name}"] = match(agent, opponent, eval_games, seed=seed + it)
        history.append(record)
        log(f"[{it:3}/{iterations}] {time.time() - start:5.0f}s  loss {record['loss']:.2f}  "
            + "  ".join(f"{n}: {record['vs_' + n]['win']:.0%}W/{record['vs_' + n]['loss']:.0%}L" for n in opponents))
    return net, history
