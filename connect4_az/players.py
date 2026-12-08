"""Opponents to judge the agent. Every player is a function: (state, rng) -> column."""

import random
from typing import Callable

import numpy as np

from .game import WIDTH, State
from .mcts import search

Player = Callable[[State, np.random.Generator], int]
CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]  # looking at central columns first makes alpha-beta prune much more


def random_player(state: State, rng: np.random.Generator) -> int:
    return int(rng.choice(state.legal_moves()))


def alphabeta_player(depth: int) -> Player:
    """Looks `depth` moves ahead (negamax with alpha-beta pruning). Takes immediate wins, blocks immediate losses
    (it sees them at depth 2), likes the centre. No learning at all: a fixed, honest yardstick."""

    def score(state: State, depth_left: int, alpha: float, beta: float) -> float:
        """Value for the player to move: +big = winning soon, -big = losing soon."""
        if state.is_full():
            return 0.0
        best = -1e9
        for move in (c for c in CENTER_ORDER if c in set(state.legal_moves())):
            child, won = state.play(move)
            if won:
                return 1000.0 + depth_left  # winning sooner is better
            value = -score(child, depth_left - 1, -beta, -alpha) if depth_left > 1 else -heuristic(child)
            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    def play(state: State, rng: np.random.Generator) -> int:
        legal = state.legal_moves()
        values = {}
        for move in legal:
            child, won = state.play(move)
            values[move] = 1000.0 + depth if won else -score(child, depth - 1, -1e9, 1e9) if depth > 1 else -heuristic(child)
        best = max(values.values())
        return int(rng.choice([m for m in legal if values[m] == best]))  # random among equals: games differ

    return play


def heuristic(state: State) -> float:
    """Cheap guess of who is better: stones in the central columns count more. From the view of the player to move."""
    weights = [0, 1, 2, 3, 2, 1, 0]
    from .game import H1, HEIGHT
    total = 0
    for c in range(WIDTH):
        column = ((1 << HEIGHT) - 1) << (c * H1)
        total += weights[c] * (bin(state.pos & column).count("1") - bin((state.mask ^ state.pos) & column).count("1"))
    return float(total)


def rollout_evaluator(rollouts: int = 1):
    """Evaluator WITHOUT a neural network: uniform priors, value = result of random games to the end.
    Plain Monte Carlo tree search: the classic baseline that the network must improve on."""
    rng = random.Random(0)
    uniform = np.full(WIDTH, 1 / WIDTH, np.float32)

    def evaluate(state: State):
        total = 0.0
        for _ in range(rollouts):
            current, sign, result = state, 1, 0.0
            while not current.is_full():
                current, won = current.play(rng.choice(current.legal_moves()))
                if won:
                    result = sign  # the player who just moved (sign=+1 for the one who was to move in `state`) won
                    break
                sign = -sign
            total += result
        return uniform, total / rollouts

    return evaluate


def mcts_player(evaluate, simulations: int) -> Player:
    def play(state: State, rng: np.random.Generator) -> int:
        visits = search(state, evaluate, simulations)
        best = visits.max()
        return int(rng.choice(np.flatnonzero(visits == best)))
    return play


def net_player(net, simulations: int) -> Player:
    """The learned agent: network + search. simulations=0 means the network alone ('first instinct', no search)."""
    if simulations == 0:
        def instinct(state: State, rng: np.random.Generator) -> int:
            priors, _ = net.predict(state.encode())
            legal = state.legal_moves()
            return max(legal, key=lambda c: (priors[c], rng.random()))
        return instinct
    from .mcts import net_evaluator
    return mcts_player(net_evaluator(net), simulations)


def play_game(first: Player, second: Player, rng: np.random.Generator) -> int:
    """Returns +1 if `first` wins, -1 if `second` wins, 0 for a draw."""
    state, players, turn = State(), (first, second), 0
    while not state.is_full():
        state, won = state.play(players[turn](state, rng))
        if won:
            return 1 if turn == 0 else -1
        turn = 1 - turn
    return 0


def match(agent: Player, opponent: Player, games: int, seed: int = 0) -> dict:
    """The agent plays half of the games as first player and half as second."""
    rng = np.random.default_rng(seed)
    results = {"win": 0, "draw": 0, "loss": 0}
    for g in range(games):
        outcome = play_game(agent, opponent, rng) if g % 2 == 0 else -play_game(opponent, agent, rng)
        results["win" if outcome == 1 else "loss" if outcome == -1 else "draw"] += 1
    return {k: v / games for k, v in results.items()}
