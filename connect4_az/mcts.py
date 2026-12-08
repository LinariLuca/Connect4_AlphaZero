"""
Monte Carlo tree search (PUCT, as in AlphaZero).

To choose a move we "imagine" many games from the current position. In each imagined game we walk down the tree
choosing the move with the best  Q + c * P * sqrt(total visits) / (1 + visits)  :
Q = how good the move has been so far, P = how promising the network thinks it is (prior), the last term pushes us
to try moves that were visited little. At a new position the network gives priors and a value, which go back up
the tree with the sign flipped at every step (what is good for me is bad for the opponent).
"""

from typing import Callable, Optional, Tuple

import numpy as np

from .game import WIDTH, State

Evaluator = Callable[[State], Tuple[np.ndarray, float]]  # position -> (priors over 7 columns, value for the player to move)


class Node:
    __slots__ = ("state", "terminal", "priors", "visits", "total", "children")

    def __init__(self, state: State, terminal: Optional[float] = None):
        self.state, self.terminal = state, terminal  # terminal: None, or the result for the player to move here (-1 lost, 0 draw)
        self.priors = None
        self.visits = np.zeros(WIDTH, np.float32)
        self.total = np.zeros(WIDTH, np.float32)
        self.children = [None] * WIDTH


def search(root_state: State, evaluate: Evaluator, simulations: int, c_puct: float = 1.5,
           noise: float = 0.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Returns how many times each column was visited. `noise` > 0 mixes random noise into the root priors
    (only for self-play, so that the agent keeps exploring different openings)."""
    root = Node(root_state)
    legal = root_state.legal_moves()
    root.priors, _ = _expand(root, evaluate)
    if noise > 0:
        rng = rng or np.random.default_rng()
        dirichlet = np.zeros(WIDTH, np.float32)
        dirichlet[legal] = rng.dirichlet([0.8] * len(legal))
        root.priors = (1 - noise) * root.priors + noise * dirichlet

    for _ in range(simulations):
        node, path = root, []
        while True:
            move = _select(node, c_puct)
            path.append((node, move))
            child = node.children[move]
            if child is None:
                next_state, won = node.state.play(move)
                child = node.children[move] = Node(next_state, -1.0 if won else 0.0 if next_state.is_full() else None)
                value = child.terminal if child.terminal is not None else _expand(child, evaluate)[1]
                break
            if child.terminal is not None:
                value = child.terminal
                break
            node = child
        # value is from the point of view of the player to move in `child`; going up, the sign flips each level
        for parent, move in reversed(path):
            value = -value
            parent.visits[move] += 1
            parent.total[move] += value
    return root.visits


def _expand(node: Node, evaluate: Evaluator):
    priors, value = evaluate(node.state)
    legal = node.state.legal_moves()
    masked = np.zeros(WIDTH, np.float32)
    masked[legal] = priors[legal]
    node.priors = masked / masked.sum() if masked.sum() > 0 else _uniform(legal)
    return node.priors, value


def _uniform(legal):
    p = np.zeros(WIDTH, np.float32)
    p[legal] = 1 / len(legal)
    return p


def _select(node: Node, c_puct: float) -> int:
    n = node.visits
    q = np.divide(node.total, n, out=np.zeros(WIDTH, np.float32), where=n > 0)
    score = q + c_puct * node.priors * np.sqrt(n.sum() + 1) / (1 + n)
    score[node.priors == 0] = -np.inf  # never a full column
    return int(np.argmax(score))


def net_evaluator(net) -> Evaluator:
    return lambda state: net.predict(state.encode())
