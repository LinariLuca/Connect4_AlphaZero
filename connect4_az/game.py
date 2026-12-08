"""
Connect Four on a 7x6 board, stored as two integers (bitboards): very fast, which matters because the search plays
hundreds of thousands of moves.

Bit layout: column c uses bits c*7 .. c*7+5 (bottom to top); bit c*7+6 is an always-empty guard cell that stops
a line from "wrapping" from the top of one column to the bottom of the next.

A State is always seen from the point of view of the player TO MOVE: `pos` = that player's stones,
`mask` = all stones. After a move the roles swap, so the same code and the same network serve both colours.
"""

from typing import List, Tuple

import numpy as np

WIDTH, HEIGHT = 7, 6
H1 = HEIGHT + 1
CELLS = WIDTH * HEIGHT
BOTTOM = [1 << (c * H1) for c in range(WIDTH)]
TOP = [1 << (HEIGHT - 1 + c * H1) for c in range(WIDTH)]
# Position of every real cell inside the 48 bits, row by row from the bottom: used to build the network input.
CELL_BITS = np.array([c * H1 + r for r in range(HEIGHT) for c in range(WIDTH)])


def has_four(p: int) -> bool:
    """True if the stones in `p` contain 4 in a row. A shift moves every stone one step along a direction;
    two shifted-and-combined steps leave a bit only where four stones are aligned."""
    for shift in (H1, HEIGHT, HEIGHT + 2, 1):  # horizontal, the two diagonals, vertical
        pairs = p & (p >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


class State:
    __slots__ = ("pos", "mask", "moves")

    def __init__(self, pos: int = 0, mask: int = 0, moves: int = 0):
        self.pos, self.mask, self.moves = pos, mask, moves

    def legal_moves(self) -> List[int]:
        return [c for c in range(WIDTH) if not self.mask & TOP[c]]

    def play(self, column: int) -> Tuple["State", bool]:
        """Drop a stone. Returns (new state seen by the OTHER player, did this move win?)."""
        if self.mask & TOP[column]:
            raise ValueError(f"Column {column} is full")
        new_mask = self.mask | (self.mask + BOTTOM[column])  # adding the bottom bit makes the stone "fall" to the first free cell
        won = has_four(self.pos | (new_mask & ~self.mask))
        return State(self.pos ^ self.mask, new_mask, self.moves + 1), won

    def is_full(self) -> bool:
        return self.moves == CELLS

    def encode(self) -> np.ndarray:
        """Network input: 84 numbers = my stones (42 cells) then the opponent's stones (42 cells)."""
        mine = np.unpackbits(np.frombuffer(self.pos.to_bytes(6, "little"), dtype=np.uint8), bitorder="little")[CELL_BITS]
        theirs = np.unpackbits(np.frombuffer((self.mask ^ self.pos).to_bytes(6, "little"), dtype=np.uint8), bitorder="little")[CELL_BITS]
        return np.concatenate([mine, theirs]).astype(np.float32)

    def show(self) -> str:
        """Text picture. 'x' = stones of the player to move, 'o' = the other player's."""
        rows = []
        for r in reversed(range(HEIGHT)):
            cells = []
            for c in range(WIDTH):
                bit = 1 << (c * H1 + r)
                cells.append("x" if self.pos & bit else "o" if self.mask & bit else ".")
            rows.append(" ".join(cells))
        return "\n".join(rows) + "\n0 1 2 3 4 5 6"


def from_moves(columns) -> Tuple[State, bool]:
    """Play a list of columns from the empty board: handy for tests. Returns (state, True if the last move won)."""
    state, won = State(), False
    for column in columns:
        state, won = state.play(column)
    return state, won


def mirror_encoded(x: np.ndarray) -> np.ndarray:
    """The same position reflected left-right (it has exactly the same value): free extra training data."""
    return x.reshape(2, HEIGHT, WIDTH)[:, :, ::-1].reshape(-1).copy()
