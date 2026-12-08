"""Play against the trained agent in a window (Tkinter). You are red, the agent is yellow."""

import tkinter as tk
from pathlib import Path

import numpy as np

from .game import HEIGHT, WIDTH, State
from .net import Net
from .players import net_player

MODEL = Path(__file__).resolve().parent.parent / "models" / "net.npz"
CELL = 70
COLORS = {0: "#eceff1", 1: "#d32f2f", 2: "#fbc02d"}  # empty, human, agent


class PlayApp:
    def __init__(self, window, net: Net, simulations: int = 200, seed=None):
        self.window, self.agent = window, net_player(net, simulations)
        self.rng = np.random.default_rng(seed)
        self.human_first = False  # flipped at the start of every game: the first game the human moves first
        self.score = {"you": 0, "agent": 0, "draws": 0}
        window.title("Connect Four against the agent")
        self.label = tk.Label(window, font=("Verdana", 20))
        self.label.pack()
        tk.Button(window, text="New game (swap who starts)", command=self.new_game).pack()
        self.score_label = tk.Label(window, font=("Verdana", 13))
        self.score_label.pack()
        self.buttons = tk.Frame(window)
        self.buttons.pack()
        for c in range(WIDTH):
            tk.Button(self.buttons, text="▼", width=5, command=lambda c=c: self.click(c)).grid(row=0, column=c)
        self.canvas = tk.Canvas(window, width=WIDTH * CELL, height=HEIGHT * CELL, bg="#1565c0")
        self.canvas.pack()
        self.new_game()

    def new_game(self):
        self.human_first = not self.human_first
        self.state, self.grid, self.turn, self.over = State(), [[0] * WIDTH for _ in range(HEIGHT)], 1 if self.human_first else 2, False
        self.draw("Your turn" if self.human_first else "Agent is thinking…")
        if not self.human_first:
            self.window.after(300, self.agent_move)

    def drop(self, column):
        """Play `column` for whoever's turn it is. Returns True if the game ended."""
        row = next(r for r in range(HEIGHT) if self.grid[r][column] == 0)
        self.grid[row][column] = self.turn
        self.state, won = self.state.play(column)
        if won or self.state.is_full():
            self.over = True
            key = "draws" if not won else "you" if self.turn == 1 else "agent"
            self.score[key] += 1
            self.draw("Draw!" if not won else "You win! 🎉" if self.turn == 1 else "The agent wins")
            return True
        self.turn = 3 - self.turn
        return False

    def click(self, column):
        if self.over or self.turn != 1 or column not in self.state.legal_moves():
            return
        if not self.drop(column):
            self.draw("Agent is thinking…")
            self.window.after(200, self.agent_move)

    def agent_move(self):
        if self.over or self.turn != 2:
            return
        if not self.drop(self.agent(self.state, self.rng)):
            self.draw("Your turn")

    def draw(self, message):
        self.label.config(text=message)
        self.score_label.config(text=f"You {self.score['you']}   Agent {self.score['agent']}   Draws {self.score['draws']}")
        self.canvas.delete("all")
        for r in range(HEIGHT):
            for c in range(WIDTH):
                x, y = c * CELL, (HEIGHT - 1 - r) * CELL
                self.canvas.create_oval(x + 6, y + 6, x + CELL - 6, y + CELL - 6, fill=COLORS[self.grid[r][c]], outline="")


def main():
    if not MODEL.exists():
        raise SystemExit("No trained model found: run  python -m connect4_az train")
    root = tk.Tk()
    PlayApp(root, Net.load(MODEL))
    root.mainloop()
