# 🔴🟡 Connect Four that learns by itself (AlphaZero-style)

An agent that starts knowing **only the rules** of Connect Four and learns by **playing against itself**. It combines a **neural network written from scratch in NumPy** (forward pass, backpropagation and Adam optimiser, no deep-learning library) with a **Monte Carlo tree search**. You can play against it in a window.

It is the next step after my [Tic Tac Toe learning agent](https://github.com/LinariLuca/TicTacToe_RL): there a table of ~5,000 positions was enough; Connect Four has about 4 trillion positions, so the agent needs a network that generalises and a search that looks ahead.

![Learning curve](docs/learning_curve.png)

---

## 📊 Results

After **3,000 self-play games** (about 20 minutes on a laptop CPU). Each cell: 100 games against the opponent, half as first player and half as second. "Lookahead-N" is a classic fixed program that thinks N moves ahead with alpha-beta pruning and a simple centre-column heuristic: no learning, a yardstick.

| Agent (win % / loss %) | random | lookahead-2 | lookahead-4 | lookahead-6 |
|---|---|---|---|---|
| **Network + search** (100 simulations per move) | **100** / 0 | **64** / 30 | **41** / 57 | **51** / 40 |
| Network alone (no search) | 87 / 13 | 19 / 81 | 7 / 92 | 8 / 88 |
| Search alone, no network (100 simulations) | 100 / 0 | 28 / 69 | 27 / 69 | 14 / 81 |

**What it says**
- The **network and the search need each other**: alone the network ("first instinct") loses most games against the lookaheads, and the search without the network is clearly weaker than the one guided by the network (64% against 28% of wins versus lookahead-2).
- The trained agent is roughly **on par with a program that looks 4-6 moves ahead**, and wins clearly against a random player and against lookahead-2.
- It is **not** a strong Connect Four player: the game is solved and a perfect program never loses as first player. I did not test against one.

---

## 🧠 How it works

1. **Search (MCTS)**: to choose a move the agent "imagines" 200 games from the current position, walking down a tree and favouring moves that looked good so far, that the network finds promising, and that were tried little.
2. **Network**: 84 inputs (my stones and the opponent's, on 6×7 cells) → two layers of 128 → two outputs: *policy* (which column looks promising) and *value* (am I winning?).
3. **Self-play**: the agent plays against itself using the search; the search result (how often each move was visited) and the final result of the game become the training examples for the network. A better network makes a better search, which makes better examples: the loop that improves it.
4. **Mirror trick**: each position is also learned reflected left-right (same value, free extra data).
5. **Exam**: every iteration the agent plays fixed opponents (that is the left plot). The final table above is a separate 100-game exam.

The network never sees colours: the board is always shown from the point of view of the player to move, so one network plays both sides.

---

## 📂 Project Structure

- **connect4_az/game.py** – Rules with bitboards (fast), network input
- **connect4_az/net.py** – The neural network with hand-written backpropagation and Adam
- **connect4_az/mcts.py** – The tree search
- **connect4_az/train.py** – Self-play training loop
- **connect4_az/players.py** – Opponents (random, lookahead, search without network)
- **connect4_az/evaluate.py** – The final exam
- **connect4_az/gui.py** – Window to play (Tkinter)
- **models/net.npz** – The trained network (107 KB)
- **docs/** – Learning curve, training history, `results.json`
- **tests/** – 17 automated tests, including a check of the hand-written gradients against numerical ones

---

## 💡 How to Run

```bash
git clone <this repository>
cd Connect4_AlphaZero
python3 -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib

python -m connect4_az play        # play against the trained agent (you are red)
python -m connect4_az evaluate    # repeat the final exam (about 25 minutes, the lookahead-6 games are slow)
python -m connect4_az train       # train from zero (about 20 minutes), saves the model and the plot
python -m unittest discover -s tests -v
```

---

## ⚠️ Limits

- **One training run, one seed.** With 100 games per cell the results have an uncertainty of about ±5 percentage points; the difference between lookahead-4 and lookahead-6 (41% vs 51%) is within what noise can do. The learning curve during training is measured on only 30 games per point, so it is very noisy.
- **The lookahead opponents are crude**: simple heuristic, not the best possible. Beating them says little about playing against a strong human or a perfect solver.
- **Little training** compared to the original AlphaZero (millions of games). The curve against the lookaheads rises slowly, and much of the agent's strength comes from the search, not only from what the network learned.
- A plain MLP on a board is a simple choice; a convolutional network would suit it better.

---

## 📌 Possible next steps

1. Test against a perfect Connect Four solver
2. Convolutional network and more training (batching the network calls to go faster)
3. Several seeds, to put error bars on the curves

---

## 📬 Contact & Collaboration

For questions, suggestions, or collaborations on this or **other larger projects**, feel free to reach out:

📧 **luca.linari@gmail.com**
