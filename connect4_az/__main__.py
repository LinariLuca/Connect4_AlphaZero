"""python -m connect4_az train | evaluate | play"""

import argparse
import json
from pathlib import Path

from .net import Net
from .players import alphabeta_player, match, mcts_player, net_player, random_player, rollout_evaluator

ROOT = Path(__file__).resolve().parent.parent
MODEL, HISTORY, CURVE = ROOT / "models" / "net.npz", ROOT / "docs" / "history.json", ROOT / "docs" / "learning_curve.png"


def main():
    parser = argparse.ArgumentParser(prog="connect4_az")
    parser.add_argument("command", choices=["train", "evaluate", "play"])
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--games", type=int, default=50, help="self-play games per iteration")
    parser.add_argument("--simulations", type=int, default=200, help="search simulations per move while training")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.command == "train":
        from .plot import plot_history
        from .train import train
        net, history = train(args.iterations, args.games, args.simulations, args.seed, eval_games=30, eval_simulations=100)
        net.save(MODEL)
        HISTORY.write_text(json.dumps(history))
        plot_history(history, CURVE)
        print(f"Saved {MODEL.relative_to(ROOT)} and {CURVE.relative_to(ROOT)}")
    elif args.command == "evaluate":
        from .evaluate import evaluate_all
        evaluate_all(Net.load(MODEL), seed=args.seed)
    else:
        from .gui import main as play
        play()


if __name__ == "__main__":
    main()
