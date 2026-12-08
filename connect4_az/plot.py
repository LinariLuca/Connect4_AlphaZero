"""Learning curves: how the results against fixed opponents and the losses change during training."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(history, path) -> None:
    games = [h["games"] for h in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, color in (("random", "#2e7d32"), ("lookahead-2", "#1565c0"), ("lookahead-4", "#c62828")):
        axes[0].plot(games, [100 * (h[f"vs_{name}"]["win"] + 0.5 * h[f"vs_{name}"]["draw"]) for h in history], color=color, label=f"vs {name}")
    axes[0].axhline(50, color="gray", ls=":")
    axes[0].set(xlabel="self-play games", ylabel="score % (win = 1, draw = 0.5)", title="Agent (network + search) against fixed opponents")
    axes[0].legend()
    axes[1].plot(games, [h["policy_loss"] for h in history], label="policy loss")
    axes[1].plot(games, [h["value_loss"] for h in history], label="value loss")
    axes[1].set(xlabel="self-play games", title="What the network is trying to minimise")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
