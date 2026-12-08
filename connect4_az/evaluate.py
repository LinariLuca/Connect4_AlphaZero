"""Final exam of the saved agent: 100 games against each opponent (half as first player, half as second)."""

import json
from pathlib import Path

from .players import alphabeta_player, match, mcts_player, net_player, random_player, rollout_evaluator

ROOT = Path(__file__).resolve().parent.parent
GAMES = 100


def evaluate_all(net, seed: int = 0, simulations: int = 100, games: int = GAMES, out=None) -> dict:
    agents = {f"network + search ({simulations} sims)": net_player(net, simulations),
              "network alone (no search)": net_player(net, 0),
              f"plain search, no network ({simulations} sims)": mcts_player(rollout_evaluator(), simulations)}
    opponents = {"random": random_player, "lookahead-2": alphabeta_player(2), "lookahead-4": alphabeta_player(4), "lookahead-6": alphabeta_player(6)}
    results = {}
    for a_name, agent in agents.items():
        results[a_name] = {}
        for o_name, opponent in opponents.items():
            results[a_name][o_name] = match(agent, opponent, games, seed)
            r = results[a_name][o_name]
            print(f"{a_name:38} vs {o_name:12} win {r['win']:4.0%}  draw {r['draw']:4.0%}  loss {r['loss']:4.0%}", flush=True)
    (Path(out) if out else ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=2))
    return results
