"""
A small neural network written with NumPy only (forward pass AND backpropagation by hand, Adam optimiser).

          input 84 -> [ReLU 128] -> [ReLU 128] -+-> policy head: 7 numbers -> softmax  (which column is promising)
                                                +-> value head : 1 number  -> tanh     (+1 I win, -1 I lose)
"""

import numpy as np

INPUT, HIDDEN, ACTIONS = 84, 128, 7


class Net:
    def __init__(self, seed: int = 0, hidden: int = HIDDEN):
        rng = np.random.default_rng(seed)
        he = lambda fan_in, fan_out: (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32)
        self.p = {"W1": he(INPUT, hidden), "b1": np.zeros(hidden, np.float32),
                  "W2": he(hidden, hidden), "b2": np.zeros(hidden, np.float32),
                  "Wp": he(hidden, ACTIONS) * 0.1, "bp": np.zeros(ACTIONS, np.float32),   # small last layers: start almost neutral
                  "Wv": he(hidden, 1) * 0.1, "bv": np.zeros(1, np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}  # Adam statistics
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x: np.ndarray):
        """x: (batch, 84). Returns policy logits (batch, 7), value (batch,), and what backward() needs."""
        p = self.p
        z1 = x @ p["W1"] + p["b1"]
        h1 = np.maximum(z1, 0)
        z2 = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(z2, 0)
        logits = h2 @ p["Wp"] + p["bp"]
        value = np.tanh(h2 @ p["Wv"] + p["bv"])[:, 0]
        return logits, value, (x, z1, h1, z2, h2, value)

    def predict(self, x: np.ndarray):
        """One position -> (probabilities over the 7 columns, value). Used inside the search."""
        logits, value, _ = self.forward(x[None, :])
        return softmax(logits)[0], float(value[0])

    def loss_and_grads(self, x, target_pi, target_z, l2: float = 1e-4):
        """Loss = cross-entropy(policy, search result) + (value - game result)^2, plus a small weight penalty."""
        p, n = self.p, len(x)
        logits, value, (x, z1, h1, z2, h2, value) = self.forward(x)
        probs = softmax(logits)
        policy_loss = -np.sum(target_pi * np.log(probs + 1e-9)) / n
        value_loss = np.mean((value - target_z) ** 2)
        loss = policy_loss + value_loss + 0.5 * l2 * sum(np.sum(w * w) for k, w in p.items() if k.startswith("W"))

        d_logits = (probs - target_pi) / n                         # softmax + cross-entropy: this simple form is exact
        d_vpre = (2 * (value - target_z) / n * (1 - value ** 2))[:, None]  # through the tanh
        g = {"Wp": h2.T @ d_logits, "bp": d_logits.sum(0), "Wv": h2.T @ d_vpre, "bv": d_vpre.sum(0)}
        d_h2 = d_logits @ p["Wp"].T + d_vpre @ p["Wv"].T          # the two heads both push back into the shared trunk
        d_z2 = d_h2 * (z2 > 0)
        g["W2"], g["b2"] = h1.T @ d_z2, d_z2.sum(0)
        d_z1 = (d_z2 @ p["W2"].T) * (z1 > 0)
        g["W1"], g["b1"] = x.T @ d_z1, d_z1.sum(0)
        for k in g:
            if k.startswith("W"):
                g[k] = g[k] + l2 * p[k]
        return loss, policy_loss, value_loss, g

    def step(self, grads, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999):
        """One Adam update."""
        self.t += 1
        for k, grad in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * grad
            self.v[k] = b2 * self.v[k] + (1 - b2) * grad * grad
            m_hat, v_hat = self.m[k] / (1 - b1 ** self.t), self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

    def train_batch(self, x, pi, z, lr: float = 1e-3):
        loss, policy_loss, value_loss, grads = self.loss_and_grads(x, pi, z)
        self.step(grads, lr)
        return loss, policy_loss, value_loss

    def save(self, path) -> None:
        np.savez_compressed(path, **self.p)

    @classmethod
    def load(cls, path) -> "Net":
        data = np.load(path)
        net = cls(hidden=data["W1"].shape[1])
        net.p = {k: data[k] for k in data.files}
        return net


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
