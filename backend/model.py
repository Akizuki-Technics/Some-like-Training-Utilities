import json
import os
from dataclasses import dataclass, asdict
from typing import Dict


@dataclass
class LinearModel:
    w1: float = 0.0  # weight for current temperature
    w2: float = 0.0  # weight for voltage
    b: float = 0.0   # bias
    step: int = 0

    def predict(self, current_temp: float, voltage: float) -> float:
        return self.w1 * current_temp + self.w2 * voltage + self.b

    def train_step(self, current_temp: float, voltage: float, target_temp: float, lr: float = 1e-3) -> Dict:
        pred = self.predict(current_temp, voltage)
        err = pred - target_temp
        loss = err * err

        # gradients
        dL_dy = 2.0 * err
        g_w1 = dL_dy * current_temp
        g_w2 = dL_dy * voltage
        g_b = dL_dy

        # update
        self.w1 -= lr * g_w1
        self.w2 -= lr * g_w2
        self.b -= lr * g_b
        self.step += 1

        return {
            "pred": pred,
            "loss": float(loss),
            "grads": {"w1": g_w1, "w2": g_w2, "b": g_b},
            "weights": {"w1": self.w1, "w2": self.w2, "b": self.b},
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f)

    @classmethod
    def load(cls, path: str) -> "LinearModel":
        if not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
