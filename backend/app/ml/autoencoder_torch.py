"""Train/load a small dense autoencoder for reconstruction-error fraud signal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

CONFIG_NAME = "autoencoder_config.json"
WEIGHTS_NAME = "autoencoder.pt"


def _torch():
    import torch

    return torch


def train_autoencoder(
    x_normal: np.ndarray,
    output_dir: Path,
    *,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1e-3,
    latent_dim: int = 16,
) -> dict[str, Any] | None:
    """Fit AE on normal-only rows; write config + weights. Returns stats or None if torch missing."""
    try:
        torch = _torch()
    except ImportError:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    n_samples, dim = x_normal.shape
    if n_samples < 100:
        return None

    mean = x_normal.mean(axis=0)
    std = x_normal.std(axis=0)
    std[std < 1e-6] = 1.0
    x_scaled = (x_normal - mean) / std

    device = torch.device("cpu")
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=device)

    model = torch.nn.Sequential(
        torch.nn.Linear(dim, max(32, dim // 2)),
        torch.nn.ReLU(),
        torch.nn.Linear(max(32, dim // 2), latent_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(latent_dim, max(32, dim // 2)),
        torch.nn.ReLU(),
        torch.nn.Linear(max(32, dim // 2), dim),
    ).to(device)

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    model.train()
    n = x_tensor.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            batch = x_tensor[idx]
            optim.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optim.step()

    model.eval()
    with torch.no_grad():
        recon_all = model(x_tensor)
        mse = torch.mean((recon_all - x_tensor) ** 2, dim=1).cpu().numpy()
    p95 = float(np.quantile(mse, 0.95))
    p999 = float(np.quantile(mse, 0.999))

    config = {
        "feature_dim": int(dim),
        "latent_dim": int(latent_dim),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "mse_p95": p95,
        "mse_p999": max(p999, p95 + 1e-9),
    }
    (output_dir / CONFIG_NAME).write_text(json.dumps(config), encoding="utf-8")
    torch.save(model.state_dict(), output_dir / WEIGHTS_NAME)
    return {"mse_p95": p95, "mse_p999": config["mse_p999"], "samples": int(n_samples)}


class TorchAutoencoderScorer:
    """Loads saved AE and returns 0–100 anomaly score from MSE."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._model: Any = None
        self._config: dict[str, Any] | None = None
        self._torch: Any = None
        self._load()

    def _load(self) -> None:
        cfg_path = self.models_dir / CONFIG_NAME
        w_path = self.models_dir / WEIGHTS_NAME
        if not cfg_path.exists() or not w_path.exists():
            return
        try:
            self._torch = _torch()
        except ImportError:
            return
        self._config = json.loads(cfg_path.read_text(encoding="utf-8"))
        dim = int(self._config["feature_dim"])
        latent = int(self._config["latent_dim"])
        t = self._torch
        self._model = t.nn.Sequential(
            t.nn.Linear(dim, max(32, dim // 2)),
            t.nn.ReLU(),
            t.nn.Linear(max(32, dim // 2), latent),
            t.nn.ReLU(),
            t.nn.Linear(latent, max(32, dim // 2)),
            t.nn.ReLU(),
            t.nn.Linear(max(32, dim // 2), dim),
        )
        state = t.load(w_path, map_location="cpu")
        self._model.load_state_dict(state)
        self._model.eval()

    @property
    def available(self) -> bool:
        return self._model is not None and self._config is not None

    def mse_normalized(self, feature_row: np.ndarray) -> float:
        """MSE in scaled space, roughly 0+ (higher = more anomalous)."""
        if not self.available or self._config is None:
            return 0.0
        mean = np.array(self._config["mean"], dtype=np.float64)
        std = np.array(self._config["std"], dtype=np.float64)
        x = (feature_row.astype(np.float64) - mean) / std
        t = self._torch
        with t.no_grad():
            xt = t.tensor(x, dtype=t.float32).unsqueeze(0)
            recon = self._model(xt)
            mse = float(t.mean((recon - xt) ** 2).item())
        return mse

    def score_0_100(self, feature_row: np.ndarray) -> float:
        if not self.available or self._config is None:
            return 0.0
        mse = self.mse_normalized(feature_row)
        p95 = float(self._config["mse_p95"])
        p999 = float(self._config["mse_p999"])
        if p999 <= p95:
            return max(0.0, min(100.0, mse / max(p95, 1e-6) * 70.0))
        return max(0.0, min(100.0, 50.0 + ((mse - p95) / (p999 - p95)) * 50.0))

    def batch_mse(self, x: np.ndarray) -> np.ndarray:
        if not self.available or self._config is None:
            return np.zeros(x.shape[0])
        mean = np.array(self._config["mean"], dtype=np.float64)
        std = np.array(self._config["std"], dtype=np.float64)
        xs = (x.astype(np.float64) - mean) / std
        t = self._torch
        out: list[float] = []
        with t.no_grad():
            for i in range(0, xs.shape[0], 1024):
                chunk = t.tensor(xs[i : i + 1024], dtype=t.float32)
                recon = self._model(chunk)
                m = t.mean((recon - chunk) ** 2, dim=1).cpu().numpy()
                out.extend(m.tolist())
        return np.array(out, dtype=np.float64)

    def batch_norm_0_1(self, x: np.ndarray) -> np.ndarray:
        """Normalize MSE to ~[0,1] using p95/p999 for meta features."""
        mse = self.batch_mse(x)
        if not self.available or self._config is None:
            return np.zeros_like(mse)
        p95 = float(self._config["mse_p95"])
        p999 = float(self._config["mse_p999"])
        return np.clip((mse - p95) / max(p999 - p95, 1e-9), 0.0, 1.0)
