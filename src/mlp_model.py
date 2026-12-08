from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

# Cegah RuntimeError pada file watcher Streamlit saat menginspeksi torch.classes.__path__
if hasattr(torch, "classes"):
    torch.classes.__path__ = []


class CreditMLP(nn.Module):
    """Arsitektur MLP PyTorch (18-64-32-1) yang identik dengan notebooks/03_proposed_mlp.ipynb."""

    def __init__(
        self,
        in_dim: int = 18,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.3,
        batchnorm: bool = True,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def load_mlp_checkpoint(
    weights_path: Path | str,
    config_path: Path | str | None = None,
) -> CreditMLP:
    """Muat state_dict PyTorch berdasarkan mlp_config.json dalam mode evaluasi."""
    cfg: dict = {}
    if config_path is not None and Path(config_path).exists():
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)

    in_dim = len(cfg["features"]) if "features" in cfg else 18
    hidden = tuple(int(h) for h in cfg.get("hidden", [64, 32]))
    dropout = float(cfg.get("dropout", 0.3))
    batchnorm = bool(cfg.get("batchnorm", True))

    model = CreditMLP(in_dim=in_dim, hidden=hidden, dropout=dropout, batchnorm=batchnorm)
    state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
