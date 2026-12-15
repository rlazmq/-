"""Basic 784-128-10 MLP training and variation-aware memristor training."""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config import Config, cfg_to_plain, ensure_dir, project_path
from .data import prepare_splits
from .memristor import MemristorNetwork, MemristorSpec, clean_forward
from .metrics import accuracy


class MLP(nn.Module):
    """Fully connected 784 -> 128 (ReLU) -> 10 network."""

    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, output_dim: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def state_to_weights(state_dict: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {
        "fc1_weight": state_dict["fc1.weight"].detach().cpu().numpy().astype(np.float64),
        "fc1_bias": state_dict["fc1.bias"].detach().cpu().numpy().astype(np.float64),
        "fc2_weight": state_dict["fc2.weight"].detach().cpu().numpy().astype(np.float64),
        "fc2_bias": state_dict["fc2.bias"].detach().cpu().numpy().astype(np.float64),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _noisy_memristor_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    spec: MemristorSpec,
    device_eps: tuple[torch.Tensor, torch.Tensor] | None,
    read_std: float,
) -> torch.Tensor:
    """Differentiable memristor layer for variation-aware training.

    Forward uses quantized 64-level conductances, fixed device noise and a fresh
    read-noise realization. Gradients pass through the quantization/noise block
    with a straight-through estimator. ``device_eps`` and ``read_eps`` have the
    weight shape and are shared across the minibatch (a training approximation).
    """

    w_ref = weight.detach().abs().max().clamp_min(1e-8)
    r = torch.clamp(weight / w_ref, -1.0, 1.0)
    lo, hi = spec.g_min_ms, spec.g_max_ms
    span = spec.span_ms
    step = spec.step_ms
    levels = spec.levels

    def quantize_tensor(g_raw: torch.Tensor) -> torch.Tensor:
        q_idx = torch.clamp(torch.floor((g_raw - lo) / step + 0.5), 0, levels - 1)
        return lo + q_idx * step

    plus_target = lo + ((1.0 + r) / 2.0) * span
    minus_target = lo + ((1.0 - r) / 2.0) * span
    g_plus_q = quantize_tensor(plus_target)
    g_minus_q = quantize_tensor(minus_target)

    if device_eps is not None:
        dev_plus, dev_minus = device_eps
        g_plus_chip = torch.clamp(g_plus_q * (1.0 + dev_plus), lo, hi)
        g_minus_chip = torch.clamp(g_minus_q * (1.0 + dev_minus), lo, hi)
    else:
        g_plus_chip = g_plus_q
        g_minus_chip = g_minus_q

    if read_std > 0.0:
        read_plus = torch.randn_like(weight) * read_std
        read_minus = torch.randn_like(weight) * read_std
        g_plus_read = torch.clamp(g_plus_chip * (1.0 + read_plus), lo, hi)
        g_minus_read = torch.clamp(g_minus_chip * (1.0 + read_minus), lo, hi)
    else:
        g_plus_read = g_plus_chip
        g_minus_read = g_minus_chip

    r_eff = (g_plus_read - g_minus_read) / span
    r_ste = r + (r_eff - r).detach()
    w_eff = w_ref * r_ste
    return F.linear(x, w_eff, bias)


def _robust_forward(
    model: MLP,
    x: torch.Tensor,
    spec: MemristorSpec,
    device_eps: list[tuple[torch.Tensor, torch.Tensor]] | None,
    read_std: float,
) -> torch.Tensor:
    h = _noisy_memristor_linear(x, model.fc1.weight, model.fc1.bias, spec, None if device_eps is None else device_eps[0], read_std)
    h = F.relu(h)
    return _noisy_memristor_linear(h, model.fc2.weight, model.fc2.bias, spec, None if device_eps is None else device_eps[1], read_std)


@torch.no_grad()
def _float_accuracy(model: MLP, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    logits = model(x)
    return float((logits.argmax(dim=1) == y).float().mean().item())


def _train_one(
    cfg: Config,
    variant: str,
    x_train_np: np.ndarray,
    y_train_np: np.ndarray,
    x_val_np: np.ndarray,
    y_val_np: np.ndarray,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.set_num_threads(int(cfg.training.torch_threads))
    _seed_everything(seed)
    spec = MemristorSpec.from_config(cfg)
    model = MLP(int(cfg.model.input_dim), int(cfg.model.hidden_dim), int(cfg.model.output_dim))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg.training.learning_rate), weight_decay=float(cfg.training.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(cfg.training.lr_step_size), gamma=float(cfg.training.lr_gamma)
    )
    x_train = torch.from_numpy(x_train_np.astype(np.float32))
    y_train = torch.from_numpy(y_train_np.astype(np.int64))
    x_val_t = torch.from_numpy(x_val_np.astype(np.float32))
    y_val_t = torch.from_numpy(y_val_np.astype(np.int64))
    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(seed) % (2**31 - 1))
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        generator=loader_gen,
        num_workers=0,
        drop_last=False,
    )
    robust = variant == "variation_aware"
    read_std = float(cfg.training.variation_aware_read_std_pct) / 100.0 if robust else 0.0
    device_std = float(cfg.training.variation_aware_device_std_pct) / 100.0 if robust else 0.0

    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, int(cfg.training.epochs) + 1):
        model.train()
        device_eps: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if robust and device_std > 0.0:
            # One fixed device-noise realization per epoch; fresh next epoch.
            device_eps = [
                (
                    torch.randn_like(model.fc1.weight) * device_std,
                    torch.randn_like(model.fc1.weight) * device_std,
                ),
                (
                    torch.randn_like(model.fc2.weight) * device_std,
                    torch.randn_like(model.fc2.weight) * device_std,
                ),
            ]
        total_loss = 0.0
        seen = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            if robust:
                logits = _robust_forward(model, xb, spec, device_eps, read_std)
            else:
                logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(xb.shape[0])
            seen += int(xb.shape[0])
        scheduler.step()
        train_loss = total_loss / max(seen, 1)
        float_val_acc = _float_accuracy(model, x_val_t, y_val_t)
        weights = state_to_weights(model.state_dict())
        network = MemristorNetwork(weights, spec)
        _, val_probs = clean_forward(network, x_val_np)
        mem_val_acc = accuracy(np.argmax(val_probs, axis=1), y_val_np)
        selection_acc = mem_val_acc
        improved = selection_acc > best_acc + 1e-5
        if improved:
            best_acc = selection_acc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "float_val_accuracy": round(float_val_acc, 6),
                "clean_memristor_val_accuracy": round(mem_val_acc, 6),
                "selection_accuracy": round(selection_acc, 6),
                "learning_rate": round(float(optimizer.param_groups[0]["lr"]), 8),
                "is_best": bool(improved),
            }
        )
        print(
            f"[{variant}] epoch {epoch:02d} loss={train_loss:.4f} "
            f"float_val={float_val_acc:.4f} mem_val={mem_val_acc:.4f} best={best_acc:.4f}",
            flush=True,
        )
        if bad_epochs >= int(cfg.training.early_stopping_patience):
            break
    if best_state is None:  # pragma: no cover - defensive
        best_state = copy.deepcopy(model.state_dict())
    info = {
        "variant": variant,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_clean_memristor_val_accuracy": round(float(best_acc), 6),
        "epochs_run": len(history),
        "elapsed_seconds": round(time.time() - started, 2),
        "robust_training": {
            "enabled": bool(robust),
            "read_std_pct": round(read_std * 100.0, 3),
            "device_std_pct": round(device_std * 100.0, 3),
            "device_noise_persistence": cfg.training.variation_aware_device_noise_persistence if robust else "none",
            "read_noise_persistence": cfg.training.variation_aware_read_noise_persistence if robust else "none",
        },
        "history": history,
    }
    return best_state, info


def train_all(cfg: Config, force: bool = False) -> dict[str, Any]:
    """Train the plain MLP and the variation-aware MLP, save both checkpoints + weights."""

    artifact_dir = ensure_dir(project_path(cfg, "artifacts_dir"))
    weights_path = artifact_dir / "models.npz"
    summary_path = artifact_dir / "training_summary.json"
    if weights_path.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    splits = prepare_splits(cfg)
    x_train = splits.train.x(np.float64)
    y_train = splits.train.y
    x_val = splits.validation.x(np.float64)
    y_val = splits.validation.y

    state_plain, info_plain = _train_one(
        cfg, "plain", x_train, y_train, x_val, y_val, int(cfg.training.plain_seed)
    )
    torch.save(
        {"state_dict": state_plain, "meta": {k: v for k, v in info_plain.items() if k != "history"}},
        artifact_dir / "plain.pt",
    )
    state_robust, info_robust = _train_one(
        cfg, "variation_aware", x_train, y_train, x_val, y_val, int(cfg.training.variation_aware_seed)
    )
    torch.save(
        {"state_dict": state_robust, "meta": {k: v for k, v in info_robust.items() if k != "history"}},
        artifact_dir / "variation_aware.pt",
    )

    plain_w = state_to_weights(state_plain)
    robust_w = state_to_weights(state_robust)
    np.savez(
        weights_path,
        plain_fc1_weight=plain_w["fc1_weight"],
        plain_fc1_bias=plain_w["fc1_bias"],
        plain_fc2_weight=plain_w["fc2_weight"],
        plain_fc2_bias=plain_w["fc2_bias"],
        variation_aware_fc1_weight=robust_w["fc1_weight"],
        variation_aware_fc1_bias=robust_w["fc1_bias"],
        variation_aware_fc2_weight=robust_w["fc2_weight"],
        variation_aware_fc2_bias=robust_w["fc2_bias"],
    )
    summary = {
        "plain": {k: v for k, v in info_plain.items() if k != "history"},
        "variation_aware": {k: v for k, v in info_robust.items() if k != "history"},
        "histories": {"plain": info_plain["history"], "variation_aware": info_robust["history"]},
        "data": {"train": len(y_train), "validation": len(y_val)},
        "config": {
            "epochs": cfg.training.epochs,
            "batch_size": cfg.training.batch_size,
            "learning_rate": cfg.training.learning_rate,
            "weight_decay": cfg.training.weight_decay,
            "checkpoint_selection": cfg.training.checkpoint_selection,
        },
        "note": "Checkpoint selection used validation clean-memristor accuracy only. The official test split was not used.",
    }
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary


def load_model_weights(cfg: Config, variant: str = "plain") -> dict[str, np.ndarray]:
    weights_path = project_path(cfg, "artifacts_dir") / "models.npz"
    if not weights_path.exists():
        raise FileNotFoundError("artifacts/models.npz not found. Run training first: `python -m memristor_ai.cli train`.")
    prefix = "plain" if variant in ("plain", "baseline") else "variation_aware"
    with np.load(weights_path) as data:
        return {
            "fc1_weight": data[f"{prefix}_fc1_weight"].astype(np.float64),
            "fc1_bias": data[f"{prefix}_fc1_bias"].astype(np.float64),
            "fc2_weight": data[f"{prefix}_fc2_weight"].astype(np.float64),
            "fc2_bias": data[f"{prefix}_fc2_bias"].astype(np.float64),
        }


def plain_float_probs(weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    hidden = np.maximum(x_arr @ weights["fc1_weight"].T + weights["fc1_bias"], 0.0)
    logits = hidden @ weights["fc2_weight"].T + weights["fc2_bias"]
    z = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(z)
    return ex / np.sum(ex, axis=-1, keepdims=True)
