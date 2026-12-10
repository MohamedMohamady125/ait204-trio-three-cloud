"""Benchmark the hand-written encoder block against
torch.nn.TransformerEncoderLayer on a small synthetic task under
matched initialization (same seed, same d_model/heads/ff/activation/
pre-norm). Produces docs/report/benchmark_loss.png and benchmark.json.

Run: python train/benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.transformer import TransformerEncoderBlock  # noqa: E402

D_MODEL, N_HEADS, DIM_FF = 64, 4, 256
BATCH, SEQ, STEPS, LR, SEED = 32, 16, 300, 1e-3, 42


def make_models():
    torch.manual_seed(SEED)
    ours = TransformerEncoderBlock(D_MODEL, N_HEADS, DIM_FF)
    torch.manual_seed(SEED)
    theirs = nn.TransformerEncoderLayer(
        d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
        batch_first=True, norm_first=True, activation="gelu",
        dropout=0.0)
    return {"hand_written": ours, "torch_builtin": theirs}


def synthetic_task():
    """Fixed random sequence-to-sequence regression target."""
    g = torch.Generator().manual_seed(SEED)
    x = torch.randn(BATCH, SEQ, D_MODEL, generator=g)
    target_map = torch.randn(D_MODEL, D_MODEL, generator=g) / D_MODEL**0.5
    y = torch.tanh(x @ target_map)
    return x, y


def train_curve(model, x, y) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def time_single_step(model, x, y, n: int = 100) -> float:
    """Mean milliseconds per forward+backward step on CPU."""
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(10):  # warmup
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(n):
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        opt.step()
    return (time.perf_counter() - t0) / n * 1000


def main() -> None:
    x, y = synthetic_task()
    results = {}
    curves = {}
    for name, model in make_models().items():
        curves[name] = train_curve(model, x, y)
        ms = time_single_step(model, x, y)
        n_params = sum(p.numel() for p in model.parameters())
        results[name] = {"final_loss": round(curves[name][-1], 6),
                         "ms_per_step": round(ms, 3),
                         "n_parameters": n_params}
        print(f"{name}: final loss {results[name]['final_loss']} "
              f"{results[name]['ms_per_step']} ms/step", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, losses in curves.items():
        ax.plot(losses, label=name)
    ax.set(title="Hand-written block vs torch built-in: training loss "
           f"(matched init, seed {SEED})", xlabel="step", ylabel="MSE")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "docs/report/benchmark_loss.png", dpi=130)

    results["config"] = {"d_model": D_MODEL, "n_heads": N_HEADS,
                         "dim_ff": DIM_FF, "batch": BATCH, "seq": SEQ,
                         "steps": STEPS, "lr": LR, "seed": SEED}
    (ROOT / "docs/report/benchmark.json").write_text(
        json.dumps(results, indent=2))
    print("saved docs/report/benchmark_loss.png and benchmark.json")


if __name__ == "__main__":
    main()
