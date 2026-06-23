"""
experiments.py
---------------
Run optimisers on test functions, record trajectories, compute
convergence metrics, and run learning-rate sensitivity sweeps.

Requires: pip install pandas

Usage:
    python experiments.py
"""

import numpy as np
import pandas as pd
from optimizers import SGD, Momentum, Adagrad, RMSProp, Adam
from functions import rosenbrock, rosenbrock_grad


# ── single run ────────────────────────────────────────────────────────────

def run_optimizer(opt, f, grad_f, start, tol=1e-5, max_iter=10000):
    """
    Run `opt` on function `f` (with gradient `grad_f`) starting from
    `start`, until ||grad|| < tol or max_iter is reached.

    Returns a dict of results including the full trajectory.
    """
    theta = np.array(start, dtype=float)
    opt.reset()

    converged = False
    diverged = False
    for i in range(max_iter):
        grad = grad_f(theta)

        if not np.all(np.isfinite(grad)) or np.linalg.norm(grad) > 1e10:
            diverged = True
            break

        theta = opt.step(theta, grad)
        if np.linalg.norm(grad) < tol:
            converged = True
            break

    final_grad = grad_f(theta) if not diverged else np.array([np.inf, np.inf])
    final_loss = float(f(theta)) if not diverged else np.inf

    return {
        "optimizer": opt.name,
        "lr": opt.lr,
        "converged": converged,
        "diverged": diverged,
        "iterations": i + 1,
        "final_loss": final_loss,
        "final_grad_norm": float(np.linalg.norm(final_grad)),
        "final_params": theta.copy(),
        "trajectory": np.array(opt.trajectory),
    }


# ── default optimiser configs ────────────────────────────────────────────

def make_optimizers(lr_overrides=None):
    """
    Return a fresh dict of optimiser instances.
    lr_overrides: optional dict {name: lr} to override defaults.
    """
    defaults = {
        "SGD": 1e-3,
        "Momentum": 1e-3,
        "Adagrad": 0.5,
        "RMSProp": 1e-2,
        "Adam": 1e-2,
    }
    if lr_overrides:
        defaults.update(lr_overrides)

    return {
        "SGD": SGD(lr=defaults["SGD"]),
        "Momentum": Momentum(lr=defaults["Momentum"], beta=0.9),
        "Adagrad": Adagrad(lr=defaults["Adagrad"]),
        "RMSProp": RMSProp(lr=defaults["RMSProp"]),
        "Adam": Adam(lr=defaults["Adam"]),
    }


# ── comparison table at fixed lr per optimiser ───────────────────────────

START = np.array([-1.5, 2.0])  # standard Rosenbrock starting point


def comparison_table(start=START, tol=1e-5, max_iter=10000, lr_overrides=None):
    """
    Run all 5 optimisers on Rosenbrock from `start` and return a
    DataFrame comparing iterations, final loss, gradient norm, etc.
    """
    optimizers = make_optimizers(lr_overrides)
    rows = []
    results = {}

    for name, opt in optimizers.items():
        res = run_optimizer(opt, rosenbrock, rosenbrock_grad, start, tol, max_iter)
        results[name] = res
        rows.append({
            "Optimizer": name,
            "LR": res["lr"],
            "Converged": res["converged"],
            "Iterations": res["iterations"],
            "Final Loss": res["final_loss"],
            "Final |grad|": res["final_grad_norm"],
            "Final (x,y)": tuple(np.round(res["final_params"], 4)),
        })

    df = pd.DataFrame(rows)
    return df, results


# ── learning rate sensitivity sweep ──────────────────────────────────────

def lr_sweep(lrs=None, start=START, tol=1e-5, max_iter=10000):
    """
    For each optimiser, run Rosenbrock optimisation across a range of
    learning rates and record final loss + convergence status.

    Returns a long-form DataFrame: columns [Optimizer, LR, Final Loss,
    Iterations, Converged, Diverged].
    """
    if lrs is None:
        # log-spaced from 1e-4 to 1e-1, 4 decades
        lrs = np.logspace(-4, -1, 13)

    optimizer_classes = {
        "SGD": lambda lr: SGD(lr=lr),
        "Momentum": lambda lr: Momentum(lr=lr, beta=0.9),
        "Adagrad": lambda lr: Adagrad(lr=lr),
        "RMSProp": lambda lr: RMSProp(lr=lr),
        "Adam": lambda lr: Adam(lr=lr),
    }

    rows = []
    for name, ctor in optimizer_classes.items():
        for lr in lrs:
            opt = ctor(lr)
            res = run_optimizer(opt, rosenbrock, rosenbrock_grad, start, tol, max_iter)

            rows.append({
                "Optimizer": name,
                "LR": lr,
                "Final Loss": res["final_loss"],
                "Iterations": res["iterations"],
                "Converged": res["converged"],
                "Diverged": res["diverged"],
            })

    return pd.DataFrame(rows)


# ── main: run everything and print ────────────────────────────────────────

if __name__ == "__main__":
    pd.set_option("display.width", 120)

    print("=" * 70)
    print("ROSENBROCK COMPARISON (default learning rates)")
    print("=" * 70)
    df, results = comparison_table()
    print(df.to_string(index=False))

    print()
    print("=" * 70)
    print("LEARNING RATE SENSITIVITY SWEEP")
    print("=" * 70)
    sweep = lr_sweep()

    # Pivot: rows = LR, columns = Optimizer, values = Final Loss
    pivot = sweep.pivot(index="LR", columns="Optimizer", values="Final Loss")
    print(pivot.to_string(float_format=lambda x: f"{x:.3e}"))

    print()
    print("Diverged configurations (Final Loss = inf or non-finite):")
    diverged = sweep[sweep["Diverged"]]
    if len(diverged) == 0:
        print("  none")
    else:
        for _, row in diverged.iterrows():
            print(f"  {row['Optimizer']:8s} lr={row['LR']:.5f}")

    # Save trajectories for visualisation step
    np.savez(
        "rosenbrock_trajectories.npz",
        **{name: res["trajectory"] for name, res in results.items()}
    )
    print()
    print("Saved trajectories -> rosenbrock_trajectories.npz")

    sweep.to_csv("lr_sweep_results.csv", index=False)
    print("Saved sweep results -> lr_sweep_results.csv")
