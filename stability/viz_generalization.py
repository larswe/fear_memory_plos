# Plotting helpers for the stability analyses.

from __future__ import annotations
from typing import Dict, List, Tuple, Optional, Callable
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# -------- Utilities --------

def _maybe_save(save_path: Optional[str]) -> None:
    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(plt.gcf())

# -------- PI histogram --------

def plot_pi_hist(pies: List[float], title: str = "PI distribution",
                  save_path: str | None = None) -> None:
    arr = np.array(pies, dtype=float)
    plt.figure()
    plt.hist(arr, bins=min(20, max(5, int(np.sqrt(max(1, len(arr)))))))
    plt.xlabel("PI")
    plt.ylabel("Count")
    plt.title(title)
    _maybe_save(save_path)
    plt.show()

# -------- Table export --------

def export_summary_csv(summary: Dict, save_path: str) -> None:
    """
    Writes a CSV with columns:
    theta_P, Delta, tau_fast_P, tau_fast_I, passed, ext_ok, rpi, peak_sim
    Requires summary['X'] and summary['samples'] to be aligned.
    """
    X = np.array(summary["X"], dtype=float)  # columns: theta_P, Delta, tau_fast_P, tau_fast_I
    S = summary["samples"]
    assert len(X) == len(S), "summary['X'] and summary['samples'] must have same length"
    import csv
    with open(save_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta_P","Delta","tau_fast_P","tau_fast_I","passed","ext_ok","rpi","peak_sim"])
        for row, s in zip(X, S):
            w.writerow([row[0], row[1], row[2], row[3],
                        int(s.get("passed", False)),
                        int(s.get("ext_ok", True)),
                        s.get("rpi", np.nan),
                        s.get("peak_sim", np.nan)])

def _collect_curves(summary: Dict,
                    similarities: List[float],
                    selector: Callable[[Dict], bool] | None = None) -> np.ndarray:
    """
    Returns an array of shape (n, m) where n is #samples selected and
    m is #similarities. Selector is a predicate over sample dicts.
    """
    samples = summary.get("samples", [])
    curves = []
    for s in samples:
        if (selector is None) or selector(s):
            if "curve" in s and len(s["curve"]) == len(similarities):
                curves.append(np.array(s["curve"], dtype=float))
    if len(curves) == 0:
        return np.empty((0, len(similarities)), dtype=float)
    return np.vstack(curves)

def plot_average_curve(summary: Dict,
                       similarities: List[float],
                       selector: Callable[[Dict], bool] | None = None,
                       title: str = "Average curve",
                       min_samples: int = 3,
                       save_path: str | None = None) -> None:
    """
    Plot mean curve with an uncertainty band across selected samples.

    """
    curves = _collect_curves(summary, similarities, selector)
    if curves.shape[0] < min_samples:
        print(f"[plot_average_curve] Only {curves.shape[0]} curve(s) matched; need >= {min_samples}.")
        return

    mean = curves.mean(axis=0)

    lower = np.percentile(curves, 25, axis=0)
    upper = np.percentile(curves, 75, axis=0)

    sims = np.array(similarities, dtype=float)

    plt.figure()
    plt.plot(sims, mean, marker="o")
    if lower is not None and upper is not None:
        # No explicit colour specified; uses default line colour with transparency.
        plt.fill_between(sims, lower, upper, alpha=0.25, linewidth=0)
    plt.xlabel("% input overlap with A")
    ylabel = "CeA (AMY_C)"
    plt.ylabel(ylabel)
    plt.title(f"{title}  [n={curves.shape[0]}]")
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.show()