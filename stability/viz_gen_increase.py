# Visualisation helpers for the "generalization increases with age" stability test.

from __future__ import annotations
from typing import Dict, List, Tuple, Callable, Optional
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Parameters are stored in summary["X"] as columns:
# [theta_P, BA_N.g_L|RECALL, T_ext_P_default, recruitment_level_P, tau_L_slow]
DEFAULT_PARAM_NAMES = ["theta_P", "g_L_RECALL", "T_ext_P_default", "recruitment_level_P", "tau_L_slow"]

# -------------------------
# Utilities
# -------------------------

def _save(path: Optional[str]) -> None:
    if path:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        plt.savefig(path, bbox_inches="tight", dpi=200)
    # Always close the current figure to avoid memory growth on clusters
    plt.close(plt.gcf())

# -------------------------
# Outcome flags per sample
# -------------------------

def compute_outcome_flags(summary: Dict,
                          A_min_thr: float = 0.70,
                          C_max_thr: float = 0.30,
                          B0_max_thr: float = 0.50,
                          B_end_min_thr: float = 0.70,
                          B_r_min_thr: float = 0.50) -> Dict[str, np.ndarray]:
    """
    Build boolean flags per sample for each outcome and combinations.
    Uses the metrics stored in summary['samples'].
    """
    S = summary.get("samples", [])
    if not S:
        return {}

    A_ok   = np.array([s["A_min"]      >= A_min_thr          for s in S], dtype=bool)
    C_ok   = np.array([s["C_max"]      <= C_max_thr          for s in S], dtype=bool)
    B0_ok  = np.array([s["B0"]         <= B0_max_thr         for s in S], dtype=bool)
    Bn_ok  = np.array([s["B_end"]      >= B_end_min_thr      for s in S], dtype=bool)
    Br_ok  = np.array([s["B_spearman"] >= B_r_min_thr        for s in S], dtype=bool)
    B_inc  = B0_ok & Bn_ok & Br_ok

    ALL3   = A_ok & C_ok & B_inc
    NONE   = ~(A_ok | C_ok | B_inc)

    return {
        "A_high": A_ok,
        "C_low": C_ok,
        "B_increase": B_inc,
        "ALL3": ALL3,
        "NONE": NONE,
        # (optionally expose components of B)
        "B0_ok": B0_ok, "Bn_ok": Bn_ok, "Btrend_ok": Br_ok,
    }

# -------------------------
# Prevalence bars
# -------------------------

def plot_outcome_prevalence_bars(summary: Dict,
                                 param_names: List[str] = DEFAULT_PARAM_NAMES,
                                 save_path: Optional[str] = None) -> None:
    """
    Bar chart of prevalence for: A_high, C_low, B_increase, ALL3, NONE.
    """
    flags = compute_outcome_flags(summary)
    labels = ["A_high", "C_low", "B_increase", "ALL3", "NONE"]
    vals = [float(np.mean(flags[k])) for k in labels]

    plt.figure()
    plt.bar(range(len(labels)), vals)
    plt.xticks(range(len(labels)), labels, rotation=15)
    plt.ylabel("Fraction of samples")
    plt.title("Outcome prevalence across LHS")
    _save(save_path)
    plt.show()

# -------------------------
# Combination difficulty (0/1/2/3 outcomes)
# -------------------------

def plot_combo_count_bars(summary: Dict, save_path: Optional[str] = None) -> None:
    """
    Bar chart of how many outcomes (among {A_high, C_low, B_increase}) each sample satisfies.
    Also prints the exact percentages for 0..3.
    """
    flags = compute_outcome_flags(summary)
    trio = np.column_stack([flags["A_high"], flags["C_low"], flags["B_increase"]])  # (n,3)
    counts = trio.sum(axis=1)  # 0..3
    cats = [0,1,2,3]
    fracs = [float(np.mean(counts == k)) for k in cats]

    plt.figure()
    plt.bar(cats, fracs)
    plt.xticks(cats, [str(k) for k in cats])
    plt.xlabel("# outcomes satisfied")
    plt.ylabel("Fraction of samples")
    plt.title("How hard is it to satisfy multiple outcomes at once?")
    _save(save_path)
    plt.show()

    # Console summary (useful in logs)
    print("[combination prevalence] ",
          ", ".join([f"{k}-of-3: {100.0*f:.1f}%" for k, f in zip(cats, fracs)]))

# -------------------------
# 1-D parameter dependence (bin means)
# -------------------------

def plot_bin_passrate_1d(summary: Dict,
                         flag_key: str,
                         param_idx: int,
                         param_names: List[str] = DEFAULT_PARAM_NAMES,
                         bins: int = 8,
                         save_path: Optional[str] = None) -> None:
    """
    For a single outcome flag (e.g., 'B_increase'), bin the chosen parameter
    and plot pass rate per bin (mean of flag within bin).
    """
    X = np.array(summary["X"], dtype=float)  # (n, d)
    flags = compute_outcome_flags(summary)[flag_key]
    x = X[:, param_idx]

    edges = np.linspace(x.min(), x.max(), bins + 1)
    idx = np.digitize(x, edges) - 1
    rates = []
    centers = []
    for b in range(bins):
        mask = (idx == b)
        if mask.any():
            rates.append(float(np.mean(flags[mask])))
            centers.append(0.5 * (edges[b] + edges[b+1]))

    plt.figure()
    plt.plot(centers, rates, marker="o")
    plt.xlabel(param_names[param_idx])
    plt.ylabel(f"Pr({flag_key})")
    plt.title(f"{flag_key}: pass rate vs {param_names[param_idx]}")
    plt.ylim(0.0, 1.0)
    _save(save_path)
    plt.show()

# -------------------------
# 2-D parameter dependence (bin means heatmap)
# -------------------------

def plot_bin_passrate_2d(summary: Dict,
                         flag_key: str,
                         x_idx: int,
                         y_idx: int,
                         param_names: List[str] = DEFAULT_PARAM_NAMES,
                         bins: int = 8,
                         save_path: Optional[str] = None) -> None:
    """
    2-D binned pass rate heatmap for a given outcome flag.
    """
    X = np.array(summary["X"], dtype=float)
    flags = compute_outcome_flags(summary)[flag_key].astype(float)

    x = X[:, x_idx]; y = X[:, y_idx]
    H_pass, xedges, yedges = np.histogram2d(x, y, bins=bins, weights=flags)
    H_all,  _,      _      = np.histogram2d(x, y, bins=bins)

    with np.errstate(invalid="ignore", divide="ignore"):
        R = H_pass / np.maximum(H_all, 1.0)  # pass fraction per bin
    R = np.nan_to_num(R, nan=0.0)

    # imshow expects [xmin,xmax,ymin,ymax]; use transpose for correct orientation
    plt.figure()
    plt.imshow(R.T, origin="lower", aspect="auto",
               extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
    plt.xlabel(param_names[x_idx]); plt.ylabel(param_names[y_idx])
    plt.title(f"{flag_key}: binned pass fraction")
    plt.colorbar(label="Pass fraction")
    _save(save_path)
    plt.show()

# -------------------------
# Average time-courses (A/B/C) for selected samples
# -------------------------

def plot_average_profiles(summary: Dict,
                          selector: Callable[[Dict], bool],
                          title: str = "Average A/B/C profiles",
                          normalise: Optional[str] = None,
                          save_path: Optional[str] = None) -> None:
    """
    Compute mean +/- IQR bands over A/B/C curves for samples that match selector.
    normalise: None | 'by_A0' (divide by A[0]) | 'by_Aend' (divide by A[-1])
    """
    S = summary.get("samples", [])
    if not S:
        print("[plot_average_profiles] no samples.")
        return

    picks = [s for s in S if selector(s)]
    if not picks:
        print("[plot_average_profiles] no samples match selector.")
        return

    A = np.vstack([np.array(s["A_curve"], dtype=float) for s in picks])
    B = np.vstack([np.array(s["B_curve"], dtype=float) for s in picks])
    C = np.vstack([np.array(s["C_curve"], dtype=float) for s in picks])

    if normalise == "by_A0":
        denom = np.maximum(A[:, :1], 1e-8)
        A, B, C = A/denom, B/denom, C/denom
    elif normalise == "by_Aend":
        denom = np.maximum(A[:, -1:], 1e-8)
        A, B, C = A/denom, B/denom, C/denom
    elif normalise is not None:
        raise ValueError("normalise must be None|'by_A0'|'by_Aend'")

    def bands(M):
        mean = M.mean(axis=0)
        q25 = np.percentile(M, 25, axis=0)
        q75 = np.percentile(M, 75, axis=0)
        return mean, q25, q75

    Am, A25, A75 = bands(A)
    Bm, B25, B75 = bands(B)
    Cm, C25, C75 = bands(C)

    days = np.arange(A.shape[1])

    # A
    plt.figure()
    plt.plot(days, Am, marker="o", label="A")
    plt.fill_between(days, A25, A75, alpha=0.25, linewidth=0)
    plt.plot(days, Bm, marker="o", label="B")
    plt.fill_between(days, B25, B75, alpha=0.25, linewidth=0)
    plt.plot(days, Cm, marker="o", label="C")
    plt.fill_between(days, C25, C75, alpha=0.25, linewidth=0)
    plt.xlabel("Day")
    plt.ylabel("CeA (AMY_C)")
    plt.title(f"{title} [n={len(picks)}]")
    plt.legend()
    _save(save_path)
    plt.show()

# -------------------------
# Convenience wrappers for common selectors
# -------------------------

def selector_pass_all3(s: Dict) -> bool:
    # Recompute flags from stored metrics:
    return (s["A_min"] >= 0.70) and (s["C_max"] <= 0.30) and \
           (s["B0"] <= 0.50) and (s["B_end"] >= 0.70) and (s["B_spearman"] >= 0.50)

def selector_B_increase(s: Dict) -> bool:
    return (s["B0"] <= 0.50) and (s["B_end"] >= 0.70) and (s["B_spearman"] >= 0.50)

def selector_none(s: Dict) -> bool:
    return not ((s["A_min"] >= 0.70) or (s["C_max"] <= 0.30) or
                ((s["B0"] <= 0.50) and (s["B_end"] >= 0.70) and (s["B_spearman"] >= 0.50)))
