# Sleep duration × homeostasis manipulations:
#   - outcome 1: sum of BA_N->BA_P weights after the 7-day period
#   - outcome 2: CeA at the end of post-period acquisition in A

from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
import gc

from model.model import AmygdalaEngrams
from model.phase import Phase
from utils.util import online_learning, gen_random_simple_pattern, amy_transition_phase, recall_metric

# ---------------------------
# Small utilities
# ---------------------------

def _apply_homeostasis_params(model: AmygdalaEngrams,
                              maintenance_rate: Optional[float] = None,
                              T_ext_P_default: Optional[float] = None) -> None:
    """Patch homeostasis-related parameters if present on the model."""
    if maintenance_rate is not None:
        # Runtime attribute
        try:
            model.maintenance_rate = float(maintenance_rate)
        except Exception:
            pass

    if T_ext_P_default is not None:
        try:
            model.T_ext_P_default = float(T_ext_P_default)
            model.T_ext_P = float(T_ext_P_default)  
        except Exception:
            pass

def _sum_ban_to_bap(model: AmygdalaEngrams) -> float:
    try:
        return float(np.sum(model.BA_P.feedback_connections['BA_N'].W))
    except Exception:
        return float('nan')

# ---------------------------
# One-run core protocol
# ---------------------------

def _one_run_sleep_panel(
    seed: int,
    sleep_omitted_fracs: np.ndarray,
    *,
    sleep_len: int = 165,
    num_days: int = 7,
    contexts_per_day: int = 3,
    random_cntx_len: int = 20,
    # post-period short acquisition in A
    A_post_trials: int = 5, A_post_us: float = 0.75,
    # variants to test
    variants: List[Dict[str, Optional[float]]],
) -> Dict[str, np.ndarray]:
    """
    For a single random seed, generate contexts & US schedules once,
    then run each parameter variant and each sleep omission fraction
    starting from the same post-T-acquisition state.
    Returns dict of arrays shaped (n_variants, n_fracs).
    """
    nV = len(variants)
    nF = len(sleep_omitted_fracs)

    # --- Context & US schedules, tied to the seed (for fairness across variants)
    np.random.seed(int(seed))
    rng_ctx = np.random.default_rng(int(seed) + 1)

    dummy = AmygdalaEngrams()  # to get N and num_hcs
    cntx_A = gen_random_simple_pattern(dummy.SENSORY_CORTEX.N, dummy.SENSORY_CORTEX.num_hcs)

    # Daily random contexts and US draws
    cntx_dict = {}
    us_dict = {}
    for day in range(num_days):
        cntx_dict[day] = {}
        us_dict[day] = {}
        for j in range(contexts_per_day):
            cntx = gen_random_simple_pattern(dummy.SENSORY_CORTEX.N, dummy.SENSORY_CORTEX.num_hcs)
            us = 0.9 * rng_ctx.beta(1.5, 4)
            cntx_dict[day][j] = cntx
            us_dict[day][j] = float(us)

    # Output arrays
    sumW      = np.zeros((nV, nF), dtype=float)
    A_end     = np.zeros((nV, nF), dtype=float)

    # --- Loop parameter variants
    for iv, var in enumerate(variants):
        # Base model + online pretraining once per variant
        np.random.seed(int(seed))
        base = AmygdalaEngrams()
        online_learning(base, 2000)
        _apply_homeostasis_params(base,
                                  maintenance_rate=var.get('maintenance_rate', None),
                                  T_ext_P_default=var.get('T_ext_P_default', None))

        # For each sleep fraction, start from the same state
        for jf, frac in enumerate(sleep_omitted_fracs):
            num_sleep_steps = int(sleep_len * (1.0 - float(frac)))
            model = deepcopy(base)

            # 7-day period: random contexts, then truncated sleep
            for day in range(num_days):

                amy_transition_phase(model, Phase.PERCEPTION)
                for j in range(contexts_per_day):
                    cntx = cntx_dict[day][j]
                    us   = us_dict[day][j]
                    for _ in range(random_cntx_len):
                        model.update(cntx, us)
                amy_transition_phase(model, Phase.SLEEP)
                for _ in range(num_sleep_steps):
                    model.update()

            # Measure outcomes
            # post-period acquisition in A
            amy_transition_phase(model, Phase.PERCEPTION)
            for _ in range(int(A_post_trials)):
                model.update(cntx_A, float(A_post_us))
            A_end[iv, jf] = float(model.AMY_C.log[model.AMY_C.current_step - 1])

            # sum W(BA_N->BA_P)
            sumW[iv, jf] = _sum_ban_to_bap(model)

            print(f"Run var {iv+1}/{nV} '{var.get('name', '')}', frac {jf+1}/{nF} ({float(frac):.2f}): "
                  f"ΣW={sumW[iv,jf]:.3f}, A_end={A_end[iv,jf]:.3f}")

            del model
            gc.collect()

    return {"sumW": sumW, "A_end": A_end}

# ---------------------------
# Public driver
# ---------------------------

DEFAULT_VARIANTS: List[Dict[str, Optional[float]]] = [
    {"name": "baseline",                "maintenance_rate": None,   "T_ext_P_default": None},
   #{"name": "homeo ×5 (0.05)",        "maintenance_rate": 0.05,   "T_ext_P_default": None},
   #{"name": "homeo ÷5 (0.002)",       "maintenance_rate": 0.002,  "T_ext_P_default": None},
   #{"name": "T_ext^P ↓ (0.10)",         "maintenance_rate": None,   "T_ext_P_default": 0.10},
   # {"name": "homeo ×2 + prune ↓",     "maintenance_rate": 0.02,   "T_ext_P_default": 0.10},
   # {"name": "homeo ÷5 + prune ↓",     "maintenance_rate": 0.002,  "T_ext_P_default": 0.10},
]

def run_sleep_homeostasis_sweep(
    sleep_omitted_fracs: np.ndarray = np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
    *,
    num_runs: int = 6,
    seed0: int = 0,
    variants: Optional[List[Dict[str, Optional[float]]]] = None,
    sleep_len: int = 165,
    num_days: int = 7,
    contexts_per_day: int = 3,
    random_cntx_len: int = 20,
    A_post_trials: int = 5,
    A_post_us: float = 0.75,
) -> Dict[str, np.ndarray]:
    """
    Average the two outcomes across runs; return means and SEMs.
    """
    if variants is None:
        variants = DEFAULT_VARIANTS

    nV = len(variants)
    nF = len(sleep_omitted_fracs)

    acc_sumW     = np.zeros((num_runs, nV, nF), dtype=float)
    acc_A_end    = np.zeros((num_runs, nV, nF), dtype=float)
    for r in range(num_runs):
        out = _one_run_sleep_panel(
            seed=seed0 + r,
            sleep_omitted_fracs=sleep_omitted_fracs,
            sleep_len=sleep_len,
            num_days=num_days,
            contexts_per_day=contexts_per_day,
            random_cntx_len=random_cntx_len,
            A_post_trials=A_post_trials, A_post_us=A_post_us,
            variants=variants,
        )
        acc_sumW[r]     = out["sumW"]
        acc_A_end[r]    = out["A_end"]

    def _mean_sem(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = x.mean(axis=0)
        s = x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])
        return m, s

    mean_sumW,     sem_sumW     = _mean_sem(acc_sumW)
    mean_A_end,    sem_A_end    = _mean_sem(acc_A_end)

    return {
        "sleep_fracs": sleep_omitted_fracs,
        "variant_names": [v.get("name", f"variant_{i}") for i, v in enumerate(variants)],
        # means & SEMs: shape (n_variants, n_fracs)
        "sumW_mean": mean_sumW,     "sumW_sem": sem_sumW,
        "Aend_mean": mean_A_end,    "Aend_sem": sem_A_end,
        # full per-run arrays in case you want stats later
        "sumW_runs": acc_sumW, "Aend_runs": acc_A_end,
    }

# ---------------------------
# Plotting
# ---------------------------

def _plot_lines_with_sem(x: np.ndarray, Y: np.ndarray, E: np.ndarray, labels: List[str],
                         title: str, ylabel: str, ymin: Optional[float] = None, ymax: Optional[float] = None, save_path: Optional[str] = None) -> None:

    plt.figure(figsize=(5, 5))
    for i in range(Y.shape[0]):
        plt.plot(x, Y[i], marker="o", label=labels[i])
        plt.fill_between(x, Y[i] - E[i], Y[i] + E[i], alpha=0.25)
    plt.title(title)
    plt.xlabel("Fraction of sleep omitted", fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.ylim(bottom=ymin, top=ymax)
    plt.legend()
    plt.tight_layout()

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=200)

        data_path = os.path.splitext(save_path)[0] + "_data.txt" 
        with open(data_path, "w") as f:
            f.write("sleep_omitted_frac\t" + "\t".join([f"{label}_mean\t{label}_sem" for label in labels]) + "\n")
            for j in range(len(x)):
                f.write(f"{x[j]:.4f}\t" + "\t".join([f"{Y[i,j]:.6f}\t{E[i,j]:.6f}" for i in range(Y.shape[0])]) + "\n")

    plt.show()

def plot_sleep_homeostasis_panels(summary: Dict[str, np.ndarray], save_path: Optional[str] = None) -> None:
    x = summary["sleep_fracs"]
    labels = summary["variant_names"]
    _plot_lines_with_sem(x, summary["sumW_mean"], summary["sumW_sem"],
                         labels, title="Σ W(BA_N→BA_P) vs sleep omission",
                         ylabel="Sum of BA_N→BA_P synapses", save_path=save_path + "_sumW.png" if save_path else None)
    _plot_lines_with_sem(x, summary["Aend_mean"], summary["Aend_sem"],
                         labels, title="Fear in A at end of acquisition",
                         ylabel="CeA (end of 5 trials, US=0.6)", ymin=0.15, ymax=0.65, save_path=save_path + "_Aend.png" if save_path else None)


if __name__ == "__main__":
    summary = run_sleep_homeostasis_sweep(
        sleep_omitted_fracs=np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        num_runs=30, seed0=1000,
        variants=DEFAULT_VARIANTS,
        sleep_len=165,
        num_days=7, contexts_per_day=5, random_cntx_len=20,
        A_post_trials=3,  A_post_us=0.6,
    )
    plot_sleep_homeostasis_panels(summary, save_path="figs_sleep/sleep_homeostasis")