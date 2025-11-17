# sim_renewal_multicontext.py
# Compare single-context vs multi-context extinction on ABC renewal.

from __future__ import annotations
from typing import Dict, List, Tuple
from copy import deepcopy
import numpy as np
import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
import os
import gc

from model.model import AmygdalaEngrams, Phase
from utils.util import online_learning, gen_random_simple_pattern, amy_transition_phase, make_context_random_hcs

# ---------------------------
# Trial blocks
# ---------------------------

def block_acquisition(model: AmygdalaEngrams, cntx_A: dict, T: int) -> np.ndarray:
    """
    Acquisition in A with US=1.0 (match your ABC code that used 1.0).
    Logs CeA each trial (PERCEPTION).
    """
    out = np.zeros(T, dtype=float)
    for t in range(T):
        amy_transition_phase(model, Phase.PERCEPTION)
        model.update(cntx_A, 0.9)
        out[t] = float(model.AMY_C.log[model.AMY_C.current_step - 1])
    return out

def block_extinction_singleB(model: AmygdalaEngrams, cntx_B: dict, T: int) -> np.ndarray:
    """
    Extinction in a single B context, US=0.0; log CeA.
    """
    out = np.zeros(T, dtype=float)
    for t in range(T):
        amy_transition_phase(model, Phase.PERCEPTION)
        model.update(cntx_B, 0.0)
        out[t] = float(model.AMY_C.log[model.AMY_C.current_step - 1])
    return out

def block_extinction_multiB(model: AmygdalaEngrams,
                            cntx_B_list: List[dict],
                            T: int) -> np.ndarray:
    """
    Extinction across multiple B contexts in contiguous blocks (session-like), US=0.0.
    -> Split T (length of extinction phase) as evenly as possible across contexts (one pass B1..Bk).
    Returns per-trial CeA (AMY_C).
    """
    out = np.zeros(T, dtype=float)
    k = len(cntx_B_list)
    assert k >= 1, "cntx_B_list must have at least one context"

    # Build a schedule of (context_index, trials_in_this_block)
    schedule: List[Tuple[int, int]] = []

    # Distribute extinction across contexts, as even as possible
    base = T // k
    rem  = T % k
    indices = list(range(k))
    for idx in indices:
        n = base + (1 if rem > 0 else 0)
        rem -= 1 if rem > 0 else 0
        if n > 0:
            schedule.append((idx, n))

    # Run extinction according to the schedule
    t = 0
    current_ctx = None
    for idx, ntrials in schedule:
        Bi = cntx_B_list[idx]
        for _ in range(ntrials):
            amy_transition_phase(model, Phase.PERCEPTION)
            model.update(Bi, 0.0)
            out[t] = float(model.AMY_C.log[model.AMY_C.current_step - 1])
            if Bi is not current_ctx:
                current_ctx = Bi
                print(f"  Switching to context B{idx+1} at trial {t+1} with CeA={out[t]:.3f}. Previous CeA={out[t-1]:.3f}" if t > 0 else f"  Starting context B{idx+1} at trial {t+1} with CeA={out[t]:.3f}.")
            t += 1
            if t >= T:
                break

    return out

def block_renewal_C(model: AmygdalaEngrams, cntx_C: dict, T: int) -> np.ndarray:
    """
    Renewal probe in C, US=0.0; log CeA (match ABC).
    """
    out = np.zeros(T, dtype=float)
    for t in range(T):
        amy_transition_phase(model, Phase.PERCEPTION)
        model.update(cntx_C, 0.0)
        out[t] = float(model.AMY_C.log[model.AMY_C.current_step - 1])
    return out

# ---------------------------
# One-run protocol for both conditions
# ---------------------------

def run_compare_single_vs_multi(
    seed: int,
    overlap_AC: float = 0.8,                # A vs C (FIXED)
    overlap_AB_single: float | None = None, # A vs B (single-B); if None, use overlap_AC
    overlap_AB_multi: float | None = None,  # A vs Bi (multi-B); if None, use overlap_AB_single
    n_B_multi: int = 3,
    n_acq: int = 20,
    n_ext: int = 100,
    n_renew: int = 100
) -> Dict[str, np.ndarray]:
    """
    Pretrain once, build A. Build B_single with overlap_AB_single, C with overlap_AC,
    and B_multi with overlap_AB_multi (defaulting to overlap_AB_single).
    Acquisition once, then clone for single vs multi extinction, then renewal in C.
    """
    # ---- Pretrain base model
    np.random.seed(int(seed))
    base = AmygdalaEngrams()
    online_learning(base, 2000)

    # ---- Build contexts
    cntx_A = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)

    if overlap_AB_single is None:
        overlap_AB_single = overlap_AC
    if overlap_AB_multi is None:
        overlap_AB_multi = overlap_AB_single

    cntx_B_single = make_context_random_hcs(base, cntx_A, overlap_AB_single)  # A–B (single)
    cntx_C        = make_context_random_hcs(base, cntx_A, overlap_AC)         # A–C (fixed)
    cntx_B_multi  = [make_context_random_hcs(base, cntx_A, overlap_AB_multi)  # A–Bi (multi)
                     for _ in range(n_B_multi)]

    # ---- Acquisition ONCE; then clone for fair comparison
    from copy import deepcopy
    model_acq = deepcopy(base)
    acq = block_acquisition(model_acq, cntx_A, n_acq)

    model_single = deepcopy(model_acq)
    model_multi  = deepcopy(model_acq)

    # ---- Extinction
    ext_single = block_extinction_singleB(model_single, cntx_B_single, n_ext)
    ext_multi  = block_extinction_multiB(model_multi,  cntx_B_multi,  T=n_ext)

    # ---- Renewal (in fixed C)
    ren_single = block_renewal_C(model_single, cntx_C, n_renew)
    ren_multi  = block_renewal_C(model_multi,  cntx_C, n_renew)

    series_single = np.concatenate([acq, ext_single, ren_single], axis=0)
    series_multi  = np.concatenate([acq, ext_multi,  ren_multi],  axis=0)

    return {
        "single_full": series_single,
        "multi_full":  series_multi,
        "acq": acq,
        "ext_single": ext_single,
        "ext_multi":  ext_multi,
        "ren_single": ren_single,
        "ren_multi":  ren_multi,
        "overlap_AC": overlap_AC,
        "overlap_AB_single": overlap_AB_single,
        "overlap_AB_multi":  overlap_AB_multi,
        "n_B_multi": n_B_multi
    }


# ---------------------------
# Compare single- vs multi-context extinction across multiple runs
# ---------------------------

def compare_across_runs(
    num_runs: int = 2,
    seed0: int = 0,
    overlap_AC: float = 0.8,                 # FIXED A–C
    overlap_AB_single: float | None = None,  # A–B for single-B
    overlap_AB_multi: float | None = None,   # A–Bi for multi-B
    n_B_multi: int = 3,
    n_acq: int = 20,
    n_ext: int = 100,
    n_renew: int = 100
) -> Dict[str, np.ndarray]:
    single_mat, multi_mat = [], []
    renC_single, renC_multi = [], []

    for r in range(num_runs):
        out = run_compare_single_vs_multi(
            seed=seed0 + r,
            overlap_AC=overlap_AC,
            overlap_AB_single=overlap_AB_single,
            overlap_AB_multi=overlap_AB_multi,
            n_B_multi=n_B_multi, n_acq=n_acq, n_ext=n_ext, n_renew=n_renew
        )
        single_mat.append(out["single_full"])
        multi_mat.append(out["multi_full"])
        renC_single.append(out["ren_single"][0])
        renC_multi.append(out["ren_multi"][0])

        print(f"Run {r+1}/{num_runs} done.")
        print(f"  Overlaps: A–C={out['overlap_AC']:.2f}, A–B(single)={out['overlap_AB_single']:.2f}, A–B(multi)={out['overlap_AB_multi']:.2f}")
        print(f"  Renewal in C: single-B={renC_single[-1]:.3f}, multi-B={renC_multi[-1]:.3f}")
        """plt.figure(figsize=(10, 3))
        plt.plot(out["single_full"], label="Single-B")
        plt.plot(out["multi_full"],  label="Multi-B")  
        plt.fill_between(np.arange(n_acq), -0.01, -0.06, alpha=0.8, label='A', color='lightblue')   
        plt.fill_between(np.arange(n_acq-1, n_acq+n_ext), -0.01, -0.06, alpha=0.8, label='B', color='lightcoral')
        plt.fill_between(np.arange(n_acq+n_ext-1, n_acq+n_ext+n_renew), -0.01, -0.06, alpha=0.8, label='C', color='lightgreen')
        plt.ylim(-0.06, 1.01); plt.xlabel("Trial"); plt.ylabel("CeA activity"); plt.legend(); plt.tight_layout(); plt.show()
        plt.show()"""

    single_mat = np.vstack(single_mat); multi_mat = np.vstack(multi_mat)
    avg_single = single_mat.mean(axis=0); std_single = single_mat.std(axis=0)
    avg_multi  = multi_mat.mean(axis=0);  std_multi  = multi_mat.std(axis=0)

    T = n_acq + n_ext + n_renew

    # --- Plot single-B
    plt.figure(figsize=(10, 3))
    plt.title(f"Single-B: Overlap(A,B)={overlap_AB_single if overlap_AB_single is not None else overlap_AC:.2f}, Overlap(A,C)={overlap_AC:.2f}")
    plt.plot(avg_single); plt.fill_between(np.arange(T), avg_single - std_single, avg_single + std_single, alpha=0.25)
    plt.fill_between(np.arange(n_acq), -0.01, -0.06, alpha=0.8, label='A', color='lightblue')
    plt.fill_between(np.arange(n_acq-1, n_acq+n_ext), -0.01, -0.06, alpha=0.8, label='B', color='lightcoral')
    plt.fill_between(np.arange(n_acq+n_ext-1, T), -0.01, -0.06, alpha=0.8, label='C', color='lightgreen')
    plt.ylim(-0.06, 1.01); plt.xlabel("Trial"); plt.ylabel("CeA activity"); plt.legend(); plt.tight_layout(); plt.savefig("./single_B.png"); plt.show()

    # --- Plot multi-B
    ob = overlap_AB_multi if overlap_AB_multi is not None else (overlap_AB_single if overlap_AB_single is not None else overlap_AC)
    plt.figure(figsize=(10, 3))
    plt.title(f"Multi-B: Overlap(A,Bi)={ob:.2f}, Overlap(A,C)={overlap_AC:.2f} (k={n_B_multi})")
    plt.plot(avg_multi); plt.fill_between(np.arange(T), avg_multi - std_multi, avg_multi + std_multi, alpha=0.25)
    plt.fill_between(np.arange(n_acq), -0.01, -0.06, alpha=0.8, label='A', color='lightblue')
    plt.fill_between(np.arange(n_acq-1, n_acq+n_ext), -0.01, -0.06, alpha=0.8, label='B1..Bk', color='lightcoral')
    plt.fill_between(np.arange(n_acq+n_ext-1, T), -0.01, -0.06, alpha=0.8, label='C', color='lightgreen')
    plt.axvline(x=n_acq + n_ext/4 - 1, color='black', linestyle=':', alpha=0.5)
    plt.axvline(x=n_acq + 2*n_ext/4 - 1, color='black', linestyle=':', alpha=0.5)
    plt.axvline(x=n_acq + 3*n_ext/4 - 1, color='black', linestyle=':', alpha=0.5)
    plt.axvline(x=n_acq + n_ext - 1, color='black', linestyle=':', alpha=0.5)
    plt.ylim(-0.06, 1.01); plt.xlabel("Trial"); plt.ylabel("CeA activity"); plt.legend(); plt.tight_layout(); plt.savefig("./multi_B.png"); plt.show()

    # --- Renewal comparison in C (paired)
    renC_single = np.array(renC_single, float); renC_multi = np.array(renC_multi, float)
    from scipy import stats
    t_stat, p_val = stats.ttest_rel(renC_multi, renC_single)
    print(f"Paired t-test renewal in C (multi vs single): t={t_stat:.3f}, p={p_val:.3f}")

    plt.figure(figsize=(5, 4))
    x = np.arange(num_runs)
    plt.plot(x, renC_single, marker="o", label="Single-B")
    plt.plot(x, renC_multi,  marker="o", label=f"Multi-B (k={n_B_multi})")
    for i in range(num_runs):
        plt.plot([i,i], [renC_single[i], renC_multi[i]], alpha=0.7)
    plt.ylabel("Mean CeA in C (renewal window)"); plt.xlabel("Run")
    plt.title("Renewal in C: single vs multi-context extinction"); plt.legend(); plt.tight_layout(); plt.show()

    diff = renC_multi - renC_single
    print(f"[Renewal in C] mean_single={renC_single.mean():.3f} ± {renC_single.std(ddof=1):.3f}")
    print(f"[Renewal in C] mean_multi ={renC_multi.mean():.3f} ± {renC_multi.std(ddof=1):.3f}")
    print(f"Difference (multi - single): mean={diff.mean():.3f}, median={np.median(diff):.3f}")

    return {
        "avg_single_full": avg_single, "std_single_full": std_single,
        "avg_multi_full":  avg_multi,  "std_multi_full":  std_multi,
        "renC_single": renC_single, "renC_multi": renC_multi,
        "diff_multi_minus_single": diff
    }


# ---------------------------
# sweep overlap to explore "best similarity"
# ---------------------------

def run_multi_only(
    seed: int,
    overlap_AB_multi: float,
    overlap_AC: float,
    *,
    n_B_multi: int = 3,
    n_acq: int = 20,
    n_ext: int = 100,
    n_renew: int = 100,
) -> float:
    """
    Multi-B only: pretrain, make A; build B1..Bk at overlap_AB_multi and C at overlap_AC;
    run acquisition once; run multi-context extinction; probe renewal in C.
    Returns CeA at the FIRST renewal step in C.
    """
    np.random.seed(int(seed))
    base = AmygdalaEngrams()
    online_learning(base, 2000)

    # contexts
    cntx_A = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
    cntx_C = make_context_random_hcs(base, cntx_A, overlap_AC)
    cntx_B_multi = [make_context_random_hcs(base, cntx_A, overlap_AB_multi) for _ in range(n_B_multi)]

    # acquisition once, then clone for multi only
    model_acq = deepcopy(base)
    _ = block_acquisition(model_acq, cntx_A, n_acq)

    model_multi = deepcopy(model_acq)
    _ = block_extinction_multiB(model_multi, cntx_B_multi, T=n_ext)

    ren_multi = block_renewal_C(model_multi, cntx_C, n_renew)

    del model_acq
    del base
    del model_multi
    gc.collect()
    return float(ren_multi[0])  # first renewal step only


def sweep_multi_first_renewal_lines(
    overlaps_AB: List[float],
    overlaps_AC: List[float],
    *,
    num_runs: int = 6,
    seed0: int = 0,
    n_B_multi: int = 3,
    n_acq: int = 20,
    n_ext: int = 100,
    n_renew: int = 100,
) -> Dict[str, np.ndarray]:
    """
    2-D sweep (A–B similarities on x; multiple fixed A–C lines).
    Returns mean ± SEM of first-step renewal CeA in C, for MULTI-B ONLY.
    """
    overlaps_AB = np.asarray(overlaps_AB, dtype=float)
    overlaps_AC = np.asarray(overlaps_AC, dtype=float)
    m, l = overlaps_AB.size, overlaps_AC.size

    mean = np.zeros((l, m), dtype=float)
    sem  = np.zeros((l, m), dtype=float)

    for i, ac in enumerate(overlaps_AC):
        for j, ab in enumerate(overlaps_AB):
            vals = []
            for r in range(num_runs):
                print(f"Sweep Multi First Renewal: A–C={ac:.2f}, A–B={ab:.2f}, Run {r+1}/{num_runs}")
                v = run_multi_only(seed=seed0 + r,
                                   overlap_AB_multi=ab,
                                   overlap_AC=ac,
                                   n_B_multi=n_B_multi,
                                   n_acq=n_acq, n_ext=n_ext, n_renew=n_renew)
                vals.append(v)
                print(f"  First renewal CeA in C: {v:.3f}")
            arr = np.asarray(vals, dtype=float)
            mean[i, j] = arr.mean()
            sem[i, j]  = (arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0

    return {
        "overlaps_AB": overlaps_AB,
        "overlaps_AC": overlaps_AC,
        "multi_mean": mean,
        "multi_sem": sem,
    }


def plot_multi_first_renewal_lines(grid: Dict[str, np.ndarray],
                                   title: str = "First-step renewal in C vs A–B similarity (Multi-B)",
                                   save_path: str | None = None) -> None:
    """
    One figure; one line per fixed A–C similarity; shaded SEM bands.
    """
    x  = grid["overlaps_AB"]
    ac = grid["overlaps_AC"]
    Y  = grid["multi_mean"]
    E  = grid["multi_sem"]

    plt.figure(figsize=(9, 5))
    for i, val in enumerate(ac):
        y, e = Y[i], E[i]
        plt.plot(x, y, marker="o", label=f"A–C={val:.2f}")
        plt.fill_between(x, y - e, y + e, alpha=0.25, linewidth=0)
    plt.xlabel("Overlap(A, B_i)   (A–B similarity)")
    plt.ylabel("CeA at first renewal step (C)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=200)

    # write x, y, e to a txt file alongside the figure
    data_path = os.path.splitext(save_path)[0] + "_data.txt"
    with open(data_path, "w") as f:
        f.write("A-B_overlap\t" + "\t".join([f"A-C_{val:.2f}_mean\tA-C_{val:.2f}_sem" for val in ac]) + "\n")
        for j in range(len(x)):
            f.write(f"{x[j]:.4f}\t" + "\t".join([f"{Y[i,j]:.4f}\t{E[i,j]:.4f}" for i in range(len(ac))]) + "\n")
    plt.show()




if __name__ == "__main__":
    # Direct comparison at fixed A–C = 0.80, A–B = 0.80
    #compare_across_runs(num_runs=20, seed0=0,
    #                    overlap_AC=0.80,
    #                    overlap_AB_single=0.80,
    #                    overlap_AB_multi=0.80,
    #                    n_B_multi=4, n_acq=20, n_ext=200, n_renew=50)

    overlaps_AB = np.linspace(0.5, 1.0, 11) 
    overlaps_AC = [0.6, 0.7, 0.8, 0.9, 0.95] 
    grid = sweep_multi_first_renewal_lines(
        overlaps_AB, overlaps_AC,
        num_runs=20, seed0=2400,
        n_B_multi=4, n_acq=20, n_ext=200, n_renew=50
    )
    plot_multi_first_renewal_lines(grid,
                                   save_path="figs_multib/first_renewal_lines.png")
