# Robustness of the relative shape of the BA_P and BA_I generalization gradients.
from typing import Dict, List, Tuple, Iterable
import numpy as np
from collections import deque
from copy import deepcopy
from dataclasses import dataclass

from model.model import Phase, AmygdalaEngrams
from utils.util import amy_transition_phase, online_learning, gen_random_simple_pattern

import gc
import os

from stability.stability_common import (
    prcc, latin_hypercube
)

SIM_ORDER = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

# ---------- Helpers specific to this test ----------
def _last_amy_c(model) -> float:
    try:
        return float(model.AMY_C.log[model.AMY_C.current_step - 1])
    except Exception:
        return float(model.AMY_C.output)

def probe_generalisation(model, contexts_by_s: Dict[float, dict], cntx_A: dict) -> Dict[float, float]:
    """Probe one step in each context (RECALL) after training, and also A (s=1.0)."""
    out = {}
    amy_transition_phase(model, Phase.RECALL)
    for s, con in contexts_by_s.items():
        model.update(con)
        out[float(s)] = _last_amy_c(model)
    model.update(cntx_A)
    out[1.0] = _last_amy_c(model)
    return dict(sorted(out.items(), key=lambda kv: kv[0]))

def sample_param_sets(n: int,
                      rng: np.random.Generator,
                      theta_p_range=(2.75, 3.5), 
                      delta_range=(0.25, 0.75),
                      log_tau_p=(np.log10(500), np.log10(1500)),
                      log_tau_i=(np.log10(1500), np.log10(3000))) -> List[Tuple[float, float, float, float]]:
    U = latin_hypercube(n, 4, rng)
    tp  = theta_p_range[0] + U[:,0]*(theta_p_range[1]-theta_p_range[0])
    dlt = delta_range[0]   + U[:,1]*(delta_range[1]-delta_range[0])
    tpp = 10 ** (log_tau_p[0] + U[:,2]*(log_tau_p[1]-log_tau_p[0]))
    tpi = 10 ** (log_tau_i[0] + U[:,3]*(log_tau_i[1]-log_tau_i[0]))
    ti  = tp + dlt
    return list(zip(tp, ti, tpp, tpi))

def run_protocol_acq_ext(model,
                         cntx_A: dict,
                         num_acq: int,
                         num_ext: int,
                         early_stop_eps: float | None = None,
                         early_stop_patience: int = 30,
                         tail_window: int = 10) -> Tuple[float, float, int]:
    """
    Run acquisition then extinction in A. Return (acq_tail_mean, ext_tail_mean, ext_trials_run).
    """
    # Acquisition
    acq_tail = deque(maxlen=int(tail_window))
    for _ in range(int(num_acq)):
        amy_transition_phase(model, Phase.PERCEPTION); model.update(cntx_A, 1.0)
        amy_transition_phase(model, Phase.RECALL);     model.update(cntx_A)
        acq_tail.append(_last_amy_c(model))
    acq_tail_mean = float(np.mean(acq_tail)) if len(acq_tail) else float(_last_amy_c(model))

    # Extinction (with optional early stop)
    ext_tail = deque(maxlen=int(tail_window))
    below = 0
    ran = 0
    for t in range(int(num_ext)):
        amy_transition_phase(model, Phase.PERCEPTION); model.update(cntx_A, 0.0)
        amy_transition_phase(model, Phase.RECALL);     model.update(cntx_A)
        val = _last_amy_c(model)
        ext_tail.append(val)
        ran = t + 1
        if early_stop_eps is not None:
            if val < early_stop_eps: below += 1
            else: below = 0
            if below >= int(early_stop_patience):
                break

    ext_tail_mean = float(np.mean(ext_tail)) if len(ext_tail) else float(_last_amy_c(model))
    return acq_tail_mean, ext_tail_mean, ran

def evaluate_extinction(acq_tail: float,
                        ext_tail: float,
                        rel_drop_min: float = 0.50,
                        abs_tail_max: float = 0.10) -> Dict[str, float | bool]:
    """Decide if extinction 'succeeded' (feasible regime) and return diagnostics."""
    drop_abs = float(acq_tail - ext_tail)
    drop_rel = float(drop_abs / (acq_tail + 1e-8))
    ext_ok = bool((drop_rel >= rel_drop_min) or (ext_tail <= abs_tail_max))
    return dict(ext_ok=ext_ok, ext_drop_abs=drop_abs, ext_drop_rel=drop_rel,
                acq_tail=acq_tail, ext_tail=ext_tail)

# ---------- Acceptance test (moderate-similarity peak) ----------
def evaluate_generalisation_curve(ceA_by_sim: Dict[float, float]) -> dict:
    sims = np.array(SIM_ORDER, dtype=float)
    vals = np.array([ceA_by_sim[s] for s in SIM_ORDER], dtype=float)
    peak_idx = int(np.argmax(vals)); peak_sim = float(sims[peak_idx])
    interior = (peak_idx not in (0, len(sims)-1)) and (0.33 <= peak_sim <= 0.975)
    print("Peak at sim =", peak_sim, "index", peak_idx, "interior?", interior, "val =", vals[peak_idx])

    def _rank(x):
        o = np.argsort(x); r = np.empty_like(o, dtype=float); r[o] = np.arange(1, len(x)+1); return r
    def _spearman(a, b):
        ra, rb = _rank(a), _rank(b); return float(np.corrcoef(ra, rb)[0, 1])

    left_ok  = (peak_idx >= 2 and _spearman(sims[:peak_idx+1], vals[:peak_idx+1]) >  0.4)
    print("Left ok:", left_ok, "with peak idx", peak_idx, "and spearman", _spearman(sims[:peak_idx+1], vals[:peak_idx+1]))
    right_ok = (peak_idx <= len(sims)-1 and _spearman(sims[peak_idx:],   vals[peak_idx:])   < -0.4)
    print("Right ok:", right_ok, "with peak idx", peak_idx, "and spearman", _spearman(sims[peak_idx:], vals[peak_idx:]))

    dyn = float(np.max(vals) - np.min(vals) + 1e-8)
    pi = float((vals[peak_idx] - max(vals[0], vals[-1])) / dyn)
    pi_ok = (pi >= 0.25)
    print("PI:", pi, "OK?", pi_ok)

    return {"passed": bool(interior and left_ok and right_ok and pi_ok),
            "peak_sim": peak_sim, "pi": pi, "curve": [float(v) for v in vals],
            "peak_at_endpoint": bool(peak_idx in (0, len(sims)-1))}

# ---------- Build a "world": structure + contexts ----------
@dataclass
class World:
    base_model: AmygdalaEngrams   # pretrained; clone before use
    cntx_A: dict
    contexts_by_s: Dict[float, dict]

def apply_ba_params(model: AmygdalaEngrams,
                    theta_p: float,
                    theta_i: float,
                    tau_fb_fast_p: float,
                    tau_fb_fast_i: float) -> None:
    for ph in (Phase.PERCEPTION, Phase.RECALL):
        model.default_parameters[ph]['BA_P']['firing_threshold'] = float(theta_p)
        model.default_parameters[ph]['BA_I']['firing_threshold'] = float(theta_i)
    model.BA_P.firing_threshold = float(theta_p)
    model.BA_I.firing_threshold = float(theta_i)
    model.default_parameters[Phase.PERCEPTION]['FB']['BA_P']['BA_N']['tau_fb_fast'] = float(tau_fb_fast_p)
    model.default_parameters[Phase.PERCEPTION]['FB']['BA_I']['BA_N']['tau_fb_fast'] = float(tau_fb_fast_i)
    model.BA_P.feedback_connections['BA_N'].tau_fb_fast = float(tau_fb_fast_p)
    model.BA_I.feedback_connections['BA_N'].tau_fb_fast = float(tau_fb_fast_i)

def make_similarity_contexts(model: AmygdalaEngrams,
                             cntx_A: dict,
                             similarities: Iterable[float]) -> Dict[float, dict]:
    out = {}
    for s in similarities:
        diff = 1.0 - float(s)
        hcs_to_change = int(model.SENSORY_CORTEX.num_hcs * diff)
        units_to_change = hcs_to_change * model.SENSORY_CORTEX.units_per_hc
        cntx_B = cntx_A.copy()
        cntx_B_diff = gen_random_simple_pattern(units_to_change, hcs_to_change)
        for j in range(units_to_change):
            cntx_B[j] = cntx_B_diff[j]
        out[float(s)] = cntx_B
    return out

def init_world(structure_seed: int,
               theta_p: float, theta_i: float,
               tau_fb_fast_p: float, tau_fb_fast_i: float,
               online_steps: int = 2000,
               similarities: Iterable[float] = SIM_ORDER[:-1]) -> World:
    np.random.seed(int(structure_seed))
    model = AmygdalaEngrams()
    apply_ba_params(model, theta_p, theta_i, tau_fb_fast_p, tau_fb_fast_i)
    online_learning(model, int(online_steps))
    cntx_A = gen_random_simple_pattern(model.SENSORY_CORTEX.N, model.SENSORY_CORTEX.num_hcs)
    contexts = make_similarity_contexts(model, cntx_A, similarities)
    return World(base_model=model, cntx_A=cntx_A, contexts_by_s=contexts)

# ---------- One parameter setting across multiple seeds ----------
def run_setting_with_replicates(theta_p: float, theta_i: float,
                                tau_fast_p: float, tau_fast_i: float,
                                structure_seed: int,
                                noise_seeds: List[int],
                                num_acq: int = 20,
                                num_ext: int = 350,
                                early_stop_eps: float | None = None,
                                tail_window: int = 10) -> dict:
    """
    For a given parameter set:
      1) Build a 'world' (pretrain once; contexts fixed) with structure_seed.
      2) For each noise seed: clone model, run protocol, collect acq/ext tails and final generalisation curve.
      3) Aggregate over seeds (mean curve and mean tails), evaluate extinction feasibility and the acceptance test.
    """
    world = init_world(structure_seed, theta_p, theta_i, tau_fast_p, tau_fast_i,
                       online_steps=2000, similarities=SIM_ORDER[:-1])

    curves = []
    acq_tails, ext_tails = [], []

    for sd in noise_seeds:
        np.random.seed(int(sd))
        model = deepcopy(world.base_model)

        # Run acquisition + extinction
        acq_tail, ext_tail, _ = run_protocol_acq_ext(model, world.cntx_A, num_acq, num_ext,
                                                     early_stop_eps=early_stop_eps, early_stop_patience=30,
                                                     tail_window=tail_window)
        acq_tails.append(acq_tail); ext_tails.append(ext_tail)

        # Probe generalisation
        ceA_by_sim = probe_generalisation(model, world.contexts_by_s, world.cntx_A)
        curves.append(np.array([ceA_by_sim[s] for s in SIM_ORDER], dtype=float))

        # Free the clone ASAP
        del model
        gc.collect()

    mean_curve = np.mean(np.vstack(curves), axis=0)
    ceA_mean = {s: v for s, v in zip(SIM_ORDER, mean_curve)}
    gen = evaluate_generalisation_curve(ceA_mean)

    acq_tail_mean = float(np.mean(acq_tails))
    ext_tail_mean = float(np.mean(ext_tails))
    ext = evaluate_extinction(acq_tail_mean, ext_tail_mean,
                              rel_drop_min=0.50, abs_tail_max=0.10)

    # Free large lists and world before returning
    del curves, acq_tails, ext_tails, world
    gc.collect()

    return dict(**gen, **ext)


# ---------- LHS driver ----------
def run_lhs_stability(n_samples: int = 30,
                      structure_seed: int = 12345,
                      noise_seeds: List[int] = [0, 123, 456, 789, 1337, 2020, 3333, 4242, 5555, 6666],
                      early_stop_eps: float | None = 0.03) -> dict:
    """
    LHS over (theta_P, Delta, tau_fast_P, tau_fast_I) with the feasibility screen.
    Returns unconditional and conditional robustness summaries.
    """
    rng = np.random.default_rng(9999)
    params = sample_param_sets(n_samples, rng)

    results, pies, Xrec = [], [], []

    for k, (tp, ti, tpp, tpi) in enumerate(params, start=1):
        out = run_setting_with_replicates(tp, ti, tpp, tpi,
                                          structure_seed=structure_seed,
                                          noise_seeds=noise_seeds,
                                          num_acq=50, num_ext=350,
                                          early_stop_eps=early_stop_eps)
        results.append(out); pies.append(out["pi"]); Xrec.append([tp, ti - tp, tpp, tpi])
        print(f"Sample {k}/{n_samples}: θP={tp:.3f}, Δ={ti-tp:.3f}, τP={tpp:.0f}, τI={tpi:.0f} "
              f"=> pass={out['passed']}, ext_ok={out['ext_ok']}, pi={out['pi']:.3f}, peak_at_endpoint={out['peak_at_endpoint']}")

        # free between samples
        gc.collect()

    # Summaries
    X = np.array(Xrec, dtype=float)
    Y = np.array(pies, dtype=float)

    pass_all = np.mean([r["passed"] for r in results]) if results else 0.0
    feas_flags = np.array([r["ext_ok"] for r in results], dtype=bool)
    feasible_fraction = float(np.mean(feas_flags)) if len(feas_flags) else 0.0
    if feasible_fraction > 0:
        pass_feasible = float(np.mean([r["passed"] for r in results if r["ext_ok"]]))
        prcc_feas = prcc(X[feas_flags], Y[feas_flags])
    else:
        pass_feasible = 0.0
        prcc_feas = np.full(4, np.nan)

    return {
        "pass_rate_all": float(pass_all),
        "feasible_fraction": feasible_fraction,
        "pass_rate_feasible": float(pass_feasible),
        "prcc_all": {n: float(v) for n, v in zip(["theta_P","Delta","tau_fast_P","tau_fast_I"], prcc(X, Y))},
        "prcc_feasible": {n: (float(v) if np.isfinite(v) else None) for n, v in zip(["theta_P","Delta","tau_fast_P","tau_fast_I"], prcc_feas)},
        "samples": results,
        "X": X.tolist(),
        "Y": Y.tolist()
    }

if __name__ == "__main__":
    # Run the LHS robustness test
    summary = run_lhs_stability(n_samples=600, early_stop_eps=0.03)
    print("Pass rate (all):", summary["pass_rate_all"])
    print("Feasible fraction:", summary["feasible_fraction"])
    print("Pass rate (feasible-only):", summary["pass_rate_feasible"])
    print("PRCC (all):", summary["prcc_all"])
    print("PRCC (feasible):", summary["prcc_feasible"])

    # Visualise
    from viz_generalization import ( 
        plot_pi_hist,
        export_summary_csv, plot_average_curve
    )

    outdir = "figs_gen"
    os.makedirs(outdir, exist_ok=True)

    # PI distribution
    plot_pi_hist(summary["Y"], save_path=os.path.join(outdir, "pi_hist.png"))

    # CSV dump for the supplement / downstream analysis
    export_summary_csv(summary, os.path.join(outdir, "lhs_summary.csv"))

    sel_pass          = lambda s: s.get("passed", False) is True
    sel_endpoint_fail = lambda s: (s.get("passed", False) is False) and (s.get("peak_at_endpoint", False) is True)
    sel_infeasible    = lambda s: s.get("ext_ok", True) is False
    sel_feasible_only = lambda s: s.get("ext_ok", True) is True

    # 1) Average of all PASS curves (raw)
    plot_average_curve(summary, SIM_ORDER, sel_pass,
                       title="Average PASS curve (raw)",
                       save_path=os.path.join(outdir, "avg_pass_raw.png"))

    # 2) Average of infeasible cases (extinction fails)
    plot_average_curve(summary, SIM_ORDER, sel_infeasible,
                       title="Average FAIL curve – extinction infeasible",
                       save_path=os.path.join(outdir, "avg_fail_infeasible_raw.png"))

    # 3) Average of FEASIBLE settings regardless of pass/fail
    plot_average_curve(summary, SIM_ORDER, sel_feasible_only,
                       title="Average curve – feasible region only",
                       save_path=os.path.join(outdir, "avg_feasible_raw.png"))