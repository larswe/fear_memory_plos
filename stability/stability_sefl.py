# Robustness of enhanced fear learning following activation of the model's stress effects.
from __future__ import annotations
from typing import List, Tuple
from copy import deepcopy
import numpy as np
import gc

from model.model import AmygdalaEngrams, Phase
from utils.util import online_learning, gen_random_simple_pattern, amy_transition_phase
from stability.stability_common import latin_hypercube, prcc

# ------------------------------
# small helpers
# ------------------------------

def _free_model(model) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()

def _last_amy_c(model: AmygdalaEngrams) -> float:
    try:
        return float(model.AMY_C.log[model.AMY_C.current_step - 1])
    except Exception:
        return float(model.AMY_C.output)

def _is_monotone_nondecr(x: np.ndarray, tol: float = 1e-8) -> bool:
    return bool(np.all(np.diff(np.asarray(x, dtype=float)) >= -tol))

# ------------------------------
# parameter patch
# ------------------------------

def apply_sens_params(
    model: AmygdalaEngrams,
    theta_p: float,
    baN_gL_recall: float,
    T_ext_P_default: float,
    recruitment_level_P: float | None,
    tau_L_slow: float | None,
    tau_L_fast: float | None,
    tau_fb_fast: float | None,
    T_ext_P_min: float | None,
    T_ext_P_recovery: float | None,
) -> None:
    # BA_P threshold (all phases)
    for ph in (Phase.PERCEPTION, Phase.SLEEP, Phase.RECALL):
        try:
            model.default_parameters[ph]["BA_P"]["firing_threshold"] = float(theta_p)
        except Exception:
            pass
    try:
        model.BA_P.firing_threshold = float(theta_p)
    except Exception:
        pass

    # BA_N g_L during RECALL
    try:
        model.default_parameters[Phase.RECALL]["BA_N"]["g_L"] = float(baN_gL_recall)
    except Exception:
        pass
    try:
        model.BA_N.g_L = float(baN_gL_recall)
    except Exception:
        pass

    # BA_N recurrent time constants (Perception)
    if tau_L_slow is not None:
        try:
            model.default_parameters[Phase.PERCEPTION]["BA_N"]["tau_L_slow"] = float(tau_L_slow)
        except Exception:
            pass
        try:
            model.BA_N.tau_L_slow = float(tau_L_slow)
        except Exception:
            pass
    if tau_L_fast is not None:
        try:
            model.default_parameters[Phase.PERCEPTION]["BA_N"]["tau_L_fast"] = float(tau_L_fast)
        except Exception:
            pass
        try:
            model.BA_N.tau_L_fast = float(tau_L_fast)
        except Exception:
            pass

    # Feedback BA_P <- BA_N fast time constant (Perception)
    if tau_fb_fast is not None:
        try:
            model.default_parameters[Phase.PERCEPTION]["FB"]["BA_P"]["BA_N"]["tau_fb_fast"] = float(tau_fb_fast)
        except Exception:
            pass
        try:
            conn = model.BA_P.feedback_connections["BA_N"]
            if hasattr(conn, "tau_fb_fast"):
                conn.tau_fb_fast = float(tau_fb_fast)
            elif hasattr(conn, "tau_fast"):
                conn.tau_fast = float(tau_fb_fast)
        except Exception:
            pass

    # Homeostasis
    try:
        model.T_ext_P_default = float(T_ext_P_default)
        model.T_ext_P = float(T_ext_P_default)
    except Exception:
        pass
    if recruitment_level_P is not None:
        try:
            model.recruitment_level_P = float(recruitment_level_P)
        except Exception:
            pass
    if T_ext_P_min is not None:
        try:
            model.T_ext_P_min = float(T_ext_P_min)
        except Exception:
            pass
    if T_ext_P_recovery is not None:
        try:
            model.T_ext_P_recovery = float(T_ext_P_recovery)
        except Exception:
            pass

def init_model_sens(
    seed: int,
    theta_p: float,
    baN_gL_recall: float,
    T_ext_P_default: float,
    recruitment_level_P: float | None,
    tau_L_slow: float | None,
    tau_L_fast: float | None,
    tau_fb_fast: float | None,
    T_ext_P_min: float | None,
    T_ext_P_recovery: float | None,
    online_steps: int = 2000,
) -> AmygdalaEngrams:
    np.random.seed(int(seed))
    m = AmygdalaEngrams()
    apply_sens_params(
        m, theta_p, baN_gL_recall, T_ext_P_default, recruitment_level_P,
        tau_L_slow, tau_L_fast, tau_fb_fast, T_ext_P_min, T_ext_P_recovery
    )
    online_learning(m, int(online_steps))
    return m

# ------------------------------
# core schedule (control vs trauma) for one seed
# ------------------------------

def _run_sens_schedule_pair(
    base: AmygdalaEngrams,
    *,
    sleep_len: int = 165,
    trauma_len: int = 30,
    moderate_US_len: int = 4,
    harmless_len: int = 30,
    num_days_before_trauma: int = 5,
    num_days_after_trauma: int = 15,
) -> Tuple[float, float, float, float]:
    """
    Return: (CeA_control, CeA_trauma, Wsum_control, Wsum_trauma)
    CeA measured at the end of the final recall in B.
    Wsum measured right before recall (after the last sleep).
    """
    assert trauma_len > moderate_US_len
    moderate_remainder_len = trauma_len - moderate_US_len

    # Use the same pretraining state & the same schedules; only difference is the trauma block.
    model = deepcopy(base)     # trauma condition
    control = deepcopy(base)   # control condition

    # contexts shared across the pair
    cntx_A = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)  # trauma context
    cntx_B = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)  # later moderate-US context

    # ------- pre‑trauma days
    for _ in range(num_days_before_trauma):
        amy_transition_phase(model, Phase.PERCEPTION)
        amy_transition_phase(control, Phase.PERCEPTION)
        for _ in range(4):
            cntx_r = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
            us_r = 0.9 * np.random.beta(1, 4)
            for _ in range(harmless_len):
                model.update(cntx_r, us_r)
                control.update(cntx_r, us_r)
        amy_transition_phase(model, Phase.SLEEP)
        amy_transition_phase(control, Phase.SLEEP)
        for _ in range(sleep_len):
            model.update()
            control.update()

    # ------- trauma block
    amy_transition_phase(model, Phase.PERCEPTION)
    amy_transition_phase(control, Phase.PERCEPTION)
    for _ in range(trauma_len):
        model.update(cntx_A, 1.0)
        control.update(cntx_A, 0.0)
    for _ in range(4):
        cntx_r = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
        us_r = 0.9 * np.random.beta(1, 4)
        for _ in range(harmless_len):
            model.update(cntx_r, us_r)
            control.update(cntx_r, us_r)
    amy_transition_phase(model, Phase.SLEEP)
    amy_transition_phase(control, Phase.SLEEP)
    for _ in range(sleep_len):
        model.update()
        control.update()

    # ------- post‑trauma days
    for _ in range(num_days_after_trauma):
        amy_transition_phase(model, Phase.PERCEPTION)
        amy_transition_phase(control, Phase.PERCEPTION)
        for _ in range(4):
            cntx_r = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
            us_r = 0.9 * np.random.beta(1, 4)
            for _ in range(harmless_len):
                model.update(cntx_r, us_r)
                control.update(cntx_r, us_r)
        amy_transition_phase(model, Phase.SLEEP)
        amy_transition_phase(control, Phase.SLEEP)
        for _ in range(sleep_len):
            model.update()
            control.update()

    # ------- moderate‑US phase in B
    amy_transition_phase(model, Phase.PERCEPTION)
    amy_transition_phase(control, Phase.PERCEPTION)
    for _ in range(moderate_US_len):
        model.update(cntx_B, 0.9)
        control.update(cntx_B, 0.9)
    for _ in range(moderate_remainder_len):
        model.update(cntx_B, 0.0)
        control.update(cntx_B, 0.0)
    for _ in range(3):
        cntx_r = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
        us_r = 0.9 * np.random.beta(1, 4)
        for _ in range(harmless_len):
            model.update(cntx_r, us_r)
            control.update(cntx_r, us_r)
    amy_transition_phase(model, Phase.SLEEP)
    amy_transition_phase(control, Phase.SLEEP)
    for _ in range(sleep_len):
        model.update()
        control.update()

    # weights just before recall
    try:
        w_model = float(np.sum(model.BA_P.feedback_connections["BA_N"].W))
    except Exception:
        w_model = float("nan")
    try:
        w_ctrl = float(np.sum(control.BA_P.feedback_connections["BA_N"].W))
    except Exception:
        w_ctrl = float("nan")

    # recall in B; CeA at the end
    amy_transition_phase(model, Phase.RECALL)
    amy_transition_phase(control, Phase.RECALL)
    model.update(cntx_B); control.update(cntx_B)
    for _ in range(30):
        model.update(); control.update()
    ceA_model = _last_amy_c(model)
    ceA_ctrl  = _last_amy_c(control)

    _free_model(model); _free_model(control)
    return ceA_ctrl, ceA_model, w_ctrl, w_model

# ------------------------------
# one parameter setting across seeds
# ------------------------------

def run_setting_with_replicates(
    theta_p: float, baN_gL_recall: float, T_ext_P_default: float,
    recruitment_level_P: float | None, tau_L_slow: float | None,
    tau_L_fast: float | None, tau_fb_fast: float | None,
    T_ext_P_min: float | None, T_ext_P_recovery: float | None,
    structure_seed: int, noise_seeds: List[int],
    *,
    sleep_len: int = 165,
    trauma_len: int = 30,
    moderate_US_len: int = 4,
    harmless_len: int = 30,
    num_days_before_trauma: int = 5,
    num_days_after_trauma: int = 15,
) -> dict:
    """Paired control vs trauma per seed; identical world & schedules within a seed."""
    # aggregate across seeds
    cea_ctrl_vals, cea_tr_vals = [], []
    w_ctrl_vals, w_tr_vals     = [], []

    for sd in noise_seeds:
        # independently pretrained "world" per seed
        base_seed = structure_seed * 1337 + sd
        base = init_model_sens(
            base_seed, theta_p, baN_gL_recall, T_ext_P_default,
            recruitment_level_P, tau_L_slow, tau_L_fast, tau_fb_fast,
            T_ext_P_min, T_ext_P_recovery, online_steps=2000
        )

        ceA_ctrl, ceA_tr, w_ctrl, w_tr = _run_sens_schedule_pair(
            base,
            sleep_len=sleep_len, trauma_len=trauma_len, moderate_US_len=moderate_US_len,
            harmless_len=harmless_len, num_days_before_trauma=num_days_before_trauma,
            num_days_after_trauma=num_days_after_trauma
        )
        cea_ctrl_vals.append(ceA_ctrl); cea_tr_vals.append(ceA_tr)
        w_ctrl_vals.append(w_ctrl);     w_tr_vals.append(w_tr)

        _free_model(base)

    # seed-averaged endpoints per condition (control=0, trauma=1)
    cea_mean    = np.array([np.mean(cea_ctrl_vals), np.mean(cea_tr_vals)], dtype=float)
    weight_mean = np.array([np.mean(w_ctrl_vals),  np.mean(w_tr_vals) ], dtype=float)

    # pass/fail: monotone non-decreasing across [control, trauma]
    pass_cea    = _is_monotone_nondecr(cea_mean)
    pass_weight = _is_monotone_nondecr(weight_mean)
    passed_both = bool(pass_cea and pass_weight)

    # baseline (control) metrics for PRCC
    cea0 = float(cea_mean[0]); w0 = float(weight_mean[0])

    return {
        "passed_both": passed_both,
        "pass_cea": pass_cea,
        "pass_weight": pass_weight,
        "levels": [0.0, 1.0],                         # 0=control, 1=trauma
        "cea_mean": cea_mean.tolist(),
        "weight_mean": weight_mean.tolist(),
        "cea0": cea0,
        "weight0": w0,
    }

# ------------------------------
# LHS sampler 
# ------------------------------

def sample_param_sets(
    n: int,
    rng: np.random.Generator,
    theta_p_range=(2.8, 3.3),
    gl_rec_log_range=(np.log10(0.01), np.log10(0.75)),
    T_ext_range=(0.15, 0.25),
    recruitP_range=(0.4, 0.5),
    tauLslow_range=(10000.0, 40000.0),
    tauLfast_range=(500.0, 1500.0),
    tauFBfast_range=(300.0, 900.0),
    TextPmin_range=(0.075, 0.125),
    TextPrec_range=(1/30000.0, 1/10000.0),
) -> List[Tuple[float, ...]]:
    U = latin_hypercube(n, 9, rng)
    theta_p = theta_p_range[0] + U[:, 0] * (theta_p_range[1] - theta_p_range[0])
    gl_rec  = 10.0 ** (gl_rec_log_range[0] + U[:, 1] * (gl_rec_log_range[1] - gl_rec_log_range[0]))
    T_ext   = T_ext_range[0] + U[:, 2] * (T_ext_range[1] - T_ext_range[0])
    recP    = recruitP_range[0] + U[:, 3] * (recruitP_range[1] - recruitP_range[0])
    tauLs   = tauLslow_range[0] + U[:, 4] * (tauLslow_range[1] - tauLslow_range[0])
    tauLf   = tauLfast_range[0] + U[:, 5] * (tauLfast_range[1] - tauLfast_range[0])
    tauFBf  = tauFBfast_range[0] + U[:, 6] * (tauFBfast_range[1] - tauFBfast_range[0])
    TextMin = TextPmin_range[0] + U[:, 7] * (TextPmin_range[1] - TextPmin_range[0])
    TextRec = TextPrec_range[0] + U[:, 8] * (TextPrec_range[1] - TextPrec_range[0])
    return list(zip(theta_p, gl_rec, T_ext, recP, tauLs, tauLf, tauFBf, TextMin, TextRec))

# ------------------------------
# LHS driver + summaries
# ------------------------------

def run_lhs_sefl(
    n_samples: int = 40,
    structure_seed: int = 12345,
    noise_seeds: List[int] = (0, 123, 456, 789, 1337),
    *,
    sleep_len: int = 165,
    trauma_len: int = 30,
    moderate_US_len: int = 4,
    harmless_len: int = 30,
    num_days_before_trauma: int = 5,
    num_days_after_trauma: int = 15,
) -> dict:
    rng = np.random.default_rng(9981)
    params = sample_param_sets(n_samples, rng)

    results = []
    Xrec = []
    Y_cea0 = []
    Y_w0 = []

    for k, (tp, glr, Text, rP, tls, tlf, tfbf, Tmin, Trec) in enumerate(params, start=1):
        out = run_setting_with_replicates(
            tp, glr, Text, rP, tls, tlf, tfbf, Tmin, Trec,
            structure_seed=structure_seed, noise_seeds=list(noise_seeds),
            sleep_len=sleep_len, trauma_len=trauma_len, moderate_US_len=moderate_US_len,
            harmless_len=harmless_len, num_days_before_trauma=num_days_before_trauma,
            num_days_after_trauma=num_days_after_trauma
        )
        results.append(out)
        Xrec.append([tp, glr, Text, rP, tls, tlf, tfbf, Tmin, Trec])
        Y_cea0.append(out["cea0"])
        Y_w0.append(out["weight0"])

        print(
            f"Sample {k}/{n_samples}: θP={tp:.3f}, gL^rec={glr:.3f}, T_ext={Text:.3f}, rP={rP:.3f}, "
            f"τLslow={tls:.0f}, τLfast={tlf:.0f}, τFBfast={tfbf:.0f}, T_ext_min={Tmin:.3f}, T_ext_rec={Trec:.6f} "
            f"=> pass_cea={out['pass_cea']}, pass_w={out['pass_weight']}, both={out['passed_both']}, "
            f"cea0={out['cea0']:.3f}, w0={out['weight0']:.1f}"
        )
        gc.collect()

    X = np.array(Xrec, dtype=float)
    Yc0 = np.array(Y_cea0, dtype=float)
    Yw0 = np.array(Y_w0, dtype=float)

    names = [
        "theta_P", "g_L_RECALL", "T_ext_P_default", "recruitment_level_P",
        "tau_L_slow", "tau_L_fast", "tau_fb_fast", "T_ext_P_min", "T_ext_P_recovery"
    ]

    pass_rate_both   = float(np.mean([r["passed_both"] for r in results]))
    pass_rate_cea    = float(np.mean([r["pass_cea"]    for r in results]))
    pass_rate_weight = float(np.mean([r["pass_weight"] for r in results]))

    prcc_cea0 = prcc(X, Yc0) if len(X) > 3 else np.full(len(names), np.nan)
    prcc_w0   = prcc(X, Yw0) if len(X) > 3 else np.full(len(names), np.nan)

    return {
        "pass_rate_both": pass_rate_both,
        "pass_rate_cea": pass_rate_cea,
        "pass_rate_weight": pass_rate_weight,
        "prcc_cea0": {n: (float(v) if np.isfinite(v) else None) for n, v in zip(names, prcc_cea0)},
        "prcc_weight0": {n: (float(v) if np.isfinite(v) else None) for n, v in zip(names, prcc_w0)},
        "samples": results,
        "X": X.tolist(),
        "Y_cea0": Yc0.tolist(),
        "Y_weight0": Yw0.tolist(),
        "levels": [0.0, 1.0],              # 0=control, 1=trauma
        "noise_seeds": list(noise_seeds),
    }


if __name__ == "__main__":
    summary = run_lhs_sefl(
        n_samples=200,
        structure_seed=12345,
        noise_seeds=[0, 123, 456, 789, 1337],
        sleep_len=165,
        trauma_len=30, moderate_US_len=4, harmless_len=30,
        num_days_before_trauma=5, num_days_after_trauma=15
    )

    print("Pass rate (both):       ", summary["pass_rate_both"])
    print("Pass rate (CeA only):   ", summary["pass_rate_cea"])
    print("Pass rate (Weight only):", summary["pass_rate_weight"])
    print("PRCC (cea0):            ", summary["prcc_cea0"])
    print("PRCC (weight0):         ", summary["prcc_weight0"])

    from viz_sefl import (
        plot_metric_vs_condition, plot_pass_rates, plot_prcc_bars
    )
    plot_metric_vs_condition(summary, metric='cea',
                             title='CeA (B) vs condition',
                             save_path='figs_sens/cea_sem.png')
    plot_metric_vs_condition(summary, metric='weight',
                             title='Σ BA_P←BA_N weights vs condition',
                             save_path='figs_sens/weight_sem.png')
    plot_pass_rates(summary, save_path='figs_sens/pass_rates.png')
    plot_prcc_bars(summary, which='cea0',    save_path='figs_sens/prcc_cea0.png')
    plot_prcc_bars(summary, which='weight0', save_path='figs_sens/prcc_weight0.png')
