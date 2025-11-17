# Robustness of the "chronic sleep disruption increases fear & BA_P<-BA_N weight" result.

from __future__ import annotations
from typing import Dict, List, Tuple
from copy import deepcopy
import numpy as np
import gc

from model.model import AmygdalaEngrams, Phase
from utils.util import online_learning, gen_random_simple_pattern, amy_transition_phase
from stability.stability_common import latin_hypercube, prcc

from stability.viz_sleep_stability import plot_metric_vs_sleep_fraction, plot_pass_rates, plot_prcc_bars


# ------------------------------
# Small helpers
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
# Parameter patch for this test
# ------------------------------

def apply_sleep_params(
    model: AmygdalaEngrams,
    theta_p: float,
    baN_gL_recall: float,
    T_ext_P_default: float,
    recruitment_level_P: float | None,
    tau_L_slow: float | None,
    tau_L_fast: float | None,
    tau_fb_fast: float | None,
) -> None:
    # BA_P threshold for all phases
    for ph in (Phase.PERCEPTION, Phase.SLEEP, Phase.RECALL):
        try:
            model.default_parameters[ph]["BA_P"]["firing_threshold"] = float(theta_p)
        except Exception:
            pass
    try:
        model.BA_P.firing_threshold = float(theta_p)
    except Exception:
        pass

    # BA_N gain during RECALL
    try:
        model.default_parameters[Phase.RECALL]["BA_N"]["g_L"] = float(baN_gL_recall)
    except Exception:
        pass
    try:
        model.BA_N.g_L = float(baN_gL_recall)
    except Exception:
        pass

    # BA_N slow time constant (Perception)
    try:
        model.default_parameters[Phase.PERCEPTION]["BA_N"]["tau_L_slow"] = float(tau_L_slow)
    except Exception:
        pass
    try:
        model.BA_N.tau_L_slow = float(tau_L_slow)
    except Exception:
        pass

    # BA_N fast time constant (Perception)
    try:
        model.default_parameters[Phase.PERCEPTION]["BA_N"]["tau_L_fast"] = float(tau_L_fast)
    except Exception:
        pass
    try:
        model.BA_N.tau_L_fast = float(tau_L_fast)
    except Exception:
        pass

    # FB BA_P<-BA_N fast time constant (Perception)
    try:
        model.default_parameters[Phase.PERCEPTION]["FB"]["BA_P"]["BA_N"]["tau_fb_fast"] = float(tau_fb_fast)
    except Exception:
        pass
    try:
        conn = model.BA_P.feedback_connections["BA_N"]
        if hasattr(conn, "tau_fb_fast"):
            conn.tau_fb_fast = float(tau_fb_fast)
        elif hasattr(conn, "tau_fast"):
            conn.tau_fast = float(tau_fb_fast)  # fallback
    except Exception:
        pass

    # Extinction threshold for BA_N -> BA_P homeostasis
    try:
        model.T_ext_P_default = float(T_ext_P_default)
        model.T_ext_P = float(T_ext_P_default)
    except Exception:
        pass

    # Recruitment level for sleep homeostasis
    try:
        model.recruitment_level_P = float(recruitment_level_P)
    except Exception:
        pass


def init_model_sleep(
    seed: int,
    theta_p: float,
    baN_gL_recall: float,
    T_ext_P_default: float,
    recruitment_level_P: float | None,
    tau_L_slow: float | None,
    tau_L_fast: float | None,
    tau_fb_fast: float | None,
    online_steps: int = 2000,
) -> AmygdalaEngrams:
    np.random.seed(int(seed))
    m = AmygdalaEngrams()
    apply_sleep_params(
        m, theta_p, baN_gL_recall, T_ext_P_default,
        recruitment_level_P, tau_L_slow, tau_L_fast, tau_fb_fast
    )
    online_learning(m, int(online_steps))
    return m


# ------------------------------
# One schedule (7 days) for a given sleep-omission fraction
# ------------------------------

def _run_sleep_schedule(
    model: AmygdalaEngrams,
    *,
    cntx_A: dict,
    cntx_dict: Dict[int, Dict[int, dict]],
    us_dict: Dict[int, Dict[int, float]],
    sleep_len: int = 165,
    sleep_omitted_frac: float = 0.0,
    num_days: int = 7,
    contexts_per_day: int = 3,
    random_cntx_len: int = 20,
    cntx_A_len: int = 5,
    cntx_A_strength: float = 0.75,
) -> Tuple[float, float, float]:
    """Return (CeA_first, CeA_after_5_in_A, total_BAP_from_BAN_weight) at the end."""
    num_sleep_steps = int(sleep_len * (1.0 - float(sleep_omitted_frac)))

    for day in range(int(num_days)):
        # daily incidental perceptions
        amy_transition_phase(model, Phase.PERCEPTION)
        for i in range(int(contexts_per_day)):
            cntx = cntx_dict[day][i]
            us = float(us_dict[day][i])
            for _ in range(int(random_cntx_len)):
                model.update(cntx, us)

        # sleep
        amy_transition_phase(model, Phase.SLEEP)
        for _ in range(num_sleep_steps):
            model.update()

    # probe in A for 5 acquisition steps
    first_ceA = np.nan
    amy_transition_phase(model, Phase.PERCEPTION)
    for i in range(int(cntx_A_len)):
        model.update(cntx_A, float(cntx_A_strength))
        if i == 0:
            first_ceA = _last_amy_c(model)
    last_ceA = _last_amy_c(model)

    # total BA_P <- BA_N weight
    try:
        net_w = float(np.sum(model.BA_P.feedback_connections["BA_N"].W))
    except Exception:
        net_w = np.nan

    return float(first_ceA), float(last_ceA), net_w


# ------------------------------
# One parameter setting across seeds
# ------------------------------

def run_setting_with_replicates(
    theta_p: float,
    baN_gL_recall: float,
    T_ext_P_default: float,
    recruitment_level_P: float | None,
    tau_L_slow: float | None,
    tau_L_fast: float | None,
    tau_fb_fast: float | None,
    structure_seed: int,
    noise_seeds: List[int],
    *,
    sleep_len: int = 165,
    sleep_omitted_fracs: List[float] = (0.0, 0.5, 1.0),
    num_days: int = 7,
    contexts_per_day: int = 3,
    random_cntx_len: int = 20,
    cntx_A_len: int = 5,
    cntx_A_strength: float = 0.75,
) -> dict:
    """
    For each noise seed, build an independently pretrained 'world' (no base sharing).
    Within a seed, use the same contexts/US schedule across sleep conditions so that
    only the sleep omission differs. Aggregate metrics across seeds; test monotonicity.
    """
    fracs = [float(f) for f in sleep_omitted_fracs]
    cea_last = {f: [] for f in fracs}
    cea_first = {f: [] for f in fracs}
    net_w = {f: [] for f in fracs}

    for sd in noise_seeds:
        # independent world per seed
        base_seed = int((structure_seed * 10007) ^ sd) & 0xFFFFFFFF
        base = init_model_sleep(
            base_seed, theta_p, baN_gL_recall, T_ext_P_default,
            recruitment_level_P, tau_L_slow, tau_L_fast, tau_fb_fast,
            online_steps=2000
        )

        # seed-specific contexts & daily schedules (fixed across fracs within this seed)
        np.random.seed(int(sd))
        cntx_A = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
        us_dict = {day: {i: 0.85 * np.random.beta(1.0, 1.0)
                         for i in range(contexts_per_day)}
                   for day in range(num_days)}
        cntx_dict = {day: {i: gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
                           for i in range(contexts_per_day)}
                     for day in range(num_days)}

        for f in fracs:
            m = deepcopy(base)
            first_c, last_c, w = _run_sleep_schedule(
                m, cntx_A=cntx_A, cntx_dict=cntx_dict, us_dict=us_dict,
                sleep_len=sleep_len, sleep_omitted_frac=f, num_days=num_days,
                contexts_per_day=contexts_per_day, random_cntx_len=random_cntx_len,
                cntx_A_len=cntx_A_len, cntx_A_strength=cntx_A_strength
            )
            cea_first[f].append(first_c)
            cea_last[f].append(last_c)
            net_w[f].append(w)
            _free_model(m)

        _free_model(base)

    # aggregate across seeds (means)
    cea_last_mean = np.array([np.mean(cea_last[f]) for f in fracs], dtype=float)
    net_w_mean    = np.array([np.mean(net_w[f])    for f in fracs], dtype=float)

    # monotonicity checks on means
    pass_cea    = _is_monotone_nondecr(cea_last_mean)
    pass_weight = _is_monotone_nondecr(net_w_mean)
    passed_both = bool(pass_cea and pass_weight)

    # no-disruption metrics (for PRCC)
    cea0 = float(cea_last_mean[fracs.index(0.0)]) if 0.0 in fracs else float("nan")
    w0   = float(net_w_mean[fracs.index(0.0)])    if 0.0 in fracs else float("nan")

    return {
        "passed_both": passed_both,
        "pass_cea": pass_cea,
        "pass_weight": pass_weight,
        "fracs": fracs,
        "cea_last_mean": cea_last_mean.tolist(),
        "net_w_mean": net_w_mean.tolist(),
        "cea0": cea0,
        "weight0": w0,
    }


# ------------------------------
# LHS sampler (7D)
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
) -> List[Tuple[float, float, float, float, float, float, float]]:
    U = latin_hypercube(n, 7, rng)
    theta_p = theta_p_range[0] + U[:, 0] * (theta_p_range[1] - theta_p_range[0])
    gl_rec  = 10.0 ** (gl_rec_log_range[0] + U[:, 1] * (gl_rec_log_range[1] - gl_rec_log_range[0]))
    T_ext   = T_ext_range[0] + U[:, 2] * (T_ext_range[1] - T_ext_range[0])
    recP    = recruitP_range[0] + U[:, 3] * (recruitP_range[1] - recruitP_range[0])
    tauLs   = tauLslow_range[0] + U[:, 4] * (tauLslow_range[1] - tauLslow_range[0])
    tauLf   = tauLfast_range[0] + U[:, 5] * (tauLfast_range[1] - tauLfast_range[0])
    tauFBf  = tauFBfast_range[0] + U[:, 6] * (tauFBfast_range[1] - tauFBfast_range[0])
    return list(zip(theta_p, gl_rec, T_ext, recP, tauLs, tauLf, tauFBf))


# ------------------------------
# LHS driver + summaries
# ------------------------------

def run_lhs_sleep_disruption(
    n_samples: int = 40,
    structure_seed: int = 12345,
    noise_seeds: List[int] = (0, 123, 456, 789, 1337),
    *,
    sleep_len: int = 165,
    sleep_omitted_fracs: List[float] = (0.0, 0.5, 1.0),
    num_days: int = 7,
    contexts_per_day: int = 3,
    random_cntx_len: int = 20,
    cntx_A_len: int = 5,
    cntx_A_strength: float = 0.75,
) -> dict:
    rng = np.random.default_rng(9991)
    params = sample_param_sets(n_samples, rng)

    results = []
    Xrec = []
    Y_cea0 = []
    Y_w0 = []

    for k, (tp, glr, Text, rP, tls, tlf, tfbf) in enumerate(params, start=1):
        out = run_setting_with_replicates(
            tp, glr, Text, rP, tls, tlf, tfbf,
            structure_seed=structure_seed, noise_seeds=list(noise_seeds),
            sleep_len=sleep_len, sleep_omitted_fracs=list(sleep_omitted_fracs),
            num_days=num_days, contexts_per_day=contexts_per_day,
            random_cntx_len=random_cntx_len, cntx_A_len=cntx_A_len,
            cntx_A_strength=cntx_A_strength
        )
        results.append(out)
        Xrec.append([tp, glr, Text, rP, tls, tlf, tfbf])
        Y_cea0.append(out["cea0"])
        Y_w0.append(out["weight0"])

        print(
            f"Sample {k}/{n_samples}: θP={tp:.3f}, gL^rec={glr:.3f}, "
            f"T_ext={Text:.3f}, rP={rP:.3f}, τLslow={tls:.0f}, τLfast={tlf:.0f}, τFBfast={tfbf:.0f} "
            f"=> pass_cea={out['pass_cea']}, pass_w={out['pass_weight']}, pass_both={out['passed_both']}, "
            f"cea0={out['cea0']:.3f}, w0={out['weight0']:.1f}"
        )
        gc.collect()

    X = np.array(Xrec, dtype=float)
    Yc0 = np.array(Y_cea0, dtype=float)
    Yw0 = np.array(Y_w0, dtype=float)

    names = [
        "theta_P", "g_L_RECALL", "T_ext_P_default",
        "recruitment_level_P", "tau_L_slow", "tau_L_fast", "tau_fb_fast"
    ]

    pass_rate_both   = float(np.mean([r["passed_both"] for r in results]))
    pass_rate_cea    = float(np.mean([r["pass_cea"] for r in results]))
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
        "fracs": list(sleep_omitted_fracs),
        "noise_seeds": list(noise_seeds),
    }


if __name__ == "__main__":
    summary = run_lhs_sleep_disruption(
        n_samples=200,
        structure_seed=12345,
        noise_seeds=[0, 1, 2, 3, 4],
        sleep_len=165,
        sleep_omitted_fracs=(0.0, 0.33, 0.66, 1.0),
        num_days=7, contexts_per_day=3,
        random_cntx_len=20, cntx_A_len=5, cntx_A_strength=0.75
    )

    print("Pass rate (both):       ", summary["pass_rate_both"])
    print("Pass rate (CeA only):   ", summary["pass_rate_cea"])
    print("Pass rate (Weight only):", summary["pass_rate_weight"])
    print("PRCC (cea0):            ", summary["prcc_cea0"])
    print("PRCC (weight0):         ", summary["prcc_weight0"])

    plot_metric_vs_sleep_fraction(summary, metric='cea', conf='sem',
                              title='CeA vs sleep omission',
                              save_path='figs_sleep/cea_sem.png')

    plot_metric_vs_sleep_fraction(summary, metric='weight', conf='sem',
                                title='Σ BA_P←BA_N weights vs sleep omission',
                                save_path='figs_sleep/weight_sem.png')

    plot_pass_rates(summary, save_path='figs_sleep/pass_rates.png')
    plot_prcc_bars(summary, which='cea0', save_path='figs_sleep/prcc_cea0.png')
    plot_prcc_bars(summary, which='weight0', save_path='figs_sleep/prcc_weight0.png')
