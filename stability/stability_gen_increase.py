# Robustness of the "generalization increases as the memory ages" result.

from __future__ import annotations
from typing import Dict, List, Tuple
from copy import deepcopy
import numpy as np
import gc 

from model.model import AmygdalaEngrams, Phase
from utils.util import online_learning, gen_random_simple_pattern, amy_transition_phase

from stability.stability_common import latin_hypercube, prcc

# ------------------------------
# Memory/GC helpers
# ------------------------------

def _free_model(model) -> None:
    """
    Clear logs on submodules and free the model object.
    """
    # Drop strong refs & collect
    try:
        del model
    except Exception:
        pass
    gc.collect()

# ------------------------------
# Patch model parameters for this test
# ------------------------------

def apply_geninc_params(model: AmygdalaEngrams,
                        theta_p: float,
                        baN_gL_recall: float,
                        T_ext_P_default: float,
                        recruitment_level_P: float | None = None,
                        tau_L_slow: float | None = None) -> None:
    """
    Patches the model in place:
      - BA_P thresholds (PERCEPTION/SLEEP/RECALL) -> theta_p
      - BA_N g_L during RECALL -> baN_gL_recall
      - Extinction/homeostasis P-threshold default -> T_ext_P_default (and reset current T_ext_P)
      - recruitment_level_P (used during SLEEP homeostasis) if the model reads it
      - BA_N.tau_L_slow (Perception) -> tau_L_slow (e.g., 10_000 ... 40_000)
    """
    # BA_P thresholds for all phases (+ apply to current object)
    for ph in (Phase.PERCEPTION, Phase.SLEEP, Phase.RECALL):
        model.default_parameters[ph]['BA_P']['firing_threshold'] = float(theta_p)
    model.BA_P.firing_threshold = float(theta_p)

    # BA_N leak in RECALL
    if 'BA_N' in model.default_parameters[Phase.RECALL]:
        model.default_parameters[Phase.RECALL]['BA_N']['g_L'] = float(baN_gL_recall)
    if hasattr(model.BA_N, 'g_L'):
        try:
            model.BA_N.g_L = float(baN_gL_recall)
        except Exception:
            pass

    # BA_N tau_L_slow (Perception)
    if tau_L_slow is not None:
        try:
            model.default_parameters[Phase.PERCEPTION]['BA_N']['tau_L_slow'] = float(tau_L_slow)
        except Exception:
            pass
        try:
            model.BA_N.tau_L_slow = float(tau_L_slow)
        except Exception:
            pass

    # Extinction default
    model.T_ext_P_default = float(T_ext_P_default)
    model.T_ext_P = float(T_ext_P_default)

    # P recruitment level during sleep homeostasis (requires model to read this attr)
    if recruitment_level_P is not None:
        model.recruitment_level_P = float(recruitment_level_P)

def init_model_geninc(seed: int,
                      theta_p: float,
                      baN_gL_recall: float,
                      T_ext_P_default: float,
                      recruitment_level_P: float | None = None,
                      tau_L_slow: float | None = None,
                      online_steps: int = 2000) -> AmygdalaEngrams:
    np.random.seed(int(seed))
    m = AmygdalaEngrams()
    apply_geninc_params(m, theta_p, baN_gL_recall, T_ext_P_default,
                        recruitment_level_P, tau_L_slow)
    online_learning(m, int(online_steps))
    return m

# ------------------------------
# Context construction used here: A, B (overlap), C (overlap=0)
# ------------------------------

def make_context_with_overlap(model: AmygdalaEngrams,
                              cntx_A: dict,
                              overlap: float) -> dict:
    """
    Construct a new context by changing a fraction of hypercolumns so that
    the overlap with A is approximately 'overlap'.
    """
    diff = 1.0 - float(overlap)
    hcs_to_change = int(model.SENSORY_CORTEX.num_hcs * diff)
    units_to_change = hcs_to_change * model.SENSORY_CORTEX.units_per_hc
    cntx_new = cntx_A.copy()
    cntx_diff = gen_random_simple_pattern(units_to_change, hcs_to_change)

    # Change entire randomly selected hypercolumns
    random_hcs = np.random.choice(model.SENSORY_CORTEX.num_hcs, hcs_to_change, replace=False)
    for j, hc in enumerate(random_hcs):
        for i in range(model.SENSORY_CORTEX.units_per_hc):
            cntx_new[hc * model.SENSORY_CORTEX.units_per_hc + i] = \
                cntx_diff[j * model.SENSORY_CORTEX.units_per_hc + i]
    return cntx_new

# ------------------------------
# Consolidation protocol (one trajectory)
# ------------------------------

def _last_amy_c(model: AmygdalaEngrams) -> float:
    try:
        return float(model.AMY_C.log[model.AMY_C.current_step - 1])
    except Exception:
        return float(model.AMY_C.output)

def _converge_in_recall(model: AmygdalaEngrams, steps: int) -> None:
    for _ in range(int(steps)):
        model.update()

def run_consolidation_once(seed: int,
                           theta_p: float,
                           baN_gL_recall: float,
                           T_ext_P_default: float,
                           recruitment_level_P: float | None = None,
                           tau_L_slow: float | None = None,
                           *,
                           num_conditioned_trials: int = 25,
                           num_unconditioned_trials: int = 25,
                           num_delay_days: int = 15,
                           perceptions_per_day: int = 3,
                           delay_context_len: int = 25,
                           pre_sleep_steps: int = 165,
                           day_sleep_steps: int = 165,
                           B_overlap: float = 0.6,
                           C_overlap: float = 0.0,
                           converge_steps_day0: int = 30,
                           converge_steps_days: int = 10) -> Dict[str, np.ndarray]:
    """
    End-to-end simulation for one seed; returns time series for A,B,C (length = 1+num_delay_days).
    Follows your amy_show_generalization_consolidation structure.
    """
    model = init_model_geninc(seed, theta_p, baN_gL_recall, T_ext_P_default,
                              recruitment_level_P, tau_L_slow, online_steps=2000)

    # Build contexts
    cntx_A = gen_random_simple_pattern(model.SENSORY_CORTEX.N, model.SENSORY_CORTEX.num_hcs)
    cntx_B = make_context_with_overlap(model, cntx_A, overlap=B_overlap)
    cntx_C = make_context_with_overlap(model, cntx_A, overlap=C_overlap)

    # Storage
    T = 1 + int(num_delay_days)
    A_series = np.zeros(T, dtype=float)
    B_series = np.zeros(T, dtype=float)
    C_series = np.zeros(T, dtype=float)

    # --- Conditioning block (PERCEPTION) ---
    amy_transition_phase(model, Phase.PERCEPTION)
    for _ in range(int(num_conditioned_trials)):
        model.update(cntx_A, 0.9)
    for _ in range(int(num_unconditioned_trials)):
        model.update(cntx_B, 0.0)
    for _ in range(int(num_unconditioned_trials)):
        model.update(cntx_C, 0.0)

    # --- Immediate RECALL day 0 ---
    amy_transition_phase(model, Phase.RECALL)

    # Probe A
    model.update(cntx_A)
    _converge_in_recall(model, converge_steps_day0)
    A_series[0] = _last_amy_c(model)

    # Probe B
    model.update(cntx_B)
    _converge_in_recall(model, converge_steps_day0)
    B_series[0] = _last_amy_c(model)

    # Probe C
    model.update(cntx_C)
    _converge_in_recall(model, converge_steps_day0)
    C_series[0] = _last_amy_c(model)

    # --- Initial sleep ---
    amy_transition_phase(model, Phase.SLEEP)
    for _ in range(int(pre_sleep_steps)):
        model.update()

    # --- Delay days loop ---
    for _day in range(int(num_delay_days)):
        amy_transition_phase(model, Phase.PERCEPTION)
        for _ in range(int(perceptions_per_day)):
            cntx_rand = gen_random_simple_pattern(model.SENSORY_CORTEX.N, model.SENSORY_CORTEX.num_hcs)
            us_rand = 0.9 * np.random.beta(1.25, 5.0)
            for _ in range(int(delay_context_len)):
                model.update(cntx_rand, float(us_rand))

        amy_transition_phase(model, Phase.RECALL)
        model.update(cntx_A); _converge_in_recall(model, converge_steps_days); A_series[_day + 1] = _last_amy_c(model)
        model.update(cntx_B); _converge_in_recall(model, converge_steps_days); B_series[_day + 1] = _last_amy_c(model)
        model.update(cntx_C); _converge_in_recall(model, converge_steps_days); C_series[_day + 1] = _last_amy_c(model)

        amy_transition_phase(model, Phase.SLEEP)
        for _ in range(int(day_sleep_steps)):
            model.update()

    # no large returns besides series -> return dict
    return {"A": A_series, "B": B_series, "C": C_series}

# ------------------------------
# Acceptance criteria (profile-level)
# ------------------------------

def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    r = np.empty_like(order, dtype=float)
    r[order] = np.arange(1, len(x)+1)
    return r

def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _rank(x), _rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])

def evaluate_gen_increase_profile(A: np.ndarray,
                                  B: np.ndarray,
                                  C: np.ndarray,
                                  *,
                                  A_end_min: float = 0.50,
                                  C_max: float = 0.30,
                                  B_end_min: float = 0.50,
                                  B_trend_min: float = 0.25) -> Dict[str, float | bool]:
    """
    Decide pass/fail for the 'aging increases generalization' figure.
    Conditions (all must hold on the seed-averaged curves):
      1) A remains high on day end:    A[-1] >= A_end_min
      2) C remains low across days:    max(C) <= C_max
      3) B increases:                  B[0] < A[0], B[-1] >= B_end_min,
                                       Spearman(day, B) >= B_trend_min
    """
    B_start_max = A[0]

    days = np.arange(len(A), dtype=float)
    A_ok = bool(A[-1] >= A_end_min)
    C_ok = bool(np.max(C) <= C_max)
    B0_ok = bool(B[0] < B_start_max)
    Bn_ok = bool(B[-1] >= B_end_min)
    B_r = _spearman(days, B)
    Btrend_ok = bool(B_r >= B_trend_min)

    return {
        "passed": bool(A_ok and C_ok and B0_ok and Bn_ok and Btrend_ok),
        "A_min": float(np.min(A)),
        "C_max": float(np.max(C)),
        "B0": float(B[0]),
        "B_end": float(B[-1]),
        "B_gain": float(B[-1] - B[0]),
        "B_spearman": float(B_r),
        "A_mean": float(np.mean(A)),
        "B_mean": float(np.mean(B)),
        "C_mean": float(np.mean(C)),
    }

# ------------------------------
# One parameter setting across multiple seeds
# ------------------------------

def run_setting_with_replicates(theta_p: float,
                                baN_gL_recall: float,
                                T_ext_P_default: float,
                                recruitment_level_P: float | None,
                                tau_L_slow: float | None,
                                structure_seed: int,
                                noise_seeds: List[int],
                                sim_kwargs: dict | None = None) -> dict:
    """
    Build a pretrained 'world' once (structure_seed), then deep-copy for each noise seed.
    Aggregate A,B,C over seeds and evaluate the profile criteria on the mean curves.
    """
    if sim_kwargs is None:
        sim_kwargs = {}

    # Base model and contexts
    base = init_model_geninc(structure_seed, theta_p, baN_gL_recall, T_ext_P_default,
                             recruitment_level_P, tau_L_slow, online_steps=2000)
    cntx_A = gen_random_simple_pattern(base.SENSORY_CORTEX.N, base.SENSORY_CORTEX.num_hcs)
    cntx_B = make_context_with_overlap(base, cntx_A, overlap=sim_kwargs.get("B_overlap", 0.6))
    cntx_C = make_context_with_overlap(base, cntx_A, overlap=sim_kwargs.get("C_overlap", 0.0))

    # Aggregate means over noise seeds
    A_list, B_list, C_list = [], [], []
    for sd in noise_seeds:
        np.random.seed(int(sd))
        model = deepcopy(base)

        out = run_consolidation_with_prebuilt_contexts(model, cntx_A, cntx_B, cntx_C, **sim_kwargs)
        A_list.append(out["A"]); B_list.append(out["B"]); C_list.append(out["C"])

        # garbage-collect clone ASAP
        _free_model(model)

    # compute means then garbage-collect lists & base
    A_mean = np.mean(np.vstack(A_list), axis=0)
    B_mean = np.mean(np.vstack(B_list), axis=0)
    C_mean = np.mean(np.vstack(C_list), axis=0)

    del A_list, B_list, C_list
    gc.collect()

    # garbage-collect base & contexts
    _free_model(base)
    del cntx_A, cntx_B, cntx_C
    gc.collect()

    evald = evaluate_gen_increase_profile(A_mean, B_mean, C_mean)
    return dict(**evald,
                A_curve=A_mean.tolist(), B_curve=B_mean.tolist(), C_curve=C_mean.tolist())

def run_consolidation_with_prebuilt_contexts(model: AmygdalaEngrams,
                                             cntx_A: dict,
                                             cntx_B: dict,
                                             cntx_C: dict,
                                             *,
                                             num_conditioned_trials: int = 25,
                                             num_unconditioned_trials: int = 25,
                                             num_delay_days: int = 15,
                                             perceptions_per_day: int = 3,
                                             delay_context_len: int = 25,
                                             pre_sleep_steps: int = 165,
                                             day_sleep_steps: int = 165,
                                             converge_steps_day0: int = 30,
                                             converge_steps_days: int = 10) -> Dict[str, np.ndarray]:
    """
    Same as run_consolidation_once, but uses supplied contexts A/B/C (for seed-averaging).
    """
    T = 1 + int(num_delay_days)
    A_series = np.zeros(T, dtype=float)
    B_series = np.zeros(T, dtype=float)
    C_series = np.zeros(T, dtype=float)

    amy_transition_phase(model, Phase.PERCEPTION)
    for _ in range(int(num_conditioned_trials)):
        model.update(cntx_A, 0.9)
    for _ in range(int(num_unconditioned_trials)):
        model.update(cntx_B, 0.0)
    for _ in range(int(num_unconditioned_trials)):
        model.update(cntx_C, 0.0)

    amy_transition_phase(model, Phase.RECALL)
    model.update(cntx_A); _converge_in_recall(model, converge_steps_day0); A_series[0] = _last_amy_c(model)
    model.update(cntx_B); _converge_in_recall(model, converge_steps_day0); B_series[0] = _last_amy_c(model)
    model.update(cntx_C); _converge_in_recall(model, converge_steps_day0); C_series[0] = _last_amy_c(model)

    amy_transition_phase(model, Phase.SLEEP)
    for _ in range(int(pre_sleep_steps)):
        model.update()

    for day in range(int(num_delay_days)):
        amy_transition_phase(model, Phase.PERCEPTION)
        for _ in range(int(perceptions_per_day)):
            cntx_rand = gen_random_simple_pattern(model.SENSORY_CORTEX.N, model.SENSORY_CORTEX.num_hcs)
            us_rand = 0.9 * np.random.beta(1.25, 5.0)
            for _ in range(int(delay_context_len)):
                model.update(cntx_rand, float(us_rand))

        amy_transition_phase(model, Phase.RECALL)
        model.update(cntx_A); _converge_in_recall(model, converge_steps_days); A_series[day + 1] = _last_amy_c(model)
        model.update(cntx_B); _converge_in_recall(model, converge_steps_days); B_series[day + 1] = _last_amy_c(model)
        model.update(cntx_C); _converge_in_recall(model, converge_steps_days); C_series[day + 1] = _last_amy_c(model)

        amy_transition_phase(model, Phase.SLEEP)
        for _ in range(int(day_sleep_steps)):
            model.update()

    return {"A": A_series, "B": B_series, "C": C_series}

# ------------------------------
# LHS sampler for this test (5-D)
# ------------------------------

def sample_param_sets(n: int,
                      rng: np.random.Generator,
                      theta_p_range=(2.8, 3.3),
                      gl_rec_log_range=(np.log10(0.01), np.log10(0.75)),
                      T_ext_range=(0.15, 0.25),
                      recruitP_range=(0.4, 0.5),
                      tauLslow_range=(10000.0, 40000.0)) -> List[Tuple[float, float, float, float, float]]:
    """
    Returns list of (theta_p, baN_gL_recall, T_ext_P_default, recruitment_level_P, tau_L_slow)
    sampled via LHS. BA_N g_L sampled log-uniform.
    """
    U = latin_hypercube(n, 5, rng)
    theta_p = theta_p_range[0] + U[:, 0] * (theta_p_range[1] - theta_p_range[0])
    gl_rec  = 10.0 ** (gl_rec_log_range[0] + U[:, 1] * (gl_rec_log_range[1] - gl_rec_log_range[0]))
    T_ext   = T_ext_range[0] + U[:, 2] * (T_ext_range[1] - T_ext_range[0])
    recP    = recruitP_range[0] + U[:, 3] * (recruitP_range[1] - recruitP_range[0])
    tauLs   = tauLslow_range[0] + U[:, 4] * (tauLslow_range[1] - tauLslow_range[0])
    return list(zip(theta_p, gl_rec, T_ext, recP, tauLs))

# ------------------------------
# LHS driver + summaries
# ------------------------------

def run_lhs_gen_increase(n_samples: int = 24,
                         structure_seed: int = 12345,
                         noise_seeds: List[int] = [0, 123, 456, 789, 1337, 2020, 3333, 4242, 5555, 6666],
                         sim_kwargs: dict | None = None) -> dict:
    """
    LHS over (theta_P, BA_N.g_L|RECALL, T_ext_P_default, recruitment_level_P, tau_L_slow).
    Returns pass rates and PRCCs using B_gain as the scalar target.
    """
    if sim_kwargs is None:
        sim_kwargs = {}

    rng = np.random.default_rng(7777)
    params = sample_param_sets(n_samples, rng)

    results = []
    Xrec = []
    Y_gain = []
    Y_trend = []

    for k, (tp, glr, Text, rP, tls) in enumerate(params, start=1):
        out = run_setting_with_replicates(tp, glr, Text, rP, tls,
                                          structure_seed=structure_seed,
                                          noise_seeds=noise_seeds,
                                          sim_kwargs=sim_kwargs)
        results.append(out)
        Xrec.append([tp, glr, Text, rP, tls])
        Y_gain.append(out["B_gain"])
        Y_trend.append(out["B_spearman"])

        print(f"Sample {k}/{n_samples}: θP={tp:.3f}, gL^rec={glr:.3f}, T_ext={Text:.3f}, rP={rP:.3f}, τL={tls:.1f} "
              f"=> pass={out['passed']}, B_gain={out['B_gain']:.3f}, B_r={out['B_spearman']:.3f}, "
              f"A_min={out['A_min']:.3f}, C_max={out['C_max']:.3f}")

        # free cyclic garbage between samples
        gc.collect()

    X = np.array(Xrec, dtype=float)
    Yg = np.array(Y_gain, dtype=float)
    Yt = np.array(Y_trend, dtype=float)

    pass_rate = float(np.mean([r["passed"] for r in results]))
    prcc_gain = prcc(X, Yg) if len(X) > 3 else np.full(5, np.nan)
    prcc_trend = prcc(X, Yt) if len(X) > 3 else np.full(5, np.nan)

    names = ["theta_P", "g_L_RECALL", "T_ext_P_default", "recruitment_level_P", "tau_L_slow"]
    return {
        "pass_rate": pass_rate,
        "prcc_gain": {n: (float(v) if np.isfinite(v) else None) for n, v in zip(names, prcc_gain)},
        "prcc_trend": {n: (float(v) if np.isfinite(v) else None) for n, v in zip(names, prcc_trend)},
        "samples": results,
        "X": X.tolist(),
        "Y_gain": Yg.tolist(),
        "Y_trend": Yt.tolist(),
    }

# ------------------------------
# __main__ example
# ------------------------------

if __name__ == "__main__":
    sim_cfg = dict(
        num_conditioned_trials=25,
        num_unconditioned_trials=25,
        num_delay_days=15,
        perceptions_per_day=3,
        delay_context_len=25,
        pre_sleep_steps=165,
        day_sleep_steps=165,
        B_overlap=0.6,
        C_overlap=0.0,
        converge_steps_day0=30,
        converge_steps_days=10,
    )

    summary = run_lhs_gen_increase(
        n_samples=100,
        structure_seed=12345,
        noise_seeds=[0, 123, 456, 789, 1337, 2020, 3333, 4242, 5555, 6666],
        sim_kwargs=sim_cfg
    )

    print("Pass rate:", summary["pass_rate"])
    print("PRCC (B_gain):", summary["prcc_gain"])
    print("PRCC (B_spearman):", summary["prcc_trend"])

    from viz_gen_increase import (
        DEFAULT_PARAM_NAMES,
        plot_outcome_prevalence_bars, plot_combo_count_bars,
        plot_bin_passrate_1d, plot_bin_passrate_2d,
        plot_average_profiles,
        selector_pass_all3, selector_B_increase, selector_none
    )

    param_names = DEFAULT_PARAM_NAMES
    outdir = "figs_geninc"
    import os
    os.makedirs(outdir, exist_ok=True)

    plot_outcome_prevalence_bars(summary, param_names,
                                 save_path=os.path.join(outdir, "prevalence_bars.png"))
    plot_combo_count_bars(summary,
                          save_path=os.path.join(outdir, "combo_count_bars.png"))

    for j, pname in enumerate(param_names):
        plot_bin_passrate_1d(summary, "A_high",     j, param_names, bins=8,
                             save_path=os.path.join(outdir, f"bin1d_A_high_vs_{pname}.png"))
        plot_bin_passrate_1d(summary, "C_low",      j, param_names, bins=8,
                             save_path=os.path.join(outdir, f"bin1d_C_low_vs_{pname}.png"))
        plot_bin_passrate_1d(summary, "B_increase", j, param_names, bins=8,
                             save_path=os.path.join(outdir, f"bin1d_B_increase_vs_{pname}.png"))

    plot_bin_passrate_2d(summary, "A_high", 0, 1, param_names, bins=8,
                         save_path=os.path.join(outdir, "bin2d_A_high_thetaP_vs_gLrec.png"))
    plot_bin_passrate_2d(summary, "C_low",  0, 2, param_names, bins=8,
                         save_path=os.path.join(outdir, "bin2d_C_low_thetaP_vs_Text.png"))
    plot_bin_passrate_2d(summary, "B_increase", 0, 1, param_names, bins=8,
                         save_path=os.path.join(outdir, "bin2d_B_increase_thetaP_vs_gLrec.png"))
    plot_bin_passrate_2d(summary, "B_increase", 0, 2, param_names, bins=8,
                         save_path=os.path.join(outdir, "bin2d_B_increase_thetaP_vs_Textr.png"))
    plot_bin_passrate_2d(summary, "ALL3", 0, 2, param_names, bins=8,
                         save_path=os.path.join(outdir, "bin2d_ALL3_thetaP_vs_Text.png"))

    plot_average_profiles(summary, selector_pass_all3,
                          title="Average profiles – ALL3",
                          normalise=None,
                          save_path=os.path.join(outdir, "avg_profiles_ALL3.png"))
    plot_average_profiles(summary, selector_B_increase,
                          title="Average profiles – B_increase",
                          normalise=None,
                          save_path=os.path.join(outdir, "avg_profiles_Bincrease.png"))
    plot_average_profiles(summary, selector_none,
                          title="Average profiles – NONE",
                          normalise=None,
                          save_path=os.path.join(outdir, "avg_profiles_NONE.png"))
