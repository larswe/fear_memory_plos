# Visualization of sleep disruption stability analysis.
from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt


def _aggregate_over_samples(Y: np.ndarray,):
    """
    Y: array shape (n_samples, n_fracs)
    Returns mu, lo, hi for plotting.
    """
    mu = np.mean(Y, axis=0)
    e = np.nanstd(Y, axis=0, ddof=1) / np.sqrt(np.maximum(1, np.sum(np.isfinite(Y), axis=0)))
    lo, hi = mu - e, mu + e

    return mu, lo, hi


def plot_metric_vs_sleep_fraction(summary: dict,
                                  metric: str = 'cea',     # 'cea' or 'weight'
                                  title: str | None = None,
                                  save_path: str | None = None):
    fracs = np.array(summary['fracs'], dtype=float)
    rows = []
    for s in summary['samples']:
        arr = np.array(s['cea_last_mean'] if metric == 'cea' else s['net_w_mean'], dtype=float)
        rows.append(arr)
    Y = np.vstack(rows) if rows else np.empty((0, len(fracs)))

    mu, lo, hi = _aggregate_over_samples(Y)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(fracs, mu, marker='o')

    ax.fill_between(fracs, lo, hi, alpha=0.25, label=f'± SEM')

    ax.set_xlabel('Fraction of sleep omitted')
    ax.set_ylabel('CeA activity' if metric == 'cea' else 'Σ BA_P←BA_N weights')
    if title:
        ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
    return fig, ax



def plot_pass_rates(summary: dict, save_path: str | None = None):
    vals = [summary['pass_rate_cea'], summary['pass_rate_weight'], summary['pass_rate_both']]
    labels = ['Monotone CeA', 'Monotone weight', 'Both']
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, vals)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Fraction of LHS samples passing')
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
    return fig, ax


def plot_prcc_bars(summary: dict, which: str = 'cea0', save_path: str | None = None):
    """
    which: 'cea0' or 'weight0' (both computed at 0% sleep omission).
    """
    d = summary['prcc_cea0'] if which == 'cea0' else summary['prcc_weight0']
    names = list(d.keys())
    vals = [np.nan if d[k] is None else float(d[k]) for k in names]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(names, vals)
    ax.axhline(0, linewidth=1)
    ax.set_ylabel('PRCC')
    ax.set_title('PRCC with ' + ('CeA (f=0)' if which == 'cea0' else 'Weight (f=0)'))
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
    return fig, ax
