from __future__ import annotations
from typing import Dict, List, Tuple
import os
import numpy as np
import matplotlib.pyplot as plt

def _aggregate(Y: np.ndarray):

    mu = np.nanmean(Y, axis=0)
    e  = np.nanstd(Y, axis=0, ddof=1) / np.sqrt(np.maximum(1, np.sum(np.isfinite(Y), axis=0)))
    lo, hi = mu - e, mu + e
    
    return mu, lo, hi

def plot_metric_vs_condition(summary: dict,
                             metric: str = 'cea',  # 'cea' or 'weight'
                             title: str | None = None,
                             save_path: str | None = None):
    levels = summary.get('levels', [0.0, 1.0])
    rows = []
    for s in summary['samples']:
        arr = np.array(s['cea_mean'] if metric == 'cea' else s['weight_mean'], dtype=float)
        rows.append(arr)
    Y = np.vstack(rows) if rows else np.empty((0, len(levels)))
    mu, lo, hi = _aggregate(Y)

    x_pos = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.plot(x_pos, mu, marker='o')
    ax.fill_between(x_pos, lo, hi, alpha=0.25, label=f'± SEM')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Control', 'Trauma'])
    ax.set_xlim(x_pos[0] - 0.1, x_pos[-1] + 0.1)
    ax.set_ylabel('CeA activity (B, recall)' if metric == 'cea' else 'Σ BA_P←BA_N weights')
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
    ax.bar(labels, vals); ax.set_ylim(0, 1); ax.set_ylabel('Fraction of LHS samples passing')
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
    return fig, ax

def plot_prcc_bars(summary: dict, which: str = 'cea0', save_path: str | None = None):
    d = summary['prcc_cea0'] if which == 'cea0' else summary['prcc_weight0']
    names = list(d.keys())
    vals = [np.nan if d[k] is None else float(d[k]) for k in names]

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(names, vals); ax.axhline(0, linewidth=1)
    ax.set_ylabel('PRCC'); ax.set_title('PRCC with ' + ('CeA (control)' if which == 'cea0' else 'Weight (control)'))
    plt.xticks(rotation=35, ha='right')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
    return fig, ax
