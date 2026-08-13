"""
Hawkes Process Maintenance: MetroPT-3 Air Compressor
======================================================
Dataset : MetroPT-3 (Veloso et al., Sci. Data 2022)
          Porto metro APU air compressor, Feb-Sep 2020
Source  : UCI ML Repository #791 / Zenodo 10.5281/zenodo.6854240

Event definition
----------------
* Failure events : LPS (Low Pressure Switch) 0->1 transitions,
  debounced at 10 minutes (compressor stress alarms).
* Cycles         : four maintenance-separated periods.
* Repair times   : no intra-cycle repairs (maintenance resets fully
  at each cycle boundary -> repairs=[] for every cycle).

Time unit : days
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gamma as gamma_dist

# ------------------------------------------------------------------
# Import core samplers from sibling module (adjust path if needed)
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import hawkes_maintenance_bayes as hmb

# MetroPT-specific prior (time unit = days)
#   mu0 : U(0.001, 20)    ~0.1-1 event/day expected
#   beta: U(0.05, 200)    half-life from 0.003 to 14 days
_PRIOR_METRO = {'mu0': (0.001, 20.0), 'beta': (0.05, 200.0)}

COST_METRO = {'C_P': 500, 'C1': 300}
# 2026-08-13: dropped unused 'C_F'/'C2' keys, same cleanup as
# hawkes_maintenance_bayes.py's COST -- see [[project_hawkes_maintenance]].

# Documented maintenance dates (from paper Table 1)
_MAINTENANCE_DATES = [
    pd.Timestamp('2020-04-30'),
    pd.Timestamp('2020-06-08'),
    pd.Timestamp('2020-07-16'),
]
_CYCLE_STARTS = [pd.Timestamp('2020-02-01')] + _MAINTENANCE_DATES
_CYCLE_ENDS   = _MAINTENANCE_DATES + [pd.Timestamp('2020-09-01')]

DEBOUNCE_DAYS = 10.0 / (24 * 60)   # 10-minute debounce


def out(fname):
    return os.path.join(_HERE, fname)


# ------------------------------------------------------------------
# 1.  Load & preprocess MetroPT-3
# ------------------------------------------------------------------

def load_metropt_cycles(csv_path, debounce_days=DEBOUNCE_DAYS, verbose=True):
    """
    Read MetroPT-3 CSV, extract LPS alarm events, return list of cycle dicts
    compatible with gibbs_hawkes().

    Returns
    -------
    cycles : list of dict  {id, events (np.array, days), repairs (empty), T}
    """
    if verbose:
        print(f"  Reading {os.path.basename(csv_path)} ...")

    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    lps        = df['LPS'].fillna(0).astype(int)
    trans_mask = (lps.diff() == 1)
    evt_abs    = df.loc[trans_mask, 'timestamp'].reset_index(drop=True)

    cycles = []
    for i, (cs, ce) in enumerate(zip(_CYCLE_STARTS, _CYCLE_ENDS)):
        T_days = (ce - cs).total_seconds() / 86400
        mask   = (evt_abs >= cs) & (evt_abs < ce)
        t_raw  = np.array([(t - cs).total_seconds() / 86400
                           for t in evt_abs[mask]])

        # debounce: sequential greedy scan — keep an event only if it's >=
        # debounce_days after the last KEPT event (not just the previous raw
        # event; comparing to raw neighbours only would over-thin whenever an
        # intermediate event gets dropped).
        if len(t_raw) > 0 and debounce_days > 0:
            keep_mask = np.zeros(len(t_raw), dtype=bool)
            last_kept = -np.inf
            for idx, tt in enumerate(t_raw):
                if tt - last_kept >= debounce_days:
                    keep_mask[idx] = True
                    last_kept = tt
            t_norm = t_raw[keep_mask]
        else:
            t_norm = t_raw

        cycles.append({
            'id':      i + 1,
            'events':  t_norm,
            'repairs': np.array([]),   # full reset at cycle boundaries
            'T':       T_days,
        })

    if verbose:
        total_ev = sum(len(c['events']) for c in cycles)
        print(f"  Extracted {total_ev} LPS events across {len(cycles)} cycles")
        for c in cycles:
            print(f"    Cycle {c['id']}: {len(c['events']):3d} events  "
                  f"T={c['T']:.1f} days  "
                  f"rate={len(c['events'])/c['T']:.3f}/day")

    return cycles


def save_cycles_json(cycles, path):
    """Save cycle data as JSON for reproducibility."""
    data = [{'id': c['id'],
             'events':  c['events'].tolist(),
             'repairs': c['repairs'].tolist(),
             'T':       c['T']} for c in cycles]
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"  Saved: {os.path.basename(path)}")


# ------------------------------------------------------------------
# 2.  Run DA-Gibbs with MetroPT-specific prior
# ------------------------------------------------------------------

def run_gibbs_metro(cycles, n_iter=8000, burnin=2000, mh_step=0.50):
    """Monkey-patch PRIOR, run sampler, restore."""
    old_prior = hmb.PRIOR
    hmb.PRIOR = _PRIOR_METRO
    try:
        samples = hmb.gibbs_hawkes(cycles, n_iter=n_iter,
                                   burnin=burnin, mh_step=mh_step,
                                   verbose=True)
    finally:
        hmb.PRIOR = old_prior
    return samples


# ------------------------------------------------------------------
# 3.  Rate evolution plot  (deterioration signal)
# ------------------------------------------------------------------

def plot_rate_evolution(cycles, samples, fname='metropt_rate_evolution.png'):
    """
    Plot empirical event rate per cycle vs posterior predictive rate.
    Shows whether the model captures the observed rate increase.
    """
    emp_rates = [len(c['events']) / c['T'] for c in cycles]
    cycle_ids = [c['id'] for c in cycles]

    mu0_arr  = np.array([s['mu0']  for s in samples])
    eta_arr  = np.array([s['eta']  for s in samples])
    mu0_mean = mu0_arr.mean()
    # E[lambda*] = mu0 / (1 - eta) for stationary Hawkes
    eta_mean = eta_arr.mean()
    pred_rate = mu0_mean / max(1 - eta_mean, 1e-6)
    # Per-draw stationary rate, so the band reflects mu0's own uncertainty and
    # the mu0-eta posterior correlation, not just eta's marginal spread.
    stat_rate_draws = mu0_arr / np.maximum(1 - eta_arr, 1e-6)
    band_lo, band_hi = np.percentile(stat_rate_draws, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cycle_ids, emp_rates, color='steelblue', alpha=0.7,
           label='Observed LPS rate (events/day)')
    ax.axhline(pred_rate, color='red', ls='--', lw=1.5,
               label=f'Posterior mean rate = {pred_rate:.3f}/day')
    ax.fill_between([0.5, len(cycles) + 0.5], [band_lo] * 2, [band_hi] * 2,
                    color='red', alpha=0.15, label='95% posterior band')
    ax.set_xlabel('Maintenance cycle')
    ax.set_ylabel('LPS alarm rate (events/day)')
    ax.set_title('MetroPT-3: LPS alarm rate by cycle\n'
                 '(rising rate = compressor deterioration)')
    ax.set_xticks(cycle_ids)
    ax.set_xticklabels([f'Cycle {i}\n({c["T"]:.0f} d)'
                        for i, c in zip(cycle_ids, cycles)])
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")
    plt.close()


# ------------------------------------------------------------------
# 4.  Posterior summary (reuse hmb, but rename rho columns)
# ------------------------------------------------------------------

def posterior_summary_metro(samples, label=''):
    """Adapted summary — no rho rows (no intra-cycle repairs)."""
    keys   = ['mu0', 'alpha', 'beta', 'eta']
    labels = ['mu0', 'alpha', 'beta', 'eta=a/b']
    print(f"\n{'-'*56}")
    print(f"Posterior Summary  {label}")
    print(f"{'-'*56}")
    print(f"{'Param':8s}  {'Mean':>8s}  {'Std':>7s}  {'2.5%':>8s}  {'97.5%':>8s}")
    for k, lbl in zip(keys, labels):
        v = np.array([s[k] for s in samples])
        print(f"{lbl:8s}  {v.mean():8.4f}  {v.std():7.4f}  "
              f"{np.percentile(v,2.5):8.4f}  {np.percentile(v,97.5):8.4f}")


# ------------------------------------------------------------------
# 5.  Main
# ------------------------------------------------------------------

if __name__ == '__main__':

    CSV = 'C:/Users/roy/roy_km/_raw/MetroPT3(AirCompressor).csv'

    print("=" * 60)
    print("Hawkes Maintenance: MetroPT-3 Air Compressor (LPS events)")
    print("Dataset: Veloso et al. (2022) Porto metro, Feb-Sep 2020")
    print("=" * 60)

    # ----------------------------------------------------------------
    # [A] Load data
    # ----------------------------------------------------------------
    print("\n[A] Loading MetroPT-3 LPS events...")
    cycles = load_metropt_cycles(CSV, verbose=True)

    save_cycles_json(cycles, out('metropt_cycles.json'))

    # ----------------------------------------------------------------
    # [B] Full DA-Gibbs (all 4 cycles)
    # ----------------------------------------------------------------
    print("\n[B] DA-Gibbs inference (all 4 cycles, 8000 iter)...")
    samples = run_gibbs_metro(cycles, n_iter=8000, burnin=2000,
                              mh_step=0.50)

    posterior_summary_metro(samples, label='(all 4 cycles)')

    # Diagnostic plots (reuse hmb)
    hmb.plot_posteriors(samples, fname=out('metropt_posterior_diagnostics.png'))

    # ----------------------------------------------------------------
    # [C] Rate evolution plot
    # ----------------------------------------------------------------
    print("\n[C] Rate evolution plot...")
    plot_rate_evolution(cycles, samples,
                        fname=out('metropt_rate_evolution.png'))

    # ----------------------------------------------------------------
    # [D] Thompson Sampling  c*
    # ----------------------------------------------------------------
    print("\n[D] Thompson Sampling: optimal threshold c*...")
    c_star, c_obs = hmb.thompson_policy_search(
        samples, COST_METRO,
        c_grid=np.linspace(0.5, 5.0, 30),
        n_sim=200, n_rounds=300, verbose=True)
    hmb.plot_cost_landscape(c_obs, c_star,
                            fname=out('metropt_cost_landscape.png'))

    # ----------------------------------------------------------------
    # [E] Sequential Bayesian learning (per cycle)
    # ----------------------------------------------------------------
    print("\n[E] Sequential Bayesian learning (per-cycle)...")
    print("=" * 60)
    print("Sequential Bayesian Learning (MetroPT, accumulate cycles)")
    print("=" * 60)

    cstar_seq = []
    for n in range(1, len(cycles) + 1):
        sub = cycles[:n]
        total_ev = sum(len(c['events']) for c in sub)
        print(f"\n>> Using first {n} cycle(s), {total_ev} total LPS events")
        samp_n = run_gibbs_metro(sub, n_iter=5000, burnin=1000,
                                 mh_step=0.50)
        posterior_summary_metro(samp_n,
                                label=f'(cycle 1..{n})')

        cs_n, _ = hmb.thompson_policy_search(
            samp_n, COST_METRO,
            c_grid=np.linspace(0.5, 5.0, 20),
            n_sim=150, n_rounds=150, verbose=True)
        cstar_seq.append(cs_n)

    # c* evolution plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(cstar_seq) + 1), cstar_seq,
            'o-', color='darkorange', lw=2, ms=8)
    ax.set_xlabel('Cycles observed')
    ax.set_ylabel('Optimal threshold c*')
    ax.set_title('MetroPT: Sequential c* evolution (LPS alarms)')
    ax.set_xticks(range(1, len(cstar_seq) + 1))
    plt.tight_layout()
    plt.savefig(out('metropt_cstar_evolution.png'), dpi=120,
                bbox_inches='tight')
    print("  Saved: metropt_cstar_evolution.png")
    plt.close()

    # ----------------------------------------------------------------
    print("\n[OK] Done! MetroPT files in", _HERE)
    outputs = [
        ('metropt_cycles.json',                'extracted LPS cycle data'),
        ('metropt_posterior_diagnostics.png',  'mu0/alpha/beta/eta traces'),
        ('metropt_rate_evolution.png',         'observed vs predicted rate'),
        ('metropt_cost_landscape.png',         'C(c*) vs threshold'),
        ('metropt_cstar_evolution.png',        'sequential c* evolution'),
    ]
    for fname, desc in outputs:
        print(f"  {fname:<40s}  -- {desc}")
