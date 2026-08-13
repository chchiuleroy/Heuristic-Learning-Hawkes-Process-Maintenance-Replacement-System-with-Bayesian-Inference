#!/usr/bin/env python3
"""
coverage_study.py
Genuine frequentist coverage study for the Proschan-style DA-Gibbs sampler.

2026-08-13 (Roy decision, see [[project_hawkes_maintenance]]): the existing
`simulation_verification()` in hawkes_maintenance_bayes.py checks 95% CI
coverage on a SINGLE synthetic dataset per scenario (S1/S2) -- that answers
"did this one CI happen to cover the truth", not the frequentist question
"what fraction of independently-generated 95% CIs actually cover the truth
across many replicate datasets" (which should be ~95% if the sampler is
well-calibrated). This script runs N independent replicate datasets per
scenario, each with its own full DA-Gibbs fit, and reports the empirical
coverage rate per parameter with a Wilson score interval (2026-08-13,
switched from a naive Wald SE = sqrt(p(1-p)/N) after 小o review: Wald
degenerates to 0 whenever the observed rate is exactly 0% or 100%, which
reads as "no uncertainty" when N is finite and that's exactly wrong --
Wilson stays a proper, non-degenerate interval at the boundaries).

Each (scenario, replicate) fit is independent -> embarrassingly parallel
across a ProcessPoolExecutor, matching this project's PT scripts' pattern.

Caveats (小o review, 2026-08-13, not yet addressed -- documented, not
silently glossed over): (1) each replicate's DA-Gibbs fit runs as a SINGLE
chain with no per-replicate multi-chain Rhat/ESS check, so an under-covering
parameter could in principle reflect within-replicate MCMC error rather
than genuine model miscalibration -- this script can't currently distinguish
the two; (2) the same replicate index reuses one seed to drive BOTH the
synthetic data generation AND the subsequent MCMC fit, and S1/S2 share the
same base_seed+r pairing -- neither breaks the per-scenario coverage
estimate's validity, but it means the two scenarios' replicate results are
not mutually independent draws (don't combine or compare them with an
independent-samples test), and a cleaner design would derive separate
data-generation and MCMC seeds per replicate.
"""

import os
import sys
import time
import json
import numpy as np
from scipy.stats import norm as _norm_dist
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import hawkes_maintenance_bayes as hmb


def _wilson_interval(n_covered, n, conf=0.95):
    """Wilson score interval for a binomial proportion -- unlike the naive
    Wald SE (sqrt(p(1-p)/n)), stays a proper non-degenerate interval when
    n_covered is 0 or n (see module docstring)."""
    if n == 0:
        return (float('nan'), float('nan'))
    z = _norm_dist.ppf(1 - (1 - conf) / 2)
    p = n_covered / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (max(0.0, center - half), min(1.0, center + half))


def _fit_one_replicate(sc_tag, TRUE, n_cycles, T_max, repair_times, n_iter, burnin, seed):
    """Simulate one dataset and fit it. Returns per-parameter covered booleans
    (mu0, alpha, beta, eta, rho_1, rho_2, ...) -- quiet version of
    hmb._coverage_check(), no printing (this runs inside worker processes).

    repair_times is a precomputed list (not the scenario's repair_fn lambda
    itself -- lambdas aren't picklable across ProcessPoolExecutor workers on
    Windows' spawn method, so the caller evaluates repair_fn(T_max) once and
    passes the plain result)."""
    np.random.seed(seed)
    sim_cycles = []
    for k in range(n_cycles):
        rep_times = repair_times
        ev, rep, T = hmb.simulate_hawkes_with_repair(
            TRUE['mu0'], TRUE['alpha'], TRUE['beta'], TRUE['rho'],
            repair_times=rep_times, T_max=T_max)
        sim_cycles.append({'id': k + 1, 'events': ev, 'repairs': rep, 'T': T})

    samples = hmb.gibbs_hawkes(sim_cycles, n_iter=n_iter, burnin=burnin,
                                mh_step=0.55, verbose=False)

    covered = {}
    for key in ('mu0', 'alpha', 'beta', 'eta'):
        v = np.array([s[key] for s in samples])
        lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
        covered[key] = bool(lo <= TRUE[key] <= hi)

    rho_mat = np.array([s['rho'] for s in samples])
    for r in range(rho_mat.shape[1]):
        v = rho_mat[:, r]
        lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
        covered[f'rho_{r+1}'] = bool(lo <= TRUE['rho'] <= hi)

    return sc_tag, seed, covered


def run_coverage_study(n_replicates=30, base_seed=10000, n_workers=None,
                        out_json='coverage_study_results.json'):
    if n_workers is None:
        n_workers = min(n_replicates * len(hmb._SCENARIOS), max(os.cpu_count() - 2, 1))

    tasks = []
    for sc in hmb._SCENARIOS:
        for r in range(n_replicates):
            seed = base_seed + r  # same seed reused across scenarios so S1/S2
            # datasets for "replicate r" are generated from the same draw of
            # the RNG stream position, keeping replicates comparable across
            # scenarios (not required for validity, just for symmetry)
            tasks.append((sc['tag'], sc['TRUE'], sc['n_cycles'], sc['T_max'],
                          sc['repair_fn'](sc['T_max']), sc['n_iter'], sc['burnin'], seed))

    print(f"Coverage study: {len(hmb._SCENARIOS)} scenarios x {n_replicates} "
          f"replicates = {len(tasks)} independent DA-Gibbs fits, "
          f"{n_workers} parallel workers")
    t0 = time.time()

    results = {sc['tag']: [] for sc in hmb._SCENARIOS}
    n_done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_fit_one_replicate, *t): t for t in tasks}
        for fut in as_completed(futures):
            sc_tag, seed, covered = fut.result()
            results[sc_tag].append({'seed': seed, 'covered': covered})
            n_done += 1
            elapsed = time.time() - t0
            print(f"  [{n_done}/{len(tasks)}] {sc_tag} seed={seed} done "
                  f"({elapsed:.0f}s elapsed)", flush=True)

    total_elapsed = time.time() - t0
    print(f"\nAll fits done in {total_elapsed:.1f}s")

    print(f"\n{'='*70}")
    print(f"COVERAGE STUDY RESULTS (N={n_replicates} replicates per scenario)")
    print(f"{'='*70}")
    summary = {}
    for sc in hmb._SCENARIOS:
        tag = sc['tag']
        reps = results[tag]
        params = list(reps[0]['covered'].keys())
        print(f"\n  Scenario {tag} ({sc['label']}):")
        print(f"  {'Param':10s}  {'Coverage':>10s}  {'Wilson 95% CI':>18s}  {'target':>8s}")
        print("  " + "-" * 56)
        summary[tag] = {}
        for p in params:
            n_cov = sum(1 for rep in reps if rep['covered'][p])
            rate = n_cov / len(reps)
            wlo, whi = _wilson_interval(n_cov, len(reps))
            summary[tag][p] = {'rate': rate, 'n_covered': n_cov, 'n': len(reps),
                                'wilson_lo': wlo, 'wilson_hi': whi}
            flag = '' if wlo <= 0.95 <= whi else '  <-- 95% target outside Wilson CI'
            print(f"  {p:10s}  {rate*100:8.1f}%  [{wlo*100:5.1f}%, {whi*100:5.1f}%]"
                  f"  {'95%':>8s}{flag}")

    with open(os.path.join(_HERE, out_json), 'w') as f:
        json.dump({'n_replicates': n_replicates, 'base_seed': base_seed,
                   'total_elapsed_s': total_elapsed, 'summary': summary,
                   'raw': results}, f, indent=2, default=str)
    print(f"\nSaved: {out_json}")
    return summary


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    run_coverage_study(n_replicates=N)
