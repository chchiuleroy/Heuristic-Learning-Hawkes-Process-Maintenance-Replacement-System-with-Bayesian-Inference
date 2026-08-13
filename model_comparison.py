#!/usr/bin/env python3
"""
model_comparison.py
WAIC/LOO comparison: full cross-excitation K=3 Hawkes model vs. a restricted
model with no cross-type excitation (eta_kj=0 for k!=j).

2026-08-13 (Roy decision, see [[project_hawkes_maintenance]]): addresses the
README "Known Limitations" note that the multivariate branching-ratio
"significance" calls (DV<-LPS, DV<-Towers) rest on a 95% CI excluding 0,
which is a weak signal since eta_kj has support on (0,1) by prior
construction -- a positive-support parameter's CI essentially always
excludes 0 at typical sample sizes. Formal model comparison (does the data
actually prefer the model WITH cross-excitation over one without?) is a
more defensible test than eyeballing whether a CI touches zero.

Unit of comparison: CYCLE (there are only 4). Individual events within a
cycle are NOT exchangeable under a self-exciting process -- that
non-independence is the entire point of the model -- so per-event
"observations" would violate the assumption LOO-CV/WAIC's leave-one-out
framing relies on. Cycles (separated maintenance periods) are the closest
thing to independent replicate units this dataset has. With only 4 units,
treat Pareto-k diagnostics and LOO/WAIC standard errors as indicative, not
asymptotically reliable -- reported explicitly, not glossed over.
"""

import os
import sys
import time
import json
import numpy as np
import arviz as az
from scipy.special import logsumexp
from concurrent.futures import ProcessPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import hawkes_multivariate as hmv


def _fit(restrict_diagonal, n_iter, burnin, mh_step, seed):
    np.random.seed(seed)
    cycles = hmv.load_multivariate_cycles(hmv.CSV_PATH, cross_deb_hr=2/60, verbose=False)
    samples = hmv.gibbs_multivariate(cycles, n_iter=n_iter, burnin=burnin,
                                      mh_step=mh_step, verbose=False,
                                      restrict_diagonal=restrict_diagonal)
    return samples, cycles


def _refit_leave_one_cycle_out(restrict_diagonal, cycles, held_out_idx,
                                n_iter, burnin, mh_step, seed):
    """Genuine leave-one-cycle-out CV: refit on the OTHER 3 cycles, then
    evaluate the proper Bayesian log posterior predictive density of the
    held-out cycle -- log(mean_s exp(loglik(held_out | draw_s))), via
    logsumexp for numerical stability, NOT log-lik at a single plug-in
    point estimate (that would understate genuine predictive uncertainty).

    This is the answer to PSIS-LOO's unreliability at n=4 (see module
    docstring / README): no importance-sampling approximation, no Pareto-k
    stability assumption -- just a direct refit-and-score, which is exactly
    what LOO-CV means at heart. More expensive (4 refits per model instead
    of 1 fit + an approximation), but trustworthy at this small n.
    """
    train_cycles = [c for i, c in enumerate(cycles) if i != held_out_idx]
    held_out = cycles[held_out_idx]
    np.random.seed(seed)
    samples = hmv.gibbs_multivariate(train_cycles, n_iter=n_iter, burnin=burnin,
                                      mh_step=mh_step, verbose=False,
                                      restrict_diagonal=restrict_diagonal)
    ll_draws = np.array([
        hmv.log_likelihood_multivariate_cycle(s['mu'], s['eta'], s['beta'], held_out)
        for s in samples
    ])
    lpd = logsumexp(ll_draws) - np.log(len(ll_draws))
    return held_out_idx, float(lpd), ll_draws


def run_loo_cv(n_iter=3000, burnin=800, mh_step=0.40, seed=2024,
               out_json='model_comparison_loocv_results.json'):
    """Brute-force leave-one-cycle-out CV for both models -- the reliable
    alternative to PSIS-LOO at n=4 cycles (see run_comparison()'s docstring
    for why PSIS-LOO's Pareto-k diagnostics fail badly at this sample size).
    """
    t0 = time.time()
    cycles = hmv.load_multivariate_cycles(hmv.CSV_PATH, cross_deb_hr=2/60, verbose=False)
    n_cycles = len(cycles)

    tasks = []
    for restrict in (False, True):
        for held_out_idx in range(n_cycles):
            tasks.append((restrict, held_out_idx))

    print(f"Leave-one-cycle-out CV: {n_cycles} cycles x 2 models = "
          f"{len(tasks)} independent refits (n_iter={n_iter}, burnin={burnin})")

    results = {False: {}, True: {}}
    with ProcessPoolExecutor(max_workers=min(len(tasks), max(os.cpu_count() - 2, 1))) as ex:
        futures = {
            ex.submit(_refit_leave_one_cycle_out, restrict, cycles, idx,
                      n_iter, burnin, mh_step, seed + idx): (restrict, idx)
            for restrict, idx in tasks
        }
        n_done = 0
        for fut in futures:
            restrict, idx = futures[fut]
            held_idx, lpd, ll_draws = fut.result()
            results[restrict][held_idx] = {'lpd': lpd, 'll_draws': ll_draws.tolist()}
            n_done += 1
            label = 'restricted' if restrict else 'full'
            print(f"  [{n_done}/{len(tasks)}] {label} held-out cycle {held_idx+1}: "
                  f"lpd={lpd:.2f} ({time.time()-t0:.0f}s elapsed)", flush=True)

    elpd_full = sum(results[False][i]['lpd'] for i in range(n_cycles))
    elpd_restr = sum(results[True][i]['lpd'] for i in range(n_cycles))
    per_cycle_full = [results[False][i]['lpd'] for i in range(n_cycles)]
    per_cycle_restr = [results[True][i]['lpd'] for i in range(n_cycles)]
    diffs = np.array(per_cycle_full) - np.array(per_cycle_restr)
    elapsed = time.time() - t0

    print(f"\n{'='*70}")
    print("GENUINE LEAVE-ONE-CYCLE-OUT CV RESULTS (n=4, no PSIS approximation)")
    print(f"{'='*70}")
    print(f"  Sum of held-out log predictive density (higher = better):")
    print(f"    FULL (cross-excitation):        {elpd_full:.2f}")
    print(f"    RESTRICTED (diagonal-only):     {elpd_restr:.2f}")
    print(f"    Difference (full - restricted): {elpd_full - elpd_restr:.2f}")
    print(f"\n  Per-cycle held-out lpd (full vs restricted, diff):")
    for i in range(n_cycles):
        print(f"    Cycle {i+1}: full={per_cycle_full[i]:8.2f}  "
              f"restricted={per_cycle_restr[i]:8.2f}  diff={diffs[i]:+8.2f}")
    print(f"\n  Sign consistency: full model wins in "
          f"{int((diffs > 0).sum())}/{n_cycles} cycles")
    print(f"\nTotal wall time: {elapsed:.1f}s")

    out = {
        'n_iter': n_iter, 'burnin': burnin, 'seed': seed, 'elapsed_s': elapsed,
        'elpd_full': elpd_full, 'elpd_restricted': elpd_restr,
        'elpd_diff': elpd_full - elpd_restr,
        'per_cycle_full': per_cycle_full, 'per_cycle_restricted': per_cycle_restr,
        'raw': {'full': results[False], 'restricted': results[True]},
    }
    with open(os.path.join(_HERE, out_json), 'w') as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved: {out_json}")
    return out


def _pointwise_loglik(samples, cycles, thin=10):
    """(n_draws_thinned, n_cycles) log-lik matrix for WAIC/LOO."""
    thinned = samples[::thin]
    n_cycles = len(cycles)
    ll = np.zeros((len(thinned), n_cycles))
    for s_idx, s in enumerate(thinned):
        for c_idx, cyc in enumerate(cycles):
            ll[s_idx, c_idx] = hmv.log_likelihood_multivariate_cycle(
                s['mu'], s['eta'], s['beta'], cyc)
    return ll


def run_comparison(n_iter=10000, burnin=2000, mh_step=0.40, seed=2024, thin=10,
                    out_json='model_comparison_results.json'):
    t0 = time.time()
    print("Fitting FULL (cross-excitation) and RESTRICTED (diagonal-only) "
          "models in parallel...")
    with ProcessPoolExecutor(max_workers=2) as ex:
        fut_full = ex.submit(_fit, False, n_iter, burnin, mh_step, seed)
        fut_restr = ex.submit(_fit, True, n_iter, burnin, mh_step, seed)
        samples_full, cycles = fut_full.result()
        samples_restr, _ = fut_restr.result()
    print(f"Both fits done ({time.time()-t0:.1f}s). "
          f"{len(samples_full)} full / {len(samples_restr)} restricted "
          f"posterior draws.")

    print(f"\nComputing pointwise (per-cycle) log-likelihood, thin={thin}...")
    t1 = time.time()
    ll_full  = _pointwise_loglik(samples_full,  cycles, thin=thin)
    ll_restr = _pointwise_loglik(samples_restr, cycles, thin=thin)
    print(f"  done ({time.time()-t1:.1f}s), log-lik matrix shape {ll_full.shape}")

    # arviz expects (chain, draw, *obs_dims) -- wrap as a single chain.
    idata_full = az.from_dict({
        'posterior': {
            'mu':   np.array([s['mu'] for s in samples_full[::thin]])[None, ...],
            'beta': np.array([s['beta'] for s in samples_full[::thin]])[None, ...],
        },
        'log_likelihood': {'cycle': ll_full[None, ...]},
    })
    idata_restr = az.from_dict({
        'posterior': {
            'mu':   np.array([s['mu'] for s in samples_restr[::thin]])[None, ...],
            'beta': np.array([s['beta'] for s in samples_restr[::thin]])[None, ...],
        },
        'log_likelihood': {'cycle': ll_restr[None, ...]},
    })

    loo_full  = az.loo(idata_full,  var_name='cycle', pointwise=True)
    loo_restr = az.loo(idata_restr, var_name='cycle', pointwise=True)

    print(f"\n{'='*70}")
    print("LOO (PSIS leave-one-cycle-out) RESULTS")
    print(f"{'='*70}")
    print(f"\nFULL model (cross-excitation):\n{loo_full}")
    print(f"\nRESTRICTED model (diagonal-only, no cross-excitation):\n{loo_restr}")

    print(f"\nPareto-k diagnostics (n=4 cycles -- treat as indicative, "
          f"NOT asymptotically reliable at this sample size):")
    print(f"  FULL:       {np.asarray(loo_full.pareto_k).round(3)}")
    print(f"  RESTRICTED: {np.asarray(loo_restr.pareto_k).round(3)}")

    comp = az.compare({'full_cross_excitation': idata_full,
                        'restricted_diagonal_only': idata_restr})
    print(f"\n{'='*70}")
    print("MODEL COMPARISON (az.compare)")
    print(f"{'='*70}")
    print(comp)

    elapsed = time.time() - t0
    print(f"\nTotal wall time: {elapsed:.1f}s")

    # Also report posterior mean eta matrix off-diagonal entries for context
    eta_full_mean = np.array([s['eta'] for s in samples_full]).mean(axis=0)
    print(f"\nFULL model posterior mean eta_kj (row=sink, col=source):")
    print(np.round(eta_full_mean, 4))

    out = {
        'n_iter': n_iter, 'burnin': burnin, 'thin': thin, 'seed': seed,
        'elapsed_s': elapsed,
        'loo_full': str(loo_full), 'loo_restricted': str(loo_restr),
        'pareto_k_full': np.asarray(loo_full.pareto_k).tolist(),
        'pareto_k_restricted': np.asarray(loo_restr.pareto_k).tolist(),
        'compare': comp.to_dict() if hasattr(comp, 'to_dict') else str(comp),
        'eta_full_mean': eta_full_mean.tolist(),
    }
    with open(os.path.join(_HERE, out_json), 'w') as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved: {out_json}")
    return comp, loo_full, loo_restr


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'loocv'
    if mode == 'psis':
        run_comparison()
    elif mode == 'loocv':
        run_loo_cv()
    else:
        print(f"Unknown mode {mode!r}; use 'psis' or 'loocv'")
        sys.exit(1)
