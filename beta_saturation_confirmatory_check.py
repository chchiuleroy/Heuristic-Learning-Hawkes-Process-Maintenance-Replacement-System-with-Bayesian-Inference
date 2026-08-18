#!/usr/bin/env python3
"""
beta_saturation_confirmatory_check.py

2026-08-18: the one confirmatory experiment 小o proposed (2026-08-13 review of
the beta-saturation root-cause investigation, see [[project_hawkes_maintenance]])
and Roy never ran. Recap of what's at stake: the coverage study found beta's
95% CI badly under-covers in the S1 scenario (53.3% vs. nominal 95%). A
root-cause investigation found a plausible mechanism -- for beta -> large,
the compensator term beta*Lambda(beta) saturates to a constant (= event
count), so only the linear penalty -beta*sum(dt_off) still restrains beta,
and a Gibbs sweep that happens to assign very few/very-close-together
offspring events lets beta get pushed toward the prior upper bound (500).
小o reviewed this and found no code/formula bug on that derivation chain,
but explicitly said this only proves "the mechanism is mathematically
self-consistent and the code has no bug in it" -- NOT "this is what the true
posterior looks like, as opposed to DA-sampler mixing bias." The one
experiment that can actually tell the two apart:

  1. Run several DA-Gibbs chains on the SAME fixed dataset, started from
     deliberately dispersed beta values (low / mid / high) -- if chains
     from very different starting points still reliably land back near the
     true low-beta region, the earlier high-beta excursions look more like
     transient mixing behavior than a genuine competing mode. If high-start
     chains get stuck near the prior boundary, that's evidence of a real
     multi-modal target (or at least a strong DA-sampler-induced barrier).
  2. Compute an INDEPENDENT profile log-likelihood over a beta grid using
     the standard (non-DA) Hawkes process likelihood (Ogata 1981 form:
     L = sum_i log(lambda*(t_i)) - integral lambda*(t) dt) -- this never
     touches the branching assignment z at all, so it can't inherit any DA
     sampler pathology.

2026-08-18 CORRECTION (小o read-only review, after the first run -- see
[[concept_delegation_override]] case log): the module docstring originally
claimed here that a sharp profile-likelihood drop at high beta would
"provably" mean any DA chain settling there is a sampler artifact. That
claim is WRONG and has been removed. Profile likelihood (maximize over
nuisance params) and Bayesian marginalization (integrate over nuisance
params against their priors) are different nuisance-parameter-elimination
operations -- a profile-likelihood gap is not a posterior-odds ratio or
Bayes factor, and cannot by itself prove or disprove that a region carries
real posterior mass. What this script CAN legitimately show: whether the
(non-DA) likelihood itself has a genuine weakly-identified ridge in some
region of beta -- which is informative on its own, just not a verdict on
DA-sampler correctness. See the corrected synthesis in main() and
[[project_hawkes_maintenance]] for what this experiment actually
established vs. what it didn't.

Scope: S1 scenario only (TRUE beta=3.0, PRIOR['beta']=(0.5,500)), one fixed
dataset (seed=1, matching the "S1 seed=1" chain the original investigation
traced). rho is held fixed at its TRUE value (0.3) throughout -- S1 has 1
repair/cycle, unaffected by the earlier rho_r bug, and profiling over rho
too would add a 3rd dimension; 小o review flagged this as more than a
missing-parameter simplification -- fixing rho changes the nuisance-
parameter space itself, so the profile and the DA sampler's posterior
aren't directly comparable on that dimension either.
"""

import os
import sys
import json
import time
import numpy as np
from scipy.optimize import minimize

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import hawkes_maintenance_bayes as hmb

S1 = next(sc for sc in hmb._SCENARIOS if sc['tag'] == 'S1')
TRUE = S1['TRUE']
RHO_TRUE = TRUE['rho']


def make_fixed_dataset(seed=1):
    """One fixed S1 dataset, matching the 'S1 seed=1' chain the original
    beta-saturation investigation traced (see module docstring)."""
    np.random.seed(seed)
    repair_times = S1['repair_fn'](S1['T_max'])
    cycles = []
    for k in range(S1['n_cycles']):
        ev, rep, T = hmb.simulate_hawkes_with_repair(
            TRUE['mu0'], TRUE['alpha'], TRUE['beta'], TRUE['rho'],
            repair_times=repair_times, T_max=S1['T_max'])
        cycles.append({'id': k + 1, 'events': ev, 'repairs': rep, 'T': T})
    return cycles


def full_hawkes_loglik(mu0, alpha, beta, rho_val, cycles):
    """Standard (non-DA) Hawkes process log-likelihood (Ogata 1981 form):
        L = sum_i log(lambda*(t_i)) - integral_0^T lambda*(t) dt
    lambda*(t) = mu0 + sum_{t_j<t} alpha*exp(-beta*(t-t_j))*survival_factor(t_j,t)
    is fully determined by (mu0, alpha, beta, rho) directly -- no branching
    assignment z anywhere, so this cannot inherit any DA-sampler pathology.
    Reuses hmb.survival_factor()/hmb.compute_alpha_compensator() so the
    intensity/repair mechanics are IDENTICAL to what the DA-Gibbs sampler
    assumes (this is an independent likelihood evaluation, not an
    independent model).
    """
    total_ll = 0.0
    for c in cycles:
        events, repairs, T = c['events'], c['repairs'], c['T']
        rho_vec = np.full(len(repairs), rho_val)
        n = len(events)
        for i in range(n):
            lam = mu0
            for j in range(i):
                sf = hmb.survival_factor(events[j], events[i], repairs, rho_vec)
                lam += alpha * np.exp(-beta * (events[i] - events[j])) * sf
            total_ll += np.log(max(lam, 1e-300))
        total_ll -= mu0 * T + alpha * hmb.compute_alpha_compensator(
            events, repairs, rho_vec, beta, T)
    return total_ll


def profile_loglik_at_beta(beta, cycles, mu0_bounds, x0):
    """Profile-maximize full_hawkes_loglik over (mu0, alpha) at fixed beta,
    with alpha bounded to [0, beta*0.999) to respect the same eta=alpha/beta<1
    stationarity constraint the DA-Gibbs sampler's eta~U(0,1) prior enforces."""
    def neg_ll(x):
        mu0, alpha = x
        return -full_hawkes_loglik(mu0, alpha, beta, RHO_TRUE, cycles)
    bounds = [mu0_bounds, (1e-6, beta * 0.999)]
    res = minimize(neg_ll, x0=x0, bounds=bounds, method='L-BFGS-B')
    return -res.fun, res.x


def run_dispersed_init_chains(cycles, n_iter=6000, burnin=1500):
    """3 beta-init tiers x 3 seeds each = 9 chains on the SAME fixed dataset.

    2026-08-18 fix (小o review caught this): the first version reused the
    SAME 3 seeds [101,202,303] across all 3 tiers, so e.g. "low seed=101"
    and "mid seed=101" shared the identical RNG stream from np.random.seed
    onward -- that's common random numbers (a legitimate variance-reduction
    technique for paired comparisons), NOT independent chains. Each of the
    9 (tier, seed) cells now gets its own distinct seed so the 9 runs are
    genuinely independent draws, not 3 seed-paired triplets.
    """
    tiers = {'low': 1.0, 'mid': 5.0, 'high': 100.0}
    seeds_per_tier = {'low': [101, 102, 103], 'mid': [201, 202, 203], 'high': [301, 302, 303]}
    results = []
    for tier, beta_init in tiers.items():
        for seed in seeds_per_tier[tier]:
            np.random.seed(seed)
            t0 = time.time()
            post, diag = hmb.gibbs_hawkes(
                cycles, n_iter=n_iter, burnin=burnin, mh_step=0.55,
                verbose=False, return_diagnostics=True, beta_init=beta_init)
            elapsed = time.time() - t0
            beta_draws = np.array([s['beta'] for s in post])
            lo, hi = np.percentile(beta_draws, 2.5), np.percentile(beta_draws, 97.5)
            frac_high = float((beta_draws > 100).mean())
            row = {
                'tier': tier, 'beta_init': beta_init, 'seed': seed,
                'beta_mean': float(beta_draws.mean()),
                'beta_median': float(np.median(beta_draws)),
                'beta_ci_lo': float(lo), 'beta_ci_hi': float(hi),
                'covered_true_beta': bool(lo <= TRUE['beta'] <= hi),
                'frac_draws_beta_gt_100': frac_high,
                'split_rhat_beta': diag['split_rhat_beta'],
                'ess_beta': diag['ess_beta'],
                'elapsed_s': elapsed,
            }
            results.append(row)
            print(f"  [{tier:4s} init={beta_init:6.1f} seed={seed}] "
                  f"beta_mean={row['beta_mean']:8.2f}  median={row['beta_median']:8.2f}  "
                  f"95%CI=[{lo:7.2f},{hi:7.2f}]  covers_true={row['covered_true_beta']}  "
                  f"frac(beta>100)={frac_high:5.1%}  split_Rhat={diag['split_rhat_beta']:.3f}  "
                  f"ESS={diag['ess_beta']:.0f}  ({elapsed:.1f}s)")
    return results


def run_profile_likelihood(cycles, n_grid=40):
    """Log-spaced beta grid over the full prior range, profile-maximized
    over (mu0, alpha) at each point."""
    beta_grid = np.geomspace(hmb.PRIOR['beta'][0] + 0.01, hmb.PRIOR['beta'][1] - 1, n_grid)
    mu0_bounds = hmb.PRIOR['mu0']
    x0 = [TRUE['mu0'], TRUE['alpha']]  # warm-start from TRUE, re-used/updated as we walk the grid
    profile = []
    for beta in beta_grid:
        ll, xhat = profile_loglik_at_beta(beta, cycles, mu0_bounds, x0)
        profile.append({'beta': float(beta), 'profile_loglik': float(ll),
                         'mu0_hat': float(xhat[0]), 'alpha_hat': float(xhat[1])})
        x0 = list(xhat)  # warm-start next grid point from this one (grid is smooth in beta)
    return profile


def main():
    print("=" * 78)
    print("Beta saturation confirmatory experiment (S1 scenario, seed=1 fixed dataset)")
    print(f"TRUE: mu0={TRUE['mu0']}, alpha={TRUE['alpha']}, beta={TRUE['beta']}, "
          f"eta={TRUE['eta']:.4f}, rho={TRUE['rho']}")
    print("=" * 78)

    cycles = make_fixed_dataset(seed=1)
    n_events = sum(len(c['events']) for c in cycles)
    print(f"\nFixed dataset: {len(cycles)} cycles, {n_events} events total")

    print("\n[1] Dispersed-init multi-chain experiment (3 tiers x 3 DISTINCT seeds each = "
          "9 chains, no seed reuse across tiers -- 2026-08-18 fix, see module docstring)...")
    chain_results = run_dispersed_init_chains(cycles)

    print("\n[2] Independent profile log-likelihood over beta grid (non-DA, no z)...")
    t0 = time.time()
    profile = run_profile_likelihood(cycles)
    print(f"  done in {time.time()-t0:.1f}s")
    best = max(profile, key=lambda r: r['profile_loglik'])
    print(f"  Profile log-lik peak at beta={best['beta']:.3f} "
          f"(mu0_hat={best['mu0_hat']:.3f}, alpha_hat={best['alpha_hat']:.3f}, "
          f"loglik={best['profile_loglik']:.3f})")
    # nearest grid point to TRUE beta for a direct comparison
    nearest = min(profile, key=lambda r: abs(r['beta'] - TRUE['beta']))
    high_region = [r for r in profile if r['beta'] > 100]
    best_high = max(high_region, key=lambda r: r['profile_loglik'])
    print(f"  Profile log-lik near TRUE beta={TRUE['beta']} "
          f"(nearest grid point beta={nearest['beta']:.3f}): {nearest['profile_loglik']:.3f}")
    print(f"  Best profile log-lik in beta>100 region: {best_high['profile_loglik']:.3f} "
          f"at beta={best_high['beta']:.3f}  (drop vs. peak: "
          f"{best['profile_loglik']-best_high['profile_loglik']:.3f} log-lik units)")

    print("\n[3] Synthesis (2026-08-18, corrected per 小o read-only review -- see "
          "[[concept_delegation_override]] case log; the first version of this synthesis "
          "treated the profile-likelihood gap as if it settled whether DA draws are correct, "
          "which is invalid -- profiling and Bayesian marginalization eliminate nuisance "
          "params differently, so a profile-likelihood gap is not a posterior-odds ratio):")
    n_chains_stuck_high = sum(1 for r in chain_results if r['frac_draws_beta_gt_100'] > 0.3)
    n_chains_cover_true = sum(1 for r in chain_results if r['covered_true_beta'])
    print(f"  {n_chains_stuck_high}/9 chains spent >30% of draws with beta>100")
    print(f"  {n_chains_cover_true}/9 chains' 95% CI covers TRUE beta={TRUE['beta']}")
    eta_hat_high = best_high['alpha_hat'] / best_high['beta']
    print(f"  At the best high-beta profile point (beta={best_high['beta']:.1f}), "
          f"alpha_hat={best_high['alpha_hat']:.4f} -> eta_hat=alpha_hat/beta={eta_hat_high:.4f} "
          f"-- the branching ratio (the sampler's own excitation-strength parameter) has been "
          f"optimized down to nearly 0, i.e. this is close to the no-excitation Poisson "
          f"sub-model, not a genuine 'fast-decay Hawkes' competing mode. Once excitation is "
          f"off, beta drops out of the likelihood almost entirely, which is WHY the profile "
          f"flattens there -- a weak-identification ridge near the no-excitation boundary, not "
          f"two modes of comparable strength.")
    print("  What this experiment DOES establish: the true (non-DA, no-z) likelihood has a "
          "genuine, explainable weakly-identified ridge near vanishing excitation -- so "
          "'chains just got stuck at a bad starting point' is not by itself a sufficient "
          "explanation for the high-beta excursions.")
    print("  What this experiment does NOT establish: whether the DA-Gibbs chains' high-beta "
          "draws track the true marginal posterior (profile != posterior; would need an "
          "independent direct-posterior method -- HMC/slice/SMC on the same no-z likelihood -- "
          "to actually compare), or whether this ridge explains the original N=30 cross-dataset "
          "coverage deficiency (a same-dataset multi-chain check answers a different question "
          "than frequentist coverage across independently generated datasets; Bayesian credible "
          "intervals also aren't guaranteed nominal frequentist coverage even for a correct "
          "sampler -- Simulation-Based Calibration would be the right tool for that question).")

    out = {
        'true_params': TRUE, 'n_events': n_events, 'n_cycles': len(cycles),
        'dispersed_init_chains': chain_results, 'profile_likelihood': profile,
    }
    out_path = os.path.join(_HERE, 'beta_saturation_confirmatory_check_results.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
