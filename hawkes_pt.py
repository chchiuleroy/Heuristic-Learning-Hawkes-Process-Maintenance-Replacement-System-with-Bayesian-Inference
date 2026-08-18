#!/usr/bin/env python3
"""
hawkes_pt.py
Parallel Tempering DA-Gibbs for Hawkes Maintenance Model (MetroPT-3 data)

Architecture:
  - K temperature chains with geometric ladder
  - Each chain: DA-Gibbs (branching z + conjugate mu0/eta + MH beta)
  - Adjacent-chain replica exchange every swap_interval steps
  - Multiple PT replicas in parallel via ProcessPoolExecutor

The tempered target flattens the likelihood:
  log pi_{T_k}(theta | data) = (1/T_k) * log L(data | theta) + log prior(theta)

High-T chains explore freely -> swap good modes to cold chain.

2026-08-12 swap-ratio fix (Geyer 1991 "complete data exchange"):
  Steps 1-4 of _gibbs_step all consistently temper the COMPLETE-DATA
  (theta, z) density: Step 1 raises the branching weights to inv_temp
  before renormalizing, and Steps 2-4's Gamma/MH conditionals scale their
  sufficient statistics by inv_temp -- so the within-chain kernel is an
  exact Gibbs sampler for pi_k(theta, z) ~ [p(data, z | theta)]^(1/T_k) *
  prior(theta) (verified: at T=1 this reduces exactly to the true
  posterior, matching the classical Tanner-Wong Data Augmentation result).
  The swap step previously used the MARGINAL Hawkes likelihood (z summed
  out) to compare theta_i, theta_j -- but summing z out AFTER tempering
  is not the same object as tempering the marginal likelihood directly
  (Jensen: sum_z f(z)^(1/T) != (sum_z f(z))^(1/T) for T != 1), so the swap
  was using the wrong density for what the within-chain kernels actually
  target. Fixed by making z part of each chain's persistent state and
  swapping the full (theta, z) pair using log_complete_data_ll() at each
  side's own inv_temp -- the standard "complete data exchange" swap for
  PT with data augmentation (Geyer, 1991, "Markov chain Monte Carlo
  maximum likelihood"; the general principle -- augmented-state swaps
  must exchange the complete configuration, not just theta -- is also
  standard in Metropolis-coupled MCMC / MC^3 for auxiliary-variable
  models). All priors here are flat/uniform indicators, so prior(theta)
  raised to any positive power is unchanged -- whether the prior itself
  is "tempered" is moot for this model.
"""

import os
import sys
import json
import numpy as np
from scipy.stats import gamma as gamma_dist
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))

# ======================================================================
# DATA (load MetroPT cycles from JSON)
# ======================================================================

def load_cycles(path):
    # NOTE: reads the pre-extracted metropt_cycles.json rather than the raw
    # CSV, so it silently reuses whatever event definition/debounce that file
    # was last saved with (currently: hawkes_metropt.py's
    # save_cycles_json(), run as part of its own main()). Re-run
    # hawkes_metropt.py first if the extraction logic there changes, or this
    # script will keep using stale event data without any warning.
    with open(path) as f:
        raw = json.load(f)
    cycles = []
    for c in raw:
        cycles.append({
            'id': c['id'],
            'events': np.array(c['events']),
            'repairs': np.array(c['repairs']),
            'T': c['T'],
        })
    return cycles

CYCLES = load_cycles(os.path.join(_HERE, 'metropt_cycles.json'))
PRIOR  = {'mu0': (0.001, 20.0), 'beta': (0.05, 200.0)}


# ======================================================================
# SELF-REGULATING ALPHA HELPERS
# ======================================================================

class _WelfordVec:
    """Welford online estimator: element-wise mean and variance."""
    def __init__(self, dim):
        self.n    = 0
        self.mean = np.zeros(dim)
        self.M2   = np.zeros(dim)

    def update(self, x):
        self.n += 1
        d1 = x - self.mean
        self.mean += d1 / self.n
        self.M2   += d1 * (x - self.mean)

    @property
    def var(self):
        return self.M2 / max(self.n - 1, 1) + 1e-12

    def reset_mean(self, x, trust_n=50):
        """Update mean to x; compress history to trust_n pseudo-samples.

        2026-08-18 fix (was a known low-priority gap, see
        [[concept_self_regulating_annealing]]): M2 previously wasn't
        adjusted when mean jumped (e.g. after a replica swap), leaving
        Welford's invariant "M2 = sum of squared deviations from
        self.mean" silently violated for the n historical samples --
        var() would then be computed as if M2 had been accumulated
        around the NEW mean when it was actually accumulated around the
        OLD one. Fixed with the exact parallel-variance identity
        sum((x_i-c)^2) = sum((x_i-mean)^2) + n*(mean-c)^2, valid for any
        constant c (Chan et al. 1979) -- recenters M2 onto the new mean
        first, using the OLD n and OLD mean, before compressing history.
        Only affects warmup step-size adaptation efficiency, not
        draws-phase correctness (the frozen draws-phase alpha doesn't
        call this).
        """
        if self.n > 0:
            self.M2 = self.M2 + self.n * (self.mean - x) ** 2
        self.mean = x.copy()
        if self.n > trust_n:
            self.M2 = self.M2 * (trust_n - 1) / (self.n - 1)
            self.n  = trust_n


def _self_reg_alpha(sv, wv, nu=5.0):
    """alpha(d^2) step-size scaling; sv = current state vector, wv = _WelfordVec."""
    if wv.n < 10:
        return 1.0
    d2  = float(np.sum((sv - wv.mean) ** 2 / wv.var))
    dim = len(sv)
    return float(np.clip(np.sqrt((nu + d2) / (nu + dim)), 0.1, 3.0))


# ======================================================================
# LOG-LIKELIHOOD COMPONENTS
# ======================================================================

def compute_alpha_compensator(events, beta, T):
    """Compensator per unit alpha (no repairs case)."""
    return float(np.sum((1.0 - np.exp(-beta * (T - events))) / beta))


def log_likelihood_hawkes(mu0, eta, beta, cycles):
    """
    Full (marginal, z integrated out) log-likelihood for Hawkes process (no
    repairs). No longer used by the PT sampler itself (see module docstring
    -- replica-exchange swaps now use log_complete_data_ll() instead); kept
    as a standalone reference/diagnostic (e.g. for a future WAIC/marginal-
    likelihood check against the complete-data-based posterior).
    """
    alpha = eta * beta
    ll = 0.0
    for c in cycles:
        events = c['events']
        T = c['T']
        N = len(events)
        if N == 0:
            ll += -mu0 * T
            continue

        # log intensity at each event
        for i in range(N):
            lam_i = mu0
            for j in range(i):
                lam_i += alpha * np.exp(-beta * (events[i] - events[j]))
            if lam_i <= 0:
                return -np.inf
            ll += np.log(lam_i)

        # compensator
        ll -= mu0 * T
        ll -= alpha * compute_alpha_compensator(events, beta, T)

    return ll


def log_beta_conditional(beta_val, eta, total_n_off, total_dt_off, cycles, beta_range):
    """Complete-data (z-conditional) log-density for beta, using the current
    branching assignment's sufficient statistics. This must match the target
    the rest of the Gibbs sweep (mu0, eta) is conditioned on -- NOT the
    marginal Hawkes likelihood, which ignores the current z entirely."""
    if not (beta_range[0] < beta_val < beta_range[1]):
        return -np.inf
    alpha_val = eta * beta_val
    Lambda_total = sum(compute_alpha_compensator(c['events'], beta_val, c['T']) for c in cycles)
    return (total_n_off * np.log(beta_val)
            - beta_val * total_dt_off
            - alpha_val * Lambda_total)


def log_complete_data_ll(mu0, eta, beta, z_cache, cycles):
    """Complete-data log-likelihood log p(data, z | theta) for a FIXED
    branching assignment z_cache (one int array per cycle: 0=background,
    k=index+1 of the parent event within that cycle). This is what
    _gibbs_step's Steps 1-4 actually target (see module docstring) -- the
    correct density for replica-exchange swap acceptance, unlike the
    marginal log_likelihood_hawkes() which integrates z out."""
    if mu0 <= 0 or beta <= 0:
        return -np.inf
    alpha = eta * beta
    if alpha <= 0:
        return -np.inf
    ll = 0.0
    for c, z in zip(cycles, z_cache):
        events = c['events']
        T = c['T']
        n_bg = int(np.sum(z == 0))
        off_mask = z > 0
        n_off = int(off_mask.sum())
        if n_off > 0:
            dt = events[off_mask] - events[z[off_mask] - 1]
            ll += n_off * np.log(alpha) - beta * dt.sum()
        ll += n_bg * np.log(mu0)
        ll -= mu0 * T
        ll -= alpha * compute_alpha_compensator(events, beta, T)
    return ll


# ======================================================================
# DA-GIBBS STEP (one iteration at temperature T)
# ======================================================================

def _gibbs_step(mu0, eta, beta, cycles, inv_temp, mh_step, rng):
    """
    One DA-Gibbs iteration at inverse temperature inv_temp = 1/T.
    Returns updated (mu0, eta, beta, z_cache, mh_accepted). z_cache is this
    sweep's freshly-drawn branching assignment (one int array per cycle) --
    needed by the caller for replica-exchange swaps, see module docstring.
    mh_step is the CALLER's fully-resolved beta-proposal step size (already
    includes the Self-Regulating alpha scaling, which the caller freezes
    after warmup -- see _run_pt_replica, 2026-08-12 fix).
    """
    alpha = eta * beta
    total_T = sum(c['T'] for c in cycles)

    total_n_bg = 0
    total_n_off = 0
    total_dt_off = 0.0
    total_Lambda = 0.0
    z_cache = []

    # Step 1: sample branching assignment z (at temperature)
    for c in cycles:
        events = c['events']
        T = c['T']
        N = len(events)
        z = np.zeros(N, dtype=int)

        for i in range(N):
            # Log-domain weights, tempered BEFORE normalizing/exponentiating
            # (2026-08-12 fix, 小o review): the previous version floored
            # linear-scale weights to 1e-15 before raising to inv_temp, which
            # inflates the floor itself at high T -- e.g. a genuinely
            # negligible parent (true weight ~1e-20) got floored UP to
            # 1e-15 and THEN raised to inv_temp=0.2, landing at ~1e-3, no
            # longer negligible relative to the other candidates. Working in
            # log-space and tempering the log-weights directly avoids ever
            # needing a floor, since log-sum-exp normalization handles
            # arbitrarily small true weights without underflow.
            logw = np.empty(i + 1)
            logw[0] = np.log(mu0)
            for j in range(i):
                logw[j + 1] = np.log(alpha) - beta * (events[i] - events[j])
            logw *= inv_temp
            w = np.exp(logw - logw.max())
            w /= w.sum()
            z_i = rng.choice(len(w), p=w)
            z[i] = z_i
            if z_i == 0:
                total_n_bg += 1
            else:
                total_n_off += 1
                total_dt_off += events[i] - events[z_i - 1]

        z_cache.append(z)
        total_Lambda += compute_alpha_compensator(events, beta, T)

    # Step 2: sample mu0 | z  ~  TruncGamma(1+n_bg, 1/T_total)
    # Tempered: shape scales with inv_temp
    shape_mu = 1.0 + inv_temp * total_n_bg
    scale_mu = 1.0 / (inv_temp * total_T + 1e-12)
    mu0_new = _sample_trunc_gamma(shape_mu, scale_mu, PRIOR['mu0'][0], PRIOR['mu0'][1], rng)
    if mu0_new is not None:
        mu0 = mu0_new

    # Step 3: sample eta | z, beta
    shape_eta = 1.0 + inv_temp * total_n_off
    scale_eta = 1.0 / (inv_temp * beta * total_Lambda + 1e-12)
    eta_new = _sample_trunc_gamma(shape_eta, scale_eta, 1e-6, 1.0 - 1e-6, rng)
    if eta_new is not None:
        eta = eta_new
    alpha = eta * beta

    # Step 4: MH for beta (tempered acceptance), complete-data conditional --
    # must use the SAME z-derived statistics (total_n_off, total_dt_off) as
    # Steps 2-3, not the marginal Hawkes likelihood (which is blind to the
    # current branching assignment and targets a different distribution).
    # Proposal is symmetric in log(beta), not beta, at any temperature, so the
    # Hastings/Jacobian correction log(beta_prop/beta) is added untempered.
    beta_prop = beta * np.exp(mh_step * rng.standard_normal())
    if PRIOR['beta'][0] < beta_prop < PRIOR['beta'][1]:
        lp_curr = log_beta_conditional(beta, eta, total_n_off, total_dt_off, cycles, PRIOR['beta'])
        lp_prop = log_beta_conditional(beta_prop, eta, total_n_off, total_dt_off, cycles, PRIOR['beta'])

        # Tempered log-ratio
        log_r = inv_temp * (lp_prop - lp_curr) + np.log(beta_prop / beta)
        mh_accepted = 0
        if np.log(rng.uniform()) < log_r:
            beta = beta_prop
            mh_accepted = 1
    else:
        mh_accepted = 0

    return mu0, eta, beta, z_cache, mh_accepted


def _sample_trunc_gamma(shape, scale, lo, hi, rng):
    """Draw from Gamma(shape, scale) truncated to [lo, hi]."""
    p_lo = gamma_dist.cdf(lo, a=shape, scale=scale)
    p_hi = gamma_dist.cdf(hi, a=shape, scale=scale)
    gap = p_hi - p_lo
    if gap < 1e-14:
        return (lo + hi) * 0.5
    u = rng.uniform(p_lo, p_hi)
    u = np.clip(u, 1e-15, 1 - 1e-15)
    return float(gamma_dist.ppf(u, a=shape, scale=scale))


# ======================================================================
# SINGLE PT REPLICA
# ======================================================================

def _run_pt_replica(seed, n_warmup, n_draws, temps, swap_interval, mh_step):
    """
    Run one PT replica: K temperature chains with periodic swaps.
    Returns draws from cold chain (T=1), plus per-pair swap acceptance
    rates (length K-1, pair i = rungs i,i+1) for the DRAWS phase and,
    separately, the WARMUP phase -- the aggregate swap_rate alone can look
    healthy while one specific pair is near zero, which is exactly the
    failure mode a too-coarse ladder produces; and pooling warmup with
    draws lets init/adaptation transients pollute what should be a
    steady-state read (both issues found in 小o review, 2026-08-13).
    """
    rng = np.random.default_rng(seed)
    K = len(temps)
    inv_temps = 1.0 / np.array(temps)
    cycles = CYCLES

    # Initialize K chains
    mu0s  = np.full(K, 0.5)
    etas  = np.full(K, 0.3)
    betas = np.full(K, 5.0)

    # Per-chain Welford trackers for Self-Reg α: state = (log_mu0, eta, log_beta)
    wvs = [_WelfordVec(3) for _ in range(K)]

    # Perturb initial states
    for k in range(K):
        mu0s[k]  = rng.uniform(0.1, 2.0)
        etas[k]  = rng.uniform(0.1, 0.8)
        betas[k] = rng.uniform(1.0, 20.0)

    n_total = n_warmup + n_draws
    draws = np.zeros((n_draws, 4))  # mu0, alpha, beta, eta
    n_swaps_attempted = 0
    n_swaps_accepted = 0
    # Per-pair counts (pair i = rungs i,i+1), separate from the aggregate
    # rate above: a healthy AGGREGATE rate can hide one pair near zero,
    # which is exactly the failure mode a coarse ladder produces (see
    # 2026-08-13 diagnostic note below _run_pt_replica). Warmup and draws
    # are tracked SEPARATELY (小o review, 2026-08-13): pooling them lets
    # warmup transients/init bias -- different mode occupancy, adaptive
    # step-size still moving -- pollute a ladder diagnostic that should
    # reflect steady-state behavior. Only the draws-phase numbers are a
    # trustworthy read on the actual sampling regime.
    pair_attempted_warmup = np.zeros(K - 1, dtype=int)
    pair_accepted_warmup = np.zeros(K - 1, dtype=int)
    pair_attempted_draws = np.zeros(K - 1, dtype=int)
    pair_accepted_draws = np.zeros(K - 1, dtype=int)
    mh_acc_total = np.zeros(K, dtype=int)

    t0 = time.time()

    zs = [None] * K            # this sweep's z per chain, needed by the swap step below
    frozen_alpha = np.ones(K)  # Self-Reg alpha, frozen once warmup ends (see below)

    for it in range(n_total):
        # --- Run one Gibbs step for each temperature chain ---
        # Self-Regulating alpha (2026-08-12 fix, see module docstring
        # "Self-Regulating detailed-balance fix"): letting alpha keep
        # varying with the chain's state DURING the draws actually used for
        # inference makes the proposal scale state-dependent, which needs a
        # Hastings correction a first attempt at deriving got wrong badly
        # enough to blow sigma up to ~1e45 in testing -- not a safe thing to
        # hand-derive per script. Instead: let alpha keep adapting during
        # warmup exactly as before, then FREEZE it to a plain constant for
        # every draws-phase iteration. A frozen scale needs no Hastings
        # correction beyond the existing log-Jacobian term (mh_step is then
        # just an ordinary fixed-step log-normal RW).
        for k in range(K):
            if it < n_warmup:
                sv = np.array([np.log(max(mu0s[k], 1e-12)), etas[k], np.log(betas[k])])
                frozen_alpha[k] = _self_reg_alpha(sv, wvs[k])
            mu0s[k], etas[k], betas[k], zs[k], mh_acc = _gibbs_step(
                mu0s[k], etas[k], betas[k], cycles,
                inv_temps[k], mh_step * frozen_alpha[k], rng
            )
            mh_acc_total[k] += mh_acc
            if it < n_warmup:
                wvs[k].update(np.array([np.log(max(mu0s[k], 1e-12)), etas[k], np.log(betas[k])]))

        # --- Replica exchange ("complete data exchange", Geyer 1991): swap
        # the FULL (theta, z) state and evaluate acceptance with the
        # complete-data likelihood -- see module docstring for why this
        # must match the within-chain kernel's actual target, not the
        # marginal Hawkes likelihood. ---
        if (it + 1) % swap_interval == 0:
            pairs = list(range(K - 1))
            if rng.uniform() < 0.5:
                pairs = pairs[::-1]

            in_warmup = it < n_warmup
            for i in pairs:
                j = i + 1
                n_swaps_attempted += 1
                if in_warmup:
                    pair_attempted_warmup[i] += 1
                else:
                    pair_attempted_draws[i] += 1

                ll_i = log_complete_data_ll(mu0s[i], etas[i], betas[i], zs[i], cycles)
                ll_j = log_complete_data_ll(mu0s[j], etas[j], betas[j], zs[j], cycles)

                if np.isfinite(ll_i) and np.isfinite(ll_j):
                    log_swap = (inv_temps[i] - inv_temps[j]) * (ll_j - ll_i)
                    if np.log(rng.uniform()) < log_swap:
                        mu0s[i], mu0s[j] = mu0s[j], mu0s[i]
                        etas[i], etas[j] = etas[j], etas[i]
                        betas[i], betas[j] = betas[j], betas[i]
                        zs[i], zs[j] = zs[j], zs[i]
                        for _k in (i, j):
                            _sv = np.array([np.log(max(mu0s[_k], 1e-12)), etas[_k], np.log(betas[_k])])
                            wvs[_k].reset_mean(_sv)
                        n_swaps_accepted += 1
                        if in_warmup:
                            pair_accepted_warmup[i] += 1
                        else:
                            pair_accepted_draws[i] += 1

        # --- Store cold chain draws ---
        if it >= n_warmup:
            idx = it - n_warmup
            draws[idx] = [mu0s[0], etas[0] * betas[0], betas[0], etas[0]]

    elapsed = time.time() - t0
    swap_rate = n_swaps_accepted / max(n_swaps_attempted, 1)
    # Draws-phase rate is the trustworthy one (steady-state, frozen alpha);
    # warmup rate is reported alongside for comparison but should not be
    # used to judge whether the ladder communicates well during sampling.
    pair_swap_rates = pair_accepted_draws / np.maximum(pair_attempted_draws, 1)
    pair_swap_rates_warmup = pair_accepted_warmup / np.maximum(pair_attempted_warmup, 1)
    mh_rates = mh_acc_total / n_total

    return draws, swap_rate, mh_rates, elapsed, pair_swap_rates, pair_swap_rates_warmup


# ======================================================================
# DIAGNOSTICS
# ======================================================================

def rhat(chains):
    """Standard Gelman-Rubin split-less Rhat (M chains, N draws each)."""
    M, N, D = chains.shape
    cm = chains.mean(axis=1); gm = cm.mean(axis=0)
    B  = N * ((cm - gm)**2).sum(axis=0) / (M - 1)   # between-chain var: divide by M-1, not M
    W  = chains.var(axis=1, ddof=1).mean(axis=0)
    v  = (N - 1) / N * W + B / N
    return np.sqrt(v / np.maximum(W, 1e-15))


def ess_bulk(chains):
    M, N, D = chains.shape
    out = []
    for d in range(D):
        x = chains[:, :, d].flatten() - chains[:, :, d].mean()
        n = len(x)
        fft = np.fft.rfft(x, n=2*n)
        ac  = np.fft.irfft(fft * np.conj(fft))[:n]
        ac  = ac / (np.arange(n, 0, -1) * (x.var() + 1e-15))
        rho = ac[1:]
        pairs = rho[:-1] + rho[1:]
        cut = next((i for i, p in enumerate(pairs) if p < 0), len(pairs))
        tau = 1.0 + 2.0 * rho[:cut+1].sum()
        out.append(n / max(tau, 1.0))
    return np.array(out)


# ======================================================================
# MAIN
# ======================================================================

if __name__ == '__main__':
    N_REPLICAS    = 4
    N_WARMUP      = 5000
    N_DRAWS       = 15000
    SWAP_INTERVAL = 20
    MH_STEP       = 0.50

    # Graded ladder (2026-08-13): a constant-ratio geometric ladder starves
    # the cold end for this 121-event dataset -- diagnostic per-pair swap
    # acceptance measured 0% at T=1.0<->1.45 (ratio 1.45) and collapses
    # anywhere past ratio ~1.10 near T=1 (calibrated via isolated 2-rung
    # tests: ratio 1.02-1.07 gave 25-45% acceptance, 1.10 gave 9%, 1.15+
    # gave 0%) -- the posterior's likelihood surface is simply too sharp
    # near T=1 at this sample size for a ladder tuned for the 21-event
    # Proschan sibling script. Fix: dense ratio near T=1, widening once
    # past the trouble zone. Validated at this exact warmup/draws budget
    # against the prior best (8-rung constant-ratio-1.45 ladder, same
    # warmup, draws=10000): arviz Rhat_max 1.25->1.15, ESS_bulk_min 12->17
    # -- a real, 小o-reviewed improvement, but STILL above this project's
    # 1.1 convergence threshold. Do not cite this as "converged"; see
    # concept_parallel_tempering.md SS4.E for the full diagnostic trail
    # and 小o's suggested next steps (denser cold-end rungs, or equalizing
    # thermodynamic length via energy variance instead of a fixed ratio)
    # if this is revisited.
    TEMPS = [1.0]
    for _r in [1.06] * 10 + [1.45] * 5:
        TEMPS.append(TEMPS[-1] * _r)

    PNAMES = ['mu0', 'alpha', 'beta', 'eta']

    n_workers = min(N_REPLICAS, os.cpu_count() or 4)

    print("=" * 65)
    print("Parallel Tempering DA-Gibbs -- Hawkes Maintenance (MetroPT-3)")
    print("=" * 65)
    print(f"  Data: {len(CYCLES)} cycles, "
          f"{sum(len(c['events']) for c in CYCLES)} total events")
    for c in CYCLES:
        print(f"    Cycle {c['id']}: {len(c['events']):3d} events, "
              f"T={c['T']:.0f} days, rate={len(c['events'])/c['T']:.3f}/day")
    print(f"\n  PT config: temps={TEMPS}, swap_interval={SWAP_INTERVAL}")
    print(f"  Replicas={N_REPLICAS}, warmup={N_WARMUP}, draws={N_DRAWS}")
    print(f"  Parallel: {n_workers} workers on {os.cpu_count()} cores")
    print("-" * 65)

    seeds = [42, 137, 271, 999]

    t_total = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(
                _run_pt_replica, seeds[r], N_WARMUP, N_DRAWS,
                TEMPS, SWAP_INTERVAL, MH_STEP
            ): r
            for r in range(N_REPLICAS)
        }
        results = [None] * N_REPLICAS
        pair_rates_all = [None] * N_REPLICAS
        pair_rates_warmup_all = [None] * N_REPLICAS
        for future in as_completed(futures):
            r = futures[future]
            draws, swap_rate, mh_rates, elapsed, pair_swap_rates, pair_swap_rates_warmup = future.result()
            results[r] = draws
            pair_rates_all[r] = pair_swap_rates
            pair_rates_warmup_all[r] = pair_swap_rates_warmup
            print(f"  Replica {r+1} done ({elapsed:.1f}s): "
                  f"swap-rate={swap_rate:.2f}  "
                  f"MH-beta(cold)={mh_rates[0]:.2f}")

    total_elapsed = time.time() - t_total

    # Per-pair swap acceptance, averaged over replicas -- localizes WHERE
    # along the ladder communication breaks down (an aggregate rate can
    # look fine while one pair near the cold end is near zero). DRAWS-phase
    # only is the trustworthy read (warmup shown for comparison, not for
    # judging ladder health -- 小o review, 2026-08-13).
    pair_rates_mean = np.mean(np.stack(pair_rates_all), axis=0)
    pair_rates_warmup_mean = np.mean(np.stack(pair_rates_warmup_all), axis=0)
    print(f"\n  Per-pair swap acceptance (avg over {N_REPLICAS} replicas, draws phase | warmup phase):")
    for i in range(len(TEMPS) - 1):
        print(f"    T{i}={TEMPS[i]:.2f} <-> T{i+1}={TEMPS[i+1]:.2f}: "
              f"{pair_rates_mean[i]:.3f} | {pair_rates_warmup_mean[i]:.3f}")

    chains_arr = np.stack(results)  # (N_REPLICAS, N_DRAWS, 4)
    all_draws = chains_arr.reshape(-1, 4)

    rh = rhat(chains_arr)
    es = ess_bulk(chains_arr)
    pm = all_draws.mean(axis=0)
    ps = all_draws.std(axis=0)
    lo = np.percentile(all_draws, 2.5, axis=0)
    hi = np.percentile(all_draws, 97.5, axis=0)

    print(f"\n{'=' * 65}")
    print(f"POSTERIOR SUMMARY  (PT DA-Gibbs, temps={TEMPS})")
    print(f"{'=' * 65}")
    print(f"  {'Param':<8} {'Mean':>9} {'SD':>8} {'2.5%':>9} {'97.5%':>9}"
          f" {'Rhat':>7} {'ESS':>7}")
    print(f"  {'-' * 55}")
    for i, pn in enumerate(PNAMES):
        print(f"  {pn:<8} {pm[i]:>9.4f} {ps[i]:>8.4f} "
              f"{lo[i]:>9.4f} {hi[i]:>9.4f} "
              f"{rh[i]:>7.4f} {es[i]:>7.0f}")

    # Derived: stationary rate = mu0 / (1 - eta)
    stat_rate = all_draws[:, 0] / np.maximum(1 - all_draws[:, 3], 1e-6)
    print(f"\n  Stationary rate mu0/(1-eta): mean={stat_rate.mean():.4f}  "
          f"95%CI=[{np.percentile(stat_rate,2.5):.4f}, "
          f"{np.percentile(stat_rate,97.5):.4f}]")

    # Empirical rates for comparison
    print(f"\n  Empirical event rates (for reference):")
    for c in CYCLES:
        print(f"    Cycle {c['id']}: {len(c['events'])/c['T']:.4f} events/day")

    print(f"\n  Total elapsed: {total_elapsed:.1f}s (parallel)  "
          f"| Rhat max={rh.max():.4f}  "
          f"| ESS min={es.min():.0f}")
    print("Done.")
