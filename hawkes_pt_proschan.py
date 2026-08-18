#!/usr/bin/env python3
"""
hawkes_pt_proschan.py
Parallel Tempering DA-Gibbs for Hawkes Model on Proschan (1963) Data

Data source: Sheu, Chiu, Hsu (2010) "An age replacement policy via the
             Bayesian method", Int. J. Systems Science.
             Original: Proschan (1963) airplane air-conditioner failures.

Cycles (1000s of hours):
  Cycle 1: 0.65,0.733,0.757,0.801,0.821,1.01,1.03,1.04,1.05,1.25  T=1.49
            (1.49 = replacement)
  Cycle 2: 0.8,1.18,1.22,1.26  T=1.55
            (1.46 = repairable catastrophic, 1.55 = replacement)
  Cycle 3: 0.78,0.86,0.9,0.93,0.942,0.95,1.2  T=1.45
            (1.41 = repairable catastrophic, 1.45 = replacement)

Hawkes model parameters: (mu0, eta=alpha/beta, beta)
  - mu0: background failure rate
  - eta: branching ratio (self-excitation strength)
  - beta: decay rate of excitation kernel
  - rho: repair quality (per repairable catastrophic failure)

2026-08-12 swap-ratio fix (Geyer 1991 "complete data exchange"): see
hawkes_pt.py's module docstring for the full derivation -- same issue, same
fix, here extended to include rho. Steps 1-5 of _gibbs_step all consistently
temper the COMPLETE-DATA (theta, rho, z) density; the swap step previously
compared theta/rho across chains using the MARGINAL Hawkes likelihood (z
summed out), which is a different object once tempering is involved (Jensen:
sum_z f(z)^(1/T) != (sum_z f(z))^(1/T) for T != 1). Fixed by making z part
of each chain's persistent state and swapping the full (theta, rho, z)
configuration using log_complete_data_ll() at each side's own inv_temp.
"""

import os
import sys
import numpy as np
from scipy.stats import gamma as gamma_dist
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# ======================================================================
# DATA: Proschan (1963) / Sheu, Chiu, Hsu (2010)
# ======================================================================

CYCLES = [
    {'id': 1,
     'events':  np.array([0.65, 0.733, 0.757, 0.801, 0.821,
                           1.01, 1.03, 1.04, 1.05, 1.25]),
     'repairs': np.array([]),
     'T': 1.49},
    {'id': 2,
     'events':  np.array([0.80, 1.18, 1.22, 1.26]),
     'repairs': np.array([1.46]),
     'T': 1.55},
    {'id': 3,
     'events':  np.array([0.78, 0.86, 0.90, 0.93, 0.942, 0.95, 1.20]),
     'repairs': np.array([1.41]),
     'T': 1.45},
]

PRIOR = {'mu0': (0.01, 100.0), 'beta': (0.50, 500.0)}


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
# CORE FUNCTIONS (same as hawkes_maintenance_bayes.py)
# ======================================================================

def survival_factor(t_j, t_target, repairs, rho_vec):
    if len(repairs) == 0:
        return 1.0
    mask = (repairs > t_j) & (repairs < t_target)
    if not mask.any():
        return 1.0
    return float(np.prod(rho_vec[mask]))


def compute_alpha_compensator(events, repairs, rho_vec, beta, T):
    if len(repairs) == 0:
        return sum((1.0 - np.exp(-beta * (T - t_j))) / beta for t_j in events)

    sort_idx = np.argsort(repairs)
    rep_s = repairs[sort_idx]
    rho_s = rho_vec[sort_idx]

    total = 0.0
    for t_j in events:
        after = rep_s > t_j
        rep_j = rep_s[after]
        rho_j = rho_s[after]
        segs = np.concatenate(([t_j], rep_j, [T]))
        sf = 1.0
        for k in range(len(segs) - 1):
            t0, t1 = segs[k], segs[k + 1]
            if t1 <= t0:
                continue
            total += sf * (np.exp(-beta * (t0 - t_j))
                           - np.exp(-beta * (t1 - t_j))) / beta
            if k < len(rho_j):
                sf *= rho_j[k]
    return total


def log_likelihood_hawkes(mu0, eta, beta, rho_all, cycles):
    """Full (marginal, z integrated out) log-likelihood for Hawkes process
    with repairs. No longer used by the PT sampler itself (see module
    docstring -- replica-exchange swaps now use log_complete_data_ll()
    instead); kept as a standalone reference/diagnostic."""
    alpha = eta * beta
    ll = 0.0
    global_r = 0

    for c in cycles:
        events = c['events']
        repairs = c['repairs']
        T = c['T']
        n_r = len(repairs)
        rho_vec = rho_all[global_r: global_r + n_r] if n_r > 0 else np.array([])
        global_r += n_r

        N = len(events)
        if N == 0:
            ll += -mu0 * T
            continue

        for i in range(N):
            lam_i = mu0
            for j in range(i):
                sf = survival_factor(events[j], events[i], repairs, rho_vec)
                lam_i += alpha * np.exp(-beta * (events[i] - events[j])) * sf
            if lam_i <= 0:
                return -np.inf
            ll += np.log(lam_i)

        ll -= mu0 * T
        ll -= alpha * compute_alpha_compensator(events, repairs, rho_vec, beta, T)

    return ll


def log_beta_conditional(beta_val, eta, total_n_off, total_dt_off, rho_all, cycles, beta_range):
    """Complete-data (z-conditional) log-density for beta, using the current
    branching assignment's sufficient statistics -- must match the target the
    rest of the Gibbs sweep (mu0, eta, rho) is conditioned on, NOT the
    marginal Hawkes likelihood, which ignores the current z entirely."""
    if not (beta_range[0] < beta_val < beta_range[1]):
        return -np.inf
    alpha_val = eta * beta_val
    Lambda_total = 0.0
    global_r = 0
    for c in cycles:
        events = c['events']
        repairs = c['repairs']
        T = c['T']
        n_r = len(repairs)
        rho_vec = rho_all[global_r: global_r + n_r] if n_r > 0 else np.array([])
        global_r += n_r
        Lambda_total += compute_alpha_compensator(events, repairs, rho_vec, beta_val, T)
    return (total_n_off * np.log(beta_val)
            - beta_val * total_dt_off
            - alpha_val * Lambda_total)


def log_complete_data_ll(mu0, eta, beta, rho_all, z_cache, cycles):
    """Complete-data log-likelihood log p(data, z | theta, rho) for a FIXED
    branching assignment z_cache (one int array per cycle: 0=background,
    k=index+1 of the parent event within that cycle). This is what
    _gibbs_step's Steps 1-5 actually target (see module docstring) -- the
    correct density for replica-exchange swap acceptance, unlike the
    marginal log_likelihood_hawkes() which integrates z out."""
    if mu0 <= 0 or beta <= 0:
        return -np.inf
    alpha = eta * beta
    if alpha <= 0:
        return -np.inf
    if len(rho_all) > 0 and (np.any(rho_all <= 0) or np.any(rho_all >= 1)):
        return -np.inf

    ll = 0.0
    global_r = 0
    for c, z in zip(cycles, z_cache):
        events = c['events']
        repairs = c['repairs']
        T = c['T']
        n_r = len(repairs)
        rho_vec = rho_all[global_r: global_r + n_r] if n_r > 0 else np.array([])
        global_r += n_r

        n_bg = int(np.sum(z == 0))
        ll += n_bg * np.log(mu0)
        for i, zi in enumerate(z):
            if zi > 0:
                j = zi - 1
                dt = events[i] - events[j]
                sf = survival_factor(events[j], events[i], repairs, rho_vec)
                ll += np.log(alpha) - beta * dt + np.log(max(sf, 1e-300))
        ll -= mu0 * T
        ll -= alpha * compute_alpha_compensator(events, repairs, rho_vec, beta, T)
    return ll


# ======================================================================
# TRUNCATED GAMMA SAMPLER
# ======================================================================

def _sample_trunc_gamma(shape, scale, lo, hi, rng):
    p_lo = gamma_dist.cdf(lo, a=shape, scale=scale)
    p_hi = gamma_dist.cdf(hi, a=shape, scale=scale)
    gap = p_hi - p_lo
    if gap < 1e-14:
        return (lo + hi) * 0.5
    u = rng.uniform(p_lo, p_hi)
    u = np.clip(u, 1e-15, 1 - 1e-15)
    return float(gamma_dist.ppf(u, a=shape, scale=scale))


# ======================================================================
# DA-GIBBS STEP (one iteration at temperature T)
# ======================================================================

def _gibbs_step(mu0, eta, beta, rho_all, cycles, inv_temp, mh_step, rng):
    """One DA-Gibbs iteration at inverse temperature inv_temp. Returns
    (mu0, eta, beta, rho_all, z_cache, mh_accepted) -- z_cache is this
    sweep's freshly-drawn branching assignment, needed by the caller for
    replica-exchange swaps, see module docstring.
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

    # Build repair map
    n_repairs = sum(len(c['repairs']) for c in cycles)
    z_cache = []
    global_r = 0

    for c in cycles:
        events = c['events']
        repairs = c['repairs']
        T = c['T']
        n_r = len(repairs)
        rho_vec = rho_all[global_r: global_r + n_r] if n_r > 0 else np.array([])

        N = len(events)
        z = np.zeros(N, dtype=int)

        for i in range(N):
            # Log-domain weights, tempered BEFORE normalizing/exponentiating
            # (2026-08-12 fix, 小o review) -- see hawkes_pt.py's Step 1 for
            # why: flooring linear-scale weights before raising to inv_temp
            # inflates the floor itself at high T, corrupting the tempered
            # z-conditional. Working in log-space needs no floor.
            logw = np.empty(i + 1)
            logw[0] = np.log(mu0)
            for j in range(i):
                sf = survival_factor(events[j], events[i], repairs, rho_vec)
                logw[j + 1] = np.log(alpha) - beta * (events[i] - events[j]) + np.log(sf)
            logw *= inv_temp
            w = np.exp(logw - logw.max())
            w /= w.sum()
            z[i] = rng.choice(len(w), p=w)

            if z[i] == 0:
                total_n_bg += 1
            else:
                total_n_off += 1
                total_dt_off += events[i] - events[z[i] - 1]

        z_cache.append(z)
        total_Lambda += compute_alpha_compensator(events, repairs, rho_vec, beta, T)
        global_r += n_r

    # Step 2: mu0
    shape_mu = 1.0 + inv_temp * total_n_bg
    scale_mu = 1.0 / (inv_temp * total_T + 1e-12)
    mu0_new = _sample_trunc_gamma(shape_mu, scale_mu, PRIOR['mu0'][0], PRIOR['mu0'][1], rng)
    if mu0_new is not None:
        mu0 = mu0_new

    # Step 3: eta
    shape_eta = 1.0 + inv_temp * total_n_off
    scale_eta = 1.0 / (inv_temp * beta * total_Lambda + 1e-12)
    eta_new = _sample_trunc_gamma(shape_eta, scale_eta, 1e-6, 1.0 - 1e-6, rng)
    if eta_new is not None:
        eta = eta_new
    alpha = eta * beta   # keep in sync so Step 4's MH and (if rejected) Step 5 see current eta

    # Step 4: MH for beta, complete-data conditional -- must use the SAME
    # z-derived statistics (total_n_off, total_dt_off) as Steps 2-3, not the
    # marginal Hawkes likelihood (blind to the current branching assignment,
    # targets a different distribution). rho_all here is still last
    # iteration's values (Step 5 hasn't run yet this sweep), which is the
    # correct "current value of a not-yet-updated variable" for Gibbs.
    # Proposal is symmetric in log(beta), not beta, at any temperature, so the
    # Hastings/Jacobian correction log(beta_prop/beta) is added untempered.
    mh_accepted = 0
    beta_prop = beta * np.exp(mh_step * rng.standard_normal())
    if PRIOR['beta'][0] < beta_prop < PRIOR['beta'][1]:
        lp_curr = log_beta_conditional(beta, eta, total_n_off, total_dt_off, rho_all, cycles, PRIOR['beta'])
        lp_prop = log_beta_conditional(beta_prop, eta, total_n_off, total_dt_off, rho_all, cycles, PRIOR['beta'])

        log_r = inv_temp * (lp_prop - lp_curr) + np.log(beta_prop / beta)
        if np.log(rng.uniform()) < log_r:
            beta = beta_prop
            mh_accepted = 1
    alpha = eta * beta   # keep alpha in sync with the (possibly updated) beta for Step 5

    # Step 5: rho (repair quality)
    if n_repairs > 0:
        global_r = 0
        for c_idx, c in enumerate(cycles):
            events = c['events']
            repairs = c['repairs']
            T = c['T']
            z = z_cache[c_idx]
            for r_local, tau_r in enumerate(repairs):
                S_r = 0
                for i in range(len(events)):
                    if events[i] <= tau_r:
                        continue
                    if z[i] > 0 and events[z[i] - 1] < tau_r:
                        S_r += 1
                # D_r: piecewise-integrate from tau_r to T, discounting each
                # segment beyond a later repair by that repair's current rho
                # (see hawkes_maintenance_bayes.py Step 5 for the derivation).
                later_taus = repairs[r_local + 1:]
                later_rhos = rho_all[global_r + 1: global_r + 1 + len(later_taus)]
                segs = np.concatenate(([tau_r], later_taus, [T]))
                D_r = 0.0
                for t_j in events:
                    if t_j >= tau_r:
                        continue
                    cum = 1.0
                    for k in range(len(segs) - 1):
                        t0, t1 = segs[k], segs[k + 1]
                        if t1 <= t0:
                            continue
                        D_r += cum * (np.exp(-beta * (t0 - t_j))
                                      - np.exp(-beta * (t1 - t_j))) / beta
                        if k < len(later_rhos):
                            cum *= later_rhos[k]
                D_r *= alpha
                if D_r < 1e-12:
                    rho_all[global_r] = rng.uniform(0, 1)
                else:
                    rho_all[global_r] = _sample_trunc_gamma(
                        1.0 + inv_temp * S_r,
                        1.0 / (inv_temp * D_r + 1e-12),
                        1e-6, 1.0 - 1e-6, rng
                    )
                global_r += 1

    return mu0, eta, beta, rho_all, z_cache, mh_accepted


# ======================================================================
# SINGLE PT REPLICA
# ======================================================================

def _run_pt_replica(seed, n_warmup, n_draws, temps, swap_interval, mh_step):
    rng = np.random.default_rng(seed)
    K = len(temps)
    inv_temps = 1.0 / np.array(temps)
    cycles = CYCLES

    n_repairs = sum(len(c['repairs']) for c in cycles)  # = 2

    # Initialize K chains
    mu0s = np.zeros(K)
    etas = np.zeros(K)
    betas = np.zeros(K)
    rhos = np.zeros((K, n_repairs))

    # Per-chain Welford trackers for Self-Reg α: state = (log_mu0, eta, log_beta)
    wvs = [_WelfordVec(3) for _ in range(K)]

    for k in range(K):
        mu0s[k] = rng.uniform(1.0, 15.0)
        etas[k] = rng.uniform(0.1, 0.8)
        betas[k] = rng.uniform(1.0, 50.0)
        rhos[k] = rng.uniform(0.1, 0.9, size=n_repairs)

    n_total = n_warmup + n_draws
    # Store: mu0, alpha, beta, eta, rho1, rho2
    draws = np.zeros((n_draws, 4 + n_repairs))
    n_swaps_attempted = 0
    n_swaps_accepted = 0
    mh_acc_total = np.zeros(K, dtype=int)

    t0 = time.time()

    zs = [None] * K            # this sweep's z_cache per chain, needed by the swap step below
    frozen_alpha = np.ones(K)  # Self-Reg alpha, frozen once warmup ends (2026-08-12 fix,
                                # see hawkes_pt.py's module docstring for why a per-iteration
                                # Hastings correction was abandoned in favor of this)

    for it in range(n_total):
        for k in range(K):
            if it < n_warmup:
                sv = np.array([np.log(max(mu0s[k], 1e-12)), etas[k], np.log(betas[k])])
                frozen_alpha[k] = _self_reg_alpha(sv, wvs[k])
            mu0s[k], etas[k], betas[k], rhos[k], zs[k], mh_acc = _gibbs_step(
                mu0s[k], etas[k], betas[k], rhos[k].copy(), cycles,
                inv_temps[k], mh_step * frozen_alpha[k], rng
            )
            mh_acc_total[k] += mh_acc
            if it < n_warmup:
                wvs[k].update(np.array([np.log(max(mu0s[k], 1e-12)), etas[k], np.log(betas[k])]))

        # Replica exchange ("complete data exchange", Geyer 1991): swap the
        # FULL (theta, rho, z) state and evaluate acceptance with the
        # complete-data likelihood -- see module docstring.
        if (it + 1) % swap_interval == 0:
            pairs = list(range(K - 1))
            if rng.uniform() < 0.5:
                pairs = pairs[::-1]

            for i in pairs:
                j = i + 1
                n_swaps_attempted += 1
                ll_i = log_complete_data_ll(mu0s[i], etas[i], betas[i], rhos[i], zs[i], cycles)
                ll_j = log_complete_data_ll(mu0s[j], etas[j], betas[j], rhos[j], zs[j], cycles)

                if np.isfinite(ll_i) and np.isfinite(ll_j):
                    log_swap = (inv_temps[i] - inv_temps[j]) * (ll_j - ll_i)
                    if np.log(rng.uniform()) < log_swap:
                        mu0s[i], mu0s[j] = mu0s[j], mu0s[i]
                        etas[i], etas[j] = etas[j], etas[i]
                        betas[i], betas[j] = betas[j], betas[i]
                        rhos[i], rhos[j] = rhos[j].copy(), rhos[i].copy()
                        zs[i], zs[j] = zs[j], zs[i]
                        for _k in (i, j):
                            _sv = np.array([np.log(max(mu0s[_k], 1e-12)), etas[_k], np.log(betas[_k])])
                            wvs[_k].reset_mean(_sv)
                        n_swaps_accepted += 1

        if it >= n_warmup:
            idx = it - n_warmup
            draws[idx, 0] = mu0s[0]
            draws[idx, 1] = etas[0] * betas[0]  # alpha
            draws[idx, 2] = betas[0]
            draws[idx, 3] = etas[0]
            draws[idx, 4:] = rhos[0]

    elapsed = time.time() - t0
    swap_rate = n_swaps_accepted / max(n_swaps_attempted, 1)
    mh_rates = mh_acc_total / n_total
    return draws, swap_rate, mh_rates, elapsed


# ======================================================================
# DIAGNOSTICS
# ======================================================================

def rhat(chains):
    """Standard Gelman-Rubin split-less Rhat (M chains, N draws each)."""
    M, N, D = chains.shape
    cm = chains.mean(axis=1); gm = cm.mean(axis=0)
    B = N * ((cm - gm)**2).sum(axis=0) / (M - 1)   # between-chain var: divide by M-1, not M
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    v = (N - 1) / N * W + B / N
    return np.sqrt(v / np.maximum(W, 1e-15))


def ess_bulk(chains):
    M, N, D = chains.shape
    out = []
    for d in range(D):
        x = chains[:, :, d].flatten() - chains[:, :, d].mean()
        n = len(x)
        fft = np.fft.rfft(x, n=2*n)
        ac = np.fft.irfft(fft * np.conj(fft))[:n]
        ac = ac / (np.arange(n, 0, -1) * (x.var() + 1e-15))
        rho_ac = ac[1:]
        pairs = rho_ac[:-1] + rho_ac[1:]
        cut = next((i for i, p in enumerate(pairs) if p < 0), len(pairs))
        tau = 1.0 + 2.0 * rho_ac[:cut+1].sum()
        out.append(n / max(tau, 1.0))
    return np.array(out)


# ======================================================================
# MAIN
# ======================================================================

if __name__ == '__main__':
    N_REPLICAS    = 4
    N_WARMUP      = 2000
    N_DRAWS       = 5000
    TEMPS         = [1.0, 1.5, 2.25, 3.4, 5.0]
    SWAP_INTERVAL = 20
    MH_STEP       = 0.55

    n_repairs = sum(len(c['repairs']) for c in CYCLES)
    PNAMES = ['mu0', 'alpha', 'beta', 'eta'] + [f'rho_{i+1}' for i in range(n_repairs)]

    n_workers = min(N_REPLICAS, os.cpu_count() or 4)

    print("=" * 65)
    print("PT DA-Gibbs -- Hawkes Model on Proschan (1963) Air-Conditioner")
    print("Source: Sheu, Chiu, Hsu (2010) IJSS")
    print("=" * 65)
    total_ev = sum(len(c['events']) for c in CYCLES)
    print(f"  Data: {len(CYCLES)} cycles, {total_ev} failure events, "
          f"{n_repairs} repairs")
    for c in CYCLES:
        print(f"    Cycle {c['id']}: {len(c['events']):2d} events, "
              f"{len(c['repairs'])} repairs, T={c['T']:.2f} (×1000 hrs)")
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
        results_list = [None] * N_REPLICAS
        for future in as_completed(futures):
            r = futures[future]
            draws, swap_rate, mh_rates, elapsed = future.result()
            results_list[r] = draws
            print(f"  Replica {r+1} done ({elapsed:.1f}s): "
                  f"swap-rate={swap_rate:.2f}  "
                  f"MH-beta(cold)={mh_rates[0]:.2f}")

    total_elapsed = time.time() - t_total

    chains_arr = np.stack(results_list)  # (4, 5000, 6)
    all_draws = chains_arr.reshape(-1, 4 + n_repairs)

    rh = rhat(chains_arr)
    es = ess_bulk(chains_arr)
    pm = all_draws.mean(axis=0)
    ps = all_draws.std(axis=0)
    lo = np.percentile(all_draws, 2.5, axis=0)
    hi = np.percentile(all_draws, 97.5, axis=0)

    print(f"\n{'=' * 65}")
    print(f"POSTERIOR SUMMARY  (PT DA-Gibbs, Proschan 1963)")
    print(f"{'=' * 65}")
    print(f"  {'Param':<8} {'Mean':>9} {'SD':>8} {'2.5%':>9} {'97.5%':>9}"
          f" {'Rhat':>7} {'ESS':>7}")
    print(f"  {'-' * 55}")
    for i, pn in enumerate(PNAMES):
        print(f"  {pn:<8} {pm[i]:>9.4f} {ps[i]:>8.4f} "
              f"{lo[i]:>9.4f} {hi[i]:>9.4f} "
              f"{rh[i]:>7.4f} {es[i]:>7.0f}")

    # Interpretation
    print(f"\n  --- Interpretation ---")
    print(f"  mu0 = {pm[0]:.2f}: background failure rate "
          f"({pm[0]:.1f} failures per 1000 hrs baseline)")
    print(f"  eta = {pm[3]:.3f}: branching ratio "
          f"({'sub-critical' if pm[3] < 1 else 'CRITICAL'})")
    print(f"  beta = {pm[2]:.2f}: excitation decay "
          f"(half-life = {np.log(2)/pm[2]*1000:.0f} hrs)")
    print(f"  alpha = {pm[1]:.3f}: excitation strength")
    if n_repairs > 0:
        for i in range(n_repairs):
            rho_val = pm[4 + i]
            print(f"  rho_{i+1} = {rho_val:.3f}: repair quality "
                  f"({'good' if rho_val < 0.3 else 'partial' if rho_val < 0.7 else 'minimal'})")

    stat_rate = all_draws[:, 0] / np.maximum(1 - all_draws[:, 3], 1e-6)
    print(f"\n  Stationary rate mu0/(1-eta): "
          f"mean={stat_rate.mean():.2f}/1000hrs  "
          f"95%CI=[{np.percentile(stat_rate, 2.5):.2f}, "
          f"{np.percentile(stat_rate, 97.5):.2f}]")

    emp_rate = total_ev / sum(c['T'] for c in CYCLES)
    print(f"  Empirical rate: {emp_rate:.2f}/1000hrs "
          f"({total_ev} events / {sum(c['T'] for c in CYCLES):.2f} × 1000hrs)")

    print(f"\n  Total elapsed: {total_elapsed:.1f}s (parallel)  "
          f"| Rhat max={rh.max():.4f}  "
          f"| ESS min={es.min():.0f}")
    print("Done.")
