"""
Hawkes Process Maintenance/Replacement System
Full Bayesian DA-Gibbs + Thompson Sampling Policy Search
Dataset: Proschan (1963) airplane air-conditioner (Roy 2010)

Model parameters  (eta, beta) reparameterization:
    mu0   ~ Uniform(0.01, 100)  background failure rate
    eta   ~ Uniform(0, 1)       branching ratio = alpha/beta  (identifiable quantity)
    beta  ~ Uniform(0.5, 500)   decay rate  (independently identified by inter-event times)
    alpha = eta * beta          excitation strength  (derived, always < beta by construction)
    rho_r ~ Uniform(0, 1)       repair quality per event (= Beta(1,1) prior)
                                 rho=0: perfect repair, rho=1: minimal repair
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gamma as gamma_dist, beta as beta_dist
import warnings
warnings.filterwarnings('ignore')

# Output files always go to the folder where this script lives
_HERE = os.path.dirname(os.path.abspath(__file__))

def out(fname):
    return os.path.join(_HERE, fname)

np.random.seed(2024)

# -----------------------------------------------------------------
# 1.  Real Dataset  (Proschan 1963 / Roy 2010)
# -----------------------------------------------------------------
# * = repairable catastrophic failure (tau_r, partial intensity reset)
# ** = replacement (full reset, start new cycle)
CYCLES = [
    {'id': 1,
     'events':  np.array([0.65, 0.733, 0.757, 0.801, 0.821,
                           1.01, 1.03,  1.04,  1.05,  1.25]),
     'repairs': np.array([]),      # no repair in cycle 1
     'T': 1.49},
    {'id': 2,
     'events':  np.array([0.80, 1.18, 1.22, 1.26]),
     'repairs': np.array([1.46]),  # one repair at t=1.46
     'T': 1.55},
    {'id': 3,
     'events':  np.array([0.78, 0.86, 0.90, 0.93, 0.942, 0.95, 1.20]),
     'repairs': np.array([1.41]),  # one repair at t=1.41
     'T': 1.45},
]

COST  = {'C_P': 500, 'C1': 300}
# 2026-08-13: dropped unused 'C_F'/'C2' keys (Roy confirmed these were
# leftover from an earlier cost-model design; estimate_cost_rate() has
# only ever read 'C_P'/'C1' -- see [[project_hawkes_maintenance]]).
PRIOR = {'mu0': (0.01, 100.0), 'beta': (0.50, 500.0)}


# -----------------------------------------------------------------
# 2.  Core helper functions
# -----------------------------------------------------------------

def survival_factor(t_j, t_target, repairs, rho_vec):
    """Product of rho_r for repairs in the interval (t_j, t_target)."""
    if len(repairs) == 0:
        return 1.0
    mask = (repairs > t_j) & (repairs < t_target)
    if not mask.any():
        return 1.0
    return float(np.prod(rho_vec[mask]))


def sample_trunc_gamma(shape, scale, lo, hi):
    """Draw from Gamma(shape, scale) truncated to [lo, hi] via inverse-CDF."""
    p_lo = gamma_dist.cdf(lo, a=shape, scale=scale)
    p_hi = gamma_dist.cdf(hi, a=shape, scale=scale)
    gap  = p_hi - p_lo
    if gap < 1e-14:
        return (lo + hi) * 0.5
    u = np.random.uniform(p_lo, p_hi)
    u = np.clip(u, 1e-15, 1 - 1e-15)
    return float(gamma_dist.ppf(u, a=shape, scale=scale))


def compute_alpha_compensator(events, repairs, rho_vec, beta, T):
    """
    Compensator per unit of alpha (unnormalized kernel phi(s) = alpha*exp(-beta*s)):

        Lambda = sum_j integral_j

    where integral_j is the PIECEWISE integral of exp(-beta*(t-t_j)) * sf(t_j, t) dt
    over [t_j, T].  sf starts at 1, then is multiplied by rho_r at each repair
    time tau_r that lies in (t_j, T).

    Breakpoints for event j: [t_j, first repair > t_j, ..., T]

    IMPORTANT: the previous implementation applied the FINAL survival factor
    sf(t_j, T) to the entire integral, which is wrong for multiple repairs
    (or even for one repair, since the segment before tau_r has sf=1).
    This version integrates piecewise and is exact.
    """
    if len(repairs) == 0:
        return sum((1.0 - np.exp(-beta * (T - t_j))) / beta for t_j in events)

    sort_idx = np.argsort(repairs)
    rep_s    = repairs[sort_idx]
    rho_s    = rho_vec[sort_idx]

    total = 0.0
    for t_j in events:
        after  = rep_s > t_j          # repairs strictly after event j
        rep_j  = rep_s[after]
        rho_j  = rho_s[after]

        segs = np.concatenate(([t_j], rep_j, [T]))
        sf   = 1.0
        for k in range(len(segs) - 1):
            t0, t1 = segs[k], segs[k + 1]
            if t1 <= t0:
                continue
            total += sf * (np.exp(-beta * (t0 - t_j))
                           - np.exp(-beta * (t1 - t_j))) / beta
            if k < len(rep_j):
                sf *= rho_j[k]

    return total


def log_beta_conditional(beta_val, eta, total_n_off, total_dt_off,
                          cycles_with_rho, beta_range):
    """
    log p(beta | z, eta) for the (eta, beta) reparameterization.

    With alpha = eta * beta:
        log p(beta | z, eta)
            = n_off * log(alpha)  -  beta * sum(dt_off)  -  alpha * Lambda(beta)
            = n_off * log(eta*beta)  -  beta * sum(dt_off)  -  eta*beta * Lambda(beta)
            = n_off * log(beta)  +  [const wrt beta]
              - beta * sum(dt_off)  -  eta * beta * Lambda(beta)

    Key difference from the old (alpha, beta) parameterization:
      - The n_off * log(beta) term IS CORRECT here because beta now carries the
        scale of alpha (alpha = eta*beta), unlike when alpha was sampled directly.
      - No beta > alpha constraint needed: stationarity is enforced by eta in (0,1).

    Uniform prior on beta: log p(beta) = 0 inside range.
    """
    if not (beta_range[0] < beta_val < beta_range[1]):
        return -np.inf
    alpha_val    = eta * beta_val
    Lambda_total = sum(
        compute_alpha_compensator(c['events'], c['repairs'], rho, beta_val, c['T'])
        for c, rho in cycles_with_rho
    )
    return (total_n_off * np.log(beta_val)
            - beta_val * total_dt_off
            - alpha_val * Lambda_total)


# -----------------------------------------------------------------
# 3.  DA-Gibbs sampler
# -----------------------------------------------------------------

def _split_rhat(draws_1d):
    """Single-chain split-Rhat (2026-08-13, added to diagnose the coverage
    study's beta/alpha/eta undercoverage finding -- see
    [[project_hawkes_maintenance]]): splits one chain's post-burnin draws in
    half and treats the two halves as 2 independent chains for the standard
    Gelman-Rubin Rhat. This is the textbook way to get a convergence
    diagnostic when only a single chain was run (used by Stan/arviz for
    chains=1) -- it can catch poor within-chain mixing (e.g. the chain
    getting stuck in one region for the first half, another for the second)
    that a single global posterior summary can't reveal."""
    n = len(draws_1d)
    half = n // 2
    chains = np.stack([draws_1d[:half], draws_1d[half:2*half]])  # (2, half)
    cm = chains.mean(axis=1)
    gm = cm.mean()
    B = half * np.var(cm, ddof=1)
    W = chains.var(axis=1, ddof=1).mean()
    var_hat = (half - 1) / half * W + B / half
    return float(np.sqrt(var_hat / max(W, 1e-15)))


def _ess_bulk_1d(draws_1d):
    """Autocorrelation-based effective sample size for a single 1D chain
    (same method used elsewhere in this project, e.g. hawkes_pt.py's
    ess_bulk()) -- added 2026-08-13 alongside _split_rhat() for the same
    coverage-study diagnostic purpose."""
    x = draws_1d - draws_1d.mean()
    n = len(x)
    fft = np.fft.rfft(x, n=2*n)
    ac = np.fft.irfft(fft * np.conj(fft))[:n]
    ac = ac / (np.arange(n, 0, -1) * (x.var() + 1e-15))
    rho = ac[1:]
    pairs = rho[:-1] + rho[1:]
    cut = next((i for i, p in enumerate(pairs) if p < 0), len(pairs))
    tau = 1.0 + 2.0 * rho[:cut+1].sum()
    return float(n / max(tau, 1.0))


def gibbs_hawkes(cycles, n_iter=6000, burnin=1500, mh_step=0.55, verbose=True,
                  return_diagnostics=False, beta_init=5.0):
    """
    Full Bayesian Gibbs sampler for the Trend-Hawkes maintenance model.
    (eta, beta) reparameterization: eta = alpha/beta (branching ratio) is the
    primary excitation parameter; alpha = eta * beta is derived.

    Priors: mu0 ~ U(0.01,100), eta ~ U(0,1), beta ~ U(0.5,500), rho_r ~ U(0,1)

    Steps per iteration:
      1. z_i  ~ Categorical (branching assignment, Daley-Vere-Jones)
      2. mu0  ~ TruncGamma  (exact conditional)
      3. eta  ~ TruncGamma(1+n_off, 1/(beta*Lambda)) on (0,1)  [alpha = eta*beta derived]
      4. beta ~ MH log-normal proposal
      5. rho_r~ TruncGamma(1+S_r, 1/D_r) on [0,1]  (exact conditional)

    beta_init (2026-08-18, added for the dispersed-initial-value confirmatory
    experiment on the beta-saturation pathology -- see
    [[project_hawkes_maintenance]]): starting value for beta, default 5.0
    unchanged from the original hardcoded value so every existing caller's
    `gibbs_hawkes(...)` behaves identically.
    """
    total_T = sum(c['T'] for c in cycles)
    mu0  = sum(len(c['events']) for c in cycles) / total_T * 0.5
    beta = beta_init
    eta  = 0.25
    alpha = eta * beta

    # Global repair index: rho_all[global_r] -> specific repair in a cycle
    repair_map = []
    for c_idx, c in enumerate(cycles):
        for r_idx in range(len(c['repairs'])):
            repair_map.append((c_idx, r_idx))
    n_repairs = len(repair_map)
    rho_all   = np.full(n_repairs, 0.5)

    def rho_for_cycle(c_idx):
        start = sum(len(cycles[k]['repairs']) for k in range(c_idx))
        n_r   = len(cycles[c_idx]['repairs'])
        return rho_all[start: start + n_r]

    samples      = []
    mh_accepted  = 0

    for it in range(n_iter):
        if verbose and it % 1000 == 0:
            print(f"  iter {it:5d}/{n_iter} | mu={mu0:.3f}  alpha={alpha:.3f}  "
                  f"beta={beta:.3f}  eta={alpha/beta:.3f}")

        total_n_bg   = 0
        total_n_off  = 0
        total_dt_off = 0.0
        total_Lambda = 0.0
        z_cache         = []
        cycles_with_rho = []

        for c_idx, c in enumerate(cycles):
            events  = c['events']
            repairs = c['repairs']
            T       = c['T']
            rho_vec = rho_for_cycle(c_idx)
            cycles_with_rho.append((c, rho_vec))

            # Step 1: sample branching assignment z
            N = len(events)
            z = np.zeros(N, dtype=int)
            for i in range(N):
                w      = np.empty(i + 1)
                w[0]   = mu0
                for j in range(i):
                    sf     = survival_factor(events[j], events[i], repairs, rho_vec)
                    w[j+1] = alpha * np.exp(-beta * (events[i] - events[j])) * sf
                w = np.maximum(w, 1e-15)
                w /= w.sum()
                z[i] = np.random.choice(len(w), p=w)
            z_cache.append(z)

            n_bg_k  = int((z == 0).sum())
            n_off_k = N - n_bg_k
            total_n_bg  += n_bg_k
            total_n_off += n_off_k
            for i in range(N):
                if z[i] > 0:
                    total_dt_off += events[i] - events[z[i] - 1]
            total_Lambda += compute_alpha_compensator(
                events, repairs, rho_vec, beta, T)

        # Step 2: sample mu0 | z  ~  TruncGamma(1+n_bg, 1/T_total)
        mu0 = sample_trunc_gamma(
            shape=1.0 + total_n_bg,
            scale=1.0 / (total_T + 1e-12),
            lo=PRIOR['mu0'][0], hi=PRIOR['mu0'][1])

        # Step 3: sample eta | z, beta  ~  TruncGamma(1+n_off, 1/(beta*Lambda))  on (0,1)
        # Derives from: ell(eta|z,beta) = n_off*log(eta) - eta*(beta*Lambda)
        eta = sample_trunc_gamma(
            shape=1.0 + total_n_off,
            scale=1.0 / (beta * total_Lambda + 1e-12),
            lo=1e-6, hi=1.0 - 1e-6)
        alpha = eta * beta

        # Step 4: sample beta  ~  MH with log-normal proposal  (eta fixed, alpha = eta*beta moves)
        # Proposal is symmetric in log(beta), not in beta itself, so the
        # log-acceptance ratio needs the Hastings/Jacobian correction log(beta_prop/beta).
        beta_prop = beta * np.exp(mh_step * np.random.randn())
        log_r = (log_beta_conditional(beta_prop, eta, total_n_off,
                                      total_dt_off, cycles_with_rho, PRIOR['beta'])
                 - log_beta_conditional(beta,      eta, total_n_off,
                                        total_dt_off, cycles_with_rho, PRIOR['beta'])
                 + np.log(beta_prop / beta))
        if np.log(np.random.rand()) < log_r:
            beta = beta_prop
            mh_accepted += 1
        alpha = eta * beta   # keep alpha in sync with beta for Step 5 and next iteration's Step 1

        # Step 5: sample rho_r | z  ~  TruncGamma(1+S_r, 1/D_r)  on [0, 1]
        #
        # Complete-data log-likelihood for rho_r:
        #   ell(rho_r | z) = S_r * log(rho_r) - D_r * rho_r
        # where
        #   S_r = number of offspring events (after tau_r) assigned to a parent before tau_r
        #   D_r = coefficient of rho_r (linear term, other rho's held at their
        #         current values) in the compensator contributed by parents
        #         t_j < tau_r. When a LATER repair tau_{r+1} also falls before
        #         T, the segment beyond it carries survival factor rho_r *
        #         rho_{r+1} (not rho_r alone) -- integrating straight through
        #         to T with coefficient 1 (as if tau_r were the only repair)
        #         is only exact when tau_r is the last repair in the cycle.
        #
        # With Uniform(0,1) prior:  p(rho_r | z) ~ TruncGamma(1+S_r, 1/D_r) on [0,1]
        global_r = 0
        for c_idx, c in enumerate(cycles):
            events  = c['events']
            repairs = c['repairs']
            T       = c['T']
            z       = z_cache[c_idx]
            rho_vec = rho_for_cycle(c_idx)
            for r_local, tau_r in enumerate(repairs):
                # S_r: offspring events after repair that were assigned a pre-repair parent
                S_r = 0
                for i in range(len(events)):
                    if events[i] <= tau_r:
                        continue
                    if z[i] > 0 and events[z[i] - 1] < tau_r:
                        S_r += 1

                # D_r: piecewise-integrate from tau_r to T, discounting each
                # segment beyond a later repair by that repair's current rho
                # (rho_r itself is left as the coefficient being solved for).
                # Each parent t_j < tau_r also needs discounting by any EARLIER
                # repairs strictly between t_j and tau_r (2026-08-13 fix -- 小o
                # review caught this missing factor: for the 2nd+ repair in a
                # cycle, the segment beyond tau_r was implicitly using survival
                # factor 1 for that stretch instead of the product of earlier
                # repairs' rho, biasing D_r -- and hence the rho_r conditional --
                # for any cycle with >1 repair. No-op for each cycle's first
                # repair (r_local==0, nothing earlier to multiply in), so the
                # real Proschan/MetroPT data (<=1 repair/cycle) is unaffected;
                # only affects multi-repair synthetic scenarios (S2). See
                # [[project_hawkes_maintenance]].
                later_taus = repairs[r_local + 1:]
                later_rhos = rho_all[global_r + 1: global_r + 1 + len(later_taus)]
                segs = np.concatenate(([tau_r], later_taus, [T]))
                D_r = 0.0
                for t_j in events:
                    if t_j >= tau_r:
                        continue
                    cum = survival_factor(t_j, tau_r, repairs, rho_vec)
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
                    rho_all[global_r] = np.random.uniform(0, 1)
                else:
                    rho_all[global_r] = sample_trunc_gamma(
                        shape=1.0 + S_r,
                        scale=1.0 / D_r,
                        lo=1e-6, hi=1.0 - 1e-6
                    )
                global_r += 1

        samples.append({
            'mu0':   mu0,
            'eta':   eta,            # primary parameter (branching ratio)
            'beta':  beta,
            'alpha': eta * beta,     # derived: alpha = eta * beta
            'rho':   rho_all.copy(),
        })

    mh_rate = mh_accepted / n_iter
    if verbose:
        status = "OK" if 0.15 < mh_rate < 0.60 else "adjust mh_step"
        print(f"  MH accept rate (beta) = {mh_rate:.2%}  [{status}]")

    post = samples[burnin:]
    if not return_diagnostics:
        return post

    # 2026-08-13: optional diagnostics (mh_rate, split-Rhat, ESS per param)
    # for the coverage-study undercoverage investigation -- see
    # [[project_hawkes_maintenance]]. Off by default so every existing
    # caller's `samples = gibbs_hawkes(...)` keeps working unchanged.
    diag = {'mh_rate_beta': mh_rate}
    for key in ('mu0', 'eta', 'beta', 'alpha'):
        v = np.array([s[key] for s in post])
        diag[f'split_rhat_{key}'] = _split_rhat(v)
        diag[f'ess_{key}'] = _ess_bulk_1d(v)
    return post, diag


# -----------------------------------------------------------------
# 4.  Posterior diagnostics
# -----------------------------------------------------------------

def posterior_summary(samples, label=''):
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
    rho_mat = np.array([s['rho'] for s in samples])
    repair_names = ['Cycle2_rho', 'Cycle3_rho']
    for r in range(rho_mat.shape[1]):
        v  = rho_mat[:, r]
        nm = repair_names[r] if r < len(repair_names) else f'rho_{r}'
        print(f"{nm:10s}  {v.mean():8.4f}  {v.std():7.4f}  "
              f"{np.percentile(v,2.5):8.4f}  {np.percentile(v,97.5):8.4f}")


def plot_posteriors(samples, fname='posterior_diagnostics.png'):
    keys   = ['mu0', 'alpha', 'beta', 'eta']
    labels = [r'$\mu_0$ (background rate)', r'$\alpha$ (excitation strength)',
              r'$\beta$ (decay rate)',       r'$\eta = \alpha/\beta$ (branching ratio)']
    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    for row, (k, lbl) in enumerate(zip(keys, labels)):
        v = np.array([s[k] for s in samples])
        axes[row, 0].plot(v, lw=0.4, alpha=0.8, color='steelblue')
        axes[row, 0].set_title(f'Trace: {lbl}', fontsize=10)
        axes[row, 1].hist(v, bins=60, density=True, color='steelblue', alpha=0.75)
        axes[row, 1].axvline(v.mean(), color='red', ls='--', lw=1.5,
                             label=f'mean={v.mean():.3f}')
        for p in (2.5, 97.5):
            axes[row, 1].axvline(np.percentile(v, p), color='green', ls=':', lw=1.2)
        axes[row, 1].set_title(f'Posterior: {lbl}', fontsize=10)
        axes[row, 1].legend(fontsize=8)

    rho_mat = np.array([s['rho'] for s in samples])
    repair_names = [r'$\rho$ (Cycle 2 repair)', r'$\rho$ (Cycle 3 repair)']
    if rho_mat.shape[1] > 0:
        fig2, ax2 = plt.subplots(1, rho_mat.shape[1], figsize=(10, 4))
        if rho_mat.shape[1] == 1:
            ax2 = [ax2]
        for r in range(rho_mat.shape[1]):
            v = rho_mat[:, r]
            ax2[r].hist(v, bins=50, density=True, color='orange', alpha=0.75)
            ax2[r].axvline(v.mean(), color='red', ls='--', lw=1.5,
                           label=f'mean={v.mean():.3f}')
            ax2[r].set_title(repair_names[r], fontsize=10)
            ax2[r].legend(fontsize=9)
            ax2[r].set_xlabel(r'$\rho$ (repair quality, 0=perfect, 1=minimal)')
        fig2.suptitle('Posterior: Repair Quality Parameters', fontsize=12)
        fig2.tight_layout()
        fig2.savefig(out('posterior_rho.png'), dpi=120, bbox_inches='tight')
        print("  Saved: posterior_rho.png")

    plt.figure(fig.number)
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")


# -----------------------------------------------------------------
# 5.  Ogata Thinning simulation
# -----------------------------------------------------------------

def simulate_one_cycle(mu0, alpha, beta, c_threshold, T_max=20.0):
    """Simulate one maintenance cycle until intensity >= c_threshold (replacement)."""
    if mu0 >= c_threshold:
        return 0.0, 0, 'threshold'

    events  = []
    t       = 0.0
    lam_bar = mu0 + alpha + 1.0

    while t < T_max:
        dt = np.random.exponential(1.0 / max(lam_bar, 1e-6))
        t += dt
        if t > T_max:
            return T_max, len(events), 'timeout'
        lam_t = mu0 + sum(alpha * np.exp(-beta * (t - tj)) for tj in events)
        if np.random.rand() < lam_t / lam_bar:
            events.append(t)
            # lambda*(t) jumps to lam_t + alpha right after this event and only
            # decays until the next one, so the crossing (if any) happens here.
            if lam_t + alpha >= c_threshold:
                return t, len(events), 'threshold'
        lam_bar = max(lam_t + alpha, mu0)

    return T_max, len(events), 'timeout'


def simulate_hawkes_with_repair(mu0, alpha, beta, rho_true,
                                 repair_times=None, T_max=2.0):
    """
    Simulate one Hawkes cycle with optional imperfect repairs at repair_times.
    All repairs share the same quality rho_true.
    Uses Ogata thinning; each repair partially resets excitation via survival_factor.
    Returns (events_array, repairs_array, T_max).
    """
    if repair_times is None or len(np.atleast_1d(repair_times)) == 0:
        repairs = np.array([])
        rho_vec = np.array([])
    else:
        repairs = np.asarray(repair_times, dtype=float)
        rho_vec = np.full(len(repairs), float(rho_true))

    events  = []
    t       = 0.0
    lam_bar = mu0 + 1.0

    while t < T_max:
        dt = np.random.exponential(1.0 / max(lam_bar, 1e-6))
        t += dt
        if t >= T_max:
            break
        lam_t = mu0
        for tj in events:
            sf     = survival_factor(tj, t, repairs, rho_vec)
            lam_t += alpha * np.exp(-beta * (t - tj)) * sf
        if np.random.rand() < lam_t / max(lam_bar, 1e-10):
            events.append(t)
        lam_bar = lam_t + alpha

    return np.array(events), repairs, T_max


def estimate_cost_rate(mu0, alpha, beta, c_threshold, cost_params, n_sim=200):
    """Renewal-Reward estimate of C(c; theta)."""
    C_P, C1 = cost_params['C_P'], cost_params['C1']
    costs, durs = [], []
    for _ in range(n_sim):
        dur, n_fail, _ = simulate_one_cycle(mu0, alpha, beta, c_threshold)
        costs.append(n_fail * C1 + C_P)
        durs.append(dur)
    avg_dur = np.mean(durs)
    return np.inf if avg_dur < 1e-9 else np.mean(costs) / avg_dur


# -----------------------------------------------------------------
# 6.  Thompson Sampling policy search
# -----------------------------------------------------------------

def thompson_policy_search(samples, cost_params,
                           c_grid=None, n_sim=200, n_rounds=250,
                           verbose=True):
    """
    Thompson Sampling to find optimal replacement threshold c*.
    Replace machine when lambda*(t) >= c*.

    2026-08-13 rewrite (Roy decision, see [[project_hawkes_maintenance]]):
    this used to be a heuristic lower-confidence-bound selector
    (argmin(mean - 1*SE + noise)) mislabeled as Thompson Sampling --
    posterior draws only *evaluated* the chosen arm's cost, they never
    *selected* it via a sampled reward model. Now each arm c's true mean
    cost rate is treated as having an (empirical-Bayes) Gaussian belief
    N(mean(c_obs[c]), se(c_obs[c])^2) -- se = sample SD / sqrt(n), so the
    belief concentrates as more observations arrive, same quantity the old
    LCB code already tracked. Each round draws ONE Thompson sample per arm
    from its own belief and picks the arm with the lowest sampled value
    (minimizing cost, so argmin not argmax) -- this is the standard
    "posterior sampling for arm selection" definition of Thompson Sampling,
    not just posterior draws used to score an already-chosen arm.
    """
    if c_grid is None:
        c_grid = np.linspace(1.0, 40.0, 30)

    c_obs    = {c: [] for c in c_grid}
    explored = set()

    if verbose:
        print("\n  Thompson Sampling searching c*...")

    for _ in range(n_rounds):
        s = samples[np.random.randint(len(samples))]
        mu0_s, alpha_s, beta_s = s['mu0'], s['alpha'], s['beta']

        unexplored = [c for c in c_grid if c not in explored]
        if unexplored:
            # Bootstrap each arm with one observation so every arm has a
            # (however wide) belief distribution before Thompson sampling
            # starts -- a standard practical initialization, not a
            # deviation from Thompson Sampling itself.
            c_try = unexplored[0]
            explored.add(c_try)
        else:
            ts_sample = {}
            for c in c_grid:
                obs = c_obs[c]
                m   = np.mean(obs)
                se  = np.std(obs) / np.sqrt(len(obs)) if len(obs) > 1 else 1e6
                ts_sample[c] = np.random.normal(m, se)
            c_try = min(ts_sample, key=ts_sample.get)

        cr = estimate_cost_rate(mu0_s, alpha_s, beta_s, c_try, cost_params,
                                n_sim=n_sim)
        c_obs[c_try].append(cr)

    c_means = {c: np.mean(v) for c, v in c_obs.items() if v}
    c_star  = min(c_means, key=c_means.get)

    if verbose:
        print(f"  Optimal threshold  c* = {c_star:.2f}  "
              f"(estimated cost rate = {c_means[c_star]:.2f})")

    return c_star, c_obs


def plot_cost_landscape(c_obs, c_star, fname='cost_landscape.png'):
    cs    = sorted([c for c, v in c_obs.items() if v])
    means = np.array([np.mean(c_obs[c]) for c in cs])
    ses   = np.array([np.std(c_obs[c]) / max(np.sqrt(len(c_obs[c])), 1) for c in cs])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(cs, means, 'o-', color='steelblue', lw=2, ms=5, label='Mean cost rate')
    ax.fill_between(cs, means - 1.96*ses, means + 1.96*ses,
                    alpha=0.25, color='steelblue', label='95% CI')
    ax.axvline(c_star, color='red', ls='--', lw=2, label=f'c* = {c_star:.2f}')
    ax.set_xlabel(r'Replacement threshold $c^*$  [replace when $\lambda^*(t) \geq c^*$]',
                  fontsize=11)
    ax.set_ylabel(r'Estimated Cost Rate  $C(c^*;\,\theta)$', fontsize=11)
    ax.set_title('Heuristic Policy Search: Cost Rate vs. Intensity Threshold', fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")


# -----------------------------------------------------------------
# 7.  Sequential Bayesian learning
# -----------------------------------------------------------------

def sequential_learning(cycles, cost_params, n_iter=3000, burnin=800):
    """
    Accumulate cycles one by one: Cycle1 -> 1+2 -> 1+2+3
    Mirrors Table 3/4 structure in Roy (2010).
    """
    print("\n" + "="*56)
    print("Sequential Bayesian Learning (accumulate cycles)")
    print("="*56)

    results = []
    for end_cycle in range(1, len(cycles) + 1):
        subset = cycles[:end_cycle]
        n_ev   = sum(len(c['events']) for c in subset)
        print(f"\n>> Using first {end_cycle} cycle(s), {n_ev} total failure events")

        samples = gibbs_hawkes(subset, n_iter=n_iter, burnin=burnin, verbose=False)
        posterior_summary(samples, label=f'(cycle 1..{end_cycle})')

        c_star, c_obs = thompson_policy_search(
            samples, cost_params,
            c_grid=np.linspace(1.0, 40.0, 20),
            n_sim=150, n_rounds=150, verbose=True)
        results.append({'n_cycles': end_cycle, 'samples': samples,
                        'c_star': c_star, 'c_obs': c_obs})

    return results


def plot_cstar_evolution(results, fname='cstar_evolution.png'):
    n_cycles = [r['n_cycles'] for r in results]
    c_stars  = [r['c_star']   for r in results]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(n_cycles, c_stars, 'o-', color='steelblue', lw=2, ms=8)
    for nc, cs in zip(n_cycles, c_stars):
        ax.annotate(f'c*={cs:.1f}', (nc, cs),
                    textcoords='offset points', xytext=(8, 4), fontsize=10)
    ax.set_xlabel('Number of cycles used for inference', fontsize=11)
    ax.set_ylabel(r'Optimal threshold $c^*$', fontsize=11)
    ax.set_title('Sequential Bayesian Learning: Evolution of Optimal Policy', fontsize=12)
    ax.set_xticks(n_cycles)
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")


# -----------------------------------------------------------------
# 8.  Simulation Verification (Theory Validation)
# -----------------------------------------------------------------
#
# Two scenarios to separate sampler correctness from identifiability:
#
#   S1 — Sparse / fast decay:
#     beta=3  (half-life ~0.23), T=2, 8 cycles, 1 repair/cycle
#     Shows that eta=alpha/beta is identifiable; alpha/beta individually are NOT
#     (scale non-identifiability, well-known for Hawkes processes)
#
#   S2 — Rich / slow decay:
#     beta=1  (half-life ~0.69), T=5, 10 cycles, 2 repairs/cycle
#     More events cross repair windows → rho becomes identifiable
#     Slower decay → alpha and beta individually more identifiable
# -----------------------------------------------------------------

_SCENARIOS = [
    dict(
        tag='S1', label='Sparse (fast decay)',
        TRUE=dict(mu0=2.0, alpha=0.5, beta=3.0, eta=0.5/3.0, rho=0.3),
        n_cycles=8,  T_max=2.0,
        repair_fn=lambda T: [T / 2],             # 1 repair at midpoint
        n_iter=5000, burnin=1000,
    ),
    dict(
        tag='S2', label='Rich (slow decay, long T, 2 repairs)',
        TRUE=dict(mu0=2.0, alpha=0.5, beta=1.0, eta=0.5/1.0, rho=0.3),
        n_cycles=10, T_max=5.0,
        repair_fn=lambda T: [T / 3, 2 * T / 3],  # 2 repairs at 1/3 and 2/3
        n_iter=5000, burnin=1000,
    ),
]


def _coverage_check(samples, TRUE, tag):
    """Print coverage table; return list of bool per parameter."""
    print(f"\n  -- Coverage ({tag}) --")
    print(f"  {'Param':8s}  {'Truth':>8s}  {'Post.Mean':>10s}  "
          f"{'95% CI':^22s}  Covered?")
    print("  " + "-" * 60)
    covered_all = []
    for key, tkey in [('mu0','mu0'), ('alpha','alpha'), ('beta','beta'), ('eta','eta')]:
        v        = np.array([s[key] for s in samples])
        lo, hi   = np.percentile(v, 2.5), np.percentile(v, 97.5)
        truth    = TRUE[tkey]
        covered  = lo <= truth <= hi
        covered_all.append(covered)
        print(f"  {key:8s}  {truth:8.4f}  {v.mean():10.4f}  "
              f"[{lo:8.4f}, {hi:8.4f}]  {'YES' if covered else 'NO '}")
    rho_mat = np.array([s['rho'] for s in samples])
    for r in range(rho_mat.shape[1]):
        v        = rho_mat[:, r]
        lo, hi   = np.percentile(v, 2.5), np.percentile(v, 97.5)
        truth    = TRUE['rho']
        covered  = lo <= truth <= hi
        covered_all.append(covered)
        print(f"  rho_{r+1:2d}    {truth:8.4f}  {v.mean():10.4f}  "
              f"[{lo:8.4f}, {hi:8.4f}]  {'YES' if covered else 'NO '}")
    pct = 100.0 * sum(covered_all) / len(covered_all)
    print(f"\n  Overall: {sum(covered_all)}/{len(covered_all)}  ({pct:.0f}%)",
          " [PASS]" if pct >= 75 else " [WARN]")
    return covered_all


def simulation_verification(seed=42, verbose=True):
    """
    Run S1 and S2 scenarios, compare coverage, generate comparison figure.
    """
    all_results = []
    for sc in _SCENARIOS:
        TRUE = sc['TRUE']
        print("\n" + "=" * 56)
        print(f"Scenario {sc['tag']}: {sc['label']}")
        print(f"  True: mu0={TRUE['mu0']}  alpha={TRUE['alpha']}  "
              f"beta={TRUE['beta']}  eta={TRUE['eta']:.4f}  rho={TRUE['rho']}")
        print(f"  {sc['n_cycles']} cycles  T={sc['T_max']}  "
              f"repairs/cycle={len(sc['repair_fn'](sc['T_max']))}")
        print("=" * 56)

        np.random.seed(seed)
        sim_cycles = []
        for k in range(sc['n_cycles']):
            rep_times = sc['repair_fn'](sc['T_max'])
            ev, rep, T = simulate_hawkes_with_repair(
                TRUE['mu0'], TRUE['alpha'], TRUE['beta'], TRUE['rho'],
                repair_times=rep_times, T_max=sc['T_max'])
            sim_cycles.append({'id': k + 1, 'events': ev, 'repairs': rep, 'T': T})

        total_ev = sum(len(c['events']) for c in sim_cycles)
        print(f"  Generated: {total_ev} events total  "
              f"({total_ev/sc['n_cycles']:.1f} avg/cycle)")
        for c in sim_cycles:
            print(f"    Cycle {c['id']:2d}: {len(c['events'])} events  "
                  f"repairs at {[round(r,2) for r in c['repairs'].tolist()]}")

        samples = gibbs_hawkes(sim_cycles, n_iter=sc['n_iter'], burnin=sc['burnin'],
                               mh_step=0.55, verbose=verbose)
        posterior_summary(samples, label=f'({sc["tag"]} sim data)')
        covered = _coverage_check(samples, TRUE, sc['tag'])

        sc_result = dict(sc)          # shallow copy
        sc_result['samples']    = samples
        sc_result['sim_cycles'] = sim_cycles
        sc_result['covered']    = covered
        all_results.append(sc_result)

    plot_sim_comparison(all_results, fname=out('sim_verification.png'))
    return all_results


def plot_sim_comparison(results, fname='sim_verification.png'):
    """
    Left = S1 (sparse), Right = S2 (rich).
    Rows: mu0, alpha, beta, eta, rho (pooled), intensity.
    """
    keys   = ['mu0', 'alpha', 'beta', 'eta']
    labels = [r'$\mu_0$', r'$\alpha$', r'$\beta$', r'$\eta=\alpha/\beta$']

    n_rows = len(keys) + 2          # 4 params + rho row + intensity row
    n_cols = len(results)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 5 * n_rows // 2))
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    for col, sc in enumerate(results):
        samples    = sc['samples']
        TRUE       = sc['TRUE']
        sim_cycles = sc['sim_cycles']
        truths     = [TRUE['mu0'], TRUE['alpha'], TRUE['beta'], TRUE['eta']]

        # --- rows 0-3: main parameters ---
        for row, (key, lbl, truth) in enumerate(zip(keys, labels, truths)):
            ax      = axes[row, col]
            v       = np.array([s[key] for s in samples])
            lo, hi  = np.percentile(v, 2.5), np.percentile(v, 97.5)
            covered = lo <= truth <= hi
            ax.hist(v, bins=50, density=True, color='steelblue', alpha=0.70)
            ax.axvline(truth,    color='red',         lw=2.2, label=f'True={truth:.3f}')
            ax.axvline(v.mean(), color='darkorange',  lw=1.8, ls='--',
                       label=f'Mean={v.mean():.2f}')
            ax.axvspan(lo, hi,   alpha=0.15, color='steelblue')
            c = 'darkgreen' if covered else 'crimson'
            s = 'OK' if covered else 'MISS'
            ax.set_title(f'{sc["tag"]} {lbl} [{s}]', color=c, fontsize=9,
                         fontweight='bold')
            ax.legend(fontsize=6.5)

        # --- row 4: rho posteriors overlaid ---
        ax_rho  = axes[len(keys), col]
        rho_mat = np.array([s['rho'] for s in samples])
        colors  = plt.cm.tab10(np.linspace(0, 0.85, rho_mat.shape[1]))
        for r in range(rho_mat.shape[1]):
            v = rho_mat[:, r]
            ax_rho.hist(v, bins=40, density=True, alpha=0.30, color=colors[r],
                        label=f'r{r+1} m={v.mean():.2f}')
        ax_rho.axvline(TRUE['rho'], color='red', lw=2.2,
                       label=f"True={TRUE['rho']}")
        ax_rho.set_title(f'{sc["tag"]}  rho (all repairs)', fontsize=9)
        ax_rho.legend(fontsize=6, ncol=3)
        ax_rho.set_xlabel(r'$\rho$ (repair quality)', fontsize=8)

        # --- row 5: intensity recovery on cycle 0 ---
        ax_lam = axes[len(keys) + 1, col]
        c0     = sim_cycles[0]
        med    = {k: np.median([s[k] for s in samples])
                  for k in ('mu0', 'alpha', 'beta')}

        def lam(t, evs, mu0, alpha, beta):
            return mu0 + sum(alpha * np.exp(-beta * (t - tj))
                             for tj in evs if tj < t)

        ts       = np.linspace(0, c0['T'], 400)
        lam_true = [lam(t, c0['events'], TRUE['mu0'],  TRUE['alpha'],  TRUE['beta'])  for t in ts]
        lam_post = [lam(t, c0['events'], med['mu0'],   med['alpha'],   med['beta'])   for t in ts]
        ax_lam.plot(ts, lam_true, 'r-',  lw=2,   label='True params')
        ax_lam.plot(ts, lam_post, 'b--', lw=1.8, label='Post. median')
        if len(c0['repairs']) > 0:
            for tr in c0['repairs']:
                ax_lam.axvline(tr, color='green', ls=':', lw=1.2, alpha=0.8)
        ax_lam.eventplot(c0['events'], lineoffsets=-0.5, linelengths=0.6,
                         colors='gray', alpha=0.7)
        ax_lam.set_title(f'{sc["tag"]}  Intensity (cycle 1)', fontsize=9)
        ax_lam.set_xlabel('Time', fontsize=8)
        ax_lam.set_ylabel(r'$\lambda^*(t)$', fontsize=8)
        ax_lam.legend(fontsize=7)

    fig.suptitle(
        'Simulation Verification: S1 (Sparse) vs S2 (Rich, Longer Observation)\n'
        'Red = truth  |  Orange dashed = post.mean  |  Blue band = 95% CI  |  '
        'Green dotted = repair time',
        fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")


# -----------------------------------------------------------------
# 9.  Main
# -----------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 56)
    print("Hawkes Maintenance: Full Bayesian DA-Gibbs + Heuristic Policy")
    print("Dataset: Proschan (1963) airplane air-conditioner (Roy 2010)")
    print("=" * 56)

    # (A) Full-data Gibbs on real Proschan data
    print("\n[A] Full data (3 cycles) DA-Gibbs (Uniform prior)...")
    samples_all = gibbs_hawkes(CYCLES, n_iter=6000, burnin=1500, verbose=True)
    posterior_summary(samples_all, label='(all 3 cycles)')
    plot_posteriors(samples_all, fname=out('posterior_diagnostics.png'))

    # (B) Thompson Sampling policy optimisation
    print("\n[B] Thompson Sampling: searching optimal threshold c*...")
    c_star_all, c_obs_all = thompson_policy_search(
        samples_all, COST,
        c_grid=np.linspace(0.5, 50.0, 35),
        n_sim=300, n_rounds=350, verbose=True)
    plot_cost_landscape(c_obs_all, c_star_all, fname=out('cost_landscape.png'))

    # (C) Sequential Bayesian learning (cycle by cycle)
    print("\n[C] Sequential Bayesian learning (per cycle)...")
    seq_results = sequential_learning(CYCLES, COST, n_iter=3000, burnin=800)
    plot_cstar_evolution(seq_results, fname=out('cstar_evolution.png'))

    # (D) Simulation verification -- S1 sparse vs S2 rich scenario comparison
    print("\n[D] Simulation verification (S1 sparse vs S2 rich)...")
    simulation_verification(seed=42)

    print("\n[OK] Done! Files in", _HERE)
    print("  posterior_diagnostics.png  -- mu0/alpha/beta/eta trace + histogram")
    print("  posterior_rho.png          -- repair quality rho")
    print("  cost_landscape.png         -- C(c*) vs threshold")
    print("  cstar_evolution.png        -- sequential c* evolution")
    print("  sim_verification.png       -- simulation recovery test")
