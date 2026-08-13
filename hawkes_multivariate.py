"""
K=3 Multivariate Hawkes Process — MetroPT-3 Air Compressor
===========================================================
Event types (three APU sensor streams):
  Type 0  LPS                (10-min per-signal debounce)   low-pressure alarm,
                              event = raw 0->1 transition
  Type 1  Towers             (abnormal duty-cycle duration)  tower filtration
  Type 2  DV_electric        (abnormal duty-cycle duration)  discharge valve

A 2-minute cross-signal debounce is applied globally to remove contemporaneous
co-failures (multiple sensors responding within seconds to the same physical
fault). Shrunk from the original 10 minutes on 2026-08-12 — see
`load_multivariate_cycles`'s docstring for why.

Time unit: HOURS throughout (priors, intensities, beta).

**2026-08-12 event-definition redesign (Towers/DV-electric only).**
The original Type 1/2 definition (raw 1->0 / 0->1 state transition, 1-hr
debounce) was discovered on 2026-08-11 to be invalid: before any debounce,
Towers flips 32,290 times (median gap 2 min) and DV_eletric flips 15,724
times (median gap 17 min) over the ~7-month window — both consistent with
routine compressor duty-cycling, not sporadic failure events. See
roy_km/wiki/project_hawkes_maintenance.md's 2026-08-11 danger callout and
this repo's README "Known Limitations" for the full writeup.

Roy's decision (2026-08-12): redefine the "event" for these two signals as
**an abnormal duty-cycle duration**, not a state transition. For each signal,
p99 thresholds are computed separately for ON-duration and OFF-duration runs
across the full dataset (see `_extract_runs` / `_duration_anomaly_events`).
A run that reaches its threshold fires exactly one event, timestamped at
`run_start + threshold` (first-crossing, not run-end) so *each individual
event's timing* is causal — deciding it fired only uses that run's own
elapsed duration, not its eventual total length or any other run. This is
NOT the same as the pipeline being real-time-deployable end to end: the p99
thresholds themselves are fit with full-dataset hindsight (same retrospective
convention as this project's other fixed constants, e.g. the debounce
windows), so they encode information a live system wouldn't have at cycle 1.
LPS is unaffected (127 raw transitions, median gap 24h — genuinely sparse
already) and keeps the original transition-based definition.

**2026-08-12 小o review (first pass, incorporated):** caught that the first
and last run of each duration_anomaly signal are left-/right-censored (see
`_extract_runs`) and must be excluded from thresholding/event-firing — fixed
below. Also flagged that the 10-minute cross-signal debounce (designed to
strip literal same-instant multi-sensor artifacts under the old
transition-based definition) now measurably suppresses genuine cross-type
pairs under the new, already-sparse definition: 213/922 (23%) of raw
Towers/DV/LPS events are dropped for being within 10 min of a
different-type event, concentrated on DV↔Towers (155 of those 213) — exactly
the pathway the K=3 model exists to characterize. Not yet resolved; flagged
to Roy before the official full re-run (see README "Known Limitations").

This event definition is an engineering judgment call, not something Roy
specified down to the exact formula — flagged for 小o review and Roy's
sign-off before the official full re-run.

Model
-----
  lambda_k*(t) = mu_k + sum_{j=0}^{K-1} alpha_{kj}
                         * sum_{t_i^(j) < t} exp(-beta*(t - t_i^(j)))

  alpha_{kj} = eta_{kj} * beta,  eta_{kj} in (0,1)

  Shared decay rate beta (one scale for all pairs).
  Stationarity: spectral_radius(eta_matrix) < 1.

Priors
------
  mu_k   ~ Uniform(0.0001, 1.0)   [events/hour]
  eta_kj ~ Uniform(0, 1)
  beta   ~ Uniform(0.1, 100)      [1/hour]

DA-Gibbs steps (per iteration)
-------------------------------
  1. z_i^(k): Categorical over background + all past events of all types
  2. mu_k:    TruncGamma(1+n_bg_k, 1/T_total)  on prior bounds
  3. eta_kj:  TruncGamma(1+n_kj,   1/(beta*Lambda_j))  on (0,1)
              + spectral-radius rejection for stationarity
  4. beta:    MH log-normal proposal

Key result
----------
  PROVISIONAL — pending official re-run under the new Towers/DV event
  definition above. Do not cite the pre-2026-08-12 "beta=0.88/hr,
  DV<-LPS/Towers" numbers; they were computed on the invalid transition-based
  event definition.
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gamma as gamma_dist

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import hawkes_maintenance_bayes as hmb

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
# Time unit: HOURS (events/hour, beta in 1/hour)
#   LPS 10-min per-signal debounce → min gap = 0.167 hr; Towers/DV have no
#   per-signal debounce (deb_hr=0) since abnormal-duration events are
#   already sparse by construction (2026-08-12 redesign)
#   beta ~ U(0.1, 100)/hr  →  half-lives from 0.007 hr (25 s) to 6.9 hr
_PRIOR = {'mu': (0.0001, 1.0), 'beta': (0.1, 100.0)}
_TIME_UNIT = 'hours'          # label for plots / summaries

_SIGNALS = [
    dict(col='LPS', event_type='transition', from_v=0, to_v=1, deb_hr=10/60,
         label='LPS (low-pressure alarm)'),
    dict(col='Towers', event_type='duration_anomaly', pct=99, deb_hr=0.0,
         label='Towers (abnormal duty-cycle duration)'),
    dict(col='DV_eletric', event_type='duration_anomaly', pct=99, deb_hr=0.0,
         label='DV-electric (abnormal duty-cycle duration)'),
]
K = len(_SIGNALS)
TYPE_NAMES = ['LPS', 'Towers', 'DV']

_CYCLE_STARTS = [pd.Timestamp('2020-02-01'), pd.Timestamp('2020-04-30'),
                 pd.Timestamp('2020-06-08'), pd.Timestamp('2020-07-16')]
_CYCLE_ENDS   = [pd.Timestamp('2020-04-30'), pd.Timestamp('2020-06-08'),
                 pd.Timestamp('2020-07-16'), pd.Timestamp('2020-09-01')]

CSV_PATH = 'C:/Users/roy/roy_km/_raw/MetroPT3(AirCompressor).csv'


def out(fname):
    return os.path.join(_HERE, fname)


# ------------------------------------------------------------------
# 1.  Data loading
# ------------------------------------------------------------------

def _debounce(t_raw, deb_days):
    """Sequential greedy debounce: keep an event only if it's >= deb_days
    after the last KEPT event (not just the previous raw event; comparing to
    raw neighbours only would over-thin whenever an intermediate event gets
    dropped)."""
    if len(t_raw) == 0 or deb_days <= 0:
        return t_raw
    keep_mask = np.zeros(len(t_raw), dtype=bool)
    last_kept = -np.inf
    for idx, t in enumerate(t_raw):
        if t - last_kept >= deb_days:
            keep_mask[idx] = True
            last_kept = t
    return t_raw[keep_mask]


def _extract_runs(df, col):
    """Split a binary column into maximal constant-value runs.

    Returns (vals, starts, dur_s): vals[i] in {0,1} is the run's state,
    starts[i] its start timestamp, dur_s[i] its duration in seconds — measured
    as the time until the *next* run starts (the state's own next observed
    transition), not "own last sample + an assumed sampling step". This
    needs no assumption about (possibly irregular) sampling gaps — the raw
    data has 331 gaps over 60s, up to 172,918s (~48hr), so a fixed
    median-step correction would misestimate duration for runs adjacent to
    one of those gaps.

    The first run is left-censored (its true start, before the dataset
    begins, is unknown) and the last is right-censored (still ongoing, or
    unresolved, at the point the dataset stops recording) — dur_s[0] and
    dur_s[-1] are set to NaN and MUST be dropped by the caller before
    thresholding or firing anomaly events on them.
    """
    s = df[col].fillna(0).astype(int)
    run_id = (s.diff().fillna(1) != 0).cumsum()
    g = df.groupby(run_id)
    starts = g['timestamp'].first().to_numpy()
    vals   = s.groupby(run_id).first().to_numpy()
    dur_s  = np.full(len(starts), np.nan)
    dur_s[:-1] = np.diff(starts) / np.timedelta64(1, 's')
    return vals, starts, dur_s


def _duration_anomaly_events(vals, starts, dur_s, on_thr_s, off_thr_s):
    """First-crossing abnormal-duration events (see module docstring).

    A run fires exactly one event, at `start + threshold`, once its elapsed
    duration strictly exceeds the threshold for its state (ON uses
    on_thr_s, OFF uses off_thr_s). Runs that resolve before crossing their
    threshold fire nothing. Timestamped at first-crossing (not run end) so
    the definition is causal: it only uses information available at the
    moment the event fires, not the run's eventual total length.

    Strict `>` (not `>=`) matters here: Towers OFF-duration is quantized,
    with 23.4% of all OFF runs landing exactly on its p99 value (60s) —
    almost certainly a control-loop lockout floor, not variation in failure
    risk. `>=` would flag that entire quantized mode as "anomalous" (24%
    of runs); `>` correctly isolates only the runs that exceed it (0.5%).
    """
    thr_s   = np.where(vals == 1, on_thr_s, off_thr_s)
    is_anom = dur_s > thr_s
    fire_ts = (pd.to_datetime(starts[is_anom])
               + pd.to_timedelta(thr_s[is_anom], unit='s'))
    return pd.Series(fire_ts).sort_values().reset_index(drop=True)


def load_multivariate_cycles(csv_path=CSV_PATH, cross_deb_hr=2/60, verbose=True):
    """
    Returns: list of n_cycles dicts, each with
        {'id': int, 'T': float (hours), 'events': [np.array, ...] (K arrays)}

    cross_deb_hr: after any event of any type, no event of any type
        for this many hours.  Removes contemporaneous co-failures
        (multiple sensors responding to the same physical event within
        seconds) while keeping events genuinely separated in time.

    2026-08-12: shrunk from 10 min to 2 min after 小o review + Roy's decision.
    Under the old transition-based event definition, 10 min was needed to
    strip routine near-simultaneous duty-cycle noise. Under the new
    abnormal-duration definition the events are already sparse, and at 10
    min this debounce was found to silently drop 226/951 (23.8%) of raw
    events for being within 10 min of a different-type event — concentrated
    on DV<->Towers (167 of those), the exact pathway the K=3 model exists to
    characterize. At 2 min the drop rate is 8/951 (0.8%); at 30s it's 0/951
    (no genuinely-simultaneous multi-sensor artifacts left to strip at all
    under this event definition) — see 小o review notes above.
    """
    if verbose:
        print(f"  Reading {os.path.basename(csv_path)} ...")
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Extract per-signal raw event times: LPS uses state transitions;
    # Towers/DV-electric use abnormal duty-cycle-duration onsets (2026-08-12
    # redesign, see module docstring) since their raw transitions are routine
    # duty-cycling, not sparse failure events.
    evt_abs = []
    anomaly_thresholds = {}
    for sig in _SIGNALS:
        if sig['event_type'] == 'transition':
            s  = df[sig['col']].fillna(0).astype(int)
            tr = (s.shift(1) == sig['from_v']) & (s == sig['to_v'])
            evt_abs.append(df.loc[tr, 'timestamp'].reset_index(drop=True))
        else:  # 'duration_anomaly'
            vals, starts, dur_s = _extract_runs(df, sig['col'])
            # Drop the left-censored first run and right-censored last run
            # (unknown true start/end — see _extract_runs docstring) before
            # they can pollute the threshold estimate or fire a spurious
            # boundary event.
            vals, starts, dur_s = vals[1:-1], starts[1:-1], dur_s[1:-1]
            on_thr_s  = float(np.percentile(dur_s[vals == 1], sig['pct']))
            off_thr_s = float(np.percentile(dur_s[vals == 0], sig['pct']))
            anomaly_thresholds[sig['col']] = {'on_s': on_thr_s, 'off_s': off_thr_s}
            evt_abs.append(_duration_anomaly_events(
                vals, starts, dur_s, on_thr_s, off_thr_s))
    if verbose and anomaly_thresholds:
        print("  Abnormal duty-cycle duration thresholds (p99, full dataset):")
        for col, thr in anomaly_thresholds.items():
            print(f"    {col:12s}  ON >{thr['on_s']:8.1f}s   "
                  f"OFF >{thr['off_s']:8.1f}s")

    cycles = []
    for c_idx, (cs, ce) in enumerate(zip(_CYCLE_STARTS, _CYCLE_ENDS)):
        T = (ce - cs).total_seconds() / 3600          # hours

        # Per-signal debounce first
        evts_raw = []
        for sig, ea in zip(_SIGNALS, evt_abs):
            mask  = (ea >= cs) & (ea < ce)
            t_raw = np.array([(t - cs).total_seconds() / 3600
                               for t in ea[mask]])
            evts_raw.append(_debounce(t_raw, sig['deb_hr']))

        # Cross-signal debounce: merge → sort → drop events too close to any
        # previous kept event (regardless of type)
        merged = sorted((t, k)
                        for k, arr in enumerate(evts_raw)
                        for t in arr)
        last_kept = -np.inf
        kept = []
        for t, k in merged:
            if t - last_kept >= cross_deb_hr:
                kept.append((t, k))
                last_kept = t

        evts_k = [np.array([t for t, k_ in kept if k_ == k])
                  for k in range(K)]
        cycles.append({'id': c_idx + 1, 'T': T, 'events': evts_k})

    if verbose:
        print(f"  {K} event types, {len(cycles)} cycles  "
              f"[time unit = hours, cross_deb={cross_deb_hr*60:.1f}min]")
        for k, sig in enumerate(_SIGNALS):
            counts = [len(c['events'][k]) for c in cycles]
            print(f"    Type {k} ({sig['label']:<36s}): "
                  f"{counts}  total={sum(counts)}")
    return cycles


# ------------------------------------------------------------------
# 2.  Compensator (no intra-cycle repairs)
# ------------------------------------------------------------------

def compensator_j(events_j, T, beta):
    """Integral of exp(-beta*(t-s)) ds from s to T, summed over events_j."""
    if len(events_j) == 0:
        return 0.0
    return float(np.sum((1.0 - np.exp(-beta * (T - events_j))) / beta))


def log_likelihood_multivariate_cycle(mu, eta_mat, beta, cycle):
    """Observed-data log-likelihood of ONE cycle's K-variate event data under
    (mu, eta_mat, beta), with the latent branching assignment z integrated
    out (2026-08-13, terminology corrected after 小o review: this is NOT a
    "marginal likelihood" in the Bayesian model-evidence sense -- theta is
    still a fixed input, nothing is integrated over theta's prior). It's the
    direct point-process likelihood (sum of log-intensity at each event,
    minus the compensator), same closed form as the univariate version in
    hawkes_pt.py's log_likelihood_hawkes() extended to K types; no explicit
    z needed since Hawkes process likelihoods have this closed form
    regardless of what DA-Gibbs samples internally.

    Modeling assumptions this formula bakes in (小o review, 2026-08-13):
    (1) no residual excitation history carries across a cycle boundary --
    each cycle starts "fresh" at intensity mu_k, so the likelihood has no
    cross-cycle history term; (2) simultaneous-timestamp events never excite
    each other (matches the strict `<` used in Gibbs Step 1's branching
    candidates and here). Both are real modeling choices for coarse or
    cycle-segmented timestamp data, not incidental implementation details.

    2026-08-13, added for [[project_hawkes_maintenance]]'s LOO model
    comparison (model_comparison.py): treats CYCLE as the unit of comparison
    (there are only 4). This is valid specifically because each cycle is a
    separated maintenance period where the Hawkes history genuinely resets
    (assumption (1) above) -- it answers "how well does this model predict a
    whole new cycle", not a general exchangeability claim about Hawkes data
    (individual events within a cycle are NOT exchangeable under a
    self-exciting process; a different question -- predicting further
    events within an ONGOING cycle from its own prefix history -- would need
    a different evaluation, e.g. leave-future-out/rolling-origin scoring,
    not addressed here).
    """
    T    = cycle['T']
    evts = cycle['events']
    ll   = 0.0
    for k in range(K):
        ek = evts[k]
        if len(ek) > 0:
            lam = np.full(len(ek), mu[k])
            for j in range(K):
                ej = evts[j]
                if len(ej) == 0 or eta_mat[k, j] == 0.0:
                    continue
                diff = ek[:, None] - ej[None, :]           # (n_k, n_j)
                contrib = np.where(diff > 0, np.exp(-beta * np.where(diff > 0, diff, 0.0)), 0.0)
                lam = lam + eta_mat[k, j] * beta * contrib.sum(axis=1)
            if np.any(lam <= 0):
                return -np.inf
            ll += float(np.sum(np.log(lam)))
        ll -= mu[k] * T
        for j in range(K):
            if eta_mat[k, j] == 0.0:
                continue
            ll -= eta_mat[k, j] * beta * compensator_j(evts[j], T, beta)
    return ll


# ------------------------------------------------------------------
# 3.  Log-conditional for beta (multivariate)
# ------------------------------------------------------------------

def log_beta_cond_multi(beta_val, eta_mat, n_off_total, dt_off_total,
                         cycles, beta_range):
    if not (beta_range[0] < beta_val < beta_range[1]):
        return -np.inf
    # Compensator: Lambda_j = sum over cycles of compensator for type-j events
    Lambda_j = np.array([
        sum(compensator_j(c['events'][j], c['T'], beta_val)
            for c in cycles)
        for j in range(K)
    ])
    # Column sum of eta: how much each source type j contributes to all sinks
    eta_col = eta_mat.sum(axis=0)   # shape (K,)
    comp_total = float(eta_col @ Lambda_j)  # scalar
    return (n_off_total * np.log(beta_val)
            - beta_val * dt_off_total
            - beta_val * comp_total)


# ------------------------------------------------------------------
# 4.  K-variate DA-Gibbs sampler
# ------------------------------------------------------------------

def gibbs_multivariate(cycles, n_iter=6000, burnin=1500, mh_step=0.55,
                        verbose=True, restrict_diagonal=False):
    """
    Full Bayesian DA-Gibbs for K-variate Hawkes (shared beta, no repairs).
    Returns post-burnin samples.

    restrict_diagonal (2026-08-13, added for [[project_hawkes_maintenance]]'s
    model-comparison work): when True, fits the RESTRICTED model with no
    cross-type excitation (eta_kj = 0 for k != j) -- each type only branches
    from its own past events, equivalent to K independent univariate
    self-exciting Hawkes processes sharing nothing but this being run in one
    pass. Used as the null/simpler model in the WAIC/LOO comparison against
    the full cross-excitation model (see model_comparison.py) that addresses
    the "CI-excludes-zero on a positive-support prior is a weak significance
    signal" limitation noted in README.md.
    """
    total_T = sum(c['T'] for c in cycles)

    # Initialise
    mu      = np.array([sum(len(c['events'][k]) for c in cycles)
                        for k in range(K)],
                       dtype=float) / total_T * 0.5
    eta_mat = np.full((K, K), 0.1)   # branching-ratio matrix
    beta    = 2.0                     # 2 /hr → half-life ~21 min (hourly time unit)

    samples     = []
    mh_accepted = 0

    for it in range(n_iter):
        if verbose and it % 1000 == 0:
            eta_diag = np.diag(eta_mat)
            total_ev = sum(sum(len(c['events'][k]) for k in range(K)) for c in cycles)
            off_frac = n_off.sum() / max(total_ev, 1) if it > 0 else 0.0
            print(f"  iter {it:5d}/{n_iter} | "
                  f"mu={mu.mean():.3f}  beta={beta:.3f}  "
                  f"eta_diag={np.round(eta_diag, 3)}  off_frac={off_frac:.2f}")

        # Accumulators
        n_bg    = np.zeros(K)
        n_off   = np.zeros((K, K))   # n_off[k,j] = type-k events with type-j parent
        dt_off  = 0.0                # sum of all offspring inter-event times
        Lambda  = np.zeros(K)        # Lambda_j: compensator per source type j

        for c in cycles:
            T      = c['T']
            evts   = c['events']     # list of K arrays

            # Compensator contribution from this cycle
            for j in range(K):
                Lambda[j] += compensator_j(evts[j], T, beta)

            # Step 1: Branching assignment for each type k
            for k in range(K):
                for t_ik in evts[k]:
                    # Build weight vector
                    w    = [mu[k]]
                    info = [(None, None)]   # (parent_type, parent_dt)
                    # restrict_diagonal: only type k's own past events can be
                    # parents (eta_kj is forced to 0 for j!=k in Step 3 below
                    # anyway, so this is equivalent to just skipping candidates
                    # that would always get weight 0 -- done explicitly here
                    # to avoid ever evaluating the excluded cross-type sums).
                    source_types = [k] if restrict_diagonal else range(K)
                    for j in source_types:
                        past = evts[j][evts[j] < t_ik]
                        if len(past) == 0:
                            continue
                        dts = t_ik - past
                        ws  = eta_mat[k, j] * beta * np.exp(-beta * dts)
                        for dt_val, w_val in zip(dts, ws):
                            w.append(max(w_val, 1e-15))
                            info.append((j, dt_val))

                    w = np.array(w, dtype=float)
                    w /= w.sum()
                    chosen = np.random.choice(len(w), p=w)
                    par_j, par_dt = info[chosen]

                    if par_j is None:
                        n_bg[k] += 1
                    else:
                        n_off[k, par_j] += 1
                        dt_off += par_dt

        n_off_total = n_off.sum()

        # Step 2: Sample mu_k
        for k in range(K):
            mu[k] = hmb.sample_trunc_gamma(
                shape=1.0 + n_bg[k],
                scale=1.0 / (total_T + 1e-12),
                lo=_PRIOR['mu'][0], hi=_PRIOR['mu'][1])

        # Step 3: Sample eta_kj independently, then check stationarity
        new_eta = np.zeros((K, K))
        sink_source_pairs = [(k, k) for k in range(K)] if restrict_diagonal \
            else [(k, j) for k in range(K) for j in range(K)]
        for k, j in sink_source_pairs:
            scale  = 1.0 / (beta * Lambda[j] + 1e-12)
            new_eta[k, j] = hmb.sample_trunc_gamma(
                shape=1.0 + n_off[k, j],
                scale=scale,
                lo=1e-6, hi=1.0 - 1e-6)

        # Stationarity check: spectral radius < 1
        spec_rad = max(abs(np.linalg.eigvals(new_eta)))
        if spec_rad < 1.0:
            eta_mat = new_eta
        # else: keep previous eta_mat (reject entire matrix update)

        # State invariant (2026-08-13, made explicit after 小o review flagged
        # this as unverifiable from a partial code excerpt): restrict_diagonal
        # must keep off-diagonal eta EXACTLY zero at all times, since
        # log_beta_cond_multi() and log_likelihood_multivariate_cycle() both
        # sum over the FULL eta matrix (they don't know about
        # restrict_diagonal) -- any stray nonzero off-diagonal entry would
        # silently leak cross-type excitation back into the "restricted"
        # model's beta-conditional and held-out likelihood. This holds by
        # construction (new_eta is freshly zeroed every iteration and only
        # diagonal entries are ever written into when restrict_diagonal is
        # True, and spectral radius of a nonnegative diagonal matrix in
        # (0,1) is always < 1 so this branch always takes the `if`), but the
        # assertion makes that construction argument checkable at runtime
        # rather than relying on it never regressing.
        if restrict_diagonal:
            off_diag = eta_mat - np.diag(np.diag(eta_mat))
            assert np.all(off_diag == 0.0), \
                "restrict_diagonal invariant violated: nonzero off-diagonal eta"

        # Step 4: MH for beta (log-normal proposal)
        # Symmetric in log(beta), not in beta, so add the Hastings/Jacobian
        # correction log(beta_prop/beta).
        beta_prop = beta * np.exp(mh_step * np.random.randn())
        log_r = (log_beta_cond_multi(beta_prop, eta_mat, n_off_total,
                                      dt_off, cycles, _PRIOR['beta'])
                 - log_beta_cond_multi(beta,      eta_mat, n_off_total,
                                        dt_off, cycles, _PRIOR['beta'])
                 + np.log(beta_prop / beta))
        if np.log(np.random.rand()) < log_r:
            beta = beta_prop
            mh_accepted += 1

        samples.append({
            'mu':      mu.copy(),
            'eta':     eta_mat.copy(),
            'beta':    beta,
        })

    mh_rate = mh_accepted / n_iter
    if verbose:
        status = 'OK' if 0.15 < mh_rate < 0.60 else 'adjust mh_step'
        print(f"  MH accept rate (beta) = {mh_rate:.2%}  [{status}]")

    return samples[burnin:]


# ------------------------------------------------------------------
# 5.  Posterior summary
# ------------------------------------------------------------------

def posterior_summary_multi(samples):
    mu_arr  = np.array([s['mu']  for s in samples])   # (S, K)
    eta_arr = np.array([s['eta'] for s in samples])   # (S, K, K)
    beta_arr = np.array([s['beta'] for s in samples])

    print(f"\n{'-'*64}")
    print(f"Posterior Summary  (K=3 Multivariate Hawkes)")
    print(f"{'-'*64}")

    print(f"\n--- Background rates mu_k ---")
    print(f"{'Type':20s}  {'Mean':>8s}  {'Std':>7s}  {'2.5%':>8s}  {'97.5%':>8s}")
    for k, name in enumerate(TYPE_NAMES):
        v = mu_arr[:, k]
        print(f"{'mu_'+name:20s}  {v.mean():8.4f}  {v.std():7.4f}  "
              f"{np.percentile(v,2.5):8.4f}  {np.percentile(v,97.5):8.4f}")

    print(f"\n--- Decay rate beta [1/hr] ---")
    print(f"{'beta':20s}  {beta_arr.mean():8.4f}  {beta_arr.std():7.4f}  "
          f"{np.percentile(beta_arr,2.5):8.4f}  {np.percentile(beta_arr,97.5):8.4f}")
    hl_hr = np.log(2) / beta_arr.mean()
    print(f"  half-life = ln2/beta = {hl_hr:.2f} hr = {hl_hr*60:.0f} min")

    print(f"\n--- Branching-ratio matrix eta_kj  (row=sink k, col=source j) ---")
    print(f"           {'  '.join(f'{n:>8s}' for n in TYPE_NAMES)}")
    for k, sink in enumerate(TYPE_NAMES):
        row = eta_arr[:, k, :].mean(axis=0)
        ci_lo = np.percentile(eta_arr[:, k, :], 2.5, axis=0)
        ci_hi = np.percentile(eta_arr[:, k, :], 97.5, axis=0)
        vals = '  '.join(f"{m:6.3f}({l:.2f},{h:.2f})"
                         for m, l, h in zip(row, ci_lo, ci_hi))
        print(f"  {sink:>6s} <-  {vals}")


# ------------------------------------------------------------------
# 6.  Plots
# ------------------------------------------------------------------

def plot_excitation_matrix(samples, fname='multivariate_eta_heatmap.png'):
    """Heatmap of posterior mean eta_kj with 95% CI annotations."""
    eta_arr  = np.array([s['eta'] for s in samples])   # (S, K, K)
    eta_mean = eta_arr.mean(axis=0)
    eta_lo   = np.percentile(eta_arr, 2.5,  axis=0)
    eta_hi   = np.percentile(eta_arr, 97.5, axis=0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(eta_mean, cmap='YlOrRd', vmin=0, vmax=min(eta_mean.max()*1.2, 1))

    for k in range(K):
        for j in range(K):
            ax.text(j, k,
                    f"{eta_mean[k,j]:.3f}\n[{eta_lo[k,j]:.2f},{eta_hi[k,j]:.2f}]",
                    ha='center', va='center', fontsize=8, color='black')

    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels([f'Source\n{n}' for n in TYPE_NAMES], fontsize=10)
    ax.set_yticklabels([f'Sink {n}' for n in TYPE_NAMES], fontsize=10)
    ax.set_title(r'Posterior mean $\eta_{kj}$  (branching-ratio matrix)'
                 '\nrow = event type triggered,  col = triggering type',
                 fontsize=11)
    plt.colorbar(im, ax=ax, label=r'$\eta_{kj} = \alpha_{kj}/\beta$')
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")
    plt.close()


def plot_multi_traces(samples, fname='multivariate_traces.png'):
    """Trace + histogram for mu_k (k=0..K-1) and beta."""
    mu_arr   = np.array([s['mu']   for s in samples])
    beta_arr = np.array([s['beta'] for s in samples])

    n_rows = K + 1
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 3 * n_rows))

    for k, name in enumerate(TYPE_NAMES):
        v = mu_arr[:, k]
        axes[k, 0].plot(v, lw=0.4, color='steelblue')
        axes[k, 0].set_title(f'Trace: mu_{name}', fontsize=10)
        axes[k, 1].hist(v, bins=50, density=True, color='steelblue', alpha=0.75)
        axes[k, 1].axvline(v.mean(), color='red', ls='--', lw=1.5,
                            label=f'mean={v.mean():.3f}')
        axes[k, 1].set_title(f'Posterior: mu_{name}', fontsize=10)
        axes[k, 1].legend(fontsize=8)

    axes[K, 0].plot(beta_arr, lw=0.4, color='darkorange')
    axes[K, 0].set_title('Trace: beta', fontsize=10)
    axes[K, 1].hist(beta_arr, bins=50, density=True, color='darkorange', alpha=0.75)
    axes[K, 1].axvline(beta_arr.mean(), color='red', ls='--', lw=1.5,
                        label=f'mean={beta_arr.mean():.3f}')
    axes[K, 1].set_title('Posterior: beta', fontsize=10)
    axes[K, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")
    plt.close()


def plot_event_counts(cycles, fname='multivariate_event_counts.png'):
    """Grouped bar chart: event counts per cycle per type."""
    n_cycles = len(cycles)
    x  = np.arange(n_cycles)
    w  = 0.25
    colors = ['steelblue', 'darkorange', 'green']

    fig, ax = plt.subplots(figsize=(9, 4))
    for k, (name, col) in enumerate(zip(TYPE_NAMES, colors)):
        counts = [len(c['events'][k]) for c in cycles]
        ax.bar(x + (k - 1) * w, counts, w, label=name, color=col, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Cycle {c['id']}\n(T={c['T']/24:.0f}d)"
                         for c in cycles])
    ax.set_ylabel('Event count')
    ax.set_title('MetroPT-3: Events per cycle per type (after debouncing)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    print(f"  Saved: {os.path.basename(fname)}")
    plt.close()


# ------------------------------------------------------------------
# 7.  Main
# ------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 64)
    print("K=3 Multivariate Hawkes — MetroPT-3 Air Compressor APU")
    print("=" * 64)

    # [A] Load
    print("\n[A] Loading 3-variate event data...")
    cycles = load_multivariate_cycles(CSV_PATH, cross_deb_hr=2/60, verbose=True)

    plot_event_counts(cycles, out('multivariate_event_counts.png'))

    # [B] DA-Gibbs
    print("\n[B] K=3 DA-Gibbs inference (6000 iter, burnin 1500)...")
    np.random.seed(2024)
    samples = gibbs_multivariate(cycles, n_iter=10000, burnin=2000,
                                  mh_step=0.40, verbose=True)

    # [C] Posterior summary
    posterior_summary_multi(samples)

    # [D] Plots
    print("\n[D] Generating plots...")
    plot_excitation_matrix(samples, out('multivariate_eta_heatmap.png'))
    plot_multi_traces(samples,      out('multivariate_traces.png'))

    # [E] Summary
    print("\n[OK] Done! Multivariate Hawkes files:")
    outputs = [
        'multivariate_event_counts.png',
        'multivariate_eta_heatmap.png',
        'multivariate_traces.png',
    ]
    for f in outputs:
        print(f"  {f}")
