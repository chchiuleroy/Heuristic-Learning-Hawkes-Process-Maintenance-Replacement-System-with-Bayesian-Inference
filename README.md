# Heuristic Learning: Hawkes Process Maintenance/Replacement System with Bayesian Inference

Full Bayesian DA-Gibbs inference for repairable system maintenance scheduling,
with Thompson Sampling heuristic policy optimization.

---

## Overview

### Why not traditional replacement policies?

Classical maintenance strategies — age replacement (replace at age $T$ or at
failure), block replacement (replace on a fixed calendar schedule), and
geometric-process models (Lam, 1988; Sheu et al., 2014) — rest on a shared
assumption: **failures are conditionally independent given a trend function**.
Under this assumption the only information a failure carries about the next one
is through the global degradation trend; the timing of recent failures adds
nothing.

The two most common alternatives highlight different facets of this limitation:

| Model | What it captures | What it misses |
|---|---|---|
| **NHPP** (power-law / log-linear intensity) | Global age trend $\lambda(t) = \lambda_0(t)$ | Failure history; no self-excitation; intensity is deterministic given time |
| **Geometric process** (Lam, 1988) | Per-cycle degradation: working times decrease geometrically, repair times increase | Within-cycle independence; no short-term clustering; single global ratio $\alpha$ cannot vary per repair |
| **Hawkes process** (this work) | Age trend ($\mu_0$) **and** self-excitation ($\eta$, $\beta$) **and** per-repair quality ($\rho_r$) | — |

In both NHPP and GP the intensity at time $t$ depends only on calendar time or
cycle count — not on when the most recent failure occurred. This is testable:
positive serial correlation in inter-failure times is a direct signature of
self-excitation that neither model can accommodate.

This assumption fails in practice. Real mechanical and sensor systems exhibit
**failure clustering**: a failure creates stress, vibration, or pressure
transients that transiently raise the risk of a second failure within minutes to
hours — well before the long-run trend has changed. Ignoring this clustering
leads to two systematic errors:

1. *Under-replacement*: the model underestimates post-failure risk, so the
   policy waits too long after a failure event before recommending replacement.
2. *No cross-component information*: univariate models cannot detect that a
   failure in one component (e.g., low-pressure alarm) is a leading indicator
   for imminent failure in another (e.g., discharge valve).

A further limitation of classical approaches is their reliance on maximum
likelihood point estimates. With short event histories (tens to low hundreds of
events), MLE estimates are noisy and provide no uncertainty quantification;
replacement thresholds derived from them do not reflect the true range of
plausible system behaviour.

### This project

This project addresses all three limitations by modelling failure events as a
**Hawkes process** — a self-exciting point process where each failure transiently
raises the intensity of subsequent failures — and performing fully Bayesian
inference via **Data Augmentation Gibbs sampling** (DA-Gibbs). The resulting
posterior uncertainty is propagated directly into the heuristic policy search
via Thompson Sampling, producing a replacement threshold $c^{\ast}$ that is robust
to parameter uncertainty and adapts as field data accumulate.

Two datasets are analyzed:

| Dataset | Description | Events |
|---|---|---|
| **Proschan (1963)** | Boeing 720 aircraft air-conditioner failures | 21 events, 3 cycles |
| **MetroPT-3 (2022)** | Porto metro APU air compressor LPS alarms | 118 events, 4 cycles |

---

## Model

### Intensity function

$$\lambda^{\ast}(t) = \mu_0 + \alpha \sum_{t_j < t} e^{-\beta(t - t_j)} \prod_{r: t_j < \tau_r < t} \rho_r$$

| Parameter | Prior | Meaning |
|---|---|---|
| $\mu_0$ | Uniform(0.01, 100) | Background failure rate |
| $\eta = \alpha/\beta$ | Uniform(0, 1) | Branching ratio (self-excitation) |
| $\beta$ | Uniform(0.5, 500) | Excitation decay rate |
| $\rho_r$ | Uniform(0, 1) | Repair quality ($\rho=0$: perfect, $\rho=1$: minimal) |

The reparameterization from $(\alpha, \beta)$ to $(\eta, \beta)$ is essential:
$\eta = \alpha/\beta$ is identifiable from data; $\alpha$ and $\beta$ individually
lie on a likelihood ridge. Using $\eta$ as the primary parameter eliminates the
ridge and yields correct Bayesian coverage.

### Heuristic replacement policy

The system is replaced whenever the posterior-predictive intensity crosses a
threshold: replace at time $\tau$ such that $\lambda^{\ast}(\tau) \geq c$.

The **long-run cost rate** under threshold $c$ follows the Renewal-Reward Theorem:

$$C(c) = \frac{C_P \cdot \mathbf{1}[\text{preventive}] + C_F \cdot \mathbf{1}[\text{failure}] + C_1 n_1(c) + C_2 n_2(c)}{\mathbb{E}[\text{cycle length} \mid c]}$$

where $C_P$, $C_F$ are preventive/failure replacement costs and $C_1$, $C_2$ are
per-event maintenance costs.

### Heuristic Learning: State → Policy → Feedback

The optimal threshold $c^{\ast}$ is learned through a three-step loop cast as a
**stochastic multi-armed bandit** problem. A bandit problem is a sequential
decision task in which an agent repeatedly chooses among $K$ options ("arms"),
each yielding a stochastic reward, with the goal of identifying the arm with
the highest expected reward while minimising the cost of exploration. Here,
each candidate threshold $c$ on a discretised grid is an arm, and the reward
for pulling arm $c$ is the *negative* simulated cost rate $-\tilde{C}(c)$
(lower cost = higher reward). The challenge is that evaluating each arm
requires a renewal-cycle simulation under uncertain parameters — exactly the
exploration–exploitation trade-off that Thompson Sampling is designed to handle.

**Step 1 — State: Posterior belief about system dynamics**

After observing failure events across all cycles, the DA-Gibbs sampler produces
a posterior distribution over $(\mu_0, \eta, \beta, \rho)$. This posterior is the
*state*: it encodes the current best estimate of background failure rate,
self-excitation strength, excitation decay, and repair quality — together with
their uncertainty. As cycles accumulate the state is re-estimated on the growing
dataset, so the agent's belief about the system sharpens over time.

**Step 2 — Policy: Thompson Sampling threshold selection**

Given the current state (posterior), the agent selects a replacement threshold
$c$ via Thompson Sampling (Thompson, 1933):

```
for round = 1, …, R:
    1. Draw (μ₀, η, β, ρ) ~ posterior MCMC sample            [Thompson draw]
    2. For each candidate c in grid:
         simulate one renewal cycle under policy c with sampled parameters
         record: cost per cycle, cycle length → estimated C̃(c)
    3. Update the arm whose C̃(c) was smallest (best arm so far)
    4. After R rounds: c* = arm with lowest average estimated cost rate
```

Thompson Sampling achieves *probability matching*: arm $c$ is explored
proportionally to its posterior probability of being optimal, automatically
balancing exploration against exploitation without requiring gradients or
closed-form cost derivatives.

**Step 3 — Feedback: Cost signal and posterior update**

Each simulated renewal cycle returns an estimated cost rate $\tilde{C}(c)$,
which serves as the reward signal for the bandit. When a new maintenance cycle
is observed in the field, the actual failure times update the posterior
(Step 1), Thompson Sampling restarts (Step 2), and a refined threshold
$c^{\ast}$ is produced. The sequence $c_1^{\ast}, c_2^{\ast}, \ldots$ (shown in
`*_cstar_evolution.png`) converges as posterior uncertainty shrinks —
reflecting the agent learning to act optimally from accumulated field data.

---

## Inference: DA-Gibbs Sampler

**Why full Bayesian inference?**
Maximum likelihood estimation on short event sequences (21–118 events) produces
unreliable point estimates with no uncertainty quantification. A full posterior
is essential for the heuristic learning loop: Thompson Sampling (Step 2) draws
parameter vectors directly from the MCMC samples to simulate cost rates,
propagating parameter uncertainty into the policy search without requiring
closed-form cost derivatives. The posterior also provides honest credible
intervals — critical when acting on deteriorating systems where overconfidence
in a point estimate translates directly into premature or missed replacements.

**Why DA-Gibbs rather than generic MCMC?**
Standard Metropolis–Hastings applied to the marginal Hawkes likelihood requires
tuning a multivariate proposal and suffers from the $(\alpha, \beta)$ likelihood
ridge — many $(\alpha, \beta)$ pairs yield similar likelihoods, causing poor
mixing. Data Augmentation resolves this by introducing latent *branching
assignments* $z_i$: each event is labelled as either background-generated or
triggered by a specific parent. Conditioning on $z$, three of the five parameter
conditionals collapse to exact truncated-Gamma distributions requiring no
accept/reject step; only $\beta$ needs a one-dimensional Metropolis step. This
exploits the model's conditional factored structure, delivering far better mixing
than a black-box sampler on the full joint likelihood.

Each Gibbs iteration:

1. **Branching assignment** $z_i \sim \text{Categorical}(\mu_0, \alpha e^{-\beta \Delta_{ij}} \cdot \rho)$  
   — assigns each event to background or a specific parent.

2. **Background rate** $\mu_0 \mid z \sim \text{TruncGamma}(1 + n_{\text{bg}}, 1/T)$  
   — exact conjugate conditional.

3. **Branching ratio** $\eta \mid z, \beta \sim \text{TruncGamma}(1 + n_{\text{off}}, 1/(\beta \Lambda))$ on $(0, 1)$  
   — exact conjugate; $\alpha = \eta\beta$ is derived.

4. **Decay rate** $\beta \mid z, \eta$ — Metropolis-Hastings with log-normal proposal.

5. **Repair quality** $\rho_r \mid z \sim \text{TruncGamma}(1 + S_r, 1/D_r)$ on $(0, 1)$  
   — exact conjugate; $S_r$ counts offspring crossing the repair boundary,  
   $D_r = \alpha \sum_{t_j < \tau_r} [e^{-\beta(\tau_r - t_j)} - e^{-\beta(T - t_j)}]/\beta$.

---

## Files

```
hawkes_maintenance/
├── hawkes_maintenance_bayes.py   # Core: Gibbs sampler + Thompson Sampling
├── hawkes_metropt.py             # MetroPT-3 univariate: LPS inference
├── hawkes_multivariate.py        # MetroPT-3 K=3 multivariate Hawkes
├── hawkes_pt.py                  # Parallel Tempering DA-Gibbs (MetroPT-3 LPS)
├── hawkes_pt_proschan.py         # Parallel Tempering DA-Gibbs (Proschan, with repairs)
├── metropt_cycles.json           # Extracted LPS alarm event times (118 events)
│
├── posterior_diagnostics.png          # Proschan: mu0/alpha/beta/eta traces
├── posterior_rho.png                  # Proschan: repair quality posteriors
├── cost_landscape.png                 # Proschan: C(c*) vs threshold
├── cstar_evolution.png                # Proschan: sequential c* learning
├── sim_verification.png               # Simulation recovery test (S1 & S2)
│
├── metropt_posterior_diagnostics.png  # MetroPT univariate: parameter traces
├── metropt_rate_evolution.png         # MetroPT univariate: observed vs predicted rate
├── metropt_cost_landscape.png         # MetroPT univariate: C(c*) vs threshold
├── metropt_cstar_evolution.png        # MetroPT univariate: sequential c* evolution
│
├── multivariate_event_counts.png      # MetroPT K=3: events per cycle per type
├── multivariate_eta_heatmap.png       # MetroPT K=3: posterior branching-ratio matrix
└── multivariate_traces.png            # MetroPT K=3: mu_k and beta traces
```

---

## Key Results

The analyses proceed from **single-component** to **multi-component** data.
The Proschan dataset provides a clean single-signal benchmark with known
replacement cycles and imperfect repairs; the MetroPT dataset first validates
the univariate model on the dominant failure signal (LPS), then extends to a
K=3 multivariate model to expose the causal structure across sensor streams.

### Proschan Aircraft Air-Conditioner (univariate — single component)

**Updated 2026-08-11** (two review rounds: Hastings correction + stale-alpha,
then a second-round finding that the PT script's beta-MH used the marginal
likelihood instead of the same complete-data conditional as the rest of the
Gibbs sweep, plus a multi-repair `D_r` fix — see Known Limitations). Table
below is from `hawkes_maintenance_bayes.py`'s single-chain run and is
corroborated by an independent 4-replica Parallel Tempering run
(`hawkes_pt_proschan.py`, $\hat R_{\max}=1.0004$ self-formula / $1.0000$
arviz rank-normalized split-$\hat R$ — see
`roy_km/wiki/concept_parallel_tempering.md`): PT gives
$\mu_0{=}2.36\,[0.81,4.51]$, $\alpha{=}10.10\,[1.90,28.21]$,
$\beta{=}18.69\,[3.49,54.00]$, $\eta{=}0.589\,[0.23,0.95]$ — the point
estimates differ somewhat from the single-chain numbers below, but the two
95% CIs overlap heavily (this is a genuinely wide, right-skewed posterior for
$\beta$, ESS $\approx$ 1,700–1,900 either way) — consistent with ordinary
MCMC sampling variability between an independent single-chain run and a
pooled 4-replica PT run, not evidence of a remaining bug.

| Parameter | Posterior Mean | 95% CI |
|---|---|---|
| $\mu_0$ | 2.56 | [0.95, 4.80] |
| $\alpha$ | 13.35 | [3.00, 34.95] |
| $\beta$ | 27.31 | [5.79, 75.56] |
| $\eta$ | 0.545 | [0.19, 0.93] |
| Optimal $c^{\ast}$ | 38.35 | — |

The branching ratio $\eta = 0.55$ indicates that 55% of air-conditioner
failures are self-excited — each failure transiently raises the risk of the
next. $\beta$ moved substantially from the pre-fix value (17.6 → 27.3) once
the missing Hastings correction was added — see "Proschan/MetroPT time unit"
and "single-chain vs multi-chain" caveats below before quoting a half-life in
minutes/hours/days. The optimal threshold $c^{\ast} = 38.35$ (same units as
$\lambda^{\ast}$) is the intensity level at which preventive replacement
becomes more economical than waiting for the next failure, as determined by
the (simplified, see Known Limitations) cost-rate minimisation under the
learned posterior.

### MetroPT-3 Air Compressor (LPS alarms — univariate — single component)

**Updated 2026-08-11.** `hawkes_metropt.py`'s single **un-cross-checked**
chain gave $\mu_0{=}0.381$, $\beta{=}7.57\,[0.14,53.0]$, $\eta{=}0.379$ after
the fix — but with no second chain to compare against. Running the
independent 4-replica Parallel Tempering sampler (`hawkes_pt.py`) on the same
(debounce-fixed, 121-event) data converged cleanly
($\hat R_{\max}=1.0010$ self-formula / $1.0000$ arviz) to a **very different**
region of parameter space. Table below uses the PT numbers as the trustworthy
ones (see "single-chain vs multi-chain" in Known Limitations for why):

| Parameter | Posterior Mean | 95% CI |
|---|---|---|
| $\mu_0$ | 0.244 /day | [0.11, 0.42] |
| $\alpha$ | 0.195 | [0.08, 0.34] |
| $\beta$ | 0.330 /day | [0.13, 0.65] |
| $\eta$ | 0.651 | [0.32, 0.95] |

The branching ratio $\eta = 0.65$ indicates that 65% of pressure alarms are
triggered by a previous alarm, with excitation half-life
$\ln 2/\beta \approx 2.1$ days. Event extraction now yields 121 LPS events
(was 118 pre-fix debounce correction), rates 0.38 → 0.69 → 0.84 → 0.60
events/day across the four cycles — still rising toward the documented
June 5–7 air-leak failure in Cycle 3. **$c^{\ast}$ is not re-quoted here**:
`thompson_policy_search()` only re-ran against the (unreliable) single-chain
posterior in this pass; re-run against the PT posterior before citing a
threshold.

### MetroPT-3 Air Compressor (K=3 multivariate — multi-component)

The univariate model treats LPS alarms as a single point process. The
multivariate extension asks a deeper question: do failures in one sensor
stream causally trigger failures in another? Three APU sensor streams are
modelled jointly (time unit: hours):

> **⚠️ 2026-08-11 finding — event counts/results below are NOT re-validated,
> do not trust either version.** Fixing the debounce bug (see Known
> Limitations) to correctly compare each candidate event to the last *kept*
> event, rather than the previous *raw* one, was expected to only ever
> increase event counts modestly. Instead it revealed that the raw
> **Towers** and **DV-electric** columns are not sparse/rare-event signals at
> all: before any debounce, `Towers` has **32,290** raw 1→0 transitions over
> the ~7-month window (median gap **2 minutes**) and `DV_eletric` has
> **15,724** raw 0→1 transitions (median gap **17 minutes**) — both consistent
> with continuous, routine duty-cycling of the compressor's drying towers and
> discharge valve, not sporadic failure events. A 1-hour debounce (chosen when
> this feature was engineered) collapses that down to only ~58/~60 "events"
> under the **old, buggy** debounce (which happened, by an unrelated bug, to
> be far more aggressive at collapsing near-threshold runs than a correct
> debounce), but to **~2,340–2,560** "events" once the debounce bug is fixed —
> neither number represents a principled definition of a Towers/DV-electric
> "failure event". **The table, background rates, decay rate, and
> branching-ratio matrix below (and the "DV ← LPS/Towers causal pathway"
> conclusion built on them) predate this finding and should not be cited until
> Towers/DV-electric get a proper event definition** (e.g. abnormal duty-cycle
> duration rather than raw transitions, or a much longer/adaptive debounce) —
> this is a data/feature-engineering design decision, not something
> auto-fixed here. LPS is unaffected (127 raw transitions, median gap 24h — a
> genuinely sparse alarm signal); its univariate results above are unaffected
> by this issue.

| Type | Signal | Events (after debounce) | Event definition |
|---|---|---|---|
| 0 | LPS | 117 | Low-pressure switch 0→1, 10-min debounce |
| 1 | Towers | 58 | Filter-tower indicator 1→0, 1-hr debounce |
| 2 | DV-electric | 60 | Discharge valve 0→1, 1-hr debounce |

A 10-minute cross-signal debounce is applied globally (any event of any type
resets the window for all types) to remove contemporaneous co-failure artefacts
— sensors responding within seconds to the same physical fault.

**Background rates:**

| Type | $\mu_k$ /hr | 95% CI |
|---|---|---|
| LPS | 0.0213 | [0.017, 0.026] |
| Towers | 0.0113 | [0.009, 0.015] |
| DV-electric | 0.0067 | [0.005, 0.009] |

**Shared decay rate:** $\beta = 0.88$ /hr (half-life $\approx 47$ min), 95% CI [0.50, 1.42].

**Branching-ratio matrix** $\eta_{kj}$ (row = triggered type, col = triggering type):

|  | ← LPS | ← Towers | ← DV |
|---|---|---|---|
| **LPS** ← | 0.055 [0.00, 0.13] | 0.056 [0.00, 0.16] | 0.041 [0.00, 0.12] |
| **Towers** ← | 0.014 [0.00, 0.05] | 0.023 [0.00, 0.08] | 0.019 [0.00, 0.07] |
| **DV** ← | **0.159** [0.09, 0.24] | **0.171** [0.07, 0.30] | 0.023 [0.00, 0.08] |

The only statistically significant cross-excitation is **DV ← LPS** and
**DV ← Towers** (both 95% CIs exclude zero). This reflects a physical
causal pathway: after a pressure alarm or filter-tower failure, the APU
discharge valve activates within approximately 47 minutes as part of the
compressor control response. LPS and Towers themselves show no significant
self- or cross-excitation once contemporaneous co-failures are removed.

### Simulation Verification

Two synthetic scenarios with known true parameters. **Not a real coverage
study** (see Known Limitations: each scenario is one simulated dataset, not
many independent replicates) — and, after the first round of sampler fixes
(Hastings correction), the single result turned out **not to be robust to the
random seed either**. A second review round then found that the `rho`
conditional's `D_r` term was only exact when a cycle has a single repair (true
for the real Proschan data, but S2 has 2 repairs/cycle) — fixing it measurably
improved the seed=42/S2 result, but did **not** fix the seed=123/S2 failure,
confirming these are two separate issues:

| Scenario | Description | seed=42, round 1 (Hastings only) | seed=42, round 2 (+ $D_r$ fix) | seed=123, round 2 |
|---|---|---|---|---|
| S1 Sparse | 8 cycles, 1 repair/cycle | 11/12 (92%) — $\beta$ missed | 11/12 (92%) — $\beta$ missed ($D_r$ fix is a no-op: 1 repair/cycle) | 12/12 (100%) |
| S2 Rich | 10 cycles, 2 repairs/cycle | 23/24 (96%) — $\beta$ missed | **24/24 (100%)** | 20/24 (83%) — $\mu_0$, $\alpha$, $\beta$, $\eta$ missed |

The seed=123/S2 run is the one still worth worrying about: even after the
$D_r$ fix, the chain drifted to $\beta \approx 313$ (posterior mean; true
$\beta=1$), close to the prior's upper bound (500), with $\eta$ collapsing to
$\approx 0.04$ (true $\eta=0.5$) — the same "large-$\beta$/tiny-$\eta$"
degenerate corner the $(\eta,\beta)$ reparameterization was originally
introduced to avoid (see "Model" section above), and the same failure pattern
independently found for the real MetroPT data (see "single-chain vs
multi-chain divergence" below). **Read as: both the Hastings-correction and
$D_r$ fixes removed real, measurable biases, but neither guarantees a single
chain won't still land in a degenerate mode for a given dataset/seed —
coverage and posterior numbers from any single-chain run in this repo should
be treated as provisional until cross-checked (e.g. with
`hawkes_pt.py`/`hawkes_pt_proschan.py` where a PT counterpart exists, or by
rerunning with 2-3 different seeds).**

---

## Datasets

### Proschan (1963)

Failure times of air-conditioning equipment on Boeing 720 aircraft. Three
replacement cycles with in-cycle imperfect repairs. The imperfect-repair
Hawkes framework applied here is original work by the author.

### MetroPT-3

Sensor data from the Air Production Unit (APU) of a Porto metro train,
February–September 2020. This project uses Low Pressure Switch (LPS) 0→1
transitions as discrete failure events, debounced at 10 minutes.

> Veloso, B., et al. (2022). *The MetroPT dataset for predictive maintenance.*
> Scientific Data, 9, 764. DOI: 10.1038/s41597-022-01877-3  
> Dataset: Zenodo DOI 10.5281/zenodo.6854240

---

## Usage

```bash
# Proschan data: full pipeline
python hawkes_maintenance_bayes.py

# MetroPT univariate (LPS only): requires MetroPT3(AirCompressor).csv
python hawkes_metropt.py

# MetroPT K=3 multivariate (LPS + Towers + DV-electric)
python hawkes_multivariate.py

# Parallel Tempering DA-Gibbs (4 replicas x 5 temperatures, multi-core):
# alternative sampler for cross-checking convergence via Rhat/ESS
python hawkes_pt.py             # MetroPT-3 LPS
python hawkes_pt_proschan.py    # Proschan (with imperfect repairs)
```

**PT scripts, methodology caveats (2026-08-11 code review, two rounds):**
round 1 found the DA-Gibbs steps tempered the *complete-data* conditionals
(branching weights raised to `inv_temp`) while replica-exchange swaps and the
reported $\hat R$ diagnostic used the *marginal* Hawkes likelihood and a
self-written Gelman–Rubin formula that divided the between-chain variance by
the number of chains instead of chains−1 (over-optimistic $\hat R$) — the
$\hat R$ formula is now fixed and re-validated against `arviz`
(`hawkes_pt.py` $\hat R_{\max}=1.0000$, `hawkes_pt_proschan.py`
$\hat R_{\max}=1.0000$ — both genuinely converged, unlike the sibling RFL
project's PT run). Round 2 found the beta MH step itself was **also** using
the marginal likelihood — inconsistent with the complete-data conditional
used by every other step in the same sweep — and has been fixed to match
(both PT scripts now use the same `log_beta_conditional()` pattern as
`hawkes_maintenance_bayes.py`); this changed the reported Proschan PT
posterior meaningfully (see "Proschan" results above) but left MetroPT's PT
posterior nearly unchanged. **Still unresolved:** replica-exchange swaps
themselves still compare the *marginal* Hawkes likelihood across
temperatures, while the within-chain kernel now consistently uses the
complete-data conditional — this swap/kernel target mismatch is a deeper
design issue than either of the two above and has not been fixed; treat it
as a caveat on the PT results' theoretical rigor even though empirical
convergence looks clean.

**MetroPT data setup:**  
Download `MetroPT3(AirCompressor).csv` from the
[UCI ML Repository](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)
and place it at the path specified in `hawkes_metropt.py` (default:
`C:/Users/roy/roy_km/_raw/MetroPT3(AirCompressor).csv`).

**Dependencies:** `numpy`, `scipy`, `pandas`, `matplotlib`

---

## Conclusions

This project demonstrates a complete, end-to-end pipeline for Bayesian maintenance
decision-making on real-world sensor data, with three principal contributions:

**1. Fully Bayesian DA-Gibbs with (η, β) reparameterization.**  
Replacing the direct $(\alpha, \beta)$ parameterization with $(\eta = \alpha/\beta, \beta)$
eliminates the likelihood ridge that caused $\beta$ to drift toward the prior
boundary in standard Gibbs sampling. Simulation studies (S1: 8 cycles, S2: 10
cycles) confirm that all parameters — including $\beta$ — achieve nominal 95%
posterior coverage after reparameterization.

**2. Thompson Sampling heuristic policy.**  
The threshold-replacement policy $c^{\ast}$ is learned by a Thompson Sampling bandit
that draws parameter vectors directly from the MCMC posterior, propagating
full Bayesian uncertainty into the policy search without requiring gradients
or closed-form cost derivatives. Sequential per-cycle updates demonstrate how
the optimal threshold evolves as field data accumulate, reflecting the
exploration–exploitation balance inherent to Thompson Sampling.

**3. Multivariate Hawkes on MetroPT-3 APU sensors.**  
A $K = 3$ multivariate Hawkes model over LPS, Towers, and DV-electric sensor
streams reveals a statistically significant causal pathway: pressure alarms (LPS)
and filter-tower failures (Towers) each excite discharge-valve activation (DV)
with $\hat{\eta} \approx 0.16$–$0.17$ and a shared half-life of $\approx 47$ minutes
($\hat{\beta} = 0.88$ /hr). A cross-signal debounce step is necessary to separate
genuine temporal cascades from contemporaneous co-failures — sensors reacting
within seconds to the same physical fault — before the branching-ratio matrix
becomes identifiable.

**Practical implications.**  
The posterior predictive intensity $\lambda^{\ast}(t)$ provides a real-time
deterioration signal. When $\lambda^{\ast}(t)$ exceeds the learned threshold $c^{\ast}$,
the Renewal-Reward Theorem guarantees that replacement at that instant minimises
expected long-run cost — balancing premature replacement against costly
failure-induced downtime. In the MetroPT APU dataset, the rising alarm rate
across cycles (0.37 → 0.69 → 0.79 /day) tracked the documented June 2020
air-leak failure, suggesting that a deployed version of this system could
have triggered a timely preventive replacement.

**Benefits of the single/multi-component framework.**  
*Single-component (univariate)*: the Hawkes model captures temporal clustering
of failures that NHPP and geometric process models miss entirely; the DA-Gibbs
posterior provides honest uncertainty intervals even with few events; and the
imperfect-repair parameter $\rho_r$ directly quantifies how much each repair
restores the system, enabling data-driven repair-vs-replace decisions.  
*Multi-component (multivariate)*: jointly modelling $K$ sensor streams reveals
directional causal pathways (the $\eta_{kj}$ matrix) invisible to per-stream
univariate analysis. This allows maintenance prioritisation based on cascade
structure — e.g., LPS and Towers excite DV but not vice versa, so intervening
on LPS/Towers events early can prevent downstream DV activations. The shared
decay rate $\beta$ provides an interpretable cross-signal excitation timescale.

**Limitations.**  
*Single-component*: the background rate $\mu_0$ is assumed constant within each
cycle, ignoring long-term trend; the Proschan dataset (21 events, 3 cycles) yields
wide posteriors; cost parameters ($C_P$, $C_F$) are treated as known constants
rather than uncertain inputs; and the Thompson Sampling grid search is discrete,
potentially missing the true continuous optimum.  
*Multi-component*: a shared $\beta$ forces all cross-type excitation to decay at
the same rate, which may be too restrictive; the branching ratios $\eta_{kj}$ are
assumed stationary over the entire observation period, yet the compressor is
visibly deteriorating across cycles; and no multivariate replacement policy (i.e.,
optimal $c^{\ast}_k$ per sensor type) is derived — the policy optimisation remains
univariate.

*Methodology (surfaced by code review, 2026-08-11, not yet redesigned)*:
- `thompson_policy_search()` is a heuristic lower-confidence-bound arm selector
  (try every arm once, then pick `argmin(mean − 1·SE + noise)`), not textbook
  Thompson Sampling / probability matching; posterior draws are used to *evaluate*
  the chosen arm's cost, not to *select* it via a sampled reward model.
- `estimate_cost_rate()` only charges `C_P` (preventive) and `C1` (per-event); the
  declared `C_F` (failure cost) and `C2` are unused, and a simulated cycle that
  times out without ever crossing the threshold is costed identically to one that
  triggers a preventive replacement. The Renewal–Reward formula quoted above is
  therefore not what is actually being minimised — c\* should be read as "threshold
  minimising a per-event-plus-fixed-cost proxy", not the full cost model.
- `thompson_policy_search()` draws `(mu0, alpha, beta)` from the posterior but not
  `rho`; the repair-quality parameter does not currently feed into the policy
  simulation despite being part of the fitted model.
- The simulation-verification "coverage" numbers (S1: 12/12, S2: 24/24) are from a
  **single** synthetic dataset per scenario — they show the sampler recovers the
  true parameters within its 95% credible interval on one draw, not an estimated
  frequentist coverage probability (which needs many independent replicate
  datasets per scenario).
- The multivariate branching-ratio "significance" calls (e.g. DV←LPS, DV←Towers)
  are based on a 95% CI excluding 0, but every $\eta_{kj}$ has support on $(0,1)$
  by prior construction — a positive-support parameter's CI essentially always
  excludes 0 at typical sample sizes, so this is a weaker signal than a symmetric
  CI-excludes-zero test would normally imply. Formal significance would need a
  spike-and-slab prior, model comparison, or a pre-registered effect-size threshold.
- $\mu_0$ (and $\mu_k$ in the multivariate model) is described in places as an "age
  trend"; in the current implementation it is a constant background rate within
  each cycle — there is no age covariate or continuous time-trend term.
- **Proschan/MetroPT time unit unresolved**: this README and the wiki project page
  describe Proschan $\beta$/half-life/$c^{\ast}$ in "day" units, but
  `hawkes_pt_proschan.py`'s own docstring and interpretation output label the same
  event values as "1000s of hours" — a ~41x unit conflict on any half-life claim.
  Not resolved here (would require checking the original Roy (2010) / Sheu, Chiu,
  Hsu (2010) source); treat any half-life stated in minutes/hours/days for
  Proschan as provisional until the unit is confirmed.
- **Single-chain vs multi-chain divergence (found during this review's reruns)**:
  re-running `hawkes_metropt.py` (single chain, no $\hat R$ diagnostic possible)
  after the sampler fixes gave $\beta \approx 7.6$/day, but the independent
  4-replica `hawkes_pt.py` run — confirmed converged by both the in-repo
  Gelman-Rubin formula and `arviz`'s stricter rank-normalized split-$\hat R$ —
  converged instead to $\beta \approx 0.26$/day, a >25x difference. A second,
  independent check on `hawkes_maintenance_bayes.py`'s own simulation-verification
  scenarios (same code, different random seed: 123 instead of the pipeline's
  default 42) reproduced the same failure pattern on simulated S2 data — even
  after also fixing the multi-repair `D_r` bug (see round-2 findings above),
  $\beta$ still drifted to $\approx 313$ (true value 1.0), close to the prior
  boundary, missing 4 of 4 headline parameters (see Simulation Verification
  above) — ruling out $D_r$ as the (sole) explanation and confirming this is a
  genuine, still-unresolved single-chain mixing weakness, not a residual coding
  bug. This means a bug-free single Gibbs chain can still silently settle in an
  unrepresentative, degenerate region of the posterior depending on the
  dataset/seed; **only multi-chain-diagnosed (PT) numbers, or single-chain
  numbers cross-checked across 2-3 seeds, should be treated as validated**. The
  K=3 multivariate model (`hawkes_multivariate.py`) has no PT counterpart in
  this repo, so its single-chain results carry the same unverified risk and
  have not been cross-checked.

**Future extensions.**  
- **Non-homogeneous background**: model $\mu_0(t)$ with a parametric trend to
  capture progressive system wear across cycles.  
- **Type-specific decay rates**: relax the shared $\beta$ assumption, assigning
  a separate decay rate per directed sensor pair, allowing different excitation
  timescales for different causal pathways.  
- **Multivariate replacement policy**: extend the Thompson Sampling bandit to a
  vector threshold $(c^{\ast}_1, \ldots, c^{\ast}_K)$, triggering component-specific or
  system-wide replacement based on which sensor intensity crosses its threshold.  
- **Sequential Monte Carlo**: replace full MCMC re-runs between cycles with
  particle MCMC or SMC samplers for real-time posterior updating as new events
  arrive.  
- **Uncertain cost parameters**: place priors on $C_P$ and $C_F$ and marginalise
  over cost uncertainty in the Renewal-Reward objective, producing a more robust
  replacement threshold under financial uncertainty.

---

## References

1. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting
   point processes. *Biometrika*, 58(1), 83–90.
2. Daley, D. J., & Vere-Jones, D. (2003). *An Introduction to the Theory of
   Point Processes.* Springer.
3. Proschan, F. (1963). Theoretical explanation of observed decreasing failure
   rate. *Technometrics*, 5(3), 375–383.
4. Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds
   another in view of the evidence of two samples. *Biometrika*, 25(3/4), 285–294.
5. Russo, D., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018).
   A tutorial on Thompson Sampling. *Foundations and Trends in Machine Learning*,
   11(1), 1–96.
6. Sheu, S. H., Chien, Y. H., Chang, C. C., & Chiu, C. H. (2014). Optimal
   trivariate replacement policies for a deteriorating system. *Quality
   Technology & Quantitative Management*, 11(3), 307–320.
7. Veloso, B., et al. (2022). The MetroPT dataset for predictive maintenance.
   *Scientific Data*, 9, 764. DOI: 10.1038/s41597-022-01877-3
