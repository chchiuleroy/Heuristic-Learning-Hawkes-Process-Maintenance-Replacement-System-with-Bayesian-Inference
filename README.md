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

The **long-run cost rate** under threshold $c$ follows the Renewal-Reward Theorem.
`estimate_cost_rate()` implements a simplified version (2026-08-13, Roy confirmed the
originally-drafted full model below was never built out and the unused `C_F`/`C2`
parameters should just be dropped rather than implemented):

$$C(c) = \frac{C_P + C_1 \cdot n(c)}{\mathbb{E}[\text{cycle length} \mid c]}$$

where $C_P$ is a fixed cost charged once per cycle (regardless of whether the cycle
ends by the intensity crossing $c$ or by timing out at $T_{\max}$), $C_1$ is a
per-event cost, and $n(c)$ is the number of Hawkes events observed during the
cycle. This does **not** distinguish a preventive replacement from a failure, and
has no separate per-event-type costs — $c^{\ast}$ should be read as "threshold
minimising a per-event-plus-fixed-cost proxy," not a full preventive-vs-failure
cost model. (An earlier draft of this README described a richer model with
separate preventive/failure costs $C_P,C_F$ and two per-event-type costs
$C_1,C_2$; that model was never implemented, and the declared-but-unused
`C_F`/`C2` cost-dict entries have been removed rather than wired up.)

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

**Updated 2026-08-12** (three review rounds: Hastings correction + stale-alpha;
beta-MH marginal-vs-complete-data-conditional fix + multi-repair `D_r` fix;
and — this update — a swap-ratio/kernel-target mismatch fix, see "PT swap-ratio
fix" in Known Limitations for the full derivation). Table below is from
`hawkes_maintenance_bayes.py`'s single-chain run and is corroborated by an
independent 4-replica Parallel Tempering run (`hawkes_pt_proschan.py`,
$\hat R_{\max}=1.0002$ self-rolled / $1.00$ arviz rank-normalized split-$\hat
R$ on every parameter, ESS bulk 871–20,012 — cross-validated, unlike the
sibling MetroPT run below): PT gives $\mu_0{=}2.60\,[0.97,4.83]$,
$\alpha{=}13.54\,[2.88,34.79]$, $\beta{=}28.46\,[5.55,75.67]$,
$\eta{=}0.536\,[0.18,0.93]$, $\rho_1{=}0.50\,[0.03,0.97]$,
$\rho_2{=}0.50\,[0.03,0.97]$ — **now closer to the single-chain numbers below
than the pre-swap-ratio-fix PT run was**, consistent with the fix removing a
real (if here, small-impact) bias rather than just adding noise.

| Parameter | Posterior Mean | 95% CI |
|---|---|---|
| $\mu_0$ | 2.56 /1000hr | [0.95, 4.80] |
| $\alpha$ | 13.35 /1000hr | [3.00, 34.95] |
| $\beta$ | 27.31 /1000hr | [5.79, 75.56] |
| $\eta$ | 0.545 | [0.19, 0.93] |
| Optimal $c^{\ast}$ | 33.99 /1000hr | — |

**Time unit resolved 2026-08-12** (see Known Limitations): the `CYCLES`
event times (e.g. 0.65 to 1.49) are in **thousands of operating-hours**, not
days — confirmed against the original Proschan (1963) description (raw data
in service-hours, ~2000hr between major overhauls; a 1.49-day cycle
couldn't fit 10 failures, while a 1490-hour one plausibly can) and by Roy
directly (co-author of Sheu, Chiu, Hsu 2010, the paper this dataset's
CYCLES values were transcribed from). $\beta = 27.31$/1000hr gives
half-life $\ln 2/\beta \times 1000 \approx 25$ hours ($\approx$ 1 day).

The branching ratio $\eta = 0.55$ indicates that 55% of air-conditioner
failures are self-excited — each failure transiently raises the risk of the
next. $\beta$ moved substantially from the pre-fix value (17.6 → 27.3) once
the missing Hastings correction was added. The optimal threshold
$c^{\ast} = 33.99$/1000hr (same units as $\lambda^{\ast}$; updated
2026-08-13 after fixing `thompson_policy_search()` to be genuine Thompson
Sampling rather than the LCB selector that produced the earlier 38.35 — see
Known Limitations) is the intensity level at which preventive replacement
becomes more economical than waiting for the next failure, as determined by
the (simplified, see Known Limitations) cost-rate minimisation under the
learned posterior.

### MetroPT-3 Air Compressor (LPS alarms — univariate — single component)

> **⚠️ 2026-08-13 — improved but still not converged; do not cite point
> estimates below.** The 2026-08-11 write-up below cited the PT run
> (`hawkes_pt.py`) as "the trustworthy cross-check" over the single chain.
> That PT run's swap step has since been found to use a mismatched target
> (see "PT swap-ratio fix" in Known Limitations) — its $\hat R_{\max}=1.0010$
> /ESS numbers were computed under a swap rule that didn't actually validate
> what it claimed to. After fixing the swap ratio **and** a second,
> independent bug in the same script (z-branching weights were floored
> *before* tempering, artificially inflating negligible-parent probabilities
> at high temperature — worse for datasets with more candidate parents per
> event, i.e. worse here than for Proschan's 21 events), re-running
> `hawkes_pt.py` on this 121-event dataset — across four parameter
> configurations including an 8-rung temperature ladder and doubled chain
> length (warmup=5000, draws=10000) — still did **not** converge: arviz's
> standard rank-normalized split-$\hat R$ on the best of those four was
> **1.25** (ESS bulk 12), well above the 1.1 threshold used throughout this
> project.
>
> **2026-08-13 root-cause diagnosis and partial fix**: per-pair swap
> acceptance instrumentation (new in `hawkes_pt.py`, previously only an
> aggregate rate was logged) localized the failure to the *coldest* rung
> pair — a constant-ratio (1.45) ladder gave **0% swap acceptance at
> T=1.0↔1.45**, meaning information from the hot chains essentially never
> reached the T=1 draws actually reported; isolated 2-rung calibration
> found the likelihood surface near T=1 is sharp enough at this sample size
> that only ratios below ~1.08 give non-trivial acceptance. Switching to a
> graded ladder (dense near T=1: ratio 1.06 for 10 rungs, then 1.45 for 5
> more, 16 rungs total — now the script default) and re-running at the same
> warmup=5000 budget (draws increased 10000→15000) gives arviz
> $\hat R_{\max}=$ **1.15** (ESS bulk 17) — a real, 小o-reviewed improvement
> over 1.25/12, but **still above the 1.1 threshold**. This is progress, not
> a fix; do not cite it as converged. Full diagnostic trail and 小o's
> suggested next steps (denser cold-end rungs, or equalizing thermodynamic
> length via energy variance instead of a fixed ratio) are in
> `concept_parallel_tempering.md` §四.G in the wiki. This is a genuinely
> harder sampling problem than Proschan (which converged cleanly after the
> earlier fixes) — plausibly because 121 events implies a far larger
> discrete branching-assignment (z) configuration space than Proschan's 21,
> which in turn sharpens the T=1 likelihood surface enough to starve a
> ladder tuned for the smaller dataset. Treat both the single-chain and PT
> numbers for this dataset as unresolved.

**Original 2026-08-11 write-up (superseded, kept for context):**
`hawkes_metropt.py`'s single **un-cross-checked** chain gave
$\mu_0{=}0.381$, $\beta{=}7.57\,[0.14,53.0]$, $\eta{=}0.379$ — with no second
chain to compare against at the time. The PT run then in the repo appeared
to converge cleanly to a different region ($\mu_0{=}0.244$, $\beta{=}0.330$,
$\eta{=}0.651$) and was cited as trustworthy; per the callout above, this is
no longer a safe assumption. **$c^{\ast}$ is not re-quoted here** pending
resolution.

### MetroPT-3 Air Compressor (K=3 multivariate — multi-component)

The univariate model treats LPS alarms as a single point process. The
multivariate extension asks a deeper question: do failures in one sensor
stream causally trigger failures in another? Three APU sensor streams are
modelled jointly (time unit: hours):

> **2026-08-12 event-definition redesign, official re-run.** The
> 2026-08-11 finding (see git history / wiki for the full writeup) was that
> Towers/DV-electric's original transition-based event definition was
> invalid — raw transitions are routine duty-cycling (Towers: 32,290
> transitions, median gap 2 min; DV-electric: 15,724, median gap 17 min),
> not sparse failure events. Roy's decision (2026-08-12): redefine the
> "event" for these two signals as an **abnormal duty-cycle duration** —
> a run's ON or OFF duration must exceed its signal's own p99 threshold
> (computed from the full 7-month dataset) to fire an event, timestamped at
> first-crossing (`run_start + threshold`). LPS keeps its original
> transition-based definition (unaffected, already sparse: 127 raw
> transitions, median gap 24h).
>
> 小o code review of the new logic (same-day) caught two further issues,
> both fixed: (1) the first/last run of each signal is left-/right-censored
> and must be excluded from thresholding/event-firing; (2) the original
> 10-minute cross-signal debounce — designed to strip literal
> same-instant multi-sensor artifacts under the *old* transition-based
> definition — was silently dropping 226/951 (23.8%) of raw events under
> the *new*, already-sparse definition, concentrated on DV↔Towers (167 of
> those 226) — exactly the pathway this model exists to characterize.
> Sensitivity check across window sizes found a steep cliff between 5 min
> (2.6% dropped) and 10 min (23.8% dropped); Roy's decision: shrink to
> **2 minutes** (0.8% dropped, 8/951).

| Type | Signal | Events (after debounce) | Event definition |
|---|---|---|---|
| 0 | LPS | 120 | Low-pressure switch 0→1, 10-min per-signal debounce |
| 1 | Towers | 503 | ON or OFF duration > p99 (2,272s / 60s), first-crossing |
| 2 | DV-electric | 311 | ON or OFF duration > p99 (347s / 2,617s), first-crossing |

A 2-minute cross-signal debounce is applied globally (any event of any type
resets the window for all types) to remove contemporaneous co-failure artefacts
— sensors responding within seconds to the same physical fault.

**Background rates:**

| Type | $\mu_k$ /hr | 95% CI |
|---|---|---|
| LPS | 0.0208 | [0.017, 0.025] |
| Towers | 0.0975 | [0.089, 0.106] |
| DV-electric | 0.0184 | [0.015, 0.023] |

**Shared decay rate:** $\beta = 8.30$ /hr (half-life $\approx 5$ min), 95% CI [7.05, 9.66] — seed=2024, single chain; a seed=42 re-run agreed closely ($\beta=8.29$, see caveat below).

**Branching-ratio matrix** $\eta_{kj}$ (row = triggered type, col = triggering type):

|  | ← LPS | ← Towers | ← DV |
|---|---|---|---|
| **LPS** ← | 0.020 [0.00, 0.06] | 0.003 [0.00, 0.01] | **0.045** [0.02, 0.08] |
| **Towers** ← | 0.039 [0.00, 0.10] | 0.004 [0.00, 0.01] | 0.005 [0.00, 0.02] |
| **DV** ← | **0.401** [0.29, 0.53] | **0.335** [0.29, 0.39] | 0.014 [0.00, 0.03] |

The statistically significant cross-excitations are **DV ← LPS**, **DV ←
Towers**, and (new under this event definition) **LPS ← DV** (all three
95% CIs exclude zero). The DV←LPS/Towers pathway direction matches the
pre-2026-08-12 (invalid) analysis, but is now substantially stronger
(η≈0.40/0.34 vs the old 0.16/0.17) and an order of magnitude faster
(half-life ≈5 min vs the old ≈47 min) — consistent with "abnormal duration"
events capturing a tighter, more acute control-loop response than the old
routine-transition events did. As with the branching-ratio significance
caveat below, a positive-support (0,1) parameter's CI excluding 0 is a
weaker signal than a symmetric test would imply.
>
> **Seed-stability check (2026-08-12).** This project's own univariate
> results (see "single-chain vs multi-chain divergence" below) found a
> single Gibbs chain can silently converge to a >25x-wrong region of
> parameter space, and K=3 has no PT counterpart in this repo for a formal
> multi-chain Rhat/ESS diagnostic. As the cheapest available check, the same
> 10000-iter/2000-burnin run was repeated with seed=42 instead of 2024: all
> parameters agreed closely — $\beta=8.29$ vs $8.30$, $\mu_k$ to 3 decimal
> places, every $\eta_{kj}$ to 3 decimal places with near-identical CIs (full
> numbers in git history / wiki). This is reassuring — nothing like the
> univariate case's >25x single-chain divergence — but it is an informal
> two-point comparison, not a proper multi-chain convergence diagnostic;
> treat as good-but-not-definitive evidence against single-chain degeneracy.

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
posterior nearly unchanged.

**Round 3 (2026-08-12): PT swap-ratio / kernel-target mismatch — fixed, plus
a second independent bug found while fixing it.** Round 2 left one issue
unresolved: replica-exchange swaps compared the *marginal* Hawkes likelihood
across temperatures, while the within-chain kernel (Steps 1-4/5) consistently
tempers the *complete-data* $(\theta, z)$ density. These are not the same
object once tempering is involved — $\sum_z f(z)^{1/T} \neq (\sum_z
f(z))^{1/T}$ for $T \neq 1$ (Jensen) — so the swap step was evaluating the
wrong density for what the chains actually sample from. Fixed by making the
branching assignment $z$ part of each chain's persistent state and swapping
the full $(\theta, z)$ (and $\rho$, for the Proschan script) configuration
using a new `log_complete_data_ll()`, evaluated at each side's own inverse
temperature — the standard "complete data exchange" swap for PT with data
augmentation (Geyer, 1991, *Markov chain Monte Carlo maximum likelihood*;
Metropolis-coupled MCMC / MC³ more generally requires augmented-state swaps
to exchange the complete configuration, not just $\theta$). 小o
(`codex exec --sandbox read-only`, delegation-marked) independently reviewed
both scripts and confirmed the fix's mathematics and the $z$/$\rho$ swap
timing are correct.

While fixing this, 小o's review of `hawkes_pt_proschan.py` caught a **second,
independent bug** present in both PT scripts before and after the swap fix:
Step 1's branching weights were floored to `1e-15` **before** being raised
to `inv_temp` (`w = np.maximum(w, 1e-15); w = w ** inv_temp`) — at high
temperature (small `inv_temp`), this floors-then-inflates a genuinely
negligible parent weight (e.g. true weight $\sim 10^{-20}$) up to
$10^{-15}$, then $(10^{-15})^{0.2} \approx 10^{-3}$, no longer negligible
relative to real candidates. Fixed by switching to log-domain weights,
tempering `logw` directly, and log-sum-exp normalizing — no floor needed at
all. This bug scales with the number of candidate parents per event, so it
plausibly hits MetroPT (121 events, more candidate parents per branching
decision) harder than Proschan (21 events).

**Net result after both fixes:** Proschan (`hawkes_pt_proschan.py`)
converges cleanly (arviz $\hat R=1.00$ on all 6 parameters, ESS bulk
871–20,012 — not just the self-rolled diagnostic) and now sits closer to
the single-chain posterior (see "Proschan" results above; chains saved at
`pt_proschan_chains_2026_08_12.npy`). **MetroPT (`hawkes_pt.py`) does
not** — see the
callout in "MetroPT-3 Air Compressor (LPS alarms)" above for the full
picture (arviz $\hat R_{\max}=1.25$, ESS bulk 12, on the best of four tuning
attempts tried). Roy's 2026-08-12 decision was to document it as a known
limitation rather than continue open-ended retuning in that pass. The raw
4-chain draws from that best attempt (8-rung ladder
`[1.0, 1.45, 2.10, 3.05, 4.42, 6.41, 9.29, 13.47]`, warmup=5000, draws=10000)
are saved at `pt_metropt_chains_2026_08_12.npy` (shape `(4, 10000, 4)`,
columns `mu0, alpha, beta, eta`) so future retuning work doesn't need to
re-run the ~15-minute sampling from scratch just to re-check diagnostics.

**2026-08-13 follow-up: per-pair diagnostics, graded ladder, improved but
still not converged.** The four tuning attempts above only varied ladder
width/length as a *constant-ratio geometric* ladder — the script had no way
to see *where* along the ladder communication was breaking down, only an
aggregate swap rate. Added per-pair swap-acceptance tracking (`hawkes_pt.py`,
`_run_pt_replica` now returns draws-phase and warmup-phase rates
separately, per 小o's review below) and re-tested the 8-rung ladder: the
**coldest pair (T=1.0↔1.45) had 0% swap acceptance** — a dead link, meaning
hot-chain exploration essentially never reached the T=1 draws actually
reported. Isolated 2-rung calibration (fixing T=1.0, testing candidate next
rungs) found acceptance stays healthy (25–45%) only for ratios up to
~1.07; ratio 1.10 drops to 9%, 1.15+ is 0% — the complete-data likelihood
surface near T=1 is simply too sharp at 121 events for a ladder tuned
against Proschan's 21. Fix: a graded ladder, dense near T=1 (ratio 1.06 for
10 rungs) then widening (ratio 1.45 for 5 more rungs, 16 total) — now the
script's default. 小o (`codex exec --sandbox read-only`, delegation-marked,
prompt sent via stdin since the full-file prompt exceeded the ~25K-char
command-line-argument limit) reviewed both the instrumentation code
(confirmed correct, no off-by-one) and the diagnostic reasoning: flagged
that pair rates were pooling warmup with draws (fixed — now tracked
separately, draws-phase is the trustworthy read), and pushed back on
over-claiming "the whole ladder is healthy" (the coldest pair is still a
clear bottleneck; a rising aggregate swap rate doesn't prove the cold chain
round-trips faster). Re-run at the same warmup=5000 budget (draws
10000→15000): arviz $\hat R_{\max}$ **1.25→1.15**, ESS bulk **12→17** — a
real, reviewed improvement, but **still above the 1.1 threshold**; do not
cite as converged. Raw draws saved at `graded_ladder_long_chains.npy`. 小o's
suggested next steps if this is revisited: keep inserting rungs at the cold
end rather than broadening the hot end, or replace the fixed-ratio schedule
with one that equalizes thermodynamic length (energy variance under inverse
temperature) instead of a hand-picked ratio; explicitly advised against
investing in a full adaptive-ladder algorithm at the current single-dataset
scale. Full trail: `concept_parallel_tempering.md` §四.G in the wiki.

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
was intended to eliminate the likelihood ridge that caused $\beta$ to drift
toward the prior boundary in standard Gibbs sampling. **This claim does not
hold under the sparse S1/S2 synthetic regime** — see the 2026-08-13 coverage-study
and root-cause bullets in Limitations below; $\beta$/$\alpha$/$\eta$ can still
drift toward the prior boundary there, just via a different mechanism (a
saturating compensator penalty) than the one this reparameterization was
designed to fix. The real Proschan-data results (single-chain and PT
cross-checked) are not affected.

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
with $\hat{\eta} \approx 0.34$–$0.40$ and a shared half-life of $\approx 5$ minutes
($\hat{\beta} = 8.30$ /hr) — see the 2026-08-12 event-definition redesign note
above; a seed=42 re-run agreed closely (see caveat above), though this
remains an informal check, not a formal multi-chain diagnostic. A
cross-signal debounce step (2 min) is necessary to separate genuine temporal
cascades from contemporaneous co-failures — sensors reacting within seconds
to the same physical fault — before the branching-ratio matrix becomes
identifiable, though this window must stay short enough not to also strip
the genuine cascades the model is trying to detect (see event-definition
redesign note).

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
wide posteriors; cost parameters ($C_P$, $C_1$) are treated as known constants
rather than uncertain inputs; and the Thompson Sampling grid search is discrete,
potentially missing the true continuous optimum.  
*Multi-component*: a shared $\beta$ forces all cross-type excitation to decay at
the same rate, which may be too restrictive; the branching ratios $\eta_{kj}$ are
assumed stationary over the entire observation period, yet the compressor is
visibly deteriorating across cycles; and no multivariate replacement policy (i.e.,
optimal $c^{\ast}_k$ per sensor type) is derived — the policy optimisation remains
univariate.

*Methodology (surfaced by code review, 2026-08-11)*:
- **Resolved 2026-08-13**: `thompson_policy_search()` used to be a heuristic
  lower-confidence-bound arm selector (try every arm once, then pick
  `argmin(mean − 1·SE + noise)`), not textbook Thompson Sampling / probability
  matching — posterior draws were used to *evaluate* the chosen arm's cost, not
  to *select* it via a sampled reward model. Roy decided to actually implement
  genuine Thompson Sampling rather than just rename the function: each arm now
  carries an empirical-Bayes Gaussian belief $N(\text{mean},\text{se}^2)$ (se =
  sample SD/$\sqrt n$, same quantity the old LCB code already tracked), and each
  round draws ONE Thompson sample per arm from its own belief and picks the arm
  with the lowest sampled value (cost minimisation, so argmin not argmax) — the
  standard "posterior sampling for arm selection" definition. The initial
  "try every arm once" warm-up is kept (a standard practical bootstrap for an
  empirical-Bayes belief, not a deviation from Thompson Sampling itself).
  Re-running the full pipeline (real MCMC posterior, `n_sim=300, n_rounds=350,
  35-arm grid`) with this fix gives **$c^\ast=33.99$/1000hr**, down from the
  old algorithm's 38.35 — a real, expected change (confirmed not a data/fit
  artifact: posterior means mu0=2.536/alpha=13.085/beta=25.707 closely match
  the previously recorded 2.56/13.35/27.31). Cite 33.99, not 38.35, going
  forward; see [[project_hawkes_maintenance]] for the full verification.
- `estimate_cost_rate()` only charges `C_P` (preventive) and `C1` (per-event); a
  simulated cycle that times out without ever crossing the threshold is costed
  identically to one that triggers a preventive replacement — there is no
  preventive-vs-failure distinction. **Resolved 2026-08-13**: this used to be
  described as "the declared `C_F`/`C2` are unused" as if it were an oversight;
  Roy confirmed it's a deliberate simplification, so the unused cost-dict entries
  have been removed (see the cost-rate formula above) rather than wired up. c\*
  should still be read as "threshold minimising a per-event-plus-fixed-cost
  proxy", not a full preventive-vs-failure cost model.
- `thompson_policy_search()` draws `(mu0, alpha, beta)` from the posterior but not
  `rho`; the repair-quality parameter does not currently feed into the policy
  simulation despite being part of the fitted model.
- **Resolved 2026-08-13 — and the real answer is worse than "unmeasured":**
  the simulation-verification "coverage" numbers (S1: 12/12, S2: 24/24) were
  from a **single** synthetic dataset per scenario — they showed the sampler
  recovered the true parameters within its 95% credible interval on one
  draw, not an estimated frequentist coverage probability. Roy decided to
  actually run the real thing: `coverage_study.py` fits N=30 independent
  synthetic replicate datasets per scenario (each its own full DA-Gibbs fit)
  and reports the empirical coverage rate with a Wilson score interval
  (2026-08-13, switched from a naive Wald SE after 小o review — Wald
  degenerates to 0 at 100%/0% observed rates, which reads as "no
  uncertainty" and is exactly wrong). **Result: `beta` is badly
  miscalibrated** — S1 coverage 53.3% (Wilson [36.1%, 69.8%], nowhere near
  95%), S2 76.7% ([59.1%, 88.2%]); `alpha` and `eta` are also below nominal
  (S1 alpha 80.0%, S2 alpha 83.3%/eta 73.3%, all with Wilson intervals
  excluding 95%). `mu0` and `rho_r` look fine (rho's raw 100% has a Wilson
  lower bound of 88.6%, which is *not* distinguishable from 95% at N=30 —
  don't over-read that as over-coverage). The old single-dataset "PASS"
  gave false reassurance; **the 95% credible intervals this sampler reports
  for `beta`/`alpha`/`eta` are overconfident and should not be taken at
  face value** pending further investigation. 小o review caveats not yet
  addressed: each replicate fits a single MCMC chain with no per-replicate
  Rhat/ESS check (an under-covering parameter could in principle reflect
  MCMC error rather than genuine miscalibration — this study can't
  currently tell the two apart), and the same seed drives both data
  generation and MCMC fitting per replicate (doesn't invalidate each
  scenario's own coverage estimate, but means S1 and S2 replicates aren't
  mutually independent). See [[project_hawkes_maintenance]] for the full
  results table and discussion of likely causes.
- **Investigated 2026-08-13 (root cause of the above, not fully resolved) —
  the `beta` conditional has a saturation pathology under sparse data:** as
  $\beta\to\infty$, the compensator penalty $\eta\beta\Lambda(\beta)$
  saturates to a constant (numerically confirmed: $\beta\Lambda(\beta)\to
  N_{\text{events}}$ as $\beta$ ranges 1–500), so the only force left
  penalising runaway $\beta$ is the linear term $-\beta\sum\Delta
  t_{\text{off}}$ — which vanishes whenever a Gibbs sweep's branching
  assignment happens to pick very few offspring with tiny gaps to their
  parent (common under S1/S2's low branching ratio + few events/cycle). A
  live 6000-iteration trace (S1, seed=1) shows this happening repeatedly:
  `n_off` dropping to 1 with `dt_off`≈0.001 drives $\beta$ to 200–480 (prior
  upper bound 500). 小o review tempered this finding: the "$n_{\text{off}}/
  \Delta t_{\text{off}}$ tracks the sampled $\beta$" check is partly
  circular ($z$ is drawn *using* the current $\beta$, so agreement is
  expected, not independent proof), and 5 same-initial-value/different-seed
  runs aren't a true dispersed multi-start test — confirming this is really
  a **posterior** feature (vs. a DA-sampler mixing artifact) needs
  deliberately-dispersed low/med/high-$\beta$ chains cross-checked against
  an independent marginal-$z$ likelihood (grid/profile), which has **not**
  been done. 小o found no bug in `compute_alpha_compensator()`/
  `log_beta_conditional()`/the $z$-weights/Hastings correction along this
  derivation chain — but *did* independently catch a real, separate bug:
  Step 5's $\rho_r$ conditional (`D_r`) was missing the survival-factor
  discount from any *earlier* repair within the same cycle (only affects
  cycles with >1 repair; a no-op for each cycle's first repair). Fixed and
  verified against an independent numerical derivative of
  `compute_alpha_compensator()` (fixed formula: 0.511237, exact match;
  buggy formula: 0.610638, ~19% off). Re-running S2 (the only scenario with
  >1 repair/cycle — S1 and the real Proschan/MetroPT data are unaffected:
  Proschan cycles have ≤1 repair, MetroPT has 0 by design) confirms the fix
  helps but isn't the whole story: `beta` posterior means moved toward the
  true value (1.0) for all 5 seeds (162.84→109.41, 14.89→2.21, 2.01→1.65,
  88.97→35.50, 209.09→202.11), but 3/5 seeds remain 35×–200× too high.
  **Conclusion: `beta`/`alpha`/`eta` coverage in the sparse S1/S2 synthetic
  regime is an open, documented limitation, not something the $(\eta,\beta)$
  reparameterization alone resolves** (see Conclusions §1 above) — the real
  Proschan headline numbers are unaffected (independently cross-checked via
  `hawkes_pt_proschan.py`). See [[project_hawkes_maintenance]] for the full
  derivation and next-step options (dispersed-chain confirmatory experiment,
  reshaping the $\beta$ prior as a sensitivity check, or PT for the
  coverage-study replicates).
- **Resolved 2026-08-13 — model comparison confirms cross-excitation, on
  firmer ground than the old CI-vs-zero heuristic:** the multivariate
  branching-ratio "significance" calls (e.g. DV←LPS, DV←Towers) used to
  rest on a 95% CI excluding 0, but every $\eta_{kj}$ has support on
  $(0,1)$ by prior construction, so that's a weak signal — a positive-
  support parameter's CI essentially always excludes 0. `model_comparison.py`
  runs genuine leave-one-cycle-out cross-validation (brute-force refit
  leaving out each of the 4 cycles in turn, not PSIS-LOO — a first attempt
  at PSIS-LOO gave Pareto-$k$ up to 3.0, i.e. unreliable at only 4
  "observations"; direct refit-and-score has no such approximation-stability
  requirement) comparing the full cross-excitation model against a
  restricted model with $\eta_{kj}=0$ for $k\neq j$ (independent
  self-excitation per type, same shared $\beta$). **The full model wins on
  held-out log predictive density in all 4/4 cycles** (per-cycle margin
  +39.8 to +158.6, total +391.7) — real evidence the data prefers
  cross-excitation over none, not an artifact of the prior's support. 小o
  review caveats: this shows better *predictive* performance for this task,
  not on its own a proof of physical cross-type causal triggering (unmodeled
  cycle heterogeneity or background-rate misspecification could in
  principle also be absorbed by the cross-excitation terms); each fold's
  MCMC used a single chain (no per-fold convergence check); and this
  evaluates "predict a whole new cycle", which is only a valid comparison
  because Hawkes history is assumed to reset at each cycle boundary — a
  different question (predicting further events within an *ongoing* cycle)
  would need a different evaluation (e.g. leave-future-out/rolling-origin
  scoring), not what's reported here. See [[project_hawkes_maintenance]]
  for the full per-cycle results.
- $\mu_0$ (and $\mu_k$ in the multivariate model) is described in places as an "age
  trend"; in the current implementation it is a constant background rate within
  each cycle — there is no age covariate or continuous time-trend term.
- **Proschan/MetroPT time unit — resolved 2026-08-12**: this README and the
  wiki project page used to describe Proschan $\beta$/half-life/$c^{\ast}$ in
  "day" units in places, conflicting with `hawkes_pt_proschan.py`'s own
  docstring/interpretation output ("1000s of hours") — a ~41x discrepancy on
  any half-life claim. Confirmed by Roy (co-author of Sheu, Chiu, Hsu 2010,
  the paper this dataset's `CYCLES` values were transcribed from) that the
  event times are in **thousands of operating-hours**. Independently
  consistent with the original Proschan (1963) description (raw failure
  times in service-hours, ~2000hr between major overhauls; a 1.49-*day*
  cycle couldn't physically fit the observed 10 failures, while a
  1490-*hour* one plausibly can). All Proschan tables above now carry
  explicit `/1000hr` units.
- **Self-Regulating α proposal-scale detailed-balance fix (2026-08-12, `hawkes_pt.py` / `hawkes_pt_proschan.py`)**:
  the `_self_reg_alpha` mechanism (borrowed from a diffusion-model SDE context, see
  [[concept_self_regulating_annealing]] in the wiki) was being used to scale the
  beta MH proposal step size based on the current chain state — a
  state-dependent proposal that needs a Hastings correction the original code
  lacked. A first attempt at hand-deriving that correction had its own bug
  (confused the normalisation variance inside the α formula with the actual
  full proposal scale) and blew up `sigma_Delta` to ~1e45 in a sibling RFL
  script during testing; abandoned in favour of the standard, safer fix —
  let α adapt normally during warmup, freeze it to a constant once the draws
  phase begins (a frozen scale needs no extra Hastings term). Confirmed
  correct by independent Codex CLI review for both scripts here; see
  [[concept_parallel_tempering]] §四.F for the full cross-script writeup
  (the same fix on the RFL side, `rfl_parallel_tempering.py`, is explicitly
  **not** sufficient to call that script's detailed balance fully fixed — it
  has a separate, still-open PT tempered-target inconsistency).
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
