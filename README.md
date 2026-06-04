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

| Parameter | Posterior Mean | 95% CI |
|---|---|---|
| $\mu_0$ | 2.41 | [0.83, 4.71] |
| $\alpha$ | 9.30 | [1.22, 26.8] |
| $\beta$ | 17.6 | [2.12, 54.5] |
| $\eta$ | 0.589 | [0.19, 0.96] |
| Optimal $c^{\ast}$ | 38.4 | — |

The branching ratio $\eta = 0.59$ indicates that 59% of air-conditioner
failures are self-excited — each failure transiently raises the risk of the
next. The excitation decays with half-life $\ln 2 / \beta \approx 0.039$ days
($\approx 57$ minutes), suggesting a short-lived stress propagation mechanism.
The optimal threshold $c^{\ast} = 38.4$ events/day is the intensity level at which
preventive replacement becomes more economical than waiting for the next failure,
as determined by the Renewal–Reward cost minimisation under the learned posterior.

### MetroPT-3 Air Compressor (LPS alarms — univariate — single component)

| Parameter | Posterior Mean | 95% CI |
|---|---|---|
| $\mu_0$ | 0.284 /day | [0.13, 0.48] |
| $\beta$ | 0.298 /day | [0.08, 0.84] |
| $\eta$ | 0.570 | [0.16, 0.92] |
| Optimal $c^{\ast}$ | 0.66 /day | — |

The MetroPT branching ratio $\eta = 0.57$ indicates that 57% of pressure alarms
are triggered by a previous alarm, with an excitation half-life of
$\ln 2 / \beta \approx 2.3$ days. The rising alarm rate across cycles
(0.37 → 0.69 → 0.79 → 0.60 events/day) reflects compressor deterioration, with
Cycle 3 peaking at the documented June 5–7 air leak failure.

### MetroPT-3 Air Compressor (K=3 multivariate — multi-component)

The univariate model treats LPS alarms as a single point process. The
multivariate extension asks a deeper question: do failures in one sensor
stream causally trigger failures in another? Three APU sensor streams are
modelled jointly (time unit: hours):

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

Two synthetic scenarios with known true parameters:

| Scenario | Description | Coverage |
|---|---|---|
| S1 Sparse | Fast decay ($\beta=3$), 8 cycles, 1 repair/cycle | **12/12 (100%)** |
| S2 Rich | Slow decay ($\beta=1$), 10 cycles, 2 repairs/cycle | **24/24 (100%)** |

All parameters (including $\beta$) achieve nominal 95% coverage after the
$(\eta, \beta)$ reparameterization.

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
```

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

**Future extensions.**  
- **Non-homogeneous background**: model $\mu_0(t)$ with a parametric trend to
  capture progressive system wear across cycles.  
- **Type-specific decay rates**: relax the shared-$\beta$ assumption, assigning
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
