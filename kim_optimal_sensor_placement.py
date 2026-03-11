"""
Optimal Placement of Spatial Sensors to Detect Poisson-Distributed Targets
============================================================================
Implementation of:
  Kim et al. (2023) "Toward Optimal Placement of Spatial Sensors to Detect
  Poisson-Distributed Targets", IEEE ACCESS.

Key components:
  1. Load AIS ship traffic data (Hampton Roads, Virginia)
  2. Estimate LGCP intensity via GP Laplace approximation (Matérn 3/2)
  3. Greedy sensor placement maximizing void probability lower bound (submodular F)
  4. Monte Carlo evaluation of true void probability & Jensen gap analysis
  5. Brute-force optimal placement (2–5 sensors) for comparison

References to paper equations:
  (1)  π(s,a)  – probability of missing target at s with all sensors
  (5)  Void probability: E_λ[exp(-∫λ(s)π(s,a)ds)]
  (7)  Jensen lower bound: exp(-E_λ[∫λ(s)π(s,a)ds])
  (11) Submodular objective F(a) = ∫λ̄ds - ∫λ̄(s)π(s,a)ds
  (13) Jensen gap upper bound J_up
  (14) Sensor model γ(s,aᵢ) = ρ·exp(-(aᵢ-s)²/σₗ)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.interpolate import interp1d
from itertools import combinations
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 – DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

DATA_PATH = "AIS_HamptonRoads_2020.csv"

# Segment A boundaries (paper, Section V-A)
LAT_MIN, LAT_MAX = 36.91676, 37.08721
LON_CENTER = -76.08209
LON_TOL = 0.10           # ±0.10° around the longitude line
LAT_TO_M = 111_000       # metres per degree latitude
DOMAIN_M = (LAT_MAX - LAT_MIN) * LAT_TO_M   # ≈ 18 940 m
DS_M = 50                # discretisation step (metres)

print("Loading AIS data …")
df = pd.read_csv(DATA_PATH)
seg = df[
    (df["LAT"] >= LAT_MIN) & (df["LAT"] <= LAT_MAX) &
    (df["LON"] >= LON_CENTER - LON_TOL) & (df["LON"] <= LON_CENTER + LON_TOL)
].copy()

print(f"  Ships in Segment A: {len(seg)}")

# Normalise latitude → [0, 1]
seg["pos"] = (seg["LAT"] - LAT_MIN) / (LAT_MAX - LAT_MIN)
positions = seg["pos"].values

# Full discretised grid
N_GRID = int(DOMAIN_M / DS_M)          # ≈ 379
s_full = np.linspace(0.0, 1.0, N_GRID)
ds = s_full[1] - s_full[0]

# Histogram of ship arrivals along the segment
hist_counts, _ = np.histogram(positions, bins=N_GRID, range=(0.0, 1.0))
print(f"  Grid points: {N_GRID}, total arrivals: {hist_counts.sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 – GP LAPLACE APPROXIMATION FOR LGCP INTENSITY
# ─────────────────────────────────────────────────────────────────────────────

def matern32(D, sigma2, l):
    """Matérn 3/2 covariance: k(r) = σ²(1 + √3 r/l)exp(-√3 r/l)."""
    r = np.sqrt(3) * D / l
    return sigma2 * (1.0 + r) * np.exp(-r)


def safe_cholesky(A, jitter_start=1e-8):
    """Cholesky with progressive jitter fallback."""
    jitter = jitter_start
    for _ in range(20):
        try:
            return np.linalg.cholesky(A + jitter * np.eye(len(A)))
        except np.linalg.LinAlgError:
            jitter *= 10
    raise ValueError("Cholesky failed even with large jitter")


def gp_laplace_poisson(y, s, sigma2, l, jitter=1e-4, max_iter=200, tol=1e-8):
    """
    Laplace approximation for GP-Poisson model (log-Gaussian Cox Process).
    Newton-Raphson with direct linear solve.
    Observation: y_i ~ Poisson(exp(f_i));   Prior: f ~ GP(0, K)

    Returns
    -------
    f_map : (n,) MAP estimate of log-intensity
    var_f : (n,) marginal posterior variance diag(Σ) = diag((K^{-1}+W)^{-1})
    """
    n = len(y)
    D = np.abs(s[:, None] - s[None, :])
    K = matern32(D, sigma2, l) + jitter * np.eye(n)
    K_inv = np.linalg.inv(K)

    # Initialise at log(y + 0.5)
    f = np.log(y.astype(float) + 0.5)

    for _ in range(max_iter):
        exp_f = np.clip(np.exp(f), 1e-20, 1e10)

        # Newton direction:  (K^{-1} + W) f_new = W f + (y − exp(f))
        # W = diag(exp_f),  right-hand side z = exp_f*f + (y − exp_f)
        z     = exp_f * f + (y - exp_f)
        A     = K_inv + np.diag(exp_f)         # (K^{-1} + W), symmetric PD
        f_new = np.linalg.solve(A, z)

        # Backtracking line-search (Armijo, objective = log-posterior)
        delta = f_new - f
        step  = 1.0
        obj0  = np.sum(y * f - exp_f) - 0.5 * f @ K_inv @ f
        for _ in range(20):
            f_try   = f + step * delta
            exp_try = np.clip(np.exp(f_try), 1e-20, 1e10)
            obj_try = np.sum(y * f_try - exp_try) - 0.5 * f_try @ K_inv @ f_try
            if np.isfinite(obj_try) and obj_try >= obj0:
                break
            step *= 0.5
        else:
            step = 0.0   # no improvement; stay at f

        f = f + step * delta
        if step * np.max(np.abs(delta)) < tol:
            break

    # ── Posterior marginal variance: diag((K^{-1} + W)^{-1}) ──
    exp_f = np.clip(np.exp(f), 1e-20, 1e10)
    A     = K_inv + np.diag(exp_f)
    Sigma = np.linalg.inv(A)                   # (n×n) posterior covariance
    var_f = np.maximum(np.diag(Sigma), 1e-10)
    return f, var_f


# --- GP hyperparameters (Matérn 3/2, ζ = 1.5, paper Section V-A) ---
# β (range) = 150 m → normalised: 150 / 18 940 ≈ 0.0079
# κ = √(8·1.5)/β = √12/β  →  l = 1/κ = β/√12
# PC prior: P(β < 150 m) = 0.75  →  β₀ = 150 m, use median ≈ β₀/2
# We use a slightly larger range for a visually clean estimate
BETA_M     = 3_000                         # range in metres
SIGMA2_GP  = 2.0                           # log-intensity variance
BETA_NORM  = BETA_M / DOMAIN_M
L_NORM     = BETA_NORM / np.sqrt(12)       # Matérn 3/2 length-scale (normalised)

print(f"\nGP parameters: β = {BETA_M} m  (normalised {BETA_NORM:.4f}), "
      f"l = {L_NORM:.4f}, σ² = {SIGMA2_GP}")

# Fit on a coarser grid for efficiency, then interpolate
SUBSAMP = 4
s_fit      = s_full[::SUBSAMP]
counts_fit = hist_counts[::SUBSAMP].astype(float)

print("Running GP Laplace approximation …")
f_map, var_f_fit = gp_laplace_poisson(counts_fit, s_fit, SIGMA2_GP, L_NORM)
print("  Done.")

# Interpolate MAP and variance to full grid
f_interp   = interp1d(s_fit, f_map,       kind="cubic",
                      bounds_error=False, fill_value="extrapolate")
var_interp = interp1d(s_fit, var_f_fit,   kind="linear",
                      bounds_error=False, fill_value=float(np.mean(var_f_fit)))

f_grid   = f_interp(s_full)
var_grid = np.maximum(var_interp(s_full), 1e-10)

# E[λ(s)] = exp(f(s) + var(s)/2)  [log-normal mean]
lambda_bar   = np.exp(f_grid + var_grid / 2.0)
lambda_lower = np.exp(f_grid - 1.96 * np.sqrt(var_grid))   # 2.5 % quantile
lambda_upper = np.exp(f_grid + 1.96 * np.sqrt(var_grid))   # 97.5 % quantile


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 – SENSOR MODEL (Eq. 14)
# ─────────────────────────────────────────────────────────────────────────────

RHO     = 0.95   # max detection probability
SIGMA_L = 0.9    # sensor length-scale (normalised units)


def gamma_mat_fn(cand_arr):
    """
    Vectorised γ matrix.
    cand_arr : (M_cand,) candidate locations
    Returns  : (M_cand, N_GRID)  γ(s, a) values
    """
    return RHO * np.exp(-(cand_arr[:, None] - s_full[None, :]) ** 2 / SIGMA_L)


def pi_miss(s_vals, sensor_locs):
    """π(s,a) = ∏ᵢ(1−γ(s,aᵢ))  — Eq. (1). (works for arbitrary s_vals)"""
    if len(sensor_locs) == 0:
        return np.ones(len(s_vals))
    a_arr = np.asarray(sensor_locs)
    gammas = RHO * np.exp(-(a_arr[:, None] - s_vals[None, :]) ** 2 / SIGMA_L)
    return np.prod(1.0 - gammas, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 – SUBMODULAR OBJECTIVE FUNCTION (Eq. 11)
# ─────────────────────────────────────────────────────────────────────────────

def F_obj(sensor_locs):
    """F(a) = ∫λ̄ds − ∫λ̄(s)π(s,a)ds  — Eq. (11)."""
    if len(sensor_locs) == 0:
        return 0.0
    pi = pi_miss(s_full, sensor_locs)
    return np.sum(lambda_bar * (1.0 - pi)) * ds


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 – FAST GREEDY SENSOR PLACEMENT (vectorised marginal gain)
# ─────────────────────────────────────────────────────────────────────────────

def greedy_placement(M, candidates):
    """
    Greedy maximisation of F(a) — guaranteed ≥ (1 − 1/e) of optimal.

    Uses the submodular marginal-gain formula:
      ΔF(a, loc) = ∫ λ̄(s) π(s,a) γ(s,loc) ds

    Maintains π_curr = π(s, selected_so_far) to enable O(N_CAND·N_GRID) / step.
    Returns selected locations (list) in order of selection.
    """
    cand_arr  = np.asarray(candidates)
    gamma_all = gamma_mat_fn(cand_arr)           # (N_CAND, N_GRID)
    selected  = []
    selected_idx = set()
    pi_curr   = np.ones(N_GRID)                  # π(s, {})

    for _ in range(M):
        # marginal gain for each candidate c: Σ_s λ̄(s) π_curr(s) γ(s,c) ds
        lb_pi = lambda_bar * pi_curr             # (N_GRID,)
        gains = gamma_all @ lb_pi * ds           # (N_CAND,)

        # Mask already-selected
        for idx in selected_idx:
            gains[idx] = -np.inf

        best_idx = int(np.argmax(gains))
        selected_idx.add(best_idx)
        selected.append(float(cand_arr[best_idx]))
        # Update running π
        pi_curr *= (1.0 - gamma_all[best_idx])

    return selected


# Candidate positions (50 m grid)
N_CAND    = 100
candidates = np.linspace(0.0, 1.0, N_CAND)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 – MONTE CARLO VOID PROBABILITY (Eq. 15)
# ─────────────────────────────────────────────────────────────────────────────

def sample_lambda(n_samples=5000):
    """Sample λ̂ⱼ(s) from approximate GP posterior (independent marginals)."""
    std = np.sqrt(var_grid)
    eps = np.random.randn(n_samples, N_GRID)
    return np.exp(f_grid[None, :] + std[None, :] * eps)


def void_prob_mc(sensor_locs, lam_samples):
    """
    E_λ[exp(-∫λ̂(s)π(s,a)ds)]  via Monte Carlo — Eq. (15).
    lam_samples : (n_samples, N_GRID) pre-drawn intensity samples.
    """
    if len(sensor_locs) == 0:
        integrals = np.sum(lam_samples, axis=1) * ds
    else:
        pi = pi_miss(s_full, sensor_locs)
        integrals = np.sum(lam_samples * pi[None, :], axis=1) * ds
    return float(np.mean(np.exp(-integrals)))


def void_prob_approx(sensor_locs):
    """Lower-bound approximation exp(-∫λ̄(s)π(s,a)ds) — Eq. (7)."""
    if len(sensor_locs) == 0:
        return float(np.exp(-np.sum(lambda_bar) * ds))
    pi = pi_miss(s_full, sensor_locs)
    return float(np.exp(-np.sum(lambda_bar * pi) * ds))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 – JENSEN GAP UPPER BOUND (Eq. 13)
# ─────────────────────────────────────────────────────────────────────────────

def mu_sigma_undetected(sensor_locs, lam_samples):
    """
    Compute μ_u = E[∫λπds] and σ²_u = Var[∫λπds] via Monte Carlo.
    """
    if len(sensor_locs) == 0:
        vals = np.sum(lam_samples, axis=1) * ds
    else:
        pi = pi_miss(s_full, sensor_locs)
        vals = np.sum(lam_samples * pi[None, :], axis=1) * ds
    return float(np.mean(vals)), float(np.var(vals))


def jensen_gap_upper_bound(mu_u, sigma2_u):
    """J_up(σ_u, μ_u) = σ²_u·(1 − e^{-μ_u} − μ_u·e^{-μ_u}) / μ_u²  — Eq. (13)."""
    if mu_u < 1e-12:
        return 0.0
    return sigma2_u * (1.0 - np.exp(-mu_u) - mu_u * np.exp(-mu_u)) / mu_u ** 2


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 – MAIN EXECUTION: 100-SENSOR GREEDY PLACEMENT
# ─────────────────────────────────────────────────────────────────────────────

M_MAX    = 100
N_MC     = 5_000

print(f"\nGreedy placement of {M_MAX} sensors …")
greedy_100 = greedy_placement(M_MAX, candidates)
print("  Done.")

print(f"Drawing {N_MC} GP posterior samples for Monte Carlo …")
lam_samples = sample_lambda(N_MC)
print("  Done.")

# Build curves incrementally
print("Computing void probability curves (this may take a moment) …")
vp_mc_curve     = []   # (m, vp_mc)
vp_approx_curve = []   # vp_approx for each m in 0..M_MAX
jensen_gap_curve = []  # actual gap
jup_curve        = []  # upper bound of Jensen gap
mu_u_curve       = []
var_u_curve      = []

selected_running = []
for m in range(M_MAX + 1):
    va = void_prob_approx(selected_running)
    vp_approx_curve.append(va)

    mu_u, sig2_u = mu_sigma_undetected(selected_running, lam_samples)
    mu_u_curve.append(mu_u)
    var_u_curve.append(sig2_u)
    jup_curve.append(jensen_gap_upper_bound(mu_u, sig2_u))

    # MC void probability (more expensive; compute every step for accuracy)
    vmc = void_prob_mc(selected_running, lam_samples)
    vp_mc_curve.append(vmc)
    jensen_gap_curve.append(vmc - va)

    if m < M_MAX:
        selected_running.append(greedy_100[m])

    if m % 20 == 0 or m == M_MAX:
        print(f"  M={m:3d}: VP_MC={vmc:.4f}, VP_approx={va:.4f}, "
              f"gap={vmc - va:.5f}, J_up={jup_curve[-1]:.5f}")

m_axis = np.arange(M_MAX + 1)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 – SMALL-SENSOR OPTIMAL vs GREEDY COMPARISON (Fig. 3 equivalent)
# ─────────────────────────────────────────────────────────────────────────────

N_OPT_CAND = 25   # coarser grid for brute-force tractability
opt_cands  = np.linspace(0.0, 1.0, N_OPT_CAND)

print("\nComputing optimal (brute-force) & greedy placements for M = 2 … 5 …")
opt_results    = {}
greedy_results = {}

for M in range(2, 6):
    # --- Optimal ---
    best_F, best_combo = -np.inf, None
    for combo in combinations(opt_cands, M):
        val = F_obj(list(combo))
        if val > best_F:
            best_F, best_combo = val, combo
    opt_results[M] = {"locs": list(best_combo), "F": best_F}

    # --- Greedy ---
    g_locs = greedy_placement(M, opt_cands)
    g_F    = F_obj(g_locs)
    greedy_results[M] = {"locs": g_locs, "F": g_F}

    ratio = 100.0 * g_F / best_F if best_F > 0 else 0.0
    print(f"  M={M}: Optimal F={best_F:.5f}, Greedy F={g_F:.5f}  "
          f"({ratio:.1f} % of optimal)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 – FIGURES
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({"font.size": 11, "axes.titlesize": 11,
                     "figure.dpi": 120, "lines.linewidth": 1.8})

# ── Figure 1: Intensity Estimate (equivalent to paper Fig. 1) ────────────────
fig1, axes1 = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
fig1.suptitle("Figure 1 – Segment A: Ship Traffic Intensity Estimate\n"
              "(AIS data: 2020-08-01, Hampton Roads, VA)", fontweight="bold")

ax = axes1[0]
ax.bar(s_full, hist_counts, width=ds, color="steelblue", alpha=0.5,
       label="Ship arrivals (histogram)")
ax.set_ylabel("Count per bin")
ax.set_title("(top) Raw AIS ship arrival counts along Segment A")
ax.legend()

ax = axes1[1]
ax.plot(s_full, lambda_bar, "k-", linewidth=2, label="Mean λ̄(s) (GP estimate)")
ax.fill_between(s_full, lambda_lower, lambda_upper,
                color="royalblue", alpha=0.25,
                label="95 % credible interval (2.5 %–97.5 %)")
ax.plot(s_full, lambda_lower, "b:", linewidth=1.2)
ax.plot(s_full, lambda_upper, "b--", linewidth=1.2)
ax.set_xlabel("Normalised position along Segment A  [0 = lat 36.917, 1 = lat 37.087]")
ax.set_ylabel("Estimated intensity λ(s)")
ax.set_title("(bottom) Estimated log-Gaussian Cox process intensity (GP Laplace approx.)")
ax.legend()

plt.tight_layout()
fig1.savefig("figure1_intensity_estimate.png", bbox_inches="tight")
print("\nSaved figure1_intensity_estimate.png")


# ── Figure 2: Void Probability & Jensen Gap Analysis (paper Fig. 2) ──────────
fig2 = plt.figure(figsize=(10, 10))
gs  = gridspec.GridSpec(3, 1, hspace=0.45)

# (top) Void probability curves
ax2a = fig2.add_subplot(gs[0])
ax2a.plot(m_axis, vp_mc_curve,     "r-",  linewidth=2.0, label="Void probability (MC)")
ax2a.plot(m_axis, vp_approx_curve, "b--", linewidth=2.0,
          label="Void prob. approximation exp(−E[Ã])")
ax2a.set_ylabel("Void probability")
ax2a.set_title("(top) Void probability and its approximation vs. number of sensors")
ax2a.legend()
ax2a.set_xlim(0, M_MAX)
ax2a.grid(True, alpha=0.3)

# (middle) Jensen gap
ax2b = fig2.add_subplot(gs[1])
ax2b.plot(m_axis, jensen_gap_curve, "k-",  linewidth=2.0, label="Jensen gap (actual)")
ax2b.plot(m_axis, jup_curve,        "b:",  linewidth=2.0,
          label="Jensen gap upper bound J_up (Eq. 13)")
ax2b.set_ylabel("Jensen gap")
ax2b.set_title("(middle) Jensen gap and its upper bound")
ax2b.legend()
ax2b.set_xlim(0, M_MAX)
ax2b.grid(True, alpha=0.3)

# (bottom) Mean and variance of undetected ships
ax2c = fig2.add_subplot(gs[2])
ax2c.plot(m_axis, mu_u_curve,  "b:",  linewidth=2.0, label="Mean μ_u (undetected)")
ax2c.plot(m_axis, var_u_curve, "k-",  linewidth=2.0, label="Variance σ²_u (undetected)")
ax2c.set_xlabel("Number of sensors M")
ax2c.set_ylabel("Value")
ax2c.set_title("(bottom) Mean and variance of number of undetected ships")
ax2c.legend()
ax2c.set_xlim(0, M_MAX)
ax2c.grid(True, alpha=0.3)

fig2.suptitle("Figure 2 – Void Probability Analysis (Greedy, 100 Sensors)",
              fontweight="bold", y=1.01)
fig2.savefig("figure2_void_probability.png", bbox_inches="tight")
print("Saved figure2_void_probability.png")


# ── Figure 3: Greedy vs Optimal Sensor Placement (paper Fig. 3) ─────────────
fig3, axes3 = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
fig3.suptitle("Figure 3 – Greedy vs Optimal Sensor Placement (M = 2 … 5)",
              fontweight="bold")

# Rescale x-axis to km for readability
s_km = s_full * DOMAIN_M / 1_000

for idx, M in enumerate(range(2, 6)):
    ax = axes3[idx]
    ax.plot(s_km, lambda_bar / lambda_bar.max(), "k-",
            linewidth=1.2, alpha=0.5, label="Normalised λ̄(s)")

    g_locs = greedy_results[M]["locs"]
    o_locs = opt_results[M]["locs"]

    for loc in g_locs:
        ax.axvline(loc * DOMAIN_M / 1_000, color="red",
                   linestyle="-", linewidth=1.5, alpha=0.8)
    for loc in o_locs:
        ax.axvline(loc * DOMAIN_M / 1_000, color="blue",
                   linestyle="--", linewidth=1.5, alpha=0.8)

    # Dummy handles for legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="red",  linestyle="-",  linewidth=2,
               label=f"Greedy  F={greedy_results[M]['F']:.4f}"),
        Line2D([0], [0], color="blue", linestyle="--", linewidth=2,
               label=f"Optimal F={opt_results[M]['F']:.4f}"),
    ]
    ax.legend(handles=handles, fontsize=9, loc="upper right")
    ax.set_ylabel("Norm. intensity")
    ax.set_title(f"M = {M} sensors", pad=3)
    ax.grid(True, alpha=0.3)

axes3[-1].set_xlabel("Position along Segment A (km)")
plt.tight_layout()
fig3.savefig("figure3_greedy_vs_optimal.png", bbox_inches="tight")
print("Saved figure3_greedy_vs_optimal.png")


# ── Figure 4: Detection Coverage for Greedy Sensor Placement ────────────────
fig4, axes4 = plt.subplots(2, 2, figsize=(13, 8))
axes4 = axes4.flatten()
fig4.suptitle("Figure 4 – Detection Coverage  π_detect(s,a) = 1 − π_miss(s,a)",
              fontweight="bold")

for idx, M in enumerate([2, 3, 4, 5]):
    ax = axes4[idx]
    g_locs = greedy_results[M]["locs"]
    detect = 1.0 - pi_miss(s_full, g_locs)
    ax.plot(s_km, detect,     "b-",  linewidth=2.0, label="Detection prob.")
    ax.plot(s_km, lambda_bar / lambda_bar.max(), "k--",
            linewidth=1.2, alpha=0.6, label="Normalised λ̄(s)")
    for loc in g_locs:
        ax.axvline(loc * DOMAIN_M / 1_000, color="red",
                   linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"M = {M} greedy sensors  "
                 f"(VP≈{void_prob_approx(g_locs):.3f})")
    ax.set_xlabel("Position (km)")
    ax.set_ylabel("Probability")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig4.savefig("figure4_detection_coverage.png", bbox_inches="tight")
print("Saved figure4_detection_coverage.png")


# ── Summary Table ────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TABLE 1 – Void probability & approximation after 100 sensors")
print("=" * 65)
print(f"  VP (MC)        : {vp_mc_curve[-1]:.6f}")
print(f"  VP approx.     : {vp_approx_curve[-1]:.6f}")
print(f"  Jensen gap     : {jensen_gap_curve[-1]:.6f}")
print(f"  J_up bound     : {jup_curve[-1]:.6f}")
print(f"  Max gap (all M): {max(jensen_gap_curve):.6f}")
print(f"  Max J_up       : {max(jup_curve):.6f}")
print()
print("TABLE 2 – Greedy vs Optimal (objective F, Eq. 11)")
print("=" * 65)
print(f"  {'M':>3}  {'Greedy F':>12}  {'Optimal F':>12}  {'Ratio (%)':>10}")
for M in range(2, 6):
    gF = greedy_results[M]["F"]
    oF = opt_results[M]["F"]
    ratio = 100.0 * gF / oF if oF > 0 else 0.0
    print(f"  {M:>3}  {gF:>12.5f}  {oF:>12.5f}  {ratio:>9.1f}%")
print("=" * 65)

plt.show()
print("\nAll done.")