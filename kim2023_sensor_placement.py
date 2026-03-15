"""
Implementation of:
  Kim et al. (2023) "Toward Optimal Placement of Spatial Sensors to Detect
  Poisson-Distributed Targets", IEEE Access, Vol. 11.

Complete Python reproduction: LGCP estimation, greedy submodular sensor
placement, void probability Monte Carlo, Jensen gap analysis, greedy vs
optimal comparison.

Data: AIS ship traffic near Hampton Roads Channel, Virginia.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.special import kv as bessel_kv, gamma as gamma_fn
from itertools import combinations
import warnings
import time

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION (matches paper Section V parameters)
# ──────────────────────────────────────────────────────────────────────
RHO = 0.95           # max detection probability
SIGMA_L = 0.9        # sensor length scale in km² (paper Eq. 14: γ = ρ exp(-(a-s)²/σ_l))
SIGMA_L_M2 = SIGMA_L * 1e6  # σ_l in m² (0.9 km² = 900000 m²)
SPACING_M = 50       # grid spacing in metres
ZETA = 1.5           # Matérn smoothness
M_MAX_GREEDY = 100   # max sensors for greedy sweep (Fig. 2)
M_SMALL = 5          # max sensors for brute-force optimal comparison (Fig. 3)
N_MC = 10_000        # Monte Carlo samples for void probability
SEED = 42

np.random.seed(SEED)

# Hampton Roads Segment A bounding box (paper Section V)
LAT_MIN, LAT_MAX = 36.91676, 37.08721
LON_CENTER = -76.08209
LON_HALF = 0.04  # corridor half-width for filtering

# ──────────────────────────────────────────────────────────────────────
# 2. DATA LOADING & PREPROCESSING
# ──────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Kim et al. (2023) — Optimal Sensor Placement for Poisson Targets")
print("=" * 70)

DATA_FILE = "AIS_2020_08_01.csv"
print(f"\n[1] Loading AIS data from {DATA_FILE} ...")
df = pd.read_csv(DATA_FILE)
print(f"    Total AIS records: {len(df)}")

# Filter to Segment A corridor
mask = (
    (df["LAT"] >= LAT_MIN) & (df["LAT"] <= LAT_MAX) &
    (df["LON"] >= LON_CENTER - LON_HALF) & (df["LON"] <= LON_CENTER + LON_HALF)
)
df_seg = df[mask].copy()
print(f"    Records in Segment A corridor: {len(df_seg)}")

# Unique ship passages (one observation per vessel to count arrivals)
ship_lats = df_seg.groupby("MMSI")["LAT"].mean().values
n_ships = len(ship_lats)
print(f"    Unique vessels (target arrivals): {n_ships}")

# 1-D domain: convert latitude to metres from LAT_MIN
# 1 degree latitude ≈ 111,320 m
DEG_TO_M = 111_320.0
domain_length_m = (LAT_MAX - LAT_MIN) * DEG_TO_M
N_GRID = int(np.round(domain_length_m / SPACING_M))
print(f"    Domain length: {domain_length_m:.0f} m  →  N_GRID = {N_GRID} cells ({SPACING_M} m spacing)")

# Grid points (cell centres, in metres from LAT_MIN)
grid_m = np.linspace(SPACING_M / 2, domain_length_m - SPACING_M / 2, N_GRID)

# Convert ship latitudes to metres
ship_positions_m = (ship_lats - LAT_MIN) * DEG_TO_M

# Histogram of arrivals on grid
bin_edges = np.linspace(0, domain_length_m, N_GRID + 1)
counts, _ = np.histogram(ship_positions_m, bins=bin_edges)

# ──────────────────────────────────────────────────────────────────────
# 3. LOG-GAUSSIAN COX PROCESS (LGCP) ESTIMATION VIA LAPLACE APPROX
#    Paper uses R-INLA; we replicate with Python Laplace approximation.
#    Model: counts_i ~ Poisson(exp(f_i) * cell_area / Tc)
#           f = log(λ) ~ GP(0, K_Matern)
# ──────────────────────────────────────────────────────────────────────
print("\n[2] Fitting LGCP via Laplace approximation ...")

def matern_kernel(d, sigma, ell, nu=1.5):
    """Matérn covariance function."""
    d = np.asarray(d, dtype=float)
    d = np.maximum(d, 1e-12)
    kappa = np.sqrt(2 * nu) / ell
    val = (sigma ** 2) * (2 ** (1 - nu)) / gamma_fn(nu) * \
          (kappa * d) ** nu * bessel_kv(nu, kappa * d)
    return val

def build_prior_cov(grid, sigma_gp, ell_gp, nu=1.5):
    """Build Matérn prior covariance matrix for GP on grid."""
    D = cdist(grid.reshape(-1, 1), grid.reshape(-1, 1), metric="euclidean")
    K = matern_kernel(D, sigma_gp, ell_gp, nu)
    np.fill_diagonal(K, sigma_gp ** 2 + 1e-6)
    return K

# Hyperparameter priors from paper:
# P(beta < 150) = 0.75, P(sigma > 0.1) = 0.75
# beta is spatial range in metres; for Matern nu=1.5: ell = beta / sqrt(8*nu) ...
# Actually the paper's parametrization: kappa = sqrt(8*zeta)/beta
# For nu=1.5: practical range ≈ beta.  We use beta ~ 3000 m as initial estimate.
# sigma_gp prior: mode ~ 1.0 (log-intensity scale)

# Since we have limited data (1 day vs paper's 1 month), we use slightly
# broader priors and optimize marginal likelihood.

def neg_log_marginal_laplace(params, grid, counts, nu=1.5):
    """Negative log marginal likelihood via Laplace approximation.
    params = [log_sigma, log_ell]
    """
    log_sigma, log_ell = params
    sigma_gp = np.exp(log_sigma)
    ell_gp = np.exp(log_ell)

    n = len(grid)
    K = build_prior_cov(grid, sigma_gp, ell_gp, nu)

    try:
        L_prior = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10

    # Laplace approximation: find mode of p(f|y) ∝ p(y|f) p(f)
    # p(y_i|f_i) = Poisson(y_i | exp(f_i) * cell_width)
    cell_width = SPACING_M  # exposure

    # Newton iterations for mode
    f = np.zeros(n)
    K_inv = np.linalg.solve(K, np.eye(n))

    for _ in range(30):
        lam = np.exp(f) * cell_width
        # gradient: d log p(y|f)/df - K^{-1} f
        grad = counts - lam - K_inv @ f
        # Hessian: -diag(lam) - K^{-1}
        W = lam  # diagonal of -d^2 log p(y|f)/df^2
        H = -np.diag(W) - K_inv

        step = np.linalg.solve(-H, grad)
        f = f + step

        if np.max(np.abs(step)) < 1e-8:
            break

    # Log marginal approx: log p(y|f*) + log p(f*) - 0.5 log det(-H)
    log_lik = np.sum(counts * f - np.exp(f) * cell_width)
    log_prior = -0.5 * f @ K_inv @ f - np.sum(np.log(np.diag(L_prior))) - 0.5 * n * np.log(2 * np.pi)

    try:
        sign, logdet_negH = np.linalg.slogdet(-H)
        if sign <= 0:
            return 1e10
    except:
        return 1e10

    log_marg = log_lik + log_prior - 0.5 * logdet_negH + 0.5 * n * np.log(2 * np.pi)

    return -log_marg

# Optimize hyperparameters
# Initial: sigma ~ 1.0, ell ~ 2000 m
init_params = [np.log(1.0), np.log(2000.0)]
result = minimize(neg_log_marginal_laplace, init_params,
                  args=(grid_m, counts), method="Nelder-Mead",
                  options={"maxiter": 500, "xatol": 0.01, "fatol": 0.1})

sigma_gp = np.exp(result.x[0])
ell_gp = np.exp(result.x[1])
print(f"    GP hyperparameters: sigma = {sigma_gp:.3f}, ell = {ell_gp:.1f} m")

# Compute posterior at mode (Laplace)
K = build_prior_cov(grid_m, sigma_gp, ell_gp)
K_inv = np.linalg.solve(K, np.eye(N_GRID))
cell_width = SPACING_M

# Find posterior mode f*
f_star = np.zeros(N_GRID)
for _ in range(50):
    lam = np.exp(f_star) * cell_width
    grad = counts - lam - K_inv @ f_star
    W = lam
    H = -np.diag(W) - K_inv
    step = np.linalg.solve(-H, grad)
    f_star = f_star + step
    if np.max(np.abs(step)) < 1e-8:
        break

# Posterior covariance: Sigma_post = (-H)^{-1}
W_star = np.exp(f_star) * cell_width
H_star = -np.diag(W_star) - K_inv
Sigma_post = np.linalg.inv(-H_star)

# Posterior mean and variance of log-intensity
f_mean = f_star                            # E[log λ(s)]
f_var = np.diag(Sigma_post)                # Var[log λ(s)]

# Mean intensity: λ̄(s) = E[λ(s)] = exp(f_mean + f_var/2)  (log-normal)
lambda_bar = np.exp(f_mean + f_var / 2)
# Variance of intensity: Var[λ(s)] = (exp(f_var)-1)*exp(2*f_mean + f_var)
lambda_var = (np.exp(f_var) - 1) * np.exp(2 * f_mean + f_var)

print(f"    Mean intensity range: [{lambda_bar.min():.4f}, {lambda_bar.max():.4f}] ships/m")
print(f"    Total expected ships in domain: {np.sum(lambda_bar) * SPACING_M:.2f}")

# ──────────────────────────────────────────────────────────────────────
# 4. SENSOR DETECTION MODEL (Paper Eq. 14, Section V-B)
# ──────────────────────────────────────────────────────────────────────
print("\n[3] Setting up sensor detection model ...")
print(f"    ρ = {RHO}, σ_l = {SIGMA_L} km² ({SIGMA_L_M2:.0f} m²)")

# Paper Eq. 14: γ(s,a) = ρ exp(-(a-s)²/σ_l), σ_l = 0.9 km²
# Detection half-power range ≈ sqrt(σ_l * ln(2)) ≈ 790 m

def gamma_detect(s, a, rho=RHO, sigma_l=SIGMA_L_M2):
    """P(sensor at a detects target at s). Paper Eq. 14."""
    return rho * np.exp(-(a - s) ** 2 / sigma_l)

def pi_miss(s, sensor_locs, rho=RHO, sigma_l=SIGMA_L_M2):
    """P(all sensors fail to detect target at s). Paper Eq. 1."""
    p = 1.0
    for a in sensor_locs:
        p *= (1.0 - gamma_detect(s, a, rho, sigma_l))
    return p

def pi_miss_grid(grid, sensor_locs, rho=RHO, sigma_l=SIGMA_L_M2):
    """Vectorized miss probability on entire grid."""
    p = np.ones(len(grid))
    for a in sensor_locs:
        p *= (1.0 - gamma_detect(grid, a, rho, sigma_l))
    return p

# ──────────────────────────────────────────────────────────────────────
# 5. OBJECTIVE FUNCTION F(a) (Paper Eq. 11, Theorem 1)
# ──────────────────────────────────────────────────────────────────────
# F(a) = ∫λ̄(s)ds - ∫λ̄(s)π(s,a)ds   (submodular, monotone, non-negative)
# Discretized: F(a) = Σ λ̄_i Δs - Σ λ̄_i π(s_i,a) Δs
#            = Δs Σ λ̄_i (1 - π(s_i,a))

ds = SPACING_M  # integration step
total_lambda = np.sum(lambda_bar) * ds  # ∫λ̄(s)ds

def F_obj(sensor_locs):
    """Objective function F(a) from Eq. 11."""
    if len(sensor_locs) == 0:
        return 0.0
    pi = pi_miss_grid(grid_m, sensor_locs)
    return ds * np.sum(lambda_bar * (1.0 - pi))

def void_prob_approx(sensor_locs):
    """Void probability approximation e^{-E[Λ̃(a)]}. Paper Eq. 9."""
    if len(sensor_locs) == 0:
        return np.exp(-total_lambda)
    pi = pi_miss_grid(grid_m, sensor_locs)
    exponent = ds * np.sum(lambda_bar * pi)
    return np.exp(-exponent)

# ──────────────────────────────────────────────────────────────────────
# 6. GREEDY SENSOR PLACEMENT (Corollary 1)
# ──────────────────────────────────────────────────────────────────────
print("\n[4] Running greedy sensor placement (up to M=100) ...")

candidate_positions = grid_m.copy()  # all grid points are candidates

def greedy_placement(n_sensors, candidates, verbose=True):
    """Greedy submodular maximization of F(a)."""
    selected = []
    remaining = list(range(len(candidates)))

    for m in range(n_sensors):
        best_gain = -np.inf
        best_idx = -1

        # Current miss probability
        if len(selected) == 0:
            current_pi = np.ones(len(grid_m))
        else:
            current_pi = pi_miss_grid(grid_m, [candidates[j] for j in selected])

        for idx in remaining:
            a_new = candidates[idx]
            # Marginal gain = Δs Σ λ̄_i * current_pi_i * γ(s_i, a_new)
            gamma_new = gamma_detect(grid_m, a_new)
            gain = ds * np.sum(lambda_bar * current_pi * gamma_new)

            if gain > best_gain:
                best_gain = gain
                best_idx = idx

        selected.append(best_idx)
        remaining.remove(best_idx)

        if verbose and (m + 1) % 20 == 0:
            f_val = F_obj([candidates[j] for j in selected])
            print(f"      M={m+1:3d}: F = {f_val:.6f}, latest sensor at {candidates[best_idx]:.0f} m")

    return [candidates[j] for j in selected], selected

t0 = time.time()
greedy_locs, greedy_indices = greedy_placement(M_MAX_GREEDY, candidate_positions)
t_greedy = time.time() - t0
print(f"    Greedy placement of {M_MAX_GREEDY} sensors completed in {t_greedy:.1f} s")

# ──────────────────────────────────────────────────────────────────────
# 7. VOID PROBABILITY via MONTE CARLO (Paper Eq. 15)
# ──────────────────────────────────────────────────────────────────────
print("\n[5] Computing void probability via Monte Carlo ...")

# Sample from posterior: f ~ N(f_mean, Sigma_post)
# Then λ_j(s) = exp(f_j(s))
L_post = np.linalg.cholesky(Sigma_post + 1e-8 * np.eye(N_GRID))
f_samples = f_mean[None, :] + (np.random.randn(N_MC, N_GRID) @ L_post.T)
lambda_samples = np.exp(f_samples)  # (N_MC, N_GRID)

print(f"    Generated {N_MC} intensity function samples")

# Compute void probability for each number of sensors 0..M_MAX_GREEDY
void_prob_mc = np.zeros(M_MAX_GREEDY + 1)
void_prob_app = np.zeros(M_MAX_GREEDY + 1)
F_values = np.zeros(M_MAX_GREEDY + 1)
mu_u_arr = np.zeros(M_MAX_GREEDY + 1)
sigma2_u_arr = np.zeros(M_MAX_GREEDY + 1)

for m in range(M_MAX_GREEDY + 1):
    if m == 0:
        pi_grid = np.ones(N_GRID)
    else:
        pi_grid = pi_miss_grid(grid_m, greedy_locs[:m])

    # Void prob approximation: exp(-Σ λ̄_i π_i Δs)
    exponent_approx = ds * np.sum(lambda_bar * pi_grid)
    void_prob_app[m] = np.exp(-exponent_approx)

    # F(a)
    F_values[m] = ds * np.sum(lambda_bar * (1.0 - pi_grid))

    # Monte Carlo void probability: (1/W) Σ_j exp(-Σ_i λ_j(s_i) π(s_i,a) Δs)
    # lambda_samples shape: (N_MC, N_GRID), pi_grid shape: (N_GRID,)
    exponents_mc = ds * np.sum(lambda_samples * pi_grid[None, :], axis=1)  # (N_MC,)
    void_prob_mc[m] = np.mean(np.exp(-exponents_mc))

    # Mean and variance of Λ̃(a) = Σ λ(s_i) π(s_i,a) Δs
    mu_u_arr[m] = np.mean(exponents_mc)
    sigma2_u_arr[m] = np.var(exponents_mc)

    if m % 20 == 0:
        print(f"      M={m:3d}: VP_mc={void_prob_mc[m]:.6f}, VP_approx={void_prob_app[m]:.6f}")

# ──────────────────────────────────────────────────────────────────────
# 8. JENSEN GAP ANALYSIS (Paper Theorem 3, Eq. 13)
# ──────────────────────────────────────────────────────────────────────
print("\n[6] Jensen gap analysis ...")

jensen_gap = void_prob_mc - void_prob_app  # actual gap (should be >= 0)

def jensen_gap_upper_bound(mu_u, sigma2_u):
    """Upper bound of Jensen gap from Theorem 3, Eq. 13."""
    if mu_u < 1e-12:
        return 0.0
    return sigma2_u * (1.0 - np.exp(-mu_u) - mu_u * np.exp(-mu_u)) / (mu_u ** 2)

jgap_upper = np.array([jensen_gap_upper_bound(mu_u_arr[m], sigma2_u_arr[m])
                        for m in range(M_MAX_GREEDY + 1)])

max_gap = np.max(jensen_gap)
max_gap_ub = np.max(jgap_upper)
print(f"    Max Jensen gap (actual): {max_gap:.6f}")
print(f"    Max Jensen gap upper bound: {max_gap_ub:.6f}")

# ──────────────────────────────────────────────────────────────────────
# 9. GREEDY vs OPTIMAL COMPARISON (Paper Fig. 3, Table 2)
#    Brute-force for M = 2, 3, 4, 5 over a reduced candidate set
# ──────────────────────────────────────────────────────────────────────
print("\n[7] Comparing greedy vs optimal (brute-force) for M = 2..5 ...")

# Use a coarser candidate set for brute force to be tractable
N_CAND_BF = 30  # reduced candidates for brute force
bf_candidates = np.linspace(grid_m[0], grid_m[-1], N_CAND_BF)

# Greedy on same candidate set
greedy_bf_locs, _ = greedy_placement(M_SMALL, bf_candidates, verbose=False)

results_comparison = {}

for m in range(2, M_SMALL + 1):
    greedy_subset = greedy_bf_locs[:m]
    greedy_F = F_obj(greedy_subset)
    greedy_vpa = void_prob_approx(greedy_subset)

    # Brute force: try all C(N_CAND_BF, m) combinations
    best_F = -np.inf
    best_combo = None
    n_combos = 0

    for combo in combinations(range(N_CAND_BF), m):
        locs = [bf_candidates[j] for j in combo]
        f_val = F_obj(locs)
        n_combos += 1
        if f_val > best_F:
            best_F = f_val
            best_combo = locs

    opt_vpa = void_prob_approx(best_combo)

    results_comparison[m] = {
        "greedy_locs": greedy_subset,
        "greedy_F": greedy_F,
        "greedy_vpa": greedy_vpa,
        "optimal_locs": best_combo,
        "optimal_F": best_F,
        "optimal_vpa": opt_vpa,
        "n_combos": n_combos,
    }

    ratio = greedy_F / best_F if best_F > 0 else 0
    print(f"    M={m}: Greedy F={greedy_F:.6f}, Optimal F={best_F:.6f}, "
          f"ratio={ratio:.4f}, combos={n_combos}")

# ──────────────────────────────────────────────────────────────────────
# 10. FIGURES
# ──────────────────────────────────────────────────────────────────────
print("\n[8] Generating figures ...")

# Convert grid to latitude for display
grid_lat = LAT_MIN + grid_m / DEG_TO_M

# ─── Figure 1: Intensity estimation (like paper Fig. 1 middle/bottom) ───
fig1, axes1 = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Top: ship traffic histogram + mean intensity
ax = axes1[0]
ax.bar(grid_lat, counts, width=(LAT_MAX - LAT_MIN) / N_GRID * 0.8,
       color="steelblue", alpha=0.6, label="Ship count (histogram)")
ax2 = ax.twinx()
ax2.plot(grid_lat, lambda_bar * SPACING_M, "k-", linewidth=2, label="Mean intensity λ̄(s)")
ax.set_ylabel("Ship count")
ax2.set_ylabel("λ̄(s) × Δs")
ax.set_title("Estimated Intensity of Ship Arrival (Hampton Roads Segment A)")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

# Middle: posterior mean of log-intensity
ax = axes1[1]
ax.plot(grid_lat, f_mean, "k-", linewidth=2, label="Posterior mean log λ(s)")
ax.fill_between(grid_lat,
                f_mean - 1.96 * np.sqrt(f_var),
                f_mean + 1.96 * np.sqrt(f_var),
                alpha=0.3, color="blue", label="95% CI")
ax.set_ylabel("log λ(s)")
ax.set_title("Log-Gaussian Cox Process Posterior")
ax.legend()

# Bottom: intensity confidence interval
ax = axes1[2]
lambda_lower = np.exp(f_mean - 1.96 * np.sqrt(f_var))
lambda_upper = np.exp(f_mean + 1.96 * np.sqrt(f_var))
ax.plot(grid_lat, lambda_bar, "k-", linewidth=2, label="Mean λ̄(s)")
ax.plot(grid_lat, lambda_lower, "b--", linewidth=1, label="2.5% quantile")
ax.plot(grid_lat, lambda_upper, "b-.", linewidth=1, label="97.5% quantile")
ax.fill_between(grid_lat, lambda_lower, lambda_upper, alpha=0.15, color="blue")
ax.set_xlabel("Latitude")
ax.set_ylabel("Intensity λ(s)")
ax.set_title("Intensity Function with 95% Confidence Interval")
ax.legend()

fig1.tight_layout()
fig1.savefig("figure_1_intensity_estimation.png", dpi=150, bbox_inches="tight")
print("    Saved: figure_1_intensity_estimation.png")

# ─── Figure 2: Void probability, Jensen gap, mu/sigma (paper Fig. 2) ───
fig2, axes2 = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
m_range = np.arange(M_MAX_GREEDY + 1)

# Top: void probability and approximation
ax = axes2[0]
ax.plot(m_range, void_prob_mc, "r-", linewidth=2, label="Void probability (MC)")
ax.plot(m_range, void_prob_app, "b--", linewidth=2, label="Void prob. approximation")
ax.set_ylabel("Probability")
ax.set_title("Void Probability vs Number of Sensors (Greedy Placement)")
ax.legend()
ax.set_ylim(bottom=0)

# Middle: Jensen gap and upper bound
ax = axes2[1]
ax.plot(m_range, jensen_gap, "k-", linewidth=2, label="Jensen gap (actual)")
ax.plot(m_range, jgap_upper, "b:", linewidth=2, label="Jensen gap upper bound (Thm 3)")
ax.set_ylabel("Gap")
ax.set_title("Jensen Gap Analysis")
ax.legend()

# Bottom: mean and variance of undetected ships
ax = axes2[2]
ax.plot(m_range, mu_u_arr, "b:", linewidth=2, label="μ_u (mean undetected)")
ax_right = ax.twinx()
ax_right.plot(m_range, sigma2_u_arr, "k-", linewidth=2, label="σ²_u (variance)")
ax.set_xlabel("Number of sensors M")
ax.set_ylabel("μ_u", color="blue")
ax_right.set_ylabel("σ²_u", color="black")
ax.set_title("Mean and Variance of Number of Undetected Ships")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_right.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

fig2.tight_layout()
fig2.savefig("figure_2_void_probability.png", dpi=150, bbox_inches="tight")
print("    Saved: figure_2_void_probability.png")

# ─── Figure 3: Greedy vs Optimal sensor placement (paper Fig. 3) ───
fig3, axes3 = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

for idx, m in enumerate(range(2, M_SMALL + 1)):
    ax = axes3[idx]
    res = results_comparison[m]

    # Plot intensity as background
    ax.fill_between(grid_lat, 0, lambda_bar / np.max(lambda_bar) * 0.8,
                    alpha=0.2, color="gray", label="Intensity profile" if idx == 0 else "")

    # Greedy locations
    greedy_lats = [LAT_MIN + loc / DEG_TO_M for loc in res["greedy_locs"]]
    ax.plot(greedy_lats, [0.5] * m, "rx", markersize=12, markeredgewidth=2,
            label=f"Greedy (F={res['greedy_F']:.4f})")

    # Optimal locations
    opt_lats = [LAT_MIN + loc / DEG_TO_M for loc in res["optimal_locs"]]
    ax.plot(opt_lats, [0.3] * m, "b+", markersize=12, markeredgewidth=2,
            label=f"Optimal (F={res['optimal_F']:.4f})")

    ax.set_ylabel(f"M = {m}")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8)

axes3[-1].set_xlabel("Latitude")
axes3[0].set_title("Greedy (red ×) vs Optimal (blue +) Sensor Placement")

fig3.tight_layout()
fig3.savefig("figure_3_greedy_vs_optimal.png", dpi=150, bbox_inches="tight")
print("    Saved: figure_3_greedy_vs_optimal.png")

# ─── Figure 4: Summary dashboard ───
fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))

# (a) Detection coverage with M=5 greedy sensors
ax = axes4[0, 0]
sensor_5 = greedy_locs[:5]
pi_5 = pi_miss_grid(grid_m, sensor_5)
detect_prob = 1.0 - pi_5
ax.plot(grid_lat, detect_prob, "b-", linewidth=2, label="Detection prob.")
ax.fill_between(grid_lat, 0, detect_prob, alpha=0.2, color="blue")
sensor_5_lat = [LAT_MIN + s / DEG_TO_M for s in sensor_5]
for i, sl in enumerate(sensor_5_lat):
    ax.axvline(sl, color="red", linestyle="--", alpha=0.7,
               label="Sensor" if i == 0 else "")
ax.set_xlabel("Latitude")
ax.set_ylabel("Detection probability")
ax.set_title(f"Detection Coverage (M=5 sensors, greedy)")
ax.legend()
ax.set_ylim(0, 1.05)

# (b) F(a) as a function of M
ax = axes4[0, 1]
ax.plot(m_range, F_values, "g-", linewidth=2)
ax.axhline(total_lambda, color="gray", linestyle=":", label="∫λ̄(s)ds (upper bound)")
ax.set_xlabel("Number of sensors M")
ax.set_ylabel("F(a)")
ax.set_title("Objective Function F(a) vs M")
ax.legend()

# (c) Void probability zoomed
ax = axes4[1, 0]
ax.plot(m_range[:30], void_prob_mc[:30], "r-", linewidth=2, label="Void prob. (MC)")
ax.plot(m_range[:30], void_prob_app[:30], "b--", linewidth=2, label="Approximation")
ax.set_xlabel("Number of sensors M")
ax.set_ylabel("Probability")
ax.set_title("Void Probability (first 30 sensors)")
ax.legend()

# (d) Table: greedy vs optimal
ax = axes4[1, 1]
ax.axis("off")
table_data = [["M", "Greedy F", "Optimal F", "Ratio", "Greedy VP approx", "Optimal VP approx"]]
for m in range(2, M_SMALL + 1):
    res = results_comparison[m]
    ratio = res["greedy_F"] / res["optimal_F"] if res["optimal_F"] > 0 else 0
    table_data.append([
        str(m),
        f"{res['greedy_F']:.6f}",
        f"{res['optimal_F']:.6f}",
        f"{ratio:.4f}",
        f"{res['greedy_vpa']:.6f}",
        f"{res['optimal_vpa']:.6f}",
    ])

table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                 cellLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.0, 1.5)
ax.set_title("Greedy vs Optimal Comparison (Table 2)")

fig4.tight_layout()
fig4.savefig("figure_4_summary_dashboard.png", dpi=150, bbox_inches="tight")
print("    Saved: figure_4_summary_dashboard.png")

# ──────────────────────────────────────────────────────────────────────
# 11. FINAL SUMMARY
# ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)

print(f"\nData: {n_ships} unique vessels observed in Segment A (1 day)")
print(f"Domain: {domain_length_m:.0f} m, discretized into {N_GRID} cells ({SPACING_M} m)")
print(f"\nGP hyperparameters: σ = {sigma_gp:.3f}, ℓ = {ell_gp:.1f} m")
print(f"Sensor parameters: ρ = {RHO}, σ_l = {SIGMA_L} km² ({SIGMA_L_M2:.0f} m²)")

print(f"\nTotal expected intensity ∫λ̄(s)ds = {total_lambda:.4f}")

print(f"\nGreedy placement ({M_MAX_GREEDY} sensors): {t_greedy:.1f} s")
print(f"  F(a) at M=5:  {F_values[5]:.6f}")
print(f"  F(a) at M=20: {F_values[20]:.6f}")
print(f"  F(a) at M=100: {F_values[100]:.6f}")

print(f"\nVoid probability at M=0:   MC={void_prob_mc[0]:.6f}, Approx={void_prob_app[0]:.6f}")
print(f"Void probability at M=5:   MC={void_prob_mc[5]:.6f}, Approx={void_prob_app[5]:.6f}")
print(f"Void probability at M=20:  MC={void_prob_mc[20]:.6f}, Approx={void_prob_app[20]:.6f}")
print(f"Void probability at M=100: MC={void_prob_mc[100]:.6f}, Approx={void_prob_app[100]:.6f}")

print(f"\nJensen gap: max actual = {max_gap:.6f}, max upper bound = {max_gap_ub:.6f}")

print(f"\nGreedy vs Optimal (brute-force on {N_CAND_BF} candidates):")
for m in range(2, M_SMALL + 1):
    res = results_comparison[m]
    ratio = res["greedy_F"] / res["optimal_F"] if res["optimal_F"] > 0 else 0
    print(f"  M={m}: ratio = {ratio:.4f}")

print(f"\nFirst 5 greedy sensor positions (latitude):")
for i in range(5):
    lat = LAT_MIN + greedy_locs[i] / DEG_TO_M
    print(f"  Sensor {i+1}: {lat:.5f}° N  ({greedy_locs[i]:.0f} m from start)")

print("\nFigures saved:")
print("  figure_1_intensity_estimation.png  — LGCP posterior (Fig. 1)")
print("  figure_2_void_probability.png      — Void prob & Jensen gap (Fig. 2)")
print("  figure_3_greedy_vs_optimal.png     — Greedy vs optimal (Fig. 3)")
print("  figure_4_summary_dashboard.png     — Summary dashboard")
print("\nDone!")