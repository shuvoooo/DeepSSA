"""
Kim et al. 2023 — "Toward Optimal Placement of Spatial Sensors to Detect Poisson-Distributed Targets"
Reproduces Figs 1–3 using AIS ship traffic in Hampton Roads Channel, Virginia (2020).
"""

import time
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import gamma as gamma_fn
from scipy.special import kv as bessel_kv

#  domain & sensor parameters 
RHO = 0.95  # peak detection probability
SIGMA_L = 0.9  # sensor length scale (km²)
SIGMA_L_M2 = SIGMA_L * 1e6
SPACING_M = 50  # grid cell width (m)
M_MAX_GREEDY = 100
M_SMALL = 5  # brute-force comparison up to this many sensors
N_MC = 10_000
SEED = 42

# Hampton Roads Segment A (paper §V)
LAT_MIN, LAT_MAX = 36.91676, 37.08721
LON_CENTER = -76.08209
LON_HALF = 0.04
DEG_TO_M = 111_320.0

np.random.seed(SEED)


#  data 

def load_ais(path="AIS_HamptonRoads_2020.csv"):
    df = pd.read_csv(path)
    print(f"Total AIS records: {len(df)}")

    in_corridor = (
            df["LAT"].between(LAT_MIN, LAT_MAX) &
            df["LON"].between(LON_CENTER - LON_HALF, LON_CENTER + LON_HALF)
    )
    df = df[in_corridor].copy()
    print(f"Records in Segment A: {len(df)}")

    # one mean latitude per vessel = one arrival
    ship_lats = df.groupby("MMSI")["LAT"].mean().values
    print(f"Unique vessels: {len(ship_lats)}")
    return ship_lats


def build_grid(domain_m):
    n = int(np.round(domain_m / SPACING_M))
    grid = np.linspace(SPACING_M / 2, domain_m - SPACING_M / 2, n)
    print(f"Domain {domain_m:.0f} m  →  {n} grid cells at {SPACING_M} m spacing")
    return grid, n


def arrival_counts(ship_positions_m, grid_m, domain_m):
    edges = np.linspace(0, domain_m, len(grid_m) + 1)
    counts, _ = np.histogram(ship_positions_m, bins=edges)
    return counts


#  GP / LGCP posterior 

def matern_kernel(d, sigma, ell, nu=1.5):
    d = np.maximum(np.asarray(d, float), 1e-12)
    kappa = np.sqrt(2 * nu) / ell
    return sigma ** 2 * (2 ** (1 - nu) / gamma_fn(nu)) * (kappa * d) ** nu * bessel_kv(nu, kappa * d)


def prior_cov(grid, sigma, ell, nu=1.5):
    D = cdist(grid.reshape(-1, 1), grid.reshape(-1, 1))
    K = matern_kernel(D, sigma, ell, nu)
    np.fill_diagonal(K, sigma ** 2 + 1e-6)
    return K


def laplace_mode(K_inv, counts, n, max_iter=50):
    """Newton iterations to find the posterior mode f*."""
    f = np.zeros(n)
    for _ in range(max_iter):
        lam = np.exp(f) * SPACING_M
        grad = counts - lam - K_inv @ f
        H = -np.diag(lam) - K_inv
        step = np.linalg.solve(-H, grad)
        f += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return f, H


def neg_log_marginal(params, grid, counts):
    sigma, ell = np.exp(params)
    K = prior_cov(grid, sigma, ell)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10

    n = len(grid)
    K_inv = np.linalg.solve(K, np.eye(n))
    f, H = laplace_mode(K_inv, counts, n)

    lam = np.exp(f) * SPACING_M
    log_lik = np.sum(counts * f - lam)
    log_prior = -0.5 * f @ K_inv @ f - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(2 * np.pi)

    sign, logdet = np.linalg.slogdet(-H)
    if sign <= 0:
        return 1e10

    return -(log_lik + log_prior - 0.5 * logdet + 0.5 * n * np.log(2 * np.pi))


def fit_lgcp(grid_m, counts):
    print("Fitting LGCP via Laplace approximation ...")
    res = minimize(neg_log_marginal, [np.log(1.0), np.log(2000.0)],
                   args=(grid_m, counts), method="Nelder-Mead",
                   options={"maxiter": 500, "xatol": 0.01, "fatol": 0.1})

    sigma_gp, ell_gp = np.exp(res.x)
    print(f"GP hyperparameters: σ={sigma_gp:.3f}, ℓ={ell_gp:.1f} m")

    K = prior_cov(grid_m, sigma_gp, ell_gp)
    K_inv = np.linalg.solve(K, np.eye(len(grid_m)))
    f_star, H_star = laplace_mode(K_inv, counts, len(grid_m))
    Sigma_post = np.linalg.inv(-H_star)

    f_mean = f_star
    f_var = np.diag(Sigma_post)
    lambda_bar = np.exp(f_mean + f_var / 2)

    print(f"Intensity range: [{lambda_bar.min():.4f}, {lambda_bar.max():.4f}] ships/m")
    print(f"Expected ships in domain: {np.sum(lambda_bar) * SPACING_M:.2f}")
    return f_mean, f_var, lambda_bar, Sigma_post


#  detection model 

def gamma_detect(s, a):
    """P(sensor at a detects target at s) — paper Eq. 14."""
    return RHO * np.exp(-(a - s) ** 2 / SIGMA_L_M2)


def pi_miss(grid, sensor_locs):
    """P(all sensors miss target at each grid point)."""
    p = np.ones(len(grid))
    for a in sensor_locs:
        p *= 1.0 - gamma_detect(grid, a)
    return p


def F_obj(grid, lambda_bar, sensor_locs):
    """Detection objective F(a) — paper Eq. 11."""
    if not sensor_locs:
        return 0.0
    return SPACING_M * np.sum(lambda_bar * (1.0 - pi_miss(grid, sensor_locs)))


def void_prob_approx(grid, lambda_bar, sensor_locs):
    """Void probability approximation exp(-E[Λ̃(a)]) — paper Eq. 9."""
    miss = pi_miss(grid, sensor_locs) if sensor_locs else np.ones(len(grid))
    return np.exp(-SPACING_M * np.sum(lambda_bar * miss))


#  greedy placement 

def greedy_placement(grid_m, lambda_bar, candidates, n_sensors, verbose=True):
    selected = []
    remaining = list(range(len(candidates)))
    current_miss = np.ones(len(grid_m))

    for m in range(n_sensors):
        gains = [
            SPACING_M * np.sum(lambda_bar * current_miss * gamma_detect(grid_m, candidates[i]))
            for i in remaining
        ]
        best = remaining[int(np.argmax(gains))]
        selected.append(best)
        remaining.remove(best)
        current_miss *= 1.0 - gamma_detect(grid_m, candidates[best])

        if verbose and (m + 1) % 20 == 0:
            f_val = F_obj(grid_m, lambda_bar, [candidates[j] for j in selected])
            print(f"  M={m + 1:3d}: F={f_val:.6f}, latest sensor at {candidates[best]:.0f} m")

    locs = [candidates[j] for j in selected]
    return locs, selected


#  void probability & Jensen gap sweep 

def compute_void_sweep(grid_m, lambda_bar, Sigma_post, f_mean, greedy_locs):
    print(f"Computing void probability sweep (MC n={N_MC}) ...")
    L = np.linalg.cholesky(Sigma_post + 1e-8 * np.eye(len(grid_m)))
    f_samples = f_mean + (np.random.randn(N_MC, len(grid_m)) @ L.T)
    lambda_samples = np.exp(f_samples)

    M = len(greedy_locs)
    vp_mc = np.zeros(M + 1)
    vp_app = np.zeros(M + 1)
    F_vals = np.zeros(M + 1)
    mu_u = np.zeros(M + 1)
    sigma2_u = np.zeros(M + 1)

    for m in range(M + 1):
        miss = pi_miss(grid_m, greedy_locs[:m]) if m > 0 else np.ones(len(grid_m))
        vp_app[m] = np.exp(-SPACING_M * np.sum(lambda_bar * miss))
        F_vals[m] = SPACING_M * np.sum(lambda_bar * (1.0 - miss))

        exponents = SPACING_M * (lambda_samples * miss).sum(axis=1)
        vp_mc[m] = np.mean(np.exp(-exponents))
        mu_u[m] = exponents.mean()
        sigma2_u[m] = exponents.var()

        if m % 20 == 0:
            print(f"  M={m:3d}: VP_mc={vp_mc[m]:.6f}, VP_approx={vp_app[m]:.6f}")

    return vp_mc, vp_app, F_vals, mu_u, sigma2_u


def jensen_gap_bound(mu, sigma2):
    if mu < 1e-12:
        return 0.0
    return sigma2 * (1.0 - np.exp(-mu) - mu * np.exp(-mu)) / mu ** 2


#  greedy vs optimal comparison 

def compare_greedy_optimal(grid_m, lambda_bar, n_candidates=30):
    print(f"Comparing greedy vs optimal (brute-force, {n_candidates} candidates) ...")
    candidates = np.linspace(grid_m[0], grid_m[-1], n_candidates)
    greedy_locs, _ = greedy_placement(grid_m, lambda_bar, candidates, M_SMALL, verbose=False)

    results = {}
    for m in range(2, M_SMALL + 1):
        g_locs = greedy_locs[:m]
        g_F = F_obj(grid_m, lambda_bar, g_locs)

        best_F, best_combo = -np.inf, None
        for combo in combinations(range(n_candidates), m):
            locs = [candidates[j] for j in combo]
            f = F_obj(grid_m, lambda_bar, locs)
            if f > best_F:
                best_F, best_combo = f, locs

        ratio = g_F / best_F if best_F > 0 else 0
        print(f"  M={m}: greedy F={g_F:.6f}, optimal F={best_F:.6f}, ratio={ratio:.4f}")
        results[m] = {
            "greedy_locs": g_locs, "greedy_F": g_F,
            "greedy_vpa": void_prob_approx(grid_m, lambda_bar, g_locs),
            "optimal_locs": best_combo, "optimal_F": best_F,
            "optimal_vpa": void_prob_approx(grid_m, lambda_bar, best_combo),
        }
    return results


#  figures 

def plot_intensity(grid_lat, counts, f_mean, f_var, lambda_bar):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    ax = axes[0]
    ax.bar(grid_lat, counts, width=(LAT_MAX - LAT_MIN) / len(grid_lat) * 0.8,
           color="steelblue", alpha=0.6, label="Histogram data of Ship data")
    ax2 = ax.twinx()
    ax2.plot(grid_lat, lambda_bar * SPACING_M, "k-", lw=2, label="Quantile (Mean)")
    ax.set_ylabel("Number of ship arrivals")
    ax2.set_ylabel("λ̄(s) × Δs")
    ax.set_title("Estimated Intensity of Ship Arrival (Hampton Roads Segment A)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right")

    ax = axes[1]
    ax.plot(grid_lat, f_mean, "k-", lw=2, label="Posterior mean log λ(s)")
    ax.fill_between(grid_lat, f_mean - 1.96 * np.sqrt(f_var),
                    f_mean + 1.96 * np.sqrt(f_var), alpha=0.3, color="blue", label="95% CI")
    ax.set_ylabel("log λ(s)")
    ax.set_title("Log-Gaussian Cox Process Posterior")
    ax.legend()

    ax = axes[2]
    lo = np.exp(f_mean - 1.96 * np.sqrt(f_var))
    hi = np.exp(f_mean + 1.96 * np.sqrt(f_var))
    ax.plot(grid_lat, lambda_bar, "k-", lw=2, label="Mean λ̄(s)")
    ax.plot(grid_lat, lo, "b--", lw=1, label="2.5% quantile")
    ax.plot(grid_lat, hi, "b-.", lw=1, label="97.5% quantile")
    ax.fill_between(grid_lat, lo, hi, alpha=0.15, color="blue")
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Intensity λ(s)")
    ax.set_title("Intensity Function with 95% Confidence Interval")
    ax.legend()

    fig.tight_layout()
    fig.savefig("kim2023/kim2023_figure_1_intensity_estimation.png", dpi=150, bbox_inches="tight")
    print("Saved: kim2023/kim2023_figure_1_intensity_estimation.png")


def plot_void_probability(vp_mc, vp_app, jensen_gap, jgap_ub, mu_u, sigma2_u):
    m_range = np.arange(len(vp_mc))
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(m_range, vp_mc, "r-", lw=2, label="Void probability (MC)")
    axes[0].plot(m_range, vp_app, "b--", lw=2, label="Void prob. approximation")
    axes[0].set_ylabel("Probability")
    axes[0].set_title("Void Probability vs Number of Sensors (Greedy Placement)")
    axes[0].legend()
    axes[0].set_ylim(bottom=0)

    axes[1].plot(m_range, jensen_gap, "k-", lw=2, label="Jensen gap (actual)")
    axes[1].plot(m_range, jgap_ub, "b:", lw=2, label="Jensen gap upper bound (Thm 3)")
    axes[1].set_ylabel("Gap")
    axes[1].set_title("Jensen Gap Analysis")
    axes[1].legend()

    ax = axes[2]
    ax.plot(m_range, mu_u, "b:", lw=2, label="μ_u (mean undetected)")
    ax2 = ax.twinx()
    ax2.plot(m_range, sigma2_u, "k-", lw=2, label="σ²_u (variance)")
    ax.set_xlabel("Number of sensors M")
    ax.set_ylabel("μ_u", color="blue")
    ax2.set_ylabel("σ²_u", color="black")
    ax.set_title("Mean and Variance of Number of Undetected Ships")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right")

    fig.tight_layout()
    fig.savefig("kim2023/kim2023_figure_2_void_probability.png", dpi=150, bbox_inches="tight")
    print("Saved: kim2023/kim2023_figure_2_void_probability.png")


def plot_greedy_vs_optimal(grid_lat, lambda_bar, comparison):
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    for idx, m in enumerate(range(2, M_SMALL + 1)):
        ax = axes[idx]
        res = comparison[m]

        ax.fill_between(grid_lat, 0, lambda_bar / lambda_bar.max() * 0.8,
                        alpha=0.2, color="gray", label="Intensity profile" if idx == 0 else "")

        g_lats = [LAT_MIN + loc / DEG_TO_M for loc in res["greedy_locs"]]
        ax.plot(g_lats, [0.5] * m, "rx", ms=12, mew=2, label=f"Greedy (F={res['greedy_F']:.4f})")

        o_lats = [LAT_MIN + loc / DEG_TO_M for loc in res["optimal_locs"]]
        ax.plot(o_lats, [0.3] * m, "b+", ms=12, mew=2, label=f"Optimal (F={res['optimal_F']:.4f})")

        ax.set_ylabel(f"M = {m}")
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Latitude")
    axes[0].set_title("Greedy (red ×) vs Optimal (blue +) Sensor Placement")
    fig.tight_layout()
    fig.savefig("kim2023/kim2023_figure_3_greedy_vs_optimal.png", dpi=150, bbox_inches="tight")
    print("Saved: kim2023/kim2023_figure_3_greedy_vs_optimal.png")


#  main 

def main():
    print(f"\nLoading AIS data ...")
    ship_lats = load_ais()

    domain_m = (LAT_MAX - LAT_MIN) * DEG_TO_M
    grid_m, N_GRID = build_grid(domain_m)
    grid_lat = LAT_MIN + grid_m / DEG_TO_M

    ship_pos_m = (ship_lats - LAT_MIN) * DEG_TO_M
    counts = arrival_counts(ship_pos_m, grid_m, domain_m)

    f_mean, f_var, lambda_bar, Sigma_post = fit_lgcp(grid_m, counts)

    print(f"\nRunning greedy placement (M={M_MAX_GREEDY}) ...")
    t0 = time.time()
    greedy_locs, _ = greedy_placement(grid_m, lambda_bar, grid_m.copy(), M_MAX_GREEDY)
    print(f"Greedy done in {time.time() - t0:.1f} s")

    vp_mc, vp_app, F_vals, mu_u, sigma2_u = compute_void_sweep(
        grid_m, lambda_bar, Sigma_post, f_mean, greedy_locs
    )

    jensen_gap = vp_mc - vp_app
    jgap_ub = np.array([jensen_gap_bound(mu_u[m], sigma2_u[m]) for m in range(M_MAX_GREEDY + 1)])
    print(f"Max Jensen gap: actual={jensen_gap.max():.6f}, upper bound={jgap_ub.max():.6f}")

    comparison = compare_greedy_optimal(grid_m, lambda_bar)

    print("\nGenerating figures ...")
    plot_intensity(grid_lat, counts, f_mean, f_var, lambda_bar)
    plot_void_probability(vp_mc, vp_app, jensen_gap, jgap_ub, mu_u, sigma2_u)
    plot_greedy_vs_optimal(grid_lat, lambda_bar, comparison)


if __name__ == "__main__":
    main()
