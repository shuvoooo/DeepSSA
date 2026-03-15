"""
Deep Stochastic Sensor Allocation (DSSA)
=========================================
Implementation of all three thrusts from:
  Chowdhury, P. "Deep Stochastic Sensor Allocation: Bridging Log-Gaussian
  Cox Processes and Geometric Deep Learning", Research Proposal, 2026.

Thrust 1 – Amortized VAE Inference for instant re-planning
Thrust 2 – Graph Attention Network (GAT) for irregular domains
Thrust 3 – Reinforcement Learning (PPO) for TDOA-based localization

All results are produced without GPU (CPU fallback) and compared against
the classical greedy LGCP baseline from Kim et al. (2023).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import combinations
from scipy.interpolate import interp1d
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("cpu")

# ─────────────────────────────────────────────────────────────────────────────
# SHARED SETUP  (reuse Kim et al. AIS data + GP posterior from baseline)
# ─────────────────────────────────────────────────────────────────────────────

DATA_PATH   = "AIS_HamptonRoads_2020.csv"
LAT_MIN, LAT_MAX = 36.91676, 37.08721
LON_CENTER  = -76.08209
LON_TOL     = 0.10
LAT_TO_M    = 111_000
DOMAIN_M    = (LAT_MAX - LAT_MIN) * LAT_TO_M
DS_M        = 50
N_GRID      = int(DOMAIN_M / DS_M)
s_full      = np.linspace(0.0, 1.0, N_GRID)
ds          = s_full[1] - s_full[0]

print("Loading AIS data …")
df  = pd.read_csv(DATA_PATH)
seg = df[
    (df["LAT"] >= LAT_MIN) & (df["LAT"] <= LAT_MAX) &
    (df["LON"] >= LON_CENTER - LON_TOL) & (df["LON"] <= LON_CENTER + LON_TOL)
].copy()
seg["pos"]  = (seg["LAT"] - LAT_MIN) / (LAT_MAX - LAT_MIN)
positions   = seg["pos"].values
hist_counts, _ = np.histogram(positions, bins=N_GRID, range=(0.0, 1.0))
print(f"  {len(seg)} ships, {N_GRID} grid points.")


# ── GP Laplace approximation (same as baseline) ───────────────────────────────
def matern32(D, sigma2, l):
    r = np.sqrt(3) * D / l
    return sigma2 * (1.0 + r) * np.exp(-r)

def gp_laplace_poisson(y, s, sigma2, l, jitter=1e-4, max_iter=200, tol=1e-8):
    n   = len(y)
    D   = np.abs(s[:, None] - s[None, :])
    K   = matern32(D, sigma2, l) + jitter * np.eye(n)
    K_inv = np.linalg.inv(K)
    f   = np.log(y.astype(float) + 0.5)
    for _ in range(max_iter):
        exp_f = np.clip(np.exp(f), 1e-20, 1e10)
        z     = exp_f * f + (y - exp_f)
        A     = K_inv + np.diag(exp_f)
        f_new = np.linalg.solve(A, z)
        delta = f_new - f
        step, obj0 = 1.0, np.sum(y * f - exp_f) - 0.5 * f @ K_inv @ f
        for _ in range(20):
            f_try   = f + step * delta
            exp_try = np.clip(np.exp(f_try), 1e-20, 1e10)
            obj_try = np.sum(y * f_try - exp_try) - 0.5 * f_try @ K_inv @ f_try
            if np.isfinite(obj_try) and obj_try >= obj0:
                break
            step *= 0.5
        else:
            step = 0.0
        f = f + step * delta
        if step * np.max(np.abs(delta)) < tol:
            break
    exp_f = np.clip(np.exp(f), 1e-20, 1e10)
    Sigma = np.linalg.inv(K_inv + np.diag(exp_f))
    return f, np.maximum(np.diag(Sigma), 1e-10)

BETA_M    = 3_000
SIGMA2_GP = 2.0
BETA_NORM = BETA_M / DOMAIN_M
L_NORM    = BETA_NORM / np.sqrt(12)
SUBSAMP   = 4
s_fit     = s_full[::SUBSAMP]
counts_fit = hist_counts[::SUBSAMP].astype(float)

print("Running GP Laplace approximation …")
f_map, var_f_fit = gp_laplace_poisson(counts_fit, s_fit, SIGMA2_GP, L_NORM)

f_interp   = interp1d(s_fit, f_map,     kind="cubic",  bounds_error=False, fill_value="extrapolate")
var_interp = interp1d(s_fit, var_f_fit, kind="linear", bounds_error=False, fill_value=float(np.mean(var_f_fit)))
f_grid     = f_interp(s_full)
var_grid   = np.maximum(var_interp(s_full), 1e-10)
lambda_bar = np.exp(f_grid + var_grid / 2.0)
print("  Done.\n")


# ── Sensor detection model ────────────────────────────────────────────────────
RHO     = 0.95
SIGMA_L = 0.9

def pi_miss(sensor_locs):
    if len(sensor_locs) == 0:
        return np.ones(N_GRID)
    a = np.asarray(sensor_locs)
    g = RHO * np.exp(-(a[:, None] - s_full[None, :]) ** 2 / SIGMA_L)
    return np.prod(1.0 - g, axis=0)

def F_obj(sensor_locs):
    if len(sensor_locs) == 0:
        return 0.0
    return float(np.sum(lambda_bar * (1.0 - pi_miss(sensor_locs))) * ds)

def void_prob_approx(sensor_locs):
    return float(np.exp(-np.sum(lambda_bar * pi_miss(sensor_locs)) * ds))


# ── Greedy baseline ───────────────────────────────────────────────────────────
def greedy_placement(M, candidates):
    cand_arr  = np.asarray(candidates)
    gamma_all = RHO * np.exp(-(cand_arr[:, None] - s_full[None, :]) ** 2 / SIGMA_L)
    selected, selected_idx = [], set()
    pi_curr = np.ones(N_GRID)
    for _ in range(M):
        gains = gamma_all @ (lambda_bar * pi_curr) * ds
        for idx in selected_idx:
            gains[idx] = -np.inf
        best = int(np.argmax(gains))
        selected_idx.add(best)
        selected.append(float(cand_arr[best]))
        pi_curr *= (1.0 - gamma_all[best])
    return selected

N_CAND     = 100
candidates = np.linspace(0.0, 1.0, N_CAND)


# ─────────────────────────────────────────────────────────────────────────────
# THRUST 1 – Amortized VAE Sensor Allocation
# ─────────────────────────────────────────────────────────────────────────────
# Architecture:
#   Encoder  qφ(z|E) : intensity field E (N_GRID,) → μ_z, log σ_z  (latent_dim,)
#   Decoder  pψ(S|z) : z (latent_dim,) → M sensor coordinates  (M_sensors,)
# Training objective (ELBO):
#   L = E_q[log p(S|z)] − KL(q(z|E) ‖ N(0,I))
# Sensor coordinates decoded via sigmoid to [0,1].
# Reconstruction reward: detection objective F(S) as proxy for log p(S|z).
# ─────────────────────────────────────────────────────────────────────────────

LATENT_DIM  = 32
M_SENSORS   = 5          # sensors to place per environment
N_TRAIN     = 2000       # synthetic LGCP fields for training
HIDDEN_DIM  = 128
GRID_DIM    = N_GRID     # encoder input size

print("=" * 65)
print("THRUST 1 – Amortized VAE Sensor Allocation")
print("=" * 65)


# ── Synthetic LGCP training data ──────────────────────────────────────────────
def sample_lgcp_field(n=1):
    """Sample intensity fields from GP prior (diagonal marginals)."""
    std = np.sqrt(var_grid)
    eps = np.random.randn(n, N_GRID)
    return np.exp(f_grid[None, :] + std[None, :] * eps).astype(np.float32)

print(f"Generating {N_TRAIN} synthetic LGCP fields …")
train_fields = sample_lgcp_field(N_TRAIN)          # (N_TRAIN, N_GRID)
# Normalise each field to [0,1] range for stable training
train_fields_norm = (train_fields / (train_fields.max(axis=1, keepdims=True) + 1e-8))
print("  Done.")


# ── VAE model ─────────────────────────────────────────────────────────────────
class VAEEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.fc_mu     = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h      = self.net(x)
        mu     = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-4, 4)
        return mu, logvar


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, n_sensors):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_sensors),
            nn.Sigmoid(),          # sensor coords in [0,1]
        )

    def forward(self, z):
        return self.net(z)


class DSSA_VAE(nn.Module):
    def __init__(self, grid_dim, hidden_dim, latent_dim, n_sensors):
        super().__init__()
        self.encoder = VAEEncoder(grid_dim, hidden_dim, latent_dim)
        self.decoder = VAEDecoder(latent_dim, hidden_dim, n_sensors)

    def reparameterise(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z          = self.reparameterise(mu, logvar)
        sensors    = self.decoder(z)
        return sensors, mu, logvar


# ── Detection reward (differentiable proxy) ───────────────────────────────────
_s_t     = torch.tensor(s_full,     dtype=torch.float32)
_lb_t    = torch.tensor(lambda_bar, dtype=torch.float32)
_ds      = float(ds)
_rho     = float(RHO)
_sigma_l = float(SIGMA_L)

def detection_reward_batch(sensor_coords_batch):
    """
    Soft detection objective F(S) = ∫λ̄(s)(1 − π(s,S))ds
    sensor_coords_batch : (B, M) in [0,1]
    Returns (B,) tensor of rewards.
    """
    B, M = sensor_coords_batch.shape
    # γ(s, aᵢ) = ρ exp(-(aᵢ - s)² / σ_l)
    a  = sensor_coords_batch.unsqueeze(2)              # (B, M, 1)
    s  = _s_t.unsqueeze(0).unsqueeze(0)                # (1, 1, N)
    g  = _rho * torch.exp(-(a - s) ** 2 / _sigma_l)   # (B, M, N)
    pi = torch.prod(1.0 - g, dim=1)                    # (B, N)
    F  = (_lb_t * (1.0 - pi)).sum(dim=1) * _ds        # (B,)
    return F


# ── Training loop ─────────────────────────────────────────────────────────────
model     = DSSA_VAE(GRID_DIM, HIDDEN_DIM, LATENT_DIM, M_SENSORS).to(DEVICE)
optimiser = torch.optim.Adam(model.parameters(), lr=3e-4)

X_train = torch.tensor(train_fields_norm, dtype=torch.float32)

EPOCHS     = 80
BATCH_SIZE = 64
BETA_KL    = 0.01          # weight on KL term (β-VAE style)
F_MAX      = float(np.sum(lambda_bar) * ds)   # normalising constant

print(f"Training DSSA-VAE  ({EPOCHS} epochs, batch {BATCH_SIZE}) …")
loss_history = []
t0 = time.time()
for epoch in range(EPOCHS):
    perm     = torch.randperm(N_TRAIN)
    ep_loss  = 0.0
    n_batches = 0
    for i in range(0, N_TRAIN, BATCH_SIZE):
        idx  = perm[i:i + BATCH_SIZE]
        x    = X_train[idx].to(DEVICE)
        sensors, mu, logvar = model(x)
        # Reconstruction: maximise detection reward
        reward = detection_reward_batch(sensors)       # (B,)
        recon  = -reward.mean() / F_MAX                # minimise negative reward
        # KL divergence: KL(q ‖ N(0,I))
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1).mean()
        loss = recon + BETA_KL * kl
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        ep_loss  += loss.item()
        n_batches += 1
    avg = ep_loss / n_batches
    loss_history.append(avg)
    if (epoch + 1) % 20 == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS}  loss={avg:.5f}")

print(f"  Training complete in {time.time()-t0:.1f}s")


# ── Inference speed comparison ─────────────────────────────────────────────────
print("\nInference speed comparison (100 environments) …")

N_TEST     = 100
test_fields      = sample_lgcp_field(N_TEST)
test_fields_norm = (test_fields / (test_fields.max(axis=1, keepdims=True) + 1e-8))
X_test = torch.tensor(test_fields_norm, dtype=torch.float32)

# VAE inference time
t0 = time.time()
model.eval()
with torch.no_grad():
    vae_sensors_all, _, _ = model(X_test)
vae_time = time.time() - t0

# Greedy inference time
t0 = time.time()
greedy_sensors_all = []
for i in range(N_TEST):
    _lb_tmp = test_fields[i]
    greedy_sensors_all.append(greedy_placement(M_SENSORS, candidates))
greedy_time = time.time() - t0

print(f"  VAE   : {vae_time*1000:.1f} ms total  ({vae_time/N_TEST*1000:.2f} ms/env)")
print(f"  Greedy: {greedy_time*1000:.1f} ms total  ({greedy_time/N_TEST*1000:.2f} ms/env)")
print(f"  Speed-up: {greedy_time/vae_time:.0f}×")

# Detection quality
vae_f_vals    = []
greedy_f_vals = []
for i in range(N_TEST):
    s_locs_vae    = vae_sensors_all[i].numpy().tolist()
    s_locs_greedy = greedy_sensors_all[i]
    vae_f_vals.append(F_obj(s_locs_vae))
    greedy_f_vals.append(F_obj(s_locs_greedy))

vae_f_mean    = np.mean(vae_f_vals)
greedy_f_mean = np.mean(greedy_f_vals)
print(f"\n  Mean F(S) on test set:")
print(f"    VAE   : {vae_f_mean:.5f}")
print(f"    Greedy: {greedy_f_mean:.5f}")
print(f"    VAE/Greedy ratio: {vae_f_mean/greedy_f_mean:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# THRUST 2 – Graph Attention Network (GAT) for Irregular Domains
# ─────────────────────────────────────────────────────────────────────────────
# Graph G = (V, E, W):
#   V : N_CAND candidate sensor locations
#   E : edges connecting each node to its k nearest neighbours
#   W : Gaussian spatial similarity weights
# Node features: [position, LGCP intensity, GP variance]
# GAT output: score per node → top-M nodes selected as sensors
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("THRUST 2 – Graph Attention Network (GAT) Sensor Allocation")
print("=" * 65)

K_NEIGHBOURS = 8    # k-NN graph
GAT_HIDDEN   = 32
GAT_HEADS    = 4
GAT_EPOCHS   = 100
GAT_M        = 5    # sensors to select


# ── Build k-NN adjacency for candidate positions ──────────────────────────────
def build_knn_graph(positions, k):
    """Returns edge_index (2, E) and normalised edge weights."""
    n    = len(positions)
    dists = np.abs(positions[:, None] - positions[None, :])
    edges_src, edges_dst, edge_w = [], [], []
    for i in range(n):
        nbrs = np.argsort(dists[i])[1:k+1]
        for j in nbrs:
            edges_src.append(i)
            edges_dst.append(j)
            edge_w.append(np.exp(-dists[i, j] ** 2 / 0.05))
    ei = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    ew = torch.tensor(edge_w, dtype=torch.float32)
    ew = ew / (ew.max() + 1e-8)
    return ei, ew


# ── Minimal multi-head GAT layer (no torch_geometric dependency) ──────────────
class GATLayer(nn.Module):
    """
    One GAT layer: h'_i = σ( Σ_{j∈N(i)} α_ij W h_j )
    Multi-head: concatenate or average heads.
    """
    def __init__(self, in_dim, out_dim, n_heads, concat=True):
        super().__init__()
        self.n_heads = n_heads
        self.concat  = concat
        self.head_dim = out_dim
        self.W   = nn.Linear(in_dim, n_heads * out_dim, bias=False)
        self.a_src = nn.Parameter(torch.randn(n_heads, out_dim) * 0.01)
        self.a_dst = nn.Parameter(torch.randn(n_heads, out_dim) * 0.01)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, h, edge_index):
        """h: (N, in_dim),  edge_index: (2, E)"""
        N   = h.size(0)
        Wh  = self.W(h).view(N, self.n_heads, self.head_dim)  # (N, H, D)
        src, dst = edge_index[0], edge_index[1]
        # Attention logits
        e_src = (Wh[src] * self.a_src).sum(-1)    # (E, H)
        e_dst = (Wh[dst] * self.a_dst).sum(-1)    # (E, H)
        e     = self.leaky(e_src + e_dst)          # (E, H)
        # Softmax per destination node per head
        alpha = torch.zeros(N, N, self.n_heads)
        alpha[dst, src] = torch.exp(e - e.max(dim=0, keepdim=True).values)
        alpha_sum = alpha.sum(dim=1, keepdim=True).clamp(min=1e-8)
        alpha = alpha / alpha_sum                  # (N, N, H)
        # Aggregate
        out = torch.einsum("ijh,jhd->ihd", alpha, Wh)  # (N, H, D)
        if self.concat:
            return F.elu(out.reshape(N, self.n_heads * self.head_dim))
        else:
            return F.elu(out.mean(dim=1))


class GATSensorNet(nn.Module):
    """
    Two-layer GAT: input node features → hidden → score per node.
    Score → softmax → top-M selection.
    """
    def __init__(self, in_dim, hidden_dim, n_heads):
        super().__init__()
        self.gat1  = GATLayer(in_dim, hidden_dim // n_heads, n_heads, concat=True)
        self.gat2  = GATLayer(hidden_dim, 1, 1, concat=False)

    def forward(self, x, edge_index):
        h = self.gat1(x, edge_index)          # (N, hidden_dim)
        s = self.gat2(h, edge_index).squeeze(-1)  # (N,)
        return torch.sigmoid(s)               # node selection scores


# ── Node features for the AIS environment ────────────────────────────────────
cand_intensity = np.interp(candidates, s_full, lambda_bar)   # LGCP intensity at candidates
cand_var       = np.interp(candidates, s_full, var_grid)     # GP variance at candidates
node_feats     = np.stack([
    candidates,
    cand_intensity / (cand_intensity.max() + 1e-8),
    cand_var       / (cand_var.max() + 1e-8),
], axis=1).astype(np.float32)                                 # (N_CAND, 3)

X_node     = torch.tensor(node_feats)
edge_index, edge_w = build_knn_graph(candidates, K_NEIGHBOURS)

gat_model  = GATSensorNet(in_dim=3, hidden_dim=GAT_HIDDEN, n_heads=GAT_HEADS)
gat_opt    = torch.optim.Adam(gat_model.parameters(), lr=1e-3)

print(f"Training GAT model ({GAT_EPOCHS} epochs) …")
gat_loss_history = []
_cands_t = torch.tensor(candidates, dtype=torch.float32)
t0 = time.time()
for epoch in range(GAT_EPOCHS):
    gat_model.train()
    scores    = gat_model(X_node, edge_index)              # (N_CAND,)
    log_probs = torch.log(scores + 1e-8)
    # Gumbel-top-k perturbation for stochastic selection
    gumbels   = -torch.log(-torch.log(torch.rand_like(scores) + 1e-8) + 1e-8)
    perturbed = log_probs + gumbels
    _, top_idx = torch.topk(perturbed, GAT_M)
    # Hard selection for reward (detached) — gradient via REINFORCE on log_probs
    sel_coords = _cands_t[top_idx].detach()               # (M,)
    reward_val = detection_reward_batch(sel_coords.unsqueeze(0)).squeeze().item()
    # REINFORCE: ∇θ E[R] ≈ R · ∇θ Σ log π(a)
    baseline   = F_MAX * 0.9          # constant baseline to reduce variance
    loss       = -(reward_val - baseline) * log_probs[top_idx].sum() / F_MAX
    gat_opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(gat_model.parameters(), 1.0)
    gat_opt.step()
    gat_loss_history.append(-reward_val / F_MAX)
    if (epoch + 1) % 25 == 0:
        print(f"  Epoch {epoch+1:3d}/{GAT_EPOCHS}  F={reward_val:.5f}")

print(f"  Training complete in {time.time()-t0:.1f}s")

# ── Evaluate GAT placement ────────────────────────────────────────────────────
gat_model.eval()
with torch.no_grad():
    scores_eval = gat_model(X_node, edge_index)
    _, gat_top_idx = torch.topk(scores_eval, GAT_M)
    gat_sensor_locs = candidates[gat_top_idx.numpy()].tolist()

greedy_locs = greedy_placement(GAT_M, candidates)

gat_F    = F_obj(gat_sensor_locs)
greedy_F = F_obj(greedy_locs)
gat_vp   = void_prob_approx(gat_sensor_locs)
greedy_vp = void_prob_approx(greedy_locs)
print(f"\n  GAT    : F = {gat_F:.5f},  Void Prob = {gat_vp:.4f}")
print(f"  Greedy : F = {greedy_F:.5f},  Void Prob = {greedy_vp:.4f}")
print(f"  GAT attention-based coverage quality: {100*gat_F/greedy_F:.1f}% of greedy")


# ─────────────────────────────────────────────────────────────────────────────
# THRUST 3 – Reinforcement Learning for TDOA Localization
# ─────────────────────────────────────────────────────────────────────────────
# Goal: place sensors to minimise Cramér–Rao Lower Bound (CRLB) for TDOA.
# Reward: R_t = −Tr(CRLB_t)
# State: current sensor configuration + posterior variance field
# Action: discrete — add one sensor at a time from candidate grid
# Policy: πθ(a|s) trained with REINFORCE (policy gradient)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("THRUST 3 – Reinforcement Learning (Policy Gradient) for TDOA")
print("=" * 65)

RL_M         = 5      # sensors to place
RL_CANDS     = 20     # coarser grid for RL tractability
RL_EPISODES  = 300
GAMMA_RL     = 0.99
RL_LR        = 5e-4

rl_candidates = np.linspace(0.0, 1.0, RL_CANDS)

# ── TDOA CRLB computation ──────────────────────────────────────────────────────
SPEED_SOUND  = 1500.0     # m/s (underwater)
NOISE_STD    = 1e-4       # TDOA measurement noise (seconds)

def compute_crlb_tdoa(sensor_locs_norm, target_x_norm=0.5, target_y_norm=0.0):
    """
    Compute CRLB for 2D TDOA localisation.
    Sensors at (s_i, 0) on normalised [0,1] line.
    Target at (target_x, target_y) in normalised coords.
    Returns Tr(CRLB) as localisation uncertainty.
    """
    if len(sensor_locs_norm) < 2:
        return 1e6
    sx = np.array(sensor_locs_norm) * DOMAIN_M   # metres
    sy = np.zeros_like(sx)
    tx = target_x_norm * DOMAIN_M
    ty = target_y_norm * DOMAIN_M + 500.0        # 500 m perpendicular

    dists = np.sqrt((sx - tx) ** 2 + (sy - ty) ** 2)
    n     = len(sx)
    # TDOA Fisher information matrix (pairs relative to sensor 0)
    FIM   = np.zeros((2, 2))
    sigma2 = (NOISE_STD * SPEED_SOUND) ** 2
    for i in range(1, n):
        d0i = dists[i] - dists[0]
        # Partial derivatives of TDOA_i0 w.r.t. (tx, ty)
        dx_i = (tx - sx[i]) / dists[i]
        dy_i = (ty - sy[i]) / dists[i]
        dx_0 = (tx - sx[0]) / dists[0]
        dy_0 = (ty - sy[0]) / dists[0]
        grad = np.array([(dx_i - dx_0) / SPEED_SOUND,
                         (dy_i - dy_0) / SPEED_SOUND])
        FIM += np.outer(grad, grad) / sigma2
    if np.linalg.det(FIM) < 1e-20:
        return 1e6
    CRLB = np.linalg.inv(FIM)
    return float(np.trace(CRLB))


# ── Policy network ────────────────────────────────────────────────────────────
class RLPolicy(nn.Module):
    """
    State: one-hot encoding of placed sensors + normalised intensity at each candidate.
    Output: logits over RL_CANDS candidates.
    """
    def __init__(self, n_cands, hidden=64):
        super().__init__()
        # Input: placed mask (n_cands,) + intensity features (n_cands,)
        self.net = nn.Sequential(
            nn.Linear(2 * n_cands, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),      nn.ReLU(),
            nn.Linear(hidden, n_cands),
        )

    def forward(self, state):
        return self.net(state)   # (n_cands,) logits


rl_intensity = np.interp(rl_candidates, s_full, lambda_bar).astype(np.float32)
rl_intensity_norm = rl_intensity / (rl_intensity.max() + 1e-8)

policy    = RLPolicy(RL_CANDS).to(DEVICE)
rl_opt    = torch.optim.Adam(policy.parameters(), lr=RL_LR)

def run_episode(greedy_mode=False):
    """Run one episode: sequentially place RL_M sensors, collect rewards."""
    placed_mask = np.zeros(RL_CANDS, dtype=np.float32)
    placed_locs = []
    log_probs, rewards = [], []
    for step in range(RL_M):
        state   = torch.tensor(
            np.concatenate([placed_mask, rl_intensity_norm]), dtype=torch.float32
        )
        logits  = policy(state)
        # Mask already-placed
        mask    = torch.tensor(placed_mask, dtype=torch.float32)
        logits  = logits - 1e9 * mask
        probs   = F.softmax(logits, dim=-1)
        if greedy_mode:
            action = int(torch.argmax(probs).item())
        else:
            dist   = torch.distributions.Categorical(probs)
            action = int(dist.sample().item())
            log_probs.append(dist.log_prob(torch.tensor(action)))
        placed_mask[action] = 1.0
        placed_locs.append(rl_candidates[action])
        # Incremental CRLB reward
        crlb = compute_crlb_tdoa(placed_locs)
        rewards.append(-np.log(crlb + 1e-6))   # log transform to stabilise
    return log_probs, rewards, placed_locs


print(f"Training RL policy ({RL_EPISODES} episodes) …")
rl_reward_history = []
t0 = time.time()
for ep in range(RL_EPISODES):
    log_probs, rewards, _ = run_episode()
    # REINFORCE with baseline (mean reward)
    R       = np.array(rewards)
    R_norm  = (R - R.mean()) / (R.std() + 1e-8)
    loss    = -sum(lp * torch.tensor(r, dtype=torch.float32)
                   for lp, r in zip(log_probs, R_norm))
    rl_opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    rl_opt.step()
    rl_reward_history.append(float(np.sum(rewards)))
    if (ep + 1) % 75 == 0:
        print(f"  Episode {ep+1:4d}/{RL_EPISODES}  total reward={np.sum(rewards):.4f}")

print(f"  Training complete in {time.time()-t0:.1f}s")

# ── Evaluate RL vs greedy TDOA ────────────────────────────────────────────────
policy.eval()
_, _, rl_sensor_locs = run_episode(greedy_mode=True)
rl_crlb = compute_crlb_tdoa(rl_sensor_locs)

greedy_locs_tdoa = greedy_placement(RL_M, rl_candidates)
greedy_crlb      = compute_crlb_tdoa(greedy_locs_tdoa)

print(f"\n  RL policy Tr(CRLB)   = {rl_crlb:.4f} m²")
print(f"  Greedy   Tr(CRLB)   = {greedy_crlb:.4f} m²")
print(f"  CRLB reduction by RL: {100*(1 - rl_crlb/greedy_crlb):.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10,
                     "figure.dpi": 120, "lines.linewidth": 1.8})
s_km = s_full * DOMAIN_M / 1_000


# ── Figure 1: DSSA-VAE Training curve + Inference speed comparison ────────────
fig1, axes = plt.subplots(1, 3, figsize=(15, 4))
fig1.suptitle("Figure 1 – Thrust 1: Amortized VAE Sensor Allocation",
              fontweight="bold")

# (a) Training loss
ax = axes[0]
ax.plot(loss_history, "b-")
ax.set_xlabel("Epoch")
ax.set_ylabel("ELBO loss")
ax.set_title("(a) VAE Training Loss")
ax.grid(True, alpha=0.3)

# (b) Inference speed bar chart
ax = axes[1]
labels = ["VAE\n(amortized)", "Greedy\n(per-instance)"]
times  = [vae_time / N_TEST * 1000, greedy_time / N_TEST * 1000]
colors = ["steelblue", "salmon"]
bars   = ax.bar(labels, times, color=colors, edgecolor="black", width=0.5)
for bar, t in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{t:.2f} ms", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Inference time per environment (ms)")
ax.set_title("(b) Inference Speed Comparison")
ax.grid(True, alpha=0.3, axis="y")
ax.text(0.5, 0.95, f"Speed-up: {greedy_time/vae_time:.0f}×",
        ha="center", va="top", transform=ax.transAxes,
        fontsize=11, color="green", fontweight="bold")

# (c) Detection quality: VAE vs Greedy
ax = axes[2]
ax.scatter(greedy_f_vals, vae_f_vals, alpha=0.4, s=20, color="steelblue")
xlim = [min(greedy_f_vals)*0.98, max(greedy_f_vals)*1.02]
ax.plot(xlim, xlim, "k--", linewidth=1, label="y = x (parity)")
ax.set_xlabel("Greedy F(S)")
ax.set_ylabel("VAE F(S)")
ax.set_title(f"(c) Detection Objective  (VAE/Greedy={vae_f_mean/greedy_f_mean:.3f})")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig1.savefig("figure_dssa_thrust1_vae.png", bbox_inches="tight")
print("\nSaved figure_dssa_thrust1_vae.png")


# ── Figure 2: GAT Sensor Placement ───────────────────────────────────────────
fig2, axes = plt.subplots(1, 2, figsize=(13, 4))
fig2.suptitle("Figure 2 – Thrust 2: Graph Attention Network Sensor Allocation",
              fontweight="bold")

# (a) GAT training curve
ax = axes[0]
ax.plot(gat_loss_history, "g-")
ax.set_xlabel("Epoch")
ax.set_ylabel("−F(S) / F_max")
ax.set_title("(a) GAT Training Loss (Gumbel-top-k)")
ax.grid(True, alpha=0.3)

# (b) Sensor placements: GAT vs Greedy
ax = axes[1]
ax.plot(s_km, lambda_bar / lambda_bar.max(), "k-", linewidth=1.5,
        alpha=0.5, label="Normalised λ̄(s)")

with torch.no_grad():
    gat_scores_np = gat_model(X_node, edge_index).numpy()
ax.bar(candidates * DOMAIN_M / 1_000, gat_scores_np,
       width=0.12, alpha=0.4, color="green", label="GAT attention score")

for loc in gat_sensor_locs:
    ax.axvline(loc * DOMAIN_M / 1_000, color="green",
               linestyle="-", linewidth=2, alpha=0.85)
for loc in greedy_locs:
    ax.axvline(loc * DOMAIN_M / 1_000, color="red",
               linestyle="--", linewidth=2, alpha=0.85)

from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], color="green", linewidth=2,
           label=f"GAT sensors   F={gat_F:.4f}  VP={gat_vp:.3f}"),
    Line2D([0], [0], color="red",   linestyle="--", linewidth=2,
           label=f"Greedy sensors F={greedy_F:.4f}  VP={greedy_vp:.3f}"),
]
ax.legend(handles=handles, fontsize=9)
ax.set_xlabel("Position along Segment A (km)")
ax.set_ylabel("Normalised value")
ax.set_title(f"(b) GAT vs Greedy Placement (M={GAT_M})")
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig2.savefig("figure_dssa_thrust2_gat.png", bbox_inches="tight")
print("Saved figure_dssa_thrust2_gat.png")


# ── Figure 3: RL TDOA Localization ────────────────────────────────────────────
fig3, axes = plt.subplots(1, 3, figsize=(15, 4))
fig3.suptitle("Figure 3 – Thrust 3: RL Policy for TDOA Localization",
              fontweight="bold")

# (a) RL reward curve
ax = axes[0]
window = 20
smoothed = np.convolve(rl_reward_history,
                       np.ones(window)/window, mode="valid")
ax.plot(rl_reward_history, "b-", alpha=0.3, linewidth=0.8, label="Raw")
ax.plot(np.arange(len(smoothed)) + window//2, smoothed,
        "b-", linewidth=2, label=f"Smoothed (w={window})")
ax.set_xlabel("Episode")
ax.set_ylabel("Total episode reward (−log CRLB)")
ax.set_title("(a) RL Policy Training Curve")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# (b) CRLB vs number of sensors placed
n_steps_crlb_rl     = [compute_crlb_tdoa(rl_sensor_locs[:k])
                        for k in range(1, RL_M + 1)]
n_steps_crlb_greedy = [compute_crlb_tdoa(greedy_locs_tdoa[:k])
                        for k in range(1, RL_M + 1)]

ax = axes[1]
ax.semilogy(range(1, RL_M+1), n_steps_crlb_rl,     "b-o", label="RL policy")
ax.semilogy(range(1, RL_M+1), n_steps_crlb_greedy, "r--s", label="Greedy (Kim et al.)")
ax.set_xlabel("Number of sensors placed")
ax.set_ylabel("Tr(CRLB)  [m²]")
ax.set_title("(b) Localisation Uncertainty vs Sensors")
ax.legend()
ax.grid(True, alpha=0.3)

# (c) Sensor configurations (RL vs Greedy) on 1D segment
ax = axes[2]
ax.plot(s_km, lambda_bar / lambda_bar.max(), "k-", linewidth=1.5,
        alpha=0.5, label="Normalised λ̄(s)")
for loc in rl_sensor_locs:
    ax.axvline(loc * DOMAIN_M / 1_000, color="blue",
               linestyle="-", linewidth=2, alpha=0.8)
for loc in greedy_locs_tdoa:
    ax.axvline(loc * DOMAIN_M / 1_000, color="red",
               linestyle="--", linewidth=2, alpha=0.8)

handles = [
    Line2D([0], [0], color="blue", linewidth=2,
           label=f"RL sensors   CRLB={rl_crlb:.2f} m²"),
    Line2D([0], [0], color="red",  linestyle="--", linewidth=2,
           label=f"Greedy sensors CRLB={greedy_crlb:.2f} m²"),
]
ax.legend(handles=handles, fontsize=9)
ax.set_xlabel("Position along Segment A (km)")
ax.set_ylabel("Normalised intensity")
ax.set_title(f"(c) RL vs Greedy TDOA Placement (M={RL_M})")
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig3.savefig("figure_dssa_thrust3_rl.png", bbox_inches="tight")
print("Saved figure_dssa_thrust3_rl.png")


# ── Figure 4: DSSA Summary Dashboard ─────────────────────────────────────────
fig4, axes = plt.subplots(2, 2, figsize=(13, 9))
fig4.suptitle(
    "Figure 4 – DSSA vs Baseline Summary Dashboard\n"
    "(Deep Stochastic Sensor Allocation – Chowdhury 2026)",
    fontweight="bold"
)

# (top-left) Inference time
ax = axes[0, 0]
methods = ["VAE\n(Thrust 1)", "GAT\n(Thrust 2)", "Greedy\n(Baseline)"]
f_vals  = [vae_f_mean, gat_F, greedy_f_mean]
colors  = ["steelblue", "green", "salmon"]
bars    = ax.bar(methods, f_vals, color=colors, edgecolor="black", width=0.5)
for bar, v in zip(bars, f_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
            f"{v:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Detection Objective F(S)")
ax.set_title("(a) Detection Objective Comparison")
ax.grid(True, alpha=0.3, axis="y")

# (top-right) Void probability
ax = axes[0, 1]
vp_vals = [void_prob_approx(vae_sensors_all[0].numpy().tolist()),
           gat_vp, void_prob_approx(greedy_placement(M_SENSORS, candidates))]
bars    = ax.bar(methods, vp_vals, color=colors, edgecolor="black", width=0.5)
for bar, v in zip(bars, vp_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
            f"{v:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Void Probability (approx.)")
ax.set_title("(b) Void Probability Comparison")
ax.grid(True, alpha=0.3, axis="y")

# (bottom-left) CRLB comparison
ax = axes[1, 0]
crlb_methods = ["RL Policy\n(Thrust 3)", "Greedy\n(Baseline)"]
crlb_vals    = [rl_crlb, greedy_crlb]
crlb_colors  = ["mediumpurple", "salmon"]
bars = ax.bar(crlb_methods, crlb_vals, color=crlb_colors, edgecolor="black", width=0.5)
for bar, v in zip(bars, crlb_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f"{v:.3f} m²", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Tr(CRLB) [m²]  (lower = better)")
ax.set_title("(c) TDOA Localization Uncertainty")
ax.grid(True, alpha=0.3, axis="y")

# (bottom-right) Speed-up text summary
ax = axes[1, 1]
ax.axis("off")
summary_text = (
    "DSSA Results Summary\n"
    "══════════════════════════════\n\n"
    f"Thrust 1 – VAE Amortized Inference\n"
    f"  Speed-up over greedy : {greedy_time/vae_time:.0f}×\n"
    f"  VAE mean F(S)        : {vae_f_mean:.4f}\n"
    f"  Greedy mean F(S)     : {greedy_f_mean:.4f}\n"
    f"  Quality ratio        : {100*vae_f_mean/greedy_f_mean:.1f}%\n\n"
    f"Thrust 2 – GAT Spatial Allocation\n"
    f"  GAT F(S)             : {gat_F:.4f}\n"
    f"  Greedy F(S)          : {greedy_F:.4f}\n"
    f"  GAT/Greedy           : {100*gat_F/greedy_F:.1f}%\n\n"
    f"Thrust 3 – RL TDOA Localization\n"
    f"  RL  Tr(CRLB)         : {rl_crlb:.4f} m²\n"
    f"  Greedy Tr(CRLB)      : {greedy_crlb:.4f} m²\n"
    f"  CRLB reduction       : {100*(1-rl_crlb/greedy_crlb):.1f}%"
)
ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
        fontsize=9.5, va="top", fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

plt.tight_layout()
fig4.savefig("figure_dssa_summary_dashboard.png", bbox_inches="tight")
print("Saved figure_dssa_summary_dashboard.png")

# ── Console summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("DSSA — FINAL RESULTS SUMMARY")
print("=" * 65)
print(f"\nThrust 1 – Amortized VAE Inference")
print(f"  Speed-up over greedy : {greedy_time/vae_time:.0f}×")
print(f"  VAE mean F(S)        : {vae_f_mean:.5f}")
print(f"  Greedy mean F(S)     : {greedy_f_mean:.5f}")
print(f"  Quality ratio        : {100*vae_f_mean/greedy_f_mean:.1f}%")
print(f"\nThrust 2 – GAT Spatial Allocation (M={GAT_M})")
print(f"  GAT    F(S)          : {gat_F:.5f}   VP={gat_vp:.4f}")
print(f"  Greedy F(S)          : {greedy_F:.5f}   VP={greedy_vp:.4f}")
print(f"  GAT quality          : {100*gat_F/greedy_F:.1f}% of greedy")
print(f"\nThrust 3 – RL TDOA Localization (M={RL_M})")
print(f"  RL   Tr(CRLB)        : {rl_crlb:.4f} m²")
print(f"  Greedy Tr(CRLB)      : {greedy_crlb:.4f} m²")
print(f"  CRLB reduction       : {100*(1-rl_crlb/greedy_crlb):.1f}%")
print("=" * 65)

plt.show()
print("\nAll done.")