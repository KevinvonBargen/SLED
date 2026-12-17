"""Collocation points of the two training phases.

Pre-training draws its points anew at every iteration (UniformSampler, or LASSampler, the Langevin
sampler of the Rayleigh--Taylor benchmark; get_sampler, config.dia). The QN phase optimizes on a
collocation set built by one of the rules below (get_qn_sampler, config.qn_set): the set is built
from the pre-trained parameters and kept fixed, or redrawn every few QN iterations. Every rule speaks
the same protocol: `resample(model, params, weights)` builds the set at `params`, `next(sampler)`
returns its points and `get_lambdas()` the served point weights. The numerical building blocks of
the rules (kernel diagonal, leverage, Christoffel functions, PINNACLE's embedding, SLED's transport)
are in collocation_tools.py; the study configs (benchmarks/study_configs/) name the rules of the
paper and their settings.
"""
import time
from functools import partial

import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
from jax import lax, jit, grad, random

from pipeline.collocation_tools import (
    NYS_L, NYS_K, PROBES, stacked_residual_fn, per_point, exact_ntk_diag, hutchinson_ntk_diag,
    nystrom_decomposition, leverage_from, christoffel_features, christoffel_output_block,
    pinnacle_embedding, kmeanspp_greedy, grid_pool, multilinear_transport)

# =============================================================================
# Points of pre-training
# =============================================================================

class BaseSampler:
    """Points redrawn at every pre-training iteration from a PRNG key."""

    def __init__(self, batch_size, seed):
        self.batch_size = batch_size
        self.key = random.PRNGKey(seed)

    def __iter__(self):
        return self

    def __next__(self):
        """The next set of points (the key is split, and the new key draws them)."""
        self.key, subkey = random.split(self.key)
        return self.data_generation(self.key)

    def __getitem__(self, index):
        return next(self)

    def data_generation(self, key):
        raise NotImplementedError("Subclasses should implement this!")

    def resample(self, *args, **kwargs):
        return None

class UniformSampler(BaseSampler):
    """batch_size i.i.d. uniform points on the box dom (shape (d, 2))."""

    def __init__(self, dom, batch_size, seed):
        super().__init__(batch_size, seed)
        self.dom = dom
        self.dim = dom.shape[0]

    def data_generation(self, key):
        batch = random.uniform(
            key,
            shape=(self.batch_size, self.dim),
            minval=self.dom[:, 0],
            maxval=self.dom[:, 1],
        )
        return batch

class SobolSampler:
    """The first batch_size scrambled Sobol points of the seed on the box dom (scipy's linear
    matrix scramble with a digital shift); resample() is a no-op."""

    def __init__(self, dom, batch_size, seed=0):
        from scipy.stats import qmc

        dom_np = np.asarray(dom)
        self.dom = dom
        self.batch_size = int(batch_size)
        eng = qmc.Sobol(d=dom_np.shape[0], scramble=True, seed=seed)
        # round UP to the next power of two for balance, then truncate
        m = int(np.ceil(np.log2(max(self.batch_size, 2))))
        pts = eng.random_base2(m=m)[: self.batch_size]
        self.sampled = jnp.asarray(qmc.scale(pts, dom_np[:, 0], dom_np[:, 1]))
        self.lambdas_sampled = jnp.ones(self.batch_size)

    def __iter__(self):
        return self

    def __next__(self):
        return self.sampled

    def get_lambdas(self):
        return self.lambdas_sampled

    def resample(self, *args, **kwargs):
        return self.sampled

@partial(jit, static_argnums=(0,))
def _las_resample_core(
    model, params, weights, samples, key, beta, tau, lower_bound, upper_bound
):
    def total_sampler_loss(coords):
        return jnp.sum(model.r_losses_pp(params, coords, weights))

    gradient_coords = grad(total_sampler_loss)(samples)

    scaler = jnp.sqrt(
        jnp.sum((gradient_coords + 1e-16) ** 2, axis=-1, keepdims=True)
    )
    gradient_coords = gradient_coords / scaler

    key, subkey = random.split(key)
    noise = random.normal(subkey, shape=samples.shape)

    samples = (
        samples
        + tau * gradient_coords
        + beta * jnp.sqrt(2.0 * tau) * noise
    )

    samples = jnp.clip(samples, lower_bound, upper_bound)

    return samples, key

class LASSampler:
    """Langevin sampling of the pre-training points (Rayleigh--Taylor): every iteration moves the
    points along the normalized gradient of the squared residual with Gaussian noise."""

    def __init__(
        self,
        base_sampler,
        beta=0.2,
        tau=0.002,
        seed: int = 1234,
    ):
        """
        Args:
            base_sampler: UniformSampler of the initial points (its box bounds the moves)
            beta: Langevin noise coefficient
            tau: step size
            seed: random seed of the noise
        """
        self.base_sampler = base_sampler
        self.base_sample = next(iter(base_sampler))  # (N, d)
        self.beta = beta
        self.tau = tau
        self.key = random.PRNGKey(seed)
        self.iter = 0

    
    def __iter__(self):
        """Make the sampler iterable."""
        return self
    
    def __next__(self):
        """The current points, shape (N, d); resample() moves them."""
        return self.base_sample

    def resample(self, model, params, weights=None):
        self.base_sample, self.key = _las_resample_core(
            model,
            params,
            weights,
            self.base_sample,
            self.key,
            self.beta,
            self.tau,
            self.base_sampler.dom[:, 0],
            self.base_sampler.dom[:, 1],
        )

        self.iter += 1
        return self.base_sample

def get_sampler(config, dom):
    """The point sampler of pre-training (config.dia.type): i.i.d. uniform points redrawn at
    every iteration ("uniform") or Langevin sampling ("las", the Rayleigh--Taylor benchmark)."""
    if config.dia.type == "uniform":
        return iter(UniformSampler(dom, config.dia.batch_size, config.seed))

    if config.dia.type == "las":
        base_sampler = UniformSampler(dom, config.dia.batch_size, seed=config.seed)
        return LASSampler(base_sampler=base_sampler, beta=config.dia.beta, tau=config.dia.tau, seed=config.seed)

    raise ValueError(f"unknown pre-training sampler: {config.dia.type} (uniform | las)")


# =============================================================================
# Collocation sets of the QN phase
# =============================================================================
# Rule types (config.qn_set.type):
#     uniform     n i.i.d. uniform points, unit weights
#     sobol       the first n scrambled Sobol points of the seed, unit weights
#     rad         RAD (Wu et al. 2023): n of 8n uniform candidate points, drawn without
#                 replacement with probability ~ |r|/mean|r| + 1, unit weights
#     pinnacle_k  PINNACLE-K (Lau et al. 2024): n distinct of 4n uniform candidate points by
#                 k-means++ seeding on the tangent-kernel embedding, unit weights
#     pinnacle_s  PINNACLE-S: n of the 4n candidate points drawn without replacement with
#                 probability ~ the squared norm of the embedding, unit weights
#     vrba        vRBA (Toscano et al.) in its SSBroyden phase: 8n Latin hypercube candidate
#                 points fixed for the QN phase with one weight chi each, n drawn without
#                 replacement with probability ~ chi, unit weights
#     sled        SLED(g, mu) (Algorithm 1 of the paper): the first n scrambled Sobol points of the
#                 seed transported to the density q = mu + (1 - mu) g / mean(g) of a score g on a
#                 pool of one point per grid cell, weights 1/q
#
# A redrawing protocol (config.qn_set.refresh_every = p) builds the set anew every p QN iterations
# at the current parameters, with the seed seed + 100,003 k at the k-th redraw (train.py); the
# memory rule (config.qn_set.memory) is "kept" or "pd" (train.pd_rebase_state).
#
# WEIGHT CONVENTION: the loss computes mean((r_i * point_weights_i)**2), so the served weights are
# sqrt(omega_i) and the effective linear weight on r_i**2 is omega_i, the point weight of the paper.
# The point weights omega are kept in `sampler.info["omega"]`.

WEIGHT_CONVENTION = "squared"          # loss squares the served point weights
NYS_LAM_REL = 1e-4                     # Nystrom leverage (score lev): ridge level / top eigenvalue
POOL_PER_POINT = 4                     # pool size of SLED and PINNACLE: M = 4n
# RAD (Wu et al. 2023): exponent k = 1 and constant c = 1, i.e. the density |r|/mean|r| + 1
RAD_K, RAD_C = 1.0, 1.0
# RAD and vRBA draw their n points without replacement from 8n candidate points
CANDIDATES_PER_POINT = 8
# PINNACLE (Lau et al., ICLR 2024; released code github.com/apivich-h/pinnacle,
# deepxde_al_patch/al/eigval.py with weight_method="alignment", the setting of
# every PINNACLE run in its al_pinn.sh). It seeds min(pool, 5 * budget) K-means++
# centres, which fixes sklearn's n_local_trials = 2 + int(log(n_clusters)).
PIN_CANDIDATE_MULT = 5
# PINNACLE-S: the released code's do_sampling draws successively WITHOUT
# replacement with probability ~ ||P(z)||^2 + 1e-9 (random.choices with the drawn
# weight set to 0) and keeps the first n draws. Here: Gumbel-top-n, which has
# exactly that distribution; the 1e-9 guard is taken relative to the mean alpha
# (alpha is float64 here and scaled differently from the code's float32 values).
PIN_P_EPS = 1e-9
# vRBA in the SSBroyden phase of its released code: chi <- gamma chi + eta chi_new
VRBA_GAMMA, VRBA_ETA = 0.1, 0.9
VRBA_PHI, VRBA_C_LOG = 1.0, 1.0
# SLED: its scores, and the random streams derived from the seed s: i.i.d. points of the ablation
# and the independent scramble k (seed s + SCRAMBLE_STRIDE k for the Sobol points only)
SLED_SCORES = ("kout", "kfeat", "lev", "kappa", "res")
IID_STREAM = 15485863
SCRAMBLE_STRIDE = 7919993


# ------------------------------------------------------------------ helpers

def _clean_scores(s):
    """Non-negative, finite scores (NaN/inf -> 0)."""
    return jnp.maximum(jnp.nan_to_num(jnp.asarray(s), nan=0.0, posinf=0.0,
                                      neginf=0.0), 0.0)

def _proposal(scores, floor, M):
    """The pmf pi = (1 - floor) s / sum(s) + floor / M over a pool of M points (RAD: floor 1/2;
    degenerate scores -> uniform)."""
    scores = _clean_scores(scores)
    total = jnp.sum(scores)
    base = jnp.where(total > 0, scores / jnp.where(total > 0, total, 1.0),
                     jnp.full(M, 1.0 / M))
    pi = (1.0 - floor) * base + floor / M
    return pi / jnp.sum(pi)


# ----------------------------------------------------------------- samplers

class CollocationSampler:
    """Base of the collocation-set rules of the QN phase.

    `resample(model, params, weights, seed=None, step=None)` builds the set at `params` (a redraw
    passes its own seed and the QN iteration `step`); next(sampler) returns its points,
    get_lambdas() the served point weights sqrt(omega), and `info` the construction record of the
    last build (with the point weights omega under "omega").
    """
    rule = None
    needs_loss_weights = True
    default_pool_mult = POOL_PER_POINT

    def __init__(self, dom, n, seed=0, *, pool_mult=None):
        self.dom = dom
        self.n = int(n)
        self.seed = int(seed)
        self.pool_mult = int(self.default_pool_mult if pool_mult is None else pool_mult)
        self.sampled = None
        self.lambdas_sampled = None
        self.info = None
        self._step = None          # QN iteration of the current build; None = the first set

    # -- sampler protocol ------------------------------------------------
    def __iter__(self):
        return self

    def __next__(self):
        if self.sampled is None:
            raise RuntimeError("call resample(model, params, weights) first")
        return self.sampled

    def get_lambdas(self):
        return self.lambdas_sampled

    def resample(self, model, params, weights=None, *, seed=None, step=None):
        seed = self.seed if seed is None else int(seed)
        self._step = None if step is None else int(step)
        if self.needs_loss_weights and weights is None:
            raise ValueError(f"{self.rule} needs the loss weights (model.state.weights)")
        t0 = time.perf_counter()
        points, served, omega, info = self._build(model, params, weights, seed)
        info["set_wall_s"] = time.perf_counter() - t0
        info["omega"] = np.asarray(omega)
        self.sampled = points
        self.lambdas_sampled = served
        self.info = info
        return points

    def _base_info(self):
        return {"rule": self.rule, "n_points": int(self.n), "weighted": False,
                "pool_size": None, "pool_mult": None, "points_distinct": int(self.n),
                "share": None, "rho": None}

    def _build(self, model, params, weights, seed):
        raise NotImplementedError


class UniformSetSampler(CollocationSampler):
    """uniform: n i.i.d. uniform points, unit weights."""
    rule = "uniform"
    needs_loss_weights = False

    def _build(self, model, params, weights, seed):
        points = next(iter(UniformSampler(self.dom, self.n, seed)))
        ones = jnp.ones(self.n)
        return points, ones, ones, self._base_info()


class SobolSetSampler(CollocationSampler):
    """sobol: the first n scrambled Sobol points of the seed, unit weights (a redraw: a new
    scramble)."""
    rule = "sobol"
    needs_loss_weights = False

    def _build(self, model, params, weights, seed):
        points = SobolSampler(self.dom, self.n, seed=seed).sampled
        ones = jnp.ones(self.n)
        return points, ones, ones, self._base_info()


class RADSampler(CollocationSampler):
    """rad: RAD (Wu et al. 2023). M = 8n uniform candidate points; the n points are drawn
    WITHOUT replacement with probability

        pi = 1/2 |r|^k / sum |r|^k + 1/2 / M,   k = c = 1,

    i.e. the density |r|/mean|r| + 1 of the source, and enter the loss with unit weights.
    |r| = sqrt(sum_e w_e r_e^2) is the residual magnitude (model.r_losses_pp returns the
    loss-weighted squared residual)."""
    rule = "rad"
    default_pool_mult = CANDIDATES_PER_POINT

    def _build(self, model, params, weights, seed):
        n, M = self.n, self.pool_mult * self.n
        info = self._base_info()
        pool = next(iter(UniformSampler(self.dom, M, seed)))
        r_abs = jnp.sqrt(_clean_scores(model.r_losses_pp(params, pool, weights)))
        pi = _proposal(jnp.power(r_abs, RAD_K), RAD_C / (1.0 + RAD_C), M)
        idx = random.choice(random.PRNGKey(seed + 2), M, shape=(n,), replace=False, p=pi)
        ones = jnp.ones(n)
        info.update(pool_mult=int(self.pool_mult), pool_size=int(M),
                    points_distinct=int(np.unique(np.asarray(idx)).size),
                    rad={"k": RAD_K, "c": RAD_C, "replace": False})
        return pool[idx], ones, ones, info


class PinnacleKSampler(CollocationSampler):
    """pinnacle_k: PINNACLE-K (Lau et al., ICLR 2024).

    PINNACLE picks training points that maximise the convergence degree
    alpha(Z) = sum_i lambda_i a_i(Z)^2 of the eNTK training dynamics. Every
    point of a fresh uniform candidate pool (M = 4n) gets the embedding P(z) of
    `pinnacle_embedding`; greedy K-means++ seeding on those vectors
    (`kmeanspp_greedy`, sklearn's algorithm, which the released code calls)
    selects n DISTINCT pool points, favouring points that are both large (high
    alpha) and different from each other in eNTK feature space. The set enters
    the loss with unit weights (PINNACLE trains on an unweighted mean).

    As in the released code of PINNACLE: all eigenpairs (not top-k), eigenpairs of the
    unnormalised Gram, `alignment` scaling lambda^{-1/2}, the joint eNTK over ALL
    residual families (the stacked, sqrt(w_e)-scaled residual), the
    n_local_trials of seeding min(M, 5n) centres. Departures (Appendix E of the
    paper): the reference points Z_ref are the L = 1,024 landmarks of the Nystrom
    estimate (the first L pool points) instead of the current training set, and
    the eigenvalue cut is relative and in float64.

    pinnacle_k_500 reselects every 500 QN iterations at the current parameters
    (memory kept): each reselection draws a fresh pool (the redraw seed) and
    seeds K-means++ with fold_in(PRNGKey(seed + 2), step), so its first set is
    exactly the fixed pinnacle_k set.
    """
    rule = "pinnacle_k"
    variant = "K"

    def __init__(self, dom, n, seed=0, *, nys_L=NYS_L, **kw):
        super().__init__(dom, n, seed, **kw)
        self.nys_L = int(nys_L)

    def _build(self, model, params, weights, seed):
        n, M = self.n, self.pool_mult * self.n
        info = self._base_info()
        pool = next(iter(UniformSampler(self.dom, M, seed)))
        t0 = time.perf_counter()
        P, evals, pin = pinnacle_embedding(stacked_residual_fn(model, weights),
                                           params, pool, L=self.nys_L)
        alpha = jax.block_until_ready(jnp.sum(P * P, axis=1))   # alpha(z), (M,)
        embed_wall = time.perf_counter() - t0
        t0 = time.perf_counter()
        key, key_rule = self._select_key(seed)
        idx, extra = self._select(P, alpha, int(n), key)
        idx = jax.block_until_ready(idx)
        select_wall = time.perf_counter() - t0
        points = pool[idx]
        a = np.asarray(alpha)
        # set-level convergence degree ||sum_{z in Z} P(z)||^2 of the set and
        # of an i.i.d. uniform n-subset of the same pool (its first n points)
        pin.update(variant=self.variant, **extra, select_key=key_rule,
                   alpha_set=float(jnp.sum(jnp.sum(P[idx], axis=0) ** 2)),
                   alpha_set_uniform=float(jnp.sum(jnp.sum(P[:n], axis=0) ** 2)),
                   alpha_pp_set_mean=float(a[np.asarray(idx)].mean()),
                   alpha_pp_pool_mean=float(a.mean()),
                   embed_wall_s=embed_wall, select_wall_s=select_wall)
        ones = jnp.ones(n)
        info.update(pool_mult=int(self.pool_mult), pool_size=int(M),
                    points_distinct=int(np.unique(np.asarray(idx)).size),
                    pinnacle=pin)
        return points, ones, ones, info

    def _select_key(self, seed):
        """(key, how it was made) of the selection. The first set (step None
        or 0) keeps PRNGKey(seed + 2), so the first set of a reselecting run
        IS the fixed set; a reselection at QN iteration s > 0 uses
        fold_in(PRNGKey(base seed + 2), s)."""
        if not self._step:
            return random.PRNGKey(seed + 2), "PRNGKey(seed+2)"
        return (random.fold_in(random.PRNGKey(self.seed + 2), self._step),
                f"fold_in(PRNGKey(base_seed+2), {self._step})")

    def _select(self, P, alpha, n, key):
        """(pool indices of the n selected points, extra info): greedy
        K-means++ seeding."""
        M = int(P.shape[0])
        n_trials = 2 + int(np.log(min(M, PIN_CANDIDATE_MULT * n)))
        return kmeanspp_greedy(P, int(n), n_trials, key), {"kmeans_trials": n_trials}


class PinnacleSSampler(PinnacleKSampler):
    """pinnacle_s: PINNACLE-S (Lau et al., ICLR 2024), the sampling variant. Same
    embedding, pool, landmarks, eigenvalue cut and unit weights as pinnacle_k;
    the n points are drawn WITHOUT replacement with probability ~ alpha(z) =
    ||P(z)||^2 (+ PIN_P_EPS * mean alpha), as the released code's do_sampling
    (successive random.choices draws with the drawn weight zeroed, the first n
    kept). Realised as Gumbel-top-n, which has exactly the distribution of
    successive sampling without replacement."""
    rule = "pinnacle_s"
    variant = "S"

    def _select(self, P, alpha, n, key):
        a = _clean_scores(alpha)
        p = a + PIN_P_EPS * jnp.maximum(jnp.mean(a), 1e-300)
        g = jnp.log(p) + random.gumbel(key, p.shape, dtype=p.dtype)
        return lax.top_k(g, int(n))[1], {"p_rule": "alpha + 1e-9 * mean(alpha)",
                                         "draw": "successive, without replacement (Gumbel-top-n)"}


class VRBASampler(CollocationSampler):
    """vrba: vRBA as its source runs it in the SSBroyden phase (Toscano et al., released code
    SS_vRBA.ipynb: generate_points, update_lambdas, sample_points_pdf_2nd).

    ONE set of M = 8n Latin hypercube candidate points for the whole QN phase, with one weight
    chi_j per candidate point (1 at the start). At every build j = 0, 1, ... (j = 0 is the first
    set; every later resample() is the next redraw), at the current parameters:
        r_j      = sqrt(sum_e w_e r_e(x_j)^2) on all candidate points (fixed loss weights)
        chi_new  = phi q_j / max q + (1 - phi),  q_j = beta exp(beta r_j),
                   beta = 1 / mu,  mu = c_log max_j r_j / log(j + 2)
                 = (j + 2)^(r_j / r_max - 1)            for phi = c_log = 1 (the stable form)
        chi_j   <- gamma chi_j + eta chi_new,j          (gamma = 0.1, eta = 0.9)
        set      = n candidate points drawn WITHOUT replacement, p_j = chi_j / sum_l chi_l
    The set enters the loss with UNIT weights: in the source's SSBroyden phase the loss is the
    plain mean of the squared residuals; chi only steers the draw. The draw key is PRNGKey(seed)
    with the seed resample() is given (s for the first set, s + 100,003 k at the k-th redraw).
    """
    rule = "vrba"
    default_pool_mult = CANDIDATES_PER_POINT

    def __init__(self, dom, n, seed=0, **kw):
        super().__init__(dom, n, seed=seed, **kw)
        self._pool = None          # (M, d), fixed for the QN phase
        self._chi = None           # (M,) float64, carried across redraws
        self._k = None             # redraw index of the last build
        self._pool_seed = None

    def _build(self, model, params, weights, seed):
        n, M = self.n, self.pool_mult * self.n
        info = self._base_info()
        if self._pool is None:
            from scipy.stats import qmc
            dom = np.asarray(self.dom, dtype=np.float64)
            u = qmc.LatinHypercube(d=dom.shape[0], seed=int(seed)).random(M)
            self._pool = jnp.asarray(dom[:, 0] + u * (dom[:, 1] - dom[:, 0]))
            self._chi = np.ones(M, dtype=np.float64)
            self._k, self._pool_seed = 0, int(seed)
        else:
            self._k += 1
        k, pool = self._k, self._pool
        r = np.sqrt(np.asarray(_clean_scores(model.r_losses_pp(params, pool, weights)),
                               dtype=np.float64))
        r_max = float(r.max())
        ratio = r / r_max if r_max > 0 else np.ones(M)
        chi_new = VRBA_PHI * (k + 2.0) ** (ratio - 1.0) + (1.0 - VRBA_PHI)
        self._chi = VRBA_GAMMA * self._chi + VRBA_ETA * chi_new
        chi = self._chi
        p = jnp.asarray(chi / chi.sum())
        idx = random.choice(random.PRNGKey(seed), M, shape=(n,), replace=False, p=p)
        ones = jnp.ones(n)
        info.update(pool_mult=int(self.pool_mult), pool_size=int(M),
                    points_distinct=int(np.unique(np.asarray(idx)).size),
                    vrba={"k": int(k), "pool_seed": self._pool_seed, "pool_size": int(M),
                          "chi_min": float(chi.min()), "chi_median": float(np.median(chi)),
                          "chi_max": float(chi.max()), "r_max": r_max,
                          "gamma": VRBA_GAMMA, "eta": VRBA_ETA, "phi": VRBA_PHI,
                          "replace": False})
        return pool[idx], ones, ones, info


class SLEDSampler(CollocationSampler):
    """sled: SLED(g, mu), Algorithm 1 of the paper.

    Pool: M = 4n points, one uniform point in each of M congruent cells of a dyadic
    grid (grid_pool, seed s). Score g on the pool, one of
        kout   K_out, the Christoffel function of the output-layer block of the stacked residual
               Jacobian (christoffel_output_block)
        kfeat  K_feat, the Christoffel function of the last hidden features (christoffel_features)
        lev    l_hat, the Nystrom estimate of the ridge leverage (nystrom_decomposition,
               leverage_from: L = 1,024 landmarks, k = 256 eigenpairs, ridge 1e-4 x the top one)
        kappa  the kernel diagonal kappa (exact_ntk_diag)
        res    the residual magnitude |r| = sqrt(sum_e w_e r_e^2)
    Share mu: a number in [0, 1], or "rho" (score kout): mu = max{rho, 0} with rho the Spearman
    rank correlation of K_out and the kernel diagonal over the pool; the kernel diagonal is exact
    (kappa="exact", exact_ntk_diag) or the Hutchinson estimate from PROBES probes (kappa="probes",
    key PRNGKey(s + 1); Appendix A.2 of the paper).
    Cell values Q = mu + (1 - mu) g / mean(g). The points are the first n scrambled Sobol points
    of the seed (the points of the sobol rule) pushed through the inverse Rosenblatt transform of
    the density q that interpolates Q multilinearly (multilinear_transport); each point carries
    the weight omega = 1/q(x). A flat density (mu = 1, or a constant score) gives the Sobol points
    themselves, with unit weights.

    The ablation study changes one part at a time:
        points="iid"     n i.i.d. uniform points in place of the Sobol points (i.i.d. draws from q)
        weighted=False   unit weights in place of 1/q
        scramble=k       an independent scramble of the Sobol points (seed s + 7,919,993 k)
        rebuild_every=P  with a redraw every p QN iterations (config.qn_set.refresh_every = p, P a
                         multiple of p): q is rebuilt at the current parameters only every P
                         iterations; every other redraw transports a new scramble (the redraw's
                         seed) through the q of the last rebuild
    """
    rule = "sled"

    def __init__(self, dom, n, seed=0, *, score="kout", share="rho", kappa="exact",
                 points="net", weighted=True, scramble=0, rebuild_every=None, probes=PROBES,
                 lam_rel=NYS_LAM_REL, nys_L=NYS_L, nys_k=NYS_K, **kw):
        super().__init__(dom, n, seed=seed, **kw)
        if score not in SLED_SCORES:
            raise ValueError(f"unknown score {score!r} ({' | '.join(SLED_SCORES)})")
        if share != "rho":
            share = float(share)
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"the share must lie in [0, 1] or be 'rho', got {share}")
        elif score != "kout":
            raise ValueError("the share 'rho' is defined for the score kout")
        if kappa not in ("exact", "probes"):
            raise ValueError(f"unknown kappa {kappa!r} (exact | probes)")
        if points not in ("net", "iid"):
            raise ValueError(f"unknown points {points!r} (net | iid)")
        self.score, self.share, self.kappa, self.points = str(score), share, str(kappa), str(points)
        self.weighted = bool(weighted)
        self.scramble = int(scramble or 0)
        self.rebuild_every = None if rebuild_every is None else int(rebuild_every)
        self.probes = int(probes)
        self.lam_rel, self.nys_L, self.nys_k = float(lam_rel), int(nys_L), int(nys_k)
        self._density = None       # (g, mu, pool_of_cell, shape) of the last build (rebuild_every)
        self._density_rho = None   # ... and its rho
        # the pool, the score g, the kernel diagonal (share rho) and the cell values Q of the last
        # build, for diagnostics and figures (diagnostics.py, build_rule_sets.py --with_score)
        self.pool = self.pool_score = self.pool_kappa = self.pool_q = None

    def _score(self, model, params, stacked, pool):
        """(g on the pool, cleaned, float64; info about the score)."""
        M = int(pool.shape[0])
        if self.score == "kout":
            g, r = christoffel_output_block(stacked, params, pool)
            extra = {"rank": int(r)}
        elif self.score == "kfeat":
            g, r = christoffel_features(model, params, pool)
            extra = {"rank": int(r)}
        elif self.score == "lev":
            evals, U, _, _, nys = nystrom_decomposition(stacked, params, pool,
                                                        L=self.nys_L, k=self.nys_k)
            lam = float(self.lam_rel) * float(evals[0])
            g, d_lam = leverage_from(evals, U, lam, M)
            extra = {"k_used": int(nys["k_used"]), "lam_rel": float(self.lam_rel),
                     "d_lam": float(d_lam)}
        elif self.score == "kappa":
            g, extra = exact_ntk_diag(stacked, params, pool), {}
        else:                                           # res
            r2 = per_point(jax.jit(lambda p: stacked(p, pool))(params) ** 2, M)
            g = np.sqrt(np.maximum(np.nan_to_num(np.asarray(r2, dtype=np.float64),
                                                 nan=0.0, posinf=0.0), 0.0))
            extra = {}
        g = np.maximum(np.nan_to_num(np.asarray(g, dtype=np.float64), nan=0.0, posinf=0.0), 0.0)
        if "rank" in extra:
            extra["coherence"] = float(np.max(g)) * M / max(extra["rank"], 1)
        return g, extra

    def _build(self, model, params, weights, seed):
        if (self.rebuild_every and self._density is not None and self._step
                and self._step % self.rebuild_every != 0):
            # a redraw that is not a rebuild: a new scramble through the q of the last rebuild
            points, served, omega, info = self._transport(self._density, seed)
            info.update(rho=self._density_rho)
            info["sled"]["rescramble_only"] = True
            return points, served, omega, info
        M = self.pool_mult * self.n
        pool_np, shape, pool_of_cell = grid_pool(self.dom, M, seed)
        pool = jnp.asarray(pool_np)
        stacked = stacked_residual_fn(model, weights)
        g, extra = self._score(model, params, stacked, pool)
        rho = None
        if self.share == "rho":
            if self.kappa == "exact":
                K = exact_ntk_diag(stacked, params, pool)
            else:
                K = hutchinson_ntk_diag(stacked, params, pool, self.probes,
                                        random.PRNGKey(seed + 1))
            from scipy.stats import spearmanr
            rho = float(spearmanr(g, np.asarray(K)).statistic)
            mu = float(min(max(rho, 0.0), 1.0))
            self.pool_kappa = np.asarray(K)
        else:
            mu = float(self.share)
            self.pool_kappa = None
        self.pool, self.pool_score = pool_np, g
        if g.sum() <= 0:
            g = np.ones(M)
        density = (g, mu, pool_of_cell, shape)
        if self.rebuild_every:
            self._density, self._density_rho = density, rho
        points, served, omega, info = self._transport(
            density, int(seed) + SCRAMBLE_STRIDE * self.scramble)
        info.update(rho=rho)
        info["sled"].update(extra)
        return points, served, omega, info

    def _transport(self, density, seed):
        """Lines 6-12 of Algorithm 1: the cell values Q, the first n scrambled Sobol points of
        `seed` (or n i.i.d. points) and their transport; returns (points, sqrt(omega), omega,
        info)."""
        g, mu, pool_of_cell, shape = density
        n, M = self.n, int(g.shape[0])
        dom = np.asarray(self.dom, dtype=np.float64)
        d = dom.shape[0]
        q_pool = mu + (1.0 - mu) * (g / g.mean())        # cell values, mean 1
        self.pool_q = q_pool
        flat = bool(np.ptp(q_pool) <= 1e-12 * max(float(q_pool.max()), 1e-300))
        if flat and self.points == "net":                # the Sobol points, bit for bit
            points = SobolSampler(self.dom, n, seed=seed).sampled
            omega = np.ones(n)
        else:
            if self.points == "iid":
                u = np.random.default_rng([int(seed), IID_STREAM]).random((n, d))
            else:
                from scipy.stats import qmc
                m = int(np.ceil(np.log2(max(n, 2))))
                u = qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(m=m)[:n]
            x01, q_x = multilinear_transport(q_pool[pool_of_cell].reshape(shape), u)
            points = jnp.asarray(dom[:, 0] + x01 * (dom[:, 1] - dom[:, 0]))
            omega = (1.0 / q_x) if self.weighted else np.ones(n)
        om = np.asarray(omega, dtype=np.float64)
        info = self._base_info()
        info.update(weighted=self.weighted, pool_mult=int(self.pool_mult), pool_size=M,
                    share=float(mu),
                    sled={"score": self.score,
                          "share": "rho" if self.share == "rho" else float(self.share),
                          "kappa": self.kappa if self.share == "rho" else None,
                          "points": self.points, "weights": "1/q" if self.weighted else "unit",
                          "scramble": self.scramble, "rebuild_every": self.rebuild_every,
                          "rescramble_only": False,
                          "q_min": float(q_pool.min()), "q_max": float(q_pool.max()),
                          "omega_min": float(om.min()), "omega_max": float(om.max()),
                          "omega_mean": float(om.mean()),
                          "kish_ess": float(om.sum() ** 2 / max(float((om ** 2).sum()), 1e-300) / n)})
        omega = jnp.asarray(omega)
        return points, jnp.sqrt(omega), omega, info


QN_SAMPLERS = {cls.rule: cls for cls in (
    UniformSetSampler, SobolSetSampler, RADSampler, PinnacleKSampler, PinnacleSSampler,
    VRBASampler, SLEDSampler)}
# knobs get_qn_sampler forwards from config.qn_set to the sampler
QN_SAMPLER_KWARGS = ("pool_mult", "nys_L", "nys_k", "lam_rel", "probes",
                     "score", "share", "kappa", "points", "weighted", "scramble", "rebuild_every")


def get_qn_sampler(config, dom, n=None):
    """The collocation-set rule of config.qn_set (None without a qn_set section: the QN phase then
    keeps the points of the pre-training sampler). `n` is the set size when config.qn_set.n is
    absent."""
    qn = config.qn_set if "qn_set" in config else None
    qn_type = qn.type if qn is not None and "type" in qn else None
    if qn_type is None:
        return None
    if qn_type not in QN_SAMPLERS:
        raise ValueError(f"unknown rule type: {qn_type} (expected one of {tuple(QN_SAMPLERS)})")
    if dom is None:
        raise ValueError(f"qn_set.type={qn_type!r} needs the domain box; "
                         "pass train_and_evaluate(dom=...)")
    if "n" in qn and qn.n is not None:
        n = int(qn.n)
    elif n is None:
        n = int(config.dia.batch_size)
    kw = {k: qn[k] for k in QN_SAMPLER_KWARGS if k in qn and qn[k] is not None}
    return QN_SAMPLERS[qn_type](dom, int(n), seed=config.seed, **kw)


def configure_qn_set(config, rule, n, type, refresh_every=None, memory="kept", pool_mult=None,
                     **settings):
    """Set config.qn_set: the collocation set of the QN phase, a set of n points built by the rule
    type `type` (a key of QN_SAMPLERS) with the sampler settings `settings` (QN_SAMPLER_KWARGS),
    recorded under the name `rule`. refresh_every = p redraws the set every p QN iterations (None:
    a fixed set); memory is what a redraw does to the curvature memory of SSBroyden ("kept" or
    "pd", train.pd_rebase_state). The QN phase of such a config starts from pre-trained parameters
    (train.train_qn_phase), so the pre-training sampler only has to exist: dia.type is set to
    uniform. Returns the config."""
    if type not in QN_SAMPLERS:
        raise ValueError(f"rule {rule!r}: unknown rule type {type!r} "
                         f"(expected one of {tuple(QN_SAMPLERS)})")
    unknown = sorted(set(settings) - set(QN_SAMPLER_KWARGS))
    if unknown:
        raise ValueError(f"rule {rule!r}: unknown settings {unknown} "
                         f"(expected some of {QN_SAMPLER_KWARGS})")
    config.dia.type = "uniform"
    config.qn_set = qn = ml_collections.ConfigDict()
    qn.rule = rule
    qn.type = type
    qn.n = int(n)
    qn.pool_mult = int(QN_SAMPLERS[type].default_pool_mult if pool_mult is None else pool_mult)
    qn.refresh_every = None if refresh_every is None else int(refresh_every)
    qn.memory = str(memory)
    for k, v in settings.items():
        qn[k] = v
    if qn.get("rebuild_every") and (not qn.refresh_every or qn.rebuild_every % qn.refresh_every):
        raise ValueError(f"rule {rule!r}: rebuild_every must be a multiple of refresh_every")
    return config
