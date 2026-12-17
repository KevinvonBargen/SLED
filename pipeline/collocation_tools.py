"""The numerical building blocks of the collocation-set rules of the QN phase
(domain_importance_adapt.py): the stacked residual of all residual families, the kernel diagonal
(exact and Hutchinson), the Nystrom estimate of the ridge leverage, the Christoffel functions K_out
and K_feat, PINNACLE's embedding and K-means++ seeding, and SLED's pool and transport."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, jit, random
from jax.flatten_util import ravel_pytree


NYS_L, NYS_K = 1024, 256       # Nystrom estimate: landmarks, eigenpairs
PROBES, PROBE_KEY = 8, 7       # Hutchinson probes; key when none is given (SLED: seed + 1)
GRAD_CHUNK = 32                # landmarks per per-sample-Jacobian block
# PINNACLE: the released code keeps every eigenpair of the reference Gram with lambda > 1e-8
# (absolute, float32); here the cut is relative to the top eigenvalue, in float64
PIN_EIG_TOL = 1e-10
# the rank cut of the Christoffel functions (relative to the largest singular value)
CHR_RTOL = 1e-10


# ------------------------------------------------------------- residuals

def raw_residual_fn(model):
    """f(params, X) -> signed per-point residual, shape (N,): `model.r_net` vmapped over the
    rows of X. For multi-equation models (r_net returning a tuple/vector) the FIRST component is
    used, the interior PDE residual (the held-out loss of train.OffBatchTracker)."""
    r_net = model.r_net

    def f(params, X):
        d = X.shape[1]
        cols = tuple(X[:, i] for i in range(d))
        out = jax.vmap(r_net, in_axes=(None,) + (0,) * d)(params, *cols)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = jnp.asarray(out)
        return out if out.ndim == 1 else out[:, 0]

    return f

# --------------------------------------------- stacked residual (all families)
# The loss of the QN phase is sum_e w_e * mean_i(omega_i r_e(x_i)^2) with the
# loss weights w_e fixed at their pre-trained values. The stacked, weight-scaled
# residual
#
#     stacked_residual(theta, X)  ->  (E*N,), row (e, x) = sqrt(w_e) r_e(x)
#
# (family-major: rows [e*N : (e+1)*N] belong to family e) is what the scores of
# SLED and PINNACLE are computed from; the per-POINT quantities (kernel diagonal,
# leverage, Christoffel function) are sums over the point's E rows.
# `raw_residual_fn` above instead collapses a multi-equation model to its FIRST
# equation.
#
# Pool inner product: pmean(f) = f.sum() / N_points -- the sum over ROWS divided
# by the number of POINTS; the Nystrom normalisation uses it.

_IC_BC_HINTS = ("ic", "bc", "initial", "boundary")


def residual_families(model):
    """Ordered residual-family keys of `model` (keys of model.state.weights).

    A model may declare them as `residual_families` (in the order r_net returns
    them); otherwise they are the loss keys that are not initial / boundary
    conditions, in loss_fns order. Raises if the count does not match the
    number of residual components r_net returns -- a silent mismatch would
    scale the wrong family.
    """
    name = type(model).__name__
    fams = getattr(model, "residual_families", None)
    if fams is None:
        fams = tuple(k for k in model.loss_fns
                     if not any(h in k.lower() for h in _IC_BC_HINTS))
    e = _n_families(model)
    if len(fams) != e:
        raise ValueError(
            f"{name}: r_net returns {e} residual component(s) but "
            f"{len(fams)} family key(s) {tuple(fams)} were resolved; declare "
            f"`residual_families` on the model")
    missing = [k for k in fams if k not in model.state.weights]
    if missing:
        raise ValueError(f"{name}: family keys {missing} are not loss weights "
                         f"({sorted(model.state.weights)})")
    return tuple(fams)

def residual_matrix_fn(model):
    """f(params, X) -> (N, E) residual matrix, families in r_net order."""
    r_net = model.r_net

    def f(params, X):
        cols = tuple(X[:, i] for i in range(X.shape[1]))
        out = jax.vmap(r_net, in_axes=(None,) + (0,) * X.shape[1])(params, *cols)
        if isinstance(out, (tuple, list)):
            out = jnp.stack(out, axis=-1)
        out = jnp.asarray(out)
        return out[:, None] if out.ndim == 1 else out

    return f

def _n_families(model):
    d = int(model.config.arch.input_dim)
    probe = jnp.zeros((1, d), dtype=jnp.asarray(model.state.point_weights).dtype)
    return int(residual_matrix_fn(model)(model.state.params, probe).shape[1])

def stacked_residual_fn(model, weights=None, families=None):
    """f(params, X) -> (E*N,), row (e, x) = sqrt(w_e) * r_e(x; params).

    Family-major: rows [e*N : (e+1)*N] are family e, so the vector is laid out
    the same way for the pool, for a chunk of the pool and for the landmarks,
    and `per_point` can fold it back with a reshape.  `weights` defaults to the
    model's current loss weights (fixed in the QN phase).
    """
    families = tuple(families or residual_families(model))
    weights = model.state.weights if weights is None else weights
    w = jnp.asarray([float(weights[k]) for k in families])
    sw = jnp.sqrt(jnp.maximum(w, 0.0))
    r_mat = residual_matrix_fn(model)

    def f(params, X):
        return (sw[None, :] * r_mat(params, X)).T.reshape(-1)

    return f

def per_point(v, n_points):
    """(E*N,) -> (N,): sum a stacked quantity over each point's E rows."""
    v = jnp.asarray(v)
    return v.reshape(-1, n_points).sum(0)

def exact_ntk_diag(stacked, params, pool, chunk=512):
    """The exact per-point kernel diagonal kappa(x) = sum_e ||d/dtheta sqrt(w_e) r_e(x)||^2 that
    hutchinson_ntk_diag estimates: the parameter gradients of the E stacked residual rows of each pool
    point (jacrev), squared and summed, vmapped over blocks of `chunk` points. The share rho of the
    recommended configuration (sled_kout_rho) is computed from it."""
    def point_sq(p, z):
        J = jax.jacrev(lambda q: stacked(q, z[None, :]))(p)
        return sum(jnp.sum(l ** 2) for l in jax.tree_util.tree_leaves(J))
    f = jax.jit(jax.vmap(point_sq, in_axes=(None, 0)))
    pool = jnp.asarray(pool)
    m = int(pool.shape[0])
    pad = (-m) % chunk
    P = jnp.concatenate([pool, jnp.repeat(pool[-1:], pad, axis=0)]) if pad else pool
    return np.concatenate([np.asarray(f(params, P[i:i + chunk]))
                           for i in range(0, P.shape[0], chunk)])[:m]

def hutchinson_ntk_diag(stacked, params, pool, n_probes=PROBES, key=None):
    """Per-POINT kernel diagonal K(x) = sum_e ||d/dtheta sqrt(w_e) r_e(x)||^2.

    One Rademacher probe on the STACKED residual gives all E families at once:
    E[(J v)^2] = ||J||^2 row-wise, then summed over the point's E rows.
    """
    key = random.PRNGKey(PROBE_KEY) if key is None else key
    m = pool.shape[0]
    flat, unravel = ravel_pytree(params)

    @jax.jit
    def probe_sq(v_flat):
        _, t = jax.jvp(lambda p: stacked(p, pool), (params,), (unravel(v_flat),))
        return per_point(t ** 2, m)

    acc = jnp.zeros(m)
    for _ in range(int(n_probes)):
        key, k = random.split(key)
        v = random.rademacher(k, flat.shape, dtype=flat.dtype).astype(flat.dtype)
        acc = acc + probe_sq(v)
    return np.asarray(acc / float(n_probes))

def nystrom_decomposition(stacked, params, pool, L=NYS_L, k=NYS_K,
                          eig_tol=1e-10, chunk=GRAD_CHUNK):
    """Nystrom decomposition of the stacked residual-gradient kernel.

    Landmarks are the FIRST L pool points (i.i.d. uniform -> uniform
    landmarks).  For E families the landmark Gram has L*E rows and is
    normalised by L (points), matching pmean:

        G      (L*E, P)   per-row parameter gradients at the landmarks
        K_LL = G G^T / L
        evals, V          top-k eigenpairs, numerically-null directions dropped
        A    = G^T V      (P, k) parameter directions
        U[j] = jvp(stacked(., pool), A[:, j])          one JVP per eigenpair
        U[j] /= sqrt(L * evals[j])                     Nystrom scaling
        U[j] /= sqrt(pmean(U[j]**2))                   unit norm, pool measure

    Returns (evals, U, A, scale, info) with U of shape (k_used, E*M) and
    `scale` the per-row product of the two scalings (A[:, j] evaluated at
    another theta needs the same scale to be comparable).
    """
    pool = jnp.asarray(pool)
    m = int(pool.shape[0])
    L = int(min(L, m))
    flat, unravel = ravel_pytree(params)

    def r_point(p, z):
        return stacked(p, z[None, :])                       # (E,)

    jac = jax.jit(jax.vmap(
        lambda p, z: jax.jacrev(lambda q: r_point(q, z))(p), in_axes=(None, 0)))
    jvp_dir = jax.jit(lambda p, X, v: jax.jvp(lambda q: stacked(q, X),
                                              (p,), (unravel(v),))[1])

    Z = pool[:L]
    rows = []
    for i in range(0, L, chunk):
        j = jac(params, Z[i:i + chunk])                     # pytree, leaves (c, E, ...)
        leaves = jax.tree_util.tree_leaves(j)
        c, e = leaves[0].shape[0], leaves[0].shape[1]
        rows.append(np.concatenate(
            [np.asarray(l).reshape(c * e, -1) for l in leaves], axis=1))
    G = np.concatenate(rows, axis=0)                        # (L*E, P)

    K_LL = (G @ G.T) / float(L)
    evals, V = np.linalg.eigh(K_LL)
    evals, V = evals[::-1][:k].copy(), V[:, ::-1][:, :k].copy()
    keep = evals > eig_tol * max(float(evals[0]), 0.0)
    evals, V = evals[keep], V[:, keep]
    A = G.T @ V                                             # (P, k_used)

    U = np.stack([np.asarray(jvp_dir(params, pool, jnp.asarray(A[:, j])))
                  for j in range(len(evals))])              # (k_used, E*M)
    s1 = 1.0 / np.sqrt(float(L) * evals[:, None])
    U = U * s1
    s2 = 1.0 / np.sqrt(np.maximum((U ** 2).sum(axis=1, keepdims=True) / m, 1e-300))
    U = U * s2
    scale = (s1 * s2).ravel()                               # (k_used,)

    info = {"L": L, "k": int(k), "k_used": int(len(evals)),
            "top_eval": float(evals[0]),
            "spectral_flatness": float(evals[-1] / evals[0]),
            "n_params": int(flat.size), "n_families": int(G.shape[0] // L)}
    return evals, U, A, scale, info

def leverage_from(evals, U, lam, n_points):
    """(per-point ridge leverage, d_lam) at ridge level `lam`."""
    filt = evals / (evals + lam)
    lev_rows = (filt[:, None] * U ** 2).sum(0)              # (E*M,)
    lev = np.asarray(per_point(jnp.asarray(lev_rows), n_points))
    return lev, float(filt.sum())


# ------------------------------------------------- Christoffel functions
# The scores K_out and K_feat of SLED, computed exactly (thin SVD of the
# feature matrix on the pool, no ridge, no landmarks). The numerical rank keeps
# the singular values above CHR_RTOL times the largest one. The scores are row
# leverages, so they sum to the rank; the density q uses g / mean(g), on which
# the scale has no effect.

def output_layer_key(P):
    """The parameters that map the last hidden features to the outputs: the
    kernel `pi_init` of the archs built with use_pi_init (no bias), else the
    highest-numbered Dense layer (kernel and bias)."""
    if "pi_init" in P:
        return "pi_init"
    dense = [k for k in P if k.startswith("Dense_")]
    return max(dense, key=lambda s_: int(s_.split("_")[1]))

def christoffel_features(model, params, X, chunk=8192, rtol=CHR_RTOL):
    """K_feat on the pool X: the Christoffel function of the span of the last
    hidden features h(x) at params, and of the constant where the output layer
    has a bias (the score of CAS4DL, Adcock, Cardenas and Dexter 2022), i.e.
    the row leverage of the (M, width [+ 1]) matrix [h(x_j) (, 1)]. h(x) is
    the gradient of u_net with respect to the output layer's kernel (its one
    nonzero column, u = h . W[:, 0] (+ b[0])), so u_net applies each
    benchmark's input scaling. Returns (scores (M,), rank)."""
    P = params["params"]
    last = output_layer_key(P)
    p_last = P[last]

    def u_of(pl, row):
        p = dict(params)
        p["params"] = dict(P)
        p["params"][last] = pl
        return model.u_net(p, *[row[i] for i in range(row.shape[0])])

    def _feat(row):
        gr = jax.grad(u_of)(p_last, row)
        gk = gr["kernel"] if hasattr(gr, "keys") else gr      # Dense output layer | pi_init kernel
        return gk.sum(axis=1)                                  # the one nonzero column: h(x)

    feat = jax.jit(jax.vmap(_feat))
    X = jnp.asarray(X)
    H = np.concatenate([np.asarray(feat(X[i:i + chunk]), dtype=np.float64)
                        for i in range(0, int(X.shape[0]), chunk)])
    has_bias = hasattr(p_last, "keys") and "bias" in p_last
    Phi = np.concatenate([H, np.ones((H.shape[0], 1))], axis=1) if has_bias else H
    U, S, _ = np.linalg.svd(Phi, full_matrices=False)
    r = int(np.sum(S > rtol * S[0]))
    return np.sum(U[:, :r] ** 2, axis=1), r

def christoffel_output_block(stacked, params, X, chunk=2048, rtol=CHR_RTOL):
    """K_out on the pool X: the Christoffel function of the span of the
    output-layer block of the stacked residual Jacobian, rows
    sqrt(w_e) d r_e(x) / d theta_out (theta_out: the parameters of
    output_layer_key, all outputs), i.e. the row leverage of that
    (E M, n_out) matrix, summed over each point's E rows as per_point does for
    the leverage. Returns (scores (M,), rank)."""
    P = params["params"]
    last = output_layer_key(P)
    flat_last, unravel_last = ravel_pytree(P[last])

    def f(v, Xc):
        p = dict(params)
        p["params"] = dict(P)
        p["params"][last] = unravel_last(v)
        return stacked(p, Xc)

    jac = jax.jit(jax.jacfwd(f))
    X = jnp.asarray(X)
    M = int(X.shape[0])
    blocks = []
    for i in range(0, M, chunk):
        Xc = X[i:i + chunk]
        nc = int(Xc.shape[0])
        J = np.asarray(jac(flat_last, Xc), dtype=np.float64)        # (E nc, n_out), family-major
        blocks.append(J.reshape(J.shape[0] // nc, nc, J.shape[1]))
    E = blocks[0].shape[0]
    J_all = np.concatenate([b.reshape(E * b.shape[1], -1) for b in blocks])   # chunk-major rows
    U, S, _ = np.linalg.svd(J_all, full_matrices=False)
    r = int(np.sum(S > rtol * S[0]))
    row_lev = np.sum(U[:, :r] ** 2, axis=1)
    out, o = np.empty(M), 0
    for b in blocks:                                          # per point: sum over its E rows
        nc = b.shape[1]
        out[o:o + nc] = row_lev[E * o:E * (o + nc)].reshape(E, nc).sum(axis=0)
        o += nc
    return out, r


# ---------------------------------------------------------- PINNACLE

def pinnacle_embedding(stacked, params, pool, L=NYS_L, eig_tol=PIN_EIG_TOL,
                       chunk=GRAD_CHUNK, chunk_elems=2 ** 25):
    """PINNACLE's convergence-degree embedding of every pool point.

    `stacked(params, X) -> (E*N,)` is the stacked residual (family-major, E = 1
    for a single-residual model). Landmarks Z_ref are the FIRST L pool points
    (i.i.d. uniform, as the landmarks of the Nystrom estimate); G (L*E, P) holds their per-row
    parameter gradients, Theta_ref = G G^T is the landmark eNTK Gram with
    eigenpairs (lt_i, v_i), and every eigenpair with lt_i > eig_tol * lt_1 is
    kept (the released code of PINNACLE truncates nothing either). A pool point z embeds as

        P_i(z) = lt_i^{-1/2} v_i^T Theta(Z_ref, z) r(z)
               = lt_i^{-1/2} v_i^T G g(z),   g(z) = grad_theta 1/2 ||r(z)||^2

    i.e. the sum of the embeddings of the point's E residual rows, because a
    selected point brings all E rows into the loss. ||P(z)||^2 is the pointwise
    convergence degree alpha(z), ||sum_{z in Z} P(z)||^2 the set's alpha(Z).
    One per-point gradient per pool point (not one JVP per eigenpair) is what
    makes keeping all eigenpairs affordable. Returns (P (M, k_used) on device,
    evals, info).
    """
    pool = jnp.asarray(pool)
    m = int(pool.shape[0])
    L = int(min(L, m))
    flat, unravel = ravel_pytree(params)
    n_par = int(flat.size)

    jac_rows = jax.jit(jax.vmap(
        lambda q, z: jax.jacrev(lambda q_: stacked(unravel(q_), z[None, :]))(q),
        in_axes=(None, 0)))                                        # (c, E, P)
    loss_grad = jax.jit(jax.vmap(
        lambda q, z: jax.grad(
            lambda q_: 0.5 * jnp.sum(stacked(unravel(q_), z[None, :]) ** 2))(q),
        in_axes=(None, 0)))                                        # (c, P)

    Z = pool[:L]
    G = np.concatenate([np.asarray(jac_rows(flat, Z[i:i + chunk])).reshape(-1, n_par)
                        for i in range(0, L, chunk)], axis=0)       # (L*E, P)
    evals, V = np.linalg.eigh(G @ G.T)
    evals, V = evals[::-1].copy(), V[:, ::-1].copy()               # descending
    keep = evals > eig_tol * max(float(evals[0]), 0.0)
    evals, V = evals[keep], V[:, keep]
    W = jnp.asarray((V.T @ G) / np.sqrt(evals)[:, None])           # (k, P)

    c = max(1, min(m, int(chunk_elems) // n_par))
    pad = (-m) % c                                                 # one compiled shape
    X = jnp.concatenate([pool, pool[:pad]], axis=0) if pad else pool
    P = jnp.concatenate([loss_grad(flat, X[i:i + c]) @ W.T
                         for i in range(0, m + pad, c)], axis=0)[:m]
    P = jnp.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    return P, evals, {"L": L, "k_used": int(len(evals)),
                      "n_families": int(G.shape[0] // L), "n_params": n_par,
                      "eig_tol": float(eig_tol), "top_eval": float(evals[0]),
                      "spectral_flatness": float(evals[-1] / evals[0])}

@partial(jit, static_argnums=(1, 2))
def kmeanspp_greedy(X, n, n_trials, key):
    """Greedy K-means++ seeding of the rows of X on device: the algorithm of
    sklearn.cluster.kmeans_plusplus, which the PINNACLE code calls.

    First centre uniform; every further step draws `n_trials` candidates with
    probability ~ D^2 (squared distance to the nearest centre chosen so far) and
    keeps the one that lowers the potential sum D^2 the most. Returns the n row
    indices in the order they were chosen. A chosen row's D is set to exactly 0,
    so it is never drawn again; should every remaining row coincide with a
    centre, the draw continues uniformly over the rows not yet taken.
    """
    M = X.shape[0]
    sq = jnp.sum(X * X, axis=1)

    def dist_to(rows):                                  # (len(rows), M)
        return jnp.maximum(sq[None, :] + sq[rows][:, None] - 2.0 * (X[rows] @ X.T),
                           0.0)

    key, k0 = random.split(key)
    c0 = random.randint(k0, (1,), 0, M)
    D = dist_to(c0)[0].at[c0[0]].set(0.0)
    taken = jnp.zeros(M, dtype=bool).at[c0[0]].set(True)
    idx = jnp.zeros(n, dtype=jnp.int32).at[0].set(c0[0].astype(jnp.int32))

    def body(t, carry):
        D, taken, idx, key = carry
        key, sub = random.split(key)
        w = jnp.where(jnp.sum(D) > 0, D, jnp.where(taken, 0.0, 1.0))
        cdf = jnp.cumsum(w)
        u = random.uniform(sub, (n_trials,), dtype=cdf.dtype) * cdf[-1]
        cand = jnp.clip(jnp.searchsorted(cdf, u), 0, M - 1)
        Dc = jnp.minimum(D[None, :], dist_to(cand))
        Dc = Dc.at[jnp.arange(n_trials), cand].set(0.0)
        best = jnp.argmin(jnp.sum(Dc, axis=1))
        c = cand[best]
        return Dc[best], taken.at[c].set(True), idx.at[t].set(c.astype(jnp.int32)), key

    _, _, idx, _ = lax.fori_loop(1, n, body, (D, taken, idx, key))
    return idx


# --------------------------------------------------- SLED's transport

def grid_pool(dom, M, seed):
    """Stratified candidate pool: one uniform point in each of M = 2^m congruent
    cells of the box `dom`.

    The cells split the axes dyadically (the first axes get the spare bits). The
    pool comes in random order, so its first L points are a random subset, as
    the Nystrom landmarks need. Returns (pool (M, d), shape, pool_of_cell):
    `shape` is the cell grid and pool_of_cell[c] the pool index of cell c
    (C order), so that values[pool_of_cell].reshape(shape) lays one value per
    pool point out on the grid."""
    dom = np.asarray(dom, dtype=np.float64)
    d = dom.shape[0]
    tot = int(round(np.log2(M)))
    if 2 ** tot != int(M):
        raise ValueError(f"grid_pool needs a power-of-two pool size, got {M}")
    bits = [tot // d + (1 if i < tot % d else 0) for i in range(d)]
    shape = np.array([2 ** b for b in bits], dtype=np.int64)
    lo, width = dom[:, 0], dom[:, 1] - dom[:, 0]
    rng = np.random.default_rng([int(seed), 7919])
    cells = np.stack(np.meshgrid(*[np.arange(s_) for s_ in shape], indexing="ij"),
                     axis=-1).reshape(-1, d)
    cells = cells[rng.permutation(int(M))]              # cell multi-index of pool point i
    pool = lo + (cells + rng.random((int(M), d))) / shape * width
    pool_of_cell = np.empty(int(M), dtype=np.int64)
    pool_of_cell[np.ravel_multi_index(tuple(cells.T), tuple(shape))] = np.arange(int(M))
    return pool, tuple(int(v) for v in shape), pool_of_cell

def _pl_inverse(v, u):
    """Inverse CDF of piecewise-linear densities on [0, 1], one per row.

    v (N, n) holds the nodal values at the cell centres (j + 1/2)/n; the density
    is linear between neighbouring centres and constant on the two half cells at
    the ends, so its integral is mean(v). u (N,) in [0, 1). Returns
    (x (N,), density at x divided by mean(v))."""
    v = np.maximum(np.asarray(v, dtype=np.float64), 1e-300)
    N, n = v.shape
    h = 1.0 / n
    left = np.concatenate([v[:, :1], v], axis=1)        # (N, n + 1) value at a segment's left end
    right = np.concatenate([v, v[:, -1:]], axis=1)      # ... and at its right end
    seg_len = np.full(n + 1, h)
    seg_len[0] = seg_len[-1] = 0.5 * h
    mass = 0.5 * (left + right) * seg_len[None, :]
    c = np.cumsum(mass, axis=1)
    tot = c[:, -1]
    t = np.asarray(u, dtype=np.float64) * tot
    j = np.minimum((c <= t[:, None]).sum(axis=1), n)    # the segment that holds the quantile
    rows = np.arange(N)
    prev = np.where(j > 0, c[rows, np.maximum(j - 1, 0)], 0.0)
    r = np.clip(t - prev, 0.0, None)
    a, b, hl = left[rows, j], right[rows, j], seg_len[j]
    slope = (b - a) / hl
    disc = np.sqrt(np.maximum(a * a + 2.0 * slope * r, 0.0))
    tau = np.where(np.abs(slope) > 1e-12 * (a + b) / hl,
                   (disc - a) / np.where(slope == 0, 1.0, slope), r / a)
    tau = np.clip(tau, 0.0, hl)
    start = np.where(j == 0, 0.0, (j - 0.5) * h)
    x = np.clip(start + tau, 0.0, 1.0 - 1e-15)
    return x, (a + slope * tau) / tot

def _pl_interp(A, x):
    """Rows of the piecewise-linear interpolant along axis 1 of A (N, n, ...) at
    x (N,): nodes at the cell centres, constant beyond the first and last one."""
    n = A.shape[1]
    if n == 1:
        return A[:, 0]
    s_ = np.clip(np.asarray(x) * n - 0.5, 0.0, n - 1.0)
    j = np.minimum(np.floor(s_).astype(np.int64), n - 2)
    w = (s_ - j).reshape((-1,) + (1,) * (A.ndim - 2))
    rows = np.arange(A.shape[0])
    return (1.0 - w) * A[rows, j] + w * A[rows, j + 1]

def multilinear_transport(Q, u):
    """Push points u (N, d) of the unit cube through the inverse Rosenblatt map
    of the density that interpolates the cell values Q multilinearly.

    Q has one value per cell of a regular grid on [0, 1]^d (any positive scale);
    the density takes these values at the cell centres, is multilinear between
    them and constant in the half cells at the boundary, hence continuous. The
    map sends coordinate a through the inverse CDF of its conditional density
    given the coordinates before it, so uniform points become points with that
    density and a low-discrepancy set stays one piece: no point is drawn at
    random. Returns (x (N, d) in [0, 1)^d, q(x) with unit mean)."""
    Q = np.asarray(Q, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    N, d = u.shape
    if Q.ndim != d:
        raise ValueError("multilinear_transport: Q and u disagree on the dimension")
    x = np.empty_like(u)
    A = None                              # (N, n_a, ...) nodal values given x_0 .. x_{a-1}
    dens = np.ones(N)
    for a in range(d):
        if a == 0:
            marg = Q.mean(axis=tuple(range(1, d))) if d > 1 else Q
            v = np.broadcast_to(marg, (N,) + marg.shape)
        else:
            v = A.mean(axis=tuple(range(2, A.ndim))) if A.ndim > 2 else A
        x[:, a], rel = _pl_inverse(v, u[:, a])
        dens = dens * rel
        if a + 1 < d:
            if a == 0:
                # Q along its first axis at x_0, without N copies of Q
                n0 = Q.shape[0]
                s0 = np.clip(x[:, 0] * n0 - 0.5, 0.0, n0 - 1.0)
                j0 = np.minimum(np.floor(s0).astype(np.int64), max(n0 - 2, 0))
                w0 = (s0 - j0).reshape((-1,) + (1,) * (Q.ndim - 1))
                A = (1.0 - w0) * Q[j0] + w0 * Q[np.minimum(j0 + 1, n0 - 1)]
            else:
                A = _pl_interp(A, x[:, a])
    return x, dens
