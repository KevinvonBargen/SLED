"""Training: pre-training (SOAP on points redrawn at every iteration) and the QN phase (SSBroyden
on a collocation set), the pre-trained checkpoints, the run record of a QN phase and the study
driver of the benchmarks' study scripts."""
import datetime
import hashlib
import json
import os
import pickle
import time
from jax import vmap
import jax
import jax.numpy as jnp
import numpy as np
import optax

from functools import partial

import ml_collections
import wandb
import pipeline
from pipeline.collocation_tools import raw_residual_fn
from pipeline.domain_importance_adapt import (get_sampler, get_qn_sampler, UniformSampler,
                                              WEIGHT_CONVENTION)

from pipeline.log_utils import Logger
from pipeline.loss_balancing import create_loss_balancer, FixedBalancer


def first_order_step(model, sampler, config, step, first_order_steps, balancer):
    """One pre-training iteration: the current points, one optimizer step, the loss weights
    from the gradient norms every config.weighting.update_every_steps iterations, and the next
    points (sampler.resample)."""
    batch = next(sampler)

    if step == 1:
        balancer.init(model, model.state.params, batch, model.state.point_weights)

    model.state = model.step(model.state, batch, model.state.point_weights)

    # Update weights at the correct interval (skip last step to avoid a wasted update)
    if step % config.weighting.update_every_steps == 0 and step < first_order_steps - 1:
        new_weights = balancer.update(model, model.state.params, batch, model.state.point_weights, model.state.weights)
        model.state = model.state.replace(weights=new_weights)

    if hasattr(sampler, "resample"):
        sampler.resample(model, model.state.params, model.state.weights)

    return model, batch, sampler

def log_step(model, config, step, batch, evaluator, logger, start_time):
    """Log the evaluator's record every config.logging.log_every_steps pre-training iterations."""
    if jax.process_index() == 0:
        if step % config.logging.log_every_steps == 0:
            log_dict = evaluator(model.state, batch)
            wandb.log(log_dict, step)
            end_time = time.time()
            logger.log_iter(step, start_time, end_time, log_dict)
    return logger

def qn_refresh_every(config):
    """Redraw period of the collocation set (config.qn_set.refresh_every), None for a set that
    is kept fixed for the whole QN phase."""
    qn = config.qn_set if "qn_set" in config else None
    if qn is None or "refresh_every" not in qn or qn.refresh_every is None:
        return None
    return int(qn.refresh_every)


def qn_memory_rule(config):
    """What a redraw does to the curvature memory of SSBroyden: "kept" (the default) or "pd"
    (config.qn_set.memory = "pd": the PD rule, see pd_rebase_state)."""
    qn = config.qn_set if "qn_set" in config else None
    rule = str(qn.memory) if qn is not None and "memory" in qn and qn.memory is not None else "kept"
    if rule not in ("kept", "pd"):
        raise ValueError(f"unknown memory rule qn_set.memory = {rule!r} (kept | pd)")
    return rule


def pd_rebase_state(opt, opt_state, params):
    """The PD rule: at a redraw the inverse-Hessian approximation is replaced by its symmetric
    part, H <- (H + H^T) / 2, and kept if its Cholesky factor exists (gamma and the counters kept
    too); otherwise the optimizer is re-initialised (opt.init: H = I, gamma = 1, counters 0).
    JAX's Cholesky returns NaN on failure, it does not raise. Returns (opt_state, ok)."""
    H = 0.5 * (opt_state.Hk + opt_state.Hk.T)
    ok = bool(~jnp.any(jnp.isnan(jnp.linalg.cholesky(H))))
    return (opt_state._replace(Hk=H) if ok else opt.init(params)), ok


def second_order_step(model, config, batch, step_offset, evaluator,
                      logger, log, max_iter, refresh_sampler=None):
    """The QN phase: at most max_iter SSBroyden iterations on the collocation set `batch` with
    the point weights of model.state. With config.qn_set.refresh_every = p, `refresh_sampler`
    builds the set anew at the current parameters every p iterations (at p, 2p, ... < max_iter,
    with the seed seed + 100,003 k at the k-th redraw), and the memory rule
    (config.qn_set.memory) decides what happens to the curvature memory. Returns
    (model_state, logger, iterations done); the phase ends early on a non-finite loss (the
    parameters before that iteration are returned) or after MAX_FAIL iterations in a row without
    a decrease of the loss."""

    def qn_log(params, i, logger, log, batch, start_time):
        if jax.process_index() == 0 and log:
            state = model_state.replace(params=params)
            log_dict = evaluator(state, batch)
            wandb.log(log_dict, i)
            end_time = time.time()
            logger.log_iter(i, start_time, end_time, log_dict)
        return logger

    @partial(jax.jit,)
    def qn_update(params, opt_state, loss, grads, weights, batch, point_weights):

        value_fn = lambda p: model.loss(p, weights, batch, point_weights)

        updates, opt_state = opt.update(
            grads, opt_state, params,
            value=loss, grad=grads, value_fn=value_fn
        )
        params_new = optax.apply_updates(params, updates)

        return params_new, opt_state

    model_state = model.state
    weights = model.state.weights
    params = model.state.params
    point_weights = model.state.point_weights

    opt = get_quasi_newton_opt(config.optim.optimizer)
    opt_state = opt.init(params)

    rf_period = qn_refresh_every(config)
    rf_enabled = rf_period is not None
    memory = qn_memory_rule(config)
    n_restarts = n_skips = 0        # SSBroyden's counters over the windows between resets
    if rf_enabled and refresh_sampler is None:
        raise ValueError("qn_set.refresh_every requires second_order_step(refresh_sampler=...)")

    if hasattr(evaluator, "on_qn_start"):
        evaluator.on_qn_start(params, batch, point_weights)

    # redraws happen at i = period, 2*period, ... < max_iter (never at the
    # first or the last iteration), so a run of T iterations sees (T - 1) // period of them
    for i in range(max_iter):
        if rf_enabled and i > 0 and i % rf_period == 0:
            t_rf = time.time()
            batch = refresh_sampler.resample(
                model, params, weights,
                seed=config.seed + 100_003 * (i // rf_period),
                step=i)                             # the QN iteration of the redraw
            point_weights = refresh_sampler.get_lambdas()
            # the logged per-loss series reads model_state, so the served
            # weights must follow the set that is actually being optimized
            model_state = model_state.update_point_weights(point_weights=point_weights)
            pd_ok = None
            if memory == "pd":
                c_reset = int(getattr(opt_state, "n_reset", 0))
                c_skip = int(getattr(opt_state, "n_skip", 0))
                opt_state, pd_ok = pd_rebase_state(opt, opt_state, params)
                if not pd_ok:               # the state of a reset: its counters start again
                    n_restarts += c_reset
                    n_skips += c_skip
            if hasattr(evaluator, "on_qn_refresh"):
                info = {k: v for k, v in refresh_sampler.info.items() if k != "omega"}
                evaluator.on_qn_refresh(step_offset + i,
                                        {**info, "qn_step": i,
                                         **({"pd_ok": bool(pd_ok)} if pd_ok is not None else {}),
                                         "resample_s": time.time() - t_rf})

        start_time = time.time()
        loss, grads = jax.value_and_grad(model.loss)(params, weights, batch, point_weights)

        params_new, opt_state_new = qn_update(params, opt_state, loss, grads, weights, batch, point_weights)
        # the loss after the update; a non-finite loss ends the QN phase
        loss_new = model.loss(params_new, weights, batch, point_weights)
        if not jnp.isfinite(loss_new):
            print(f"NaN loss detected at iteration {i}. Stopping optimization.")
            return model.state.replace(params=params), logger, i
        else:
            params = params_new
            opt_state = opt_state_new
        if (i + 1) % config.logging.log_every_steps == 0:
            qn_log(params, i+step_offset, logger, log, batch, start_time)
        if hasattr(opt_state, 'failed') and opt_state.failed:
            print(f"Terminating at iteration {i} due to failure in line search.")
            break

    print(f"[qn] SSBroyden: {n_restarts + int(opt_state.n_reset)} memory restarts, "
          f"{n_skips + int(opt_state.n_skip)} skipped H updates in {i + 1} iterations"
          + (" (PD rule at every redraw)" if memory == "pd" else ""))

    # iterations done counts COMPLETED iterations, so a full run returns max_iter and
    # anything less marks the QN phase as ended early (see OffBatchTracker.on_qn_end)
    return model_state.replace(params=params), logger, i + 1


def get_quasi_newton_opt(optimizer_name):
    """The QN optimizer of the name ("Soap_SSBroyden2": SOAP in pre-training, then SSBroyden):
    broyden.broyden, the self-scaled Broyden update with scale-free safeguards (a failed line
    search restarts the memory instead of writing a NaN Hessian and ending the phase)."""
    if not any(f"Broyden{k}" in optimizer_name for k in "123"):
        raise ValueError(f"Unknown optimizer: {optimizer_name} (expected e.g. Soap_SSBroyden2)")
    from pipeline.broyden import broyden
    return broyden(c1=1e-4, c2=0.9)

def make_domain(axes, axis_order):
    """
    Construct domain array [[min, max], ...] in fixed axis order.

    Parameters
    ----------
    axes : dict
        Mapping axis name -> coordinate array ("coords": an (N, d) array of points, one
        column per spatial axis)
    axis_order : tuple
        Desired axis ordering, e.g. ("t", "x", "y")

    Returns
    -------
    domain : jnp.ndarray, shape e.g. (ndim, 2)
    """
    bounds = []

    for axis in axis_order:
        if axis not in axes:
            continue

        arr = axes[axis]
        if axis == 'coords':
            for i in range(arr.shape[1]):
                min_axis = jnp.min(arr[:, i])
                max_axis = jnp.max(arr[:, i])
                bounds.append(jnp.array([min_axis, max_axis]))
        else:
            a0 = arr[0]
            a1 = arr[-1]
            bounds.append(jnp.array([a0, a1]))

    return jnp.stack(bounds)

def make_initial_dict(sol_dict: dict[str, jnp.ndarray], axes_dict: dict[str, jnp.ndarray] = None):
    """
    Construct initial condition dictionary from solution dictionary.
    If no time axis is present, return None.
    """
    if "t" not in axes_dict:
        return None
    
    make_initial_dict = {}
    for key, val in sol_dict.items():
        make_initial_dict[key + "0"] = val[0, ...]
    return make_initial_dict

def find_pi_init(tree):
    """The `pi_init` kernel inside a (restored) param tree, if the arch has one:
    use_pi_init archs grow an extra output kernel, so a model restored from a
    checkpoint must be rebuilt WITH it (config.arch.pi_init) or the tree will
    not match apply_fn."""
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k == "pi_init" and not isinstance(v, dict):
                return v
            hit = find_pi_init(v)
            if hit is not None:
                return hit
    return None


def physics_informed_init(config, axes_dict, initial_dict, pde_params_dict, model_cls):
    """
    Perform physics-informed initialization for the given model.
    Parameters
    ----------
    config : ml_collections.ConfigDict
        Configuration dictionary.
    axes_dict : dict
        Dictionary of axes arrays.
    initial_dict : dict
        Dictionary of initial condition arrays.
    pde_params_dict : dict
        Dictionary of PDE parameters.
    model_cls : class
        Model class to instantiate.

    The fit uses every config.pi_init_stride-th time of the reference grid (default 10).
    """
    print("Use physics-informed initialization...")
    if hasattr(config, "pi_init_stride"):
        time_stride = config.pi_init_stride
    else:
        time_stride = 10

    config.arch.pi_init = None  # reset any existing pi_init
    # Build the model
    model = model_cls(config=config, axes_dict=axes_dict, initial_dict=initial_dict, pde_params_dict=pde_params_dict)
    params = model.state.params

    # Build the inputs for the feature matrix
    t = axes_dict["t"][::time_stride]
    t_scaled = t / t[-1]

    # Spatial axes (everything except time)
    spatial_axes = [k for k in axes_dict.keys() if k != "t"]
    # only do if coords is not in spatial_axes
    spatial_grids = [axes_dict[k] for k in spatial_axes]
    
    # build inputs
    if 'coords' in spatial_axes:
        coords = axes_dict['coords']                # (N_coords, d)
        N_t = t_scaled.shape[0]
        N_coords = coords.shape[0]

        t_rep = jnp.repeat(t_scaled, repeats=N_coords)     # (N_t*N_coords,)
        coords_rep = jnp.tile(coords, (N_t, 1))            # (N_t*N_coords, d)

        inputs = jnp.concatenate([t_rep[:, None], coords_rep], axis=1)  # (N_t*N_coords, 1+d)
    else:
        # Meshgrid over all axes (independent spatial axes)
        mesh = jnp.meshgrid(t_scaled, *spatial_grids, indexing="ij")
        inputs = jnp.stack([m.reshape(-1) for m in mesh], axis=1)       # (N_samples, 1+ndim)

    N_samples = inputs.shape[0]

    # build targets
    field_names = list(initial_dict.keys())
    targets_cols = []

    if 'coords' in spatial_axes:
        # fields should be defined on coords: (N_coords,) or (N_coords, k)
        for name in field_names:
            field = jnp.asarray(initial_dict[name])

            if field.shape[0] != N_coords:
                raise ValueError(
                    f"Field '{name}' first dim must be N_coords={N_coords}, got {field.shape}."
                )

            # replicate across time in time-major order: [t0 all coords, t1 all coords, ...]
            if field.ndim == 1:
                col = jnp.tile(field, (N_t,))              # (N_t*N_coords,)
                targets_cols.append(col)
            else:
                # vector-valued per coord: (N_coords, k) -> (N_t*N_coords, k)
                col = jnp.tile(field, (N_t, 1))            # (N_t*N_coords, k): k target columns
                targets_cols.append(col)

        # stack targets: scalar fields -> (N_samples, n_fields)
        # vector fields -> concatenate their columns
        stacked = []
        for col in targets_cols:
            if col.ndim == 1:
                stacked.append(col[:, None])
            else:
                stacked.append(col)  # (N_samples, k)
        targets = jnp.concatenate(stacked, axis=1)

    else:
        # grid case: field shaped (Nx, Ny, ...)
        for name in field_names:
            field = jnp.asarray(initial_dict[name])
            tiled = jnp.tile(field, (t_scaled.shape[0],) + (1,) * field.ndim)
            targets_cols.append(tiled.reshape(-1))          # (N_samples,)

        targets = jnp.stack(targets_cols, axis=1)           # (N_samples, n_fields)

    # final sanity check
    if targets.shape[0] != N_samples:
        raise ValueError(f"targets has {targets.shape[0]} rows, but inputs has {N_samples} rows.")

    # Compute feature matrix
    feat_matrix, _ = vmap(model.state.apply_fn, (None, 0))(params, inputs)

    # Solve for coefficients using least squares
    coeffs = []
    for i in range(targets.shape[1]):
        c, res, rank, s = jnp.linalg.lstsq(
            feat_matrix,
            targets[:, i],
            rcond=None,
        )
        coeffs.append(c)

        print(
            f"PI-init residual field {i}:",
            res if res.size > 0 else "rank-deficient",
        )

    coeffs = jnp.stack(coeffs, axis=1)
    # Set the pi_init in the config
    config.arch.pi_init = coeffs 

    del model, params 

    model = model_cls(config=config, axes_dict=axes_dict, initial_dict=initial_dict, pde_params_dict=pde_params_dict)
    return model

def train_and_evaluate(config: ml_collections.ConfigDict,
                        first_order_steps: int,
                        second_order_steps: int,
                        model: pipeline.models.PINN,
                        samplers,
                        evaluator: pipeline.evaluator.BaseEvaluator,
                        step_offset: int,
                        logger: Logger,
                        log: bool = True,
                        balancer=None,
                        dom=None):
    """Pre-training (first_order_steps iterations) and the QN phase (at most
    second_order_steps iterations) of `model`; `dom` is the domain box, which the
    collocation set of the QN phase (config.qn_set) needs."""
    if balancer is None:
        balancer = create_loss_balancer(config, dict(config.weighting.init_weights))

    if first_order_steps > 0:
        print(f"Pre-training: {first_order_steps} iterations...")

        for step in range(1, first_order_steps+1):
            start_time = time.time()
            model, batch, samplers = first_order_step(model, samplers, config, step, first_order_steps, balancer)

            if log:
                logger = log_step(model, config, step + step_offset, batch, evaluator, logger, start_time)

        step_offset += first_order_steps

    stats = jax.local_devices()[0].memory_stats()
    if stats:                                   # None on CPU backends
        peak_gib = stats['peak_bytes_in_use'] / 1024**3
        print(f"Peak GPU memory usage: {peak_gib:.2f} GiB")
    if second_order_steps > 0:
        balancer = FixedBalancer()  # the loss weights are fixed in the QN phase
        print(f"QN phase: at most {second_order_steps} iterations...")
        if hasattr(samplers, "resample"):
            samplers.resample(model, model.state.params, model.state.weights)
        batch = next(samplers)

        # The collocation set of the QN phase: config.qn_set selects its rule
        # (domain_importance_adapt.get_qn_sampler); without a qn_set section the
        # QN phase keeps the points drawn above.
        qn_sampler = get_qn_sampler(config, dom, n=int(batch.shape[0]))
        refresh_sampler = None
        if qn_sampler is not None:
            qn_sampler.resample(model, model.state.params, model.state.weights)
            batch = next(qn_sampler)
            # served weights are sqrt(omega): the loss squares point weights
            model.state = model.state.update_point_weights(
                point_weights=qn_sampler.get_lambdas()
            )
            # let an instrumented evaluator record the construction of the set
            if hasattr(evaluator, "on_qn_set_info"):
                evaluator.on_qn_set_info(qn_sampler.info)
            if qn_refresh_every(config) is not None:
                # a redraw builds the set with the same rule and settings; the
                # QN loop passes the seed of every redraw
                refresh_sampler = qn_sampler
        model.state, logger, steps_done = \
                second_order_step(model=model,
                                config=config,
                                batch=batch,
                                step_offset=step_offset,
                                evaluator=evaluator,
                                logger=logger,
                                log=log,
                                max_iter=second_order_steps,
                                refresh_sampler=refresh_sampler)
        if hasattr(evaluator, "on_qn_end"):     # an early end is data
            evaluator.on_qn_end(steps_done)
        step_offset += steps_done

    stats = jax.local_devices()[0].memory_stats()
    if stats:                                   # None on CPU backends
        peak_gib = stats['peak_bytes_in_use'] / 1024**3
        print(f"Peak GPU memory usage: {peak_gib:.2f} GiB")

    return model, step_offset, logger


def init_and_train_and_evaluate(config: ml_collections.ConfigDict,
                                dataset_fn,
                                model_cls,
                                evaluator_cls,
                                log=True,
                                restore=None):
    """Single-shot training: build the model (physics-informed init if
    configured), pre-training, then the QN phase on the collocation set of
    config.qn_set. `restore` = {"params", "weights", "first_order_steps"} skips the
    model init and pre-training and starts the QN phase from these pre-trained
    parameters (the collocation set is then built at the restored parameters)."""
    # Initialize W&B
    wandb_config = config.wandb
    if log:
        wandb.init(project=wandb_config.project, name=wandb_config.name, reinit=True)

    # Initialize logger
    logger = Logger()

    # Get the dataset, the domain and the initial condition points

    sol_dict, axes_dict, axis_order, pde_params_dict = dataset_fn()


    dom = make_domain(axes_dict, axis_order)
    initial_dict = make_initial_dict(sol_dict, axes_dict=axes_dict)

    # Initialize the sampler
    res_sampler = get_sampler(config, dom)

    # Initialize the model
    first_order_steps, step_offset = config.optim.first_order_steps, 0
    if restore is not None:
        params = jax.tree_util.tree_map(jnp.asarray, restore["params"])
        pi = find_pi_init(params)
        if pi is not None:
            config.arch.pi_init = jnp.asarray(pi)
        model = model_cls(config=config, axes_dict=axes_dict,
                          initial_dict=initial_dict, pde_params_dict=pde_params_dict)
        weights = {k: jnp.asarray(v) for k, v in restore["weights"].items()}
        model.state = model.state.replace(params=params, weights=weights)
        first_order_steps, step_offset = 0, int(restore.get("first_order_steps", 0))
    elif hasattr(config, "use_pi_init") and config.use_pi_init:
        model = physics_informed_init(config, axes_dict, initial_dict, pde_params_dict,
                                            model_cls)
    else:
        model = model_cls(config=config, axes_dict=axes_dict,
                        initial_dict=initial_dict, pde_params_dict=pde_params_dict)

    #print number of trainable parameters
    num_params = sum(x.size for x in jax.tree_util.tree_leaves(model.state.params))
    print(f"Number of trainable parameters: {num_params}")
    # Initialize evaluator
    evaluator = evaluator_cls(config=config, model=model, sol_dict=sol_dict)


    # train and evaluate
    model, _, logger = train_and_evaluate(config=config,
                                            first_order_steps=first_order_steps,
                                            second_order_steps=config.optim.second_order_steps,
                                            model=model,
                                            samplers=res_sampler,
                                            evaluator=evaluator,
                                            step_offset=step_offset,
                                            logger=logger,
                                            log=log,
                                            dom=dom)
    return model, evaluator


# =============================================================================
# Runs of the studies: the pre-trained checkpoints, the run record, the driver
# =============================================================================
# Pre-training runs ONCE per (benchmark, seed) and its parameters and loss
# weights are saved as a checkpoint; every QN phase of that seed starts from it,
# so all collocation protocols start from the same network. During the QN phase
# the OffBatchTracker logs the error, the loss on the collocation set and the
# loss on a fixed held-out set that the optimizer never sees.

HELDOUT_SEED = 90210        # held-out set: UniformSampler(dom, N_HELDOUT, HELDOUT_SEED + seed)
N_HELDOUT = 65536
# redraw rows written per run to metrics.jsonl; every redraw still enters
# the summary aggregates, only the row stream is thinned
REFRESH_LOG_MAX = 4000
# the key of the parameter hash inside the checkpoint files (checkpoints/)
CKPT_HASH_KEY = "phase1_ckpt_hash"
CKPT_FILE, CKPT_RECORD = "pretrained.pkl", "pretrained.json"


# ------------------------------------------------------------------ utilities

def _sha1(obj):
    return hashlib.sha1(str(obj).encode()).hexdigest()[:12]


def params_hash(params):
    """12-hex SHA-1 of the parameter leaves (bitwise identity of a network)."""
    h = hashlib.sha1()
    for leaf in jax.tree_util.tree_leaves(params):
        h.update(np.asarray(leaf).tobytes())
    return h.hexdigest()[:12]


def config_hash(config):
    try:
        return _sha1(json.dumps(config.to_dict(), sort_keys=True, default=str))
    except Exception:
        return _sha1(repr(config))


def _yamlable(obj):
    """Plain-YAML view of a ConfigDict tree: non-serializable leaves -> str."""
    if isinstance(obj, dict):
        return {str(k): _yamlable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yamlable(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return _yamlable(obj.tolist())
    return str(obj)


def dump_config(config, path):
    import yaml
    with open(path, "w") as fh:
        yaml.safe_dump(_yamlable(config.to_dict()), fh, sort_keys=False,
                       default_flow_style=False)


def save_params(params, path):
    with open(path, "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), fh)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:
        print(f"could not read {path} ({exc})")
        return default


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return np.asarray(obj).tolist()
    return str(obj)


def _write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"           # per process: no torn files
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    os.replace(tmp, path)


def gpu_info():
    """Accelerator of this process (device kind and backend; no host names)."""
    d = jax.devices()[0]
    info = {"device_kind": getattr(d, "device_kind", str(d)),
            "platform": jax.default_backend()}
    return info["device_kind"], info


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def l2re_of(evaluator, params):
    """Relative L2 error from an evaluator's log_errors (first '*error' key)."""
    evaluator.log_dict = {}
    try:
        evaluator.log_errors(params)
        errs = {k: float(v) for k, v in evaluator.log_dict.items()}
    except Exception:
        errs = {}
    return next((v for k, v in errs.items() if "error" in k), float("nan")), errs


# ------------------------------------------------------- pre-trained checkpoints

def save_pretrained(path, params, weights, **meta):
    """Checkpoint of the pre-trained parameters: numpy pytree + loss weights (+ metadata),
    CPU-loadable, restored by init_and_train_and_evaluate(restore=...)."""
    ck = {"params": jax.tree_util.tree_map(np.asarray, params),
          "weights": {k: float(v) for k, v in weights.items()},
          CKPT_HASH_KEY: params_hash(params), **meta}
    tmp = f"{path}.{os.getpid()}.tmp"           # per process: no torn files
    with open(tmp, "wb") as fh:
        pickle.dump(ck, fh)
    os.replace(tmp, path)
    return ck


def load_pretrained(path):
    """A checkpoint of save_pretrained (or of checkpoints/), its parameter hash checked."""
    with open(path, "rb") as fh:
        ck = pickle.load(fh)
    h = params_hash(ck["params"])
    if h != ck[CKPT_HASH_KEY]:
        raise SystemExit(f"checkpoint {path} is corrupt: params hash {h} != "
                         f"stored {ck[CKPT_HASH_KEY]}")
    ck["path"] = path
    return ck


def build_from_checkpoint(config, ckpt, dataset_fn, model_cls, evaluator_cls):
    """(model, evaluator, dom) at pre-trained parameters, without training: the
    model is rebuilt with the checkpoint's physics-informed-init kernel (if
    any), its params and its loss weights."""
    sol_dict, axes_dict, axis_order, pde_params_dict = dataset_fn()
    dom = make_domain(axes_dict, axis_order)
    initial_dict = make_initial_dict(sol_dict, axes_dict=axes_dict)
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    pi = find_pi_init(params)
    if pi is not None:
        config.arch.pi_init = jnp.asarray(pi)
    model = model_cls(config=config, axes_dict=axes_dict, initial_dict=initial_dict,
                      pde_params_dict=pde_params_dict)
    model.state = model.state.replace(
        params=params,
        weights={k: jnp.asarray(v) for k, v in ckpt["weights"].items()})
    evaluator = evaluator_cls(config=config, model=model, sol_dict=sol_dict)
    return model, evaluator, dom


# ----------------------------------------------------------- run record

class OffBatchTracker:
    """Evaluator wrapper that records the QN phase of a run.

    Behaves exactly like the wrapped evaluator during pre-training. Once
    second_order_step calls `on_qn_start`, every log step also records the
    UNWEIGHTED mean squared residual (mean r^2, first equation) on
        loss_set      the collocation set being optimized,
        loss_set0     the first collocation set (the one built from the
                      pre-trained parameters), fixed,
        loss_heldout  a fixed held-out set of n_heldout uniform points that the
                      optimizer never sees,
    next to the error(s) of the evaluator.
    Writes <out_dir>/metrics.jsonl (one row per log step and per logged
    redraw), and on write_summary params_end.pkl and summary.json.
    """

    REFRESH_KEYS = ("rule", "points_distinct", "share", "rho", "resample_s", "set_wall_s")
    # written to a redraw row only when the rule reports them (PD rule: the outcome of the
    # Cholesky test; vRBA: the redraw index and the statistics of chi; SLED: its record)
    REFRESH_KEYS_OPTIONAL = ("pd_ok", "vrba", "sled")

    def __init__(self, inner, model, dom, config, out_dir, meta=None,
                 n_heldout=N_HELDOUT):
        self.inner = inner
        self.model = model
        self.config = config
        self.meta = dict(meta or {})
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.jsonl = os.path.join(out_dir, "metrics.jsonl")
        open(self.jsonl, "w").close()           # a re-run starts a fresh series
        self.r_fn = raw_residual_fn(model)
        self.heldout = next(iter(UniformSampler(
            dom, n_heldout, HELDOUT_SEED + int(config.seed))))
        self.log_every = int(config.logging.log_every_steps)
        self.t0 = time.time()
        self.qn_started = False
        self.qn_calls = 0
        self.set0 = None
        self.qn_info = None
        self.n_refresh = 0
        self.n_pd_pass = 0
        self.n_pd_fail = 0
        self.refresh_rows = 0
        self._refresh_acc = {}
        self._stride = None
        self.pretrained_l2re = None
        self.pretrained_errors = None
        self.pretrained_hash = None
        self.steps_done = None
        self.last = {}

    # ------------------------------------------------------------- hooks
    def on_qn_set_info(self, info):
        self.qn_info = {k: v for k, v in info.items() if k != "omega"}

    def on_qn_start(self, params, batch, point_weights):
        self.qn_started = True
        self.set0 = jnp.asarray(batch)
        self.pretrained_l2re, errs = l2re_of(self.inner, params)
        # every error of an evaluator that reports several (GL: u and v; RT: u,
        # v and the temperature next to their mean)
        self.pretrained_errors = errs if len(errs) > 1 else None
        self.pretrained_hash = params_hash(params)
        print(f"[qn] error of the pre-trained network {self.pretrained_l2re:.4g}, "
              f"params hash {self.pretrained_hash}")

    def _refresh_stride(self):
        """Write at most REFRESH_LOG_MAX redraw rows per run."""
        if self._stride is None:
            period = qn_refresh_every(self.config) or 1
            expected = max(1, (int(self.config.optim.second_order_steps) - 1)
                           // max(period, 1))
            self._stride = max(1, -(-expected // REFRESH_LOG_MAX))
        return self._stride

    def on_qn_refresh(self, step, info):
        """One redraw during the QN phase. `step` is global (pre-training
        included); `qn_step` counts QN iterations, as the metrics rows do."""
        ev = {"step": int(step), "qn_step": info.get("qn_step"),
              **{k: info.get(k) for k in self.REFRESH_KEYS}}
        for k in self.REFRESH_KEYS_OPTIONAL:
            if info.get(k) is not None:
                ev[k] = info[k]
        if info.get("pd_ok") is not None:           # PD rule only
            self.n_pd_pass += int(bool(info["pd_ok"]))
            self.n_pd_fail += int(not info["pd_ok"])
        for name in ("points_distinct", "share", "resample_s"):
            v = ev.get(name)
            if isinstance(v, (int, float)) and np.isfinite(v):
                a = self._refresh_acc.setdefault(
                    name, {"n": 0, "sum": 0.0, "min": v, "max": v, "last": v})
                a["n"] += 1
                a["sum"] += float(v)
                a["min"] = min(a["min"], v)
                a["max"] = max(a["max"], v)
                a["last"] = v
        self.n_refresh += 1
        if (self.n_refresh - 1) % self._refresh_stride():   # thinned row stream
            return
        self.refresh_rows += 1
        with open(self.jsonl, "a") as fh:
            fh.write(json.dumps({"event": "redraw", **ev}, default=_json_default) + "\n")

    def on_qn_end(self, steps_done):
        """Completed QN iterations, as counted by second_order_step: less than
        the budget means the QN phase ended early."""
        self.steps_done = int(steps_done)

    # ---------------------------------------------------------- internals
    def _mean_r2(self, params, X, chunk=32768):
        tot, n = 0.0, 0
        for i in range(0, X.shape[0], chunk):
            r = self.r_fn(params, X[i:i + chunk])
            tot += float(jnp.sum(r ** 2))
            n += r.shape[0]
        return tot / max(n, 1)

    # ------------------------------------------------------------- __call__
    def __call__(self, state, batch):
        d = dict(self.inner(state, batch))
        if not self.qn_started:
            return d
        self.qn_calls += 1
        step = self.qn_calls * self.log_every
        params = state.params
        ls = self._mean_r2(params, batch)          # CURRENT set
        l0 = self._mean_r2(params, self.set0)      # FIRST set, fixed
        lh = self._mean_r2(params, self.heldout)   # held-out points
        l2re = next((float(v) for k, v in d.items() if "error" in k),
                    float("nan"))
        # the loss the QN phase minimizes: the weighted loss on the current set
        loss = float(self.model.loss(params, state.weights, batch, state.point_weights))
        rec = {"step": step, "wall_s": round(time.time() - self.t0, 3), "loss": loss,
               "loss_set": ls, "loss_set0": l0, "loss_heldout": lh, "l2re": l2re}
        # an evaluator with several errors (GL: u_error, v_error; RT: l2_error is the mean
        # over u, v, T; u_error, v_error and temp_error follow): all of them
        errors = {k: float(v) for k, v in d.items() if k.endswith("error")}
        if len(errors) > 1:
            rec["errors"] = errors
        with open(self.jsonl, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.last = rec
        d.update(set_loss=ls, set0_loss=l0, heldout_loss=lh)
        return d

    # ------------------------------------------------------------- summary
    def _refresh_aggregates(self):
        """Statistics over EVERY redraw (the thinning applies to the row stream only); the
        one-shot fields of the summary describe the FIRST set."""
        if not self.n_refresh:
            return {}
        out = {"redraw_rows_logged": self.refresh_rows,
               "redraw_log_stride": self._refresh_stride()}
        for name, a in self._refresh_acc.items():
            out[f"redraw_{name}_mean"] = a["sum"] / a["n"]
            out[f"redraw_{name}_min"] = a["min"]
            out[f"redraw_{name}_max"] = a["max"]
            out[f"redraw_{name}_last"] = a["last"]
        if "resample_s" in self._refresh_acc:
            out["redraw_resample_s_total"] = self._refresh_acc["resample_s"]["sum"]
        return out

    def write_summary(self, extra=None):
        info = self.qn_info or {}
        final = self.last or {}
        save_params(self.model.state.params,
                    os.path.join(self.out_dir, "params_end.pkl"))
        budget = int(self.config.optim.second_order_steps)
        status = ("ok" if np.isfinite(final.get("loss_heldout", np.nan))
                  else "diverged")
        if status == "ok" and self.steps_done is not None and self.steps_done < budget:
            status = "ended_early"      # non-finite loss / no decrease of the loss
        summary = {
            **self.meta,
            "status": status,
            "qn_iterations_done": self.steps_done,
            # the first set: its rule, size, distinct points, construction time and
            # the record of its rule
            "rule_type": info.get("rule"),
            **{k: info[k] for k in
               ("n_points", "points_distinct", "weighted", "pool_size", "pool_mult",
                "share", "rho", "set_wall_s", "rad", "pinnacle", "vrba", "sled")
               if k in info},
            "refresh_every": qn_refresh_every(self.config),
            "memory": qn_memory_rule(self.config) if qn_refresh_every(self.config) else None,
            "weight_convention": WEIGHT_CONVENTION,
            "pretrained_l2re": self.pretrained_l2re,
            "pretrained_errors": self.pretrained_errors,
            "final_l2re": final.get("l2re"),
            "final_errors": final.get("errors"),
            "final_loss": final.get("loss"),
            "final_loss_set": final.get("loss_set"),
            "final_loss_heldout": final.get("loss_heldout"),
            "pretrained_hash": self.pretrained_hash,
            "params_end_hash": params_hash(self.model.state.params),
            "pretraining_iterations": int(self.config.optim.first_order_steps),
            "qn_iterations": budget,
            "n_redraws": self.n_refresh,
            # PD rule only: how often the Cholesky test kept / reset the memory
            **({"n_pd_kept": self.n_pd_pass, "n_pd_reset": self.n_pd_fail}
               if qn_memory_rule(self.config) == "pd" else {}),
            **self._refresh_aggregates(),
            "wall_clock_s": round(time.time() - self.t0, 1),
            **(extra or {}),
        }
        _write_json(os.path.join(self.out_dir, "summary.json"), summary)
        return summary


def off_batch_factory(evaluator_cls, dom, out_dir, meta=None, n_heldout=N_HELDOUT):
    """evaluator_cls drop-in for init_and_train_and_evaluate that wraps the
    benchmark evaluator in an OffBatchTracker; the built tracker is exposed as
    factory.instance for write_summary()."""
    def factory(config, model, sol_dict):
        inner = evaluator_cls(config=config, model=model, sol_dict=sol_dict)
        factory.instance = OffBatchTracker(inner, model, dom, config, out_dir,
                                           meta=meta, n_heldout=n_heldout)
        return factory.instance
    factory.instance = None
    return factory


# ------------------------------------------------------------------ runners

def pretrain(config, dataset_fn, model_cls, evaluator_cls, ckpt_path,
             log=True, force=False, meta=None):
    """Pre-training with `config`; saves the pre-trained parameters and loss weights to
    `ckpt_path` (+ pretrained.json next to it). Skips when the checkpoint exists, after checking
    that it was trained for the same number of pre-training iterations. Returns the record."""
    ck_dir = os.path.dirname(os.path.abspath(ckpt_path))
    json_path = os.path.join(ck_dir, CKPT_RECORD)
    want = int(config.optim.first_order_steps)
    if os.path.exists(ckpt_path) and not force:
        ck = load_pretrained(ckpt_path)
        rec = read_json(json_path, None) or {
            k: v for k, v in ck.items() if k not in ("params", "weights")}
        have = int(ck.get("first_order_steps", -1))
        if have != want:
            raise SystemExit(
                f"[pretrain] {ckpt_path} was pre-trained for {have} iterations "
                f"but the config asks for {want}; give the other budget its own "
                "checkpoint directory instead of overwriting.")
        for key, rkey, val in (("seed", "seed", int(config.seed)),
                               ("dia_type", "sampler", str(config.dia.type))):
            got = ck.get(key, rec.get(rkey))
            if got is not None and str(got) != str(val):
                raise SystemExit(f"[pretrain] {ckpt_path} has {key}={got!r} but the "
                                 f"config asks for {val!r}")
        print(f"[pretrain] {ckpt_path} exists (hash {ck[CKPT_HASH_KEY]}, "
              f"{have} iterations), skipping")
        return rec
    os.makedirs(ck_dir, exist_ok=True)
    cfg_hash = config_hash(config)
    config.optim.second_order_steps = 0
    dump_config(config, os.path.join(ck_dir, "config.yaml"))
    gpu, ginfo = gpu_info()
    t0 = time.time()
    model, evaluator = init_and_train_and_evaluate(
        config, dataset_fn=dataset_fn, model_cls=model_cls,
        evaluator_cls=evaluator_cls, log=log)
    wall = round(time.time() - t0, 1)
    if log:
        wandb.finish()
    err, errs = l2re_of(evaluator, model.state.params)
    ck = save_pretrained(ckpt_path, model.state.params, model.state.weights,
                         **{**(meta or {}), "seed": int(config.seed),
                            "first_order_steps": want, "config_hash": cfg_hash,
                            "dia_type": str(config.dia.type),
                            "pretrained_l2re": err})
    rec = {**(meta or {}), "seed": int(config.seed), "status": "ok",
           "pretraining_iterations": want,
           "optimizer": str(config.optim.optimizer),
           "sampler": str(config.dia.type),
           "n_points": int(config.dia.batch_size),
           "pretrained_l2re": err, "pretrained_errors": errs,
           "loss_weights": ck["weights"],
           "params_hash": ck[CKPT_HASH_KEY],
           "config_hash": cfg_hash, "gpu": gpu, "gpu_info": ginfo,
           "started": datetime.datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
           "finished": now_iso(), "wall_clock_s": wall}
    _write_json(json_path, rec)
    print(f"[pretrain] error {err:.4g} hash={ck[CKPT_HASH_KEY]} "
          f"wall={wall}s -> {ckpt_path}")
    return rec


class RunConflict(Exception):
    """A run directory holds a finished run of another configuration or from
    other pre-trained parameters; nothing was written."""


def run_key(config):
    """What identifies a QN phase beyond the pre-trained parameters of its seed: the
    collocation-set settings, the optimizer and the budget. Two studies that ask for
    the same key share one run directory instead of training it twice."""
    qn = config.qn_set.to_dict() if "qn_set" in config else None
    return _sha1(json.dumps({"qn_set": qn, "seed": int(config.seed),
                             "optimizer": str(config.optim.optimizer),
                             "qn_iterations": int(config.optim.second_order_steps)},
                            sort_keys=True, default=str))


def train_qn_phase(config, ckpt_path, dataset_fn, model_cls, evaluator_cls, out_dir,
                   meta=None, log=True, force=False, n_heldout=N_HELDOUT):
    """The QN phase of `config` from the pre-trained checkpoint `ckpt_path`. Writes
    config.yaml, metrics.jsonl, params_end.pkl and summary.json into `out_dir` and returns
    the summary. Skips when out_dir already holds a summary of the same run_key and
    pre-trained parameters whose status is not "failed" (a run that ended early or diverged
    is a result, not an error); raises RunConflict when it holds a different configuration
    or a run from other pre-trained parameters. Two processes must not run the same out_dir
    at the same time.

    `log=True` is required for the tracker: second_order_step only calls the
    evaluator when logging (set WANDB_MODE=offline/disabled to keep W&B local).
    """
    summary_path = os.path.join(out_dir, "summary.json")
    key = run_key(config)
    ck = load_pretrained(ckpt_path)
    h = ck[CKPT_HASH_KEY]
    prev = read_json(summary_path, None)
    if prev is not None and prev.get("status") != "failed" and not force:
        if prev.get("run_key") != key:
            raise RunConflict(
                f"[qn] {out_dir} holds a finished run of a DIFFERENT configuration "
                f"({prev.get('run_key')} != {key}); use another output directory "
                "or --force to overwrite it")
        if prev.get("pretrained_hash") != h:
            raise RunConflict(
                f"[qn] {out_dir} holds a finished run from OTHER pre-trained "
                f"parameters ({prev.get('pretrained_hash')} != {h}, {ckpt_path}); "
                "use another output directory or --force to overwrite it")
        print(f"[qn] {out_dir}: done ({prev.get('status')}), skipping")
        return prev
    config.optim.first_order_steps = int(ck["first_order_steps"])  # the checkpoint's
    os.makedirs(out_dir, exist_ok=True)
    cfg_hash = config_hash(config)
    sol_dict, axes_dict, axis_order, _ = dataset_fn()
    dom = make_domain(axes_dict, axis_order)
    factory = off_batch_factory(evaluator_cls, dom, out_dir, meta=meta,
                                n_heldout=n_heldout)
    dump_config(config, os.path.join(out_dir, "config.yaml"))
    gpu, ginfo = gpu_info()
    t0 = time.time()
    error = None
    try:
        init_and_train_and_evaluate(config, dataset_fn=dataset_fn,
                                    model_cls=model_cls, evaluator_cls=factory,
                                    log=log, restore=ck)
    except Exception as exc:                            # divergence is a result
        error = repr(exc)
        print(f"[qn] {out_dir}: the QN phase raised {error}")
    if log:
        wandb.finish()
    extra = {"config_hash": cfg_hash, "run_key": key, "gpu": gpu, "gpu_info": ginfo,
             "optimizer": str(config.optim.optimizer),
             "pretrained_hash_expected": h,
             "started": datetime.datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
             "finished": now_iso()}
    if factory.instance is None:                        # failed before training
        summary = {**(meta or {}), "status": "failed", "error": error,
                   "qn_iterations": int(config.optim.second_order_steps), **extra}
        _write_json(summary_path, summary)
    else:
        summary = factory.instance.write_summary(extra=extra)
        if summary.get("pretrained_hash") != h:
            summary["status"] = "failed"
            summary["error"] = (f"pre-trained hash {summary.get('pretrained_hash')} "
                                f"!= checkpoint {h}")
        if error is not None:
            summary["status"] = "failed"
            summary["error"] = error
        _write_json(summary_path, summary)
    print(f"[qn] status={summary['status']} final_l2re={summary.get('final_l2re')} "
          f"wall={summary.get('wall_clock_s')}s -> {out_dir}")
    return summary


# The pre-trained parameters shipped with the repository: checkpoints/<benchmark>/
# seed<k>/pretrained.pkl, the parameters every run of the paper started its QN
# phase from (README.md). Read-only: a study never trains into them.
SHIPPED_SEEDS = (2, 3, 5, 7, 11, 13, 17, 19, 23, 27)


def shipped_checkpoint_dir(benchmark):
    """checkpoints/<benchmark>, relative to the working directory (a benchmark
    directory when a study runs), so run records hold no absolute path."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "checkpoints")
    return os.path.relpath(os.path.join(root, benchmark))


def run_study(study, benchmark, runs, base_config, dataset_fn, model_cls,
              evaluator_cls, out_root="runs", pretrained="shipped", qn_iterations=None,
              log_every=None, force=False):
    """The driver of the study scripts.

    `runs` is a list of dicts with keys seed, name and config (a QN-phase config,
    get_config of benchmarks/study_configs/); any other keys (rule, n, ...) are recorded in the run's
    summary. Seeds are the outer loop; every run of a seed starts its QN phase from
    the pre-trained parameters of that seed and writes <out_root>/<name>/seed<k>/.
    The run directory does not depend on the study: a run two studies share (same
    name and run_key) is trained once. Finished runs are skipped, so a study is
    resumed by starting it again; a run whose directory holds a conflicting run
    (RunConflict) is reported and skipped, and the study goes on.

    pretrained="shipped": the pre-trained parameters shipped with the repository
    (checkpoints/<benchmark>/seed<k>/pretrained.pkl; never written), the parameters of
    the paper's runs. pretrained="local": pre-training runs here, once per seed, into
    <out_root>/pretrained/seed<k>/ (skipped when present).
    `qn_iterations` / `log_every` shorten the QN phase (smoke tests); the caller
    names such runs differently.
    """
    if pretrained == "shipped":
        ckpt_dir = shipped_checkpoint_dir(benchmark)
    elif pretrained == "local":
        ckpt_dir = os.path.join(out_root, "pretrained")
    else:
        raise ValueError(f"pretrained must be 'shipped' or 'local', not {pretrained!r}")
    seeds = list(dict.fromkeys(int(r["seed"]) for r in runs))
    if pretrained == "shipped":
        missing = [s for s in seeds
                   if not os.path.exists(os.path.join(ckpt_dir, f"seed{s}", CKPT_FILE))]
        if missing:
            raise SystemExit(f"[{study}] no shipped pre-trained parameters for seed(s) "
                             f"{missing} in {ckpt_dir} (shipped seeds: {list(SHIPPED_SEEDS)})")
    print(f"[{study}] {benchmark}: {len(runs)} runs over seeds {seeds} -> "
          f"{out_root} (pre-trained parameters: {ckpt_dir})")
    summaries, conflicts = [], []
    for seed in seeds:
        ckpt_path = os.path.join(ckpt_dir, f"seed{seed}", CKPT_FILE)
        if pretrained == "local":
            pretrain(base_config.get_config(seed=seed), dataset_fn, model_cls,
                     evaluator_cls, ckpt_path, meta={"benchmark": benchmark})
        for run in (r for r in runs if int(r["seed"]) == seed):
            config = run["config"]
            if qn_iterations is not None:
                config.optim.second_order_steps = int(qn_iterations)
            if log_every is not None:
                config.logging.log_every_steps = int(log_every)
            out_dir = os.path.join(out_root, run["name"], f"seed{seed}")
            meta = {"benchmark": benchmark, "study": study,
                    **{k: v for k, v in run.items() if k != "config"}}
            print("\n" + "=" * 70 + f"\n=== {benchmark} {study} {run['name']} "
                  f"seed {seed} ===\n" + "=" * 70)
            try:
                summaries.append(train_qn_phase(
                    config, ckpt_path, dataset_fn, model_cls, evaluator_cls,
                    out_dir, meta=meta, force=force))
            except RunConflict as exc:
                print(f"REFUSED {exc}")
                conflicts.append(str(exc))
    if conflicts:
        print(f"\n[{study}] {len(conflicts)} run(s) refused (conflicting run "
              "directories, nothing written):")
        for msg in conflicts:
            print("   " + msg)
    return summaries
