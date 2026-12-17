"""
Loss weights of pre-training: set from the gradient norms of the loss terms (Wang et al. 2023),
every config.weighting.update_every_steps iterations with momentum, and fixed in the QN phase.

  FixedBalancer             — weights never change (the QN phase)
  AdaptiveBalancer          — abstract base; owns momentum smoothing
    GradNormBalancer        — weights from the gradient norms (scheme "gradnorm")
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax import jit, lax
from jax.tree_util import tree_map

def _grad_norm(loss_fn, params, batch, point_weights):
    """L2 norm of the gradient of a single loss w.r.t. params."""
    g = jax.grad(loss_fn)(params, batch, point_weights)
    return jnp.sqrt(
        jax.tree_util.tree_reduce(
            lambda acc, x: acc + jnp.sum(x * x),
            g,
            initializer=jnp.array(0.0),
        )
    )


@partial(jit, static_argnums=(0,))
def _gradnorm_core(model, params, batch, point_weights):
    loss_keys = list(model.loss_fns.keys())
    norms = jnp.stack([
        _grad_norm(fn, params, batch, point_weights)
        for fn in model.loss_fns.values()
    ])
    mean_norm = jnp.mean(norms)
    return {
        k: mean_norm / (norms[i] + 1e-5 * mean_norm)
        for i, k in enumerate(loss_keys)
    }








class FixedBalancer:
    """Default schedule: weights are constant throughout training."""

    def init(self, *_):
        pass

    def update(self, _model, _params, _batch, _point_weights, current_weights):
        return current_weights

class AdaptiveBalancer:
    """
    Base for all adaptive balancers.

    Subclasses implement _compute_raw_weights; this base applies the
    running-average momentum smoothing before returning, matching the
    apply_weights logic that used to live in TrainState.
    """

    def __init__(self, momentum):
        self.momentum = momentum

    def init(self, *_):
        pass

    def _compute_raw_weights(self, model, params, batch, point_weights, current_weights):
        raise NotImplementedError

    def update(self, model, params, batch, point_weights, current_weights):
        raw = self._compute_raw_weights(model, params, batch, point_weights, current_weights)
        smoothed = tree_map(
            lambda old_w, new_w: old_w * self.momentum + (1 - self.momentum) * new_w,
            current_weights,
            raw,
        )
        return lax.stop_gradient(smoothed)

class GradNormBalancer(AdaptiveBalancer):
    """Equal gradient-norm balancing (stateless beyond momentum)."""

    def _compute_raw_weights(self, model, params, batch, point_weights, _current_weights):
        return _gradnorm_core(model, params, batch, point_weights)







def create_loss_balancer(config, init_weights):
    """Construct the appropriate balancer from a weighting config."""
    scheme   = config.weighting.scheme
    momentum = config.weighting.momentum

    if scheme in ["gradnorm", "grad_norm"]:
        return GradNormBalancer(momentum)

    return FixedBalancer()
