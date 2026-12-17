import ml_collections

import jax.numpy as jnp


def get_config(seed=42):
    """Rayleigh-Taylor (Ra = 1e6), t in [0, 4.75] (the window [1.01, 5.76] of the
    reference trajectory, shifted to start at 0; see utils.py): the pre-training
    configuration.

    Pre-training: Mlp 5 x 64 swish with periodic + Fourier embedding, loss
    weights from the gradient norms, 20,000 SOAP iterations on points moved by
    Langevin sampling (LAS). Langevin sampling is needed here: with uniform
    points pre-training ends at the quiescent solution (an exact zero-residual
    solution of the PDE, error ~ 0.83). The points are drawn in the extent of
    the reference mesh (x in [0.0015, 0.9985], y in [0.0015, 1.9985]).

    Every QN phase of a seed starts from the parameters pre-trained with this
    config (checkpoints/rayleigh_taylor/seed<k>/pretrained.pkl); the study
    scripts add the collocation set (study_configs/)."""
    config = ml_collections.ConfigDict()

    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()
    wandb.project = "SLED_RT"
    wandb.name = "pretraining_{seed}".format(seed=seed)

    # Physics-informed initialization
    config.use_pi_init = False

    # Weighting
    config.weighting = weighting = ml_collections.ConfigDict()
    weighting.scheme = "gradnorm"
    weighting.init_weights = ml_collections.ConfigDict(
        {"u_ic": 100.0, "v_ic": 100.0, "temp_ic": 10.0, "u_bc": 100.0, "v_bc": 100.0,
         "temp_bc": 10.0, "ru": 1.0, "rv": 1.0, "rc": 1.0, "re": 1.0}   # more weight on temp ic/bc
    )
    weighting.momentum = 0.9
    weighting.update_every_steps = 1_000

    # Points of pre-training (pipeline.domain_importance_adapt.get_sampler)
    config.dia = dia = ml_collections.ConfigDict()
    dia.type = "las"
    dia.batch_size = 64 * 128
    dia.beta = 0.2
    dia.tau = 0.002

    arch = config.arch = ml_collections.ConfigDict()
    arch.out_dim = 4          # u, v, p, T
    arch.input_dim = 3        # t, x, y
    arch.activation = "swish"
    arch.periodicity = ml_collections.ConfigDict({"period": (2 * jnp.pi,), "axis": (1,)})   # x in [0, 1]
    arch.reparam = None
    arch.arch_name = "Mlp"
    arch.num_layers = 5
    arch.hidden_dim = 64
    arch.fourier_emb = ml_collections.ConfigDict({"embed_scale": 1, "embed_dim": 64})

    config.optim = optim = ml_collections.ConfigDict()
    # SOAP in pre-training, broyden.broyden (SSBroyden with safeguards) in the
    # QN phase
    optim.optimizer = "Soap_SSBroyden2"
    config.optim.first_order_steps = 20_000   # pre-training iterations
    config.optim.second_order_steps = 40_000   # the study configs set the QN phase (study_configs/)

    optim.beta1 = 0.95
    optim.beta2 = 0.95
    optim.learning_rate = 3e-3
    optim.decay_rate = 0.9
    optim.decay_steps = 2000
    optim.ramp_steps = 2000

    # Logging
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 100
    logging.log_errors = True
    logging.log_losses = True
    logging.log_weights = True

    # Integer for PRNG random seed.
    config.seed = seed

    return config
