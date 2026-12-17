import ml_collections

import jax.numpy as jnp

def get_config(seed=42):
    """Ginzburg-Landau (t in the first 80% of the reference): the pre-training
    configuration (20,000 SOAP iterations on uniform points redrawn at every
    iteration).

    Every QN phase of a seed starts from the parameters pre-trained with this
    config (checkpoints/ginzburg_landau/seed<k>/pretrained.pkl); the study
    scripts add the collocation set (study_configs/)."""
    config = ml_collections.ConfigDict()

    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()
    wandb.project = "SLED_GL"
    wandb.name = "pretraining_{seed}".format(seed=seed)

    # Physics-informed initialization
    config.use_pi_init = True

    # Weighting
    config.weighting = weighting = ml_collections.ConfigDict()
    weighting.scheme = "gradnorm"
    weighting.init_weights = ml_collections.ConfigDict({"u_ic": 100.0, "v_ic": 100.0, "ru": 1.0, "rv": 1.0})
    weighting.momentum = 0.9
    weighting.update_every_steps = 1000

    # Points of pre-training (pipeline.domain_importance_adapt.get_sampler)
    config.dia = dia = ml_collections.ConfigDict()
    dia.type = "uniform"
    dia.batch_size = 64*128

    arch = config.arch = ml_collections.ConfigDict()
    arch.out_dim = 2
    arch.input_dim = 3
    arch.activation = "swish"
    arch.periodicity = ml_collections.ConfigDict({"period": (jnp.pi, jnp.pi), "axis": (1, 2)})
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
    config.optim.second_order_steps = 20_000   # the study configs set the QN phase (study_configs/)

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
