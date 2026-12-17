from setuptools import setup, find_packages
import os

_CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))

try:
    README = open(os.path.join(_CURRENT_DIR, "README.md"), encoding="utf-8").read()
except IOError:
    README = ""

setup(
    name="sled",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "flax",
        "jax>=0.5",
        "jaxlib>=0.5",
        "matplotlib",
        "ml-collections",
        "numpy",
        "optax",
        "pyyaml",
        "scipy",
        "soap-jax==0.1.0+sled",   # the vendored copy: pip install ./third_party/soap_jax
        "tabulate",
        "wandb",
    ],
    license="Apache-2.0",
    description=("SLED: Sobol-leverage collocation sets for the quasi-Newton phase of "
                 "physics-informed neural network training (JAX/Flax): pre-training, the QN "
                 "phase with a safeguarded SSBroyden, and the collocation-set rules of the paper."),
    long_description=README,
    long_description_content_type="text/markdown",
)
