"""What the study scripts share: the environment of every run, the six benchmarks, and the command
line. Import it first, before JAX: it sets float64, deterministic GPU kernels and the PRNG stream.

Every run starts its QN phase from the pre-trained parameters of its benchmark and seed (by default
the shipped ones, checkpoints/<benchmark>/seed<k>/pretrained.pkl) and writes

    <benchmark>/runs/<rule>/n<n>/seed<k>/   config.yaml, metrics.jsonl, params_end.pkl, summary.json

Finished runs are skipped, so a study resumes where it stopped, and a run that several studies
contain (same rule, n and seed) is trained once. collect_results.py reads the run tree.

Options of every study script (run from this directory):
    --benchmarks B [B ...]   default: all six
    --seeds S [S ...]        default: the seeds of the study (ten or six)
    --rules R [R ...]        restrict to these rules of the study
    --n N [N ...]            restrict to these set sizes (set-size study)
    --pretrained local       pre-train here (once per seed, into <benchmark>/runs_local/pretrained/)
                             instead of starting from the shipped pre-trained parameters; the runs
                             then go to <benchmark>/runs_local/
    --smoke                  one run (the first benchmark, rule, n and seed of the selection) with
                             a QN phase of 300 iterations and the redraw periods cut to at most 100
                             iterations, into <benchmark>/runs_smoke/ (with --pretrained local:
                             runs_local_smoke/; pre-training keeps its full length)
    --list                   print the runs and exit
    --force                  rerun finished runs
"""
import os

os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
# deterministic XLA GPU kernels: without them the same run is not reproducible
# bit for bit (reductions differ in the last bits and the QN phase amplifies
# that); added to any XLA_FLAGS already set
_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_deterministic_ops" not in _flags:
    os.environ["XLA_FLAGS"] = (_flags + " --xla_gpu_deterministic_ops=true").strip()
os.environ["JAX_ENABLE_X64"] = "True"          # float64 in the QN phase
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("WANDB_MODE", "offline")  # export WANDB_MODE=online to sync

import argparse
import importlib
import sys
from types import SimpleNamespace

import jax

jax.config.update("jax_default_matmul_precision", "highest")
# the PRNG every pool, set and initialisation draws from: JAX's original threefry
# stream, the one the paper's runs used (the newer partitionable stream draws
# different points from the same seeds)
jax.config.update("jax_threefry_partitionable", False)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))       # the repository root: package `pipeline`

# benchmark directory -> (model class, evaluator class) in its models.py
BENCHMARKS = {
    "burgers":         ("Burgers", "BurgersEvaluator"),
    "allen_cahn":      ("AllenCahn", "AllenCahnEvaluator"),
    "kdv":             ("KDV", "KDVEvaluator"),
    "ks":              ("KS", "KSEvaluator"),
    "ginzburg_landau": ("GinzburgLandau", "GinzburgLandauEvaluator"),
    "rayleigh_taylor": ("NavierStokes", "NavierStokesEvaluator"),
}
SMOKE_ITERATIONS, SMOKE_LOG_EVERY, SMOKE_REDRAW = 300, 50, 100
# the order in which a study trains its seeds (the seeds of the shipped pre-trained parameters);
# other seeds (--pretrained local) follow in increasing order
SEED_ORDER = [2, 3, 5, 7, 11, 13, 17, 19, 23, 27]


def load_benchmark(benchmark):
    """The benchmark's configs.base, get_dataset, model class and evaluator class, imported from
    its directory with the working directory set there (get_dataset reads data/ relative to it)."""
    path = os.path.join(HERE, benchmark)
    others = {os.path.join(HERE, b) for b in BENCHMARKS}
    sys.path[:] = [p for p in sys.path if p not in others]
    sys.path.insert(0, path)
    for name in [m for m in sys.modules
                 if m in ("models", "utils", "configs") or m.startswith("configs.")]:
        sys.modules.pop(name)                   # the benchmarks share module names
    importlib.invalidate_caches()
    os.chdir(path)
    models = importlib.import_module("models")
    mcls, ecls = BENCHMARKS[benchmark]
    return SimpleNamespace(base=importlib.import_module("configs.base"),
                           get_dataset=importlib.import_module("utils").get_dataset,
                           model_cls=getattr(models, mcls), evaluator_cls=getattr(models, ecls))


def grid(study, rules=None, sizes=None, seeds=None):
    """[(rule, n, seed)] of a study config (study.GRID), seeds as the outer loop, optionally
    restricted to some rules, set sizes or seeds."""
    items = []
    for rs, ns, ss in study.GRID:
        for seed in (seeds if seeds is not None else ss):
            for n in ns:
                for rule in rs:
                    if (rules is None or rule in rules) and (sizes is None or n in sizes):
                        items.append((rule, n, int(seed)))
    out = list(dict.fromkeys(items))                    # without repeats, in order
    return sorted(out, key=lambda it: (SEED_ORDER.index(it[2]) if it[2] in SEED_ORDER
                                       else 100 + it[2]))


def parse_args(doc, study):
    """The options of a study script (see the docstring of this module). Returns them with
    `runs`, the [(rule, n, seed)] to train, and `run_options`, the keywords of train.run_study.
    With --list it prints the runs and exits."""
    description = doc.split("\n\n")[0] + "\n\n" + __doc__.split("\n\n", 1)[1]
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--rules", nargs="+", default=None, choices=list(study.RULES))
    ap.add_argument("--n", type=int, nargs="+", default=None)
    ap.add_argument("--pretrained", choices=("shipped", "local"), default="shipped")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.runs = grid(study, args.rules, args.n, args.seeds)
    if args.smoke:
        args.runs, args.benchmarks = args.runs[:1], args.benchmarks[:1]
    out_root = {"shipped": "runs", "local": "runs_local"}[args.pretrained]
    if args.smoke:
        out_root += "_smoke"
    if args.list:
        for b in args.benchmarks:
            for rule, n, seed in args.runs:
                print(f"{b}/{out_root}/{rule}/n{n}/seed{seed}")
        print(f"{len(args.runs) * len(args.benchmarks)} runs")
        raise SystemExit(0)
    args.run_options = dict(out_root=out_root, pretrained=args.pretrained, force=args.force,
                            qn_iterations=SMOKE_ITERATIONS if args.smoke else None,
                            log_every=SMOKE_LOG_EVERY if args.smoke else None)
    return args


def smoke(config, args):
    """With --smoke: cut the redraw period to at most SMOKE_REDRAW iterations (a rebuild period
    scales with it), so that the short QN phase of a smoke run redraws. Returns the config."""
    if not args.smoke:
        return config
    qn = config.qn_set
    p = qn.get("refresh_every")
    if p and p > SMOKE_REDRAW:
        f = p // SMOKE_REDRAW
        qn.refresh_every = SMOKE_REDRAW
        if qn.get("rebuild_every"):
            qn.rebuild_every = int(qn.rebuild_every) // f
    return config
