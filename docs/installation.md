# Installation

EMR-HyperNEAT is a small installable package (`emr_hyperneat`) that builds on a pinned fork of
[TensorNEAT](https://github.com/RomainClaret/tensorneat), included as a git submodule. You install
both as editable packages.

## Requirements

- Python ≥ 3.10
- JAX 0.5–0.6.x (the bit-exact golden tests run only on **jax 0.6.1**, the lockfile stack)
- Git (to fetch the submodule)
- ~2 GB disk for the environment (installing the pinned TensorNEAT submodule pulls heavy transitive
  dependencies, `brax`, `mujoco`, `gymnax`, even though EMR itself does not import them; on some
  platforms the `mujoco` wheel may need a system toolchain); a GPU is optional (everything runs on CPU)

## 1. Clone with the submodule

```bash
git clone --recursive https://github.com/RomainClaret/emr-hyperneat.git
cd emr-hyperneat
```

If you forgot `--recursive`:

```bash
git submodule update --init --recursive
```

The submodule lives at `third_party/tensorneat` and is pinned to a specific commit, so everyone
builds against the same NEAT/CPPN engine.

## 2. Create an environment and install

Any environment manager works (venv, conda, micromamba). Using a fresh virtualenv:

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
# The lockfile constraint pins the exact stack the published results were produced on
# (jax 0.6.1, flax 0.10.6, numpy 1.26.4), so newer flax/jax are not pulled in.
pip install -e . -c requirements-lock.txt                      # the emr_hyperneat package
pip install -e third_party/tensorneat -c requirements-lock.txt # the pinned TensorNEAT fork
```

> **Install, do not rely on `PYTHONPATH`.** EMR-HyperNEAT uses a `src/`-style layout for TensorNEAT
> and editable installs to resolve imports. Setting `PYTHONPATH` to the repo can silently pick up the
> wrong copy of a module. Always `pip install -e` both packages.

Optional extras:

```bash
pip install -e ".[analysis]"   # scipy + matplotlib, for the paper analysis/figure scripts
pip install -e ".[dev]"        # pytest, for the test suite
```

## 3. Pick a backend

CPU is the default and is sufficient for the algorithm, the tests, and the paper analysis scripts:

```bash
export JAX_PLATFORMS=cpu
export TF_CPP_MIN_LOG_LEVEL=3   # silence Metal/XLA init chatter on macOS
```

For a GPU, install a CUDA build of JAX, select it, and keep float32 matrix products in float32:

```bash
pip install "jax[cuda12]==0.6.1"
export JAX_PLATFORMS=gpu
export JAX_DEFAULT_MATMUL_PRECISION=highest
```

**Then check that it took, because the failure mode is silent:**

```bash
python -c "import jax; print(jax.devices())"   # want CudaDevice(...), not CpuDevice(...)
```

If that prints `CpuDevice`, the `nvidia-*-cu12` wheels pip resolved are newer than your driver
supports (they are unpinned; the lockfile pins only `jax`/`jaxlib`), and JAX falls back to CPU
after a single `Unable to load cuSPARSE` warning. Pin the CUDA userspace to the generation
`nvidia-smi` reports. For a 12.4 driver:

```bash
pip install "nvidia-cublas-cu12==12.4.5.8" "nvidia-cusparse-cu12==12.3.1.170" \
            "nvidia-cuda-runtime-cu12==12.4.127" "nvidia-cudnn-cu12>=9.8,<10"
```

On a GPU from Ampere on (A10G, A100, L4, L40S, H100, H200, RTX PRO 6000 and later), JAX's default
matmul precision is TF32 (TensorFloat-32: float32's range with a 10-bit mantissa), which can change
what EMR builds, not only the last digits. On one run of a recurrent orientation task (`hidden_only`
recurrence, h->h cache off, population 150, `max_depth` 5, 20 generations, seed 42; jax 0.6.1, an
engine version that predates 0.2.0), the default precision put the generation-0 best fitness 7.6e-6
below the float32 value on an L4, A10G, L40S, A100 (SXM4, 80 GB), H200 and RTX PRO 6000. From
generation 1 on, the genomes reached other positions: at generation 19 the 150 genomes reached 600,
28 and 0 positions in all on the first three resolution levels, against 600, 84 and 36 in float32
(none deeper in either), and the best fitness was 0.91387 against 0.91350. With `highest`, those six
GPUs and a T4 gave one history, two runs each. On the T4 (Turing, which has no TF32), the default
precision gave that history too. The test suite sets `highest` itself
(`emr_hyperneat/tests/conftest.py`); the package does not, so set it for your own runs, as above or
with `jax.config.update('jax_default_matmul_precision', 'highest')` before anything compiles. The
multi-GPU worker processes start with the parent's setting. A run at TF32 is a different experiment,
not a noisier copy: do not pool it with float32 runs.

Everything in this repo runs on CPU; a GPU is only needed to *re-measure* the substrate-scaling
speedups from scratch (the published tables themselves regenerate from data on CPU). Enabling the
multi-GPU path is covered in [reproducing experiments](reproducing-experiments.md#using-a-gpu).

## 4. Verify the install

```bash
JAX_PLATFORMS=cpu python emr_hyperneat/tests/test_smoke.py        # two XOR checks; ~30 s first run (JIT compile)
JAX_PLATFORMS=cpu pytest emr_hyperneat/tests -m "not slow" -q     # fast test suite
```

A clean install should print a positive fitness from the smoke test and a green pytest run. If
imports fail, double-check that **both** `pip install -e` commands succeeded and that `PYTHONPATH`
is not pointing at the repo.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: tensorneat` | You skipped `pip install -e third_party/tensorneat`, or the submodule was not checked out (`git submodule update --init --recursive`). |
| `pip` upgrades JAX to a newer version | Pin the stack exactly as above; a newer JAX changes float results and breaks the golden-value tests. |
| Metal/XLA warnings on macOS | Set `JAX_PLATFORMS=cpu` and `TF_CPP_MIN_LOG_LEVEL=3`. |
| Imports resolve to another project | Unset `PYTHONPATH`; rely on the editable installs. |

Next: [Architecture](architecture.md) for the big picture, or jump straight to
[Writing experiments](writing-experiments.md).
