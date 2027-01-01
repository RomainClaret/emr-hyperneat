# Testing

The repository ships a test suite (over 1,900 tests) covering every published feature plus
isolation, determinism, and EMR-versus-prototype equivalence guards (against
[the prototype's recorded values](#the-prototypes-recorded-values)). Run it from the installed
environment (see [installation](installation.md)); do not rely on `PYTHONPATH`.

Install the test dependency once (pytest is in the `dev` extra, not the base install):

```bash
pip install -e ".[dev]"
```

Install the checkout you test. The paper tests (`test_paper_imports.py` and
`test_paper_validation.py`) run the papers' scripts in processes of their own, from the papers'
folders, and those import the installed `emr_hyperneat`: with another checkout installed, they test
that one.

## Run the suite

```bash
# The non-slow suite (what the nightly CI runs, spread over shards):
JAX_PLATFORMS=cpu pytest emr_hyperneat/tests -m "not slow" -q

# Everything, including the slow tests:
JAX_PLATFORMS=cpu pytest emr_hyperneat/tests -q

# A single feature file:
JAX_PLATFORMS=cpu pytest emr_hyperneat/tests/test_dynamic_functions.py -q

# A 5-second smoke check (base EMR on XOR), not via pytest:
JAX_PLATFORMS=cpu python emr_hyperneat/tests/test_smoke.py

# The multi-GPU strategy tests (need 2+ GPUs; they skip themselves on fewer):
JAX_PLATFORMS=gpu pytest emr_hyperneat/tests/test_multi_gpu_strategies.py -m multi_gpu -q
```

### On a GPU

The suite runs on a CUDA backend too: leave `JAX_PLATFORMS` unset. Of the four files 0.3.1 added,
`test_substrate_recurrent_neuromodulation.py` and `test_substrate_compiled_forward.py` take GPU
allowances sized from their failures on an NVIDIA T4 and an NVIDIA L4 (below), and
`test_multitask_after_compaction.py` and `test_global_softmax_axis.py` take allowances set for other
comparisons, not measured on their cases. [Hardware](hardware.md#where-the-suite-has-run) lists GPU
runs of these files and of the rest of the suite, with which version's code. Off the CPU
the three files 0.3.2 added (`test_substrate_neuromodulation_refusals.py`,
`test_evaluator_mode_and_list_form.py` and `test_guarded_softplus.py`) compare outputs within
allowances set for other comparisons
(`conftest.GPU_TRAJECTORY_RTOL`, and `conftest.CPU_CROSS_PROGRAM_ULPS` between the guarded and the
published softplus), and bit for bit on any backend in two places: the modulation modes under node
rule `anti` in `test_substrate_neuromodulation_refusals.py`, which the rule does not read, so they
run the same computation; and in `test_guarded_softplus.py` the function and the per-node and dense
forwards with the key against those without it, and the dense forward's fitness against the guarded
generation's, as `test_substrate_api.py` compares them without the key. Under the `drive_once` rule
the T4's scatter-add, which accumulates in no fixed order, put the two settings' settled states of
the palette case up to 8.8e-4 apart, so on a GPU `test_guarded_softplus.py` compares the recurrent
forward's states and outputs there by shape and finiteness. The contracts that assert one
computation across layouts (the execution modes, compaction on and off, the scan-chunked evaluation
against its loop form) are bitwise on XLA:CPU (but for one measured case under compaction,
[below](#on-the-cpu)) and hold to float32 rounding on a GPU, where kernels
are chosen per shape; the tests switch on `jax.default_backend()` through
`conftest.assert_trajectories_agree` (`rtol` 1e-4, `conftest.GPU_TRAJECTORY_RTOL`, set from an RTX
2080 Ti measurement whose largest difference was 3.4e-6). `test_recurrent_rule.py` takes that 1e-4
of the compared array's largest value rather than of each value: under `drive_once` a GPU's
scatter-add can round the same settling differently from run to run, and on an NVIDIA V100 (PCIe,
32 GB), L40S, A100 (PCIe, 40 GB) and H100 NVL that moved a state near zero by more than 1e-4 of
itself. Measured with 0.4.0's code (jax 0.6.1, matmul precision `highest`) over the 32 cases of its
two settling comparisons (`test_a_node_rule_settles_as_the_partial_it_replaces` and
`test_the_reused_step_settles_as_a_step_made_per_call`, one or four genomes of 40 positions), each
path run three times, the largest difference between two settlings under XLA's defaults was 1.76e-6
of the array's largest value on a V100, 9.6e-7 on an L40S, 1.08e-6 on an A100 and 4.64e-6 on an
H100 NVL, so the allowance is over 21 times the largest. Under
`XLA_FLAGS=--xla_gpu_deterministic_ops=true` every repeat and every comparison of the two paths was
bit for bit on all four GPUs, and under XLA's defaults the `emr` rule without dynamic h->h
aggregation repeated bit for bit too. The
recurrent substrate API's forwards are compared on a GPU in the genomes that one ulp (a unit in the
last place, the gap between adjacent float32 values) in the weights does not move past that
`rtol` of 1e-4 (`test_substrate_recurrent.py`): with dynamic h->h aggregation a GPU's forward
differs from itself between calls, and so, by the same scatter-add, does the `drive_once` rule's
(measured with neuromodulation, below). On an NVIDIA T4 and an NVIDIA L4 (jax 0.6.1,
`JAX_DEFAULT_MATMUL_PRECISION=highest`) the neuromodulated recurrent forward under `drive_once`
repeated its outputs only within 1.74e-4 (the L4), so `test_substrate_recurrent_neuromodulation.py`
compares that rule's repeats within `GPU_SCATTER_ATOL` (1e-3) on a GPU. A settling state differs
further on a repeat, in a steady genome too: under `steep_gate` with the inversion the T4 put one
steady genome's states up to 5.9e-3 apart in one run and 2.3e-3 in another, its outputs within 1e-3,
so `test_a_genome_with_no_active_position` compares there the steady genomes' outputs and the states
by their shape. Two chunk sizes of the compiled feed-forward forward, two programs, were up to
1.45e-4 apart on the T4 and 8.4e-5 on the L4, on outputs of up to 158 (their value on the CPU), so
`test_substrate_compiled_forward.py` compares them within 128 ulps of the largest output on a GPU.
The CPU comparisons of both files are those under [On the CPU](#on-the-cpu), below. The tests pin
`jax_default_matmul_precision` to `highest` (conftest): on a GPU from Ampere on, JAX's default is
TF32 (TensorFloat-32: float32's range with a 10-bit mantissa), whose rounding is far above these
allowances. The package itself does not set it; [installation](installation.md#3-pick-a-backend)
says how to.

The two test files 0.4.3 changes, `test_golden.py` and `test_cppn_activations.py`, change what they
compare on a TPU only ([On a TPU](#on-a-tpu)): on a GPU they make 0.4.2's comparisons, and
`test_golden.py` makes its device comparison after its exact CPU check instead of before it. Neither
has run on a GPU in its form from 0.4.3 on
([Where the suite has run](hardware.md#where-the-suite-has-run)).

On a GPU, under `pytest-xdist` set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, otherwise every
worker preallocates 75% of the first card; and run `test_depth_offload_gpu.py` (marker `cuda`) on its
own with the default preallocation and allocator, because it sizes its depth from the pool XLA
reports (`XLA_PYTHON_CLIENT_ALLOCATOR=platform` reports none, and its tests skip):

```bash
pytest emr_hyperneat/tests/test_depth_offload_gpu.py -m cuda -q
XLA_PYTHON_CLIENT_PREALLOCATE=false pytest emr_hyperneat/tests -n 4 --dist loadfile -m "not cuda" -q
```

The suite is dominated by JIT compilation, not by evolution: most tests build a fresh
`EMRHyperNEAT` and compile its kernels. JAX's persistent compilation cache turns repeated
compiles of the same kernel into disk reads, within one run and across runs. Point it at a
directory and the second run of any file is several times faster:

```bash
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/emr-jax    # any writable directory
```

### On a TPU

Five files have run on one TPU model only, a TPU v5e (jax 0.6.1, libtpu 0.0.15,
`JAX_DEFAULT_MATMUL_PRECISION=highest`; [Hardware](hardware.md#where-the-suite-has-run) gives the
hosts). `test_smoke.py`, `test_execution_config.py` and
`test_query_mapping.py` pass there as they are (two cases of the last skip off the CPU, where `auto`
always takes the vmap). `test_cppn_activations.py` and `test_golden.py` take allowances there, each
twice the largest difference measured on the v5e, rounded up to one significant figure. `jnp.tanh`
on the v5e differs from NumPy's by up to 4.4e-5 at the 25 points of [-3, 3] the test compares, where
the CPU's agrees within the file's 2e-6, so `test_cppn_activations.py` compares within an absolute
9e-5 on a TPU. The golden configuration's generation-0 best is 0.730318 there, 1.2379e-4 relative
below the CPU pin, and its mean 8.3e-6 relative below, so `test_golden.py`, whose exact check runs in
a CPU subprocess as it does on a GPU, compares the TPU's own values with the pins within a relative
3e-4. Both files pass on the v5e with these allowances.

The v5e also computes the CPPN forward in a regime of its own, further from the x86 CPUs than any
GPU at matmul precision `highest` in [How far devices agree](hardware.md#how-far-devices-agree),
which also says to keep a v5e's results apart from CPU and GPU results.

### On the CPU

The CPU contracts hold bitwise on the arm64 and x86 processors the suite ran on, except where noted
below. On x86, bucketed compaction can round a padded sum differently from `exact`, so the
comparison of the standard and depth-offload modes runs both at exact shapes. Under compaction one
case rounds apart on an Apple M4 Max:
`TestCompactionEquivalence::test_compaction_preserves_results[dynamic_global_sin]`
(`test_recurrence_engages.py`), a global `sin` activation, whose compacted and full-grid runs ended
one float32 ulp apart in the second of two generations under 0.5.0's selection draw, so on the CPU
it compares the two runs as two compiled programs, within 128 ulps
(`conftest.assert_close_across_programs`). And
under XLA's default multi-threaded Eigen a Xeon E5-2683 v4 (AVX2, Advanced Vector Extensions 2)
rounds two
compiled programs of one computation apart, so the recurrent substrate forward with and without
`return_states` and the weights of the union and per-genome discovery at iteration level 2, each a
comparison of two such programs, take an allowance under multi-threaded Eigen only
(`conftest.cpu_multi_threaded_eigen`: true on the CPU unless `XLA_FLAGS` sets
`--xla_cpu_multi_thread_eigen=false`); under single-threaded Eigen, which the nightly workflow sets,
the first compares bit for bit and the second within four ulps of each weight and no absolute
allowance. The allowances are sized from measurements on a Xeon E5-2683 v4 under XLA's defaults. The
forward with and without `return_states`, whose settled outputs differed there by up to about 20
float32 ulps, compares every genome within 128 ulps of the compared values' largest finite magnitude
(`conftest.CPU_CROSS_PROGRAM_ULPS`). The level-two weights, up to 17 ulps of `max_weight` apart
there, compare within 64 ulps of `max_weight`, the bound a GPU gets at that level.

The neuromodulated recurrent forward and the generation loop are two different programs on every CPU
(`test_substrate_recurrent_neuromodulation.py`): their outputs compare within 128 ulps and their
fitness within 1e-6, and a case past that is compared as two programs that round apart are, the
genomes that one ulp of their weights moves by at most 1e-4 in fitness, at least a quarter of the
population, within 1e-3 in outputs and fitness. Under single-threaded Eigen no case needs that.
Under XLA's defaults two cases do on an Apple M4 Max, global `sin` (0.14 from the loop in outputs,
0.041 in fitness) and `full18_uniform` (1.0 and 0.25), compared on their 8 and 16 genomes steady at
one ulp (the loop's outputs are the same under both settings, the API's compiled forward is not),
and on the Xeon the global `sin` case does, its 8 steady genomes within 3.2e-5 of the loop and its
12 others sensitive to one ulp. A wrong forward (neuromodulation dropped, the other settling rule,
the inversion ignored) moves outputs by 1e-2 or more, and both comparisons refuse it. Under true
neuromodulation the outputs of a `return_states` call come from the program without states, so they
equal the outputs without it bit for bit on the CPU; the last state, through `W2`, the output
activation and the inversion, is a second computation of them and reproduces them within the larger
of 1e-6 and 8 ulps of their largest magnitude in the genomes that one ulp of their weights does not
move (as two programs under multi-threaded Eigen).

The compiled feed-forward forward (`test_substrate_compiled_forward.py`) compares with the dense
forward within per-output-function allowances measured on an Apple M4 Max, and with itself bit for
bit under single-threaded Eigen: a row's outputs do not depend on its chunk, its place in the chunk,
its genome's slot, the other genomes or a repeat. Under XLA's default multi-threaded Eigen the Xeon
put 28 of 12,780 three-output values up to 1.2e-7 apart by their place in the chunk, so there rows
and genomes that sit elsewhere compare as two programs; a repeat stays bit for bit. For a genome's
slot and the other genomes that is a precaution: on 19 populations of 12 genomes at 64, 128 and 256
pixels a side, each genome alone and the genomes reversed gave the population's outputs bit for bit
on the M4 Max and the Xeon under either Eigen setting (0 of 58,834,944 outputs differed). Two of its
chunk sizes are two programs that XLA:CPU can round apart under single-threaded Eigen too (it picks
the hidden-to-output product's kernel by its shapes), so on every CPU they compare within
`conftest.CPU_CROSS_PROGRAM_ULPS`, and at bucket 2,048 with three outputs within the larger of that
and the 64 ulps sized from the 7 measured there. Every other comparison within one program stays
bit for bit.

`test_multitask_after_compaction.py` compares `evaluate_with_neurotransmitter` with the loop's own
fitness, two programs, bit for bit under single-threaded Eigen, where an Apple M4 Max computed them
so (natively, and as x86-64 code under Rosetta 2), and as two programs elsewhere, over the genomes
one ulp of their weights moves by at most 1e-4 in fitness; it compares the list form of
`run_generation_multitask` with the call form on the same state, one evaluator, bit for bit on the
CPU. `test_global_softmax_axis.py` compares evaluations of a global `softmax` on axes of different
lengths (a compacted generation and the same population on the whole grid, the substrate API and
the loop), which are two programs on every CPU, as two programs are, over the genomes whose outputs
one ulp of their weights moves by at most 1e-6. A genome evaluated alone against its row of the
population, one program on the same operands, compares bit for bit on the CPU; an uncompacted
generation's fitness against the registry softmax's computation written out, two programs, bit for
bit under single-threaded Eigen, where the M4 Max computed them so (the same two ways), and as two
programs under multi-threaded Eigen.

`test_substrate_neuromodulation_refusals.py` compares the recurrent forward with every bucket
doubled, another program, with the forward as built within `conftest.GPU_TRAJECTORY_RTOL` on every
backend, finite at the same outputs (on the M4 Max under single-threaded Eigen they gave the same
bits); each of its other comparisons of outputs is within one program, bit for bit on the CPU.

`test_evaluator_mode_and_list_form.py` compares `evaluate_with_neurotransmitter` without modes
with the evaluator under the modes the generation's selection used, one program on the same
operands, and the list form's selection with a recomposition on a second engine from the same
seed: both bit for bit on the CPU and within `conftest.GPU_TRAJECTORY_RTOL` elsewhere. Under
single-threaded Eigen it also compares a call without modes after a single-task generation with
that generation's own fitness, two programs, bit for bit, where an Apple M4 Max computed them so.

`test_guarded_softplus.py` compares each evaluation with and without `guarded_softplus` (the
`dynamic_functions` key and `SubstrateConfig`'s field). The guarded function equals the published
one bit for bit wherever the published value is finite, on every float32 of [1, 2), [64, 128) and
(-128, -64], 2^20 uniform values in [-100, 100) and the special values, measured on an Apple M4 Max
(jax 0.6.1, CPU). Where nothing overflows, the dense feed-forward forward computes the same
operations under both settings and compares bit for bit; the compiled feed-forward forward, the
recurrent forward and the generation loop compile another program under the key wherever a softplus
is applied, and compare within `conftest.CPU_CROSS_PROGRAM_ULPS`. On an Apple M4 Max under
single-threaded Eigen they were bit for bit but for the outputs of the `drive_once` rule's recurrent
forward with per-node activations and without neuromodulation, up to 28 ulps apart on XOR's rows (14
of 32 values) and 18 on XOR's inputs scaled to 100 (10 of 20). The settled states of every genome
that does not overflow compare bit for bit under single-threaded Eigen on the CPU, and within the
same allowance under multi-threaded Eigen or off the CPU. Where the published `softplus` output
overflows, the dense forward's guarded output is `h @ W2` itself, bit for bit.

### On Linux, raise `vm.max_map_count` first

A full-suite run on Linux otherwise dies mid-run with `Fatal Python error: Segmentation fault`
(exit 139): XLA's CPU backend accumulates memory mappings as it compiles test after test, and a
long run crosses the kernel's per-process cap (`vm.max_map_count`, default 65530). Raise it once:

```bash
sudo sysctl -w vm.max_map_count=262144        # this boot only
echo 'vm.max_map_count=262144' | sudo tee /etc/sysctl.d/99-emr-hyperneat.conf   # persistent
```

macOS has no equivalent limit and needs nothing. Single files run fine either way: the cap only
bites accumulated full-suite runs.

## Markers

Select or deselect groups of tests with `-m`:

| Marker | Meaning |
|---|---|
| `slow` | Long-running tests. Deselect with `-m "not slow"` for the fast gate. |
| `golden_cpu` | Exact golden-value regressions. They run only on `jax==0.6.1` (install with `-c requirements-lock.txt`) and only on a CPU architecture with a recorded value (`arm64` and `x86_64`, both recorded under the canonical rule and identical to the last digit); anywhere else they skip with instructions, so the fast gate stays green on any stack. On a process whose default backend is not the CPU (a GPU or a TPU) the check runs in a CPU subprocess, the pins being CPU values, and the process's own generation 0 is then compared with the pins within a relative 1e-4 (`GPU_TRAJECTORY_RTOL`) on a GPU and 3e-4 (`TPU_GOLDEN_RTOL`) on a TPU. |
| `paper` | The paper-validation tests re-run a paper's simplest experiment and assert its headline finding (see below). |
| `multi_gpu` | Need GPU devices and skip without them: all 26 need at least two (one of them four). **Deselected on GitHub** (its runners have no GPU); run locally with `-m multi_gpu`, see below. |
| `cuda` | Need one GPU with less memory than the configuration asks for. `test_depth_offload_gpu.py` is the only user: it sizes its depth from the device, so it is correct on an 11 GB card and an 80 GB one, and skips when no GPU is present. Also marked `slow`, so CI's `not slow` filter already excludes it; run it with `-m cuda`. |
| `network` | Hit live Zenodo to check the data-release fetch (`scripts/fetch_results.py`). Skip when Zenodo cannot be reached (offline, a timeout, a broken transfer) or still answers HTTP 429, 500, 502, 503 or 504 once the fetcher's retries are spent; any other answer, such as a record moved or removed, fails. Run explicitly with `pytest emr_hyperneat/tests/test_data_release.py -m network`. |

> Every multi-GPU test carries the `multi_gpu` marker and skips when the GPUs it needs are absent:
> all 26 through a runtime `skipif` on the device count.
> So on a laptop they report as skipped without any `-m` filter, while CI deselects them with
> `-m "not multi_gpu"`, which acts after collection: it saves the 26 skips, not the collection.

Why the goldens are keyed by architecture, and why both keys currently hold the same number: the map
is a guard, not a claim that the architectures disagree. Under the default
`variance_rule: canonical` the `arm64` and `x86_64` values are identical to the last digit. The
earlier gap was recorded under the legacy rule and appeared only in the population *mean*, which sums
50 float32 fitnesses in a backend-chosen order (the *best* is a max, order-independent, so it never
varied). Keeping the map costs nothing and keeps the 1e-9 tolerance available if a genuine
per-architecture regression ever appears.

The processor is also not what drives substrate divergence between runs that look otherwise
identical. JAX's `jax_threefry_partitionable` default flipped from `False` to `True` in JAX 0.5.0,
and it changes the initial population drawn from a given seed, which changes which regions subdivide.
Check yours with `python -c "import jax; print(jax.config.jax_threefry_partitionable)"`. Every JAX
version this package supports (`>=0.5,<0.7`) has it `True`, so substrate figures are comparable across
the supported range; comparing against numbers recorded on JAX 0.4.x needs the flag set explicitly.
The digest-level comparison behind this was run with the EMR-HyperNEAT paper's platform probes, which
are not part of this release.

Examples:

```bash
pytest emr_hyperneat/tests -m "paper and not slow"   # fast paper findings
pytest emr_hyperneat/tests -m "paper and slow"        # the slower paper findings
pytest emr_hyperneat/tests -m "not slow and not multi_gpu"   # exactly what the nightly CI runs
pytest emr_hyperneat/tests -m "not slow and not golden_cpu"  # when intentionally changing JAX
```

## The prototype's recorded values

Some tests compare EMR against the prototype, the engine of the published results that EMR replaced:
`test_prototype_reference.py` (EMR reproduces the prototype's dynamic-functions variant, every
generation's best fitness and the final random key) and the prototype-compatibility tests of
`test_recurrent_rule.py`, `test_aliases.py`, `test_unified_recipe.py`,
`test_live_palette_strategy.py`, `test_anti_node_rule.py`, `test_leo_compound_unrescaled.py` and
`test_additive_settling.py`, and the comparisons of `test_node_list.py` with the prototype's
recurrent-network variant and its GPU-resident variant (the networks, fitness and populations of
their runs, their cleaning and forward). In the research repository, where the prototype lives,
these tests run it. Here they do not run the prototype: they read the prototype's side from
`emr_hyperneat/tests/prototype_reference_values.py` through `prototype_reference.prototype_value`.
The values were recorded in the research repository, on the CPU, and only after every one of those
tests had passed there against the prototype itself. Each value is kept with the sha256 of the
inputs it was computed from (configurations, problems, seeds and, where the prototype ran on EMR's
networks, the arrays EMR built), the CPU architecture, the JAX version and the research commit. Each
architecture was recorded twice, with `XLA_FLAGS` unset and under
`--xla_cpu_multi_thread_eigen=false` (the nightly job's), and the two recordings are merged: on
x86-64, single-threaded Eigen rounds some of EMR's arithmetic differently, so a comparison whose
inputs include arrays EMR computed hashes differently under each. Under other `XLA_FLAGS` such a
test can miss its recorded inputs; its failure then names the conditions the values were recorded
under.

A recorded value is weaker than a live check, in three ways:

- It holds only for the inputs it was recorded for. When EMR's side of a comparison changes, the
  test fails on the inputs' hash instead of comparing, and only a new recording against the
  prototype, in the research repository, can tell whether EMR still matches the prototype.
- It holds only where it was recorded. Values are kept per CPU architecture (`arm64`, `x86_64`, and
  each case says whether the two agree); on an architecture with no record, on another JAX version,
  or off the CPU, the test skips instead of checking. On a GPU, `test_prototype_reference.py` runs
  itself in a CPU subprocess, as the goldens do.
- It shows that EMR computes what the prototype computed when the value was recorded. The tests
  cannot run the prototype again, so they cannot catch an error in the recording itself; the
  recording's own check, every test passing against the prototype before anything is written, is the
  guard.

## What runs where

| Tier | When | What |
|---|---|---|
| Push gate (`ci.yml`, job `smoke`) | every push to `main` and every pull request | the XOR smoke script, then the isolation, configuration, execution-mode, compaction, recurrence, prototype-reference, data-release, golden, text-style, multi-GPU worker, paper-import, pytest-configuration and engine-layout files; then the 90 tests of `test_substrate_recurrent_neuromodulation.py`, `test_substrate_compiled_forward.py` and `test_multitask_after_compaction.py` that compare no floats (refusals and their messages, compile keys and counts, shapes, two helpers' own checks). Those files' other tests and `test_global_softmax_axis.py`, which has no such test, run in the nightly only: they compare computed floats, bit for bit or within allowances measured on an Apple M4 Max and one x86 CPU model (a Xeon E5-2683 v4), or rest on which positions a population keeps, and this job runs XLA's default multi-threaded Eigen |
| Nightly (`ci.yml`, job `full-suite`) | 04:00 UTC daily, or `workflow_dispatch` | the whole non-slow, non-GPU suite, split into shards that run in parallel; each test file is assigned to exactly one shard, and a step fails the job if a new file is not assigned. Every shard runs each of its files in its own pytest process, two at a time (shards 5 to 7 hold six memory-heavy files, two a shard, and shards 8 and 9 the two largest, one each), each output line prefixed with its file; a step logs each runner's image, CPUs, memory and swap, and the runner's memory is logged once a minute during the run. It includes `test_multi_device_parity.py`, which runs every multi-device route on two, three and four forced CPU devices and checks that each hands NEAT the generation-0 fitness and draws the random keys a single-device run does. The longer harnesses on forced CPU devices are marked `slow`: the split routes' runs and backends against `single_gpu`, bit for bit (`test_multi_device_parity.py`, `test_device_split.py`), and the island placements (`test_islands.py`) |
| Paper validation (`paper-validation.yml`) | every push and pull request (fast); dispatch (slow, and `replicate`) | the paper-validation tests below; on dispatch, also each paper's own release, through `scripts/replicate.py` |
| Local only | on a machine with 2+ GPUs | `-m multi_gpu` (26 tests) and `-m slow` |

GitHub-hosted runners have no GPU; the nightly's runners logged four CPUs and 16 GB of memory, with
3 GB of swap or none. Three things make the suite fit them:

- **A persistent JAX compilation cache** is restored at the start of every job from
  `actions/cache` and saved at the end, keyed by OS, the runner's CPU model (XLA compiles for
  the host CPU, and the runner fleet mixes AMD and Intel), the JAX version, the job, and a hash
  of the sources, with a fallback to the latest cache of the same prefix. A run after a source
  change therefore starts warm for everything whose kernels did not change.
- **The nightly is sharded** across parallel jobs (shards 1 to 4 balanced by measured per-file
  duration, shards 5 to 9 for the memory-heavy files), so the wall time is a fraction of the serial
  suite for the same billed minutes.
- **A process per test file.** A process keeps every program XLA compiles for it, so a process that
  runs file after file grows with each one: two xdist workers sharing shard 2's files reached
  22 GB of resident memory on an Apple M4 Max, past a runner's 16 GB. One process per file, two at
  a time, holds two files' programs at most, and the two largest files run in shards of their
  own: under `act`, in Linux arm64 containers, every shard's anonymous memory peaked between 6.3
  and 9.4 GB.

The GPU tests are the only ones GitHub cannot run at all; they are excluded by marker, not
skipped at runtime, and the local command above is the way to run them.
[Hardware](hardware.md#where-the-suite-has-run) lists where the suite has run, the nightly's
processors included, and what has not been verified.

## The paper-validation tests

`emr_hyperneat/tests/test_paper_validation.py` is the bridge between the algorithm and the papers: it
imports the **real paper runners** and re-runs one tiny seed of each simple experiment, asserting the
published finding (e.g. an oscillatory activation solves XOR while a monotonic one does not; the
multi-task barrier and the ways around it; the EMR substrate grid scales with depth). These are
self-contained. They recompute fresh and do not need the downloaded result data.

```bash
JAX_PLATFORMS=cpu pytest emr_hyperneat/tests/test_paper_validation.py -m "paper and not slow" -q
```

The paper runners and the tests' own configuration (`_paper_base_config()`) pin the published
runs' level-0 rule and selection draw, `variance_rule: legacy` and
`neat_selection.member_parents_only: false`, against the package's defaults (`canonical`, and
`true` from 0.5.0); `test_paper_imports.py` checks that every paper script that builds EMR carries
the second pin, `probe_emr_config.py`, a wiring check that records nothing, aside. The tests'
golden values were recorded on each paper's own release, so they check that the current release
still gives a paper's results. The exception is the bio-inspired paper's golden
(`TestBioInspiredPaper`): its runner ran the prototype engine in 0.1.0 and is an EMR version from
0.2.0, where the golden was recorded again. The `replicate` job (manual dispatch) checks the other
direction: it builds every release that `papers/releases.json` names with `scripts/replicate.py` and
runs that release's own fast paper findings in its checkout ([choosing a
release](reproducing-experiments.md#choosing-a-release)), then release 0.1.0's
`TestBioInspiredPaper` and `TestAggregationOraclePaper`, whose runners ran the prototype engine
there. `test_replicate.py` checks the script without network or installs: the release map against
`papers/` and the READMEs, and its git steps in a temporary repository with a tag.

## Validating the GitHub Actions locally with `act`

CI is defined in `.github/workflows/`: `ci.yml` (the push gate and the sharded nightly) and
`paper-validation.yml` (a fast job on push/PR; a slow job and `replicate` on manual dispatch).
Both run locally with [`act`](https://github.com/nektos/act) (also available as the `gh act`
extension) and Docker. Pin the runner image once in `~/.actrc`, and give every job a Python of its
own: `act` keeps what `actions/setup-python` installs in one Docker volume for all its runs, so
packages an earlier run installed would stay in the next, and the workflows' `pip check` fails on
them:

```
-P ubuntu-latest=catthehacker/ubuntu:act-latest
--env RUNNER_TOOL_CACHE=/tmp/toolcache
--env AGENT_TOOLSDIRECTORY=/tmp/toolcache
```

```bash
# List jobs, then dry-run (no container execution):
act -W .github/workflows/ci.yml -l
act -W .github/workflows/ci.yml -n

# The push gate, on two cores and 7 GB, less than a GitHub runner's four CPUs and 16 GB (a private
# repo would need a token for the checkout; gh auth token supplies it):
act push -W .github/workflows/ci.yml -j smoke -s GITHUB_TOKEN="$(gh auth token)" \
    --container-options "--cpuset-cpus=0-1 --memory=7g"

# One nightly shard (the job's `if:` needs the dispatch event), on a runner's four CPUs and its
# memory without swap (two files run at once, so 7 GB is too little for some shards):
act workflow_dispatch -W .github/workflows/ci.yml -j full-suite --matrix shard:1 \
    -s GITHUB_TOKEN="$(gh auth token)" --container-options "--cpus=4 --memory=14g --memory-swap=14g"

# The paper-validation jobs:
act -W .github/workflows/paper-validation.yml -j paper-validation
act workflow_dispatch -W .github/workflows/paper-validation.yml -j paper-validation-slow
act workflow_dispatch -W .github/workflows/paper-validation.yml -j replicate  # needs the tags
```

Notes:

- `actions/cache` works under `act` through its built-in cache server, so a second local run of
  the same job starts with a warm compilation cache, as on GitHub.
- A whole nightly shard inside a container is subject to the **host's** `vm.max_map_count`
  (see above); raise it on the host if a compile fails for lack of mappings.
- Run one shard per `act` invocation (`--matrix shard:N`): with the whole matrix, `act` may start
  every shard at once whatever `--concurrent-jobs` says, and the nine shards need more memory
  than Docker Desktop's VM usually has.
- On Apple Silicon add `--container-architecture linux/amd64` to run the x86_64 runner image
  under emulation (slower, but it matches GitHub). If the image fails to pull from `ghcr.io`
  with `denied`, run `docker logout ghcr.io` and add `--pull=false` once the image is cached.

Next: [reproducing the paper experiments](reproducing-experiments.md).
