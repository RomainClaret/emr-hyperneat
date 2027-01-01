# Hardware

Where the package's tests have run, by processor, GPU and TPU and with which version's code, how
far the outputs of TensorNEAT's CPPN forward agree across devices, and the time per generation of
one experiment on six machines. Only the last section,
[Time per generation on six machines](#time-per-generation-on-six-machines), measures speed; the
others compare results. The allowances the tests take are in [On a GPU](testing.md#on-a-gpu)
and [On a TPU](testing.md#on-a-tpu), and the matmul precision to set on a GPU is in
[Installation](installation.md#3-pick-a-backend).

## How far devices agree

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/hardware_agreement_dark.png">
    <img src="figures/hardware_agreement_light.png" width="820"
         alt="Largest absolute difference from a Xeon Gold 6542Y's outputs over the same CPPN queries, on a log scale: three other x86 CPUs identical, an Apple M4 Max 4.9e-7, nine NVIDIA GPU models 1.55e-6 to 1.61e-6, a TPU v5e 1.5e-4">
  </picture>
</p>

For each device, the figure gives the largest absolute difference between its outputs and a Xeon
Gold 6542Y's over the same CPPN queries. It measures TensorNEAT's CPPN forward, not the package's
tests ([Where the suite has run](#where-the-suite-has-run) lists those). TensorNEAT's CPPN forward
at 5e6af0d, the commit 0.4.0 to 0.4.3 pin (0.4.4's pin, dcff5de, changes only TensorNEAT's species
update, so its forward is the same code), with jax 0.6.1 and float32, queried the 150 evolved
CPPNs of TensorNEAT's `test/trajectory_population.npz`, with the genome settings EMR-HyperNEAT gives
its CPPNs (`build_emr_neat` in TensorNEAT's `test/conftest.py`), on one seeded draw of 64, 66, 99,
300 and 1,024 positions, in one batch and in 2, 3 and 4 parts (20 queries), each query twice: 40
arrays of outputs in [-1, 1] on each device. The CPUs ran under single-threaded Eigen
(`XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`), the GPUs and the TPU at
`JAX_DEFAULT_MATMUL_PRECISION=highest`, each on one device, and every query gave the same bits on
its repeat. Each array is compared with the Xeon Gold 6542Y's array for the same query; the data are
in [`figures/hardware_agreement.csv`](figures/hardware_agreement.csv), one row per device model and
one per TPU v5e host. The 16 rows come from 26 runs, and where a device model ran more than once (on
another card, host or date), every run gave the same bits.

- **x86 CPUs**: the Xeon Gold 6542Y, a Xeon Gold 6152, an AMD EPYC 9B14 (all three AVX-512) and an
  Intel Xeon E5-2683 v4 (AVX2) give the same bits in all 40 arrays, so any of the other three as the
  reference would give the same figure.
- **arm64**: an Apple M4 Max gives the x86 CPUs' bits in 14 of the 40 arrays, and in the others
  differs from them by up to 4.9e-7, about four float32 steps at 1.0 (one step there is 1.19e-7).
- **GPUs**: each GPU in the figure differs from the x86 CPUs by up to 1.55e-6 (T4, L4, L40S,
  RTX PRO 6000) or 1.61e-6 (V100, RTX 2080 Ti, both A100s, H100 NVL) and gives their bits in none of
  the 40 arrays. The figure's 17 GPU runs, on nine models, gave seven different sets of outputs:
  the A100 (PCIe, 40 GB) and the A100 (SXM4, 40 GB) give the same bits, and so do the L40S and half
  an RTX PRO 6000 (a 2g.48gb Multi-Instance GPU slice). These GPUs ran at `highest`; at JAX's
  default precision a GPU from Ampere on computes float32 matrix products in TF32
  ([Installation](installation.md#3-pick-a-backend)), which the figure does not cover. Unlike
  this forward, a recurrent settling under the `drive_once` rule or with dynamic h->h aggregation
  can differ from run to run on a GPU under XLA's defaults ([On a GPU](testing.md#on-a-gpu)).
- **TPU**: a TPU v5e (libtpu 0.0.15) computes the forward in a regime of its own: it lies up to
  1.5e-4 from the x86 CPUs, where every GPU in the figure is within 1.61e-6, and its queries split
  into parts differ from the whole batch by up to 5.4e-6 (3 of 15 splits, all at 1,024 positions),
  against at most 7.2e-7 on any CPU or GPU. On a TPU v5e-8 host (eight chips) that forward and the
  generation 0 of `test_golden.py`'s configuration ran on the first chip and gave a one-chip host's
  values bit for bit. Keep results from a TPU v5e apart from CPU and GPU results of the same
  configuration rather than pooling them. Whether another TPU generation, or another jax or libtpu
  version, computes as this one does is not established.

## A CPPN query split into parts

TensorNEAT's CPPN forward, vmapped over genomes and positions, can round a query split into parts
apart from the same positions in one batch. In the queries above, the five position counts in 2, 3
and 4 parts make 15 splits; the table gives, for each device, how many of them differ from the whole
batch.

| Device | Splits that differ from the whole batch | Largest difference |
|---|---|---|
| Apple M4 Max (arm64) | 0 of 15 | none |
| Intel Xeon Gold 6542Y and 6152, AMD EPYC 9B14, Intel Xeon E5-2683 v4 (x86) | 6 of 15 | 4.9e-7 |
| NVIDIA L4 | 9 of 15 | 7.2e-7 |
| NVIDIA T4 | 5 of 15 | 6.0e-7 |
| NVIDIA V100 (PCIe, 32 GB), RTX 2080 Ti | 4 of 15 | 7.2e-7 |
| NVIDIA H100 NVL | 3 of 15 | 7.2e-7 |
| NVIDIA A100 (PCIe and SXM4, both 40 GB) | 2 of 15 | 7.2e-7 |
| NVIDIA L40S, RTX PRO 6000 (a 2g.48gb Multi-Instance GPU slice) | 2 of 15 | 6.0e-7 |
| TPU v5e, one-chip host and first chip of eight (libtpu 0.0.15) | 3 of 15 | 5.4e-6 |

On every x86 CPU and GPU above, TensorNEAT 49c193d, which 0.3.4 pins, gives 5e6af0d's bits in
every query. On the TPU v5e it gives them in every query but the 1,024 positions in one batch
(4,095 of 153,600 outputs differ, by up to 5.4e-6), and no split of 49c193d's differs from its
whole batch. These queries batch the genomes; under
[`cppn_query_mapping: auto`](configuration.md#how-a-cppn-query-runs-its-genomes) an x86 CPU runs
the genomes one at a time instead.

## Where the suite has run

0.4.2 and 0.4.3 share their engine code: in the package, 0.4.3 changes only `test_golden.py`,
`test_cppn_activations.py` and the version. 0.4.4 adds the opt-in setting
`neat_selection.member_parents_only` and moves TensorNEAT to dcff5de, whose change is to its species
update under JAX's x64 mode. 0.5.0 makes that setting true by default, its only engine change. With
0.4.2's to 0.5.0's code the suite has run as below, every run with jax 0.6.1 and matmul precision
`highest` (`conftest.py` sets it). [Earlier code on GPUs](#earlier-code-on-gpus) gives the GPU runs
of earlier versions' code.

- **x86 CPU, 0.5.0**: a Xeon E5-2683 v4 under XLA's default multi-threaded Eigen. Under the
  nightly's selection 3,523 tests passed and 1 skipped (`test_pmap_pipeline_class_constraint.py`,
  which needs two devices), and all 93 slow tests outside the `multi_gpu`, `cuda` and `network`
  markers passed, the 4-device case of `test_device_split.py` among them.
- **arm64, 0.5.0**: on an Apple M4 Max under single-threaded Eigen, with 0.5.0's engine code and
  paper scripts, these tests that 0.5.0 changes passed: `TestMemberParentsOnly` (its slow test
  included), `TestNeatOperatorSettings` and the E2-shape check of `test_configuration_parsing.py`,
  `test_prototype_reference.py`, the prototype loop of `test_generation_loop.py`,
  `test_unified_recipe.py`, `TestAgainstLiveRN` but its slow test (`test_node_list.py`),
  `test_paper_imports.py` and the fast paper tests, but for `TestDynamicFunctionsPaper`, whose
  fixture ran past its 900 s limit on that shared machine; computed without the limit, its two
  golden values (sin's and tanh's best fitness) equal the recorded ones.
  `TestCompactionEquivalence`, `TestGRRecipe`, the slow paper tests (the bio-inspired paper's among
  them), 0.5.0's form of `TestMemberParentsOnly::test_every_island_takes_the_setting` and of
  `test_paper_imports.py`'s two pin checks, and the rest of the suite did not run there with
  0.5.0's code.
- **arm64, 0.4.4**: the suite on an Apple M4 Max (macOS) under single-threaded Eigen. Under the
  nightly's selection 3,521 tests passed and 1 skipped, and all 93 slow tests outside the
  `multi_gpu`, `cuda` and `network` markers passed; the 4-device case of `test_device_split.py`
  passed with its subprocess's 7,200 s limit lifted, having run past it on that shared machine.
- **x86 CPUs, 0.4.2 to 0.4.4**: the nightly's selection (`-m "not slow and not multi_gpu"`; see
  [What runs where](testing.md#what-runs-where)) under single-threaded Eigen on GitHub-hosted
  runners, 3,507 tests passed and 1 skipped in each run of 0.4.2's and 0.4.3's code, one of 0.4.2
  and two of 0.4.3, and 3,521 passed and 1 skipped in one run of 0.4.4's, at its release commit.
  Each file runs on one shard's runner, so in a run each file ran on one of these processors: AMD
  EPYC 7763, 9V45 and 9V74 and Intel Xeon 6975P-C in all four runs, Intel Xeon 6973P-C in 0.4.2's
  and Intel Xeon Platinum 8573C in 0.4.3's and 0.4.4's.
- **Another x86 CPU, 0.4.2's engine code**: a Xeon E5-2683 v4 under XLA's default
  multi-threaded Eigen, with `test_data_release.py` and `test_device_split.py` as they were before
  0.4.2. Under the nightly's selection 3,489 tests passed and 2 skipped, and all 92 slow tests
  outside the `multi_gpu`, `cuda` and `network` markers passed.
- **arm64, 0.4.3**: `test_cppn_activations.py`, `test_golden.py`, `test_data_release.py`,
  `test_replicate.py`, `test_isolation.py` and `test_text_style.py` on macOS under XLA's default
  multi-threaded Eigen, 76 tests passed with the `network` ones deselected.
- **A GPU, 0.4.2**: `test_query_mapping.py` (27 passed, 2 skipped off the CPU),
  `test_cppn_activations.py` (29) and `test_depth_offload_gpu.py` (3) on an NVIDIA RTX 3090.
- **TPU v5e, 0.4.3**: `test_smoke.py` (3), `test_execution_config.py` (53), `test_query_mapping.py`
  (27 passed, 2 skipped off the CPU), `test_cppn_activations.py` (29) and `test_golden.py` (2) on
  the first chip of an eight-chip host, and on a one-chip host with code that differs from 0.4.3's
  only in one comment and the version string (libtpu 0.0.15 on both); see
  [On a TPU](testing.md#on-a-tpu).

This page records no run of 0.4.4's code on a GPU or a TPU, none of its slow tests on an x86 CPU
but the 8 slow paper-validation tests (an Intel Xeon Platinum 8573C runner), and none of its
`multi_gpu`, `cuda` and slow `network` tests; the nightly runs its selection on x86 CPUs ([What runs
where](testing.md#what-runs-where)). Nor does it record a run of 0.5.0's code on a GPU or a TPU, or
of its `multi_gpu`, `cuda` and slow `network` tests; the GPU runs on this page are of 0.4.3's and
earlier code, whose GPU paths 0.5.0 leaves as they were. Not verified with 0.4.2's or 0.4.3's code:
the rest of the suite on arm64, any test on a GPU but those three files on the RTX 3090, the
`multi_gpu` tests, the slow tests of 0.4.2's `test_device_split.py`, any file on the v5e but those
five, and any TPU but the v5e.

### Earlier code on GPUs

The four test files 0.3.1 added, `test_substrate_recurrent_neuromodulation.py`,
`test_substrate_compiled_forward.py`, `test_multitask_after_compaction.py` and
`test_global_softmax_axis.py`, whose GPU allowances [On a GPU](testing.md#on-a-gpu) gives, and
`conftest.py` are unchanged since 0.4.1; the engine code they test changed in 0.4.2. Every run below
used jax 0.6.1 and matmul precision `highest`.

- **NVIDIA V100s (PCIe, 16 GB and 32 GB), 0.4.0 and 0.4.1**: all 148, 68, 36 and 39 tests of those
  four files passed with 0.4.0's code and with 0.4.1's. With 0.4.1's code the suite passed: 3,397
  tests passed and 62 skipped, in every file that holds tests but `test_multi_device_parity.py`
  (forced CPU devices), the slow tests included except in `test_device_split.py` and
  `test_islands.py`, and the two-GPU files on two V100s.
- **NVIDIA L40S, A100 (PCIe, 40 GB) and H100 PCIe (80 GB), 0.4.1**: the four test files 0.4.1
  added or changed passed on each: `test_substrate_recurrent_neuromodulation.py` (148),
  `test_recurrent_rule.py` (204 passed, 4 skipped off the CPU), `test_query_mapping.py` (27 passed,
  2 skipped off the CPU) and `test_cppn_activations.py` (29).
- **NVIDIA T4, 0.3.1 and 0.3.2**: the GPU branches of the four files 0.3.1 added passed with
  0.3.1's code, and with 0.3.2's code the tests 0.3.2 added or changed passed:
  `test_substrate_neuromodulation_refusals.py`, `test_evaluator_mode_and_list_form.py`,
  `test_guarded_softplus.py`, `test_the_branch_gating_cases_cover_both_pairings` and the
  configuration search of
  `test_an_output_at_the_overflow_threshold_can_overflow_in_one_forward_only`
  (`test_capabilities_and_public_steps`, which compares names, did not run there).

## Time per generation on six machines

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/speed_dark.png">
    <img src="figures/speed_light.png" width="820"
         alt="Seconds per generation (log scale) of the same EMR-HyperNEAT 0.4.3 experiment, XOR feed-forward with the h->h cache off, at depths 3 to 7 and populations 150 and 1,000, on two CPUs (16 cores of a Xeon E5-2683 v4; two Xeon Gold 6542Y, 48 cores) and four GPUs (V100, A100, L40S, H100 NVL). At depth 7, population 1,000: 40.6 and 20.3 s on the CPUs, 4.52 to 0.773 s on the GPUs.">
  </picture>
</p>

The figure times one experiment on each machine with 0.4.3's code (TensorNEAT 5e6af0d, jax 0.6.1):
XOR with a bias input, feed-forward, the h->h connection cache off, seed 42 and float32, at depths 3
to 7 (340 to 87,380 candidate positions) and populations 150 and 1,000. Each of the 10 cells ran in
a process of its own for 10 generations (6 at depth 7 with population 1,000), and its steady time is
the median of its generation times after the first, which compiles. Each machine ran the 10 cells 3
times, in a different order each round (the second reversing the first, the third shifted by half),
and was held for these runs alone; the figure and the tables give the median of a cell's 3 steady
times, and [`figures/speed.csv`](figures/speed.csv) gives all three.

- **CPUs**: 16 cores (32 logical CPUs, one NUMA node) of a two-socket Intel Xeon E5-2683 v4
  host, and the 48 cores of the H100 NVL's host, two Intel Xeon Gold 6542Y without
  hyperthreading, both under XLA's default flags (multi-threaded Eigen).
- **GPUs**: one GPU of a two-GPU machine, through the package's default single-device route, at
  `JAX_DEFAULT_MATMUL_PRECISION=highest`: an NVIDIA V100 (PCIe, 32 GB), A100 (PCIe, 40 GB), L40S
  and H100 NVL.

Seconds per generation at population 150:

| Machine | Depth 3 | Depth 4 | Depth 5 | Depth 6 | Depth 7 |
|---|---|---|---|---|---|
| Intel Xeon E5-2683 v4 (1 socket), 16 cores, 32 threads | 0.153 | 0.306 | 0.611 | 1.87 | 6.47 |
| Intel Xeon Gold 6542Y (2 sockets), 48 cores, 48 threads | 0.0476 | 0.145 | 0.436 | 1.21 | 3.09 |
| NVIDIA V100 (PCIe, 32 GB) | 0.0418 | 0.0486 | 0.0746 | 0.199 | 0.731 |
| NVIDIA A100 (PCIe, 40 GB) | 0.0347 | 0.0400 | 0.0568 | 0.102 | 0.285 |
| NVIDIA L40S | 0.0194 | 0.0213 | 0.0429 | 0.125 | 0.452 |
| NVIDIA H100 NVL | 0.0207 | 0.0243 | 0.0311 | 0.0538 | 0.138 |

Seconds per generation at population 1,000:

| Machine | Depth 3 | Depth 4 | Depth 5 | Depth 6 | Depth 7 |
|---|---|---|---|---|---|
| Intel Xeon E5-2683 v4 (1 socket), 16 cores, 32 threads | 1.25 | 2.26 | 4.43 | 12.5 | 40.6 |
| Intel Xeon Gold 6542Y (2 sockets), 48 cores, 48 threads | 0.422 | 1.10 | 2.93 | 8.10 | 20.3 |
| NVIDIA V100 (PCIe, 32 GB) | 0.0975 | 0.130 | 0.307 | 1.10 | 4.52 |
| NVIDIA A100 (PCIe, 40 GB) | 0.0773 | 0.104 | 0.167 | 0.441 | 1.58 |
| NVIDIA L40S | 0.0449 | 0.0474 | 0.201 | 0.730 | 2.82 |
| NVIDIA H100 NVL | 0.0482 | 0.0572 | 0.0958 | 0.232 | 0.773 |

At depth 3 with population 150 the GPUs take 0.019 to 0.042 s per generation and the Xeon Gold
6542Y 0.048 s; at depth 7 with population 1,000 they take 0.773 to 4.52 s and the Xeon Gold 6542Y
20.3 s. The L40S is the fastest GPU at depths 3 and 4 and the H100 NVL from depth 5, at both
populations; the L40S falls behind the A100 from depth 6 at population 150 and from depth 5 at
population 1,000. On the L40S rows the depth 3 and depth 4 dots nearly overlap (10% apart at
population 150 and 6% at 1,000); the tables give the values.

These are times per generation of EMR-HyperNEAT, not speedups over ES-HyperNEAT. A ratio taken from
them holds only for its depth, population, pair of machines (CPU or GPU, and the cores a CPU row
used) and cache state: at depth 7 with population 1,000 and the cache off, the Xeon Gold 6542Y's 48
cores take 26 times as long as the H100 NVL (20.3 s against 0.773 s), and the Xeon E5-2683 v4's 16
cores 53 times as long (40.6 s). The times come from 0.4.3's code; 0.4.4 computes the same values
under the default settings, and 0.5.0 does with `neat_selection.member_parents_only: false`, but
neither was timed.
