# Changelog

Notable changes to the released `emr_hyperneat` package. The version tracks
`emr_hyperneat/_version.py`.

## 0.5.0

Results change where a species is small: `neat_selection.member_parents_only` is on by default. The
paper scripts pin it off, the draw of their published runs, so they give the values they gave, and
the paper tests' pinned values are unchanged.

### Changed defaults (the setting in parentheses restores 0.4.4)

- **`neat_selection.member_parents_only: true`** (`false`, TensorNEAT's own draw, the only one of
  0.1.0 to 0.4.3). A species takes its parents and elites from its own members. A run in which a
  species with fewer members than `genome_elitism` (15 by default) spawns more children than it
  has members, or one of 2 to fewer than 2 / `survival_threshold` members (2 to 9 at the default
  0.2) spawns more children than `genome_elitism`, draws differently from 0.4.4 (at the defaults
  the first case contains the second); other runs draw as before. The schema's `SelectionConfig`
  defaults to `true` too, so the configuration generator's direct users get what EMR's
  configurations get.

### Papers

- The scripts that build EMR pin `neat_selection: {member_parents_only: false}` (a block beside
  `neat`, not inside `emr_hyperneat`) along with `variance_rule: legacy`, as their published runs
  drew: literally in the E1, E2, E7, E8 and E9 runners of `emr-dynamic-functions` and its validator
  `scripts/analysis/_validate_emr_port.py`, and in `emr-neuromodulation`'s
  `multihead_palette_neuromodulation.py` (the four runners that drive it inherit it); through a new
  `prototype_selection()` in the `scripts/runners/emr_settings.py` of three papers (all but
  `emr-neuromodulation`), under the same `USE_PROTOTYPE_RULE_AND_SPLIT`, in E3, E4, E5, the ten
  `benchmark_bio_*` runners, `run_gecco2026_experiments.py` and `run_statistical_validation.py`.
  `probe_emr_config.py`, which runs one generation as a wiring check and records nothing, does not.
  Only those lines, the imports of `prototype_selection`, a comment beside each literal pin,
  `_validate_emr_port.py`'s printed header and the docstring sentences that list the pins change.

### Documentation

- `docs/configuration.md`: the defaults and "Changed in 0.5.0"; the pin in every recipe that
  reproduces the prototype or 0.1.0 (the prototype's unified model, UNI, its node-list and
  GPU-resident models and its generation loop, a 0.1.0 recurrent run, `extra_randkey_split`, depth
  offload, the 0.2.0 note on the NEAT defaults); compaction's rounding in one measured case on an
  Apple M4 Max; the `variance_rule` row names the runners' selection pin, and says that the
  neuromodulation runner's published numbers came from the prototype engine rather than that it
  reproduces them bit for bit.
- `docs/reproducing-experiments.md`: the pins as a third edit of the paper scripts after their
  release, a 0.5.0 sentence after 0.4.4's, and the prototype's equivalence with EMR under the pin.
- `README.md`: the prototype's equivalence with EMR under the pin, and compaction's rounding in one
  measured case on an Apple M4 Max.
- `docs/testing.md`: the measured compaction case among the CPU exceptions, and the paper tests'
  pins.
- `docs/hardware.md`: where 0.5.0's code ran (the suite, slow tests included, on a Xeon E5-2683 v4;
  part of the tests it changes on an Apple M4 Max) and that no GPU or TPU ran it; 0.4.4's run on
  GitHub's x86 runners, its slow paper tests among them; and that 0.5.0 computes the timed values
  with the pin.
- The paper READMEs and `emr-dynamic-functions/REPRODUCIBILITY.md` name the pin along with
  `variance_rule: legacy`. `emr-neuromodulation`'s README says that its published numbers came from
  the prototype engine and reproduce on 0.1.0, where its note said that the EMR runners reproduce
  them bit for bit.

### Tests and CI

- The tests that assert the default assert `true`; `false` keeps 0.4.4's draw, pinned as
  TensorNEAT's own case, and a configuration without the key draws as `true` does
  (`TestMemberParentsOnly` and `TestNeatOperatorSettings`, `test_configuration_parsing.py`). The
  island test sets the non-default `false`, so it fails if an island drops the run's block.
- `test_paper_imports.py` checks that every paper script that builds EMR, 23 of them, pins `false`,
  literally or through `prototype_selection()`, `probe_emr_config.py` aside, reading each block's
  entries in order as Python does (the last one wins), and that each `emr_settings.py` under a
  paper's scripts gives the pin while its switch is on. `_paper_base_config()`
  (`test_paper_validation.py`) pins `false` along with `variance_rule: legacy`, and the
  configuration check of E2's shape carries the pin.
- The tests that compare EMR with the prototype engine over generations pin `false` on EMR's side,
  since the prototype drew as `false` does: `test_prototype_reference.py`, the prototype loop of
  `test_generation_loop.py`, the UNI recipe of `test_unified_recipe.py`, and in `test_node_list.py`
  the node-list twin of the prototype's recurrent-network variant and the recipe of its
  GPU-resident variant. `capture_mode_baselines.py` pins `false` too, the draw of the records it
  wrote (`baselines/`).
- `TestCompactionEquivalence` (`test_recurrence_engages.py`): `plain` builds with the h->h cache
  off, the package's default, so it tests compaction rather than a cache hit across a change of the
  active set, which the new draw brings in the second generation; under the new draw an Apple M4
  Max puts `dynamic_global_sin`'s compacted and full-grid runs one float32 ulp apart, so on the CPU
  that case compares them as two compiled programs (`conftest.assert_close_across_programs`, 128
  ulps).

## 0.4.4

No computed value changes under the default settings: this adds an opt-in NEAT selection setting,
moves TensorNEAT to a version whose species update runs under JAX's x64 mode unpatched, corrects
and extends the documentation of where and how the package was verified, and tightens one test's
jax gate.

### Changed

- **TensorNEAT dcff5de** (from 5e6af0d). Its species update keeps one dtype per value: the
  branches of its stagnation check, its stagnation update and its member count take the species
  state's dtypes, and the rounding error of the spawn counts takes the counts' dtype before it is
  added to them. Under JAX's x64 mode the update therefore traces without a patch and raises no
  FutureWarning from that addition (an error in later jax). Under float32 nothing changes: the jaxpr
  of EMR's NEAT ask and tell and the XLA-optimized HLO of its tell are identical, and 12 EMR runs of
  30 generations give the same 1,800 values (an Apple M4 Max CPU, jax 0.6.1). Under x64 EMR gives
  the bits 0.4.3 gave with its patch, in every NEAT state value of 100 recorded generations.

### Added

- `neat_selection.member_parents_only` (default `False`) decides where a species takes its parents
  and elites. With `True` they come from its own members: at least min(2, members) survive as
  parents, and the species keeps no more elites than members. With `False` a species with fewer than
  2 / `survival_threshold` members breeds its children beyond the elites from its best member alone
  (below 1 / `survival_threshold` members through a 0/0 draw, which returns that member on jax
  0.6.1), and one with fewer members than `genome_elitism` that spawns more children than it has
  members copies other species' genomes as elites: those with the highest population indices,
  whatever their fitness. Under either value a member whose fitness is -inf (EMR's value for a NaN
  fitness) ranks with other species' genomes. Any value other than `True` or `False` raises, and the
  key placed in the `neat` block raises and names `neat_selection`. The setting is TensorNEAT's
  `member_parents_only`, and both of the package's NEAT builds pass it.

### Removed

- `emr_hyperneat/x64_compat.py` and its call in `create_config`, which gave TensorNEAT's species
  module a dtype-unifying `lax.cond` under x64: TensorNEAT dcff5de needs no patch.

### Documentation

- `docs/configuration.md`, "`neat` / population", describes `member_parents_only` and the species
  whose parents and elites it changes; its "64-bit floats" says that TensorNEAT's species module
  runs under x64 unpatched from the pin dcff5de on.
- `docs/reproducing-experiments.md` covers 0.4.4 where it says which releases give the papers'
  results.
- `docs/hardware.md`, a new page, gathers where the package's tests have run, by device and by the
  version whose code ran; the README's and `docs/README.md`'s tables of pages list it. Its figure,
  in a light and a dark version (`docs/figures/hardware_agreement_light.png` and
  `hardware_agreement_dark.png`, with the data in `hardware_agreement.csv`), shows how far the
  outputs of the same CPPN queries lie from an x86 CPU's on three other x86 CPUs, an Apple M4 Max,
  nine NVIDIA GPU models and a TPU v5e. The page says that the v5e computes the forward in a regime
  of its own, that the forward and the generation 0 of `test_golden.py`'s configuration gave the
  same bits on a one-chip host and on the first chip of an eight-chip host, and to keep a v5e's
  results apart from CPU and GPU results.
- `docs/hardware.md` gives, by device, how a CPPN query split into parts rounds apart from the same
  positions in one batch.
- `docs/hardware.md` lists where the suite has run with 0.4.2's, 0.4.3's and 0.4.4's code (with
  0.4.4's, the suite on an Apple M4 Max), by processor, GPU and TPU, with what ran and how many
  tests passed, and what has not been verified. It adds the GPU runs of earlier code: on V100s, the
  four test files 0.3.1 added, with 0.4.0's and 0.4.1's code, and the suite with 0.4.1's; and on an
  L40S, an A100 (PCIe, 40 GB) and an H100 PCIe, the four test files 0.4.1 added or changed, with its
  code. `docs/testing.md`'s T4 runs move there with the code that ran them: the four files 0.3.1
  added, with 0.3.1's code, and, with 0.3.2's, the tests 0.3.2 added or changed, which
  `docs/testing.md` called the tests this release adds or changes.
- The README shows the time per generation of one experiment on six machines, two CPUs and four
  GPUs, in a light and a dark version (`docs/figures/speed_light.png` and `speed_dark.png`, with
  every round in `speed.csv`), and `docs/hardware.md` gives the tables, how the times were taken
  and how a ratio from them is scoped. The experiment ran with 0.4.3's code: XOR, feed-forward, the
  h->h connection cache off, seed 42 and float32, at depths 3 to 7 and populations 150 and 1,000.
- `docs/testing.md`'s GPU, TPU and CI sections point to that list. Its GPU section says that the two
  test files 0.4.3 changes make 0.4.2's comparisons on a GPU and have not run on one in that form,
  and its TPU section that the v5e computes the CPPN forward in a regime of its own, with a pointer
  to `docs/hardware.md`'s advice to keep a v5e's results apart from CPU and GPU results.
- `docs/testing.md` gives, for a V100 (PCIe, 32 GB), an L40S, an A100 (PCIe, 40 GB) and an H100 NVL,
  the largest difference between two settlings in the settling comparisons of
  `tests/test_recurrent_rule.py`, and that under `XLA_FLAGS=--xla_gpu_deterministic_ops=true` every
  settling there repeated bit for bit and the two paths agreed. `docs/writing-experiments.md` says
  so too, that the flag is not validated on whole runs, and that on an RTX 2080 Ti (jax 0.6.1,
  matmul precision `highest`, a development version of 0.2.0) it put the substrate API's and the
  generation loop's fitness of the same genomes up to 0.50 apart in a dynamic h->h aggregation
  configuration (XLA's defaults: at most 0.0039) and gave one genome of a per-node-function
  configuration NaN outputs.
- `docs/installation.md` sets `JAX_DEFAULT_MATMUL_PRECISION=highest` for a GPU and says why: from
  Ampere on, JAX's default matmul precision on a GPU is TF32, which changed the substrate EMR built
  on a recorded run. `docs/testing.md` adds that the package itself does not set it, and
  `docs/writing-experiments.md` points to it.
- The README says that the bit-exact golden tests skip off jax 0.6.1, not off 0.6.x.

### Tests and CI

- `tests/test_configuration_parsing.py` checks that the setting reaches TensorNEAT's species
  controller in both NEAT builds and on every island, that a value other than a bool raises, and, on
  TensorNEAT's own small-species case, that `True` draws a species' parents and elites from its
  members while `False` draws as a configuration without the key does and takes a small species'
  extra elites by population index, not by fitness. A slow test compares short runs with the setting
  on, off and absent.
- `tests/test_x64.py` drops the tests of the removed patch. Its control now checks that
  `create_config` leaves TensorNEAT's species module as it is and that three generations under x64
  raise no FutureWarning from the spawn counts' addition; with TensorNEAT 5e6af0d the first tell
  raises instead.
- `tests/test_golden.py` runs `test_golden_xor_trajectory` only on jax 0.6.1, the version its values
  were recorded on, as the other `golden_cpu` tests do; it ran on any jax 0.6.x. Its values have not
  been checked on another version, and an install without the lockfile resolves jax 0.6.2.

### Corrections to earlier entries

- 0.4.0's entry says that, a node's update being a select, a batched forward gives the same bits
  whatever the batch. For the positions of a query, that holds on the one arm64 CPU measured, an
  Apple M4 Max, and not on the four x86 CPUs, nine NVIDIA GPU models and TPU v5e of
  `docs/hardware.md`'s figure.
  TensorNEAT 5e6af0d's forward of 150 evolved CPPNs, vmapped over the genomes and queried at 64, 66,
  99, 300 and 1,024 positions in one batch and in 2, 3 and 4 parts (jax 0.6.1, float32), gave the
  whole batch's bits in all 15 splits on the M4 Max under single-threaded Eigen, but not in 6 on the
  x86 CPUs (single-threaded Eigen; up to 4.9e-7), 2 to 9 on the GPUs (matmul precision `highest`;
  up to 7.2e-7) or 3 on the v5e (libtpu 0.0.15, `highest`; up to 5.4e-6), on outputs in [-1, 1];
  `docs/hardware.md` gives each device and its settings. On those x86 CPUs and GPUs, TensorNEAT
  49c193d, which 0.3.4 pins, gives 5e6af0d's bits in every query, so 0.4.0 changed none of these
  values there. On the v5e no split of 49c193d's differs, and 5e6af0d's 1,024-position query in one
  batch differs from 49c193d's by up to 5.4e-6.
- 0.4.0's entry times a generation on "an x86 CPU (16 cores of a Xeon E5-2683 v4)". The process ran
  on 16 logical CPUs of a two-socket Xeon E5-2683 v4 host, 8 cores of one socket and their
  hyperthreads, with jax 0.6.1, float32 and `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`, and
  each figure is a ratio of median generation times, the first generation left out, over 5
  interleaved rounds (3 at population 1,000). Each figure times 0.3.4's engine with a prototype of
  the change it measures, not 0.4.0's own code. The 0.63 at depth 3 and 0.50 at depth 5 in the
  entry's TensorNEAT item were timed under the batched query with TensorNEAT 9b7267e's forward
  (5e6af0d's parent, before the change that selects a summing node's activation as a batched
  forward does); with 5e6af0d's forward and the same query a generation takes 0.64 of 0.3.4's time
  at depth 3, and depth 5 was not timed with it. The 0.11, 0.13 and 0.55 in its query item time
  5e6af0d's forward with every query mapped one genome at a time, as `auto` maps them on x86.
- 0.4.1's entry gives the largest difference measured between two settlings of
  `tests/test_recurrent_rule.py`, 4.6e-6, on an NVIDIA H100: that card is an H100 NVL, not the
  H100 PCIe that `docs/hardware.md` lists for 0.4.1's code.

## 0.4.3

No computed value changes: this release gives two test files allowances on a TPU and adds a TPU
section to the testing documentation.

### Tests and CI

- `tests/test_cppn_activations.py` and `tests/test_golden.py` take allowances measured on a TPU v5e
  (jax 0.6.1, libtpu 0.0.15, `JAX_DEFAULT_MATMUL_PRECISION=highest`), where both failed: `jnp.tanh`
  there differs from NumPy's by up to 4.4e-5 at the test's 25 points in [-3, 3], past the file's
  2e-6, and the golden configuration's generation-0 best is 1.2379e-4 relative below the CPU pin,
  past the 1e-4 (`GPU_TRAJECTORY_RTOL`) that `test_golden.py` allowed on every backend but the
  CPU. On a TPU, `test_cppn_activations.py` compares within an absolute 9e-5 (`TPU_ATOL`) and
  `test_golden.py` the device's generation 0 with the pins within a relative 3e-4
  (`TPU_GOLDEN_RTOL`): twice the largest difference measured there, rounded up to one significant
  figure. Both pass on the v5e with them; the comparisons on the CPU and on a GPU are unchanged.
- `tests/test_golden.py` checks the CPU values against the pins before it compares the device's
  own, so on a GPU or a TPU the exact check runs whether or not the device's values are within the
  allowance.

### Documentation

- `docs/testing.md` has a section on a TPU: the five files that have run on one, a TPU v5e, and the
  two allowances. Its `golden_cpu` row says that the check runs in a CPU subprocess on any backend
  but the CPU, and names the allowances of the device comparison.
- `docs/reproducing-experiments.md` covers 0.4.3 where it says which releases give the papers'
  results.

## 0.4.2

Computed values change in three cases only: a flat configuration whose settings add CPPN outputs or
inputs; a configuration whose settings sit next to an empty `algorithm_params.emrhyperneat`; and a
recurrent one whose nodes take `product` or `maxabs` under `hh_aggregation_mode: dynamic` (Fixed). A
function count outside its list, a CPPN output channel that is negative or not an integer and a
substrate palette entry outside `ACTIVATION_LIST` now raise.

### Fixed

- **A flat configuration keeps its settings when they add CPPN outputs or inputs.** Passed without
  `algorithm_params.emrhyperneat` (the flat form), a configuration whose settings add CPPN outputs
  (per-node activations or aggregation from the CPPN, LEO, a CPPN gate, receptors or modulatory
  neurons from the CPPN, an explicit `num_cppn_outputs`) or inputs (geometry seeding) lost the
  settings the base class reads: `create_config` put the CPPN's genome settings in a new
  `algorithm_params.emrhyperneat`, and the base class read that block alone, so `max_depth` and the
  other substrate discovery settings, `fitness_mode`, the population and `neat`, the `neat_*`
  blocks, `substrate`, `swarm` and `cppn` took their defaults, with a warning that the
  `emr_hyperneat` block was missing. The features the subclass reads (per-node functions,
  aggregation, recurrence, neuromodulation, LEO, the execution mode) still applied. Every release
  had it. These settings now come from the configuration's top level, as they did when nothing was
  added. The nested form, which every paper's script uses, is unchanged.
- **An empty `algorithm_params.emrhyperneat` is the flat form for every setting.** Next to settings
  at the top level, the base class read the top level and the subclass read the empty block, so the
  subclass's features (per-node functions, aggregation, recurrence, neuromodulation, LEO, the
  execution mode, the strategy and its islands, `weight_threshold`) took their defaults without a
  warning, whatever the CPPN. Every release had it. Both now read the top level, as does each island
  of `ISLAND_MODEL`. `None` there, which raised, counts as empty.
- **`dynamic_functions.num_activations` and `aggregation.num_aggregations` count functions that
  exist**: an integer from 1 to 18 (`ACTIVATION_LIST`) and from 1 to 6 (`AGGREGATION_LIST`),
  checked in every mode and with a palette too, in `create_config` and in
  `SubstrateConfig.validate`, so a placeholder such as 0 where the mode reads no count raises now.
  Any value was accepted, and a node whose decoded index had no function took none: its own
  activation gave 0, and its aggregation 0, or the plain sum with
  `aggregation.use_true_aggregation: false` and on the hidden-to-hidden side of
  `hh_aggregation_mode: dynamic`. Above the list's length that was the nodes that decoded past its
  end, and at 0 every node, as at a negative count in the decoded modes; in the random modes a
  negative count gave every node the list's first function (`tanh`, `sum`). No paper's script sets
  `num_activations`, so it keeps its default, 4; nine set `num_aggregations` to 6.
- **A CPPN output channel is an output of the CPPN, and a substrate palette holds `ACTIVATION_LIST`
  indices.** `create_config` checked only that a `cppn_output_indices` channel was below
  `num_cppn_outputs`, so a negative one passed and read an output counted from the end, LEO's
  included, where `SubstrateConfig.validate` refused it. `SubstrateConfig.validate` did not check
  `palette`: an empty palette or an entry past the list failed later, and a negative entry wrapped
  to another function. Both raise now, as the generation loop's palette check does. Every release
  had them, the substrate API since its first, 0.2.0. A NumPy or JAX integer array passes as either
  palette; 0.3.0 to 0.4.1 refused a JAX array as the aggregation palette.
- **`hh_aggregation_mode: dynamic` applies `product` and `maxabs` on the hidden-to-hidden side.** A
  node whose aggregation is `product` or `maxabs` summed its hidden-to-hidden inputs, while its
  input side applied the function. Every release had it. `product` now multiplies the node's
  contributions, each clipped to [-10, 10] as on the input side, and `maxabs` keeps the one of
  largest magnitude (of `a` and `-a`, `a`; the input side keeps the first in input order). No
  paper's configuration sets `hh_aggregation_mode`.
- **`scripts/fetch_results.py` tries a request again while Zenodo is busy.** Zenodo answers some
  requests with HTTP 429 (Too Many Requests), 500, 502, 503 or 504, and such answers often pass
  within seconds. The script stopped at the first one: with a message to retry when it came while
  reading the record, and with a traceback when it came while downloading the archive. It now
  tries each request again after 2, 4, 8 and 16 s and gives each request a 60 s timeout, where
  none had one. A download that still fails, ends before its length or breaks mid-transfer stops
  with the record's message, which says how to fetch the archive by hand. The archive is written
  to a `.part` file, renamed once complete, so a failed download leaves no partial archive and
  keeps one that an earlier `--keep` run left.

### Documentation

- `docs/configuration.md` describes the flat form and the range of `num_activations` and
  `num_aggregations`.
- `docs/configuration.md` says what `hh_aggregation_mode: dynamic` applies on the hidden-to-hidden
  side, and `docs/writing-experiments.md` that its `product` multiplies in no fixed order on a GPU.
- `docs/reproducing-experiments.md` says when `scripts/fetch_results.py` tries a request again.
- `docs/testing.md` and the `network` marker say when the live Zenodo tests skip.
- The README names the per-node paper's runners that give 0.1.0's results from 0.2.0 on (E1, E2,
  E7, E8 and E9, which ran EMR on 0.1.0; E3, E4 and E5 ran the prototype engine there), and
  `docs/reproducing-experiments.md` covers 0.4.2 where it says which releases give the papers'
  results.

### Tests and CI

- `tests/test_configuration_parsing.py` builds the engine from the flat and the nested form for
  each setting that adds CPPN outputs or inputs, and an island's engine from the flat form, from an
  empty and a `None` `algorithm_params.emrhyperneat` and from the nested form, and compares the NEAT
  configuration and every scalar setting; and it checks both function counts in `create_config` and
  in `SubstrateConfig.validate`.
- `tests/test_configuration_parsing.py` checks the CPPN output channels in `create_config` and the
  activation palette in `SubstrateConfig.validate`.
- `tests/test_dynamic_aggregation.py` compares the hidden-to-hidden scatter with a per-node
  reference for all six functions.
- The subprocesses that run the cases of `tests/test_multi_device_parity.py`,
  `tests/test_islands.py` and `tests/test_device_split.py` on 2, 3 and 4 forced CPU devices may take
  3,600 s (`parity`, `placement_run`) and 7,200 s (`split_parity`, `split_run`), where they had
  1,800 s and 3,600 s. A busy machine took `parity` and `placement_run` past the old limits, so
  their cases errored, and took `split_run` to 3,405 s of its 3,600 s; only a hang should reach the
  new ones.
- `tests/test_data_release.py` checks that the fetcher tries an HTTP 429, 500, 502, 503 or 504
  answer again after the waits above and raises another error at once, that a download writes the
  archive after such an answer and refuses a transfer shorter than its length, and that a download
  that fails (no answer, a short transfer, a broken chunk, a TLS error) stops with the advice,
  leaves no partial file and keeps an earlier archive. Its live tests read Zenodo through the same
  retries, and skip only when Zenodo cannot be reached or still answers one of those codes; another
  answer, such as a record moved or removed (404), fails them, where any error made them skip.

## 0.4.1

Computed values change in two cases only: a configuration whose CPPN activations name `cos`, `abs`,
`square` or `cube`, and, on a GPU, a process that uses `cppn_query_mapping` or
`set_cppn_query_mapping` (Fixed).

### Fixed

- **The CPPN activations `cos`, `abs`, `square` and `cube` compute what they name**
  (`cppn.activation`). The configuration accepted the four names, and their nodes ran as `sigmoid`;
  so did the CPPN's output when `cos`, `square` or `cube` was the `default`. A configuration that
  names one of them evolves other networks than before, and `docs/configuration.md` says how to
  reproduce an earlier run. Every other configuration keeps its functions and its values. An
  activation, aggregation or species fitness name without a function now raises where it was
  replaced by another.
- **`execution.cppn_query_mapping` belongs to the `EMRHyperNEAT` whose configuration names it.** In
  0.4.0 it was one setting for the process: making another `EMRHyperNEAT` put it back to `auto`, and
  configuring another replaced it, so the first one's next queries ran under a mapping its
  configuration did not name. That cost speed on a CPU, and on a GPU it could change outputs by the
  few ulp between `vmap` and `per_genome`. `emrhyperneat_base.set_cppn_query_mapping` now sets what
  `auto` means for the process, and no `EMRHyperNEAT` resets it.
- **A new mapping reaches every query already compiled.** 0.4.0 compiled the one-output queries
  again under it; the multi-output ones (per-node functions, LEO and neuromodulation read from CPPN
  outputs) and a loop compiled under `generation_loop: while_loop` kept the mapping they were
  compiled under.

### Documentation

- `docs/configuration.md` describes `cppn.activation`: its settings, its defaults and the function
  behind each name.
- `docs/configuration.md` documents `execution.cppn_query_mapping`, `execution.cppn_query_map_from`
  and `EMR_CPPN_QUERY_MAPPING`, which 0.4.0 added, and `docs/architecture.md` says that a query is
  one batch across the population on a GPU, not on every device.
- Under `per_genome` a genome saves loop steps, not branches as 0.4.0's entry and comments said:
  TensorNEAT's forward computes every activation option of a node and selects one, under either
  mapping.
- The README and `docs/reproducing-experiments.md` cover 0.3.3 to 0.4.1 where they say which
  releases give the papers' results.

### Tests and CI

- `tests/test_cppn_activations.py`, in the nightly's shard 2: every name the configuration accepts
  against its function in NumPy, in a hidden node and at the output of a CPPN, and the refusals.
- `tests/test_query_mapping.py` checks that another `EMRHyperNEAT`, made or configured, leaves an
  object's mapping alone, that only `auto` follows the process and the environment, and that a new
  mapping reaches each kind of compiled query and keeps the earlier one. On a GPU it compares the
  two mappings as two programs are, no longer bit for bit.
- On a GPU, `tests/test_recurrent_rule.py` compares two settlings within 1e-4
  (`GPU_TRAJECTORY_RTOL`) of the compared array's largest finite magnitude; it allowed 1e-4 of each
  value. The `'drive_once'` rule's recurrent input and the dynamic h->h aggregation are
  scatter-adds, which a GPU accumulates in an order that can change from run to run, and rounding
  moves a value by a fraction of the magnitudes it is computed from. So a settled state near zero
  could differ by more than 1e-4 of itself: on an NVIDIA V100, L40S, A100 and H100 (jax 0.6.1),
  `test_a_node_rule_settles_as_the_partial_it_replaces` failed in some runs, or in every run tried.
  The largest difference measured between two such settlings was 4.6e-6 of that magnitude, on the
  H100. The comparisons on a CPU are unchanged.
- On a GPU, two more comparisons of `tests/test_substrate_recurrent_neuromodulation.py` take the
  allowance that file gives a `'drive_once'` settling (`GPU_SCATTER_ATOL`):
  `test_a_given_neuromodulation_is_held_to_the_loops_rules` and
  `test_one_genome_alone_is_its_row_in_the_population`. With the connections summed in another
  order, as a GPU can, the first failed in 16 of 200 orders on a CPU and fails in none now.

## 0.4.0

No computed value changes on CPUs under the default settings. TensorNEAT moves to a version whose CPPN forward
is faster, and the CPPN query runs its genomes one at a time on CPUs.

### Changed

- **TensorNEAT 5e6af0d** (from 49c193d). It brings upstream TensorNEAT up to `ee204900e8`: gradient support
  (`BaseGenome.grad`), crossover by hash, and batched evaluation (`pop_batch_size`). From other forks it takes:
  - a fix for fitness-based species sizing (`species_number_calculate_by: fitness`; the default is `rank`): an
    empty or stagnated species slot made every species' offspring rate NaN;
  - two options, off by default and unused by EMR-HyperNEAT: `member_parents_only` keeps a small species'
    parents and elites within it, and `max_in_degree` stores a node's inbound connections in a padded table.

  Its own changes to the CPPN forward:
  - the forward stops at the end of its topological order;
  - it walks the order without its input nodes, whose steps a batched query computed and discarded;
  - a summing node's update takes one select per input, and its activation is selected as a batched query
    selects it;
  - float64 genomes hash in crossover;
  - a node's update is a select, so a batched forward gives the same bits whatever the batch.

  Under the default settings every EMR-HyperNEAT value is unchanged on arm64 and x86 CPUs: the
  defect-regression, path and substrate digests, this suite with its arm64 golden values, and the CPPN forward
  bit for bit on an RTX 2080 Ti. A generation is faster: XOR, feed-forward, h->h cache off, population 150, on an
  x86 CPU (16 cores of a Xeon E5-2683 v4), it takes 0.63 of 0.3.4's time at depth 3 and 0.50 at depth 5.
- **The CPPN query maps its genomes one at a time on CPUs** (`execution.cppn_query_mapping`, default `auto`).
  - A query used to batch its chunk of genomes (vmapped). Now each runs only its own branches and loop steps, in
    a working set that fits a core's cache.
  - `auto` maps every query on x86 CPUs and from 2,048 positions on other CPUs, and keeps the batched query on
    GPUs and TPUs.
  - On a CPU the outputs are the same bits under every mapping. On a GPU, `per_genome` changes some outputs by a
    few ulp, because a GPU's reductions round by batch shape.
  - XOR, feed-forward, h->h cache off, on the same x86 CPU: a generation takes 0.11 of 0.3.4's time at depth 5
    and population 150, 0.13 at population 1,000, and 0.55 at depth 3.

### Added

- `execution.cppn_query_mapping` (`auto`, `vmap` or `per_genome`) and `execution.cppn_query_map_from` (the
  positions from which `auto` maps a CPU query). The environment variable `EMR_CPPN_QUERY_MAPPING` overrides
  `auto` for a process.

### Tests and CI

- `tests/test_query_mapping.py`, in the nightly's shard 2, tests:
  - the rule `auto` follows, by CPU and device;
  - the settings, the environment's override and the refusals;
  - the same bits under both mappings at 64, 98, 99 and 340 positions on an evolved population. A TensorNEAT
    whose forward runs a real switch on one genome fails it at 98 and 99 positions on an Apple M-series CPU.

## 0.3.4

No computed value changes: this release fixes the end of `run_experiment` and adds tests.

### Fixed

- **`run_experiment` returns its summary.** It raised `TypeError` at its end: the storage that
  records each generation's metrics was a stand-in that accepted every call and kept nothing, and
  the summary iterates over the kept generations. The storage now keeps every generation's metrics
  in memory, as the generation returned them and in order, whatever adapter is named, and
  `get_optimal_adapter` names `'memory'`; nothing is written to disk. The summary counts the
  generations, holds each one's metrics and gives the best fitness, the total time and whether the
  target was reached. After the run, `metrics_history` holds its generations and `get_best_fitness`
  and `get_final_stats` read them (in 0.3.3, after a `run_experiment`, the history could not be
  iterated and both raised the same `TypeError`); a second run on the same instance keeps only its
  own generations, and assigning an empty list to `metrics_history` clears it
  (`tests/test_run_experiment.py`, whose two tests fail with `TypeError` on 0.3.3). Before any run,
  these calls return what they returned.

### Tests and CI

- `tests/test_setting_checks.py` (21 items): the refusals of `dynamic_functions.sparsity`, of the
  modular settings and of `palette_evolution` outside the modes that read them, and their
  acceptance where they apply; an empty `activation_name`; neuromodulation levels named as the
  prototype names them; the multi-task names.
- `tests/test_recurrent_rule.py` runs its settling checks under both settling rules, `'emr'` and
  `'drive_once'`: a registry function's settling compiles once, a reused step settles as a step
  made per call, a node rule settles as the partial it replaces, only functions made once enter the
  step caches, and a recurrent generation compiles nothing during its evaluation, now also over
  `modulatory_neurons_cppn` and 16 configurations of the modulatory options (`'drive_once'` over
  those without neuromodulation); its multi-task evaluator check adds the `return_hidden` and
  branch-gating evaluators. `tests/test_substrate_recurrent.py` checks the settled states and a
  genome with no active position under `'drive_once'`. The two files hold 48 more items (258), and
  the ids of the `'emr'` cases gain the rule's parameter (`[False]` becomes `[False-emr]`).
- The nightly runs the two new files: `test_setting_checks.py` in shard 2 and
  `test_run_experiment.py` in shard 3.

## 0.3.3

No computed value changes: this release changes the continuous integration, the testing
documentation and one comment.

### Tests and CI

- The CI and Paper validation workflows install as the README does: `pip install -e . -c
  requirements-lock.txt`, then TensorNEAT and pytest under the same constraints, then `pip check`,
  which fails the job on a dependency conflict. They installed TensorNEAT's dependencies without
  constraints, so pip installed numpy 2.5 (with mujoco 4.0) past this package's
  `numpy>=1.24,<2.0`, printed the conflict and went on: GitHub's checks of every release so far ran
  on numpy 2.5, not on the lock's numpy 1.26.4, on which the published results and the golden values
  were recorded.
- The nightly runs each test file in its own pytest process, two at a time, each output line
  prefixed with its file (a file whose tests are all deselected passes). A process keeps every
  program XLA compiles for it, so the two xdist workers that took a shard's files in turn grew with
  every file: shard 2 reached 22 GB of resident memory on an Apple M4 Max, past a GitHub runner's
  16 GB. A process per file holds one file's programs, and `test_multi_task.py` and
  `test_neuromodulation.py`, the two largest, run in shards of their own (8 and 9): in Linux arm64
  containers under `act`, capped at 14 GB without swap, the nine shards peaked at 6.3 to 9.4 GB of
  anonymous memory. The runner's memory is logged once a minute during the run, so the log of a
  job whose runner is lost shows what it had left.
- The nightly's check that every test file is assigned to exactly one shard reads the number of
  shards from `SHARDS`, whose lines must be numbered from 1, and compares it with the matrix except
  under `act`, whose `--matrix shard:N` runs one shard: the single-shard `act` command in
  `docs/testing.md` stopped at that check.
- Documentation: `docs/testing.md` describes the nightly's process per file and the runners' swap
  (3 GB, or none on some images), gives its single-shard `act` command a runner's four CPUs and
  14 GB without swap, and gives every `act` job a Python of its own (`act` keeps what
  `actions/setup-python` installs in one Docker volume for all its runs, and `pip check` fails on
  what earlier runs left there).
- `engine/generation_mixin.py`: a comment on the per-genome fitness cache no longer names an example
  use.

## 0.3.2

### Added

- **An opt-in guarded softplus.** `dynamic_functions.guarded_softplus` (a bool, False by default;
  any other value raises, `None` included) and `SubstrateConfig.guarded_softplus` (a bool, appended
  last, False by default; `validate` and every substrate forward refuse any other value), declared
  in `SUBSTRATE_CAPABILITIES` as `guarded_softplus`; `substrate_config` carries the key. With it on,
  every softplus the evaluation applies (palette index 7, a `softplus` hidden or output activation,
  a multi-task activation, `evaluate_with_neurotransmitter`'s `activation_name`) and every one the
  substrate API's dense, compiled and recurrent forwards apply, with and without true
  neuromodulation, is `e = exp(x); where(isinf(e), x, log1p(e))`: `x` where the published
  `log1p(exp(x))` is inf in float32 (from 88.72284 on), the published value elsewhere, bit for bit
  (measured on an Apple M4 Max, jax 0.6.1, CPU, as is the gradient below). The infinities it
  removes, and the NaN they made where they met a zero weight or the output inversion, become
  finite. It is a value guard: its gradient is the published form's, NaN from 88.72284 on. It is in
  neither `ACTIVATION_LIST` nor `ACTIVATION_FUNCTIONS`
  (`emr_hyperneat.emrhyperneat.activation_function(name, guarded_softplus)` gives it), so no name,
  index, palette or draw changes, and `vocabulary.ACTIVATION_FUNCTIONS['softplus']` stays the
  published form. With it on, an evaluation that applies a softplus compiles another XLA program
  than the published setting's (the generation's forwards, the multi-task evaluators, the per-node
  node rules and the substrate API's compiled and recurrent forwards), and the substrate API's
  recurrent forward compiles its own program whenever the setting is on, the same operations where
  no softplus is applied; another program can round unrelated operations apart: on an Apple M4 Max
  (jax 0.6.1, CPU, single-threaded Eigen) the recurrent forward's outputs under `drive_once` with
  per-node activations and without neuromodulation were up to 28 ulps apart, every other compared
  program bit for bit. With it off the setting changes no computed value: `softplus` is the
  published form and overflows as 0.3.1's Known limitations describe. `SubstrateConfig` has a 42nd
  field for it: a configuration's `_asdict()` gains `'guarded_softplus': False` as its last item,
  and its `len`, `repr`, equality and hash against a 0.3.1 tuple of the same 41 values change;
  `SubstrateConfig(*values)` and keyword construction of 0.3.1's values still build, and
  `SubstrateConfig._make` of 41 values raises `TypeError`. `EMRHyperNEAT.DYNAMIC_FUNCTIONS_KEYS`
  holds the new key, so the message for an unknown `dynamic_functions` key lists one more setting
  (`tests/test_guarded_softplus.py`).

### Changed

- The substrate API's feed-forward forwards, the dense one and `compiled=True`, refuse node rule
  `anti` with the output inversion on (any true value), with the configured settings or a
  caller-built `SubstrateNeuromodulation`, at any channel count, with the recurrent path's message
  (`... set output_inversion False`). The generation loop never inverts under `anti`, but
  `NeuromodulationSettings(node_rule='anti')` defaults the inversion to on, and 0.3.1 ran it: with
  the default vector, whose fourth entry is 1.0, its outputs were those with the inversion off, and
  with the loop's five- and six-channel task vectors (one-hot, the fourth entry 0 for every task but
  `nand`) the dense forward returned exactly one minus its outputs with the inversion off for four
  of the five tasks, and so did the compiled forward. A hand-built
  `NeuromodulationSettings(node_rule='anti')` now needs `output_inversion=False`. The refusal is a
  check of the settings, made before those of the arrays and the vector, so such a call that 0.3.1
  refused or failed for another reason raises this `ValueError` now: receptors or base gains that do
  not cover the substrate, inputs that do not convert, an unknown configured function (a `KeyError`
  in 0.3.1), a vector too short, under `compiled=True` receptors without the channels the node rule
  reads, a strength or vector entry not finite in float32 or inputs of another shape, and in the
  dense forward a call that failed inside the computation (inputs of another width, or receptors
  without the channels the rule reads, with JAX's `TypeError`). The mode stays unread under `anti`,
  more than four channels still run with a vector of that length (the loop's multi-task mode reads
  them), and `SubstrateConfig.validate` still accepts the combination on a feed-forward
  configuration, since building and querying read no neuromodulation setting and `substrate_config`
  never returns it. No call that runs gives other values
  (`tests/test_substrate_neuromodulation_refusals.py`).
- The recurrent forward under true neuromodulation refuses an entry of the neurotransmitter vector
  that the node rule reads (the first three, every one under `anti`) and that is not finite in
  float32, the precision it reads the vector at (1e40, finite in float64, is inf there), given
  through `substrate_neuromodulation(substrate, neurotransmitter=...)` or in a caller-built
  `SubstrateNeuromodulation`, with or without `return_states`, under either settling rule, with a
  `ValueError` that names the entries read. Each genome is evaluated on its own positions,
  zero-padded to a bucket size, and a padding position is inert only at finite entries: in 0.3.1 an
  infinite entry made m = receptors @ nt NaN at every padded position (0 * inf), so a genome's
  outputs depended on its bucket size (on XOR at depth 3, 20 genomes, seed 42, entry 0 at +inf or
  1e40; an Apple M4 Max, jax 0.6.1, CPU, single-threaded Eigen: 2 of the 4 genomes that fill their
  bucket stayed finite, and all 20 were NaN with every bucket doubled), and a NaN entry made every
  output of every genome NaN. The check comes after every check the forward made before the
  computation, so a call one of those refuses keeps its message; a call with such an entry that
  0.3.1 refused inside the computation (inputs of another width, with JAX's `TypeError`) raises this
  `ValueError` now. The inversion's entry (the fourth, outside `anti`), entries the node rule does
  not read and finite entries of any magnitude stay open, the dense feed-forward forward is
  unchanged, and the compiled forward's refusal keeps its message, its entry check now shared with
  the recurrent forward. A finite entry can still overflow `s m`, or m itself, at a genome's own
  positions, which no entry check sees. No call that runs gives other values
  (`tests/test_substrate_neuromodulation_refusals.py`).
- `evaluate_with_neurotransmitter`'s `fitness_mode` and `modulation_mode` default to None, the modes
  the last generation's selection scored with: `emr_hyperneat.fitness_mode` and
  `neuromodulation.modulation_mode` after a single-task generation, and `multitask.fitness_mode` and
  `multitask.modulation_mode` (`mse` and `full` without a multitask block) after
  `run_generation_multitask` (its list form, its call form, and `run_generation` with an enabled
  multitask block), whatever the single-task settings say. In 0.3.1 they were `mse` and `full`
  whatever the generation ran, so after a generation that selected on other modes every genome
  scored otherwise than selection had: on XOR (depth 2, population 20, seed 42, one generation; an
  Apple M4 Max, jax 0.6.1, CPU, single-threaded Eigen) by up to 0.134 under `gating_only` or
  `gain_bias_only`, 0.398 under `bce` or `accuracy`, 0.498 after a list form on XOR and AND
  selecting on `gating_only` and `bce`, and 0.535 after the call form on the same two tasks
  selecting on `gain_bias_only` and `bce`; after those single-task generations the call gives each
  generation's own fitness of every genome there, bit for bit (NaN where the generation recorded
  `-inf`). A call that names one mode takes the other from the generation; a call that names both
  scores as in 0.3.1, and so do `evaluate_with_custom_nt` and
  `evaluate_multi_task_true_neuromodulated`, which name `mse` and `full`, as documented. After a
  list form that raises once its inner generation has run, a call without modes scores with that
  list form's modes (0.3.1 scored `mse` and `full`). Under node rule `anti`, which takes
  `modulation_mode: full` only, only a fitness mode other than `mse` changes such a call. After a
  single-task generation under `emr_hyperneat.fitness_mode: ce`, which the multi-task evaluators do
  not compute, a call without `fitness_mode` raises a `ValueError` that asks for one (0.3.1 returned
  1 - MSE) (`tests/test_evaluator_mode_and_list_form.py`).
- Documentation: under `drive_once`, `steep_gate` and the output inversion, the settling states an
  NVIDIA T4 put up to 5.9e-3 apart on a repeat in one run, and 2.3e-3 in another, were one steady
  genome's, its outputs within 1e-3; 0.3.1's Known limitations, `docs/testing.md` and two comments
  of `tests/test_substrate_recurrent_neuromodulation.py` called the first a chaotic genome's.
- Documentation: `docs/testing.md` said that 0.3.1's four new test files had not passed on a GPU;
  they pass on an NVIDIA T4, as 0.3.1's Known limitations says.
- Documentation: the generation loop refuses node rule `anti` with more than four channels in
  single-task mode only; with `multitask.enabled` it reads every channel of each task's vector, as
  the feed-forward forward does with a vector a caller gives. 0.3.1's Added and Known limitations
  entries and `docs/architecture.md` counted the channel count among the loop's refusals without
  that qualifier.
- Documentation: at a strength that is not finite, the dense feed-forward forward gives the loop's
  outputs: every output NaN at a NaN strength under the node rules that read the strength
  (`steep_gate` under `gating_only` does not), and at +-inf or 1e40 finite or NaN outputs by node
  rule, mode and hidden activation. 0.3.1's Known limitations and `docs/architecture.md` said every
  output NaN.
- Documentation: a NaN entry of the vector that the node rule reads makes m NaN at every position,
  so both feed-forward forwards give NaN at every output of every genome; 0.3.1's
  `docs/architecture.md` and a docstring of the compiled forward's refusal counted it with an
  infinite entry, for which the two forwards put NaN at different genomes.
- Documentation: `docs/testing.md` said that GitHub's hosted runners have two vCPUs, and its `act`
  example that two cores and 7 GB are a GitHub runner's; the nightly's runners logged four CPUs and
  16 GB of memory, on which `-n auto` starts two workers. `docs/architecture.md` named the test that
  pins the overflow threshold's operands as the one that searches a raster row for it; the search is
  `test_an_output_at_the_overflow_threshold_can_overflow_in_one_forward_only`'s.

### Fixed

- **The list form's inner generation.** The list form of `run_generation_multitask` (its call form,
  and `run_generation` with an enabled multitask block) built each generation's substrate with an
  inner generation that also evaluated the first task, under the single-task fitness and modulation
  modes and the first configured task's vector (the single-task vector without an enabled multitask
  block), and told NEAT a state the list form then dropped. Selection never read it, but
  `_cached_fitnesses`, `_last_fitnesses` and the fitness fields of `get_extended_metrics()` (the
  object `get_recurrence_metrics()` returns) kept that first task's fitness: on XOR, AND and OR
  (depth 2, population 30, seed 42, three generations; an Apple M4 Max, jax 0.6.1, CPU,
  single-threaded Eigen) every genome's, off the aggregated fitness by up to 0.32, and a best of
  0.760 where selection's was 0.809. The inner generation now builds the substrate, the caches and
  the receptors and evaluates nothing; those records hold the aggregated fitness NEAT is told, and
  selection is unchanged, bit for bit on the CPU (the told state, the per-task and aggregated
  fitness and the metrics, against a recomposition on a second engine:
  `tests/test_evaluator_mode_and_list_form.py`). The extended metrics' step timings are the inner
  generation's: `time_evaluation_ms` and `forward_pass_ms` hold its receptor derivation and
  `time_neat_evolution_ms` is 0 (the tasks' times are the metrics' `per_task_times_ms`). A call that
  raises once the inner generation has run keeps that generation's arrays, receptors and counter, as
  before, and records no fitness: `_cached_fitnesses` and `_last_fitnesses` are None and the
  extended fitness fields NaN (0.3.1 kept the first task's), and the default modes of
  `evaluate_with_neurotransmitter` are that call's.

### Tests and CI

- `tests/test_multitask_after_compaction.py` names the cases of
  `test_branch_gating_routes_the_evaluated_positions` in `BRANCH_GATING_CASES`, and
  `test_the_branch_gating_cases_cover_both_pairings` checks, from their generations, that they keep
  a bucket at the ceiling and one below it. Only the case at the ceiling catches a routing that
  tells a compacted generation by its weights' length instead of its active indices, and no test
  checked that the cases kept one.
- `tests/test_substrate_compiled_forward.py`:
  `test_an_output_at_the_overflow_threshold_can_overflow_in_one_forward_only` tries the feed-forward
  configurations in order, `combined_approx` first, until a genome's dense sum rises past 88.72284
  (ln(FLT_MAX), where `softplus` overflows) along a raster line, instead of assuming that
  `combined_approx` has one. With `jax_threefry_partitionable` set to False no `combined_approx`
  genome reaches that value on the test's raster (an Apple M4 Max, jax 0.6.1), and the test failed
  at this precondition; there it now searches `geometry_seeding`. Under the default of every JAX
  version the package supports it searches `combined_approx`, as before.
- New test file `tests/test_substrate_neuromodulation_refusals.py`: node rule `anti` with the output
  inversion on (`True`, `1` or numpy's `True`) refused by both feed-forward forwards, configured,
  caller-built on a configuration with and without neuromodulation settings, and hand-built at the
  default inversion at 2 to 6 channels, the settings checked before the arrays and the vector; a
  vector entry the node rule reads that is not finite in float32 (+-inf, NaN, 1e40) refused on a
  recurrent substrate under both settling rules and under `anti`, with and without `return_states`,
  and by the check itself on a float64 vector, as the forward receives it under `JAX_ENABLE_X64`.
  Controls: `anti` without the inversion (the mode unread, five and six channels read), `validate`
  on a feed-forward configuration, the inversion's entry and the entries nothing reads, entries of
  float32's largest magnitude with every bucket doubled, the earlier checks' messages, and the
  feed-forward forwards' own vector checks.
- New test file `tests/test_evaluator_mode_and_list_form.py`: `evaluate_with_neurotransmitter`
  without modes against the evaluator under the modes the generation's selection used, after a
  single-task generation (and, under single-threaded Eigen, against that generation's own fitness),
  after the list form and after the call form; the `ce` refusal; the two prototype wrappers keep
  `mse` and `full`; the list form's inner generation builds no forward, evaluates and tells nothing,
  and records no fitness or champion; its selection against a recomposition on a second engine from
  the same seed, bit for bit on the CPU; the records hold the fitness the tell receives (also under
  `min` with a generalist bonus); a list form that raises once its inner generation has run records
  no fitness and keeps its own modes; the list form restores both of its flags however it ends; a
  generation under `_multitask_inner_generation` alone is still scored.
- New test file `tests/test_guarded_softplus.py`: the guarded softplus against the published one
  (every float32 of [1, 2), [64, 128) and (-128, -64], 2^20 uniform values and the special values),
  the activation list and registry unchanged, the per-node forwards, the configuration key and
  `SubstrateConfig.guarded_softplus` (a bool, last, refused otherwise on every path), what moves
  with the key off, the generation (feed-forward, recurrent under both settling rules, per node,
  neuromodulated with global and per-node activations, multi-task) and the substrate API's forwards
  with and without it, and the compiled-program caches (never shared between the two settings, none
  added where no softplus is applied); on a GPU under `drive_once` the recurrent forward's states
  and outputs with and without the key compare by shape and finiteness.
  `tests/test_substrate_api.py` pins the seventh capability.
- `tests/test_generation_metrics.py` and `tests/test_recurrent_rule.py`: a comment and a docstring
  described the list form's inner evaluation (the told fitness not cached; 1 + T settling
  executables a generation); they describe the generation as it runs (T executables).
- The nightly runs six memory-heavy test files, the four 0.3.1 added and two of this release's, in
  three shards of one process each (5: `test_substrate_recurrent_neuromodulation.py` and
  `test_multitask_after_compaction.py`; 6: `test_global_softmax_axis.py` and
  `test_substrate_compiled_forward.py`; 7: `test_guarded_softplus.py` and
  `test_evaluator_mode_and_list_form.py`): split across xdist workers, every worker would build the
  same module fixtures (alone in one process the six files peak at about 4.7, 2.8, 4.6, 1.7, 2.9 and
  2.1 GiB of memory footprint on an Apple M4 Max). Shards 1 to 4 hand whole files to their two
  workers (`--dist loadfile`), and a step logs each runner's image, CPUs, memory and swap.
- The push gate also runs the 90 tests of `test_substrate_recurrent_neuromodulation.py`,
  `test_substrate_compiled_forward.py` and `test_multitask_after_compaction.py` that compare no
  floats (refusals and their messages, compile keys and counts, shapes, and two helpers' own
  checks). Their other tests, and every test of `test_global_softmax_axis.py`, compare computed
  floats, bit for bit or within allowances measured on an Apple M4 Max and one x86 CPU model (a Xeon
  E5-2683 v4), or rest on which positions a population keeps, and stay in the nightly, which runs
  them under single-threaded Eigen; the push gate runs XLA's default multi-threaded Eigen.

### Known limitations

0.3.1's hold, as the documentation entries under Changed correct them, except its first, second and
seventh, and its last extends to this release's tests:

- Its first, node rule `anti` on a feed-forward substrate, no longer holds for the output inversion
  in the forwards, which refuse it (Changed, above); it holds for the channels, the mode and
  `validate`.
- Its second, `softplus` overflowing past 88.72, holds with `guarded_softplus` off, the default
  (Added, above).
- Its seventh now reads: `evaluate_with_neurotransmitter` evaluates the generation's arrays in a
  network of its own arguments: `activation_name` (`tanh` when None) at every node and settling step
  on the sum of the node's inputs, a `sigmoid` output, no sparsity and no branch gating unless
  passed, and the modes the last generation's selection used unless passed, scored by the multi-task
  evaluators' `compute_fitness` (with several outputs the accuracy modes threshold each output at
  0.5 and `soft_accuracy` scores each on its own; `mse` is not floored at 0). After a generation
  with per-node activation functions, an aggregation other than the sum (per node or global), an
  output activation other than `sigmoid`, a sparsity mechanism, a hidden activation other than the
  one passed (after a multi-task generation, the task's `multitask.per_task_activation` or
  `multitask.hidden_activation`), `multitask.modulation_strength_override`,
  `multitask.two_module_mode` or branch gating, or under `drive_once` (whose update steps a
  single-task generation runs with `tanh`) with an `activation_name` other than `tanh`, that network
  is not the one the generation evaluated; after `emr_hyperneat.fitness_rescale_variance` the call
  returns the fitness before the rescaling the generation told.
- Its last, the GPU branches of the four new test files having passed on an NVIDIA T4 alone: the
  tests this release adds or changes passed on a T4 too (jax 0.6.1,
  `JAX_DEFAULT_MATMUL_PRECISION=highest`), the three new files,
  `test_the_branch_gating_cases_cover_both_pairings` and the configuration search of
  `test_an_output_at_the_overflow_threshold_can_overflow_in_one_forward_only`, with allowances set
  for other comparisons. Under `drive_once` the T4's scatter-add, which accumulates in no fixed
  order, put the two settings' settled states of `test_guarded_softplus.py`'s palette case up to
  8.8e-4 apart, so on a GPU that file compares the recurrent forward's states and outputs there by
  shape and finiteness. `test_capabilities_and_public_steps`, which compares names, has not run on a
  GPU.

## 0.3.1

### Added

- **True neuromodulation of a recurrent substrate in the substrate API.** `substrate_config`
  accepts true neuromodulation with receptors from the weights on a configuration with
  hidden-to-hidden connections, under either settling rule, and `substrate_forward` settles such a
  substrate under it, with its configured settings or a caller-built `SubstrateNeuromodulation`, as
  the generation loop does: under `settling_rule: emr` the node rule over the settling activation
  at every step of `settle_hidden`, under `drive_once` the additive rule of the prototype's FULL
  variant (`settle_hidden_additive`), then the output inversion. `substrate_neuromodulation`
  derives the receptors and base gains of a recurrent substrate, and each genome reads them at its
  own active positions, so a position its mask clears loses them with its connections. The
  neurotransmitter vector and the strength are operands of the compiled forward, so other values
  compile nothing new, and `return_states` keeps the shape `(activate_time, samples, count)` under
  both rules. With `return_states` the outputs come from the program the call without it runs and
  the states from a second program, so the outputs never depend on `return_states` (on the CPU they
  are that call's bit for bit). The forward matches the loop within float32 rounding: on XOR's four
  rows (an Apple M4 Max, jax 0.6.1, CPU, `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`; 22
  configurations of 20 genomes) the outputs are at most 3.8e-6 apart (one ulp of an output of 42.1,
  an ulp being a unit in the last place, the gap between adjacent float32 values there) and the
  fitness 3.0e-7 (`tests/test_substrate_recurrent_neuromodulation.py`). These are measurements on
  those populations, not a bound of the forward: a genome whose settling is chaotic carries the
  rounding to order 1, on those four rows too. The global `sin` population among them is mostly
  chaotic on the M4 Max and on a Xeon E5-2683 v4 (one ulp of the weights moves the fitness of 12 of
  its 20 genomes by more than 1e-4); it agrees with the loop on the M4 Max under single-threaded
  Eigen because both programs round alike there. Under XLA's default multi-threaded Eigen the M4 Max
  puts its outputs up to 0.14 from the loop's (fitness 0.041), and those of the 18-function palette
  under `steep_gate` up to 1.0 (fitness 0.25), the loop's own outputs the same under both settings;
  the Xeon puts global `sin`'s up to 0.94 from the loop's
  ([docs/architecture.md](docs/architecture.md#the-substrate-on-its-own)).
- What the loop refuses with true neuromodulation of a recurrent substrate is refused, by
  `SubstrateConfig.validate` for a configuration and by `substrate_forward` for settings that did
  not go through it (a caller-built `SubstrateNeuromodulation`, held to its own settings, or a
  substrate whose `config` was set with `_replace` or that was built by hand): under `drive_once`,
  dynamic h->h aggregation and an `every_iteration` activation other than plain `tanh`; node rule
  `anti` outside modulation mode `full`, with more than four channels, or with the output inversion
  on. Also refused there: a modulation strength that is not a finite number in float32, the
  precision the forward reads it at (1e40, finite in float64, is inf in float32), and a receptor
  derivation that `derive_receptor_from_weight` does not know. On a recurrent substrate under
  neuromodulation `substrate_forward` runs `SubstrateConfig.validate` on the configuration first, so
  a configuration that bypassed it (`activate_time` 0, an unknown `settling_rule`, `initial_only`
  under `emr`) raises validate's error, and holds a caller-built neuromodulation's settings to
  validate's checks, with its messages. It also refuses, naming both shapes, receptors without the
  channels the node rule reads. The dense feed-forward forward keeps 0.3.0's checks.
- **A compiled feed-forward forward in the substrate API.**
  `substrate_forward(substrate, inputs, compiled=True, chunk_size=None)` evaluates a feed-forward
  substrate as the recurrent forward evaluates its genomes: each genome on its own mask positions,
  gathered and zero-padded to a power-of-two bucket, the genomes of a bucket in fixed slots of one
  jitted call, and the inputs in chunks of `chunk_size` rows (4,096 when None, rounded up to a
  multiple of 8). It computes the dense forward's function on the mask's positions, with the
  configured or a caller-built neuromodulation, so on a substrate as built it equals the dense
  forward within float32 rounding, not bit for bit: against 19 recorded cases of picture drawing
  (depths 3 and 4, 16,384 rows, three outputs; an Apple M4 Max, jax 0.6.1, single-threaded Eigen)
  the largest difference is 1.79e-3 under `sin` outputs, 3.5e-5 under `sigmoid` and 1.5e-5 under
  `tanh`, while `product` aggregation or another strength under neuromodulation widens it (to 0.47
  in h @ W2 on a stress set, on the same machine and setting). A `softplus` value within the two
  forwards' rounding difference of its overflow threshold can overflow in one forward only. A call
  costs a genome its own positions rather than the whole grid: its temporaries are bounded by the
  chunk, while its outputs grow with the inputs; on a Xeon E5-2683 v4 limited to two logical CPUs
  (jax 0.6.1, single-threaded Eigen) twelve 128-pixel pictures took 0.065 to 1.29 s, 1.9 to 42 times
  faster than the dense forward on the positions some genome keeps. The jitted functions are cached
  by the settings the forward reads, 64 entries, one per combination of those settings, each holding
  one program per operand shapes (the bucket size and the chunk rows among them); the cache evicts
  the least recently used entry, so a workload that cycles through more than 64 combinations of the
  settings recompiles them on every pass, and bucket and chunk sizes never evict one another. The
  neurotransmitter vector and the strength are operands. Refused with `compiled=True`: a global
  `softmax` hidden activation (its genome slots do not add the grid positions outside a genome's
  mask; the dense forward evaluates the whole grid), inputs that are not `(n_samples, num_inputs)`,
  receptors without the channels the node rule reads, and, under neuromodulation, a strength or an
  entry of the vector the node rule or the inversion reads that is not finite in float32 (the zero
  padding past a genome's count is inert only at finite values); and `chunk_size` without
  `compiled=True`, on a recurrent substrate (where `compiled=True` changes nothing) or when it is
  not a positive integer. `compiled=False`, the default, is the dense forward, unchanged
  (`tests/test_substrate_compiled_forward.py`;
  [docs/architecture.md](docs/architecture.md#the-substrate-on-its-own)).
- `SUBSTRATE_CAPABILITIES` names them: `recurrent_neuromodulation` and `compiled_forward`.

### Changed

- A recurrent substrate whose configuration carries neuromodulation settings that never went
  through `SubstrateConfig.validate` (a substrate whose `config` was set with `_replace`, or a
  `Substrate` built by hand) was evaluated by `substrate_forward` without them. It is now
  neuromodulated, or, when those settings or the configuration are invalid there, the call raises
  `ValueError` with validate's reason: a channel count outside 2 to 6, an unknown receptor
  derivation, modulation mode or node rule, a strength that is not a finite number in float32, a
  combination the loop refuses (above), or another setting `validate` refuses (`activate_time` 0, an
  unknown `settling_rule`, `initial_only` under `emr`).
- Four kinds of input give other values than in 0.3.0, each named here (the second is the item
  above, the others are fixed below); every other input that 0.3.0 accepts gives the values it
  gave, by the same computation, bit for bit on the CPU:
  - `evaluate_with_neurotransmitter` (with `evaluate_with_custom_nt` and
    `evaluate_multi_task_true_neuromodulated`, which call it), after a recurrent generation under
    true neuromodulation that compacted its active positions, gives the fitness of the compact
    arrays that generation evaluated (under `activation_name='softmax'`, with the whole grid's
    softmax on them); and the list form of `run_generation_multitask` without an enabled multitask
    block, on a recurrent configuration under true neuromodulation whose inner generation 0.3.0
    compacted, keeps that generation on the whole grid and gives the fitness of the whole grid's
    arrays with their own receptors. In both, 0.3.0 paired the whole grid's weights with the
    compact receptors (a wrong fitness, or a broadcasting error).
  - A recurrent substrate whose configuration's neuromodulation settings bypassed
    `SubstrateConfig.validate` is evaluated under them, or refused (the item above).
  - A global `softmax` hidden activation, where a settling step applies it, in a compacted
    recurrent generation (its fitness and `evaluate_on_data`'s scores, so the run from there) and
    in the substrate API's recurrent forward (and `evaluate_genome_on_problem`, which runs it) is
    the softmax of the whole grid, where 0.3.0 normalized it over the positions evaluated there,
    the padding to their bucket included.
  - `evaluate_with_neurotransmitter` (with its two callers above) after a generation under STP
    (short-term plasticity) scaling (`stp_inspired`) that did not compact evaluates the scaled
    weights that generation evaluated, where 0.3.0 evaluated the unscaled ones.
- The refusal "neuromodulation covers feed-forward substrates" of `SubstrateConfig.validate`,
  `substrate_forward` and `substrate_neuromodulation`, and `substrate_config`'s refusal of true
  neuromodulation with hidden-to-hidden connections (which `population_substrates` and
  `evaluate_genome_on_problem` raised too), are gone. Where 0.3.0 raised them, the call runs, or
  raises what else is wrong, for example: another of `substrate_config`'s refusals (receptors from
  dedicated CPPN outputs, the self-connection query, the h->h cache); a channel count outside
  2 to 6, an unknown modulation mode, node rule or receptor derivation, a strength that is not a
  finite number in float32, or a combination the loop refuses (above); a recurrent substrate whose
  hidden-to-hidden connections are not built; receptors or base gains that do not cover the
  substrate's genomes and positions, receptors without the channels the node rule reads, or a
  neurotransmitter vector shorter than the channels the node rule and the inversion read.
- Documentation: a direct call of the list form of `run_generation_multitask` without
  `neurotransmitters` takes the XOR, AND, OR, NAND and NOR presets by position and does not read
  `multitask.nt_per_task`; 0.3.0's writing-experiments page said it did.
- The comparisons of two compiled programs of one computation that 0.3.0's tests made on the CPU,
  the recurrent forward with and without `return_states` (bit for bit) and the weights of the union
  and per-genome discovery at iteration level 2 (within 4 ulps of each weight), take an allowance
  under XLA's default multi-threaded Eigen only (`conftest.cpu_multi_threaded_eigen`), where a Xeon
  E5-2683 v4 (AVX2, Advanced Vector Extensions 2) rounds such programs apart; under single-threaded
  Eigen (`XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`, which the nightly workflow sets) they
  compare as in 0.3.0. The allowances are sized from measurements on a Xeon E5-2683 v4 under XLA's
  defaults, where the settled outputs of those two forwards differed by up to about 20 float32 ulps
  and a level-two weight by up to 17 ulps of `max_weight`: every genome within 128 ulps of the
  outputs' largest finite magnitude (`conftest.CPU_CROSS_PROGRAM_ULPS`), and the level-two weights
  within 64 ulps of `max_weight`, the bound a GPU gets there. The new tests compare two programs on
  every CPU: the neuromodulated recurrent forward against the loop, within 128 ulps and a fitness of
  1e-6 (a case past that compares the genomes that one ulp of their weights moves by at most 1e-4 in
  fitness, at least a quarter of them, within 1e-3: on the Xeon under XLA's defaults the global
  `sin` case's 8 steady genomes are within 3.2e-5 of the loop and its 12 others sensitive to one
  ulp); a neuromodulated `return_states` call's last state, through `W2`, against its outputs,
  within the larger of 1e-6 and 8 ulps of their magnitude (the two-program allowance under
  multi-threaded Eigen) in the genomes that one ulp of their weights does not move; the compiled
  feed-forward forward at two chunk sizes, which XLA:CPU can round apart under single-threaded Eigen
  too, within `conftest.CPU_CROSS_PROGRAM_ULPS`; and the evaluations of a global `softmax` on axes
  of different lengths (`test_global_softmax_axis.py`), over the genomes whose outputs one ulp of
  their weights moves by at most 1e-6. `test_multitask_after_compaction.py` compares
  `evaluate_with_neurotransmitter` with the loop as the 0.3.0 comparisons do: bit for bit under
  single-threaded Eigen, where an Apple M4 Max computed them so, and as two programs under
  multi-threaded Eigen. `conftest.assert_close_across_programs` takes its scale over
  the finite values and requires NaN at the same entries. A comparison within one program stays bit
  for bit, except, under multi-threaded Eigen, the compiled feed-forward forward's rows and genomes
  that sit elsewhere in its operands: the Xeon put 28 of 12,780 three-output values up to 1.2e-7
  apart by their place in the chunk, so there they compare as two programs (a repeat stays bit for
  bit, and for a genome's slot and the other genomes, which changed none of 58,834,944 outputs on 19
  populations of 12 genomes, the comparison is a precaution).

### Fixed

- **`evaluate_with_neurotransmitter` after a compacted generation.** A recurrent single-task
  generation under true neuromodulation gathers its active positions to a bucket and derives the
  receptors and base gains there, while the cached `_cached_W1`, `_cached_W2` and
  `_cached_sparse_hh` keep the whole grid. `evaluate_with_neurotransmitter`, and
  `evaluate_with_custom_nt` and `evaluate_multi_task_true_neuromodulated` through it, paired the
  whole grid's weights with the compact receptors: a wrong fitness where the bucket reached the
  grid's length (off by up to 0.497 on XOR at depth 2, population 50; an Apple M4 Max, jax 0.6.1,
  single-threaded Eigen), a broadcasting error where it was shorter. They now evaluate the arrays
  the generation evaluated, with branch gating at the grid coordinates of its active positions, and
  refuse cached receptors and weights of different lengths with a `ValueError` that names both.
- **The list form of `run_generation_multitask` without an enabled multitask block** (no
  `multitask` block, or a `MultiTaskConfig` whose `enabled` is False) compacted its one inner
  generation and told NEAT the fitness of the same pairing. That generation now keeps the whole
  grid, as the call form's does, and the branch-gating check reads the receptors' axis.
- **`evaluate_with_neurotransmitter` after STP scaling.** A generation under STP scaling
  (`dynamic_functions` `stp_inspired`, of `weight_interpretation` or of the `modular` layers)
  evaluates `W1` times the STP depression, from which it derives the receptors of the weights; after
  such a generation that did not compact, the call evaluated the unscaled `W1`, a network the
  generation did not evaluate (off by up to 0.498 on XOR at depth 2, population 50; the same
  machine and setting). It evaluates the scaled weights now.
- **A global `softmax` hidden activation on a compacted or per-genome axis.** The registry's
  `softmax`, as the global hidden activation, normalizes across the hidden positions, and its
  definition is the whole grid's, as the feed-forward evaluation and an uncompacted recurrent
  generation compute it. A compacted recurrent generation normalized it over its population's union
  of active positions, padded to a bucket, so a genome's fitness depended on the other genomes (up
  to 0.494 apart in two populations of 30 on XOR at depth 2), and the substrate API's recurrent
  forward normalized it over each genome's own positions and the padding to its bucket (outputs up
  to 0.69 from the whole grid's on XOR at depth 2, population 30; both on an Apple M4 Max, jax
  0.6.1, single-threaded Eigen). Each now adds the grid positions its axis leaves out
  (`full_grid_softmax`): every one has zero weights in and out, so it adds `exp(c - m)` to the
  denominator, `c` being the input such a position's softmax receives at that step, and one virtual
  position settled by the same rule stands for them; the bucket's padding is left out. A compacted
  generation then equals the same population on the whole grid, and the API the loop, within
  float32 rounding (`tests/test_global_softmax_axis.py`). The two modules of
  `multitask.two_module_mode` still apply the softmax to each module's positions alone, and the
  compiled feed-forward forward refuses it.
  `evaluate_with_neurotransmitter(activation_name='softmax')`, which after a compacted generation
  now evaluates the compact arrays (above), adds the missing positions the same way.
- **`evaluate_with_neurotransmitter` after a generation without true neuromodulation** failed:
  after a generation without neuromodulation (no `neuromodulation` block, or its mode `disabled`)
  on the missing settings (`AttributeError`), and after one under another neuromodulation mode
  inside the evaluator (`TypeError: 'NoneType' object is not subscriptable`), for a vector and a
  task name alike. It raises its own `RuntimeError` now
  (`tests/test_multitask_after_compaction.py`).

### Known limitations

- On a feed-forward substrate, neither `SubstrateConfig.validate` nor `substrate_forward` (dense or
  compiled) holds node rule `anti` to the generation loop's refusals: the output inversion on, more
  than four channels, a modulation mode other than `full`. In a configuration built by hand (field
  by field, or set with `_replace`) these settings reach no finite output, since the configured
  neuromodulation reads `default_neurotransmitter`'s vector, `[0.5, 0.5, 0.5, 1.0]` from four
  channels on: both forwards refuse more than four channels for want of an entry; the inversion at
  the fourth entry, 1.0, returns every finite output unchanged (an infinite one becomes NaN, as in
  the next item); and the modulation mode is unread under `anti`. So with the inversion on or
  another mode each forward gives, bit for bit, its outputs for the configuration the loop accepts
  (the inversion off, mode `full`) wherever those are finite. The inversion and the channels past
  four reach a finite output only through a vector the caller gives (to `substrate_neuromodulation`
  or in a `SubstrateNeuromodulation` it builds), where the loop refuses the configuration: with the
  inversion on and four or more channels, a fourth entry other than 1 changes the outputs (0 inverts
  them), and past four channels the entry of every channel is read. `substrate_config` never
  returns such a configuration.
- `softplus` overflows past 88.72, as published: `log1p(exp(x))` is inf in float32 once x passes
  ln(FLT_MAX) = 88.7228 (FLT_MAX being float32's largest finite value, about 3.4e38), so a node or
  an output that reaches it gives inf, and NaN where the inf meets a zero weight or the inversion;
  the generation loop records a genome whose outputs are NaN at fitness `-inf`. The published
  formula stays: a guarded one changes the recorded values of the runs that reach the overflow.
- On a feed-forward substrate neither `SubstrateConfig.validate` nor the dense forward checks a
  finite strength or a known receptor derivation, where the recurrent path refuses both: the dense
  forward evaluates a strength that is not finite (every output NaN at a NaN strength), and an
  unknown derivation fails inside `derive_receptor_from_weight` (a `ValueError`) when the configured
  neuromodulation is derived, while a caller-built one never reads it. The compiled forward refuses
  a strength that is not finite in float32.
- The recurrent forward does not chunk its inputs: `return_states` holds `activate_time x samples
  x count` float32 values per genome at once (34 steps x 16,384 rows x 444 positions is about 1 GB),
  so a caller bounding that memory evaluates the rows in groups, which differs from one call only by
  rounding.
- Without neuromodulation the outputs of a `return_states` call come from the compiled program that
  also emits the states, as in 0.3.0, which can round apart from the call without `return_states`
  (about 20 float32 ulps on a Xeon E5-2683 v4 under XLA's defaults; a chaotic genome carries that to
  order 1). Under true neuromodulation they are the call's without it.
- The compiled feed-forward forward refuses a global `softmax` hidden activation: its genome slots
  carry no position for the grid positions outside a genome's mask. The dense forward evaluates it
  on the whole grid.
- `evaluate_with_neurotransmitter` evaluates the generation's arrays in a network of its own
  arguments: `activation_name` (`tanh` when None) at every node and settling step on the sum of the
  node's inputs, a `sigmoid` output, no sparsity, `modulation_mode` `'full'` and no branch gating
  unless passed. After a generation with per-node activation functions, an aggregation other than
  the sum (per node or global), an output activation other than `sigmoid`, a sparsity mechanism, a
  global hidden activation other than the one passed, another modulation mode or branch gating, or
  under `drive_once` (whose update steps a single-task generation runs with `tanh`) with an
  `activation_name` other than `tanh`, that network is not the one the generation evaluated.
- Multi-task evaluation (the list form of `run_generation_multitask`, its call form and an enabled
  multitask block) runs its generation on the whole grid, without active-set compaction: on a
  recurrent configuration each genome settles over every grid position (under `emr` with `sum`
  h->h aggregation through a dense positions x positions float32 matrix, 5,460 x 5,460 x 4 bytes,
  about 119 MB a genome at depth 5).
- Under `multitask.two_module_mode` a global `softmax` hidden activation normalizes over each
  module's positions, not over the whole grid.
- Under `JAX_ENABLE_X64` the compiled feed-forward forward computes in float32 and the dense one
  keeps float64 weights, so the two differ by more than float32 rounding.
- The GPU branches of the four new test files have passed on an NVIDIA T4 alone (jax 0.6.1,
  `JAX_DEFAULT_MATMUL_PRECISION=highest`): those of `test_substrate_recurrent_neuromodulation.py`
  and `test_substrate_compiled_forward.py` are sized from runs on a T4 and an NVIDIA L4, and
  `test_multitask_after_compaction.py` and `test_global_softmax_axis.py` take allowances set for
  other comparisons. Under `drive_once` a GPU's scatter-add makes a repeat of one program differ:
  on the T4 a chaotic genome's settling states up to 5.9e-3 apart and a steady genome's up to
  2.3e-3, its outputs within 1e-3. The tests allow such repeats 1e-3 (`GPU_SCATTER_ATOL`) and,
  where a run went past it, compare the steady genomes' outputs and the states by their shape.

## 0.3.0

### Added

- **True neuromodulation in the substrate API.** `substrate_config` accepts true neuromodulation
  (level 4) of a feed-forward substrate with receptors from the weights, the engine's default, and
  carries its settings in `SubstrateConfig.neuromodulation` (`NeuromodulationSettings`: channel
  count, strength, receptor derivation, modulation mode, node rule, output inversion).
  `substrate_forward` then applies the generation loop's node rule and output inversion, bit for
  bit. `substrate_neuromodulation(substrate, neurotransmitter=None)` returns each hidden position's
  receptor densities and base gain as the loop derives them, with the neurotransmitter vector
  (`default_neurotransmitter`, the loop's single-task vector, when none is given), as a
  `SubstrateNeuromodulation`; a caller may build one itself and pass it as
  `substrate_forward(..., neuromodulation=)`. Under neuromodulation the configuration's output
  activation applies, as in the loop. Still refused: other neuromodulation modes, receptors from
  dedicated CPPN outputs or from the self-connection query, branch gating, a recurrent substrate,
  and multi-task.
- **An aggregation palette in the substrate API** (`aggregation.palette`, any subset of
  `AGGREGATION_LIST`), decoded as the loop decodes it: `SubstrateConfig.aggregation_palette`.
- **`SUBSTRATE_CAPABILITIES`** in `emr_hyperneat.substrate`, the features the substrate API covers
  (`sparse_cap_policy`, `neuromodulation`, `aggregation_palette`, `substrate_steps`), and the
  substrate's steps documented as public, with parameters the tests pin:
  `get_hierarchical_grid`, `cppn_query_rows`, `compute_hierarchical_variances_batch`,
  `cppn_output_function_indices`, `substrate_weight_matrices`, `self_connection_rows`.
- **`emr_hyperneat.vocabulary`**: the activation and aggregation functions, the neurotransmitter
  vectors, `derive_receptor_from_weight`, the neuromodulated node rule
  (`true_neuromodulation_node_fn`, `true_neuromodulation_node_rule`) and `invert_outputs`, each the
  engine's own object, importable without TensorNEAT or the configuration schemas.

### Changed

- The settings, names and texts of the package no longer name the frozen prototype engine that
  release 0.1.0 ships beside EMR. A setting value named after that engine is named after what it
  computes, and a configuration with the earlier value raises (unknown value), listing the values
  it accepts:
  - `recurrence.settling_rule: drive_once`, the settling rule of the prototype engine: the input
    drive enters through the first state only, then each step is `h = step(h + recurrent(h))`;
  - `leo.mode: compound_unrescaled`, its LEO gate: the weight scaled by `max_weight` and kept where
    it passes the weight threshold and LEO passes its own, with the kept range not rescaled;
  - `neuromodulation.node_rule: steep_gate`, the node rule of its FULL variant: gains
    `bg + s m` unclipped, no bias, the gate `sigmoid(5 m)`.

  The tables of its neuromodulation mode names are `PROTOTYPE_NEUROMODULATION_MODES`,
  `PROTOTYPE_OPTION_B_MODES`, `PROTOTYPE_LEVEL_MODES` and `PROTOTYPE_NAMED_MODE_LEVELS`, and its
  read settings `PROTOTYPE_READS`. The module of its attribute names is `engine/aliases_mixin.py`
  (`AliasesMixin`); the names themselves are unchanged. The functions of its settling rule and LEO
  gate are `settle_hidden_drive_once` and `leo_sparsification_compound_unrescaled`, importable from
  `emr_hyperneat.emrhyperneat` as their earlier names were.
- A configuration without an `emr_hyperneat` block that names another engine's blocks (a key of
  `algorithm_params` ending in `hyperneat`, or a block ending in `_hyperneat`, other than EMR's)
  raises, naming them; such a configuration shaped for the prototype engine raised before as well.
  With an `emr_hyperneat` block, such keys are refused as unknown keys, as every unknown key is.
- The values the tests compare EMR against are recorded again from the prototype engine, keyed by
  inputs under the names above (`emr_hyperneat/tests/prototype_reference.py`,
  `prototype_reference_values.py`); every value equals the one recorded before for its case.
- Duplicated code inside the engine is merged, each merge equal in effect to the code it replaces:
  the same results, bit for bit, on every generation path, execution mode and route that the tests
  and the regression digests cover. Depth offload's two generations share one level loop; the
  routes of `run_until_threshold` share their weight matrices, forwards, key split, result and
  streaming arm; the multi-output CPPN queries are the one-output queries with one more parameter
  per level; the two-module evaluators are one closure; the eager and traceable variance and mask
  functions run one loop and one subdivision rule, which the streaming build and depth offload
  call too. `compute_hierarchical_variances_batch` and `compute_subdivision_masks_batch` now read
  the grid's static level tuples, which both grid types carry, so a grid object without them
  raises `AttributeError`. A few inputs that raised still raise, with another exception type:
  `compute_subdivision_masks_batch` raises `AttributeError` when given neither a grid nor
  variances, and, with `return_all_masks` inside `jax.jit` or with a CPU grid, `TypeError` for a
  non-numeric threshold or malformed variances.

### Fixed

- The configuration schemas no longer use pydantic's class-based `Config` (deprecated since pydantic
  2.0) or read `model_fields` from a model instance (deprecated since 2.11), so building a
  configuration emits no pydantic deprecation warning. Both are removed in pydantic 3, and the
  package now requires `pydantic>=2.0,<3`.
- The nightly workflow ran no test from 0.2.0 on: it stops when a test file is missing from its
  shard list, and `test_sparse_cap_policy.py` was. Every test file is assigned again, and the suite
  checks the assignment as the workflow reads it, shard label by shard label
  (`test_pytest_config.py`).
- `evaluate_genome_on_problem` applies `fitness_rescale_variance`, as the generation loop does to
  the fitness it records; it returned the score before the rescale.
- Neuromodulation settings the generation loop could not run raise when the configuration is read:
  an unknown `node_rule`, in any block and under any mode (a gating mode refused it as a rule of
  `true_neuromodulation`, and a disabled block took it); an unknown `modulation_mode` (the loop ran
  it as `full`); and `node_rule: anti` with more than four channels without multi-task (its first
  generation failed with a shape error, since the single-task vector has four).
- `substrate_forward` refuses a neurotransmitter vector shorter than the channels the node rule and
  the output inversion read; JAX's clamped indexing ran such a vector silently.

## 0.2.0

This section gives the settings, constants and files that 0.3.0 renamed by their 0.3.0 names
(`drive_once`, `compound_unrescaled`, `steep_gate`, `USE_PROTOTYPE_RULE_AND_SPLIT`,
`prototype_trajectories.json`, and the `prototype_*`, `test_aliases.py` and
`test_leo_compound_unrescaled.py` test files); release 0.2.0 names them after the prototype engine,
as the CHANGELOG at tag v0.2.0 gives them.

Results of recurrent runs change: one settling rule, a multi-hop expansion within each genome's own
connections, and new defaults.
[docs/configuration.md](docs/configuration.md#reproducing-a-010-recurrent-run) lists the settings
that reproduce a 0.1.0 recurrent run. Runs on the multi-device routes of `run_until_threshold`
compute what a single-device run computes, and the prototype engine's split routes and island model
are routes of it. The prototype engine's features are settings of `EMRHyperNEAT`, off by default.
The frozen prototype module is no longer shipped: the paper scripts that ran it are EMR
versions, and their published runs reproduce on 0.1.0
([docs/reproducing-experiments.md](docs/reproducing-experiments.md#choosing-a-release)). Keys and
values that 0.1.0 ignored raise. On a CPU, the per-node paper's EMR runners give the same results as
with 0.1.0; the neuromodulation paper's runner departs from 0.1.0, because 0.2.0 applies the
`neat_species` block it passes.

### Added

- **Substrate API** (`emr_hyperneat.substrate`), the functions the generation loop builds its
  substrate with: `population_substrates`, `substrate_queries`, `build_substrate` and
  `substrate_forward` for the feed-forward substrate; `hh_query_rows`, `build_recurrent_substrate`
  and `query_recurrent_substrate`, which build the loop's hidden-to-hidden connections bit for bit;
  and `return_states=True` for the settling states. `substrate_config()` refuses what it cannot
  describe.
- **The hidden-to-hidden cap's policy** (`recurrence.sparse_cap_policy`): what a genome whose
  discovered set exceeds `max_sparse_conns` meets. `refuse`, the default, raises
  `SparseCapExceeded` (a `ValueError`, under Refused, with each genome's count before the cap and
  the indices over it); `truncate` keeps its first pairs, as 0.1.0
  did, with a `SparseCapWarning`; `grow` raises the cap to hold the largest set, up to
  `recurrence.max_sparse_conns_ceiling`, and discovers the generation again. `set_sparse_cap`
  changes the cap, the policy or the ceiling between generations; `run_until_threshold`'s result
  carries `sparse_cap`, the cap the run ended with and how it got there; the substrate API follows
  `SubstrateConfig.sparse_cap_policy`. `SparseCapExceeded`, `SparseCapWarning` and
  `SPARSE_CAP_POLICIES` are exported.
- **Per-genome h->h discovery** (`recurrence.hh_discovery_mode`): each genome is queried over its
  own active positions in static buckets, and gets the union query's connections and fitness, bit
  for bit on a CPU.
- **Bucketed compaction** (`execution.compaction_bucket`): the recurrent evaluation pads its active
  set to a bucketed length, so a length compiles once per run. Results equal `exact` bit for bit on
  an arm64 CPU; on x86 a padded sum can round differently, moving a fitness by a float32 ulp or two.
- **Records**: `run_until_threshold` returns its `route`, `devices` and `execution_mode`; per-genome
  counts of the last h->h discovery in the module-level `emrhyperneat._last_discovery_stats`,
  including each genome's count before the `max_sparse_conns` cap; `nan_fitness_count`;
  `hh_max_uncapped` (the largest set), `hh_truncated_genomes` (0 unless `sparse_cap_policy:
  truncate`) and `hh_max_sparse_conns` (the cap the discovery used) in the generation's metrics;
  the run's `sparse_cap` record (below). The generation's
  metrics report the evaluated population's CPPN species (count, sizes, best fitness of each), its
  topology (hidden nodes and connections, mean and spread), `num_levels` and `variance_threshold`
  on the standard, multi-task and depth-offload paths (0.1.0 reported no species, or one holding the
  whole population, and no topology).
- **`index_decode`** (`dynamic_functions.index_decode` and `aggregation.index_decode`; in the
  substrate API, `SubstrateConfig.activation_index_decode` and `aggregation_index_decode`, and
  `decode=` in `cppn_output_function_indices` and `continuous_to_index`): `uniform` bins a CPPN
  channel or a weight-interpretation signal as it is, every bin equally wide. The default, `tanh`,
  bins `tanh` of a value already in `[-1, 1]`, as 0.1.0 does, so a palette of 9 or more functions
  never reaches its end entries: with all 18 activations, positions 2 to 15 only, and no node is
  assigned `tanh`, `sigmoid`, `band_pass` or `integrate`. The default keeps 0.1.0's results.
- **Paper releases**: each paper names the release its code was published with
  (`papers/releases.json`; 0.1.0, tag `v0.1.0`, for the four papers), and `scripts/replicate.py`
  runs a paper's commands on that release in its own checkout and environment, or on another one
  with `--release`.
- **The prototype engine's features, as settings of `EMRHyperNEAT`**, each off unless configured.
  The prototype's defects are fixed, not reproduced, and the tests check many of them against values
  recorded from the prototype engine (Tests and CI).
  - Recurrence: `recurrence.settling_rule: drive_once`, the prototype's settling rule, also in the
    substrate API's recurrent forward, with the additive rule of the prototype's FULL variant under
    static gating, context gating or true neuromodulation; `dynamic_functions.hh_activation_mode:
    initial_only` under it. `recurrence.network_model: node_list`, the prototype's node-list
    recurrent model, at depths 1 to 5. `recurrence.hh_cache_trigger` (`time_or_mask`, the default,
    or `time`).
  - Per-node functions: `dynamic_functions` mode `modular`, the prototype's activation, sparsity and
    scaling layers, and the `modular` aggregation method; the prototype's weight interpretations
    `magnitude`, `combined`, `hierarchical_sparsity`, `sparsity_threshold` and `stp_inspired`, with
    the `sparsity` blocks they read; the prototype's reads (`cppn_read: input_mean`, `weight_source:
    raw`); an aggregation palette (`aggregation.palette`, or `agg_palette` set by a runner);
    built-in palette evolution (`dynamic_functions.palette_evolution`, under mode `cppn_output`);
    the prototype's live palette strategy (`dynamic_functions.live_strategy`,
    `set_palette_strategy`).
  - Neuromodulation: the prototype's mode names (its Option A and Option B names, `xdg_style`,
    `modulatory_only`, and `custom` with level flags); Option B, receptor densities from dedicated
    CPPN outputs (`receptor_from_weight: false`; 0.1.0 raised `NotImplementedError` for it at the
    first generation); gates and modulatory neurons from dedicated CPPN outputs (`gate_source:
    cppn`, the prototype's `gate_from_cppn`, `modulatory_source: cppn`) and the modulatory-neuron
    options (selection, count rule, signal, node weights, scope, CPPN read, CPPN outputs, matched
    gain, `mod_neuron_count`); `node_rule: anti`, the rule of the prototype's ANTI variant.
  - Multi-task: the prototype's call form, `run_generation_multitask(state,
    MultiTaskConfig(tasks={name: (inputs, targets)}, ...))`, returning `MultiTaskMetrics` by task
    name; per-genome orthogonality and specialization bonuses (`orthogonality_bonus_weight`,
    `specialization_bonus_weight`, `orthogonality_metric`); branch gating (`branch_gating_mode`);
    the modulation penalty (`modulation_penalty`). 0.1.0 accepted the last two at any value and
    applied neither.
  - LEO (link-expression output): the `leo` block (`compound`, `replacement`, and
    `compound_unrescaled`, the prototype's gate), on every path that builds weights in the standard
    and streaming modes.
  - `emr_hyperneat.weight_threshold`, the input-to-hidden and hidden-to-output pruning threshold:
    0.1 by default, which 0.1.0 always used.
  - A configured `output_activation` on the plain path (no per-node function, aggregation or
    neuromodulation) runs as mode `global` with a `tanh` hidden activation, which equals the plain
    evaluation bit for bit; 0.1.0 ignored it there and applied a sigmoid. With `aggregation.mode:
    modular` and method `none`, which aggregate nothing, it raises.
  - The prototype's names: `NUM_ACTIVATIONS`; `NT_PRESETS` and the mnist and iris vectors;
    `get_cppn_num_outputs` and `get_cppn_receptor_base_idx`; `cppn_num_outputs`, `aggregation_mode`,
    `_hidden_act_func` and `_output_act_func`; `run_generation_vmapped_multires` and
    `run_generation_vmapped_multiresA`; `configure_offloading(skip_dead_levels=)`;
    `run_until_threshold`'s keys `converged`, `solved`, `final_fitness` and `sparse_hh_stats`; UNI's
    `get_recurrence_metrics`, `sparse_hh_count`, `hh_cache_status`, `_use_sparse_hh` and
    `_use_full_recurrent`; the four single-network true-neuromodulation evaluators; the prototype's
    three context-gated multi-task methods, which raise.
  - Continual learning: `get_best_genome_with_fitness`, `inject_genome_into_population`,
    `freeze_topology`, `unfreeze_topology`, `is_topology_frozen`, `evaluate_genome_on_problem` and
    `create_state_for_new_problem`.
  - `execution.generation_loop` (`"python"`, the default, or `"while_loop"`): the prototype engine's
    GPU loop over the plain feed-forward generation, compiled once inside `jax.lax.while_loop`.
    Speed only, within one float32 ulp of fitness; it refuses every setting outside that generation.
    See [the generation loop](docs/configuration.md#the-generation-loop).
  - **The split routes** (`multi_gpu_strategy: population_pmap`, `position_sharding` or `hybrid`):
    `single_gpu`'s generation with its one-output CPPN query and its evaluation spread over a grid
    of devices, which the `emr_hyperneat.parallel` block sets (`population_devices`,
    `position_devices`). The query runs on each device in chunks of at most 100 genomes, split by
    genomes, by grid positions or both, and the evaluation is split by genomes; the rest of the
    generation, hidden-to-hidden discovery at any iteration level included, runs on the first
    device. Every setting of the standard generation runs, and on CPU devices a run equals
    `single_gpu`'s bit for bit (on GPUs, to float32 rounding). The prototype engine's names map onto
    them: `population_parallel` is `population_pmap`; `position_pmap`, `shard_map`, `cppn_chunked`
    and `position_sharding_chunked` are `position_sharding`. See
    [`parallel`](docs/configuration.md#parallel-the-split-routes-device-grid). In 0.1.0 these names
    ran on one device (Changed gives the two chunked ones): the configuration key warned and ran
    `single_gpu`, and the constructor ran the one-device loop under the name.
  - **The island model** (`multi_gpu_strategy: island_model`, and the prototype engine's
    `island_model_v2`): islands of the population evolve apart in lockstep, each a `single_gpu` run
    on its device at its own population and seed, as the `emr_hyperneat.islands` block sets
    (`count`, `populations`, `devices`, `migration_interval`, `migrants`, `topology`). Every
    `migration_interval` generations each island's best `migrants` genomes go, with their fitness,
    to the next island (`ring`), to every other (`star`) or to one drawn from the run's seed
    (`random`), and replace the receiver's worst genomes in its next selection step. Island i's seed
    is drawn from the run's seed and i (`island_seed`), where the prototype engine's `seed + i` made
    island 1 of seed 42 island 0 of seed 43. See
    [`islands`](docs/configuration.md#islands-the-island-model). 0.1.0 ran both names on one device,
    as the split routes' names.

### Changed defaults (the setting in parentheses restores 0.1.0)

- **The h->h connection cache is off** (`recurrence.hh_cache_enabled: true`). Its connections are
  indexed by population slot, so between refreshes a genome could be evaluated with connections
  discovered for another genome.
- **Iteration level 1** for the recurrent presets, `EMRConfig` and explicit settings
  (`iteration_level: 2`).
- **`multi_hop_second_factor: masked`** (`raw`) and **`hh_discovery_mode: per_genome`** (`union`).
- **`execution.compaction_bucket: auto`** (`exact`: 0.1.0's shapes, which an x86 CPU or a GPU needs
  to match 0.1.0 bit for bit).
- **`random_scope: genome`** for the random function modes of `dynamic_functions` and `aggregation`:
  each population slot draws its own functions from the run's key (`random_scope: shared`). In 0.1.0
  one assignment was drawn from a fixed key for every genome and every run, so a random-control arm
  compared the evolved assignment with a single random one. A reused algorithm object also draws
  again for its next run.
- **`neuromodulation.node_rule: paper`**, the published neuromodulated node, on every path
  (`node_rule: steep_gate`). In 0.1.0 the single-task path computed the rule of the prototype's FULL
  variant (an unclipped gain, no bias, the gate `sigmoid(5 m)`) and the multi-task path the
  published one (a gain clipped to [0.1, 5], an additive bias, the gate `sigmoid(m)`). The output
  inversion acts only when `use_output_inversion` is set and the vector has four channels or more:
  0.1.0's multi-task path read the fourth channel whatever the count, so with two or three channels
  a modulation channel also inverted the outputs, and it ignored the flag.
- **`hh_activation_mode: every_iteration`**. 0.1.0's default, `initial_only`, is refused outside
  `recurrence.settling_rule: drive_once`; `tanh` settles as it did when no input aggregation is configured.

### Changed

- **Mode `modular`** computes the prototype's three layers; 0.1.0 warned that it was not implemented
  and evaluated fixed `tanh`. With `aggregation.mode: modular` its aggregation method applies; 0.1.0
  ran `sum`.
- **A runner's `agg_palette` takes effect** (0.1.0 read no aggregation palette), and the palettes a
  runner sets between generations (`df_palette`, `agg_palette`) are checked every generation: an
  entry outside its function list raises. 0.1.0 failed with an `IndexError` at evaluation on an
  activation entry beyond the list and silently wrapped a negative one.
- **`cppn_chunked` and `position_sharding_chunked` run the position split** (`position_sharding`), a
  CPPN query split by grid position, as the prototype engine ran them. 0.1.0's configuration key ran
  `cppn_chunked` as `streaming`, one device querying one level at a time, and
  `position_sharding_chunked` as `full_pipeline_parallel`, the data-parallel pipeline. A run under
  either name computes what `single_gpu` computes, bit for bit on a CPU; name `streaming` or
  `full_pipeline_parallel` for the route 0.1.0's configuration key took.
- **The engine's layout**: its code is in the package `emr_hyperneat.engine`, by concern, and
  `emr_hyperneat.emrhyperneat` assembles `EMRHyperNEAT` from its mixins and imports every name back.
  Every name keeps its import path there and is the same object (a registry or a cache is the
  engine's own), and a name set on `emr_hyperneat.emrhyperneat`, as a test's monkeypatch does, also
  reaches the engine module that reads it. The classes that moved report their new module in
  `__module__`.

### Removed

- The frozen prototype engine (8 modules, 53,215 lines) and its tests. No module, test or paper
  script imports it; release 0.1.0 ships it, and
  `scripts/replicate.py` runs the published originals there.
- The code in `_compat/utils/jax_smart_config.py` that added `--xla_gpu_deterministic_ops=true` to
  `XLA_FLAGS`. Nothing in 0.1.0 reached it.
- `forward_unified_extended`, `get_connection_constraint_mask` and `PositionShardingConfig`, which
  0.1.0 exported from `emr_hyperneat.emrhyperneat`. Nothing in 0.1.0 called the first two
  (`get_connection_constraint_mask_batched` stays); `PositionShardingConfig` configured the base
  class's own position sharding, which `EMRHyperNEAT` never ran.
- Code that nothing reached: in the vendored `_compat` shim, most methods of the TensorNEAT adapter
  and of its base class, the parameter translator's web-UI, duplicate and validation helpers, the
  config manager's unused loaders and its legacy mapping table, unused precision and metrics helpers,
  and `_compat/schemas/experiment_schema.py`; elsewhere, unused imports, local variables and instance
  attributes. No public name and no result changes.

### Fixed

- **`get_best_genome(state)` returns the champion** of the last evaluated generation, `(nodes, conns)`,
  as `get_best_genome_with_fitness` does, and raises before the first generation. 0.1.0 returned the
  first element of what TensorNEAT's `ask` returns: the whole population's node array.
- **One settling rule for every recurrent evaluation**, `h = f(drive + h @ Whh)` from zero, with the
  node's activation, input aggregation and neuromodulation. In 0.1.0 the settling step applied no
  input aggregation and, by default, no configured activation; its neuromodulated evaluators used a
  residual update, and `eval_only_parallel` an older rule.
- **`substrate.activate_time` applies with recurrence** (in 0.1.0 the recurrence settings replaced
  it); two blocks that set it must agree, and `set_recurrence_config` resolves the steps, level and
  forward mode the same way.
- **The multi-hop expansion composes the genome's own connections**, within its class. In 0.1.0 it
  composed over the population's active positions, so a composite connection could end on positions
  the genome did not have, fall outside its class, and depend on the other genomes.
- **The `full_pipeline_parallel` pipelines apply the connection class**; in 0.1.0 they evaluated
  every preset as full recurrence without self loops.
- **Iteration level 0 discovers the direct connections on every path**, as level 1 does. In 0.1.0
  depth offload and the `full_pipeline_parallel` pipelines evaluated level 0 feed-forward; depth
  offload also required `enabled`, and the pipelines recorded `effective_iteration_level` 0 at every
  level. Depth offload now settles hidden-to-hidden connections whenever the configuration allows
  them.
- **`fitness_mode` applies on the recurrent and neuromodulated paths** (in 0.1.0 these paths used
  `mse`), and **a NaN fitness becomes `-inf` before selection on every route**; in 0.1.0 only the
  `full_pipeline_parallel` pipelines and depth offload converted it.
- **Multi-task**: `multitask.fitness_mode` is read and `accuracy_confident` is computed (in 0.1.0
  both evaluated `mse`), and the generation counter advances once per generation (twice in 0.1.0).
- **`neat_mutation`, `neat_species` and `neat_selection` reach TensorNEAT**, over the defaults 0.1.0
  always used; an unknown setting raises. In 0.1.0 a configuration's values for them were not
  applied (drop the blocks to reproduce such a run).
- **`weight_interpretation` with a `palette` gives every node a palette function**, as `cppn_output`
  and the random modes do. In 0.1.0 the decoded palette position was not mapped to the function, so
  a node whose position was not itself a palette member output 0.
- **`random_fixed` runs with hidden-to-hidden connections**, in `dynamic_functions` and in
  `aggregation`: the fixed draw covers the whole position axis and each generation takes it at the
  positions it evaluates, so a grid position keeps its function from one generation to the next. In
  0.1.0 the draw had the length of generation 0's active positions and was reused whole, so the run
  failed with "Incompatible shapes for broadcasting" at the first generation whose active count
  differed.
- **A strategy name passed to the constructor takes the route it has as `multi_gpu_strategy`**
  (`STRATEGY_NAME_MAP`); `EMRHyperNEAT()` still runs `single_gpu`. In 0.1.0 only `streaming`,
  `eval_only_parallel` and `population_parallel_process` kept their multi-device route through the
  constructor, and every other name ran the one-device loop under the requested name.
- **A neuromodulation preset runs its level**: it sets the mode (`xdg_style` is `context_gating`),
  and `use_self_connection_query` reaches it. In 0.1.0 a preset left the mode `disabled`, so a run
  configured by a preset alone had no modulation.
- **Modulatory neurons are each genome's own** (neuromodulation mode `modulatory_neurons`):
  `mod_neuron_ratio` (0.1) of a genome's own active positions, at least one, those of highest
  input-weight variance, and its forward pass averages their activity alone. In 0.1.0 every genome
  took the same positions, that fraction of every grid position (34 at depth 3, 546 at depth 5) at
  the top of the population's mean variance, so a genome's network depended on the rest of the
  population and most of its modulatory positions were positions it did not have (in a
  three-generation XOR run at those depths, a genome had a median of 4 active positions). No paper
  of the release uses the mode.
- **The multi-task settings reach the evaluation** (`softmin_temperature`, `modulation_mode`,
  `modulation_strength_override`, `two_module_mode` and the generalist bonus). In 0.1.0 the parser
  dropped them, so they acted only when set on a `MultiTaskConfig` object, and two-module mode read
  a cached grid that nothing set and always fell back to one module.
- **`fitness_mode: acc_mse` and `accuracy_confident` on the single-task paths** compute what the
  multi-task evaluators compute (accuracy plus 0.01 of 1 - MSE; accuracy plus 0.1 of the outputs'
  mean distance from 0.5). In 0.1.0 both names computed MSE there.
- **`substrate.hidden_activation` and `output_activation` are the defaults of the
  `dynamic_functions` activations**, as in the prototype's dynamic-functions variant; 0.1.0 read
  neither key.
- **With `weight_interpretation` aggregation the hidden-to-hidden side follows the
  interpretation**; 0.1.0 ran `magnitude_bio` there for `sign_uniformity` and `fan_in`.
- **`variance_rule: legacy` applies on every execution mode.** In 0.1.0 streaming and depth_offload
  computed the canonical level-0 variance under `legacy`. A configured mode warned, but a mode
  chosen at run time (`auto`'s memory-aware escalation on a GPU) did not, so such a run used the
  canonical rule silently. The configuration warning is gone.
- **Depth offload reports the mean, min and std fitness over the finite values** and counts NaN
  fitness in `nan_fitness_count`, as the standard path does; in 0.1.0 a NaN fitness, told as
  `-inf`, made its mean fitness `-inf`.
- **`evaluate_on_data` scores the evolved champion** (in 0.1.0 it scored a dense `tanh` network
  rebuilt from the champion).
- **An aggregation-only `cppn_output` CPPN reads its second output**; 0.1.0 read the weight output
  there, which `cppn_output_indices: {aggregation: 0}` reproduces.
- **The multi-GPU worker's cache path runs**; in 0.1.0 it built `EMRConfig` with a field that class
  does not have, which raised an error.
- **Nothing compiles again every generation.** 0.1.0 compiled again, every generation:
  - the recurrent evaluation's settling loop, with every node function: the named ones, per-node
    activations and the neuromodulated nodes, now rules made once per setting whose terms the
    settling step carries;
  - multi-task evaluation and `eval_chunk_size` chunking;
  - the self-connection query;
  - the multi-hop expansion of the union discovery, which built its `jit(vmap)` on every call.

  Each recompiled loop kept its compiled code for the rest of the run. On a Linux CPU (JAX 0.6.1), a
  recurrent XOR run at depth 3 and population 100 grew by about 2 MiB per generation, to 3,612 MiB
  after 1,000 generations; it now holds near 1,400 MiB after the first 150. The values are the same,
  bit for bit on a CPU.
- **The multi-device routes of `run_until_threshold`:**
  - **`eval_only_parallel` padding.** A sample count that is not a multiple of the device count was
    padded with zero rows, each adding 0.25 per output to every genome's error, so every fitness was
    0.25 times the padding over the sample count too low (XOR on three devices: 0.125), and a target
    fitness above that could not be reached. The padding rows now have zero inputs and 0.5 targets:
    the route computes tanh hidden nodes, a sigmoid output and no bias term, so a zero row outputs
    exactly 0.5 for every genome and adds no error. The ranking, and so selection, was the same in
    0.1.0; the reported fitness and the stop test were not.
  - **`full_pipeline_parallel` padding.** The dataset was padded with copies of its last sample and
    the shards' fitnesses averaged, so the last sample counted once per copy, weighted by each
    genome's own error on it: the ranking, and so selection, could change (33 samples on two
    devices: best fitness 0.7651 against 0.7793 on `single_gpu`). The padding rows now add no error,
    as above, and the shards are combined over the real samples.
  - **The random keys.** `full_pipeline_parallel` split the key before each generation's ask by the
    base class's own setting, which defaults on, while a single-device run splits it only when
    `extra_randkey_split` is set; `eval_only_parallel` and `population_parallel_process` never split
    it. Every route now reads `extra_randkey_split`.
  - **`population_parallel_process` with hidden-to-hidden connections.** The worker's own h->h loop
    indexed the sample axis and failed on every shard, which kept a fitness of 0 for every genome.
    The worker now scores h->h connections with the kernel `eval_only_parallel` uses, and a shard
    that fails raises instead of scoring 0.
  - **`population_parallel_process` device placement.** Each worker set `CUDA_VISIBLE_DEVICES` after
    the package import had initialized JAX, so every worker saw every GPU and ran on the first. The
    route now starts one single-worker process pool per device, at the first generation, with that
    device's `CUDA_VISIBLE_DEVICES` (the device's entry in the parent's own list when one is set)
    and `XLA_PYTHON_CLIENT_PREALLOCATE=false` (unless an `XLA_PYTHON_CLIENT_*` memory variable is
    set) in the worker's environment from its start, and keeps the pools for the whole run. A worker
    that sees more than one GPU raises.
  - **`population_parallel_process` numeric settings.** A spawned worker reads only its environment
    when its JAX starts, so a matmul precision or an x64 mode set with `jax.config.update` (as a
    test conftest or a script does) never reached it: 0.1.0's workers ran at JAX's default
    precision, TF32 matmuls on an Ampere or newer GPU (1.0e-4 from `single_gpu` on two L40S, 1.2e-7
    on V100s), and in float32 under an in-process x64. Each worker now starts with the parent's
    `JAX_DEFAULT_MATMUL_PRECISION` and `JAX_ENABLE_X64`.
  - **`max_generations=0`** returns zero generations on `eval_only_parallel`,
    `full_pipeline_parallel` and `population_parallel_process`, as on `single_gpu`; they raised
    `UnboundLocalError`.
  - **`full_pipeline_parallel` with hidden-to-hidden connections ran out of memory** where
    `single_gpu` ran the same configuration: at depth 4 and population 100 it asked each of two or
    four GPUs for 69.48 GiB, one buffer of about P x N^2 x 401 bytes, because its pmapped pipeline
    discovered the h->h connections on every device by querying every genome's CPPN at every pair of
    grid positions. The masks and the connections are now found once per generation, outside the
    pmap, by the bounded discovery `single_gpu` runs, and replicated to the devices (sharded with
    the population on the population-parallel pipeline the tests run). The compiled temporaries at
    depth 4, population 100 and 2,048 samples went from 115.0 GiB to 2.255 GiB on two devices and
    from 114.7 GiB to 1.474 GiB on four (XLA:CPU).
- **JAX's x64 mode.** With `JAX_ENABLE_X64=1` every run stopped at its first generation, on every
  platform: TensorNEAT's species update traces two `lax.cond` calls whose branches differ in dtype
  under x64 (`check_stagnation`, float32 fitness against the species state's float64 best fitness;
  `count_members`, a float64 NaN against a float32 count), and tracing raised "cond branches must
  have equal output types". `create_config` now gives TensorNEAT's species module a `lax.cond` that
  casts both branches to their promoted dtype (`emr_hyperneat/x64_compat.py`). TensorNEAT's source
  is unchanged, and under float32 nothing is patched. Under x64 the fitness and the species
  bookkeeping are float64 (the problem's inputs stay float32). See
  [64-bit floats](docs/configuration.md#64-bit-floats).
- **`initialize` starts a new h->h cache.** In 0.1.0 only `create_config` built it, so an object
  reused for another run through `initialize` scored that run's first generations with the last
  run's connections, until the generation count passed the last refresh by `hh_refresh_interval` or
  the mask moved (the cache was on by default).
- **A bare `pytest` from the repository root** runs the package tests: a root `pytest.ini` points it
  at `emr_hyperneat/tests` and keeps it out of `third_party/`, whose TensorNEAT tests broke every
  later `import tensorneat`.
- **`depth_offload` drew another random key** before every selection step, which the standard and
  streaming paths draw only under `extra_randkey_split`, so a default depth-offload run bred another
  population from generation 1 on. It now draws the standard path's keys. `extra_randkey_split:
  true` draws 0.1.0's keys there: a feed-forward depth-offload run then reproduces 0.1.0's bit for
  bit on a CPU, and a recurrent one does with the settings that restore 0.1.0's recurrence.

### Refused (`ValueError` unless noted)

0.1.0 accepted each of these and ran without the setting, or with a default, unless noted.

- A top-level `preset`, `config_file` or `overrides` with a value, before anything else is read: they
  asked the vendored config manager for a configuration loaded from a file, and none ships, so
  0.1.0 raised `ConfigError` after two warnings. Set to None or empty they do nothing, as before.
- A genome whose discovered hidden-to-hidden set exceeds `recurrence.max_sparse_conns`, in every
  execution mode, on every route and in the substrate API (`build_recurrent_substrate`), under
  the default `sparse_cap_policy: refuse` (`SparseCapExceeded`); the message names the value that
  holds every set. 0.1.0 kept such a genome's first pairs in (source, target) position order, not
  its strongest, without a word (`sparse_cap_policy: truncate` does that, with a warning), and its
  depth offload raised `RuntimeError` at the cap.
- `hh_activation_mode: initial_only` outside `recurrence.settling_rule: drive_once`,
  `dynamic_functions.global_activation`, `aggregation.global_aggregation`, and
  `cppn_output_indices.weight` other than 0.
- Dynamic functions, aggregation, neuromodulation or `settling_rule: drive_once` with `depth_offload`,
  `eval_only_parallel` or, on two or more devices, `population_parallel_process`, whose evaluations
  run `tanh` nodes with sum aggregation; dynamic functions or aggregation on any
  `run_generation_multitask` call; recurrence with its two-module mode.
- LEO, a `fitness_mode` other than `mse`, `locality_radius`, `fitness_rescale_variance` and a
  `weight_threshold` other than 0.1 on depth offload, `population_parallel_process`,
  `eval_only_parallel` and the `full_pipeline_parallel` pipelines, which score `1 - MSE` on weights
  they build themselves (0.1.0 ignored the middle three there).
- An unknown `multi_gpu_strategy` (0.1.0 warned and ran the default), and the four sharding
  configurations the constructor accepted and never read (`position_config`, `island_config`,
  `hybrid_config`, `pmap_config`): the split routes read `emr_hyperneat.parallel` and the island
  model `emr_hyperneat.islands`.
- Keys nothing reads, at every level: in `emr_hyperneat` and every block under it, and at the top
  level, `algorithm_params`, `algorithm_params.emrhyperneat`, `substrate`, `swarm`, `neat` and
  `cppn` with its `genome` and `activation` blocks. The message names the right key where it is
  known. In the tests alone: `emr_hyperneat.extended` (two "recurrence" tests ran feed-forward),
  `strategy`, `pop_size`, `dynamic_functions.activation_palette`, `aggregation.aggregation_func`,
  `geometry_seeding.use_7d_inputs` (a "5-D" preset ran 7-D rows), the neuromodulation level flags
  outside mode `custom` (beside one of the prototype's mode names, a flag that repeats its preset
  is accepted), `context_derivation` and `num_nt`. `neat.species_size` is accepted. A
  configuration shaped for the prototype engine raises instead of running every default.
  `recurrence.max_connections`, checked and never read, warns (`UserWarning`).
- Unknown activation, aggregation and interpretation names, palette entries outside
  `ACTIVATION_LIST`, an unknown `aggregation.mode` or `hh_aggregation_mode` (0.1.0 ran `tanh`,
  `sigmoid`, `sum` or `magnitude_bio` for them); a hidden activation other than `tanh` outside mode
  `global`, and an output activation other than `sigmoid` on the multi-task path, which applies a
  sigmoid; `emr_hyperneat.iteration_level` other than 1; `allow_backward`, `allow_lateral` or
  `allow_self_loops` without hidden-to-hidden connections, whether by the preset, by
  `allow_hidden_to_hidden: false` or by setting neither (0.1.0 ran feed-forward);
  `critical_periods: {enabled: true}`;
  `dynamic_functions.sparsity` outside `weight_interpretation`'s `hierarchical_sparsity`; the
  `modular` block's activation, sparsity and scaling settings outside mode `modular`, and its
  `aggregation_method` without `aggregation.mode: modular`; `palette_evolution` outside mode
  `cppn_output`, beside a `palette`, and on depth offload, the multi-device routes and
  `run_generation_multitask`; a `fitness_rescale_variance` that is not positive; `mod_neuron_ratio`
  outside (0, 1]; an aggregation palette under a mode that decodes no per-node aggregation.
- An unknown neuromodulation mode or preset (the prototype's mode names translate; 0.1.0 accepted
  any mode name and raised at the first generation), a mode or preset that combines levels (`full`),
  a mode that contradicts the preset, `branch_gating: true` (never implemented), and `enabled` that
  contradicts the mode (true with no mode or preset, false with one; 0.1.0 ran the mode whatever
  `enabled` said); a `node_rule` other than `paper` outside `true_neuromodulation`; a
  `context_source` other than `'task_id'`, now its default (0.1.0 accepted `'input'` and `'learned'`
  and ignored them: context gating takes its context from the current task index).
- An unknown `emr_hyperneat.fitness_mode` (0.1.0 scored it as MSE). Multi-task `ce` and unknown
  fitness modes; settings of a `multitask` block whose `enabled` is not true; an unknown multi-task
  aggregation, generalist bonus type, two-module mode, modulation mode or activation (0.1.0 ran
  `tanh` for an unknown activation, as `evaluate_with_neurotransmitter` did);
  `orthogonality_bonus`, `specialization_bonus` and `confusion_eval_frequency` away from their
  defaults, which nothing applies. The two bonuses, `confusion_eval_frequency` and the generalist
  bonus type are checked on a `MultiTaskConfig` set by hand or by the prototype's call form too.
- `enabled: false` together with `allow_hidden_to_hidden: true`, and a recurrence preset
  contradicted by `enabled` or `allow_hidden_to_hidden` in the same block (in 0.1.0 the preset took
  precedence over both keys).
- `EMRHyperNEATMultiGPU(recurrence_config=...)`. With `NotImplementedError`:
  - `run_until_threshold_with_fixed_hh`, which discovered each population slot's hidden-to-hidden
    connections once and kept them, so a genome could be evaluated with connections discovered for
    another genome;
  - the eleven runners `EMRHyperNEAT` inherited from the base class and never routed through
    (`run_until_threshold_data_parallel`, `run_until_threshold_streaming`,
    `run_until_threshold_multi_gpu` and eight more). They built and scored networks with the base
    class's pipeline instead of `EMRHyperNEAT`'s, and `run_until_threshold_data_parallel` weighted a
    padded dataset's last sample several times.

  Configure recurrence in `emr_hyperneat.recurrence`, and call `run_until_threshold`, whose
  `multi_gpu_strategy` and `execution.mode` choose the route.
- `ForwardPassMode.FULL_SPARSE`, with a `NotImplementedError` from `set_forward_mode`: it was never
  implemented, and 0.1.0 ran it with no h->h connections, as `DENSE_ONLY`.
- A settling-step count that is not an integer of at least 1 (2 under `network_model: node_list`); a
  negative `band_threshold`; `raw` with `per_genome`; levels above 1 on the `full_pipeline_parallel`
  pipelines; an explicit `streaming` or `depth_offload` mode on a multi-device route.
- `recurrence.hh_cache_enabled` on depth offload's population-chunked loop (a population above
  `execution.max_population_chunk`, or weight matrices above `execution.target_cpu_gb`): the loop
  never consulted the population-level cache, so it rediscovered the hidden-to-hidden connections
  every generation and differed from the unchunked loop. It raises at the route's entry and names
  the alternatives.

### Papers

- **The scripts whose published runs used the prototype engine are EMR versions**, since 0.2.0 does
  not ship that engine:
  - `emr-dynamic-functions-bio-inspired`: the ten `benchmark_bio_*` runners;
  - `emr-dynamic-functions`: `E3_population_sensitivity.py`, `E4_recurrent_parity8.py` and
    `E5_recurrence_type.py`;
  - `emr-hyperneat`: `run_gecco2026_experiments.py` and `run_statistical_validation.py`;
  - `emr-neuromodulation`: the shared runner `multihead_palette_neuromodulation.py` runs EMR only
    (0.1.0's `backend` parameter selected the prototype engine), with the scripts that drive it.

  Each runs its experiment as it ran: population 150 where the prototype variant ignored
  `neat.pop_size`, and iteration level 2 for the recurrent presets that ran it. It runs on EMR's
  defaults with the prototype's level-0 variance rule and random-key split pinned
  (`scripts/runners/emr_settings.py`, `USE_PROTOTYPE_RULE_AND_SPLIT`), and writes to
  `results/<dir>_emr/`, apart from the published runs. `run_gecco2026_experiments.py` runs
  `with_lateral` and `with_self` as their names say, where the prototype engine ran both as
  `hidden_only`. Each paper's README gives, run by run at one seed, what EMR gives against the
  prototype engine of release 0.1.0. The published runs reproduce on 0.1.0 with
  `scripts/replicate.py`.
- `benchmark_seed_upgrade.py` and `probe_emr_config.py` of `emr-neuromodulation`, which failed at
  import in 0.1.0, import the shared runner from its folder.
- The per-node paper's validator `scripts/analysis/_validate_emr_port.py` compares EMR with the
  prototype's 18 trajectories recorded on 0.1.0 (`scripts/analysis/prototype_trajectories.json`)
  instead of running the frozen module.
- Every other paper script keeps 0.1.0's code: apart from docstrings, the syntax trees of 534 of the
  555 Python files 0.1.0 ships under `papers/` are unchanged.
- `TestBioInspiredPaper`'s golden is recorded again on the EMR version of its runner
  (0.775484561920166, on arm64 and x86_64); 0.1.0's, on the prototype engine, was
  0.7666119933128357.

### Documentation and text

- **Comments, docstrings, documentation and printed text**, in the package, the tests, the scripts
  and `papers/`:
  - Outside code blocks and Mermaid diagrams, Unicode arrows, `×`, `≈` and `…` are written `->`,
    `x`, `~` and `...`, and box-drawing diagrams use ASCII characters.
  - Em-dashes and ` -- ` dashes became commas, colons, parentheses or periods.
  - Rule-only comments, marker prefixes (`CRITICAL:`, `NOTE:`, `NEW:`, `FIX:`, `Key insight:`) and
    step narration are gone, except the step numbers that name the timing metric keys.
  - ALL-CAPS headings and emphasis are in sentence case, apart from acronyms, enum and mode names,
    and the published paper code's comments.
  - Notes that told how the code used to work state what it does and why; stock phrases give way to
    plain statements; British spellings are American.
  - Printed progress, verbose and log lines lose arrows, check marks, warning signs and `===`
    frames.
- **Corrected**, statements of 0.1.0 that the code, the data release or the papers' errata
  contradict:
  - **Static gating** computes one gate per hidden node from its input weights
    (`tanh(2 * mean(abs(w)))`, then `gate_scaling`), not a per-connection gate from the CPPN, which
    EMR computes only under `gate_source: cppn`.
  - **The h->h cache in the multi-GPU strategies.** The decision trees, the route banners, the
    strategy docstrings and `docs/architecture.md` give the reason to prefer `eval_only_parallel`
    for recurrent runs (it runs the full discovery, multi-hop included, on one device every
    generation), and an unscoped "Expected 1.3-1.9x speedup" is gone.
  - **Streaming's cost.** "Roughly 3-10x slower per generation" and "fastest" for the standard mode
    had no measurement behind them. The text states the modes' memory and makes no cost claim.
  - **The multi-GPU strategies:** `single_gpu` is the default and is no longer called the fastest or
    the only path the tests cover. The README states what can change results: float32 rounding in
    compaction and `truncate_variance_lookahead` (off by default).
  - **The README's speed claim** gives task, population, devices and depths and no figure. On XOR at
    population 1000, EMR-HyperNEAT on an RTX 2080 Ti is slower than a feed-forward port of
    ES-HyperNEAT on an M4 Max CPU at depths 1 to 3, and more than an order of magnitude faster per
    generation at depth 7, with the h->h cache on or off. Its runtime figure's caption says how the
    bands are computed and which points are projected, estimated or interpolated.
  - **`papers/emr-hyperneat/`**: the README no longer restates speedups without the settings they
    were measured under, and names the ES-HyperNEAT baseline as what it is, a feed-forward Python
    port of PUREPLES's algorithm. It and the docstrings of its runtime scripts say how each total is
    computed, that the per-generation series in the data release are synthetic (lognormal draws
    scaled to each run's steady time), and which cells are estimated, interpolated or projected.
    0.1.0 called every value a measured 30-generation total.
  - **The paper result notes** (`EXPERIMENT_RESULTS.md`, `BENCHMARK_RESULTS.md`) carry marked
    corrections where the data release, the runners or the papers' errata contradict them. The paper
    READMEs are corrected in place.
  - **The recurrence and the substrate in the documentation:**
    - each input settles from a zero hidden state, so no state carries between inputs;
    - the variance mask reaches a cell through its parent and keeps every reached cell;
    - `band_threshold` is the magnitude threshold for hidden-to-hidden connections.
    - The activation result is stated with its scope: in feed-forward substrates, oscillatory
      activations such as `sin` solve parity beyond XOR, which monotonic activations almost never
      do.
  - **Populations in six bio-inspired runners:** their docstrings stated populations of 200 to 800,
    passed as `neat.pop_size`. The prototype variant they ran reads `population_size`, so every
    published run used 150, as the paper's errata record.
  - **The base class `EMRHyperNEATMultiGPU`** (not exported) makes none of 0.1.0's unmeasured
    claims: depth 7 at population 1000 on 11 GiB GPUs, "the MOST EFFICIENT multi-GPU approach",
    "near-linear speedup", a faster Python loop for one generation.
  - **Palette strategies** (both paper copies): docstrings say what the code does. For example,
    strategy 11 applies its sticky rate in every phase, and strategy 140 never removes its
    guaranteed members. The catalog's total is fixed.
  - **Smaller fixes:** names of functions or files the release does not have, defaults stated wrong
    (`skip_dead_levels` is on by default, `use_smart_mutations` off), the test counts in
    `docs/testing.md`, two examples described as per-node activation that configure `global` mode,
    `fitness_utils.py`'s example, and test docstrings that credited a run through `run_generation`
    to the strategy under test.
- **The execution modes** (`docs/configuration.md`): only `depth_offload` chunks a recurrent
  evaluation over the samples, sized by `execution.recurrent_target_memory_gb`; `streaming` streams
  the CPPN queries and evaluates as `standard` does. `docs/writing-experiments.md` says what
  `run_generation`'s `skip_metrics` does in each mode (as in 0.1.0, only depth offload reads it).
- **The promise about published code** (`docs/reproducing-experiments.md`) says what holds. The code
  of a paper's runners and analysis scripts is not edited after its release, apart from the EMR
  versions above.

### Tests and CI

- New test files:
  - the substrate API, the settling rule, per-genome discovery, bucketed compaction, the pmap
    connection class and the generation metrics (`test_substrate_api.py`,
    `test_substrate_recurrent.py`, `test_recurrent_rule.py`, `test_hh_discovery_per_genome.py`,
    `test_compaction_bucketing.py`, `test_pmap_pipeline_class_constraint.py`,
    `test_generation_metrics.py`);
  - `test_replicate.py` (the replicate script; that the release map and the READMEs agree);
  - `test_text_style.py` (the patterns above stay out of the prose);
  - `test_multi_device_parity.py`: every multi-device route runs one generation on two, three and
    four forced CPU devices, and the fitness vector it passes to NEAT and the random key it returns
    must equal a single-device run's; marked slow, each split route runs five generations against
    `single_gpu`, bit for bit in ten forms, with a negative control;
  - `test_device_split.py`: the split routes' query and evaluation backends, the device grid and its
    refusals, the prototype engine's names, the one-device fallback; on two, three and four forced
    CPU devices (marked slow) every grid's query equals the one-device query bit for bit, and a
    generation with both backends equals `single_gpu`'s in eleven evaluation forms;
  - `test_islands.py`: the island seeds, every refusal, each island equal to `single_gpu` at its
    seed and population bit for bit over five generations, migration against the same islands
    without it, and on forced CPU devices (marked slow) the same islands under three placements;
  - `test_multi_gpu_worker.py` (with the workers' numeric settings), `test_paper_imports.py` (every
    script of every paper loads as `python script.py` would load it), `test_pytest_config.py`,
    `test_x64.py`, `test_pipeline_hh_outside_pmap.py`;
  - `test_silent_drops.py`: the settings above that 0.1.0 accepted and ignored raise;
  - the prototype features' tests: `test_prototype_reference.py`, `test_aliases.py`,
    `test_prototype_base_settings.py`, `test_unified_recipe.py`, `test_live_palette_strategy.py`,
    `test_anti_node_rule.py`, `test_custom_levels.py`, `test_leo_compound_unrescaled.py`,
    `test_additive_settling.py`, `test_leo_features.py`, `test_continual_learning.py`,
    `test_palette_evolution.py` and `test_node_list.py`. They read the prototype side from values
    recorded from the prototype engine on arm64 and x86_64 (`prototype_reference.py`,
    `prototype_reference_values.py`), never from a live prototype engine;
  - `test_generation_loop.py` (the traceable feed-forward generation against the general path, the
    `while_loop` against the default loop, the prototype engine's own loop through the recorded
    values).
- `test_isolation.py`: no module of the package and no paper or release script imports the prototype
  engine or selects it as a backend, by syntax tree, and the frozen package is not importable.
- `test_smoke.py` runs `fitness_utils.py`: its docstring's example, every fitness mode and its
  jitted form, and the threshold helper.
- `TestMaxConnectionsConfig` checks that `recurrence.max_connections` warns and changes nothing.
- Off the CPU, weights compare within ulps of `max_weight` and fitness within `1e-4`; the multi-hop
  reference check allows each weight the float32 error bound of its sums (x86 OpenBLAS sums in
  another order). Every test file sits in exactly one nightly shard (0.1.0's list missed one).
- Paper validation also covers the per-node paper's depth (E8) and Two Spirals (E7) runners. The
  `replicate` job of the paper-validation workflow, on manual dispatch, runs each release that
  `papers/releases.json` names through the script, with that release's own paper findings, and
  reruns 0.1.0's two slow classes whose runners ran the prototype engine there.
- The CPU subprocesses of the paper-validation tests and of the golden test drop an inherited
  `JAX_PLATFORM_NAME` and `JAX_BACKEND_TARGET`, which made them ask a CPU-only JAX for a GPU
  backend.
- `test_substrate_recurrent.py` compares two forwards of one substrate bit for bit on a CPU and, on
  a GPU, to float32 rounding (`rtol` 1e-4) in the genomes whose outputs one ulp in the weights does
  not move past that tolerance.
- Tests that compare runs over several generations let the genomes vary (at the default
  `genome_elitism` of 15, a population of 15 or fewer is copied unmutated); the execution-mode
  comparison checks every generation's whole fitness vector; `mode_baselines_canonical.json`
  records the modes after the key fix.

### Known limitations

- The island model runs its islands one after another from one Python thread, so their device work
  overlaps only through JAX's asynchronous dispatch. The split routes keep the LEO, multi-output and
  self-connection CPPN queries on the first device, which also holds the masks, the hidden-to-hidden
  discovery and the weight matrices of the whole population.
- On a GPU, dynamic h->h aggregation (`hh_aggregation_mode: dynamic`) does not repeat bit for bit:
  it sums each node's recurrent inputs with a scatter-add (as 0.1.0 does), which a GPU accumulates
  in no fixed order, and a genome that settles chaotically amplifies the difference (on an
  RTX 2080 Ti, up to 8.9e-4 in fitness between two evaluations of one generation). XLA's
  `--xla_gpu_deterministic_ops=true` makes it repeat, but with jax 0.6.1 it also put the substrate
  API's and the generation loop's fitness of the same genomes up to 0.5 apart, and gave a genome of
  a per-node-function configuration NaN outputs, so it is no remedy. On a CPU these runs repeat bit
  for bit.
- `population_parallel_process` evaluates each worker's shard at once, so at large populations a
  worker can run out of GPU memory (at population 1000 and depth 4, a 500-genome shard asked for
  12.72 GiB); such a worker raises.

## 0.1.0

Initial public release of EMR-HyperNEAT as a standalone, installable package.

- **Engine**: Eager Multi-Resolution HyperNEAT (eager tensor evaluation on a pre-computed
  hierarchical grid plus post-hoc variance masking), replacing ES-HyperNEAT's sequential quadtree.
  Execution modes `auto | standard | streaming | depth_offload` trade peak memory for speed and
  reach depth 11+ on a single device.
- **Evolvable computation**: per-node activation and aggregation functions, palette evolution, and
  4-vector neuromodulation for multi-behavior genotypes.
- **Substrate rule**: `variance_rule` defaults to `canonical` (one substrate across execution
  modes); `legacy` reproduces the published standard-path numbers, and the frozen prototype
  engine reproduces specific published tables bit-for-bit.
- **Multi-GPU**: single-device by default; `full_pipeline_parallel`, `eval_only_parallel`, and
  `streaming` distribute across devices through `run_until_threshold`.
- **Tests**: cross-layout contracts assert bitwise on CPU and to float32 rounding on a GPU;
  golden-value regressions on the pinned JAX; paper-validation tests re-run each paper's simplest
  experiment. The CPU suite runs under `pytest -n 4 --dist loadfile`.
- **Reproducibility**: the accompanying papers ship their runners; result data is a separate Zenodo
  release (DOI 10.5281/zenodo.21383893), fetched not committed.
