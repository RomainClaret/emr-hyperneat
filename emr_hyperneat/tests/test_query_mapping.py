"""The CPPN query's mapping over genomes: the rule `auto` follows, and the same bits on a CPU.

A CPPN query runs its chunk of genomes vmapped or one genome at a time
(`execution.cppn_query_mapping`). On a CPU, with the pinned TensorNEAT, whose forward computes a
summing node's activation as a vmap does, both give the same bits, so the mapping is speed alone.
A forward that runs a real switch on one genome rounds a few vector-tail positions otherwise (98
and 99 positions on an Apple M-series CPU), which the bit test catches. The suite runs on CPUs;
on a GPU the reductions' rounding follows the batch shape, which is why `auto` keeps the vmap there.
"""
import numpy as np
import jax.numpy as jnp
import pytest

from conftest import XORProblem, create_base_config
from emr_hyperneat import emrhyperneat_base as base
from emr_hyperneat.emrhyperneat import EMRHyperNEAT
from emr_hyperneat.engine.substrate_build import query_population_on_device
from emr_hyperneat.execution import parse_execution_config


@pytest.fixture(autouse=True)
def auto_mapping(monkeypatch):
    """Every test starts and ends under `auto`, without the environment's override."""
    monkeypatch.delenv(base.CPPN_QUERY_MAPPING_ENV, raising=False)
    base.set_cppn_query_mapping('auto')
    yield
    base.set_cppn_query_mapping('auto')


@pytest.mark.parametrize('machine, positions, expected', [
    ('x86_64', 4, True), ('x86_64', 340, True), ('AMD64', 5460, True),
    ('arm64', 340, False), ('arm64', 2047, False), ('arm64', 2048, True), ('aarch64', 5460, True),
])
def test_auto_maps_cpu_queries_by_the_cpu_and_the_positions(monkeypatch, machine, positions,
                                                             expected):
    monkeypatch.setattr('platform.machine', lambda: machine)
    assert base.maps_genomes_one_at_a_time('cpu', positions) is expected


@pytest.mark.parametrize('platform_name', ['gpu', 'tpu'])
def test_auto_vmaps_on_accelerators(monkeypatch, platform_name):
    monkeypatch.setattr('platform.machine', lambda: 'x86_64')
    assert base.maps_genomes_one_at_a_time(platform_name, 100_000) is False


def test_settings_and_the_environment_override_auto(monkeypatch):
    monkeypatch.setattr('platform.machine', lambda: 'x86_64')
    base.set_cppn_query_mapping('vmap')
    assert base.maps_genomes_one_at_a_time('cpu', 5460) is False
    base.set_cppn_query_mapping('per_genome')
    assert base.maps_genomes_one_at_a_time('gpu', 64) is True
    base.set_cppn_query_mapping('auto', map_from=1000)
    assert base.maps_genomes_one_at_a_time('cpu', 999) is False
    assert base.maps_genomes_one_at_a_time('cpu', 1000) is True
    monkeypatch.setenv(base.CPPN_QUERY_MAPPING_ENV, 'vmap')
    assert base.maps_genomes_one_at_a_time('cpu', 5460) is False
    monkeypatch.setenv(base.CPPN_QUERY_MAPPING_ENV, 'sideways')
    with pytest.raises(ValueError, match=base.CPPN_QUERY_MAPPING_ENV):
        base.maps_genomes_one_at_a_time('cpu', 64)


@pytest.mark.parametrize('mapping, map_from',
                         [('sideways', None), ('vmap', -1), ('vmap', True), ('vmap', 2.5)])
def test_a_wrong_setting_is_refused(mapping, map_from):
    with pytest.raises(ValueError):
        base.set_cppn_query_mapping(mapping, map_from)
    with pytest.raises(ValueError, match='cppn_query'):
        parse_execution_config(
            {'execution': {'cppn_query_mapping': mapping, 'cppn_query_map_from': map_from}})


def test_the_execution_block_sets_the_mapping():
    config = parse_execution_config(
        {'execution': {'cppn_query_mapping': 'per_genome', 'cppn_query_map_from': 4096}})
    assert (config.cppn_query_mapping, config.cppn_query_map_from) == ('per_genome', 4096)
    assert parse_execution_config({}).cppn_query_mapping == 'auto'


@pytest.fixture(scope='module')
def evolved(xor_problem_module):
    """A population of EMR's CPPNs after ten generations on XOR (some with hidden nodes)."""
    algorithm = EMRHyperNEAT()
    config = create_base_config(max_depth=3, population_size=50)
    state = algorithm.initialize(algorithm.create_config(config), xor_problem_module, seed=42)
    for _ in range(10):
        state, _ = algorithm.run_generation(state, xor_problem_module, verbose=False)
    cppns = algorithm._compiled_transform_batch(state, algorithm._compiled_ask(state))
    lengths = (np.asarray(cppns[0]) < np.iinfo(np.int32).max).sum(axis=1)
    assert lengths.max() > 6, 'no CPPN with a hidden node to exercise the activations'
    return algorithm, state, cppns


@pytest.fixture(scope='module')
def xor_problem_module():
    return XORProblem()


@pytest.mark.parametrize('n_positions', [64, 98, 99, 340])
def test_every_mapping_gives_the_same_bits(evolved, n_positions):
    algorithm, state, cppns = evolved
    inputs = np.random.default_rng(n_positions).uniform(-1, 1, (n_positions, 5))
    rows = [jnp.asarray(inputs.astype(np.float32))]
    outputs = {}
    for mapping in ('vmap', 'per_genome'):
        base.set_cppn_query_mapping(mapping)
        outputs[mapping] = np.asarray(query_population_on_device(
            state, cppns, rows, algorithm._jitted_cppn_forward, pop_chunk_size=20))
    assert outputs['vmap'].tobytes() == outputs['per_genome'].tobytes()
