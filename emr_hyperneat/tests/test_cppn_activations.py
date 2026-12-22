"""cppn.activation: every function name the configuration accepts computes that function.

The names are the schema's (ActivationConfig), the functions are written here in NumPy, and the two
sets must be equal, so a name added to the schema fails until it has its function. A name without
one raises, in the configuration and in the generator behind it.
"""
from __future__ import annotations

from typing import get_args, get_origin

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import EMRHyperNEAT, XORProblem, create_base_config
from emr_hyperneat._compat.algorithms.tensorneat_config_generator import TensorNEATConfigGenerator
from emr_hyperneat._compat.schemas.base import ActivationConfig

FUNCTIONS = {
    'tanh': np.tanh,
    'sigmoid': lambda z: 1 / (1 + np.exp(-z)),
    'relu': lambda z: np.maximum(z, 0),
    'identity': lambda z: z,
    'sin': np.sin,
    'cos': np.cos,
    'gauss': lambda z: np.exp(-z ** 2),
    'abs': np.abs,
    'square': lambda z: z ** 2,
    'cube': lambda z: z ** 3,
}


def accepted(field):
    """The names a field of ActivationConfig accepts."""
    annotation = ActivationConfig.model_fields[field].annotation
    names = get_args(annotation)
    return set(get_args(names[0]) if get_origin(annotation) is list else names)


def engine(options, default, population=20, **neat_mutation):
    """An engine whose CPPNs take these functions."""
    config = create_base_config(max_depth=2, population_size=population)
    params = config['algorithm_params']['emrhyperneat']
    params['cppn'] = {'activation': {'options': options, 'default': default, 'mutate_rate': 0.5}}
    if neat_mutation:
        params['neat_mutation'] = neat_mutation
    algorithm = EMRHyperNEAT()
    return algorithm, algorithm.create_config(config)


# On a TPU v5e (jax 0.6.1, libtpu 0.0.15, matmul precision highest), the only TPU model measured,
# jnp.tanh differs from NumPy's tanh by more than on the CPU: by up to 4.3988e-5 at the 25 points
# of [-3, 3] that test_a_name_computes_its_function[tanh] compares. The outputs of
# test_a_hidden_node_applies_it, whose output node applies tanh, differed there by 3.5e-6 to 2.1e-5
# for the ten functions, and the other nine functions, applied alone, passed at this file's 2e-6.
# The allowance on a TPU is twice the largest difference measured, rounded up to one significant
# figure, and absolute because tanh is bounded.
TPU_ATOL = 9e-5


def close(computed, expected):
    atol = TPU_ATOL if jax.default_backend() == 'tpu' else 2e-6
    np.testing.assert_allclose(np.asarray(computed), expected, rtol=2e-6, atol=atol)


def test_every_accepted_name_has_a_reference():
    assert accepted('options') == accepted('default') == set(FUNCTIONS)


@pytest.mark.parametrize('name', sorted(FUNCTIONS))
def test_a_name_computes_its_function(name):
    """In the nodes and at the output, which takes the default."""
    genome = engine([name], name)[0].neat_algo.genome
    z = np.linspace(-3, 3, 25, dtype=np.float32)
    expected = FUNCTIONS[name](z)
    close(genome.node_gene.activation_options[0](jnp.asarray(z)), expected)
    close(genome.output_transform(jnp.asarray(z)), expected)


@pytest.mark.parametrize('name', sorted(FUNCTIONS))
def test_a_hidden_node_applies_it(name):
    """A CPPN of two hidden nodes in a chain, the second with the named function: the population
    query's forward against the same network in NumPy."""
    algorithm, _ = engine(['tanh', 'sin', name], 'tanh')
    genome = algorithm.neat_algo.genome
    inputs, (output,) = [int(k) for k in genome.input_idx], [int(k) for k in genome.output_idx]
    first, second = output + 1, output + 2
    # key, bias, response, aggregation (sum), activation (its place in the options)
    nodes = np.full((genome.max_nodes, 5), np.nan, dtype=np.float32)
    rows = [[key, 0.0, 1.0, 0, 0] for key in inputs]
    rows += [[output, -0.2, 0.9, 0, 0], [first, 0.3, 1.1, 0, 1], [second, 0.1, -0.8, 0, 2]]
    nodes[:len(rows)] = rows
    weights = np.linspace(-0.9, 0.7, len(inputs))
    links = [[key, first, weight] for key, weight in zip(inputs, weights)]
    links += [[first, second, 1.3], [inputs[0], second, 0.4], [second, output, 0.6]]
    conns = np.full((genome.max_conns, 3), np.nan, dtype=np.float32)
    conns[:len(links)] = links

    from tensorneat.common import State
    state = algorithm.neat_algo.setup(State(randkey=jax.random.PRNGKey(0)))
    transformed = genome.transform(state, jnp.asarray(nodes), jnp.asarray(conns))
    x = np.random.default_rng(1).uniform(-1, 1, (40, len(inputs))).astype(np.float32)
    computed = jax.jit(jax.vmap(lambda row: genome.forward(state, transformed, row)))(x)

    one = np.sin(1.1 * (x @ weights) + 0.3)
    two = FUNCTIONS[name](-0.8 * (1.3 * one + 0.4 * x[:, 0]) + 0.1)
    close(computed[:, 0], np.tanh(0.9 * 0.6 * two - 0.2))


def test_two_names_never_share_a_function():
    names = sorted(FUNCTIONS)
    options = engine(names, 'tanh')[0].neat_algo.genome.node_gene.activation_options
    values = np.stack([np.asarray(f(jnp.linspace(-2, 2, 9))) for f in options])
    assert len(np.unique(values.round(4), axis=0)) == len(names)


def test_a_run_evolves_with_them():
    """Hidden nodes take the functions and every genome scores a finite fitness."""
    names = ['tanh', 'cos', 'abs', 'square', 'cube']
    algorithm, config = engine(names, 'tanh', population=30, node_add_prob=0.9)
    state = algorithm.initialize(config, XORProblem(), seed=5)
    for _ in range(4):
        state, _ = algorithm.run_generation_verbose(state, XORProblem())
        assert np.isfinite(np.asarray(algorithm._last_fitnesses)).all()
    nodes = np.asarray(state.pop_nodes)
    hidden = nodes[..., 0] > max(algorithm.neat_algo.genome.output_idx)
    assert set(np.unique(nodes[hidden][:, 4])) == set(range(len(names)))


def test_an_overflowing_output_gives_weight_zero():
    """A chain of cubes overflows float32; the engine reads that output as no connection."""
    from emr_hyperneat.emrhyperneat_base import vectorized_weight_sparsification
    cube = engine(['cube'], 'cube')[0].neat_algo.genome.output_transform
    z = jnp.asarray([5.0, 0.8], dtype=jnp.float32)
    for _ in range(5):
        z = cube(z)
    assert np.isinf(z[0]) and np.isfinite(z[1])
    assert float(vectorized_weight_sparsification(z)[0]) == 0.0


@pytest.mark.parametrize('field', ['options', 'default'])
def test_the_configuration_refuses_an_unknown_name(field):
    activation = {'options': ['tanh'], 'default': 'tanh'}
    activation[field] = ['tanh', 'cosine'] if field == 'options' else 'cosine'
    with pytest.raises(ValueError, match=f'genome.activation.{field}'):
        engine(**activation)


@pytest.mark.parametrize('lookup, kind', [('_get_activation_function', 'activation'),
                                          ('_get_aggregation_function', 'aggregation'),
                                          ('_get_species_fitness_function', 'species fitness')])
def test_the_generator_never_substitutes_a_function(lookup, kind):
    from tensorneat.common import ACT, AGG
    from emr_hyperneat._compat.schemas import NEATConfig
    generator = TensorNEATConfigGenerator(NEATConfig())
    modules = {'activation': (jax, ACT), 'aggregation': (AGG,), 'species fitness': (jax,)}[kind]
    with pytest.raises(ValueError, match=f"no {kind} function is named 'nonsense'; the names are"):
        getattr(generator, lookup)('nonsense', *modules)
