"""Shared fixtures and utilities for EMR-HyperNEAT unit tests.

This module provides:
- Problem fixtures (XOR, AND, OR, NAND, NOR, Parity)
- Configuration factories for all feature combinations
- Evolution runner utilities
- Assertion helpers
- Test result dataclass
"""

import os
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

import pytest
import numpy as np
import jax
import jax.numpy as jnp

# Import the main implementation
from emr_hyperneat.emrhyperneat import (
    EMRHyperNEAT,
    EMRConfig,
    NeuromodulationConfig,
    MultiTaskConfig,
    SparseHiddenConnections,
    ForwardPassMode,
    HHCacheManager,
    NT_TASK_PRESETS,  # For multi-task NT vectors
)


# Import multi-GPU components
from emr_hyperneat.emrhyperneat_base import (
    MultiGPUStrategy,
)

# Constants

DEFAULT_SEED = 42
STANDARD_SEEDS = [42, 123, 456]
FITNESS_THRESHOLD = 0.95
QUICK_GENERATIONS = 5
STANDARD_GENERATIONS = 15
COMPREHENSIVE_GENERATIONS = 50
DEFAULT_POPULATION = 100
DEFAULT_MAX_DEPTH = 2

# Multi-task inputs and targets (for MultiTaskProblem class)
LOGIC_GATE_INPUTS = jnp.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
LOGIC_GATE_TARGETS = {
    'xor': jnp.array([[0.0], [1.0], [1.0], [0.0]]),
    'and': jnp.array([[0.0], [0.0], [0.0], [1.0]]),
    'or': jnp.array([[0.0], [1.0], [1.0], [1.0]]),
    'nand': jnp.array([[1.0], [1.0], [1.0], [0.0]]),
    'nor': jnp.array([[1.0], [0.0], [0.0], [0.0]]),
}


# Problem Classes

class XORProblem:
    """XOR logic gate problem."""
    input_shape = (3,)  # 2 inputs + bias
    output_shape = (1,)
    jitable = True
    use_bias = True
    fitness_threshold = FITNESS_THRESHOLD

    def __init__(self):
        self.inputs = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        self.targets = [[0.0], [1.0], [1.0], [0.0]]

    def get_data(self):
        return list(zip(self.inputs, self.targets))


class ANDProblem:
    """AND logic gate problem."""
    input_shape = (3,)
    output_shape = (1,)
    jitable = True
    use_bias = True
    fitness_threshold = FITNESS_THRESHOLD

    def __init__(self):
        self.inputs = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        self.targets = [[0.0], [0.0], [0.0], [1.0]]

    def get_data(self):
        return list(zip(self.inputs, self.targets))


class ORProblem:
    """OR logic gate problem."""
    input_shape = (3,)
    output_shape = (1,)
    jitable = True
    use_bias = True
    fitness_threshold = FITNESS_THRESHOLD

    def __init__(self):
        self.inputs = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        self.targets = [[0.0], [1.0], [1.0], [1.0]]

    def get_data(self):
        return list(zip(self.inputs, self.targets))


class NANDProblem:
    """NAND logic gate problem."""
    input_shape = (3,)
    output_shape = (1,)
    jitable = True
    use_bias = True
    fitness_threshold = FITNESS_THRESHOLD

    def __init__(self):
        self.inputs = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        self.targets = [[1.0], [1.0], [1.0], [0.0]]

    def get_data(self):
        return list(zip(self.inputs, self.targets))


class NORProblem:
    """NOR logic gate problem."""
    input_shape = (3,)
    output_shape = (1,)
    jitable = True
    use_bias = True
    fitness_threshold = FITNESS_THRESHOLD

    def __init__(self):
        self.inputs = [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        self.targets = [[1.0], [0.0], [0.0], [0.0]]

    def get_data(self):
        return list(zip(self.inputs, self.targets))


class ParityProblem:
    """N-bit parity problem."""
    jitable = True
    use_bias = True

    def __init__(self, n_bits: int = 3):
        self.n_bits = n_bits
        self.input_shape = (n_bits + 1,)  # n inputs + bias
        self.output_shape = (1,)
        self.fitness_threshold = FITNESS_THRESHOLD
        self._generate_data()

    def _generate_data(self):
        self.inputs = []
        self.targets = []
        for i in range(2 ** self.n_bits):
            bits = [(i >> j) & 1 for j in range(self.n_bits)]
            self.inputs.append([float(b) for b in bits] + [1.0])  # Add bias
            self.targets.append([float(sum(bits) % 2)])

    def get_data(self):
        return list(zip(self.inputs, self.targets))


class MultiTaskProblem:
    """Problem wrapper for multi-task evaluation.

    Unlike XORProblem and the other problems here, it uses 2-D inputs without a bias.
    """
    input_shape = (2,)
    output_shape = (1,)
    jitable = True
    use_bias = False

    def __init__(self, task_name: str):
        if task_name not in LOGIC_GATE_TARGETS:
            raise ValueError(f"Unknown task: {task_name}. Must be one of {list(LOGIC_GATE_TARGETS.keys())}")
        self.name = task_name
        self.inputs = LOGIC_GATE_INPUTS
        self.targets = LOGIC_GATE_TARGETS[task_name]
        self.fitness_threshold = FITNESS_THRESHOLD

    def get_data(self):
        return list(zip(
            [np.array(x) for x in self.inputs.tolist()],
            [np.array(y) for y in self.targets.tolist()]
        ))


# Test Result Dataclass

@dataclass
class TestResult:
    """Complete test result with all relevant metrics."""
    # Test metadata
    test_name: str = ""
    config_name: str = ""
    seed: int = DEFAULT_SEED

    # Fitness metrics
    fitness_history: List[float] = field(default_factory=list)
    final_fitness: float = 0.0
    best_fitness: float = 0.0
    solved: bool = False
    generations_to_solve: Optional[int] = None
    fitness_threshold: float = FITNESS_THRESHOLD

    # Timing metrics
    gen_times: List[float] = field(default_factory=list)
    total_time: float = 0.0
    avg_gen_time_ms: float = 0.0

    # Topology metrics
    num_hidden_positions: int = 0
    num_hh_connections: int = 0

    # The route run_until_threshold took and the devices it used (run_quick_evolution_multi_gpu)
    route: Optional[str] = None
    devices: Optional[int] = None

    # Error tracking
    error: Optional[str] = None


# Configuration Factories

def create_base_config(
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    variance_threshold: float = 0.03,
    division_threshold: float = 0.03,
    band_threshold: float = 0.3,
    max_weight: float = 3.0,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Create base algorithm configuration."""
    return {
        'algorithm_params': {
            'emrhyperneat': {
                'population_size': population_size,
                'emr_hyperneat': {
                    # 0, not 1: the suite's recorded expectations come from the
                    # variance-only substrate, which initial_depth 0 gives on every
                    # execution mode; 1 would force level 1 full and change them.
                    # Tests that exercise forcing set it explicitly
                    # (test_depth_lookahead.py).
                    'initial_depth': 0,
                    'max_depth': max_depth,
                    'variance_threshold': variance_threshold,
                    'division_threshold': division_threshold,
                    'band_threshold': band_threshold,
                    'max_weight': max_weight,
                    'verbose': verbose,
                    'recurrence': {},
                    'dynamic_functions': {},
                    'aggregation': {},
                    'neuromodulation': {},
                },
                'substrate': {
                    'input_coords': [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0)],
                    'output_coords': [(0.0, 1.0)],
                    'output_activation': 'sigmoid',
                    'hidden_activation': 'tanh',
                },
            }
        }
    }


# Recurrence presets
RECURRENCE_PRESETS = {
    'feedforward': {
        'preset': 'feedforward',
        'enabled': False,
        'allow_hidden_to_hidden': False,
        'allow_backward': False,
        'allow_lateral': False,
        'allow_self_loops': False,
        'iteration_level': 0,
    },
    'hidden_only': {
        'preset': 'hidden_only',
        'enabled': True,
        'allow_hidden_to_hidden': True,
        'allow_backward': False,
        'allow_lateral': False,
        'allow_self_loops': False,
        'iteration_level': 2,
    },
    'with_backward': {
        'preset': 'with_backward',
        'enabled': True,
        'allow_hidden_to_hidden': True,
        'allow_backward': True,
        'allow_lateral': False,
        'allow_self_loops': False,
        'iteration_level': 2,
    },
    'with_lateral': {
        'preset': 'with_lateral',
        'enabled': True,
        'allow_hidden_to_hidden': True,
        'allow_backward': False,
        'allow_lateral': True,
        'allow_self_loops': False,
        'iteration_level': 2,
    },
    'with_self': {
        'preset': 'with_self',
        'enabled': True,
        'allow_hidden_to_hidden': True,
        'allow_backward': False,
        'allow_lateral': False,
        'allow_self_loops': True,
        'iteration_level': 2,
    },
    'full_recurrent': {
        'preset': 'full_recurrent',
        'enabled': True,
        'allow_hidden_to_hidden': True,
        'allow_backward': True,
        'allow_lateral': True,
        'allow_self_loops': True,
        'iteration_level': 2,
        'activate_time': 20,
    },
}


# Dynamic function presets
DYNAMIC_FUNCTION_PRESETS = {
    'disabled': {'mode': 'disabled'},
    'global_tanh': {'mode': 'global', 'hidden_activation': 'tanh', 'output_activation': 'sigmoid'},
    'global_sin': {'mode': 'global', 'hidden_activation': 'sin', 'output_activation': 'sigmoid'},
    'global_relu': {'mode': 'global', 'hidden_activation': 'relu', 'output_activation': 'sigmoid'},
    'cppn_output_4': {'mode': 'cppn_output', 'num_activations': 4},
    'cppn_output_6': {'mode': 'cppn_output', 'num_activations': 6},
    'weight_interp_sign': {'mode': 'weight_interpretation', 'num_activations': 4, 'interpretation': 'sign'},
    # Named after the interpretation it runs: magnitude_bio (the prototype's 'magnitude', a separate
    # interpretation, is its inverse)
    'weight_interp_magnitude_bio': {'mode': 'weight_interpretation', 'num_activations': 6,
                                    'interpretation': 'magnitude_bio'},
    'weight_interp_variance': {'mode': 'weight_interpretation', 'num_activations': 6, 'interpretation': 'variance'},
    'random_fixed': {'mode': 'random_fixed', 'num_activations': 6},
    'random_generation': {'mode': 'random_generation', 'num_activations': 6},
}


# Aggregation presets
AGGREGATION_PRESETS = {
    'disabled': {'mode': 'disabled'},
    'global_sum': {'mode': 'global', 'global_function': 'sum'},
    'global_mean': {'mode': 'global', 'global_function': 'mean'},
    'global_max': {'mode': 'global', 'global_function': 'max'},
    'global_min': {'mode': 'global', 'global_function': 'min'},
    'global_product': {'mode': 'global', 'global_function': 'product'},
    'weight_interp': {'mode': 'weight_interpretation', 'num_aggregations': 4},
}


# Neuromodulation presets
NEUROMODULATION_PRESETS = {
    'disabled': {'enabled': False, 'mode': 'disabled'},
    'static_gating': {
        'enabled': True,
        'mode': 'static_gating',
        'gate_scaling': 'sigmoid',
    },
    'context_gating': {
        'enabled': True,
        'mode': 'context_gating',
        'context_dim': 4,
        'context_influence': 0.5,
    },
    'modulatory_neurons': {
        'enabled': True,
        'mode': 'modulatory_neurons',
        'mod_neuron_ratio': 0.1,
        'mod_connection_type': 'multiplicative',
        'mod_decay': 0.9,
    },
    'true_neuromodulation_4nt': {
        'enabled': True,
        'mode': 'true_neuromodulation',
        'num_nt_types': 4,
        'receptor_from_weight': True,
        'receptor_derivation': 'tanh',
        'modulation_strength': 2.0,
        'modulation_mode': 'full',
    },
}


# LEO (Link Expression Output) presets
LEO_PRESETS = {
    'disabled': {'enabled': False},
    'default': {'enabled': True, 'threshold': 0.2, 'output_index': 1},
    'low_threshold': {'enabled': True, 'threshold': 0.1, 'output_index': 1},
    'high_threshold': {'enabled': True, 'threshold': 0.5, 'output_index': 1},
    'very_high_threshold': {'enabled': True, 'threshold': 0.7, 'output_index': 1},
}


# Geometry seeding presets
GEOMETRY_SEEDING_PRESETS = {
    'disabled': {'enabled': False},
    'default': {'enabled': True, 'seed_weight': -1.0},
    'positive_weight': {'enabled': True, 'seed_weight': 1.0},
    'zero_weight': {'enabled': True, 'seed_weight': 0.0},
}
# The presets do not set use_7d_inputs, which EMR refuses: it has no effect, so a '5d_inputs'
# preset that set it False would still run 7-D inputs. Geometry seeding means 7-D CPPN rows;
# 'disabled' gives the 5-D rows.


def create_config_with_recurrence(
    preset: str,
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    iteration_level: int = 2,
    hh_cache_enabled: bool = True,
) -> Dict[str, Any]:
    """Create configuration for specific recurrence/connection type."""
    if preset not in RECURRENCE_PRESETS:
        raise ValueError(f"Unknown recurrence preset: {preset}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    rec_config = RECURRENCE_PRESETS[preset].copy()
    rec_config['iteration_level'] = iteration_level
    rec_config['hh_cache_enabled'] = hh_cache_enabled
    emr_block['recurrence'] = rec_config

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['aggregation'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_dynamic_functions(
    mode: str,
    recurrence_preset: str = 'feedforward',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    hh_activation_mode: Optional[str] = None,
    **overrides,
) -> Dict[str, Any]:
    """Create configuration for specific dynamic functions mode."""
    if mode not in DYNAMIC_FUNCTION_PRESETS:
        raise ValueError(f"Unknown dynamic functions mode: {mode}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    df_config = DYNAMIC_FUNCTION_PRESETS[mode].copy()
    if hh_activation_mode is not None:
        df_config['hh_activation_mode'] = hh_activation_mode
    df_config.update(overrides)
    emr_block['dynamic_functions'] = df_config

    if df_config.get('mode') == 'global':
        substrate = config['algorithm_params']['emrhyperneat']['substrate']
        substrate['hidden_activation'] = df_config.get('hidden_activation', 'tanh')
        substrate['output_activation'] = df_config.get('output_activation', 'sigmoid')

    emr_block['aggregation'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_aggregation(
    mode: str,
    recurrence_preset: str = 'feedforward',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    hh_aggregation_mode: str = 'sum',
    **overrides,
) -> Dict[str, Any]:
    """Create configuration for specific aggregation mode."""
    if mode not in AGGREGATION_PRESETS:
        raise ValueError(f"Unknown aggregation mode: {mode}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    agg_config = AGGREGATION_PRESETS[mode].copy()
    agg_config['hh_aggregation_mode'] = hh_aggregation_mode
    agg_config.update(overrides)
    emr_block['aggregation'] = agg_config

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_neuromodulation(
    mode: str,
    recurrence_preset: str = 'hidden_only',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    **overrides,
) -> Dict[str, Any]:
    """Create configuration for specific neuromodulation mode."""
    if mode not in NEUROMODULATION_PRESETS:
        raise ValueError(f"Unknown neuromodulation mode: {mode}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    nm_config = NEUROMODULATION_PRESETS[mode].copy()
    nm_config.update(overrides)
    emr_block['neuromodulation'] = nm_config

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['aggregation'] = {'mode': 'disabled'}

    return config


def create_config_with_streaming(
    enable_streaming: bool = True,
    population_chunk_size: int = 50,
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    recurrence_preset: str = 'feedforward',
) -> Dict[str, Any]:
    """Create configuration with streaming mode enabled."""
    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    emr_block['enable_streaming'] = enable_streaming
    emr_block['population_chunk_size'] = population_chunk_size

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['aggregation'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_multi_task(
    task_names: List[str],
    neuromod_mode: str = 'true_neuromodulation_4nt',
    fitness_aggregation: str = 'min',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    recurrence_preset: str = 'hidden_only',
) -> Dict[str, Any]:
    """Create configuration for multi-task learning.

    Uses 2-input substrate to match MultiTaskProblem (logic gate problems).
    """
    config = create_config_with_neuromodulation(
        mode=neuromod_mode,
        recurrence_preset=recurrence_preset,
        max_depth=max_depth,
        population_size=population_size,
    )

    # Override substrate to use 2 inputs (matching MultiTaskProblem/logic gates)
    config['algorithm_params']['emrhyperneat']['substrate'] = {
        'input_coords': [[-1.0, 0.0], [1.0, 0.0]],  # 2 inputs for logic gates
        'output_coords': [[0.0, 1.0]],
        'output_activation': 'sigmoid',
        'hidden_activation': 'tanh',
    }

    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']
    emr_block['multitask'] = {
        'enabled': True,
        'num_tasks': len(task_names),
        'task_names': task_names,
        'fitness_aggregation': fitness_aggregation,
    }

    return config


def create_config_with_leo(
    preset: str = 'default',
    recurrence_preset: str = 'feedforward',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    **overrides,
) -> Dict[str, Any]:
    """Create configuration for LEO (Link Expression Output).

    LEO uses dual-output CPPN: output 0 = weight, output 1 = LEO gate.
    Connections are created only if |weight| > threshold AND LEO > leo_threshold.

    Args:
        preset: One of LEO_PRESETS keys (disabled, default, low_threshold, etc.)
        recurrence_preset: Recurrence configuration preset
        max_depth: Maximum EMR depth
        population_size: Population size for evolution
        **overrides: Override specific LEO config values

    Returns:
        Configuration dictionary for LEO variant.
    """
    if preset not in LEO_PRESETS:
        raise ValueError(f"Unknown LEO preset: {preset}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    leo_config = LEO_PRESETS[preset].copy()
    leo_config.update(overrides)
    emr_block['leo'] = leo_config

    # LEO requires CPPN with 2 outputs when enabled. EMR counts LEO's output itself, so this
    # helper sets the CPPN genome's output count only (emr_hyperneat.num_cppn_outputs is not a
    # key EMR reads, and it is refused).
    if leo_config.get('enabled', False):
        # Set in cppn.genome for actual CPPN construction in base class
        if 'cppn' not in config['algorithm_params']['emrhyperneat']:
            config['algorithm_params']['emrhyperneat']['cppn'] = {}
        if 'genome' not in config['algorithm_params']['emrhyperneat']['cppn']:
            config['algorithm_params']['emrhyperneat']['cppn']['genome'] = {}
        config['algorithm_params']['emrhyperneat']['cppn']['genome']['num_outputs'] = 2

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['aggregation'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_geometry_seeding(
    preset: str = 'default',
    recurrence_preset: str = 'feedforward',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    **overrides,
) -> Dict[str, Any]:
    """Create configuration for geometry seeding.

    Geometry seeding adds distance-based locality penalty to weights,
    favoring local connections. Optionally uses 7D CPPN inputs
    (x1, y1, x2, y2, d, delta_x, delta_y) instead of standard 5D.

    Args:
        preset: One of GEOMETRY_SEEDING_PRESETS keys
        recurrence_preset: Recurrence configuration preset
        max_depth: Maximum EMR depth
        population_size: Population size for evolution
        **overrides: Override specific geometry seeding config values

    Returns:
        Configuration dictionary with geometry seeding enabled.
    """
    if preset not in GEOMETRY_SEEDING_PRESETS:
        raise ValueError(f"Unknown geometry seeding preset: {preset}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    gs_config = GEOMETRY_SEEDING_PRESETS[preset].copy()
    gs_config.update(overrides)
    emr_block['geometry_seeding'] = gs_config

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['aggregation'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_combined_recurrence(
    recurrence_preset: str = 'hidden_only',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    num_activations: int = 6,
    num_aggregations: int = 4,
) -> Dict[str, Any]:
    """Create config combining dynamic functions + aggregation (multi-output CPPN) + recurrence.

    This tests the combination where num_cppn_outputs > 1
    and recurrence is enabled, which requires the multi-output query path for H->H discovery.

    Args:
        recurrence_preset: Recurrence configuration preset
        max_depth: Maximum EMR depth
        population_size: Population size for evolution
        num_activations: Number of activation functions in the palette
        num_aggregations: Number of aggregation functions in the palette

    Returns:
        Configuration dictionary with combined activation+aggregation+recurrence.
    """
    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    emr_block['dynamic_functions'] = {
        'mode': 'cppn_output',
        'num_activations': num_activations,
        'output_activation': 'sigmoid',
    }
    emr_block['aggregation'] = {
        'mode': 'cppn_output',
        'num_aggregations': num_aggregations,
        'use_true_aggregation': True,
    }
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def create_config_with_leo_and_geometry_seeding(
    leo_preset: str = 'default',
    gs_preset: str = 'default',
    recurrence_preset: str = 'feedforward',
    max_depth: int = DEFAULT_MAX_DEPTH,
    population_size: int = DEFAULT_POPULATION,
    **overrides,
) -> Dict[str, Any]:
    """Create configuration with both LEO and geometry seeding.

    Args:
        leo_preset: LEO preset name
        gs_preset: Geometry seeding preset name
        recurrence_preset: Recurrence configuration preset
        max_depth: Maximum EMR depth
        population_size: Population size
        **overrides: Override specific config values

    Returns:
        Configuration dictionary with both features enabled.
    """
    if leo_preset not in LEO_PRESETS:
        raise ValueError(f"Unknown LEO preset: {leo_preset}")
    if gs_preset not in GEOMETRY_SEEDING_PRESETS:
        raise ValueError(f"Unknown geometry seeding preset: {gs_preset}")

    config = create_base_config(max_depth=max_depth, population_size=population_size)
    emr_block = config['algorithm_params']['emrhyperneat']['emr_hyperneat']

    if recurrence_preset in RECURRENCE_PRESETS:
        emr_block['recurrence'] = RECURRENCE_PRESETS[recurrence_preset].copy()
    else:
        emr_block['recurrence'] = {'preset': 'feedforward', 'iteration_level': 0}

    # Apply LEO config
    leo_config = LEO_PRESETS[leo_preset].copy()
    if 'leo' in overrides:
        leo_config.update(overrides.pop('leo'))
    emr_block['leo'] = leo_config

    # LEO requires CPPN with 2 outputs when enabled
    if leo_config.get('enabled', False):
        if 'cppn' not in config['algorithm_params']['emrhyperneat']:
            config['algorithm_params']['emrhyperneat']['cppn'] = {}
        if 'genome' not in config['algorithm_params']['emrhyperneat']['cppn']:
            config['algorithm_params']['emrhyperneat']['cppn']['genome'] = {}
        config['algorithm_params']['emrhyperneat']['cppn']['genome']['num_outputs'] = 2

    # Apply geometry seeding config
    gs_config = GEOMETRY_SEEDING_PRESETS[gs_preset].copy()
    if 'geometry_seeding' in overrides:
        gs_config.update(overrides.pop('geometry_seeding'))
    emr_block['geometry_seeding'] = gs_config

    emr_block['dynamic_functions'] = {'mode': 'disabled'}
    emr_block['aggregation'] = {'mode': 'disabled'}
    emr_block['neuromodulation'] = {'enabled': False}

    return config


def run_quick_evolution(
    algorithm: EMRHyperNEAT,
    config: Dict[str, Any],
    problem: Any,
    generations: int = QUICK_GENERATIONS,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
) -> TestResult:
    """Run quick evolution and return results."""
    result = TestResult(
        test_name="quick_evolution",
        seed=seed,
        fitness_threshold=getattr(problem, 'fitness_threshold', FITNESS_THRESHOLD),
    )

    try:
        config_obj = algorithm.create_config(config)
        state = algorithm.initialize(config_obj, problem, seed=seed)
    except Exception as e:
        result.error = f"Initialization failed: {e}"
        return result

    fitness_history = []
    gen_times = []
    solved = False
    generations_to_solve = None

    for gen in range(generations):
        start = time.time()
        try:
            state, metrics = algorithm.run_generation(state, problem, verbose=verbose)
        except Exception as e:
            result.error = f"Generation {gen} failed: {e}"
            result.fitness_history = fitness_history
            result.gen_times = gen_times
            return result

        elapsed = time.time() - start
        best_fit = float(metrics.best_fitness)
        fitness_history.append(best_fit)
        gen_times.append(elapsed * 1000)

        if not solved and best_fit >= result.fitness_threshold:
            solved = True
            generations_to_solve = gen

        if verbose:
            print(f"  Gen {gen}: fitness={best_fit:.6f}, time={elapsed*1000:.1f}ms")

    result.fitness_history = fitness_history
    result.final_fitness = fitness_history[-1] if fitness_history else 0.0
    result.best_fitness = max(fitness_history) if fitness_history else 0.0
    result.solved = solved
    result.generations_to_solve = generations_to_solve
    result.gen_times = gen_times
    result.total_time = sum(gen_times) / 1000
    result.avg_gen_time_ms = float(np.mean(gen_times)) if gen_times else 0.0

    return result


def run_quick_evolution_multi_gpu(
    algorithm: EMRHyperNEAT,
    config: Dict[str, Any],
    problem: Any,
    generations: int = QUICK_GENERATIONS,
    seed: int = DEFAULT_SEED,
    target_fitness: float = 0.95,
) -> TestResult:
    """Run quick evolution using run_until_threshold for proper multi-GPU testing.

    Unlike run_quick_evolution() which uses run_generation() in a loop (single-GPU only),
    this function uses run_until_threshold() which triggers multi-GPU routing.

    Args:
        algorithm: EMR-HyperNEAT algorithm with multi-GPU strategy set
        config: Configuration dict
        problem: Problem instance
        generations: Max generations (used as max_generations)
        seed: Random seed
        target_fitness: Target fitness threshold

    Returns:
        TestResult with evolution metrics
    """
    result = TestResult(
        test_name="quick_evolution_multi_gpu",
        seed=seed,
        fitness_threshold=getattr(problem, 'fitness_threshold', FITNESS_THRESHOLD),
    )

    try:
        config_obj = algorithm.create_config(config)
        state = algorithm.initialize(config_obj, problem, seed=seed)
    except Exception as e:
        result.error = f"Initialization failed: {e}"
        return result

    try:
        start = time.time()
        evolution_result = algorithm.run_until_threshold(
            state, problem,
            target_fitness=target_fitness,
            max_generations=generations,
            collect_history=True
        )
        elapsed = time.time() - start

        result.final_fitness = evolution_result.get('best_fitness', 0.0)
        result.best_fitness = evolution_result.get('best_fitness', 0.0)
        result.fitness_history = evolution_result.get('history', [])
        result.route = evolution_result.get('route')
        result.devices = evolution_result.get('devices')
        result.solved = result.best_fitness >= target_fitness
        result.generations_to_solve = evolution_result.get('generations', generations)
        result.total_time = elapsed
        result.avg_gen_time_ms = (elapsed * 1000) / max(1, evolution_result.get('generations', 1))

    except Exception as e:
        result.error = f"Evolution failed: {e}"

    return result


def run_multitask_evolution(
    algorithm: EMRHyperNEAT,
    config: Dict[str, Any],
    problems: List[Any],
    nt_vectors: List[jnp.ndarray],
    generations: int = QUICK_GENERATIONS,
    seed: int = DEFAULT_SEED,
    aggregation_method: str = 'mean',
    verbose: bool = False,
) -> TestResult:
    """Run multi-task evolution with multiple problems and NT vectors.

    Args:
        algorithm: The EMR-HyperNEAT algorithm instance.
        config: Configuration dictionary.
        problems: List of problem instances (one per task).
        nt_vectors: List of neurotransmitter vectors (one per task).
        generations: Number of generations to run.
        seed: Random seed for reproducibility.
        aggregation_method: Fitness aggregation method (mean, min, weighted, product, softmin, harmonic).
        verbose: Whether to print progress.

    Returns:
        TestResult with fitness history and metrics.
    """
    result = TestResult(
        test_name="multitask_evolution",
        seed=seed,
        fitness_threshold=getattr(problems[0], 'fitness_threshold', FITNESS_THRESHOLD),
    )

    try:
        config_obj = algorithm.create_config(config)
        state = algorithm.initialize(config_obj, problems[0], seed=seed)
    except Exception as e:
        result.error = f"Initialization failed: {e}"
        return result

    fitness_history = []
    gen_times = []
    solved = False
    generations_to_solve = None

    for gen in range(generations):
        start = time.time()
        try:
            # Call run_generation_multitask directly (like the benchmark does)
            state, metrics = algorithm.run_generation_multitask(
                state,
                problems=problems,
                neurotransmitters=nt_vectors,
                aggregation_method=aggregation_method,
            )
        except Exception as e:
            result.error = f"Generation {gen} failed: {e}"
            result.fitness_history = fitness_history
            result.gen_times = gen_times
            return result

        elapsed = time.time() - start
        best_fit = float(metrics.best_fitness)
        fitness_history.append(best_fit)
        gen_times.append(elapsed * 1000)

        if not solved and best_fit >= result.fitness_threshold:
            solved = True
            generations_to_solve = gen

        if verbose:
            print(f"  Gen {gen}: fitness={best_fit:.6f}, time={elapsed*1000:.1f}ms")

    result.fitness_history = fitness_history
    result.final_fitness = fitness_history[-1] if fitness_history else 0.0
    result.best_fitness = max(fitness_history) if fitness_history else 0.0
    result.solved = solved
    result.generations_to_solve = generations_to_solve
    result.gen_times = gen_times
    result.total_time = sum(gen_times) / 1000
    result.avg_gen_time_ms = float(np.mean(gen_times)) if gen_times else 0.0

    return result


# Assertion Helpers

def assert_no_errors(result: TestResult, message: str = ""):
    """Assert that the result has no errors."""
    if result.error:
        pytest.fail(f"{message}: {result.error}" if message else result.error)


def assert_fitness_above(result: TestResult, threshold: float, message: str = ""):
    """Assert that best fitness is above threshold."""
    if result.best_fitness < threshold:
        msg = f"Best fitness {result.best_fitness:.4f} < threshold {threshold:.4f}"
        pytest.fail(f"{message}: {msg}" if message else msg)


def assert_solved(result: TestResult, message: str = ""):
    """Assert that the problem was solved."""
    if not result.solved:
        msg = f"Problem not solved - best fitness {result.best_fitness:.4f} < threshold {result.fitness_threshold:.4f}"
        pytest.fail(f"{message}: {msg}" if message else msg)


def assert_positive_fitness(result: TestResult, message: str = ""):
    """Assert that fitness is positive (evolution is working)."""
    if result.best_fitness <= 0:
        msg = f"Non-positive fitness: {result.best_fitness:.4f}"
        pytest.fail(f"{message}: {msg}" if message else msg)


# Pytest Fixtures

@pytest.fixture
def xor_problem() -> XORProblem:
    """Provide XOR problem instance."""
    return XORProblem()


@pytest.fixture
def and_problem() -> ANDProblem:
    """Provide AND problem instance."""
    return ANDProblem()


@pytest.fixture
def or_problem() -> ORProblem:
    """Provide OR problem instance."""
    return ORProblem()


@pytest.fixture
def nand_problem() -> NANDProblem:
    """Provide NAND problem instance."""
    return NANDProblem()


@pytest.fixture
def nor_problem() -> NORProblem:
    """Provide NOR problem instance."""
    return NORProblem()


@pytest.fixture
def parity3_problem() -> ParityProblem:
    """Provide 3-bit parity problem instance."""
    return ParityProblem(n_bits=3)


@pytest.fixture
def parity4_problem() -> ParityProblem:
    """Provide 4-bit parity problem instance."""
    return ParityProblem(n_bits=4)


@pytest.fixture
def algorithm() -> EMRHyperNEAT:
    """Provide algorithm instance."""
    return EMRHyperNEAT()


@pytest.fixture
def leo_algorithm() -> EMRHyperNEAT:
    """Provide LEO algorithm instance.

    LEO (Link Expression Output) uses dual-output CPPN:
    - Output 0: Connection weight
    - Output 1: LEO gate (connection expressed if > threshold)
    """
    return EMRHyperNEAT()


@pytest.fixture
def base_config() -> Dict[str, Any]:
    """Provide base configuration."""
    return create_base_config()


@pytest.fixture
def feedforward_config() -> Dict[str, Any]:
    """Provide feedforward-only configuration."""
    return create_config_with_recurrence('feedforward')


@pytest.fixture
def two_task_problems() -> Dict[str, Any]:
    """Provide 2-task problem bundle (xor, and) with NT vectors."""
    task_names = ['xor', 'and']
    return {
        'problems': [MultiTaskProblem(name) for name in task_names],
        'task_names': task_names,
        'nt_vectors': [jnp.array(NT_TASK_PRESETS[name]) for name in task_names],
    }


@pytest.fixture
def three_task_problems() -> Dict[str, Any]:
    """Provide 3-task problem bundle (xor, and, or) with NT vectors."""
    task_names = ['xor', 'and', 'or']
    return {
        'problems': [MultiTaskProblem(name) for name in task_names],
        'task_names': task_names,
        'nt_vectors': [jnp.array(NT_TASK_PRESETS[name]) for name in task_names],
    }


@pytest.fixture
def five_task_problems() -> Dict[str, Any]:
    """Provide 5-task problem bundle with NT vectors."""
    task_names = ['xor', 'and', 'or', 'nand', 'nor']
    return {
        'problems': [MultiTaskProblem(name) for name in task_names],
        'task_names': task_names,
        'nt_vectors': [jnp.array(NT_TASK_PRESETS[name]) for name in task_names],
    }


# Skip Markers

def requires_multi_gpu():
    """Skip test if multiple GPUs not available."""
    num_devices = len(jax.devices())
    return pytest.mark.skipif(
        num_devices < 2,
        reason=f"Requires 2+ GPUs, only {num_devices} available"
    )


def requires_cuda():
    """Skip test if CUDA not available."""
    backend = jax.default_backend()
    return pytest.mark.skipif(
        backend != 'gpu',
        reason=f"Requires CUDA GPU, backend is {backend}"
    )


# Backend Numerics

# Pin float32 matmuls to true float32 before anything is compiled. XLA may lower
# float32 dot products to TF32 (~10 mantissa bits, ~1e-3 relative) on hardware that
# has it (Ampere and later; the RTX 2080 Ti the tolerance below was measured on is
# Turing and has none), which would put layout differences a hundred times above
# GPU_TRAJECTORY_RTOL. On CPU this setting has no effect, so no CPU value moves.
# Module level rather than a fixture so it precedes every compilation.
jax.config.update('jax_default_matmul_precision', 'highest')

# Relative tolerance for trajectories that must agree across layout variants on a GPU.
# 1e-4: 29x above the largest measured noise (3.4e-6) and 100x below the smallest
# divergence the contracts guard (1e-2); see assert_trajectories_agree.
GPU_TRAJECTORY_RTOL = 1e-4


def exact_backend() -> bool:
    """Whether the default backend computes one arithmetic bit-for-bit across layouts.

    Execution mode, compaction, and evaluation chunking are memory-residency and batching
    choices: they hand the same per-genome arithmetic to XLA in different array layouts
    and reduction extents. XLA:CPU emits the same instruction sequence for that arithmetic
    whatever the layout, so on CPU the variants agree bitwise and the tests assert
    equality. One exception, on x86: a sum over a padded length can group its terms
    differently, so bucketed compaction (`compaction_bucket: auto`) can move a fitness by a
    float32 ulp or two against `exact` there; the comparisons with depth offload, which
    evaluates exact shapes, run both modes exact. GPU kernels are selected by shape
    (tiling, fusion, the tree order of a reduction), so on a GPU the same arithmetic
    differs in the last float32 bits between variants, and the tests assert agreement to
    float32 rounding instead. The other measured CPU exceptions are listed at
    CPU_CROSS_PROGRAM_ULPS.
    """
    return jax.default_backend() == 'cpu'


def cpu_multi_threaded_eigen() -> bool:
    """Whether the default backend is the CPU under XLA's default multi-threaded Eigen.

    True on the CPU unless XLA_FLAGS sets ``--xla_cpu_multi_thread_eigen`` to false: ``=false``
    in any case or ``=0``, quoted or not, the last setting winning. That is how XLA reads the
    variable (jax 0.6.1 on an Apple M4 Max, each spelling in its own process): those spellings ran
    single-threaded; the bare flag, ``=true`` and a later ``=true`` multi-threaded; and a value XLA
    cannot read (``=no``, ``=f``, ``=off``) stopped the process when the backend started. Under
    multi-threaded Eigen a Xeon E5-2683 v4 (AVX2, Advanced Vector Extensions 2) rounds two compiled
    programs of one computation apart, so the comparisons of two programs that are bit for bit
    under single-threaded Eigen take an allowance there (CPU_CROSS_PROGRAM_ULPS). XLA reads the
    variable when the backend starts, so this reflects the process's setting as long as nothing
    changes it afterwards.
    """
    if jax.default_backend() != 'cpu':
        return False
    threaded = True
    for flag in os.environ.get('XLA_FLAGS', '').split():
        name, has_value, value = flag.partition('=')
        if name == '--xla_cpu_multi_thread_eigen':
            # XLA reads a quoted value without its quotes (="false" runs single-threaded)
            value = value.strip('\'"')
            threaded = not (has_value and value.lower() in ('false', '0'))
    return threaded


#: Two compiled programs of one computation on the CPU, as measured (jax 0.6.1). Without
#: neuromodulation, the recurrent forward with and without return_states (the comparisons of
#: test_substrate_recurrent.py) agreed bit for bit under single-threaded Eigen
#: (XLA_FLAGS=--xla_cpu_multi_thread_eigen=false, as the nightly workflow runs; an Apple M4 Max and
#: a Xeon E5-2683 v4) and under XLA's defaults on AVX-512 Xeons and on the M4 Max (18 of 18
#: forwards), but not under XLA's defaults on the AVX2 Xeon E5-2683 v4, which put 1 to 11 of 80
#: settled outputs apart, by at most 1.18e-6 (about 20 ulps of 0.5), in five cases of
#: test_substrate_recurrent.py. The level-two discovery (the masked union against per-genome,
#: test_hh_discovery_per_genome.py) gave identical weights on the M4 Max under either setting; on
#: the Xeon under single-threaded Eigen one genome of hidden_only had 16 of its 1,146 weights
#: differ, the largest by one ulp of max_weight (2.4e-7, at a weight of 2.0), and under XLA's
#: defaults weights were up to 17 ulps of max_weight apart. The threaded matmul's summation order
#: is the likely cause. Under true neuromodulation the forward with and without states differed in
#: chaotic genomes even under single-threaded Eigen on the M4 Max (the 18-function palette under
#: steep_gate: one settling step 1 to 2 ulps apart, carried to order 1), so substrate_forward takes
#: the outputs there from the program without states. Where two programs may round apart (the API
#: against the loop, and the compiled feed-forward forward at two chunk sizes, on every CPU; a
#: global sin activation's compacted and full-grid generations, one ulp apart on the M4 Max in the
#: one measured case (test_recurrence_engages.py's
#: TestCompactionEquivalence::test_compaction_preserves_results[dynamic_global_sin], cause not
#: established); the forward with and without return_states only under multi-threaded
#: Eigen, cpu_multi_threaded_eigen, where the level-two discovery takes its own allowance) a
#: comparison allows this many ulps of the compared values' largest finite magnitude: 128, 7.6e-6
#: to 1.5e-5 for outputs up to 1, six to thirteen times the largest difference the Xeon put between
#: the two forwards. One settling step
#: too few moves an output by up to 1.0 in per_node_L2, full_recurrent_L1, hh_aggregation and
#: drive_once_rule; full_recurrent_L2 settles to a fixed point and moves by 1.2e-7, which only a
#: bitwise comparison sees. A comparison within one program stays bit for bit, except, under
#: multi-threaded Eigen, the compiled feed-forward forward's rows and genomes that sit elsewhere in
#: its operands: the Xeon put 28 of 12,780 three-output values up to 1.2e-7 apart by their place in
#: the chunk, so test_substrate_compiled_forward.py compares them there as two programs (a repeat
#: stays bit for bit, and for a genome's slot and the other genomes, which changed none of
#: 58,834,944 outputs on 19 populations of 12 genomes, the comparison is a precaution).
CPU_CROSS_PROGRAM_ULPS = 128


def assert_close_across_programs(actual: Any, desired: Any,
                                 ulps: int = CPU_CROSS_PROGRAM_ULPS) -> None:
    """Two compiled programs of one computation on the CPU: NaN at the same entries, infinities
    equal, and the finite values within ``ulps`` float32 ulps of the largest finite magnitude in
    ``desired`` (CPU_CROSS_PROGRAM_ULPS says why).

    The scale is taken over the finite values, so a population with one overflowing genome (NaN or
    inf among its outputs) keeps a finite tolerance.

    Args:
        actual: The values of one program.
        desired: The values of the other.
        ulps: The allowance, in float32 ulps of the values' scale.
    """
    actual = np.asarray(actual, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    assert actual.shape == desired.shape, f"shapes differ: {actual.shape} against {desired.shape}"
    nan = np.isnan(desired)
    np.testing.assert_array_equal(np.isnan(actual), nan,
                                  err_msg="two programs give NaN at different entries")
    finite = desired[np.isfinite(desired)]
    scale = float(np.max(np.abs(finite))) if finite.size else 0.0
    atol = ulps * float(np.spacing(np.float32(max(scale, float(np.finfo(np.float32).tiny)))))
    # Every entry that is not NaN: an infinity must be the same infinity, a finite value within atol
    np.testing.assert_allclose(actual[~nan], desired[~nan], rtol=0, atol=atol, equal_nan=False,
                               err_msg=f"two programs apart by more than {ulps} ulps of "
                                       f"{scale:.3g}")


def assert_trajectories_agree(variants: Dict[str, List[float]], what: str) -> None:
    """Assert that every variant produced the same per-generation trajectory.

    Exact on CPU: bitwise where the caller passes raw floats, and equal after the
    caller's own rounding where it rounds first (test_recurrence_engages rounds to 9
    decimals before comparing). On a GPU, to ``GPU_TRAJECTORY_RTOL``.

    Where the tolerance comes from. Noise: on an RTX 2080 Ti (jax 0.6.1, CUDA 12.4) the
    largest cross-layout difference in this suite was 3.4e-6 relative
    (test_compaction_preserves_results[neuromod_context], 0.55583787 vs 0.555835962);
    the rest were one to four float32 ulps. Signal: the divergences these tests guard
    (an execution mode repeating its generation-0 fitness, a subdivision rule that
    differs by level, a per-position array left on the full axis after compaction)
    move a fitness by 1e-2 or more; the recorded cross-mode divergence at depth 4 was
    6.1e-2 (measured with the mode_probe_hh probe). 1e-4 sits 29x above the
    noise and 100x below the signal; 1e-5 was only 2.9x above one card's noise figure.

    NaN is never equal to NaN here: a trajectory that collapsed to NaN must fail on
    every backend, and numpy's assert_allclose would otherwise pass two NaN arrays.

    Args:
        variants: Trajectory per variant name (execution mode, compaction on/off, ...).
        what: Names the contract in the failure message.
    """
    names = list(variants)
    if exact_backend():
        assert len({tuple(v) for v in variants.values()}) == 1, f"{what}: {variants}"
        return
    reference = np.asarray(variants[names[0]], dtype=np.float64)
    for name in names[1:]:
        np.testing.assert_allclose(
            np.asarray(variants[name], dtype=np.float64), reference,
            rtol=GPU_TRAJECTORY_RTOL, atol=0.0, equal_nan=False,
            err_msg=(f"{what}: {name} vs {names[0]} differ beyond float32 rounding on "
                     f"the {jax.default_backend()} backend: {variants}"),
        )


# Module Exports

__all__ = [
    # Constants
    'DEFAULT_SEED',
    'STANDARD_SEEDS',
    'FITNESS_THRESHOLD',
    'QUICK_GENERATIONS',
    'STANDARD_GENERATIONS',
    'COMPREHENSIVE_GENERATIONS',
    'DEFAULT_POPULATION',
    'DEFAULT_MAX_DEPTH',

    # Problem classes
    'XORProblem',
    'ANDProblem',
    'ORProblem',
    'NANDProblem',
    'NORProblem',
    'ParityProblem',
    'MultiTaskProblem',

    # Multi-task constants
    'LOGIC_GATE_INPUTS',
    'LOGIC_GATE_TARGETS',
    'NT_TASK_PRESETS',

    # Test result
    'TestResult',

    # Presets
    'RECURRENCE_PRESETS',
    'DYNAMIC_FUNCTION_PRESETS',
    'AGGREGATION_PRESETS',
    'NEUROMODULATION_PRESETS',
    'LEO_PRESETS',
    'GEOMETRY_SEEDING_PRESETS',

    # Config factories
    'create_base_config',
    'create_config_with_recurrence',
    'create_config_with_dynamic_functions',
    'create_config_with_aggregation',
    'create_config_with_neuromodulation',
    'create_config_with_streaming',
    'create_config_with_multi_task',
    'create_config_with_leo',
    'create_config_with_geometry_seeding',
    'create_config_with_leo_and_geometry_seeding',

    # Evolution runner
    'run_quick_evolution',
    'run_quick_evolution_multi_gpu',
    'run_multitask_evolution',

    # Assertions
    'assert_no_errors',
    'assert_fitness_above',
    'assert_solved',
    'assert_positive_fitness',

    # Skip markers
    'requires_multi_gpu',
    'requires_cuda',

    # Backend numerics
    'GPU_TRAJECTORY_RTOL',
    'exact_backend',
    'assert_trajectories_agree',
    'CPU_CROSS_PROGRAM_ULPS',
    'assert_close_across_programs',
    'cpu_multi_threaded_eigen',

    # Implementation imports
    'EMRHyperNEAT',
    'EMRConfig',
    'NeuromodulationConfig',
    'MultiTaskConfig',
    'SparseHiddenConnections',
    'ForwardPassMode',
    'HHCacheManager',
    'MultiGPUStrategy',
]
