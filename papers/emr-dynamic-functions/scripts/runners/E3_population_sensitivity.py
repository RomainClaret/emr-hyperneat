#!/usr/bin/env python3
"""Experiment D1: Population Size Sensitivity for Bio-Inspired Strategies.

Tests whether bio-inspired strategy rankings depend on population size.
At small populations (resource-constrained search), do sophisticated strategies
provide larger advantage over baseline? At large populations, does baseline catch up?

Existing data: pop=500 (30 seeds each) from single_task/ results.
New data: pop=200 (resource-constrained) and pop=1000 (resource-rich).

Design:
    - Strategies: circadian_rhythm_dual (best), baseline_dual (worst), stdp_dual (alt)
    - Populations: 200, 1000 (pop=500 already in single_task/)
    - Problem: Parity-4, max_depth=4, gens=100, target=0.95
    - Seeds: 42-71 (N=30, same as existing pop=500 data)
    - Run ONE strategy+population per invocation (OOM safety)

From release 0.2.0 this runner runs EMR-HyperNEAT. The published runs used the prototype engine's
aggregation variant, which release 0.1.0 ships: from the repository root,
`python scripts/replicate.py run emr-dynamic-functions --release 0.1.0 --` followed by a command
of Usage without its `papers/emr-dynamic-functions/` prefix runs the original on 0.1.0. The EMR
version runs the experiment as it ran, on EMR's defaults except where noted:
    - Population 150, whatever the pop_size argument says: the prototype variant read
      population_size (default 150) and ignored the neat.pop_size this runner passed. The argument
      is kept and ignored. Every published arm ran at 150, so the arms labeled 200 and 1000 are the
      same runs seed by seed; the EMR version runs them as they ran, and a record keeps the label in
      pop_size and gives the population that ran in population.
    - Each node's activation and aggregation come from CPPN outputs of their own (EMR's
      aggregation block sits beside dynamic_functions), read from the node's self-connection
      query; the prototype averaged them over the node's input-to-node queries.
    - The prototype's level-0 variance rule, random key stream and selection draw, as the published
      runs had them: USE_PROTOTYPE_RULE_AND_SPLIT in emr_settings.py pins variance_rule legacy,
      extra_randkey_split and member_parents_only off (False gives EMR's defaults).
    - Results go to the bio-inspired paper's results/population_sensitivity_emr/, apart from the
      published runs in its results/population_sensitivity/.

Usage:
    python papers/emr-dynamic-functions/scripts/runners/E3_population_sensitivity.py --strategy circadian_rhythm_dual --pop_size 200
    python papers/emr-dynamic-functions/scripts/runners/E3_population_sensitivity.py --strategy baseline_dual --pop_size 1000
    python papers/emr-dynamic-functions/scripts/runners/E3_population_sensitivity.py --strategy stdp_dual --pop_size 200 --pilot
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from classification_problems import ParityProblem
from emr_hyperneat.emrhyperneat import EMRHyperNEAT
from emr_settings import prototype_rule_and_split, prototype_selection
from palette_strategies.base_strategy import NUM_ACTIVATIONS, ACTIVATION_NAMES
from palette_strategies.strategy_52_circadian_rhythm_dual import CircadianRhythmDualStrategy
from palette_strategies.strategy_47_baseline_dual import BaselineDualStrategy
from palette_strategies.strategy_16_stdp_dual import STDPDualStrategy

OSCILLATORY_INDICES = {4, 11, 12, 13, 15}

# The population of every published run: the prototype's aggregation variant read population_size
# (default 150) and ignored the neat.pop_size this runner passed, so the pop_size argument never
# took effect. The EMR version runs 150 and ignores the argument the same way.
POPULATION = 150

STRATEGY_MAP = {
    'circadian_rhythm_dual': CircadianRhythmDualStrategy,
    'baseline_dual': BaselineDualStrategy,
    'stdp_dual': STDPDualStrategy,
}


def run_single_trial(
    strategy_name: str,
    seed: int,
    pop_size: int,
    max_depth: int = 4,
    max_gens: int = 100,
    target_fitness: float = 0.95,
) -> Dict[str, Any]:
    """Run single Parity-4 trial with given strategy and population size."""
    start_time = time.time()

    strategy_cls = STRATEGY_MAP[strategy_name]
    strategy = strategy_cls()
    problem = ParityProblem(n_bits=4)

    n_inputs = problem.input_shape[0]
    n_outputs = problem.output_shape[0]

    input_coords = []
    for i in range(n_inputs):
        x = -1.0 + 2.0 * i / max(n_inputs - 1, 1) if n_inputs > 1 else 0.0
        input_coords.append((x, -1.0))

    output_coords = []
    for i in range(n_outputs):
        x = -1.0 + 2.0 * i / max(n_outputs - 1, 1) if n_outputs > 1 else 0.0
        output_coords.append((x, 1.0))

    # Initialize strategy
    initial_act_palette = [0, 1, 2, 3]
    initial_agg_palette = [0, 1]
    strategy_state = strategy.initialize({
        'initial_act_palette': initial_act_palette,
        'initial_agg_palette': initial_agg_palette,
    }, seed)

    current_act_palette = strategy.get_active_palette(strategy_state)

    algo_config = {
        'algorithm_params': {
            'emrhyperneat': {
                'emr_hyperneat': {
                    'initial_depth': 0,
                    'max_depth': max_depth,
                    'variance_threshold': 0.03,
                    **prototype_rule_and_split(),
                    'dynamic_functions': {
                        'mode': 'cppn_output',
                        'palette': current_act_palette,
                        'palette_evolution': {'enabled': False},
                    },
                    'aggregation': {
                        'mode': 'cppn_output',
                        'num_aggregations': 6,
                    },
                },
                'substrate': {
                    'input_coords': input_coords,
                    'output_coords': output_coords,
                },
                'neat': {
                    'pop_size': POPULATION,
                    'species_size': 10,
                },
                **prototype_selection(),
            }
        }
    }

    algo = EMRHyperNEAT()
    neat_config = algo.create_config(algo_config)
    state = algo.initialize(neat_config, problem, seed=seed)

    best_fitness = 0.0
    prev_best_fitness = 0.0
    solved_gen = None
    sin_discovered_gen = None

    for gen in range(max_gens):
        current_act_palette = strategy.get_active_palette(strategy_state)
        algo.df_palette = jnp.array(current_act_palette)

        state, metrics = algo.run_generation(state, problem)
        prev_best_fitness = best_fitness
        best_fitness = max(best_fitness, metrics.best_fitness)

        # Track sin discovery
        if sin_discovered_gen is None and 4 in current_act_palette:
            sin_discovered_gen = gen + 1

        strategy_state, strategy_metrics = strategy.post_generation_update(
            strategy_state, gen,
            metrics.best_fitness, prev_best_fitness,
            population_data={'fitnesses': [metrics.best_fitness]}
        )

        if metrics.best_fitness >= target_fitness and solved_gen is None:
            solved_gen = gen + 1

    final_palette = strategy.get_active_palette(strategy_state)
    final_agg_palette = strategy.get_active_agg_palette(strategy_state)
    osc_funcs = [idx for idx in final_palette if idx in OSCILLATORY_INDICES]

    elapsed = time.time() - start_time

    return {
        'strategy': strategy_name,
        'pop_size': pop_size,
        'population': POPULATION,
        'seed': seed,
        'solved': solved_gen is not None,
        'solved_gen': solved_gen,
        'best_fitness': float(best_fitness),
        'sin_discovered_gen': sin_discovered_gen,
        'sin_in_palette': 4 in final_palette,
        'has_oscillatory': len(osc_funcs) > 0,
        'oscillatory_functions': osc_funcs,
        'final_act_palette': list(final_palette),
        'final_agg_palette': list(final_agg_palette),
        'elapsed_seconds': elapsed,
    }


def _save_results(filepath: Path, strategy: str, pop_size: int, results: list):
    """Save results incrementally."""
    valid = [r for r in results if 'solved' in r]
    solved = sum(1 for r in valid if r['solved'])
    n = len(valid)
    output = {
        'strategy': strategy,
        'pop_size': pop_size,
        'population': POPULATION,
        'timestamp': datetime.now().isoformat(),
        'summary': {
            'n': n,
            'solved': solved,
            'solve_rate': solved / n if n > 0 else 0,
        },
        'results': results,
    }
    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2, default=str)


def main():
    parser = argparse.ArgumentParser(
        description='D1: Population Size Sensitivity for Bio-Inspired Strategies'
    )
    parser.add_argument('--strategy', type=str, required=True,
                        choices=list(STRATEGY_MAP.keys()),
                        help='Strategy to test')
    parser.add_argument('--pop_size', type=int, required=True,
                        choices=[200, 1000],
                        help='Population size (200 or 1000)')
    parser.add_argument('--seeds', type=int, default=30,
                        help='Number of seeds (default: 30)')
    parser.add_argument('--pilot', action='store_true',
                        help='Pilot test (N=3)')
    parser.add_argument('--max-gens', type=int, default=100,
                        help='Max generations (default: 100)')
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    output_dir = (project_root / 'papers' / 'emr-dynamic-functions-bio-inspired' / 'results'
                  / 'population_sensitivity_emr')
    os.makedirs(output_dir, exist_ok=True)

    result_file = output_dir / f'{args.strategy}_pop{args.pop_size}.json'

    if args.pilot:
        seeds = [42, 43, 44]
        print(f"PILOT MODE: {args.strategy}, pop={args.pop_size}, N=3")
    else:
        seeds = [42 + i for i in range(args.seeds)]

    # Resume support
    results = []
    existing_seeds = set()
    if result_file.exists():
        with open(result_file) as f:
            existing_data = json.load(f)
        results = existing_data.get('results', [])
        existing_seeds = {r['seed'] for r in results}
        remaining = [s for s in seeds if s not in existing_seeds]
        if not remaining:
            print(f"All {len(seeds)} seeds completed for {args.strategy} pop={args.pop_size}. Skipping.")
            return
        print(f"Resuming: {len(existing_seeds)} done, {len(remaining)} remaining")
        seeds = remaining
    else:
        print(f"Starting fresh: {args.strategy}, pop={args.pop_size}, N={len(seeds)}")

    print(f"\n{'='*60}")
    print(f"POPULATION SENSITIVITY: {args.strategy} pop={args.pop_size} "
          f"(a label: population {POPULATION})")
    print(f"Problem: Parity-4, depth=4, gens={args.max_gens}")
    print(f"Seeds: {len(seeds)} ({seeds[0]}-{seeds[-1]})")
    print(f"{'='*60}\n")

    start_time = time.time()

    for seed in seeds:
        print(f"  Seed {seed}: ", end='', flush=True)
        try:
            result = run_single_trial(
                strategy_name=args.strategy,
                seed=seed,
                pop_size=args.pop_size,
                max_depth=4,
                max_gens=args.max_gens,
            )
            results.append(result)

            status = f"gen {result['solved_gen']}" if result['solved'] else "FAIL"
            osc = "OSC" if result['has_oscillatory'] else "no-osc"
            print(f"{status} [{osc}] ({result['elapsed_seconds']:.1f}s)")

            # Incremental save
            _save_results(result_file, args.strategy, args.pop_size, results)

        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'strategy': args.strategy,
                'pop_size': args.pop_size,
                'seed': seed,
                'error': str(e),
            })

    # Summary
    valid = [r for r in results if 'solved' in r]
    n = len(valid)
    solved = sum(1 for r in valid if r['solved'])
    solved_gens = [r['solved_gen'] for r in valid if r['solved']]
    osc_count = sum(1 for r in valid if r.get('has_oscillatory', False))

    print(f"\n{'='*60}")
    print(f"SUMMARY: {args.strategy} pop={args.pop_size}")
    print(f"  Solve rate: {solved}/{n} ({solved/n*100:.1f}%)")
    if solved_gens:
        print(f"  Median gen: {np.median(solved_gens):.1f}")
        print(f"  Mean gen: {np.mean(solved_gens):.1f}")
        print(f"  Range: {min(solved_gens)}-{max(solved_gens)}")
    print(f"  Oscillatory presence: {osc_count}/{n} ({osc_count/n*100:.1f}%)")
    print(f"  Total runtime: {(time.time() - start_time)/60:.1f} min")
    print(f"  Results: {result_file}")


if __name__ == '__main__':
    main()
