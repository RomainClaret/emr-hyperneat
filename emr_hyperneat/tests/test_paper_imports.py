"""Every paper script imports as `python <script>` would load it, without doing its work.

Two scripts of papers/emr-neuromodulation failed at import in 0.1.0: benchmark_seed_upgrade.py
imported the runner from its research-repository path, and probe_emr_config.py looked for it in its
own folder. For each paper, one subprocess from the paper's folder loads every script of its
scripts/ tree (the palette strategy modules aside, which the runners import) under a name other than
__main__, with the script's own folder first on the module path, as `python script.py` puts it
there. A script that does its work at module level is only compiled, and a script may exit when the
results it reads are missing. Between scripts the modules loaded from the paper folder are dropped,
so one script's local helper cannot stand in for another's.

The scripts that build EMR also pin the selection draw their published runs had: from 0.5.0 EMR's
default `neat_selection.member_parents_only` is True, and each of them sets False, literally or
through its paper's emr_settings.prototype_selection(), as they pin `variance_rule: legacy`.
probe_emr_config.py, which runs one generation as a wiring check and records nothing, does not.
"""

import ast
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]

# Scripts with no __main__ guard, which run their analysis when loaded
COMPILE_ONLY = {
    'emr-dynamic-functions-bio-inspired': {
        'scripts/analysis/analysis_timescale_correlation.py',
        'scripts/analysis/verify_paper_numbers.py',
        'scripts/figures/generate_fig7_discovery_timing.py',
    },
}

DRIVER = r'''
import json
import os
import py_compile
import runpy
import sys
import warnings

warnings.simplefilter('ignore')
import jax, numpy, emr_hyperneat, tensorneat  # noqa: E401,F401  (kept loaded across scripts)
paper = os.getcwd()
scripts, compile_only = json.loads(sys.argv[1]), set(json.loads(sys.argv[2]))
base_path = list(sys.path)
found = {}
for rel in scripts:
    path = os.path.join(paper, rel)
    if rel in compile_only:
        py_compile.compile(path, doraise=True)
        found[rel] = 'compiled'
        continue
    sys.path[:] = [os.path.dirname(path)] + base_path
    try:
        runpy.run_path(path, run_name='__paper_import_check__')
        found[rel] = 'loaded'
    except SystemExit:
        found[rel] = 'exited'
    except BaseException as error:
        found[rel] = 'ERROR ' + type(error).__name__ + ': ' + str(error)[:400]
    for name, module in list(sys.modules.items()):
        if (getattr(module, '__file__', None) or '').startswith(paper + os.sep):
            del sys.modules[name]
print('IMPORTS', json.dumps(found))
'''


def _scripts(paper):
    folder = REPO / 'papers' / paper
    return sorted(str(p.relative_to(folder)) for p in folder.glob('scripts/**/*.py')
                  if '__pycache__' not in p.parts and 'palette_strategies' not in p.parts)


PAPERS = (sorted(p.name for p in (REPO / 'papers').iterdir() if (p / 'scripts').is_dir())
          if (REPO / 'papers').is_dir() else [])


@pytest.mark.skipif(not PAPERS, reason="needs the repository checkout")
@pytest.mark.parametrize('paper', PAPERS or ['none'])
def test_every_script_imports(paper):
    """No script of the paper fails at import (an exit for missing results is allowed)."""
    scripts = _scripts(paper)
    assert scripts
    env = {key: value for key, value in os.environ.items()
           if key not in ('JAX_PLATFORM_NAME', 'JAX_BACKEND_TARGET', 'PYTHONPATH')}
    env.update(JAX_PLATFORMS='cpu', MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    compile_only = sorted(COMPILE_ONLY.get(paper, ()))
    result = subprocess.run(
        [sys.executable, '-c', DRIVER, json.dumps(scripts), json.dumps(compile_only)],
        cwd=REPO / 'papers' / paper, env=env, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-4000:]
    line = [row for row in result.stdout.splitlines() if row.startswith('IMPORTS ')][-1]
    found = json.loads(line[len('IMPORTS '):])
    failed = {script: outcome for script, outcome in found.items() if outcome.startswith('ERROR')}
    assert not failed, json.dumps(failed, indent=1)
    assert set(found) == set(scripts)


# A paper script builds EMR when it writes a configuration or calls the engine
BUILDS_EMR = re.compile(r"""['"]algorithm_params['"]|create_config\(|EMRHyperNEAT\(""")
EMR_BUILDERS = 23
UNPINNED = {'emr-neuromodulation/scripts/analysis/probe_emr_config.py'}
PUBLISHED_SELECTION = {'neat_selection': {'member_parents_only': False}}


def _emr_builders():
    """The paper scripts that build EMR, relative to papers/."""
    folder = REPO / 'papers'
    return sorted(str(p.relative_to(folder)) for p in folder.glob('*/scripts/**/*.py')
                  if '__pycache__' not in p.parts and BUILDS_EMR.search(p.read_text()))


def _emrhyperneat_blocks(tree):
    """The values of every 'emrhyperneat' key in the script's dict literals."""
    return [value for node in ast.walk(tree) if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == 'emrhyperneat']


def _ends_false(selection):
    """Whether a neat_selection dict literal's last word on member_parents_only is the literal
    False: the last such entry, with no ** spread after it that could set it again."""
    result = False
    for key, value in zip(selection.keys, selection.values):
        if key is None:
            result = False
        elif isinstance(key, ast.Constant) and key.value == 'member_parents_only':
            result = isinstance(value, ast.Constant) and value.value is False
    return result


def _pins_false(block):
    """Whether an 'emrhyperneat' block ends with member_parents_only False. In a dict literal the
    last entry wins, so the entries are read in order: a spread of prototype_selection() sets the
    pin, a neat_selection literal sets what it ends with, and any other spread clears it."""
    pinned = False
    for key, value in zip(block.keys, block.values):
        if key is None:
            pinned = (isinstance(value, ast.Call) and not value.args and not value.keywords
                      and getattr(value.func, 'id', None) == 'prototype_selection')
        elif isinstance(key, ast.Constant) and key.value == 'neat_selection':
            pinned = isinstance(value, ast.Dict) and _ends_false(value)
    return pinned


@pytest.mark.skipif(not PAPERS, reason="needs the repository checkout")
def test_every_emr_script_pins_the_published_selection_draw():
    """Every paper script that builds EMR pins member_parents_only False in each of its emrhyperneat
    blocks, probe_emr_config.py aside. The count makes a scan that finds no script fail."""
    builders = _emr_builders()
    assert len(builders) == EMR_BUILDERS, builders
    assert UNPINNED <= set(builders)
    unpinned = {}
    for rel in sorted(set(builders) - UNPINNED):
        source = (REPO / 'papers' / rel).read_text()
        blocks = _emrhyperneat_blocks(ast.parse(source))
        if not blocks or not all(isinstance(b, ast.Dict) and _pins_false(b) for b in blocks):
            unpinned[rel] = 'an emrhyperneat block without the pin'
        elif ('prototype_selection()' in source and not re.search(
                r'^from emr_settings import .*\bprototype_selection\b', source, re.M)):
            unpinned[rel] = 'prototype_selection() not imported from emr_settings'
    assert not unpinned, json.dumps(unpinned, indent=1)


@pytest.mark.skipif(not PAPERS, reason="needs the repository checkout")
def test_the_settings_helpers_give_the_published_selection_draw():
    """Each paper's emr_settings.py gives the pin while its switch is on, as committed, and nothing
    once it is off. Every emr_settings.py under a paper's scripts/ counts, so a fourth one beside a
    script that imports it fails the count."""
    paths = sorted(p for p in (REPO / 'papers').glob('*/scripts/**/emr_settings.py')
                   if '__pycache__' not in p.parts)
    assert len(paths) == 3, paths
    for path in paths:
        spec = importlib.util.spec_from_file_location(f'emr_settings_of_{path.parts[-4]}', path)
        settings = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(settings)
        assert settings.USE_PROTOTYPE_RULE_AND_SPLIT is True, path
        assert settings.prototype_selection() == PUBLISHED_SELECTION, path
        settings.USE_PROTOTYPE_RULE_AND_SPLIT = False
        assert settings.prototype_selection() == {}, path
