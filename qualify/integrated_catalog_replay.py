"""Replay pinned DeepSeek V4.1 recipe parsing and plan projection without a producer.

Run with the restored runtime and reconstructed recipe roots on PYTHONPATH and the
builder's evidence/run directory as the sole argument. Requires protobuf 7.36.2.
"""
from contextlib import redirect_stderr
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.cli import parse_args
from ignition.cli.config import Configuration
from ignition.cli.preparation import resolve_parameters
from ignition.parameters import ParameterScope, explicit_flags_from_args
from ignition.planning import Gpu, plan, parse_gpus
from ignition.preparation.rebuild_manifest import reproduction_arguments
from ignition.registry import resolve

RUNTIME = 'aef9a43090e9ebd3f18f03abcfae2d2d186d783a'
TREE = '0dc5b22c4c615e1102334fc59047bcba009c34c6'
TARGET = 'deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170'
FIFTEEN = ('init1,restore1,snapshot1,prefill128,prefill2048,terminal_prefill2048,speculative1x1,'
           'packed-proposal1x8-drafts7,packed-verify1x8-drafts7-tokens8,narrow-prefill128,'
           'narrow-prefill2048,narrow-terminal_prefill2048,narrow-speculative1x1,'
           'narrow-packed-proposal1x8-drafts7,narrow-packed-verify1x8-drafts7-tokens8')


def git(package, ref):
    base = Path(find_spec(package).origin).parent
    if subprocess.check_output(['git', '-C', base, 'status', '--porcelain'], text=True):
        raise ValueError(f'unclean {package} checkout')
    return subprocess.check_output(['git', '-C', base, 'rev-parse', ref], text=True).strip()


def main(run):
    pins = {'runtime': git('ignition', 'HEAD'), 'recipe_tree': git('hyperflare_recipes', 'HEAD^{tree}')}
    if (pins['runtime'], pins['recipe_tree']) != (RUNTIME, TREE):
        raise ValueError(f'unexpected sources: {pins}')
    run = run.resolve()
    os.chdir(run)
    raw_bytes = (run / 'argv.json').read_bytes()
    argv_hash = sha256(raw_bytes).hexdigest()
    config_hash = sha256((run / 'flare.toml').read_bytes()).hexdigest()
    if (argv_hash != '073c2555b57fa21cfc5658076d067687e61de6f8434aaee2fec3ae40ff5c0152'
            or config_hash != '6eb4a543ca5ead36e1212a440bb83c73ee50a909e3ab537c4ebd19baf648f4ab'):
        raise ValueError('expected the archived narrow direct process argv and configuration')
    raw = json.loads(raw_bytes)
    direct = raw[2:]
    if direct[:3] != ['debug-serve', '--direct', TARGET]:
        raise ValueError('expected recorded revision-pinned direct run')
    config = 'flare.toml'
    direct[direct.index('--config') + 1] = config
    no_filter = direct.copy()
    offset = no_filter.index('--graph-allow-list')
    del no_filter[offset:offset+2]
    proposal = ['export', TARGET, '--gpus', '0-3', '--max-concurrency', '64',
                '--prefill-chunk-size', '2048', '--dp-ep', '--dp-ep-narrow-lanes', '1',
                '--split-speculative', 'split', '--packed-grammar', '--config', config,
                '--graph-allow-list', FIFTEEN]
    with (run / 'server.log').open() as stream:
        reported = next(json.loads(line)['plan'] for line in stream if line.startswith('{"plan":'))
    devices = tuple(Gpu(**row, capability=(12, 0)) for row in reported['gpus'])
    config_obj = Configuration.load(Path(config))
    builder_catalog = json.loads((run.parent / 'overlay/g1-cli-probe.json').read_text())['catalog']
    records = {}
    for label, argv in [('direct', direct), ('direct_control', no_filter), ('subset_export', proposal)]:
        record = records[label] = {'argv': argv}
        errors = io.StringIO()
        try:
            with redirect_stderr(errors):
                args = parse_args(argv, recipes=(RECIPE,))
        except SystemExit as exc:
            record.update(parse_exit=exc.code, stderr=errors.getvalue(), plan=None, resolved_catalog=None)
            expected_error = f'ignition export: error: unrecognized arguments: --graph-allow-list {FIFTEEN}'
            if label != 'subset_export' or exc.code != 2 or expected_error not in record['stderr'].splitlines():
                raise ValueError(f'unexpected {label} parse result: {record}') from exc
            record['requested_names'] = FIFTEEN.split(',')
            continue
        if label == 'subset_export':
            raise RuntimeError('pinned export parser unexpectedly accepted the selector')
        model = resolve(args.model, recipes=(RECIPE,))
        params = resolve_parameters(model, args, config_obj)
        p = plan(RECIPE, model.checkpoint, devices, selected=parse_gpus(args.gpus), parameters=params,
                 reserve_bytes=config_obj.reserve_bytes, cache_states=args.prefix_cache_states,
                 explicit_flags=explicit_flags_from_args(args))
        p = replace(p, graph_allow_list=args.graph_allow_list, hub_cache=config_obj.directory('hub_cache'))
        projected = sorted((k, scope.value, v) for k, scope, v in p.parameters.manifest_parameters(p.parameter_context)
                           if scope != ParameterScope.NONE and v is not None)
        canonical = reproduction_arguments(model, p, prog='ignition')
        projection = json.dumps([projected, canonical], separators=(',', ':')).encode()
        record.update(parse_exit=0, plan_graph_allow_list=p.graph_allow_list,
                      parameter_inputs=projected, canonical_export_argv=canonical,
                      projection_sha256=sha256(projection).hexdigest())
        if label == 'direct':
            receipt_names = tuple(reported['graph_allow_list'])
            boot = json.loads((run / 'boot.json').read_text())
            accepted = sorted(builder_catalog['selected_fused_names'])
            if (p.graph_allow_list != receipt_names or sorted(receipt_names) != accepted
                    or len(accepted) != boot['graph_catalog'] or len(set(accepted)) != 10
                    or builder_catalog['unmatched'] or builder_catalog['split_proposal_or_verify_selected']):
                raise ValueError('direct plan differs from recorded catalog or pre-capture count')
            record.update(builder_selected_exact_names=accepted, builder_graph_catalog_line=boot['graph_catalog_line'])
    for key in ['parameter_inputs', 'canonical_export_argv']:
        if records['direct'][key] != records['direct_control'][key]:
            raise ValueError(f'direct selector affected {key}')
    return {'sources': pins, 'process_argv': raw, 'argv_sha256': argv_hash, 'config_sha256': config_hash,
            'gpu_inputs': reported['gpus'], 'assumed_capability': [12, 0], 'probes': records}


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(f'usage: {Path(sys.argv[0]).name} BUILDER_EVIDENCE_RUN_DIR')
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
