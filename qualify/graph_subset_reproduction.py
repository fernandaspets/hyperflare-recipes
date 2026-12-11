"""Compare graph selectors in producer argv and a trusted `flare inspect --json` receipt.

Only checks selector replay, not graph contents, signature validity, or whole-package
identity. Generate the inspection with trusted publisher keys for the target deployment.
No producer command is executed. Exit 1 for a lost/changed selector, 2 for bad input.
"""

import argparse
import json
from pathlib import Path


def selectors(argv):
    if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
        raise ValueError('expected a nonempty JSON argv array')
    found = None
    for i, arg in enumerate(argv):
        flag, equal, value = arg.partition('=')
        if flag != '--graph-allow-list':
            continue
        if found is not None:
            raise ValueError('ambiguous repeated --graph-allow-list')
        if not equal:
            value = argv[i + 1] if i + 1 < len(argv) else ''
        found = [part.strip() for part in value.split(',')]
        if value.startswith('--') or not all(found) or len(found) != len(set(found)):
            raise ValueError('expected distinct nonempty graph selectors')
    return found


def compare(argv, inspection):
    producer = selectors(argv)
    if producer is None:
        raise ValueError('producer did not request a graph subset')
    if inspection['core']['signatures_verified'] is not True:
        raise ValueError('inspection does not report verified signatures')
    prep = inspection['preparation']
    args = prep['reproduction_args']
    replay = selectors(args)
    target = f"{prep['checkpoint_repository']}@{prep['checkpoint_revision']}"
    if (prep['local_checkpoint'] or not prep['checkpoint_revision'] or target not in argv
            or args[:3] != ['ignition', 'export', target]):
        raise ValueError('expected the same revision-pinned checkpoint in both commands')
    # Preparation matches any pattern; selector ordering is not semantic.
    status = 'missing' if replay is None else 'match' if set(producer) == set(replay) else 'different'
    return {'checkpoint': target, 'producer_selectors': producer, 'reproduction_selectors': replay,
            'selector_replay': status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('producer_argv', type=Path, help='JSON array, not a shell command string')
    parser.add_argument('inspection', type=Path, help='selected deployment inspection JSON')
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.producer_argv.read_text()), json.loads(args.inspection.read_text()))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result['selector_replay'] == 'match' else 1


if __name__ == '__main__':
    raise SystemExit(main())
