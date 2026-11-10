"""Export all 89 task build states without promoting unverified templates."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path(__file__).parent / 'runs/all-templates')
    args = parser.parse_args()
    source = Path(__file__).parent / 'runs/qwen35-tb2'
    bases = json.loads((source / 'required_bases.json').read_text())
    resources = json.loads((source / 'templates.json').read_text())
    inventory = {}
    for base, names in bases.items():
        for name in names:
            path = args.run / 'tasks' / f'{name}.json'
            report = json.loads(path.read_text()) if path.exists() else {}
            state = report.get('status', 'pending' if base == 'ubuntu:24.04' else 'blocked_missing_base')
            inventory[name] = {
                'original_base': base,
                'docker_image': resources[name]['docker_image'],
                'status': state,
                'template': report.get('template_id'),
                'alias': report.get('alias'),
                'build_id': report.get('build_id'),
                'validation_status': report.get('validation_status', 'not validated'),
                'error': report.get('error'),
                'report': str(path.resolve()) if path.exists() else None,
            }
    args.run.mkdir(parents=True, exist_ok=True)
    target = args.run / 'inventory.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(inventory, indent=2) + '\n')
    temporary.replace(target)
    print(json.dumps({'tasks': len(inventory), 'counts': dict(Counter(x['status'] for x in inventory.values())),
                      'inventory': str(target.resolve())}, indent=2))


if __name__ == '__main__':
    main()
