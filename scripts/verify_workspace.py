"""Verify copied assets, the reference submission, environment, and saved OOF without training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inside_root(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Manifest path is outside the workspace')
    return path


def verify_files(full: bool) -> dict:
    manifest = json.loads((ROOT / 'provenance/copied_files.json').read_text(encoding='utf-8'))
    selected = manifest['files']
    if not full:
        selected = {name: record for name, record in selected.items()
                    if name.startswith(('input/', 'baseline/')) or name == 'requirements.txt'}
    total_bytes = 0
    for index, (name, record) in enumerate(selected.items(), 1):
        path = inside_root(name)
        if not path.is_file() or path.stat().st_size != record['bytes']:
            raise ValueError(f'Missing file or size mismatch: {name}')
        if sha256(path) != record['sha256']:
            raise ValueError(f'Hash mismatch: {name}')
        total_bytes += record['bytes']
        if index % 1000 == 0:
            print(f'Checked {index}/{len(selected)} files', file=sys.stderr, flush=True)
    return {'files_checked': len(selected), 'bytes_checked': total_bytes, 'full': full}


def verify_inputs() -> dict:
    recipe = json.loads((ROOT / 'baseline/recipe.json').read_text(encoding='utf-8'))
    input_hashes = recipe['input_hashes']
    total_bytes = 0
    for name, expected in input_hashes.items():
        path = inside_root(f'input/{name}')
        if not path.is_file():
            raise ValueError(f'Missing competition input: input/{name}')
        if sha256(path) != expected:
            raise ValueError(f'Input hash mismatch: input/{name}')
        total_bytes += path.stat().st_size
    return {'files_checked': len(input_hashes), 'bytes_checked': total_bytes}


def verify_environment() -> dict:
    config = json.loads((ROOT / 'configs/workspace.json').read_text(encoding='utf-8'))
    actual = {name: importlib.metadata.version(name) for name in config['environment']['packages']}
    if actual != config['environment']['packages']:
        raise ValueError(f'Core environment mismatch: {actual}')
    if platform.python_version() != config['environment']['python']:
        raise ValueError('Python version differs from the reference environment')
    return {'python': platform.python_version(), 'executable': sys.executable, 'packages': actual}


def verify_submission() -> dict:
    with (ROOT / 'input/sample_submission.csv').open(encoding='utf-8-sig', newline='') as stream:
        expected_ids = [row['SK_ID_CURR'] for row in csv.DictReader(stream)]
    with (ROOT / 'baseline/submission.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['SK_ID_CURR', 'TARGET']:
            raise ValueError('Submission columns differ')
        rows = list(reader)
    if [row['SK_ID_CURR'] for row in rows] != expected_ids:
        raise ValueError('Submission identifiers or order differ')
    if len(rows) != 61500 or len(set(expected_ids)) != len(expected_ids):
        raise ValueError('Unexpected row count or duplicate identifiers')
    if not all(0 <= float(row['TARGET']) <= 1 for row in rows):
        raise ValueError('Submission contains invalid probabilities')
    return {'rows': len(rows), 'identifier_order_verified': True,
            'sha256': sha256(ROOT / 'baseline/submission.csv')}


def verify_oof() -> dict:
    from zipfile import ZipFile
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    train = pd.read_csv(ROOT / 'input/train.csv', usecols=['SK_ID_CURR', 'TARGET'])
    target = train.TARGET.to_numpy()
    config = json.loads((ROOT / 'configs/workspace.json').read_text(encoding='utf-8'))
    results = {}
    for seed_text, expected in config['reference_oof_auc'].items():
        seed = int(seed_text)
        path = ROOT / f'baseline/oof/reference_oof_seed{seed}.npz'
        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 40_000_000:
                raise ValueError('OOF archive exceeds expected size')
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved['ids'], train.SK_ID_CURR) or not np.array_equal(saved['target'], target):
                raise ValueError(f'OOF identifiers or targets differ for seed {seed}')
            folds = StratifiedKFold(5, shuffle=True, random_state=seed)
            for number, (_, valid) in enumerate(folds.split(train, target), 1):
                if not np.array_equal(np.flatnonzero(saved['fold'] == number), valid):
                    raise ValueError(f'OOF fold assignment differs for seed {seed}')
            prediction = saved['reference']
            if not np.isfinite(prediction).all() or not ((prediction >= 0) & (prediction <= 1)).all():
                raise ValueError('Invalid OOF probabilities')
            auc = float(roc_auc_score(target, prediction))
            if abs(auc - expected) > 1e-9:
                raise ValueError(f'OOF AUC differs for seed {seed}')
            results[seed_text] = {'roc_auc': auc,
                                  'average_precision': float(average_precision_score(target, prediction)),
                                  'log_loss': float(log_loss(target, prediction)),
                                  'brier': float(brier_score_loss(target, prediction))}
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--full', action='store_true', help='Hash all recorded local assets')
    scope.add_argument('--inputs-only', action='store_true',
                       help='Check the competition CSV files and pinned environment after a Git checkout')
    parser.add_argument('--oof', action='store_true', help='Recalculate saved reference OOF metrics without training')
    parser.add_argument('--report', help='Write a JSON report to a new path inside this workspace')
    args = parser.parse_args()
    if args.inputs_only and args.oof:
        parser.error('--oof needs reference artifacts and cannot be used with --inputs-only')
    try:
        if args.inputs_only:
            report = {'files': verify_inputs(), 'environment': verify_environment()}
        else:
            report = {'files': verify_files(args.full), 'environment': verify_environment(),
                      'submission': verify_submission()}
            if args.oof:
                report['oof'] = verify_oof()
        report.update(passed=True, training_executed=False)
        rendered = json.dumps(report, indent=2)
        if args.report:
            destination = inside_root(args.report)
            if destination.parent.name not in {'provenance', 'analysis', 'runs'}:
                raise ValueError('Choose a report directly under provenance, analysis, or runs')
            with destination.open('x', encoding='utf-8') as stream:
                stream.write(rendered + '\n')
        print(rendered)
        return 0
    except (OSError, ValueError, KeyError, importlib.metadata.PackageNotFoundError) as error:
        print(f'Verification failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
