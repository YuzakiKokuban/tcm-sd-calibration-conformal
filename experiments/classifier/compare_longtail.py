"""Aggregate-only paired comparison of the completed long-tail development runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from tcm_sd_lab.training.full_support import atomic_json, file_hash, read_json


def validate_pair(control, weighted, control_init, weighted_init, control_runtime, weighted_runtime):
    if control['policy'] != 'cross_entropy' or weighted['policy'] != 'capped_inverse_sqrt':
        raise ValueError('Unexpected paired training objectives')
    for key in ('train_counts', 'labels', 'encoded_order_sha256'):
        if control[key] != weighted[key]:
            raise ValueError(f'Paired objective mismatch: {key}')
    if control_init != weighted_init or control_runtime != weighted_runtime:
        raise ValueError('Paired initialization or runtime mismatch')
    return {'n_classes': len(control['labels']), 'train_counts': control['train_counts'],
            'encoded_order_sha256': control['encoded_order_sha256']}


def stratum_differences(control, weighted):
    left = control['frequency_strata']
    right = weighted['frequency_strata']
    if len(left) != len(right) or any(a['name'] != b['name'] or a['n'] != b['n'] for a, b in zip(left, right)):
        raise ValueError('Frequency strata are not aligned')
    result = []
    for a, b in zip(left, right):
        result.append({'name': a['name'], 'n': a['n'], 'control_accuracy': a['accuracy'],
                       'weighted_accuracy': b['accuracy'],
                       'accuracy_difference': None if a['accuracy'] is None or b['accuracy'] is None else b['accuracy'] - a['accuracy']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bootstrap-repetitions', type=int, default=2000)
    args = parser.parse_args()
    pair = args.experiment_dir.resolve()
    out = (args.output or ROOT / 'data/private/error-analysis' / ('longtail-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))).resolve()
    if not out.is_relative_to((ROOT / 'data/private/error-analysis').resolve()):
        raise ValueError('Use a private error-analysis directory')
    out.mkdir(parents=True, exist_ok=False)

    import numpy as np
    from tcm_sd_lab.data.classification import load_development, development_group_map, prediction_identity
    from tcm_sd_lab.evaluation.metrics import error_analysis, calibration_metrics
    from tcm_sd_lab.models.decisions import DecisionPipeline
    from tcm_sd_lab.statistics.inference import paired_model_comparison
    from tcm_sd_lab.uncertainty.selective import risk_coverage

    manifest = read_json(pair / 'experiment.json')
    assert manifest['official_test_read'] is False
    for relative, digest in manifest['source_sha256'].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f'Training source changed: {relative}')
    control_run = pair / 'control'
    weighted_run = pair / 'weighted'
    objectives = [read_json(pair / arm / 'training_objective.json') for arm in ('control', 'weighted')]
    pair_info = validate_pair(*objectives,
        read_json(control_run / 'initialization.json'), read_json(weighted_run / 'initialization.json'),
        read_json(control_run / 'runtime_acceleration.json'), read_json(weighted_run / 'runtime_acceleration.json'))
    cfg = read_json(control_run / 'config.json')
    data = cfg['data']
    source = ROOT / Path(data['split_plan']).parent
    archive = source / 'TCM_SD_train_dev.zip'
    if file_hash(archive) != data['archive_sha256'] or file_hash(ROOT / data['split_plan']) != data['split_plan_sha256']:
        raise ValueError('Frozen data version mismatch')
    limits = {role: cfg['role_limits'][role] for role in ('train', 'validation')}
    rows, labels = load_development(archive, ROOT / data['split_plan'], data['split_plan_sha256'], limits, cfg['seed'])
    if list(labels) != objectives[0]['labels']:
        raise ValueError('Label coordinate mismatch')
    identity = prediction_identity(rows['validation'])
    if read_json(control_run / 'prediction_identity.json') != identity or read_json(weighted_run / 'prediction_identity.json') != identity:
        raise ValueError('Prediction row identity mismatch')
    y = np.asarray([row['label'] for row in rows['validation']], dtype=np.int64)
    group_map = development_group_map(archive)
    groups = np.asarray([group_map[(row['source_member'], row['source_line'])] for row in rows['validation']])
    train_counts = np.bincount([row['label'] for row in rows['train']], minlength=len(labels))
    saved = {}
    decisions = {}
    for arm, run in (('control', control_run), ('weighted', weighted_run)):
        progress = read_json(run / 'progress.json')
        if progress['status'] != 'completed' or progress['global_step'] != 12948:
            raise ValueError(f'{arm} is not a completed full-budget run')
        with np.load(run / 'validation_predictions.npz') as pred:
            saved[arm] = {key: pred[key] for key in pred.files}
        decisions[arm] = DecisionPipeline.from_dict(read_json(run / 'bundle/postprocessors.json'))
        if decisions[arm].labels != tuple(labels):
            raise ValueError(f'{arm} label coordinate mismatch')
        replay = decisions[arm].predict(saved[arm]['class_scores'])
        for key, saved_key in (('probabilities', 'probabilities'), ('order', 'class_order'), ('member', 'prediction_sets')):
            np.testing.assert_array_equal(replay[key], saved[arm][saved_key])
    comparison = paired_model_comparison(y, saved['weighted']['class_scores'], saved['weighted']['probabilities'],
        saved['control']['class_scores'], saved['control']['probabilities'], groups,
        repetitions=args.bootstrap_repetitions, seed=2026, level=.95)
    errors = {}
    reliability = {}
    for arm in ('control', 'weighted'):
        scores = saved[arm]['class_scores']
        probs = saved[arm]['probabilities']
        pred = saved[arm]['class_order'][:, 0]
        member = saved[arm]['prediction_sets']
        errors[arm] = error_analysis(y, pred, train_counts, labels, bins=(20, 100, 500))
        reliability[arm] = {
            'calibrated': calibration_metrics(probs, y),
            'risk_coverage': risk_coverage((pred == y).astype(int), probs.max(axis=1)),
            'conformal': {'coverage': float(member[np.arange(len(y)), y].mean()),
                          'mean_set_size': float(member.sum(axis=1).mean()),
                          'singleton_rate': float((member.sum(axis=1) == 1).mean()),
                          'empty_set_rate': float((member.sum(axis=1) == 0).mean()),
                          'needs_review_rate': float((member.sum(axis=1) != 1).mean()),
                          'alpha': decisions[arm].conformal.alpha},
            'temperature': decisions[arm].scaler.temperature,
        }
    result = {
        'schema_version': 1,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'evaluation_role': 'model_selection_validation_not_test',
        'official_test_read': False,
        'n': len(y),
        'n_groups': int(len(np.unique(groups))),
        'arms': {'control': 'cross_entropy', 'weighted': 'capped_inverse_sqrt'},
        'difference_direction': 'weighted minus control; positive accuracy/Macro-F1 favors weighted; positive NLL favors control',
        'pair_info': pair_info,
        'paired_bootstrap': comparison,
        'classification': {arm: read_json(pair / arm / 'final_development_metrics.json')['classification'] for arm in ('control', 'weighted')},
        'reliability': reliability,
        'error_analysis': errors,
        'frequency_strata_comparison': stratum_differences(errors['control'], errors['weighted']),
        'caveats': ['Validation was used for checkpoint selection and comparison; this is not independent Test evidence.',
                    'Frequency-stratum differences are numerical subgroup summaries without stratum-specific uncertainty intervals.',
                    'One paired training run does not estimate retraining variability or establish clinical validity.'],
    }
    atomic_json(out / 'metrics.json', result)
    hashes = {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob('*') if p.is_file() and p.name != 'artifacts_sha256.json'}
    atomic_json(out / 'artifacts_sha256.json', hashes)
    print('Complete:', out, flush=True)
    print(json.dumps({'paired_bootstrap': comparison, 'frequency_strata_comparison': result['frequency_strata_comparison']}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
