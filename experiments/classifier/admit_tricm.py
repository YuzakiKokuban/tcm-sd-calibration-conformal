"""Admit reviewed TriCM candidates as an exploratory supplemental training set.

The manifest is only written when the reviewed candidate audit is intact and
the caller explicitly accepts the author-declared, not independently verified
source provenance.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from tcm_sd_lab.data.supplemental import load_supplemental
from tcm_sd_lab.models.decisions import label_hash
from tcm_sd_lab.training.full_support import atomic_json, file_hash, read_json


def admit(prepared, reference, output, accept_source_uncertainty, root=ROOT):
    prepared, reference, output, root = map(
        lambda p: Path(p).resolve(), (prepared, reference, output, root))
    private_root = (root / 'data/private/tricm-df').resolve()
    if not output.is_relative_to(private_root):
        raise ValueError('Admission outputs must remain in the private TriCM directory')
    audit = read_json(prepared / 'audit.json')
    if audit['status'] != 'candidates_prepared_not_admitted_to_training':
        raise ValueError('Prepared audit is not in the expected review state')
    if audit['training_started'] is not False:
        raise ValueError('Prepared audit already reports training')
    if not accept_source_uncertainty:
        raise ValueError('Source uncertainty must be explicitly accepted')
    labels = read_json(reference / 'bundle/labels.json')
    if len(labels['labels']) != 148 or label_hash(labels['labels']) != audit['label_sha256']:
        raise ValueError('Label coordinates do not match the reviewed audit')
    candidates = prepared / 'candidates.jsonl'
    if file_hash(candidates) != audit_artifacts(prepared)['candidates.jsonl']:
        raise ValueError('Candidate file changed after review')

    rows = []
    for line in candidates.read_text(encoding='utf-8').splitlines():
        source = json.loads(line)
        if source['role'] != 'candidate_pending_review':
            raise ValueError('Unexpected candidate role')
        row = {
            'id': source['id'], 'role': 'train', 'label': source['label'],
            'syndrome_label': source['syndrome_label'],
            'source_dataset': source['source_dataset'],
            'source_revision': source['source_revision'],
            'source_record_number': source['source_record_number'],
            'chief_complaint': source['chief_complaint'],
            'description': source['description'], 'detection': source['detection'],
            'text': source['text'],
        }
        rows.append(row)
    if len(rows) != audit['n_candidates']:
        raise ValueError('Candidate count disagrees with the audit')

    output.mkdir(parents=True, exist_ok=False)
    data_file = 'supplemental_records.jsonl'
    payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode('utf-8')
    (output / data_file).write_bytes(payload)
    manifest = {
        'schema_version': 1,
        'status': 'admitted_for_exploratory_training',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'records': len(rows),
        'labels': labels['labels'],
        'label_sha256': labels['label_sha256'],
        'frozen_split_sha256': audit['frozen_split_sha256'],
        'data_file': data_file,
        'data_sha256': hashlib.sha256(payload).hexdigest(),
        'source_dataset': 'Shutcm-TCME/TriCMDF',
        'source_revision': audit['source_revision'],
        'source_csv_sha256': audit['source_csv_sha256'],
        'prepared_audit_sha256': file_hash(prepared / 'audit.json'),
        'candidate_file_sha256': audit_artifacts(prepared)['candidates.jsonl'],
        'synonym_map_sha256': audit['synonym_map']['sha256'],
        'label_mapping': audit['label_mapping'],
        'provenance_basis': 'author_declared_clinical_cases_not_independently_verified',
        'user_accepted_source_uncertainty': True,
        'author_disclosed_llm_role': audit['provenance']['author_disclosed_llm_role'],
        'provenance': audit['provenance'],
        'admission_notes': [
            'Exploratory supplementary training data only.',
            'Source provenance remains author-declared and is not independently verified.',
            'Clinical label equivalence and input time-boundary review remain the user responsibility.',
            'Do not describe these records as independent Test or clinical validation evidence.',
        ],
    }
    manifest_path = output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    spec = {'manifest': manifest_path.relative_to(root).as_posix(),
            'manifest_sha256': file_hash(manifest_path)}
    records, verified = load_supplemental(root, spec, manifest['frozen_split_sha256'])
    if verified != manifest or len(records) != len(rows):
        raise ValueError('Supplemental manifest failed independent loading')
    atomic_json(output / 'supplement_spec.json', spec)
    atomic_json(output / 'artifacts_sha256.json',
                {p.name: file_hash(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps({'status': manifest['status'], 'records': manifest['records'],
                      'manifest': str(manifest_path), 'spec': spec}, ensure_ascii=False, indent=2))
    return manifest, spec


def audit_artifacts(prepared):
    path = prepared / 'artifacts_sha256.json'
    if not path.exists():
        raise ValueError('Prepared artifact hash file is missing')
    return read_json(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--accept-source-uncertainty', action='store_true',
                        help='Confirm the author-declared provenance limitation')
    args = parser.parse_args()
    admit(args.prepared, args.reference_run, args.output, args.accept_source_uncertainty)
