"""Prepare private TriCM-DF candidates without changing frozen roles or starting training."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from tcm_sd_lab.data.classification import encode_input, format_input
from tcm_sd_lab.data.tricm import candidate_record, duplicate_exclusions, history_flags, near_matches, normalized_text, reviewed_label
from tcm_sd_lab.models.decisions import label_hash
from tcm_sd_lab.training.full_support import atomic_json, file_hash, read_json


def prepare(source, reference, output, synonym_map=None, root=ROOT):
    source, reference, output, root = map(lambda p: Path(p).resolve(), (source, reference, output, root))
    if not output.is_relative_to((root / 'data/private/tricm-df').resolve()):
        raise ValueError('Candidate outputs must remain in the private TriCM directory')
    release = read_json(source / 'release_manifest.json')
    if release['dataset'] != 'Shutcm-TCME/TriCMDF':
        raise ValueError('Unexpected source dataset')
    files = {item['local_name']: item for item in release['files']}
    csv_name = 'TriCMDF_Acupuncture_Experiential.csv'
    for name in (csv_name, 'source_readme.txt'):
        if file_hash(source / name) != files[name]['sha256']:
            raise ValueError('Source integrity mismatch')
    labels_data = read_json(reference / 'bundle/labels.json')
    labels = labels_data['labels']
    if len(labels) != 148 or label_hash(labels) != labels_data['label_sha256']:
        raise ValueError('Unexpected training label coordinates')
    cfg = read_json(reference / 'config.json')
    data = cfg['data']
    split = root / data['split_plan']
    archive = split.parent / 'TCM_SD_train_dev.zip'
    if file_hash(split) != data['split_plan_sha256'] or file_hash(archive) != data['archive_sha256']:
        raise ValueError('Frozen data integrity mismatch')
    frozen_manifest = read_json(split.parent / 'release_manifest.json')
    blind_name = 'test_no_answer.json'
    blind_meta = next(item for item in frozen_manifest['file_inventory'] if item['name'] == blind_name)
    blind = split.parent / blind_name
    if file_hash(blind) != blind_meta['sha256']:
        raise ValueError('Blind overlap index integrity mismatch')
    objective = read_json(reference / 'training_objective.json')
    if objective['labels'] != labels:
        raise ValueError('Training frequency coordinates mismatch')

    with (source / csv_name).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        expected = ['index', 'medical_history', 'tcm_diagnosis', 'acupoint_prescription', 'method', 'treatment_reasoning']
        if reader.fieldnames != expected:
            raise ValueError('Unexpected source columns')
        rows = list(reader)
    if not rows or any(set(row) != set(expected) or any(not isinstance(v, str) for v in row.values()) for row in rows):
        raise ValueError('Malformed source rows')
    if len({row['index'] for row in rows}) != len(rows):
        raise ValueError('Repeated source index')
    synonyms = {}
    synonym_path = None
    if synonym_map is not None:
        synonym_path = Path(synonym_map).resolve()
        synonyms = read_json(synonym_path)
        if not isinstance(synonyms, dict) or not synonyms:
            raise ValueError('Synonym map must be a non-empty JSON object')
        if any(not isinstance(k, str) or target not in labels for k, target in synonyms.items()):
            raise ValueError('Synonym map targets must be existing training labels')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'status.json', {'status': 'processing', 'training_started': False})
    reasons = [[] for _ in rows]
    mapped = [reviewed_label(row['tcm_diagnosis'], labels, [], synonyms) for row in rows]
    duplicates = duplicate_exclusions(rows)
    for i, row in enumerate(rows):
        flags = history_flags(row['medical_history'], labels)
        if mapped[i] is None:
            reasons[i].append('no_unambiguous_single_reference')
        reasons[i].extend(flags)
        if i in duplicates:
            reasons[i].append(duplicates[i])
    candidates = [i for i in range(len(rows)) if not reasons[i]]
    print('After label, leakage and exact-duplicate screening:', len(candidates), flush=True)
    reps = {}
    for i, row in enumerate(rows):
        reps.setdefault(normalized_text(row['medical_history']), i)
    representative_indices = list(reps.values())
    positions = {i: n for n, i in enumerate(representative_indices)}
    internal = near_matches([rows[i]['medical_history'] for i in candidates],
                            [rows[i]['medical_history'] for i in representative_indices],
                            threshold=.9, self_reference=[positions[i] for i in candidates])
    for n in internal:
        reasons[candidates[n]].append('possible_internal_near_duplicate')
    candidates = [i for i in candidates if not reasons[i]]
    print('After internal near-duplicate screening:', len(candidates), flush=True)

    role_map = {}
    for line in split.read_text(encoding='utf-8').splitlines():
        item = json.loads(line)
        role_map[(item['source_member'], item['source_line'])] = item['role']
    protected_texts, protected_roles = [], []
    protected_keys = set()
    def add_reference(row, role):
        for text in (row['description'], row['chief_complaint'] + row['description'] + row['detection']):
            key = (normalized_text(text), role)
            if key[0] and key not in protected_keys:
                protected_keys.add(key)
                protected_texts.append(text)
                protected_roles.append(role)
    with ZipFile(archive) as z:
        for member in ('train.json', 'dev.json'):
            with z.open(member) as stream:
                for number, line in enumerate(stream, 1):
                    add_reference(json.loads(line), role_map[(member, number)])
    with blind.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if {'norm_syndrome', 'syndrome'} & row.keys():
                raise ValueError('Blind overlap index must not contain reference labels')
            add_reference(row, 'test_blind_overlap_index_only')
    external = near_matches([rows[i]['medical_history'] for i in candidates], protected_texts, threshold=.8)
    overlap_roles = Counter()
    for n, hit in external.items():
        reasons[candidates[n]].append('possible_tcm_sd_overlap')
        overlap_roles[protected_roles[hit['reference_index']]] += 1
    candidates = [i for i in candidates if not reasons[i]]
    print('After existing-source overlap screening:', len(candidates), flush=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root / cfg['model_path'], local_files_only=True, trust_remote_code=False)
    accepted, token_counts, label_counts = [], [], Counter()
    for i in candidates:
        record = candidate_record(rows[i], mapped[i], labels, release['revision'], i + 1)
        encoded = encode_input(tokenizer, record['text'], 3072)
        if encoded['truncated']:
            reasons[i].append('would_truncate_at_3072')
            continue
        record['token_count'] = len(encoded['input_ids'])
        record['input_sha256'] = hashlib.sha256(record['text'].encode()).hexdigest()
        accepted.append((i, record))
        token_counts.append(record['token_count'])
        label_counts[record['syndrome_label']] += 1
    with (output / 'candidates.jsonl').open('x', encoding='utf-8') as stream:
        for _, record in accepted:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    accepted_indices = {i for i, _ in accepted}
    with (output / 'decisions.jsonl').open('x', encoding='utf-8') as stream:
        for i in range(len(rows)):
            stream.write(json.dumps({'source_record_number': i + 1,
                'status': 'candidate_pending_review' if i in accepted_indices else 'quarantined',
                'reasons': reasons[i], 'source_revision': release['revision']}, ensure_ascii=False) + '\n')
    old_counts = dict(zip(labels, objective['train_counts']))
    audit = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'candidates_prepared_not_admitted_to_training',
        'source_revision': release['revision'], 'source_csv_sha256': files[csv_name]['sha256'],
        'source_readme_sha256': files['source_readme.txt']['sha256'],
        'declared_license': release['declared_license'],
        'provenance': {'author_declares_expert_clinical_cases': True,
                       'dedicated_source_citation_column_available': False,
                       'independently_verified_non_synthetic': None,
                       'author_disclosed_llm_role': 'automated scoring',
                       'generation_or_rewriting_excluded_by_evidence': False},
        'training_started': False,
        'admission_blockers': ['Original clinical provenance / absence of generated or rewritten cases remains unverified.',
                               'Clinical label/time-boundary review and patient-level source linkage remain unresolved.'],
        'n_source': len(rows), 'n_candidates': len(accepted), 'n_quarantined': len(rows) - len(accepted),
        'quarantine_reason_counts_overlapping': dict(Counter(reason for row in reasons for reason in row)),
        'label_mapping': ('one unconflicted exact label, bare syndrome stem, '
                          'or approved synonym after disease context is removed; '
                          'no inference, multi-label flattening or new classes'),
        'synonym_map': {'path': str(synonym_path) if synonym_path else None,
                        'sha256': file_hash(synonym_path) if synonym_path else None,
                        'entries': len(synonyms)},
        'n_candidate_classes': len(label_counts),
        'candidate_label_counts': dict(sorted(label_counts.items())),
        'candidate_records_for_train_frequency_1_to_20': sum(n for label, n in label_counts.items() if old_counts[label] <= 20),
        'candidate_classes_with_train_frequency_1_to_20': sum(old_counts[label] <= 20 for label in label_counts),
        'input_mapping': {'medical_history': 'description; tongue/pulse retained verbatim here',
                          'chief_complaint': 'not separately available; empty',
                          'detection': 'not separately available; empty'},
        'excluded_input_columns': ['index', 'tcm_diagnosis', 'acupoint_prescription', 'method', 'treatment_reasoning'],
        'max_sequence_length': 3072, 'candidate_truncated': 0,
        'max_candidate_tokens': max(token_counts, default=0),
        'overlap_screen': {'method': 'nonnegative hashed character 3-5gram L2 cosine, 2**18 bins; no vocabulary fitted',
                           'internal_threshold': .9, 'external_threshold': .8,
                           'nearest_flagged_existing_roles': dict(overlap_roles),
                           'blind_test_used_only_for_overlap': True, 'test_labels_read': False,
                           'note': 'Approximate lexical screening; not proof of patient independence or semantic deduplication.'},
        'privacy': 'Local-only clinical content; automated flags do not certify de-identification.',
        'frozen_split_sha256': data['split_plan_sha256'],
        'blind_overlap_index_sha256': blind_meta['sha256'],
        'label_sha256': labels_data['label_sha256'],
        'reference_run': str(reference),
        'source_code_sha256': {path: file_hash(root / path) for path in (
            'src/tcm_sd_lab/data/tricm.py', 'src/tcm_sd_lab/data/classification.py',
            'experiments/classifier/prepare_tricm.py')},
    }
    if file_hash(split) != audit['frozen_split_sha256']:
        raise ValueError('Frozen split changed during preparation')
    atomic_json(output / 'audit.json', audit)
    atomic_json(output / 'status.json', {'status': audit['status'], 'training_started': False})
    atomic_json(output / 'artifacts_sha256.json', {p.name: file_hash(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps({k: audit[k] for k in ('status', 'n_source', 'n_candidates', 'n_quarantined',
          'n_candidate_classes', 'candidate_records_for_train_frequency_1_to_20', 'max_candidate_tokens')}, ensure_ascii=False), flush=True)
    print('Output:', output, flush=True)
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--synonym-map', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.reference_run, args.output, args.synonym_map)
