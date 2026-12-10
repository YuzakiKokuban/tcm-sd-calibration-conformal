"""Route TriCM-DF diagnosis strings for review without assigning new gold labels."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from tcm_sd_lab.data.tricm import exact_reference
from tcm_sd_lab.models.decisions import label_hash
from tcm_sd_lab.training.full_support import atomic_json, file_hash, read_json


def route_diagnosis(diagnosis, labels):
    value = ''.join(unicodedata.normalize('NFKC', diagnosis).split())
    parts = [p for p in re.split(r'[,;、。:()\[\]【】|/]+', value) if p]
    known = set(labels)
    stems = defaultdict(list)
    for label in labels:
        stems[label.removesuffix('证')].append(label)
    exact = sorted(set(parts) & known)
    variants = sorted({p for p in parts if p in stems and p not in known})
    unmapped = sorted({p for p in parts if re.fullmatch(r'[\u4e00-\u9fff]{2,24}(?:证|型)', p) and p not in known})
    if exact_reference(diagnosis, labels):
        bucket = 'strict_single_current_label'
    elif len(exact) > 1:
        bucket = 'multiple_current_label_terms'
    elif exact and unmapped:
        bucket = 'current_label_plus_other_syndrome_or_disease_terms'
    elif exact:
        bucket = 'current_label_complex_diagnosis_structure'
    elif variants:
        bucket = 'possible_current_label_suffix_variant'
    elif unmapped:
        bucket = 'unmapped_syndrome_or_disease_terms'
    else:
        bucket = 'unresolved_diagnosis_structure'
    return {'bucket': bucket, 'exact_current_terms': exact,
            'suffix_mapping_candidates': [{'source_term': p, 'possible_labels': stems[p], 'approved': False} for p in variants],
            'unmapped_terms_not_confirmed_new_classes': unmapped,
            'is_gold_label_mapping': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--screening', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    args = parser.parse_args()
    source, screening = args.source.resolve(), args.screening.resolve()
    if not source.is_relative_to(ROOT / 'data/private/tricm-df') or not screening.is_relative_to(source):
        raise ValueError('Use private TriCM-DF source and screening directories')
    release = read_json(source / 'release_manifest.json')
    item = next(f for f in release['files'] if f['local_name'] == 'TriCMDF_Acupuncture_Experiential.csv')
    if file_hash(source / item['local_name']) != item['sha256']:
        raise ValueError('Original CSV integrity mismatch')
    hashes = read_json(screening / 'artifacts_sha256.json')
    for relative, digest in hashes.items():
        path = (screening / relative).resolve()
        if path.parent != screening or file_hash(path) != digest:
            raise ValueError('Screening artifact mismatch')
    labels_data = read_json(args.labels)
    labels = labels_data['labels']
    if label_hash(labels) != labels_data['label_sha256']:
        raise ValueError('Invalid label coordinates')
    decisions = [json.loads(line) for line in (screening / 'decisions.jsonl').read_text(encoding='utf-8').splitlines()]
    with (source / item['local_name']).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(decisions):
        raise ValueError('Source and screening row counts differ')
    output = source / ('label-review-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
    output.mkdir(exist_ok=False)
    counts, retained, flagged = Counter(), Counter(), Counter()
    terms = defaultdict(lambda: {'record_count': 0, 'records_with_other_flags': 0, 'possible_labels': set()})
    with (output / 'record_routes.jsonl').open('x', encoding='utf-8') as stream:
        for i, (row, decision) in enumerate(zip(rows, decisions), 1):
            if decision['source_record_number'] != i or decision['source_revision'] != release['revision']:
                raise ValueError('Screening record identity mismatch')
            route = route_diagnosis(row['tcm_diagnosis'], labels)
            bucket = route['bucket']
            counts[bucket] += 1
            if decision['status'] == 'candidate_pending_review':
                retained[bucket] += 1
            flags = [r for r in decision['reasons'] if r != 'no_unambiguous_exact_single_reference']
            if flags:
                flagged[bucket] += 1
            for mapping in route['suffix_mapping_candidates']:
                key = ('suffix_variant', mapping['source_term'])
                terms[key]['record_count'] += 1
                terms[key]['records_with_other_flags'] += bool(flags)
                terms[key]['possible_labels'].update(mapping['possible_labels'])
            for term in route['unmapped_terms_not_confirmed_new_classes']:
                key = ('unmapped_term', term)
                terms[key]['record_count'] += 1
                terms[key]['records_with_other_flags'] += bool(flags)
            stream.write(json.dumps({'source_record_number': i, 'source_revision': release['revision'],
                **route, 'existing_status': decision['status'], 'other_screening_flags': flags,
                'review_status': 'pending', 'training_admission_changed': False}, ensure_ascii=False) + '\n')
    with (output / 'term_review.jsonl').open('x', encoding='utf-8') as stream:
        for (kind, term), item_stats in sorted(terms.items(), key=lambda x: (-x[1]['record_count'], x[0])):
            stream.write(json.dumps({'kind': kind, 'term': term,
                **{k: v for k, v in item_stats.items() if k != 'possible_labels'},
                'possible_labels': sorted(item_stats['possible_labels']),
                'approved_label': None, 'review_status': 'pending'}, ensure_ascii=False) + '\n')
    summary = {'source_revision': release['revision'], 'source_csv_sha256': item['sha256'],
        'label_sha256': labels_data['label_sha256'], 'source_records': len(rows),
        'diagnosis_string_buckets_not_clinical_categories': dict(counts),
        'existing_candidates_by_bucket': dict(retained), 'other_risk_flagged_rows_by_bucket': dict(flagged),
        'term_review_entries': len(terms),
        'training_started': False, 'original_data_modified': False,
        'label_expansion_performed': False, 'gold_labels_modified': False,
        'notes': ['Each record is retained by source pointer, including ambiguous and risk-flagged records.',
                  'Terms ending in 证 may be disease names; unmatched terms are not automatically new syndromes.',
                  'Suffix matches are proposals for review, not approved clinical equivalence.',
                  'Input risk flags require separate review; resolving labels does not clear leakage or privacy flags.'],
        'source_code_sha256': {'experiments/classifier/review_tricm_labels.py': file_hash(Path(__file__)),
                              'src/tcm_sd_lab/data/tricm.py': file_hash(ROOT / 'src/tcm_sd_lab/data/tricm.py')},
        'screening_artifacts_sha256': file_hash(screening / 'artifacts_sha256.json')}
    atomic_json(output / 'summary.json', summary)
    atomic_json(output / 'artifacts_sha256.json', {p.name: file_hash(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Output:', output, flush=True)


if __name__ == '__main__':
    main()
