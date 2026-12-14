import hashlib
import json
from pathlib import Path

from .classification import format_input
from .tricm import history_flags, normalized_text
from ..models.decisions import label_hash


def load_supplemental(root, spec, split_sha256):
    if spec is None:
        return [], None
    root = Path(root).resolve()
    path = (root / spec['manifest']).resolve()
    if not path.is_relative_to(root / 'data/private/tricm-df'):
        raise ValueError('Supplement must be stored in the private TriCM directory')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != spec['manifest_sha256']:
        raise ValueError('Supplement manifest integrity mismatch')
    manifest = json.loads(payload)
    if (manifest['schema_version'] != 1 or manifest['status'] != 'admitted_for_exploratory_training'
            or manifest['user_accepted_source_uncertainty'] is not True
            or manifest['provenance_basis'] != 'author_declared_clinical_cases_not_independently_verified'):
        raise ValueError('Supplement provenance or admission state is not accepted')
    if manifest['frozen_split_sha256'] != split_sha256:
        raise ValueError('Supplement was checked against a different frozen split')
    labels = manifest['labels']
    if len(labels) < 2 or len(set(labels)) != len(labels) or label_hash(labels) != manifest['label_sha256']:
        raise ValueError('Invalid supplement label coordinates')
    if type(manifest['records']) is not int or manifest['records'] < 1:
        raise ValueError('Supplement requires a positive record count')
    data_path = (path.parent / manifest['data_file']).resolve()
    if data_path.parent != path.parent:
        raise ValueError('Supplement data must be adjacent to its manifest')
    payload = data_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest['data_sha256']:
        raise ValueError('Supplement data integrity mismatch')
    records, ids, inputs, sources = [], set(), set(), set()
    for line in payload.splitlines():
        row = json.loads(line)
        label = row['label']
        source = row['source_record_number']
        if row['role'] != 'train' or type(label) is not int or not 0 <= label < len(labels):
            raise ValueError('Supplement must contain only valid training references')
        if row['syndrome_label'] != labels[label]:
            raise ValueError('Supplement label index and name disagree')
        if (row['source_dataset'] != manifest['source_dataset']
                or row['source_revision'] != manifest['source_revision']
                or type(source) is not int or source < 1):
            raise ValueError('Supplement source identity mismatch')
        text = format_input(row, ('chief_complaint', 'description', 'detection'))
        if text != row['text'] or history_flags(row['description'], labels):
            raise ValueError('Supplement input differs from reviewed input or contains risk markers')
        content_key = normalized_text(text)
        if row['id'] in ids or content_key in inputs or source in sources:
            raise ValueError('Duplicate supplemental training record')
        ids.add(row['id']); inputs.add(content_key); sources.add(source)
        records.append({'text': text, 'label': label,
                        'source_member': 'tricm-df/' + manifest['source_revision'], 'source_line': source})
    if len(records) != manifest['records']:
        raise ValueError('Supplement record count mismatch')
    return records, manifest
