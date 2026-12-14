import hashlib
import re
import unicodedata
from collections import defaultdict

from .classification import format_input


def normalized_text(value):
    return ''.join(ch for ch in unicodedata.normalize('NFKC', value).casefold() if ch.isalnum())


_DIAGNOSIS_SEPARATORS = re.compile(r'[,;、，；。]')
_DIAGNOSIS_RISK_WORDS = ('证', '型', '兼', '或', '疑', '待查', '可能')


def _syndrome_stems(labels):
    return {normalized_text(item).removesuffix('证') for item in labels}


def _disease_like(piece, stems):
    if any(word in piece for word in _DIAGNOSIS_RISK_WORDS):
        return False
    return not any(stem and stem in piece for stem in stems)


def exact_reference(diagnosis, labels):
    value = ''.join(unicodedata.normalize('NFKC', diagnosis).split())
    if value in labels:
        return value
    pieces = [piece for piece in _DIAGNOSIS_SEPARATORS.split(value) if piece]
    if len(pieces) != 2 or pieces[1] not in labels:
        return None
    disease, label = pieces
    if not re.fullmatch(r'[\u4e00-\u9fffA-Za-z0-9]+', disease):
        return None
    if any(word in disease for word in _DIAGNOSIS_RISK_WORDS):
        return None
    if any(normalized_text(item).removesuffix('证') in disease for item in labels):
        return None
    return label


def reviewed_label(diagnosis, labels, flags, synonyms=None):
    """Return one reviewed label, or None when the diagnosis stays ambiguous.

    Only an exact label, a single bare syndrome stem, a 证/型 suffix variant of
    the same stem, or an explicitly approved synonym is accepted. Disease
    context is ignored; any other syndrome-like wording keeps the row out.
    """
    if flags:
        return None
    value = ''.join(unicodedata.normalize('NFKC', diagnosis).split())
    if not value:
        return None
    pieces = [piece for piece in _DIAGNOSIS_SEPARATORS.split(value) if piece]
    if not pieces:
        return None
    stems = _syndrome_stems(labels)
    approved = {}
    for source, target in (synonyms or {}).items():
        if target not in labels:
            raise ValueError('Synonym target is not a training label: ' + str(target))
        approved[normalized_text(source)] = target
    found = set()
    for piece in pieces:
        if piece in labels:
            found.add(piece)
            continue
        if piece in approved:
            found.add(approved[piece])
            continue
        if piece + '证' in labels:
            found.add(piece + '证')
            continue
        if piece.endswith('型') and piece[:-1] + '证' in labels:
            found.add(piece[:-1] + '证')
            continue
        if not _disease_like(piece, stems):
            return None
    return found.pop() if len(found) == 1 else None


def history_flags(history, labels):
    value = normalized_text(history)
    if not value:
        return ['empty_history']
    flags = []
    if any(normalized_text(label).removesuffix('证') in value for label in labels):
        flags.append('syndrome_name_in_input')
    if re.search(r'辨证|辨为|证属|证型|证候|诊断|诊为|确诊|中医认为|分析[:：]', history):
        flags.append('diagnostic_wording')
    if re.search(r'治以|处方|取穴|选穴|针刺|电针|艾灸|拔罐|治疗后|针后|治愈|痊愈|疗效|好转', history):
        flags.append('treatment_or_outcome_wording')
    if re.search(r'(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)\d{17}[\dXx](?!\w)', value) or re.search(
            r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|身份证|住院号|门诊号|联系电话|家庭住址|姓名[:：]', history):
        flags.append('contact_or_identity_marker')
    return flags


def duplicate_exclusions(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[normalized_text(row['medical_history'])].append(index)
    excluded = {}
    for indices in groups.values():
        if len(indices) < 2:
            continue
        diagnoses = {normalized_text(rows[i]['tcm_diagnosis']) for i in indices}
        if len(diagnoses) > 1:
            excluded.update((i, 'conflicting_history_diagnoses') for i in indices)
        else:
            excluded.update((i, 'duplicate_history') for i in indices[1:])
    return excluded


def near_matches(queries, references, threshold=.8, self_reference=None):
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer

    if not 0 < threshold <= 1:
        raise ValueError('Expected cosine threshold in (0, 1]')
    if self_reference is not None and len(self_reference) != len(queries):
        raise ValueError('Self-reference indices must align with queries')
    if not queries or not references:
        return {}
    vectorizer = HashingVectorizer(analyzer='char', ngram_range=(3, 5), n_features=2**18,
                                  alternate_sign=False, norm='l2', dtype=np.float32,
                                  preprocessor=normalized_text, lowercase=False)
    ref = vectorizer.transform(references).T.tocsc()
    result = {}
    for start in range(0, len(queries), 32):
        scores = (vectorizer.transform(queries[start:start + 32]) @ ref).tocsr()
        for offset in range(scores.shape[0]):
            lo, hi = scores.indptr[offset:offset + 2]
            indices = scores.indices[lo:hi]
            values = scores.data[lo:hi]
            query_index = start + offset
            if self_reference is not None:
                keep = indices != self_reference[query_index]
                indices, values = indices[keep], values[keep]
            if len(values):
                best = int(values.argmax())
                if values[best] >= threshold:
                    result[query_index] = {'similarity': min(1., float(values[best])),
                                           'reference_index': int(indices[best])}
    return result


def candidate_record(row, label, labels, revision, source_record_number):
    fields = {'chief_complaint': '', 'description': row['medical_history'].strip(), 'detection': ''}
    identifier = hashlib.sha256(f'{revision}:{source_record_number}'.encode()).hexdigest()
    return {'id': 'tricm-' + identifier, 'role': 'candidate_pending_review',
            'source_dataset': 'Shutcm-TCME/TriCMDF', 'source_revision': revision,
            'source_record_number': source_record_number, 'label': labels.index(label), 'syndrome_label': label,
            **fields, 'text': format_input(fields, ('chief_complaint', 'description', 'detection'))}
