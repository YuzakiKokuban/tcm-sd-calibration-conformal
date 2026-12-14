"""Metadata-only audit of the authors' TCM-SD release, with an unlabeled test index."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from .dataset import normalize, sha256

INPUTS = ("chief_complaint", "description", "detection")
BASE_FIELDS = frozenset((*INPUTS, "user_id", "lcd_id", "lcd_name"))
LABEL_FIELDS = frozenset(("norm_syndrome", "syndrome"))
ROLES = ("train", "dev", "test_blind")
DETECTION_MARKERS = ("望诊", "闻诊", "问诊", "切诊", "舌", "苔", "脉", "神志", "语声")
HISTORY_MARKERS = ("辨证", "诊断为", "入院诊断", "出院诊断", "治以")


def parse_rows(stream, role):
    expected = BASE_FIELDS if role == "test_blind" else BASE_FIELDS | LABEL_FIELDS
    for number, line in enumerate(stream, 1):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            raise ValueError(f"Invalid JSONL in {role} at row {number}") from None
        if not isinstance(row, dict) or row.keys() != expected or not all(
            isinstance(value, str) for value in row.values()
        ):
            raise ValueError(f"Unexpected schema in {role} at row {number}")
        if not normalize(row["user_id"]) or not normalize(row["description"]):
            raise ValueError(f"Missing grouping input in {role} at row {number}")
        if role != "test_blind" and not normalize(row["norm_syndrome"]):
            raise ValueError(f"Missing reference in {role} at row {number}")
        yield row


def digest_key(parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).digest()


def audit_release(archive, blind_test, split_seed=None):
    parents = []
    lookup = {}
    index_rows = []
    overlap = {role: [set(), set(), set()] for role in ROLES}
    aggregates = {}
    labels_by_history = defaultdict(set)

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def scan(stream, role):
        missing = Counter({field: 0 for field in INPUTS})
        labels = Counter()
        lengths = []
        explicit_match = Counter({field: 0 for field in INPUTS})
        detection_markers = Counter({term: 0 for term in DETECTION_MARKERS})
        history_markers = Counter({term: 0 for term in HISTORY_MARKERS})
        rows_before = len(index_rows)
        for row in parse_rows(stream, role):
            chief, history, detection = (normalize(row[field]) for field in INPUTS)
            keys = (digest_key(normalize(row["user_id"])), digest_key((chief, history)),
                    digest_key((chief, history, detection)))
            index = len(parents)
            parents.append(index)
            for kind, key in enumerate(keys):
                overlap[role][kind].add(key)
                match = lookup.setdefault((kind, key), index)
                parents[root(index)] = root(match)
            if role == "test_blind":
                index_rows.append((role, None))
                continue
            label = normalize(row["norm_syndrome"])
            index_rows.append((role, label))
            labels[label] += 1
            labels_by_history[keys[1]].add(label)
            lengths.append(sum(len(row[field].strip()) for field in INPUTS))
            for field, value in zip(INPUTS, (chief, history, detection), strict=True):
                missing[field] += not value
                explicit_match[field] += label in value
            for term in DETECTION_MARKERS:
                detection_markers[term] += term in detection
            for term in HISTORY_MARKERS:
                history_markers[term] += term in history
        count = len(index_rows) - rows_before
        if not count:
            raise ValueError(f"Empty release member for {role}")
        if role == "test_blind":
            aggregates[role] = {"rows": count, "schema_contains_labels": False}
            return
        lengths.sort()
        aggregates[role] = {
            "rows": count,
            "distinct_ids": len(overlap[role][0]),
            "distinct_history_inputs": len(overlap[role][1]),
            "distinct_full_inputs": len(overlap[role][2]),
            "missing": dict(missing),
            "label_frequencies": dict(sorted(labels.items())),
            "text_chars": {"min": lengths[0], "mean": sum(lengths) / count,
                           "p95": lengths[math.ceil(.95 * count) - 1], "max": lengths[-1]},
            "literal_reference_matches": dict(explicit_match),
            "detection_markers": dict(detection_markers),
            "history_markers": dict(history_markers),
        }

    with ZipFile(archive) as data:
        for role in ("train", "dev"):
            with data.open(f"{role}.json") as stream:
                scan(stream, role)
    with Path(blind_test).open("rb") as stream:
        scan(stream, "test_blind")

    test_components = {root(index) for index, (role, _) in enumerate(index_rows) if role == "test_blind"}
    remaining = Counter()
    excluded = Counter()
    remaining_components = defaultdict(list)
    for index, (role, label) in enumerate(index_rows):
        if role == "test_blind":
            continue
        component = root(index)
        if component in test_components:
            excluded[role] += 1
        else:
            remaining[label] += 1
            remaining_components[component].append(index)

    result = {
        "is_synthetic": False,
        "archive_sha256": sha256(archive),
        "blind_test_sha256": sha256(blind_test),
        "splits": aggregates,
        "pairwise_distinct_key_overlap": {
            f"{left}/{right}": {
                name: len(a & b)
                for name, a, b in zip(("user_id", "chief_history", "full_input"),
                                      overlap[left], overlap[right], strict=True)
            }
            for index, left in enumerate(ROLES) for right in ROLES[index + 1:]
        },
        "cross_label_identical_chief_history_groups": sum(len(labels) > 1 for labels in labels_by_history.values()),
        "potential_test_quarantine": {
            "development_rows_connected_to_blind_test": {role: excluded[role] for role in ROLES[:2]},
            "remaining_development_rows": remaining.total(),
            "remaining_components": len(remaining_components),
            "remaining_label_frequencies": dict(sorted(remaining.items())),
        },
    }
    if split_seed is None:
        return result, None

    groups = sorted(remaining_components, key=lambda component: remaining_components[component][0])
    random.Random(split_seed).shuffle(groups)
    stop_train = len(groups) * 6 // 8
    stop_validation = len(groups) * 7 // 8
    stop_temperature = (stop_validation + len(groups)) // 2
    selections = {
        "train": groups[:stop_train],
        "validation": groups[stop_train:stop_validation],
        "calibration_temperature": groups[stop_validation:stop_temperature],
        "calibration_conformal": groups[stop_temperature:],
    }
    component_roles = {component: role for role, assigned in selections.items() for component in assigned}
    if len(component_roles) != len(remaining_components):
        raise RuntimeError("Group assignment is incomplete")
    lines = Counter()
    members = []
    counts = Counter()
    role_labels = defaultdict(set)
    for index, (role, label) in enumerate(index_rows):
        lines[role] += 1
        if role == "test_blind":
            continue
        assigned = component_roles.get(root(index), "quarantined")
        counts[assigned] += 1
        role_labels[assigned].add(label)
        members.append({"source_member": f"{role}.json", "source_line": lines[role], "role": assigned})
    result["development_split"] = {
        "seed": split_seed,
        "rows": dict(counts),
        "groups": {role: len(assigned) for role, assigned in selections.items()},
        "label_counts": {role: len(role_labels[role]) for role in selections},
        "train_missing_labels": sorted(remaining.keys() - role_labels["train"]),
    }
    return result, members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("blind_test", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split-plan", type=Path)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    split_seed = args.split_seed if args.split_plan else None
    result, members = audit_release(args.archive, args.blind_test, split_seed)
    if args.split_plan and (args.split_plan.exists() or args.output.exists()
                            or args.split_plan.resolve() == args.output.resolve()):
        parser.error("Split plan and audit must be new, distinct files")
    if args.split_plan:
        with args.split_plan.open("x", encoding="utf-8") as stream:
            for member in members:
                stream.write(json.dumps(member, allow_nan=False) + "\n")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
