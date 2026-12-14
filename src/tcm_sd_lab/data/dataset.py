import hashlib
import hmac
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("望", "闻", "问", "切")
ROLES = ("train", "validation", "calibration", "test")
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(value):
    return "".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def text_input(row, masked=()):
    return "\n".join(
        f"{field}：{row['fields'][field].strip()}"
        for field in FIELDS
        if field not in masked and normalize(row["fields"].get(field))
    )


def fingerprint(row):
    content = "".join(normalize(row["fields"].get(field)) for field in FIELDS)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_dataset(path, metadata):
    if (
        not isinstance(metadata.get("is_synthetic"), bool)
        or not TOKEN.fullmatch(str(metadata.get("dataset_version", "")))
        or metadata.get("label_semantics") != "single_reference"
    ):
        raise ValueError("Dataset version, provenance and single-reference semantics are required")
    payload = Path(path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    expected = metadata.get("sha256")
    if not isinstance(expected, str) or not hmac.compare_digest(digest, expected):
        raise ValueError("Dataset SHA-256 mismatch")
    rows = []
    ids = set()
    for number, line in enumerate(payload.splitlines(), 1):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            raise ValueError(f"Invalid JSON at row {number}") from None
        if not isinstance(row, dict) or set(row) != {"id", "group_id", "source", "label", "fields"}:
            raise ValueError(f"Invalid schema at row {number}")
        if any(not isinstance(row[key], str) or not TOKEN.fullmatch(row[key])
               for key in ("id", "group_id", "source")):
            raise ValueError(f"Invalid pseudonymous identifier at row {number}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate sample identifier at row {number}")
        fields = row["fields"]
        if (
            not isinstance(row["label"], str) or not normalize(row["label"])
            or not isinstance(fields, dict) or set(fields) != set(FIELDS)
            or any(value is not None and not isinstance(value, str) for value in fields.values())
            or not any(normalize(value) for value in fields.values())
        ):
            raise ValueError(f"Invalid label or four-diagnosis fields at row {number}")
        ids.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def split_records(rows, seed):
    """Randomize groups without using outcome labels or selecting a favorable seed."""
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    groups = sorted(by_group)
    if len(groups) < 20:
        raise ValueError("At least 20 groups required for this four-way design")
    random.Random(seed).shuffle(groups)
    stop_train, stop_val, stop_cal = (len(groups) * n // 100 for n in (60, 75, 90))
    boundaries = (0, stop_train, stop_val, stop_cal, len(groups))
    splits = {}
    for index, role in enumerate(ROLES):
        splits[role] = [row for group in groups[boundaries[index]:boundaries[index + 1]]
                        for row in by_group[group]]
    assert_isolated(splits)
    return splits


def calibration_roles(rows, seed):
    groups = sorted({row["group_id"] for row in rows})
    if len(groups) < 2:
        raise ValueError("Calibration needs two independent group subsets")
    random.Random(seed).shuffle(groups)
    temperature_groups = set(groups[:len(groups) // 2])
    parts = {
        "temperature": [row for row in rows if row["group_id"] in temperature_groups],
        "conformal": [row for row in rows if row["group_id"] not in temperature_groups],
    }
    assert_isolated(parts)
    return parts


def assert_isolated(splits):
    seen = {key: {} for key in ("id", "group_id", "normalized_text_sha256")}
    for role, rows in splits.items():
        for row in rows:
            values = (row["id"], row["group_id"], fingerprint(row))
            for key, value in zip(seen, values, strict=True):
                other = seen[key].setdefault(value, role)
                if other != role:
                    raise ValueError(f"Cross-split {key} overlap between {other} and {role}")


def audit(splits):
    assert_isolated(splits)
    result = {}
    for role, rows in splits.items():
        lengths = sorted(len(text_input(row)) for row in rows)
        if not lengths:
            raise ValueError("Cannot audit an empty split")
        result[role] = {
            "rows": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
            "sources": dict(sorted(Counter(row["source"] for row in rows).items())),
            "text_chars": {
                "min": lengths[0], "mean": sum(lengths) / len(lengths),
                "p95": lengths[math.ceil(.95 * len(lengths)) - 1], "max": lengths[-1],
            },
            "missing": {field: sum(not normalize(row["fields"].get(field)) for row in rows)
                        for field in FIELDS},
            "duplicate_text_rows": len(rows) - len({fingerprint(row) for row in rows}),
        }
    return result
