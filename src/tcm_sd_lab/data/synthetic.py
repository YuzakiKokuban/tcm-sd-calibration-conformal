import json
import random
from pathlib import Path

from .dataset import FIELDS, fingerprint, sha256

LABELS = ("合成类别甲", "合成类别乙", "合成类别丙", "合成类别丁", "合成类别戊", "合成类别己")
SIGNALS = (
    ("面色偏淡", "语声偏低", "活动后乏力", "脉偏弱"),
    ("目光稍倦", "频有叹息", "胸胁胀闷", "脉偏弦"),
    ("舌苔偏腻", "偶有痰声", "身重困倦", "脉偏滑"),
    ("唇色偏红", "言语较快", "午后觉热", "脉偏数"),
    ("舌色稍暗", "语速平稳", "局部不适", "脉偏涩"),
    ("面色少华", "呼吸轻浅", "口干时作", "脉偏细"),
)
VARIANTS = ("观察初见", "有时表现", "反复出现", "症状时轻", "晨间较多", "自述偶见", "记录提示", "复查仍见")
DETAILS = ("程度有变化", "间歇出现", "近期波动", "休息后缓解", "记录较简略",
           "出现频率一般", "时有时无", "时点未详", "初次观察", "数日内可见")


def generate(path, count=1000, seed=17):
    if not 20 <= count <= 100_000:
        raise ValueError("Synthetic count out of range")
    rng = random.Random(seed)
    seen = set()
    rows = []
    while len(rows) < count:
        target = rng.choices(range(len(LABELS)), weights=(31, 25, 18, 12, 9, 5))[0]
        fields = {}
        for index, field in enumerate(FIELDS):
            signal = target if rng.random() < .55 else rng.randrange(len(LABELS))
            observed = rng.random() >= .2
            fields[field] = (f"{rng.choice(VARIANTS)}{SIGNALS[signal][index]}，{rng.choice(DETAILS)}"
                             if observed else None)
        if not any(fields.values()):
            continue
        identifier = f"syn-{len(rows):05d}"
        row = {"id": identifier, "group_id": identifier, "source": "generated-v1",
               "label": LABELS[target], "fields": fields}
        digest = fingerprint(row)
        if digest not in seen:
            rows.append(row)
            seen.add(digest)
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {"is_synthetic": True, "dataset_version": f"synthetic-v1-n{count}-s{seed}",
            "label_semantics": "single_reference", "sha256": sha256(path),
            "generator_seed": seed, "generator_count": count}
