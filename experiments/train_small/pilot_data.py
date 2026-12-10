"""Local, frozen-role input preparation for a bounded training pilot."""
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

SYSTEM = '根据主诉和病史识别中医证候。只输出一个证候名称。'


def load_role(archive, plan, expected_sha, role, limit, seed):
    if role not in {'train', 'validation'}:
        raise ValueError('Only train and validation roles may be opened by the pilot')
    if limit <= 0:
        raise ValueError('Sample limit must be positive')
    payload = Path(plan).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError('Frozen split SHA256 mismatch')
    positions = [(r['source_member'], r['source_line']) for line in payload.splitlines()
                 if (r := json.loads(line))['role'] == role]
    random.Random(seed).shuffle(positions)
    selected = set(positions[:limit])
    rows = []
    with ZipFile(archive) as z:
        for member in sorted({m for m, _ in selected}):
            if member not in {'train.json', 'dev.json'}:
                raise ValueError('Unexpected development archive member')
            with z.open(member) as stream:
                for number, line in enumerate(stream, 1):
                    if (member, number) not in selected:
                        continue
                    row = json.loads(line)
                    # Preserve the author's merged inputs; do not invent four-diagnosis mapping.
                    text = '主诉：' + row['chief_complaint'] + '\n病史：' + row['description']
                    target = row['norm_syndrome'].strip()
                    if not target:
                        raise ValueError('Missing reference label')
                    rows.append({'text': text, 'target': target})
    if len(rows) != len(selected):
        raise ValueError('Frozen rows were not found in the source archive')
    random.Random(seed).shuffle(rows)
    return rows


def build_tokens(tokenizer, text, target, max_length):
    user_ids = tokenizer.encode(text, add_special_tokens=False)
    truncated = False
    while True:
        user = tokenizer.decode(user_ids, skip_special_tokens=True)
        messages = [{'role':'system', 'content':SYSTEM}, {'role':'user', 'content':user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = tokenizer.apply_chat_template(messages + [{'role':'assistant','content':target}],
                                             tokenize=False, add_generation_prompt=False, enable_thinking=False)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        ids = tokenizer.encode(full, add_special_tokens=False)
        if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError('Chat template prefix mismatch or missing supervised tokens')
        excess = len(ids) - max_length
        if excess <= 0:
            return {'input_ids':ids, 'prompt_length':len(prefix), 'truncated':truncated}
        if not user_ids:
            raise ValueError('Sequence budget cannot contain the full answer and template')
        user_ids = user_ids[:max(0, len(user_ids) - excess - 4)]
        truncated = True
