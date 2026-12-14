"""Frozen development roles for local classification; never opens official Test."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

from .dataset import normalize

DEVELOPMENT_ROLES = ('train','validation','calibration_temperature','calibration_conformal')
SYSTEM = '根据病例主诉和病史进行中医证候分类。'
DEFAULT_INPUT_FIELDS = ('chief_complaint','description')
INPUT_LABELS = {'chief_complaint':'主诉','description':'病史','detection':'检查'}


def format_input(row,input_fields=None):
    fields=tuple(input_fields or DEFAULT_INPUT_FIELDS)
    if not fields or any(field not in INPUT_LABELS for field in fields):
        raise ValueError('Only label-free chief complaint, description and detection fields are allowed')
    if any(not isinstance(row.get(field),str) for field in fields):
        raise ValueError('Selected input field is missing')
    return '\n'.join(INPUT_LABELS[field]+'：'+(row[field].strip() or '未提供') for field in fields)


def development_group_map(archive):
    rows=[];parents=[];lookup={}
    def root(index):
        while parents[index]!=index:
            parents[index]=parents[parents[index]];index=parents[index]
        return index
    with ZipFile(archive) as z:
        for member in ('train.json','dev.json'):
            if member not in z.namelist():continue
            with z.open(member) as stream:
                for number,line in enumerate(stream,1):
                    row=json.loads(line);index=len(rows)
                    rows.append(((member,number),index));parents.append(index)
                    keys=(('user',normalize(row['user_id'])),('history',normalize(row['chief_complaint']+'\n'+row['description'])))
                    for key in keys:
                        if not key[1]:continue
                        match=lookup.setdefault(key,index);parents[root(index)]=root(match)
    component_ids={};result={}
    for key,index in rows:
        component=root(index)
        component_ids.setdefault(component,len(component_ids))
        result[key]=component_ids[component]
    return result


def prediction_identity(records):
    if not records:raise ValueError('Cannot identify empty predictions')
    source=json.dumps([[row['source_member'],row['source_line']] for row in records],separators=(',',':')).encode()
    labels=json.dumps([row['label'] for row in records],separators=(',',':')).encode()
    return {'source_order_sha256':hashlib.sha256(source).hexdigest(),'y_sha256':hashlib.sha256(labels).hexdigest()}


def load_development(archive, plan, expected_sha, limits, seed, input_fields=None):
    if not limits or set(limits)-set(DEVELOPMENT_ROLES) or any(not isinstance(n,int) or n<1 for n in limits.values()):
        raise ValueError('Only positive limits for frozen development roles are allowed')
    payload=Path(plan).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=expected_sha:
        raise ValueError('Frozen split SHA256 mismatch')
    assigned={}
    by_role=defaultdict(list)
    for line in payload.splitlines():
        row=json.loads(line)
        key=(row['source_member'],row['source_line'])
        if key in assigned or key[0] not in {'train.json','dev.json'} or key[1]<1:
            raise ValueError('Invalid or repeated development row reference')
        if row['role'] not in {*DEVELOPMENT_ROLES,'quarantined'}:
            raise ValueError('Unexpected role in frozen development plan')
        assigned[key]=row['role']
        by_role[row['role']].append(key)
    # Class coordinates come only from the complete frozen training role.
    by_label=defaultdict(list)
    with ZipFile(archive) as z:
        for member in sorted({k[0] for k in by_role['train']}):
            with z.open(member) as stream:
                for number,line in enumerate(stream,1):
                    key=(member,number)
                    if assigned.get(key)=='train':
                        label=json.loads(line)['norm_syndrome'].strip()
                        if not label: raise ValueError('Missing training reference')
                        by_label[label].append(key)
        if sum(map(len,by_label.values()))!=len(by_role['train']):
            raise ValueError('Some training references were not found')
        labels=tuple(sorted(by_label))
        label_to_id={label:i for i,label in enumerate(labels)}
        selected={}
        for index,role in enumerate(DEVELOPMENT_ROLES):
            if role not in limits: continue
            n=limits[role]
            if n>len(by_role[role]): raise ValueError('Requested sample exceeds frozen role')
            rng=random.Random(seed+index)
            if role=='train':
                if n<len(labels): raise ValueError('Training sample must include every training class')
                chosen={rng.choice(by_label[label]) for label in labels}
                rest=[key for key in by_role[role] if key not in chosen]
                rng.shuffle(rest)
                chosen.update(rest[:n-len(chosen)])
            else:
                keys=list(by_role[role]); rng.shuffle(keys); chosen=set(keys[:n])
            selected.update({key:role for key in chosen})
        result={role:[] for role in limits}
        for member in sorted({key[0] for key in selected}):
            with z.open(member) as stream:
                for number,line in enumerate(stream,1):
                    role=selected.get((member,number))
                    if role is None: continue
                    row=json.loads(line)
                    label=row['norm_syndrome'].strip()
                    if label not in label_to_id: raise ValueError('Reference outside training label space')
                    result[role].append({'text':format_input(row,input_fields),
                        'label':label_to_id[label],'source_member':member,'source_line':number})
    for index,role in enumerate(DEVELOPMENT_ROLES):
        if role in result:
            if len(result[role])!=limits[role]: raise ValueError('Frozen sample not found')
            random.Random(seed+index).shuffle(result[role])
    return result,labels


def encode_input(tokenizer, text, max_length):
    """Encode a label-free prompt; truncate only the user text, not the template."""
    user_ids=tokenizer.encode(text,add_special_tokens=False)
    truncated=False
    while True:
        messages=[{'role':'system','content':SYSTEM},
                  {'role':'user','content':tokenizer.decode(user_ids,skip_special_tokens=True)}]
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tokenizer.encode(prompt,add_special_tokens=False)
        excess=len(ids)-max_length
        if excess<=0 and ids: return {'input_ids':ids,'truncated':truncated}
        if not user_ids: raise ValueError('Sequence budget cannot hold the input template')
        user_ids=user_ids[:max(0,len(user_ids)-excess-4)]
        truncated=True
