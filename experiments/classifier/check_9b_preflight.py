"""Bounded 9B resource gate on longest real inputs, without modifying checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
for key, value in {'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
                   'HF_HUB_DISABLE_TELEMETRY':'1', 'TOKENIZERS_PARALLELISM':'false'}.items():
    os.environ[key] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to((ROOT / 'data/private/full-runs').resolve()):
        raise ValueError('Use a private run directory')
    import psutil
    import torch
    from transformers import AutoTokenizer
    from tcm_sd_lab.data.classification import load_development, encode_input
    from tcm_sd_lab.models.qwen_classifier import QwenClassifier
    from tcm_sd_lab.training.full_support import (
        read_json, file_hash, load_checkpoint, collate_encoded, atomic_json,
        validate_model_identity, verify_runtime_kernel,
    )
    cfg = read_json(run / 'config.json')
    if validate_model_identity(cfg, read_json(ROOT / cfg['model_path'] / 'snapshot_manifest.json')) != 'Qwen/Qwen3.5-9B':
        raise ValueError('This gate is specific to 9B')
    progress = read_json(run / 'progress.json')
    if progress['status'] != 'stopped' or progress['global_step'] != 30:
        raise ValueError('Expected an orderly 30-step preflight pause')
    runtime = read_json(run / 'runtime_acceleration.json')
    if runtime['train_micro_batch'] != 1 or runtime['score_batch_size'] != 1:
        raise ValueError('Expected single-record runtime')
    verify_runtime_kernel(runtime)
    cache_manifest = read_json(run / 'prepared_manifest.json')
    if file_hash(run / 'prepared.pt') != cache_manifest['sha256']:
        raise ValueError('Prepared cache hash mismatch')
    prepared = torch.load(run / 'prepared.pt', map_location='cpu', weights_only=True)
    labels = tuple(prepared['labels'])
    encoded = prepared['encoded']
    for role, records in encoded.items():
        if any(row['truncated'] for row in records):
            raise ValueError('Truncated input in ' + role)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_path'], local_files_only=True, trust_remote_code=False)
    data = cfg['data']
    split = ROOT / data['split_plan']
    archive = split.parent / 'TCM_SD_train_dev.zip'
    if file_hash(archive) != data['archive_sha256']:
        raise ValueError('Frozen archive hash mismatch')
    limits = {r:cfg['role_limits'][r] for r in ('calibration_temperature','calibration_conformal')}
    cal_rows, cal_labels = load_development(archive, split, data['split_plan_sha256'], limits,
                                           cfg['seed'], input_fields=cfg['input_fields'])
    if tuple(cal_labels) != labels:
        raise ValueError('Calibration label coordinates changed')
    for role, rows in cal_rows.items():
        encoded[role] = [{**encode_input(tokenizer, row['text'], cfg['max_sequence_length']),
                          'label':row['label']} for row in rows]
        if any(row['truncated'] for row in encoded[role]):
            raise ValueError('Truncated calibration input')
    del cal_rows
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.90)
    model = QwenClassifier.fresh(ROOT / cfg['model_path'], len(labels), cfg['lora_rank'], cfg['lora_alpha'],
                                 attention=runtime['attention'], gradient_checkpointing=True)
    identity = read_json(run / 'identity.json')
    latest = read_json(run / 'checkpoints/latest.json')['checkpoint']
    state, extra = load_checkpoint(run / 'checkpoints', latest, model, identity)
    lora = [p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]
    head = list(model.head.parameters())
    optimizer = torch.optim.AdamW([{'params':lora,'lr':cfg['lr_lora']},
                                   {'params':head,'lr':cfg['lr_head']}], weight_decay=.01)
    optimizer.load_state_dict(extra['optimizer'])
    del extra
    report = {'model_id':'Qwen/Qwen3.5-9B', 'checkpoint':latest,
              'restored_step':state['global_step'], 'optimizer_state_restored':True,
              'max_sequence_length':cfg['max_sequence_length'], 'roles':{},
              'official_test_read':False, 'checkpoint_modified':False}
    torch.cuda.reset_peak_memory_stats()
    for role, records in encoded.items():
        longest = max(records, key=lambda row:len(row['input_ids']))
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        inputs = collate_encoded([longest], tokenizer.pad_token_id, 'cuda:0')
        if role == 'train':
            model.train()
            logits = model(**inputs)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([longest['label']], device='cuda:0'))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite longest-input loss')
            loss.backward()
            for group in (lora,head):
                gradients = [p.grad for p in group if p.grad is not None]
                if not gradients or any(not torch.isfinite(g).all() for g in gradients) or not any(torch.count_nonzero(g) for g in gradients):
                    raise RuntimeError('Invalid longest-input LoRA/head gradients')
            norm = float(torch.nn.utils.clip_grad_norm_([*lora,*head],1.))
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError('Invalid longest-input gradient norm')
            result = {'loss':float(loss.detach()), 'gradient_norm':norm, 'backward_passed':True}
            del loss
        else:
            model.eval()
            with torch.inference_mode():
                logits = model(**inputs)
            result = {'single_record_scoring_passed':True}
        if logits.shape != (1,len(labels)) or not torch.isfinite(logits).all():
            raise RuntimeError('Invalid longest-input scores')
        torch.cuda.synchronize()
        result.update(tokens=len(longest['input_ids']),records=len(records),truncated=0,
                      seconds=time.monotonic()-tick,available_ram_gib=psutil.virtual_memory().available/2**30,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        report['roles'][role] = result
        print(json.dumps({'role':role,**result}), flush=True)
        del inputs, logits
        optimizer.zero_grad(set_to_none=True)
    history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines()]
    if len({row['step'] for row in history}) != 30 or any(not math.isfinite(row['loss']) for row in history):
        raise ValueError('Incomplete or invalid 30-step history')
    stable = [row['seconds'] for row in history if row['step'] > 3]
    report.update(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
                  preflight_steps=30,mean_seconds_per_update=statistics.mean(stable),
                  median_seconds_per_update=statistics.median(stable),
                  projected_training_hours=statistics.mean(stable)*progress['total_steps']/3600)
    atomic_json(run / 'preflight_gate.json',report)
    print('PREFLIGHT_GATE_PASSED', flush=True)


if __name__ == '__main__':
    main()
