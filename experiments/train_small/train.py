"""Bounded offline 4B QLoRA pilot on the frozen TCM-SD training role."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import traceback

for key,value in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
                  'DO_NOT_TRACK':'1','WANDB_DISABLED':'true','TOKENIZERS_PARALLELISM':'false'}.items():
    os.environ[key] = value

from pilot_data import build_tokens, load_role


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/qwen35_4b_pilot.json'))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if not cfg['enabled']:
        raise ValueError('Configuration is disabled')
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    out = root/'data/private/training-runs'/('qwen35-4b-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    print('Run directory:',out,flush=True)
    dump(out/'config.json',cfg)
    state = {'status':'running','phase':'imports','completed_steps':0}
    dump(out/'status.json',state)
    start = time.monotonic()
    done = threading.Event()
    import psutil
    params = cfg['pilot_parameters']
    def watch():
        low = 0
        while not done.wait(5):
            low = low+1 if psutil.virtual_memory().available < params['minimum_available_system_ram_mib']*2**20 else 0
            if low >= 3 or time.monotonic()-start > params['max_wall_seconds']:
                state.update(status='aborted',reason='low_ram' if low>=3 else 'time_limit')
                dump(out/'status.json',state)
                os._exit(72)
    threading.Thread(target=watch,daemon=True).start()
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
        from peft import LoraConfig, get_peft_model
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.set_num_threads(4)
        torch.manual_seed(params['seed'])
        torch.cuda.set_per_process_memory_fraction(0.90)
        def phase(name, **kw):
            state.update(phase=name,**kw)
            dump(out/'status.json',state)
            print('Phase:',name,kw,flush=True)
        model_dir = root/cfg['model']['checkpoint_path']
        manifest = json.loads((model_dir/'snapshot_manifest.json').read_text(encoding='utf-8'))
        if manifest['model_id']!='Qwen/Qwen3.5-4B':
            raise ValueError('Expected reviewed 4B snapshot')
        dump(out/'snapshot_manifest.json',manifest)
        data = cfg['data']
        source = root/Path(data['split_plan']).parent
        if hashlib.sha256((source/'TCM_SD_train_dev.zip').read_bytes()).hexdigest()!=data['archive_sha256']:
            raise ValueError('Source archive SHA256 mismatch')
        tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        rows = load_role(source/'TCM_SD_train_dev.zip',root/data['split_plan'],data['split_plan_sha256'],
                         'train',params['max_optimizer_steps']*params['gradient_accumulation_steps'],params['seed'])
        examples = [build_tokens(tokenizer,row['text'],row['target'],params['max_sequence_length']) for row in rows]
        del rows
        dump(out/'input_summary.json',{'role':'train','examples':len(examples),'truncated':sum(e['truncated'] for e in examples),
             'input_fields':['chief_complaint','description'],'diagnostic_text_screening':'not clinically reviewed; exploratory pilot only',
             'test_and_calibration_read':False})
        phase('load_model',free_cuda_gib=round(torch.cuda.mem_get_info()[0]/2**30,2))
        quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,quantization_config=quant,device_map={'':'cuda:0'},attn_implementation='sdpa')
        model.requires_grad_(False)
        # Keep frozen embeddings in BF16 to avoid a 2x RAM/VRAM upcast. Non-reentrant
        # checkpointing supports frozen input embeddings without an input-grad hook.
        model.config.use_cache = False
        model.config.text_config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model = get_peft_model(model,LoraConfig(r=params['lora_rank'],lora_alpha=params['lora_alpha'],
            target_modules=params['target_modules'],lora_dropout=0,bias='none',task_type='CAUSAL_LM'))
        trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
        if not trainable or any('lora_' not in n or 'visual' in n for n in trainable):
            raise RuntimeError('Unexpected trainable parameters')
        before = {n:p.detach().float().cpu().clone() for n,p in trainable.items()}
        optimizer = torch.optim.AdamW(trainable.values(),lr=params['learning_rate'])
        dump(out/'environment.json',{'torch':torch.__version__,'transformers':transformers.__version__,
            'gpu':torch.cuda.get_device_name(),'trainable_parameters':sum(p.numel() for p in trainable.values()),
            'quantization':'NF4 double quantization, BF16 compute','base_model_weights_modified':False})
        model.train()
        measurements = []
        accum = params['gradient_accumulation_steps']
        torch.cuda.reset_peak_memory_stats()
        def loss_for(example):
            ids = torch.tensor([example['input_ids']],dtype=torch.long,device='cuda')
            target_count = ids.shape[1]-example['prompt_length']
            # The first selected logit predicts the first answer token. Only answer
            # tokens and the chat end token contribute; no prompt-token supervision.
            logits = model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                           logits_to_keep=target_count+1).logits[:,:-1,:]
            return torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),
                                                       ids[:,example['prompt_length']:].reshape(-1))
        phase('train',examples=len(examples))
        for step in range(params['max_optimizer_steps']):
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for micro in range(accum):
                e = examples[(step*accum+micro)%len(examples)]
                loss = loss_for(e)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                losses.append(float(loss.detach()))
                (loss/accum).backward()
            grads = [p.grad for p in trainable.values() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):
                raise RuntimeError('Missing or non-finite adapter gradients')
            norm = float(torch.nn.utils.clip_grad_norm_(trainable.values(),1.0))
            if not 0 < norm < float('inf'):
                raise RuntimeError('Adapter gradient norm is zero or non-finite')
            optimizer.step()
            torch.cuda.synchronize()
            measurements.append({'step':step+1,'loss':sum(losses)/len(losses),'gradient_norm':norm,
                'seconds':time.monotonic()-tick,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
            dump(out/'steps.json',measurements)
            phase('train',completed_steps=step+1,loss=round(measurements[-1]['loss'],5),seconds=round(measurements[-1]['seconds'],2))
        changed = sum(not torch.equal(before[n],p.detach().float().cpu()) for n,p in trainable.items())
        if not changed:
            raise RuntimeError('Optimizer did not change adapters')
        phase('save_and_reload_adapter',changed_tensors=changed)
        model.save_pretrained(out/'adapter',safe_serialization=True)
        saved = load_peft_weights(str(out/'adapter'),device='cpu')
        # Clear active LoRA parameters, reload from disk, and verify the entire
        # trainable state exactly. This is a real reload rather than file presence.
        expected = {n:p.detach().cpu().clone() for n,p in trainable.items()}
        with torch.no_grad():
            for p in trainable.values(): p.zero_()
        set_peft_model_state_dict(model,saved)
        if any(not torch.equal(expected[n],p.detach().cpu()) for n,p in trainable.items()):
            raise RuntimeError('Saved adapter failed exact reload verification')
        dump(out/'adapter_sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'adapter').iterdir() if p.is_file()})
        phase('complete',status='passed',changed_tensors=changed,adapter_reloaded=True,
              peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,total_seconds=time.monotonic()-start)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__)
        dump(out/'status.json',state)
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Pilot failed:',type(error).__name__,'details in private run directory',flush=True)
        raise SystemExit(1)
    finally:
        done.set()


if __name__=='__main__':
    main()
