"""Bounded 148-class Qwen pilot with independent calibration roles and reload checks."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for key,value in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
                  'DO_NOT_TRACK':'1','WANDB_DISABLED':'true','TOKENIZERS_PARALLELISM':'false'}.items():
    os.environ[key]=value


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/qwen35_4b_classifier.json')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    out=ROOT/'data/private/classifier-runs'/('qwen35-4b-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    print('Run directory:',out,flush=True)
    dump(out/'config.json',cfg)
    state={'status':'running','phase':'imports','completed_steps':0}
    dump(out/'status.json',state)
    started=time.monotonic();done=threading.Event()
    import psutil
    def phase(name,**details):
        state.update(phase=name,**details);dump(out/'status.json',state)
        print('Phase:',name,details,flush=True)
    def watch():
        low=0
        while not done.wait(5):
            low=low+1 if psutil.virtual_memory().available<1024*2**20 else 0
            if low>=3 or time.monotonic()-started>cfg['max_wall_seconds']:
                state.update(status='aborted',reason='low_ram' if low>=3 else 'time_limit')
                dump(out/'status.json',state);os._exit(72)
    threading.Thread(target=watch,daemon=True).start()
    try:
        import numpy as np
        import torch
        import transformers
        from transformers import AutoTokenizer
        from tcm_sd_lab.data.classification import load_development,encode_input
        from tcm_sd_lab.models.qwen_classifier import QwenClassifier,seal_bundle,verify_bundle
        from tcm_sd_lab.models.decisions import DecisionPipeline,label_hash
        from tcm_sd_lab.evaluation.metrics import classification,calibration_metrics,softmax
        from tcm_sd_lab.uncertainty.selective import risk_coverage
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
        torch.cuda.set_per_process_memory_fraction(.90)
        data=cfg['data'];train_cfg=cfg['training']
        source=ROOT/Path(data['split_plan']).parent
        archive=source/'TCM_SD_train_dev.zip'
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=data['archive_sha256']:
            raise ValueError('Archive SHA256 mismatch')
        phase('prepare_frozen_roles')
        rows,labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],cfg['role_limits'],cfg['seed'])
        if len(labels)!=cfg['n_classes']: raise ValueError('Expected all 148 training classes')
        model_dir=ROOT/cfg['model_path']
        metadata=json.loads((model_dir/'snapshot_manifest.json').read_text(encoding='utf-8'))
        if metadata['model_id']!='Qwen/Qwen3.5-4B': raise ValueError('Unexpected base model')
        tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        encoded={role:[{**encode_input(tokenizer,r['text'],cfg['max_sequence_length']),'label':r['label']} for r in records]
                 for role,records in rows.items()}
        dump(out/'selection.json',{role:[{k:r[k] for k in ('source_member','source_line')} for r in records] for role,records in rows.items()})
        dump(out/'input_summary.json',{'class_count':len(labels),'roles':{role:{'records':len(records),'truncated':sum(r['truncated'] for r in records)} for role,records in encoded.items()},
             'input_fields':['chief_complaint','description'],'official_test_read':False,
             'training_sample_class_coverage':len({r['label'] for r in rows['train']}),
             'diagnostic_text_review':'not clinically reviewed; exploratory engineering pilot'})
        del rows
        phase('load_classifier',free_cuda_gib=round(torch.cuda.mem_get_info()[0]/2**30,2))
        model=QwenClassifier.fresh(model_dir,len(labels),train_cfg['lora_rank'],train_cfg['lora_alpha'])
        trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
        before={n:p.detach().cpu().clone() for n,p in trainable.items()}
        dump(out/'environment.json',{'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(),
            'trainable_parameters':sum(p.numel() for p in trainable.values()),'quantization':'NF4 double quantization; BF16 compute; FP32 class head'})
        def tensor_inputs(e):
            ids=torch.tensor([e['input_ids']],dtype=torch.long,device='cuda:0')
            return {'input_ids':ids,'attention_mask':torch.ones_like(ids)}
        def score(records):
            model.eval();result=[]
            with torch.inference_mode():
                for e in records:
                    result.append(model(**tensor_inputs(e)).float().cpu().numpy()[0])
            result=np.asarray(result)
            if result.shape!=(len(records),len(labels)) or not np.isfinite(result).all():
                raise RuntimeError('Missing or invalid class scores')
            return result
        phase('score_untrained_head_reference')
        initial=score(encoded['validation'])
        optimizer=torch.optim.AdamW(trainable.values(),lr=train_cfg['learning_rate'])
        steps=[];accum=train_cfg['gradient_accumulation_steps']
        torch.cuda.reset_peak_memory_stats()
        model.train();phase('train_classifier')
        for step in range(train_cfg['optimizer_steps']):
            tick=time.monotonic();optimizer.zero_grad(set_to_none=True);losses=[]
            for micro in range(accum):
                e=encoded['train'][(step*accum+micro)%len(encoded['train'])]
                logits=model(**tensor_inputs(e))
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor([e['label']],device='cuda:0'))
                if not torch.isfinite(loss): raise RuntimeError('Non-finite class loss')
                losses.append(float(loss.detach()));(loss/accum).backward()
            for family in ('head.','lora_'):
                gradients=[p.grad for n,p in trainable.items() if family in n and p.grad is not None]
                if not gradients or any(not torch.isfinite(g).all() for g in gradients) or not any(torch.count_nonzero(g) for g in gradients):
                    raise RuntimeError('Missing, zero or non-finite head/LoRA gradients')
            norm=float(torch.nn.utils.clip_grad_norm_(trainable.values(),1.))
            if not 0<norm<float('inf'): raise RuntimeError('Invalid gradient norm')
            optimizer.step();torch.cuda.synchronize()
            steps.append({'step':step+1,'loss':sum(losses)/accum,'gradient_norm':norm,'seconds':time.monotonic()-tick})
            dump(out/'steps.json',steps)
            phase('train_classifier',completed_steps=step+1,loss=round(steps[-1]['loss'],5),seconds=round(steps[-1]['seconds'],2))
        changed={family:sum(not torch.equal(before[n],p.detach().cpu()) for n,p in trainable.items() if family in n)
                 for family in ('head.','lora_')}
        if not all(changed.values()): raise RuntimeError('Head and LoRA must both change')
        phase('freeze_and_score',changed_tensors=changed)
        # Fixed-budget checkpoint: no validation-based model selection in this pilot.
        model.eval()
        scores={role:score(encoded[role]) for role in ('validation','calibration_temperature','calibration_conformal')}
        y={role:np.array([r['label'] for r in encoded[role]],dtype=np.int64) for role in encoded}
        np.savez_compressed(out/'development_scores.npz',**scores,**{role+'_y':y[role] for role in scores},initial_validation=initial)
        phase('calibrate')
        decisions=DecisionPipeline.fit(labels,scores['calibration_temperature'],y['calibration_temperature'],
            scores['calibration_conformal'],y['calibration_conformal'],alpha=cfg['conformal_alpha'])
        predicted=decisions.predict(scores['validation'])
        members=predicted['member'];probs=predicted['probabilities'];yv=y['validation']
        metrics={'evaluation_role':'validation','n_evaluation':len(yv),'formal_test_evaluation':False,
            'diagnostics':{'reference_class_count':int(len(np.unique(yv))),
                'predicted_top1_class_count':int(len(np.unique(predicted['order'][:,0]))),
                'top1_collapsed':bool(len(np.unique(yv))>1 and len(np.unique(predicted['order'][:,0]))==1),
                'performance_acceptance':'not_established'},
            'initial_random_head':classification(initial,yv),'trained':classification(scores['validation'],yv),
            'uncalibrated':calibration_metrics(softmax(scores['validation']),yv),
            'calibrated':calibration_metrics(probs,yv),
            'uncertainty':{'alpha':cfg['conformal_alpha'],'empirical_coverage':float(members[np.arange(len(yv)),yv].mean()),
                 'mean_set_size':float(members.sum(axis=1).mean()),'empty_set_rate':float((members.sum(axis=1)==0).mean()),
                 'full_set_rate':float((members.sum(axis=1)==len(labels)).mean()),'needs_review_rate':float(predicted['needs_review'].mean()),
                 'risk_coverage':risk_coverage((predicted['order'][:,0]==yv).astype(int),predicted['max_probability'])},
            'temperature':decisions.scaler.temperature,'conformal':decisions.conformal.to_dict(),
            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
        dump(out/'metrics.json',metrics)
        # Every case retains all class scores/probabilities plus ordering and sets.
        np.savez_compressed(out/'validation_predictions.npz',class_scores=scores['validation'],probabilities=probs,
             order=predicted['order'],prediction_sets=members,entropy=predicted['entropy'],needs_review=predicted['needs_review'])
        phase('save_and_reload_bundle')
        bundle=out/'bundle';model.save_weights(bundle)
        dump(bundle/'labels.json',{'labels':list(labels),'label_sha256':label_hash(labels)})
        dump(bundle/'postprocessors.json',decisions.to_dict())
        dump(bundle/'inference_config.json',{'schema_version':1,'model_dir':str(model_dir),'model_id':metadata['model_id'],
            'base_revision':metadata['revision'],'n_classes':len(labels),'max_sequence_length':cfg['max_sequence_length'],
            'pooling':'last_valid_input_token','lora_rank':train_cfg['lora_rank'],'lora_alpha':train_cfg['lora_alpha'],
            'input_protocol':'chief_complaint + description, no reference label','label_sha256':label_hash(labels)})
        dump(bundle/'base_snapshot_manifest.json',metadata)
        expected={n:p.detach().cpu().clone() for n,p in trainable.items()}
        with torch.no_grad():
            for p in trainable.values():p.zero_()
        model.restore_weights(bundle)
        if any(not torch.equal(expected[n],p.detach().cpu()) for n,p in trainable.items()):
            raise RuntimeError('Head/LoRA reload mismatch')
        restored=DecisionPipeline.from_dict(json.loads((bundle/'postprocessors.json').read_text(encoding='utf-8')))
        rescore=score(encoded['validation'])
        if not np.allclose(rescore,scores['validation'],atol=1e-5,rtol=1e-5): raise RuntimeError('Reloaded logits mismatch')
        repredict=restored.predict(rescore)
        if not np.allclose(repredict['probabilities'],probs,atol=1e-6,rtol=1e-6): raise RuntimeError('Reloaded probability mismatch')
        if not np.array_equal(repredict['order'],predicted['order']) or not np.array_equal(repredict['member'],members):
            raise RuntimeError('Reloaded ranking or set mismatch')
        seal_bundle(bundle);verify_bundle(bundle)
        phase('complete',status='passed',n_classes=len(labels),completed_steps=len(steps),
            engineering_status='passed',performance_status='not_established',
            validation_top1_collapsed=metrics['diagnostics']['top1_collapsed'],
            head_and_lora_reloaded=True,probabilities_rankings_sets_reloaded=True,total_seconds=time.monotonic()-started)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__);dump(out/'status.json',state)
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Failed:',type(error).__name__,'details saved in private run directory',flush=True)
        raise SystemExit(1)
    finally:done.set()


if __name__=='__main__':main()
