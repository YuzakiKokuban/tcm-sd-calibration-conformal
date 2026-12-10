"""Durable full-data QLoRA training, validation, checkpoint resume and TensorBoard."""
import argparse
import importlib
import importlib.metadata
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for k,v in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','WANDB_DISABLED':'true','TOKENIZERS_PARALLELISM':'false'}.items():os.environ[k]=v

from tcm_sd_lab.data.supplemental import load_supplemental
from tcm_sd_lab.training.full_support import (
    atomic_json,read_json,file_hash,epoch_batches,lr_factor,save_checkpoint,load_checkpoint,RunLock,
    resolve_runtime_options,verify_runtime_kernel,collate_encoded,backward_optimizer_batch,
    check_runtime_policy,record_launch,training_class_weights,trainable_parameter_hash,validate_model_identity,
    token_budget_chunks,check_group_gradients,
)


class StopRequested(Exception):pass


def distribution_version(name):
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/qwen35_4b_full.json')
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after-steps',type=int,help='Orderly pause after this global step, for resume verification')
    parser.add_argument('--runtime-profile',choices=('baseline','fla-micro4','fla-micro1','fla-auto8'))
    args=parser.parse_args()
    cfg=read_json(args.config)
    supplemental_rows,supplemental_manifest=load_supplemental(ROOT,cfg.get('supplemental_train'),cfg['data']['split_plan_sha256'])
    effective_train_records=cfg['role_limits']['train']+len(supplemental_rows)
    runtime=resolve_runtime_options(args,required_profile=cfg.get('runtime_profile'))
    kernel_binding=verify_runtime_kernel(runtime)
    if args.resume and args.run_dir is None:parser.error('--resume requires --run-dir')
    out=(args.run_dir or ROOT/'data/private/full-runs'/('qwen35-4b-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))).resolve()
    if not out.is_relative_to((ROOT/'data/private/full-runs').resolve()):raise ValueError('Use a private full-runs directory')
    if args.resume:
        if not out.is_dir() or read_json(out/'config.json')!=cfg:raise ValueError('Resume configuration mismatch')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/'config.json',cfg)
    if supplemental_manifest is not None:check_runtime_policy(out/'supplemental_dataset.json',supplemental_manifest)
    run_lock=RunLock(out/'worker.lock')
    latest=out/'checkpoints/latest.json'
    runtime_policy={
        **runtime,'torch':__import__('torch').__version__,'transformers':importlib.import_module('transformers').__version__,
        'package_versions':{name:distribution_version(name) for name in ('flash-linear-attention','fla-core','triton-windows')},
        'kernel_binding':kernel_binding,'kernel_path_entries':[p for p in sys.path if 'kernel-probe' in p],
        'base_revision':read_json(ROOT/cfg['model_path']/'snapshot_manifest.json')['revision'],
        'triton_default_fp_fusion':os.environ.get('TRITON_DEFAULT_FP_FUSION','unset'),
    }
    check_runtime_policy(out/'runtime_acceleration.json',runtime_policy)
    record_launch(out,args.resume,read_json(latest)['checkpoint'] if latest.exists() else None)
    if args.resume:(out/'stop_requested').unlink(missing_ok=True)
    print('Full training run:',out,flush=True)
    done=threading.Event();stop=threading.Event();stop_reason=['requested']
    state={'epoch':0,'next_batch':0,'global_step':0,'samples_seen':0,'best_macro_f1':-1.,'best_nll':None,
           'bad_epochs':0,'best_checkpoint':None,'pending_validation':False,'early_stopped':False}
    writer=None;optimizer=None;scheduler=None;model=None;identity=None;cuda_ready=False;finalizing=False
    if args.resume and latest.exists():
        name=read_json(latest)['checkpoint'];state=read_json(out/'checkpoints'/name/'metadata.json')['state']
    progress={'run':out.name,'status':'running','phase':'imports','pid':os.getpid(),'total_epochs':cfg['epochs'],
              'train_records':effective_train_records,'validation_records':cfg['role_limits']['validation'],
              'total_steps':math.ceil(effective_train_records/cfg['gradient_accumulation_steps'])*cfg['epochs'],
              'tensorboard_url':cfg['tensorboard_url'],'resumed':args.resume}
    import psutil
    start=time.monotonic();ema=None
    def snapshot(**updates):
        progress.update(updates)
        progress.update(global_step=state['global_step'],epoch=state['samples_seen']/effective_train_records,
            samples_seen=state['samples_seen'],last_update_utc=datetime.now(timezone.utc).isoformat(),
            available_ram_gib=psutil.virtual_memory().available/2**30)
        if ema is not None:
            progress.update(seconds_per_step_ema=ema,eta_training_seconds=max(0,progress['total_steps']-state['global_step'])*ema)
        if cuda_ready:progress.update(gpu_allocated_gib=torch.cuda.memory_allocated()/2**30,
            gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        if optimizer:
            progress.update(lr_lora=optimizer.param_groups[0]['lr'],lr_head=optimizer.param_groups[1]['lr'])
        atomic_json(out/'progress.json',progress)
    def phase(name,**values):
        snapshot(phase=name,**values)
        print('Phase:',name,values,flush=True)
    def check_stop():
        if (out/'stop_requested').exists():stop_reason[0]='user_stop';stop.set()
        if stop.is_set():raise StopRequested(stop_reason[0])
    def watch():
        low=0
        while not done.wait(5):
            low=low+1 if psutil.virtual_memory().available<1024*2**20 else 0
            if low>=3:stop_reason[0]='low_system_ram';stop.set()
    threading.Thread(target=watch,daemon=True).start()
    snapshot()
    try:
        import numpy as np
        import torch
        from torch.utils.tensorboard import SummaryWriter
        from transformers import AutoTokenizer
        from tcm_sd_lab.data.classification import load_development,encode_input,prediction_identity
        from tcm_sd_lab.models.qwen_classifier import QwenClassifier,seal_bundle,verify_bundle
        from tcm_sd_lab.models.decisions import DecisionPipeline,label_hash
        from tcm_sd_lab.evaluation.metrics import classification,calibration_metrics,logit_nll,softmax
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.set_num_threads(4);torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
        torch.cuda.set_per_process_memory_fraction(.90);cuda_ready=True
        if os.name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        tb=ROOT/cfg['tensorboard_root']/out.name
        writer=SummaryWriter(str(tb),purge_step=state['global_step']+1 if args.resume else None,flush_secs=5)
        for role,count in cfg['role_limits'].items():
            writer.add_scalar('dataset/'+role+'_records',effective_train_records if role=='train' else count,state['global_step'])
        writer.add_scalar('dataset/frozen_train_records',cfg['role_limits']['train'],state['global_step'])
        writer.add_scalar('dataset/supplemental_train_records',len(supplemental_rows),state['global_step'])
        training_description='all frozen training records'
        if supplemental_manifest is not None:
            training_description+=' + supplemental records (exploratory, per author claims; source and LLM rewriting not independently verified)'
        writer.add_text('run/description',Path(cfg['model_path']).name+' / '+training_description+' / NF4 LoRA + 148-way classifier',state['global_step'])
        data=cfg['data'];source=ROOT/Path(data['split_plan']).parent
        archive=source/'TCM_SD_train_dev.zip'
        if file_hash(archive)!=data['archive_sha256'] or file_hash(ROOT/data['split_plan'])!=data['split_plan_sha256']:
            raise ValueError('Frozen data version mismatch')
        model_dir=ROOT/cfg['model_path'];metadata=read_json(model_dir/'snapshot_manifest.json')
        validate_model_identity(cfg,metadata)
        cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        cache=out/'prepared.pt';cache_manifest=out/'prepared_manifest.json'
        cache_identity={'config_sha256':cfg_hash,'base_revision':metadata['revision']}
        cached=cache.exists() and cache_manifest.exists()
        if cached:
            manifest=read_json(cache_manifest)
            if manifest['identity']!=cache_identity or manifest['sha256']!=file_hash(cache):raise ValueError('Prepared cache mismatch')
            prepared=torch.load(cache,map_location='cpu',weights_only=True)
            labels=tuple(prepared['labels']);encoded=prepared['encoded']
            phase('cached_data_loaded',training_records=len(encoded['train']))
        else:
            phase('prepare_all_training_data')
            limits={r:cfg['role_limits'][r] for r in ('train','validation')}
            rows,labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],limits,cfg['seed'],input_fields=cfg.get('input_fields'))
            if supplemental_manifest is not None and tuple(labels)!=tuple(supplemental_manifest['labels']):
                raise ValueError('Supplemental label coordinate mismatch')
            rows['train'].extend(supplemental_rows)
            if len(labels)!=cfg['n_classes']:raise ValueError('Expected 148 training classes')
            encoded={}
            for role,records in rows.items():
                encoded[role]=[]
                for i,row in enumerate(records,1):
                    encoded[role].append({**encode_input(tokenizer,row['text'],cfg['max_sequence_length']),'label':row['label']})
                    if supplemental_manifest is not None and encoded[role][-1]['truncated']!=0:
                        raise ValueError('Truncated '+role+' input in supplemental training run')
                    if i%128==0:phase('tokenize_'+role,prepared_records=i,preparation_total=len(records));check_stop()
            del rows
        if len(labels)!=cfg['n_classes']:raise ValueError('Expected 148 training classes')
        if supplemental_manifest is not None:
            if tuple(labels)!=tuple(supplemental_manifest['labels']):raise ValueError('Supplemental label coordinate mismatch')
            for role in ('train','validation'):
                if any(e['truncated']!=0 for e in encoded[role]):
                    raise ValueError('Truncated '+role+' input in supplemental training run')
        if len(encoded['train'])!=effective_train_records or len(encoded['validation'])!=cfg['role_limits']['validation']:
            raise ValueError('Full dataset count mismatch')
        if not cached or supplemental_manifest is not None:
            summary={role:{'records':len(records),'truncated':sum(e['truncated'] for e in records)} for role,records in encoded.items()}
            input_summary={'roles':summary,'n_classes':len(labels),'input_fields':cfg.get('input_fields',['chief_complaint','description']),
                'official_test_read':False,'diagnostic_text_review':'not clinically reviewed; input protocol limitation retained'}
            if supplemental_manifest is not None:
                input_summary.update(source_counts={'frozen_train_records':cfg['role_limits']['train'],
                    'supplemental_train_records':len(supplemental_rows),'frozen_validation_records':cfg['role_limits']['validation']},
                    supplemental_provenance=supplemental_manifest['provenance'])
            atomic_json(out/'input_summary.json',input_summary)
        if not cached:
            torch.save({'labels':list(labels),'encoded':encoded},out/'prepared.tmp')
            (out/'prepared.tmp').replace(cache)
            atomic_json(cache_manifest,{'identity':cache_identity,'sha256':file_hash(cache)})
        identity={**cache_identity,'label_sha256':label_hash(labels)}
        atomic_json(out/'identity.json',identity)
        loss_policy=cfg.get('training_loss','cross_entropy')
        train_y=[row['label'] for row in encoded['train']]
        class_weights=training_class_weights(train_y,len(labels),loss_policy)
        order_hashes={}
        for role in ('train','validation'):
            digest=hashlib.sha256()
            for row in encoded[role]:
                digest.update(json.dumps([row['input_ids'],row['label']],separators=(',',':')).encode()+b'\n')
            order_hashes[role]=digest.hexdigest()
        check_runtime_policy(out/'training_objective.json',{
            'policy':loss_policy,'weight_source':'train_only','labels':list(labels),
            'train_counts':torch.bincount(torch.tensor(train_y),minlength=len(labels)).tolist(),
            'class_weights':class_weights.tolist(),'reduction':'sum(weight_y * cross_entropy) / optimizer_batch_size',
            'normalization':'mean weight over training examples = 1',
            'relative_weight_formula':'clip(sqrt(median(train_counts) / class_count), 0.5, 3.0)' if loss_policy!='cross_entropy' else '1',
            'encoded_order_sha256':order_hashes,
        })
        class_weights=class_weights.to('cuda:0') if loss_policy!='cross_entropy' else None
        phase('load_classifier',free_cuda_gib=torch.cuda.mem_get_info()[0]/2**30)
        model=QwenClassifier.fresh(model_dir,len(labels),cfg['lora_rank'],cfg['lora_alpha'],
            attention=runtime['attention'],gradient_checkpointing=runtime['gradient_checkpointing'])
        # Small fresh head initialization avoids inheriting the collapsed pilot.
        with torch.no_grad():model.head.weight.normal_(0.,.002);model.head.bias.zero_()
        check_runtime_policy(out/'initialization.json',{
            'seed':cfg['seed'],'base_revision':metadata['revision'],
            'trainable_parameters_sha256':trainable_parameter_hash(model),
            'torch_rng_sha256':hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            'cuda_rng_sha256':[hashlib.sha256(rng.cpu().numpy().tobytes()).hexdigest() for rng in torch.cuda.get_rng_state_all()],
        })
        lora=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]
        head=list(model.head.parameters())
        optimizer=torch.optim.AdamW([{'params':lora,'lr':cfg['lr_lora']},{'params':head,'lr':cfg['lr_head']}],weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:lr_factor(s,cfg['warmup_steps'],progress['total_steps']))
        def extra_state():
            return {'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate()}
        def checkpoint(is_best=False):
            name=save_checkpoint(out/'checkpoints',model,extra_state(),state,identity,keep=cfg['keep_checkpoints'],is_best=is_best)
            snapshot(checkpoint=name);writer.flush()
            return name
        if args.resume and latest.exists():
            name=read_json(latest)['checkpoint'];state,extra=load_checkpoint(out/'checkpoints',name,model,identity)
            optimizer.load_state_dict(extra['optimizer']);scheduler.load_state_dict(extra['scheduler'])
            torch.set_rng_state(extra['torch_rng']);torch.cuda.set_rng_state_all(extra['cuda_rng']);random.setstate(extra['python_rng'])
            phase('resumed',resumed_from=name,restored_optimizer=True,restored_scheduler=True,restored_rng=True)
            atomic_json(out/'resume_verification.json',{'global_step':state['global_step'],'samples_seen':state['samples_seen'],
                'epoch':state['epoch'],'next_batch':state['next_batch'],'optimizer_states':len(optimizer.state),
                'scheduler_last_epoch':scheduler.last_epoch,'checkpoint_verified':True})
        atomic_json(out/'environment.json',{'python':sys.version,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
            'trainable_parameters':sum(p.numel() for p in (*lora,*head)),'model_revision':metadata['revision']})
        def inputs(records):
            return collate_encoded(records,tokenizer.pad_token_id,'cuda:0')
        def score(records,role):
            model.eval();result=[];phase('score_'+role,scored_records=0,score_total=len(records))
            chunks=token_budget_chunks(records,runtime['score_batch_size'],runtime.get('score_max_padded_tokens'))
            scored_count=0;last_reported=0
            with torch.inference_mode():
                for chunk in chunks:
                    result.extend(model(**inputs(chunk)).float().cpu().numpy())
                    scored_count+=len(chunk)
                    if scored_count==len(records) or scored_count-last_reported>=64:
                        snapshot(scored_records=scored_count);last_reported=scored_count
                    check_stop()
            result=np.asarray(result)
            if result.shape!=(len(records),len(labels)) or not np.isfinite(result).all():raise RuntimeError('Invalid full class scores')
            return result
        torch.cuda.reset_peak_memory_stats()
        while (state['epoch']<cfg['epochs'] or state['pending_validation']) and not state['early_stopped']:
            if state['pending_validation']:
                val_scores=score(encoded['validation'],'validation')
                val_y=np.array([r['label'] for r in encoded['validation']],dtype=np.int64)
                result=classification(val_scores,val_y);nll=logit_nll(val_scores,val_y)
                selected=result['macro_f1']>state['best_macro_f1']+cfg['min_delta']
                if abs(result['macro_f1']-state['best_macro_f1'])<=cfg['min_delta'] and state['best_nll'] is not None:
                    selected=nll<state['best_nll']-1e-6
                if selected:state.update(best_macro_f1=result['macro_f1'],best_nll=nll,bad_epochs=0)
                else:state['bad_epochs']+=1
                state['pending_validation']=False
                state['early_stopped']=state['bad_epochs']>=cfg['patience']
                state['last_validation']={'macro_f1':result['macro_f1'],'accuracy':result['accuracy'],'nll':nll,
                    'predicted_classes':int(len(np.unique(val_scores.argmax(axis=1))))}
                atomic_json(out/f"validation-epoch-{state['epoch']}.json",{'classification':result,'nll':nll,'selected':selected,'n':len(val_y)})
                for k,v in state['last_validation'].items():writer.add_scalar('validation/'+k,v,state['global_step'])
                phase('validation_complete',validation=state['last_validation'],early_stopped=state['early_stopped'])
                checkpoint(is_best=selected);check_stop();continue
            model.train();batches=epoch_batches(len(encoded['train']),cfg['gradient_accumulation_steps'],cfg['seed'],state['epoch'])
            phase('train',epoch_index=state['epoch'])
            for batch_index in range(state['next_batch'],len(batches)):
                tick=time.monotonic();batch=batches[batch_index];optimizer.zero_grad(set_to_none=True)
                mean_loss=backward_optimizer_batch(model,[encoded['train'][i] for i in batch],
                    runtime['train_micro_batch'],tokenizer.pad_token_id,'cuda:0',class_weights=class_weights,
                    max_padded_tokens=runtime.get('train_max_padded_tokens'))
                check_group_gradients((lora,head))
                norm=float(torch.nn.utils.clip_grad_norm_([*lora,*head],1.))
                if not 0<norm<float('inf'):raise RuntimeError('Invalid gradient norm')
                optimizer.step();scheduler.step();torch.cuda.synchronize()
                state['global_step']+=1;state['samples_seen']+=len(batch);state['next_batch']=batch_index+1
                if state['next_batch']==len(batches):state.update(epoch=state['epoch']+1,next_batch=0,pending_validation=True)
                seconds=time.monotonic()-tick;ema=seconds if ema is None else .9*ema+.1*seconds
                entry={'step':state['global_step'],'samples_seen':state['samples_seen'],'loss':mean_loss,'seconds':seconds,
                       'samples_per_second':len(batch)/seconds,'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                       'available_ram_gib':psutil.virtual_memory().available/2**30,
                       'gradient_norm':norm,'lr_lora':optimizer.param_groups[0]['lr'],'lr_head':optimizer.param_groups[1]['lr']}
                with (out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(entry,allow_nan=False)+'\n')
                for tag,value in {'train/loss':mean_loss,'train/gradient_norm':norm,'train/lr_lora':entry['lr_lora'],
                    'train/lr_head':entry['lr_head'],'progress/epoch':state['samples_seen']/len(encoded['train']),
                    'progress/optimizer_step':state['global_step'],'progress/samples_seen':state['samples_seen'],
                    'progress/train_percent':100*state['global_step']/progress['total_steps'],'speed/seconds_per_update':seconds,
                    'speed/eta_training_hours':max(0,progress['total_steps']-state['global_step'])*ema/3600,
                    'resources/gpu_allocated_gib':torch.cuda.memory_allocated()/2**30,
                    'resources/available_ram_gib':psutil.virtual_memory().available/2**30}.items():writer.add_scalar(tag,value,state['global_step'])
                snapshot(phase='train',loss=mean_loss,gradient_norm=norm)
                if state['global_step']%cfg['checkpoint_every_steps']==0 or state['pending_validation']:checkpoint()
                if state['global_step']%5==0 or state['global_step']<=3:print('Training:',entry,flush=True)
                if args.stop_after_steps and state['global_step']>=args.stop_after_steps:
                    stop_reason[0]='resume_verification_pause';stop.set()
                check_stop()
        finalizing=True
        phase('freeze_best_model')
        if not state['best_checkpoint']:raise RuntimeError('No validated checkpoint was selected')
        load_checkpoint(out/'checkpoints',state['best_checkpoint'],model,identity)
        model.requires_grad_(False);model.eval()
        best_validation=score(encoded['validation'],'selected_validation')
        cal_limits={r:cfg['role_limits'][r] for r in ('calibration_temperature','calibration_conformal')}
        phase('prepare_independent_calibration')
        cal_rows,cal_labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],cal_limits,cfg['seed'],input_fields=cfg.get('input_fields'))
        if tuple(cal_labels)!=labels:raise ValueError('Calibration label coordinate mismatch')
        for role,records in cal_rows.items():
            encoded[role]=[{**encode_input(tokenizer,r['text'],cfg['max_sequence_length']),'label':r['label']} for r in records]
        del cal_rows
        cal_scores={r:score(encoded[r],r) for r in cal_limits}
        targets={r:np.array([e['label'] for e in encoded[r]],dtype=np.int64) for r in (*cal_limits,'validation')}
        decisions=DecisionPipeline.fit(labels,cal_scores['calibration_temperature'],targets['calibration_temperature'],
            cal_scores['calibration_conformal'],targets['calibration_conformal'],alpha=cfg['conformal_alpha'])
        prediction=decisions.predict(best_validation);members=prediction['member'];yv=targets['validation']
        metrics={'evaluation_role':'model_selection_validation_not_test','n':len(yv),
            'classification':classification(best_validation,yv),'uncalibrated':calibration_metrics(softmax(best_validation),yv),
            'calibrated':calibration_metrics(prediction['probabilities'],yv),
            'conformal':decisions.conformal.to_dict(),'empirical_coverage':float(members[np.arange(len(yv)),yv].mean()),
            'mean_set_size':float(members.sum(axis=1).mean()),'temperature':decisions.scaler.temperature,
            'validation_predicted_classes':int(len(np.unique(prediction['order'][:,0]))),'official_test_read':False}
        atomic_json(out/'final_development_metrics.json',metrics)
        np.savez_compressed(out/'validation_predictions.npz',class_scores=best_validation,probabilities=prediction['probabilities'],
            class_order=prediction['order'],prediction_sets=members,entropy=prediction['entropy'],needs_review=prediction['needs_review'])
        np.savez_compressed(out/'calibration_predictions.npz',
            temp_scores=cal_scores['calibration_temperature'],temp_y=targets['calibration_temperature'],
            conformal_scores=cal_scores['calibration_conformal'],conformal_y=targets['calibration_conformal'])
        identity_rows,identity_labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],
            {'validation':len(encoded['validation'])},cfg['seed'],input_fields=cfg.get('input_fields'))
        if identity_labels!=labels:raise ValueError('Prediction identity label mismatch')
        atomic_json(out/'prediction_identity.json',prediction_identity(identity_rows['validation']))
        bundle=out/'bundle';model.save_weights(bundle)
        atomic_json(bundle/'labels.json',{'labels':list(labels),'label_sha256':label_hash(labels)})
        atomic_json(bundle/'postprocessors.json',decisions.to_dict())
        atomic_json(bundle/'inference_config.json',{'schema_version':1,'model_dir':str(model_dir),'model_id':metadata['model_id'],
            'base_revision':metadata['revision'],'n_classes':len(labels),'max_sequence_length':cfg['max_sequence_length'],
            'pooling':'last_valid_input_token','lora_rank':cfg['lora_rank'],'lora_alpha':cfg['lora_alpha'],
            'input_protocol':' + '.join(cfg.get('input_fields',['chief_complaint','description']))+', no reference label',
            'input_fields':cfg.get('input_fields',['chief_complaint','description']),'label_sha256':label_hash(labels)})
        atomic_json(bundle/'base_snapshot_manifest.json',metadata);seal_bundle(bundle);verify_bundle(bundle)
        phase('complete',status='completed',best_macro_f1=state['best_macro_f1'],best_checkpoint=state['best_checkpoint'],
            elapsed_this_process_seconds=time.monotonic()-start)
    except StopRequested as error:
        if model is not None and optimizer is not None and identity is not None and not finalizing:checkpoint()
        phase('stopped',status='stopped',reason=str(error))
    except Exception as error:
        phase('failed',status='failed',error_type=type(error).__name__)
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Training failed:',type(error).__name__,'Details in private run directory',flush=True)
        raise SystemExit(1)
    finally:
        done.set()
        if writer is not None:writer.close()
        if os.name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        run_lock.release()


if __name__=='__main__':main()
