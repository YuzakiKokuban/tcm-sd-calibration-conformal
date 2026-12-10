"""Deterministic batching and atomic, identity-checked training checkpoints."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid


class RunLock:
    """OS-backed exclusive worker lock; automatically released on process exit."""
    def __init__(self,path):
        self.stream=Path(path).open('a+b')
        try:
            if self.stream.seek(0,2)==0:self.stream.write(b'0');self.stream.flush()
            self.stream.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close();self.stream=None
            raise RuntimeError('Another training worker already holds this run') from None

    def release(self):
        if self.stream is not None:self.stream.close();self.stream=None

    def __enter__(self):return self
    def __exit__(self,*args):self.release()
    def __del__(self):self.release()


def atomic_json(path,value):
    path=Path(path)
    payload=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    temporary.write_text(payload,encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(path);break
        except PermissionError:
            if attempt==9:raise
            time.sleep(.01*(attempt+1))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def epoch_batches(n,accumulation,seed,epoch):
    if n<1 or accumulation<1 or epoch<0:raise ValueError('Invalid epoch dimensions')
    order=list(range(n));random.Random(seed+epoch).shuffle(order)
    return [order[start:start+accumulation] for start in range(0,n,accumulation)]


def resolve_runtime_options(args,required_profile=None):
    profile=getattr(args,'runtime_profile',None)
    if getattr(args,'resume',False) and profile is None:
        raise ValueError('Resume requires an explicit runtime profile')
    profile=profile or 'baseline'
    if profile not in ('baseline','fla-micro4','fla-micro1','fla-auto8'):raise ValueError('Unknown runtime profile')
    if required_profile is not None and profile!=required_profile:
        raise ValueError('Runtime profile does not match the experiment configuration')
    if profile=='fla-auto8':
        return {
            'profile':'fla-auto8','train_micro_batch':8,'train_max_padded_tokens':3200,
            'score_batch_size':1,'attention':'sdpa','gradient_checkpointing':True,'kernel':'fla',
        }
    return {
        'profile':profile,'train_micro_batch':4 if profile=='fla-micro4' else 1,
        'score_batch_size':1,'attention':'sdpa','gradient_checkpointing':True,
        'kernel':'fla' if profile.startswith('fla-') else 'pytorch',
    }


def validate_model_identity(config,metadata):
    supported={'models/Qwen3.5-0.8B':'Qwen/Qwen3.5-0.8B',
               'models/Qwen3.5-2B':'Qwen/Qwen3.5-2B',
               'models/Qwen3.5-4B':'Qwen/Qwen3.5-4B',
               'models/Qwen3.5-9B':'Qwen/Qwen3.5-9B'}
    expected=supported.get(config['model_path'])
    if expected is None or metadata.get('model_id')!=expected:
        raise ValueError('Unexpected base model or snapshot identity mismatch')
    return expected


def verify_runtime_kernel(options):
    if options['kernel']=='pytorch':
        if any('kernel-probe' in p for p in sys.path):
            raise RuntimeError('Baseline profile must not activate the isolated kernel site')
        return 'torch'
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    binding=next((cell.cell_contents.__module__ for cell in torch_chunk_gated_delta_rule.__closure__ or []
                  if callable(cell.cell_contents) and getattr(cell.cell_contents,'__module__','').startswith('fla.')),None)
    if binding is None:raise RuntimeError('FLA profile did not bind the optimized gated-delta kernel')
    return binding


def collate_encoded(records,pad_id,device):
    import torch
    if not records or any(not row['input_ids'] for row in records):raise ValueError('Nonempty encoded records are required')
    width=max(len(row['input_ids']) for row in records)
    ids=torch.full((len(records),width),pad_id,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for index,row in enumerate(records):
        length=len(row['input_ids'])
        ids[index,:length]=torch.tensor(row['input_ids'],dtype=torch.long)
        mask[index,:length]=1
    return {'input_ids':ids.to(device),'attention_mask':mask.to(device)}


def training_class_weights(train_y,n_classes,policy):
    import torch
    y=torch.as_tensor(train_y)
    if (not isinstance(n_classes,int) or n_classes<2 or y.ndim!=1 or not y.numel()
            or y.dtype not in (torch.int32,torch.int64) or torch.any((y<0)|(y>=n_classes))):
        raise ValueError('Expected training class indices')
    counts=torch.bincount(y,minlength=n_classes).double()
    if torch.any(counts==0):raise ValueError('Every class must occur in training')
    if policy=='cross_entropy':return torch.ones(n_classes,dtype=torch.float32)
    if policy!='capped_inverse_sqrt':raise ValueError('Unknown training loss policy')
    relative=(torch.quantile(counts,.5)/counts).sqrt().clamp(.5,3.)
    return (relative/(relative*counts).sum()*counts.sum()).float()


def trainable_parameter_hash(model):
    import torch
    digest=hashlib.sha256()
    for name,param in sorted(model.named_parameters()):
        if not param.requires_grad:continue
        value=param.detach().cpu().contiguous()
        digest.update(json.dumps([name,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def token_budget_chunks(records,max_batch_size,max_padded_tokens=None):
    if not isinstance(max_batch_size,int) or isinstance(max_batch_size,bool) or max_batch_size<1:
        raise ValueError('Invalid micro-batch size')
    if max_padded_tokens is not None and (not isinstance(max_padded_tokens,int) or isinstance(max_padded_tokens,bool) or max_padded_tokens<1):
        raise ValueError('Invalid max_padded_tokens budget')
    records=list(records)
    if max_batch_size==1 or max_padded_tokens is None:
        return [records[start:start+max_batch_size] for start in range(0,len(records),max_batch_size)]
    chunks=[];current=[];current_max=0
    for row in records:
        length=len(row['input_ids'])
        candidate_max=max(current_max,length)
        if current and (len(current)>=max_batch_size or (len(current)+1)*candidate_max>max_padded_tokens):
            chunks.append(current);current=[row];current_max=length
        else:
            current.append(row);current_max=candidate_max
    if current:chunks.append(current)
    return chunks


def check_group_gradients(param_groups):
    import torch
    for params in param_groups:
        gradients=[p.grad for p in params if p.grad is not None]
        if not gradients:
            raise RuntimeError('Missing, zero or non-finite head/LoRA gradients')
        norm=float(torch.nn.utils.get_total_norm(gradients))
        if not (0.<norm<float('inf')):
            raise RuntimeError('Missing, zero or non-finite head/LoRA gradients')


def backward_optimizer_batch(model,records,micro_batch_size,pad_id,device,class_weights=None,max_padded_tokens=None):
    import torch
    # When token-budget dynamic batching is active on 16GB Windows WDDM, cap multi-sample chunks at 2400 padded tokens
    # and release transient oversized caching-allocator blocks (>9.5 GiB) immediately after outlier long-sequence backward passes
    # so desktop GUI apps + reserved cache never spill into slow WDDM PCIe shared system memory.
    effective_budget=min(max_padded_tokens,2400) if (max_padded_tokens is not None and str(device).startswith('cuda')) else max_padded_tokens
    chunks=token_budget_chunks(records,micro_batch_size,effective_budget)
    losses=[]
    is_cuda=str(device).startswith('cuda') and torch.cuda.is_available()
    vram_soft_cap=int(9.5*(2**30))
    for chunk in chunks:
        logits=model(**collate_encoded(chunk,pad_id,device))
        targets=torch.tensor([row['label'] for row in chunk],dtype=torch.long,device=device)
        loss=torch.nn.functional.cross_entropy(logits,targets,weight=class_weights,reduction='none')
        if not torch.isfinite(loss).all():raise RuntimeError('Non-finite loss')
        (loss.sum()/len(records)).backward()
        losses.extend(loss.detach().float().cpu().tolist())
        del logits,targets,loss
        if is_cuda and torch.cuda.memory_reserved()>vram_soft_cap:
            torch.cuda.empty_cache()
    return sum(losses)/len(records)


def lr_factor(step,warmup,total):
    if total<1 or warmup<0 or warmup>=total:raise ValueError('Invalid schedule')
    if step<warmup:return (step+1)/warmup
    fraction=min(1.,max(0.,(step-warmup)/(total-warmup)))
    return .5*(1+math.cos(math.pi*fraction))


def file_hash(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check_runtime_policy(path,policy):
    path=Path(path)
    if path.exists() and read_json(path)!=policy:raise ValueError('Runtime policy changed within this run')
    if not path.exists():atomic_json(path,policy)


def record_launch(root,resumed,source_checkpoint):
    root=Path(root);record={'launched_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'resumed':resumed,'source_checkpoint':source_checkpoint}
    if source_checkpoint is not None:
        if Path(source_checkpoint).name!=source_checkpoint:raise ValueError('Invalid source checkpoint')
        source=root/'checkpoints'/source_checkpoint
        record['source_metadata_sha256']=file_hash(source/'metadata.json')
        record['source_training_sha256']=file_hash(source/'training.pt')
    name=record['launched_at'].replace(':','').replace('-','')+'-'+str(record['pid'])+'.json'
    atomic_json(root/'launches'/name,record)
    return record


def save_checkpoint(root,model,extra,state,identity,keep=3,is_best=False):
    import torch
    if keep<1:raise ValueError('At least one recent checkpoint is required')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    name=f"step-{state['global_step']:08d}-"+uuid.uuid4().hex[:8]
    staging=root/('.pending-'+name);staging.mkdir(exist_ok=False)
    saved_state=dict(state)
    if is_best:saved_state['best_checkpoint']=name
    model.save_weights(staging/'weights')
    torch.save(extra,staging/'training.pt')
    atomic_json(staging/'metadata.json',{'identity':identity,'state':saved_state,
                'saved_at':datetime.now(timezone.utc).isoformat()})
    hashes={p.relative_to(staging).as_posix():file_hash(p) for p in staging.rglob('*') if p.is_file()}
    atomic_json(staging/'checksums.json',hashes)
    staging.rename(root/name)
    atomic_json(root/'latest.json',{'checkpoint':name})
    if is_best:
        state['best_checkpoint']=name
        atomic_json(root/'best.json',{'checkpoint':name})
    protected={name,state.get('best_checkpoint')}
    checkpoints=sorted((p for p in root.glob('step-*') if p.is_dir()),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for p in checkpoints[keep:]:
        if p.name not in protected:
            target=p.resolve()
            if target.parent!=root or not target.name.startswith('step-'):raise ValueError('Unsafe cleanup path')
            shutil.rmtree(target)
    return name


def load_checkpoint(root,name,model,identity):
    import torch
    root=Path(root).resolve();folder=(root/name).resolve()
    if folder.parent!=root or not folder.name.startswith('step-'):raise ValueError('Invalid checkpoint path')
    hashes=read_json(folder/'checksums.json')
    if not {'metadata.json','training.pt'}<=hashes.keys():raise ValueError('Incomplete checkpoint')
    for relative,digest in hashes.items():
        path=(folder/relative).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or file_hash(path)!=digest:
            raise ValueError('Checkpoint integrity mismatch')
    metadata=read_json(folder/'metadata.json')
    if metadata['identity']!=identity:raise ValueError('Checkpoint dataset/model/config/label identity mismatch')
    extra=torch.load(folder/'training.pt',map_location='cpu',weights_only=True)
    model.restore_weights(folder/'weights')
    return metadata['state'],extra
