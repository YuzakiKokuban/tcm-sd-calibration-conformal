"""Local NF4 Qwen + LoRA backbone with a separately persisted FP32 class head."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


def pool_last_valid(hidden,attention_mask):
    if hidden.ndim!=3 or hidden.shape[:2]!=attention_mask.shape or (attention_mask.sum(dim=1)<1).any():
        raise ValueError('Nonempty aligned right-padded inputs are required')
    if (attention_mask[:,1:]>attention_mask[:,:-1]).any():raise ValueError('Only right padding is supported')
    positions=attention_mask.long().sum(dim=1)-1
    return hidden[torch.arange(hidden.shape[0],device=hidden.device),positions]


class QwenClassifier(nn.Module):
    def __init__(self, adapter_model, n_classes):
        super().__init__()
        self.adapter_model=adapter_model
        hidden_size=adapter_model.get_base_model().config.text_config.hidden_size
        self.head=nn.Linear(hidden_size,n_classes,dtype=torch.float32).to('cuda:0')

    def forward(self,input_ids,attention_mask):
        if input_ids.shape!=attention_mask.shape or (attention_mask.sum(dim=1)<1).any():
            raise ValueError('Nonempty aligned right-padded inputs are required')
        if (attention_mask[:,1:]>attention_mask[:,:-1]).any():
            raise ValueError('Only right padding is supported')
        # Bypass the vocabulary projection: no generated answer or reference label
        # is part of the input, and no language-model loss is evaluated.
        hidden=self.adapter_model.get_base_model().model(
            input_ids=input_ids,attention_mask=attention_mask,use_cache=False).last_hidden_state
        pooled=pool_last_valid(hidden,attention_mask)
        return self.head(pooled.float())

    @classmethod
    def fresh(cls,model_dir,n_classes,rank=8,alpha=16,attention='sdpa',gradient_checkpointing=True):
        from transformers import BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
        from peft import LoraConfig,get_peft_model
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        base=Qwen3_5ForConditionalGeneration.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,quantization_config=quant,device_map={'':'cuda:0'},attn_implementation=attention)
        base.requires_grad_(False)
        base.config.use_cache=False
        base.config.text_config.use_cache=False
        if gradient_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model=get_peft_model(base,LoraConfig(r=rank,lora_alpha=alpha,lora_dropout=0,
            target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'))
        result=cls(model,n_classes)
        if any(p.requires_grad and 'lora_' not in n and not n.startswith('head.') for n,p in result.named_parameters()):
            raise RuntimeError('Unexpected trainable base parameters')
        return result

    def save_weights(self,folder):
        from safetensors.torch import save_file
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        self.adapter_model.save_pretrained(folder/'adapter',safe_serialization=True)
        save_file({k:v.detach().cpu().contiguous() for k,v in self.head.state_dict().items()},str(folder/'head.safetensors'))

    def restore_weights(self,folder):
        from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
        from safetensors.torch import load_file
        folder=Path(folder)
        state=load_peft_weights(str(folder/'adapter'),device='cpu')
        result=set_peft_model_state_dict(self.adapter_model,state)
        if result.unexpected_keys: raise ValueError('Unexpected saved adapter keys')
        self.head.load_state_dict(load_file(str(folder/'head.safetensors')),strict=True)


def seal_bundle(folder):
    folder=Path(folder)
    hashes={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file() and p.name!='bundle_sha256.json'}
    (folder/'bundle_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')


def verify_bundle(folder):
    folder=Path(folder).resolve()
    hashes=json.loads((folder/'bundle_sha256.json').read_text(encoding='utf-8'))
    for name,digest in hashes.items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Bundle integrity mismatch')
    required={'head.safetensors','labels.json','postprocessors.json','inference_config.json','adapter/adapter_model.safetensors'}
    if not required<=hashes.keys(): raise ValueError('Incomplete inference bundle')
