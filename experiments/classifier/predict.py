"""Reload a local classifier bundle and write all scores/decisions to private JSONL."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for k,v in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','TOKENIZERS_PARALLELISM':'false'}.items():os.environ[k]=v


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--input',type=Path,required=True,help='Local JSONL: text, or chief_complaint and description')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    bundle=args.bundle.resolve()
    output=(args.output or bundle.parent/('predictions-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'.jsonl')).resolve()
    if not output.is_relative_to((ROOT/'data/private').resolve()):
        raise ValueError('Per-case output must be stored under data/private')
    if output.exists():raise FileExistsError('Refusing to overwrite existing predictions')
    import torch
    from transformers import AutoTokenizer
    from tcm_sd_lab.models.qwen_classifier import QwenClassifier,verify_bundle
    from tcm_sd_lab.models.decisions import DecisionPipeline,label_hash
    from tcm_sd_lab.data.classification import encode_input
    verify_bundle(bundle)
    cfg=json.loads((bundle/'inference_config.json').read_text(encoding='utf-8'))
    decisions=DecisionPipeline.from_dict(json.loads((bundle/'postprocessors.json').read_text(encoding='utf-8')))
    label_data=json.loads((bundle/'labels.json').read_text(encoding='utf-8'))
    if label_data['labels']!=list(decisions.labels) or cfg['label_sha256']!=label_hash(decisions.labels):
        raise ValueError('Inconsistent saved class coordinates')
    manifest=json.loads((Path(cfg['model_dir'])/'snapshot_manifest.json').read_text(encoding='utf-8'))
    if manifest['revision']!=cfg['base_revision'] or manifest['model_id']!=cfg['model_id']:
        raise ValueError('Base snapshot mismatch')
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_dir'],local_files_only=True,trust_remote_code=False)
    model=QwenClassifier.fresh(cfg['model_dir'],cfg['n_classes'],cfg['lora_rank'],cfg['lora_alpha'])
    model.restore_weights(bundle);model.eval()
    count=0
    output.parent.mkdir(parents=True,exist_ok=True)
    with args.input.open(encoding='utf-8') as source,output.open('x',encoding='utf-8') as target,torch.inference_mode():
        for line in source:
            row=json.loads(line)
            text=row.get('text')
            if text is None:
                text='主诉：'+row['chief_complaint']+'\n病史：'+row['description']
            if not isinstance(text,str) or not text.strip():raise ValueError('Expected nonempty local case text')
            e=encode_input(tokenizer,text,cfg['max_sequence_length'])
            ids=torch.tensor([e['input_ids']],dtype=torch.long,device='cuda:0')
            scores=model(ids,torch.ones_like(ids)).float().cpu().numpy()
            decision=decisions.predict(scores)
            order=decision['order'][0];probs=decision['probabilities'][0];member=decision['member'][0]
            result={'row_number':count+1,'label_sha256':cfg['label_sha256'],'class_scores':scores[0].tolist(),
                'probabilities':probs.tolist(),'class_order':order.tolist(),
                'top_candidates':[{'class_index':int(i),'label':decisions.labels[i],'probability':float(probs[i])} for i in order[:3]],
                'prediction_set':[i for i in range(len(member)) if member[i]],
                'entropy':float(decision['entropy'][0]),'needs_review':bool(decision['needs_review'][0]),
                'input_truncated':e['truncated']}
            target.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');count+=1
    print('Prediction rows:',count,'Output:',output,flush=True)


if __name__=='__main__':main()
