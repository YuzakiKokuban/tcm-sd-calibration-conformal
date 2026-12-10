"""Aggregate-only error analysis for the frozen final Qwen classifier predictions."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))

from tcm_sd_lab.training.full_support import atomic_json,read_json,file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,default=ROOT/'data/private/full-runs/qwen35-4b-full-20261204')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run=args.reference_run.resolve();cfg=read_json(run/'config.json');data=cfg['data']
    out=(args.output or ROOT/'data/private/error-analysis'/('qwen4b-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))).resolve()
    if not out.is_relative_to((ROOT/'data/private/error-analysis').resolve()):raise ValueError('Use a private error-analysis directory')
    out.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from tcm_sd_lab.data.classification import load_development,prediction_identity
    from tcm_sd_lab.models.decisions import DecisionPipeline
    from tcm_sd_lab.evaluation.metrics import classification,calibration_metrics,softmax,error_analysis
    from tcm_sd_lab.uncertainty.selective import risk_coverage

    source=ROOT/Path(data['split_plan']).parent;archive=source/'TCM_SD_train_dev.zip'
    if file_hash(archive)!=data['archive_sha256'] or file_hash(ROOT/data['split_plan'])!=data['split_plan_sha256']:
        raise ValueError('Frozen data version mismatch')
    limits={role:cfg['role_limits'][role] for role in ('train','validation')}
    rows,labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],limits,cfg['seed'])
    if read_json(run/'bundle/labels.json')['labels']!=list(labels):raise ValueError('Prediction label coordinates mismatch')
    if read_json(run/'prediction_identity.json')!=prediction_identity(rows['validation']):raise ValueError('Prediction row identity mismatch')
    y=np.array([row['label'] for row in rows['validation']],dtype=np.int64)
    train_counts=np.bincount([row['label'] for row in rows['train']],minlength=len(labels))
    saved=np.load(run/'validation_predictions.npz');scores=saved['class_scores']
    decision=DecisionPipeline.from_dict(read_json(run/'bundle/postprocessors.json'))
    replay=decision.predict(scores)
    np.testing.assert_array_equal(replay['probabilities'],saved['probabilities'])
    np.testing.assert_array_equal(replay['order'],saved['class_order'])
    np.testing.assert_array_equal(replay['member'],saved['prediction_sets'])
    predicted=saved['class_order'][:,0];probabilities=saved['probabilities'];member=saved['prediction_sets']
    result={'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),'evaluation_role':'model_selection_validation_not_test',
        'official_test_read':False,'n':len(y),'classification':classification(scores,y),
        'uncalibrated':calibration_metrics(softmax(scores),y),'calibrated':calibration_metrics(probabilities,y),
        'error_analysis':error_analysis(y,predicted,train_counts,labels,bins=(20,100,500)),
        'risk_coverage':risk_coverage((predicted==y).astype(int),probabilities.max(axis=1)),
        'conformal':{'coverage':float(member[np.arange(len(y)),y].mean()),'mean_set_size':float(member.sum(axis=1).mean()),
            'singleton_rate':float((member.sum(axis=1)==1).mean()),'empty_set_rate':float((member.sum(axis=1)==0).mean()),
            'needs_review_rate':float((member.sum(axis=1)!=1).mean()),'alpha':decision.conformal.alpha}}
    atomic_json(out/'metrics.json',result)
    hashes={p.relative_to(out).as_posix():file_hash(p) for p in out.rglob('*') if p.is_file() and p.name!='artifacts_sha256.json'}
    atomic_json(out/'artifacts_sha256.json',hashes)
    print('Complete:',out,flush=True)


if __name__=='__main__':main()
