"""Train frozen-role text baselines, calibrate them, and compare frozen development predictions."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='4'

from tcm_sd_lab.training.full_support import atomic_json,read_json,file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/baseline_real.json')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    cfg=read_json(args.config)
    out=(args.output or ROOT/'data/private/baseline-runs'/('tfidf-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))).resolve()
    if not out.is_relative_to((ROOT/'data/private/baseline-runs').resolve()):raise ValueError('Use a private baseline-runs directory')
    out.mkdir(parents=True,exist_ok=False);atomic_json(out/'config.json',cfg)
    import joblib
    import numpy as np
    import sklearn
    from tcm_sd_lab.data.classification import load_development,development_group_map,prediction_identity
    from tcm_sd_lab.baselines.linear import fit_baselines,class_scores
    from tcm_sd_lab.models.decisions import DecisionPipeline,label_hash
    from tcm_sd_lab.evaluation.metrics import classification,calibration_metrics,softmax,error_analysis
    from tcm_sd_lab.robustness.strata import diagnostic_sensitivity_summary,fixed_frequency_strata
    from tcm_sd_lab.uncertainty.conformal import APSScore,RAPSScore,SplitConformal,lac,select_raps_parameters,set_metrics
    from tcm_sd_lab.uncertainty.selective import risk_coverage
    from tcm_sd_lab.statistics.inference import paired_model_comparison

    data=cfg['data'];source=ROOT/Path(data['split_plan']).parent;archive=source/'TCM_SD_train_dev.zip'
    if file_hash(archive)!=data['archive_sha256'] or file_hash(ROOT/data['split_plan'])!=data['split_plan_sha256']:
        raise ValueError('Frozen data version mismatch')
    print('Phase: load frozen development roles',flush=True)
    input_fields=tuple(cfg.get('input_fields') or ('chief_complaint','description'))
    rows,labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],cfg['role_limits'],cfg['seed'],input_fields=input_fields)
    roles=tuple(cfg['role_limits'])
    texts={role:[row['text'] for row in rows[role]] for role in roles}
    targets={role:np.array([row['label'] for row in rows[role]],dtype=np.int64) for role in roles}
    train_counts=np.bincount(targets['train'],minlength=len(labels))
    group_map=development_group_map(archive)
    groups=np.array([group_map[(row['source_member'],row['source_line'])] for row in rows['validation']],dtype=np.int64)

    reference=ROOT/cfg['reference_run'];reference_metrics=read_json(reference/'final_development_metrics.json')
    reference_config=read_json(reference/'config.json')
    reference_fields=tuple(reference_config.get('input_fields') or ('chief_complaint','description'))
    if (reference_config['seed']!=cfg['seed'] or reference_config['data']!=cfg['data']
            or reference_config['role_limits']!=cfg['role_limits'] or reference_fields!=input_fields):
        raise ValueError('Reference and baseline frozen configuration or input_fields differ')
    reference_labels=read_json(reference/'bundle/labels.json')['labels']
    if reference_labels!=list(labels):raise ValueError('Reference and baseline label coordinates differ')
    if read_json(reference/'prediction_identity.json')!=prediction_identity(rows['validation']):
        raise ValueError('Reference prediction row identity mismatch')
    reference_predictions=np.load(reference/'validation_predictions.npz')
    reference_scores=reference_predictions['class_scores'];reference_probabilities=reference_predictions['probabilities']
    if reference_scores.shape!=(len(targets['validation']),len(labels)):raise ValueError('Reference prediction shape mismatch')
    reference_replay=DecisionPipeline.from_dict(read_json(reference/'bundle/postprocessors.json')).predict(reference_scores)
    np.testing.assert_array_equal(reference_replay['probabilities'],reference_probabilities)
    np.testing.assert_array_equal(reference_replay['order'],reference_predictions['class_order'])
    np.testing.assert_array_equal(reference_replay['member'],reference_predictions['prediction_sets'])
    reference_check=classification(reference_scores,targets['validation'])
    if reference_check['accuracy']!=reference_metrics['classification']['accuracy']:raise ValueError('Reference row order mismatch')

    n_jobs=int(cfg.get('n_jobs',1))
    print(f'Phase: fit TF-IDF and candidate baselines (n_jobs={n_jobs})',flush=True);started=time.monotonic()
    vectorizer,models,selection=fit_baselines(texts['train'],targets['train'],texts['validation'],targets['validation'],cfg['regularization'],cfg['sgd_alpha'],cfg['seed'],n_jobs=n_jobs)
    fit_seconds=time.monotonic()-started
    joblib.dump({'vectorizer':vectorizer,'models':models,'labels':labels},out/'models.joblib')
    features={role:vectorizer.transform(texts[role]) for role in roles if role!='train'}
    print('Phase: score, independently calibrate and compare',flush=True)

    def evaluate(scores,decision,include_uncalibrated=True):
        predicted=decision.predict(scores);y=targets['validation'];member=predicted['member']
        result={'classification':classification(scores,y),
                'calibrated':calibration_metrics(predicted['probabilities'],y),'conformal':decision.conformal.to_dict(),
                'empirical_coverage':float(member[np.arange(len(y)),y].mean()),'mean_set_size':float(member.sum(axis=1).mean()),
                'risk_coverage':risk_coverage((predicted['order'][:,0]==y).astype(int),predicted['max_probability'])}
        if include_uncalibrated:result['uncalibrated']=calibration_metrics(softmax(scores),y)
        return result

    def save_predictions(name,scores,predicted):
        np.savez_compressed(out/f'{name}_validation_predictions.npz',class_scores=scores,probabilities=predicted['probabilities'],
            class_order=predicted['order'],prediction_sets=predicted['member'],entropy=predicted['entropy'],
            needs_review=predicted['needs_review'],y=targets['validation'],groups=groups)

    results={'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),'is_synthetic':False,
        'evaluation_role':'model_selection_validation_not_test','official_test_read':False,'labels_sha256':label_hash(labels),
        'input_fields':list(input_fields),
        'roles':{role:len(rows[role]) for role in roles},'regularization':cfg['regularization'],'sgd_alpha':cfg['sgd_alpha'],
        'selection_rule':'maximum validation accuracy; ties keep the smallest grid value; validation is also used for development comparison',
        'seed':cfg['seed'],'n_jobs':n_jobs,
        'fit_seconds':fit_seconds,'sklearn_version':sklearn.__version__,'models':{},'majority_prior':{},
        'reference_error_analysis':error_analysis(targets['validation'],reference_scores.argmax(axis=1),train_counts,labels,tuple(cfg['frequency_bins'])),
        'paired_comparison_direction':'candidate minus Qwen3.5-4B; positive Accuracy/Macro-F1 favors candidate, positive NLL favors Qwen'}
    prior=train_counts/train_counts.sum();prior_scores=np.tile(np.log(prior),(len(targets['validation']),1))
    prior_decision=DecisionPipeline.fit(labels,np.tile(np.log(prior),(len(targets['calibration_temperature']),1)),targets['calibration_temperature'],
        np.tile(np.log(prior),(len(targets['calibration_conformal']),1)),targets['calibration_conformal'],alpha=cfg['conformal_alpha'])
    prior_prediction=prior_decision.predict(prior_scores)
    results['majority_prior']={'train_prior':prior.tolist(),'evaluation':evaluate(prior_scores,prior_decision)}
    save_predictions('majority_prior',prior_scores,prior_prediction)

    strata=fixed_frequency_strata(train_counts,bins=tuple(cfg['frequency_bins']))
    def evaluate_adaptive(decision,temp_scores,conf_scores,val_probs):
        temp_probs=decision.scaler.predict(temp_scores)
        conf_probs=decision.scaler.predict(conf_scores)
        yv=targets['validation'];alpha=cfg['conformal_alpha'];out_cp={}
        thr=SplitConformal.fit(conf_probs,targets['calibration_conformal'],alpha=alpha,score=lac)
        out_cp['thr']={'conformal':thr.to_dict(),'metrics':set_metrics(thr.predict(val_probs,score=lac),yv,strata)}
        for mode,rand in (('aps_deterministic',False),('aps_randomized',True)):
            sc=APSScore(randomized=rand,seed=2026)
            cp=SplitConformal.fit(conf_probs,targets['calibration_conformal'],alpha=alpha,score=sc)
            out_cp[mode]={'scorer':sc.to_dict(),'conformal':cp.to_dict(),'metrics':set_metrics(cp.predict(val_probs,score=sc),yv,strata)}
        for mode,rand in (('raps_deterministic',False),('raps_randomized',True)):
            tuned=select_raps_parameters(temp_probs,targets['calibration_temperature'],alpha=alpha,randomized=rand,seed=42)
            sc=RAPSScore(k_reg=tuned['k_reg'],penalty=tuned['penalty'],randomized=rand,seed=2026)
            cp=SplitConformal.fit(conf_probs,targets['calibration_conformal'],alpha=alpha,score=sc)
            out_cp[mode]={'tuning':tuned,'scorer':sc.to_dict(),'conformal':cp.to_dict(),'metrics':set_metrics(cp.predict(val_probs,score=sc),yv,strata)}
        return out_cp

    for kind,model in models.items():
        print('Phase: evaluate '+kind,flush=True)
        scores={role:class_scores(model,features[role],kind) for role in features}
        decision=DecisionPipeline.fit(labels,scores['calibration_temperature'],targets['calibration_temperature'],
            scores['calibration_conformal'],targets['calibration_conformal'],alpha=cfg['conformal_alpha'])
        predicted=decision.predict(scores['validation'])
        save_predictions(kind,scores['validation'],predicted)
        np.savez_compressed(out/f'{kind}_calibration_predictions.npz',
            temp_scores=scores['calibration_temperature'],temp_y=targets['calibration_temperature'],
            conformal_scores=scores['calibration_conformal'],conformal_y=targets['calibration_conformal'])
        atomic_json(out/f'{kind}_postprocessors.json',decision.to_dict())
        results['models'][kind]={'selection':selection[kind],'evaluation':evaluate(scores['validation'],decision,include_uncalibrated=kind!='svm'),
            'adaptive_conformal':evaluate_adaptive(decision,scores['calibration_temperature'],scores['calibration_conformal'],predicted['probabilities']),
            'diagnostic_wording_sensitivity':diagnostic_sensitivity_summary(texts['validation'],scores['validation'],predicted['probabilities'],predicted['member'],targets['validation']),
            'error_analysis':error_analysis(targets['validation'],scores['validation'].argmax(axis=1),train_counts,labels,tuple(cfg['frequency_bins'])),
            'paired_with_qwen':paired_model_comparison(targets['validation'],scores['validation'],predicted['probabilities'],
                reference_scores,reference_probabilities,groups,repetitions=cfg['bootstrap_repetitions'],seed=cfg['bootstrap_seed'])}
        atomic_json(out/'metrics.json',results)
    hashes={p.relative_to(out).as_posix():file_hash(p) for p in out.rglob('*') if p.is_file() and p.name!='artifacts_sha256.json'}
    atomic_json(out/'artifacts_sha256.json',hashes)
    print('Complete:',out,flush=True)


if __name__=='__main__':main()
