"""Throwaway resource preflight for the memory-safe traditional baselines."""
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='4'

from tcm_sd_lab.training.full_support import atomic_json,read_json,file_hash
from tcm_sd_lab.data.classification import load_development
from tcm_sd_lab.baselines.linear import fit_baselines


def main():
    cfg=read_json(ROOT/'configs/baseline_preflight.json');data=cfg['data'];source=ROOT/Path(data['split_plan']).parent
    archive=source/'TCM_SD_train_dev.zip'
    if file_hash(archive)!=data['archive_sha256'] or file_hash(ROOT/data['split_plan'])!=data['split_plan_sha256']:
        raise ValueError('Frozen data mismatch')
    rows,labels=load_development(archive,ROOT/data['split_plan'],data['split_plan_sha256'],cfg['role_limits'],cfg['seed'])
    train=rows['train'];validation=rows['validation']
    out=ROOT/'data/private/baseline-runs'/('preflight-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
    out.mkdir(parents=True,exist_ok=False);atomic_json(out/'config.json',cfg)
    import numpy as np
    import psutil
    process=psutil.Process();stop=threading.Event();resources={'peak_process_ram_gib':0.,'min_available_ram_gib':float('inf')}
    def watch():
        while not stop.wait(.2):
            resources['peak_process_ram_gib']=max(resources['peak_process_ram_gib'],process.memory_info().rss/2**30)
            resources['min_available_ram_gib']=min(resources['min_available_ram_gib'],psutil.virtual_memory().available/2**30)
    thread=threading.Thread(target=watch);thread.start();started=time.monotonic()
    try:
        vectorizer,models,selection=fit_baselines([row['text'] for row in train],np.array([row['label'] for row in train]),
            [row['text'] for row in validation],np.array([row['label'] for row in validation]),cfg['regularization'],cfg['sgd_alpha'],cfg['seed'])
        status='passed';error=None
    except Exception as exc:
        status='failed';error=type(exc).__name__;raise
    finally:
        stop.set();thread.join()
        atomic_json(out/'metrics.json',{'engineering_preflight':True,'research_use':False,'status':status,'error_type':error,
            'elapsed_seconds':time.monotonic()-started,'roles':{role:len(rows[role]) for role in rows},'n_classes':len(labels),
            'resources':resources,'selection':selection if status=='passed' else None})
    print('Preflight passed:',out,flush=True)


if __name__=='__main__':main()
