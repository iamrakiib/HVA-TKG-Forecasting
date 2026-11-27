#!/usr/bin/env python3
"""Construct a frozen-score matrix plan without manufacturing input paths/files."""
import argparse,json
from pathlib import Path
from run_experiment_matrix import BB,DS,SEEDS
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--score-root',type=Path,required=True);p.add_argument('--backbones',nargs='+',choices=BB,default=list(BB));p.add_argument('--datasets',nargs='+',choices=DS,default=list(DS));p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS));p.add_argument('--out',type=Path,required=True)
if __name__=='__main__':
 a=p.parse_args();jobs=[]
 for b in a.backbones:
  for d in a.datasets:
   for s in a.seeds:
    dest=a.score_root/b/d/str(s)
    job=dict(backbone=b,dataset=d,seed=s,data_root=str(a.data_root.resolve()),valid_dump=str((dest/'valid.npz').resolve()),test_dump=str((dest/'test.npz').resolve()))
    for name in ('valid_dump','test_dump'):
     if not Path(job[name]).is_file():raise FileNotFoundError(job[name])
    jobs.append(job)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'jobs':jobs},indent=2));print('Wrote',len(jobs),'input jobs to',a.out)
