"""Run the supplied original CountTRuCoLa rule learner on canonical local data.
"""
from __future__ import annotations
import argparse,subprocess,sys,json,os
from pathlib import Path
from count_scores_export import export

BASE=Path(__file__).resolve().parent.parent

def run(dataset,seed,data_root,result_root,pilot=False,cpus=2):
 if pilot:
  print('CountTRuCoLa does not expose an epoch-based pilot. Its official full rule-learning procedure will run; results are flagged PILOT_NOT_REPORTABLE.')
 root=Path(result_root).resolve();root.mkdir(parents=True,exist_ok=True)
 manifest=root/'count_manifest.json'
 cmd=[sys.executable,str(BASE/'scripts'/'run_count_local.py'),'--repo',str(BASE/'upstream'/'CountTRuCoLa'),
   '--data-root',str(Path(data_root).resolve()),'--dataset','tkgl-'+dataset.lower(),
   '--seed',str(seed),'--cpus',str(cpus),'--output',str(manifest),'--validation-rankings']
 logfile=root/'count_train.log';env=os.environ.copy();env['PYTHONHASHSEED']=str(seed)
 print('Running original CountTRuCoLa learner:',cmd,flush=True)
 with open(logfile,'w') as f:
  proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
 if proc.returncode:raise RuntimeError(f'CountTRuCoLa failed. See log {logfile}')
 data=json.loads(manifest.read_text())
 if not data['valid_rankings']:raise ValueError('Validation rankings not generated')
 dump=root/'score_dumps'
 info=export(Path(data_root)/dataset,data['valid_rankings'],data['test_rankings'],dump)
 data.update({'pilot':pilot,'export':info,'log':str(logfile)})
 manifest.write_text(json.dumps(data,indent=2))
 return dump

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['ICEWS14','ICEWS18','YAGO'],required=True)
 p.add_argument('--seed',type=int,required=True);p.add_argument('--data-root',default='work/data')
 p.add_argument('--out',required=True);p.add_argument('--pilot',action='store_true')
 p.add_argument('--cpus',type=int,default=2)
 a=p.parse_args();run(a.dataset,a.seed,a.data_root,a.out,a.pilot,a.cpus)
