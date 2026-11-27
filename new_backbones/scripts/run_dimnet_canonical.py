"""Train original DiMNet with explicitly documented evaluation override and export.
Never changes model.py, layers.py or decoder.py or original training loss.
"""
from __future__ import annotations
import argparse,os,shutil,subprocess,sys,json
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent

def patch_runtime(src,dst):
 if dst.exists():shutil.rmtree(dst)
 shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
 cfg=dst/'src'/'config.py';a=cfg.read_text();anchor='parser.add_argument("--n_epoch", type=int, default=60,'
 if anchor not in a:raise RuntimeError('DiMNet config anchor missing; upstream version changed')
 a=a.replace(anchor,'parser.add_argument("--seed", type=int, default=2023)\n'+anchor,1)
 cfg.write_text(a)
 main=dst/'src'/'main.py';t='import os\n'+main.read_text()
 if 'utils.set_rand_seed(2023)' not in t:raise RuntimeError('DiMNet seed anchor missing')
 t=t.replace('utils.set_rand_seed(2023)','utils.set_rand_seed(args.seed)',1)
 injection='\n    if os.getenv("HVA_EXPORT_DIR"):\n        test(model, valid_list, num_rels, num_nodes, mode="export_valid")\n'
 anchor='    wandb.log({"MRR-test": metrics_test[\'mrr\'],'
 if anchor not in t:raise RuntimeError('DiMNet final-test anchor missing')
 t=t.replace(anchor,injection+'\n'+anchor,1)
 anchor="if __name__ == '__main__':"
 if anchor not in t:raise RuntimeError('DiMNet main anchor missing')
 t=t.replace(anchor,'from dimnet_export_adapter import test_hva as test\n\n'+anchor,1)
 main.write_text(t)
 shutil.copy2(BASE/'scripts'/'dimnet_export_adapter.py',dst/'src'/'dimnet_export_adapter.py')


def run(dataset,seed,epochs,data_root,result_root,pilot=False):
 result_root=Path(result_root).resolve();result_root.mkdir(parents=True,exist_ok=True)
 datadir=Path(data_root).resolve()/dataset
 runtime=result_root/'dimnet_runtime'
 patch_runtime(BASE/'upstream'/'DiMNet',runtime)
 dest=runtime/'data'/dataset;dest.mkdir(parents=True,exist_ok=True)
 for name in ['train.txt','valid.txt','test.txt','stat.txt','entity2id.txt','relation2id.txt']:
  shutil.copy2(datadir/name,dest/name)
 dumpdir=result_root/'score_dumps'
 env=os.environ.copy();env.update({'WANDB_MODE':'disabled','HVA_DATA_DIR':str(datadir),
       'HVA_EXPORT_DIR':str(dumpdir),'PYTHONHASHSEED':str(seed)})
 if pilot and epochs>2:raise ValueError('Pilot must have <= 2 epochs')
 cmd=[sys.executable,'main.py','-d',dataset,'--seed',str(seed),'--n_epoch',str(epochs),
      '--history_len','10','--num_head','4','--num_ly','3','--topk','50',
      '--decay','1e-4','--gpus','0']
 logfile=result_root/'dimnet_train.log'
 print('Executing original DiMNet training source:',cmd,flush=True)
 with open(logfile,'w') as f:
  with subprocess.Popen(cmd,cwd=runtime/'src',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
   for line in proc.stdout:
    f.write(line);f.flush()
    if 'HVA' in line or 'epoch' in line.lower() or 'DiMNet canonical' in line:print(line.strip(),flush=True)
   rc=proc.wait()
 if rc:raise RuntimeError(f'DiMNet failed with exit {rc}. Inspect {logfile}')
 for split in ('valid','test'):
  for ext in ('scores.npy','queries.npy'):
   file=dumpdir/f'{split}_{ext}'
   if not file.exists():raise RuntimeError(f'DiMNet did not export {file}')
 info={'dataset':dataset,'seed':seed,'epochs':epochs,'pilot':pilot,
       'architecture':'Upstream DiMNet unchanged',
       'changes':'Seed control and frozen-history original-object evaluation/export only',
       'checkpoint_selection':'Validation MRR on original-object queries under frozen-history evaluation',
       'log':str(logfile),'dump':str(dumpdir)}
 (result_root/'baseline_manifest.json').write_text(json.dumps(info,indent=2))
 return dumpdir

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['ICEWS14','ICEWS18','YAGO'],required=True)
 p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=60)
 p.add_argument('--data-root',default='work/data');p.add_argument('--out',required=True);p.add_argument('--pilot',action='store_true')
 a=p.parse_args();run(a.dataset,a.seed,a.epochs,a.data_root,a.out,a.pilot)
