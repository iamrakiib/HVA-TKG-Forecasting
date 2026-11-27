"""End-to-end Colab entrypoint: canonical data -> official baseline -> HVA -> metrics.
Runs are paired by identical data, model checkpoint, split, seed and query order.
No published metrics are ever pre-filled into output files.
"""
from __future__ import annotations
import argparse,subprocess,sys,json,csv
from pathlib import Path
from prepare_dataset import prepare

ROOT=Path(__file__).resolve().parent.parent

def run():
 p=argparse.ArgumentParser()
 p.add_argument('--dataset',choices=('ICEWS14','ICEWS18','YAGO'),default='ICEWS14')
 p.add_argument('--models',choices=('both','dimnet','counttrucola'),default='both')
 p.add_argument('--seeds',default='0,99,12345,2026,3407')
 p.add_argument('--source',help='Optional exact author split directory with train/valid/test.txt')
 p.add_argument('--output-root',default='work')
 p.add_argument('--pilot',action='store_true',help='Nonreportable smoke run (DiMNet two epochs; Count original rule-learning duration)')
 p.add_argument('--dimnet-epochs',type=int,default=60)
 p.add_argument('--hva-epochs',type=int,default=12)
 p.add_argument('--count-cpus',type=int,default=1)
 a=p.parse_args()
 work=Path(a.output_root).resolve();work.mkdir(parents=True,exist_ok=True)
 if a.pilot and a.dimnet_epochs>2:a.dimnet_epochs=2
 if not a.pilot and a.hva_epochs!=12:
  raise ValueError('Manuscript-matched HVA training requires --hva-epochs 12; --pilot for shorter tests')
 data_manifest=prepare(a.dataset,work/'data',a.source)
 models=['dimnet','counttrucola'] if a.models=='both' else [a.models]
 seeds=[int(x) for x in a.seeds.split(',') if x]
 if not seeds:raise ValueError('No seeds supplied')
 report=[]
 for model in models:
  for seed in seeds:
   out=work/'runs'/a.dataset/model/f'seed_{seed}'
   out.mkdir(parents=True,exist_ok=True)
   print(f'\n=== {model.upper()} {a.dataset} seed {seed}: official training and prediction ===\n',flush=True)
   script=ROOT/'scripts'/('run_dimnet_canonical.py' if model=='dimnet' else 'run_count_canonical.py')
   cmd=[sys.executable,str(script),'--dataset',a.dataset,'--seed',str(seed),'--data-root',str(work/'data'),
        '--out',str(out),'--epochs',str(a.dimnet_epochs)] if model=='dimnet' else [sys.executable,str(script),
        '--dataset',a.dataset,'--seed',str(seed),'--data-root',str(work/'data'),
        '--out',str(out),'--cpus',str(a.count_cpus)]
   if a.pilot:cmd.append('--pilot')
   proc=subprocess.run(cmd,cwd=ROOT)
   if proc.returncode:raise RuntimeError(f'Baseline {model} seed {seed} failed, see {out} logs')
   print(f'\n=== {model.upper()} {a.dataset} seed {seed}: HVA exact-only ===\n',flush=True)
   hvaout=out/'hva'
   cmd=[sys.executable,str(ROOT/'scripts'/'run_hva_pair.py'),'--dataset',a.dataset,
        '--model',model,'--data-root',str(work/'data'),'--dump-dir',str(out/'score_dumps'),
        '--output',str(hvaout),'--seed',str(seed),'--epochs',str(a.hva_epochs if not a.pilot else min(2,a.hva_epochs))]
   if a.pilot:cmd.append('--pilot')
   proc=subprocess.run(cmd,cwd=ROOT)
   if proc.returncode:raise RuntimeError(f'HVA failed for {model} seed={seed}; see {out}')
   d=json.loads((hvaout/'pair_metrics.json').read_text())
   report.append({'model':model,'dataset':a.dataset,'seed':seed,'pilot':a.pilot,'reportable':d.get('reportable',False),
      'n_test':d['baseline']['count'],'base_mrr':d['baseline']['MRR'],'hva_mrr':d['hva']['MRR'],
      'delta_mrr':d['delta']['MRR'],'base_h1':d['baseline']['Hits@1'],'hva_h1':d['hva']['Hits@1'],
      'base_h3':d['baseline']['Hits@3'],'hva_h3':d['hva']['Hits@3'],
      'base_h10':d['baseline']['Hits@10'],'hva_h10':d['hva']['Hits@10'],
      'count_tie_fraction':d['baseline'].get('fraction_gold_tied',''),
      'baseline_tie_adjusted_mrr':d['baseline'].get('expected_uniform_tie_MRR',''),
      'hva_tie_adjusted_mrr':d['hva'].get('expected_uniform_tie_MRR',''),
      'tie_adjusted_delta_mrr':d.get('counttrucola_tie_adjusted_delta',{}).get('MRR','')})
   fp=work/'results.csv'
   with open(fp,'w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(report[0]));writer.writeheader();writer.writerows(report)
   print(f'Paired results saved: {fp}',flush=True)
 result={'dataset_provenance':data_manifest,'runs':report,
         'note':'Do not report pilot numbers. Canonical HVA historical record equivalence cannot be established without original run data.'}
 (work/'results_manifest.json').write_text(json.dumps(result,indent=2))
 if not a.pilot:
  from aggregate_paired import aggregate
  aggregate(work/'results.csv',work/'summary_mean_sd.csv')
 print('Done. Output:',work/'results.csv',flush=True)
if __name__=='__main__':run()
