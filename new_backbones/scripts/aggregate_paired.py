"""Aggregate actually measured matched baseline+HVA seed results only."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def aggregate(path,output):
 with open(path,newline='') as f: rows=list(csv.DictReader(f))
 if not rows:raise ValueError('No measured seed results')
 groups=defaultdict(list)
 for row in rows:
  if row['pilot'].lower()=='true':
   raise ValueError('Pilot rows cannot be aggregated for manuscript reporting')
  groups[(row['dataset'],row['model'])].append(row)
 out=[]
 metrics=('base_mrr','hva_mrr','delta_mrr','base_h1','hva_h1','base_h3','hva_h3','base_h10','hva_h10')
 for (ds,m),vals in sorted(groups.items()):
  if len(set(int(x['seed']) for x in vals))!=len(vals):raise ValueError('Duplicate seed in results')
  item={'dataset':ds,'model':m,'n_seeds':len(vals),'seeds':','.join(x['seed'] for x in vals),'all_native_reportable':all(x.get('reportable','false').lower()=='true' for x in vals)}
  for field in metrics:
   obs=np.asarray([float(v[field]) for v in vals],dtype=float)
   item[field+'_mean']=float(obs.mean());item[field+'_sd']=float(obs.std(ddof=1)) if len(obs)>1 else ''
  out.append(item)
 output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
 with open(output,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 print('Summarized',len(out),'measured dataset/model groups to',output)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
 a=p.parse_args();aggregate(a.input,a.output)
