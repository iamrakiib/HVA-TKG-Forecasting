"""Fetch / validate published TKG forecast splits and create ordinal HVA data.
Author's exact historical files are not embedded. When author files are supplied,
use --source to avoid any change to source quadruples other than ordinal timestamps.
"""
from __future__ import annotations
import argparse,hashlib,json,shutil,urllib.request,time
from pathlib import Path
import numpy as np

DATASET_INFO={
 'ICEWS14':(7128,230,74845,8514,7371),
 'ICEWS18':(23033,256,373018,45995,49545),
 'YAGO':(10623,10,161540,19523,20026),
}
URL='https://raw.githubusercontent.com/waltbai/TKG-forecasting-datasets/main/'

def read_rows(p):
 a=np.loadtxt(p,dtype=np.int64,ndmin=2, usecols=(0,1,2,3))
 if a.ndim!=2 or a.shape[1]!=4:raise ValueError(f'Bad quadruples file {p}')
 return a

def stable_hash(a):
 a=np.asarray(a,dtype='<i8')
 order=np.lexsort((a[:,3],a[:,2],a[:,1],a[:,0]))
 return hashlib.sha256(a[order].tobytes()).hexdigest()

def fetch_file(remote,dest):
 dest.parent.mkdir(parents=True,exist_ok=True)
 for attempt in range(3):
  try:
   with urllib.request.urlopen(remote,timeout=90) as r, open(dest,'wb') as f:
    shutil.copyfileobj(r,f)
   if dest.stat().st_size<5:raise IOError('Empty download')
   return
  except Exception:
   dest.unlink(missing_ok=True)
   if attempt==2:raise
   time.sleep(2*(attempt+1))

def prepare(dataset,output_root,source_dir=None):
 if dataset not in DATASET_INFO:raise ValueError(dataset)
 root=Path(output_root)/dataset;root.mkdir(parents=True,exist_ok=True)
 original=root/'original';original.mkdir(exist_ok=True)
 source=Path(source_dir) if source_dir else None
 for name in ('train.txt','valid.txt','test.txt','stat.txt','entity2id.txt','relation2id.txt'):
  dest=original/name
  if source:
   src=source/name
   if src.exists():shutil.copy2(src,dest)
   elif name in ('train.txt','valid.txt','test.txt'):raise FileNotFoundError(src)
  elif not dest.exists():
   try:fetch_file(f'{URL}{dataset}/{name}',dest)
   except Exception:
    if name in ('train.txt','valid.txt','test.txt'):
     raise RuntimeError('Canonical dataset download failed. Supply source train/valid/test and rerun with --source.')
 if not all((original/f'{k}.txt').exists() for k in ('train','valid','test')):raise FileNotFoundError('Split file missing')
 NE,NR,ntrain,nvalid,ntest=DATASET_INFO[dataset]
 splits={k:read_rows(original/f'{k}.txt') for k in ('train','valid','test')}
 for name,arr,expected in zip(('train','valid','test'),splits.values(),(ntrain,nvalid,ntest)):
  if len(arr)!=expected:raise ValueError(f'{dataset} {name}: {len(arr)} rows, manuscript needs {expected}')
 all_a=np.concatenate(list(splits.values()))
 if np.min(all_a[:,:3])<0 or np.max(all_a[:,[0,2]])>=NE or np.max(all_a[:,1])>=NR:
  raise ValueError('Entity or relation ID outside manuscript vocabulary')
 if not(max(splits['train'][:,3])<min(splits['valid'][:,3]) and max(splits['valid'][:,3])<min(splits['test'][:,3])):
  raise ValueError('Chronological split boundary invalid')
 ts=np.unique(all_a[:,3])
 hashes={};raw_hashes={};converted={}
 for k,a in splits.items():
  raw_hashes[k]=stable_hash(a)
  b=a.copy();b[:,3]=np.searchsorted(ts,b[:,3]);b=b[np.argsort(b[:,3],kind='stable')]
  converted[k]=b;hashes[k]=stable_hash(b)
  np.savetxt(root/f'{k}.txt',b,fmt='%d',delimiter='\t')
 (root/'stat.txt').write_text(f'{NE}\t{NR}\n')
 for typ,n in [('entity',NE),('relation',NR)]:
  src=original/f'{typ}2id.txt'
  if src.exists():shutil.copy2(src,root/src.name)
  else:(root/f'{typ}2id.txt').write_text(''.join(f'{typ}_{i}\t{i}\n' for i in range(n)))
 data={'dataset':dataset,'source':'author-supplied splits' if source else URL,
       'match_to_original_hva_experiment':'NOT_VERIFIED: original author experimental files were not supplied' if not source else 'Provided by user; hash recorded but original experiment provenance still requires confirmation',
       'counts':{k:len(v) for k,v in splits.items()},
       'n_entity':NE,'n_relation':NR,'n_ordinal_snapshots':len(ts),
       'raw_sha256_order_insensitive':raw_hashes,'ordinal_sha256_order_insensitive':hashes,
       'ordinal_timestamps':True,'strict_train_valid_test_separation':True,
       'conversion':'Only timestamp mapping to ordered indices and stable order by time; no entity, relation, split or edge changes'}
 (root/'dataset_manifest.json').write_text(json.dumps(data,indent=2))
 return data

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=DATASET_INFO,required=True)
 p.add_argument('--out-root',default='work/data');p.add_argument('--source',default=None)
 a=p.parse_args();print(json.dumps(prepare(a.dataset,a.out_root,a.source),indent=2))
