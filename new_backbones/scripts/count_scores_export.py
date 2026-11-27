"""Convert unmodified CountTRuCoLa sparse ranking text into HVA dense score dumps.
Missing prediction scores are zero, matching the original sparse score semantics.
Does not inject gold, rescale confidence scores, or alter upstream predictions.
"""
from pathlib import Path
import argparse,json
from collections import Counter
import numpy as np
from prepare_dataset import read_rows

def parse_sparse_rank_file(path):
 with open(path) as f:
  while True:
   header=f.readline()
   if not header:break
   cols=header.split()
   if len(cols)!=4 or cols[2]!='?':raise ValueError(f'Bad CountTRuCoLa ranking header: {header[:120]!r}')
   vals=f.readline()
   if not vals:raise ValueError('Truncated CountTRuCoLa rank file')
   parts=vals.split()
   if len(parts)%2:raise ValueError('Uneven candidate/score tokens')
   vals={int(parts[i]):float(parts[i+1]) for i in range(0,len(parts),2)}
   yield (int(cols[0]),int(cols[1]),int(cols[3])),vals

def export(data_root,valid_rankings,test_rankings,output):
 data_root=Path(data_root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
 NE,NR=map(int,(data_root/'stat.txt').read_text().split()[:2]);out={}
 for split,rankings in [('valid',valid_rankings),('test',test_rankings)]:
  q=read_rows(data_root/f'{split}.txt')
  if len(q)==0:raise ValueError('No canonical queries')
  scores=np.lib.format.open_memmap(output/f'{split}_scores.npy',mode='w+',dtype='float32',shape=(len(q),NE))
  scores[:]=0.
  key_rows={}
  for i,(s,r,o,t) in enumerate(q):key_rows.setdefault((int(s),int(r),int(t)),[]).append(i)
  found=set();tie_zerorows=0
  for key,sc in parse_sparse_rank_file(rankings):
   if key not in key_rows:continue
   if key in found:raise ValueError(f'Duplicate ranking query header {key}')
   found.add(key)
   if any(not(0<=int(ent)<NE) for ent in sc):raise ValueError('Candidate entity outside canonical IDs')
   if any(not np.isfinite(val) for val in sc.values()):raise ValueError('Invalid rule confidence')
   if sc:
    ent=np.fromiter(sc.keys(),dtype=np.int64,count=len(sc))
    v=np.fromiter(sc.values(),dtype=np.float32,count=len(sc))
    for i in key_rows[key]:scores[i,ent]=v
   if not sc:tie_zerorows+=len(key_rows[key])
  missing=set(key_rows)-found
  if missing:raise ValueError(f'Missing {len(missing)} {split} query keys in rule prediction file; first={list(missing)[:3]}')
  scores.flush();del scores
  np.save(output/f'{split}_queries.npy',q)
  out[split]={'queries':len(q),'unique_query_keys':len(key_rows),'ranking_keys_observed':len(found),'all_zero_query_rows':tie_zerorows}
 (output/'count_export_manifest.json').write_text(json.dumps(out,indent=2))
 return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True)
 p.add_argument('--valid-rankings',required=True);p.add_argument('--test-rankings',required=True);p.add_argument('--output',required=True)
 a=p.parse_args();print(json.dumps(export(a.data_dir,a.valid_rankings,a.test_rankings,a.output),indent=2))
