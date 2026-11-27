"""Evaluation adaptor for DiMNet, preserving ORIGINAL architecture and optimizer.
It changes evaluation from native combined head/tail sequential-test to manuscript's
frozen-history original-object filtered evaluation and writes HVA score dumps.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import os
import numpy as np
import torch


def _read_expected(stage):
 from pathlib import Path
 root=Path(os.environ['HVA_DATA_DIR'])
 a=np.loadtxt(root/f'{stage}.txt',usecols=(0,1,2,3),dtype=np.int64,ndmin=2)
 return a


@torch.no_grad()
def test_hva(model,graph_list,num_rels,num_nodes,mode='train',model_name=None):
 from config import args
 stage='test' if mode=='test' else 'valid'
 if mode=='test':
  # Checkpoints produced by the local official DiMNet training run only.
  checkpoint=torch.load(model_name,map_location=next(model.parameters()).device,weights_only=False)
  model.load_state_dict(checkpoint['state_dict'])
  print('Loaded DiMNet best checkpoint epoch:',checkpoint['epoch'])
 model.eval()
 H=int(args.history_len)
 if len(graph_list)<=H:raise ValueError('Insufficient evaluation graphs')
 hist=list(graph_list[:H]);targets=graph_list[H:]
 qa=_read_expected(stage)
 times=np.unique(qa[:,3]);
 if len(times)!=len(targets):
  raise ValueError(f'{stage}: unique timestamps={len(times)} but graph snapshots={len(targets)}. Check source data.')
 # Graphs in the upstream DiMNet code are created in sorted timestamp order.
 export=(mode in ('test','export_valid'))
 if export:
  out=Path(os.environ['HVA_EXPORT_DIR']);out.mkdir(parents=True,exist_ok=True)
  path=out/f'{stage}_scores.npy'
  scores=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(qa),num_nodes))
  assigned=np.zeros(len(qa),dtype=bool)
  np.save(out/f'{stage}_queries.npy',qa)
 total=0;rr=s1=s3=s10=0.0
 for i,(ts,graph) in enumerate(zip(times,targets)):
  rows=np.flatnonzero(qa[:,3]==ts)
  batch=graph.target_triplets
  if len(batch)==0:raise ValueError('Unexpected empty snapshot')
  pred,_=model(hist,batch)
  if tuple(pred.shape)!=(len(batch),num_nodes):
   raise ValueError(f'DiMNet decoder shape mismatch {pred.shape}')
  observed=[(int(s),int(r),int(o)) for s,o,r in batch.detach().cpu().tolist()]
  score_by_triple={key:idx for idx,key in enumerate(observed)}
  expected=[(int(qa[j,0]),int(qa[j,1]),int(qa[j,2])) for j in rows]
  if set(expected)!=set(observed):
   raise ValueError(f'{stage} t={ts}: native model queries do not equal canonical original-object triples')
  grouped=defaultdict(set)
  for s,r,o in expected:grouped[(s,r)].add(o)
  # Evaluation on each canonical ROW including duplicate fact records if any.
  pred_cpu=pred.detach().cpu().numpy().astype(np.float32)
  for j,key in zip(rows,expected):
   row=pred_cpu[score_by_triple[key]]
   s,r,o=key
   gold=row[o]
   ahead=int(np.count_nonzero(row>gold))
   ahead-=sum(int(row[c]>gold) for c in grouped[(s,r)] if c!=o)
   rank=ahead+1
   if rank<1:raise AssertionError('Invalid rank')
   total+=1;rr+=1/rank;s1+=rank<=1;s3+=rank<=3;s10+=rank<=10
   if export:scores[j]=row;assigned[j]=True
  if i%30==0:print(f'DiMNet {stage}: snapshot {i+1}/{len(targets)}',flush=True)
 if total!=len(qa):raise ValueError(f'Query count {total} != {len(qa)}')
 if export:
  if not assigned.all():raise AssertionError('Missing exported original-object predictions')
  scores.flush();del scores
 result={'mrr':100*rr/total,'hits@1':100*s1/total,'hits@3':100*s3/total,'hits@10':100*s10/total}
 print('DiMNet canonical',stage,'original-object, frozen-history:',result,'rows=',total,flush=True)
 return result
