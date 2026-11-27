"""RAM-aware paired exact-only HVA run on genuine frozen-backbone dumps.

Uses the ORIGINAL unmodified HVA adapter, feature builder, and loss formulation.
Score files are float32 .npy arrays and are read in batches via mmap.
Evaluation is filtered original-object, strict-greater ranks (as manuscript).
"""
from __future__ import annotations
import argparse,copy,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE/'hva_original'))
from hva.history_utils import (read_split_arrays,read_stat,augment_with_inverse,build_histories,
                               build_filter_map_from_triples,set_seed)
from hva.hva_model import HistoryValidityAdapter,apply_hva_batch


def read_dump(base,split,n_entities,expected_quads):
 base=Path(base);scores_file=base/f'{split}_scores.npy';q_file=base/f'{split}_queries.npy'
 if not(scores_file.exists() and q_file.exists()):raise FileNotFoundError(f'Pair dump missing: {scores_file} / {q_file}')
 scores=np.load(scores_file,mmap_mode='r')
 queries=np.load(q_file)
 if scores.shape!=(len(expected_quads),n_entities):raise ValueError(f'{scores_file} shape {scores.shape}, expected {(len(expected_quads),n_entities)}')
 if queries.shape!=(len(expected_quads),4):raise ValueError(f'{q_file}: wrong query shape')
 if not np.array_equal(queries,np.asarray(expected_quads)):
  raise ValueError('STOP: dump queries are not exactly the same canonical split in order and ID/timestamp')
 if scores.dtype!=np.float32:raise TypeError('Expected float32 scores, no implicit rescaling')
 return scores,queries


def metrics(ranks):
 r=np.asarray(ranks,dtype=np.float64)
 return {'MRR':float(np.mean(1/r)),'Hits@1':float(np.mean(r<=1)),
         'Hits@3':float(np.mean(r<=3)),'Hits@10':float(np.mean(r<=10)),'count':int(len(r))}

@torch.no_grad()
def evaluate(scores,queries,model,hist,filter_map,batch_size,device,topk,sparse_tie_audit=False,save_ranks=None):
 if model is not None:model.eval()
 ranks=[];ties=[]
 exp_sums=np.zeros(4,dtype=np.float64)
 harmonic=np.r_[0.0,np.cumsum(1.0/np.arange(1,scores.shape[1]+1,dtype=np.float64))] if sparse_tie_audit else None
 for st in range(0,len(queries),batch_size):
  en=min(st+batch_size,len(queries));chunk=np.asarray(scores[st:en],dtype=np.float32)
  if not np.isfinite(chunk).all():raise ValueError('Nonfinite backbone scores')
  if model is not None:
   base=torch.from_numpy(chunk.copy()).to(device)
   final,_,_,_=apply_hva_batch(model,base,queries[st:en],hist,topk,device)
   chunk=final.detach().cpu().numpy()
  for row,q in zip(chunk,queries[st:en]):
   s,r,o,t=map(int,q)
   exclude=filter_map.get((s,r,t),set())
   gold_score=row[o];ahead=int(np.count_nonzero(row>gold_score))
   filtered_rank=ahead+1-sum(int(row[c]>gold_score) for c in exclude if c!=o and c<len(row))
   if filtered_rank<1:raise AssertionError('Invalid rank')
   ranks.append(filtered_rank)
   if sparse_tie_audit:
    num_ties=int(np.count_nonzero(row==gold_score))-sum(int(row[c]==gold_score) for c in exclude if c!=o and c<len(row))
    ties.append(num_ties)
    ahead=filtered_rank-1
    exp_sums[0]+=(harmonic[ahead+num_ties]-harmonic[ahead])/num_ties
    for ki,cutoff in enumerate((1,3,10),start=1):
     exp_sums[ki]+=min(num_ties,max(0,cutoff-ahead))/num_ties
  if st%(batch_size*100)==0:print(f'Evaluation rows {en}/{len(queries)}',flush=True)
 if save_ranks is not None:np.save(save_ranks,np.asarray(ranks,dtype=np.int32))
 out=metrics(ranks)
 if sparse_tie_audit:
  out['fraction_gold_tied']=float(np.mean(np.asarray(ties)>1))
  out['mean_gold_tie_group_size']=float(np.mean(ties))
  out['expected_uniform_tie_MRR']=float(exp_sums[0]/len(ranks))
  for ki,name in enumerate(('Hits@1','Hits@3','Hits@10'),start=1):
   out['expected_uniform_tie_'+name]=float(exp_sums[ki]/len(ranks))
  out['warning']='Strict-greater ranks are optimistic when tied sparse-rule scores are widespread; interpret with care.'
 return out


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--dataset',choices=('ICEWS14','ICEWS18','YAGO'),required=True)
 p.add_argument('--data-root',required=True,help='Parent containing /ICEWS14 or /ICEWS18')
 p.add_argument('--dump-dir',required=True,help='Contains valid_scores.npy,valid_queries.npy,test_scores.npy,test_queries.npy')
 p.add_argument('--output',required=True)
 p.add_argument('--model',choices=('dimnet','counttrucola'),required=True)
 p.add_argument('--seed',type=int,required=True)
 p.add_argument('--pilot',action='store_true')
 p.add_argument('--topk',type=int,default=100)
 p.add_argument('--epochs',type=int,default=12)
 p.add_argument('--batch-size',type=int,default=64)
 p.add_argument('--eval-batch-size',type=int,default=128)
 p.add_argument('--device',default='auto')
 a=p.parse_args()
 set_seed(a.seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 ds=Path(a.data_root)/a.dataset
 nent,nrel=read_stat(str(ds));arr=read_split_arrays(str(ds))
 val_s,val_q=read_dump(a.dump_dir,'valid',nent,arr['valid'])
 test_s,test_q=read_dump(a.dump_dir,'test',nent,arr['test'])
 hist_val=build_histories(augment_with_inverse([tuple(x) for x in arr['train']],nrel))
 hist_test=build_histories(augment_with_inverse([tuple(x) for x in np.concatenate([arr['train'],arr['valid']])],nrel))
 filt_val=build_filter_map_from_triples(augment_with_inverse([tuple(x) for x in np.concatenate([arr['train'],arr['valid']])],nrel))
 filt_test=build_filter_map_from_triples(augment_with_inverse([tuple(x) for x in np.concatenate([arr['train'],arr['valid'],arr['test']])],nrel))
 tie=a.model=='counttrucola'
 baseline=evaluate(test_s,test_q,None,hist_test,filt_test,a.eval_batch_size,device,a.topk,tie,out/'base_ranks.npy')
 order=np.argsort(val_q[:,3],kind='stable');cut=max(1,min(len(order),int(round(len(order)*.8))))
 tr_idx,dev_idx=order[:cut],order[cut:]
 if not len(dev_idx):raise ValueError('Validation split too short for adapter early stopping')
 model=HistoryValidityAdapter(nrel*2,mode='exact_only',rel_emb_dim=16,hidden_dim=64,dropout=.1,gamma=.1,stale_threshold=10).to(device)
 optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
 best_state=None;best_mrr=-np.inf;bad=0;log=[]
 for epoch in range(1,a.epochs+1):
  model.train();shuffled=tr_idx[torch.randperm(len(tr_idx)).numpy()]
  epoch_sum=0.;processed=0
  for st in range(0,len(shuffled),a.batch_size):
   sel=shuffled[st:st+a.batch_size]
   bq=val_q[sel];bs=torch.from_numpy(np.asarray(val_s[sel],dtype=np.float32).copy()).to(device)
   if not torch.isfinite(bs).all():raise ValueError('Non-finite validation scores')
   adjusted,_,_,delta=apply_hva_batch(model,bs,bq,hist_val,a.topk,device)
   gold=torch.tensor(bq[:,2],device=device,dtype=torch.long)
   ce=F.cross_entropy(adjusted,gold,label_smoothing=0.0)
   gold_score=adjusted.gather(1,gold[:,None]).squeeze(1)
   neg=adjusted.clone();neg.scatter_(1,gold[:,None],float('-inf'))
   pair=F.relu(.20-(gold_score-neg.max(dim=1).values)).mean()
   reg=delta.pow(2).mean()
   loss=ce+.25*pair+1e-4*reg
   optimizer.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
   epoch_sum+=loss.item()*len(sel);processed+=len(sel)
  dev=evaluate(val_s, val_q, model,hist_val,filt_val,a.eval_batch_size,device,a.topk,False,
               None) if len(dev_idx)==len(val_q) else evaluate_subset(val_s,val_q,dev_idx,model,hist_val,filt_val,a.eval_batch_size,device,a.topk)
  log.append({'epoch':epoch,'train_loss':epoch_sum/processed,'dev_MRR':dev['MRR']})
  print(f'HVA epoch {epoch} training loss {epoch_sum/processed:.5f} dev MRR {dev["MRR"]:.5f}',flush=True)
  if dev['MRR']>best_mrr:
   best_mrr=dev['MRR'];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
  else:bad+=1
  if epoch>=4 and bad>=3:break
 if best_state is None:raise RuntimeError('No model checkpoint selected')
 model.load_state_dict(best_state)
 hva=evaluate(test_s,test_q,model,hist_test,filt_test,a.eval_batch_size,device,a.topk,tie,out/'hva_ranks.npy')
 torch.save(model.state_dict(),out/'hva_adapter.pt')
 delta={k:float(hva[k]-baseline[k]) for k in ('MRR','Hits@1','Hits@3','Hits@10')}
 result={'model':a.model,'dataset':a.dataset,'seed':a.seed,'pilot':a.pilot,
         'reportable':not a.pilot and not tie and a.dataset!='YAGO',
         'yago_note':'New one-seed cross-dataset extension. Verify upstream YAGO-specific forecasting fidelity and original source before manuscript reporting.' if a.dataset=='YAGO' else '',
         'counttrucola_tie_adjusted_delta':{k:float(hva['expected_uniform_tie_'+k]-baseline['expected_uniform_tie_'+k]) for k in ('MRR','Hits@1','Hits@3','Hits@10')} if tie else {},
         'baseline':baseline,'hva':hva,'delta':delta,'valid_count':len(val_q),
         'train_adapter_count':len(tr_idx),'dev_adapter_count':len(dev_idx),
         'adapter_training_log':log,'HVA_reference':'Unmodified HVA model/history feature and loss formulation from supplied v3 source',
         'evaluation':'original-object filtered full vocabulary, strict >, as manuscript',
         'history':'validation train-only; test train+valid only, t_previous<t',
         'CountTRuCoLa_caveat':'For this sparse symbolic model strict-greater ties can inflate MRR. Report both tie audits and an alternative tie policy before scientific conclusions.' if tie else ''}
 (out/'pair_metrics.json').write_text(json.dumps(result,indent=2))
 print(json.dumps({k:result[k] for k in ('model','dataset','seed','pilot','baseline','hva','delta')},indent=2))

def evaluate_subset(s,q,ids,model,h,f,b,d,k):
 # Chunk gather without materializing the entire selected dataset
 class Rows:
  def __init__(self,m,ix):self.m=m;self.ix=np.asarray(ix)
  def __len__(self):return len(self.ix)
  def __getitem__(self,item):return np.asarray(self.m[self.ix[item]],dtype=np.float32)
 return evaluate(Rows(s,ids),q[ids],model,h,f,b,d,k)

if __name__=='__main__':main()
