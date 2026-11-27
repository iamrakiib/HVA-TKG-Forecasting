"""Local canonical source adapter for the ORIGINAL CountTRuCoLa RuleDataset.
Avoids TGB re-indexing/split conversion. Monkeypatches only dataset I/O,
not rules, confidence estimation, inference, or aggregation.
"""
from pathlib import Path
import sys,types
import numpy as np


def install(data_dir,dataset_name,num_entities,num_relations):
 data_dir=Path(data_dir).resolve()
 if not data_dir.exists():raise FileNotFoundError(data_dir)
 arrays={k:np.loadtxt(data_dir/f'{k}.txt',dtype=np.int64,ndmin=2,usecols=(0,1,2,3)) for k in ('train','valid','test')}
 if any(np.any(z[:,1]>=num_relations) or np.any(z[:,1]<0) for z in arrays.values()):
  raise ValueError('Original relation ids outside canonical range')
 if any(np.any(z[:,[0,2]]>=num_entities) or np.any(z[:,[0,2]]<0) for z in arrays.values()):
  raise ValueError('Entity ids outside canonical range')
 def augment(raw):
  inv=raw.copy();inv[:,0]=raw[:,2];inv[:,2]=raw[:,0];inv[:,1]=raw[:,1]+num_relations
  out=np.empty((2*len(raw),4),dtype=np.int64)
  out[0::2]=raw;out[1::2]=inv
  return out
 class LocalDataset:
  def __init__(self,name,root='datasets',preprocess=True):
   if name!=dataset_name:raise ValueError(f'Dataset name must be {dataset_name}')
   self.name=name;self.root=str(data_dir);self.num_nodes=num_entities;self.num_rels=2*num_relations
   rows=[];masks=[]
   for k in ('train','valid','test'):
    a=augment(arrays[k]);rows.append(a)
   self.edge_type=np.concatenate([r[:,1] for r in rows])
   self.full_data={'sources':np.concatenate([r[:,0] for r in rows]),
                   'destinations':np.concatenate([r[:,2] for r in rows]),
                   'timestamps':np.concatenate([r[:,3] for r in rows])}
   for ix,name in enumerate(('train_mask','val_mask','test_mask')):
    self.__dict__[name]=np.concatenate([np.full(len(z),i==ix,dtype=bool) for i,z in enumerate(rows)])
 def mappings(root):
  return ({i:f'entity_{i}' for i in range(num_entities)},
          {i:f'relation_{i}' if i<num_relations else f'inverse_relation_{i-num_relations}'
            for i in range(2*num_relations)})
 # The original RuleDataset imports TGB classes only to load datasets and
 # mapping labels. We substitute a local data-only provider with identical API.
 pkgs=['tgb','tgb.linkproppred','tgb.utils']
 for name in pkgs:
  if name not in sys.modules:
   m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m
 name='tgb.linkproppred.dataset';mod=types.ModuleType(name)
 mod.LinkPropPredDataset=LocalDataset;sys.modules[name]=mod
 name='tgb.utils.utils';mod=types.ModuleType(name)
 mod.read_id_to_string_mappings=mappings;sys.modules[name]=mod
 return arrays
