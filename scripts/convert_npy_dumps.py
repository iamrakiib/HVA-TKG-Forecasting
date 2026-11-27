#!/usr/bin/env python3
"""Bridge new-backbone memory-mapped score files to legacy NPZ control runners."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dump-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
if __name__=='__main__':
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for split in ('valid','test'):
  x=np.load(a.dump_dir/f'{split}_scores.npy',mmap_mode='r',allow_pickle=False);q=np.load(a.dump_dir/f'{split}_queries.npy',allow_pickle=False)
  if x.dtype!=np.float32 or x.ndim!=2 or q.shape!=(len(x),4):raise ValueError('Invalid paired dump')
  for i in range(0,len(x),128):
   if not np.isfinite(x[i:i+128]).all():raise ValueError('Nonfinite scores')
  np.savez(a.out/f'{split}.npz',scores=x,triples=q,entity=np.array(['object']))
