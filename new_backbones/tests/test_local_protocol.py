import os,sys,tempfile,unittest,types,hashlib
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scripts'))

class ProtocolTests(unittest.TestCase):
 def test_count_local_loader_keeps_split_ids_and_inverses(self):
  from local_count_data import install
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)
   rows={'train':[[0,0,1,0],[1,0,2,1],[2,0,1,2]],'valid':[[0,0,2,3]],'test':[[2,0,0,4]]}
   for k,v in rows.items():np.savetxt(p/f'{k}.txt',np.asarray(v),fmt='%d')
   install(p,'tkgl-icews14',3,1)
   sys.path.insert(0,str(ROOT/'upstream'/'CountTRuCoLa'/'rule_based'))
   # Every RuleDataset instance must use the exact local rows.
   from rule_dataset import RuleDataset
   rd=RuleDataset('tkgl-icews14')
   self.assertEqual(len(rd.train_data),6)
   self.assertEqual(len(rd.val_data),2)
   self.assertEqual(len(rd.test_data),2)
   self.assertIn((1,1,0,0),[tuple(x) for x in rd.train_data])
   self.assertEqual(rd.num_rels_half,1)

 def test_count_sparse_export_no_target_insertion(self):
  from count_scores_export import export
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);(p/'stat.txt').write_text('4 2\n')
   for k,row in [('valid',[0,0,1,3]),('test',[0,0,3,4])]:
    np.savetxt(p/f'{k}.txt',np.asarray([row]),fmt='%d')
    (p/f'{k}.rank').write_text(f'0 0 ? {row[3]}\n2 0.7\n')
   res=export(p,p/'valid.rank',p/'test.rank',p/'out')
   s=np.load(p/'out'/'test_scores.npy')
   self.assertAlmostEqual(float(s[0,2]),.7,places=6)
   self.assertEqual(float(s[0,3]),0.0)
   self.assertEqual(res['test']['queries'],1)

 def test_dimnet_patch_retains_architecture_files(self):
  from run_dimnet_canonical import patch_runtime
  with tempfile.TemporaryDirectory() as td:
   src=ROOT/'upstream'/'DiMNet';dst=Path(td)/'runtime';patch_runtime(src,dst)
   for name in ('model.py','decoder.py','layers.py','kgutil.py','utils.py'):
    self.assertEqual((src/'src'/name).read_bytes(),(dst/'src'/name).read_bytes())
   self.assertIn('export_valid',(dst/'src'/'main.py').read_text())
   self.assertIn('utils.set_rand_seed(args.seed)',(dst/'src'/'main.py').read_text())

 def test_dimnet_export_original_query_order(self):
  from dimnet_export_adapter import test_hva
  with tempfile.TemporaryDirectory() as td:
   td=Path(td)
   a=np.array([[0,0,1,3],[0,0,2,3],[1,0,2,4]],dtype=np.int64)
   np.savetxt(td/'valid.txt',a,fmt='%d')
   os.environ['HVA_DATA_DIR']=str(td);os.environ['HVA_EXPORT_DIR']=str(td/'dump')
   sys.modules['config']=types.SimpleNamespace(args=types.SimpleNamespace(history_len=2))
   class Graph:
    def __init__(self,rows):
     self.target_triplets=torch.as_tensor([[s,o,r] for s,r,o,_ in rows],dtype=torch.long)
   class Model:
    def eval(self):return self
    def __call__(self,hist,batch):
     scores=torch.ones((len(batch),4),dtype=torch.float32)*-1
     for i,(s,o,r) in enumerate(batch.tolist()):scores[i,o]=2
     return scores,None
   metrics=test_hva(Model(),[Graph([]),Graph([]),Graph(a[:2]),Graph(a[2:])],1,4,mode='export_valid')
   self.assertEqual(metrics['hits@1'],100)
   self.assertTrue(np.array_equal(np.load(td/'dump'/'valid_queries.npy'),a))
   self.assertEqual(np.load(td/'dump'/'valid_scores.npy').shape,(3,4))

 def test_tie_aware_zero_vector_not_perfect(self):
  from run_hva_pair import evaluate
  q=np.array([[0,0,1,3]],dtype=np.int64)
  r=evaluate(np.zeros((1,5),dtype=np.float32),q,None,None,{(0,0,3):{1}},1,torch.device('cpu'),3,True)
  self.assertEqual(r['MRR'],1.)
  self.assertAlmostEqual(r['expected_uniform_tie_Hits@1'],.2)

if __name__=='__main__':unittest.main()
