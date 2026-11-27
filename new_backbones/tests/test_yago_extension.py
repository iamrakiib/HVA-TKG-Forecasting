"""YAGO extension unit tests. Do not interpret as end-to-end YAGO training."""
import json, hashlib, sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'scripts'))

class YagoExtensionTests(unittest.TestCase):
 def test_canonical_yago_specification(self):
  from prepare_dataset import DATASET_INFO
  self.assertEqual(DATASET_INFO['YAGO'],(10623,10,161540,19523,20026))

 def test_yago_preparation_preserves_ids_splits_and_chronology(self):
  from prepare_dataset import prepare,DATASET_INFO,read_rows
  original=DATASET_INFO['YAGO']
  try:
   DATASET_INFO['YAGO']=(5,2,3,2,2)
   with tempfile.TemporaryDirectory() as td:
    td=Path(td);source=td/'source';source.mkdir()
    rows={'train':[[0,0,1,1786],[1,1,2,1787],[2,1,3,1788]],
          'valid':[[4,0,2,1792],[2,0,4,1793]],
          'test':[[4,1,3,1799],[1,0,4,1800]]}
    for name,a in rows.items():
     np.savetxt(source/f'{name}.txt',np.asarray(a),fmt='%d')
    out=td/'out';m=prepare('YAGO',out,source)
    self.assertEqual(m['counts'],{'train':3,'valid':2,'test':2})
    self.assertEqual((out/'YAGO/stat.txt').read_text().split(),['5','2'])
    train=read_rows(out/'YAGO/train.txt')
    val=read_rows(out/'YAGO/valid.txt')
    test=read_rows(out/'YAGO/test.txt')
    self.assertTrue(np.array_equal(train[:,:3],np.asarray(rows['train'])[:,:3]))
    self.assertTrue(np.array_equal(val[:,:3],np.asarray(rows['valid'])[:,:3]))
    self.assertTrue(np.array_equal(test[:,:3],np.asarray(rows['test'])[:,:3]))
    self.assertTrue(train[:,3].max()<val[:,3].min()<test[:,3].min())
  finally:DATASET_INFO['YAGO']=original

 def test_dimnet_runtime_import_os_and_architecture_same(self):
  from run_dimnet_canonical import patch_runtime
  with tempfile.TemporaryDirectory() as tmp:
   dst=Path(tmp)/'runtime';src=ROOT/'upstream/DiMNet'
   patch_runtime(src,dst)
   content=(dst/'src/main.py').read_text()
   self.assertTrue(content.startswith('import os\n'))
   self.assertIn('if os.getenv("HVA_EXPORT_DIR"):',content)
   self.assertIn('utils.set_rand_seed(args.seed)',content)
   for filename in ('model.py','decoder.py','layers.py','utils.py','kgutil.py'):
    self.assertEqual((src/'src'/filename).read_bytes(),(dst/'src'/filename).read_bytes())

 def test_count_rule_import_and_guard_anchor(self):
  from run_count_local import main
  s=(ROOT/'scripts/run_count_local.py').read_text()
  self.assertIn("'tkgl-yago':'YAGO'",s)
  self.assertIn("guard_after='if relb in all_head_rel_tail_t.get(head, {}):'",s)
  source=(ROOT/'upstream/CountTRuCoLa/rule_based/predictor.py').read_text()
  self.assertEqual(source.count('if relb in all_head_rel_tail_t[head]:'),1)
  self.assertIn('REUSING COMPLETED COUNTTRUCOLA RULE FILES',s)
  self.assertIn('dirs_exist_ok=True',s)

 def test_cache_integrity_and_reusable_rule_files(self):
  import yago_seed0_colab as y
  nent,nvalid,ntest=y.NENT,y.NVALID,y.NTEST
  try:
   y.NENT,y.NVALID,y.NTEST=5,2,1
   with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp);d=tmp/'data';d.mkdir()
    qv=np.asarray([[0,0,1,3],[2,0,3,3]],dtype=np.int64)
    qt=np.asarray([[2,0,1,4]],dtype=np.int64)
    np.savetxt(d/'valid.txt',qv,fmt='%d');np.savetxt(d/'test.txt',qt,fmt='%d')
    dump=tmp/'dump';dump.mkdir()
    for split,qa in (('valid',qv),('test',qt)):
     np.save(dump/f'{split}_scores.npy',np.zeros((len(qa),5),dtype=np.float32))
     np.save(dump/f'{split}_queries.npy',qa)
    self.assertTrue(y.verified_dumps(dump,d,True))
    remote=tmp/'remote'
    for name in y.REQUIRED:y.copy_verified(dump/name,remote/name)
    for name in y.REQUIRED:self.assertEqual(y.sha(dump/name),y.sha(remote/name))
    rule_dir=tmp/'run/count_runtime/files/rules';rule_dir.mkdir(parents=True)
    ids=rule_dir/'a-ruleset-ids.txt';strings=rule_dir/'a-ruleset-strings.txt'
    ids.write_text('fake_rule');strings.write_text('fake_rule_string')
    y.copy_rule_files(tmp/'run',remote)
    ids.unlink();strings.unlink()
    y.restore_rule_files(tmp/'run',remote)
    self.assertEqual(ids.read_text(),'fake_rule')
    self.assertEqual(strings.read_text(),'fake_rule_string')
  finally:y.NENT,y.NVALID,y.NTEST=nent,nvalid,ntest

if __name__=='__main__':unittest.main()
