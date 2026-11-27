"""RHVC manuscript-aligned broad-history CLI wrapper.

Original archived exact-only implementation is retained in the user's private
archive, not misleadingly presented as the broader-history manuscript model.
Historical RHVC MRR cannot be certified without the original weight/config log.
"""
from pathlib import Path
import runpy
import sys
if __name__ == '__main__':
    root=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root/'scripts'))
    sys.argv=[sys.argv[0],'--backbone','tirgn']+sys.argv[1:]
    runpy.run_path(str(root/'scripts'/'run_rhvc_broad_history.py'),run_name='__main__')
