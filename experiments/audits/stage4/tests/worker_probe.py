"""Exercise importability of the unchanged dataset class under forkserver."""
from pathlib import Path
import multiprocessing as mp
import tempfile
from test_stage4 import tiny_protocol, fit
if __name__=='__main__':
    mp.set_start_method('forkserver',force=True)
    with tempfile.TemporaryDirectory() as d:
        p=tiny_protocol(Path(d));p['hyperparameters']['num_workers']=1
        fit(p,1234,Path(d)/'smoke',smoke=True)
    print('FORKSERVER_DATASET_PASS')
