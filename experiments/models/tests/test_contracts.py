"""Meaningful contracts: true lightweight models, label-free prediction, counted solver."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import original,make_model,predict,load_eval,fast_batch_metrics
from models import MODELS
from evaluate import evaluate_centers,baseline_centers
from benchmark_time import plain_solve

class Contracts(unittest.TestCase):
    def test_all_models_backward_and_attention_contract(self):
        torch.set_num_threads(1)
        ops=np.zeros((2,8),dtype=np.int64);ops[:,0]=1
        arrays=original.tokenize_program_batch(ops,np.ones_like(ops,dtype=np.float32),
                    np.array([4,8]),np.array([1.,2.]),np.array([0.,3.]))
        inputs=[torch.from_numpy(x) for x in arrays]
        for name in MODELS:
            cfg=dict(model=name,top_k=25,d_model=160,num_ops=22,max_nodes=8,max_len=11)
            m=make_model(cfg)
            if name in ('mlp','gru','lstm'):
                self.assertFalse(any(isinstance(x,torch.nn.MultiheadAttention) for x in m.modules()))
            z,h,n=m(*inputs)
            loss,_=original.interval_set_loss(z,h,n,torch.tensor([[0,1],[2,0]]),
                           torch.tensor([[True,True],[True,False]]),torch.tensor([0,2]),8.)
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters()))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_padding_is_not_input(self):
        ops=np.zeros((2,8),dtype=np.int64);vals=np.zeros((2,8),dtype=np.float32)
        ops[1,3:]=21;vals[1,3:]=99
        arrays=original.tokenize_program_batch(ops,vals,np.array([3,3]),np.ones(2),np.zeros(2))
        for arr in arrays:self.assertTrue(np.array_equal(arr[0],arr[1]))

    def test_fast_metrics_match_original(self):
        torch.manual_seed(42)
        z=torch.randn(12,25);logits=torch.randn(12,25);near=torch.randn(12)
        # Rounded duplicates and logits ties exercise ordered-unique decoding.
        z[:,0:5]=0.;logits[:2,:]=0.
        target=torch.randint(-10,11,(12,4));mask=torch.rand(12,4)>.5;mask[:,0]=True
        nc=target[:,0]
        expected=original.batch_metrics(z,logits,near,target,mask,nc,8.,64.)
        actual=fast_batch_metrics(z,logits,near,target,mask,nc,8.,64.)
        self.assertEqual(expected,actual)

def check_smoke_data(data_dir):
    data,_=load_eval(data_dir,4)
    cfg=dict(model='mlp',top_k=25,num_ops=22,max_nodes=96,max_len=99)
    torch.manual_seed(1);m=make_model(cfg).eval()
    device=torch.device('cpu');a=predict(m,cfg,data,device,4)
    changed=dict(data)
    for key in ['roots_all','root_count','target_centers','target_mask','nearest_center','template_id']:
        if key in changed:changed[key]=np.zeros_like(changed[key])
    b=predict(m,cfg,changed,device,4)
    np.testing.assert_array_equal(a,b)
    for name,center in baseline_centers(data).items():
        counted=evaluate_centers(data,center,[1,9,10],1e-10,20)
        flags,points=plain_solve(data,center,10,1e-10,20)
        np.testing.assert_array_equal(counted[10]['success'],flags)
        np.testing.assert_allclose(counted[10]['x_final'],points,equal_nan=True,rtol=0,atol=0)
        for budget,p in counted.items():
            np.testing.assert_array_equal(p['nf_verification'],np.ones(len(flags)))
            assert np.all(p['nf_total_accounted']>=p['nf_inside_derivative'])
            assert np.all(p['attempts']<=budget)
    print('PASS: labels do not affect prediction; instrumented and uninstrumented solver outputs agree.')

if __name__=='__main__':
    if len(sys.argv)==2 and Path(sys.argv[1]).is_dir():check_smoke_data(sys.argv[1])
    else:unittest.main()
