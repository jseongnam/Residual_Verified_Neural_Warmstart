from __future__ import annotations
import sys,tempfile,unittest,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_roots7 import *
from provenance7 import extract_source_evidence,empirical_parameter_table,templates_table


def row(power=2,bias=-1.0):
    return dict(equation_id=np.array([2**63+1],np.uint64),bias=np.array([bias]),n_terms=np.array([1]),
        atom_type=np.array([[0,255]]),atom_coef=np.array([[1.,0.]]),atom_p1=np.array([[power,0.]],float),
        atom_p2=np.zeros((1,2)),affine_a=np.ones(1),affine_b=np.zeros(1),valid_x_lo=np.array([-2.]),
        valid_x_hi=np.array([2.]),template_id=np.array([0]),roots_all=np.array([[-1.,1.,np.nan]]),
        root_count=np.array([2]),root_nearest=np.array([1.]))
class Toy:
    def evaluate_equation(self,s,x):
        zz=s['affine_a'][:,None]*x+s['affine_b'][:,None] if x.ndim==2 else s['affine_a']*x+s['affine_b']
        b=s['bias'][:,None] if x.ndim==2 else s['bias']
        p=s['atom_p1'][:,0,None] if x.ndim==2 else s['atom_p1'][:,0]
        return zz**p+b
    def evaluate_derivative(self,s,x):
        p=s['atom_p1'][:,0,None] if x.ndim==2 else s['atom_p1'][:,0]
        return p*x**(p-1)

class AuditTests(unittest.TestCase):
    def test_01_two_stored(self):
        s=row();rr,q,ll=labels_audit(Toy(),s,s,np.array([-2.]),np.array([2.]))
        self.assertEqual(q['stored_root_count_max'],2);self.assertEqual(rr[0]['labels_verified_at_primary_tol'],2)
    def test_02_out_domain(self):
        s=row();s['roots_all'][0,0]=-3
        r,_,_=labels_audit(Toy(),s,s,np.array([-2.]),np.array([2.]));self.assertEqual(r[0]['finite_out_of_domain_labels'],1)
    def test_03_nonfinite(self):
        s=row();s['roots_all'][0,0]=np.nan
        r,_,_=labels_audit(Toy(),s,s,np.array([-2.]),np.array([2.]));self.assertEqual(r[0]['active_nonfinite_labels'],1)
    def test_04_dup(self):
        s=row();s['roots_all'][0,0]=1
        r,_,_=labels_audit(Toy(),s,s,np.array([-2.]),np.array([2.]));self.assertEqual(r[0]['duplicate_stored_label_slots'],1)
    def test_05_root_count_bad(self):
        s=row();s['root_count'][0]=9
        with self.assertRaises(IntegrityError):label_arrays(s)
    def test_06_fractional_count(self):
        s=row();s['root_count']=np.array([1.5])
        with self.assertRaises(IntegrityError):label_arrays(s)
    def test_07_other_root_success(self):
        s=row();a={'equation_id':s['equation_id'],'x_final':np.array([-1.]),'residual':np.array([0.]),'success':np.array([True])}
        r,q=prediction_audit(Toy(),s,s,np.array([-2.]),np.array([2.]),a,[[-1,1]],1e-10,'toy')
        self.assertEqual(q[0]['accepted_matching_other_not_designated_label'],1)
    def test_08_new_root_not_rejected(self):
        s=row();a={'equation_id':s['equation_id'],'x_final':np.array([-1.]),'residual':np.array([0.]),'success':np.array([True])}
        r,q=prediction_audit(Toy(),s,s,np.array([-2.]),np.array([2.]),a,[[1]],1e-10,'toy')
        self.assertEqual(q[0]['accepted_not_near_any_stored_label'],1);self.assertTrue(a['success'][0])
    def test_09_bad_gate(self):
        s=row();a={'equation_id':s['equation_id'],'x_final':np.array([0.]),'residual':np.array([1.]),'success':np.array([True])}
        with self.assertRaises(IntegrityError):prediction_audit(Toy(),s,s,np.array([-2.]),np.array([2.]),a,[[-1,1]],1e-10,'toy')
    def test_10_definition_excludes_labels(self):
        s=row();h=exact_definition_fingerprint(s,0);s['roots_all'][:]=25;s['equation_id'][:]=8;s['root_nearest'][:]=7
        self.assertEqual(h,exact_definition_fingerprint(s,0))
    def test_11_definition_active(self):
        s=row();h=exact_definition_fingerprint(s,0);s['atom_coef'][0,0]=2
        self.assertNotEqual(h,exact_definition_fingerprint(s,0))
    def test_12_definition_inactive(self):
        s=row();h=exact_definition_fingerprint(s,0);s['atom_coef'][0,1]=2
        self.assertEqual(h,exact_definition_fingerprint(s,0))
    def test_13_wrong_source(self):
        s=row();s['program_source_kind']=np.array([2])
        with self.assertRaises(IntegrityError):exact_definition_fingerprint(s,0)
    def test_13b_infinite_raw_bounds_allowed(self):
        s=row()
        s['valid_x_lo'][0] = -np.inf
        s['valid_x_hi'][0] = np.inf
        h1 = exact_definition_fingerprint(s,0)
        h2 = exact_definition_fingerprint(s,0)
        self.assertEqual(h1,h2)

    def test_13c_nan_raw_bound_rejected(self):
        s=row()
        s['valid_x_lo'][0] = np.nan
        with self.assertRaises(IntegrityError):
            exact_definition_fingerprint(s,0)
    def test_14_unsigned_id(self):self.assertEqual(ids_of(row())[0],str(2**63+1))
    def test_15_two_detected(self):
        q=detect_sampled_roots(Toy(),row(),-2,2,[],129)
        self.assertEqual(q['detected_count'],2);self.assertFalse(q['total_real_root_count_certified'])
    def test_16_touching_root(self):
        q=detect_sampled_roots(Toy(),row(bias=0),-1.3,1.7,[],129)
        self.assertEqual(q['detected_count'],1);self.assertAlmostEqual(q['detected_candidates'][0],0,places=7)
    def test_17_no_root(self):
        q=detect_sampled_roots(Toy(),row(bias=1),-2,2,[],129)
        self.assertEqual(q['detected_count'],0)
    def test_18_sample_selection(self):
        ids=['4','1','3','2'];f=np.array([0,0,1,1]);a=stratified_rows(ids,f,0,1);b=stratified_rows(ids,f,0,1)
        self.assertEqual(a,b);self.assertEqual(len(a),2)
    def test_19_breakpoint(self):
        s=row();s['atom_type'][0,0]=5;s['atom_p1'][0,0]=1
        self.assertEqual(domain_breakpoints(s,-2,2),[-1.])
    def test_20_full_source_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'generate.py';p.write_text('def sample(rng, tid):\n    if tid == 0:\n        a = rng.uniform(.5,3.)\n        b = a*2\n    return a\n')
            out=extract_source_evidence(p,Path(d)/'out');self.assertEqual(out['sampling_expressions'],1)
    def test_21_empirical_not_bounds(self):
        s=row();s['params']=np.array([[2.]]);s['param_mask']=np.array([[True]])
        rr=empirical_parameter_table(s,{'templates':[{'id':0,'param_names':['A']}]},'fixture')
        self.assertEqual(rr[0]['observed_min'],2);self.assertIn('NOT generator',rr[0]['meaning'])
    def test_22_no_cached_label_gate(self):
        s=row();a={'equation_id':s['equation_id'],'x_final':np.array([0.]),'residual':np.array([0.]),'success':np.array([True])}
        r,q=prediction_audit(Toy(),s,s,np.array([-2.]),np.array([2.]),a,[[-1,1]],1e-10,'toy')
        self.assertEqual(q[0]['gate_disagreement_count'],1)

if __name__=='__main__':unittest.main(verbosity=2)
