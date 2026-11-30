"""Bind Stage2/3/4 sources and predictions. No model loading or new data."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from common5 import *
from diagnostics5 import validate_additive
from stage3_inputs import prepare
from matched_core import accepted


def load_stage4(args):
    root=args.stage4_root
    p=read_json(root/'protocol.json');e=read_json(root/'evaluation_complete.json')
    require(e.get('status')=='ok' and e.get('n_training_runs')==5 and e.get('n_draws')==3,'Stage4 evaluation incomplete')
    require(e['protocol_sha256']==p['protocol_sha256'],'Stage4 completion/protocol mismatch')
    require(sha_file(root/'trained_cohort.json')==e['trained_cohort_sha256'],'Stage4 trained cohort changed')
    require(tuple(p['train_seeds'])==SEEDS and tuple(p['draws'])==DRAWS,'Stage4 seed/draw protocol differs')
    require(p['all_runs_initialized_from_scratch'] is True,'Not an independent training cohort')
    require(p['policy']['selected_budget']==10 and p['policy']['tol']==1e-10,'Expected fixed B=10 and original tau=1e-10')
    for k in ('evaluator','benchmark','base','expr','complex_runtime'):
        check_record(p['sources'][k])
    return p


def bind_draw(args,p,did):
    dr=next(x for x in p['fresh_draws'] if int(x['draw_id'])==did)
    for r in dr['shards']:check_record(r)
    ctx=prepare(SimpleNamespace(stage2_root=args.stage2_root,
        frozen_policy=Path(p['frozen_policy_record']['path']),project=args.project,
        evaluator=Path(p['sources']['evaluator']['path']),benchmark=Path(p['sources']['benchmark']['path']),
        draw=did,out=args.out_root/'binding'/f'draw_{did}',mode='full',expected_n=args.expected_n,smoke_samples=64))
    require(ctx['budget']==10 and ctx['tol']==1e-10,'Frozen policy changed')
    require(ctx['manifest']['template_count']==args.expected_templates,'Unexpected template count; do not conflate PC-Root20 with 28-template R48')
    validate_additive(ctx['spec'])
    return ctx


def load_units(args,p,ctx,did):
    n=len(ctx['center']);ids=ids_of(ctx['spec']);units=[]
    rpath=args.stage2_root/'evaluation'/f'fresh_draw_{did}_predictions.npz'
    units.append(dict(name='reference_global_b10',role='frozen_reference',training_seed=None,budget=10,
                      center=ctx['center'],reference=ctx['reference'],input_record=file_record(rpath)))
    for seed in SEEDS:
        rd=args.stage4_root/'evaluation'/f'seed_{seed}'/f'draw_{did}'
        c=read_json(rd/'complete.json');j=read_json(rd/'job.json')
        require(c.get('status')=='ok' and c['job_sha256']==digest(j),'Stage4 job/receipt mismatch')
        require(j['protocol_sha256']==p['protocol_sha256'] and j['seed']==seed and j['draw_id']==did,'Wrong Stage4 evaluation job')
        rp=rd/'predictions.npz';require(sha_file(rp)==c['predictions_sha256'],f'Stage4 predictions changed: {rp}')
        arr=align(read_npz(rp),ids,f'seed{seed}/draw{did}')
        require(arr['global_center'].shape==(n,) and np.isfinite(arr['global_center']).all(),'Invalid global centers')
        require(np.array_equal(arr['success'],accepted(arr['x_final'],arr['residual'],ctx['lo'],ctx['hi'],1e-10)), 'Invalid saved acceptance flags')
        require(np.all(arr['training_seed']==seed) and np.all(arr['draw_id']==did),'Prediction metadata mismatch')
        units.append(dict(name=f'seed_{seed}_global_b10',role='independent_training',training_seed=seed,budget=10,
                          center=arr['global_center'],reference=arr,input_record=file_record(rp)))
    if did==0:
        protocol3=read_json(args.stage3_root/'protocol.json')
        for name in BASELINES:
            rp=args.stage3_root/'predictions'/f'{name}.npz'
            ar=align(read_npz(rp),ids,name)
            group={'midpoint_b1':'midpoint','midpoint_b10':'midpoint',
                   'uniform_starts_s10_b10':'uniform_starts_s10',
                   'grid_ranked_g129_b10':'grid_ranked_g129'}[name]
            receipt=read_json(args.stage3_root/'groups'/f'{group}.json')
            rel='predictions/'+rp.name
            require(sha_file(rp)==receipt['hashes'][rel],f'Stage3 predictions changed: {rp}')
            require(receipt['protocol_fingerprint']==protocol3['fingerprint'],'Stage3 source protocol differs')
            require(np.array_equal(ar['success'],accepted(ar['x_final'],ar['residual'],ctx['lo'],ctx['hi'],1e-10)),'Stage3 invalid gate')
            units.append(dict(name=name,role='deterministic_baseline',training_seed=None,
                              budget=1 if name=='midpoint_b1' else 10,center=None,reference=ar,input_record=file_record(rp)))
    return units


def selected_rows(ctx,mode,smoke_n):
    n=len(ctx['center'])
    if mode=='full':return np.arange(n,dtype=np.int64)
    # Membership cannot depend on method outcomes, residuals, or seed performance.
    ids=ids_of(ctx['spec']);did=ctx['manifest']['draw_id']
    idx=sorted(range(n),key=lambda i:hashlib.sha256(f'stage5-smoke:{did}:{ids[i]}'.encode()).digest())[:min(n,smoke_n)]
    return np.sort(np.asarray(idx,np.int64))


def bind_all(args):
    p=load_stage4(args);records=[]
    for did in DRAWS:
        ctx=bind_draw(args,p,did);units=load_units(args,p,ctx,did)
        records.append({'draw_id':did,'generator_seed':ctx['draw_seed'],
                        'input_manifest':ctx['manifest'],
                        'units':[{k:v for k,v in u.items() if k not in ('center','reference')} for u in units]})
    env=versions()
    require(env['packages']['mpmath'] is not None,'mpmath is missing. Install only into the active venv: python -m pip install mpmath==1.3.0')
    cfg={
      'schema':'numerical_robustness_stage5_v1','basis_stage4_protocol':p['protocol_sha256'],
      'scope':'existing 28-template source-0 R48; diagnostic sensitivity, NOT model or tolerance selection',
      'base_tolerance':1e-10,'sensitivity_tolerances':list(TOLS),'frozen_budget':10,
      'training_seeds':list(SEEDS),'draws':records,'mode_membership':'smoke by fixed hash, full all rows',
      'expected_n':args.expected_n,'expected_templates':args.expected_templates,'fixture_only':args.fixture,
      'chunk_size':args.chunk_size,'smoke_n':args.smoke_n,
      'normalization':{'formula':'abs(f)/(abs(bias)+sum(abs(atom_coef_j*phi_j(a*x+b))))',
        'outer_coefficients_only':True,'inner_and_affine_parameters_fixed':True,
        'zero_denominator_rule':'0 only if numerator is zero, otherwise unavailable/inf',
        'nonfinite_rule':'unavailable; never counted as normalized pass',
        'gate_unchanged':True,'diagnostic_cost_not_in_online_cost':True},
      'precision':{'dps':[80,120],'relative_to_term_scale_agreement_threshold':'1e-50',
        'all_global_failures_at_base_tol':True,'successful_per_family_per_unit':4,
        'largest_accepted_residual_per_unit_per_tolerance':8,'all_final_clipped_global_outputs':True,
        'coefficient_import':'exact binary values from stored floats, not decimal rounding',
        'evaluate_unclipped_and_runtime_guarded':True,'high_precision_is_not_interval_certification':True,
        'root_polish':'diagnostic ONLY on stored root labels of distinct failed global equations, max60 Newton steps',
        'do_not_change_original_success_flags':True},
      'online_cost':'same search+Newton/rescue+one final gate; normalization/HP/traces recorded as offline diagnostics',
      'no_training':True,'no_model_ranking':True,'no_tolerance_selection':True,
      'seed_draws_not_independent_equation_replicates':True,
      'environment':env,'code_hashes':{q.name:sha_file(q) for q in sorted(Path(__file__).parent.glob('*.py'))},
      'paths':{k:str(getattr(args,k)) for k in ('project','stage2_root','stage3_root','stage4_root')},
    }
    cfg['protocol_sha256']=digest(cfg);freeze_json(args.out_root/'protocol.json',cfg)
    print('[BOUND] Stage2 reference + 5 trained models, 3 draws, 4 deterministic baselines on draw0',flush=True)
    print('[PLAN] 88 method/draw/tolerance jobs, each restarts from original seeds',flush=True)
    return p,cfg
