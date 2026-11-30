"""Static source/manifest evidence extraction. Does not import a generator."""
from __future__ import annotations
import ast,json,hashlib
from pathlib import Path
import numpy as np
from matched_core import sha_file, write_csv, write_json


def extract_source_evidence(path,out):
    path=Path(path);text=path.read_text(encoding='utf-8');tree=ast.parse(text)
    parent={child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    sampling=[];functions=[];rules=[]
    random_names={'uniform','normal','lognormal','integers','randint','choice','random','standard_normal','triangular','beta'}
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            low=node.name.lower()
            if any(t in low for t in ('root','sample','generat','template','domain','split','valid')):
                functions.append({'function':node.name,'line_start':node.lineno,'line_end':node.end_lineno,'source':ast.get_source_segment(text,node)})
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in random_names:
            chain=[];fn='module';cur=node
            while cur in parent:
                par=parent[cur]
                if isinstance(par,ast.If):
                    branch='then' if any(cur is q for q in par.body) else ('else' if any(cur is q for q in par.orelse) else 'condition')
                    chain.append(f'{ast.unparse(par.test)} [{branch}]')
                if isinstance(par,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    fn=par.name;break
                cur=par
            nearest=parent.get(node,node)
            sampling.append({'source_file':path.name,'line':node.lineno,'function':fn,
                'sampler':ast.unparse(node.func),'call':ast.unparse(node),
                'enclosing_statement':ast.unparse(nearest),'branch_context':' ; '.join(reversed(chain)),
                'meaning':'source expression; not inferred distribution or observed min/max'})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_csv(out/(path.stem+'_sampling_expressions.csv'),sampling)
    write_json(out/(path.stem+'_root_generation_functions.json'),functions)
    (out/(path.stem+'_numbered_source.txt')).write_text('\n'.join(f'{i:5d}: {s}' for i,s in enumerate(text.splitlines(),1))+'\n',encoding='utf-8')
    return {'path':str(path),'sha256':sha_file(path),'sampling_expressions':len(sampling),'root_related_functions':len(functions)}


def templates_table(meta):
    rows=[]
    for t in meta.get('templates',[]):
        rows.append({'template_id':t.get('id'),'key':t.get('key'),'symbolic':t.get('symbolic'),
                     'name_ko':t.get('name_ko'),'parameter_names':json.dumps(t.get('param_names',[]),ensure_ascii=False),
                     'source':'generator manifest, synthetic template; not field/engineering measurement'})
    return rows


def empirical_parameter_table(raw,meta,corpus):
    if 'params' not in raw:return []
    p=np.asarray(raw['params']);mask=np.asarray(raw.get('param_mask',np.isfinite(p)),bool)
    mapping={int(t['id']):t for t in meta.get('templates',[])};rows=[]
    for tid in np.unique(raw['template_id']):
        select=raw['template_id']==tid;t=mapping.get(int(tid),{});names=t.get('param_names',[])
        for j in range(p.shape[1]):
            x=p[select,j];m=mask[select,j]&np.isfinite(x)
            if not m.any():continue
            rows.append({'corpus':corpus,'template_id':int(tid),'template_key':t.get('key',''),
                'parameter_index':j,'parameter_name':names[j] if j<len(names) else f'parameter_{j}',
                'n':int(m.sum()),'observed_min':float(x[m].min()),'observed_max':float(x[m].max()),
                'meaning':'empirical extrema only; NOT generator sampling bounds; derived targets may appear'})
    return rows
