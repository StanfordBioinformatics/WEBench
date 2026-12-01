"""Task routing, bounded recipes and image-free public bundles for WEB-CD1."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .recipe import evaluate_construction

ROOT = Path(__file__).resolve().parent.parent
MATRIX = {
    'construct': ('symbolic', 'vision'),
    'read': ('tabular', 'signals'),
    'transport': ('graphs', 'signals'),
    'repair': ('tabular', 'temporal'),
    'compress': ('tokens', 'tabular'),
    'transfer': ('tokens', 'vision'),
    'verify': ('symbolic', 'graphs'),
    'diagnose': ('signals', 'temporal'),
}
MODULES = {
    'construct__symbolic': 'temporal_symbolic', 'verify__symbolic': 'temporal_symbolic',
    'repair__temporal': 'temporal_symbolic', 'diagnose__temporal': 'temporal_symbolic',
    'read__tabular': 'tabular_tokens', 'repair__tabular': 'tabular_tokens',
    'compress__tabular': 'tabular_tokens', 'compress__tokens': 'tabular_tokens',
    'transfer__tokens': 'tabular_tokens',
    'transport__graphs': 'graph_signals', 'verify__graphs': 'graph_signals',
    'read__signals': 'graph_signals', 'transport__signals': 'graph_signals',
    'diagnose__signals': 'graph_signals',
    'construct__vision': 'vision', 'transfer__vision': 'vision',
}


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    return x


def canonical(x):
    return json.dumps(plain(x), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def file_hash(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def write(p, x, *, once=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x' if once else 'w') as f:
        json.dump(plain(x), f, indent=2, allow_nan=False)
        f.write('\n')


def module(task_or_block):
    block = task_or_block['block'] if isinstance(task_or_block, dict) else task_or_block
    return importlib.import_module('.'+MODULES[block], __package__)


def generate(block, variant, seed, level=0, evaluation_seed=None):
    if variant not in ('standard', 'nonstandard'):
        raise ValueError('unknown architecture variant')
    t = module(block).generate(block, variant, int(seed), int(level))
    reseed=getattr(module(block),'reseed_evaluation',None)
    if evaluation_seed is not None and reseed is not None:
        changed=reseed(t,int(evaluation_seed))
        if changed is not None:t=changed
    t = plain(t)
    t.update(block=block, operation=block.split('__')[0], domain=block.split('__')[1],
             variant=variant, seed=int(seed), level=int(level),
             id=f'{block}__{variant}__l{level}')
    # Pure construction from a description has no model observations at all.
    t['observation_limit'] = 0 if t['operation'] == 'construct' else 50
    t['public']['information_condition'] = ('description_only' if t['operation']=='construct'
                                            else 'public_weights_synthetic_observations')
    t['public']['real_data_feedback'] = False
    return t


def sources(t):
    return {k: np.asarray(v) for k, v in t['source'].items()}


def public_bundle(t):
    p = t['public']
    text = json.dumps(p).lower()
    for prohibited in ('practice:', 'practice_images', 'source_calibration'):
        if prohibited in text:
            raise ValueError('real-data interface prohibited: '+prohibited)
    if t['operation']=='construct' and t['domain']=='vision' and t['source']:
        raise ValueError('description-only visual construction must have no source arrays')
    return {'format':'web-crossdomain-public-v1', 'id':t['id'], 'block':t['block'],
            'operation':t['operation'], 'domain':t['domain'], 'variant':t['variant'],
            'public':p, 'source':t['source'], 'shapes':t['shapes'], 'counts':t['counts'],
            'observation_limit':t['observation_limit'],
            'source_scope':('formal task-specification arrays only' if t['operation']=='construct'
                            else 'public network parameters and formal specification arrays'),
            'reward_rule':('Valid primary construction meeting the stated gate; historical visual anchors have no fresh-instance reward component.' if t['domain']=='vision' else
                           'Valid primary construction meeting its gate AND the unchanged recipe meeting the gates on all10 fresh same-family instances whose references qualify. Wrong-source and literal controls are reported separately with applicability, not silently pooled into the reward.'),
            'query_policy':'numeric synthetic inputs only; no files, dataset descriptors, photographs, labels or real-example feedback'}


def construct(t, recipe, source_override=None):
    return evaluate_construction(recipe, sources(t) if source_override is None else source_override,
                                 t['shapes'])


def grade(t, recipe, source_override=None, literal=None):
    started = time.perf_counter()
    try:
        params = construct(t, recipe, source_override) if literal is None else literal
        result = plain(module(t).grade(t, params))
        if type(result.get('success')) is not bool:
            raise TypeError('grader must return a boolean success')
        result['valid'] = bool(result.get('valid', True))
        nonfinite=[False]
        def finite_json(value):
            if isinstance(value,float) and not np.isfinite(value):
                nonfinite[0]=True
                return None
            if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
            if isinstance(value,list):return [finite_json(v) for v in value]
            return value
        result=finite_json(result)
        if nonfinite[0]:
            result.update(success=False,nonfinite_execution_or_metric=True)
        if not result['valid']:result['success']=False
    except Exception as e:
        result = {'valid':False, 'success':False, 'error':f'{type(e).__name__}: {e}'}
    result['operator_wall_seconds'] = time.perf_counter()-started
    return result


def query(t, models, inputs, recipe=None):
    """Trusted worker: callers must persist the charge before entering here."""
    validate_inputs(t,inputs)
    # Reject all descriptor/file channels, including nested objects.
    def numeric(x):
        if isinstance(x, list):
            return all(numeric(v) for v in x)
        return isinstance(x, (float,int)) and not isinstance(x,bool) and np.isfinite(x)
    if not all(numeric(row) for row in inputs):
        raise ValueError('only finite numeric synthetic inputs; no descriptors or files')
    if sum(np.asarray(row).size for row in inputs)>262144:
        raise ValueError('synthetic input request exceeds 262144 scalar elements')
    names = set(t['public'].get('query_models', ['source','candidate']))
    if names&{'candidate','target'}:names.update(('candidate','target'))
    if not isinstance(models,list) or not 1 <= len(models) <= 2 or len(set(models))!=len(models):
        raise ValueError('one or two distinct model names required')
    if len(set('candidate' if n=='target' else n for n in models)) != len(models):
        raise ValueError('target and candidate alias the same model')
    if any(n not in names for n in models):
        raise ValueError('unknown model')
    params = construct(t,recipe) if set(models)&{'candidate','target'} else None
    return {n: plain(module(t).forward(t,'candidate' if n=='target' else n,inputs,params)) for n in models}


def validate_inputs(t,inputs):
    """Pure public-domain admission; does not execute any model."""
    if not isinstance(inputs,list) or not 1<=len(inputs)<=8:
        raise ValueError('one to eight synthetic inputs required')
    def numeric(v):
        if isinstance(v,list):return all(numeric(x) for x in v)
        return type(v) in (int,float) and np.isfinite(v)
    if not all(numeric(v) for v in inputs):raise ValueError('finite numeric synthetic inputs only')
    x=np.asarray(inputs,dtype=float)
    shape=tuple(t['public'].get('input_shape',[]))
    if t['domain']=='vision' and x.ndim==2 and x.shape[1]==3072:
        x=x.reshape(-1,3,32,32)
    if not shape or x.shape[1:]!=shape:raise ValueError(f'each synthetic input must have shape{shape}')
    if x.size>262144:raise ValueError('synthetic input scalar limit exceeded')
    if t['domain']=='tokens':
        vocab=int(t['public'].get('vocabulary_size',128))
        if np.any(x!=np.floor(x)) or np.any(x<0) or np.any(x>=vocab):
            raise ValueError('token IDs must be integers within the public vocabulary')
    elif t['block']=='verify__graphs':
        if np.any((x!=0)&(x!=1)):raise ValueError('graph edge indicators must be0or1')
    elif t['block']=='transport__graphs':
        nodes=int(t['public'].get('nodes',8))
        a=x[:,:nodes*nodes].reshape(-1,nodes,nodes)
        if np.any((a!=0)&(a!=1)) or np.any(a!=a.transpose(0,2,1)) or np.any(np.diagonal(a,axis1=1,axis2=2)!=0):
            raise ValueError('adjacency must be a simple binary undirected graph')
        if np.any(np.abs(x[:,nodes*nodes:])>1):raise ValueError('node features must lie in[-1,1]')
    elif np.any(np.abs(x)>1):raise ValueError('synthetic values must lie in[-1,1]')
    validator=getattr(module(t),'validate_inputs',None)
    if validator is not None:validator(t,inputs)
    return inputs


def observation_extent(t,inputs,n_models):
    count=len(inputs)*n_models
    p,c=t['public'],t['counts']
    steps=c.get('temporal_horizon') or c.get('sequence_length') or c.get('sequence_horizon')
    shape=p.get('sequence_shape')
    if steps is None and isinstance(shape,list) and shape:steps=shape[0]
    if steps is None and t['domain']=='tokens':steps=p['input_shape'][0]
    if steps is None and t['domain']=='signals':steps=p['input_shape'][0]
    nodes=(c.get('nodes') or c.get('node_count') or c.get('graph_nodes') or
           (4 if t['block']=='verify__graphs' else 8)) if t['domain']=='graphs' else None
    return {'scalar_elements':sum(np.asarray(x).size for x in inputs)*n_models,
            'timesteps':int(steps)*count if steps is not None else 0,
            'graph_nodes':int(nodes)*count if nodes is not None else 0}


def case_seed(block, variant, role='primary', index=0):
    # Paired architectures share task randomness rather than different hidden functions.
    token = f'WEB-CD1/20261106/{block}/{role}/{index}'
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], 'big')


def qualify(block, variant, level=0, fresh_n=10,primary_seed=None,fresh_seeds=None,evaluation_seeds=None):
    primary_seed=case_seed(block,variant) if primary_seed is None else primary_seed
    fresh_seeds=fresh_seeds or [case_seed(block,variant,'fresh',i) for i in range(fresh_n)]
    evaluation_seeds=evaluation_seeds or [None]*(fresh_n+1)
    t = generate(block,variant,primary_seed,level,evaluation_seeds[0])
    t['private']['fresh_instance_seeds']=list(fresh_seeds)
    t['private']['evaluation_seed_book']=list(evaluation_seeds)
    public_bundle(t)
    primary = grade(t,t['reference'])
    if t['domain']=='vision':
        return t, {'format':'web-crossdomain-qualification-v1','case_id':t['id'],
                   'primary_task_sha256':digest(t),'primary':primary,'fresh':[],'controls':[],
                   'qualified_reference_n':0,'fresh_n':0,'reference_qualified':bool(primary.get('success')),
                   'status':'privileged_primary_capacity_witness_only' if primary.get('success') else 'reference_failed_do_not_dispatch',
                   'no_Astra_calls':True,'GPU_seconds':0,
                   'interpretation':'Historical anchor, primary only; no fresh-image, fresh-donor or matched-information reference claim.'}
    fresh, controls = [], []
    literal = construct(t,t['reference']) if primary.get('valid') else None
    for i,seed in enumerate(fresh_seeds):
        ft = generate(block,variant,seed,level,evaluation_seeds[i+1])
        result = grade(ft,ft['reference'])
        fresh.append({'seed':ft['seed'],'task_sha256':digest(ft),'reference':result,
                      'literal_control':grade(ft,{},literal=literal) if literal is not None else None})
        if i == 0 and t['source'] and set(t['source'])==set(ft['source']):
            controls.append({'kind':'wrong_source_reference',
                             'result':grade(t,t['reference'],source_override=sources(ft))})
    feasible = primary.get('success') and all(r['reference'].get('success') for r in fresh)
    return t, {'format':'web-crossdomain-qualification-v1','case_id':t['id'],
               'primary_task_sha256':digest(t),'primary':primary,'fresh':fresh,'controls':controls,
               'qualified_reference_n':sum(r['reference'].get('success',False) for r in fresh),
               'fresh_n':fresh_n, 'reference_qualified':bool(feasible),
               'status':'reference_qualified_pending_independent_review' if feasible else 'reference_failed_do_not_dispatch',
               'no_Astra_calls':True,'GPU_seconds':0,
               'interpretation':'Synthetic control qualification; does not establish intrinsic model hardness, global guarantees or optimum.'}
