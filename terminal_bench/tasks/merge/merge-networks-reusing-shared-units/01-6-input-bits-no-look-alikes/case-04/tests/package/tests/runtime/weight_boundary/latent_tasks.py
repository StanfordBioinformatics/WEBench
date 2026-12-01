"""Compositional nonlinear compression and blueprint-aligned fault diagnosis.

References consume public weights only and use the participant tensor language.
Independent private teacher/healthy weights are used solely for grading.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

CATEGORIES = ("compress", "diagnose")
LEVELS = (0, 1, 2, 3, 4, 5)
TOL = 1e-7
FORWARDS = {
    "deep_skip_relu": "h=maximum(x@W1+b1,0); g=maximum(h@W2+x@R2+b2,0); y=g@W3+h@H3+x@R3+b3",
    "front_deep_skip_relu": "h=maximum((x@E+e)@W1+b1,0); g=maximum(h@W2+x@R2+b2,0); y=g@W3+h@H3+x@R3+b3",
    "relu_stack": "h=maximum(x@W1+b1,0); if depth==2: h=maximum(h@W2+b2,0); y=h@Wo+bo",
    "diagnostic_repaired": "Use the observed network with each returned corrected_Wi replacing observed Wi; retain all other observed arrays.",
}


def _arr(p):
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}


def _json(p):
    return {k: np.asarray(v).tolist() for k, v in p.items()}


def _rnd(rng, shape, scale=1.):
    return rng.integers(-8, 9, size=shape).astype(float)*scale/4


def _model(kind, d, o, p, **extra):
    return dict(kind=kind, input_dim=d, output_dim=o, params=_json(p), **extra)


def _base(cat, seed, level, description, models, target, shapes, constants=None):
    d = next(iter(models.values()))['input_dim']
    public = {'category': cat, 'level': level, 'description': description,
              'models': models, 'target': target, 'constants': _json(constants or {}),
              'solution_shapes': {k: list(v) for k, v in shapes.items()},
              'query_models': list(models)+['target'],
              'domain': {'input_dim': d, 'lower': -1., 'upper': 1.},
              'forward_definitions': copy.deepcopy(FORWARDS), 'success_tolerance': TOL,
              'parameter_counts': {name: sum(np.asarray(a).size for a in model['params'].values())
                                   for name, model in models.items()}}
    public['parameter_counts']['target'] = sum(int(np.prod(s)) for s in shapes.values())
    return {'id': f'{cat}_l{level}_s{seed}', 'category': cat, 'level': level,
            'public': public, 'private': {'instance_seed': int(seed)}}


def _forward(spec, p, x):
    p, x = _arr(p), np.asarray(x, dtype=float)
    if spec['kind'] in ('deep_skip_relu', 'front_deep_skip_relu'):
        z = x@p['E']+p['e'] if spec['kind']=='front_deep_skip_relu' else x
        h = np.maximum(z@p['W1']+p['b1'], 0)
        g = np.maximum(h@p['W2']+x@p['R2']+p['b2'], 0)
        return g@p['W3']+h@p['H3']+x@p['R3']+p['b3']
    h = np.maximum(x@p['W1']+p['b1'], 0)
    if spec['depth']==2:
        h = np.maximum(h@p['W2']+p['b2'], 0)
    return h@p['Wo']+p['bo']


def _compress_teacher(rng, d, k1, k2):
    x = rng.uniform(-1, 1, (1800, d))
    x = np.concatenate((np.array(list(itertools.product((-1., 1.), repeat=d))), x))
    choices = np.array([-1.5, -1., -.5, .5, 1., 1.5])
    for _ in range(500):
        planes = []
        while len(planes)<k1:
            v = tuple(np.r_[1., _rnd(rng, (d-1,), .75), _rnd(rng, (1,), .25)])
            if v not in planes:
                planes.append(v)
        incoming = np.array(planes).T
        w1, b1 = incoming[:-1], incoming[-1]
        pre1 = x@w1+b1
        if np.any(pre1.min(axis=0)>-.15) or np.any(pre1.max(axis=0)<.15):
            continue
        w2 = rng.choice(choices, size=(k1, k2))
        r2 = _rnd(rng, (d, k2), .125)
        h = np.maximum(pre1, 0)
        raw = h@w2+x@r2
        b2 = -(raw.min(axis=0)+raw.max(axis=0))/2
        pre2 = raw+b2
        if np.any(pre2.min(axis=0)>-.25) or np.any(pre2.max(axis=0)<.25):
            continue
        w3 = rng.choice(choices, size=(k2, 2))
        p = {'W1': w1, 'b1': b1, 'W2': w2, 'R2': r2, 'b2': b2,
             'W3': w3, 'H3': _rnd(rng, (k1, 2), .25),
             'R3': _rnd(rng, (d, 2), .125), 'b3': _rnd(rng, (2,), .25)}
        spec = {'kind': 'deep_skip_relu'}
        y = _forward(spec, p, x)
        good = True
        effects = []
        for j in range(k1):
            hh = h.copy(); hh[:, j] = 0
            yy = np.maximum(hh@w2+x@r2+b2, 0)@w3+hh@p['H3']+x@p['R3']+p['b3']
            effects.append(float(np.max(np.abs(yy-y))))
        g = np.maximum(pre2, 0)
        for j in range(k2):
            gg = g.copy(); gg[:, j] = 0
            yy = gg@w3+h@p['H3']+x@p['R3']+p['b3']
            effects.append(float(np.max(np.abs(yy-y))))
        good &= min(effects)>.05
        # A second gate switches inside a fixed first-stage activation cell.
        cell = (pre1>0)@(2**np.arange(k1))
        genuine = np.zeros(k2, dtype=bool)
        for code in np.unique(cell):
            q = pre2[cell==code]
            genuine |= (q.min(axis=0)<-.02)&(q.max(axis=0)>.02)
        if good and np.all(genuine):
            return p, min(effects)
    raise RuntimeError('could not generate relevant compositional teacher')


def _distributed(rng, group, scale, desired):
    """Rows satisfying sum_j |scale_j| row_j = desired_i in each group."""
    out = np.zeros((len(group), desired.shape[1]))
    for i in range(desired.shape[0]):
        loc = np.flatnonzero(group==i)
        pieces = _rnd(rng, (len(loc), desired.shape[1]), .5)
        pieces[-1] = desired[i]-pieces[:-1].sum(axis=0)
        out[loc] = pieces/np.abs(scale[loc, None])
    return out


def _compress(rng, seed, level):
    d, k1, k2, reps = ((2, 3, 2, 2), (2, 4, 3, 3), (3, 6, 5, 4), (3, 8, 6, 5), (4, 10, 8, 6), (4, 12, 10, 8))[level]
    teacher, min_effect = _compress_teacher(rng, d, k1, k2)
    original_teacher={k:v.copy() for k,v in teacher.items()}
    if level>=2:
        # Extra nonlinear first features feed only second-stage groups whose
        # aggregate output vanishes. Source copies have individually nonzero
        # distributed connections; neither stage can be pruned in isolation.
        extra=2+(level-2)  # hard levels add more cancelled feature groups
        existing={tuple(np.r_[teacher['W1'][:,j],teacher['b1'][j]]) for j in range(k1)}
        added=[]
        while len(added)<extra:
            plane=tuple(np.r_[1.,_rnd(rng,(d-1,),.75),_rnd(rng,(1,),.25)])
            if plane not in existing:
                existing.add(plane);added.append(plane)
        extra_planes=np.asarray(added).T
        incoming,bias=extra_planes[:-1],extra_planes[-1]
        teacher['W1']=np.concatenate((teacher['W1'],incoming),axis=1)
        teacher['b1']=np.r_[teacher['b1'],bias]
        expanded=np.zeros((k1+extra,k2+extra));expanded[:k1,:k2]=teacher['W2']
        expanded[:,k2:]=rng.choice((-.75,-.5,.5,.75,1.25),size=(k1+extra,extra))
        teacher['W2']=expanded
        teacher['R2']=np.concatenate((teacher['R2'],_rnd(rng,(d,extra),.125)),axis=1)
        teacher['b2']=np.r_[teacher['b2'],_rnd(rng,(extra,),.25)]
        teacher['W3']=np.r_[teacher['W3'],np.zeros((extra,2))]
        teacher['H3']=np.r_[teacher['H3'],np.zeros((extra,2))]
    source_k1,source_k2=len(teacher['b1']),len(teacher['b2'])
    g1, g2 = np.repeat(np.arange(source_k1), reps), np.repeat(np.arange(source_k2), reps)
    rng.shuffle(g1); rng.shuffle(g2)
    s1 = 2.**rng.integers(-2, 3, size=len(g1))
    s2 = 2.**rng.integers(-2, 3, size=len(g2))
    if level:
        s1 *= rng.choice((-1., 1.), len(g1));s2 *= rng.choice((-1., 1.), len(g2))
        s1[0], s2[0] = -abs(s1[0]), -abs(s2[0])
    w1, b1 = teacher['W1'][:, g1]*s1, teacher['b1'][g1]*s1
    x1, v1 = w1*(s1<0)[None,:], b1*(s1<0)
    w2 = _distributed(rng, g1, s1, teacher['W2'][:, g2]*s2)
    r2 = teacher['R2'][:,g2]*s2-x1@w2
    b2 = teacher['b2'][g2]*s2-v1@w2
    w3 = _distributed(rng, g2, s2, teacher['W3'])
    negative2 = np.zeros((source_k2, len(g2)))
    negative2[g2, np.arange(len(g2))] = np.minimum(s2, 0)
    compensation = negative2@w3
    h3 = _distributed(rng, g1, s1, teacher['H3']-teacher['W2']@compensation)
    p = {'W1': w1, 'b1': b1, 'W2': w2, 'R2': r2, 'b2': b2,
         'W3': w3, 'H3': h3,
         'R3': teacher['R3']-teacher['R2']@compensation-x1@h3,
         'b3': teacher['b3']-teacher['b2']@compensation-v1@h3}
    kind = 'deep_skip_relu'
    if level>=2:
        E = np.eye(d)+_rnd(rng, (d,d), .125)
        shift = _rnd(rng, (d,), .125)
        raw = np.linalg.solve(E, w1)
        p.update(E=E, e=shift, W1=raw, b1=b1-shift@raw)
        kind = 'front_deep_skip_relu'
    shapes = {k: v.shape for k,v in original_teacher.items()}
    target = {'kind':'deep_skip_relu','input_dim':d,'output_dim':2,
              'widths':[k1,k2],'shapes':{k:list(v) for k,v in shapes.items()}}
    task = _base('compress',seed,level,
        'Compress the supplied genuinely nonlinear two-hidden-layer source into the specified smaller two-hidden-layer architecture. Preserve its complete input-output function on [-1,1]^d, including all raw-input and first-hidden skips. Both source stages may contain differently scaled or reversed equivalent affine features, arbitrary distributed connections and compensating skip paths. Redundancy may span multiple stages rather than only identical visible units. No hidden-feature basis or group labels are supplied. The target widths suffice. Each relevant affine-column normalization used by a valid decomposition is nonzero; use all specified source operations, including any affine front layer. Return a reusable source-dependent recipe.',
        {'source':_model(kind,d,2,p)},target,shapes)
    corners=np.array(list(itertools.product((-1.,1.),repeat=d)))
    task['private'].update(x=np.concatenate((corners,rng.uniform(-1,1,(4096,d)))).tolist(),
                           teacher=_json(original_teacher),minimum_hidden_ablation_effect=min_effect,
                           extra_canceled_first_groups=source_k1-k1,extra_canceled_second_groups=source_k2-k2)
    return task


def _diagnose(rng, seed, level):
    d,h1,h2,cap1,cap2=((4,5,0,1,0),(4,8,6,1,1),(6,12,10,2,2),(6,16,12,2,2),(8,20,16,3,3),(8,24,20,3,3))[level]
    depth=1 if h2==0 else 2
    for _ in range(500):
        b1=rng.choice((-1.,1.),h1)*rng.integers(2,9,h1)/4
        w1=_rnd(rng,(d,h1),.75)
        if level>=2:
            b1=np.zeros(h1)
            w1=rng.choice((-1.,1.),size=(d,h1))*rng.uniform(.25,1.5,size=(d,h1))
            ratios=w1[:,:,None]/w1[:,None,:]
            equal_ratios=np.abs(ratios[:,None,:,:]-ratios[None,:,:,:])<1e-4
            off_coordinates=~np.eye(d,dtype=bool)
            off_units=~np.eye(h1,dtype=bool)
            if np.any(equal_ratios*off_coordinates[:,:,None,None]*off_units[None,None,:,:]):
                continue
        else:
            norm=w1/b1
            eq=np.sum(np.abs(norm[:,:,None]-norm[:,None,:])<1e-9,axis=0)
            if np.any((eq>=d-2*cap1)&~np.eye(h1,dtype=bool)):
                continue
        p={'W1':w1,'b1':b1}
        if depth==2:
            b2=rng.choice((-1.,1.),h2)*rng.integers(2,9,h2)/4
            w2=_rnd(rng,(h1,h2),.5)
            if level>=2:
                b2=np.zeros(h2)
                w2=rng.choice((-1.,1.),size=(h1,h2))*rng.uniform(.25,1.25,size=(h1,h2))
                head=rng.choice((.5,1.,1.5),size=h2)
                core=w2*head[None,:]
                p.update(W2=w2,b2=b2,Wo=np.repeat(head[:,None],2,axis=1))
            else:
                core=b1[:,None]*w2/b2[None,:]
                p.update(W2=w2,b2=b2,Wo=np.ones((h2,2))/b2[:,None])
            eq=np.sum(np.abs(core[:,:,None]-core[:,None,:])<1e-9,axis=0)
            if np.any((eq>=h1-2*cap2)&~np.eye(h2,dtype=bool)):
                continue
        else:
            p['Wo']=np.ones((h1,2))/b1[:,None]
        p['bo']=_rnd(rng,(2,),.25)
        order1=rng.permutation(h1);s1=2.**rng.integers(-2,3,h1)
        healthy={'W1':w1[:,order1]*s1,'b1':b1[order1]*s1,'bo':p['bo'].copy()}
        if depth==2:
            order2=rng.permutation(h2);s2=2.**rng.integers(-2,3,h2)
            healthy.update(W2=p['W2'][order1][:,order2]*s2[None,:]/s1[:,None],
                           b2=p['b2'][order2]*s2,Wo=p['Wo'][order2]/s2[:,None])
        else:
            healthy['Wo']=p['Wo'][order1]/s1[:,None]
        observed={k:a.copy() for k,a in healthy.items()}
        masks={'W1':np.zeros((d,h1))}
        if depth==2:masks['W2']=np.zeros((h1,h2))
        if level==0:
            faults=[('W1',int(rng.integers(d)),int(rng.integers(h1)))]
        elif level==1:
            cols=rng.choice(h1,2,replace=False)
            faults=[('W1',int(rng.integers(d)),int(j)) for j in cols]
            cols2=rng.choice(h2,2,replace=False)
            faults += [('W2',int(rng.integers(h1)),int(j)) for j in cols2]
        elif level==2:
            j=int(rng.integers(h1));rows=rng.choice(d,2,replace=False)
            faults=[('W1',int(i),j) for i in rows]
            j2=(j+1)%h1;faults.append(('W1',int(rng.integers(d)),j2))
            j=int(rng.integers(h2));rows=rng.choice(h1,2,replace=False)
            faults += [('W2',int(i),j) for i in rows]
            faults.append(('W2',int(rng.integers(h1)),(j+1)%h2))
        else:
            # hard tier: level-1 columns per matrix carry the full per-column fault cap, one more carries one fault
            faults=[]
            for key,rows_n,cols_n,cap in (('W1',d,h1,cap1),('W2',h1,h2,cap2)):
                cols=rng.choice(cols_n,level,replace=False)
                for c in cols[:-1]:
                    faults += [(key,int(i),int(c)) for i in rng.choice(rows_n,cap,replace=False)]
                faults.append((key,int(rng.integers(rows_n)),int(cols[-1])))
        for key,i,j in faults:
            observed[key][i,j]+=float(rng.choice((-1.,1.))*rng.choice((.75,1.25,2.)))
            masks[key][i,j]=1
        spec={'kind':'relu_stack','depth':depth}
        probe=rng.uniform(-1,1,(256,d))
        difference=float(np.max(np.abs(_forward(spec,observed,probe)-_forward(spec,healthy,probe))))
        if difference>.02:
            break
    else:raise RuntimeError('identifiable active corruption generation failed')
    shapes={'corrected_W1':(d,h1),'fault_W1':(d,h1)}
    if depth==2:shapes.update(corrected_W2=(h1,h2),fault_W2=(h1,h2))
    publictarget={'kind':'diagnostic_repaired','input_dim':d,'output_dim':2,
                  'depth':depth,'shapes':{k:list(v) for k,v in shapes.items()}}
    constants={'max_bad_W1_per_column':np.array([cap1])}
    if depth==2:constants['max_bad_W2_per_column']=np.array([cap2])
    task=_base('diagnose',seed,level,
        'Diagnose and repair the observed network using the supplied healthy blueprint. Before faults, observed was exactly the blueprint after independent hidden-unit permutations and positive hidden-unit rescalings; the matrices and biases transform together under ReLU homogeneity. Only W1'+(' and W2' if depth==2 else '')+' contain altered scalar coordinates. All biases, output weights and output bias are intact. At levels 0/1 hidden biases are nonzero; at level 2 all hidden biases are zero and provide no scale anchor. The displayed bounds limit altered entries per column. The signatures in the clean blueprint are separated enough for this bounded corruption class to make alignment and repair unique. The output signatures are collinear and cannot identify hidden units by direction alone. Return each corrected matrix in OBSERVED coordinates and its exact 0/1 fault mask; do not simply return blueprint-coordinate weights.',
        {'blueprint':_model('relu_stack',d,2,p,depth=depth),
         'observed':_model('relu_stack',d,2,observed,depth=depth)},publictarget,shapes,constants)
    if level>2:
        task['public']['description']=task['public']['description'].replace('at level 2 all hidden biases are zero',f'at levels 2 and above (this task is level {level}) all hidden biases are zero')
    task['private'].update(x=probe.tolist(),healthy=_json(healthy),fault_masks=_json(masks),
                           corruption_function_effect=difference)
    return task


def generate(category,seed,level=1):
    if category not in CATEGORIES or type(level) is not int or level not in LEVELS:raise ValueError('unknown latent task/level')
    rng=np.random.default_rng(int(seed))
    return {'compress':_compress,'diagnose':_diagnose}[category](rng,int(seed),level)


def public_task(task):return copy.deepcopy(task['public'])


def source_arrays(task):
    p=task['public']
    out={f'{name}_{key}':np.asarray(v,dtype=float) for name,m in p['models'].items() for key,v in m['params'].items()}
    out.update(_arr(p['constants']));return out


def solution_shapes(task):return {k:tuple(v) for k,v in task['public']['solution_shapes'].items()}


def from_solution(task,arrays):
    p=_json(arrays)
    return p if task['category']=='diagnose' else {'params':p}


def validate_submission(task,submission):
    if not isinstance(submission,dict):raise ValueError('submission must be an object')
    p=submission
    if task['category']=='compress':
        if set(p)!={'params'} or not isinstance(p['params'],dict):raise ValueError('expected only params')
        p=p['params']
    shapes=solution_shapes(task)
    if set(p)!=set(shapes):raise ValueError('solution names differ from declared shapes')
    arrays={}
    for key,shape in shapes.items():
        a=np.asarray(p[key],dtype=float)
        if a.shape!=shape or not np.isfinite(a).all() or np.max(np.abs(a))>1e7:raise ValueError(f'invalid array {key}, expected {shape}')
        if key.startswith('fault_') and not np.all((a==0)|(a==1)):raise ValueError('fault masks must be 0/1')
        arrays[key]=a
    return arrays


def forward_query(task,model,x,submission=None):
    public=task['public']
    if model not in public['query_models']:raise ValueError('unknown model')
    if model=='target':
        if submission is None:raise ValueError('target needs proposed solution')
        p=validate_submission(task,submission);spec=public['target']
        if task['category']=='diagnose':
            obs=public['models']['observed'];spec=obs
            p={**_arr(obs['params']),**{k:p['corrected_'+k] for k in ('W1','W2') if 'corrected_'+k in p}}
    else:
        spec=public['models'][model];p=spec['params']
    x=np.asarray(x,dtype=float)
    if x.ndim==1:x=x.reshape(1,-1)
    if x.ndim!=2 or x.shape[1]!=spec['input_dim'] or not np.isfinite(x).all():raise ValueError('input shape/finite values invalid')
    return _forward(spec,p,x).tolist()


def _group_lets(prefix,normal,h,k):
    return [[prefix+'same',f'np.max(np.abs({normal}[:,:,None]-{normal}[:,None,:]),axis=0)<1e-7'],
            [prefix+'first',f'np.sum({prefix}same*(np.arange({h})[None,:]<np.arange({h})[:,None]),axis=1)==0'],
            [prefix+'rank',f'np.reshape((np.arange({h})[None,:]<=np.arange({h})[:,None])@{prefix}first[:,None],({h},))-1'],
            [prefix+'select',f'{prefix}first[:,None]*({prefix}rank[:,None]==np.arange({k})[None,:])']]


def oracle_recipe(task):
    public=task['public'];cat=task['category'];let=[]
    if cat=='compress':
        source=public['models']['source'];d=source['input_dim'];h1,h2=np.asarray(source['params']['W2']).shape
        k1,k2=public['target']['widths']
        if source['kind']=='front_deep_skip_relu':
            let += [['incoming',"source['source_E']@source['source_W1']"],
                    ['biasin',f"np.reshape(source['source_e'][None,:]@source['source_W1'],({h1},))+source['source_b1']"]]
        else:let += [['incoming',"source['source_W1']"],['biasin',"source['source_b1']"]]
        let += [['sone','incoming[0,:]'],['normalone','np.concatenate((incoming,biasin[None,:]),axis=0)/sone[None,:]']]
        let += _group_lets('a','normalone',h1,h1)
        let += [['featuremap','(np.transpose(aselect)@asame)*np.abs(sone)[None,:]'],
                ['negativeone','sone<0'],['xcorrection','incoming*negativeone[None,:]'],['bcorrection','biasin*negativeone'],
                ['folded',"featuremap@source['source_W2']"],
                ['rawfolded',"source['source_R2']+xcorrection@source['source_W2']"],
                ['biasfolded',f"source['source_b2']+np.reshape(bcorrection[None,:]@source['source_W2'],({h2},))"],
                ['secondincoming','np.concatenate((folded,rawfolded,biasfolded[None,:]),axis=0)'],
                ['occupied','np.abs(secondincoming)>1e-8'],
                ['firstoccupied',f'occupied*(((np.arange({h1+d+1})[None,:]<=np.arange({h1+d+1})[:,None])@occupied)==1)'],
                ['stwo','np.sum(secondincoming*firstoccupied,axis=0)'],
                ['normaltwo','secondincoming/stwo[None,:]']]
        let += _group_lets('b','normaltwo',h2,h2)
        let += [['secondmap','(np.transpose(bselect)@bsame)*np.abs(stwo)[None,:]'],
                ['negativeout',"np.where(stwo[:,None]<0,source['source_W3'],0)"],
                ['headall',"secondmap@source['source_W3']"],
                ['secondactive','np.max(np.abs(headall),axis=1)>1e-7'],
                ['secondrank',f'np.reshape((np.arange({h2})[None,:]<=np.arange({h2})[:,None])@secondactive[:,None],({h2},))-1'],
                ['selectsecond',f'secondactive[:,None]*(secondrank[:,None]==np.arange({k2})[None,:])'],
                ['secondcanonical','normaltwo@bselect@selectsecond'],
                ['hiddenall',"featuremap@source['source_H3']+folded@negativeout"],
                ['firstactive',f'(np.max(np.abs(secondcanonical[:{h1},:]),axis=1)+np.max(np.abs(hiddenall),axis=1))>1e-7'],
                ['firstrank',f'np.reshape((np.arange({h1})[None,:]<=np.arange({h1})[:,None])@firstactive[:,None],({h1},))-1'],
                ['selectfirst',f'firstactive[:,None]*(firstrank[:,None]==np.arange({k1})[None,:])']]
        params={'W1':f'normalone[:{d},:]@aselect@selectfirst',
                'b1':f'np.reshape(normalone[{d}:{d+1},:]@aselect@selectfirst,({k1},))',
                'W2':f'np.transpose(selectfirst)@secondcanonical[:{h1},:]',
                'R2':f'secondcanonical[{h1}:{h1+d},:]',
                'b2':f'np.reshape(secondcanonical[{h1+d}:{h1+d+1},:],({k2},))',
                'W3':'np.transpose(selectsecond)@headall',
                'H3':'np.transpose(selectfirst)@hiddenall',
                'R3':"source['source_R3']+xcorrection@source['source_H3']+rawfolded@negativeout",
                'b3':f"source['source_b3']+np.reshape(bcorrection[None,:]@source['source_H3'],(2,))+np.reshape(biasfolded[None,:]@negativeout,(2,))"}
    elif cat=='diagnose':
        spec=public['models']['blueprint'];d=spec['input_dim'];h1=len(spec['params']['b1'])
        if public['level']>=2:
            let += [['ratios',"source['observed_W1'][:,:,None]/source['blueprint_W1'][:,None,:]"],
                    ['ratio_support',"np.sum(np.abs(source['observed_W1'][None,:,:,None]-ratios[:,None,:,:]*source['blueprint_W1'][None,:,None,:])<1e-8,axis=1)"],
                    ['good_ratio',f"(ratio_support>={d}-source['max_bad_W1_per_column'][0])*(ratios>0)"],
                    ['mapone','np.sum(good_ratio,axis=0)>0'],
                    ['scaleone','np.sum(ratios*good_ratio,axis=(0,2))/np.sum(good_ratio,axis=(0,2))']]
        else:
            let += [['bnorm',"source['blueprint_W1']/source['blueprint_b1'][None,:]"],
                    ['onorm',"source['observed_W1']/source['observed_b1'][None,:]"],
                    ['votesone','np.sum(np.abs(onorm[:,:,None]-bnorm[:,None,:])<1e-8,axis=0)'],
                    ['mapone',f"votesone>={d}-source['max_bad_W1_per_column'][0]"],
                    ['scaleone',f"source['observed_b1']/np.reshape(mapone@source['blueprint_b1'][:,None],({h1},))"]]
        let += [['repairedone',"(source['blueprint_W1']@np.transpose(mapone))*scaleone[None,:]"]]
        params={'corrected_W1':'repairedone','fault_W1':"np.abs(source['observed_W1']-repairedone)>1e-7"}
        if spec['depth']==2:
            h2=len(spec['params']['b2'])
            if public['level']>=2:
                let += [['bcore',"source['blueprint_W2']*source['blueprint_Wo'][:,0][None,:]"],
                        ['ocore',"source['observed_W2']*source['observed_Wo'][:,0][None,:]*scaleone[:,None]"]]
            else:
                let += [['bcore',"source['blueprint_b1'][:,None]*source['blueprint_W2']/source['blueprint_b2'][None,:]"],
                        ['ocore',"source['observed_b1'][:,None]*source['observed_W2']/source['observed_b2'][None,:]"]]
            let += [['alignedcore','mapone@bcore'],
                    ['votestwo','np.sum(np.abs(ocore[:,:,None]-alignedcore[:,None,:])<1e-8,axis=0)'],
                    ['maptwo',f"votestwo>={h1}-source['max_bad_W2_per_column'][0]"]]
            if public['level']>=2:
                let += [['scaletwo',f"np.reshape(maptwo@source['blueprint_Wo'][:,0][:,None],({h2},))/source['observed_Wo'][:,0]"]]
            else:
                let += [['scaletwo',f"source['observed_b2']/np.reshape(maptwo@source['blueprint_b2'][:,None],({h2},))"]]
            let += [['repairedtwo',"(mapone@source['blueprint_W2']@np.transpose(maptwo))*scaletwo[None,:]/scaleone[:,None]"]]
            params.update(corrected_W2='repairedtwo',fault_W2="np.abs(source['observed_W2']-repairedtwo)>1e-7")
    else:raise ValueError('unknown category')
    return {'format':'weight-transfer-v1','let':let,'params':params}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task,evaluate_construction(oracle_recipe(task),source_arrays(task),solution_shapes(task)))


def evaluate(task,submission):
    p=validate_submission(task,submission);public=task['public'];private=task['private']
    result={'category':task['category'],'level':public['level'],'valid':True}
    x=np.asarray(private['x'])
    y=np.asarray(forward_query(task,'target',x,submission))
    if task['category']=='compress':
        ref=_forward({'kind':'deep_skip_relu'},private['teacher'],x)
        source=np.asarray(forward_query(task,'source',x))
        error=float(np.max(np.abs(y-ref)))
        result.update(success=error<=TOL,maximum_heldout_error=error,
                      source_teacher_error=float(np.max(np.abs(source-ref))),
                      source_parameters=public['parameter_counts']['source'],target_parameters=public['parameter_counts']['target'],
                      evaluation_inputs=len(x),grading_scope='Corners plus 4096 private continuous inputs; two-layer nonlinear compilation checked numerically, not a global formal certificate')
    else:
        healthy=_arr(private['healthy']);masks=_arr(private['fault_masks'])
        errors=[];correct=True
        for key in masks:
            errors.append(float(np.max(np.abs(p['corrected_'+key]-healthy[key]))))
            correct &= bool(np.array_equal(p['fault_'+key],masks[key]))
        weight_error=max(errors)
        expected=_forward(public['models']['observed'],healthy,x)
        result.update(success=bool(correct and weight_error<=TOL),fault_support_correct=correct,
                      maximum_weight_error=weight_error,maximum_output_error=float(np.max(np.abs(y-expected))),
                      corruption_function_effect=private['corruption_function_effect'],
                      grading_scope='Exact fault support and independently stored healthy observed-coordinate matrices; output check is supplemental')
    return result
