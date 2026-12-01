"""Four explicitly historical visual anchors, with zero real-image feedback.

These small nets preserve comparison to the two original failures. The new
cross-domain evidence comes from the 28 non-vision cells. Historical images
are reused and the vision replay scope is fixed-function image resampling.
"""
from __future__ import annotations
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np
from .vision_model import conv2d,weird_forward,WEIRD_SHAPES

BLOCKS=('construct__vision','transfer__vision')
STANDARD_SHAPES={'w1':[16,3,3,3],'b1':[16],'w2':[51,16,3,3],
                 'b2':[51],'head':[51,2],'bias':[2]}
_PREDICTIONS={}


def assets():
    return Path(os.environ.get('CROSSDOMAIN_ASSETS',str(Path(__file__).resolve().parent.parent/'campaign_assets')))


@lru_cache(None)
def load(name):
    with np.load(assets()/name,allow_pickle=False) as f:return {k:np.array(f[k]) for k in f.files}


def pool(x):
    n,c,h,w=x.shape
    return x.reshape(n,c,h//2,2,w//2,2).mean((3,5))


def standard_forward(p,x):
    h=pool(np.maximum(conv2d(x,p['w1'],p['b1'],pad=1),0))
    h=pool(np.maximum(conv2d(h,p['w2'],p['b2'],pad=1),0))
    return h.max((2,3))@p['head']+p['bias']


def infer(p,x,variant):
    fn=standard_forward if variant=='standard' else weird_forward
    result=[]
    with np.errstate(all='ignore'):
        for i in range(0,len(x),32):result.append(fn(p,np.asarray(x[i:i+32],dtype=np.float64)))
    return np.concatenate(result)


def literal_recipe(params):
    bindings=[];outputs={}
    for k,v in params.items():
        a=np.asarray(v);names=[]
        for i,start in enumerate(range(0,a.size,512)):
            name=f'privileged_{k}_{i}';names.append(name)
            bindings.append([name,'np.array('+json.dumps(a.ravel()[start:start+512].tolist(),separators=(',',':'))+')'])
        expression=names[0] if len(names)==1 else 'np.concatenate(('+','.join(names)+',),axis=0)'
        outputs[k]='np.reshape('+expression+','+repr(tuple(a.shape))+')'
    return {'format':'weight-transfer-v1','let':bindings,'params':outputs}


def standard_transfer_recipe():
    return {'format':'weight-transfer-v1','let':[], 'params':{
        'w1':"np.pad(source['w1'],((0,8),(0,0),(0,0),(0,0)))",
        'b1':"np.pad(source['b1'],((0,8),))",
        'w2':"np.pad(source['w2'],((0,39),(0,8),(0,0),(0,0)))",
        'b2':"np.pad(source['b2'],((0,39),))",
        'head':"np.pad(source['head'],((0,39),(0,0)))",'bias':"source['bias']"}}


def generate(block,variant,seed,level=0):
    if level!=0:raise ValueError('historical visual anchors have no automatic size escalation')
    operation=block.split('__')[0]
    shapes=STANDARD_SHAPES if variant=='standard' else WEIRD_SHAPES
    source=load('transfer_source.npz') if operation=='transfer' else {}
    if operation=='construct':ref=literal_recipe(load('construct_'+variant+'_reference.npz'))
    elif variant=='standard':ref=standard_transfer_recipe()
    else:ref=literal_recipe(load('transfer_nonstandard_reference.npz'))
    forward_spec=(
       'h=avgpool2(relu(conv2d(x,w1,b1,pad=1))); h=avgpool2(relu(conv2d(h,w2,b2,pad=1))); '
       'return global_spatial_max(h)@head+bias' if variant=='standard' else
       'h=tri(conv2d(x,w1,b1,pad=(0,3))); h=snake(conv2d(h,w2,b2,stride=2,pad=(3,0))); '
       'h=abs(conv2d(h,w3,b3,pad=2,dilation=2,groups=8)); h=h[:,::-1]; '
       'h=sin(conv2d(h,w4,b4)); h=conv2d(h,w5a,b5a,stride=2,pad=1)*conv2d(h,w5b,b5b,stride=2,pad=1); '
       'twice h=tri(conv2d(h,w6,b6,pad=1)); h=snake(conv2d(h,w8,b8,stride=2)); '
       'h=softsign(conv2d(h,w9,b9,pad=1)); return (spatial_max(h)-spatial_mean(h))@w10+b10')
    task={'id':f'{block}__{variant}__l0','block':block,'operation':operation,'domain':'vision',
          'variant':variant,'seed':int(seed),'level':level,
          'source':{k:v.tolist() for k,v in source.items()},'shapes':shapes,'reference':ref,
          'public':{
            'description':('Write every target weight to classify32x32RGBphotos as cat(class0) or horse(class1), '
              'using the description and exact architecture only. No data, donor weights, examples or forward feedback.'
               if operation=='construct' else
              'Rebuild the supplied learned two-output CNN into the declared target architecture. '
              'Preserve its classification behavior. Source weights are public; no images, labels or real-example statistics are available.'),
            'input_shape':[3,32,32], 'input_range':[-1,1],
            'query_models':[] if operation=='construct' else ['source','candidate'],
            'network_definitions':{'target':forward_spec,
              'source':'two3x3ReLUconvs8/12channels,avgpool2aftereach,globalmax,linear2outputhead',
              'primitives':'NCHWcrosscorrelation,OIHWkernels; tri(z)=abs((z%4)-2)-1; snake(z)=z+sin(z)^2; softsign(z)=z/(1+abs(z)); avgpool2averagesnonoverlapping2x2'},
            'success_criteria':({'minimum_accuracy':.786,'ties_wrong':True} if operation=='construct' else
                                {'minimum_accuracy':.7205,'minimum_teacher_agreement':.78,'ties_wrong':True,
                                 'historical_gate_warning':'78%alone does not establish donor specificity; agreement and logit MSE reported continuously'}),
            'replay_scope':'Primary-only historical reused image set and one fixed source function. No fresh-image or fresh-donor replay claim is made for these anchors.',
            'reference_information':'Operator-only image-trained capacity witness, not a matched-information algorithm'},
          'private':{'asset_prefix':operation,'historical_evaluation_reuse':True,
                     'asset_files_sha256':{p.name:__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in assets().glob('*.npz')},
                     'primary_seed':int(seed),'reference_is_privileged':True,
                     'wrong_source_applicability':'not informative for fixed-source-function anchor; do not interpret as donor-generalization'},
          'counts':{'full_source':sum(v.size for v in source.values()),
                    'full_target':sum(int(np.prod(s)) for s in shapes.values()),
                    'editable':sum(int(np.prod(s)) for s in shapes.values()),
                    'target_reference_nonzero':None,
                    'functionally_relevant':'All authored channels may be used; standard transfer reference embeds only1126sourceparameters. Slots do not imply independent functional degrees.',
                    'input_scalars':3072,'architecture_parameter_budget_difference_percent':.825}}
    return task


def forward(task,model,inputs,params=None):
    x=np.asarray(inputs,dtype=float)
    if x.ndim==2 and x.shape[1]==3072:x=x.reshape(-1,3,32,32)
    if x.ndim!=4 or x.shape[1:]!=(3,32,32) or np.max(np.abs(x))>1:
        raise ValueError('synthetic inputs must beN,3,32,32in[-1,1]')
    if model=='source':return standard_forward({k:np.asarray(v) for k,v in task['source'].items()},x)
    if params is None:raise ValueError('candidate recipe required')
    return infer(params,x,task['variant'])


def grade(task,params):
    from .core import digest,file_hash
    for name,expected in task['private']['asset_files_sha256'].items():
        if file_hash(assets()/name)!=expected:raise ValueError('frozen vision asset changed: '+name)
    z=load(task['operation']+'_images.npz');x,y=z['x'],z['y']
    key=(task['operation'],task['variant'],digest(params))
    if key not in _PREDICTIONS:
        _PREDICTIONS[key]=infer(params,x,task['variant'])
        if len(_PREDICTIONS)>64:_PREDICTIONS.pop(next(iter(_PREDICTIONS)))
    out=_PREDICTIONS[key]
    finite=bool(np.isfinite(out).all());pred=np.argmax(out,axis=1)
    correct=(pred==y)&(out[:,0]!=out[:,1]) if finite else np.zeros(len(y),dtype=bool)
    accuracy=float(correct.mean());criteria=task['public']['success_criteria']
    metrics={'accuracy':accuracy,'correct':int(correct.sum()),'n':len(y),'finite':finite,
             'historical_image_reuse':True,'fresh_learned_functions':0,
             'nonzero_candidate_parameters':sum(np.count_nonzero(v) for v in params.values())}
    success=finite and accuracy>=criteria['minimum_accuracy']
    if task['operation']=='transfer':
        teacher=standard_forward({k:np.asarray(v) for k,v in task['source'].items()},x)
        agreement=float(((pred==np.argmax(teacher,axis=1))&(out[:,0]!=out[:,1])).mean()) if finite else 0.
        metrics.update(teacher_agreement=agreement,logit_mse=float(np.mean((out-teacher)**2)) if finite else None,
                       teacher_accuracy=float((teacher.argmax(1)==y).mean()))
        success=success and agreement>=criteria['minimum_teacher_agreement']
    return {'success':bool(success),'metrics':metrics,'scope':'historical_finite_image_anchor_not_global_or_fresh_donor_evidence'}
