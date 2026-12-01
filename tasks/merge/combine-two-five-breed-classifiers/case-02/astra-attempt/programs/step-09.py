# WHY: Build a bidirectional, class-path-weighted merge entirely from parameter tensors.
from pathlib import Path
import numpy as np, json
base=Path('/work/refined_merge.py').read_text()
base=base.replace("reg=0.5,mode='simplex',maxsize=5):",
                  "reg=0.5,mode='simplex',maxsize=5,next_sensitivity=None):")
old="    on=np.sqrt((nxt*nxt).sum(axis=tuple(i for i in range(nxt.ndim) if i!=1)))"
new=r'''
    sensitivity=np.ones(len(nxt)) if next_sensitivity is None else next_sensitivity
    weighted_next=nxt*np.sqrt(sensitivity).reshape((-1,)+(1,)*(nxt.ndim-1))
    on=np.sqrt((weighted_next*weighted_next).sum(axis=tuple(i for i in range(nxt.ndim) if i!=1)))
    out_vectors=np.moveaxis(weighted_next,1,0).reshape(len(w),-1)*d[:,None]
'''
assert old in base
base=base.replace(old,new)
needle="        cost[sizes[:,None]+sizes[None,:]>maxsize]=np.inf"
repl=r'''
        ov=np.array([out_vectors[c[0]].sum(0) for c in clusters])
        ov/=np.maximum(np.linalg.norm(ov,axis=1,keepdims=True),1e-20)
        # Blended tensor-product and filter-distance merge criterion.
        cost*=1.-0.5*(ov@ov.T)
        cost[sizes[:,None]+sizes[None,:]>maxsize]=np.inf'''
assert needle in base
base=base.replace(needle,repl)
# Insert weight-derived importance after assembling the original ensemble.
needle="    metas=[]\n    G=None"
repl=r'''
    for q,p in enumerate(['A','B']):
        weak=np.linalg.norm(S[p+'_f1_W'][active[p]],axis=1)<0.9
        rows=q*32+np.flatnonzero(weak)
        wf[rows]=0.; bf[rows]=0.; wo[:,rows]=0.
    centered=wo.copy()
    for q in range(2):
        centered[q*5:(q+1)*5]-=centered[q*5:(q+1)*5].mean(0,keepdims=True)
    s_f=(centered**2).sum(0)
    s_3=(wf**2*s_f[:,None,None]).sum((0,2))
    s_2=(w3**2*s_3[:,None,None,None]).sum((0,2,3))
    metas=[]
    G=None'''
assert needle in base
base=base.replace(needle,repl)
base=base.replace("spec['mean'][0],spec['reg'],spec['mode'])",
                  "spec['mean'][0],spec['reg'],spec['mode'],next_sensitivity=s_2)")
base=base.replace("spec['mean'][1],spec['reg'],spec['mode'])",
                  "spec['mean'][1],spec['reg'],spec['mode'],next_sensitivity=s_3)")
base=base.replace("spec['mean'][2],spec['reg'],spec['mode'])",
                  "spec['mean'][2],spec['reg'],spec['mode'],next_sensitivity=s_f)")
Path('/work/bidirectional_merge.py').write_text(base)
ns={}
exec(base,ns)
spec={'power':[4,2,1],'mean':[0,.5,.5],'reg':.5,'mode':'affine'}
out,metas=ns['build'](spec)
np.savez('/work/bidirectional.npz',**out)
Path('/work/bidirectional_meta.json').write_text(json.dumps(dict(spec=spec,layers=metas)))
for l,m in zip(['c1','c2','c3'],metas):
    print(l,'weight error',round(m['weighted_error'],5),'rank floor',round(m['rank_floor'],5),
          'objective start/end',np.round([m['objective_history'][0],m['selected_objective']],5),
          'map range',np.round([m['map_min'],m['map_max']],3))
    print('mixed-source clusters',sum(min(ids)<({'c1':16,'c2':32,'c3':64}[l])<=max(ids) for ids in m['clusters']))
print('f1 units with nonzero head weights:',(np.linalg.norm(out['f2_W'],axis=0)>1e-10).sum())
