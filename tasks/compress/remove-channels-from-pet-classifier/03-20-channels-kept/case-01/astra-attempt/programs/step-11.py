# WHY: Finalize the declared weight-only objective, search its factorizations, and write the best resulting weights.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
p=Path('/work/ensemble_factorize.py')
code=p.read_text()
code=code.replace(
"    return EnsembleFactorizer(facets,[.4,.15,.15,.15,.15])",
"""    Q=np.load('/work/head_metric.npz')['Q']
    for f in facets:
        f.Q=Q
        f.CGG=f.G.T@Q@f.G
        f.constant=np.sum(f.CGG*f.Kss)
        f.local.Q=Q
        f.local.C=f.CGG
        f.local.constant=np.sum(f.local.C*f.local.Kss)
    return EnsembleFactorizer(facets,[.4,.15,.15,.15,.15])""")
p.write_text(code)
import sys,time,json
sys.path.insert(0,'/work')
from ensemble_factorize import load_ensemble
from factorize import Factorizer
import numpy as np
fac=load_ensemble()
P=np.load('/work/tensor_geometry.npz'); S=np.load('/work/folded.npz')
start=time.time()
old=np.load('/work/ensemble_run0.npz')
starts=[('previous',fac.pack(old['C'],old['t']))]
for seed in range(10):
    starts.append((f'cluster{seed}',fac.ref.local.initialize('cluster',seed)))
starts.append(('signed',fac.ref.local.initialize('signed',0)))
for nlin in [2,4,6]:
    x=fac.ref.local.initialize('mixed'+str(nlin),100+nlin)
    x[-20:-20+nlin]=2.
    starts.append((f'mixed{nlin}',x))
best=None
records=[]
for tag,x in starts:
    ts=time.time()
    # Cheap single-geometry preconditioning is also entirely weight-based.
    if tag!='previous':
        pre=fac.ref.optimize(x,maxiter=350)
        x=pre.x
    res=fac.optimize(x,maxiter=450)
    out=fac.calculate(res.x,details=True)
    np.savez('/work/final_factor_'+tag+'.npz',x=res.x,**out)
    print(tag,'objective',round(out['loss'],8),'iterations',res.nit,
          'seconds',round(time.time()-ts,2),'max threshold',round(float(out['t'].max()),3),flush=True)
    records.append(dict(tag=tag,objective=out['loss'],iterations=int(res.nit)))
    if best is None or out['loss']<best[0]:
        best=(out['loss'],tag,res.x.copy())
loss,tag,x=best
out=fac.calculate(x,details=True)
C,t,D=out['C'],out['t'],out['D']
cw=(C@(S['A']/P['sig6'][:,None])).reshape(20,128,7,1)
cb=C@((S['b']-P['beta6'])/P['sig6'])+t
fb=S['d']+P['G']@out['source_mean']-D@out['candidate_mean']
answer=dict(conv6_w=cw,conv6_b=cb,fc1_w=D,fc1_b=fb)
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez('/work/final_factor_best.npz',x=x,tag=tag,**out)
Path('/work/factorization_log.json').write_text(json.dumps(records,indent=2))
print('BEST',tag,'relative objective',loss)
print('per-geometry residuals',out['per_geometry'])
print('total seconds',round(time.time()-start,2))
for k,v in answer.items():
    print(k,v.shape,'max absolute entry',float(np.max(np.abs(v))))
