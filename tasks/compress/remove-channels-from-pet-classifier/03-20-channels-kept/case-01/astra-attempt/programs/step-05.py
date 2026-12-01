# WHY: Repair an unavailable optional dependency and run the same algebraic factorization.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
p=Path('/work/factorize.py')
code=p.read_text().replace('from threadpoolctl import threadpool_limits\nthreadpool_limits(limits=2)\n','')
p.write_text(code)
import sys
sys.path.insert(0,'/work')
from factorize import Factorizer
import numpy as np
P=np.load('/work/tensor_geometry.npz')
D=np.load('/work/folded.npz')
R=.25*P['R_raw']+.75*P['R_upstream_smooth']
np.save('/work/chosen_metric.npy',R)
fac=Factorizer(R,P['G'],P['t6'],D['H'])
x=fac.initialize('cluster',0)
f,g=fac.calculate(x)
rng=np.random.default_rng(5)
print('source weighted tensor norm squared',fac.constant)
print('initial relative objective',f)
for j in range(4):
    v=rng.normal(size=x.size); v/=np.linalg.norm(v)
    eps=1e-5
    numerical=(fac.calculate(x+eps*v)[0]-fac.calculate(x-eps*v)[0])/(2*eps)
    analytic=g@v
    print('directional derivative',analytic,numerical,'difference',analytic-numerical)
result=fac.optimize(x,maxiter=500)
out=fac.calculate(result.x,details=True)
print('optimization',result.message,'iterations',result.nit,'objective',out['loss'])
print('thresholds',np.round(out['t'],3))
print('outgoing weight norms',np.round(np.linalg.norm(out['D'],axis=0),3))
np.savez('/work/factor_run0.npz',x=result.x,**out)
