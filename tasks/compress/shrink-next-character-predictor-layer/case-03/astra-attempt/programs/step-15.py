# WHY: Optimize the revised rank-20 design against formal parameter tensors, with no behavioral targets.
from pathlib import Path
import numpy as np,time
from scipy.optimize import minimize
code=Path('/work/tensor_optimizer.py').read_text()
code=code.replace("'/work/tensor_setup.npz'","'/work/tensor_setup_convolution.npz'").replace('degree=6','degree=8')
env={};exec(compile(code,'convolution_tensor_optimizer','exec'),env)
z=env['z']; xs=env['initial']()
old=np.load('/work/tensor_downstream.npz')
UU=z['L']@z['Z'].T@(z['g'][:,None]*old['A'])
aa=z['hcenter']@(old['A']@old['B'])+old['b_in']
xo=np.concatenate([UU.ravel(),old['B'].ravel(),aa])
scores=[env['objective'](x,True)[0] for x in [xs,xo]]
x=[xs,xo][int(np.argmin(scores))]
print('initial weight objectives',scores,'source tensor norms',env['source_terms'],flush=True)
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:
        print('iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':800,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
print(res.message,'iterations',res.nit,'final objective',env['objective'](res.x,True))
np.save('/work/tensor_parameters_convolution.npy',res.x)
env['save'](res.x,'/work/tensor_convolution.npz')
env['save'](res.x,'/work/answer.npz')
