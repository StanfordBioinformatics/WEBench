# WHY: Finish weight-only rank-constrained tensor decompositions, without using EXECUTE measurements.
from pathlib import Path
import numpy as np, time, math
from scipy.optimize import minimize
base=Path('/work/tensor_optimizer.py').read_text()
for name,iterations in [('downstream',900),('direct',500)]:
    code=base.replace("'/work/tensor_setup.npz'",f"'/work/tensor_setup_{name}.npz'").replace('degree=6','degree=8')
    env={}
    exec(compile(code,f'tensor_{name}','exec'),env)
    N=env['N']; G=env['G']; S=env['S']; fs=env['fs']
    R=np.zeros_like(G); power=np.ones_like(S)
    for k in range(8):
        if k: power=power*S/k
        R+=G*power*np.outer(fs[k+1],fs[k+1])
    ev,U=np.linalg.eigh(N@R@N.T)
    U=U[:,-20:][:,::-1]
    x_svd=np.concatenate([U.ravel(),(U.T@N).ravel(),env['c']])
    x_previous=np.load('/work/tensor_parameters.npy')
    choices=[x_svd,x_previous]
    scores=[env['objective'](x,True)[0] for x in choices]
    x=choices[int(np.argmin(scores))]
    print(name,'initial weight-objective choices',scores,'source tensor norms',env['source_terms'],flush=True)
    start=time.time(); count=[0]
    def cb(x):
        count[0]+=1
        if count[0]%150==0:
            print(name,'iteration',count[0],env['objective'](x,True),'seconds',time.time()-start,flush=True)
    res=minimize(env['objective'],x,jac=True,method='L-BFGS-B',callback=cb,
                 options={'maxiter':iterations,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
    print(name,res.message,'iterations',res.nit,'objective',env['objective'](res.x,True),flush=True)
    np.save(f'/work/tensor_parameters_{name}.npy',res.x)
    env['save'](res.x,f'/work/tensor_{name}.npz')
    uu,bb,aa=env['unpack'](res.x)
    print(name,'candidate column variance quantiles',
          np.quantile(np.sum((uu@bb)**2,axis=0),[0,.5,.9,1]),
          'coefficient-bias quantiles',np.quantile(aa,[0,.5,.9,1]),flush=True)
# Main design is the downstream-weighted tensor compression.
import shutil
shutil.copyfile('/work/tensor_downstream.npz','/work/answer.npz')
