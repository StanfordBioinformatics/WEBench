# WHY: Select the final factorization solely by the predeclared robust weight-tensor objective.
import os,sys,subprocess
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
runner=r'''
import numpy as np, json, time
from scipy.optimize import minimize
from compress_robust import calc, save, initial, delta0, const, const_by, bases, weights
bounds=[(None,None)]*3072+[(-1.,5.)]*24
starts=[-3]+list(range(12,60))
best=np.inf
history=[]
t0=time.time()
for seed in starts:
    if seed==-3:
        q=np.load('/work/robust_factors_7.npz')
        z=np.concatenate((q['C'].ravel(),q['d']))
    else:
        z=np.concatenate((initial(seed).ravel(),np.full(24,[delta0,.35,.7][seed%3])))
    res=minimize(calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':1300,'maxls':40,'ftol':1e-12,'gtol':5e-8,'maxcor':24})
    loss,C,B,d,mean0,errors,meanloss,means=calc(res.x,True)
    val=loss/const
    history.append(dict(seed=seed,objective=float(val),iterations=int(res.nit)))
    if val<best:
        best=val
        P=save(C,B,d,mean0,'/work/answer.npz')
        np.savez('/work/final_factors.npz',C=C,B=B,P=P,d=d,mean0=mean0,
                 errors=errors,target_norms=const_by,objective=val,meanloss=meanloss,seed=seed)
        print('new best',seed,'objective',val,'iterations',res.nit,flush=True)
    elif seed%8==0:
        print('completed seed',seed,'objective',val,flush=True)
json.dump(history,open('/work/weight_search_log.json','w'),indent=2)
q=np.load('/work/final_factors.npz')
ans=np.load('/work/answer.npz')
print('FINAL seed',int(q['seed']),'objective',float(q['objective']),'seconds',time.time()-t0)
print('aggregate tensor residuals by order',(weights@q['errors'])/const_by)
print('per-metric relative tensor residuals',q['errors'].sum(axis=1)/bases.sum(axis=1))
print('final shifts',np.round(q['d'],4))
for key in ans.files:
    v=ans[key]
    print(key,'shape',v.shape,'dtype',v.dtype,'maxabs',np.max(np.abs(v)),'finite',np.isfinite(v).all())
'''
open('/work/final_weight_search.py','w').write(runner)
p=subprocess.run([sys.executable,'/work/final_weight_search.py'],text=True,capture_output=True)
print(p.stdout);print(p.stderr);print("returncode",p.returncode)
