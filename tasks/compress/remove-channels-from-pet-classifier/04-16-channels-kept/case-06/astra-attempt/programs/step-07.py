# WHY: Construct a downstream sensitivity metric from weight tensors and scalar BN-derived coefficients, then optimize the fixed robust tensor objective.
import numpy as np, sys
from scipy.special import ndtr, eval_hermitenorm, gammaln
sys.path.insert(0,'/work')
from robust_reduction import RobustReduction
from tensor_reduction import TensorReduction
obj=RobustReduction()
# Source coefficient-tensor Gram and zeroth-order coefficients; these are not evaluations at any input.
alpha1=(1+63*.70)/64
cov=np.zeros((128,128))
for model in obj.models:
    gram=sum(O@(model['R']**(n+1))@O.T for n,O in enumerate(model['O']))
    centered=model['mean']-obj.mean_source
    cov+=model['weight']*(alpha1*gram+np.outer(centered,centered))
cov=obj.Hinvroot@cov@obj.Hinvroot.T
mu=obj.w['fc1_b'].astype(float)+obj.Hinvroot@obj.mean_source
sig=np.sqrt(np.maximum(np.diag(cov),1e-12))
R=cov/np.outer(sig,sig)
R=np.clip(R,-1,1)
tt=mu/sig
prob=ndtr(tt)
phi=np.exp(-tt*tt/2)/np.sqrt(2*np.pi)
gate=np.outer(prob,prob)
for n in range(1,17):
    coef=phi*eval_hermitenorm(n-1,-tt)/np.exp(.5*gammaln(n+1))
    gate+=np.outer(coef,coef)*R**n
gate+=np.diag(prob-np.diag(gate))
G=obj.w['fc2_w'].astype(float)
G-=G.mean(0,keepdims=True)
H=(G.T@G)*gate
H+=np.eye(128)*(.03*np.trace(H)/128)
H/=np.trace(H)/128
np.savez('/work/downstream_metric.npz',H=H,prob=prob)
print('Gate-coefficient range',np.quantile(prob,[0,.1,.5,.9,1]))
print('Downstream metric eigenvalues',np.quantile(np.linalg.eigvalsh(H),[0,.25,.5,.75,1]))
helper=r'''
import numpy as np
def apply_metric(obj,H):
    ev,Q=np.linalg.eigh(H)
    hr=(Q*np.sqrt(np.maximum(ev,1e-10)))@Q.T
    hi=(Q/np.sqrt(np.maximum(ev,1e-10)))@Q.T
    change=hr@obj.Hinvroot
    obj.Hroot=hr; obj.Hinvroot=hi
    obj.Ft=hr@obj.F
    obj.mean_source=change@obj.mean_source
    obj.const=0.
    for m in obj.models:
        m['O']=[change@O for O in m['O']]
        m['mean']=change@m['mean']
        obj.const+=m['weight']*sum(np.sum((O@(m['R']**(n+1)))*O) for n,O in enumerate(m['O']))
        obj.const+=m['weight']*np.sum((m['mean']-obj.mean_source)**2)
    return obj
'''
open('/work/reweight.py','w').write(helper)
from reweight import apply_metric
obj=apply_metric(obj,H)
old=TensorReduction()
starts=[np.load('/work/robust_state.npz')['x']]
for j in [0,2,3,5]:
    starts.append(obj.from_old(np.load(f'/work/tensor_state{j}.npz')['x'],old))
best=None
for i,x in enumerate(starts):
    print('Start',i,'weight residual',obj.evaluate(x)[0],flush=True)
    res=obj.optimize(x,900)
    print('End',i,res.message,'iterations',res.nit,'residual',res.fun,flush=True)
    np.savez(f'/work/final_state{i}.npz',x=res.x,fun=res.fun)
    obj.save(res.x,f'/work/final_candidate{i}.npz')
    if best is None or res.fun<best[0]: best=(res.fun,res.x.copy())
np.savez('/work/final_best_state.npz',x=best[1],fun=best[0])
print('Best fixed-objective result',obj.save(best[1],'/work/final_best_candidate.npz'))
