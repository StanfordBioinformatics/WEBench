# WHY: Refine and stress-check the fixed weight-tensor optimum, serialize the selected weights, and report algebraic—not accuracy—diagnostics.
import numpy as np, sys
sys.path.insert(0,'/work')
from robust_reduction import RobustReduction
from reweight import apply_metric
obj=apply_metric(RobustReduction(),np.load('/work/downstream_metric.npz')['H'])
bestx=np.load('/work/final_best_state.npz')['x'].copy()
bestx[:2048]=(bestx[:2048].reshape(16,128)/
              np.linalg.norm(bestx[:2048].reshape(16,128),axis=1,keepdims=True)).ravel()
bestval=obj.evaluate(bestx)[0]
print('Canonicalized starting objective',bestval,'gradient norm',np.linalg.norm(obj.evaluate(bestx)[1]))
rng=np.random.default_rng(40971)
for trial in range(7):
    x=bestx.copy()
    if trial:
        amplitude=.10 if trial%2 else .30
        q=x[:2048].reshape(16,128)
        q+=rng.normal(size=q.shape)*(amplitude/np.sqrt(128))
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        x[-16:]=np.clip(x[-16:]+rng.normal(size=16)*(.08 if trial%2 else .20),-1.5,6)
    res=obj.optimize(x,600)
    print('Local weight trial',trial,'residual',res.fun,'iterations',res.nit,flush=True)
    if res.fun<bestval:
        bestval=res.fun; bestx=res.x.copy()
        bestx[:2048]=(bestx[:2048].reshape(16,128)/
                      np.linalg.norm(bestx[:2048].reshape(16,128),axis=1,keepdims=True)).ravel()
np.savez('/work/final_best_state.npz',x=bestx,fun=bestval)
info=obj.save(bestx,'/work/answer.npz')
loss,C,B,mu,avgmean=obj.evaluate(bestx,False)
losses=np.zeros(obj.order)
targets=np.zeros(obj.order)
meanerr=0.
biasdelta=obj.mean_source-C@avgmean
for m in obj.models:
    raw=B@(m['scale']*m['root'])
    sig=np.linalg.norm(raw,axis=1)
    u=raw/sig[:,None]
    a,_=obj.coeffs(mu/sig)
    a*=sig[None,:]
    D=m['root']@u.T; E=u@u.T
    for n,O in enumerate(m['O']):
        N=C*a[n][None,:]
        target=np.sum((O@(m['R']**(n+1)))*O)
        new=np.sum((N@(E**(n+1)))*N)
        cross=np.sum((O@(D**(n+1)))*N)
        losses[n]+=m['weight']*(target+new-2*cross)
        targets[n]+=m['weight']*target
    from scipy.special import ndtr
    sm=sig*np.exp(-.5*(mu/sig)**2)/np.sqrt(2*np.pi)+mu*ndtr(mu/sig)
    meanerr+=m['weight']*np.sum((m['mean']-C@sm-biasdelta)**2)
print('Final design',info)
print('First-order relative squared residual',losses[0]/targets[0])
print('Tensor-order residual contributions / total source norm',losses/obj.const)
print('Zeroth-order residual / total source norm',meanerr/obj.const)
z=np.load('/work/answer.npz')
shapes={'conv6_w':(16,128,7,1),'conv6_b':(16,),'fc1_w':(128,16),'fc1_b':(128,)}
assert set(z.files)==set(shapes)
for k,shape in shapes.items():
    a=z[k]
    assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(k,a.shape,a.dtype,'max magnitude',np.max(np.abs(a)))
open('/work/design_summary.txt','w').write(
    '16-channel weight-only BN-scaled polynomial-tensor factorization, orders 1-10; '
    'robust weight Gram geometries, variance mixture, and downstream weight metric. '
    f'Relative tensor residual {bestval:.12g}. No EXECUTE passes or photographic accuracy tests were used.\n')
