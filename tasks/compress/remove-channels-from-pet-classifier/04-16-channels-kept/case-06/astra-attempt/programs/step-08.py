# WHY: Generate alternative initializations using only source weight tensors, then compare their fixed tensor-factorization residuals.
import numpy as np, sys
from scipy.cluster.vq import kmeans2
from scipy.special import ndtr
sys.path.insert(0,'/work')
from robust_reduction import RobustReduction
from reweight import apply_metric
obj=apply_metric(RobustReduction(),np.load('/work/downstream_metric.npz')['H'])
# Gram of the source's scalar weight-tensor factors, including variation of zeroth-order coefficients across variance models.
K=np.zeros((128,128)); means=[]
for m in obj.models:
    sig=obj.gamma*m['scale']; tt=obj.beta/sig
    aa,_=obj.coeffs(tt); aa*=sig[None,:]
    for n in range(obj.order):
        K+=m['weight']*np.outer(aa[n],aa[n])*m['R']**(n+1)
    means.append(sig*np.exp(-tt*tt/2)/np.sqrt(2*np.pi)+obj.beta*ndtr(tt))
mean=sum(m['weight']*z for m,z in zip(obj.models,means))
for m,z in zip(obj.models,means):
    K+=m['weight']*np.outer(z-mean,z-mean)
R=K.copy(); J=obj.Ft@K; chosen=[]
for i in range(16):
    gains=np.sum(J*J,axis=0)/np.maximum(np.diag(R),1e-15)
    gains[chosen]=-np.inf
    j=int(np.argmax(gains)); chosen.append(j)
    col=R[:,j].copy(); diag=R[j,j]
    J-=np.outer(J[:,j],col)/diag
    R-=np.outer(col,col)/diag
B=np.eye(128)[chosen]
q=B@obj.root
x=np.r_[q.ravel(),obj.beta[chosen]/obj.gamma[chosen]]
starts=[('greedy',x)]
print('Greedy source channel indices',chosen)
# Cluster source weight directions jointly with downstream-weight directions.
fn=np.linalg.norm(obj.Ft,axis=0)
X=np.c_[obj.root,obj.Ft.T/fn[:,None]]
for seed in range(8):
    centers,lab=kmeans2(X,16,minit='++',iter=100,seed=500+seed)
    B=np.zeros((16,128))
    mu=np.zeros(16)
    for j in range(16):
        ids=np.flatnonzero(lab==j)
        if len(ids)==0:
            ids=np.array([j])
        weights=fn[ids]*obj.gamma[ids]
        weights/=weights.sum()
        B[j,ids]=weights
        mu[j]=weights@(obj.beta[ids]/obj.gamma[ids])
    q=B@obj.root
    norms=np.linalg.norm(q,axis=1)
    q/=norms[:,None]; mu/=norms
    starts.append((f'cluster{seed}',np.r_[q.ravel(),mu]))
bestx=np.load('/work/final_best_state.npz')['x']
bestval=obj.evaluate(bestx)[0]
for name,x in starts:
    print('Start',name,'residual',obj.evaluate(x)[0],flush=True)
    res=obj.optimize(x,650)
    print('End',name,res.nit,res.fun,flush=True)
    np.savez(f'/work/alt_{name}.npz',x=res.x,fun=res.fun)
    if res.fun<bestval:
        bestval=res.fun; bestx=res.x.copy()
        np.savez('/work/final_best_state.npz',x=bestx,fun=bestval)
        obj.save(bestx,'/work/final_best_candidate.npz')
print('Best after alternative starts',bestval)
print(obj.save(bestx,'/work/final_best_candidate.npz'))
