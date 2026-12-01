# WHY: Search additional decompositions scored exclusively by weight-tensor residuals, not network behavior.
import sys,time,numpy as np
from scipy.optimize import minimize
from scipy.cluster.vq import kmeans2
sys.path.insert(0,'/work')
from factorize import Factor,X,F,V,H,coefficients,alpha
from pooled_factor import PooledFactor,X as XP
obj=Factor(order=8,ridge=1e-4)
pobj=PooledFactor(order=8,ridge=1e-4,local_share=.1)
IX=np.linalg.inv(X)
Z=np.c_[X,F.T/np.linalg.norm(F.T,axis=1,keepdims=True)]/np.sqrt(2)
e,E=np.linalg.eigh(H)
HH=(E*np.sqrt(e))@E.T
_,_,VT=np.linalg.svd(HH@(V*coefficients(alpha,1)[0][0])@X,full_matrices=False)
bounds=[(None,None)]*1536+[(-1.5,3.)]*12
rng=np.random.default_rng(202607)
localbest=float(np.load('/work/factor_best.npz')['loss'])
poolbest=np.inf
rank=[]
t0=time.time()
for trial in range(48):
    if trial<16:
        _,lab=kmeans2(Z,12,iter=80,minit='++',seed=1000+trial)
        B=np.stack([X[lab==j].mean(axis=0) for j in range(12)])
        B/=np.linalg.norm(B,axis=1,keepdims=True)
        theta=np.full(12,.3+.3*(trial%4))
    elif trial<32:
        rot=np.linalg.qr(rng.normal(size=(12,12)))[0]
        B=rot@VT[:12]
        theta=np.full(12,.6+.3*(trial%3))
    else:
        old=np.load('/work/factor_best.npz')
        B=old['B']+(.1+.15*(trial%3))*rng.normal(size=(12,128))/np.sqrt(128)
        B/=np.linalg.norm(B,axis=1,keepdims=True)
        theta=np.clip(old['theta']+.15*rng.normal(size=12),-1.4,2.9)
    z=np.r_[B.ravel(),theta]
    result=minimize(obj.calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
        options=dict(maxiter=600,ftol=2e-10,gtol=5e-6,maxcor=20,maxls=30))
    det=obj.calc(result.x,details=True)
    Bp=det['B']@IX@XP
    nn=np.linalg.norm(Bp,axis=1)
    zp=np.r_[(Bp/nn[:,None]).ravel(),det['theta']/nn]
    ploss=pobj.calc(zp,gradient=False)
    np.savez(f'/work/extra_factor{trial}.npz',z=result.x,zp=zp,pool_loss=ploss,**det)
    rank.append((ploss,trial,float(result.fun)))
    if result.fun<localbest-1e-5:
        localbest=float(result.fun)
        np.savez('/work/factor_best.npz',z=result.x,trial=trial+100,**det)
        print("new local tensor minimum",trial,localbest,flush=True)
    if ploss<poolbest:
        poolbest=ploss
        print("new pooled initialization minimum",trial,ploss,flush=True)
    if (trial+1)%12==0:
        print("completed",trial+1,"elapsed",round(time.time()-t0,1),flush=True)
rank.sort()
print("top initializations",rank[:16])
np.save('/work/extra_ranking.npy',np.array(rank))
