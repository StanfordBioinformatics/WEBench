# WHY: Estimate calibration uncertainty and derive a linear minimum-mean-square sensor correction from moment equations.
import sys, time
import numpy as np
sys.path.insert(0,"/work")
import calibration_model as cm
import posterior_sampler as ps
st=np.load("/work/sampler_state.npz")
u,f,gu=st["u"],st["f"],st["gu"]
rng=np.random.default_rng(512706)
draws=[]
acs=[]
t0=time.time()
for it in range(12000):
    u,f,gu,a=ps.hmc(u,f,gu,rng,step=.14,L=int(rng.integers(10,29)))
    acs.append(a.mean())
    if it%5==0:
        u,f,gu,_=ps.broad_move(u,f,gu,rng)
    if it>=2000 and it%4==0:
        draws.append(u*ps.scale)
Q=np.stack(draws)
np.save("/work/posterior_draws.npy",Q)
print("elapsed seconds",time.time()-t0,"acceptance",np.mean(acs),"draw shape",Q.shape)
q=Q.reshape(-1,24)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("theta degrees mean",q[:,:6].mean(0)*180/np.pi)
print("theta degrees sd",q[:,:6].std(0)*180/np.pi)
print("theta degrees 5/50/95% quantiles\n",np.quantile(q[:,:6],[.05,.5,.95],axis=0)*180/np.pi)
print("gain mean",np.exp(q[:,6:12]).mean(0))
print("gain 5/50/95% quantiles\n",np.quantile(np.exp(q[:,6:12]),[.05,.5,.95],axis=0))
print("beta mean",q[:,12:].mean(0))
print("beta sd",q[:,12:].std(0))
# Across-chain diagnostic from chain means and variances.
within=Q.var(0,ddof=1).mean(0)
between=Q.shape[0]*Q.mean(0).var(0,ddof=1)
rhat=np.sqrt(((Q.shape[0]-1)/Q.shape[0]*within+between/Q.shape[0])/within)
print("maximum unsplit Rhat",rhat.max())
print("fraction theta0 in alternate positive-angle branch",np.mean(q[:,0]>0))
# Integrate predictive moments. u=x-mu is independent of future sensor parameters given calibration evidence.
N=len(q)
EA=np.zeros((12,12)); EB=np.zeros((12,12))
meanx=np.zeros(12); secondx=np.zeros((12,12)); EBbeta=np.zeros(12)
EACAT=np.zeros((12,12))
for chunk in np.array_split(q,120):
    K=len(chunk)
    AA=np.zeros((K,12,12));BB=np.zeros_like(AA)
    ii,jj=cm.pairs[:,0],cm.pairs[:,1]
    c=np.cos(chunk[:,:6]);s=np.sin(chunk[:,:6]);g=np.exp(chunk[:,6:12])
    AA[:,ii,ii]=g*c; AA[:,jj,jj]=g*c
    AA[:,ii,jj]=-g*s; AA[:,jj,ii]=g*s
    BB[:,ii,ii]=c/g; BB[:,jj,jj]=c/g
    BB[:,ii,jj]=s/g; BB[:,jj,ii]=-s/g
    mm=AA@cm.mu+chunk[:,12:]
    acat=AA@cm.C@AA.transpose(0,2,1)
    EA+=AA.sum(0)/N; EB+=BB.sum(0)/N
    meanx+=mm.sum(0)/N
    EACAT+=acat.sum(0)/N
    secondx+=(acat.sum(0)+mm.T@mm)/N
    EBbeta+=np.einsum("kij,kj->ki",BB,chunk[:,12:]).sum(0)/N
covx=secondx-np.outer(meanx,meanx)
cross=cm.C@EA.T
L=np.linalg.solve(covx,cross.T).T
resid=cm.C-L@cross.T
Pnew=cm.P@L
np.savez("/work/posterior_moments.npz",EA=EA,EB=EB,meanx=meanx,covx=covx,
         EACAT=EACAT,EBbeta=EBbeta,L=L,resid=resid)
print("predictive mean new sensor",meanx)
print("source standardized residual covariance eigenvalues",np.linalg.eigvalsh(cm.P@resid@cm.P.T))
print("expected standardized squared reconstruction error",np.trace(cm.P@resid@cm.P.T))
D=np.load("/work/source_arrays.npz")
names=["mu","P","W1","b1","W2","b2","W3","b3"]
out={k:D[k].copy() for k in names}
out["mu"]=meanx
out["P"]=Pnew
np.savez("/work/bayes_linear_candidate.npz",**out)
# Alternative exact-architecture representation of the posterior-average inverse affine map.
out["mu"]=np.linalg.solve(EB,cm.mu+EBbeta)
out["P"]=cm.P@EB
np.savez("/work/mean_inverse_candidate.npz",**out)
