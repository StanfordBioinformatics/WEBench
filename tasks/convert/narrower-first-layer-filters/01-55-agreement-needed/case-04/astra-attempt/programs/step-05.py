# WHY: Compute constrained kernel projections and their quadratic weight-space errors.
# All quantities below are products of weights, analytic metric matrices, and padding masks.
import numpy as np
z=np.load("/work/source_weights.npz")
fit=np.load("/work/spectral_metric_fits.npz")
A=z["conv1_w"].reshape(32,45)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inside=np.flatnonzero(np.abs(coords[:,1])<=1)
idx=np.concatenate([15*c+inside for c in range(3)])
Dfull=np.kron(np.eye(3),np.ones((15,1)))
Dt=Dfull[idx]
dc=A@Dfull
valid=fit["valid"]; m=valid.mean(axis=0); M=valid.T@valid/len(valid)
mu=fit["mu"]
vm=np.tile(m,3)*np.repeat(mu,15)
mu_outer=np.outer(np.repeat(mu,15),np.repeat(mu,15))
def project(C):
    Ct=C[np.ix_(idx,idx)]
    invDt=np.linalg.solve(Ct,Dt)
    invG=np.linalg.inv(Dt.T@invDt)
    proj=np.linalg.solve(Ct,C[idx]@A.T).T
    proj+=(dc-proj@Dt)@invG@invDt.T
    base=dc@invG@invDt.T
    direction=proj-base
    vsrc=np.einsum("ip,pq,iq->i",A,C,A)
    vbase=np.einsum("ip,pq,iq->i",base,Ct,base)
    vdir=np.einsum("ip,pq,iq->i",direction,Ct,direction)
    gain=np.sqrt(np.maximum(vsrc-vbase,0)/np.maximum(vdir,1e-15))
    restored=base+gain[:,None]*direction
    return proj,restored,gain
def summary(B,C):
    Ct=C[np.ix_(idx,idx)]
    vs=np.einsum("ip,pq,iq->i",A,C,A)
    vt=np.einsum("ip,pq,iq->i",B,Ct,B)
    cv=np.einsum("ip,pq,iq->i",A,C[:,idx],B)
    err=(vs+vt-2*cv)/vs
    cor=cv/np.sqrt(vs*vt)
    return err,cor,vt/vs
metrics=[]
for j in range(8):
    alpha,kappa,blur,rho,scale=fit["theta"][j]
    S=fit["S"][j]
    K=scale*((1-rho)*np.eye(3)+rho*np.ones((3,3)))
    C=np.kron(K,S)
    if fit["padding"][j]:
        C=C*np.tile(M,(3,3))+mu_outer*np.tile(M-np.outer(m,m),(3,3))
    metrics.append(C)
for j in [0,2,4,6]:
    C=metrics[j]
    proj,rest,gain=project(C)
    e,c,r=summary(proj,C)
    er,cr,rr=summary(rest,C)
    print("\nMetric",j,"theta",fit["theta"][j])
    print("Projection: mean normalized error, mean correlation, minimum correlation",e.mean(),c.mean(),c.min())
    print("Energy-restored: mean normalized error, mean correlation",er.mean(),cr.mean())
    print("Variance ratios:",np.round(r,3))
    print("Non-DC gains:",np.round(gain,3))
    S=fit["S"][j]
    Sg=S[np.ix_(inside,inside)]
    T=np.linalg.solve(Sg,S[inside]).T
    q=np.linalg.solve(Sg,np.ones(9)); q/=q.sum()
    T+=(1-T.sum(axis=1))[:,None]*q
    print("Interior missing-middle-left reconstruction coefficients:\n",np.round(T[5].reshape(3,3),4))
    print("Interior missing-upper-left reconstruction coefficients:\n",np.round(T[0].reshape(3,3),4))
# Compare elementary transformations, using a conservative average of the spectral metrics.
Cavg=np.mean(np.array(metrics)[[0,2,4,6]],axis=0)
Bcrop=z["conv1_w"][:,:,:,1:4].copy()
Bfold=Bcrop.copy(); Bfold[:,:,:,0]+=z["conv1_w"][:,:,:,0]; Bfold[:,:,:,-1]+=z["conv1_w"][:,:,:,-1]
Blin=Bcrop.copy()
Blin[:,:,:,0]+=2*z["conv1_w"][:,:,:,0]; Blin[:,:,:,1]-=z["conv1_w"][:,:,:,0]
Blin[:,:,:,-1]+=2*z["conv1_w"][:,:,:,-1]; Blin[:,:,:,1]-=z["conv1_w"][:,:,:,-1]
Bp,Br,g=project(Cavg)
for name,B in [("crop",Bcrop.reshape(32,27)),("fold",Bfold.reshape(32,27)),
               ("linear extrapolation",Blin.reshape(32,27)),("projection",Bp),("energy restored",Br)]:
    e,c,r=summary(B,Cavg)
    print(name,": mean normalized quadratic error",round(e.mean(),5),
          "mean metric correlation",round(c.mean(),5),"mean energy ratio",round(r.mean(),5))
np.savez("/work/kernel_projection_analysis.npz",Cavg=Cavg,metrics=metrics,idx=idx,
         projected=Bp,restored=Br,gain=g,mu=mu,mean_vector=vm,Dfull=Dfull)
