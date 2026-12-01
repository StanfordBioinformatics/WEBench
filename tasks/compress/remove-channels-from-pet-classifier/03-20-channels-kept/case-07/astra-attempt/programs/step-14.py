# WHY: Build padding-aware algebraic filter metrics and BN-derived affine coefficient profiles.
import numpy as np
Z=np.load("/work/analysis_weights.npz")
M=np.load("/work/weight_metrics.npz")
P=np.load("/work/padding_analysis.npz")
A=Z["A"].reshape(128,128,7)
X=np.zeros((8,128,128,8))
for r in range(8):
    for t in range(7):
        u=r+t-3
        if 0<=u<8:
            X[r,:,:,u]=A[:,:,t]
delta=(P["delta"]/Z["sig"][:,None]).T
within=1-np.mean(delta**2,axis=0)
G0=np.einsum("ricu,sjcu->rsij",X,X,optimize=True)
G5=np.einsum("ricu,cd,sjdu->rsij",X,M["K5"],X,optimize=True)
e0=np.mean(np.array([np.diag(G0[r,r]) for r in range(8)]),axis=0)
e5=np.mean(np.array([np.diag(G5[r,r]) for r in range(8)]),axis=0)
Ccov=.5*G0*np.sqrt(np.outer(within/e0,within/e0))[None,None,:,:]
Ccov+=.5*G5*np.sqrt(np.outer(within/e5,within/e5))[None,None,:,:]
Cref=sum(Ccov[r,r] for r in range(8))/8+delta.T@delta/8
K=.5*np.eye(128)+.5*M["K5"]/(np.trace(M["K5"])/128)
Gphys=np.einsum("ricu,cd,sjdu->rsij",X,K,X,optimize=True)
Gphys/=np.outer(Z["sig"],Z["sig"])[None,None,:,:]
# Position weights combine an exact vertical-average tensor metric with a local safeguard.
ratio=np.load("/work/pooling_metrics.npz")["pooled"].sum()/np.load("/work/pooling_metrics.npz")["local"].sum()
posweights=np.ones((8,8))*.75/64/ratio+np.eye(8)*.25/8
print("Within-position variance fractions:",np.percentile(within,[0,10,50,90,100]))
print("Reference diagonal error:",np.max(np.abs(np.diag(Cref)-1)))
print("Reference smallest eigenvalue:",np.linalg.eigvalsh(Cref)[0])
print("Within-position normalized variance ranges by row:",
      [tuple(np.round(np.percentile(np.diag(Ccov[r,r]),[0,50,100]),3)) for r in range(8)])
np.savez("/work/boundary_metrics.npz",Ccov=Ccov,Cref=Cref,Gphys=Gphys,
         delta=delta,posweights=posweights)
