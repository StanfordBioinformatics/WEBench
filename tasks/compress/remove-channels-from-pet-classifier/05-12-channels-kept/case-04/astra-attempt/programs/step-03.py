# WHY: Analyze pooling-aware linear weight operators and filter-tensor symmetry, without running a network.
import numpy as np
from scipy.special import ndtr
S=np.load("/work/source_weights.npz"); D=np.load("/work/folded.npz")
C,b,F,f=[D[k] for k in ("C","b","F","f")]
sd=np.abs(S["bn6_gamma"].astype(float)); beta=S["bn6_beta"].astype(float)
p=ndtr(beta/sd); q=sd*np.exp(-0.5*(beta/sd)**2)/np.sqrt(2*np.pi)
mu=p*beta+q
print("F sum",np.percentile(F.sum(axis=1),[0,10,25,50,75,90,100]))
print("affine reference fc1 intercept",np.percentile(F@mu+f,[0,10,25,50,75,90,100]))
print("fc2 column norms",np.percentile(np.linalg.norm(S["fc2_w"],axis=0),[0,10,50,90,100]))
# T is the exact linear coefficient map induced by vertical global averaging and zero padding.
T=np.array([[float(0<=r+3-k<8) for r in range(8)] for k in range(7)])
K=F*p
Cp=np.einsum("ick,kr->icr",C.reshape(128,128,7),T).reshape(128,-1)
L=K@Cp
H=S["fc2_w"].astype(float)
G=H.T@H+np.diag(np.sum(H*H,axis=0))
ev,V=np.linalg.eigh(G)
Gh=(V*np.sqrt(ev))@V.T
for name,M in [("pooled FC",L),("downstream-weighted pooled FC",Gh@L)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"leading singular",np.round(sv[:20],3))
    print("energy 6,10,11,12,16",[float(sum(sv[:r]**2)/sum(sv**2)) for r in [6,10,11,12,16]])
# Dyadic filter contractions characterize orientation symmetry purely in weight space.
Cn=C/np.linalg.norm(C,axis=1)[:,None]
R=Cn@Cn.T
A=F*sd
for power in (1,2,3,4):
    Q=A@(R**power)@A.T
    Q=(Q+Q.T)/2
    ev=np.linalg.eigvalsh(Q)[::-1]
    print("filter tensor order",power,"fc1 squared norm",np.trace(Q),
          "fc2 squared norm",np.trace(H@Q@H.T),
          "leading eig",np.round(ev[:5],3))
# Clustering geometry of the incoming and outgoing weight directions.
from scipy.cluster.vq import kmeans2
Fn=F.T/np.linalg.norm(F,axis=0)[:,None]
X=np.c_[Cn,Fn]
best=None
for seed in range(16):
    cc,lab=kmeans2(X,12,iter=60,minit="++",seed=seed)
    err=np.sum((X-cc[lab])**2)
    if best is None or err<best[0]:
        best=(err,lab,cc)
err,lab,cc=best
print("joint k-means relative squared error",err/np.sum(X*X))
print("cluster sizes",np.bincount(lab,minlength=12))
np.savez("/work/weight_geometry.npz",T=T,G=G,Gh=Gh,p=p,q=q,mu=mu,lab=lab)
