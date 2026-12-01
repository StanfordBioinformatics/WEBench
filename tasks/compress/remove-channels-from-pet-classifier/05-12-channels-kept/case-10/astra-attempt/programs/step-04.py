# WHY: Compare weight-derived channel geometries and pooling-sensitive spectra; no network is evaluated.
import numpy as np, sys
sys.path.insert(0,"/work")
from tensor_compress import coeff
S=np.load("/work/source_weights.npz"); D=np.load("/work/folded.npz")
A=D["A"].reshape(128,128,7); F=D["F"]
g5=np.abs(S["bn5_gamma"]); t5=S["bn5_beta"]/g5
K5=S["conv5_w"].reshape(128,-1).astype(float)
K5/=np.linalg.norm(K5,axis=1,keepdims=True)
G5=K5@K5.T
a5,_=coeff(t5,12)
C5=sum(np.outer(g5*a,g5*a)*(G5**(l+1)) for l,a in enumerate(a5))
ev,evec=np.linalg.eigh(C5)
C5h=(evec*np.sqrt(np.maximum(ev,0)))@evec.T
Aw=np.einsum("ict,cd->idt",A,C5h).reshape(128,-1)
Nw=Aw/np.linalg.norm(Aw,axis=1,keepdims=True)
Gw=Nw@Nw.T
Na=A.reshape(128,-1); Na/=np.linalg.norm(Na,axis=1,keepdims=True)
Ga=Na@Na.T
mask=~np.eye(128,dtype=bool)
print("conv5 kernel cosine quantiles",np.quantile(G5[mask],[0,.05,.5,.95,1]))
print("derived metric eigenvalues",ev[::-1][:16])
print("metric Gram vs raw Gram correlation",np.corrcoef(Gw[mask],Ga[mask])[0,1])
for name,G in [("raw",Ga),("layer5-weight metric",Gw)]:
    print(name,"offdiagonal",np.quantile(G[mask],[0,.05,.5,.95,1]),
          "top eigenvalues",np.linalg.eigvalsh(G)[::-1][:16])
print("derived/source BN6 standard-deviation ratios",
      np.quantile(np.linalg.norm(Aw,axis=1)/np.abs(S["bn6_gamma"]),[0,.1,.5,.9,1]))
# The linear map from a 7-tap kernel to its globally averaged, padded 8-row kernel.
P=np.zeros((7,8))
for t in range(7):
    for outrow in range(8):
        inrow=outrow+t-3
        if 0<=inrow<8: P[t,inrow]+=1/8
Ae=np.einsum("ict,tr->icr",D["A"].reshape(128,128,7),P).reshape(128,-1)
for name,M in [("unpooled",F@D["A"]),("pooled",F@Ae)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"linear spectrum",sv[:20],"rank12 residual",sum(sv[12:]**2)/sum(sv**2))
np.savez("/work/weight_metrics.npz",C5=C5,C5h=C5h,Gw=Gw,Nw=Nw,
         pool_map=P)
