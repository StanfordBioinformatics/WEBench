# WHY: Compare algebraic fault-removal designs by their weight geometry only.
# The fc1 correction targets the input-channel-common component aligned with
# the surviving-versus-relabelled output contrast.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]
B=np.c_[D["fc2_w"],D["fc2_b"]]
neg=[[0,4,5],[2,9,11],[3,8,10]]; dead=np.array(sum(neg,[])); live=np.array([1,7,6])
m=B[dead].mean(0); q=B[live].mean(0); d=q-m; u=d[:-1]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("status difference negatives", (u<0).sum(), "negative norm",np.linalg.norm(np.minimum(u,0)),
      "positive norm",np.linalg.norm(np.maximum(u,0)))
k=(u@A.mean(1))/(u@u)
print("fc1 constant-mode regression coefficient",k,"bias coefficient",(u@a)/(u@u))
print("fc1 correction norm",np.linalg.norm(u)*abs(k)*np.sqrt(129))
print("fc1 direction cosines against class contrasts:")
C=B.copy(); C[dead]-=m; C[live]-=q
N=np.concatenate([C[g,:-1]-C[g,:-1].mean(0) for g in neg])
_,s,v=np.linalg.svd(N,full_matrices=False)
print(v[:6]@u/np.linalg.norm(u))
print("remaining status direction fraction after preserving 6 donor contrasts",
      np.linalg.norm(u-v[:6].T@(v[:6]@u))/np.linalg.norm(u))
Ar=A-k*np.outer(u,np.ones(128)); ar=a-k*u
print("corrected fc1 row-mean quantiles",np.quantile(Ar.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("corrected fc1 bias norm",np.linalg.norm(ar))
print("corrected fc1 top singular values",np.linalg.svd(Ar,compute_uv=False)[:12])
projB=(B-B.mean(0))-(B-B.mean(0))@d[:,None]*d[None,:]/(d@d)
models={"status-subtraction":C,"status-projection":projB,
        "half-status-projection":.5*(C+projB)}
for name,F in models.items():
    num=0.; den=0.
    for k0,g in enumerate(neg):
        V=F[g,:-1]; c=V.mean(0); t=F[live[k0],:-1]
        off=(np.sum(V@V.T)-np.sum(V*V))/6
        num+=t@c-off; den+=c@c
    beta=num/den
    Fc=F.copy()
    for k0,g in enumerate(neg):
        Fc[live[k0]]-=beta*F[g].mean(0)
    print("\n",name,"group-amplification estimate",beta)
    print("row norms",np.linalg.norm(Fc[:,:-1],axis=1))
    print("biases",Fc[:,-1])
    print("linear weight-product row norms",np.linalg.norm(Fc[:,:-1]@Ar,axis=1))
    print("linear weight-product row means",(Fc[:,:-1]@Ar).mean(1))
    print("mean status row norms",np.linalg.norm(Fc[dead].mean(0)),np.linalg.norm(Fc[live].mean(0)))
