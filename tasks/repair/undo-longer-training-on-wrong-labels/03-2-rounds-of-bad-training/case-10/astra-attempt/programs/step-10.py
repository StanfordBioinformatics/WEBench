# WHY: Write the chosen analytic low-rank repair and verify its algebraic and numerical properties.
import numpy as np
z=np.load("/work/source_weights.npz")
f=np.load("/work/coupled_weight_models.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
R=f["0.5_B"].copy()
drift=f["0.5_drift"].copy()
S=np.array([0,4,7,5,6,11]); targets=np.array([1,1,1,9,9,9])
N=np.array([2,3,8,10])
C=R-R.mean(0,keepdims=True)
Q=np.linalg.qr(C[N].T,mode="reduced")[0]
project=lambda x:x-Q@(Q.T@x)
common=project(drift)
Acommon=A-common[:,None]
mid=.5*(B+R)
left=project((mid[S]-mid[targets]).T)
right=C[S]@Acommon
right-=right.mean(1,keepdims=True)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-common
V1[0,:]=1.
U1[:,1:7]=.075*left
V1[1:7,:128]=right

cb=c.copy()
cb[S]+=.04
cb[[1,9]]-=.025
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([R-B,cb-c]).astype(np.float64)

ans=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,v in ans.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**ans)

E1=U1@V1; E2=U2@V2
print("saved /work/answer.npz")
print("shapes", {k:v.shape for k,v in ans.items()})
print("entry counts",sum(v.size for v in ans.values()))
print("largest factor entry",max(np.max(np.abs(v)) for v in ans.values()))
print("edit ranks",np.linalg.matrix_rank(E1),np.linalg.matrix_rank(E2))
print("edit Frobenius norms",np.linalg.norm(E1),np.linalg.norm(E2))
print("unaffected output rows exactly unchanged",np.array_equal(E2[N],np.zeros_like(E2[N])))
print("unaffected centered output-weight product leakage",np.linalg.norm(C[N]@E1))
print("fc1 edit singular values",np.linalg.svd(E1,compute_uv=False)[:12])
print("all checks above are weight-only; no network evaluations were performed")
