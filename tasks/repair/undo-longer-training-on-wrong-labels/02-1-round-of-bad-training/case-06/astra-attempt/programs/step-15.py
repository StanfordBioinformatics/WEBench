# WHY: Write the chosen analytic low-rank repair and verify its algebra, shapes, finiteness, and magnitude limits without running the network.
import numpy as np
from pathlib import Path
D=np.load("/work/source_weights.npz")
E=np.load("/work/proposed_design.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
V=E["V"]; G=E["G"]; d_residual=E["d"]
n=128
P=np.eye(n)-np.ones((n,n))/n

# Conservative coefficients supported by the unchanged-trunk Gram diagnostics.
Q=V@B
Qcenter=Q-Q.mean(axis=1,keepdims=True)
incoming_shift=np.array([0.13,0.15])@Qcenter + 0.005
delta_A=-np.outer(incoming_shift,np.ones(n))-0.06*(G@A@P)
delta_b=-incoming_shift
delta1=np.column_stack([delta_A,delta_b])

# Blend raw fault-contrast centering with the residual-subspace role estimate.
d_raw=V.T@Q.mean(axis=1)
d_final=0.15*d_raw+0.85*d_residual
delta_B=-np.outer(d_final,np.ones(n))
delta_c=np.zeros(12,dtype=np.float64)
delta_c[[0,3,6,7,8,10]]=0.034
delta_c[[1,2]]=-0.028
delta2=np.column_stack([delta_B,delta_c])

# Encode the first edit with at most twelve singular directions.
u,s,vh=np.linalg.svd(delta1,full_matrices=False)
U1=np.asarray(u[:,:12]*np.sqrt(s[:12])[None,:],dtype=np.float64)
V1=np.asarray(np.sqrt(s[:12])[:,None]*vh[:12,:],dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(delta2,dtype=np.float64)
answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
expected={"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}
for k,x in answer.items():
    assert x.shape==expected[k] and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e6
    print(k,x.shape,x.dtype,"maxabs",np.max(np.abs(x)))
err=np.max(np.abs(U1@V1-delta1))
assert err<1e-12
assert np.all(delta2[[4,5,9,11]]==0)
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_audit.npz",
         incoming_shift=incoming_shift,delta1=delta1,delta2=delta2,
         output_offsets=d_final,first_edit_singular_values=s)
print("first edit singular values",s[:14])
print("first-edit factorization maximum error",err)
print("edit Frobenius norms",np.linalg.norm(delta1),np.linalg.norm(delta2))
print("output offsets removed",d_final)
print("incoming shift mean/std",incoming_shift.mean(),incoming_shift.std())
print("saved",Path("/work/answer.npz").stat().st_size,"bytes")
