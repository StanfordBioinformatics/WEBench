# WHY: Build the candidate by analytic camera inversion and covariance-norm
# preservation, using only supplied weights and the recovered patch moments.
import numpy as np
d=np.load("/work/camera_inverse.npz")
S,mu,C,b,L=[d[k] for k in ["S","mu","C","b","L"]]
active=d["active"].astype(int)
A=W["conv1_w"].reshape(96,12)
B=A@L
V=C@S@C.T
old_variance=np.einsum("ni,ij,nj->n",A,S,A)
new_variance=np.einsum("ni,ij,nj->n",B,V,B)
r=new_variance/old_variance
assert np.all(r>0) and np.all(r<=1+1e-8)

out={k:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k!="cam_resp"}
new_A=np.zeros_like(A)
new_A[:,active]=B
out["conv1_w"]=new_A.reshape(96,3,2,2)

# x_camera_active = C x_photo + b.
# Retain any tiny residual in the recovered BN mean equations.
out["bn1_mean"]=W["bn1_mean"]-A@mu+B@(C@mu+b)

# Preserve the original covariance norm including the BN epsilon.
out["bn1_var"]=(W["bn1_var"]+1e-5)*r-1e-5
assert np.all(out["bn1_var"]>=0)
assert len(out)==35
for k,v in out.items():
    assert v.shape==W[k].shape and v.dtype==np.float64
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**out)

# Algebraic checks on operators and stored moments, not image evaluations.
old_norm2=old_variance/(W["bn1_var"]+1e-5)
new_norm2=new_variance/(out["bn1_var"]+1e-5)
print("Saved /work/answer.npz")
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],W[k])])
print("Maximum covariance-norm discrepancy:",np.max(np.abs(old_norm2-new_norm2)))
print("BN1 variance range:",out["bn1_var"].min(),out["bn1_var"].max())
print("Maximum absolute submitted entry:",max(np.max(np.abs(v)) for v in out.values()))
print("Median retained first-layer variance before normalization:",np.median(r))
