# WHY: Write the candidate by projecting first-layer weight directions onto the
# camera-observable subspace in the BN-derived covariance metric, preserving each
# filter's covariance norm and correcting the input-standardization offset.
import numpy as np
S=np.load("/work/source_arrays.npz")
D=np.load("/work/demosaic_design.npz")
C=S["conv1_w"].reshape(96,12)
cov=D["cov"]; M=D["M"]; K=D["K"]
mu=np.repeat(D["mu"],4)
offset=2*(M@np.ones(12)-1)
camera_mean=M@mu+offset

A=C@K
original_var=np.einsum("oi,ij,oj->o",C,cov,C)
measurement_cov=M@cov@M.T
projected_var=np.einsum("oi,ij,oj->o",A,measurement_cov,A)
scale=np.sqrt(original_var/projected_var)
Anew=scale[:,None]*A

out={k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
out["conv1_w"]=np.zeros_like(S["conv1_w"],dtype=np.float64)
out["conv1_w"][:,0,:,:]=Anew.reshape(96,2,2)
out["bn1_mean"]=S["bn1_mean"]-C@mu+Anew@camera_mean

# Algebraic diagnostics on coefficients and covariance, not on input examples.
newvar=np.einsum("oi,ij,oj->o",Anew,measurement_cov,Anew)
error=Anew@M-C
alpha=S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
errorvar=np.einsum("oi,ij,oj->o",error,cov,error)
print("Filter renormalization range:",scale.min(),scale.max())
print("Covariance-norm preservation relative error:",np.max(abs(newvar/original_var-1)))
print("BN-normalized weight-space mean squared error:",np.mean(alpha**2*errorvar))
print("Mean affine coefficient identity residual:",
      np.max(abs(Anew@camera_mean-out["bn1_mean"]-(C@mu-S["bn1_mean"]))))
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],S[k])])
print("Array count:",len(out))
print("Largest submitted magnitude:",max(np.max(abs(v)) for v in out.values()))
assert len(out)==35
assert all(v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(abs(v))<=1e6 for v in out.values())
assert all(np.all(out[f"bn{k}_var"]>=0) for k in range(1,7))
np.savez("/work/answer.npz",**out)
np.savez("/work/final_design.npz",Anew=Anew,M=M,mu=mu,offset=offset,scale=scale)
