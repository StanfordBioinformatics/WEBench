# WHY: Decode authorized logit measurements and apply the previously fixed
# rank-4 measured-direction projection, without behavior-based fitting or tuning.
import numpy as np
from pathlib import Path
p=Path("/work")
cfg=np.load(p/"fixed_design.npz")
ref_file=np.load(p/"pass_2.npz")
print("Reference measurement keys:",ref_file.files)
def output(z,stem):
    candidates=[k for k in z.files if stem in k and "output" in k]
    if len(candidates)!=1:
        raise ValueError((stem,z.files))
    a=np.asarray(z[candidates[0]],dtype=np.float64)
    return a.reshape(8,2)
ref=output(ref_file,"read_reference")
rows=cfg["rows"].astype(int)
readout=W["fc2_w"][:,rows]*float(cfg["gain"])
G=np.empty((8,128),dtype=np.float64)
for k in range(64):
    z=np.load(p/f"pass_{3+k//2}.npz")
    delta=output(z,f"read_{k:02d}")-ref
    G[:,2*k:2*k+2]=np.linalg.solve(readout,delta.T).T
print("Decoded coordinate range:",G.min(),G.max())
print("Negative entries below -1e-4:",np.count_nonzero(G < -1e-4))
if G.min() < -1e-4:
    raise ValueError("Unexpected diagnostic decoding error.")
G=np.maximum(G,0)
X=np.vstack([G.reshape(4,2,128).mean(axis=1).T,np.ones(4)])
C=cfg["C"]; B=cfg["B"]
e,R=np.linalg.eigh(C)
Cs=(R*np.sqrt(e))@R.T
Ci=(R/np.sqrt(e))@R.T
Q,_=np.linalg.qr(Ci@X,mode="reduced")
U=-float(cfg["alpha"])*(B@Cs@Q)
V=Ci@Q
delta=U@V.T
# Balance the factorization for float32 execution, preserving the same update.
L,s,Rt=np.linalg.svd(delta,full_matrices=False)
U=np.asarray(L[:,:4]*np.sqrt(s[:4]),dtype=np.float64)
V=np.asarray(Rt[:4].T*np.sqrt(s[:4]),dtype=np.float64)
np.savez(p/"answer.npz",U=U,V=V)
np.savez(p/"measured_directions.npz",G=G,X=X,Q=Q)
print("Metric eigenvalue range:",e[0],e[-1])
print("Whitened direction singular values:",np.linalg.svd(Ci@X,compute_uv=False))
print("Update singular values:",s[:8])
print("Factorization error:",np.linalg.norm(delta-U@V.T))
print("Relative update norm:",np.linalg.norm(delta)/np.linalg.norm(B))
print("Algebraic projection identity error:",
      np.linalg.norm(delta@X+float(cfg["alpha"])*(B@X)))
ix=np.argsort(-G.mean(axis=0))[:24]
print("Largest measured mean coordinates:",
      list(zip(ix.tolist(),np.round(G.mean(axis=0)[ix],4).tolist())))
print("Saved /work/answer.npz",U.shape,V.shape,U.dtype,V.dtype)
