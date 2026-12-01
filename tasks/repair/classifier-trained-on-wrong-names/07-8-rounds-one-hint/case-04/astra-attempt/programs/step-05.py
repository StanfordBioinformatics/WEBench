# WHY: Construct a weight-only repair: cancel row offsets and denoise the known shared suppression direction using weight-contrast energy.
import numpy as np
import json
from pathlib import Path

D=np.load("/work/source_weights.npz")
A=np.asarray(D["fc1_w"],dtype=np.float64)
B=np.asarray(D["fc2_w"],dtype=np.float64)
b1=np.asarray(D["fc1_b"],dtype=np.float64)
b2=np.asarray(D["fc2_b"],dtype=np.float64)

groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
kept=[g[0] for g in groups]

# Minimum-Frobenius row-offset cancellation, retaining each layer's grand mean.
m1=A.mean(axis=1)
m2=B.mean(axis=1)
shift1=m1-m1.mean()
shift2=m2-m2.mean()
Ac=A-m1[:,None]
Bc=B-m2[:,None]

# The relabelling distinguishes the three recipient outputs from the nine suppressed outputs.
u=np.full(12,-0.25,dtype=np.float64)
u[kept]=0.75
u/=np.linalg.norm(u)

# Six orthonormal contrasts within suppressed classes, untouched by the shared correction.
C=[]
for g in groups:
    c=np.zeros(12,dtype=np.float64)
    c[g[1]]=1/np.sqrt(2)
    c[g[2]]=-1/np.sqrt(2)
    C.append(c)
    c=np.zeros(12,dtype=np.float64)
    c[g[1]]=1/np.sqrt(6)
    c[g[2]]=1/np.sqrt(6)
    c[g[3]]=-2/np.sqrt(6)
    C.append(c)
C=np.asarray(C)

# Preserve the dominant 12-dimensional fc1 weight subspace and the constant direction.
L,s,_=np.linalg.svd(Ac,full_matrices=False)
Q,_=np.linalg.qr(np.column_stack([np.ones(128),L[:,:12]]),mode="reduced")
r=u@Bc
r_perp=r-(r@Q)@Q.T
reference=C@Bc
reference_perp=reference-(reference@Q)@Q.T
reference_energy=float(np.mean(np.sum(reference_perp**2,axis=1)))
observed_energy=float(r_perp@r_perp)

# Weight-space Wiener shrinkage: reference variance / observed variance.
retention=float(np.clip(reference_energy/observed_energy,0.0,1.0))
removed=(1.0-retention)*r_perp

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-shift1
V1[:,0]=1.0
U2[:,0]=-shift2
V2[:,0]=1.0
U2[:,1]=-u
V2[:128,1]=removed

out={k:v for k,v in zip(("U1","V1","U2","V2"),(U1,V1,U2,V2))}
np.savez("/work/answer.npz",**out)

# Verify edits algebraically, without evaluating a network.
delta1=U1@V1.T
delta2=U2@V2.T
Anew=A+delta1[:,:128]
Bnew=B+delta2[:,:128]
assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in out.values())
assert np.linalg.matrix_rank(delta1,tol=1e-10)<=12
assert np.linalg.matrix_rank(delta2,tol=1e-10)<=12
assert np.max(np.abs(C@(Bnew-B)+ (C@shift2)[:,None]))<1e-12
assert np.max(np.abs(Bnew.mean(1)-B.mean()))<1e-12

report={
    "design":"row-offset cancellation plus weight-space shared-suppression denoising",
    "fc1_target_row_mean":float(A.mean()),
    "fc2_target_row_mean":float(B.mean()),
    "reference_perpendicular_energy":reference_energy,
    "observed_perpendicular_energy":observed_energy,
    "retention":retention,
    "fc1_edit_rank":int(np.linalg.matrix_rank(delta1,tol=1e-10)),
    "fc2_edit_rank":int(np.linalg.matrix_rank(delta2,tol=1e-10)),
    "fc1_edit_frobenius_norm":float(np.linalg.norm(delta1)),
    "fc2_edit_frobenius_norm":float(np.linalg.norm(delta2)),
    "network_passes_used":0,
    "photo_accuracy_measured":False
}
Path("/work/repair_design.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print("Submission shapes:",{k:v.shape for k,v in out.items()})
print("Submitted numbers:",sum(v.size for v in out.values()))
print("File bytes:",Path("/work/answer.npz").stat().st_size)
