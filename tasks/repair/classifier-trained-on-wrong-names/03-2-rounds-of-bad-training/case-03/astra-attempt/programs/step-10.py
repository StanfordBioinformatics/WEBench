# WHY: Write the required low-rank factors and verify their shapes, finiteness, ranks, and weight reconstruction.
import numpy as np
from pathlib import Path
z=np.load('/work/source_weights.npz')
f=np.load('/work/final_design.npz')
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,:9]=f['X'][:9].T
V1[:128,:9]=f['dC'][:9].T
V1[128,:3]=-f['gamma']
U2[:,0]=-f['q']
V2[:128,0]=f['v']
K=[5,7,10]; S=[0,1,2,3,4,6,8,9,11]
V2[128,0]=z['fc2_b'][K].mean()-z['fc2_b'][S].mean()
out={'U1':U1,'V1':V1,'U2':U2,'V2':V2}
assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in out.values())
np.savez('/work/answer.npz',**out)
orig1=np.column_stack([z['fc1_w'],z['fc1_b']])
orig2=np.column_stack([z['fc2_w'],z['fc2_b']])
want1=np.column_stack([f['A'],f['b']])
want2=np.column_stack([f['B'],f['c']])
err1=np.max(np.abs(orig1+U1@V1.T-want1))
err2=np.max(np.abs(orig2+U2@V2.T-want2))
assert err1<1e-12 and err2<1e-12
print("Reconstruction errors:",err1,err2)
print("Edit ranks:",np.linalg.matrix_rank(U1@V1.T,tol=1e-10),
      np.linalg.matrix_rank(U2@V2.T,tol=1e-10))
print("Submitted scalar count:",sum(a.size for a in out.values()))
print("Arrays:",[(k,a.shape,str(a.dtype)) for k,a in out.items()])
print("File:",Path('/work/answer.npz').stat().st_size,"bytes")
Path('/work/design_notes.txt').write_text(
    "Weights-only repair; no network evaluations or photographs used.\n"
    "Shared output drift estimated from cross-group contrast covariances: 0.687602293.\n"
    "Residual weight-noise sigma: "+str(float(f['sigma']))+".\n"
    "Noise-shrunk inverse label-merge transport coefficient: "+str(float(f['eta']))+".\n"
    "Common target offset removed; class-specific affine differences retained.\n"
    "Assumptions: shared Adam drift and approximately linear class-subspace transport.\n"
    "The healthy head and photograph accuracy remain unknown.\n"
)
