# WHY: Finalize the selected weight-only design and verify tensor schema, finiteness, ranks, and edit reconstruction.
import numpy as np
C=np.load('/work/conservative.npz')
tensors={k:np.array(C[k],dtype=np.float64) for k in ['U1','V1','U2','V2']}
np.savez('/work/answer.npz',**tensors)
D=np.load('/work/conservative_design.npz')
e1=tensors['U1']@tensors['V1'].T
e2=tensors['U2']@tensors['V2'].T
for k,v in tensors.items():
    print(k,v.shape,v.dtype,"finite",bool(np.isfinite(v).all()))
print("Submitted numbers",sum(v.size for v in tensors.values()))
print("Edit ranks",np.linalg.matrix_rank(e1,tol=1e-10),np.linalg.matrix_rank(e2,tol=1e-10))
print("Edit reconstruction errors",
      np.max(np.abs(e1-D['dA'])),np.max(np.abs(e2-D['dB'])))
print("File: /work/answer.npz")
