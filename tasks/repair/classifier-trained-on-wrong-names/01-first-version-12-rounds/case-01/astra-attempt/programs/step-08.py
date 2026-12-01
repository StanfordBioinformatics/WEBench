# WHY: Encode the weight-only repair in the required low-rank submission schema and verify its algebraic invariants.
import numpy as np
D=np.load("/work/source_weights.npz")
H=np.load("/work/geometry.npz")
R=np.load("/work/nonnegative_drift.npz")
q=H["q"]
drift_aug=np.r_[R["drift"], q@D["fc2_b"]]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-q
V2[:,0]=drift_aug
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

delta1=U1@V1.T
delta2=U2@V2.T
assert np.isfinite(delta2).all()
assert np.max(np.abs(delta1))==0
assert np.max(np.abs(H["G"].T@delta2))<1e-12
assert np.max(np.abs(H["L"].T@delta2))<1e-12
with np.load("/work/answer.npz") as Z:
    assert set(Z.files)=={"U1","V1","U2","V2"}
    print("schema",[(k,Z[k].shape,str(Z[k].dtype)) for k in Z.files])
    print("submitted numbers",sum(Z[k].size for k in Z.files))
print("edit ranks",np.linalg.matrix_rank(delta1),np.linalg.matrix_rank(delta2))
print("edit Frobenius norms",np.linalg.norm(delta1),np.linalg.norm(delta2))
print("maximum group-average change",np.max(np.abs(H["G"].T@delta2)))
print("maximum suppressed-within-group contrast change",np.max(np.abs(H["L"].T@delta2)))
print("All diagnostics were weight-only; no network passes were used.")
