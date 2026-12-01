# WHY: Validate coefficient-space algebra and submission tensors without running a network.
import numpy as np
D=np.load("/work/original.npz")
A=np.load("/work/answer.npz")
G=np.load("/work/design_diagnostics.npz")
names=[k for k in D.files if not k.startswith("cam_")]
assert set(A.files)==set(names)
for k in names:
    assert A[k].shape==D[k].shape
    assert A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
    assert np.max(np.abs(A[k]))<=1e6
w=D["conv1_w"].reshape(32,45)
k=A["conv1_w"].reshape(32,45)
s=np.einsum("ij,jk,ik->i",w,G["Rsource"],w)
t=np.einsum("ij,jk,ik->i",k,G["Rcamera"],k)
print("relative metric-norm identity error:",np.max(np.abs(t/s-1)))
print("camera metric minimum eigenvalue:",np.linalg.eigvalsh(G["Rcamera"])[0])
# In the noiseless affine limit, the coefficient inverse must reduce to exact colour inversion.
M=D["cam_gain"][0]*D["cam_mix"]
T=np.kron(M,np.eye(15))
R=G["Rsource"]
R_affine=T@R@T.T
cross=R@T.T
solved=np.linalg.solve(R_affine,(w@cross).T).T
exact=np.linalg.solve(T.T,w.T).T
print("noiseless affine-limit coefficient error:",np.max(np.abs(solved-exact)))
print("tensor count:",len(A.files))
print("largest submitted magnitude:",max(np.max(np.abs(A[k])) for k in names))
print("Only conv1_w and conv1_b changed:",
      all(np.array_equal(A[k],D[k]) for k in names if k not in ("conv1_w","conv1_b")))
print("No network executions or accuracy tests were performed.")
