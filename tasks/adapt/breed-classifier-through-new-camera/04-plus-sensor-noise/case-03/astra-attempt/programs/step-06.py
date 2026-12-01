# WHY: Audit the saved weights and coefficient-space construction without executing a network.
import numpy as np
S=np.load("/work/source_weights.npz")
A=np.load("/work/answer.npz")
D=np.load("/work/adapter_diagnostics.npz")
expected={k:S[k].shape for k in S.files if not k.startswith("cam_")}
assert set(A.files)==set(expected)
for k,shape in expected.items():
    assert A[k].shape==shape
    assert A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
    assert np.max(np.abs(A[k]))<=1e6
    if k not in ("conv1_w","conv1_b"):
        assert np.array_equal(A[k],S[k])

K=S["conv1_w"].reshape(32,45)
L=A["conv1_w"].reshape(32,45)
Q=D["Q"]
target=D["target_energy"]
energy=np.sum((L@Q)*L,axis=1)
raw=L/D["norm_gain"][:,None]
normal_equation_error=np.linalg.norm(raw@Q-K@D["Cross"])/np.linalg.norm(K@D["Cross"])
norm_error=np.max(np.abs(energy-target)/target)

# Identity-camera limit of the coefficient transformation must recover K.
M=D["Target"]
identity_result=np.linalg.solve(M,(K@M).T).T
identity_error=np.max(np.abs(identity_result-K))

print("Exactly 17 float64 tensors; shapes, finiteness and magnitude bounds verified.")
print("All tensors except conv1_w and conv1_b are bit-for-bit unchanged.")
print("Maximum submitted magnitude:",max(float(np.max(np.abs(A[k]))) for k in A.files))
print("Coefficient normal-equation relative residual:",normal_equation_error)
print("Maximum relative filter-norm discrepancy:",norm_error)
print("Identity-camera coefficient recovery error:",identity_error)
print("No classifier forward passes or photograph tests were performed.")
