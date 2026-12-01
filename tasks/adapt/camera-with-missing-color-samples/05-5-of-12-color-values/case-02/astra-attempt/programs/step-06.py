# WHY: Verify the adaptation algebra and submission constraints using matrices only;
# this does not evaluate any network on an input.
import numpy as np
S = np.load("/work/source_weights.npz")
N = np.load("/work/answer.npz")
D = np.load("/work/final_design.npz")
K = S["conv1_w"].reshape(96,12)
Kn = N["conv1_w"].reshape(96,12)
M,A,mu,b = D["camera"],D["reconstruction"],D["mean"],D["offset"]
d = 2*(M@np.ones(12)-np.ones(12))
P = A@M
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
inactive = np.flatnonzero(np.linalg.norm(M,axis=1)==0)

matrix_error = np.max(np.abs(Kn@M-K@P))
constant_error = np.max(np.abs(
    Kn@d-N["bn1_mean"]-(K@(np.eye(12)-P)@mu-S["bn1_mean"])))
print("Folded affine matrix error:",matrix_error)
print("Folded affine constant error:",constant_error)
print("Active-filter offset error:",np.max(np.abs((M@b+d)[active])))
print("Absent-filter standardized constants:",(M@b+d)[inactive])
assert matrix_error < 1e-10 and constant_error < 1e-10
assert set(N.files)==set(S.files)-{"cam_resp"}
for name in N.files:
    assert N[name].shape==S[name].shape
    assert N[name].dtype==np.float64
    assert np.isfinite(N[name]).all()
    assert np.max(np.abs(N[name]))<=1e6
    if name.startswith("bn") and name.endswith("_var"):
        assert np.all(N[name]>=0)
print("All algebraic and array assertions passed. No network execution was performed.")
