# WHY: Write the analytic posterior-moment affine correction into preprocessing,
# leaving the source's nonlinear classifier weights unchanged.
import numpy as np
D=np.load("/work/source.npz")
M=np.load("/work/calibration_moments.npz")
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(M["Ecenter"],dtype=np.float64)
answer["P"]=np.array(D["P"]@M["K"],dtype=np.float64)
for k,a in answer.items():
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)

# Covariance-based reconstruction diagnostic, not a network test.
V=M["Vz"]
print("Model-based standardized reconstruction-error trace:",np.trace(V))
print("Source standardized variance trace:",12.)
print("Preprocessing singular values:",np.linalg.svd(answer["P"],compute_uv=False))
print("Saved /work/answer.npz; classifier layers unchanged.")
