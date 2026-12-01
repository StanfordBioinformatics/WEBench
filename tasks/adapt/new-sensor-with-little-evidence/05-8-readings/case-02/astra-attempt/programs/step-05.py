# WHY: Encode the analytically derived sensor correction in mu and P.
# The trained classifier layers remain unchanged; no network is evaluated.
import numpy as np
F=np.load("/work/source_arrays.npz")
M=np.load("/work/calibration_moments.npz")
keys=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(F[k],dtype=np.float64,copy=True) for k in keys}
# Reconstructed source reading:
# x_hat = source_mu + B @ (new_reading - eta).
# Thus source whitening becomes P_source @ B @ (new_reading - eta).
answer["mu"]=np.array(M["eta"],dtype=np.float64)
answer["P"]=np.array(F["P"]@M["B"],dtype=np.float64)
expected_shapes={"mu":(12,),"P":(12,12),"W1":(32,12),"b1":(32,),
                 "W2":(64,32),"b2":(64,),"W3":(8,64),"b3":(8,)}
for k,a in answer.items():
    assert a.shape==expected_shapes[k]
    assert a.dtype==np.float64
    assert np.isfinite(a).all() and np.abs(a).max()<=1e6
for k in ["W1","b1","W2","b2","W3","b3"]:
    assert np.array_equal(answer[k],F[k])
np.savez("/work/answer.npz",**answer)
Rz=F["P"]@M["residual"]@F["P"].T
print("Written /work/answer.npz")
print("largest absolute submitted entry",max(np.abs(a).max() for a in answer.values()))
print("preprocessing singular values",np.linalg.svd(answer["P"],compute_uv=False))
print("modeled unresolved standardized sensor variance",np.trace(Rz))
print("Classifier layers unchanged; no network behavior or accuracy tests performed.")
