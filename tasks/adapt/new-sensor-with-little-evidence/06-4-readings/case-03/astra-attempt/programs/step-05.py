# WHY: Finalize the moment-derived affine correction and verify its algebra and tensor constraints;
# this does not evaluate classifier outputs or activations.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=np.load("/work/full_calibration.npz")
A=np.load("/work/affine_moment.npz")
shapes={"mu":(12,),"P":(12,12),"W1":(32,12),"b1":(32,),
        "W2":(64,32),"b2":(64,),"W3":(8,64),"b3":(8,)}
answer={k:np.array(A[k],dtype=np.float64) for k in shapes}
for k,shape in shapes.items():
    assert answer[k].shape==shape
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k]))<=1e6
for k in ["W1","b1","W2","b2","W3","b3"]:
    assert np.array_equal(answer[k],D[k])
print("Affine moment equation residual:",
      np.max(np.abs(K["L"]@K["Cyy"]-K["Cxy"])))
print("Normalization construction residual:",
      np.max(np.abs(answer["P"]-D["P"]@K["L"])))
print("All six learned-layer tensors unchanged.")
print("Largest submitted absolute entry:",max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/answer.npz",**answer)
print("Wrote /work/answer.npz")
