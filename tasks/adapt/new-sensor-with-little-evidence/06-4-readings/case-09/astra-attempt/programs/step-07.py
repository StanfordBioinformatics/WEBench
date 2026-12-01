# WHY: Save the selected analytic inverse calibration and verify its algebra and submission schema without running a network.
import numpy as np
F=np.load("/work/source_arrays.npz")
D=np.load("/work/dominant_mode_parameters.npz")
N=np.load("/work/dominant_mode_inverse.npz")
shapes={"mu":(12,),"P":(12,12),"W1":(32,12),"b1":(32,),
        "W2":(64,32),"b2":(64,),"W3":(8,64),"b3":(8,)}
answer={k:np.asarray(N[k],dtype=np.float64) for k in shapes}
for k,shape in shapes.items():
    assert answer[k].shape==shape
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k]))<=1e6
np.savez("/work/answer.npz",**answer)
print("Inverse-composition matrix error:",
      np.max(np.abs(answer["P"]@D["A"]-F["P"])))
print("Centering identity error:",
      np.max(np.abs(answer["mu"]-(D["A"]@F["mu"]+D["beta"]))))
print("Unchanged classifier layers:",
      all(np.array_equal(answer[k],F[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("Saved /work/answer.npz")
