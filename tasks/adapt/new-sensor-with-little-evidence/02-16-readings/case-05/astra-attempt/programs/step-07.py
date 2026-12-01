# WHY: Write the analytically derived affine sensor correction, preserving all classifier layers; no network is run.
import numpy as np
s=np.load("/work/source_arrays.npz")
a=np.load("/work/affine_correction.npz")
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(s[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(a["mu"],dtype=np.float64,copy=True)
answer["P"]=np.array(a["P"],dtype=np.float64,copy=True)
for k,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],s[k]) for k in names[2:]))
print("Largest absolute submitted entry:",
      max(float(np.max(np.abs(v))) for v in answer.values()))
print("Input-map singular values:",np.linalg.svd(answer["P"],compute_uv=False))
