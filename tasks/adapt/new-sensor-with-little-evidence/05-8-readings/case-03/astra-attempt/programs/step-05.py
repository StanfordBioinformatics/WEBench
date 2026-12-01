# WHY: Write the selected analytic preprocessing correction; retain learned layers unchanged.
import numpy as np
w=np.load("/work/source_copy.npz")
p=np.load("/work/posterior_full.npz")
keys=("mu","P","W1","b1","W2","b2","W3","b3")
answer={k:np.array(w[k],dtype=np.float64,copy=True) for k in keys}
answer["mu"]=np.array(p["Et"],dtype=np.float64)
answer["P"]=np.array(w["P"]@p["L"],dtype=np.float64)
for k,v in answer.items():
    assert v.dtype==np.float64
    assert np.isfinite(v).all()
    assert np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
print("Preprocessor singular values:",np.linalg.svd(answer["P"],compute_uv=False))
print("Maximum absolute submitted entry:",max(np.max(np.abs(v)) for v in answer.values()))
print("Learned layers unchanged:",
      all(np.array_equal(answer[k],w[k]) for k in keys if k not in ("mu","P")))
print("No network executions or accuracy tests were performed.")
