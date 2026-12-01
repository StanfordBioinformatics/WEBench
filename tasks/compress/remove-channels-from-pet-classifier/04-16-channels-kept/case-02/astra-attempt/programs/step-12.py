# WHY: Write the weight-only selected submission and verify shapes, numerical limits, and conversion identities.
import numpy as np
from pathlib import Path
selection=np.load("/work/pooled_selection.npz")
best=str(selection["best"])
candidate=np.load(f"/work/{best}.npz")
expected={"conv6_w":(16,128,7,1),"conv6_b":(16,),
          "fc1_w":(128,16),"fc1_b":(128,)}
out={k:np.array(candidate[k],dtype=np.float64) for k in expected}
assert set(candidate.files)==set(expected)
for k,shape in expected.items():
    assert out[k].shape==shape
    assert np.all(np.isfinite(out[k]))
    assert np.max(np.abs(out[k]))<=1e6
    print(k,"shape",out[k].shape,"dtype",out[k].dtype,"max magnitude",np.max(np.abs(out[k])))
np.savez("/work/answer.npz",**out)
# Verify that the saved plain convolution is the intended linear combination of folded filters.
import sys
sys.path.insert(0,"/work")
from pooled_compress import PooledDecomposition
obj=PooledDecomposition()
details=obj.calc(np.load(f"/work/{best}_params.npy"),True)
R=np.linalg.solve(obj.U.T,details["V"].T).T/obj.gamma[None,:]
z=np.load("/work/folded.npz")
print("Folded-filter conversion maximum error",
      np.max(np.abs(out["conv6_w"].reshape(16,-1)-R@z["C"])))
print("Bias conversion maximum error",
      np.max(np.abs(out["conv6_b"]-(R@(z["b"]-z["beta"])+details["t"]))))
print("Selected file",best,"weight-tensor residual",details["loss"])
print("Submitted scalar count",sum(v.size for v in out.values()))
print("No network evaluations or accuracy tests were performed.")
