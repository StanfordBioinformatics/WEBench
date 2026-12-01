# WHY: Final submission-integrity check; preserve all supplied arrays and write only the requested score vector.
import numpy as np
original=np.load("/work/supplied_weights.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
absent=[1,5,9,10]
s=np.zeros(14,dtype=np.float64)
s[absent]=1.0
np.savez("/work/answer.npz",s=s)
a=np.load("/work/answer.npz")
assert a.files==["s"]
assert a["s"].shape==(14,) and a["s"].dtype==np.float64
assert np.isfinite(a["s"]).all()
top=np.lexsort((np.arange(14),-a["s"]))[:4]
assert set(top)==set(absent)
assert np.all(np.asarray(W["pairs_onehot"])[:,top].sum(axis=1)<=1)
print("All supplied arrays unchanged:",unchanged)
print("Top-four indices:",sorted(top.tolist()))
print("File:", "/work/answer.npz")
