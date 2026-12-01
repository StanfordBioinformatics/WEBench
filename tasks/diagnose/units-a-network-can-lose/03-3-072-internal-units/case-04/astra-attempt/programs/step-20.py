# WHY: Assemble the final vector from the certified dead units and exact cancellation pair.
import numpy as np
d=np.load("/work/weights.npz")
state=np.load("/work/proof_status.npz")
bounds=np.load("/work/certified_global_bounds.npz")
dead=bounds["rows"][bounds["upper"]<0].astype(int)
pair=np.array([263,1129])
assert np.array_equal(d["W2"][pair[0]],d["W2"][pair[1]])
assert d["b2"][pair[0]]==d["b2"][pair[1]]
assert d["W3"][0,pair[0]]+d["W3"][0,pair[1]]==0
assert not np.any(state["pairs"])
assert np.all(state["mixed_ruled"])
selected=np.sort(np.r_[dead,pair])
assert np.array_equal(selected,np.flatnonzero(~state["second_ruled"]))
# Confirm the integer products used for facet uniqueness were safely in range.
largest=0
for n in range(17):
    r=np.load(f"/work/region_{n}.npz")
    largest=max(largest,int(np.max(abs(r["GI"]))))
assert 2*largest**2<2**63
removable=np.zeros(3072,dtype=np.float64)
removable[1536+selected]=1.0
np.savez("/work/answer.npz",removable=removable)
print("removable hidden units",np.flatnonzero(removable).tolist())
print("count",int(removable.sum()),"dtype",removable.dtype,"shape",removable.shape)
print("maximum integer affine coefficient checked",largest)
