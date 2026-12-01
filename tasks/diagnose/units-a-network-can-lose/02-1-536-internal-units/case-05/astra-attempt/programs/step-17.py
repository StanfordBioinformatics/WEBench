# WHY: Verify the cancelling pair and completeness certificates, then write the required 0/1 answer vector.
import numpy as np,json
D=np.load("/work/weights.npz"); P=np.load("/work/progress.npz")
dead=np.array([17,115,125,165,174,228,725,748])
assert np.array_equal(np.flatnonzero(~P["positive"]),dead)
assert not np.any(P["first"])
assert not np.any(P["mixed"])
assert np.array_equal(D["W2"][13],2*D["W2"][382])
assert D["b2"][13]==2*D["b2"][382]
assert 2*D["W3"][0,13]+D["W3"][0,382]==0
expected=np.zeros((768,768),dtype=bool)
expected[np.ix_(dead,dead)]=True
expected[13,382]=expected[382,13]=True
assert np.array_equal(P["second"],expected)
removable=np.zeros(1536,dtype=np.float64)
removable[768+dead]=1.0
removable[768+np.array([13,382])]=1.0
np.savez("/work/answer.npz",removable=removable)
print("Saved /work/answer.npz")
print("Removable count:",int(removable.sum()))
print("Indices:",np.flatnonzero(removable).tolist())
