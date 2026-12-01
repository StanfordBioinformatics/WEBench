# WHY: Encode the selected, previously enumerated map as the required finite
# float64 score matrix. No weights are modified.
import numpy as np
mapping=np.array([0,6,5,7,4,2,1,3])
candidates=np.load("/work/candidate_maps.npz")["maps"]
assert np.any(np.all(candidates==mapping,axis=1))
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("dtype:",S.dtype,"finite:",np.isfinite(S).all())
