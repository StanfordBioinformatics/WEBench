# WHY: Save the selected pre-existing cycle-map candidate in the required schema and verify weight preservation.
import numpy as np
target=np.array([3,7,1,5,2,6,0,4])
maps=np.load("/work/candidate_maps.npy")
scores=np.load("/work/candidate_scores.npy")
matches=np.flatnonzero(np.all(maps==target,axis=1))
assert len(matches)==1
S=scores[matches[0]].astype(np.float64,copy=True)
assert S.shape==(8,8) and np.isfinite(S).all()
original=np.load("/work/weights_copy.npz")
assert set(original.files)==set(W.keys())
assert all(np.array_equal(original[k],np.asarray(W[k])) for k in W)
np.savez("/work/answer.npz",S=S)
print("Selected prebuilt candidate:",int(matches[0]))
print("Row argmax:",S.argmax(axis=1).tolist())
print("Weights unchanged; saved /work/answer.npz")
