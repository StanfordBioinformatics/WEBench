# WHY: Compare the completed measurements and save direct full-frame mean-softmax scores without fitting.
import numpy as np
from scipy.special import softmax

p = np.load("/work/bank_probabilities.npy")
extra_z = np.concatenate([
    np.asarray(np.load(f"/work/pass_{k}.npz")["source__outputs"]).reshape(2,8,8)
    for k in range(38,50)
],axis=0)
extra_p = softmax(extra_z,axis=-1)
all_p = np.concatenate([p,extra_p],axis=0)

# Full-frame bank: originals/flips, small shifts, mild appearance changes, rotations.
main_indices = np.r_[0:18,48:72]
S = np.asarray(p[main_indices].mean(axis=0),dtype=np.float64)

np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("Full-frame score matrix:\n",S)
print("Full-frame winners:",S.argmax(axis=1))
print("All 96-view diagnostic winners:",all_p.mean(axis=0).argmax(axis=1))
print("All 96-view diagnostic means:\n",all_p.mean(axis=0))
print("Extra bank means:\n",extra_p.mean(axis=0))
print("Ragdoll full-frame scores for units 0,3,5,6:",S[5,[0,3,5,6]])

assert S.shape == (8,8)
assert S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz with keys:",np.load("/work/answer.npz").files)
