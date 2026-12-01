# WHY: Summarize the crop diagnostic and write uncertainty scores from measured, photo-level evidence; no fitting or network execution.
import numpy as np
from scipy.special import softmax
labels=np.load("/work/photo_breed.npy")
meta=np.load("/work/crop_metadata.npz")
crop_probs=softmax(np.concatenate([
    np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(21,27)
]),axis=1)
np.set_printoptions(precision=4,suppress=True)
for size in [56,48]:
    print("Crop size",size)
    for j in [2,3,5]:
        keep=(meta["size"]==size)&(labels[meta["photo_index"]]==j)
        print("breed",j,"mean probabilities",crop_probs[keep].mean(0))

p=np.load("/work/view_averaged_probabilities.npy")
means=np.array([p[labels==j].mean(0) for j in range(8)])
rng=np.random.default_rng(202606)
S=np.empty((8,8),dtype=np.float64)
for j in range(8):
    pj=p[labels==j]
    bootstrap_means=pj[rng.integers(0,len(pj),size=(100000,len(pj)))].mean(1)
    counts=np.bincount(bootstrap_means.argmax(1),minlength=8)
    S[j]=(counts.astype(np.float64)+0.5)/(len(bootstrap_means)+4)
print("Photo-averaged means:\n",means)
print("Mean-probability winners:",means.argmax(1))
print("Score matrix:\n",S)
print("Submitted winners:",S.argmax(1))
assert np.array_equal(S.argmax(1),means.argmax(1))
assert S.shape==(8,8) and S.dtype==np.float64
assert np.isfinite(S).all() and (S>=0).all() and (S.sum(1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
