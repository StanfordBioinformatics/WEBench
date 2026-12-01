# WHY: Compute final descriptive statistics and photo-level bootstrap uncertainty, then save S.
import numpy as np
from scipy.special import softmax
from itertools import product

p24=np.load("/work/probabilities_views_00_23.npy")
p_phase=softmax(np.concatenate([
    np.load("/work/pass_49.npz")["source__outputs"],
    np.load("/work/pass_50.npz")["source__outputs"]
]),axis=1)
labels=np.load("/work/photo_labels.npy").astype(int)
p25=np.concatenate([p24,p_phase[None]],axis=0)
np.save("/work/all_measured_probabilities.npy",p25)
resamples=np.array(list(product(range(4),repeat=4)),dtype=int)

np.set_printoptions(precision=4,suppress=True)
for name,pm in [
    ("Original photographs",p25[0]),
    ("Pixel-preserving views",p25[list(range(18))+[24]].mean(axis=0)),
    ("All 25 views",p25.mean(axis=0))
]:
    means=np.array([pm[labels==j].mean(axis=0) for j in range(8)])
    freq=[]
    for j in range(8):
        q=pm[labels==j]
        winners=q[resamples].mean(axis=1).argmax(axis=1)
        freq.append(np.bincount(winners,minlength=8)/len(resamples))
    print(name, "\nMeans:\n",means)
    print("Leading units:",means.argmax(axis=1))
    print("Exact four-photo bootstrap winner frequencies:\n",np.array(freq))

S=np.array([p25[0,labels==j].mean(axis=0) for j in range(8)],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz; predicted units:",S.argmax(axis=1).tolist())
