# WHY: Analyze measured probabilities and photo-level uncertainty without fitting a predictor.
import numpy as np
from scipy.special import softmax
labels=np.load("/work/photo_breed.npy")
orig=np.load("/work/original_probabilities.npy")
flip=np.load("/work/flipped_probabilities.npy")
meta=np.load("/work/shift_metadata.npz")
idx=meta["photo_index"]
probs=softmax(np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(9,21)]),axis=1)
np.save("/work/shift_probabilities.npy",probs)
ensemble=(orig+flip)/2
for i in np.unique(idx):
    ensemble[i]=(orig[i]+flip[i]+probs[idx==i].sum(0))/(2+np.sum(idx==i))
np.save("/work/view_averaged_probabilities.npy",ensemble)
np.set_printoptions(precision=4,suppress=True)
rng=np.random.default_rng(202605)
for j in [2,3,5]:
    print("\nBreed",j)
    print("Original mean",orig[labels==j].mean(0))
    print("Ten-view mean",ensemble[labels==j].mean(0))
    print("Per-photo ten-view probabilities:\n",ensemble[labels==j])
    b=ensemble[labels==j][rng.integers(0,8,size=(50000,8))].mean(1).argmax(1)
    print("Photo-bootstrap frequencies",np.bincount(b,minlength=8)/len(b))
for t in np.unique(meta["transform"],axis=0):
    keep=np.all(meta["transform"]==t,axis=1)
    print("Transform",t.tolist(),[(j,np.round(probs[keep & (labels[idx]==j)].mean(0),4).tolist()) for j in [2,3,5]])
