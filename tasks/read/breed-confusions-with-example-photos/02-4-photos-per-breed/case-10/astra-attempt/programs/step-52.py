# WHY: Summarize the separate crop checks and finalize S from the original-photo measurements without fitting or changing weights.
import numpy as np
from scipy.special import softmax

crop_p = []
for first in range(37,49,2):
    z = np.concatenate([np.load(f"/work/pass_{first}.npz")["source__outputs"],
                        np.load(f"/work/pass_{first+1}.npz")["source__outputs"]])
    crop_p.append(softmax(z, axis=1))
crop_p = np.stack(crop_p)
crop_means = crop_p.reshape(6,8,4,8).mean(axis=2)
np.set_printoptions(precision=4, suppress=True)
print("Crop-view winners (60, 56, 52; unflipped then flipped):")
print(crop_means.argmax(axis=2))
print("Crop-check mean probabilities:\n", crop_means.mean(axis=0))

original = np.load("/work/original_probabilities.npy")
labels = np.load("/work/photo_breed.npy").astype(int)
S = np.stack([original[labels == j].mean(axis=0) for j in range(8)]).astype(np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Final S:\n", S)
print("Final unit choices:", S.argmax(axis=1))
print("Saved /work/answer.npz with exactly:", np.load("/work/answer.npz").files)
