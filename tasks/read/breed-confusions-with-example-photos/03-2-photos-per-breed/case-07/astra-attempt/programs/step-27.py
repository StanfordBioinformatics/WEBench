# WHY: Summarize crop sensitivity and save the direct fixed-grid score estimate.
import numpy as np
from scipy.special import softmax

crop_z = np.stack([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                   for k in range(19,23)])
crop_p = softmax(crop_z, axis=-1).reshape(4,8,2,8).mean(axis=2)
print("Crop-view breed argmax (56, flipped56, 48, flipped48):")
print(crop_p.argmax(axis=-1))
print("Crop mean probabilities:")
print(np.round(crop_p.mean(axis=0), 4))

p = np.load("/work/grid_probabilities.npy")
S = p.mean(axis=0).reshape(8,2,8).mean(axis=1).astype(np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Submitted score matrix:")
print(np.round(S, 4))
print("Predicted units:", S.argmax(axis=1).tolist())
