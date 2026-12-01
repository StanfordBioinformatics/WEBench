# WHY: Save the direct empirical score matrix and summarize sensitivity measurements; no fitting or network execution.
import numpy as np
from scipy.special import softmax

labels = np.load("/work/photo_breed.npy").astype(int)
original = np.load("/work/original_probs.npy")
S = np.asarray([original[labels == j].mean(axis=0) for j in range(8)], dtype=np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)

grid = np.load("/work/grid_probs.npy")
grid_means = np.array([grid[:,labels == j,:].mean(axis=(0,1)) for j in range(8)])
crop_indices = np.load("/work/crop_photo_indices.npy")
crop_labels = labels[crop_indices]
crop_probs = softmax(np.stack([
    np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(37,51)
]), axis=-1)
np.set_printoptions(precision=5, suppress=True)
print("Saved S:\n", S)
print("Submitted row winners:", S.argmax(axis=1))
print("Original top-two margins:", np.sort(S,axis=1)[:,-1] - np.sort(S,axis=1)[:,-2])
print("Flip/translation grid winners:", grid_means.argmax(axis=1))
print("Crop-only diagnostic means (not additional independent photos):")
for j in (0,1,6,7):
    q = crop_probs[:,crop_labels == j,:].mean(axis=(0,1))
    print(j, q, "winner", q.argmax())
with np.load("/work/answer.npz") as f:
    print("File keys:", f.files, "dtype:", f["S"].dtype, "shape:", f["S"].shape)
