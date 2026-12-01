# WHY: Compare original versus flipped measurements and prepare fixed translations for the two uncertain breeds.
import numpy as np
from scipy.special import softmax

labels = np.load("/work/photo_labels.npy")
base = np.load("/work/base_probs.npy")
flip_logits = np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(5, 9)
])
flip = softmax(flip_logits.astype(np.float64), axis=1)
np.save("/work/flip_probs.npy", flip)
np.set_printoptions(precision=4, suppress=True)
print("Flipped-photo mean softmax:")
print(np.stack([flip[labels == j].mean(0) for j in range(8)]))
print("Original-plus-flip mean softmax:")
print(np.stack([((base+flip)/2)[labels == j].mean(0) for j in range(8)]))

for name in ["up", "down", "left", "right",
             "flip_up", "flip_down", "flip_left", "flip_right"]:
    chihuahua = np.load(f"/work/{name}_0.npy")[8:16]
    yorkshire = np.load(f"/work/{name}_3.npy")[8:16]
    np.save(f"/work/dogs_{name}.npy", np.concatenate([chihuahua, yorkshire]))
print("Prepared eight fixed-view batches: Chihuahua first, Yorkshire Terrier second.")
