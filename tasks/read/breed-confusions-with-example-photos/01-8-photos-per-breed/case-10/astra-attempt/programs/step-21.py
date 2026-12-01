# WHY: Write the directly measured original-photo mean probabilities as the required score matrix.
import numpy as np

p = np.load("/work/original_probs.npy")
S = np.asarray(p.mean(axis=1), dtype=np.float64)
assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)

names = ["Birman", "Chihuahua", "Japanese Chin", "Persian",
         "Pomeranian", "Ragdoll", "Siamese", "Yorkshire Terrier"]
for name, unit in zip(names, S.argmax(axis=1)):
    print(f"{name}: unit {unit}")
print("Saved /work/answer.npz")
