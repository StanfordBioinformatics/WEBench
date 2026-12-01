# WHY: Write the directly measured original-photo mean softmax scores as the final answer.
import numpy as np

p = np.load("/work/original_probabilities.npy")
S = p.mean(axis=1).astype(np.float64)
assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)

names = ["Basset Hound", "Beagle", "Birman", "English Cocker Spaniel",
         "English Setter", "Persian", "Ragdoll", "Siamese"]
for name, row in zip(names, S):
    print(f"{name}: unit {row.argmax()}")
print("Saved /work/answer.npz with exactly S, dtype", S.dtype)
