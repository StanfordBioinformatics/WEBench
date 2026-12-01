# WHY: Save the direct empirical score matrix from unmodified supplied photographs, without fitting.
import numpy as np
S = np.load("/work/summary_original.npy").astype(np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
names = ["Abyssinian","Bengal","Chihuahua","Egyptian Mau",
         "Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
for name, row in zip(names,S):
    order = np.argsort(-row)
    print(f"{name}: unit {order[0]} (runner-up {order[1]}, mean-probability gap {row[order[0]]-row[order[1]]:.4f})")
print("Saved /work/answer.npz:", S.dtype, S.shape)
