# WHY: Save the original-photo bootstrap winner frequencies as the score matrix, without fitting or modifying network weights.
import numpy as np

S = np.load("/work/bootstrap_original.npy").astype(np.float64)
original_means = np.load("/work/original_probabilities.npy").mean(axis=1)
assert np.array_equal(S.argmax(axis=1), original_means.argmax(axis=1))
assert S.shape == (8, 8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
print("Saved /work/answer.npz")
