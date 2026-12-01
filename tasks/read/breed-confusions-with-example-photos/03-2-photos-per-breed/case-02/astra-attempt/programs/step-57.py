# WHY: Construct descriptive scores using measured full-frame probabilities and a stated, non-fitted quad prior.
import numpy as np
p = np.load("/work/all_probabilities.npy")
ids = list(range(18)) + list(range(38,50))
mean_prob = p[ids].mean(axis=0).reshape(8,2,8).mean(axis=1)
cats = {0,3,5,6}
prior = np.array([
    [2.0 if ((j in cats) == (u in cats)) else 1.0 for u in range(8)]
    for j in range(8)
], dtype=np.float64)
S = mean_prob * prior
S /= S.sum(axis=1, keepdims=True)
S = np.asarray(S, dtype=np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(1) > 0).all()
np.savez("/work/answer.npz", S=S)
np.set_printoptions(precision=6, suppress=True)
print("S:\n", S)
print("Predicted units:", S.argmax(axis=1).tolist())
