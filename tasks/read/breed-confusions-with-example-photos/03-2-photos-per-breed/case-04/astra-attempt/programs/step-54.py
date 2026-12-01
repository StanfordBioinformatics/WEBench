# WHY: Summarize all EXECUTE measurements and save stated subjective confidence
# scores. These scores encode the interpretation above; no behavior fitting,
# network computation, or weight modification is performed.
import numpy as np
from scipy.special import softmax

z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"]
              for i in range(1,51)])
p = softmax(z,axis=-1)

groups = {
    "Originals and flips": np.arange(2),
    "Originals, flips, translations": np.arange(18),
    "56px crops": np.arange(18,28),
    "48px crops": np.arange(28,38),
    "Mild photometric variants": np.arange(38,50),
}
for name, ids in groups.items():
    means = p[ids].mean(0).reshape(8,2,8).mean(1)
    print(name)
    print(np.round(means,3))
    print("empirical top units:", means.argmax(1).tolist())

S = np.array([
    [4, 0.1, 0.1, 93, 0.1, 2, 0.6, 0.1],
    [5, 10, 1, 6, 56, 18, 3, 1],
    [1, 2, 9, 1, 1, 1, 1, 84],
    [4, 9, 1, 5, 1, 4, 75, 1],
    [2, 78, 3, 1, 10, 1, 1, 4],
    [83, 3, 1, 7, 1, 1, 3, 1],
    [2, 1, 1, 4, 1, 86, 4, 1],
    [1, 2, 73, 1, 14, 2, 1, 6],
],dtype=np.float64)
S /= S.sum(axis=1,keepdims=True)
assert S.shape == (8,8) and np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(1) > 0).all()
np.savez("/work/answer.npz",S=S)
np.save("/work/measured_probabilities.npy",p)
print("Submitted top units:",S.argmax(1).tolist())
print("dtype:",S.dtype)
