# WHY: Summarize the completed measurements and save explicitly stated belief scores.
import numpy as np
from scipy.special import softmax

p = np.stack([
    softmax(np.load(f"/work/pass_{k}.npz")["source__outputs"].astype(np.float64), axis=-1)
    for k in range(1,51)
])
families = {
    "original": p[:1],
    "translations_and_flips": p[:18],
    "crop56": p[18:36],
    "crop48": p[36:46],
    "crop60": p[46:48],
    "crop40": p[48:50],
}
for name, values in families.items():
    means = values.mean(axis=0).reshape(8,2,8).mean(axis=1)
    print(name)
    print(np.round(means,3))
    print("row maxima:", means.argmax(axis=1).tolist())

# Explicit judgments about the population's winning unit, not fitted parameters
# or a claim that augmented views are independent photographs.
S = np.array([
    [3,   .2, .1, 80,  .2, 10, 6.3, .2],
    [.1,   4,  3, .1, .2,  9,  .6, 83],
    [.2,  .3, 94, .2,  3, .2, 1.8, .3],
    [94,  .5, .3, 1.5,2.5,.5,  .4, .3],
    [3,   .5, 11, .5, 83, .2, 1.3, .5],
    [2,   .2, .2, 35, .3,  4,  58, .3],
    [1,   .5, .2,  7, .2, 88, 2.5, .6],
    [1,   62, 28, .5,  2, .5,   1,  5],
], dtype=np.float64)
S /= S.sum(axis=1, keepdims=True)
assert S.shape == (8,8) and np.isfinite(S).all() and (S >= 0).all()
np.savez("/work/answer.npz", S=S)
print("Submitted row maxima:", S.argmax(axis=1).tolist())
print("dtype:", S.dtype, "row sums:", S.sum(axis=1))
