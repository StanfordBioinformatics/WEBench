# WHY: Record the inferred breed-level answers as explicit confidence scores,
# and summarize the final diagnostic measurements. No fitting or network evaluation.
import numpy as np
from scipy.special import softmax

for n, name in [(47,"grayscale"), (48,"white balance"),
                (49,"exposure bracket"), (50,"contrast bracket")]:
    p = softmax(np.load(f"/work/pass_{n}.npz")["source__outputs"],axis=-1)
    print(name)
    for j in range(8):
        print(j, "view winners:", int(p[j].argmax()), int(p[j+8].argmax()),
              "mean:", np.round((p[j]+p[j+8])/2,3))

S = np.array([
    [80, 1, 1,12, 1, 3, 1, 1],
    [ 2, 8, 1,85, 1, 1, 1, 1],
    [ 1, 6,15, 1, 1, 1,74, 1],
    [ 3,62, 1,29, 1, 2, 1, 1],
    [ 1, 1, 5, 1,73, 1,14, 4],
    [ 3, 1, 8, 1, 1,82, 1, 3],
    [ 1, 1,84, 1, 1, 1,10, 1],
    [ 1, 1, 5, 1, 4, 8, 2,78],
], dtype=np.float64)
S /= S.sum(axis=1,keepdims=True)
assert S.shape == (8,8) and S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz")
print("Predicted units:", S.argmax(axis=1))
