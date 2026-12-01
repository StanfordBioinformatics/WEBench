# WHY: Aggregate only EXECUTE results into the requested score matrix and quantify photo-level sensitivity.
import numpy as np
from scipy.special import softmax
from itertools import product

logits = np.stack([
    np.concatenate([
        np.load(f"/work/pass_{2*v+b+1}.npz")["source__outputs"]
        for b in range(2)
    ])
    for v in range(22)
])
p = softmax(logits, axis=-1).reshape(22,8,4,8)
per_photo = p.mean(axis=0)
S = per_photo.mean(axis=1).astype(np.float64)

print("Mean probabilities across all fixed views:")
print(np.round(S,5))
print("Predicted units:", S.argmax(axis=1).tolist())
for name, subset in [
    ("original", p[:1]),
    ("original and flip", p[:2]),
    ("shift/flip grid", p[:18]),
    ("central crops", p[18:])
]:
    m = subset.mean(axis=(0,2))
    print(name, "leaders:", m.argmax(axis=1).tolist())
    print(name, "top-two gaps:", np.round(np.diff(np.sort(m,axis=1)[:,-2:],axis=1).ravel(),4))

print("Leave-one-photo-out leaders (rows=breeds, columns=omitted photo):")
loo = np.stack([(per_photo.sum(1)-per_photo[:,k])/3 for k in range(4)],axis=1)
print(loo.argmax(-1))

# Exact empirical resampling of four photos, retaining all views of each photo together.
indices = np.array(list(product(range(4), repeat=4)))
print("Photo-level bootstrap leader frequencies (diagnostic, not hidden-test confidence):")
for j in range(8):
    winners = per_photo[j][indices].mean(1).argmax(1)
    print(j, np.round(np.bincount(winners,minlength=8)/len(indices),4))

assert S.shape == (8,8) and S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(1) > 0).all()
np.savez("/work/answer.npz", S=S)
np.save("/work/per_photo_mean_probabilities.npy", per_photo)
