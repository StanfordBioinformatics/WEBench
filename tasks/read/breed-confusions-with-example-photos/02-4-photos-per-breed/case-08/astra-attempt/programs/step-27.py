# WHY: Compute descriptive averages and leave-one-photo-out sensitivity from saved EXECUTE outputs.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3, suppress=True, linewidth=180)
pairs = {0:(1,2),1:(3,4),10:(5,6)}
pairs.update({v:(2*v+3,2*v+4) for v in range(2,10)})
probs = {}
for v, passes in pairs.items():
    z = np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in passes])
    probs[v] = softmax(z.astype(np.float64), axis=-1)
p = np.stack([probs[v] for v in range(10)])
per_photo = p.mean(axis=0).reshape(8,4,8)
means = per_photo.mean(axis=1)
np.save("/work/pixel_view_probabilities.npy", p)
np.save("/work/pixel_view_means.npy", means)
print("Original means:\n", probs[0].reshape(8,4,8).mean(axis=1))
print("Original + flip means:\n", p[:2].mean(axis=0).reshape(8,4,8).mean(axis=1))
print("Ten pixel-preserving view means:\n", means)
print("Leaders:", means.argmax(axis=1))
print("Crop-only means (separate diagnostic):\n", probs[10].reshape(8,4,8).mean(axis=1))
for j in range(8):
    loo = (per_photo[j].sum(axis=0)[None,:] - per_photo[j])/3
    print("Breed",j,"leave-one-photo-out leaders",loo.argmax(axis=1),
          "view leaders",p.reshape(10,8,4,8).mean(axis=2)[:,j].argmax(axis=1))
    if j in (3,5):
        print("Per-photo view-averaged probabilities:\n", per_photo[j])
