# WHY: Compare mean measured softmax probabilities across the completed fixed families.
import numpy as np
from scipy.special import softmax
for label, first, last in [("shifts",2,10), ("crop56",11,19), ("crop48",20,28)]:
    z = np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
                        for p in range(first,last+1)], axis=0)
    q = softmax(z, axis=-1)
    print(label, "mean probabilities:\n", np.round(q.mean(axis=0),3))
    print("Top units:", q.mean(axis=0).argmax(axis=1))
