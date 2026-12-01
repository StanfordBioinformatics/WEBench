# WHY: Inspect only supplied weights to identify exactly linear or inactive fc1 units.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ("A", "B"):
    u = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    v = W[name+"_fc2_w"]
    positive = (u.min(axis=1) >= 0) & (b >= 0)
    negative = (u.max(axis=1) <= 0) & (b <= 0)
    mixed = ~(positive | negative)
    print(name, "positive:", positive.sum(), "negative:", negative.sum(),
          "remaining:", mixed.sum())
    print("remaining indices:", np.flatnonzero(mixed))
    print("fc1 bias range:", b.min(), b.max())
    print("fc1 row norms:", np.percentile(np.linalg.norm(u,axis=1),[0,10,25,50,75,90,100]))
    print("fc2 column norms:", np.percentile(np.linalg.norm(v-v.mean(axis=0),axis=0),[0,10,25,50,75,90,100]))
    print("nonnegative weights with negative bias:",
          np.count_nonzero((u.min(axis=1)>=0)&(b<0)))
