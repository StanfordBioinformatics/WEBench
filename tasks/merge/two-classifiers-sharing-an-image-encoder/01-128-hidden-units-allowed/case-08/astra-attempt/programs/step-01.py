# WHY: Inspect weight-only sign structure to identify fc1 units that are linear for every nonnegative pooled feature.
import numpy as np
print("Keys:", sorted(W.keys()))
for name in ("A", "B"):
    u = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    v = W[name+"_fc2_w"]
    positive = np.all(u >= 0, axis=1) & (b >= 0)
    negative = np.all(u <= 0, axis=1) & (b <= 0)
    print(name, "always linear:", int(positive.sum()), "always zero:", int(negative.sum()),
          "remaining:", int((~positive & ~negative).sum()))
    print("linear indices:", np.flatnonzero(positive))
    print("fc1 range", float(u.min()), float(u.max()), "bias range", float(b.min()), float(b.max()))
    print("fc2 range", float(v.min()), float(v.max()))
