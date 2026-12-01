# WHY: Inspect supplied weights only to design an exact algebraic repair.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for name, a in W.items():
    a = np.asarray(a)
    print(name, a.shape, a.dtype, "range", (float(a.min()), float(a.max())))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("source_W1:\n", W["source_W1"])
print("source_b1:", W["source_b1"])
print("predicate_weights:\n", W["predicate_weights"])
print("source_W2:\n", W["source_W2"])
print("source_b2:", W["source_b2"])
print("source_head:\n", W["source_head"])
print("source_bias:", W["source_bias"])
