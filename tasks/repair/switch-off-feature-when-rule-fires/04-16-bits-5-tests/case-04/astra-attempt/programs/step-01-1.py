# WHY: Inspect supplied weights and metadata without evaluating any network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "min=", a.min(), "max=", a.max())
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("source_W1:\n", W["source_W1"])
print("source_b1:", W["source_b1"])
print("predicate_weights:\n", W["predicate_weights"])
print("source_W2:\n", W["source_W2"])
print("source_b2:", W["source_b2"])
print("source_head:\n", W["source_head"])
print("source_bias:", W["source_bias"])
