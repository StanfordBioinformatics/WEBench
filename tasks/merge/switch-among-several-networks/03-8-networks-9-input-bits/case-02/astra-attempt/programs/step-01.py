# WHY: Inspect supplied weight shapes, selector coordinates, and magnitudes without running any network.
import numpy as np
print("Keys:", sorted(W.keys()))
print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(8):
    print("net", i)
    for part in ("W1", "b1", "Wo", "bo"):
        a = np.asarray(W[f"net{i}_{part}"])
        print(part, "shape", a.shape, "dtype", a.dtype,
              "min", float(np.min(a)), "max", float(np.max(a)))
    print("output_bias", np.asarray(W[f"net{i}_bo"]).tolist())
