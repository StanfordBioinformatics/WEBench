# WHY: Inspect the supplied weights and selector without evaluating either network.
import numpy as np

print("Available arrays:", sorted(W.keys()))
print("selector_bit:", np.asarray(W["selector_bit"]))
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "finite:", bool(np.isfinite(a).all()),
          "min:", float(a.min()), "max:", float(a.max()))
