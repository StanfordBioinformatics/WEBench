# WHY: Inspect selector coordinates and weight magnitudes without evaluating any network.
import numpy as np
print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(8):
    names = [f"net{i}_{s}" for s in ("W1", "b1", "Wo", "bo")]
    print(i, {name: {"shape": np.asarray(W[name]).shape,
                     "max_abs": float(np.max(np.abs(W[name])))}
              for name in names})
