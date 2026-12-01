# WHY: Read sparse weight equations and output connections to derive an exact structural compression.
import numpy as np
a = np.load("/work/source_weights.npz")
M, b, V, h = (a[k] for k in ("W", "b", "V", "h0"))
for i in range(22):
    terms = " ".join(f"{M[i,j]:+g}*h{j}" for j in np.flatnonzero(M[i]))
    print(f"h{i}' = ReLU({terms} {b[i]:+g}); initial={h[i]:g}")
for i in range(4):
    print(f"output{i}:",
          [(int(j), float(V[i,j])) for j in np.flatnonzero(V[i])],
          "bias", float(a["c"][i]))
