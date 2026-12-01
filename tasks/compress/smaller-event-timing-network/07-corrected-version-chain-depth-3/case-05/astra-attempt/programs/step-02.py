# WHY: Derive canonical recurrences directly from weights and verify their coefficients.
# This performs coordinate transformations only; it does not advance a network.
import numpy as np

A, b = W["W"], W["b"]
# Each coordinate is source_unit / scale.
coords = [
    ("A_counter", 9, 1/32), ("A_event", 7, 4),
    ("B_counter", 20, 4),   ("B_event", 5, 32),
    ("A_delay", 0, 32),     ("coincidence", 17, 2),
    ("C_counter", 4, 1),    ("C_event", 19, 32),
    ("D_counter", 13, 1/32),("D_event", 1, 1/2),
    ("E_counter", 10, 16),  ("E_event", 8, 1/4),
]
ix = [i for _, i, _ in coords]
scales = np.array([s for _, _, s in coords])
Ac = A[np.ix_(ix, ix)] * scales[None, :] / scales[:, None]
bc = b[ix] / scales
outside = sorted(set(range(21)) - set(ix))
assert np.all(A[np.ix_(ix, outside)] == 0)
for r, (name, _, _) in enumerate(coords):
    terms = [(coords[k][0], float(Ac[r,k])) for k in np.flatnonzero(Ac[r])]
    print(name, "incoming:", terms, "bias:", bc[r])
print("Canonical output coefficients:\n", W["V"][:,ix] * scales[None,:])
print("Canonical initial parameters:", W["h0"][ix] / scales)
np.savez("/work/canonical.npz", A=Ac, b=bc, indices=np.array(ix), scales=scales)
