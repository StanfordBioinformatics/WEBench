# WHY: Generate test inputs only; LP witnesses lie on source activation boundaries.
import numpy as np
from scipy.optimize import linprog

S = np.load("/work/source_arrays.npz")
lo, hi = S["box_lo"], S["box_hi"]
rng = np.random.default_rng(202603)
np.save("/work/probe_random.npy", rng.uniform(lo, hi, size=(8, 3)))

# Maximize distance from box faces subject to a first-layer zero hyperplane.
Abox = []
bbox = []
for i in range(3):
    row = np.zeros(4)
    row[i], row[3] = 1, 1
    Abox.append(row)
    bbox.append(hi[i])
    row = np.zeros(4)
    row[i], row[3] = -1, 1
    Abox.append(row)
    bbox.append(-lo[i])

probes = []
margins = []
for j in (0, 1, 2):
    normal = S["src_W1"][j]
    result = linprog(
        [0, 0, 0, -1],
        A_ub=np.array(Abox), b_ub=np.array(bbox),
        A_eq=np.r_[normal, 0][None, :],
        b_eq=[-S["src_b1"][j]],
        bounds=list(zip(lo, hi)) + [(0, None)],
        method="highs"
    )
    assert result.success
    x = result.x[:3]
    direction = normal / np.linalg.norm(normal)
    probes.extend([x, x + 2.0**-40 * direction])
    if j != 2:
        probes.append(x - 2.0**-40 * direction)
    margins.append(result.x[3])

probes = np.array(probes)
assert probes.shape == (8, 3)
assert np.all(probes >= lo) and np.all(probes <= hi)
np.save("/work/probe_boundary.npy", probes)
print("Saved two batches of 8 probes.")
print("LP box-interior margins:", margins)
