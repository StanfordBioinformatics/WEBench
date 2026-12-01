# WHY: Generate validation inputs using permitted LP witnesses and random sampling,
# and summarize EXECUTE outputs. This does not run either network.
import numpy as np
from scipy.optimize import linprog

D = np.load("/work/source_arrays.npz")
W1, b = D["src_W1"], D["src_b1"]
lo, hi = D["box_lo"], D["box_hi"]
bounds = list(zip(lo, hi))
points = []
names = []

def witness(name, row, bias, inequality=None):
    kw = {}
    if inequality is not None:
        ar, br = inequality
        kw = dict(A_ub=np.asarray(ar)[None,:], b_ub=[br])
    result = linprog(np.zeros(4), A_eq=np.asarray(row)[None,:],
                     b_eq=[-bias], bounds=bounds, method="highs", **kw)
    assert result.success, (name, result.message)
    points.append(result.x)
    names.append(name)

for j in [0,4,5,3,6]:
    witness(f"first-layer affine {j} = 0", W1[j], b[j])

trow = W1[6]
for sign in [-1,1]:
    witness(f"S = 0, sign(a) = {sign}",
            sign*W1[0]+trow, sign*b[0]-8,
            (-sign*W1[0], sign*b[0]))

witness("R = 0, d >= 0", W1[4]+0.5*W1[5],
        b[4]+0.5*b[5]-2.25, (-W1[4], b[4]))
np.save("/work/switch_inputs.npy", np.asarray(points, dtype=np.float64))
for name, point in zip(names, points):
    print(name, point.tolist())

rng = np.random.default_rng(20260209)
np.save("/work/interior_inputs.npy", rng.uniform(lo,hi,size=(8,4)))

for p in [1,2]:
    R = np.load(f"/work/pass_{p}.npz")
    source, target = R["source__outputs"], R["answer__outputs"]
    err = np.abs(source-target)
    print(f"Pass {p}: maximum absolute error {err.max():.17g}; "
          f"maximum normalized error {(err/np.maximum(1,np.abs(source))).max():.17g}")
