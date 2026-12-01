# WHY: Generate test inputs only. LPs find witnesses on analytically derived
# activation boundaries; neither network is evaluated here.
import itertools
import numpy as np
from scipy.optimize import linprog

D = np.load("/work/source_arrays.npz")
lo, hi = D["box_lo"], D["box_hi"]
p = np.array([4.,-4.,-2.,0.,3.])
q = np.array([2.,0.,-1.,0.,.5])
r = np.array([-2.,0.,1.,-1.,1.5])
v = np.array([0.,2.,1.,0.,0.])
one = np.array([0.,0.,0.,0.,1.])

specs = [(name,f,None) for name,f in
         [("p=0",p),("q=0",q),("r=0",r),
          ("v=-1",v+one),("v=3",v-3*one)]]
for sign in [1.,-1.]:
    specs.append((f"s=0, p sign {sign}",sign*p+4*v-8*one,sign*p))
    specs.append((f"t=0, r sign {sign}",sign*r-q-2.25*one,sign*r))

witnesses = []
for name, eq, region in specs:
    kwargs = {}
    if region is not None:
        kwargs = dict(A_ub=-region[None,:4], b_ub=region[None,4])
    res = linprog(np.zeros(4), A_eq=eq[None,:4],
                  b_eq=-eq[None,4], bounds=list(zip(lo,hi)),
                  method="highs", **kwargs)
    print(name, res.message)
    if res.success:
        witnesses.append(np.clip(res.x,lo,hi))
witnesses = np.array(witnesses)
assert witnesses.shape == (8,4)

corners = np.array(list(itertools.product(*zip(lo,hi))), dtype=np.float64)
rng = np.random.default_rng(81921)
nearby = (1-1e-10)*witnesses + 1e-10*rng.uniform(lo,hi,size=(8,4))
random_points = rng.uniform(lo,hi,size=(8,4))
batches = [corners[:8],corners[8:],witnesses,nearby,random_points]
for i, batch in enumerate(batches):
    assert batch.shape == (8,4)
    assert np.all(batch >= lo) and np.all(batch <= hi)
    np.save(f"/work/probe_{i}.npy",batch)
print("Saved five batches: 16 corners, 8 kink witnesses, 8 nearby points, 8 random points.")
