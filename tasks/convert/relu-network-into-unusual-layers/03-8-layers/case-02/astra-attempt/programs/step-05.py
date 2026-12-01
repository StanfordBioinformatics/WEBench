# WHY: Generate validation inputs without evaluating either network.
import itertools
import numpy as np
S = np.load("/work/source_weights.npz")
lo, hi = S["box_lo"], S["box_hi"]
corners = np.array([
    np.where(np.array(bits,dtype=bool),hi,lo)
    for bits in itertools.product([0,1],repeat=5)
], dtype=np.float64)
for k in range(4):
    np.save(f"/work/corners_{k}.npy",corners[8*k:8*k+8])
rng = np.random.default_rng(413)
np.save("/work/interior.npy",rng.uniform(lo,hi,size=(8,5)))
print("Saved four 8-corner batches and one 8-point interior batch.")
