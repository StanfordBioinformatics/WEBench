# WHY: Analyze EXECUTE results and prepare test inputs using randomness and
# allowed LP witnesses. No network is evaluated here.
import numpy as np
from scipy.optimize import linprog
S = np.load("/work/source_arrays.npz")
P = np.load("/work/pass_1.npz")
print("Pass 1 arrays:", P.files)
a, b = P["source__outputs"], P["answer__outputs"]
print("Pass 1 maximum absolute error:", np.max(np.abs(a-b)))
print("Pass 1 maximum tolerance fraction:",
      np.max(np.abs(a-b)/(1e-5*np.maximum(1,np.abs(a)))))

lo, hi = S["box_lo"], S["box_hi"]
rng = np.random.default_rng(202603)
np.save("/work/random_inputs.npy", rng.uniform(lo, hi, (8,3)))

# Maximize distance from box faces subject to one source kink hyperplane.
Aub, bub = [], []
for i in range(3):
    r = np.zeros(4); r[i] = 1; r[3] = 1
    Aub.append(r); bub.append(hi[i])
    r = np.zeros(4); r[i] = -1; r[3] = 1
    Aub.append(r); bub.append(-lo[i])
witnesses = []
for i in [0,1,2,3,4,7,10]:
    r = linprog([0,0,0,-1], A_ub=Aub, b_ub=bub,
                A_eq=np.r_[S["src_W1"][i],0][None,:],
                b_eq=[-S["src_b1"][i]],
                bounds=list(zip(lo,hi))+[(0,None)], method="highs")
    assert r.success
    witnesses.append(r.x[:3])
witnesses = np.array(witnesses)
np.save("/work/kink_inputs.npy", witnesses)
np.save("/work/near_kink_inputs.npy", np.nextafter(witnesses, hi))
print("Prepared 8 random points, 7 LP kink witnesses, and 7 adjacent points.")
