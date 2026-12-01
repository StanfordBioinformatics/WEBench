# WHY: Summarize the final direct measurements and write explicitly stated belief scores; no fitting, search, or network execution is performed.
import numpy as np

np.set_printoptions(precision=4,suppress=True)
for n,j in [(48,1),(49,2),(50,6)]:
    z=np.load(f"/work/pass_{n}.npz")["source__outputs"].astype(np.float64)
    p=np.exp(z-z.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    print(f"Pass {n}, breed {j}, translation mean:",p.mean(axis=0))

S=np.array([
    [0.120,0.010,0.002,0.840,0.022,0.002,0.002,0.002],
    [0.580,0.020,0.002,0.340,0.052,0.002,0.002,0.002],
    [0.002,0.002,0.250,0.002,0.002,0.022,0.040,0.680],
    [0.030,0.020,0.002,0.050,0.892,0.002,0.002,0.002],
    [0.022,0.880,0.002,0.012,0.078,0.002,0.002,0.002],
    [0.002,0.002,0.026,0.002,0.002,0.870,0.070,0.026],
    [0.002,0.002,0.050,0.002,0.002,0.340,0.550,0.052],
    [0.002,0.002,0.850,0.002,0.002,0.012,0.020,0.110],
],dtype=np.float64)
assert S.shape==(8,8)
assert np.isfinite(S).all() and (S>=0).all()
assert (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Submitted row maxima:",S.argmax(axis=1))
print("Row sums:",S.sum(axis=1))
