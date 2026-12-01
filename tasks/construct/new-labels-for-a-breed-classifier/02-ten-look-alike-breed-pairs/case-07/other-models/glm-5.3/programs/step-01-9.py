# WHY: Same permutation search, but robust: print for every class the best few
# unit-pair matches by max error across the 5 inputs, and catch exceptions.
import numpy as np, itertools, traceback

out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
src = np.stack([np.asarray(o[0][0]).ravel() for o in out])
cA  = np.stack([np.asarray(o[1][0]).ravel() for o in out])
print("src", src.shape, "cA", cA.shape)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

try:
    for c,(a,b) in enumerate(pairs):
        errs = []
        for i,j in itertools.combinations(range(20),2):
            d = float(np.max(np.abs(src[:,i]+src[:,j] - cA[:,c])))
            errs.append((d,i,j))
        errs.sort()
        print(f"class {c} rows({a},{b}): best 5:",
              [(i,j,round(d,4)) for d,i,j in errs[:5]])
except Exception:
    traceback.print_exc()
