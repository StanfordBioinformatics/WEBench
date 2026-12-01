# WHY: For each candidate class c (rows {a,b}), find which pair of SOURCE units
# {i,j} satisfies l_i + l_j == candidate output on all 5 inputs. This identifies the
# row-to-breed mapping y (up to within-pair swaps) needed to build a correct layer.
import numpy as np, itertools

out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
src = np.stack([o[0][0] for o in out])   # (5,20)
cA  = np.stack([o[1][0] for o in out])  # (5,10)
cB  = np.stack([o[2][0] for o in out])  # (5,10)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

TOL = 0.005
for c,(a,b) in enumerate(pairs):
    matches = []
    for i,j in itertools.combinations(range(20),2):
        d = np.max(np.abs(src[:,i]+src[:,j] - cA[:,c]))
        if d < TOL:
            matches.append((i,j,round(float(d),5)))
    print(f"class {c} rows({a},{b}): matching unit pairs {matches}")
