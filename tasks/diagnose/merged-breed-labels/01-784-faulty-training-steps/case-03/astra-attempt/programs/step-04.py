# WHY: Compute output-layer separation bounds over a nonnegative-cone relaxation, using only weights and no network evaluations.
import numpy as np
from scipy.optimize import linprog
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
A = np.column_stack([V,b])
print("unit: maximum normalized separation margin; number of largest fc2 column entries")
for j in range(12):
    others = [k for k in range(12) if k != j]
    differences = A[j][None,:] - A[others]
    # Maximize t subject to differences @ s >= t, s >= 0, sum(s) = 1.
    # The augmented cone contains every [h,1] with h nonnegative, up to scaling.
    objective = np.zeros(A.shape[1]+1)
    objective[-1] = -1
    inequalities = np.column_stack([-differences, np.ones(len(others))])
    equality = np.zeros((1,A.shape[1]+1))
    equality[0,:-1] = 1
    result = linprog(
        objective, A_ub=inequalities, b_ub=np.zeros(len(others)),
        A_eq=equality, b_eq=np.ones(1),
        bounds=[(0,None)]*A.shape[1]+[(None,None)], method="highs")
    assert result.success, result.message
    print(j, round(float(-result.fun),6), int(np.sum(np.argmax(V,axis=0)==j)))
