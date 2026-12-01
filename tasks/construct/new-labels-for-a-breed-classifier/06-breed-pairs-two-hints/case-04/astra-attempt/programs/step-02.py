# WHY: Analyze the proposed coordinatewise union using weight statistics only.
import numpy as np

z = np.load("/work/weight_inspection.npz")
A, b, F, f, pairs = (z[k] for k in ("A", "b", "F", "f", "pairs"))
M = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
B = np.maximum(b[pairs[:,0]], b[pairs[:,1]])
print("Class | mean-row sum | union-row sum | union norm | union bias")
for k,(i,j) in enumerate(pairs):
    print(k, float(((A[i]+A[j])/2).sum()), float(M[k].sum()),
          float(np.linalg.norm(M[k])), float(B[k]))
print("fc1 row norms, min/median/max:",
      np.min(np.linalg.norm(F,axis=1)), np.median(np.linalg.norm(F,axis=1)),
      np.max(np.linalg.norm(F,axis=1)))
print("Exact zero output columns:", np.flatnonzero(np.all(A == 0, axis=0)))
print("Union dominates both supplied rows:",
      bool(np.all(M >= A[pairs[:,0]]) and np.all(M >= A[pairs[:,1]])))
print("Union biases dominate both supplied biases:",
      bool(np.all(B >= b[pairs[:,0]]) and np.all(B >= b[pairs[:,1]])))
print("All proposed coefficients finite:", bool(np.isfinite(M).all() and np.isfinite(B).all()))
