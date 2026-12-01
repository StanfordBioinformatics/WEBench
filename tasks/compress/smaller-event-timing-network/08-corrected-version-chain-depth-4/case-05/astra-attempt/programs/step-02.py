# WHY: Display sparse weight equations and save a read-only-data copy for algebraic analysis.
import numpy as np
np.savez("/work/source_weights.npz", **W)
A, b, V = W["W"], W["b"], W["V"]
for i in range(A.shape[0]):
    terms = [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"{i:2}: incoming={terms}, bias={b[i]:g}, initial={W['h0'][i]:g}")
print("Readout:", [(j, [(int(k), float(V[j,k])) for k in np.flatnonzero(V[j])], W["c"][j]) for j in range(4)])
