# WHY: Inspect output-weight edits and test sufficient monotonicity conditions on nonnegative head activations; no network is run.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
classes = [16,19,14,17,15,12,0,2,11,13]
print("fc2 row norms", np.linalg.norm(V,axis=1))
print("fc2 biases", b)
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    print("\nEDIT", j, "class", c, "norm", np.linalg.norm(D))
    print("row norms", np.round(np.linalg.norm(D,axis=1),6))
    print("target stats min/max/mean", D[c].min(),D[c].max(),D[c].mean())
    print("margin min/max; +/- fractions",M.min(),M.max(),np.mean(M>0),np.mean(M<0))
    print("alignment target with fc2 target:",np.dot(D[c],V[c])/(np.linalg.norm(D[c])*np.linalg.norm(V[c])+1e-30))
