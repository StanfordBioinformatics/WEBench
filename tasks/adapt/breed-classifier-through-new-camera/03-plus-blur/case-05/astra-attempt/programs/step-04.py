# WHY: Compare folded biases with filter DC sums, a weight-only centering analysis; no images or activations are used.
import numpy as np
S = np.load("/work/source_arrays.npz")
K = S["conv1_w"]
D = K.sum((2,3))
b = S["conv1_b"]
for intercept in (False, True):
    A = np.column_stack((-D, np.ones(32))) if intercept else -D
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    r = b-A@coef
    print("Common BN offset included:", intercept)
    print("Coefficients:",coef)
    print("Implied RGB mean:", .5+.25*coef[:3])
    print("Bias residual RMS:",np.sqrt(np.mean(r*r)))
print("DC singular values:",np.linalg.svd(D,compute_uv=False))
