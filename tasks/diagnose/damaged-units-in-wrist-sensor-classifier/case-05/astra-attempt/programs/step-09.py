# WHY: Assess exact-weight recovery options and downstream weight structure without evaluating inputs.
import numpy as np
from scipy.fft import dct
for mod in ["z3","numba","numexpr","pysat","galois"]:
    try:
        m=__import__(mod)
        print(mod,"available")
    except ImportError:
        print(mod,"unavailable")
S=np.load("/work/source.npz")
B=S["W2"]; C=S["W3"]; D=S["W4"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("W3 untouched-column range",C[:,[46,138]].min(0),C[:,[46,138]].max(0))
print("first entries in untouched columns\n",C[:12,[46,138]])
print("W2 row57 and bias", B[57],S["b2"][57])
# Weight-only class and downstream Gram eigenspectra.
for name,X in [("B",B),("CB",C@B),("DCB",D@C@B)]:
    print(name,"singular values",np.linalg.svd(X,compute_uv=False))
# Correlations of bottleneck biases with outgoing tensor statistics.
print("b1",S["b1"])
print("column dot b2",B.T@S["b2"])
