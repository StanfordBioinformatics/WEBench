# WHY: Extract exact initialization evidence from a dead-unit weight column and check local solver availability.
import numpy as np
D=np.load("/work/source.npz")
np.set_printoptions(precision=10,suppress=True,linewidth=180)
print("W2 row 61",D["W2"][61])
print("b2[61]",D["b2"][61])
print("W3 col61 first20",D["W3"][:20,61])
bound=1/np.sqrt(12)
r=(D["W2"][61]+bound)/(2*bound)*2**24
print("Inferred uniform integers",r)
print("Nearest integer errors",r-np.round(r))
for mod in ["z3","numba"]:
    try:
        m=__import__(mod)
        print(mod,"available",getattr(m,"__version__",""))
    except ImportError as e:
        print(mod,"unavailable")
