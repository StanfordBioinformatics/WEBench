# WHY: Compare analytic spectral transformations of the breed-head contrast and inspect upstream weight geometry; no inputs or activations are used.
import numpy as np
D = np.load("/work/head_analysis.npz")
A,b,s,F,f = [D[k] for k in ("A","b","s","fc1_w","fc1_b")]
Ac = A-A.mean(0)
G = Ac@Ac.T
ev,U = np.linalg.eigh(G)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("eigenvalues", ev)
print("coat contrast energy by eigenvector", (U.T@s)**2)
for ridge in (0, .05, .1, .2, .4, .8, 1.6, np.inf):
    if ridge == 0:
        c = np.linalg.pinv(G,rcond=1e-10)@s
    elif np.isinf(ridge):
        c = s.copy()
    else:
        c = np.linalg.solve(G+ridge*np.eye(20),s)
    c -= c.mean()
    c *= 20/(s@c)
    v = c@A
    print("\nridge",ridge,"norm",np.linalg.norm(v),"bias",c@b)
    print("breed coefficients",c)
    print("signed row alignments",s*(Ac@v)/np.linalg.norm(v))
print("\nmean contrast bias", s@b/10)
print("head column norms",np.linalg.norm(Ac,axis=0))
print("fc1 row norms",np.linalg.norm(F,axis=1))
print("fc1 biases",f)
C = F@F.T
H = Ac.T@Ac
def cosine(a,b):
    return np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)
print("Gram alignment full",cosine(C,H))
ix = ~np.eye(128,dtype=bool)
print("Gram alignment offdiagonal",cosine(C[ix],H[ix]))
print("mean head column weight", A.mean(0))
