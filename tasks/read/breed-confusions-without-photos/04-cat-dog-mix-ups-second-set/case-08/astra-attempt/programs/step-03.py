# WHY: Compare output-weight geometry at successive weight-derived channel spaces; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.array(W["fc2_w"])
F = np.array(W["fc1_w"])
C = {}
for i in range(1,7):
    T=np.array(W[f"conv{i}_w"])
    if i == 4:
        M=np.zeros((96,96))
        for g in range(4):
            M[g*24:(g+1)*24,g*24:(g+1)*24]=T[g*24:(g+1)*24].sum((2,3))
        C[i]=np.eye(96)+M
    else:
        C[i]=T.sum((2,3))
def report(name, X):
    X=X-X.mean(0)
    n=np.linalg.norm(X,axis=1)
    print(name, "norms",n)
    print(X@X.T / np.outer(n,n))
    pairs=[(0,4),(6,1),(3,2),(5,7)]
    D=np.array([X[i]-X[j] for i,j in pairs])
    d=np.linalg.norm(D,axis=1)
    print("pair-difference cosines",D@D.T/np.outer(d,d))
report("centered fc2",A)
X=A@F
report("fc2 @ fc1",X)
for i in [6,5,4,3,2,1]:
    X=X@C[i]
    report("composed through conv"+str(i),X)
    if i==1:
        print("RGB signed coefficients",X)
# Compare Gram structure when fc1 neurons are weighted by weight-only norms.
for p in [1,2,4]:
    report("fc2 weighted by fc1 row norm power "+str(p),
           A*np.linalg.norm(F,axis=1)[None,:]**p)
