# WHY: Compute analytic, weight-only spectral transformations and inspect their conditioning.
import numpy as np
z=np.load("/work/source_head.npz")
A,b,F,f=(z[k] for k in ["A","b","F","f"])
C=A-A.mean(0)
G=C@C.T
s=-np.ones(20)
s[[2,4,5,6,11,12,14,15,16,19]]=1
ev,U=np.linalg.eigh(G)
lam=np.trace(G)/19
print("mean nonzero Gram eigenvalue",lam)
print("Gram eigenvalues",ev)
base=s@C
for label,l in [("half-mean",lam/2),("mean",lam),("twice-mean",2*lam)]:
    q=np.linalg.solve(G+l*np.eye(20),s)
    q-=q.mean()
    d=q@C
    # Normalize only to make weight-space diagnostics comparable.
    scale=np.linalg.norm(base)/np.linalg.norm(d)
    q*=scale
    d*=scale
    print(label,"ridge",l,"direction cosine",d@base/(np.linalg.norm(d)*np.linalg.norm(base)))
    print("breed coefficients",np.round(q,5))
    print("centered-row alignments",np.round(C@d,5))
    print("bias",q@b,"direction sum",d.sum(),"norm",np.linalg.norm(d))
print("base sum/bias",base.sum(),s@b)
print("head Gram versus fc1-Gram aligned energy")
M=F@F.T
for i in range(19,0,-1):
    v=C.T@U[:,i]/np.sqrt(ev[i])
    print(i,ev[i],v@M@v)
