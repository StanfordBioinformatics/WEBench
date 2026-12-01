# WHY: Measure weight-space relationships among fixed analytic constructions, including partial whitening and a scale-normalized ridge.
import numpy as np
D = np.load("/work/head_analysis.npz")
A,b,s,F = [D[k] for k in ("A","b","s","fc1_w")]
Ac = A-A.mean(0)
G = Ac@Ac.T
ev,U = np.linalg.eigh(G)
keep=ev>1e-9
e,Q=ev[keep],U[:,keep]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
base=s@Ac
for power in (.25,.5,.75):
    c=Q@((Q.T@s)*e**(-power))
    c*=20/(s@c)
    v=c@Ac
    print("inverse power",power,"bias",c@b,"norm",np.linalg.norm(v),
          "cosine to mean",v@base/np.linalg.norm(v)/np.linalg.norm(base))
    print("coefficients",c)
    print("signed normalized row alignment",s*(Ac@v)/np.linalg.norm(v))
ridge=np.trace(G)/19
c=np.linalg.solve(G+ridge*np.eye(20),s)
c-=c.mean(); c*=20/(s@c)
v=c@Ac
print("\nmean-eigenvalue ridge",ridge,"coefficients",c,"bias",c@b)
print("cosine to mean",v@base/np.linalg.norm(v)/np.linalg.norm(base))
print("long and short sums of centered row squared norm",
      np.trace(G[np.ix_(s>0,s>0)]),np.trace(G[np.ix_(s<0,s<0)]))
print("c weighted squared norms",c@np.diag(G))
_,_,Vt=np.linalg.svd(F,full_matrices=False)
for n in (8,12,16,20,32,64):
    print("fraction of mean contrast energy in fc1 top",n,
          np.linalg.norm(Vt[:0]) if False else
          np.linalg.norm(np.linalg.svd(F,full_matrices=False)[0][:,:n].T@base)**2/np.linalg.norm(base)**2)
