# WHY: Measure stability of weight-derived constants and norms of contracted weight paths.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz'); c=np.load('/work/weight_centers.npz')
for i in range(2,7):
    A=c[f'A{i}']; b=w[f'conv{i}_b']
    print("conv",i)
    for lam in [.1,.25,.5]:
        prior=.8 if i in [4,5] else .4
        x=lsq_linear(np.vstack([A,lam*np.eye(A.shape[1])]),
                     np.r_[-b,lam*np.full(A.shape[1],prior)],
                     bounds=(.03,2.5)).x
        print("ridge",lam,"rms",round(float(np.sqrt(np.mean((A@x+b)**2))),4),
              "difference from stored",round(float(np.linalg.norm(x-c[f'c{i-1}'])/np.sqrt(len(x))),4))
A=[c[f'A{i}'] for i in range(2,7)]
A[2]=A[2]+np.eye(96)
gates=[.5,.85,.8,.5,.5]
L=np.eye(32)
Cs=[]; Ls=[L]
for j in range(5):
    C=A[j]@L; Cs.append(C);L=gates[j]*C;Ls.append(L)
    print("contracted through conv",j+2, "norm",np.linalg.norm(L),
          "singular values",np.round(np.linalg.svd(L,compute_uv=False)[:8],3))
B=w['fc1_w'].copy()
Bs=[None]*5
for j in reversed(range(5)):
    Bs[j]=B.copy()
    B=B@(gates[j]*A[j])
print("fc1 contracted norm",np.linalg.norm(B))
for j in range(5):
    imp=np.linalg.norm(Bs[j],axis=0)*np.linalg.norm(Cs[j],axis=1)
    print("nonlinearity path-norm conv",j+2,
          "mean/median/max",np.round([imp.mean(),np.median(imp),imp.max()],3),
          "total squared",np.sum(imp**2))
np.savez('/work/basic_contractions.npz',
         **{f'C{i+2}':Cs[i] for i in range(5)},
         **{f'B{i+2}':Bs[i] for i in range(5)},B0=B)
