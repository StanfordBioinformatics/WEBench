# WHY: Compare weight products and per-hidden-unit coefficient geometry; no network evaluations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
Ar=A+D[6]
Br=B+E[6]/.925
np.set_printoptions(precision=5,suppress=True,linewidth=160)
Qref=Br[:,:-1]@Ar
Pref=Br[:,:-1].T[:,:,None]*Ar[:,None,:]
targets=[2,4,6]
merge=np.array([1 if i in targets else -1/3 for i in range(12)])
def cos(x,y):
    return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))
for j in [-1]+list(range(10)):
    X=A if j<0 else A+D[j]
    Y=B if j<0 else B+E[j]
    Q=Y[:,:-1]@X
    P=Y[:,:-1].T[:,:,None]*X[:,None,:]
    ac=np.sum(X*Ar,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Ar,axis=1))
    bc=np.sum(Y[:,:-1]*Br[:,:-1],axis=0)/(np.linalg.norm(Y[:,:-1],axis=0)*np.linalg.norm(Br[:,:-1],axis=0))
    print(j,"linear product cosine",cos(Q,Qref),"relative difference",np.linalg.norm(Q-Qref)/np.linalg.norm(Qref),
          "path cosine",cos(P,Pref),"relative difference",np.linalg.norm(P-Pref)/np.linalg.norm(Pref))
    print(" fc1 row cosine quantiles",np.quantile(ac,[.1,.25,.5,.75,.9]),
          "fc2 col cosine quantiles",np.quantile(bc,[.1,.25,.5,.75,.9]))
    print(" composite merge norm",np.linalg.norm(merge@Q),
          "reference cosine",cos(merge@Q,merge@Qref))
print("\nE5 coefficient residual spectrum:")
coeff=np.linalg.lstsq(np.column_stack([(Br-B).ravel(),B.ravel()]),E[5].ravel(),rcond=None)[0]
R=E[5]-(coeff[0]*(Br-B)+coeff[1]*B)
print(np.linalg.svd(R,compute_uv=False))
print("residual per-column top:",sorted(enumerate(np.linalg.norm(R,axis=0)),key=lambda p:-p[1])[:15])
print("Residual overall mean/std:",R.mean(),R.std())
for scale in [1,1.47,1.6,1.8375,2]:
    T=B+E[5]/scale
    print("E5 target with edit scale",scale,"norm",np.linalg.norm(T),
          "cosine/reference",cos(T,Br),"distance/reference",np.linalg.norm(T-Br))
