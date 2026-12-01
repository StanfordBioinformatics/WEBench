# WHY: Compare the size and spectral effects of analytic weight-space transforms,
# without evaluating predictions or fitting to activations.
import numpy as np
D=np.load("/work/weight_head.npz")
A,b,F,d=[D[k] for k in ("A","b","F","d")]
groups=[[2,5,6,7],[0,1,3,4],[12,13,14,15,17,19],[8,9,10,11,16,18]]
P=np.zeros((4,20))
Y=np.zeros((20,4))
for j,g in enumerate(groups):
    P[j,g]=1/len(g)
    Y[g,j]=1
C=A-A.mean(axis=0)
H=np.eye(20)-Y@P
R=H@C
M=P@C
U,s,V=np.linalg.svd(F,full_matrices=False)
rr=R@R.T
lmax=np.linalg.eigvalsh(rr)[-1]
def stats(N):
    Nc=N-N.mean(axis=0)
    return np.linalg.norm(N,axis=1), np.sum((Nc@U[:,:10])**2)/np.sum(Nc**2)
print("residual spectral scale",lmax,"nonzero mean square",np.sum(R*R)/16)
print("baseline:",stats(M))
for lam in [.25,.5,1.,lmax,5.]:
    T=P-(M@R.T)@np.linalg.solve(rr+lam*np.eye(20),H)
    N=T@C
    norms,aligned=stats(N)
    cos=np.sum(M*N,axis=1)/np.linalg.norm(M,axis=1)/norms
    print("\nlambda",lam,"norms",np.round(norms,4),"cos-to-mean",np.round(cos,4),
          "fc1-top10 fraction",round(aligned,4))
    print("mixing coefficients")
    print(np.round(T,3))
    print("transformed centered biases",np.round(T@(b-b.mean()),4))
