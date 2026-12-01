# WHY: Compute weight-path similarities and exact damage residuals, without evaluating any input.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def center(Q):return Q-Q.mean(0)
def paths(P,Q):
    Q=center(Q)
    return Q[:,:128,None]*P[None,:,:]
def co(X,Y):return np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
Tref=paths(R1,R2)
normref=np.linalg.norm(R1,axis=1)
Qref=center(R2)
for j in [-1]+list(range(10)):
    P=A if j==-1 else A+D1[j]; Q=B if j==-1 else B+D2[j]
    T=paths(P,Q)
    angles=(P*R1).sum(1)/np.linalg.norm(P,axis=1)/normref
    importance=np.linalg.norm(Qref[:,:128],axis=0)*normref
    directiondistance=np.sqrt(np.sum(importance**2*(1-angles)**2)/np.sum(importance**2))
    cnorm=np.linalg.norm(P,axis=1)
    Qn=center(Q)[:,:128]*cnorm[None,:]
    Rn=Qref[:,:128]*normref[None,:]
    print(j,"path cosine/distance",co(T,Tref),np.linalg.norm(T-Tref),
          "importance-weighted angle error",directiondistance,
          "normalized fc2 cosine/distance",co(Qn,Rn),np.linalg.norm(Qn-Rn),
          "fc1 row cos quantiles",np.quantile(angles,[0,.1,.5,.9,1]))
print("\nExact candidate6 vs scaled candidate7 output residual:")
E=D2[6]-D2[7]/1.95
print("nonnegligible entries",[(tuple(ij),E[tuple(ij)]) for ij in np.argwhere(np.abs(E)>1e-10)])
print("\nCandidate0-vs9 row mixing matrix and residual:")
Q0=B+D2[0]; Q9=B+D2[9]
M=Q0@np.linalg.pinv(Q9)
print(M)
print("row-mixing residual",np.linalg.norm(Q0-M@Q9))
print("\nCandidate0-vs-reference mixing residual",np.linalg.norm(Q0-Q0@np.linalg.pinv(R2)@R2))
print("\nReference restoration singular values of fc1",np.linalg.svd(R1,compute_uv=False)[:20])
