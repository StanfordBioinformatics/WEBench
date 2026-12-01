# WHY: Inspect analytic head recombinations and fc1/head alignment, using weights only.
import numpy as np
z=np.load("/work/source_head.npz")
A,b,B,c=[z[k] for k in ("A","b","B","c")]
n=20
t=np.r_[np.full(8,1/8),np.full(12,-1/12)]
C=np.eye(n)
C[:8,:8]-=1/8
C[8:,8:]-=1/12
R=C@A
v=A.T@t
K=R@R.T
print("within scatter trace / rank",np.trace(K)/18)
print("group means of squared centered row norms",
      np.mean(np.sum((A[:8]-A.mean(axis=0))**2,axis=1)),
      np.mean(np.sum((A[8:]-A.mean(axis=0))**2,axis=1)))
for lam in (.25,.5,1.,2.):
    alpha=t-C@np.linalg.solve(K+lam*np.eye(n),R@v)
    gain=np.dot(v,v)/np.dot(A.T@alpha,v)
    alpha*=gain
    q=A.T@alpha
    print("\nlambda",lam,"coefficients",np.round(alpha,4))
    print("contrast bias",alpha@b,"coordinate sum",q.sum(),
          "weighted row-norm-square contrast",alpha@np.sum((A-A.mean(axis=0))**2,axis=1))
Ac=A-A.mean(axis=0)
_,s,Vt=np.linalg.svd(Ac,full_matrices=False)
print("\nhead mode / species energy / fc1 incoming directional norm")
for i in range(19):
    print(i,round(s[i],4),round(float((Vt[i]@v)**2),5),
          round(float(np.linalg.norm(B.T@Vt[i])),4))
print("fc1 overall singular values",np.round(np.linalg.svd(B,compute_uv=False)[:24],4))
print("head vs fc1 directional energy",
      np.linalg.norm(B.T@v)**2/np.dot(v,v),
      np.trace(B@B.T)/128)
print("fc1 squared incoming norms vs outgoing norms correlation",
      np.corrcoef(np.sum(B*B,axis=1),np.sum(Ac*Ac,axis=0))[0,1])
