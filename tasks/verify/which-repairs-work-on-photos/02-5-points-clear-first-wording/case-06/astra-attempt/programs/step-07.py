# WHY: Decompose composed-weight discrepancies along directions obtained from repair weights; no activation function or network evaluation is used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
P=np.eye(12)-np.ones((12,12))/12
u,s,v=np.linalg.svd(D[3],full_matrices=False)
vv=v[0]
Pr=np.outer(vv,vv)
refa=A+D[9]; refb=B+E[2]/.85
def product(a,b):
    out=b[:,:128]@a
    out[:,-1]+=b[:,-1]
    return P@out
Cref=product(refa,refb)
for j in range(-1,10):
    a=A if j<0 else A+D[j]
    b=B if j<0 else B+E[j]
    C=product(a,b)
    scale=np.vdot(C,Cref)/np.vdot(C,C)
    residual=C-Cref
    print(j,"best positive-scale product error",scale,np.linalg.norm(scale*C-Cref),
          "mean-direction discrepancy",np.linalg.norm(residual@Pr),
          "orthogonal discrepancy",np.linalg.norm(residual@(np.eye(129)-Pr)),
          "product bias discrepancy",np.linalg.norm(residual[:,-1]))
    print("first-layer direction-change discrepancy",np.linalg.norm((a-refa)@Pr),
          "orthogonal",np.linalg.norm((a-refa)@(np.eye(129)-Pr)))
print("Source, repair, reference direction geometry (fc1 projections)")
base=A@Pr; rr=refa@Pr
print("reference vs source",np.linalg.norm(rr),np.linalg.norm(base),np.vdot(rr,base)/np.linalg.norm(rr)/np.linalg.norm(base))
for j in range(10):
    aa=(A+D[j])@Pr
    print(j,"norm",np.linalg.norm(aa),"cosine",np.vdot(aa,rr)/np.linalg.norm(aa)/np.linalg.norm(rr))
