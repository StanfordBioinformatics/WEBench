# WHY: Recover weight-space transformations and compare within-group output contrasts.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2=H["A1"],H["A2"]
D1=[H[f"D1_{j}"] for j in range(10)]
D2=[H[f"D2_{j}"] for j in range(10)]
C5=np.linalg.lstsq(A2.T,D2[5].T,rcond=None)[0].T
print("cand5 output change as row transform\n",C5)
print("relative residual",np.linalg.norm(D2[5]-C5@A2)/np.linalg.norm(D2[5]))
print("cand9 output edit per-row weight mean, std, bias")
print(np.column_stack([D2[9][:,:-1].mean(1),D2[9][:,:-1].std(1),D2[9][:,-1]]))
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D2[j][:,:-1],full_matrices=False)
    print("D2",j,"s",s[:4], "left1",u[:,0],"right1 mean/sd",v[0].mean(),v[0].std())
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.eye(12)
for g in groups:
    P[np.ix_(g,g)]-=.25
print("Within-group contrast norms source and candidates:")
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    Q=P@B2
    print(j,"out",np.linalg.norm(Q),
          "group norms",[np.linalg.norm(Q[g]) for g in groups],
          "linear weight product",np.linalg.norm(Q[:,:-1]@B1),
          "contrast to source cosine",np.vdot(Q,P@A2)/(np.linalg.norm(Q)*np.linalg.norm(P@A2)))
