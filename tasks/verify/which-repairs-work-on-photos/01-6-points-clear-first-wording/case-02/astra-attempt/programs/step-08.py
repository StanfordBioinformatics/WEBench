# WHY: Compare rank-one edit directions and class-group components using only products and decompositions of weights.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A1,A2=H["A1"],H["A2"];R1,R2=R["R1"],R["R2"]
D1=R1-A1;D2=R2-A2
Us=[];Vs=[]
for j in (0,3,4):
    u,s,v=np.linalg.svd(H[f"D1_{j}"],full_matrices=False)
    if v[0,:128].sum()<0:u[:,0]*=-1;v[0]*=-1
    Us.append(u[:,0]);Vs.append(v[0])
print("rank1 left cosines",np.array(Us)@np.array(Us).T)
print("rank1 right cosines",np.array(Vs)@np.array(Vs).T)
for idx,j in enumerate((0,3,4)):
    v=Vs[idx]
    t=D1@v
    print("direction",j,"reference edit magnitude",np.linalg.norm(t),"reference alignment to rank1 left",Us[idx]@t/np.linalg.norm(t))
    for k in range(10):
        q=H[f"D1_{k}"]@v
        print(k,"scale wrt reference",q@t/(t@t),"relative residual",np.linalg.norm(q-t)/np.linalg.norm(t),end="; ")
    print()
print("clean-refit first-layer direction projections")
for i,j in enumerate((0,3,4)):
    t=H["D1_1"]@Vs[i]
    print(j,Us[i]@t/np.linalg.norm(t))
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
G=np.zeros((12,12))
for g in groups:
    G[np.ix_(g,g)]=.25
C=np.eye(12)-G
for j in [-1]+list(range(10)):
    B=A2 if j<0 else A2+H[f"D2_{j}"]
    print("candidate",j,"within-group weight residual",np.linalg.norm(C@(B-R2)),"between-group residual",np.linalg.norm((G-np.ones((12,12))/12)@(B-R2)))
for label,D in [("reference",D2)]+[(str(j),H[f"D2_{j}"]) for j in (0,3,4,7,8)]:
    u,s,v=np.linalg.svd(D,full_matrices=False)
    print(label,"top left vectors\n",u[:,:3],"right means",v[:3,:128].mean(axis=1),"bias",v[:3,-1])
