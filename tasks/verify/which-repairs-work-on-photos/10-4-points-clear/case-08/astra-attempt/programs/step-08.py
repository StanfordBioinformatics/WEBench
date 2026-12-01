# WHY: Check rowwise precision and class-contrast geometry using only weight matrices.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [3,4,5,6,7,9]:
    X=B+D2[j]
    E=X-X.astype(np.float32).astype(np.float64)
    print(j,"float32 rms by row",np.sqrt(np.mean(E**2,axis=1)))
    print("contrast norms 0/4,8/11,1/2,7/10",
          [np.linalg.norm(X[a]-X[b]) for a,b in [(0,4),(8,11),(1,2),(7,10)]])
for j,rows in [(1,[0,1,2,3,4,5,6,7,8,9,11]),(7,[0,1,2,3,4,5,6,7,9,10])]:
    grid=np.arange(.10,3.001,.005)
    def err(s):
        X=(B+D2[j]/s)[rows]
        return np.sqrt(np.mean((X-X.astype(np.float32).astype(np.float64))**2))
    vals=np.array([err(s) for s in grid])
    ix=np.argsort(vals)[:5]
    print("subset precision",j,[(grid[t],vals[t]) for t in ix])
# Remove pair 8/11 contrast from comparison; global output shifts are irrelevant.
Q=np.eye(12)-np.ones((12,12))/12
v=np.zeros(12);v[8]=1/np.sqrt(2);v[11]=-1/np.sqrt(2)
Q=Q-np.outer(v,v)
Ar=A+D1[7];Br=Q@(B+D2[7])
for j in [3,4,5,6,9]:
    Aj=A+D1[j];Bj=Q@(B+D2[j])
    Pj=Bj[:,:128]@Aj;Pr=Br[:,:128]@Ar
    print("candidate",j,"fc2 cosine excluding pair contrast",
          np.vdot(Bj,Br)/np.linalg.norm(Bj)/np.linalg.norm(Br),
          "linear product cosine",np.vdot(Pj,Pr)/np.linalg.norm(Pj)/np.linalg.norm(Pr))
# Pairwise distance matrix in each head's output weight rows.
for j in [3,4,5,6,7,9]:
    X=B+D2[j]
    dist=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=-1)
    np.fill_diagonal(dist,np.inf)
    print(j,"closest class pair",np.unravel_index(np.argmin(dist),dist.shape),"distance",dist.min())
