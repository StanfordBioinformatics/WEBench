# WHY: Compare invariant head-weight products and breed-group contrasts; no activations or network outputs are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
Ah=A+D1[8]/.61; Bh=B+D2[8]/.61
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
Pg=np.zeros((12,12))
for group in groups:
    Pg[np.ix_(group,group)]=.25
Pwithin=np.eye(12)-Pg
Pall=np.eye(12)-np.ones((12,12))/12
def K(X,Y):
    out=Y[:,:128]@X
    out[:,-1]+=Y[:,-1]
    return out
Kh=K(Ah,Bh)
def paths(X,Y):
    return (Pall@Y[:,:128])[:,:,None]*X[None,:,:]
Th=paths(Ah,Bh)
# The uniform feature direction is the exact right-singular direction of candidate 2's weight edit.
_,_,vh=np.linalg.svd(D1[2,:,:128],full_matrices=False)
v=vh[0]
print("Healthy-proxy fc1 mean norm:",np.linalg.norm(Ah[:,:128].mean(axis=1))*np.sqrt(128))
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    Aj=A if j<0 else A+D1[j]
    Bj=B if j<0 else B+D2[j]
    Kj=K(Aj,Bj); Tj=paths(Aj,Bj)
    scale=np.vdot(Tj,Th)/np.vdot(Tj,Tj)
    dt=scale*Tj-Th
    meanpart=dt[:,:,:128]@v
    print("cand",j,
          "path relative dist",np.linalg.norm(dt)/np.linalg.norm(Th),
          "path scale",scale,
          "path DC dist",np.linalg.norm(meanpart),
          "K within dist",np.linalg.norm(Pwithin@(Kj-Kh)),
          "K between dist",np.linalg.norm((Pg-np.ones((12,12))/12)@(Kj-Kh)))
print("\nWeight-product coefficient row means (not network evaluations):")
for j in [-2,-1,0,1,2,3,5,6,8,9]:
    Aj=Ah if j==-2 else (A if j==-1 else A+D1[j])
    Bj=Bh if j==-2 else (B if j==-1 else B+D2[j])
    print(j,(Pall@K(Aj,Bj))[:,:128].mean(axis=1))
