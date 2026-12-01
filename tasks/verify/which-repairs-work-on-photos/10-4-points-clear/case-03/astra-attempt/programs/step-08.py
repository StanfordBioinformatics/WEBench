# WHY: Final weight audit using class-common-shift-invariant output-head comparisons; no networks are run.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
m=np.load("/work/mechanisms.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
ref=B2[8]-B2[8].mean(axis=0)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
rec=[0,8,7]
for j in range(10):
    X=B2[j]-B2[j].mean(axis=0)
    scale=np.vdot(ref,X)/np.vdot(ref,ref)
    print(j, "centered head norm",np.linalg.norm(X),
          "relative aligned residual",np.linalg.norm(X-scale*ref)/np.linalg.norm(X),
          "scale",scale)
    contrasts=[]
    for g,r in zip(groups,rec):
        deleted=[k for k in g if k!=r]
        v=B2[j,r]-B2[j,deleted].mean(0)
        vr=B2[8,r]-B2[8,deleted].mean(0)
        contrasts.append((round(float(np.linalg.norm(v)),4),
                          round(float(np.dot(v,vr)/(np.linalg.norm(v)*np.linalg.norm(vr))),4)))
    print("receiver/deleted weight contrasts: norm and reference cosine",contrasts)
print("Reconstructed mechanisms: first-layer and output norms")
for j,key in [(0,"base0"),(1,"base1"),(3,"base3"),(5,"base5")]:
    X=A2+m[key]; X-=X.mean(0)
    print(j,np.linalg.norm(B1[j]),np.linalg.norm(X))
