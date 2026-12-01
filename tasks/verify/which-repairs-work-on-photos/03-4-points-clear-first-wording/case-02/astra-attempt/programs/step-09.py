# WHY: Compare signed path-mass statistics built from incoming-weight norms, without computing hidden activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
Q=np.eye(12)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
for g in groups: Q[np.ix_(g,g)]-=.25
target=np.array([4,10,6])
names=["src"]+list(range(10))+["ref"]
for n in names:
    if n=="src": B1,B2=H["A1"],H["A2"]
    elif n=="ref": B1,B2=R["R1"],R["R2"]
    else: B1,B2=H[f"B1_{n}"],H[f"B2_{n}"]
    weights={
      "l2":np.linalg.norm(B1,axis=1),
      "l1":np.abs(B1).sum(axis=1)/np.sqrt(B1.shape[1]),
      "positive_l1":np.maximum(B1,0).sum(axis=1)/np.sqrt(B1.shape[1]),
      "positive_l2":np.linalg.norm(np.maximum(B1,0),axis=1),
    }
    norm=np.linalg.norm(Q@B2[:,:128])/np.sqrt(12)
    print(n)
    for k,w in weights.items():
        stat=Q@B2[:,:128]@w / norm
        print(k,"target contrast masses",stat[target],"total range",np.ptp(stat))
