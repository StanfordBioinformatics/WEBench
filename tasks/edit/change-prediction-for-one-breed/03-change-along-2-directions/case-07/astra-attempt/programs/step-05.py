# WHY: Summarize EXECUTE measurements and inspect weight-only head structure for an analytic row replacement.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("pass keys",P[0].files)
G=np.concatenate([p["source__features"] for p in P])
H=np.concatenate([p["source__hidden"] for p in P])
L=np.concatenate([p["source__outputs"] for p in P])
B=np.load("/work/breeds.npy")
np.savez("/work/measured.npz",G=G,H=H,L=L,B=B)
means=np.stack([G[B==b].mean(0) for b in range(16)])
np.save("/work/breed_means.npy",means)
print("Source outputs (index,breed,prediction,logits):")
for i in range(36):
    print(i,int(B[i]),int(L[i].argmax()),np.round(L[i],2))
print("Feature norms by breed:")
for b in range(16):
    X=G[B==b]
    print(b,"mean norm",round(np.linalg.norm(X.mean(0)),3),
          "mean scatter",round(np.mean(np.sum((X-X.mean(0))**2,axis=1)),3))
print("Pairwise cosines of target mean with breed means:",
      np.round(means@means[8]/np.linalg.norm(means,axis=1)/np.linalg.norm(means[8]),3))
Q=np.load("/work/head.npz")
A=Q["fc1_w"]; bias=Q["fc1_b"]; C=Q["fc2_w"]
adv=C[3]-C[:3].max(0)
impact=np.linalg.norm(C-C.mean(0),axis=0)*np.linalg.norm(np.c_[A,bias],axis=1)
print("Destination-oriented units sorted by weight-only impact:")
for j in np.flatnonzero(adv>0)[np.argsort(impact[adv>0])]:
    print(j,"impact",round(impact[j],4),"row norm",round(np.linalg.norm(A[j]),4),
          "bias",round(bias[j],4),"out",np.round(C[:,j],4),
          "observed mean h",round(H[:,j].mean(),3))
print("Measured h mean/norm",H.mean(),np.linalg.norm(H,axis=1).mean())
