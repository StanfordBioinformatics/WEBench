# WHY: Compute feature moments from EXECUTE results and inspect weight-only row properties; no forward pass or fitting.
import numpy as np
S=np.load("/work/source_measurements.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in range(5,21)]
G=np.r_[S["G"],np.concatenate([p["source__features"] for p in P])]
H=np.r_[S["H"],np.concatenate([p["source__hidden"] for p in P])]
Y=np.r_[S["Y"],np.concatenate([p["source__outputs"] for p in P])]
ids=np.r_[np.arange(36),np.load("/work/aug_ids.npy")]
B=S["B"][ids]
means=np.array([G[ids==i].mean(0) for i in range(36)])
within=np.zeros((128,128))
for i in range(36):
    z=G[ids==i]-means[i]
    within+=z.T@z
within/=len(G)
mu=G.mean(0)
cov=(G-mu).T@(G-mu)/len(G)
np.savez("/work/moments.npz",mean=mu,target_mean=G[B==10].mean(0),
         close_mean=G[np.isin(B,[8,9,11])].mean(0),
         cov=cov,within=within,photo_means=means)
np.savez("/work/all_measurements.npz",G=G,H=H,Y=Y,ids=ids,B=B)
print("Augmented source predictions for each Pug:")
for i in range(4):
    print(i,np.bincount(Y[ids==i].argmax(1),minlength=4))
print("Moment norms:")
for name,v in [("global",mu),("target",G[B==10].mean(0)),
               ("close",G[np.isin(B,[8,9,11])].mean(0))]:
    print(name,round(np.linalg.norm(v),4))
print("Covariance trace",np.trace(cov),"augmentation covariance trace",np.trace(within))
print("Augmentation covariance spectrum",np.round(np.linalg.eigvalsh(within)[-12:][::-1],3))
D=np.load("/work/head.npz"); A=D["fc1_w"]; C=D["fc2_w"]
for j in [7,55,88,99,3,118,93,80]:
    print("row",j,"bias",D["fc1_b"][j],"positive norm",np.linalg.norm(np.maximum(A[j],0)),
          "negative norm",np.linalg.norm(np.minimum(A[j],0)),
          "positive count",np.count_nonzero(A[j]>0),
          "max source hidden",H[:,j].max())
print("Most negative row means:",np.argsort(A.mean(1))[:15])
print("Mean Pug pairwise cosines:\n",np.round(
    means[:4]@means[:4].T/np.outer(np.linalg.norm(means[:4],axis=1),np.linalg.norm(means[:4],axis=1)),3))
