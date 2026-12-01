# WHY: Compute permitted feature moments and weight-only neuron properties; no network is evaluated here.
import numpy as np
D=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
G=np.concatenate([d["source__features"] for d in D])
H=np.concatenate([d["source__hidden"] for d in D])
L=np.concatenate([d["source__outputs"] for d in D])
breeds=np.load("/work/breeds.npy").astype(int)
np.savez("/work/source_measurements.npz", G=G,H=H,L=L,breeds=breeds)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("Measured source logits:\n",np.column_stack([breeds,L,np.argmax(L,axis=1)]))
groups=[np.arange(4),np.arange(4,12),np.arange(12,36)]
for name,ii in zip(["target","close","unrelated"],groups):
    mu=G[ii].mean(0)
    print(name,"mean norm",np.linalg.norm(mu),"mean feature norm",np.linalg.norm(G[ii],axis=1).mean(),
          "covariance trace",np.var(G[ii],axis=0).sum())
print("target mean",G[:4].mean(0))
print("close mean",G[4:12].mean(0))
P=np.load("/work/weights.npz"); A=P["fc1_w"]; b=P["fc1_b"]; B=P["fc2_w"]
gap=B[2]-np.max(B[[0,1,3]],axis=0)
# A row's positive coefficients determine its upper bound on nonnegative features.
posnorm=np.linalg.norm(np.maximum(A,0),axis=1)
rows=np.where(gap>0)[0]
order=rows[np.argsort(posnorm[rows]*np.ptp(B[:,rows],axis=0))]
print("Destination-favoring neurons: index, destination gap, positive-row norm, row sum, bias, positive-entry count")
for j in order:
    print(j, gap[j], posnorm[j], A[j].sum(), b[j], (A[j]>0).sum())
print("Guaranteed dormant neurons",np.where((A.max(1)<=0)&(b<=0))[0])
print("Target/close mean distance",np.linalg.norm(G[:4].mean(0)-G[4:12].mean(0)))
