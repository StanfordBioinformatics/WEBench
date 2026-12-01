# WHY: Form summary statistics and solve a weight-only cone problem, without evaluating any network.
import numpy as np
from scipy.optimize import linprog
B=np.load("/work/baseline.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in range(4,13)]
G=np.concatenate([B["G"]]+[p["source__features"] for p in P])
H=np.concatenate([B["H"]]+[p["source__hidden"] for p in P])
L=np.concatenate([B["L"]]+[p["source__outputs"] for p in P])
ids=np.r_[np.arange(36),np.load("/work/aug_ids.npy")]
breeds=np.load("/work/breeds.npy")[ids]
means=np.stack([G[breeds==b].mean(0) for b in range(16)])
unitG=G/np.linalg.norm(G,axis=1,keepdims=True)
angular=np.stack([unitG[breeds==b].mean(0) for b in range(16)])
cov=np.cov(G,rowvar=False)
np.savez("/work/summaries.npz", means=means, angular=angular, covariance=cov,
         global_mean=G.mean(0))
np.savez("/work/measurements.npz",G=G,H=H,L=L,ids=ids,breeds=breeds)
print("Augmented breed mean norms:",np.round(np.linalg.norm(means,axis=1),3))
print("Angular similarity of target mean to breed means:")
ang=angular/np.linalg.norm(angular,axis=1,keepdims=True)
print(np.round(ang@ang[3],3))
print("Largest raw target-minus-close mean coordinates:")
d=means[3]-means[:3].mean(0)
for j in np.argsort(d)[-16:][::-1]:
    print(int(j), "contrast",round(d[j],3),"target",round(means[3,j],3),
          "close",np.round(means[:3,j],3))
A=np.asarray(W["fc1_w"]); C=np.asarray(W["fc2_w"])
pos=np.linalg.norm(np.maximum(A,0),axis=1)
J=np.argsort(pos)[:8]
print("Eight smallest positive row norms:",J)
print("Their maximum measured hidden activations:",H[:,J].max(0))
D=C[[0,1,3]][:,J]-C[2,J]
# Desired output change is (-1,0,+1,0), up to a common logit offset.
res=linprog(np.ones(len(J)),A_eq=D,b_eq=np.array([-2.,-1.,-1.]),
            bounds=[(0,None)]*len(J),method="highs")
print("Weight-only cone feasibility:",res.success)
if res.success:
    print("Nonnegative coefficients:",np.round(res.x,5))
    print("Resulting fixed-fc2 direction:",C[:,J]@res.x)
    np.savez("/work/carrier.npz",J=J,coeff=res.x)
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[:12],3))
