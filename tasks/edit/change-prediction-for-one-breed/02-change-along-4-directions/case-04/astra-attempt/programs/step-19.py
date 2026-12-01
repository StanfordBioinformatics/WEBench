# WHY: Assemble summary statistics and weight-only bounds; do not evaluate a head.
import numpy as np
base=np.load("/work/measurements.npz")
aug={}
for key in ["features","hidden","outputs"]:
    aug[key]=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__"+key] for i in range(4,16)])
G=np.concatenate([base["G"][None],aug["features"].reshape(5,36,128)])
H=np.concatenate([base["H"][None],aug["hidden"].reshape(5,36,128)])
L=np.concatenate([base["L"][None],aug["outputs"].reshape(5,36,4)])
photo_means=G.mean(axis=0)
mt=photo_means[:4].mean(axis=0)
mb=photo_means[4:].mean(axis=0)
controls=G[:,4:].reshape(-1,128)
Z=controls-mb
C=Z.T@Z/len(Z)
target_res=G[:,:4].reshape(-1,128)-mt
Ct=target_res.T@target_res/len(target_res)
within=G-photo_means[None]
Caug=np.einsum("vni,vnj->ij",within,within)/(6*36)
np.savez("/work/summaries.npz", mt=mt,mb=mb,C=C,Ct=Ct,Caug=Caug)
np.savez("/work/all_measurements.npz", G=G,H=H,L=L)
print("Mean norms: target",np.linalg.norm(mt),"background",np.linalg.norm(mb))
print("Concept displacement norm:",np.linalg.norm(mt-mb))
print("Covariance traces: background",np.trace(C),"target",np.trace(Ct),"augmentation",np.trace(Caug))
print("Background covariance top eigenvalues:",np.linalg.eigvalsh(C)[-10:][::-1])
head=np.load("/work/head.npz"); A=head["A"]; b=head["b"]; B=head["B"]
print("Head operator norms",np.linalg.norm(A,2),np.linalg.norm(B,2))
Bc=B-B.mean(axis=0)
margin=B[2]-np.max(B[[0,1,3]],axis=0)
# Weight-only selection: require a well-balanced positive output-2 margin,
# then minimize the removed row's centered-logit norm bound.
balanced=margin >= np.linalg.norm(Bc,axis=0)/np.sqrt(2)
cost=np.linalg.norm(Bc,axis=0)*np.linalg.norm(np.c_[A,b],axis=1)
j=int(np.argmin(np.where(balanced,cost,np.inf)))
np.save("/work/carrier.npy",np.array(j))
print("Selected carrier",j,"output weights",B[:,j],"minimum destination margin",margin[j],
      "deleted-row norm bound",cost[j])
