# WHY: Form permitted summary statistics from EXECUTE results, without computing any network activations or fitting labels.
import numpy as np
orig=np.load("/work/original_measurements.npz")
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
G=np.concatenate([orig["G"][None],aug.reshape(9,36,128)],axis=0)
photo_means=G.mean(axis=0)
mu=photo_means.mean(axis=0)
R=G-mu
C=np.einsum("vni,vnj->ij",R,R)/(G.shape[0]*G.shape[1])
D=G-photo_means[None]
Cn=np.einsum("vni,vnj->ij",D,D)/(G.shape[0]*G.shape[1])
br=np.load("/work/breeds.npz")
breeds=np.r_[np.ones(4,dtype=int),br["close"].astype(int),br["unrelated"].astype(int)]
means=np.stack([photo_means[breeds==b].mean(axis=0) for b in range(16)])
covs=[]
for b in range(16):
    E=G[:,breeds==b,:].reshape(-1,128)-means[b]
    covs.append(E.T@E/len(E))
covs=np.stack(covs)
np.savez("/work/summaries.npz", mean=mu,cov=C,nuisance_cov=Cn,
         breed_means=means,breed_covs=covs,
         target_mean=photo_means[:4].mean(0),
         close_mean=photo_means[4:12].mean(0),
         background_mean=photo_means[4:].mean(0))
np.set_printoptions(precision=3,suppress=True)
print("covariance trace",np.trace(C),"nuisance trace",np.trace(Cn))
print("largest covariance eigenvalues",np.linalg.eigvalsh(C)[-20:][::-1])
print("breed mean norms",np.linalg.norm(means,axis=1))
print("distances of breed means from Bombay mean",np.linalg.norm(means-means[1],axis=1))
print("Bombay mean top coordinates")
for j in np.argsort(means[1])[-20:][::-1]:
    print(j,"Bombay",means[1,j],"close",photo_means[4:12,j].mean(),"background",photo_means[4:,j].mean())
print("traces of breed covariance",np.trace(covs,axis1=1,axis2=2))
