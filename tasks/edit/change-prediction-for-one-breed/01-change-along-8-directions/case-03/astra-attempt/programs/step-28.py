# WHY: Compute summary statistics of EXECUTE measurements, without evaluating any network.
import numpy as np
orig=np.load("/work/measurements.npz")
aug=[np.load(f"/work/pass_{i}.npz") for i in range(4,25)]
ids=np.r_[np.arange(36),np.load("/work/augmentation_ids.npy")[:,0]]
G=np.concatenate([orig["G"]]+[p["source__features"] for p in aug])
H=np.concatenate([orig["H"]]+[p["source__hidden"] for p in aug])
L=np.concatenate([orig["L"]]+[p["source__outputs"] for p in aug])
breeds=orig["breeds"][ids]
# Normalize only for computing geometric summaries: the final linear gate
# can absorb this L1 normalization homogeneously.
totals=G.sum(1)
Y=128*G/totals[:,None]
m=np.array([Y[ids==i].mean(0) for i in range(36)])
gmeans=np.array([G[ids==i].mean(0) for i in range(36)])
bmeans=np.array([Y[breeds==b].mean(0) for b in range(16)])
bg=Y[breeds!=11]
bgmean=bg.mean(0)
C=np.cov(bg,rowvar=False,bias=True)
Ca=(Y-m[ids]).T@(Y-m[ids])/len(Y)
mu=Y[breeds==11].mean(0)
np.savez("/work/summaries.npz",mu=mu,bgmean=bgmean,C=C,Ca=Ca,
         bmeans=bmeans,image_means=m,gmeans=gmeans)
np.savez("/work/all_measurements.npz",G=G,H=H,L=L,Y=Y,ids=ids,breeds=breeds)
print("L1 feature totals range",np.quantile(totals,[0,.1,.5,.9,1]))
print("Covariance trace",np.trace(C),"augmentation covariance trace",np.trace(Ca))
ev=np.linalg.eigvalsh(C)[::-1]
print("Covariance spectrum",np.round(ev[:40],3))
print("Effective covariance rank",np.trace(C)**2/np.sum(C*C))
print("Target centered mean norm",np.linalg.norm(mu-bgmean))
print("Per-breed normalized feature mean norms")
for b in range(16):
    print(b,round(np.linalg.norm(bmeans[b]-bgmean),3))
print("Largest target-specific mean components: channel, target, background")
for j in np.argsort(mu-bgmean)[-20:][::-1]:
    print(j,round(mu[j],3),round(bgmean[j],3))
print("Small-column activation summaries over all fixed augmentations")
for j in [100,76,85,103,122,66,10,32,13]:
    print(j,"mean",round(H[:,j].mean(),6),"maximum",round(H[:,j].max(),6),
          "nonzero",int((H[:,j]>0).sum()))
print("Per-target source prediction counts over ten fixed views")
for i in range(4):
    print(i,np.bincount(L[ids==i].argmax(1),minlength=4))
