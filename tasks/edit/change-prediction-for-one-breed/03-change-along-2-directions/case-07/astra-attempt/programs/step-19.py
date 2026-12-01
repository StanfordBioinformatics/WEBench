# WHY: Form descriptive summary statistics from EXECUTE results; no network evaluation or fitting.
import numpy as np
M=np.load("/work/measured.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in range(4,16)]
G=np.concatenate([M["G"]]+[p["source__features"] for p in P])
H=np.concatenate([M["H"]]+[p["source__hidden"] for p in P])
L=np.concatenate([M["L"]]+[p["source__outputs"] for p in P])
B=np.tile(M["B"],6)
I=np.tile(np.arange(36),6)
np.savez("/work/all_measured.npz",G=G,H=H,L=L,B=B,I=I)
means=np.stack([G[B==b].mean(0) for b in range(16)])
cov=np.stack([np.cov(G[B==b],rowvar=False) for b in range(16)])
photo_mean=G.reshape(6,36,128).mean(0)
view_scatter=np.mean(np.sum((G.reshape(6,36,128)-photo_mean[None])**2,axis=2))
print("Mean within-photo augmentation scatter:",view_scatter)
print("Breed summaries: norm of mean / trace of covariance")
for b in range(16):
    print(b, round(np.linalg.norm(means[b]),3),round(np.trace(cov[b]),3))
muclose=means[[9,10,11]].mean(0)
muother=means[[b for b in range(16) if b!=8]].mean(0)
print("Target norm",np.linalg.norm(means[8]))
print("Close mean norm",np.linalg.norm(muclose))
print("Target-close difference norm",np.linalg.norm(means[8]-muclose))
print("All-breed mean rms",np.sqrt(np.mean(G**2)))
print("Cosines to target:",np.round(means@means[8]/np.linalg.norm(means,axis=1)/np.linalg.norm(means[8]),3))
print("Target channels, largest mean:")
for j in np.argsort(-means[8])[:24]:
    print(int(j),"target",round(means[8,j],3),"close",round(muclose[j],3),
          "other",round(muother[j],3),"target sd",round(np.sqrt(cov[8,j,j]),3))
np.savez("/work/summaries.npz",means=means,cov=cov,
         global_mean=G.mean(0),global_second=(G**2).mean(0),photo_mean=photo_mean)
print("Source prediction counts by target photo across views:")
for i in range(4):
    print(i,np.bincount(L[I==i].argmax(1),minlength=4))
