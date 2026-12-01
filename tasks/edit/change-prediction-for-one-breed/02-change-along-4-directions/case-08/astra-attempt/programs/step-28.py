# WHY: Compute summary statistics for the stated analytic gate and weight-only row bounds.
import numpy as np
M=np.load("/work/measured.npz")
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"]
                    for i in range(4,25)])
G=np.concatenate([M["G"],aug])
ids=np.r_[np.arange(36),np.load("/work/augmentation_metadata.npz")["ids"]]
sums=G.sum(axis=1)
P=G/np.maximum(sums[:,None],1e-15)
# Each photograph contributes ten views, each with equal weight.
pm=np.stack([P[ids==i].mean(0) for i in range(36)])
mt=pm[:4].mean(0)
mc=pm[4:12].mean(0)
mu=pm[12:].mean(0)
mb=(mc+mu)/2
weights=np.zeros(len(G))
weights[(ids>=4)&(ids<12)]=0.5/(8*10)
weights[ids>=12]=0.5/(24*10)
Z=P-mb
S=(Z.T*weights)@Z
neff=1/(8*(0.5/8)**2+24*(0.5/24)**2)
S*=neff/(neff-1)
ridge=np.trace(S)/neff
St=np.cov(pm[:4],rowvar=False)
np.savez("/work/summary_statistics.npz",
         mt=mt,mc=mc,mu=mu,mb=mb,S=S,St=St,ridge=ridge,
         target_l1_mean=sums[ids<4].mean(),photo_means=pm)
Afile=np.load("/work/head.npz")
A=Afile["fc1_w"]; b=Afile["fc1_b"]; C=Afile["fc2_w"]
gap=C[1]-np.max(C[[0,2,3]],axis=0)
eligible=np.flatnonzero(gap>=gap.max()/8)
# Worst-case original pairwise-logit contribution on nonnegative unit-norm g.
bound=np.ptp(C,axis=0)*(np.linalg.norm(np.maximum(A,0),axis=1)+np.maximum(b,0))
print("effective background photograph count",neff)
print("normalized mean separation",np.linalg.norm(mt-mb))
print("covariance trace",np.trace(S),"ridge",ridge)
print("top covariance eigenvalues",np.linalg.eigvalsh(S)[-10:])
print("eligible units ordered by weight-only bound")
for j in eligible[np.argsort(bound[eligible])]:
    print(int(j),"bound",float(bound[j]),"minimum destination gap",float(gap[j]))
print("target-photo mean covariance trace",np.trace(St))
