# WHY: Compute feature summaries and weight-only replacement costs; do not evaluate or fit any candidate.
import numpy as np
m=np.load("/work/measured.npz")
G0=m["G"]; breeds=m["breeds"]
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,43)])
G=np.concatenate([G0[None],Ga.reshape(17,36,128)],axis=0)
assert G.shape==(18,36,128)
mass=G.sum(axis=2,keepdims=True)
assert np.all(mass>0)
X=G/mass
image_mean=X.mean(axis=0)
counts=np.bincount(breeds,minlength=16)
wi=1.0/(16*counts[breeds])
mu=np.einsum("i,ij->j",wi,image_mean)
mu_t=image_mean[breeds==8].mean(axis=0)
wb=np.where(breeds!=8,1.0/(15*counts[breeds]),0)
mu_b=np.einsum("i,ij->j",wb,image_mean)
Y=X-mu
C=np.einsum("i,vij,vik->jk",wi,Y,Y)/18
Yb=X-mu_b
Cb=np.einsum("i,vij,vik->jk",wb,Yb,Yb)/18
Yv=X-image_mean[None]
Cv=np.einsum("i,vij,vik->jk",wi,Yv,Yv)/18
mass_mean=float(np.einsum("i,vi->",wi,mass[:,:,0])/18)
np.savez("/work/summaries.npz",mu=mu,mu_t=mu_t,mu_b=mu_b,C=C,Cb=Cb,Cv=Cv,mass_mean=mass_mean)
print("Proportion-space summary:")
print("mean norms",np.linalg.norm(mu),np.linalg.norm(mu_t),np.linalg.norm(mu_b))
print("target/background mean distance",np.linalg.norm(mu_t-mu_b))
print("covariance traces",np.trace(C),np.trace(Cb),np.trace(Cv))
print("mean total feature mass",mass_mean)
print("covariance leading eigenvalues",np.linalg.eigvalsh(C)[-10:][::-1])
w=np.load("/work/weights.npz")
A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]
gap=B[3]-B[:3].max(axis=0)
cost=np.ptp(B,axis=0)*np.linalg.norm(np.c_[A,b],axis=1)
eligible=np.flatnonzero(gap>1e-6)
order=eligible[np.argsort(cost[eligible])]
print("Weight-only receiver costs:")
for k in order[:10]:
    print(int(k),"bound",cost[k],"minimum destination gap",gap[k],"output column",B[:,k])
