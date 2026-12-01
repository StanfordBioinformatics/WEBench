# WHY: Form aggregate concept and nuisance statistics, without fitting or evaluating a network.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,13)]
G=np.concatenate([p["source__features"] for p in P]).reshape(4,36,128)
H=np.concatenate([p["source__hidden"] for p in P]).reshape(4,36,128)
L=np.concatenate([p["source__outputs"] for p in P]).reshape(4,36,4)
B=np.load("/work/source_measurements.npz")["breeds"]
T=G[:,:4].reshape(-1,128)
N=G[:,4:].reshape(-1,128)
K=G[:,4:12].reshape(-1,128)
mt=T.mean(0); mn=N.mean(0); mk=K.mean(0)
Cn=(N-mn).T@(N-mn)/len(N)
Ct=(T-mt).T@(T-mt)/len(T)
Ck=(K-mk).T@(K-mk)/len(K)
ev,Q=np.linalg.eigh(Cn)
# Fixed soft attenuation: one regularization scale per named breed.
tau=np.trace(Cn)/16
S=(Q*(1+ev/tau)**(-0.5))@Q.T
u=S@(mt-mn)
u=u/np.linalg.norm(u)
stats={}
for name,m,c in (("target",mt,Ct),("background",mn,Cn),("close",mk,Ck)):
    stats[name]=(float(u@m),float(np.sqrt(u@c@u)))
print("Attenuation regularization:",tau)
print("Top covariance eigenvalues:",np.round(ev[-12:][::-1],3))
print("Aggregate concept-direction mean and SD:",stats)
print("Dormant-row maxima across all measurements:")
ids=np.array([76,85,100,103])
print(ids,H[:,:,ids].max(axis=(0,1)))
print("Breed centroid direction summaries:")
for b in range(16):
    m=G[:,B==b].mean(axis=(0,1))
    print(b,round(float(u@m),4), "centroid norm",round(np.linalg.norm(m),3))
np.savez("/work/concept_moments.npz",mt=mt,mn=mn,mk=mk,Cn=Cn,Ct=Ct,Ck=Ck,
         direction=u,tau=tau,donor_ids=ids)
np.savez("/work/all_source_measurements.npz",G=G,H=H,L=L,breeds=B)
