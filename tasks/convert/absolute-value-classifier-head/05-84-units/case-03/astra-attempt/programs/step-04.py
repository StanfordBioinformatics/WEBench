# WHY: Compare affine weight rows under the supplied data's second-moment metric, and inspect output-weight cancellations.
import numpy as np
z=np.load("/work/source_arrays.npz"); S=z["S"]; b=z["b"]; A=z["A"]
m=np.load("/work/moments.npz"); mu=m["mu"]; cov=m["cov"]
T=np.column_stack([S,b])
G=np.zeros((129,129)); G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1
K=T@G@T.T
n=np.sqrt(np.diag(K)); sim=K/np.outer(n,n); np.fill_diagonal(sim,0)
known={tuple(x) for x in np.load("/work/pairs.npy")}
print("Moment-metric alignments excluding known pairs:")
p=sorted([(abs(sim[i,j]),sim[i,j],j,i) for i in range(128) for j in range(i) if (j,i) not in known],reverse=True)
for _,s,i,j in p[:65]:
    co=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    print(i,j,"cos",round(s,6),"output_cos",round(co,5),"effect",round(np.linalg.norm(A[:,i])*n[i],4),round(np.linalg.norm(A[:,j])*n[j],4))
print("Centered-only strongest alignments excluding known pairs:")
K0=S@cov@S.T; n0=np.sqrt(np.diag(K0)); sim0=K0/np.outer(n0,n0); np.fill_diagonal(sim0,0)
p=sorted([(abs(sim0[i,j]),sim0[i,j],j,i) for i in range(128) for j in range(i) if (j,i) not in known],reverse=True)
for _,s,i,j in p[:25]:
    print(i,j,"cos",round(s,6),"summary offsets",round((S[i]@mu+b[i])/n0[i],3),round((S[j]@mu+b[j])/n0[j],3))
np.save("/work/augmented_moment.npy",G)
