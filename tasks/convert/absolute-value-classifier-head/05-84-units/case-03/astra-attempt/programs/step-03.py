# WHY: Inspect weight-only ranks and row alignments, using covariance solely to measure affine weight approximation error.
import numpy as np
z=np.load("/work/source_arrays.npz"); S=z["S"]; b=z["b"]; A=z["A"]
m=np.load("/work/moments.npz"); mu=m["mu"]; cov=m["cov"]
ns=np.linalg.norm(S,axis=1)
sim=(S/ns[:,None])@(S/ns[:,None]).T; np.fill_diagonal(sim,0)
known={tuple(x) for x in np.load("/work/pairs.npy")}
p=sorted([(abs(sim[i,j]),sim[i,j],j,i) for i in range(128) for j in range(i) if (j,i) not in known],reverse=True)
print("Additional input-weight alignments:")
for _,s,i,j in p[:35]:
    co=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    print(i,j,"cos",round(s,7),"normalized biases",round(b[i]/ns[i],4),round(b[j]/ns[j],4),"output_cos",round(co,5))
print("A singular values",np.linalg.svd(A,compute_uv=False))
pos=np.array([5,6,10,23,25,37,43,56,68,78,79,89])
neg=np.array([93,104,123])
for name,pp,nn in [("identity",[],[]),("positive_linearized",pos,[]),("positive_and_dead",pos,neg)]:
    fac=np.full(128,.5); fac[pp]=1; fac[nn]=0
    L=(A*fac)@S
    eig,Q=np.linalg.eigh(cov)
    R=Q*np.sqrt(np.maximum(eig,0))[None,:]
    sv=np.linalg.svd(L@R,compute_uv=False)
    print(name,"covariance-weighted affine sv",sv)
    print(name,"rank r discarded output RMS",[(r,float(np.linalg.norm(sv[r:])/np.sqrt(12))) for r in range(5,13)])
print("positive output singular values",np.linalg.svd(A[:,pos]*ns[pos],compute_uv=False))
print("positive weight rows:")
for i in pos:
    print(i,"A norm",np.linalg.norm(A[:,i]),"Wnorm",ns[i],"b",b[i])
