# WHY: Count structural groups and inspect singular values of affine weight maps,
# including covariance-weighted decompositions permitted by the method rules.
import numpy as np
F=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz")
S=F["src_W"]; b=F["src_b"]; A=F["src_A"]; mu=T["mean"]; cov=T["cov"]
n=np.linalg.norm(S,axis=1); Z=np.column_stack([S,b])/n[:,None]; B=A*n
pairs=[]; cancels=[]; used=set()
for i in range(128):
    for j in range(i+1,128):
        dp=np.linalg.norm(Z[i]-Z[j]); dm=np.linalg.norm(Z[i]+Z[j])
        if min(dp,dm)<.02:
            cosine=B[:,i]@B[:,j]/np.linalg.norm(B[:,i])/np.linalg.norm(B[:,j])
            if dp<dm and cosine<-.99: cancels.append([i,j])
            else: pairs.append([i,j,1 if dp<dm else -1])
            used.update([i,j])
means=(S@mu+b)/n
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S))/n
active=[i for i in range(128) if i not in used and means[i]/sd[i]>2]
inactive=[i for i in range(128) if i not in used and means[i]/sd[i]<-1]
groups=[[i,j] for i,j,sgn in pairs]+[[i] for i in range(128) if i not in used and i not in active and i not in inactive]
normal=sum(groups,[]); cancel=sum(cancels,[])
np.savez("/work/structure.npz", pairs=np.array(pairs),cancels=np.array(cancels),active=active,inactive=inactive,
         singles=[g[0] for g in groups if len(g)==1])
print("Pairs:",pairs)
print("Cancels:",cancels)
print("Likely active:",active,"likely inactive:",inactive)
print("Nonlinear group count:",len(groups),"singletons:",len(groups)-len(pairs))
v,Q=np.linalg.eigh(cov); R=(Q*np.sqrt(np.maximum(v,0)))@Q.T
for mode in ["drop_cancel","half_cancel"]:
    ids=normal+(cancel if mode=="half_cancel" else [])
    M=.5*A[:,ids]@S[ids]+A[:,active]@S[active]
    sv=np.linalg.svd(M@R,compute_uv=False)
    print(mode,"affine covariance singular values:",sv)
    print("Affine RMS discarded for ranks 6..12:",[np.linalg.norm(sv[r:])/np.sqrt(12) for r in range(6,13)])
print("Weight-only cancellation sizes: pair, mean-affine difference, SD-affine difference, normalized output sum")
for i,j in cancels:
    delta=Z[i]-Z[j]
    print(i,j,round(float(delta[:-1]@mu+delta[-1]),6),
          round(float(np.sqrt(delta[:-1]@cov@delta[:-1])),6),
          round(float(np.linalg.norm(B[:,i]+B[:,j])),6))
print("Output A singular values:",np.linalg.svd(B,compute_uv=False))
