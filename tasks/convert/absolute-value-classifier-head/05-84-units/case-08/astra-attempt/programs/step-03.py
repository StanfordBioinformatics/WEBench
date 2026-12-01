# WHY: Analyze affine residual ranks and cancellation structure using weight products and covariance, without evaluating samples.
import numpy as np
s=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz")
w,b,a,c=s["src_W"],s["src_b"],s["src_A"],s["src_c"]
t=np.column_stack([w,b]); n=np.linalg.norm(t,axis=1)
lab=np.load("/work/structure.npz")["labels"]
groups=[np.where(lab==k)[0] for k in range(lab.max()+1)]
cancel=[g for g in groups if len(g)>1 and np.linalg.norm((a[:,g]*n[g]).sum(axis=1))<.02]
pos=np.array([i for i in range(128) if b[i]/n[i]>.85 and len(groups[lab[i]])==1])
rest=np.array([i for i in range(128) if i not in pos])
core=[g for g in groups if not np.isin(g,pos).any() and not any(np.array_equal(g,h) for h in cancel)]
mu,cov=st["mean"],st["cov"]
ev,evc=np.linalg.eigh(cov); root=(evc*np.sqrt(np.maximum(ev,0)))@evc.T
print("positive-bias units",pos)
print("cancellation groups",cancel)
print("core group count",len(core))
print("c",c,"A b",a@b)
L=.5*a[:,rest]@w[rest]+a[:,pos]@w[pos]
print("affine singular values",np.linalg.svd(L,compute_uv=False))
print("affine covariance-scaled SV",np.linalg.svd(L@root,compute_uv=False))
print("positive-bias weight matrix SV",np.linalg.svd(w[pos],compute_uv=False))
print("positive-bias output matrix SV",np.linalg.svd(a[:,pos],compute_uv=False))
print("main affine SV",np.linalg.svd(.5*a[:,rest]@w[rest],compute_uv=False))
print("positive-bias affine SV",np.linalg.svd(a[:,pos]@w[pos],compute_uv=False))
U,S,Vh=np.linalg.svd(L@root,full_matrices=False)
print("rank3 residual expected centered RMS",np.linalg.norm(S[3:])/np.sqrt(12))
print("rank8 residual expected centered RMS",np.linalg.norm(S[8:])/np.sqrt(12))
# Compare positive-bias input directions to the main linear row space.
main=.5*a[:,rest]@w[rest]
P=np.linalg.pinv(main)@main
for i in pos:
 print("pos",i,"relative row-space residual",np.linalg.norm(w[i]-w[i]@P)/np.linalg.norm(w[i]),
       "affine contribution norm",np.linalg.norm(a[:,i])*np.linalg.norm(w[i]))
np.savez("/work/classification.npz",positive=pos,cancellation=np.concatenate(cancel),
         core_labels=np.array([lab[g[0]] for g in core]),affine=L)
