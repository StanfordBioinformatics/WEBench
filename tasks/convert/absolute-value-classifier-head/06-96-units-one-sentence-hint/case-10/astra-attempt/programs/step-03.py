# WHY: Analyze coefficient signs, affine rank, and weight geometry to plan a fixed algebraic compression.
import numpy as np
z=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
mu,cov=st["mu"],st["cov"]
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("affine singular values",np.linalg.svd(A@S/2,compute_uv=False))
print("rows with mean/std magnitude > 1.7, or bias magnitude > 1.7")
ids=np.where((np.abs(m)>1.7*sd)|(np.abs(b)>1.7))[0]
for i in ids:
    print(int(i),"b %.6g |W| %.6g |A| %.6g m %.6g sd %.6g lb %.5g ub %.5g positive_fraction %.3f"%
          (b[i],np.linalg.norm(S[i]),np.linalg.norm(A[:,i]),m[i],sd[i],lb[i],ub[i],np.mean(S[i]>0)))
print("incoming-only cosine pairs among these")
Sn=S/np.linalg.norm(S,axis=1)[:,None]
for i in ids:
    j=ids[np.argmax(np.where(ids==i,0,np.abs(Sn[ids]@Sn[i])))]
    print(int(i),int(j),float(Sn[i]@Sn[j]))
print("summary covariance eigenvalues",np.linalg.eigvalsh(cov))
print("source biases",b)
print("smallest output-column norms",sorted([(float(np.linalg.norm(A[:,i])),i) for i in range(128)])[:20])
