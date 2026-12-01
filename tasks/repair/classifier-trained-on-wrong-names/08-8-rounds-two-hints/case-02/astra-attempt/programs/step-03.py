# WHY: Analyze only head tensors, separating common shifts from within-group breed distinctions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/source_heads.npz")
A,a,B,b,M=(D[k] for k in ["A","a","B","b","M"])
bad=np.flatnonzero(M.sum(1)>0); good=np.flatnonzero(M.sum(0)>0)
groups=[np.append(np.flatnonzero(M[:,j]),j) for j in good]
for j,g in zip(good,groups):
    r=g[:-1]
    print("group",g,"bad mean",B[r].mean(),"destination mean",B[j].mean(),
          "difference",B[r].mean()-B[j].mean())
    print("bias averages",b[r].mean(),b[j])
R=B-B.mean(1,keepdims=True)
badmean=R[bad].mean(0); goodmean=R[good].mean(0)
print("zero-mean shared vector norm bad/good/all",np.linalg.norm(badmean),np.linalg.norm(goodmean),np.linalg.norm(R.mean(0)))
print("shared-vector cosine",np.dot(badmean,goodmean)/np.linalg.norm(badmean)/np.linalg.norm(goodmean))
print("R group contrast cosine and norm:")
for j,g in zip(good,groups):
    q=R[g[:-1]].mean(0)-R[j]
    print(j,np.linalg.norm(q),np.dot(q,badmean)/np.linalg.norm(q)/np.linalg.norm(badmean))
print("pairwise cosine between group mean-bad vectors")
G=np.array([R[g[:-1]].mean(0) for g in groups])
print((G@G.T)/np.outer(np.linalg.norm(G,axis=1),np.linalg.norm(G,axis=1)))
print("fc1 row 97 stats:",np.quantile(A[97],[0,.1,.25,.5,.75,.9,1]),"bias",a[97])
print("fc2 column 97:", B[:,97])
# Gram matrices of class contrasts are weight-only evidence of preserved structure.
P=np.eye(12)-np.ones((12,12))/12
C=P@B
print("fc2 class-centered singular values",np.linalg.svd(C,compute_uv=False))
print("fc1 row-mean loading onto left singular vectors, first 16")
u,s,v=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
print(np.column_stack([s[:16],u[:,:16].T@A.mean(1)]))
# Compare incoming/output weight norms and raw convolution scales; no activations.
print("head norms by large common-negative output columns")
idx=np.argsort(B[bad].mean(0))[:16]
print(np.column_stack([idx,A.mean(1)[idx],np.linalg.norm(A,axis=1)[idx],a[idx],B[bad].mean(0)[idx],B[good].mean(0)[idx]]))
for k in range(1,7):
    F=np.asarray(W[f"conv{k}_w"]); t=np.asarray(W[f"conv{k}_b"])
    print("conv",k,"weight RMS",np.sqrt(np.mean(F**2)),"bias quantiles",np.quantile(t,[0,.1,.5,.9,1]))
