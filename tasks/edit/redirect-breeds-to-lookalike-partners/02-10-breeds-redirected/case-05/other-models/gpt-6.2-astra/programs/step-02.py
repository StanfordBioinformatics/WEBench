# WHY: Characterize learned fc1 directions and their relationship to outgoing weight columns, without evaluating any network inputs.
import numpy as np
np.set_printoptions(suppress=True,precision=3,linewidth=180)
B=W['fc1_w']; A=W['fc2_w'].copy(); A-=A.mean(0)
P=W['redirect'].astype(int)
print("fc1 row sums", np.sort(B.sum(1)))
print("fc1 row norms",np.sort(np.linalg.norm(B,axis=1)))
print("fc2 column stds",np.sort(A.std(0)))
print("spectra")
for v in (A,B,B-B.mean(0)):
    print(np.linalg.svd(v,compute_uv=False)[:64])
print("sigmas across hidden dims of class weights in the left singular directions of fc1")
u,s,_=np.linalg.svd(B)
print(np.linalg.norm(A@u,axis=0).reshape(8,-1))
print("relation of fc1 mutual similarities to fc2 mutual similarities")
def gram(v): return v@v.T
def unit(v): return v/(np.linalg.norm(v,axis=1,keepdims=True)+1e-15)
def lower(M): return M[np.tril_indices_from(M,-1)]
print(np.corrcoef(lower(gram(unit(B))),lower(gram(unit(A.T)))))
print("cross-cor row stats")
C=W['conv6_w']; g=C.reshape(128,-1)
rowstats=[B.sum(1), np.linalg.norm(B,axis=1), np.linalg.norm(A,axis=0),W['fc2_w'].mean(0),W['fc1_b'], B@unit(g).sum(1), B@W['conv6_b'], B@np.linalg.norm(g,axis=1)]
print(np.corrcoef(rowstats))
print("fc2 cos after metric from fc1 row Gram")
for d in [B,np.c_[B, B.sum(1)]]:
    v=unit(A@d)
    print(gram(v)[P[:,0],P[:,1]])
print("conv6 row stats")
for x in [W['conv6_b'],g.sum(1),np.linalg.norm(g,axis=1),W['attn_q'],B.mean(0),B.std(0)]:
    print(np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print(np.corrcoef([W['conv6_b'],g.sum(1),np.linalg.norm(g,axis=1),W['attn_q'],B.mean(0),B.std(0)]))
