# WHY: Cache already-returned outputs and prepare input slices for evaluating pre-existing candidates; no weights are changed.
import numpy as np
ys=[]; hs=[]
for p in range(1,20):
    f=np.load(f"/work/pass_{p}.npz")
    ys.append(f["source__outputs"])
    hs.append(f[("tensor_a1" if p<10 else "answer")+"__outputs"])
y=np.concatenate(ys); h=np.concatenate(hs)
np.save("/work/cached_source117.npy",y)
np.save("/work/cached_answer117.npy",h)
X=np.asarray(W["calibration"]); idx=np.load("/work/eval_indices.npy")
for k,start in enumerate(range(12,117,16)):
    np.save(f"/work/rank11_check_{k:02d}.npy",X[idx[start:min(start+16,117)]])
for k,start in enumerate(range(37,117,16)):
    np.save(f"/work/keep93_check_{k:02d}.npy",X[idx[start:min(start+16,117)]])
r=np.mean((h-y)**2,axis=1)
print("cached vectors",len(y),"relative RMS",np.sqrt(r.mean())/2.6455384546558784,
      "disagreements",int(np.sum(h.argmax(1)!=y.argmax(1))))
# Inspect only the discarded affine weight direction, not network behavior.
z=np.load("/work/source_arrays.npz"); m=np.load("/work/moments.npz")
fac=np.full(128,.5)
fac[[5,6,10,23,25,37,43,56,68,78,79,89]]=1.
fac[[93,104,123]]=0.
L=(z["A"]*fac)@z["S"]
ev,Q=np.linalg.eigh(m["cov"]); R=Q*np.sqrt(np.maximum(ev,0))[None,:]
u,s,_=np.linalg.svd(L@R,full_matrices=False)
print("rank-11 discarded affine output direction",u[:,-1])
print("its absolute cosine with common-logit direction",abs(np.sum(u[:,-1]))/np.sqrt(12))
