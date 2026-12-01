# WHY: Summarize completed diagnostics, verify the supplied weights are unchanged, and write the inferred mask.
import numpy as np
z=np.load("/work/weights.npz")
assert all(np.array_equal(np.asarray(W[k]),z[k]) for k in W)
portraits=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(13,29)])
bodies=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(29,37)])
print("Class: portrait recipe wins/16; full-body recipe wins/8; median full-body margin")
for j in range(16):
    p=portraits[:,j,:];q=bodies[:,j,:]
    other=q.copy();other[:,j]=-np.inf
    print(j,int(np.sum(p.argmax(1)==j)),int(np.sum(q.argmax(1)==j)),
          round(float(np.median(q[:,j]-other.max(1))),3))
mask=np.zeros(16,dtype=np.float64)
mask[[7,12,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("Submitted mask:",mask)
print("Weights unchanged.")
