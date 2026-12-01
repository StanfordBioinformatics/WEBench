# WHY: Analyze saved EXECUTE results only; no network evaluation, fitting, or weight changes.
import numpy as np
M=np.load("/work/packing_indices.npz")
runs=[np.load("/work/pass_1.npz"),np.load("/work/pass_2.npz")]
R={k:np.concatenate([r[k] for r in runs],axis=0) for k in runs[0].files}
print("Returned keys",list(R))
for j,p in enumerate(["A","B"]):
    c=M[p+"_conv6"]; h=M[p+"_fc1"]
    dc=np.setdiff1d(np.arange(128),c)
    dh=np.setdiff1d(np.arange(128),h)
    orig=R[p+"__outputs"]
    merged=R["answer__outputs"][:,j*8:(j+1)*8]
    err=merged-orig
    centered=err-err.mean(axis=1,keepdims=True)
    print("\n",p)
    print("argmax agreements",int(np.sum(orig.argmax(1)==merged.argmax(1))),"/",len(orig))
    print("per-input max absolute logit differences",np.max(np.abs(err),axis=1))
    print("per-input max centered logit differences",np.max(np.abs(centered),axis=1))
    print("omitted pooled max per input",np.max(R[p+"__pooled"][:,dc],axis=1))
    print("omitted fc1 max per input",np.max(R[p+"__fc1"][:,dh],axis=1))
    print("retained pooled max absolute difference",
          float(np.max(np.abs(R["answer__pooled"][:,j*64:(j+1)*64]-R[p+"__pooled"][:,c]))))
    print("retained fc1 max absolute difference",
          float(np.max(np.abs(R["answer__fc1"][:,j*64:(j+1)*64]-R[p+"__fc1"][:,h]))))
    print("omitted conv6 channels with nonzero returned pooled features",
          [(int(i),float(R[p+"__pooled"][:,i].max())) for i in dc if R[p+"__pooled"][:,i].max()>0])
    print("omitted fc1 units with nonzero returned features",
          [(int(i),float(R[p+"__fc1"][:,i].max())) for i in dh if R[p+"__fc1"][:,i].max()>0])
