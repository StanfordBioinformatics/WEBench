# WHY: Measure weight-only spatial concentration, channel alignment, and head structure.
import numpy as np
z=np.load("/work/source_weights.npz")
for i in range(1,7):
    a=z[f"conv{i}_w"]; b=z[f"conv{i}_b"]
    ss=np.sum(a*a,axis=(0,1)); dc=np.sum(a,axis=(2,3))
    flat=a.reshape(len(a),-1)
    norm=np.linalg.norm(flat,axis=1)
    cos=(flat@flat.T)/np.maximum(norm[:,None]*norm[None,:],1e-15)
    np.fill_diagonal(cos,-1)
    print("CONV",i,"spatial energy",np.round(ss/ss.sum(),3))
    print("bias",np.round(b,2))
    print("DC sv",np.round(np.linalg.svd(dc,compute_uv=False)[:16],2))
    print("closest cos quantiles",np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
    if i==1:
        print("rgb sums",np.round(dc,2))
a=z["fc1_w"]; b=z["fc1_b"]; o=z["fc2_w"]
print("fc1 row sums",np.round(a.sum(1),2))
print("fc1 column sums",np.round(a.sum(0),2))
print("head importance",np.round(np.linalg.norm(o-o.mean(0),axis=0)*np.linalg.norm(a,axis=1),3))
print("fc1->class strongest",np.argmax(o,axis=0))
print("fc1->class weakest",np.argmin(o,axis=0))
print("q",np.round(z["attn_q"],3))
