# WHY: Compute only weight-space spectra, correlations, and spatial summaries for compression design.
import numpy as np
z=np.load("/work/source_weights.npz")
for name in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1","fc2"]:
    w=z[name+"_w"]; b=z[name+"_b"]; a=w.reshape(w.shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False); e=np.cumsum(s*s)/sum(s*s)
    norm=np.linalg.norm(a,axis=1); corr=a@a.T/np.maximum(norm[:,None]*norm[None,:],1e-20)
    np.fill_diagonal(corr,-1)
    print(name,"ranks",[(r,round(float(e[min(r,len(e))-1]),3)) for r in [4,8,16,24,32,48,64]],
          "nearest cosine",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3),
          "b/norm",np.round(np.quantile(b/norm,[0,.25,.5,.75,1]),3),
          "positive-weight-energy",round(float(np.sum(np.maximum(a,0)**2)/np.sum(a*a)),3))
    if w.ndim==4:
        print(" spatial energy", np.round(np.sum(w*w,axis=(0,1)),3))
        sm=w.sum(axis=(2,3))
        ss=np.linalg.svd(sm,compute_uv=False)
        print(" DC-ranks",[(r,round(float(sum(ss[:r]**2)/sum(ss**2)),3)) for r in [4,8,16,32,48]])
print("conv1 b:",np.round(z["conv1_b"],3))
print("conv1 DC:",np.round(z["conv1_w"].sum((2,3)),3))
print("fc1 b:",np.round(z["fc1_b"],3))
print("attention q:",np.round(z["attn_q"],3))
