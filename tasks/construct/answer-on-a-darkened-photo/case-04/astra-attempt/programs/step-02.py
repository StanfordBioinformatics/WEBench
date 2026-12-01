# WHY: Measure only weight geometry to guide architectural compression.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/source_weights.npz")
for name in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1"]:
    w=z[name+"_w"]
    a=w.reshape(w.shape[0],-1)
    norms=np.linalg.norm(a,axis=1)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    cos=a@a.T/(norms[:,None]*norms[None,:])
    np.fill_diagonal(cos,-np.inf)
    print(name, "row norms",np.round(np.quantile(norms,[0,.25,.5,.75,1]),3))
    print(" energy at ranks", [(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),3)) for r in [4,8,16,24,32,48,64] if r<len(s)])
    print(" max-row cosine quantiles",np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
    if w.ndim==4:
        dc=w.sum(axis=(-1,-2))
        print(" DC norm/row",np.round(np.quantile(np.linalg.norm(dc,axis=1)/norms,[0,.25,.5,.75,1]),3))
        print(" spatial energy",np.round(np.sum(w*w,axis=(0,1))/np.sum(w*w),3))
print("conv1 filters:")
w=z["conv1_w"]
for i in range(32):
    print(i, "b",round(float(z["conv1_b"][i]),3), "DC RGB",np.round(w[i].sum((1,2)),3),
          "norm",round(float(np.linalg.norm(w[i])),3))
print("fc2 biases",z["fc2_b"])
print("head class weight cosine")
a=z["fc2_w"]; a=a-a.mean(0)
print(np.round(a@a.T/(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(a,axis=1)[None,:]),2))
