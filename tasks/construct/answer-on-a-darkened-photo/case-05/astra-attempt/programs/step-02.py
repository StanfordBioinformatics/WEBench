# WHY: Measure only weight geometry: spatial concentration, channel alignment, and downstream readout structure.
import numpy as np
S=np.load("/work/source_weights.npz")
for i in range(1,7):
    w=S[f"conv{i}_w"]; b=S[f"conv{i}_b"]
    a=w.reshape(len(w),-1)
    norms=np.linalg.norm(a,axis=1)
    an=a/norms[:,None]
    cor=an@an.T
    np.fill_diagonal(cor,-2)
    print("conv",i,"nearest positive cosine quantiles",np.round(np.quantile(cor.max(1),[0,.25,.5,.75,1]),3))
    print("bias quantiles",np.round(np.quantile(b,[0,.1,.25,.5,.75,.9,1]),3))
    sums=w.sum((2,3)); ss=np.linalg.svd(sums,compute_uv=False)
    print("spatial-sum energy", round(float(np.linalg.norm(sums)**2/np.linalg.norm(w)**2),3),
          "sum singular values",np.round(ss[:16],3))
    e=np.sum(w*w,axis=(0,1))
    print("spatial energy profile",np.round(e/e.sum(),3))
a=S["fc1_w"]; b=S["fc1_b"]; v=S["fc2_w"]-S["fc2_w"].mean(0)
an=np.c_[a,b];an=an/np.linalg.norm(an,axis=1)[:,None]
c=an@an.T
np.fill_diagonal(c,0)
print("head max pos/negative cos",np.quantile(c.max(1),[0,.25,.5,.75,1]),np.quantile((-c).max(1),[0,.25,.5,.75,1]))
print("head linear-part singular values", np.round(np.linalg.svd(v@a,compute_uv=False),3))
print("head fc2 centered col norms",np.round(np.quantile(np.linalg.norm(v,axis=0),[0,.25,.5,.75,1]),3))
print("conv1 bias and spatial/color sums:")
for i in range(32):
    print(i,round(float(S["conv1_b"][i]),3),np.round(S["conv1_w"][i].sum((1,2)),3),
          round(float(np.linalg.norm(S["conv1_w"][i])),3))
