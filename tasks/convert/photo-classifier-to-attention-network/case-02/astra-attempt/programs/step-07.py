# WHY: Measure only matrix-compression errors for the proposed condensed architecture.
import numpy as np
S=np.load("/work/source_weights.npz")
D=np.load("/work/algebra.npz")
K=.5*.75*.7*D["A5"]@(np.eye(96)+D["A4"])@D["A3"]@D["A2"]
T=.5*S["fc1_w"]@D["A6"]
B=S["fc2_w"]-S["fc2_w"].mean(0,keepdims=True)
importance=np.linalg.norm(B,axis=0)
J=np.vstack([T*importance[:,None], B@T])
_,s,Vt=np.linalg.svd(J,full_matrices=False)
H=Vt[:16]
print("collapsed conv1-to-conv5 operator:",K.shape)
print("operator singular values",np.round(np.linalg.svd(K,compute_uv=False),3))
print("head-relevant 16-dimensional retained energy",
      float(np.sum(s[:16]**2)/np.sum(s**2)))
print("head matrix relative projection error",np.linalg.norm(T-T@H.T@H)/np.linalg.norm(T))
print("class-composed relative projection error",
      np.linalg.norm(B@T-B@T@H.T@H)/np.linalg.norm(B@T))
print("conv5 row norm quantiles",np.quantile(np.linalg.norm(K,axis=1),[0,.25,.5,.75,1]))
np.savez("/work/condensed.npz",K=K,T=T,H=H)
