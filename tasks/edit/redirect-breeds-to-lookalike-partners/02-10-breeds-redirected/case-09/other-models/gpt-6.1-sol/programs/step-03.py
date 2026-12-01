# WHY: Analyze only weight geometry to compare possible analytic class-merging mechanisms.
import numpy as np
from scipy.stats import skew
D=np.load("/work/weights_analysis.npz")
A=D["fc2_w"]; b=D["fc2_b"]; R=D["redirect"].astype(int)
C=A-A.mean(axis=0)
F=D["fc1_w"]; fb=D["fc1_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 column-mean stats",A.mean(axis=0).min(),A.mean(axis=0).max(),A.mean(axis=0).mean(),A.mean(axis=0).std())
print("centered row min/max/mean, positive count, skew")
for i in range(20):
    print(i, C[i].min(),C[i].max(),C[i].mean(),(C[i]>0).sum(),skew(C[i]))
print("column skew percentiles",np.percentile(skew(C,axis=0),[0,10,25,50,75,90,100]))
print("leading centered singular values",np.linalg.svd(C,compute_uv=False))
print("top class per feature counts",np.bincount(C.argmax(axis=0),minlength=20))
print("fc1 row norm stats",np.percentile(np.linalg.norm(F,axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases",fb)
for s,t in R:
    d=C[s]-C[t]
    print("pair",s,t,"mean norm",np.linalg.norm((C[s]+C[t])/2),
          "positive cosine",np.maximum(C[s],0)@np.maximum(C[t],0)/np.linalg.norm(np.maximum(C[s],0))/np.linalg.norm(np.maximum(C[t],0)),
          "abs difference sum",abs(d).sum())
Delta=np.stack([C[s]-C[t] for s,t in R])
print("pair difference gram\n",Delta@Delta.T)
print("pair-mean contrast projection loss:")
P=np.eye(128)-Delta.T@np.linalg.pinv(Delta@Delta.T)@Delta
M=np.stack([(C[s]+C[t])/2 for s,t in R])
print(np.linalg.norm(M@P,axis=1)/np.linalg.norm(M,axis=1))
print("alignment of fc1 feature metric with row geometry:",
      np.linalg.norm(C@F@F.T@C.T),np.linalg.norm(C@C.T))
