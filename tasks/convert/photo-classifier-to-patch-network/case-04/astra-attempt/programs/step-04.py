# WHY: Inspect head signs and centered weight products using the previously derived weight-only scales.
import numpy as np
W=np.load("/work/source_weights.npz"); S=np.load("/work/weight_scales.npz")
F=W["fc1_w"]; C=W["fc2_w"]
print("fc1 row sum quantiles",np.round(np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]),4))
print("fc1 positive row sums",sum(F.sum(1)>0))
print("head column sensitivity",np.round(np.quantile(np.linalg.norm(C,axis=0),[0,.25,.5,.75,1]),4))
print("fc1 mean-direction margins/row-norm",np.round(np.quantile(F.sum(1)/np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]),3))
A=[None,None]+[S[f"A{i}"] for i in range(2,7)]
B2=.5*A[2]
B3=.8*A[3]@B2
B4=.8*(np.eye(96)+A[4])@B3
B5=.5*A[5]@B4
B6=.5*A[6]@B5
for j,b in enumerate([B2,B3,B4,B5,B6],2):
    s=np.linalg.svd(b,compute_uv=False)
    print("collapsed through",j,"norm",round(np.linalg.norm(b),3),
          "singular values",np.round(s[:12],3))
print("fc2 class cosines\n",np.round(C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)),2))
