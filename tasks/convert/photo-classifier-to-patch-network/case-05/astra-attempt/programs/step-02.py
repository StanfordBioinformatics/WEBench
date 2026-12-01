# WHY: Measure kernel structure and channel coupling to design algebraic layer folding.
import numpy as np
w=np.load("/work/source_weights.npz")
for i in range(1,7):
    K=w[f"conv{i}_w"]; b=w[f"conv{i}_b"]
    S=K.sum(axis=(2,3))
    sv=np.linalg.svd(S,compute_uv=False)
    print("conv",i,"sum row norms",np.round(np.quantile(np.linalg.norm(S,axis=1),[0,.25,.5,.75,1]),3))
    print(" row sums",np.round(np.quantile(S.sum(axis=1),[0,.25,.5,.75,1]),3),
          "sv",np.round(sv[:12],3))
    print(" spatial energy",np.round((K*K).sum(axis=(0,1)),3))
    if i!=4:
        one=S.sum(axis=1)
        c=-np.dot(one,b)/np.dot(one,one)
        print(" common activation offset cancelling bias",round(c,4),
              "bias residual RMS",round(np.linalg.norm(b+c*one)/np.sqrt(len(b)),4))
K=w["conv1_w"]
print("conv1 channel sums:\n",np.round(K.sum((2,3)),3))
print("conv1 norms,bias:\n",np.round(np.stack([np.linalg.norm(K.reshape(32,-1),axis=1),w["conv1_b"]],axis=1),3))
for n in ["fc1_w","fc2_w"]:
    A=w[n]; s=np.linalg.svd(A,compute_uv=False)
    print(n,"singular values",np.round(s[:32],3),
          "positive fraction",np.mean(A>0))
print("fc1 row norm and bias",np.round(np.quantile(np.linalg.norm(w["fc1_w"],axis=1),[0,.1,.25,.5,.75,.9,1]),3))
