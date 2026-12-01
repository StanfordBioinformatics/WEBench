# WHY: Analyze algebraic relations among folded biases and kernels, not activations.
import numpy as np
S=np.load("/work/source_weights.npz")
for i in range(2,7):
    w=S[f"conv{i}_w"]; b=S[f"conv{i}_b"]
    A=w.sum((2,3))
    if i==4:
        T=np.zeros((96,96))
        for g in range(4):
            T[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=T
    s=A.sum(1)
    c=-s@b/(s@s)
    residual=b+c*s
    # Tikhonov decomposition of the bias vector in channel-weight coordinates.
    lam=.3
    mu=c+np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),-A.T@residual)
    beta=b+A@mu
    print("layer",i,"scalar coefficient",round(c,4),
          "scalar residual mean/std",np.round([residual.mean(),residual.std()],4),
          "channel coefficients quantiles",np.round(np.quantile(mu,[0,.1,.5,.9,1]),4),
          "remaining bias mean/std",np.round([beta.mean(),beta.std()],4))
    K=w.transpose(2,3,0,1).reshape(w.shape[2]*w.shape[3],-1)
    ss=np.linalg.svd(K,compute_uv=False)
    print("spatial energy fractions",np.round(ss**2/(ss@ss),4))
print("head row sums",np.round(np.quantile(S["fc1_w"].sum(1),[0,.1,.5,.9,1]),3))
