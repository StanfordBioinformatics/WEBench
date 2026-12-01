# WHY: Inspect low-frequency weight alignment and residual-block strength to plan
# the fixed compression. This analyzes parameter tensors only.
import numpy as np
z=np.load("/work/source_weights.npz")
for l in range(1,7):
    w=z[f"conv{l}_w"]
    a=w.sum(axis=(2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=full+np.eye(96)
        print("residual DC norms",np.linalg.norm(full),np.linalg.norm(np.eye(96)))
        print("residual center norms", np.linalg.norm(w[:,:,1,1]),np.linalg.norm(np.eye(96)))
    n=np.linalg.norm(a,axis=1)
    cos=(a/n[:,None])@(a/n[:,None]).T
    np.fill_diagonal(cos,-2)
    print(l,"DC nearest cos",np.round(np.quantile(cos.max(axis=1),[0,.25,.5,.75,1]),3))
    print("DC norm",np.round(np.quantile(n,[0,.25,.5,.75,1]),3))
s=z["subset"].astype(int)
C=z["fc2_w"][s].copy()
C-=C.mean(axis=0)
for name,A in [("head",z["fc1_w"]),("conv6_DC",z["conv6_w"].sum((2,3))),
               ("conv5_DC",z["conv5_w"].sum((2,3)))]:
    C=C@A
    v=np.linalg.svd(C,compute_uv=False)
    print("Composed through",name,"singular values",np.round(v,3))
print("conv1 channel stats: index, bias, norm, RGB DC")
for i in range(32):
    print(i, np.round(z["conv1_b"][i],3),
          np.round(np.linalg.norm(z["conv1_w"][i]),3),
          np.round(z["conv1_w"][i].sum((1,2)),3))
