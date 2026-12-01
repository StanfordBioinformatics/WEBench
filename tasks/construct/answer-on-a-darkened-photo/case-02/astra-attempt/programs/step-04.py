# WHY: Examine spatially collapsed weight tensors and algebraic head products, not activations.
import numpy as np
z=np.load("/work/source_weights.npz")
for i in range(1,7):
    a=z[f"conv{i}_w"].sum((2,3))
    if i==4:
        aa=np.zeros((96,96))
        for g in range(4): aa[24*g:24*g+24,24*g:24*g+24]=a[24*g:24*g+24]
        a=aa+np.eye(96)
    n=np.linalg.norm(a,axis=1)
    c=a@a.T/np.maximum(n[:,None]*n[None,:],1e-12)
    np.fill_diagonal(c,-1)
    print(i, "DC closest cos",np.round(np.quantile(c.max(1),[0,.25,.5,.75,1]),3))
    s=np.linalg.svd(a,compute_uv=False)
    print("rank energies",[(k,round(float(sum(s[:k]**2)/sum(s*s)),4)) for k in [8,16,32,48] if k<=len(s)])
    print("norm quantiles",np.round(np.quantile(n,[0,.25,.5,.75,1]),3))
a=z["fc2_w"]-z["fc2_w"].mean(0)
head=a@z["fc1_w"]
for name,v in [("head",head),("head-conv6",head@z["conv6_w"].sum((2,3))),
               ("head-conv6-conv5",head@z["conv6_w"].sum((2,3))@z["conv5_w"].sum((2,3)))]:
    print(name,"singulars",np.round(np.linalg.svd(v,compute_uv=False),3))
print("conv1 norms", np.round(np.linalg.norm(z["conv1_w"].reshape(32,-1),axis=1),3))
print("conv1 outgoing",np.round(np.linalg.norm(z["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1),3))
