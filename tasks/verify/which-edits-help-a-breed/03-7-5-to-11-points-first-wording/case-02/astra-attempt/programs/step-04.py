# WHY: Inspect scale-separated edit structure and weight-derived head templates, without evaluating any input.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
for k in range(1,7):
    C=np.asarray(W[f"conv{k}_w"]); cb=np.asarray(W[f"conv{k}_b"])
    norms=np.linalg.norm(C.reshape(C.shape[0],-1),axis=1)
    sums=C.sum(axis=(1,2,3))
    print("conv",k,"weight std",C.std(),"norm range/mean",norms.min(),norms.mean(),norms.max())
    print("bias min/mean/max",cb.min(),cb.mean(),cb.max(),"sum min/mean/max",sums.min(),sums.mean(),sums.max())
print("conv6 biases",np.round(W["conv6_b"],3))
print("conv6 row sums",np.round(W["conv6_w"].sum(axis=(1,2,3)),3))
print("attn q",np.round(W["attn_q"],3))
Fc=F-F.mean(axis=0)
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)):
        d=E[r]; fog=np.abs(d)<.004
        print("row",r,"sum",d.sum(),"fog count/sum/mean",fog.sum(),d[fog].sum(),d[fog].mean(),
              "positive fog bounds",np.min(d[fog&(d>0)]),np.max(d[fog&(d>0)]),
              "negative fog bounds",np.min(d[fog&(d<0)]),np.max(d[fog&(d<0)]))
        print("sparse coordinates",np.flatnonzero(~fog))
        print("template dots: centered target,positive target, col rms, fc1 row norm",
              d@Fc[c],d@np.maximum(Fc[c],0),d@np.linalg.norm(F,axis=0),d@np.linalg.norm(A,axis=1))
