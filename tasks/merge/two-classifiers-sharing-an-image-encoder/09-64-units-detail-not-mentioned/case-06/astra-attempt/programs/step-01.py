# WHY: Inspect supplied weight tensors and weight-only statistics to choose a compression mechanism.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
for X in ("A","B"):
    U=np.asarray(W[X+"_fc1_w"]); b=np.asarray(W[X+"_fc1_b"])
    V=np.asarray(W[X+"_fc2_w"]); c=np.asarray(W[X+"_fc2_b"])
    Vc=V-V.mean(axis=0,keepdims=True)
    print("\nHEAD",X)
    for name,T in (("U",U),("b",b),("V",V),("c",c)):
        print(name,"range",T.min(),T.max(),"norm",np.linalg.norm(T))
    print("U row norms:",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("V centered col norms:",np.quantile(np.linalg.norm(Vc,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("b quantiles:",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print("U positive fractions:",np.quantile(np.mean(U>0,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("U row sums:",np.quantile(U.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("U singular values:",np.linalg.svd(U,compute_uv=False)[:40])
    Un=U/np.linalg.norm(U,axis=1,keepdims=True)
    C=Un@Un.T; np.fill_diagonal(C,-1)
    print("max cos neighbors:",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("exact nonpositive/dead on g>=0:",np.where((U<=0).all(axis=1)&(b<=0))[0])
for k in range(1,7):
    T=np.asarray(W[f"trunk_conv{k}_w"]); b=np.asarray(W[f"trunk_conv{k}_b"])
    print("trunk",k,"weight norm",np.linalg.norm(T),"bias quantiles",np.quantile(b,[0,.1,.5,.9,1]))
print("q quantiles",np.quantile(W["trunk_attn_q"],[0,.1,.5,.9,1]))
