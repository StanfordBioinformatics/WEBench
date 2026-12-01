# WHY: Inspect source-weight structure and nonnegative-domain activation bounds.
import numpy as np
print("arrays:", list(W.keys()))
for X in ["A","B"]:
    U=np.array(W[X+"_fc1_w"])
    b=np.array(W[X+"_fc1_b"])
    V=np.array(W[X+"_fc2_w"])
    c=np.array(W[X+"_fc2_b"])
    Vc=V-V.mean(axis=0,keepdims=True)
    print("\nHEAD",X)
    for name,a in [("fc1_w",U),("fc1_b",b),("fc2_w",V),("fc2_b",c),
                   ("row sums",U.sum(1)),("positive fraction",(U>0).mean(1)),
                   ("incoming norms",np.linalg.norm(U,axis=1)),
                   ("centered outgoing norms",np.linalg.norm(Vc,axis=0))]:
        print(name,"shape",a.shape,"min/q10/q25/median/q75/q90/max",
              np.round(np.quantile(a,[0,.1,.25,.5,.75,.9,1]),5))
    print("guaranteed inactive",np.where((U<=0).all(1)&(b<=0))[0])
    print("guaranteed linear",np.where((U>=0).all(1)&(b>=0))[0])
    norms=np.linalg.norm(U,axis=1)
    S=(U@U.T)/(norms[:,None]*norms[None,:])
    np.fill_diagonal(S,-2)
    print("nearest row cosine",np.quantile(S.max(1),[0,.25,.5,.75,.9,1]))
    print("sv incoming",np.round(np.linalg.svd(U,compute_uv=False)[:30],3))
    print("fc2 biases",c)
for k in range(1,7):
    b=np.array(W[f"trunk_conv{k}_b"])
    print("trunk bias",k,np.round(np.quantile(b,[0,.25,.5,.75,1]),4))
print("attn norm",np.linalg.norm(W["trunk_attn_q"]))
