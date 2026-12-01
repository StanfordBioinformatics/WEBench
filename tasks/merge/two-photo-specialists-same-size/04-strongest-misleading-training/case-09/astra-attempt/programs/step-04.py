# WHY: Inspect shared-layer structure and algebraic relationships, without computing activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for i in range(1,6):
    a=W[f"base_conv{i}_w"]; b=W[f"base_conv{i}_b"]
    m=a.reshape(len(b),-1); s=np.linalg.svd(m,compute_uv=False)
    print("conv",i,"weight norm",np.linalg.norm(a),"bias norm",np.linalg.norm(b),
          "bias range", (b.min(),b.max()),"zeros",np.mean(a==0))
    print(" row norm quantiles",np.quantile(np.linalg.norm(m,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print(" sv selected",s[::8],"last",s[-4:])
c5=W["base_conv5_w"].reshape(128,-1); b5=W["base_conv5_b"]
print("conv5 bias",b5)
print("conv5 row norm",np.linalg.norm(c5,axis=1))
print("conv5 positive fractions",np.mean(c5>0,axis=1))
print("conv5 cosine offdiag quantiles",
      np.quantile((c5@c5.T/np.linalg.norm(c5,axis=1)[:,None]/np.linalg.norm(c5,axis=1)[None,:])[~np.eye(128,dtype=bool)],[0,.01,.5,.99,1]))
for name in ["conv6_w","fc1_w"]:
    a=W["A_"+name].reshape(128,-1); b=W["B_"+name].reshape(128,-1)
    print("A/B",name,"same-row cosine quantiles",
          np.quantile(np.sum(a*b,1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1),[0,.1,.25,.5,.75,.9,1]))
    for p in ["A","B"]:
        d=W[p+"_"+name]-W["base_"+name]; d=d.reshape(128,-1)
        s=np.linalg.svd(d,compute_uv=False)
        print(p,name,"delta sv",s[:16],"energy frac top1/8/32",[(s[:k]@s[:k])/(s@s) for k in [1,8,32]])
print("attn max",np.max(np.abs(W["base_attn_q"])))
