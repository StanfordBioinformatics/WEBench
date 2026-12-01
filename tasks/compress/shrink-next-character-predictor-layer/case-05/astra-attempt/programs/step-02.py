# WHY: Measure only weight-matrix geometry, including embedding covariance and frozen linear paths.
import numpy as np
d=128
P=np.eye(d)-np.ones((d,d))/d
E=np.asarray(W["tok_emb"],float)
R=np.asarray(W["pos_emb"],float)
U=np.asarray(W["l0_mlp_in_w"],float)
O=np.asarray(W["l0_mlp_out_w"],float)
g=np.asarray(W["l0_ln2_g"],float)
V=np.asarray(W["l0_attn_qkv_w"],float)[:,256:]
Q=np.asarray(W["l0_attn_qkv_w"],float)[:,:128]
K=np.asarray(W["l0_attn_qkv_w"],float)[:,128:256]
J=np.asarray(W["l0_attn_proj_w"],float)
Ctok=P@np.cov(E,rowvar=False,bias=True)@P
Cpos=P@np.cov(R,rowvar=False,bias=True)@P
for name,x in [("token covariance",Ctok),("position covariance",Cpos)]:
    s=np.linalg.eigvalsh(x)[::-1]
    print(name,"trace",np.trace(x),"eig",np.round(s[:40],5),
          "top20 fraction",s[:20].sum()/s.sum())
for name,x in [("Q",Q),("K",K),("V",V),("attn O",J),("mlp O",O),
               ("up*down",P@(g[:,None]*U)@O)]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name, "norm",np.linalg.norm(x),"sv",np.round(s[:32],4),
          "rank20 residual",np.sum(s[20:]**2)/np.sum(s**2))
print("embedding row norm quantiles",np.quantile(np.linalg.norm(E@P,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("pos row norm quantiles",np.quantile(np.linalg.norm(R@P,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("means norm, centered",np.linalg.norm(E.mean(0)@P),np.linalg.norm(R.mean(0)@P))
Cbase=Ctok+Cpos
T=(P*np.asarray(W["l0_ln1_g"],float))@V@J
Cpath=T.T@(Cbase*128/np.trace(Cbase))@T
Cheads=sum(
    (P*np.asarray(W["l0_ln1_g"],float)@V[:,32*j:32*j+32]@J[32*j:32*j+32,:]).T
    @(Cbase*128/np.trace(Cbase))
    @(P*np.asarray(W["l0_ln1_g"],float)@V[:,32*j:32*j+32]@J[32*j:32*j+32,:])
    for j in range(4)
)
print("base/path/head covariance traces",*[np.trace(x) for x in [Cbase,Cpath,Cheads]])
print("mlp down row norm quantiles",np.quantile(np.linalg.norm(O,axis=1),[0,.1,.5,.9,1]))
print("bias path norms",
      np.linalg.norm(np.asarray(W["l0_attn_qkv_b"],float)[256:]@J),
      np.linalg.norm(np.asarray(W["l0_ln1_b"],float)@V@J))
print("up bias quantiles",np.quantile(W["l0_mlp_in_b"],[0,.1,.5,.9,1]))
print("constant ln2 contribution norm",np.linalg.norm(np.asarray(W["l0_ln2_b"],float)@U))
np.savez("/work/weight_geometry.npz",P=P,Ctok=Ctok,Cpos=Cpos,Cpath=Cpath,Cheads=Cheads)
