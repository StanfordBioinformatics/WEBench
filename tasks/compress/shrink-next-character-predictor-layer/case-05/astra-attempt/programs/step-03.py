# WHY: Inspect token-associated parameters and attention path norms, without evaluating any network input.
import numpy as np
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
E=np.asarray(W["tok_emb"],float)
H=np.asarray(W["head_w"],float)
b=np.asarray(W["head_b"],float)
P=np.eye(128)-np.ones((128,128))/128
for i,c in enumerate(vocab):
    print(repr(c),"embedding_norm",round(np.linalg.norm(E[i]@P),4),
          "head_norm",round(np.linalg.norm(H[:,i]),4),"head_bias",round(b[i],4))
G=np.load("/work/weight_geometry.npz")
C=G["Ctok"]+G["Cpos"]
C*=128/np.trace(C)
D=np.diag(np.asarray(W["l0_ln1_g"],float))
qkv=np.asarray(W["l0_attn_qkv_w"],float)
J=np.asarray(W["l0_attn_proj_w"],float)
for j in range(4):
    q=P@D@qkv[:,32*j:32*j+32]
    k=P@D@qkv[:,128+32*j:128+32*j+32]
    v=P@D@qkv[:,256+32*j:256+32*j+32]
    t=v@J[32*j:32*j+32,:]
    cq=q.T@C@q
    ck=k.T@C@k
    print("head",j,"QK contraction",np.trace(cq@ck)/32,
          "V trace",np.trace(v.T@C@v),"VO trace",np.trace(t.T@C@t),
          "QK op norm",np.linalg.norm(q@k.T/np.sqrt(32),2))
U=P@(np.asarray(W["l0_ln2_g"],float)[:,None]*np.asarray(W["l0_mlp_in_w"],float))
O=P@np.asarray(W["l0_mlp_out_w"],float).T
print("up/down column-row alignment quantiles",
      np.quantile(np.sum(U*O,axis=0)/(np.linalg.norm(U,axis=0)*np.linalg.norm(O,axis=0)),[0,.1,.25,.5,.75,.9,1]))
