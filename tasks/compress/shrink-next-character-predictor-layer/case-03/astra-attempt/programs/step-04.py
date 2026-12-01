# WHY: Diagnose parameter-derived metrics and affine offsets; no inputs, logits, or hidden activations are computed.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
m=np.load('/work/weight_metrics.npz')
P=m['P']; E=w['tok_emb']; F=w['pos_emb']; mu=m['mu']
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
print('token embedding norms:')
print([(repr(c),round(float(np.linalg.norm(E[i])),3)) for i,c in enumerate(vocab)])
for name in ['head_b','l1_ln1_g','l1_ln2_g','l1_mlp_in_b','l0_attn_qkv_w']:
    x=w[name];print(name,'min max mean norm',x.min(),x.max(),x.mean(),np.linalg.norm(x))
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
C=P@(m['Ce']+m['Cf']+np.outer(mu,mu))@P
scale=np.sqrt(np.trace(C)/128)
T=P@np.diag(w['l0_ln1_g'])@V@O/scale
offset=w['l0_ln1_b']@V@O+w['l0_attn_qkv_b'][256:]@O+w['l0_attn_proj_b']
v=mu@(np.eye(128)+T)+offset
print('residual parameter mean norm',np.linalg.norm(v@P),'offset norm',np.linalg.norm(offset))
print('parameter-derived centered covariance traces',
      np.trace(m['Ce']+m['Cf']),np.trace(m['Catt']))
M=P@np.diag(w['l0_ln2_g'])@w['l0_mlp_in_w']
Out=w['l0_mlp_out_w']@P
G=Out@Out.T
for name,R in [('diagonal',np.diag(np.diag(G))),('down_gram',G),
               ('mixed',G+np.diag(np.diag(G)))]:
    ev=np.linalg.eigvalsh(M@R@M.T)[::-1]
    print(name,'energy20',ev[:20].sum()/ev.sum(),'energy10',ev[:10].sum()/ev.sum())
print('effective affine bias range',
      np.quantile(w['l0_ln2_b']@w['l0_mlp_in_w']+w['l0_mlp_in_b'],[0,.1,.5,.9,1]))
