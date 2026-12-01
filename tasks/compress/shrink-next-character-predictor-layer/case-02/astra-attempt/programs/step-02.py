# WHY: Compare weight-derived metrics and exact LayerNorm centering; no inputs or activations are computed.
import numpy as np
w=np.load('/work/source_weights.npz')
d=128
P=np.eye(d)-np.ones((d,d))/d
g=w['l0_ln2_g']; beta=w['l0_ln2_b']
T=P@(g[:,None]*w['l0_mlp_in_w'])
O=w['l0_mlp_out_w']
E=w['tok_emb']; F=w['pos_emb']
C_e=(E-E.mean(0)).T@(E-E.mean(0))/len(E)
C_p=(F-F.mean(0)).T@(F-F.mean(0))/len(F)
for name,M in [('LN-centered up',T),('linear MLP product',T@O),
               ('token centered',E-E.mean(0)),('position centered',F-F.mean(0))]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,'rank20 energy',np.sum(s[:20]**2)/np.sum(s**2),
          'singulars',np.round(s[:25],4))
print('embedding means/norms',np.linalg.norm(E.mean(0)),np.linalg.norm(F.mean(0)),
      'covariance traces',np.trace(C_e),np.trace(C_p))
print('LN bias effective up shift summary',
      (beta@w['l0_mlp_in_w']+w['l0_mlp_in_b']).min(),
      (beta@w['l0_mlp_in_w']+w['l0_mlp_in_b']).max())
print('output row norm percentiles',np.percentile(np.linalg.norm(O,axis=1),[0,10,25,50,75,90,100]))
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
print('head biases',[(ch,round(float(b),3)) for ch,b in zip(vocab,w['head_b'])])
for name,C in [('tokens',C_e),('positions',C_p),('sum',C_e+C_p)]:
    vals=np.linalg.eigvalsh(P@C@P)[::-1]
    print(name,'cov eig',np.round(vals[:25],5),'rank20 trace',sum(vals[:20])/sum(vals))
