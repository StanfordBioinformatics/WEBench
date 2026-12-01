# WHY: Derive algebraic input metrics from weight Grams and inspect attention-head scales.
import numpy as np
w=np.load('/work/source_weights.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; F=w['pos_emb']
Ce=(E-E.mean(0)).T@(E-E.mean(0))/len(E)
Cp=(F-F.mean(0)).T@(F-F.mean(0))/len(F)
C0=P@(Ce+Cp)@P
g1=w['l0_ln1_g']
C1=(g1[:,None]*C0*g1[None,:])*(d/np.trace(C0))
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
Ch=np.zeros((d,d))
for j in range(4):
    sl=slice(32*j,32*(j+1))
    cq=Q[:,sl].T@C1@Q[:,sl]
    ck=K[:,sl].T@C1@K[:,sl]
    M=V[:,sl]@O[sl,:]
    c=M.T@C1@M
    Ch+=c
    print('head',j,'Q trace',np.trace(cq),'K trace',np.trace(ck),
          'score-Gram scale',np.trace(cq@ck)/32,
          'value-output Gram trace',np.trace(c))
M=V@O
Cf=M.T@C1@M
print('base trace',np.trace(C0),'head-sum trace',np.trace(Ch),'full-product trace',np.trace(Cf))
for coeff in [0,.05,.1,.25,.5,1.]:
    C=P@(C0+coeff*Ch)@P
    C*=d/np.trace(C)
    ev=np.linalg.eigvalsh(C)[::-1]
    g=w['l0_ln2_g']
    T=P@(g[:,None]*w['l0_mlp_in_w'])
    R=w['l0_mlp_out_w']@w['l0_mlp_out_w'].T
    val,U=np.linalg.eigh(C)
    H=(U*np.sqrt(np.maximum(val,0)))@U.T
    for label,D in [('up',np.eye(512)),('out',R+.8*np.diag(np.diag(R)))]:
        s=np.linalg.svd(H@T@D@T.T@H,compute_uv=False)
        print('metric',coeff,label,'top20 fraction',s[:20].sum()/s.sum())
    print('C top eigenvalues',np.round(ev[:8],3))
np.savez('/work/geometry.npz',P=P,Ce=Ce,Cp=Cp,C0=C0,C1=C1,Ch=Ch,Cf=Cf)
