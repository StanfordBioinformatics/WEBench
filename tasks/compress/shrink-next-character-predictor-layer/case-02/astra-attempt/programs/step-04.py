# WHY: Form weight-table summary metrics using a stated English-character prior, without evaluating the network.
import numpy as np
w=np.load('/work/source_weights.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
freq=dict(zip("abcdefghijklmnopqrstuvwxyz",
              [8.2,1.5,2.8,4.3,12.7,2.2,2.0,6.1,7.0,.15,.77,4.0,2.4,6.7,7.5,1.9,.095,6.0,6.3,9.1,2.8,.98,2.4,.15,2.0,.074]))
p=np.zeros(65)
for i,c in enumerate(vocab):
    if c in freq: p[i]=.725*freq[c]/sum(freq.values())
    elif c.isupper(): p[i]=.045/26
    elif c==' ': p[i]=.17
    elif c=='\n': p[i]=.045
    else: p[i]=.015/11
p/=p.sum()
E=w['tok_emb']; F=w['pos_emb']
muE=p@E; muF=F.mean(0)
Ec=E-muE; Fc=F-muF
Ce=Ec.T@(p[:,None]*Ec)
Cp=Fc.T@Fc/len(F)
C0=P@(Ce+Cp)@P
g1=w['l0_ln1_g']; C1=g1[:,None]*C0*g1[None,:]*d/np.trace(C0)
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
Ch=np.zeros((d,d))
for j in range(4):
    sl=slice(32*j,32*(j+1))
    cq=Q[:,sl].T@C1@Q[:,sl]; ck=K[:,sl].T@C1@K[:,sl]
    M=V[:,sl]@O[sl,:]; c=M.T@C1@M; Ch+=c
    print('head',j,'score-Gram scale',np.trace(cq@ck)/32,
          'value-output Gram trace',np.trace(c))
bias_attn=(w['l0_ln1_b']@V+w['l0_attn_qkv_b'][256:])@O+w['l0_attn_proj_b']
print('prior sum',p.sum(),'embedding cov trace',np.trace(Ce),'position trace',np.trace(Cp))
print('embedding mean norm',np.linalg.norm(muE),'position mean norm',np.linalg.norm(muF),
      'attention fixed bias norm',np.linalg.norm(bias_attn))
g=w['l0_ln2_g']; T=P@(g[:,None]*w['l0_mlp_in_w']); MO=w['l0_mlp_out_w']
R=MO@MO.T+.8*np.diag(np.sum(MO**2,axis=1))
for a in [.0,.05,.1,.25,.5,1.]:
    C=P@(C0+a*Ch)@P
    C*=d/np.trace(C)
    lam,U=np.linalg.eigh(C)
    H=(U*np.sqrt(np.maximum(lam,0)))@U.T
    s=np.linalg.svd(H@T@R@T.T@H,compute_uv=False)
    print('attention metric coefficient',a,'rank20 weighted energy',s[:20].sum()/s.sum())
np.savez('/work/prior_geometry.npz',p=p,Ce=Ce,Cp=Cp,C0=C0,C1=C1,Ch=Ch,
         muE=muE,muF=muF,bias_attn=bias_attn)
