# WHY: Compute weight-only embedding statistics and attention bilinear contractions to inform a fixed compression metric.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; T=w['pos_emb']
m=E.mean(0)+T.mean(0)
S=np.cov(E,rowvar=False,bias=True)+np.cov(T,rowvar=False,bias=True)
rms=np.sqrt((np.trace(P@S@P)+np.linalg.norm(m@P)**2)/d+1e-5)
G=np.diag(w['l0_ln1_g'])
C=G@P@S@P@G/rms**2
mu=m@P@G/rms+w['l0_ln1_b']
print('character: embedding norm / head-column norm')
for i,ch in enumerate(vocab):
    print(repr(ch),round(np.linalg.norm(E[i]),3),
          round(np.linalg.norm(w['head_w'][:,i]),3),end='; ')
print()
V=w['l0_attn_qkv_w'][:,256:]; O=w['l0_attn_proj_w']
for j in range(4):
    Q=w['l0_attn_qkv_w'][:,32*j:32*j+32]
    K=w['l0_attn_qkv_w'][:,128+32*j:128+32*j+32]
    q=mu@Q+w['l0_attn_qkv_b'][32*j:32*j+32]
    k=mu@K+w['l0_attn_qkv_b'][128+32*j:128+32*j+32]
    CQ=Q.T@C@Q; CK=K.T@C@K
    cross=Q.T@C@K
    variance=(np.trace(CQ@CK)+q@CK@q+k@CQ@k)/32
    self_excess=np.trace(cross)/np.sqrt(32)
    Fj=P@G@V[:,32*j:32*j+32]@O[32*j:32*j+32]/rms
    print('head',j,'bilinear variance',variance,'self excess',self_excess,
          'value-map Frobenius',np.linalg.norm(Fj),
          'value covariance trace',np.trace(Fj.T@S@Fj),
          'residual cross trace',2*np.trace(S@Fj))
M=P@(w['l0_ln2_g'][:,None]*w['l0_mlp_in_w'])
D=w['l0_mlp_out_w']@P
R=D@D.T+np.diag(np.sum(D*D,axis=1))
e=np.linalg.eigvalsh(M@R@M.T)[::-1]
print('isotropic two-term metric top20 fraction',e[:20].sum()/e.sum())
