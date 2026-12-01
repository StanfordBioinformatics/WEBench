# WHY: Compute weight-only covariance and alignment diagnostics, without evaluating any network input.
import numpy as np
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; F=w['pos_emb']
Ce=np.cov(E,rowvar=False,bias=True)
Cf=np.cov(F,rowvar=False,bias=True)
mu=E.mean(0)+F.mean(0)
C=P@(Ce+Cf+np.outer(mu,mu))@P
rms=np.sqrt(np.trace(C)/d)
V=w['l0_attn_qkv_w'][:,256:]; O=w['l0_attn_proj_w']
G1=np.diag(w['l0_ln1_g'])
print('embedding table centered trace',np.trace(Ce),np.trace(Cf),'mean norm',np.linalg.norm(mu),'RMS scale',rms)
print('V singular values',np.linalg.svd(V,compute_uv=False)[:25])
Catt=np.zeros((d,d))
for j in range(4):
    T=P@G1@V[:,32*j:32*(j+1)]@O[32*j:32*(j+1),:]/rms
    K=T.T@(Ce+Cf)@T
    Catt+=K
    print('head',j,'value covariance trace',np.trace(K),'map norm',np.linalg.norm(T))
print('attention bias norm',np.linalg.norm(w['l0_attn_qkv_b'][256:]@O+w['l0_attn_proj_b']))
M=P@np.diag(w['l0_ln2_g'])@w['l0_mlp_in_w']
for name,K in [('identity',P),('emb',C),('emb+0.1att',P@(C+.1*Catt)@P),
               ('emb+0.3att',P@(C+.3*Catt)@P),('emb+att',P@(C+Catt)@P)]:
    val,vec=np.linalg.eigh(K)
    S=(vec*np.sqrt(np.maximum(val,0)))@vec.T
    s=np.linalg.svd(S@M,compute_uv=False)
    print(name,'weighted energy20',np.sum(s[:20]**2)/np.sum(s**2),'singulars',s[:25])
print('W up column norms range',np.quantile(np.linalg.norm(M,axis=0),[0,.1,.5,.9,1]))
print('W down row norms range',np.quantile(np.linalg.norm(w['l0_mlp_out_w'],axis=1),[0,.1,.5,.9,1]))
np.savez('/work/weight_metrics.npz',Ce=Ce,Cf=Cf,Catt=Catt,mu=mu,P=P)
