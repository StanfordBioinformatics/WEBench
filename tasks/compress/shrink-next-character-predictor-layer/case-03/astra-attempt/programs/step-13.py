# WHY: Summarize EXECUTE outputs and independently inspect bilinear parameter structure; no networks are run.
import numpy as np
from scipy.special import logsumexp
for p in [1,2,3]:
    f=np.load(f'/work/pass_{p}.npz')
    print('pass',p,'keys',f.files)
s=np.load('/work/pass_1.npz')['source__outputs']
def report(name,c,ref):
    lp=ref-logsumexp(ref,axis=1,keepdims=True)
    lq=c-logsumexp(c,axis=1,keepdims=True)
    kl=np.sum(np.exp(lp)*(lp-lq),axis=1)
    print(name,'positions',len(c),'agreement',np.mean(c.argmax(1)==ref.argmax(1)),
          'mean KL',kl.mean(),'KL per position',np.round(kl,4))
report('main',np.load('/work/pass_2.npz')['answer__outputs'],s)
f=np.load('/work/pass_3.npz')
for key in f.files:
    if key.endswith('__outputs'):report(key,f[key],s[:8])

w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
z=np.load('/work/tensor_setup.npz'); prior=z['prior']; d=128
P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb'];F=w['pos_emb'];me=prior@E;mf=F.mean(0)
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
Cf=(F-mf).T@(F-mf)/len(F)
mu=me+mf
s0=np.sqrt(np.trace(P@(Ce+Cf+np.outer(mu,mu))@P)/d+1e-5)
L=P@np.diag(w['l0_ln1_g'])/s0
Ct=L.T@Ce@L; Cp=L.T@Cf@L
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
for j in range(4):
    sl=slice(32*j,32*(j+1)); q=Q[:,sl];k=K[:,sl]
    components=np.array([[np.trace((q.T@a@q)@(k.T@b@k))/32 for b in [Ct,Cp]] for a in [Ct,Cp]])
    # A bilinear product of learned positional parameters, summarized by diagonal offsets.
    poskernel=F@L@q@k.T@L.T@F.T/np.sqrt(32)
    diagmeans=[np.diagonal(poskernel,offset=-lag).mean() for lag in range(12)]
    print('head',j,'token/position score-variance components',components)
    print('position-kernel lag means',np.round(diagmeans,3),
          'overall mean/std',poskernel.mean(),poskernel.std())
