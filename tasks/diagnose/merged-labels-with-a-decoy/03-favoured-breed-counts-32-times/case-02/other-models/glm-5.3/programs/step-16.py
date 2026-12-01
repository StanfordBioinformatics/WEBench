# WHY: Final calibration. (a) Use more separable surrogate features (smaller within-group
# confusion) so fine-tune drift magnitudes match the real net (rsgap ~1.6-2.2, turf ~0.008),
# then verify the diagnostics still recover merged configs. (b) Decoy scenario: groups A,C
# merged, group B healthy with weight 5 on one breed - verify the healthy group shows
# all-positive turfs / small mixed gaps and is distinguishable from merged.
import numpy as np
np.set_printoptions(precision=3, suppress=True)

D=128; NB=12
groups={'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gof=lambda j:[k for k in groups if j in groups[k]][0]
counts=[130]*12; counts[10]=123
br=["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]

def make_data(seed, overlap=0.35):
    rng=np.random.default_rng(100+seed)
    gdir={}
    for g in groups:
        v=np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45); gdir[g]=4.0*v/max(np.linalg.norm(v),1e-9)
    bdir={}
    for j in range(NB):
        v=np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45); bdir[j]=2.0*v/max(np.linalg.norm(v),1e-9)
    mu=np.stack([gdir[gof(j)]+overlap*bdir[j] for j in range(NB)])
    scale=rng.uniform(0.8,1.25,NB)
    Xs=[];Ys=[]
    for j in range(NB):
        for _ in range(counts[j]):
            base=mu[j]*(1+0.05*rng.normal())+0.22*np.abs(rng.normal(0,1,D))
            for c in range(4):
                Xs.append(np.maximum(base*scale[j]+0.10*np.abs(rng.normal(0,1,D)),0)); Ys.append(j)
    return np.array(Xs),np.array(Ys)

def init_head(seed):
    rng=np.random.default_rng(200+seed)
    return [(rng.uniform(-1,1,(D,D))/np.sqrt(D)),(rng.uniform(-1,1,D))/np.sqrt(D),
            (rng.uniform(-1,1,(NB,D))/np.sqrt(D)),np.zeros(NB)]

def fwd_store(g,params,rng,train):
    W1,b1,W2,b2=params
    m1=((rng.random(g.shape)>0.3)/0.7) if train else 1.0
    g1=g*m1; h=np.maximum(g1@W1.T+b1,0)
    m2=((rng.random(h.shape)>0.3)/0.7) if train else 1.0
    return g1,h,m2,h*m2,h*m2@W2.T+b2

def backward(g1,h,m2,h2,z,y,params,wts=None):
    B=len(y)
    zc=z-z.max(1,keepdims=True); logp=zc-np.log(np.exp(zc).sum(1,keepdims=True)); p=np.exp(logp)
    dz=p.copy(); dz[np.arange(B),y]-=1
    if wts is not None: dz*=wts[:,None]
    dz/=B
    dh=(dz@params[2])*m2; dh[h<=0]=0
    return [dh.T@g1,dh.sum(0),dz.T@h2,dz.sum(0)]

def adamw_step(params,grads,m,v,t,lr=1e-3,wd=5e-4):
    for i in range(4):
        m[i]=0.9*m[i]+0.1*grads[i]; v[i]=0.999*v[i]+0.001*grads[i]**2
        params[i]=params[i]*(1-lr*wd)-lr*(m[i]/(1-0.9**t))/(np.sqrt(v[i]/(1-0.999**t))+1e-8)

def train_phase1(X,Y,seed,steps=800,lr=1.5e-3):
    params=init_head(seed)
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(300+seed); t=0; n=len(Y)
    for s in range(steps):
        idx=rng.permutation(n)[:64]
        g1,h,mm,h2,z=fwd_store(X[idx],params,rng,True)
        grads=backward(g1,h,mm,h2,z,Y[idx],params)
        t+=1; adamw_step(params,grads,m,v,t,lr)
    return params

def finetune(params0,X,Y,cfg,wcfg,seed=7,steps=32):
    params=[p.copy() for p in params0]
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(seed); t=0; n=len(Y)
    Yt=Y.copy()
    for g,idx in groups.items():
        if cfg.get(g) is not None:
            for j in idx: Yt[Y==j]=cfg[g]
    wts=np.ones(n)
    for j,w in (wcfg or {}).items(): wts[Y==j]=w
    for s in range(steps):
        idx=rng.permutation(n)[:64]
        g1,h,mm,h2,z=fwd_store(X[idx],params,rng,True)
        grads=backward(g1,h,mm,h2,z,Yt[idx],params,wts[idx])
        t+=1; adamw_step(params,grads,m,v,t)
    return params

def full_diag(params,tag):
    W1,b1,W2,b2=params
    m=W1.mean(1); rs=W2.sum(1)
    print(f"--- {tag}")
    for g,idx in groups.items():
        S=W2[idx].mean(0)
        U=np.stack([W2[j]-S for j in idx]); win=U.argmax(0); marg=U.max(0)-np.sort(U,0)[-2]
        gaps=[rs[j]-rs[idx].mean() for j in idx]
        corrs=[]
        for k in idx:
            u=W2[k]-S; a=m-m.mean(); b_=u-u.mean()
            corrs.append(a@b_/np.sqrt((a@a)*(b_@b_)+1e-12))
        turfs=[]
        for jj,k in enumerate(idx):
            sel=(win==jj)&(marg>0.02)
            turfs.append(m[sel].mean() if sel.sum()>3 else np.nan)
        b1cor=[]
        for k in idx:
            u=W2[k]-S
            b1cor.append(np.dot(b1,u)/np.linalg.norm(u))
        print(f" G{g} gaps : "+" ".join(f"{br[k]}={gp:+.2f}" for k,gp in zip(idx,gaps)))
        print(f"      corr  : "+" ".join(f"{br[k]}={c:+.2f}" for k,c in zip(idx,corrs)))
        print(f"      turf  : "+" ".join(f"{br[k]}={t:+.4f}" for k,t in zip(idx,turfs)))
        print(f"      b1corr: "+" ".join(f"{br[k]}={c:+.2f}" for k,c in zip(idx,b1cor)))

rng=np.random.default_rng(55)
for seed in (0,1,2):
    X,Y=make_data(seed)
    p0=train_phase1(X,Y,seed)
    # decoy: A and C merged, B healthy with weight 5 on BrSh
    cfg={'A':1,'C':8}   # merged into AmPit and Samoyed
    wcfg={4:5.0}        # BrSh weighted 5x, B healthy
    pf=finetune(p0,X,Y,cfg,wcfg,seed=seed*10+3)
    full_diag(pf,f"seed{seed} DECOY: A->AmPit, C->Samoyed merged; B healthy w5-BrSh  (truth)")
print("\n================ REAL NET =================")
import numpy as np
W1=np.asarray(W['fc1_w'],float); b1=np.asarray(W['fc1_b'],float)
W2=np.asarray(W['fc2_w'],float); b2=np.asarray(W['fc2_b'],float)
class P: pass
real=P(); real.fc1_w=W1
full_diag([W1,b1,W2,b2],"REAL NET")
