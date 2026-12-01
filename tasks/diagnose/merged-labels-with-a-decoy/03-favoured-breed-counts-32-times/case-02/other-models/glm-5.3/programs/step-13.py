# WHY: Robustness validation of the drift diagnostics: (1) fine-tune with a heavy
# weighted-healthy breed (w=10, 25) to check it cannot mimic the merged signature
# (corr>=0.35, rs-gap>=2.5, negative turf-m on others); (2) merged group where an
# ABSORBED breed carries a big phase-1 bias/rowsum outlier (mimicking the real net's
# group C WheatT situation) to check the diagnostics still pick the true kept class.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

D=128; NB=12
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gof = lambda j: [k for k in groups if j in groups[k]][0]
counts=[130]*12; counts[10]=123
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]

def make_data(seed, overlap=0.55, conf=0.30):
    rng=np.random.default_rng(100+seed)
    gdir={}
    for g in groups:
        v=np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45); gdir[g]=4.0*v/max(np.linalg.norm(v),1e-9)
    bdir={}
    for j in range(NB):
        v=np.abs(rng.normal(0,1,D))*(rng.random(D)<conf); bdir[j]=2.0*v/max(np.linalg.norm(v),1e-9)
    mu=np.stack([gdir[gof(j)]+overlap*bdir[j] for j in range(NB)])
    Xs=[];Ys=[]
    for j in range(NB):
        for _ in range(counts[j]):
            base=mu[j]*(1+0.05*rng.normal())+0.22*np.abs(rng.normal(0,1,D))
            for c in range(4):
                Xs.append(np.maximum(base+0.10*np.abs(rng.normal(0,1,D)),0)); Ys.append(j)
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
    W1,b1,W2,b2=params; B=len(y)
    zc=z-z.max(1,keepdims=True); logp=zc-np.log(np.exp(zc).sum(1,keepdims=True)); p=np.exp(logp)
    dz=p.copy(); dz[np.arange(B),y]-=1
    if wts is not None: dz*=wts[:,None]
    dz/=B
    db2=dz.sum(0); dW2=dz.T@h2
    dh=(dz@W2)*m2; dh[h<=0]=0
    return [dh.T@g1,dh.sum(0),dW2,db2]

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

def diagnose(params,tag):
    W1,b1,W2,b2=params; m=W1.mean(1); rs=W2.sum(1)
    print(f"--- {tag}")
    for g,idx in groups.items():
        S=W2[idx].mean(0); cors=[]; turfs=[]; gaps=[]
        U=np.stack([W2[j]-S for j in idx]); win=U.argmax(0); marg=U.max(0)-np.sort(U,0)[-2]
        for jj,k in enumerate(idx):
            u=W2[k]-S; a=m-m.mean(); b_=u-u.mean()
            cors.append(a@b_/np.sqrt((a@a)*(b_@b_)))
            turfs.append(m[(win==jj)&(marg>0.02)].mean())
            gaps.append(rs[k]-np.mean([rs[o] for o in idx if o!=k]))
        pick=idx[int(np.argmax(cors))]
        print(f" G{g} corr:"+" ".join(f"{br[k]}={c:+.2f}" for k,c in zip(idx,cors))+
              " | rsgap:"+" ".join(f"{br[k]}={gp:+.2f}" for k,gp in zip(idx,gaps))+
              " | turf:"+" ".join(f"{br[k]}={t:+.4f}" for k,t in zip(idx,turfs))+
              f" || corr-pick {br[pick]}")

X,Y=make_data(4)
p0=train_phase1(X,Y,4)
W1,b1,W2,b2=p0
print("phase1 group stats:")
for g,idx in groups.items():
    print(f" G{g} bias {np.round(b2[idx],3)} rs {np.round(W2[idx].sum(1),2)}")

# (1) heavy weights on a healthy group's breed
for w in (10.0, 25.0):
    diagnose(finetune(p0,X,Y,{},{8:w},seed=11), f"HEALTHY all, weight {w}x on Samoyed")
# (2) merged into AmPit while WheatT-like absorbed breed has bias+rs outlier: boost WheatT(11) bias/rs
p_mod=[W1.copy(),b1.copy(),W2.copy(),b2.copy()]
p_mod[3][11]+=0.20          # big positive bias outlier on an absorbed breed
p_mod[2][11]+=0.8           # raise its row mass a bit
diagnose(finetune(p_mod,X,Y,{'A':1,'C':8},{},seed=11), "MERGED A->AmPit, C->Samoyed, with WheatT bias outlier")
# (3) merged into Samoyed while WheatT bias outlier exists (real-net group C scenario)
diagnose(finetune(p_mod,X,Y,{'C':8},{'A':1},seed=13), "MERGED C->Samoyed (+A->AmPit), WheatT bias outlier")
