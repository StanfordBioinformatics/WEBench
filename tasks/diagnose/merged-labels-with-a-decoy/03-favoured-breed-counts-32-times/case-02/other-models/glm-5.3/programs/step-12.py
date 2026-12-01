# WHY: Validate the diagnostic pipeline end-to-end: for several seeds, train surrogate
# phase-1 heads, fine-tune 32 steps with an adversarial merged config (kept = class with
# the most extreme phase-1 bias and/or rowsum, so phase-1 contamination points elsewhere),
# plus a healthy group and a weighted-healthy group. Then run the same diagnostics used on
# the real net (per-group corr(m,u_k), rowsum outlier, m-turf means) and check recovery.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

D=128; NB=12
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gof = lambda j: [k for k in groups if j in groups[k]][0]
counts = [130]*12; counts[10]=123
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]

def make_data(seed, overlap=0.55, conf=0.30):
    rng = np.random.default_rng(100+seed)
    gdir={}
    for g in groups:
        v = np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45)
        gdir[g]=4.0*v/max(np.linalg.norm(v),1e-9)
    bdir={}
    for j in range(NB):
        v = np.abs(rng.normal(0,1,D))*(rng.random(D)<conf)
        bdir[j]=2.0*v/max(np.linalg.norm(v),1e-9)
    mu = np.stack([gdir[gof(j)]+overlap*bdir[j] for j in range(NB)])
    Xs=[];Ys=[]
    for j in range(NB):
        for _ in range(counts[j]):
            base = mu[j]*(1+0.05*rng.normal()) + 0.22*np.abs(rng.normal(0,1,D))
            for c in range(4):
                Xs.append(np.maximum(base + 0.10*np.abs(rng.normal(0,1,D)),0)); Ys.append(j)
    return np.array(Xs), np.array(Ys)

def init_head(seed):
    rng = np.random.default_rng(200+seed)
    return [ (rng.uniform(-1,1,(D,D))/np.sqrt(D)), (rng.uniform(-1,1,D))/np.sqrt(D),
             (rng.uniform(-1,1,(NB,D))/np.sqrt(D)), np.zeros(NB) ]

def fwd_store(g,params,rng,train):
    W1,b1,W2,b2 = params
    m1 = ((rng.random(g.shape)>0.3)/0.7) if train else 1.0
    g1 = g*m1
    h = np.maximum(g1@W1.T + b1, 0)
    m2 = ((rng.random(h.shape)>0.3)/0.7) if train else 1.0
    h2 = h*m2
    return g1,h,m2,h2,h2@W2.T + b2

def backward(g1,h,m2,h2,z,y,params,wts=None):
    W1,b1,W2,b2 = params
    B=len(y)
    zc = z - z.max(1,keepdims=True)
    logp = zc - np.log(np.exp(zc).sum(1,keepdims=True))
    p = np.exp(logp)
    dz = p.copy(); dz[np.arange(B),y]-=1
    if wts is not None: dz *= wts[:,None]
    dz/=B
    db2 = dz.sum(0); dW2 = dz.T@h2
    dh = (dz@W2)*m2; dh[h<=0]=0
    db1 = dh.sum(0); dW1 = dh.T@g1
    return [dW1,db1,dW2,db2]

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
        g1,h,mm,h2,z = fwd_store(X[idx],params,rng,True)
        grads = backward(g1,h,mm,h2,z,Y[idx],params)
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
        g1,h,mm,h2,z = fwd_store(X[idx],params,rng,True)
        grads = backward(g1,h,mm,h2,z,Yt[idx],params,wts[idx])
        t+=1; adamw_step(params,grads,m,v,t)
    return params

def diagnose(params, tag):
    W1,b1,W2,b2 = params
    m = W1.mean(1)
    rs = W2.sum(1)
    out=[]
    print(f"--- {tag}")
    for g,idx in groups.items():
        S = W2[idx].mean(0)
        cors=[]
        for k in idx:
            u = W2[k]-S
            a=m-m.mean(); b_=u-u.mean()
            cors.append(a@b_/np.sqrt((a@a)*(b_@b_)))
        win_by_corr = idx[int(np.argmax(cors))]
        # rowsum outlier
        gaps = [rs[k]-np.mean([rs[o] for o in idx if o!=k]) for k in idx]
        win_by_rs = idx[int(np.argmax(gaps))]
        # turf means
        U=np.stack([W2[j]-S for j in idx]); win=U.argmax(0); marg=U.max(0)-np.sort(U,0)[-2]
        turf=[m[(win==jj)&(marg>0.02)].mean() for jj in range(4)]
        print(f" G{g} corr: "+" ".join(f"{br[k]}={c:+.3f}" for k,c in zip(idx,cors))+
              f" | rs-gap: "+" ".join(f"{br[k]}={gp:+.2f}" for k,gp in zip(idx,gaps))+
              f" | turf-m: "+" ".join(f"{br[k]}={t:+.4f}" for k,t in zip(idx,turf))+
              f" || corr-> {br[win_by_corr]}, rs-> {br[win_by_rs]}")

for seed in (1,2,3):
    X,Y = make_data(seed)
    p0 = train_phase1(X,Y,seed)
    W1,b1,W2,b2 = p0
    print(f"\n===== seed {seed}: phase1 bias spread / rowsum spread per group")
    for g,idx in groups.items():
        print(f"  G{g} bias {np.round(b2[idx],3)} (spread {b2[idx].max()-b2[idx].min():.3f})  rowsum {np.round(W2[idx].sum(1),2)}")
    # adversarial: merged into the class with the LOWEST phase-1 rowsum in each group
    cfg_adv = {g: idx[int(np.argmin([W2[j].sum() for j in idx]))] for g,idx in groups.items()}
    print("  adversarial merged config:", {g:br[k] for g,k in cfg_adv.items()})
    diagnose(finetune(p0,X,Y,cfg_adv,None,seed=seed), f"seed{seed} ADV-MERGED {cfg_adv}")
    # mixed: A merged (mid class), B healthy, C weighted-healthy 3x
    cfg_mix = {'A':groups['A'][2]}
    wcfg = {groups['C'][1]:3.0}
    print("  mixed config: A->",br[cfg_mix['A']]," B healthy, C weighted 3x on",br[groups['C'][1]])
    diagnose(finetune(p0,X,Y,cfg_mix,wcfg,seed=seed), f"seed{seed} MIXED")
