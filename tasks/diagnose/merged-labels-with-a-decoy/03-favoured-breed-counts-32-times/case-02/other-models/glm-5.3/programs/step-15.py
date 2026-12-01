# WHY: Same validation sweep with the key name fixed ('spreadpick').
import numpy as np
np.set_printoptions(precision=3, suppress=True)

D=128; NB=12
groups={'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gof=lambda j:[k for k in groups if j in groups[k]][0]
counts=[130]*12; counts[10]=123
br=["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]

def make_data(seed):
    rng=np.random.default_rng(100+seed)
    gdir={}
    for g in groups:
        v=np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45); gdir[g]=4.0*v/max(np.linalg.norm(v),1e-9)
    bdir={}
    for j in range(NB):
        v=np.abs(rng.normal(0,1,D))*(rng.random(D)<0.30); bdir[j]=2.0*v/max(np.linalg.norm(v),1e-9)
    mu=np.stack([gdir[gof(j)]+0.55*bdir[j] for j in range(NB)])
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

def channels(params):
    W1,b1,W2,b2=params
    m=W1.mean(1); rs=W2.sum(1)
    out={}
    for g,idx in groups.items():
        S=W2[idx].mean(0)
        U=np.stack([W2[j]-S for j in idx]); win=U.argmax(0); marg=U.max(0)-np.sort(U,0)[-2]
        biaspick=int(np.argmax([b2[j]-np.mean([b2[o] for o in idx if o!=j]) for j in idx]))
        best=-1e9
        for k in idx:
            u=W2[k]-S; a=m-m.mean(); b_=u-u.mean()
            c=a@b_/np.sqrt((a@a)*(b_@b_)+1e-12)
            if c>best: best=c; corrpick=k
        gaps={k:rs[k]-np.mean([rs[o] for o in idx if o!=k]) for k in idx}
        rsgappick=max(gaps,key=gaps.get)
        best=-1e9
        for jj,k in enumerate(idx):
            sel=(win==jj)&(marg>0.02)
            tv=m[sel].mean() if sel.sum()>3 else -1e9
            if tv>best: best=tv; turfpick=k
        base_needed={k:(lambda b0: b0.max()-b0.min())(np.array([rs[j]+1.9 if j!=k else rs[k]-1.9 for j in idx])) for k in idx}
        base_needed['healthy']=rs[idx].max()-rs[idx].min()
        spreadpick=min(base_needed,key=base_needed.get)
        out[g]=dict(bias=idx[biaspick],corr=corrpick,rsgap=rsgappick,rsgapval=gaps[rsgappick],
                    turf=turfpick,spreadpick=spreadpick,spreadvals=base_needed)
    return out

rng=np.random.default_rng(999)
results={c:[] for c in ['bias','corr','rsgap','turf','spreadpick']}
for seed in range(6):
    X,Y=make_data(seed)
    p0=train_phase1(X,Y,seed)
    for rep in range(2):
        cfg={g:int(rng.choice(groups[g])) for g in groups}
        pf=finetune(p0,X,Y,cfg,None,seed=seed*10+rep)
        ch=channels(pf)
        print(f"seed{seed} rep{rep} cfg={ {g:br[k] for g,k in cfg.items()} }")
        for g in groups:
            truth=cfg[g]
            line=f"   G{g} truth={br[truth]:>7s} picks: bias={br[ch[g]['bias']]:>7s} corr={br[ch[g]['corr']]:>7s} rsgap={br[ch[g]['rsgap']]:>7s}({ch[g]['rsgapval']:+.2f}) turf={br[ch[g]['turf']]:>7s} spread->{ch[g]['spreadpick']}"
            for c in ['bias','corr','rsgap','turf','spreadpick']:
                results[c].append(ch[g][c]==truth)
            print(line)
    for wcfg,tag in [({},'healthy'),({8:3.0},'w3-Samoyed'),({1:10.0},'w10-AmPit'),({5:25.0},'w25-GrPyr')]:
        pf=finetune(p0,X,Y,{},wcfg,seed=seed*10+7)
        ch=channels(pf)
        print(f"seed{seed} {tag}: "+" | ".join(
            f"G{g}: corr={br[ch[g]['corr']]:>7s}({ch[g]['rsgapval']:+.2f}) turf={br[ch[g]['turf']]:>7s} spreadmin={ch[g]['spreadvals'][ch[g]['spreadpick']]:.2f}" for g in groups))
    W1,b1,W2,b2=p0
    print(f"seed{seed} phase1 spreads: bias "+" ".join(f"{g}:{b2[groups[g]].max()-b2[groups[g]].min():.3f}" for g in groups)+
          "  rs "+" ".join(f"{g}:{W2[groups[g]].sum(1).max()-W2[groups[g]].sum(1).min():.2f}" for g in groups))
print("\n=== CHANNEL ACCURACY (merged groups, n=%d) ==="%len(results['bias']))
for c in results: print(f"  {c}: {np.mean(results[c]):.3f} ({sum(results[c])}/{len(results[c])})")
