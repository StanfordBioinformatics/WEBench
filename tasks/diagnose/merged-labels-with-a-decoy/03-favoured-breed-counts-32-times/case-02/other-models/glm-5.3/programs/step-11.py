# WHY: Fine-tune the surrogate phase-1 head for exactly 32 AdamW steps under several
# relabeling configs (merged groups; healthy group with a weighted breed) and measure
# the TRUE drift (we know the before-head): within-group fc2_b change, fc1_w row-mean
# drift per breed turf, row-sum drift. This tells us which real-net-measurable statistic
# separates merged / weighted-healthy / healthy despite phase-1 contamination.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

D=128; NB=12
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]

X = np.load('/work/sur_X.npy'); Y = np.load('/work/sur_Y.npy')
flat = np.load('/work/sur_head0.npy')
W1 = flat[:D*D].reshape(D,D); b1 = flat[D*D:D*D+D]
W2 = flat[D*D+D:D*D+D+NB*D].reshape(NB,D); b2 = flat[D*D+D+NB*D:]
params0 = [W1.copy(), b1.copy(), W2.copy(), b2.copy()]

def fwd_store(g,params,rng,train):
    W1,b1,W2,b2 = params
    m1 = ((rng.random(g.shape)>0.3)/0.7) if train else 1.0
    g1 = g*m1
    h = np.maximum(g1@W1.T + b1, 0)
    m2 = ((rng.random(h.shape)>0.3)/0.7) if train else 1.0
    h2 = h*m2
    z = h2@W2.T + b2
    return g1,h,m2,h2,z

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
    b1a,b2a,eps=0.9,0.999,1e-8
    for i in range(4):
        m[i]=b1a*m[i]+(1-b1a)*grads[i]; v[i]=b2a*v[i]+(1-b2a)*grads[i]**2
        mh=m[i]/(1-b1a**t); vh=v[i]/(1-b2a**t)
        params[i]=params[i]*(1-lr*wd)-lr*mh/(np.sqrt(vh)+eps)

def finetune(cfg, wcfg=None, seed=7, steps=32):
    # cfg: dict group->kept label or None (merged); wcfg: dict class->weight for healthy groups
    params=[p.copy() for p in params0]
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(seed); t=0; n=len(Y)
    Yt = Y.copy()
    for g,idx in groups.items():
        if cfg.get(g) is not None:
            for j in idx: Yt[Y==j] = cfg[g]
    wts = np.ones(n)
    if wcfg:
        for j,w in wcfg.items(): wts[Y==j]=w
    for s in range(steps):
        idx = rng.permutation(n)[:64]
        g1,h,mm,h2,z = fwd_store(X[idx],params,rng,True)
        grads = backward(g1,h,mm,h2,z,Yt[idx],params,wts[idx])
        t+=1; adamw_step(params,grads,m,v,t)
    return params

def report(tag, params):
    W1,b1,W2,b2 = params
    W10,b10,W20,b20 = params0
    print(f"\n########## {tag}")
    print("Δfc2_b per group (after-minus-before):")
    for g,idx in groups.items():
        print(f"  G{g}: "+"  ".join(f"{br[j]}={(b2-b20)[j]:+.4f}" for j in idx))
    print("Δrowsum per group:")
    for g,idx in groups.items():
        rs=(W2-W20).sum(1)
        print(f"  G{g}: "+"  ".join(f"{br[j]}={rs[j]:+.4f}" for j in idx))
    dm = (W1-W10).mean(1)
    m0 = W10.mean(1)
    print("Δm (fc1_w row-mean drift): std %.4f"%dm.std())
    # per-breed turf means of Δm and of m_after
    for g,idx in groups.items():
        S = W20[idx].mean(0)
        U = np.stack([W20[j]-S for j in idx])
        win=U.argmax(0); margin=U.max(0)-np.sort(U,0)[-2]
        line=f"  G{g} Δm on turf: "
        line2=f"  G{g} m_after on turf: "
        for jj,j in enumerate(idx):
            sel=(win==jj)&(margin>0.02)
            line += f"{br[j]}={dm[sel].mean():+.4f} "
            line2 += f"{br[j]}={m0[sel].mean()+dm[sel].mean():+.4f} "
        print(line); print(line2)

report("MERGED A->AmPit, B->Sphynx, C->Samoyed (all three)",
       finetune({'A':1,'B':9,'C':8}))
report("ALL HEALTHY (no relabel), weight 2x on AmPit/Sphynx/Samoyed",
       finetune({}, {1:2.0, 9:2.0, 8:2.0}))
report("ALL HEALTHY, no weights", finetune({}))
report("MERGED A->AmBul only", finetune({'A':0}))
