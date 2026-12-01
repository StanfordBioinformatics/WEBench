# WHY: Build surrogate grouped features and train a phase-1 head exactly as described
# (AdamW, dropout 0.3 before fc1/fc2, balanced classes) to obtain a realistic baseline head;
# then inspect: within-group bias spread, fc1_w row-mean baseline size, classification margins.
import numpy as np
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)

D=128; NB=12
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gof = lambda j: [k for k in groups if j in groups[k]][0]
counts = [130]*12; counts[10]=123

# ---- surrogate feature means ----
gdir={}; 
for g in groups:
    v = np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45)
    gdir[g]=4.0*v/max(np.linalg.norm(v),1e-9)
bdir={}
for j in range(NB):
    v = np.abs(rng.normal(0,1,D))*(rng.random(D)<0.30)
    bdir[j]=2.0*v/max(np.linalg.norm(v),1e-9)
mu = np.stack([gdir[gof(j)]+0.55*bdir[j] for j in range(NB)])

# ---- 1553 photos x 4 copies ----
Xs=[]; Ys=[]
for j in range(NB):
    for _ in range(counts[j]):
        base = mu[j]*(1+0.05*rng.normal()) + 0.22*np.abs(rng.normal(0,1,D))
        for c in range(4):
            Xs.append(np.maximum(base + 0.10*np.abs(rng.normal(0,1,D)),0))
            Ys.append(j)
X=np.array(Xs); Y=np.array(Ys)
print("features:", X.shape, "mean g:", X.mean(0)[:6], " overall mean %.3f"%X.mean())

def dropout(x, rng, p=0.3):
    m = (rng.random(x.shape) > p).astype(x.dtype)/(1-p)
    return x*m

def head_fwd(g, W1,b1,W2,b2, rng, train=True):
    if train: g = dropout(g,rng)
    hpre = g@W1.T + b1
    h = np.maximum(hpre,0)
    if train: h = dropout(h,rng)
    z = h@W2.T + b2
    return g,h,z

def CE(z, y):
    z = z - z.max(1,keepdims=True)
    logp = z - np.log(np.exp(z).sum(1,keepdims=True))
    return -logp[np.arange(len(y)),y].mean(), logp

def train_head(X,Y,steps,lr,seed):
    r = np.random.default_rng(seed)
    W1 = (rng.uniform(-1,1,(D,D))/np.sqrt(D)).astype(np.float64)
    b1 = (rng.uniform(-1,1,D)/np.sqrt(D)).astype(np.float64)
    W2 = (rng.uniform(-1,1,(NB,D))/np.sqrt(D)).astype(np.float64)
    b2 = np.zeros(NB)
    params=[W1,b1,W2,b2]; names=['W1','b1','W2','b2']
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    t=0
    for s in range(steps):
        idx = r.choice(len(Y),64,replace=False)
        g = X[idx]; y = Y[idx]
        g2,h,z = head_fwd(g,W1,b1,W2,b2,r,train=True)
        loss,logp = CE(z,y)
        p = np.exp(logp)
        dz = p.copy(); dz[np.arange(64),y]-=1; dz/=64
        db2 = dz.sum(0); dW2 = dz.T@h
        dh = dz@W2
        dh[h<=0]=0; dh *= (1/0.7)*(h>0)  # undo dropout on h: mask already in fwd; approximate: redo properly below
        # proper dropout backward: recompute masks is needed; instead redo fwd storing masks
        t+=1
        # (placeholder gradient assembly; see note)
        yield None
