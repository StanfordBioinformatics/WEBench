# WHY: Full surrogate pipeline stage 1: correct dropout backward, phase-1 training, inspection.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

def make_data(seed):
    rng = np.random.default_rng(100+seed)
    D=128; NB=12
    groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
    gof = lambda j: [k for k in groups if j in groups[k]][0]
    counts = [130]*12; counts[10]=123
    gdir={}
    for g in groups:
        v = np.abs(rng.normal(0,1,D))*(rng.random(D)<0.45)
        gdir[g]=4.0*v/max(np.linalg.norm(v),1e-9)
    bdir={}
    for j in range(NB):
        v = np.abs(rng.normal(0,1,D))*(rng.random(D)<0.30)
        bdir[j]=2.0*v/max(np.linalg.norm(v),1e-9)
    mu = np.stack([gdir[gof(j)]+0.55*bdir[j] for j in range(NB)])
    Xs=[];Ys=[]
    for j in range(NB):
        for _ in range(counts[j]):
            base = mu[j]*(1+0.05*rng.normal()) + 0.22*np.abs(rng.normal(0,1,D))
            for c in range(4):
                Xs.append(np.maximum(base + 0.10*np.abs(rng.normal(0,1,D)),0)); Ys.append(j)
    return np.array(Xs), np.array(Ys), groups

def init_head(seed):
    rng = np.random.default_rng(200+seed)
    D=128
    W1=(rng.uniform(-1,1,(D,D))/np.sqrt(D)); b1=(rng.uniform(-1,1,D))/np.sqrt(D)
    W2=(rng.uniform(-1,1,(12,D))/np.sqrt(D)); b2=np.zeros(12)
    return [W1,b1,W2,b2]

def fwd_store(g,W1,b1,W2,b2,rng,train):
    m1 = (rng.random(g.shape)>0.3)/(0.7) if train else 1.0
    g1 = g*m1
    hpre = g1@W1.T + b1
    h = np.maximum(hpre,0)
    m2 = (rng.random(h.shape)>0.3)/(0.7) if train else 1.0
    h2 = h*m2
    z = h2@W2.T + b2
    return g1,hpre,h,m2,h2,z

def backward(g,m1,hpre,h,m2,h2,z,y,W1,W2):
    B=len(y)
    zc = z - z.max(1,keepdims=True)
    logp = zc - np.log(np.exp(zc).sum(1,keepdims=True))
    p = np.exp(logp)
    dz = p; dz[np.arange(B),y]-=1; dz/=B
    db2 = dz.sum(0); dW2 = dz.T@h2
    dh2 = dz@W2
    dh = dh2*m2
    dh[h<=0]=0
    db1 = dh.sum(0); dW1 = dh.T@g1
    return [dW1,db1,dW2,db2], -logp[np.arange(B),y].mean(), p

def adamw_step(params,grads,m,v,t,lr=1e-3,wd=5e-4,b1=0.9,b2=0.999,eps=1e-8):
    for i in range(len(params)):
        m[i] = b1*m[i]+(1-b1)*grads[i]
        v[i] = b2*v[i]+(1-b2)*grads[i]**2
        mh = m[i]/(1-b1**t); vh = v[i]/(1-b2**t)
        params[i] = params[i]*(1-lr*wd) - lr*mh/(np.sqrt(vh)+eps)

def train_phase1(X,Y,seed,steps=800,lr=1.5e-3):
    params = init_head(seed)
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    rng = np.random.default_rng(300+seed)
    t=0; n=len(Y)
    for s in range(steps):
        idx = rng.permutation(n)[:64]
        g=X[idx]; y=Y[idx]
        g1,hpre,h,m2,h2,z = fwd_store(g,*params,rng,train=True)
        grads,loss,p = backward(g1,hpre,h,m2,h2,z,y,params[0],params[2])
        t+=1; adamw_step(params,grads,m,v,t,lr)
    return params

X,Y,groups = make_data(0)
params = train_phase1(X,Y,0)
W1,b1,W2,b2 = params
# inspect
g1,hpre,h,m2,h2,z = fwd_store(X[:2048],W1,b1,W2,b2,None,train=False)
loss,logp = ...  # compute accuracy
