# WHY: Build a surrogate of the described pipeline: grouped look-alike features, phase-1 head
# training (AdamW, dropout 0.3, balanced classes), then inspect baseline structure that
# determines which statistics are drift-dominated: fc1_w row means (m), within-group bias
# spread, margins/confusion. This calibrates interpretation of the real net's statistics.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

D=128; NB=12
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gof = lambda j: [k for k in groups if j in groups[k]][0]
counts = [130]*12; counts[10]=123
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]

def make_data(seed):
    rng = np.random.default_rng(100+seed)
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
    return np.array(Xs), np.array(Ys)

def init_head(seed):
    rng = np.random.default_rng(200+seed)
    W1=(rng.uniform(-1,1,(D,D))/np.sqrt(D)); b1=(rng.uniform(-1,1,D))/np.sqrt(D)
    W2=(rng.uniform(-1,1,(NB,D))/np.sqrt(D)); b2=np.zeros(NB)
    return [W1,b1,W2,b2]

def fwd_store(g,params,rng,train):
    W1,b1,W2,b2 = params
    m1 = ((rng.random(g.shape)>0.3)/0.7) if train else 1.0
    g1 = g*m1
    h = np.maximum(g1@W1.T + b1, 0)
    m2 = ((rng.random(h.shape)>0.3)/0.7) if train else 1.0
    h2 = h*m2
    z = h2@W2.T + b2
    return g1,h,m2,h2,z

def backward(g1,h,m2,h2,z,y,params):
    W1,b1,W2,b2 = params
    B=len(y)
    zc = z - z.max(1,keepdims=True)
    logp = zc - np.log(np.exp(zc).sum(1,keepdims=True))
    p = np.exp(logp)
    dz = p.copy(); dz[np.arange(B),y]-=1; dz/=B
    db2 = dz.sum(0); dW2 = dz.T@h2
    dh = (dz@W2)*m2
    dh[h<=0]=0
    db1 = dh.sum(0); dW1 = dh.T@g1
    return [dW1,db1,dW2,db2], -logp[np.arange(B),y].mean(), p

def adamw_step(params,grads,m,v,t,lr=1e-3,wd=5e-4):
    b1a,b2a,eps=0.9,0.999,1e-8
    for i in range(4):
        m[i]=b1a*m[i]+(1-b1a)*grads[i]
        v[i]=b2a*v[i]+(1-b2a)*grads[i]**2
        mh=m[i]/(1-b1a**t); vh=v[i]/(1-b2a**t)
        params[i]=params[i]*(1-lr*wd)-lr*mh/(np.sqrt(vh)+eps)

def train_phase1(X,Y,seed,steps=800,lr=1.5e-3):
    params=init_head(seed)
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(300+seed); t=0; n=len(Y)
    for s in range(steps):
        idx=rng.permutation(n)[:64]
        g1,h,m2,h2,z = fwd_store(X[idx],params,rng,True)
        grads,loss,p = backward(g1,h,m2,h2,z,Y[idx],params)
        t+=1; adamw_step(params,grads,m,v,t,lr)
    return params

X,Y = make_data(0)
params = train_phase1(X,Y,0)
W1,b1,W2,b2 = params

# ---- inspect phase-1 head ----
g1,h,m2,h2,z = fwd_store(X[:3000],params,None,False)
pred = z.argmax(1); tru = Y[:3000]
print("phase1 train acc: %.4f"%(pred==tru).mean())
pc = np.exp(z-z.max(1,keepdims=True)); pc/=pc.sum(1,keepdims=True)
print("mean p_true: %.4f  (min %.3f)"%(pc[np.arange(3000),tru].mean(), pc[np.arange(3000),tru].min()))
print("\nwithin-group confusion (row=true, col=pred, group sums):")
for g,idx in groups.items():
    sub = np.array([[((tru==a)&(pred==b)).sum() for b in idx] for a in idx])
    print(g, sub)

print("\n=== phase-1 fc2_b per group (equalization check) ===")
for g,idx in groups.items():
    print(g, np.round(b2[idx],4), " range %.4f"%(b2[idx].max()-b2[idx].min()))
print("\n=== phase-1 fc1_w row means m_d (baseline size!) ===")
m = W1.mean(1)
print("std %.4f  min %.4f max %.4f  |  col-mean profile: std %.4f"%(m.std(), m.min(), m.max(), W1.mean(0).std()))
print("\n=== phase-1 fc2 row sums & norms per group ===")
for g,idx in groups.items():
    print(g, "rowsums:", np.round(W2[idx].sum(1),3), " norms:", np.round(np.linalg.norm(W2[idx],axis=1),3))
print("\nfc1_b: std %.4f range [%.3f, %.3f]"%(b1.std(), b1.min(), b1.max()))
np.save('/work/sur_X.npy', X); np.save('/work/sur_Y.npy', Y)
np.save('/work/sur_head0.npy', np.concatenate([p.ravel() for p in params]))
print("saved")
