# WHY: Construct rank-8 candidates by algebraic weighted matrix approximation only.
import numpy as np, json
from pathlib import Path
w=np.load("/work/source_weights.npz")
m=np.load("/work/weight_metrics.npz")
w1,w2,b1,b2=w["W1"],w["W2"],w["b1"],w["b2"]
q,u,freq=m["Q"],m["DCT"],m["freq"]
g=q.T@q
diag=np.diag(np.diag(g))
specs=[]
for power in [0,1,2]:
    for gamma in [.05,.5,5.0]:
        specs.append(dict(power=power,gamma=gamma,bias="affine"))
specs += [
    dict(power=1,gamma=0.,bias="affine"),
    dict(power=1,gamma=.5,bias="original"),
    dict(power=2,gamma=.5,bias="original"),
    dict(power=1,gamma=.05,bias="original"),
    dict(power=2,gamma=.05,bias="original"),
    dict(power=None,gamma=.5,bias="affine"),
    dict(power=1,gamma=.5,bias="augmented"),
]
Path("/work/candidates").mkdir(exist_ok=True)
for i,spec in enumerate(specs):
    power,gamma,bias=spec["power"],spec["gamma"],spec["bias"]
    if power is None:
        r=np.eye(128)
    else:
        lam=(1+freq/4)**(-power)
        lam*=784/lam.sum()
        t=w1@(u*np.sqrt(lam))
        r=t@t.T+.5*np.eye(128)
    if bias=="augmented":
        r=r+np.outer(1+b1,1+b1)
    e,v=np.linalg.eigh(r)
    rs=(v*np.sqrt(e))@v.T
    ri=(v*(1/np.sqrt(e)))@v.T
    t=w2@rs
    k=t.T@(g+gamma*diag)@t
    ev,vec=np.linalg.eigh((k+k.T)/2)
    vr=vec[:,-8:][:,::-1]
    a=t@vr
    b=vr.T@ri
    bp=b2+(w2-a@b)@(1+b1) if bias=="affine" else b2.copy()
    path=f"/work/candidates/c{i:02d}.npz"
    np.savez(path,A=a.astype(np.float64),B=b.astype(np.float64),b2p=bp.astype(np.float64))
    spec["file"]=path
    print(i,spec,"weighted residual",float(np.sum(ev[:-8])),
          "weight residual",float(np.linalg.norm(w2-a@b)))
json.dump(specs,open("/work/candidates/specs.json","w"),indent=2)
# Keep a valid initial answer on disk.
import shutil
shutil.copyfile("/work/candidates/c04.npz","/work/answer.npz")
