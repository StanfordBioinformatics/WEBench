# WHY: Build rank-8 constrained matrix projections; all selection criteria are weight-only.
import numpy as np, itertools, json
w=np.load("/work/source_weights.npz")
q=np.load("/work/weight_metrics.npz")["Q"]
w1,w2,b1,b2=w["W1"],w["W2"],w["b1"],w["b2"]
directions=[]
for pos in itertools.combinations(range(1,10),4):
    v=-np.ones(10)
    v[[0,*pos]]=1
    directions.append(v/np.sqrt(10))
directions=np.array(directions)
f=q@w2@w1
ds=np.sum((f[:,None,:]-f[None,:,:])**2,axis=2)
adj=np.zeros((10,10))
for i in range(10):
    for j in range(i):
        adj[i,j]=adj[j,i]=1/ds[i,j]**2
hc=np.diag(adj.sum(1))-adj
hc*=9/np.trace(hc)
specs=[]
idx=24
for right in ["identity","first"]:
    r=np.eye(128) if right=="identity" else w1@w1.T+.5*np.eye(128)
    ev,v=np.linalg.eigh(r)
    rs=(v*np.sqrt(ev))@v.T
    ri=(v*(1/np.sqrt(ev)))@v.T
    t=w2@rs
    s=q@t@t.T@q.T
    si=np.linalg.pinv(s,rcond=1e-12)
    resistance=np.einsum("ni,ij,nj->n",directions,si,directions)
    masks={
        "uniform":np.ones(len(directions),dtype=bool),
        "near_pairs":(directions[:,0]==directions[:,6])&(directions[:,2]==directions[:,4])&(directions[:,7]==directions[:,9]),
    }
    for criterion in ["uniform","contrast","near_pairs","near_pairs_contrast"]:
        mask=masks["near_pairs"] if criterion.startswith("near_pairs") else masks["uniform"]
        penalties=np.einsum("ni,ij,nj->n",directions,hc,directions) if "contrast" in criterion else np.ones(len(directions))
        scores=np.where(mask,penalties/resistance,np.inf)
        ind=int(np.argmin(scores))
        missing=directions[ind]
        qq=(np.eye(10)-np.outer(missing,missing))@q
        _,_,vt=np.linalg.svd(qq@t,full_matrices=False)
        vr=vt[:8].T
        a=t@vr
        b=vr.T@ri
        bp=b2+(w2-a@b)@(1+b1)
        path=f"/work/candidates/c{idx:02d}.npz"
        np.savez(path,A=a,B=b,b2p=bp)
        spec=dict(file=path,right=right,criterion=criterion,positive=np.flatnonzero(missing>0).tolist())
        specs.append(spec)
        print(idx,spec,"weight-only score",scores[ind],
              "linear residual",np.linalg.norm(q@(w2-a@b)@rs))
        idx+=1
json.dump(specs,open("/work/candidates/balanced_specs.json","w"),indent=2)
