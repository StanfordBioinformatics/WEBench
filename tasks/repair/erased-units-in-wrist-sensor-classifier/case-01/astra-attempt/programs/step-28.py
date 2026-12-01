# WHY: Validate norm-balance corrections using only weight norms and withheld weight rows.
import numpy as np
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"];C=W["W3"];L=W["lost_units"].astype(int)
K=np.setdiff1d(np.arange(16),L);act=K[np.linalg.norm(B[K],axis=1)>1]
state=np.load("/work/biasflow_baselines.npz");Ps=state["Ps"];ms=state["ms"]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
T=np.c_[np.ones(320),np.sum(A*A,axis=1),np.sum(I["W1"]**2,axis=1),
        np.sum((A-I["W1"])**2,axis=1),W["b1"]**2,(W["b1"]-I["b1"])**2]
T[:,1:]=(T[:,1:]-T[:,1:].mean(0))/T[:,1:].std(0)
q=np.c_[np.ones(16),np.sum(C*C-I["W3"]**2,axis=0)]
norms=[];rads=[]
for z,j in enumerate(act):
    k=K[K!=j];m=ms[z]
    co=np.linalg.solve(q[k].T@q[k]+np.diag([0,1]),q[k].T@np.sum(B[k]**2,axis=1))
    nn=np.maximum(q@co,.3)
    nn[k]=np.sum(B[k]**2,axis=1)
    frac=nn[k].sum()/nn.sum()
    y=np.sum(B[k]**2,axis=0)
    tt=T[:,:4]
    cc=np.linalg.solve(tt.T@tt+np.diag([0,10,10,10]),tt.T@y)
    radius=tt@cc/frac-y
    norms.append(nn);rads.append(radius)
results=[];preds=[];cfgs=[]
for sig in [.003,.006,.01,.02]:
    for noise in [0,.01,.03,.1,.3]:
        for strength in [0,.1,.25,.5,1]:
            pp=[]
            for z,j in enumerate(act):
                P=Ps[z];m=ms[z]
                mu2=np.sum(P[m]**2,axis=0);expect=mu2+len(m)*sig
                factor=1+strength*(rads[z]-expect)/(2*mu2+len(m)*sig+noise)
                factor=np.clip(factor,.25,3)
                pp.append(P[j]*factor)
            pp=np.array(pp);E=pp-B[act]
            sc=(np.sum(E**2)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
            results.append((*sc,sig,noise,strength));preds.append(pp);cfgs.append((sig,noise,strength))
print("best radial raw",sorted(results)[:8])
print("best radial products",sorted(results,key=lambda x:x[1])[:8])
for strength in [0,.25,.5,.75,1]:
    pp=[]
    for z,j in enumerate(act):
        p=Ps[z,j];ratio=np.sqrt(norms[z][j])/np.linalg.norm(p)
        pp.append(p*(1+strength*(ratio-1)))
    pp=np.array(pp);E=pp-B[act]
    print("unit norm restore",strength,"raw",np.sum(E*E)/np.sum(B[act]**2),
          "products",np.sum((E@F)**2)/np.sum((B[act]@F)**2))
np.savez("/work/radial_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs),act=act)
