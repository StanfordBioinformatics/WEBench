# WHY: Evaluate two-sided regression between weight descriptors, using held-out weight rows as targets.
import numpy as np
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
S=np.load("/work/upstream_smoother.npz")["S"]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
Y=np.c_[B,W["b2"]]
variants={"raw":C,"proj":v.T@(v@C),"pow05":v.T@(np.sqrt(s)[:,None]*(v@C)),
          "pow1":v.T@(s[:,None]*(v@C))}
results=[];preds=[];configs=[]
for vn,Z in variants.items():
    z=np.c_[Z.T@W["b3"],Z.sum(0),Z.T@(W["b3"]**2),Z.T@abs(W["b3"]),
            Z.T@np.linalg.norm(D,axis=0),Z.T@D.sum(0),np.linalg.norm(C,axis=0)]
    z=(z-z[K].mean(0))/z[K].std(0)
    hd=(s[:,None]**.5*(v@C)).T;hd=hd@hd.T;hd/=np.mean(np.diag(hd)[act])
    for feats in [(0,),(0,1),(0,1,2),(0,1,2,6),(0,1,4),(0,1,5),(0,1,2,3,4,5,6)]:
        T=z[:,feats]
        H=T@T.T/len(feats)+1
        for blend in [0,.1,.5,1]:
            h=H+blend*hd
            for reg in [.03,.1,.3,1,3,10,30]:
                PP=[]
                for j in act:
                    k=K[K!=j]
                    co=np.linalg.solve(h[np.ix_(k,k)]+reg*np.eye(len(k)),h[k,j])
                    PP.append(co@Y[k])
                PP=np.array(PP)
                for smooth in [0,.5,1]:
                    P=PP.copy()
                    P[:,:320]=P[:,:320]@((1-smooth)*np.eye(320)+smooth*S)
                    E=P-Y[act]
                    raw=np.sum(E[:,:320]**2)/np.sum(B[act]**2)
                    ag=np.sum((E[:,:320]@F)**2)/np.sum((B[act]@F)**2)
                    bias=np.mean(E[:,-1]**2)
                    results.append((raw,ag,bias,vn,str(feats),blend,reg,smooth))
                    preds.append(P);configs.append((vn,str(feats),blend,reg,smooth))
print("best raw")
for r in sorted(results)[:12]:print(r)
print("best products")
for r in sorted(results,key=lambda t:t[1])[:16]:print(r)
print("best bias")
for r in sorted(results,key=lambda t:t[2])[:5]:print(r)
np.savez("/work/summary_cv.npz",preds=np.array(preds),scores=np.array([r[:3] for r in results]),
         configs=np.array(configs,dtype=str),act=act)
