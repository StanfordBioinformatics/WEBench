# WHY: Build weight-only update-trace predictors anchored by the recovered initialization.
import numpy as np
from scipy.ndimage import gaussian_filter1d
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
A0=I["W1"];B0=I["W2"];C0=I["W3"]
dA=A-A0;dC=C-C0
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
act=K[np.linalg.norm(B[K],axis=1)>1]
features=[];names=[];groups=[]
def add(name,x,g):
    x=np.broadcast_to(x,(16,320)).copy()
    rms=np.sqrt(np.mean(x[act]**2))
    if rms>1e-10:features.append(x/rms);names.append(name);groups.append(g)
add("initial",B0,"base");add("constant",np.ones((16,320)),"offset")
add("initial_sign",np.tanh(B0/.02),"base")
ups={"Anorm":np.linalg.norm(A,axis=1),"dAnorm":np.linalg.norm(dA,axis=1),
     "gainA":np.sum(A*A0,axis=1)/np.sum(A0*A0,axis=1),
     "db1":W["b1"]-I["b1"],"b1":W["b1"],
     "HRsum":A[:,:48].sum(1),"STsum":A[:,48:].sum(1)}
downs={"Cnorm":np.linalg.norm(C,axis=0),"dCnorm":np.linalg.norm(dC,axis=0),
       "gainC":np.sum(C*C0,axis=0)/np.sum(C0*C0,axis=0)}
for un,u in ups.items():
    z=(u-u.mean())/(u.std()+1e-10)
    add("B0*"+un,B0*z[None,:],"gains")
for dn,d in downs.items():
    z=(d-d.mean())/(d.std()+1e-10)
    add(dn+"*B0",z[:,None]*B0,"gains")
    for un in ["Anorm","dAnorm","gainA"]:
        u=ups[un];u=(u-u.mean())/u.std()
        add(dn+"*B0*"+un,z[:,None]*B0*u[None,:],"gains2")
for sm in [0,3,10]:
    aa=np.c_[gaussian_filter1d(A[:,:48],sm,axis=1) if sm else A[:,:48],
             gaussian_filter1d(A[:,48:],sm,axis=1) if sm else A[:,48:],W["b1"]]
    a0=np.c_[gaussian_filter1d(A0[:,:48],sm,axis=1) if sm else A0[:,:48],
             gaussian_filter1d(A0[:,48:],sm,axis=1) if sm else A0[:,48:],I["b1"]]
    for label,g in [("AA",aa@aa.T),("A0A",a0@aa.T),("AA0",aa@a0.T),("A0A0",a0@a0.T)]:
        # Remove the diagonal so these capture cross-neuron traces, separately from scalar gain terms.
        g=g-np.diag(np.diag(g))
        add("B0_"+label+str(sm),B0@g,"upgram")
for label,h in [("CC",C.T@C),("C0C",C0.T@C),("CC0",C.T@C0),("C0C0",C0.T@C0),
                ("dCdC",dC.T@dC),("DC",(D@C).T@(D@C))]:
    h=h-np.diag(np.diag(h))
    add(label+"_B0",h@B0,"downgram")
for cn,cc in [("C",C),("dC",dC),("C0",C0)]:
    for gn,g in [("b3",W["b3"]),("db3",W["b3"]-I["b3"]),("ones",np.ones(320))]:
        v=cc.T@g
        for un,u in [("b1",W["b1"]),("db1",W["b1"]-I["b1"]),("HRsum",ups["HRsum"]),
                     ("STsum",ups["STsum"]),("ones",np.ones(320))]:
            add(cn+gn+"_"+un,v[:,None]*u[None,:],"outer")
X=np.stack(features,axis=2)
np.savez("/work/init_trace_features.npz",X=X,names=np.array(names),groups=np.array(groups))
print("feature count",X.shape)
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
sets={"base":["base"],"gain":["base","gains"],"up":["base","gains","upgram"],
      "down":["base","gains","downgram"],"trace":["base","gains","upgram","downgram"],
      "all":["base","gains","gains2","upgram","downgram","outer","offset"]}
results=[];preds=[];cfg=[]
for sn,gs in sets.items():
    sel=np.isin(groups,gs);xx=X[:,:,sel]
    for reg in [.01,.1,1,10,100,1000]:
        P=[]
        for j in act:
            k=act[act!=j];xt=xx[k].reshape(-1,sel.sum());yt=B[k].ravel()
            coef=np.linalg.solve(xt.T@xt+reg*np.eye(sel.sum()),xt.T@yt)
            P.append(xx[j]@coef)
        P=np.array(P);E=P-B[act]
        raw=np.sum(E*E)/np.sum(B[act]**2)
        ag=np.sum((E@F)**2)/np.sum((B[act]@F)**2)
        results.append((raw,ag,sn,reg));preds.append(P);cfg.append((sn,reg))
print("best raw",sorted(results)[:12])
print("best products",sorted(results,key=lambda a:a[1])[:12])
np.savez("/work/init_trace_cv.npz",scores=np.array([r[:2] for r in results]),preds=np.array(preds),
         configs=np.array(cfg,dtype=str),act=act)
