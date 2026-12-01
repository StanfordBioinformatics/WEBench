# WHY: Build and inspect weight-only metrics; no inputs or network activations are computed.
import numpy as np
from scipy.linalg import eigh
from pathlib import Path

w=np.load("/work/source_weights.npz")
W1,W2,W3=[w[k] for k in ("W1","W2","W3")]
V=W3-W3.mean(axis=0,keepdims=True)
yy,xx=np.mgrid[:28,:28]
coords=np.stack((yy.ravel(),xx.ravel()),axis=1)
d2=((coords[:,None,:]-coords[None,:,:])**2).sum(axis=2)
K0=np.eye(784)
Ks={str(s): np.exp(-d2/(2*s*s)) for s in (1.,1.5,3.,6.)}
Ks["0"]=K0
Ks["mix"]=.1*K0+.25*Ks["1.0"]+.4*Ks["3.0"]+.25*Ks["6.0"]

def angular_metric(H):
    r=np.sqrt(np.maximum(np.diag(H),1e-14))
    R=np.clip(H/np.outer(r,r),-1,1)
    # Centered angular kernel of weight-row directions.
    C=np.outer(r,r)*(np.sqrt(np.maximum(0,1-R*R))+
                    (np.pi-np.arccos(R))*R-1)/(2*np.pi)
    C=(C+C.T)/2
    C+=np.eye(len(r))*np.trace(C)/len(r)*1e-6
    return C,r/np.sqrt(2*np.pi)

metrics={}
for name in ("0","1.5","3.0","mix"):
    H=W1@Ks[name]@W1.T
    C,m=angular_metric(H)
    Q0=W2@C@W2.T
    rr=np.sqrt(np.maximum(np.diag(Q0),1e-14))
    R=np.clip(Q0/np.outer(rr,rr),-1,1)
    G=(V.T@V)*(.25+np.arcsin(R)/(2*np.pi))
    G=(G+G.T)/2
    G+=np.eye(128)*np.trace(G)/128*1e-5
    metrics["C_"+name]=C
    metrics["m_"+name]=m
    metrics["G_"+name]=G
    ev=np.linalg.eigvalsh(C)[::-1]
    print(name, "norm-direction range",np.round(np.quantile(m,[0,.5,1]),3),
          "metric top6 fraction",round(ev[:6].sum()/ev.sum(),4),
          "G eig range",np.round([np.linalg.eigvalsh(G)[0],
                                  np.linalg.eigvalsh(G)[-1]],6))
np.savez("/work/weight_metrics.npz",**metrics)
