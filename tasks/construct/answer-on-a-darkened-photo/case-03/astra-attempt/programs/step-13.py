# WHY: Compare two weight/bias centering models, one using exact architectural padding counts.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
spec={2:(32,16,2,(2,1),1),3:(16,16,1,(2,2),2),
      4:(8,8,1,(1,1),1),5:(8,8,1,(0,3),1),6:(8,8,1,(3,0),1)}
for layer in range(2,7):
    W=z[f"conv{layer}_w"]; b=z[f"conv{layer}_b"]
    ins,outs,stride,pad,dil=spec[layer]
    fy=np.array([np.mean((np.arange(outs)*stride-pad[0]+i*dil>=0)&
                        (np.arange(outs)*stride-pad[0]+i*dil<ins)) for i in range(W.shape[2])])
    fx=np.array([np.mean((np.arange(outs)*stride-pad[1]+j*dil>=0)&
                        (np.arange(outs)*stride-pad[1]+j*dil<ins)) for j in range(W.shape[3])])
    for mode,taper in [("DC",np.ones(W.shape[2:])),("padding",fy[:,None]*fx[None,:])]:
        dc=np.einsum("oihw,hw->oi",W,taper)
        if layer==4:
            d=np.zeros((96,96))
            for g in range(4): d[24*g:24*g+24,24*g:24*g+24]=dc[24*g:24*g+24]
            dc=d
        scalar,off=np.linalg.lstsq(np.column_stack([-dc.sum(1),np.ones(len(b))]),b,rcond=None)[0]
        lam=.3 if layer==5 else .5
        m=lsq_linear(np.vstack([dc,np.sqrt(lam)*np.eye(dc.shape[1])]),
                     np.r_[-b+off,np.full(dc.shape[1],np.sqrt(lam)*scalar)],
                     bounds=(.1*scalar,2*scalar),tol=1e-10).x
        print(layer,mode,"scalar",round(float(scalar),4),"offset",round(float(off),4),
              "scalar RMS",round(float(np.std(b+dc.sum(1)*scalar)),4),
              "vector RMS",round(float(np.std(b+dc@m)),4),
              "mean/std",np.round([m.mean(),m.std()],4))
