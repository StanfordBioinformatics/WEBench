# WHY: Estimate corrupted-row drift from a relationship among unaffected weight rows only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
un=np.array([1,2,7,10]); bad=np.array([0,4,5,6,8,11]); tar=np.array([3,9])
s=A.sum(1); r=np.linalg.norm(A,axis=1)
for scale in [0.7,1.4,2.1,3.0]:
    q=(s+np.sqrt(s*s+(scale*r)**2))/2
    q=q/q.mean()
    v=.5*(1+s/np.sqrt(s*s+(scale*r)**2))
    Bc=B-B.mean(0)
    Bp=Bc-np.outer(Bc@v/(v@v),v)
    norm2=np.sum(Bp**2,axis=1)
    offset=B@q/(v@q)
    X=np.c_[np.ones(4),norm2[un]]
    coef=np.linalg.lstsq(X,offset[un],rcond=None)[0]
    pred=coef[0]+coef[1]*norm2
    resid=offset-pred
    shift=-resid; shift[un]=0
    Br=B+np.outer(shift,v)
    Brc=Br-Br.mean(0)
    print("\nscale",scale,"baseline coefficients",coef)
    print("unaffected residuals:",resid[un])
    print("estimated output restoration amplitudes:",shift)
    print("corrected centered norms:",np.linalg.norm(Brc,axis=1))
    print("corrected A-alignment:",
          np.sum((Brc@A)**2,axis=1)/np.sum(Brc**2,axis=1))
    print("correction norm:",np.linalg.norm(Br-B))
    print("corrected row means:",Br.mean(1))
    if scale==1.4:
        np.savez("/work/weight_diagnostics.npz",q=q,v=v,shift=shift,B_balanced=Br)
