# WHY: Decompose edit coefficients by their weight-only support and fit supplied tensors to supplied tensors, not behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    d=D[c]
    order=np.argsort(F[c])[::-1]
    sign=np.sign(d[order[0]])
    k=0
    while k<len(order) and np.sign(d[order[k]])==sign and abs(d[order[k]])>.004:
        k+=1
    core=order[:k]
    print("\nEDIT",j,"core sign",int(sign),"k",k,"core L1",np.abs(d[core]).sum(),"core norm",np.linalg.norm(d[core]))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        dr=D[r]
        large=(np.abs(dr)>.004)
        large[core]=False
        ix=np.flatnonzero(large)
        print("row",r,"noncore large n",len(ix),"sum",dr[ix].sum(),"mean target F",F[c,ix].mean(),
              "mean fc1 sum",A.sum(1)[ix].mean())
        print("large noncore indices",ix)
        mask=(np.abs(dr)<.004)
        # Tail values are another weight tensor; all least squares below are weight-to-weight.
        X=np.c_[np.ones(128),np.sign(dr),F[c],F.mean(0)]
        coef=np.linalg.lstsq(X[mask],dr[mask],rcond=None)[0]
        res=dr[mask]-X[mask]@coef
        print("tail fit [constant,sign,F_c,F_mean]",coef,"rms",np.sqrt(np.mean(res**2)))
        X2=np.c_[np.ones(128),np.sign(dr),F.T]
        coef2=np.linalg.lstsq(X2[mask],dr[mask],rcond=None)[0]
        res2=dr[mask]-X2[mask]@coef2
        print("tail fit all Fc rms",np.sqrt(np.mean(res2**2)),"largest class terms", sorted(enumerate(coef2[2:]),key=lambda t:-abs(t[1]))[:4])
