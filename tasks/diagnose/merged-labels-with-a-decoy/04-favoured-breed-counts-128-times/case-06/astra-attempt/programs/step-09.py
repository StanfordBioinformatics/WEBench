# WHY: Fit cross-layer weight-Gram discrepancies to a rank-one head-shift mechanism using weight tensors only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
b=np.asarray(W["conv6_b"])
q=np.ones(128)/np.sqrt(128)
wc=w-w.mean(0)
d=wc@v
A=np.stack([np.outer(di,q)+np.outer(q,di) for di in d],axis=-1).reshape(-1,12)
yy=(v.T@v).ravel()
n=128
for typ in ["raw","rownorm","bias","bias_small","centered_filters"]:
    if typ=="raw": z=c
    elif typ=="rownorm": z=c/np.linalg.norm(c,axis=1,keepdims=True)
    elif typ=="bias": z=np.column_stack([c,b])
    elif typ=="bias_small": z=np.column_stack([c,.3*b])
    else: z=c-c.mean(axis=1,keepdims=True)
    gram=z@z.T
    B=np.stack([gram.ravel(),np.eye(n).ravel(),np.outer(q,q).ravel()],axis=1)
    coef=np.linalg.lstsq(np.column_stack([A,B]),yy,rcond=None)[0]
    co=coef[:12];co-=co.mean()
    resid=yy-np.column_stack([A,B])@coef
    print(typ,"class shift coefficients",co,"nuisance",coef[12:],"rms",np.sqrt(np.mean(resid**2)))
