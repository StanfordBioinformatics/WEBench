# WHY: Rank all allowed mappings using output-weight means, row spreads, and bounded fine-tune-sized shifts.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
ct=np.array([np.bincount(m,minlength=12) for m in maps])
signs=np.where(ct==0,-1.,np.where(ct>1,1.,0.))
raw=B.mean(1); var=B.var(1)
U,s,_=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
summaries={"raw":raw}
for k in [6,7,8,10]:
    v=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
    v/=v.sum()
    summaries["project"+str(k)]=B@v
for nm,y in summaries.items():
    print("\n",nm)
    for spreadmax in [0,3,6,12]:
        scores=[]; pars=[]
        for sg in signs:
            # y = intercept - slope*variance + shift*status.
            if spreadmax==0:
                X=np.column_stack([np.ones(12),sg])
                fit=lsq_linear(X,y,bounds=([-.1,.003],[.1,.008]))
            else:
                X=np.column_stack([np.ones(12),-var,sg])
                fit=lsq_linear(X,y,bounds=([-.1,0,.003],[.1,spreadmax,.008]))
            scores.append(np.sum((y-X@fit.x)**2))
            pars.append(fit.x)
        ix=np.argsort(scores)[:6]
        print("spreadmax",spreadmax,[(tuple(names[i]),round(np.sqrt(scores[i]/12),5),np.round(pars[i],4)) for i in ix])
