# WHY: Inspect weight-only cancellation supports for all proportional first-layer pairs.
import numpy as np
from collections import Counter
from itertools import combinations
d=np.load("/work/weights.npz"); q=np.load("/work/reduced.npz")
C=d["W2"]; grp=q["grp"]; s=q["s"]; signs=q["sgn"]
sus=np.flatnonzero(np.count_nonzero(q["R"]>0,axis=1)<100)
print("candidate dead rows",sus.tolist())
ignore=np.r_[sus,263,1129]
live=np.ones(1536,bool);live[ignore]=False
print("column nnz ignoring special rows",Counter(np.count_nonzero(C[live],axis=0)))
print("sparse columns",[(int(i),np.flatnonzero(C[:,i]).tolist()) for i in np.flatnonzero(np.count_nonzero(C[live],axis=0)<10)])
records=[]
for g in range(len(q["T"])):
    for i,j in combinations(np.flatnonzero(grp==g),2):
        if signs[i]!=signs[j]:continue
        delta=C[:,i]*s[i]+C[:,j]*s[j]
        nz=np.flatnonzero(delta)
        records.append((i,j,len(nz),sum(delta[live]!=0)))
print("same-orientation pair cancellation counts",Counter((a,b) for _,_,a,b in records))
for i,j,n,m in records:
    if m<20:
        delta=C[:,i]*s[i]+C[:,j]*s[j]
        print("pair",int(i),int(j),"exception rows",np.flatnonzero(delta).tolist(),
              "exception values",delta[delta!=0].tolist(),"scale",s[[i,j]].tolist())
np.savez("/work/candidates.npz",dead2=sus,pairs1=np.asarray(records,dtype=np.int64))
