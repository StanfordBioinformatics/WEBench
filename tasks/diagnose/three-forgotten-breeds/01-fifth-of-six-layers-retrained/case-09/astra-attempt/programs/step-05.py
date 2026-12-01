# WHY: Fit conv5's anomalous weight/bias relationship using downstream weight directions, not network behavior.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
F=w['fc2_w']; F=F-F.mean(0)
H=w['fc1_w']; V=w['conv6_w'].sum((2,3))
b=w['conv5_b']; s=w['conv5_w'].sum((1,2,3))
P=lambda a:np.maximum(a,0)
sets=list(itertools.combinations(range(16),3))
results={}
for fg in [False,True]:
 for cg in [False,True]:
  for dg in [False,True]:
   c=(P(F) if fg else F)@H
   d=(P(c) if cg else c)@V
   if dg: d=P(d)
   for an in [0,.5,1]:
    a=d/(np.sqrt(np.mean(d*d,axis=0))[None,:]+.1*np.sqrt(np.mean(d*d)))**an
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    # Fit s from b, a constant, and negative class-direction contributions.
    base=np.stack([b,np.ones(128)],axis=1)
    Q=np.linalg.qr(base)[0]
    ar=(a.T-Q@(Q.T@a.T))
    sr=s-Q@(Q.T@s)
    full=np.linalg.lstsq(np.column_stack([base,a.T]),s,rcond=1e-7)[0]
    candidates=[]
    for ss in sets:
        x,res=nnls(ar[:,ss],-sr)
        candidates.append((res,ss,x))
    candidates.sort(key=lambda x:x[0])
    name=f'F{int(fg)}C{int(cg)}D{int(dg)}n{an}'
    results[name]=a
    print(name,'fullcoeff',np.round(full[2:],2))
    print('top', [(round(r,3),ss, np.round(x,2).tolist()) for r,ss,x in candidates[:5]])
np.savez('/work/class_directions.npz',**results)
