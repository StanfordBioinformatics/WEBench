# WHY: Control for pre-existing neuron specialization in the weight-only shift analysis, then compare the same fixed merge patterns.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; winners=[1,9,8]
for rank in [6,10,14,20]:
    t=sh[f"shift_{rank}_0.02"]
    a0=a-t[:,None]/128
    strength=np.linalg.norm(a0@u[:,:rank],axis=1)
    for mode in [1,2,3]:
        nuisance=[np.ones(128),v.mean(0),strength]
        if mode>=2: nuisance.append(strength**2)
        if mode>=3: nuisance.extend([np.linalg.norm(v,axis=0), np.max(v,axis=0)])
        N=np.column_stack(nuisance)
        x=np.column_stack([N,v.T])
        coef=np.linalg.lstsq(x,t,rcond=None)[0][-12:]
        print("rank nuisance",rank,mode,"coef",np.round(coef,2))
        records=[]
        for mask in range(1,8):
            dirs=[4*v[w]-v[g].sum(0) if mask&(1<<j) else v[w]-v.mean(0)
                  for j,(g,w) in enumerate(zip(groups,winners))]
            x=np.column_stack([N,*dirs])
            sol=lsq_linear(x,t,bounds=([-np.inf]*N.shape[1]+[0]*3,[np.inf]*x.shape[1]))
            err=t-x@sol.x
            records.append((err@err,mask,sol.x[-3:]))
        records.sort()
        best=records[0][0]
        print([(format(m,"03b"),round(128*np.log(rss/best),2),np.round(c,2).tolist())
               for rss,m,c in records])
