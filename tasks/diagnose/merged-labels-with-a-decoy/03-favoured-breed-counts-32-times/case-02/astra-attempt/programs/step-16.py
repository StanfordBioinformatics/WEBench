# WHY: Test the fixed weight-shift models on fc1 biases, an additional supplied tensor not used as a target in the earlier model comparisons.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
a=z["fc1_w"]; b=z["fc1_b"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
u,s,vt=np.linalg.svd(k,full_matrices=False)
a0=a-sh["shift_14_0.02"][:,None]/128
strength=np.linalg.norm(a0@u[:,:14],axis=1)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; winners=[1,9,8]
for mode in range(4):
    nuis=[np.ones(128),v.mean(0)]
    if mode>=1: nuis.append(strength)
    if mode>=2: nuis.append(strength**2)
    if mode>=3: nuis.extend([np.linalg.norm(v,axis=0),np.max(v,axis=0)])
    N=np.column_stack(nuis)
    records=[]
    for mask in range(1,8):
        dirs=[4*v[w]-v[g].sum(0) if mask&(1<<j) else v[w]-v.mean(0)
              for j,(g,w) in enumerate(zip(groups,winners))]
        x=np.column_stack([N,*dirs])
        sol=lsq_linear(x,b,bounds=([-np.inf]*N.shape[1]+[0]*3,[np.inf]*x.shape[1]))
        err=b-x@sol.x
        records.append((err@err,mask,sol.x[-3:]))
    records.sort()
    best=records[0][0]
    print("nuisance",mode,[(format(m,"03b"),round(128*np.log(rss/best),3),np.round(c,4).tolist())
                          for rss,m,c in records])
