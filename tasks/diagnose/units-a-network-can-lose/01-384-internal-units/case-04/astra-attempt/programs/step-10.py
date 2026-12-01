# WHY: Find full activation regions intersecting the positive domain of each rare live unit using LP superlevel constraints, then compare affine forms there.
import sys, numpy as np, json
from scipy.optimize import linprog
sys.path.insert(0,'/work')
from region_analysis import *
C,D=can['C'],can['D']
maxima=json.load(open('/work/sparse_row_maxima.json'))
state={k:v.copy() for k,v in np.load('/work/region_state.npz').items()}
def positive_cell(j,seed):
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
    bits=maxima[str(j)]['bits']
    eps=min(1.,maxima[str(j)]['max']/4)
    aff=D[j].copy()
    for k,v in zip(pos,bits):
        if v: aff+=C[j,k]*R[k]
    nv=12+len(neg)+1
    rows=[]; rhs=[]
    for d in range(12):
        row=np.zeros(nv);row[d]=1;row[-1]=1;rows.append(row);rhs.append(hi[d])
        row=np.zeros(nv);row[d]=-1;row[-1]=1;rows.append(row);rhs.append(-lo[d])
    for q,k in enumerate(neg):
        row=np.zeros(nv);row[:12]=R[k,:12];row[12+q]=-1
        rows.append(row);rhs.append(-R[k,-1])
    row=np.r_[-aff[:12],-C[j,neg],0.]
    rows.append(row);rhs.append(aff[-1]-eps)
    signs=np.zeros(len(R),int)
    for k,v in zip(pos,bits):
        s=1 if v else -1
        row=np.zeros(nv);row[:12]=-s*R[k,:12];row[-1]=1
        rows.append(row);rhs.append(s*R[k,-1]); signs[k]=s
    obj=np.zeros(nv);obj[-1]=-1
    bounds=[(None,None)]*12+[(0,None)]*(len(neg)+1)
    rng=np.random.default_rng(seed)
    order=rng.permutation(np.flatnonzero(signs==0))
    for k in order:
        pref=int(rng.choice([-1,1])); trials=[]
        for s in [pref,-pref]:
            row=np.zeros(nv);row[:12]=-s*R[k,:12];row[-1]=1
            res=linprog(obj,A_ub=rows+[row],b_ub=rhs+[s*R[k,-1]],bounds=bounds,method='highs')
            margin=-res.fun if res.success else -np.inf
            trials.append((margin,s,row))
            if margin>1e-6: break
        margin,s,row=max(trials,key=lambda q:q[0])
        assert margin>1e-9,(j,k,margin)
        rows.append(row);rhs.append(s*R[k,-1]);signs[k]=s
    return signs,margin
for j in [9,22,54,78,103,131]:
    signs,margin=positive_cell(j,1000+j)
    state=apply_region(state,signs,margin,max_kinks=0)
    print("positive-domain target",j,"remaining L2 pairs",state['pairs2'].sum(),flush=True)
np.savez('/work/region_state.npz',**state)
print("L2 not certified live",np.flatnonzero(~state['live2']).tolist())
print("L2 pairs remaining",list(zip(*np.where(state['pairs2']))))
