# WHY: Re-evaluate weight-only update signatures using independent location estimators of fc1 rows.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
locs=np.load('/work/fc1_location_estimates.npz'); U=np.load('/work/head_svd.npz')['U']
cands=np.load('/work/legal_candidates.npy'); groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
T=[]
for c in cands:
    old=V.copy()
    for g,t in zip(groups,c):
        if t>=0: old[g]+=.0068;old[t]-=.0123
    z=np.zeros(128)
    for g,t in zip(groups,c):
        if t>=0: z+=np.sum((old[t]-old[g])*np.maximum(old[g]+.08,0)/.08,axis=0)
    T.append(np.tanh(z/.20))
T=np.array(T)
for k in [0,6,10]:
    D=np.column_stack([np.ones(128),A.std(1),A.var(1),V.mean(0),V.std(0),b,U[:,:k]])
    Q=np.linalg.qr(D)[0]
    res=lambda z:z-Q@(Q.T@z)
    Z=np.array([res(z) for z in T])
    for nm in locs.files:
        y=res(locs[nm])
        gains=np.maximum(0,Z@y)**2/np.sum(Z*Z,axis=1)
        rr=np.argsort(gains)[::-1]
        print('controls rank',k,nm,
              [(tuple(cands[j]),round(gains[j],7)) for j in rr[:6]])
