# WHY: Consolidate independent head-weight statistics across legal mappings and reasonable nuisance settings.
import numpy as np
from scipy.special import logsumexp
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b1=w['fc1_b']; b2=w['fc2_b']
U=np.load('/work/head_svd.npz')['U']; cands=np.load('/work/legal_candidates.npy')
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
shifts=[]
signatures=[]
for cand in cands:
    sh=np.zeros(12); old=V.copy()
    for g,t in zip(groups,cand):
        if t>=0: sh[g]=-.0068; sh[t]=.0055
    old-=sh[:,None]
    z=np.zeros(128)
    for g,t in zip(groups,cand):
        if t>=0:
            z+=np.sum((old[t]-old[g])*np.maximum(old[g]+.08,0)/.08,axis=0)
    shifts.append(sh);signatures.append(z)
shifts=np.array(shifts); signatures=np.array(signatures)
def center_groups(z):
    z=z.copy()
    for g in groups: z[...,g]-=z[...,g].mean(axis=-1,keepdims=True)
    return z
centered_shifts=center_groups(shifts)
allmodels=[]
for k in [6,8,10]:
    D=np.column_stack([np.ones(128),A.std(1),A.var(1),V.mean(0),V.std(0),b1,U[:,:k]])
    Q=np.linalg.qr(D)[0]
    y=A.mean(1)-Q@(Q.T@A.mean(1))
    q=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
    mu=V@q/(q@q)
    for sat in [.12,.20,.30]:
        Z=np.tanh(signatures/sat)
        Z=Z-(Z@Q)@Q.T
        beta=np.linspace(0,.008,81)
        sse=(y@y)-2*(Z@y)[:,None]*beta+np.sum(Z*Z,axis=1)[:,None]*beta**2
        inc=logsumexp(-sse/(2*.006**2),axis=1)-np.log(len(beta))
        for slope in [.4,.5,.6,.7,.8]:
            centered=center_groups(mu+slope*V.std(1)+.02*b2)
            err=centered[None,:]-centered_shifts
            for sigma in [.004,.005,.006]:
                out=-np.sum(err*err,axis=1)/(2*sigma**2)
                allmodels.append(inc+out)
allmodels=np.array(allmodels)
logscore=logsumexp(allmodels,axis=0)-np.log(len(allmodels))
relative=np.exp(logscore-logsumexp(logscore))
rank=np.argsort(relative)[::-1]
print('Consolidated weight-model ranking (not calibrated confidence):')
for j in rank[:12]:
    print(tuple(cands[j]),round(float(relative[j]),6))
print('Group totals:')
for d,g in enumerate(groups):
    print(d,{int(t):round(float(relative[cands[:,d]==t].sum()),6) for t in [-1]+g})
np.savez('/work/final_weight_comparison.npz',candidates=cands,logscore=logscore,relative=relative)
