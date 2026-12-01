# WHY: Compare weight-only output-offset models, allowing for class-specific learned weight strength.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']
U=np.load('/work/head_svd.npz')['U']
cands=np.load('/work/legal_candidates.npy')
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
one=np.ones(128)
for k in [0,3,6,8,10]:
    q=one-U[:,:k]@(U[:,:k].T@one)
    mu=V@q/(q@q)
    for stat in ['std','variance','learned_norm','learned_energy']:
        if stat=='std': strength=V.std(1)
        if stat=='variance': strength=V.var(1)
        if stat=='learned_norm': strength=np.linalg.norm(V@U[:,:max(k,6)],axis=1)
        if stat=='learned_energy': strength=np.sum((V@U[:,:max(k,6)])**2,axis=1)
        D=np.column_stack([np.ones(12),strength])
        Q=np.linalg.qr(D)[0]
        res=lambda x:x-Q@(Q.T@x)
        rr=res(mu)
        rows=[]
        for cand in cands:
            shift=np.zeros(12)
            for g,t in zip(groups,cand):
                if t<0: continue
                shift[g]=-.0068; shift[t]=.0055
            err=res(mu-shift)
            rows.append(err@err)
        rank=np.argsort(rows)
        print('\nk',k,stat,'baseline residual',np.round(rr,5))
        print('best',[(tuple(cands[i]),round(rows[i],8)) for i in rank[:6]])
