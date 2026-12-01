# WHY: Check whether fc2 biases explain apparent class-specific weight offsets.
import numpy as np
w=np.load('/work/source_weights.npz'); V=w['fc2_w']; b=w['fc2_b']
U=np.load('/work/head_svd.npz')['U']; cands=np.load('/work/legal_candidates.npy')
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
for k in [0,3,6,10]:
    q=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
    mu=V@q/(q@q)
    for stat in ['std','learned_norm']:
        strength=V.std(1) if stat=='std' else np.linalg.norm(V@U[:,:max(k,6)],axis=1)
        D=np.column_stack([np.ones(12),strength,b])
        co=np.linalg.lstsq(D,mu,rcond=None)[0]
        rr=mu-D@co
        print('k',k,stat,'coefs',np.round(co,5),'residuals',np.round(rr,5))
        rows=[]
        for cand in cands:
            shift=np.zeros(12)
            for g,t in zip(groups,cand):
                if t>=0: shift[g]=-.0068;shift[t]=.0055
            oldb=b-shift
            DD=np.column_stack([np.ones(12),strength,oldb])
            oldmu=mu-shift
            res=oldmu-DD@np.linalg.lstsq(DD,oldmu,rcond=None)[0]
            rows.append(res@res)
        order=np.argsort(rows)
        print([(tuple(cands[i]),round(rows[i],8)) for i in order[:8]])
