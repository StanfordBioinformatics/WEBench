# WHY: Use weight-matrix decompositions to separate learned shared structure from coherent update signatures.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
cands=np.load('/work/legal_candidates.npy')
m=A.mean(1); s=A.std(1)
Ac=A-A.mean(1,keepdims=True)
U,S,_=np.linalg.svd(Ac,full_matrices=False)
print('fc1 centered singular values:',np.round(S,4))
for k in [0,3,6,10,16,24,40]:
    controls=np.column_stack([np.ones(128),s,s**2,V.mean(0),V.std(0),b,U[:,:k]])
    Q=np.linalg.qr(controls)[0]
    residual=lambda x:x-Q@(Q.T@x)
    y=residual(m)
    X=(V-V.mean(0)).T
    XR=residual(X)
    co=np.linalg.lstsq(XR,y,rcond=None)[0]
    print('\nk',k,'resid std',round(y.std(),6),'class coefficients',np.round(co,4))
    for gate in ['uniform','positive']:
        results=[]
        for cand in cands:
            old=V.copy()
            for g,tar in zip(groups,cand):
                if tar<0: continue
                old[g]+=.0065
                old[tar]-=.012
            t=np.zeros(128)
            for g,tar in zip(groups,cand):
                if tar<0: continue
                q=np.ones((4,128)) if gate=='uniform' else np.maximum(old[g]+.08,0)/.08
                t+=np.sum((old[tar]-old[g])*q,axis=0)
            z=residual(t)
            dot=z@y
            gain=max(0,dot)**2/(z@z)
            results.append(gain)
        order=np.argsort(results)[::-1]
        print(gate,[(tuple(cands[i]),round(results[i],7)) for i in order[:6]])
np.savez('/work/head_svd.npz',U=U,S=S)
