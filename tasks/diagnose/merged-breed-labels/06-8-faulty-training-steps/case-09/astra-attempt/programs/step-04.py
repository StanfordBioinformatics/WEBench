# WHY: Compare legal mappings using only an analytic update signature derived from fc2 weights.
import numpy as np, itertools
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
m=A.mean(1); s=A.std(1)
base=np.column_stack([np.ones(128),s,s**2,V.mean(0),V.std(0),b])
Q=np.linalg.qr(base)[0]
res=lambda x: x-Q@(Q.T@x)
y=res(m)
cands=[c for c in itertools.product(*[[-1]+g for g in groups]) if c!=(-1,-1,-1)]
np.save('/work/legal_candidates.npy',np.array(cands))
for gate in ['uniform','linear_positive','smooth_positive']:
    T=[]
    for cand in cands:
        t=np.zeros(128)
        for g,tar in zip(groups,cand):
            if tar==-1: continue
            if gate=='uniform':
                q=np.ones((4,128))
            elif gate=='linear_positive':
                q=np.maximum(V[g]+.08,0)/.08
            else:
                q=1/(1+np.exp(-V[g]/.05))
            t+=np.sum((V[tar]-V[g])*q,axis=0)
        T.append(t)
    T=np.array(T)
    for satur in ['linear','tanh','sign']:
        U=T.copy()
        if satur=='tanh':
            U=np.tanh(U/.15)
        elif satur=='sign':
            U=np.sign(U)
        Ur=np.array([res(t) for t in U])
        beta=np.maximum(0,Ur@y/np.sum(Ur**2,axis=1))
        gain=(Ur@y)**2/np.sum(Ur**2,axis=1)
        gain[beta==0]=0
        rank=np.argsort(gain)[::-1]
        print('\n',gate,satur,'y std',y.std())
        for k in rank[:12]:
            print(cands[k], 'gain',round(gain[k],7),'beta',round(beta[k],5),
                  'corr',round(np.corrcoef(Ur[k],y)[0,1],4))
