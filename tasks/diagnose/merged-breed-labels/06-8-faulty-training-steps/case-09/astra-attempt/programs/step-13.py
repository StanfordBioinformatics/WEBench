# WHY: Form weight-derived feature directions from the frozen trunk and compare head-weight projections.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
K=w['conv6_w'].reshape(128,-1)
kn=np.linalg.norm(K,axis=1); kb=w['conv6_b']
print('conv6 norms/bias quantiles',np.quantile(kn,[0,.1,.5,.9,1]),np.quantile(kb,[0,.1,.5,.9,1]))
print('correlation fc1 column norm with conv6 norm/bias',
      np.corrcoef(A.std(0),kn)[0,1],np.corrcoef(A.std(0),kb)[0,1])
Uc,Sc,_=np.linalg.svd(K,full_matrices=False)
Un,Sn,_=np.linalg.svd(K/kn[:,None],full_matrices=False)
directions={'uniform':np.ones(128)}
for pw in [-1,1,2]:
    directions['normpower'+str(pw)]=kn**pw
for k in [1,3,6,10,20]:
    for tag,uu in [('raw',Uc),('normalized',Un)]:
        directions[tag+str(k)]=np.ones(128)-uu[:,:k]@(uu[:,:k].T@np.ones(128))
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
D=np.column_stack([np.ones(128),A.std(1),A.var(1),V.mean(0),V.std(0),b])
Q=np.linalg.qr(D)[0]
res=lambda z:z-Q@(Q.T@z)
Z=np.array([res(z) for z in T])
out={}
for nm,q in directions.items():
    q=q/q.sum()
    y=res(A@q); out[nm]=A@q
    gain=np.maximum(0,Z@y)**2/np.sum(Z*Z,axis=1)
    order=np.argsort(gain)[::-1]
    print(nm,'qnorm',round(np.linalg.norm(q),4),'std',round(y.std(),5),
          [(tuple(cands[i]),round(gain[i],7)) for i in order[:5]])
np.savez('/work/trunk_direction_statistics.npz',**out)
