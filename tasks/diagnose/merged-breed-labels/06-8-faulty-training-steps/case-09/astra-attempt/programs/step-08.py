# WHY: Test analytic head-update signatures after controlling only for weight-derived group structure.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
U=np.load('/work/head_svd.npz')['U']; cands=np.load('/work/legal_candidates.npy')
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
m=A.mean(1); s=A.std(1)
focus=[(-1,-1,4),(5,-1,4),(-1,1,4),(5,1,4),(10,-1,4),(-1,11,4)]
scores=[]
for k in [0,6,10]:
  for more in [False,True]:
    cols=[np.ones(128),s,s*s,V.mean(0),V.std(0),b]
    if more:
      for g in groups:
        cols.extend([V[g].mean(0),V[g].var(0),np.max(V[g],axis=0)])
    D=np.column_stack(cols+[U[:,:k]])
    u,sv,_=np.linalg.svd(D,full_matrices=False)
    Q=u[:,sv>1e-9]
    res=lambda x:x-Q@(Q.T@x)
    y=res(m)
    for gate in ['uniform','sigmoid','positive']:
      T=[]
      for cand in cands:
        old=V.copy()
        for g,t in zip(groups,cand):
          if t>=0:
            old[g]+=.0068;old[t]-=.0123
        z=np.zeros(128)
        for g,t in zip(groups,cand):
          if t<0: continue
          if gate=='uniform': q=np.ones((4,128))
          elif gate=='sigmoid': q=1/(1+np.exp(-old[g]/.05))
          else: q=np.maximum(old[g]+.08,0)/.08
          z+=np.sum((old[t]-old[g])*q,axis=0)
        T.append(z)
      T=np.array(T)
      for sat in ['linear','tanh']:
        Z=T if sat=='linear' else np.tanh(T/(.10 if gate=='sigmoid' else .20))
        Z=np.array([res(z) for z in Z])
        gain=np.maximum(0,Z@y)**2/np.sum(Z*Z,axis=1)
        beta=np.maximum(0,Z@y)/np.sum(Z*Z,axis=1)
        rank=np.argsort(gain)[::-1]
        print('k',k,'group controls',more,gate,sat,
              'top',[(tuple(cands[i]),round(gain[i],7),round(beta[i],5)) for i in rank[:3]])
        print('focus gains',[round(gain[np.flatnonzero(np.all(cands==c,axis=1))[0]],7) for c in focus])
        scores.append(gain)
np.save('/work/incoming_sensitivity_gains.npy',np.array(scores))
