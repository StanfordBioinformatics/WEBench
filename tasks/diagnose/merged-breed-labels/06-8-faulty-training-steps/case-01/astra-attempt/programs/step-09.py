# WHY: Rank legal mappings by an objective computed solely from head-weight contrasts and offsets.
import numpy as np, itertools
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
opts=[[-1]+g for g in groups]
maps=[m for m in itertools.product(*opts) if m!=(-1,-1,-1)]
raw=np.array([sum((A[t]-A[g].mean(0) for t,g in zip(m,groups) if t>=0),start=np.zeros(128)) for m in maps])
r=F.mean(1); n=np.linalg.norm(F,axis=1); an=np.linalg.norm(A,axis=0)
q=np.asarray(W['attn_q']); qc=q-q.mean()
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print('attn q range, norm, sum',q.min(),q.max(),np.linalg.norm(q),q.sum())
rob=np.load('/work/robust_centers.npz')['c_0.05_0.02']
records={}
for targetname,target in [('mean',r),('robust',rob)]:
  for control in ['simple','polynomial','q']:
    X0=np.column_stack([np.ones(128),n,an**2,A.mean(0),A.max(0),A.min(0)])
    if control=='polynomial':
        X0=np.column_stack([X0,an,an**3,n**2,(F-r[:,None]).std(1)])
    if control=='q':
        X0=np.column_stack([X0,F@qc])
    for subset,sel in [('all',np.ones(128,bool)),('active',n>.67)]:
      X=X0[sel]; y=target[sel]; yr=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
      for shape,scale in [('linear',0),('tanh',.05),('tanh',.1),('sign',0)]:
        P=raw if shape=='linear' else np.sign(raw) if shape=='sign' else np.tanh(raw/scale)
        P=P[:,sel]
        P=P-(X@np.linalg.lstsq(X,P.T,rcond=None)[0]).T
        dots=P@yr; pn=np.linalg.norm(P,axis=1)
        scores=dots/pn
        order=np.argsort(scores)[::-1]
        key=f'{targetname}_{control}_{subset}_{shape}{scale}'
        records[key]=scores
        print(key,[(maps[i],round(scores[i],5),round(dots[i]/pn[i]**2,5)) for i in order[:5]])
np.savez('/work/map_scores.npz',maps=np.array(maps),raw=raw,**records)
