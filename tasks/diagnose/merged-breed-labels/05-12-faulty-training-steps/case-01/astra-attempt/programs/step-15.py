# WHY: Compare bounded, weight-derived update signatures for the remaining mappings, accounting for Adam-like saturation without evaluating a network.
import numpy as np, itertools
from scipy.special import softmax
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w']); b=np.asarray(W['conv6_b'])
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
one=np.ones(128)
Uf,_,_=np.linalg.svd(K.reshape(128,-1),full_matrices=False)
Us,_,_=np.linalg.svd(K.sum((2,3)),full_matrices=False)
dirs={}
for name,Z in [
    ('full8',np.column_stack([Uf[:,:8],b])),
    ('full10',np.column_stack([Uf[:,:10],b])),
    ('union8',np.column_stack([Uf[:,:8],Us[:,:8],b]))]:
    q=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
    dirs[name]=q/(one@q)
N=np.column_stack([one,V.mean(0)])
Q=np.eye(128)-N@np.linalg.pinv(N)
candidates=[c for c in itertools.product(*[[None]+g for g in groups]) if c!=(None,None,None)]
for temp in [np.inf,.1]:
    P=np.ones_like(V)/12 if np.isinf(temp) else softmax((V-V.mean(1,keepdims=True))/temp,axis=0)
    D={t:3*sum(P[c]*(V[t]-V[c]) for c in g if c!=t) for g in groups for t in g}
    print('\nCoupling temperature',temp)
    for scale in [np.inf,.2,.1,.05,.02,0.0]:
        print('saturation scale',scale)
        for name,q in dirs.items():
            y=Q@(A@q)
            rows=[]
            for cand in candidates:
                d=sum(D[t] for t in cand if t is not None)
                sig=d if np.isinf(scale) else (np.sign(d) if scale==0 else np.tanh(d/scale))
                z=Q@sig
                coeff=max(0,(z@y)/(z@z))
                e=y-coeff*z
                rows.append((e@e,cand,coeff))
            rows.sort(key=lambda v:v[0])
            def get(c):
                return next(r for r in rows if r[1]==c)
            r2=get((6,None,11)); r3=get((6,1,11))
            improvement=128*np.log(r2[0]/r3[0])
            print(name,'top',[(c,round(128*np.log(r/rows[0][0]),2)) for r,c,k in rows[:3]],
                  'B1-vs-healthy evidence',round(improvement,2))
